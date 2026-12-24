// ALDRISE Engine Q4 — Core Proven Zero-Spill sm_121a Kernels (TP=1)
// Forked cleanly from q36_engine_v32 with Qwen4 patches:
//   - GDN output gate = sigmoid(z) (Qwen4 output_gate_type="sigmoid", NOT silu!)
//   - attn_prefill_fp8_gqa_tc_k supports optional exact BF16 output (bf16_out != nullptr)
//   - TP=1 clean (zero RDMA/NCCL/MTP/QTIP/batch bloat)

#pragma once

#include "q4_plan.h"
#include "q4_weight_loader.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace w14wide { struct Beam; }

namespace q4_eng {

// Dynamic GDN & Full-Attn state slot counts (30 & 10 for T=1; 30+12*(T-1) & 10+4*(T-1) for Looped-Qwen4 T>1!)
__constant__ int64_t c_num_gdn_slots  = 30;
__constant__ int64_t c_num_attn_slots = 10;

// Multimodal Qwen4 ViT Layer-0 Embedding Scatter + Exact [11, 11, 10] 3D M-RoPE Device State
struct Q4VisSpanDev {
    uint32_t start_pos;
    uint32_t num_toks;
    uint32_t emb_off;
    uint32_t pad;
};

struct Q4VisEmbedDevState {
    const __nv_bfloat16* embeds;
    const Q4VisSpanDev*  spans;
    int32_t n_spans;
    int32_t chunk_pos_base;
};

struct Q4MropeDevState {
    const int32_t* pos3; // [len, 3] = (pos_T, pos_H, pos_W)
    int32_t len;
    int32_t delta;
};

__device__ Q4VisEmbedDevState g_q4_vis_state   = {nullptr, nullptr, 0, -1};
__device__ Q4MropeDevState    g_q4_mrope_state = {nullptr, 0, 0};

__device__ __forceinline__ int q4_mrope_pos(int abs_pos, int pair_d) {
    const int32_t len = g_q4_mrope_state.len;
    if (len > 0 && abs_pos >= 0 && abs_pos < len && g_q4_mrope_state.pos3 != nullptr) {
        return g_q4_mrope_state.pos3[abs_pos * 3 + (pair_d % 3)];
    }
    return abs_pos + g_q4_mrope_state.delta;
}

__global__ void q4_set_vis_mrope_state_k(
    const __nv_bfloat16* embeds,
    const Q4VisSpanDev*  spans,
    int32_t n_spans,
    const int32_t* mrope_pos3,
    int32_t mrope_len,
    int32_t mrope_delta
) {
    g_q4_vis_state.embeds         = embeds;
    g_q4_vis_state.spans          = spans;
    g_q4_vis_state.n_spans        = n_spans;
    g_q4_vis_state.chunk_pos_base = -1;
    g_q4_mrope_state.pos3         = mrope_pos3;
    g_q4_mrope_state.len          = mrope_len;
    g_q4_mrope_state.delta        = mrope_delta;
}

__global__ void q4_set_vis_chunk_base_k(int32_t chunk_pos_base, int32_t keep_spans = 1) {
    g_q4_vis_state.chunk_pos_base = chunk_pos_base;
    if (!keep_spans) g_q4_vis_state.n_spans = 0;
}

#define ENG_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[q4_engine] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define ENG_CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[q4_engine] cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

static constexpr int ENG_MAX_PREFILL_CHUNK = 32768;
static constexpr int ENG_LEGACY_SMEM_TOK_CAP = 1024;
static constexpr int ENG_QSA_SCORE_BATCH = 512;
static constexpr int ENG_MAX_SPEC_M = 192;
static constexpr int ENG_MAX_TREE_M = 64;
static constexpr int ENG_MAX_TREEWY_M = 32;
static constexpr int ENG_QSA_TREE_EXTRA_G = 16;
static constexpr int ENG_MAX_TREE_FORK_SLOTS = 16;
#ifndef ENG_LM_CTA_GRID
#define ENG_LM_CTA_GRID 288
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define ENG_PDL_WAIT()    do { asm volatile("" ::: "memory"); cudaGridDependencySynchronize(); asm volatile("" ::: "memory"); } while (0)
#define ENG_PDL_TRIGGER() do { asm volatile("" ::: "memory"); cudaTriggerProgrammaticLaunchCompletion(); asm volatile("" ::: "memory"); } while (0)
#else
#define ENG_PDL_WAIT()    do {} while (0)
#define ENG_PDL_TRIGGER() do {} while (0)
#endif

static inline bool eng_pdl_enabled() {
    static int s_pdl = -1;
    if (s_pdl < 0) {
        const char* ev = getenv("Q4_PDL");
        s_pdl = (ev && atoi(ev) == 0) ? 0 : 1;
    }
    return s_pdl != 0;
}

template <typename F, typename... Args>
static inline void eng_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t st, F func, Args... args) {
    if (!eng_pdl_enabled()) {
        func<<<grid, block, smem, st>>>(args...);
        return;
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg, func, args...));
}

static constexpr int ENG_ATTN_SPLIT_K = 32;
static constexpr int ENG_DR_ATTN_SPLIT_K = 16;
static constexpr int ENG_DR_RING_CAP = 2048;
static constexpr int ENG_DR_RING_MASK = ENG_DR_RING_CAP - 1;
static constexpr int ENG_GDN_K = 128;
static constexpr int ENG_GDN_V = 128;
static constexpr int ENG_GDN_BV = 16;
static constexpr int ENG_GDN_NV = 8;
static constexpr int ENG_GDN_RPW = 2;
static constexpr int ENG_LM_TOPK_CAND = 128;
static constexpr int ENG_RDMA_TOPK = 32;
static constexpr int ENG_KV_PAGE_SZ = 64;
static constexpr int ENG_KV_MAX_PAGES = 4096;
static constexpr int ENG_KV_MAX_ACT_PAGES = 2048;

enum class RsmMode : int32_t {
    BLOCK = 0,
    STANDARD = 1,
};

enum class LmHeadMode : int32_t {
    EXACT = 0,
    NVFP4 = 1,
    FULL_BF16 = 2,
};

enum class TreeMode : int32_t {
    NONE = 0,
    UBTREE = 3,
    DTFORK = 4,
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint64_t seed = 42;
    RsmMode rsm = RsmMode::BLOCK;
    LmHeadMode lm_mode = LmHeadMode::EXACT;
    float fly_tau = 0.0f;
    float soft_beta = 1.0f;
    float soft_hmin = 0.35f;
    float soft_dz = 1.2f;
    float soft_pmin = 0.12f;
    bool safefly_w1 = false;
    int32_t safefly_max_bridges = 1;
};

struct PendingGdnCommit {
    int32_t L;
    int32_t use_path;
    int32_t parity;
    int32_t pad;
};

static constexpr int ENG_MAX_BATCH = 64;

struct alignas(16) BatchPackMeta {
    int32_t B;                            // active streams: 1..ENG_MAX_BATCH (64)
    int32_t M_b;                          // tokens per stream (e.g. 1/2/3/4/6/8)
    int32_t slot_id[ENG_MAX_BATCH];       // physical KV/GDN/PLE/QSA/Drafter slot index (0..max_batch-1)
    int32_t pos_base[ENG_MAX_BATCH];      // KV/QSA position base for stream b
    int32_t pend_L[ENG_MAX_BATCH];        // pending lazy GDN commit length (0 = already committed)
    int32_t pend_parity[ENG_MAX_BATCH];   // current GDN stash write parity for stream b
    unsigned long long think_mask;        // one bit per packed stream, updated before graph replay
};

struct DrHeadMeta {
    int32_t  bonus_tok;
    int32_t  sam_alt_tok;
    uint64_t step_idx;
    int32_t  has_sam_alt;
    int32_t  sam_n_br;
    int32_t  sam_br_lens[2];
    float    sam_br_scores[2];
    int32_t  sam_br_toks[2][4];
    int32_t  prev2_tok;
    int32_t  prev3_tok;
    int32_t  prev4_tok;
    int32_t  eng_prev4_tok;
    int32_t  eng_prev5_tok;
    int32_t  lock_slot0;
    int32_t  sam_graft_len;
    int32_t  sam_graft_toks[16];
    int32_t  sam_slot_len;
    int32_t  sam_slot_toks[16];
    uint64_t seed;
    float    temperature;
    float    pad_temp;
    w14wide::Beam* wide_beam;  // Optional mapped neural DFS output for inline DT-Fork + Wide.
};

struct VerifyStepMeta {
    uint64_t step_idx;
    uint64_t seed;
    float    soft_beta;
    int32_t  ctx_mode;
    int32_t  recent_hist_len;
    int32_t  hist_tail4[4];
    int32_t  hist_tail_len;
    int32_t  pad[3];
};

// Stage 2C: L2-friendly 2-way Set-Associative Online Session TAGE-Engram (4 tables x 32,768 sets x 2 ways x 32B = 8 MiB!)
static constexpr int      ENG_TAGE_SETS        = 32768;
static constexpr uint32_t ENG_TAGE_SET_MASK    = ENG_TAGE_SETS - 1;
static constexpr int      ENG_TAGE_WAYS        = 2;
static constexpr int      ENG_TAGE_TABLES      = 4; // T2(L=2), T3(L=3), T4(L=4), T5(L=5)
static constexpr size_t   ENG_TAGE_TOTAL_SLOTS = static_cast<size_t>(ENG_TAGE_TABLES) * ENG_TAGE_SETS * ENG_TAGE_WAYS;

struct alignas(32) SessionTageSlot {
    uint64_t tag;        // Exact 64-bit non-zero fingerprint (0 = empty)
    int32_t  tok0;       // Top-1 next token (FULL 248,320 vocab, -1 = none)
    int32_t  tok1;       // Runner-up next token (FULL 248,320 vocab, -1 = none)
    uint32_t cnt0;       // Weighted count for tok0
    uint32_t cnt1;       // Weighted count for tok1
    uint32_t total_cnt;  // Total weighted observations for this context
    uint32_t last_pos;   // Most recent sequence position (LRU eviction key)
};

struct DualSamQueryResult {
    int32_t match_len;
    int32_t match_cnt;
    int32_t source;
    int32_t avail_len;
    int32_t streak;
    int32_t recommended_k;
    float   est_accept;
    float   p0_conf;
};
using fn_sam_query_upd_t  = int32_t(*)(int64_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t*, float*, DualSamQueryResult*);
using fn_sam_query_tree_t = int32_t(*)(int64_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t*, int32_t*, float*);
using fn_sam_clear_t      = void(*)(int64_t, int32_t);
using fn_sam_divergence_t = int32_t(*)(int64_t);
using fn_sam_decide_t     = int32_t(*)(const DualSamQueryResult*, float, int32_t, float, float, float, float, float*);


// Stateless Philox4x32-10 RNG (exact Salmon et al. 2011; identical on host & device across all 3 ranks!)
__host__ __device__ __forceinline__ uint4 philox4x32_10(uint64_t key, uint64_t ctr_lo, uint64_t ctr_hi) {
    uint32_t c0 = static_cast<uint32_t>(ctr_lo & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
    uint32_t c2 = static_cast<uint32_t>(ctr_hi & 0xFFFFFFFFull);
    uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);
    uint32_t k0 = static_cast<uint32_t>(key & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);

    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

__host__ __device__ __forceinline__ double philox_u01_f64(uint64_t seed, uint64_t stream_id, uint64_t elem_id) {
    uint4 r = philox4x32_10(seed, stream_id, elem_id);
    // 53-bit uniform strictly inside (0, 1)
    uint64_t u53 = (static_cast<uint64_t>(r.x) << 21) ^ static_cast<uint64_t>(r.y >> 11);
    return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

__host__ __device__ __forceinline__ float philox_gumbel_f32(uint64_t seed, uint64_t stream_id, uint64_t elem_id) {
    double u = philox_u01_f64(seed, stream_id, elem_id);
    return static_cast<float>(-log(-log(u)));
}

// ---------------------------------------------------------------------------
// Unified host/device sampling RNG domains (Worktree 5 / ASTRA Section 1).
//
// Every random draw is keyed by (seed, step, role, position, branch).  The
// roles are disjoint bit fields inside the Philox stream id, so a stochastic
// draft proposal can never reuse the exact counter of the acceptance draw that
// validates it.  Positions are 20 bits (covers 1,048,576 context tokens) and
// branches 8 bits (covers the 192-row speculative tree); step is 32 bits.
// A request therefore produces identical draws even if it migrates between
// batch slots, because slot identity is deliberately not part of the key.
// ---------------------------------------------------------------------------
enum Q4RngRole : uint32_t {
    Q4_RNG_PREFILL  = 0,
    Q4_RNG_DRAFT    = 1,
    Q4_RNG_ACCEPT   = 2,
    Q4_RNG_RESIDUAL = 3,
    Q4_RNG_BONUS    = 4,
    Q4_RNG_TARGET   = 5
};

__host__ __device__ __forceinline__ uint64_t q4_rng_stream_id(
    uint64_t step_idx, uint32_t role, uint32_t pos, uint32_t branch = 0u) {
    return (step_idx & 0xFFFFFFFFull)
         | (static_cast<uint64_t>(role & 0x7u) << 32)
         | (static_cast<uint64_t>(pos & 0xFFFFFu) << 35)
         | (static_cast<uint64_t>(branch & 0xFFu) << 55);
}

__host__ __device__ __forceinline__ double q4_rng_u01_f64(
    uint64_t seed, uint64_t step_idx, uint32_t role, uint32_t pos,
    uint32_t branch = 0u, uint64_t elem_id = 0ull) {
    return philox_u01_f64(seed, q4_rng_stream_id(step_idx, role, pos, branch), elem_id);
}

__device__ __forceinline__ float eng_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float eng_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ double eng_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float eng_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float eng_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float eng_decode_fp8_e4m3(uint8_t b) {
    __nv_fp8_e4m3 f;
    memcpy(&f, &b, 1);
    return static_cast<float>(f);
}

// Cache-streaming PTX loads (ld.global.cs / L1::evict_first.L2::256B) for cold single-use weights -> keeps activations/L2 hot on GB10!
__device__ __forceinline__ uint4 eng_ld_cs_u4(const uint4* ptr) {
    uint4 v;
#ifdef Q4_LD_256B
    asm volatile("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint2 eng_ld_cs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t eng_ld_cs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t eng_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// v18: L2 Cache-All PTX loads (ld.global.ca) for 21.9 MiB L2-resident EAGLE-3-A3B 3-bit weights (< 24 MiB GB10 L2!)
__device__ __forceinline__ uint4 eng_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t eng_ld_ca_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __half2 eng_decode_fp8x2_h2(uint16_t sp) {
    __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sp), __NV_E4M3);
    __half2 h;
    memcpy(&h, &r, 4);
    return h;
}

__device__ __forceinline__ void eng_decode_fp8x2_h2(uint16_t sp, __half2& sc0, __half2& sc1) {
    __half2 h = eng_decode_fp8x2_h2(sp);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

__device__ __forceinline__ float2 eng_decode_fp8x2_f2(uint16_t sp) {
    __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sp), __NV_E4M3);
    __half2 h;
    memcpy(&h, &r, 4);
    return __half22float2(h);
}

// L2-coherent PTX loads (ld.global.cg) for PDL-produced dynamic metadata & inter_in (prevents stale ld.global.nc RO cache!)
__device__ __forceinline__ int32_t eng_ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float eng_ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 eng_ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void eng_atomic_max_pos_f32(float* addr, float val) {
    if (val > 0.0f) atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
}

// Milestone 9: Streaming FP32x4 (GDN SSM) + Blackwell sm_121 Tensor Core W4A16/W3A16 PTX helpers
__device__ __forceinline__ float4 eng_ld_cs_f4(const float4* ptr) {
    float4 v;
#ifdef Q4_LD_256B
    asm volatile("ld.global.L1::evict_first.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
#else
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void eng_st_cs_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void eng_st_cs_u2(uint2* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ void eng_st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void eng_st_cs_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ uint32_t eng_pack_i8x4(float a, float b, float c, float d, float inv) {
    uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * inv))))));
    uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * inv))))));
    uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * inv))))));
    uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * inv))))));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

__device__ __forceinline__ float4 eng_unpack_i8x4(uint32_t pk, float sc) {
    int8_t b0 = static_cast<int8_t>(pk & 0xFFu);
    int8_t b1 = static_cast<int8_t>((pk >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((pk >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((pk >> 24) & 0xFFu);
    return make_float4(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc,
                       static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
}

__device__ __forceinline__ void eng_ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void eng_ldmatrix_x4_trans(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void eng_ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void eng_ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ float eng_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void eng_unpack4_fp8_h2_hw(uint32_t v, __half2 h[2]) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3);
    memcpy(&h[0], &r0, 4);
    memcpy(&h[1], &r1, 4);
}

__device__ __forceinline__ void eng_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void eng_mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void eng_mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200)
    // GeForce/Workstation sm_120a: QMMA.SF with neutral ue8m0=0x7f (1.0f) scales runs at full 2x FP8 TC rate!
    const uint32_t unit_sf = 0x7f7f7f7fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sf), "r"(unit_sf));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Overflow-proof BF16 -> scaled __half2 (|val| <= 16.0 -> impossible to overflow FP16!) (~1.8 us @ M=8, K=2048!)
__global__ void prescale_bf16_to_h2_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_h2,
    float* __restrict__ X_sc,
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int k2 = K >> 1;
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(X + static_cast<int64_t>(m) * K);
    float am = 0.0f;
    for (int i = tid; i < k2; i += 256) {
        float2 f = __bfloat1622float2(px[i]);
        am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = 1.0f / sw[0];
    __half2* dst = X_h2 + static_cast<int64_t>(m) * k2;
    for (int i = tid; i < k2; i += 256) {
        float2 f = __bfloat1622float2(px[i]);
        dst[i] = __floats2half2_rn(f.x * inv, f.y * inv);
    }
}

static inline void launch_prescale_bf16_to_h2(
    const __nv_bfloat16* X, __half2* X_h2, float* X_sc, int M, int K, cudaStream_t stream
) {
    prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(X, X_h2, X_sc, M, K);
}

// Hardware sm_121 FP4 E2M1x2 unpack directly to 8x __half2 (ZERO float conversions -> feeds __hfma2 directly!)
__device__ __forceinline__ void eng_unpack16_fp4_h2_hw(uint2 w, __half2 h[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.x >> (i * 8)) & 0xFFu), __NV_E2M1);
        __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.y >> (i * 8)) & 0xFFu), __NV_E2M1);
        memcpy(&h[i],     &r0, 4);
        memcpy(&h[4 + i], &r1, 4);
    }
}

__device__ __forceinline__ float eng_dot16_h2_f32(const __half2 h[8], const __half2* __restrict__ x) {
    __half2 acc = __hmul2(h[0], x[0]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) acc = __hfma2(h[i], x[i], acc);
    float2 f = __half22float2(acc);
    return f.x + f.y;
}

// Hardware sm_121 FP4 E2M1x2 unpack (ZERO constant-memory LUT serialization! 100% data-independent!)
// Decodes 16 nibbles (low-nibble-first, exact NVFP4 contract) into 16 FP32 registers ONCE per weight load!
__device__ __forceinline__ void eng_unpack16_fp4_hw(uint2 w, float f[16]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.x >> (i * 8)) & 0xFFu), __NV_E2M1);
        __half2 h0;
        memcpy(&h0, &r0, 4);
        float2 p0 = __half22float2(h0);
        f[2 * i]     = p0.x;
        f[2 * i + 1] = p0.y;

        __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.y >> (i * 8)) & 0xFFu), __NV_E2M1);
        __half2 h1;
        memcpy(&h1, &r1, 4);
        float2 p1 = __half22float2(h1);
        f[8 + 2 * i]     = p1.x;
        f[8 + 2 * i + 1] = p1.y;
    }
}

__device__ __forceinline__ float eng_dot16_f32(const float f[16], const float* __restrict__ x) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s = fmaf(f[i], x[i], s);
    return s;
}

// Hardware sm_121 FP8 E4M3 unpack helpers (ZERO LUT serialization!)
__device__ __forceinline__ void eng_unpack8_fp8_hw(uint2 v, float out[8]) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.x & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.x >> 16), __NV_E4M3);
    __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.y & 0xFFFFu), __NV_E4M3);
    __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.y >> 16), __NV_E4M3);
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &r0, 4); memcpy(&h1, &r1, 4); memcpy(&h2, &r2, 4); memcpy(&h3, &r3, 4);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void eng_unpack4_fp8_hw(uint32_t v, float out[4]) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3);
    __half2 h0, h1;
    memcpy(&h0, &r0, 4); memcpy(&h1, &r1, 4);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ __nv_fp8_e4m3 eng_f32_to_fp8_clamp(float v) {
    return __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
}

// ============================================================================
// Core CUDA Kernels (Embedding, Fused Norms+FP8, Fast Shared-X BF16 GEMM)
// ============================================================================

__global__ void embed_lookup_k(
    const __nv_bfloat16* __restrict__ emb,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int tok = tok_ids[m];
    const uint4 v = reinterpret_cast<const uint4*>(emb + static_cast<int64_t>(tok) * 2048)[tid];
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * 2048)[tid] = v;
}

// Phase 13D: Had-32 Group-Aligned Fused RMSNorm (optional Split-K=3 FP32 reduce + prescale h2 OR Had-32 scaled/unscaled!)
// post_mode: 0=none, 1=h2_prescale, 2=had32_scaled, 3=had32_unscaled
__global__ void rmsnorm_h2048_k(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    __nv_fp8_e4m3* __restrict__ fp8_out,
    int M, float eps, float w_offset, float fp8_inv_scale,
    const float* __restrict__ part3_f32 = nullptr,
    __half2* __restrict__ out_h2 = nullptr,
    float* __restrict__ out_sc = nullptr,
    int post_mode = 0
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps x 8 Had-32 groups = 2048!)
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float v;
        if (part3_f32) {
            const int64_t stride = static_cast<int64_t>(M) * 2048;
            v = part3_f32[0 * stride + row_off + idx] +
                part3_f32[1 * stride + row_off + idx] +
                part3_f32[2 * stride + row_off + idx];
        } else {
            v = __bfloat162float(x[row_off + idx]);
        }
        xf[p] = v;
        sq = fmaf(v, v, sq);
    }
    sq = eng_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float wf = __bfloat162float(w[idx]);
        __nv_bfloat16 y_bf = __float2bfloat16_rn(xf[p] * inv * (w_offset + wf));
        out[row_off + idx] = y_bf;
        float y = __bfloat162float(y_bf);
        if (fp8_out) fp8_out[row_off + idx] = eng_f32_to_fp8_clamp(y * fp8_inv_scale);
        if (post_mode == 2 || post_mode == 3) {
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float o = __shfl_xor_sync(0xffffffffu, y, s);
                y = (lane & s) ? (o - y) : (y + o);
            }
            y *= 0.17677669529663688f;
        }
        xf[p] = y;
        if (post_mode == 1 || post_mode == 2) am = fmaxf(am, fabsf(y));
    }
    if (post_mode == 4) {
        // Phase 14D Tier-2: Fused exact Sylvester Had-64 on pairs (xf[2*q], xf[2*q+1]) for Layer-0 Dense QTIP!
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float a = xf[2 * q];
            float b = xf[2 * q + 1];
            float t0 = a + b, t1 = a - b;
            a = t0;
            b = t1;
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a, s);
                a = (lane & s) ? (oa - a) : (a + oa);
                float ob = __shfl_xor_sync(0xffffffffu, b, s);
                b = (lane & s) ? (ob - b) : (b + ob);
            }
            a *= 0.125f;
            b *= 0.125f;
            xf[2 * q]     = a;
            xf[2 * q + 1] = b;
            am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    if (post_mode > 0 && out_h2) {
        __shared__ float sw_am[8];
        float inv_sc = 1.0f;
        if (post_mode == 1 || post_mode == 2 || post_mode == 4) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) sw_am[wid] = am;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? sw_am[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (lane == 0) {
                    float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
                    sw_am[0] = sc;
                    if (out_sc) out_sc[row] = sc;
                }
            }
            __syncthreads();
            inv_sc = out_sc ? (1.0f / sw_am[0]) : 1.0f;
        }
        __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int g = wid * 8 + p;
            float vs = xf[p] * inv_sc;
            float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
            if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

// Phase 13D: Had-32 Group-Aligned Fused Add-Residual + RMSNorm + Optional Split-K=3 Reduce + Tap Copy + Prescale/Had-32!
// Deletes ~100 kernel launches per step on TP=1!
__global__ void add_res_rmsnorm_h2048_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* res_out,
    __nv_fp8_e4m3* __restrict__ fp8_out,
    int M, float eps, float w_offset, float fp8_inv_scale,
    const float* __restrict__ part3_f32 = nullptr,
    __half2* __restrict__ out_h2 = nullptr,
    float* __restrict__ out_sc = nullptr,
    int post_mode = 0,
    __nv_bfloat16* __restrict__ tap_feats_base = nullptr,
    int tap_idx = -1
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    __nv_bfloat16* tap_row = (tap_feats_base && tap_idx >= 0) ? (tap_feats_base + static_cast<int64_t>(row) * 16384 + tap_idx * 2048) : nullptr;

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float xv;
        if (part3_f32) {
            const int64_t stride = static_cast<int64_t>(M) * 2048;
            xv = part3_f32[0 * stride + row_off + idx] +
                 part3_f32[1 * stride + row_off + idx] +
                 part3_f32[2 * stride + row_off + idx];
        } else {
            xv = __bfloat162float(x[row_off + idx]);
        }
        float rv = __bfloat162float(res_in[row_off + idx]);
        float a = xv + rv;
        rf[p] = a;
        __nv_bfloat16 r_bf = __float2bfloat16_rn(a);
        res_out[row_off + idx] = r_bf;
        if (tap_row) tap_row[idx] = r_bf;
        sq = fmaf(a, a, sq);
    }
    sq = eng_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float wf = __bfloat162float(w[idx]);
        __nv_bfloat16 y_bf = __float2bfloat16_rn(rf[p] * inv * (w_offset + wf));
        norm_out[row_off + idx] = y_bf;
        float y = __bfloat162float(y_bf);
        if (fp8_out) fp8_out[row_off + idx] = eng_f32_to_fp8_clamp(y * fp8_inv_scale);
        if (post_mode == 2 || post_mode == 3) {
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float o = __shfl_xor_sync(0xffffffffu, y, s);
                y = (lane & s) ? (o - y) : (y + o);
            }
            y *= 0.17677669529663688f;
        }
        rf[p] = y;
        if (post_mode == 1 || post_mode == 2) am = fmaxf(am, fabsf(y));
    }
    if (post_mode == 4) {
        // Phase 14B: Fused exact Sylvester Had-64 on pairs (rf[2*q], rf[2*q+1]) = (x[blk*64 + lane], x[blk*64 + 32 + lane])!
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float a = rf[2 * q];
            float b = rf[2 * q + 1];
            float t0 = a + b, t1 = a - b;
            a = t0;
            b = t1;
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a, s);
                a = (lane & s) ? (oa - a) : (a + oa);
                float ob = __shfl_xor_sync(0xffffffffu, b, s);
                b = (lane & s) ? (ob - b) : (b + ob);
            }
            a *= 0.125f;
            b *= 0.125f;
            rf[2 * q]     = a;
            rf[2 * q + 1] = b;
            am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    if (post_mode > 0 && out_h2) {
        __shared__ float sw_am[8];
        float inv_sc = 1.0f;
        if (post_mode == 1 || post_mode == 2 || post_mode == 4) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) sw_am[wid] = am;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? sw_am[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (lane == 0) {
                    float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
                    sw_am[0] = sc;
                    if (out_sc) out_sc[row] = sc;
                }
            }
            __syncthreads();
            inv_sc = out_sc ? (1.0f / sw_am[0]) : 1.0f;
        }
        __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int g = wid * 8 + p;
            float vs = rf[p] * inv_sc;
            float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
            if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}


__global__ void bf16_to_fp8_scaled_k(
    const __nv_bfloat16* __restrict__ in,
    __nv_fp8_e4m3* __restrict__ out,
    int n, float inv_scale
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(in + i);
        float2 a = __bfloat1622float2(p[0]);
        float2 b = __bfloat1622float2(p[1]);
        out[i + 0] = eng_f32_to_fp8_clamp(a.x * inv_scale);
        out[i + 1] = eng_f32_to_fp8_clamp(a.y * inv_scale);
        out[i + 2] = eng_f32_to_fp8_clamp(b.x * inv_scale);
        out[i + 3] = eng_f32_to_fp8_clamp(b.y * inv_scale);
    } else {
        for (int k = i; k < n && k < i + 4; ++k) {
            out[k] = eng_f32_to_fp8_clamp(__bfloat162float(in[k]) * inv_scale);
        }
    }
}

// Fast 4-Warp/CTA Shared-X BF16 GEMM (K=2048): Y[M, N] = X[M, 2048] @ W[N, 2048]^T
// Cuts 40x Router [257, 2048] from 0.85 ms -> ~0.22 ms AND supports prefill M<=512 via blockIdx.y!
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
bf16_gemm_k2048_shx_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_f32,
    int M, int N
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;

    __shared__ uint4 s_X[M_STATIC][32]; // M_STATIC x 256 BF16 (<= 8 KB at M_STATIC=16!)
    const uint4* w4 = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * 2048) : nullptr;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        for (int load = tid; load < mc * 32; load += 128) {
            int lm = load >> 5, lc = load & 31;
            s_X[lm][lc] = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + lm) * 2048)[i * 32 + lc];
        }
        __syncthreads();
        if (w4) {
            uint4 wv = w4[idx];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float wf[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(wb[k]);
                wf[2 * k] = f.x; wf[2 * k + 1] = f.y;
            }
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) {
                    uint4 xv = s_X[m][lane];
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float s = acc[m];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 xf = __bfloat1622float2(xb[k]);
                        s = fmaf(xf.x, wf[2 * k], fmaf(xf.y, wf[2 * k + 1], s));
                    }
                    acc[m] = s;
                }
            }
        }
        __syncthreads();
    }
    if (w4) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                float v = eng_warp_sum(acc[m]);
                if (lane == 0) Y_f32[static_cast<int64_t>(m0 + m) * N + n] = v;
            }
        }
    }
}

// Ultra-fast 2-CTA Split-K BF16 GEMM for tiny N <= 32 (e.g., GDN in_proj_ba [24, 2048] -> 48 CTAs saturating all 48 SMs!)
template <int M_STATIC>
__global__ void bf16_gemm_k2048_smalln_splitk2_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_f32, // [M, N]
    int M, int N, int y_stride
) {
    // sm_120a Wave 4B: 8 warps (256 thr), 1 uint4/thr -> 100% of W preloaded in just 4 regs BEFORE ENG_PDL_WAIT()!
    const int n = blockIdx.x;
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    const int tid = threadIdx.x; // 0..255
    const int kwid = tid >> 5, lane = tid & 31;
    if (n >= N || mc <= 0) {
        ENG_PDL_TRIGGER();
        return;
    }

    const uint4 wv = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * 2048)[tid];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float wf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(wb[k]);
        wf[2 * k] = f.x; wf[2 * k + 1] = f.y;
    }

    ENG_PDL_WAIT();
    __shared__ float s_w[8][M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) {
            uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * 2048)[tid];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xb[0]);
            float2 xf1 = __bfloat1622float2(xb[1]);
            float2 xf2 = __bfloat1622float2(xb[2]);
            float2 xf3 = __bfloat1622float2(xb[3]);
            float s = fmaf(xf0.x, wf[0], fmaf(xf0.y, wf[1],
                      fmaf(xf1.x, wf[2], fmaf(xf1.y, wf[3],
                      fmaf(xf2.x, wf[4], fmaf(xf2.y, wf[5],
                      fmaf(xf3.x, wf[6], xf3.y * wf[7])))))));
            float v = eng_warp_sum(s);
            if (lane == 0) s_w[kwid][m] = v;
        }
    }
    ENG_PDL_TRIGGER();
    __syncthreads();
    if (tid < mc) {
        float a = (s_w[0][tid] + s_w[1][tid]) + (s_w[2][tid] + s_w[3][tid]);
        float b = (s_w[4][tid] + s_w[5][tid]) + (s_w[6][tid] + s_w[7][tid]);
        Y_f32[static_cast<int64_t>(m0 + tid) * y_stride + n] = a + b;
    }
}

static inline void launch_bf16_gemm_k2048_smalln(
    const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y_f32, int M, int N, int y_stride, cudaStream_t stream
) {
    if (M <= 1)       eng_launch_pdl(dim3(N, 1), 256, 0, stream, bf16_gemm_k2048_smalln_splitk2_k<1>, X, W, Y_f32, M, N, y_stride);
    else if (M <= 4)  eng_launch_pdl(dim3(N, 1), 256, 0, stream, bf16_gemm_k2048_smalln_splitk2_k<4>, X, W, Y_f32, M, N, y_stride);
    else if (M <= 8)  eng_launch_pdl(dim3(N, 1), 256, 0, stream, bf16_gemm_k2048_smalln_splitk2_k<8>, X, W, Y_f32, M, N, y_stride);
    else if (M <= 12) bf16_gemm_k2048_smalln_splitk2_k<12><<<dim3(N, 1), 256, 0, stream>>>(X, W, Y_f32, M, N, y_stride);
    else if (M <= 16) bf16_gemm_k2048_smalln_splitk2_k<16><<<dim3(N, 1), 256, 0, stream>>>(X, W, Y_f32, M, N, y_stride);
    else if (M <= 24) bf16_gemm_k2048_smalln_splitk2_k<24><<<dim3(N, 1), 256, 0, stream>>>(X, W, Y_f32, M, N, y_stride);
    else if (M <= 32) bf16_gemm_k2048_smalln_splitk2_k<32><<<dim3(N, 1), 256, 0, stream>>>(X, W, Y_f32, M, N, y_stride);
    else              bf16_gemm_k2048_smalln_splitk2_k<16><<<dim3(N, (M + 15) / 16), 256, 0, stream>>>(X, W, Y_f32, M, N, y_stride);
}

// Milestone 7: High-BW 128-bit ld.global.cs uint4 Split-K Warp-32 NVFP4 Dense GEMM (BF16 output)
// Used for --drafter-nvfp4 (fc_w + 6L drafter) AND --dense-nvfp4 (Target 30x GDN + 10x Full-Attn)!
// All target/drafter matrices have N%32==0 and K%128==0 -> gp_k = K/32 is ALWAYS divisible by 8!
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
dense_nvfp4_u4_t_k(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W_q,         // [N/32, K/32, 32] uint4
    const uint16_t* __restrict__ W_s,      // [N/32, K/32, 32] packed 2-FP8 scales
    __nv_bfloat16* __restrict__ Y,         // [M, N] BF16
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int n_blk = blockIdx.x; // 0 .. N/32 - 1 (48..144 CTAs saturating all 48 SMs!)
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;
    const int tid = threadIdx.x;  // 0..127
    const int kwid = tid >> 5;    // 0..3 (4 warps split K into 4 chunks!)
    const int lane = tid & 31;
    const int row = n_blk * 32 + lane;
    if (row >= N) return;

    const int gp_k = K >> 5;            // K / 32 (pairs of 16-elem groups)
    const int gp_per_warp = gp_k >> 2;  // exact (K % 128 == 0 -> gp_per_warp % 2 == 0!)
    const int gp_base_w = kwid * gp_per_warp;
    const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);

    // FP16x2 SMEM (HALF SMEM vs FP32 -> 2x __hfma2 ALU throughput + zero register spills + 2x occupancy!)
    __shared__ __half2 s_X[4][M_STATIC][32];
    __shared__ float s_red[4][M_STATIC][32];
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sub = 0; sub < gp_per_warp; sub += 2) {
        const int gp_start = gp_base_w + sub;
        const int k_base = gp_start * 32;
        // Issue BOTH 128-bit weight loads + scales FIRST (MLP=2) so DRAM fetch overlaps with SMEM fill & unpack!
        const int64_t off0 = w_base + gp_start * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(W_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(W_q + off0 + 32);
        const uint16_t sp0 = W_s[off0];
        const uint16_t sp1 = W_s[off0 + 32];
        // All 32 lanes cooperatively fill 64 BF16 -> 32 __half2 per token (100% warp utilization, coalesced 128B!)
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(X + static_cast<int64_t>(m0 + m) * K + k_base);
                s_X[kwid][m][lane] = __float22half2_rn(__bfloat1622float2(px2[lane]));
            }
        }
        __syncwarp();
        __half2 wh[8];
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[kwid][m][0]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[kwid][m][8]), acc[m]);
            }
        }
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.x, wq1.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[kwid][m][16]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.z, wq1.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[kwid][m][24]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) s_red[kwid][m][lane] = acc[m];
    }
    __syncthreads();
    if (kwid == 0) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                float tot = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane];
                Y[static_cast<int64_t>(m0 + m) * N + row] = __float2bfloat16_rn(tot * ws2);
            }
        }
    }
}

// Milestone 9 / Phase 14A: Blackwell sm_121 Tensor Core W4A16 (mma.m16n8k16) 8-Warp Split-K Dense NVFP4 (M <= 24, 0 spills!)
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES >= 3 ? 2 : 3))
dense_nvfp4_tc_splitk8_swiz_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,
    const uint16_t* __restrict__ W_s,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    if (n_blk * 32 >= N) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int gp_k = K >> 5, k_h2 = K >> 1;
    const int gp_per_w = gp_k >> 3;
    const int gp_base_w = kwid * gp_per_w;
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;
    // Preload first weight pair BEFORE PDL wait (overlaps with q4_hc_up tail!)
    const int64_t pre_off0 = w_base + gp_base_w * 32 + lane;
    const uint4 wq_pre0 = (gp_per_w >= 1) ? eng_ld_cs_u4(W_q + pre_off0) : make_uint4(0, 0, 0, 0);
    const uint4 wq_pre1 = (gp_per_w >= 2) ? eng_ld_cs_u4(W_q + pre_off0 + 32) : make_uint4(0, 0, 0, 0);
    const uint16_t sp_pre0 = (gp_per_w >= 1) ? eng_ld_cs_u16(W_s + pre_off0) : 0;
    const uint16_t sp_pre1 = (gp_per_w >= 2) ? eng_ld_cs_u16(W_s + pre_off0 + 32) : 0;
    ENG_PDL_WAIT();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_W[8][32][8]; // 8 KB XOR-swizzled, reused as float s_red[8][8][32] = 8 KB!
    __shared__ __half2 s_X[8][M_CAP][16]; // 4/8/12 KB XOR-swizzled

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto process_gp = [&](const uint4& wq, uint16_t sp, int gp) {
        {
            int m = lane >> 2, c4 = lane & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
            if constexpr (M_TILES >= 2) {
                int m2 = 8 + m;
                uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m2) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
            }
            if constexpr (M_TILES >= 3) {
                int m3 = 16 + m;
                uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m3) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
            }
            if constexpr (M_TILES >= 4) {
                int m4 = 24 + m;
                uint4 xv4 = (m4 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m4) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
            }
        }
        __half2 sc0, sc1;
        eng_decode_fp8x2_h2(sp, sc0, sc1);
        {
            __half2 wh[8];
            eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
        {
            __half2 wh[8];
            eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][8 + xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
    };

    if (gp_per_w >= 2) {
        process_gp(wq_pre0, sp_pre0, gp_base_w);
        process_gp(wq_pre1, sp_pre1, gp_base_w + 1);
    }
    #pragma unroll 1
    for (int sub = 2; sub + 1 < gp_per_w; sub += 2) {
        const int gp0 = gp_base_w + sub;
        const int64_t off0 = w_base + gp0 * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(W_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(W_q + off0 + 32);
        const uint16_t sp0 = eng_ld_cs_u16(W_s + off0);
        const uint16_t sp1 = eng_ld_cs_u16(W_s + off0 + 32);
        process_gp(wq0, sp0, gp0);
        process_gp(wq1, sp1, gp0 + 1);
    }
    if (gp_per_w & 1) {
        const int gp = gp_base_w + gp_per_w - 1;
        const int64_t off = w_base + gp * 32 + lane;
        const uint4 wq = (gp_per_w == 1) ? wq_pre0 : eng_ld_cs_u4(W_q + off);
        const uint16_t sp = (gp_per_w == 1) ? sp_pre0 : eng_ld_cs_u16(W_s + off);
        process_gp(wq, sp, gp);
    }
    ENG_PDL_TRIGGER();

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 256) {
            int ml = idx >> 5, r = idx & 31;
            int m = m_base + ml;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r] +
                            s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r] +
                            s_red[4 * 256 + ml * 32 + r] + s_red[5 * 256 + ml * 32 + r] +
                            s_red[6 * 256 + ml * 32 + r] + s_red[7 * 256 + ml * 32 + r];
                const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
                const float xsc = X_sc ? X_sc[m] : 1.0f;
                Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(tot * ws2 * xsc);
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

// Phase 14A: Wide-N 4-Across-N Blackwell TC NVFP4 GEMM (BF16 out, 128 thr, shared s_X, MLP=2, M <= 32!)
// Optimal for 30x GDN qkvz (TP=1 N=12288 -> 96 CTAs = 2x48 SMs; 4x X sharing, ZERO split-K reduction!)
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES >= 3 ? 4 : 6))
dense_nvfp4_tc_w4n_bf16_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,      // [N/32, K/32, 32] uint4 (K % 64 == 0)
    const uint16_t* __restrict__ W_s,   // [N/32, K/32, 32] packed 2-FP8 scales
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 4 + wid;
    const int gp_k = K >> 5, k_h2 = K >> 1;
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;
    const bool valid_w = (n_blk * 32 < N);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][36];  // 1.15 / 2.30 / 3.45 KB
    __shared__ __half2 s_W[4][32][8];   // 4 KB XOR-swizzled, reused as float s_out[4][8][32]!

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    #pragma unroll 1
    for (int gp = 0; gp < gp_k; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = valid_w ? eng_ld_cs_u4(W_q + off0) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = valid_w ? eng_ld_cs_u4(W_q + off0 + 32) : make_uint4(0, 0, 0, 0);
        const uint16_t sp0 = valid_w ? eng_ld_cs_u16(W_s + off0) : 0;
        const uint16_t sp1 = valid_w ? eng_ld_cs_u16(W_s + off0 + 32) : 0;
        for (int idx = tid; idx < M_CAP * 8; idx += 128) {
            int m = idx >> 3, c4 = idx & 7;
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
        }
        __syncthreads();
        if (valid_w) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 wq = (p == 0) ? wq0 : wq1;
                uint16_t sp = (p == 0) ? sp0 : sp1;
                int xoff = p * 16;
                __half2 sc0, sc1;
                eng_decode_fp8x2_h2(sp, sc0, sc1);
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                    __syncwarp();
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                    __syncwarp();
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
        }
        if (gp + 2 < gp_k) __syncthreads();
    }
    if (!valid_w) return;
    const int row = n_blk * 32 + lane;
    const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
    __syncwarp(); // last ldmatrix before epilogue
    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_w = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (row < N) {
            #pragma unroll
            for (int ml = 0; ml < 8; ++ml) {
                if (ml < m_cnt) {
                    int m = m_base + ml;
                    float xsc = X_sc ? X_sc[m] : 1.0f;
                    Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(s_out[ml * 32 + lane] * ws2 * xsc);
                }
            }
        }
        __syncwarp();
    };
    flush_w(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_w(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_w(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_w(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

// Phase 14A: 2-Across-N x 2-Split-K Blackwell TC NVFP4 GEMM (128 thr, M <= 32!)
// Optimal for 10x Attn qkv (TP=1 N=9216 -> 144 CTAs = EXACT 3.00 x 48 SMs, 2x X sharing, ZERO inter-CTA partials!)
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES >= 3 ? 4 : 6))
dense_nvfp4_tc_w2n_sk2_bf16_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,      // [N/32, K/32, 32] uint4 (K % 128 == 0)
    const uint16_t* __restrict__ W_s,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_loc = wid & 1;   // 0..1 (2 across N = 64 rows/CTA)
    const int kwid  = wid >> 1;  // 0..1 (2 split K)
    const int n_blk = blockIdx.x * 2 + n_loc;
    const bool valid_w = (n_blk * 32 < N);
    const int gp_k = K >> 5, k_h2 = K >> 1;
    const int gp_half = gp_k >> 1;
    const int gp_start_w = kwid * gp_half;
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[2][M_CAP][36]; // 2.3 / 4.6 / 6.9 KB
    __shared__ __half2 s_W[4][32][8];     // 4 KB XOR-swizzled, reused as float s_red[4][8][32]!

    // Static model weights of the first gp step -> preload BEFORE ENG_PDL_WAIT() (X_h2 is the only predecessor input).
    const int64_t pre_off0 = w_base + gp_start_w * 32 + lane;
    const uint4    wq_pre0 = valid_w ? eng_ld_cs_u4(W_q + pre_off0)      : make_uint4(0, 0, 0, 0);
    const uint4    wq_pre1 = valid_w ? eng_ld_cs_u4(W_q + pre_off0 + 32) : make_uint4(0, 0, 0, 0);
    const uint16_t sp_pre0 = valid_w ? eng_ld_cs_u16(W_s + pre_off0)      : 0;
    const uint16_t sp_pre1 = valid_w ? eng_ld_cs_u16(W_s + pre_off0 + 32) : 0;
    ENG_PDL_WAIT();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    #pragma unroll 1
    for (int sub = 0; sub < gp_half; sub += 2) {
        const int gp = gp_start_w + sub;
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = (sub == 0) ? wq_pre0 : (valid_w ? eng_ld_cs_u4(W_q + off0) : make_uint4(0, 0, 0, 0));
        const uint4 wq1 = (sub == 0) ? wq_pre1 : (valid_w ? eng_ld_cs_u4(W_q + off0 + 32) : make_uint4(0, 0, 0, 0));
        const uint16_t sp0 = (sub == 0) ? sp_pre0 : (valid_w ? eng_ld_cs_u16(W_s + off0) : 0);
        const uint16_t sp1 = (sub == 0) ? sp_pre1 : (valid_w ? eng_ld_cs_u16(W_s + off0 + 32) : 0);
        // 64 threads per kwid (n_loc=0,1) cooperatively load s_X[kwid][0..M_CAP-1][0..31]
        const int tid64 = n_loc * 32 + lane;
        for (int idx = tid64; idx < M_CAP * 8; idx += 64) {
            int m = idx >> 3, c4 = idx & 7;
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[c4] = xv;
        }
        __syncthreads();
        if (valid_w) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 wq = (p == 0) ? wq0 : wq1;
                uint16_t sp = (p == 0) ? sp0 : sp1;
                int xoff = p * 16;
                __half2 sc0, sc1;
                eng_decode_fp8x2_h2(sp, sc0, sc1);
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xoff + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xoff + 8 + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
        }
        if (sub + 2 < gp_half) __syncthreads();
    }
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + wid * 256;
    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        if (kwid == 0 && valid_w) {
            const int row = n_blk * 32 + lane;
            const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
            if (row < N) {
                #pragma unroll
                for (int ml = 0; ml < 8; ++ml) {
                    if (ml < m_cnt) {
                        int m = m_base + ml;
                        float tot = s_red[n_loc * 256 + ml * 32 + lane] + s_red[(2 + n_loc) * 256 + ml * 32 + lane];
                        float xsc = X_sc ? X_sc[m] : 1.0f;
                        Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(tot * ws2 * xsc);
                    }
                }
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

// Phase 14A: Split-K=3 Blackwell TC NVFP4 GEMM for N=2048 Tail-Wave Fix (M <= 32)!
// Grid: dim3(64, 3) = 192 CTAs = EXACT 4.00 x 48 SMs, writes FP32 part3_f32[3, M, 2048]
// reduced deterministically inside add_res_rmsnorm_h2048_k (ZERO atomics, ZERO extra kernel!)
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES >= 3 ? 2 : 3))
dense_nvfp4_tc_sk3_part_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,
    const uint16_t* __restrict__ W_s,
    float* __restrict__ part3_f32, // [3, M, N]
    int M, int N, int K, float ws2
) {
    const int n_blk = blockIdx.x;
    const int sp = blockIdx.y; // 0, 1, 2
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    if (n_blk * 32 >= N) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int gp_k = K >> 5, k_h2 = K >> 1;
    const int gp_s = (sp * gp_k) / 3;
    const int gp_e = ((sp + 1) * gp_k) / 3;
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;
    const int n_sp_pre = gp_e - gp_s;
    const int w_s_pre = gp_s + (kwid * n_sp_pre) / 8;
    const int w_e_pre = gp_s + ((kwid + 1) * n_sp_pre) / 8;
    const int64_t pre_off0 = w_base + w_s_pre * 32 + lane;
    const uint4 wq_pre0 = (w_s_pre < w_e_pre)     ? eng_ld_cs_u4(W_q + pre_off0) : make_uint4(0, 0, 0, 0);
    const uint4 wq_pre1 = (w_s_pre + 1 < w_e_pre) ? eng_ld_cs_u4(W_q + pre_off0 + 32) : make_uint4(0, 0, 0, 0);
    const uint16_t sp_pre0 = (w_s_pre < w_e_pre)     ? eng_ld_cs_u16(W_s + pre_off0) : 0;
    const uint16_t sp_pre1 = (w_s_pre + 1 < w_e_pre) ? eng_ld_cs_u16(W_s + pre_off0 + 32) : 0;
    ENG_PDL_WAIT();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_W[8][32][8];     // 8 KB XOR-swizzled, reused as float s_red[8][8][32]!
    __shared__ __half2 s_X[8][M_CAP][16]; // 4/8/12 KB XOR-swizzled

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto process_gp = [&](const uint4& wq, uint16_t sp_sc, int gp) {
        {
            int m = lane >> 2, c4 = lane & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
            if constexpr (M_TILES >= 2) {
                int m2 = 8 + m;
                uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m2) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
            }
            if constexpr (M_TILES >= 3) {
                int m3 = 16 + m;
                uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m3) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
            }
            if constexpr (M_TILES >= 4) {
                int m4 = 24 + m;
                uint4 xv4 = (m4 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m4) * k_h2 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
            }
        }
        __half2 sc0, sc1;
        eng_decode_fp8x2_h2(sp_sc, sc0, sc1);
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][8 + xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
    };

    const int n_sp = gp_e - gp_s;
    const int w_s = w_s_pre;
    const int w_e = w_e_pre;
    int gp = w_s;
    if (gp + 1 < w_e) {
        process_gp(wq_pre0, sp_pre0, gp);
        process_gp(wq_pre1, sp_pre1, gp + 1);
        gp += 2;
    }
    #pragma unroll 1
    for (; gp + 1 < w_e; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(W_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(W_q + off0 + 32);
        const uint16_t sp0 = eng_ld_cs_u16(W_s + off0);
        const uint16_t sp1 = eng_ld_cs_u16(W_s + off0 + 32);
        process_gp(wq0, sp0, gp);
        process_gp(wq1, sp1, gp + 1);
    }
    if (gp < w_e) {
        if (gp == w_s) process_gp(wq_pre0, sp_pre0, gp);
        else {
            const int64_t off = w_base + gp * 32 + lane;
            process_gp(eng_ld_cs_u4(W_q + off), eng_ld_cs_u16(W_s + off), gp);
        }
    }
    ENG_PDL_TRIGGER();

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    float* dst_sp = part3_f32 + static_cast<int64_t>(sp) * M * N;
    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 256) {
            int ml = idx >> 5, r = idx & 31;
            int m = m_base + ml;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = (s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r] +
                             s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r]) +
                            (s_red[4 * 256 + ml * 32 + r] + s_red[5 * 256 + ml * 32 + r] +
                             s_red[6 * 256 + ml * 32 + r] + s_red[7 * 256 + ml * 32 + r]);
                float xsc = X_sc ? X_sc[m] : 1.0f;
                dst_sp[static_cast<int64_t>(m) * N + row] = tot * ws2 * xsc;
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

static inline void launch_dense_nvfp4_u4_bf16(
    const __nv_bfloat16* X, const uint4* W_q, const uint16_t* W_s, __nv_bfloat16* Y,
    int M, int N, int K, int split1, int split2, float ws2_0, float ws2_1, float ws2_2, cudaStream_t stream,
    const __half2* X_h2 = nullptr, const float* X_sc = nullptr, float* part3_f32 = nullptr
) {
    const int gx = N / 32;
    if (M >= 2 && M <= 32 && X_h2 != nullptr) {
        if (part3_f32 != nullptr && N == 2048 && (K % 128 == 0)) {
            if (M <= 8)       eng_launch_pdl(dim3(64, 3), 256, 0, stream, dense_nvfp4_tc_sk3_part_k<1>, X_h2, X_sc, W_q, W_s, part3_f32, M, N, K, ws2_0);
            else if (M <= 16) eng_launch_pdl(dim3(64, 3), 256, 0, stream, dense_nvfp4_tc_sk3_part_k<2>, X_h2, X_sc, W_q, W_s, part3_f32, M, N, K, ws2_0);
            else if (M <= 24) eng_launch_pdl(dim3(64, 3), 256, 0, stream, dense_nvfp4_tc_sk3_part_k<3>, X_h2, X_sc, W_q, W_s, part3_f32, M, N, K, ws2_0);
            else              eng_launch_pdl(dim3(64, 3), 256, 0, stream, dense_nvfp4_tc_sk3_part_k<4>, X_h2, X_sc, W_q, W_s, part3_f32, M, N, K, ws2_0);
            return;
        }
        static int s_w2n = -1;
        if (s_w2n < 0) { const char* ev = getenv("Q4_USE_W2N"); s_w2n = (ev && atoi(ev) > 0) ? 1 : 0; }
        if (s_w2n && M <= 8 && N >= 6144 && (N % 64 == 0) && (K % 128 == 0)) {
            const int g2 = N / 64;
            eng_launch_pdl(dim3(g2), 128, 0, stream, dense_nvfp4_tc_w2n_sk2_bf16_k<1>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            return;
        }
        if (M > 8 && N >= 12288 && (N % 128 == 0) && (K % 64 == 0)) {
            const int g4 = N / 128;
            if (M <= 16)      dense_nvfp4_tc_w4n_bf16_k<2><<<g4, 128, 0, stream>>>(X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 24) dense_nvfp4_tc_w4n_bf16_k<3><<<g4, 128, 0, stream>>>(X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else              dense_nvfp4_tc_w4n_bf16_k<4><<<g4, 128, 0, stream>>>(X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            return;
        }
        if (M > 8 && N >= 6144 && (N % 64 == 0) && (K % 128 == 0)) {
            const int g2 = N / 64;
            if (M <= 16)      eng_launch_pdl(dim3(g2), 128, 0, stream, dense_nvfp4_tc_w2n_sk2_bf16_k<2>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 24) eng_launch_pdl(dim3(g2), 128, 0, stream, dense_nvfp4_tc_w2n_sk2_bf16_k<3>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else              eng_launch_pdl(dim3(g2), 128, 0, stream, dense_nvfp4_tc_w2n_sk2_bf16_k<4>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            return;
        }
        if (K % 256 == 0) {
            if (M <= 8)       eng_launch_pdl(dim3(gx), 256, 0, stream, dense_nvfp4_tc_splitk8_swiz_k<1>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 16) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_nvfp4_tc_splitk8_swiz_k<2>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 24) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_nvfp4_tc_splitk8_swiz_k<3>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else              eng_launch_pdl(dim3(gx), 256, 0, stream, dense_nvfp4_tc_splitk8_swiz_k<4>, X_h2, X_sc, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            return;
        }
    }
    if (M <= 1)       dense_nvfp4_u4_t_k<1> <<<dim3(gx, 1), 128, 0, stream>>>(X, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
    else if (M <= 4)  dense_nvfp4_u4_t_k<4> <<<dim3(gx, 1), 128, 0, stream>>>(X, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
    else if (M <= 8)  dense_nvfp4_u4_t_k<8> <<<dim3(gx, 1), 128, 0, stream>>>(X, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
    else if (M <= 12) dense_nvfp4_u4_t_k<12><<<dim3(gx, 1), 128, 0, stream>>>(X, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
    else              dense_nvfp4_u4_t_k<16><<<dim3(gx, (M + 15) / 16), 128, 0, stream>>>(X, W_q, W_s, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
}

// Milestone 7: 100%-BW 4-Warp-Across-N 128-bit ld.global.cs FP16x2 NVFP4 GEMM (FP32 output) for DSpark 16K/32K lm_head!
// Grid: (N/128, 1), Block: 128 -> 128/256 CTAs sharing __half2 s_X[M_STATIC][32] -> ZERO reduction, ~0.09 ms @ 16K!
template <int M_STATIC>
__global__ void __launch_bounds__(128, 6)
dense_nvfp4_u4_w4n_f32_k(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W_q,      // [N/32, 64, 32] uint4 (K = 2048)
    const uint16_t* __restrict__ W_s,   // [N/32, 64, 32] packed 2-FP8 scales
    float* __restrict__ Y_f32,          // [M, N] FP32
    int M, int N, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 4 + wid;
    const int row = n_blk * 32 + lane;
    if (row >= N) return;

    __shared__ __half2 s_X[M_STATIC][32];
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < 32; ++kt) {
        const int64_t off0 = w_base + (kt * 2) * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(W_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(W_q + off0 + 32);
        const uint16_t sp0 = W_s[off0];
        const uint16_t sp1 = W_s[off0 + 32];
        const int k_base = kt * 64;
        for (int idx = tid; idx < M * 32; idx += 128) {
            int m = idx >> 5, k2 = idx & 31;
            const __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162*>(X + m * 2048 + k_base)[k2];
            s_X[m][k2] = __float22half2_rn(__bfloat1622float2(b));
        }
        __syncthreads();
        __half2 wh[8];
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[m][0]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[m][8]), acc[m]);
            }
        }
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.x, wq1.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[m][16]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.z, wq1.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[m][24]), acc[m]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) Y_f32[static_cast<int64_t>(m) * N + row] = acc[m] * ws2;
    }
}

// Milestone 9 / Phase 14A: Blackwell sm_121 Tensor Core 4-Across-N NVFP4 GEMM (FP32 output, M <= 32!) -> 16K DSpark & 248K Target lm_head @ 249 GB/s!
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES >= 4 ? 3 : (M_TILES == 3 ? 4 : 6)))
dense_nvfp4_tc_w4n_f32_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,      // [N/32, 64, 32] uint4 (K = 2048)
    const uint16_t* __restrict__ W_s,   // [N/32, 64, 32] packed 2-FP8 scales
    float* __restrict__ Y_f32,          // [M, N] FP32
    int M, int N, float ws2
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 4 + wid;
    const bool valid_w = (n_blk * 32 < N);
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][36];
    __shared__ __half2 s_W[4][32][8]; // 4 KB XOR-swizzled, reused as float s_out[4][8][32]!

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    #pragma unroll 1
    for (int gp = 0; gp < 64; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = valid_w ? eng_ld_cs_u4(W_q + off0) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = valid_w ? eng_ld_cs_u4(W_q + off0 + 32) : make_uint4(0, 0, 0, 0);
        const uint16_t sp0 = valid_w ? eng_ld_cs_u16(W_s + off0) : 0;
        const uint16_t sp1 = valid_w ? eng_ld_cs_u16(W_s + off0 + 32) : 0;
        for (int idx = tid; idx < M_CAP * 8; idx += 128) {
            int m = idx >> 3, c4 = idx & 7;
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
        }
        __syncthreads();
        if (valid_w) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 wq = (p == 0) ? wq0 : wq1;
                uint16_t sp = (p == 0) ? sp0 : sp1;
                int xoff = p * 16;
                __half2 sc0, sc1;
                eng_decode_fp8x2_h2(sp, sc0, sc1);
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
                {
                    __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
        }
        if (gp + 2 < 64) __syncthreads();
    }
    if (!valid_w) return;
    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int row = n_blk * 32 + lane;
    auto flush_w = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (row < N) {
            #pragma unroll
            for (int ml = 0; ml < 8; ++ml) {
                if (ml < m_cnt) Y_f32[static_cast<int64_t>(m_base + ml) * N + row] = s_out[ml * 32 + lane] * ws2 * X_sc[m_base + ml];
            }
        }
        __syncwarp();
    };
    flush_w(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_w(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_w(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_w(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

static inline void launch_dense_nvfp4_u4_w4n_f32(
    const __nv_bfloat16* X, const uint4* W_q, const uint16_t* W_s, float* Y_f32,
    int M, int N, float ws2, cudaStream_t stream,
    const __half2* X_h2 = nullptr, const float* X_sc = nullptr
) {
    const int gx = (N + 127) / 128;
    if (M >= 2 && X_h2 != nullptr && X_sc != nullptr) {
        for (int m0 = 0; m0 < M; m0 += 32) {
            const int mc = (M - m0 < 32) ? (M - m0) : 32;
            const __half2* xh = X_h2 + static_cast<int64_t>(m0) * 1024;
            const float*   xs = X_sc + m0;
            float*         yo = Y_f32 + static_cast<int64_t>(m0) * N;
            if (mc <= 8)       dense_nvfp4_tc_w4n_f32_k<1><<<gx, 128, 0, stream>>>(xh, xs, W_q, W_s, yo, mc, N, ws2);
            else if (mc <= 16) dense_nvfp4_tc_w4n_f32_k<2><<<gx, 128, 0, stream>>>(xh, xs, W_q, W_s, yo, mc, N, ws2);
            else if (mc <= 24) dense_nvfp4_tc_w4n_f32_k<3><<<gx, 128, 0, stream>>>(xh, xs, W_q, W_s, yo, mc, N, ws2);
            else               dense_nvfp4_tc_w4n_f32_k<4><<<gx, 128, 0, stream>>>(xh, xs, W_q, W_s, yo, mc, N, ws2);
        }
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mc = (M - m0 < 16) ? (M - m0) : 16;
        const __nv_bfloat16* xi = X + static_cast<int64_t>(m0) * 2048;
        float*               yo = Y_f32 + static_cast<int64_t>(m0) * N;
        if (mc <= 1)       dense_nvfp4_u4_w4n_f32_k<1> <<<gx, 128, 0, stream>>>(xi, W_q, W_s, yo, mc, N, ws2);
        else if (mc <= 4)  dense_nvfp4_u4_w4n_f32_k<4> <<<gx, 128, 0, stream>>>(xi, W_q, W_s, yo, mc, N, ws2);
        else if (mc <= 8)  dense_nvfp4_u4_w4n_f32_k<8> <<<gx, 128, 0, stream>>>(xi, W_q, W_s, yo, mc, N, ws2);
        else if (mc <= 12) dense_nvfp4_u4_w4n_f32_k<12><<<gx, 128, 0, stream>>>(xi, W_q, W_s, yo, mc, N, ws2);
        else               dense_nvfp4_u4_w4n_f32_k<16><<<gx, 128, 0, stream>>>(xi, W_q, W_s, yo, mc, N, ws2);
    }
}

// ============================================================================
// Milestone 8: Shared Zero-Spill 3-Bit Lloyd-Max Walsh-Hadamard Helpers & Dense GEMM
//   - sLUT[64] (256 B SMEM): decodes 2 adjacent 3-bit Lloyd-Max weights in 1 SMEM read -> 0 spills!
//   - had32_prerot_bf16_to_h2_k (~2.5 us): pre-rotates [M, K] BF16 -> L2-resident [M, K/2] __half2!
//   - dense_3bit_had32_u4_t_k<M_STATIC>: 4-warp Split-K 128-bit ld.global.cs uint4 (163-185 GB/s, 0 spills!)
// ============================================================================

__device__ __forceinline__ float eng_had32_warp(float x, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.17677669529663688f; // 1 / sqrt(32)
}

__device__ __forceinline__ float eng_had16_halfwarp(float x, int lane) {
    #pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.25f; // 1 / sqrt(16)
}

__device__ __forceinline__ float eng_halfwarp_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Optimal Gaussian Lloyd-Max 3-bit sign-magnitude decode (ZERO branches, pure FSEL!)
__device__ __forceinline__ float eng_decode_u3_lm(uint32_t q) {
    float a = (q & 1u) ? 0.75601f : 0.24509f;
    float b = (q & 1u) ? 2.15195f : 1.34391f;
    float w = (q & 2u) ? b : a;
    return (q & 4u) ? -w : w;
}

// Initialize 256-byte 2-weight Lloyd-Max __half2 SMEM LUT (64 entries -> 1 SMEM read per 2 weights!)
__device__ __forceinline__ void eng_init_lm3_lut_h2(__half2 sLUT[64], int tid) {
    if (tid < 64) {
        sLUT[tid] = __floats2half2_rn(eng_decode_u3_lm(tid & 7u), eng_decode_u3_lm((tid >> 3) & 7u));
    }
}

__device__ __forceinline__ void eng_unpack16_u3_lut_lo(
    uint32_t u0, uint32_t u1, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[u0 & 63u];
    wh[1] = sLUT[(u0 >> 6) & 63u];
    wh[2] = sLUT[(u0 >> 12) & 63u];
    wh[3] = sLUT[(u0 >> 18) & 63u];
    wh[4] = sLUT[(u0 >> 24) & 63u];
    wh[5] = sLUT[u1 & 63u];
    wh[6] = sLUT[(u1 >> 6) & 63u];
    wh[7] = sLUT[(u1 >> 12) & 63u];
}

__device__ __forceinline__ void eng_unpack16_u3_lut_hi(
    uint32_t u0, uint32_t u1, uint32_t u2, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[(u1 >> 18) & 63u];
    wh[1] = sLUT[(u1 >> 24) & 63u];
    wh[2] = sLUT[u2 & 63u];
    wh[3] = sLUT[(u2 >> 6) & 63u];
    wh[4] = sLUT[(u2 >> 12) & 63u];
    wh[5] = sLUT[(u2 >> 18) & 63u];
    wh[6] = sLUT[(u2 >> 24) & 63u];
    uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
    uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
    wh[7] = sLUT[q30 | (q31 << 3)];
}

__device__ __forceinline__ void eng_unpack16_u3_lut_tail(
    uint32_t u15, uint32_t u16, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[u15 & 63u];
    wh[1] = sLUT[(u15 >> 6) & 63u];
    wh[2] = sLUT[(u15 >> 12) & 63u];
    wh[3] = sLUT[(u15 >> 18) & 63u];
    wh[4] = sLUT[(u15 >> 24) & 63u];
    wh[5] = sLUT[u16 & 63u];
    wh[6] = sLUT[(u16 >> 6) & 63u];
    uint32_t q14 = (u16 >> 12) & 7u;
    uint32_t q15 = (u15 >> 30) | ((u16 >> 13) & 4u);
    wh[7] = sLUT[q14 | (q15 << 3)];
}

// Milestone 9: Overflow-Proof Had-32 Pre-Rotation (K=2048 -> 1 CTA/token computes Had-32 + safe scale_m in ~1.8 us!)
__global__ void had32_prerot_k2048_scaled_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had_h2,
    float* __restrict__ X_sc,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps!)
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;
    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float v = __bfloat162float(row[g * 32 + lane]);
        float h = eng_had32_warp(v, lane);
        hv[p] = h;
        am = fmaxf(am, fabsf(h));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float vs = hv[p] * inv;
        float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

// Fast Had-32 pre-rotation for arbitrary K (e.g. K=16384 tap_feats!)
__global__ void had32_prerot_bf16_to_h2_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had_h2,
    int M, int K
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x * 8 + wid;
    const int n_grp = K >> 5;
    if (g >= n_grp) return;

    __shared__ float s_h[8][32];
    float v = __bfloat162float(X[static_cast<int64_t>(m) * K + g * 32 + lane]);
    s_h[wid][lane] = eng_had32_warp(v, lane);
    __syncwarp();
    if (lane < 16) {
        X_had_h2[static_cast<int64_t>(m) * (K >> 1) + g * 16 + lane] =
            __floats2half2_rn(s_h[wid][2 * lane], s_h[wid][2 * lane + 1]);
    }
}

static inline void launch_had32_prerot(
    const __nv_bfloat16* X, __half2* X_had_h2, int M, int K, cudaStream_t stream, float* X_sc = nullptr
) {
    if (K == 2048) {
        had32_prerot_k2048_scaled_k<<<M, 256, 0, stream>>>(X, X_had_h2, X_sc, M);
        return;
    }
    const int n_grp = K >> 5;
    dim3 grid((n_grp + 7) / 8, M);
    had32_prerot_bf16_to_h2_k<<<grid, 256, 0, stream>>>(X, X_had_h2, M, K);
}

// Phase 14B/D: Exact Sylvester Had-64 warp butterfly (a = elements 0..31, b = elements 32..63, 1/sqrt(64) = 0.125f)
__device__ __forceinline__ void qtip_had64_warp(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, o);
        a = (lane & o) ? (oa - a) : (a + oa);
        float ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = (lane & o) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}


template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
dense_3bit_had32_u4_t_k(
    const __half2* __restrict__ X_had_h2,  // [M, K/2] pre-rotated Had-32 FP16x2
    const uint4* __restrict__ W_q3,        // [N/32, K/128, 3, 32] uint4
    const uint32_t* __restrict__ W_s3,     // [N/32, K/128, 32] packed 4-FP8 scales
    __nv_bfloat16* __restrict__ Y,         // [M, N] BF16
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2,
    const float* __restrict__ W_ws2_blk
) {
    const int n_blk = blockIdx.x;
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;
    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int row = n_blk * 32 + lane;
    if (row >= N) return;

    const int n_sg = K >> 7; // K / 128
    const float ws2 = W_ws2_blk ? W_ws2_blk[n_blk]
                    : ((split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0));

    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_X[4][M_STATIC][64];
    __shared__ float s_red[4][M_STATIC][32];
    eng_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();

    const int64_t q_blk_base = static_cast<int64_t>(n_blk) * n_sg * 3 * 32;
    const int64_t s_blk_base = static_cast<int64_t>(n_blk) * n_sg * 32;
    const int k_h2 = K >> 1;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sg = kwid; sg < n_sg; sg += 4) {
        const int64_t qoff = q_blk_base + static_cast<int64_t>(sg) * 3 * 32 + lane;
        const uint4 q0 = eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = W_s3[s_blk_base + static_cast<int64_t>(sg) * 32 + lane];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                const uint2* src = reinterpret_cast<const uint2*>(X_had_h2 + static_cast<int64_t>(m0 + m) * k_h2 + sg * 64);
                reinterpret_cast<uint2*>(s_X[kwid][m])[lane] = src[lane];
            }
        }
        __syncwarp();
        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
            const float sc = eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu));
            __half2 wh[8];
            eng_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[kwid][m][g4 * 16]), acc[m]);
            }
            eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[kwid][m][g4 * 16 + 8]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) s_red[kwid][m][lane] = acc[m];
    }
    __syncthreads();
    if (kwid == 0) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                float tot = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane];
                Y[static_cast<int64_t>(m0 + m) * N + row] = __float2bfloat16_rn(tot * ws2);
            }
        }
    }
}

// Milestone 9 / Phase 14A / v18: Blackwell sm_121 Tensor Core W3A16 (mma.m16n8k16) Split-K 3-Bit Had-32 Dense GEMM (2 <= M <= 24, 0 spills!)
template <int N_WARPS, int M_TILES = 1, bool CACHE_L2 = false>
__global__ void __launch_bounds__(N_WARPS * 32, (N_WARPS == 4 ? (M_TILES == 1 ? 6 : 4) : (M_TILES == 1 ? 3 : 2)))
dense_3bit_had32_tc_splitk_swiz_k(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,       // nullable -> 1.0f
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2,
    const float* __restrict__ W_ws2_blk
) {
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    if (n_blk * 32 >= N) return;
    const int n_sg = K >> 7, k_h2 = K >> 1;
    const int64_t qb = static_cast<int64_t>(n_blk) * n_sg * 96;
    const int64_t sb = static_cast<int64_t>(n_blk) * n_sg * 32;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_W[N_WARPS][32][8]; // 4KB / 8KB XOR-swizzled, reused as float s_red!
    __shared__ __half2 s_X[N_WARPS][SX_M][16]; // XOR-swizzled
    eng_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();
    ENG_PDL_WAIT();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    #pragma unroll 1
    for (int sg = kwid; sg < n_sg; sg += N_WARPS) {
        const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
        const uint4 q0 = CACHE_L2 ? eng_ld_ca_u4(W_q3 + qoff + 0 * 32) : eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = CACHE_L2 ? eng_ld_ca_u4(W_q3 + qoff + 1 * 32) : eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = CACHE_L2 ? eng_ld_ca_u4(W_q3 + qoff + 2 * 32) : eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = CACHE_L2 ? eng_ld_ca_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane)
                                     : eng_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);

        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
            {
                int m = lane >> 2, c4 = lane & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                if constexpr (M_TILES >= 2) {
                    int m2 = 8 + m;
                    uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
                if constexpr (M_TILES >= 3) {
                    int m3 = 16 + m;
                    uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m3) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                }
                if constexpr (M_TILES >= 4) {
                    int m4 = 24 + m;
                    uint4 xv4 = (m4 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m4) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
                }
            }
            __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
            __half2 wh[8];
            eng_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);

            eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][8 + xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0;
        my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2;
        my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0;
        my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2;
        my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        ENG_PDL_TRIGGER();
        for (int idx = tid; idx < m_cnt * 32; idx += N_WARPS * 32) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < N_WARPS; ++w) tot += s_red[w * 256 + ml * 32 + r];
                const float ws2 = W_ws2_blk ? W_ws2_blk[row >> 5]
                                : ((split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0));
                const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                Y[static_cast<int64_t>(m_base + ml) * N + row] = __float2bfloat16_rn(tot * ws2 * xsc);
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) {
            __syncthreads();
            flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
        }
    }
}

// Phase 13D / 14A: Split-K=3 Tensor Core 3-Bit Had-32 Dense GEMM -> FP32 Partials [3, M, N] (2 <= M <= 32, 0 spills!)
template <int M_TILES = 1>
__global__ void __launch_bounds__(128, M_TILES == 1 ? 6 : 4)
dense_3bit_had32_tc_sk3_part_k(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,       // nullable -> 1.0f
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    float* __restrict__ part3_f32,        // [3, M, N] FP32
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int n_blk = blockIdx.x;
    const int sp = blockIdx.y; // 0, 1, 2
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    if (n_blk * 32 >= N) return;
    const int n_sg = K >> 7, k_h2 = K >> 1;
    const int sg_beg = (sp * n_sg) / 3;
    const int sg_end = ((sp + 1) * n_sg) / 3;
    const int64_t qb = static_cast<int64_t>(n_blk) * n_sg * 96;
    const int64_t sb = static_cast<int64_t>(n_blk) * n_sg * 32;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_W[4][32][8];    // 4 KB XOR-swizzled, reused as float s_red!
    __shared__ __half2 s_X[4][SX_M][16]; // 2/4/6/8 KB XOR-swizzled
    eng_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();
    ENG_PDL_WAIT();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    #pragma unroll 1
    for (int sg = sg_beg + kwid; sg < sg_end; sg += 4) {
        const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
        const uint4 q0 = eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp_s = eng_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);

        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
            {
                int m = lane >> 2, c4 = lane & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                if constexpr (M_TILES >= 2) {
                    int m2 = 8 + m;
                    uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
                if constexpr (M_TILES >= 3) {
                    int m3 = 16 + m;
                    uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m3) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                }
                if constexpr (M_TILES >= 4) {
                    int m4 = 24 + m;
                    uint4 xv4 = (m4 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m4) * k_h2 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
                }
            }
            __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((sp_s >> (8 * g4)) & 0xFFu)));
            __half2 wh[8];
            eng_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);

            eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][8 + xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    ENG_PDL_TRIGGER();
    const int64_t sp_base = static_cast<int64_t>(sp) * M * N;
    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r] +
                            s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r];
                const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
                const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                part3_f32[sp_base + static_cast<int64_t>(m_base + ml) * N + row] = tot * ws2 * xsc;
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) {
            __syncthreads();
            flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
        }
    }
}

// Milestone 9 / Phase 14A: Fused 6L 3-Bit Drafter gate_up + SwiGLU + Had-32 Tensor Core (2 <= M <= 24, 0 spills!)
template <int M_TILES = 1>
__global__ void __launch_bounds__(256, M_TILES == 1 ? 3 : 2)
draft_gu_swiglu_had32_3bit_tc_k(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_gu_q3,
    const uint32_t* __restrict__ W_gu_s3,
    __half2* __restrict__ out_had_h2,     // [M, I/2] directly Had-32 rotated FP16x2 for w_dn_q3!
    int M, int I, float ws2_g, float ws2_u
) {
    const int n_blk = blockIdx.x; // 0 .. I/32 - 1
    const int n_blk_u = (I >> 5) + n_blk;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int n_sg = 16; // K = 2048
    const int64_t qb_g = static_cast<int64_t>(n_blk) * n_sg * 96;
    const int64_t sb_g = static_cast<int64_t>(n_blk) * n_sg * 32;
    const int64_t qb_u = static_cast<int64_t>(n_blk_u) * n_sg * 96;
    const int64_t sb_u = static_cast<int64_t>(n_blk_u) * n_sg * 32;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_W[8][32][8];    // 8 KB XOR-swizzled, reused as float s_red!
    __shared__ __half2 s_X[8][SX_M][16]; // 4/8/12 KB XOR-swizzled
    eng_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();

    float g0_0 = 0.0f, g0_1 = 0.0f, g0_2 = 0.0f, g0_3 = 0.0f;
    float g1_0 = 0.0f, g1_1 = 0.0f, g1_2 = 0.0f, g1_3 = 0.0f;
    float u0_0 = 0.0f, u0_1 = 0.0f, u0_2 = 0.0f, u0_3 = 0.0f;
    float u1_0 = 0.0f, u1_1 = 0.0f, u1_2 = 0.0f, u1_3 = 0.0f;
    float dg0_0 = 0.0f, dg0_1 = 0.0f, dg0_2 = 0.0f, dg0_3 = 0.0f;
    float dg1_0 = 0.0f, dg1_1 = 0.0f, dg1_2 = 0.0f, dg1_3 = 0.0f;
    float du0_0 = 0.0f, du0_1 = 0.0f, du0_2 = 0.0f, du0_3 = 0.0f;
    float du1_0 = 0.0f, du1_1 = 0.0f, du1_2 = 0.0f, du1_3 = 0.0f;
    float eg0_0 = 0.0f, eg0_1 = 0.0f, eg0_2 = 0.0f, eg0_3 = 0.0f;
    float eg1_0 = 0.0f, eg1_1 = 0.0f, eg1_2 = 0.0f, eg1_3 = 0.0f;
    float eu0_0 = 0.0f, eu0_1 = 0.0f, eu0_2 = 0.0f, eu0_3 = 0.0f;
    float eu1_0 = 0.0f, eu1_1 = 0.0f, eu1_2 = 0.0f, eu1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto mma_16 = [&](const __half2 wh_in[8], __half2 sc,
                      uint32_t b0, uint32_t b1,
                      uint32_t b0_hi, uint32_t b1_hi,
                      uint32_t b0_3, uint32_t b1_3,
                      float& d0_0, float& d0_1, float& d0_2, float& d0_3,
                      float& d1_0, float& d1_1, float& d1_2, float& d1_3,
                      float& e0_0, float& e0_1, float& e0_2, float& e0_3,
                      float& e1_0, float& e1_1, float& e1_2, float& e1_3,
                      float& f0_0, float& f0_1, float& f0_2, float& f0_3,
                      float& f1_0, float& f1_1, float& f1_2, float& f1_3) {
        __half2 wh[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh_in[i], sc);
        reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
        reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
        __syncwarp();
        uint32_t a0, a1, a2, a3;
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
    };

    #pragma unroll 1
    for (int sg = kwid; sg < n_sg; sg += 8) {
        const int64_t qoff_g = qb_g + static_cast<int64_t>(sg) * 96 + lane;
        const int64_t qoff_u = qb_u + static_cast<int64_t>(sg) * 96 + lane;
        const uint4 gq0 = eng_ld_cs_u4(W_gu_q3 + qoff_g + 0 * 32);
        const uint4 gq1 = eng_ld_cs_u4(W_gu_q3 + qoff_g + 1 * 32);
        const uint4 gq2 = eng_ld_cs_u4(W_gu_q3 + qoff_g + 2 * 32);
        const uint32_t gsp = eng_ld_cs_u32(W_gu_s3 + sb_g + static_cast<int64_t>(sg) * 32 + lane);
        const uint4 uq0 = eng_ld_cs_u4(W_gu_q3 + qoff_u + 0 * 32);
        const uint4 uq1 = eng_ld_cs_u4(W_gu_q3 + qoff_u + 1 * 32);
        const uint4 uq2 = eng_ld_cs_u4(W_gu_q3 + qoff_u + 2 * 32);
        const uint32_t usp = eng_ld_cs_u32(W_gu_s3 + sb_u + static_cast<int64_t>(sg) * 32 + lane);

        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            {
                int m = lane >> 2, c4 = lane & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                if constexpr (M_TILES >= 2) {
                    int m2 = 8 + m;
                    uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * 1024 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
                if constexpr (M_TILES >= 3) {
                    int m3 = 16 + m;
                    uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m3) * 1024 + sg * 64 + g4 * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                }
            }
            __syncwarp();
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            uint32_t b0_lo2 = 0u, b1_lo2 = 0u, b0_hi2 = 0u, b1_hi2 = 0u;
            uint32_t b0_lo3 = 0u, b1_lo3 = 0u, b0_hi3 = 0u, b1_hi3 = 0u;
            eng_ldmatrix_x2(b0_lo, b1_lo, &s_X[kwid][xb_r][xb_c0]);
            eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0_lo2, b1_lo2, &s_X[kwid][8 + xb_r][xb_c0]);
                eng_ldmatrix_x2(b0_hi2, b1_hi2, &s_X[kwid][8 + xb_r][8 + xb_c0]);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0_lo3, b1_lo3, &s_X[kwid][16 + xb_r][xb_c0]);
                eng_ldmatrix_x2(b0_hi3, b1_hi3, &s_X[kwid][16 + xb_r][8 + xb_c0]);
            }

            uint32_t a0, a1, a2;
            if      (g4 == 0) { a0 = gq0.x; a1 = gq0.y; a2 = gq0.z; }
            else if (g4 == 1) { a0 = gq0.w; a1 = gq1.x; a2 = gq1.y; }
            else if (g4 == 2) { a0 = gq1.z; a1 = gq1.w; a2 = gq2.x; }
            else              { a0 = gq2.y; a1 = gq2.z; a2 = gq2.w; }
            __half2 gsc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((gsp >> (8 * g4)) & 0xFFu)));
            __half2 wh[8];
            eng_unpack16_u3_lut_lo(a0, a1, sLUT, wh);
            mma_16(wh, gsc, b0_lo, b1_lo, b0_lo2, b1_lo2, b0_lo3, b1_lo3, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, dg0_0, dg0_1, dg0_2, dg0_3, dg1_0, dg1_1, dg1_2, dg1_3, eg0_0, eg0_1, eg0_2, eg0_3, eg1_0, eg1_1, eg1_2, eg1_3);
            eng_unpack16_u3_lut_hi(a0, a1, a2, sLUT, wh);
            mma_16(wh, gsc, b0_hi, b1_hi, b0_hi2, b1_hi2, b0_hi3, b1_hi3, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, dg0_0, dg0_1, dg0_2, dg0_3, dg1_0, dg1_1, dg1_2, dg1_3, eg0_0, eg0_1, eg0_2, eg0_3, eg1_0, eg1_1, eg1_2, eg1_3);

            if      (g4 == 0) { a0 = uq0.x; a1 = uq0.y; a2 = uq0.z; }
            else if (g4 == 1) { a0 = uq0.w; a1 = uq1.x; a2 = uq1.y; }
            else if (g4 == 2) { a0 = uq1.z; a1 = uq1.w; a2 = uq2.x; }
            else              { a0 = uq2.y; a1 = uq2.z; a2 = uq2.w; }
            __half2 usc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((usp >> (8 * g4)) & 0xFFu)));
            eng_unpack16_u3_lut_lo(a0, a1, sLUT, wh);
            mma_16(wh, usc, b0_lo, b1_lo, b0_lo2, b1_lo2, b0_lo3, b1_lo3, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, du0_0, du0_1, du0_2, du0_3, du1_0, du1_1, du1_2, du1_3, eu0_0, eu0_1, eu0_2, eu0_3, eu1_0, eu1_1, eu1_2, eu1_3);
            eng_unpack16_u3_lut_hi(a0, a1, a2, sLUT, wh);
            mma_16(wh, usc, b0_hi, b1_hi, b0_hi2, b1_hi2, b0_hi3, b1_hi3, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, du0_0, du0_1, du0_2, du0_3, du1_0, du1_1, du1_2, du1_3, eu0_0, eu0_1, eu0_2, eu0_3, eu1_0, eu1_1, eu1_2, eu1_3);
        }
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_sw_tile = [&](int m_base, int m_cnt,
                             float rg0_0, float rg0_1, float rg0_2, float rg0_3,
                             float rg1_0, float rg1_1, float rg1_2, float rg1_3,
                             float ru0_0, float ru0_1, float ru0_2, float ru0_3,
                             float ru1_0, float ru1_1, float ru1_2, float ru1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = rg0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = rg0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = rg0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = rg0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = rg1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = rg1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = rg1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = rg1_3;
        __syncthreads();
        float g_val = 0.0f;
        if (kwid < m_cnt) {
            const float xsc = X_sc ? X_sc[m_base + kwid] : 1.0f;
            g_val = (s_red[0*256+kwid*32+lane] + s_red[1*256+kwid*32+lane] + s_red[2*256+kwid*32+lane] + s_red[3*256+kwid*32+lane] +
                     s_red[4*256+kwid*32+lane] + s_red[5*256+kwid*32+lane] + s_red[6*256+kwid*32+lane] + s_red[7*256+kwid*32+lane]) * ws2_g * xsc;
        }
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = ru0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = ru0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = ru0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = ru0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = ru1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = ru1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = ru1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = ru1_3;
        __syncthreads();
        if (kwid < m_cnt) {
            const float xsc = X_sc ? X_sc[m_base + kwid] : 1.0f;
            float u_val = (s_red[0*256+kwid*32+lane] + s_red[1*256+kwid*32+lane] + s_red[2*256+kwid*32+lane] + s_red[3*256+kwid*32+lane] +
                           s_red[4*256+kwid*32+lane] + s_red[5*256+kwid*32+lane] + s_red[6*256+kwid*32+lane] + s_red[7*256+kwid*32+lane]) * ws2_u * xsc;
            float y = __bfloat162float(__float2bfloat16_rn(eng_silu(g_val) * u_val));
            float hy = eng_had32_warp(y, lane);
            float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
            if ((lane & 1) == 0) {
                out_had_h2[static_cast<int64_t>(m_base + kwid) * (I >> 1) + n_blk * 16 + (lane >> 1)] = __floats2half2_rn(hy, partner);
            }
        }
    };
    flush_sw_tile(0, min(8, M), g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_sw_tile(8, min(8, M - 8), dg0_0, dg0_1, dg0_2, dg0_3, dg1_0, dg1_1, dg1_2, dg1_3, du0_0, du0_1, du0_2, du0_3, du1_0, du1_1, du1_2, du1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_sw_tile(16, M - 16, eg0_0, eg0_1, eg0_2, eg0_3, eg1_0, eg1_1, eg1_2, eg1_3, eu0_0, eu0_1, eu0_2, eu0_3, eu1_0, eu1_1, eu1_2, eu1_3);
        }
    }
}

static inline void launch_dense_3bit_had32_bf16(
    const __half2* X_had_h2, const uint4* W_q3, const uint32_t* W_s3, __nv_bfloat16* Y,
    int M, int N, int K, int split1, int split2, float ws2_0, float ws2_1, float ws2_2, cudaStream_t stream,
    const float* X_sc = nullptr, float* part3_f32 = nullptr, bool cache_l2 = false,
    const float* W_ws2_blk = nullptr
) {
    const int gx = N / 32;
    if (M >= 2 && M <= 32 && (K % 128 == 0)) {
        if (part3_f32 != nullptr) {
            if (M <= 8)       eng_launch_pdl(dim3(gx, 3), 128, 0, stream, dense_3bit_had32_tc_sk3_part_k<1>, X_had_h2, X_sc, W_q3, W_s3, part3_f32, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 16) eng_launch_pdl(dim3(gx, 3), 128, 0, stream, dense_3bit_had32_tc_sk3_part_k<2>, X_had_h2, X_sc, W_q3, W_s3, part3_f32, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else if (M <= 24) eng_launch_pdl(dim3(gx, 3), 128, 0, stream, dense_3bit_had32_tc_sk3_part_k<3>, X_had_h2, X_sc, W_q3, W_s3, part3_f32, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            else              eng_launch_pdl(dim3(gx, 3), 128, 0, stream, dense_3bit_had32_tc_sk3_part_k<4>, X_had_h2, X_sc, W_q3, W_s3, part3_f32, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
            return;
        }
        const int n_sg = K >> 7;
        if (cache_l2) {
            if ((n_sg & 7) == 0 && gx <= 96) {
                if (M <= 8)       eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 1, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else if (M <= 16) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 2, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else if (M <= 24) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 3, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else              eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 4, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            } else {
                if (M <= 8)       eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 1, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else if (M <= 16) eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 2, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else if (M <= 24) eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 3, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
                else              eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 4, true>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            }
            return;
        }
        if ((n_sg & 7) == 0 && gx <= 96) {
            if (M <= 8)       eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 1>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else if (M <= 16) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 2>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else if (M <= 24) eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 3>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else              eng_launch_pdl(dim3(gx), 256, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<8, 4>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
        } else {
            if (M <= 8)       eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 1>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else if (M <= 16) eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 2>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else if (M <= 24) eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 3>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
            else              eng_launch_pdl(dim3(gx), 128, 0, stream, dense_3bit_had32_tc_splitk_swiz_k<4, 4>, X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
        }
        return;
    }
    if (M <= 1)       dense_3bit_had32_u4_t_k<1> <<<dim3(gx, 1), 128, 0, stream>>>(X_had_h2, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
    else if (M <= 4)  dense_3bit_had32_u4_t_k<4> <<<dim3(gx, 1), 128, 0, stream>>>(X_had_h2, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
    else if (M <= 8)  dense_3bit_had32_u4_t_k<8> <<<dim3(gx, 1), 128, 0, stream>>>(X_had_h2, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
    else if (M <= 12) dense_3bit_had32_u4_t_k<12><<<dim3(gx, 1), 128, 0, stream>>>(X_had_h2, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
    else              dense_3bit_had32_u4_t_k<16><<<dim3(gx, (M + 15) / 16), 128, 0, stream>>>(X_had_h2, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, W_ws2_blk);
}

// Phase 14D-2: 4-Warp-N (128 rows/CTA) 3-Bit Had-32 Blackwell TC GEMM (K=2048, FP32 output -> DSpark lm_head!)
// 27.3 MB @ 32K / 13.6 MB @ 16K / 6.8 MB @ 8K -> -0.055 ms @ 32K, 0 bytes spills!
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES <= 2 ? 6 : 4))
dense_3bit_had32_tc_w4n_f32_k(
    const __half2* __restrict__ X_had_h2, // [M, 1024] pre-scaled Had-32 FP16x2
    const float* __restrict__ X_sc,       // [M] per-token scale
    const uint4* __restrict__ W_q3,       // [N/32, 16, 3, 32] uint4
    const uint32_t* __restrict__ W_s3,    // [N/32, 16, 32] uint32_t
    float* __restrict__ Y_f32,            // [M, N] FP32
    int M, int N, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 4 + wid;
    const int row = n_blk * 32 + lane;
    const bool valid_w = (n_blk * 32 < N);

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];     // 256 B
    __shared__ __half2 s_W[4][32][8]; // 4096 B XOR-swizzled, reused as float s_out[4][8][32]!
    __shared__ __half2 s_X[SX_M][64]; // 2/4/6 KB
    eng_init_lm3_lut_h2(sLUT3, tid);
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int64_t qb = static_cast<int64_t>(n_blk) * 16 * 3 * 32;
    const int64_t sb = static_cast<int64_t>(n_blk) * 16 * 32;

    #pragma unroll 1
    for (int sg = 0; sg < 16; ++sg) {
        uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
        uint32_t sp = 0u;
        if (valid_w) {
            const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
            q0 = eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
            q1 = eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
            q2 = eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
            sp = eng_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);
        }
        for (int idx = tid; idx < SX_M * 16; idx += 128) {
            int m = idx >> 4;
            int g4 = (idx >> 2) & 3;
            int c4 = idx & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
        }
        __syncthreads();

        if (valid_w) {
            #pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u0, u1, u2;
                if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                const __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                const int xoff = g4 * 16;
                {
                    __half2 wh[8];
                    eng_unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                {
                    __half2 wh[8];
                    eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
            }
        }
        __syncthreads();
    }

    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_w = [&](int m_base, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (valid_w && row < N) {
            #pragma unroll
            for (int ml = 0; ml < 8; ++ml) {
                if (ml < m_cnt) {
                    const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                    Y_f32[static_cast<int64_t>(m_base + ml) * N + row] = my_out[ml * 32 + lane] * ws2 * xsc;
                }
            }
        }
        __syncwarp();
    };
    flush_w(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) { if (M > 8)  flush_w(8,  min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); }
    if constexpr (M_TILES >= 3) { if (M > 16) flush_w(16, M - 16,        e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); }
}

static inline void launch_dense_3bit_had32_w4n_f32(
    const __half2* X_had_h2, const float* X_sc, const uint4* W_q3, const uint32_t* W_s3, float* Y_f32,
    int M, int N, float ws2, cudaStream_t stream
) {
    const int gx = (N + 127) / 128;
    if (M <= 8)       dense_3bit_had32_tc_w4n_f32_k<1><<<gx, 128, 0, stream>>>(X_had_h2, X_sc, W_q3, W_s3, Y_f32, M, N, ws2);
    else if (M <= 16) dense_3bit_had32_tc_w4n_f32_k<2><<<gx, 128, 0, stream>>>(X_had_h2, X_sc, W_q3, W_s3, Y_f32, M, N, ws2);
    else              dense_3bit_had32_tc_w4n_f32_k<3><<<gx, 128, 0, stream>>>(X_had_h2, X_sc, W_q3, W_s3, Y_f32, M, N, ws2);
}


// ============================================================================
// GDN (linear_attn) Kernels: TreeWY-Safe Conv1D + Lazy Next-Step Commit + Exact FP32 Delta-Rule + Direct FP8/BF16 Out
// ============================================================================

// Phase 13D: Transposed [4, qkv_dim] w & [3, qkv_dim] conv_state + Vectorized uint2 (4 BF16/thread, 100% coalesced!) + Last-min(pL,3) Lazy Commit!
__device__ __forceinline__ void eng_u2_to_f4(uint2 u, float f[4]) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
}

__device__ __forceinline__ uint2 eng_f4_to_u2(const float f[4]) {
    __nv_bfloat162 b[2];
    b[0] = __floats2bfloat162_rn(f[0], f[1]);
    b[1] = __floats2bfloat162_rn(f[2], f[3]);
    uint2 u;
    memcpy(&u, b, 8);
    return u;
}

__global__ void __launch_bounds__(128, 8)
gdn_conv1d_silu_prefill_k(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ w,            // [4, qkv_dim] transposed coalesced!
    const __nv_bfloat16* __restrict__ conv_state,   // [3, qkv_dim] read-only!
    __nv_bfloat16* __restrict__ qkv_out,
    int M, int qkv_dim, int qkvz_stride
) {
    const int qkv_dim4 = qkv_dim >> 2;
    const int qkvz_stride4 = qkvz_stride >> 2;
    const int c4 = blockIdx.x * 128 + threadIdx.x;
    const int t0 = blockIdx.y * 16;
    if (c4 >= qkv_dim4 || t0 >= M) return;
    const int t_end = min(M, t0 + 16);

    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    float w0[4], w1[4], w2[4], w3[4];
    eng_u2_to_f4(w4[0 * qkv_dim4 + c4], w0);
    eng_u2_to_f4(w4[1 * qkv_dim4 + c4], w1);
    eng_u2_to_f4(w4[2 * qkv_dim4 + c4], w2);
    eng_u2_to_f4(w4[3 * qkv_dim4 + c4], w3);

    const uint2* cs4 = reinterpret_cast<const uint2*>(conv_state);
    const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz);
    uint2* qkv_out4 = reinterpret_cast<uint2*>(qkv_out);

    auto load_hist = [&](int idx, float dst[4]) {
        uint2 u = (idx >= 0) ? qkvz4[static_cast<int64_t>(idx) * qkvz_stride4 + c4]
                             : cs4[(idx + 3) * qkv_dim4 + c4];
        eng_u2_to_f4(u, dst);
    };
    float s0[4], s1[4], s2[4];
    load_hist(t0 - 3, s0);
    load_hist(t0 - 2, s1);
    load_hist(t0 - 1, s2);

    for (int t = t0; t < t_end; ++t) {
        uint2 u_x = qkvz4[static_cast<int64_t>(t) * qkvz_stride4 + c4];
        float fx[4], fy[4];
        eng_u2_to_f4(u_x, fx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y = w0[i] * s0[i] + w1[i] * s1[i] + w2[i] * s2[i] + w3[i] * fx[i];
            fy[i] = eng_silu(y);
            s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = fx[i];
        }
        qkv_out4[static_cast<int64_t>(t) * qkv_dim4 + c4] = eng_f4_to_u2(fy);
    }
}

template <bool QKV_FP8 = false>
__global__ void gdn_conv1d_commit_state_k(
    const __nv_bfloat16* __restrict__ qkvz,
    __nv_bfloat16* __restrict__ conv_state,
    int M, int qkv_dim, int qkvz_stride
) {
    const int qkv_dim4 = qkv_dim >> 2;
    const int qkvz_stride4 = qkvz_stride >> 2;
    const int c4 = blockIdx.x * 128 + threadIdx.x;
    if (c4 >= qkv_dim4 || M < 3) return;
    uint2* cs4 = reinterpret_cast<uint2*>(conv_state);
    float f0[4], f1[4], f2[4];
    if constexpr (QKV_FP8) {
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(qkvz);
        auto dec4 = [](uint32_t w, float out[4]) {
            const float2 a = eng_decode_fp8x2_f2(uint16_t(w & 0xFFFFu));
            const float2 b = eng_decode_fp8x2_f2(uint16_t(w >> 16));
            out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        };
        dec4(q4[static_cast<int64_t>(M - 3) * qkvz_stride4 + c4], f0);
        dec4(q4[static_cast<int64_t>(M - 2) * qkvz_stride4 + c4], f1);
        dec4(q4[static_cast<int64_t>(M - 1) * qkvz_stride4 + c4], f2);
    } else {
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz);
        eng_u2_to_f4(qkvz4[static_cast<int64_t>(M - 3) * qkvz_stride4 + c4], f0);
        eng_u2_to_f4(qkvz4[static_cast<int64_t>(M - 2) * qkvz_stride4 + c4], f1);
        eng_u2_to_f4(qkvz4[static_cast<int64_t>(M - 1) * qkvz_stride4 + c4], f2);
    }
    cs4[0 * qkv_dim4 + c4] = eng_f4_to_u2(f0);
    cs4[1 * qkv_dim4 + c4] = eng_f4_to_u2(f1);
    cs4[2 * qkv_dim4 + c4] = eng_f4_to_u2(f2);
}

__global__ void gdn_conv1d_silu_rollback_k(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ w,        // [4, qkv_dim] transposed coalesced!
    __nv_bfloat16* __restrict__ conv_state,     // [3, qkv_dim] transposed coalesced!
    __nv_bfloat16* __restrict__ qkv_out,
    __nv_bfloat16* __restrict__ conv_stash_all, // [2, 30, ENG_MAX_SPEC_M, qkv_dim] (double-buffered by parity!)
    int64_t conv_buf_stride,                    // 30 * ENG_MAX_SPEC_M * qkv_dim
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending, // nullptr in prefill; else GPU-resident lazy commit descriptor!
    const int32_t* __restrict__ d_pending_path,
    const int32_t* __restrict__ d_tree_parent,  // nullptr in prefill; arbitrary tree parent[M] in decode/TreeWY/DDTree!
    int M, int qkv_dim, int qkvz_stride, int commit_direct
) {
    const int qkv_dim4 = qkv_dim >> 2;
    const int qkvz_stride4 = qkvz_stride >> 2;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= qkv_dim4) {
        ENG_PDL_TRIGGER();
        return;
    }
    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    float w0[4], w1[4], w2[4], w3[4];
    eng_u2_to_f4(w4[0 * qkv_dim4 + c4], w0);
    eng_u2_to_f4(w4[1 * qkv_dim4 + c4], w1);
    eng_u2_to_f4(w4[2 * qkv_dim4 + c4], w2);
    eng_u2_to_f4(w4[3 * qkv_dim4 + c4], w3);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    uint2* cs4 = reinterpret_cast<uint2*>(conv_state);
    const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz);
    uint2* qkv_out4 = reinterpret_cast<uint2*>(qkv_out);

    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = d_pending ? d_pending->L : 0;
    const int pUseP  = d_pending ? d_pending->use_path : 0;
    const int64_t layer_off4 = static_cast<int64_t>(gdn_idx) * ENG_MAX_SPEC_M * qkv_dim4;
    const int64_t buf_stride4 = conv_buf_stride >> 2;

    uint2 cs0_u, cs1_u, cs2_u;
    // Lazy Next-Step GDN Conv1D Commit Prologue: reads ONLY last min(pL, 3) stash tokens (skips conv_state read when pL >= 3!)
    if (pL > 0 && conv_stash_all) {
        const uint2* prev_st4 = reinterpret_cast<const uint2*>(conv_stash_all) + static_cast<int64_t>(parity ^ 1) * buf_stride4 + layer_off4;
        if (pL >= 3) {
            int pt0 = pUseP ? d_pending_path[pL - 3] : (pL - 3);
            int pt1 = pUseP ? d_pending_path[pL - 2] : (pL - 2);
            int pt2 = pUseP ? d_pending_path[pL - 1] : (pL - 1);
            cs0_u = prev_st4[static_cast<int64_t>(pt0) * qkv_dim4 + c4];
            cs1_u = prev_st4[static_cast<int64_t>(pt1) * qkv_dim4 + c4];
            cs2_u = prev_st4[static_cast<int64_t>(pt2) * qkv_dim4 + c4];
        } else if (pL == 2) {
            int pt0 = pUseP ? d_pending_path[0] : 0;
            int pt1 = pUseP ? d_pending_path[1] : 1;
            cs0_u = cs4[2 * qkv_dim4 + c4];
            cs1_u = prev_st4[static_cast<int64_t>(pt0) * qkv_dim4 + c4];
            cs2_u = prev_st4[static_cast<int64_t>(pt1) * qkv_dim4 + c4];
        } else { // pL == 1
            int pt0 = pUseP ? d_pending_path[0] : 0;
            cs0_u = cs4[1 * qkv_dim4 + c4];
            cs1_u = cs4[2 * qkv_dim4 + c4];
            cs2_u = prev_st4[static_cast<int64_t>(pt0) * qkv_dim4 + c4];
        }
        cs4[0 * qkv_dim4 + c4] = cs0_u;
        cs4[1 * qkv_dim4 + c4] = cs1_u;
        cs4[2 * qkv_dim4 + c4] = cs2_u;
    } else {
        cs0_u = cs4[0 * qkv_dim4 + c4];
        cs1_u = cs4[1 * qkv_dim4 + c4];
        cs2_u = cs4[2 * qkv_dim4 + c4];
    }

    uint2* conv_stash4 = conv_stash_all ? (reinterpret_cast<uint2*>(conv_stash_all) + static_cast<int64_t>(parity) * buf_stride4 + layer_off4) : nullptr;
    float s0[4], s1[4], s2[4];
    eng_u2_to_f4(cs0_u, s0);
    eng_u2_to_f4(cs1_u, s1);
    eng_u2_to_f4(cs2_u, s2);

    if (d_tree_parent && M <= ENG_MAX_TREE_M) {
        // SMEM history (0 B register spills! Supports blockDim.x == 32 -> 16 KB SMEM, M <= 64!)
        __shared__ uint2 s_xhist[ENG_MAX_TREE_M][32];
        for (int t = 0; t < M; ++t) {
            int p1 = d_tree_parent[t];
            int p2 = (p1 >= 0) ? d_tree_parent[p1] : -2;
            int p3 = (p2 >= 0) ? d_tree_parent[p2] : -3;
            uint2 u_cs2 = (p1 >= 0) ? s_xhist[p1][threadIdx.x] : cs2_u;
            uint2 u_cs1 = (p2 >= 0) ? s_xhist[p2][threadIdx.x] : ((p1 == -1) ? cs1_u : cs2_u);
            uint2 u_cs0 = (p3 >= 0) ? s_xhist[p3][threadIdx.x] : ((p1 == -1) ? cs0_u : ((p2 == -1) ? cs1_u : cs2_u));
            uint2 u_x   = qkvz4[static_cast<int64_t>(t) * qkvz_stride4 + c4];
            if (!commit_direct && conv_stash4) conv_stash4[static_cast<int64_t>(t) * qkv_dim4 + c4] = u_x;
            s_xhist[t][threadIdx.x] = u_x;
            float f0[4], f1[4], f2[4], fx[4], fy[4];
            eng_u2_to_f4(u_cs0, f0);
            eng_u2_to_f4(u_cs1, f1);
            eng_u2_to_f4(u_cs2, f2);
            eng_u2_to_f4(u_x,   fx);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = w0[i] * f0[i] + w1[i] * f1[i] + w2[i] * f2[i] + w3[i] * fx[i];
                fy[i] = eng_silu(y);
                s0[i] = f1[i]; s1[i] = f2[i]; s2[i] = fx[i];
            }
            qkv_out4[static_cast<int64_t>(t) * qkv_dim4 + c4] = eng_f4_to_u2(fy);
        }
    } else {
        for (int t = 0; t < M; ++t) {
            uint2 u_x = qkvz4[static_cast<int64_t>(t) * qkvz_stride4 + c4];
            if (!commit_direct && conv_stash4) conv_stash4[static_cast<int64_t>(t) * qkv_dim4 + c4] = u_x;
            float fx[4], fy[4];
            eng_u2_to_f4(u_x, fx);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = w0[i] * s0[i] + w1[i] * s1[i] + w2[i] * s2[i] + w3[i] * fx[i];
                fy[i] = eng_silu(y);
                s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = fx[i];
            }
            qkv_out4[static_cast<int64_t>(t) * qkv_dim4 + c4] = eng_f4_to_u2(fy);
        }
    }
    if (commit_direct) {
        cs4[0 * qkv_dim4 + c4] = eng_f4_to_u2(s0);
        cs4[1 * qkv_dim4 + c4] = eng_f4_to_u2(s1);
        cs4[2 * qkv_dim4 + c4] = eng_f4_to_u2(s2);
    }
}

__global__ void gdn_conv1d_commit_all30_k(
    __nv_bfloat16* __restrict__ all_conv_state, // [30, 3, qkv_dim]
    const __nv_bfloat16* __restrict__ all_stash,
    const int32_t* __restrict__ d_commit_path, // nullptr -> linear [0..L-1]; else path[0..L-1]
    int qkv_dim, int L
) {
    const int layer = blockIdx.y;
    const int qkv_dim4 = qkv_dim >> 2;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer >= c_num_gdn_slots || c4 >= qkv_dim4 || L <= 0) return;
    uint2* cs4 = reinterpret_cast<uint2*>(all_conv_state) + static_cast<int64_t>(layer) * 3 * qkv_dim4;
    const uint2* st4 = reinterpret_cast<const uint2*>(all_stash) + static_cast<int64_t>(layer) * ENG_MAX_SPEC_M * qkv_dim4;
    uint2 s0, s1, s2;
    if (L >= 3) {
        int t0 = d_commit_path ? d_commit_path[L - 3] : (L - 3);
        int t1 = d_commit_path ? d_commit_path[L - 2] : (L - 2);
        int t2 = d_commit_path ? d_commit_path[L - 1] : (L - 1);
        s0 = st4[static_cast<int64_t>(t0) * qkv_dim4 + c4];
        s1 = st4[static_cast<int64_t>(t1) * qkv_dim4 + c4];
        s2 = st4[static_cast<int64_t>(t2) * qkv_dim4 + c4];
    } else if (L == 2) {
        int t0 = d_commit_path ? d_commit_path[0] : 0;
        int t1 = d_commit_path ? d_commit_path[1] : 1;
        s0 = cs4[2 * qkv_dim4 + c4];
        s1 = st4[static_cast<int64_t>(t0) * qkv_dim4 + c4];
        s2 = st4[static_cast<int64_t>(t1) * qkv_dim4 + c4];
    } else {
        int t0 = d_commit_path ? d_commit_path[0] : 0;
        s0 = cs4[1 * qkv_dim4 + c4];
        s1 = cs4[2 * qkv_dim4 + c4];
        s2 = st4[static_cast<int64_t>(t0) * qkv_dim4 + c4];
    }
    cs4[0 * qkv_dim4 + c4] = s0;
    cs4[1 * qkv_dim4 + c4] = s1;
    cs4[2 * qkv_dim4 + c4] = s2;
}


template <bool TREE_CAPABLE, int M_MAX = ENG_MAX_SPEC_M, bool STATE_FP16 = false>
// Wave 7: tighter SMEM for the 9..16 token decode window (16*128*2 floats vs 32*128*2)
// enables 4 CTAs/SM. Bit-exact: M_MAX only sizes SMEM; nc = min(M_MAX, M) is unchanged.
__global__ void __launch_bounds__(256, (M_MAX <= 8 ? 3 : (M_MAX <= 16 ? 4 : 2)))
gdn_forward_exact_t_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    float* __restrict__ stash_k_all,     // [2, 30, ENG_MAX_SPEC_M, HK, 128] (2x smaller!)
    float* __restrict__ stash_vt_all,    // [2, 30, ENG_MAX_SPEC_M, HV, 128]
    float* __restrict__ stash_dec_all,   // [2, 30, ENG_MAX_SPEC_M, HV]
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    const int32_t* __restrict__ d_pending_path,
    __half* __restrict__ tree_snap,              // [8, HV, 128, 128] L2-resident Block-Scaled FP16 fork state buffer (8 MiB @ TP=1!)
    const int32_t* __restrict__ d_tree_parent,
    const int32_t* __restrict__ d_tree_fork_slot, // [M]: -1 if not a fork parent, else 0..7
    int M, int HK, int HV, int commit_direct, int ba_stride = 24,
    __half* __restrict__ state_f16 = nullptr,
    float* __restrict__ state_scales_f16 = nullptr,
    __nv_bfloat16* __restrict__ stash_k_bf16_all = nullptr,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all = nullptr,
    float* __restrict__ tree_snap_s = nullptr,   // [8, HV, 128] per-V-row FP32 scale for tree_snap (128 KiB @ TP=1!)
    int8_t* __restrict__ state_i8 = nullptr      // Optional per-row scaled INT8 SSM state (--gdn-state-int8)
) {
    const int i_v = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i_h = i_hv >> 1;
    const int v_base = i_v * ENG_GDN_BV;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const float scale = 1.0f / sqrtf(128.0f);

    const int64_t row_off_base = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
    const int64_t head_row_off = row_off_base * ENG_GDN_K;
    const int64_t snap_stride  = static_cast<int64_t>(HV) * ENG_GDN_V * ENG_GDN_K;
    float* s_base = state + head_row_off;
    __half* s_base_f16 = state_f16 ? (state_f16 + head_row_off) : nullptr;
    int8_t* s_base_i8  = state_i8  ? (state_i8  + head_row_off) : nullptr;
    float4 h_reg[ENG_GDN_RPW];
    auto store_state_regs = [&]() {
        if constexpr (STATE_FP16) {
            if (s_base_i8) {
                #pragma unroll
                for (int r = 0; r < ENG_GDN_RPW; ++r) {
                    const float4 h = h_reg[r];
                    float am = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-12f);
                    const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint32_t pk = eng_pack_i8x4(h.x, h.y, h.z, h.w, inv);
                    eng_st_cs_u32(reinterpret_cast<uint32_t*>(s_base_i8 + r * ENG_GDN_K) + lane, pk);
                    if (lane == 0) state_scales_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
                }
            } else {
                #pragma unroll
                for (int r = 0; r < ENG_GDN_RPW; ++r) {
                    const float4 h = h_reg[r];
                    float am = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    const float sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                    const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                    __half2 h2_0 = __floats2half2_rn(h.x * inv, h.y * inv);
                    __half2 h2_1 = __floats2half2_rn(h.z * inv, h.w * inv);
                    uint2 pk;
                    memcpy(&pk.x, &h2_0, 4);
                    memcpy(&pk.y, &h2_1, 4);
                    eng_st_cs_u2(reinterpret_cast<uint2*>(s_base_f16 + r * ENG_GDN_K) + lane, pk);
                    if (lane == 0) state_scales_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                eng_st_cs_f4(reinterpret_cast<float4*>(s_base + r * ENG_GDN_K) + lane, h_reg[r]);
            }
        }
    };
    if constexpr (STATE_FP16) {
        if (s_base_i8) {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float rsc = state_scales_f16[row_off_base + r];
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(s_base_i8 + r * ENG_GDN_K) + lane);
                h_reg[r] = eng_unpack_i8x4(u, rsc);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float rsc = state_scales_f16[row_off_base + r];
                const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(s_base_f16 + r * ENG_GDN_K) + lane);
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
                h_reg[r] = make_float4(f0.x * rsc, f0.y * rsc, f1.x * rsc, f1.y * rsc);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) {
            h_reg[r] = eng_ld_cs_f4(reinterpret_cast<const float4*>(s_base + r * ENG_GDN_K) + lane);
        }
    }

    const float nA = neg_A[i_hv];
    const float bias = __bfloat162float(dt_bias[i_hv]);
    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = d_pending ? d_pending->L : 0;
    const int pUseP  = d_pending ? d_pending->use_path : 0;
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    float* stash_k   = stash_k_all   ? (stash_k_all   + static_cast<int64_t>(parity) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
    float* stash_vt  = stash_vt_all  ? (stash_vt_all  + static_cast<int64_t>(parity) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
    float* stash_dec = stash_dec_all ? (stash_dec_all + static_cast<int64_t>(parity) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;
    __nv_bfloat16* stash_k_b  = stash_k_bf16_all  ? (stash_k_bf16_all  + static_cast<int64_t>(parity) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
    __nv_bfloat16* stash_vt_b = stash_vt_bf16_all ? (stash_vt_bf16_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    // Phase 13D/14A + Prefill-Turbo: Zero-Barrier Fast Path — handles linear (!TREE_CAPABLE, arbitrary prefill M in M_MAX chunks!)
    // AND arbitrary-depth linear branch chains (eval_branch_chain, M <= M_MAX) with ZERO tree_snap DRAM traffic!
    if (M <= M_MAX || !TREE_CAPABLE) {
        __shared__ alignas(16) float s_q[M_MAX][ENG_GDN_K];
        __shared__ alignas(16) float s_k[M_MAX][ENG_GDN_K];
        __shared__ alignas(16) float s_v[M_MAX][ENG_GDN_BV];
        __shared__ float s_dec[M_MAX];
        __shared__ float s_beta[M_MAX];
        __shared__ float s_osq[M_MAX][8];
        __shared__ uint32_t s_chmask[M_MAX + 1]; // [0..M_MAX-1] children attached to node t (spine OR sub-branch!); [M_MAX] attached to root -1
        __shared__ uint32_t s_inact_mask;        // bitmask of inactive padding nodes (par < -1)
        __shared__ int32_t  s_fast_spine;        // >0 => fast zero-DRAM register-DFS path valid; 0 => fallback to general tree_snap

        if constexpr (TREE_CAPABLE) {
            if (tid == 0) {
                for (int i = 0; i <= M_MAX; ++i) s_chmask[i] = 0u;
                uint32_t inact = 0u;
                if (!d_tree_parent) {
                    s_fast_spine = M;
                } else {
                    int sp = 0;
                    for (int t = 0; t < M; ++t) {
                        if (d_tree_parent[t] == t - 1) sp = t + 1;
                        else break;
                    }
                    bool ok = (sp > 0);
                    for (int b = sp; b < M; ++b) {
                        int par = d_tree_parent[b];
                        if (par < -1) {
                            inact |= (1u << b);
                        } else if (par == -1) {
                            s_chmask[M_MAX] |= (1u << b);
                        } else if (par >= 0 && par < b) {
                            s_chmask[par] |= (1u << b);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    // Verify off-spine multi-fork stack depth <= 2 (handles unlimited spine forks + 2 nested sub-fork levels + arbitrary chains!)
                    if (ok) {
                        auto check_sub = [&](uint32_t root_mask) -> bool {
                            while (root_mask) {
                                int cur = __ffs(root_mask) - 1;
                                root_mask &= (root_mask - 1u);
                                uint32_t st0 = 0u, st1 = 0u;
                                int top = 0;
                                while (cur >= 0) {
                                    uint32_t sub = s_chmask[cur];
                                    if (sub != 0u) {
                                        int nxt = __ffs(sub) - 1;
                                        sub &= (sub - 1u);
                                        if (sub != 0u) {
                                            if (top >= 2) return false;
                                            if (top == 0) st0 = sub;
                                            else          st1 = sub;
                                            ++top;
                                        }
                                        cur = nxt;
                                    } else if (top > 0) {
                                        --top;
                                        uint32_t rem = (top == 0) ? st0 : st1;
                                        int nxt = __ffs(rem) - 1;
                                        rem &= (rem - 1u);
                                        if (rem != 0u) {
                                            if (top == 0) st0 = rem;
                                            else          st1 = rem;
                                            ++top;
                                        }
                                        cur = nxt;
                                    } else {
                                        cur = -1;
                                    }
                                }
                            }
                            return true;
                        };
                        if (!check_sub(s_chmask[M_MAX])) ok = false;
                        for (int s = 0; ok && s < sp; ++s) {
                            if (!check_sub(s_chmask[s])) ok = false;
                        }
                    }
                    s_fast_spine = ok ? sp : 0;
                }
                s_inact_mask = inact;
            }
            __syncthreads();
        }
        const int spine_len_0 = TREE_CAPABLE ? s_fast_spine : M;
        if (spine_len_0 > 0) {
            // Direct-L2 Lazy Commit Prologue (runs ONCE before chunk loop; ZERO inner barriers!)
            if (pL > 0 && (STATE_FP16 ? (stash_k_bf16_all != nullptr) : (stash_k_all != nullptr))) {
                const int prev_p = parity ^ 1;
                const float* prev_sk   = stash_k_all   ? (stash_k_all   + static_cast<int64_t>(prev_p) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
                const float* prev_svt  = stash_vt_all  ? (stash_vt_all  + static_cast<int64_t>(prev_p) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
                const float* prev_sdec = stash_dec_all + static_cast<int64_t>(prev_p) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride;
                const __nv_bfloat16* prev_skb  = stash_k_bf16_all  ? (stash_k_bf16_all  + static_cast<int64_t>(prev_p) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
                const __nv_bfloat16* prev_svtb = stash_vt_bf16_all ? (stash_vt_bf16_all + static_cast<int64_t>(prev_p) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    float4 k4;
                    if constexpr (STATE_FP16) {
                        const uint2 pk = reinterpret_cast<const uint2*>(prev_skb + st_k * ENG_GDN_K)[lane];
                        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&pk);
                        float2 f0 = __bfloat1622float2(kb[0]), f1 = __bfloat1622float2(kb[1]);
                        k4 = make_float4(f0.x, f0.y, f1.x, f1.y);
                    } else {
                        k4 = reinterpret_cast<const float4*>(prev_sk + st_k * ENG_GDN_K)[lane];
                    }
                    #pragma unroll
                    for (int r = 0; r < ENG_GDN_RPW; ++r) {
                        float vt;
                        if constexpr (STATE_FP16) {
                            vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_base + wid * ENG_GDN_RPW + r]);
                        } else {
                            vt = prev_svt[st_v * ENG_GDN_V + v_base + wid * ENG_GDN_RPW + r];
                        }
                        float4 h = h_reg[r];
                        h.x = fmaf(vt, k4.x, h.x * dec); h.y = fmaf(vt, k4.y, h.y * dec);
                        h.z = fmaf(vt, k4.z, h.z * dec); h.w = fmaf(vt, k4.w, h.w * dec);
                        h_reg[r] = h;
                    }
                }
                store_state_regs();
            }

            static_assert(ENG_GDN_RPW == 2, "GDN warp output assumes 2 rows/warp");
            auto eval_branch_chain = [&](int b_root) {
                float4 hb[ENG_GDN_RPW];
                float4 hb_st0[ENG_GDN_RPW];
                float4 hb_st1[ENG_GDN_RPW];
                uint32_t m_st0 = 0u, m_st1 = 0u;
                int stk_top = 0;
                #pragma unroll
                for (int r = 0; r < ENG_GDN_RPW; ++r) hb[r] = h_reg[r]; // Register copy -> does NOT mutate spine h_reg[r]!
                int cur = b_root;
                while (cur >= 0) {
                    const float dec = s_dec[cur], beta = s_beta[cur];
                    const float4 k4 = reinterpret_cast<const float4*>(s_k[cur])[lane];
                    const float4 q4 = reinterpret_cast<const float4*>(s_q[cur])[lane];
                    float wsq = 0.0f;
                    __nv_bfloat16 ob_r[ENG_GDN_RPW];
                    float vt_r[ENG_GDN_RPW];
                    #pragma unroll
                    for (int r = 0; r < ENG_GDN_RPW; ++r) {
                        float4 h = hb[r];
                        h.x *= dec; h.y *= dec; h.z *= dec; h.w *= dec;
                        float hk = eng_warp_sum(h.x * k4.x + h.y * k4.y + h.z * k4.z + h.w * k4.w);
                        float vt = (s_v[cur][wid * ENG_GDN_RPW + r] - hk) * beta;
                        h.x = fmaf(vt, k4.x, h.x); h.y = fmaf(vt, k4.y, h.y);
                        h.z = fmaf(vt, k4.z, h.z); h.w = fmaf(vt, k4.w, h.w);
                        hb[r] = h;
                        float ov = eng_warp_sum(h.x * q4.x + h.y * q4.y + h.z * q4.z + h.w * q4.w);
                        vt_r[r] = vt;
                        ob_r[r] = __float2bfloat16_rn(ov);
                        if (lane == 0) {
                            float of = __bfloat162float(ob_r[r]);
                            wsq = fmaf(of, of, wsq);
                        }
                    }
                    if (lane == 0) {
                        const int64_t vt_off = (static_cast<int64_t>(cur) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
                        *reinterpret_cast<__nv_bfloat162*>(out + vt_off) = __nv_bfloat162{ob_r[0], ob_r[1]};
                        if (!commit_direct) {
                            if constexpr (STATE_FP16) {
                                if (stash_vt_b) *reinterpret_cast<__nv_bfloat162*>(stash_vt_b + vt_off) = __floats2bfloat162_rn(vt_r[0], vt_r[1]);
                            } else {
                                if (stash_vt) *reinterpret_cast<float2*>(stash_vt + vt_off) = make_float2(vt_r[0], vt_r[1]);
                            }
                        }
                        s_osq[cur][wid] = wsq;
                    }
                    uint32_t sub = s_chmask[cur];
                    if (sub != 0u) {
                        const int nxt = __ffs(sub) - 1;
                        sub &= (sub - 1u);
                        if (sub != 0u) {
                            if (stk_top == 0) {
                                m_st0 = sub;
                                #pragma unroll
                                for (int r = 0; r < ENG_GDN_RPW; ++r) hb_st0[r] = hb[r];
                            } else {
                                m_st1 = sub;
                                #pragma unroll
                                for (int r = 0; r < ENG_GDN_RPW; ++r) hb_st1[r] = hb[r];
                            }
                            ++stk_top;
                        }
                        cur = nxt;
                    } else if (stk_top > 0) {
                        --stk_top;
                        uint32_t rem = (stk_top == 0) ? m_st0 : m_st1;
                        const int nxt = __ffs(rem) - 1;
                        rem &= (rem - 1u);
                        #pragma unroll
                        for (int r = 0; r < ENG_GDN_RPW; ++r) hb[r] = (stk_top == 0) ? hb_st0[r] : hb_st1[r];
                        if (rem != 0u) {
                            if (stk_top == 0) m_st0 = rem;
                            else              m_st1 = rem;
                            ++stk_top;
                        }
                        cur = nxt;
                    } else {
                        cur = -1;
                    }
                }
            };

            for (int t_chunk = 0; t_chunk < M; t_chunk += M_MAX) {
                const int nc = min(M_MAX, M - t_chunk);
                const int spine_len = TREE_CAPABLE ? spine_len_0 : nc;
                // 1. 8 warps normalize all nc tokens in parallel (vectorized uint2 -> ZERO inner barriers!)
                for (int tl = wid; tl < nc; tl += 8) {
                    const int tg = t_chunk + tl;
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tg) * qkv_stride;
                    const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
                    const uint2 kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * ENG_GDN_K)[lane];
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                    float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                    float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                    float iq = rsqrtf(qsq + 1e-6f) * scale;
                    float ik = rsqrtf(ksq + 1e-6f);
                    float4 q4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                    float4 k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
                    reinterpret_cast<float4*>(s_q[tl])[lane] = q4;
                    reinterpret_cast<float4*>(s_k[tl])[lane] = k4;
                    if (lane < ENG_GDN_BV) s_v[tl][lane] = __bfloat162float(pq[2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + v_base + lane]);
                    if (lane == 0) {
                        float bv = ba_f32[tg * ba_stride + i_hv];
                        float av = ba_f32[tg * ba_stride + HV + i_hv];
                        float x = av + bias;
                        float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                        float dc = expf(nA * sp);
                        s_dec[tl] = dc;
                        s_beta[tl] = 1.0f / (1.0f + expf(-bv));
                        if (!commit_direct && i_v == 0 && stash_dec) stash_dec[tg * HV + i_hv] = dc;
                    }
                    if (!commit_direct && i_v == 0 && (i_hv & 1) == 0) {
                        if constexpr (STATE_FP16) {
                            if (stash_k_b) {
                                __nv_bfloat162 b0 = __floats2bfloat162_rn(k4.x, k4.y);
                                __nv_bfloat162 b1 = __floats2bfloat162_rn(k4.z, k4.w);
                                uint2 pk; memcpy(&pk.x, &b0, 4); memcpy(&pk.y, &b1, 4);
                                reinterpret_cast<uint2*>(stash_k_b + static_cast<int64_t>(tg * HK + i_h) * ENG_GDN_K)[lane] = pk;
                            }
                        } else {
                            if (stash_k) reinterpret_cast<float4*>(stash_k + static_cast<int64_t>(tg * HK + i_h) * ENG_GDN_K)[lane] = k4;
                        }
                    }
                }
                __syncthreads();

                if constexpr (TREE_CAPABLE) {
                    uint32_t imask = s_inact_mask;
                    while (imask) {
                        const int b_inact = __ffs(imask) - 1;
                        imask &= (imask - 1u);
                        if (lane == 0) {
                            const int64_t vt_off = (static_cast<int64_t>(b_inact) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
                            *reinterpret_cast<uint32_t*>(out + vt_off) = 0u;
                            s_osq[b_inact][wid] = 0.0f;
                        }
                    }
                    uint32_t rmask = s_chmask[M_MAX];
                    while (rmask) {
                        int b = __ffs(rmask) - 1;
                        rmask &= (rmask - 1u);
                        eval_branch_chain(b);
                    }
                }

                // 2. ZERO-BARRIER M-LOOP (keeps h_reg resident across ALL 512 prefill tokens!)
                for (int tl = 0; tl < spine_len; ++tl) {
                    const int tg = t_chunk + tl;
                    const float dec = s_dec[tl], beta = s_beta[tl];
                    const float4 k4 = reinterpret_cast<const float4*>(s_k[tl])[lane];
                    const float4 q4 = reinterpret_cast<const float4*>(s_q[tl])[lane];
                    float wsq = 0.0f;
                    __nv_bfloat16 ob_r[ENG_GDN_RPW];
                    float vt_r[ENG_GDN_RPW];
                    #pragma unroll
                    for (int r = 0; r < ENG_GDN_RPW; ++r) {
                        float4 h = h_reg[r];
                        h.x *= dec; h.y *= dec; h.z *= dec; h.w *= dec;
                        float hk = eng_warp_sum(h.x * k4.x + h.y * k4.y + h.z * k4.z + h.w * k4.w);
                        float vt = (s_v[tl][wid * ENG_GDN_RPW + r] - hk) * beta;
                        h.x = fmaf(vt, k4.x, h.x); h.y = fmaf(vt, k4.y, h.y);
                        h.z = fmaf(vt, k4.z, h.z); h.w = fmaf(vt, k4.w, h.w);
                        h_reg[r] = h;
                        float ov = eng_warp_sum(h.x * q4.x + h.y * q4.y + h.z * q4.z + h.w * q4.w);
                        vt_r[r] = vt;
                        ob_r[r] = __float2bfloat16_rn(ov);
                        if (lane == 0) {
                            float of = __bfloat162float(ob_r[r]);
                            wsq = fmaf(of, of, wsq);
                        }
                    }
                    if (lane == 0) {
                        const int64_t vt_off = (static_cast<int64_t>(tg) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
                        *reinterpret_cast<__nv_bfloat162*>(out + vt_off) = __nv_bfloat162{ob_r[0], ob_r[1]};
                        if (!commit_direct) {
                            if constexpr (STATE_FP16) {
                                if (stash_vt_b) *reinterpret_cast<__nv_bfloat162*>(stash_vt_b + vt_off) = __floats2bfloat162_rn(vt_r[0], vt_r[1]);
                            } else {
                                if (stash_vt) *reinterpret_cast<float2*>(stash_vt + vt_off) = make_float2(vt_r[0], vt_r[1]);
                            }
                        }
                        s_osq[tl][wid] = wsq;
                    }
                    if constexpr (TREE_CAPABLE) {
                        uint32_t cmask = s_chmask[tl];
                        while (cmask) {
                            int b = __ffs(cmask) - 1;
                            cmask &= (cmask - 1u);
                            eval_branch_chain(b);
                        }
                    }
                }
                __syncthreads();
                if (tid < nc) {
                    sum_sq[(static_cast<int64_t>(t_chunk + tid) * HV + i_hv) * ENG_GDN_NV + i_v] =
                        (s_osq[tid][0] + s_osq[tid][1] + s_osq[tid][2] + s_osq[tid][3]) +
                        (s_osq[tid][4] + s_osq[tid][5] + s_osq[tid][6] + s_osq[tid][7]);
                }
                if (t_chunk + M_MAX < M) __syncthreads();
            }
            if (commit_direct) {
                store_state_regs();
            }
            return;
        }
    }

    __shared__ float s_q[2][ENG_GDN_K], s_k[2][ENG_GDN_K], s_v[2][ENG_GDN_BV];
    __shared__ float s_osq[8];
    __shared__ float s_dec[2], s_beta[2];

    // Milestone 7 Lazy Next-Step GDN SSM Commit Prologue (General Forking-Tree / Prefill fallback path)
    if (pL > 0 && (STATE_FP16 ? (stash_k_bf16_all != nullptr) : (stash_k_all != nullptr))) {
        const int prev_p = parity ^ 1;
        const float* prev_sk   = stash_k_all   ? (stash_k_all   + static_cast<int64_t>(prev_p) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
        const float* prev_svt  = stash_vt_all  ? (stash_vt_all  + static_cast<int64_t>(prev_p) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
        const float* prev_sdec = stash_dec_all + static_cast<int64_t>(prev_p) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride;
        const __nv_bfloat16* prev_skb  = stash_k_bf16_all  ? (stash_k_bf16_all  + static_cast<int64_t>(prev_p) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
        const __nv_bfloat16* prev_svtb = stash_vt_bf16_all ? (stash_vt_bf16_all + static_cast<int64_t>(prev_p) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
        for (int step = 0; step < pL; ++step) {
            const int pt = pUseP ? d_pending_path[step] : step;
            const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
            const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
            if (tid < ENG_GDN_K) {
                if constexpr (STATE_FP16) s_k[0][tid] = __bfloat162float(prev_skb[st_k * ENG_GDN_K + tid]);
                else                      s_k[0][tid] = prev_sk[st_k * ENG_GDN_K + tid];
            }
            if (tid < ENG_GDN_BV) {
                if constexpr (STATE_FP16) s_v[0][tid] = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_base + tid]);
                else                      s_v[0][tid] = prev_svt[st_v * ENG_GDN_V + v_base + tid];
            }
            if (tid == 0) s_dec[0] = prev_sdec[st_v];
            __syncthreads();
            const float dec = s_dec[0];
            const float4 k4 = reinterpret_cast<const float4*>(s_k[0])[lane];
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                float vt = s_v[0][wid * ENG_GDN_RPW + r];
                float4 h = h_reg[r];
                h.x = fmaf(vt, k4.x, h.x * dec); h.y = fmaf(vt, k4.y, h.y * dec);
                h.z = fmaf(vt, k4.z, h.z * dec); h.w = fmaf(vt, k4.w, h.w * dec);
                h_reg[r] = h;
            }
            __syncthreads();
        }
        store_state_regs();
    }

    for (int t = 0; t < M; ++t) {
        const int b = t & 1;
        if constexpr (TREE_CAPABLE) {
            if (d_tree_parent && d_tree_fork_slot && tree_snap && tree_snap_s && t > 0) {
                int par = d_tree_parent[t];
                if (par >= 0 && par != t - 1) {
                    int fs = d_tree_fork_slot[par];
                    if (fs >= 0 && fs < ENG_MAX_TREE_FORK_SLOTS) {
                        if constexpr (!STATE_FP16) {
                            const float* sp_f32 = reinterpret_cast<const float*>(tree_snap) + static_cast<int64_t>(fs) * snap_stride + head_row_off;
                            #pragma unroll
                            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                                h_reg[r] = reinterpret_cast<const float4*>(sp_f32 + r * ENG_GDN_K)[lane];
                            }
                        } else {
                            const __half* sp_ptr = tree_snap + static_cast<int64_t>(fs) * snap_stride + head_row_off;
                            const float*  ss_ptr = tree_snap_s + static_cast<int64_t>(fs) * (static_cast<int64_t>(HV) * ENG_GDN_V) + row_off_base;
                            #pragma unroll
                            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                                const float rsc = ss_ptr[r];
                                const uint2 u = reinterpret_cast<const uint2*>(sp_ptr + r * ENG_GDN_K)[lane];
                                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                                const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
                                h_reg[r] = make_float4(f0.x * rsc, f0.y * rsc, f1.x * rsc, f1.y * rsc);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (STATE_FP16) {
            __shared__ float s_rq[2][4], s_rk[2][4];
            const __nv_bfloat16* pq = qkv + static_cast<int64_t>(t) * qkv_stride;
            float qv = 0.0f, kv = 0.0f;
            if (tid < ENG_GDN_K) {
                qv = __bfloat162float(pq[i_h * ENG_GDN_K + tid]);
                kv = __bfloat162float(pq[(HK + i_h) * ENG_GDN_K + tid]);
            }
            if (tid < ENG_GDN_BV) s_v[b][tid] = __bfloat162float(pq[2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + v_base + tid]);
            if (tid == 0) {
                float bv = ba_f32[t * ba_stride + i_hv];
                float av = ba_f32[t * ba_stride + HV + i_hv];
                float x = av + bias;
                float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                s_dec[b] = expf(nA * sp);
                s_beta[b] = 1.0f / (1.0f + expf(-bv));
            }

            if (wid < 4) {
                float qsq = eng_warp_sum(qv * qv), ksq = eng_warp_sum(kv * kv);
                if (lane == 0) { s_rq[b][wid] = qsq; s_rk[b][wid] = ksq; }
            }
            __syncthreads();
            if (tid < ENG_GDN_K) {
                float tq = s_rq[b][0] + s_rq[b][1] + s_rq[b][2] + s_rq[b][3];
                float tk = s_rk[b][0] + s_rk[b][1] + s_rk[b][2] + s_rk[b][3];
                float qn = qv * rsqrtf(tq + 1e-6f) * scale;
                float kn = kv * rsqrtf(tk + 1e-6f);
                s_q[b][tid] = qn;
                s_k[b][tid] = kn;
                if (!commit_direct && i_v == 0 && (i_hv & 1) == 0) {
                    if constexpr (STATE_FP16) {
                        if (stash_k_b) stash_k_b[(static_cast<int64_t>(t) * HK + i_h) * ENG_GDN_K + tid] = __float2bfloat16_rn(kn);
                    } else {
                        if (stash_k) stash_k[(static_cast<int64_t>(t) * HK + i_h) * ENG_GDN_K + tid] = kn;
                    }
                }
            }
            __syncthreads();

        } else {
            // Deeper forks spill the DFS stack to snapshots. Use the same
            // warp normalization, rounding and stash arithmetic as a spine.
            if (wid==0) {
                const int tg=t, tl=b;
                const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tg) * qkv_stride;
                const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
                const uint2 kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * ENG_GDN_K)[lane];
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                float iq = rsqrtf(qsq + 1e-6f) * scale;
                float ik = rsqrtf(ksq + 1e-6f);
                float4 q4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                float4 k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
                reinterpret_cast<float4*>(s_q[tl])[lane] = q4;
                reinterpret_cast<float4*>(s_k[tl])[lane] = k4;
                if (lane < ENG_GDN_BV) s_v[tl][lane] = __bfloat162float(pq[2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + v_base + lane]);
                if (lane == 0) {
                    float bv = ba_f32[tg * ba_stride + i_hv];
                    float av = ba_f32[tg * ba_stride + HV + i_hv];
                    float x = av + bias;
                    float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                    float dc = expf(nA * sp);
                    s_dec[tl] = dc;
                    s_beta[tl] = 1.0f / (1.0f + expf(-bv));
                }
                if (!commit_direct && i_v == 0 && (i_hv & 1) == 0) {
                    if (stash_k) reinterpret_cast<float4*>(stash_k + static_cast<int64_t>(tg * HK + i_h) * ENG_GDN_K)[lane] = k4;
                }
            }
            __syncthreads();
        }

        const float dec = s_dec[b], beta = s_beta[b];
        if (!commit_direct && i_v == 0 && tid == 0 && stash_dec) {
            stash_dec[static_cast<int64_t>(t) * HV + i_hv] = dec;
        }
        const float4 k4 = reinterpret_cast<const float4*>(s_k[b])[lane];
        const float4 q4 = reinterpret_cast<const float4*>(s_q[b])[lane];
        float wsq = 0.0f;
        const int64_t vt_base = (static_cast<int64_t>(t) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) {
            float4 h = h_reg[r];
            h.x *= dec; h.y *= dec; h.z *= dec; h.w *= dec;
            float hk = eng_warp_sum(h.x * k4.x + h.y * k4.y + h.z * k4.z + h.w * k4.w);
            float vt = (s_v[b][wid * ENG_GDN_RPW + r] - hk) * beta;
            h.x = fmaf(vt, k4.x, h.x); h.y = fmaf(vt, k4.y, h.y);
            h.z = fmaf(vt, k4.z, h.z); h.w = fmaf(vt, k4.w, h.w);
            h_reg[r] = h;
            float ov = eng_warp_sum(h.x * q4.x + h.y * q4.y + h.z * q4.z + h.w * q4.w);
            if (lane == 0) {
                if (!commit_direct) {
                    if constexpr (STATE_FP16) {
                        if (stash_vt_b) stash_vt_b[vt_base + r] = __float2bfloat16_rn(vt);
                    } else {
                        if (stash_vt) stash_vt[vt_base + r] = vt;
                    }
                }
                __nv_bfloat16 ob = __float2bfloat16_rn(ov);
                out[vt_base + r] = ob;
                float of = __bfloat162float(ob);
                wsq = fmaf(of, of, wsq);
            }
        }
        if constexpr (TREE_CAPABLE) {
            if (d_tree_fork_slot && tree_snap && tree_snap_s) {
                int fs = d_tree_fork_slot[t];
                if (fs >= 0 && fs < ENG_MAX_TREE_FORK_SLOTS) {
                    if constexpr (!STATE_FP16) {
                        float* sp_f32 = reinterpret_cast<float*>(tree_snap) + static_cast<int64_t>(fs) * snap_stride + head_row_off;
                        #pragma unroll
                        for (int r = 0; r < ENG_GDN_RPW; ++r) {
                            reinterpret_cast<float4*>(sp_f32 + r * ENG_GDN_K)[lane] = h_reg[r];
                        }
                    } else {
                        __half* sp_ptr = tree_snap + static_cast<int64_t>(fs) * snap_stride + head_row_off;
                        float*  ss_ptr = tree_snap_s + static_cast<int64_t>(fs) * (static_cast<int64_t>(HV) * ENG_GDN_V) + row_off_base;
                        #pragma unroll
                        for (int r = 0; r < ENG_GDN_RPW; ++r) {
                            const float4 h = h_reg[r];
                            float am = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                            const float sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                            const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                            __half2 h2_0 = __floats2half2_rn(h.x * inv, h.y * inv);
                            __half2 h2_1 = __floats2half2_rn(h.z * inv, h.w * inv);
                            uint2 pk;
                            memcpy(&pk.x, &h2_0, 4);
                            memcpy(&pk.y, &h2_1, 4);
                            reinterpret_cast<uint2*>(sp_ptr + r * ENG_GDN_K)[lane] = pk;
                            if (lane == 0) ss_ptr[r] = (am > 0.0f) ? sc : 0.0f;
                        }
                    }
                }
            }
        }
        if (lane == 0) s_osq[wid] = wsq;
        __syncthreads();
        if (tid == 0) {
            sum_sq[(static_cast<int64_t>(t) * HV + i_hv) * ENG_GDN_NV + i_v] =
                (s_osq[0] + s_osq[1] + s_osq[2] + s_osq[3]) +
                (s_osq[4] + s_osq[5] + s_osq[6] + s_osq[7]);
        }
    }

    if (commit_direct) {
        store_state_regs();
    }
}

// ============================================================================
// v16 Upgrade 3: 3-Stage Ozaki 3-Term FP16 Tensor-Core TreeWY GDN (--gdn-treewy)
//   Adapted cleanly for Qwen3.6-35B-A3B (HV=32, HK=16, GQA=2:1, 30 GDN layers, ENG_MAX_SPEC_M=24)
//   with BOTH FP32 and Block-Scaled FP16 state/stash support + ReplaySSM lazy pendL commit!
//   Eliminates gdn_tree_snap traffic & inner barriers on arbitrary nested UBTrees (M=8..24)!
// ============================================================================
__device__ __forceinline__ void eng_pack_ozaki_h2(float a, float b, __half2& hi_out, __half2& lo_out) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    hi_out = h;
    lo_out = __floats2half2_rn((a - hf.x) * 2048.0f, (b - hf.y) * 2048.0f);
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(256, 2)
gdn_treewy_prep_gram_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ stash_k_all,             // [2, 30, ENG_MAX_SPEC_M, HK, 128]
    __nv_bfloat16* __restrict__ stash_k_bf16_all,// [2, 30, ENG_MAX_SPEC_M, HK, 128]
    float* __restrict__ stash_dec_all,           // [2, 30, ENG_MAX_SPEC_M, HV]
    __half2* __restrict__ tw_kq_hi,              // [HK, 2*ENG_MAX_TREEWY_M, 64]
    __half2* __restrict__ tw_kq_lo,              // [HK, 2*ENG_MAX_TREEWY_M, 64]
    float* __restrict__ tw_gkk,                  // [HK, ENG_MAX_TREEWY_M, ENG_MAX_TREEWY_M]
    float* __restrict__ tw_gkq,                  // [HK, ENG_MAX_TREEWY_M, ENG_MAX_TREEWY_M]
    float* __restrict__ tw_ell,                  // [HV, ENG_MAX_TREEWY_M]
    float* __restrict__ tw_beta,                 // [HV, ENG_MAX_TREEWY_M]
    uint32_t* __restrict__ tw_anc,               // [ENG_MAX_TREEWY_M]
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    int M, int HK, int HV, int commit_direct, int ba_stride,
    const int32_t* __restrict__ d_tree_parent,
    int tok_off = 0
) {
    const int i_hv = blockIdx.x;
    if (i_hv >= HV) {
        ENG_PDL_TRIGGER();
        return;
    }
    const float nA_pre = neg_A[i_hv];
    const float bias_pre = __bfloat162float(dt_bias[i_hv]);
    ENG_PDL_WAIT();
    // 32 CTAs on 188 SMs -> trigger gdn_treewy_hkq_solve_sm120_k (256 CTAs) immediately to preload H_0 on 156 idle SMs!
    ENG_PDL_TRIGGER();
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i_h = i_hv >> 1;
    const int sub_hv = i_hv & 1;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const float scale = 1.0f / sqrtf(128.0f);

    if (tok_off > 0) {
        qkv    += static_cast<int64_t>(tok_off) * qkv_stride;
        ba_f32 += static_cast<int64_t>(tok_off) * ba_stride;
    }

    const float nA = nA_pre;
    const float bias = bias_pre;
    const int parity = d_pending ? d_pending->parity : 0;
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    float* stash_k = (!STATE_FP16 && !commit_direct && stash_k_all)
        ? (stash_k_all + static_cast<int64_t>(parity) * k_buf_stride + static_cast<int64_t>(gdn_idx) * k_layer_stride + static_cast<int64_t>(tok_off) * HK * ENG_GDN_K)
        : nullptr;
    __nv_bfloat16* stash_k_b = (STATE_FP16 && !commit_direct && stash_k_bf16_all)
        ? (stash_k_bf16_all + static_cast<int64_t>(parity) * k_buf_stride + static_cast<int64_t>(gdn_idx) * k_layer_stride + static_cast<int64_t>(tok_off) * HK * ENG_GDN_K)
        : nullptr;
    float* stash_dec = (!commit_direct && stash_dec_all)
        ? (stash_dec_all + static_cast<int64_t>(parity) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride + static_cast<int64_t>(tok_off) * HV)
        : nullptr;

    __shared__ alignas(16) float    s_k[ENG_MAX_TREEWY_M][ENG_GDN_K]; // 16,384 B
    __shared__ float    s_g[ENG_MAX_TREEWY_M];
    __shared__ float    s_ell[ENG_MAX_TREEWY_M];
    __shared__ uint32_t s_anc[ENG_MAX_TREEWY_M];
    __shared__ int32_t  s_par[ENG_MAX_TREEWY_M];

    if (tid < M) {
        s_par[tid] = d_tree_parent ? d_tree_parent[tid] : (tid - 1);
        const float bv = ba_f32[tid * ba_stride + i_hv];
        const float av = ba_f32[tid * ba_stride + HV + i_hv];
        const float x  = av + bias;
        const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        const float gu = nA * sp;
        s_g[tid] = gu;
        tw_beta[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid] = 1.0f / (1.0f + expf(-bv));
        if (stash_dec) stash_dec[tid * HV + i_hv] = expf(gu);
    }

    for (int u = wid; u < M; u += 8) {
        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(u) * qkv_stride;
        const uint2 kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * ENG_GDN_K)[lane];
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
        const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
        const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
        const float ik = rsqrtf(ksq + 1e-6f);
        const float4 k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
        reinterpret_cast<float4*>(s_k[u])[lane] = k4;
        if (sub_hv == 0) {
            if constexpr (STATE_FP16) {
                if (stash_k_b) {
                    __nv_bfloat162 kb0 = __floats2bfloat162_rn(k4.x, k4.y);
                    __nv_bfloat162 kb1 = __floats2bfloat162_rn(k4.z, k4.w);
                    uint2 pk;
                    memcpy(&pk.x, &kb0, 4);
                    memcpy(&pk.y, &kb1, 4);
                    reinterpret_cast<uint2*>(stash_k_b + static_cast<int64_t>(u * HK + i_h) * ENG_GDN_K)[lane] = pk;
                }
            } else {
                if (stash_k) {
                    reinterpret_cast<float4*>(stash_k + static_cast<int64_t>(u * HK + i_h) * ENG_GDN_K)[lane] = k4;
                }
            }
            __half2 hi0, lo0, hi1, lo1;
            eng_pack_ozaki_h2(k4.x, k4.y, hi0, lo0);
            eng_pack_ozaki_h2(k4.z, k4.w, hi1, lo1);
            const int64_t dst = (static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) + u) * 64 + lane * 2;
            tw_kq_hi[dst + 0] = hi0; tw_kq_hi[dst + 1] = hi1;
            tw_kq_lo[dst + 0] = lo0; tw_kq_lo[dst + 1] = lo1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int u = 0; u < M; ++u) {
            const int p = s_par[u];
            if (p >= 0 && p < u) {
                s_ell[u] = s_ell[p] + s_g[u];
                s_anc[u] = s_anc[p] | (1u << u);
            } else {
                s_ell[u] = s_g[u];
                s_anc[u] = (1u << u);
            }
            tw_ell[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + u] = s_ell[u];
            if (i_hv == 0) tw_anc[u] = s_anc[u];
        }
    }
    __syncthreads();

    // Partition M nodes across the 2 HV-CTAs sharing i_h -> 16 parallel warps/HK head!
    for (int u = sub_hv + wid * 2; u < M; u += 16) {
        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(u) * qkv_stride;
        const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
        const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
        const float iq_unit = rsqrtf(qsq + 1e-6f);
        const float4 qu4 = make_float4(qf0.x * iq_unit, qf0.y * iq_unit, qf1.x * iq_unit, qf1.y * iq_unit);
        {
            __half2 hi0, lo0, hi1, lo1;
            eng_pack_ozaki_h2(qu4.x, qu4.y, hi0, lo0);
            eng_pack_ozaki_h2(qu4.z, qu4.w, hi1, lo1);
            const int64_t dst = (static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) + M + u) * 64 + lane * 2;
            tw_kq_hi[dst + 0] = hi0; tw_kq_hi[dst + 1] = hi1;
            tw_kq_lo[dst + 0] = lo0; tw_kq_lo[dst + 1] = lo1;
        }
        const float4 qs4 = make_float4(qu4.x * scale, qu4.y * scale, qu4.z * scale, qu4.w * scale);
        const float4 ku4 = reinterpret_cast<const float4*>(s_k[u])[lane];
        const int64_t g_row = (static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + u) * ENG_MAX_TREEWY_M;
        uint32_t pm = s_anc[u];
        while (pm) {
            const int a = __ffs(static_cast<int>(pm)) - 1;
            pm &= (pm - 1u);
            const float4 ka4 = reinterpret_cast<const float4*>(s_k[a])[lane];
            float d_kk = fmaf(ka4.x, ku4.x, fmaf(ka4.y, ku4.y, fmaf(ka4.z, ku4.z, ka4.w * ku4.w)));
            float d_kq = fmaf(ka4.x, qs4.x, fmaf(ka4.y, qs4.y, fmaf(ka4.z, qs4.z, ka4.w * qs4.w)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d_kk += __shfl_xor_sync(0xffffffffu, d_kk, o);
                d_kq += __shfl_xor_sync(0xffffffffu, d_kq, o);
            }
            if (lane == 0) {
                tw_gkk[g_row + a] = d_kk;
                tw_gkq[g_row + a] = d_kq;
            }
        }
    }
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(128, 4)
gdn_treewy_hkq_tc_k(
    float* __restrict__ state,                   // [HV, 128, 128] FP32 (when !STATE_FP16)
    __half* __restrict__ state_f16,              // [HV, 128, 128] FP16 (when STATE_FP16)
    float* __restrict__ state_scales_f16,        // [HV, 128] FP32 (when STATE_FP16)
    const __half2* __restrict__ tw_kq_hi,        // [HK, 2*ENG_MAX_SPEC_M, 64]
    const __half2* __restrict__ tw_kq_lo,        // [HK, 2*ENG_MAX_SPEC_M, 64]
    float* __restrict__ tw_ab,                   // [HV, 2*ENG_MAX_SPEC_M, 128]
    const float* __restrict__ stash_k_all,
    const float* __restrict__ stash_vt_all,
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    const __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    const int32_t* __restrict__ d_pending_path,
    int M, int HK, int HV,
    float* __restrict__ chunk_dst_state = nullptr,
    int chunk_prev_off = -1,
    int chunk_prev_L = 0
) {
    const int r_blk = blockIdx.x; // 0..3 -> 32 V-rows
    const int i_hv  = blockIdx.y; // 0..HV-1
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = r_blk * 32;
    const int N_col = 2 * M;
    const float scale_q = 1.0f / sqrtf(128.0f);

    const bool is_chunk_cont = (!STATE_FP16 && chunk_prev_off >= 0 && chunk_prev_L > 0);
    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = is_chunk_cont ? chunk_prev_L : (d_pending ? d_pending->L : 0);
    const int pUseP  = is_chunk_cont ? 0 : (d_pending ? d_pending->use_path : 0);
    const int replay_par = is_chunk_cont ? parity : (parity ^ 1);
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    const float* prev_sk   = (!STATE_FP16 && pL > 0 && stash_k_all)
        ? (stash_k_all   + static_cast<int64_t>(replay_par) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride   + (is_chunk_cont ? static_cast<int64_t>(chunk_prev_off) * HK * ENG_GDN_K : 0ll)) : nullptr;
    const float* prev_svt  = (!STATE_FP16 && pL > 0 && stash_vt_all)
        ? (stash_vt_all  + static_cast<int64_t>(replay_par) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride  + (is_chunk_cont ? static_cast<int64_t>(chunk_prev_off) * HV * ENG_GDN_V : 0ll)) : nullptr;
    const __nv_bfloat16* prev_skb  = (STATE_FP16 && pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + static_cast<int64_t>(parity ^ 1) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
    const __nv_bfloat16* prev_svtb = (STATE_FP16 && pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(parity ^ 1) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + static_cast<int64_t>(replay_par) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride + (is_chunk_cont ? static_cast<int64_t>(chunk_prev_off) * HV : 0ll)) : nullptr;

    // 20,608 B static SMEM -> 4 CTAs/SM -> 128 CTAs saturate 48 SMs cleanly!
    __shared__ __half2 s_H_hi[32][64]; // 8,192 B (swizzled per k16 tile)
    __shared__ __half2 s_H_lo[32][64]; // 8,192 B (swizzled per k16 tile)
    __shared__ float   s_row_sc[32];   //   128 B
    __shared__ union {
        struct {
            __half2 B_hi[16][8];       //   512 B
            __half2 B_lo[16][8];       //   512 B
        } b;
        float out[8][32];              // 1,024 B (100% warp-private!)
    } sm_w[4];                         // 4,096 B

    // 1) Load 32x128 tile of H_0 ONCE, apply ReplaySSM lazy commit if pL > 0, pack Ozaki 2-term FP16!
    const int kt_ld = lane >> 2;
    const int sub_ld = lane & 3;
    #pragma unroll 1
    for (int rr = 0; rr < 8; ++rr) {
        const int r32 = wid * 8 + rr;
        const int v_row = v0 + r32;
        const int64_t row_off = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_row;
        float4 hv;
        if constexpr (STATE_FP16) {
            const float st_rsc = state_scales_f16[row_off];
            const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(state_f16 + row_off * ENG_GDN_K) + lane);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            hv = make_float4(f0.x * st_rsc, f0.y * st_rsc, f1.x * st_rsc, f1.y * st_rsc);
            if (prev_skb && prev_svtb && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const uint2 pk = reinterpret_cast<const uint2*>(prev_skb + st_k * ENG_GDN_K)[lane];
                    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&pk);
                    const float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                    const float vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_row]);
                    hv.x = fmaf(vt, kf0.x, hv.x * dec);
                    hv.y = fmaf(vt, kf0.y, hv.y * dec);
                    hv.z = fmaf(vt, kf1.x, hv.z * dec);
                    hv.w = fmaf(vt, kf1.y, hv.w * dec);
                }
            }
        } else {
            float* h_row = state + row_off * ENG_GDN_K;
            hv = eng_ld_cs_f4(reinterpret_cast<const float4*>(h_row) + lane);
            if (prev_sk && prev_svt && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const float4 k4 = reinterpret_cast<const float4*>(prev_sk + st_k * ENG_GDN_K)[lane];
                    const float vt = prev_svt[st_v * ENG_GDN_V + v_row];
                    hv.x = fmaf(vt, k4.x, hv.x * dec);
                    hv.y = fmaf(vt, k4.y, hv.y * dec);
                    hv.z = fmaf(vt, k4.z, hv.z * dec);
                    hv.w = fmaf(vt, k4.w, hv.w * dec);
                }
                if (!is_chunk_cont) eng_st_cs_f4(reinterpret_cast<float4*>(h_row) + lane, hv);
            }
            if (chunk_dst_state) {
                eng_st_cs_f4(reinterpret_cast<float4*>(chunk_dst_state + row_off * ENG_GDN_K) + lane, hv);
            }
        }
        float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if constexpr (STATE_FP16) {
            if (prev_skb && prev_svtb && prev_sdec) {
                const float st_sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                const float st_inv = (am > 0.0f) ? (1.0f / st_sc) : 0.0f;
                __half2 sh0 = __floats2half2_rn(hv.x * st_inv, hv.y * st_inv);
                __half2 sh1 = __floats2half2_rn(hv.z * st_inv, hv.w * st_inv);
                uint2 spk;
                memcpy(&spk.x, &sh0, 4);
                memcpy(&spk.y, &sh1, 4);
                eng_st_cs_u2(reinterpret_cast<uint2*>(state_f16 + row_off * ENG_GDN_K) + lane, spk);
                if (lane == 0) state_scales_f16[row_off] = (am > 0.0f) ? st_sc : 0.0f;
            }
        }
        const float sc = fmaxf(am, 1e-30f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) s_row_sc[r32] = sc;
        __half2 hi0, lo0, hi1, lo1;
        eng_pack_ozaki_h2(hv.x * inv_sc, hv.y * inv_sc, hi0, lo0);
        eng_pack_ozaki_h2(hv.z * inv_sc, hv.w * inv_sc, hi1, lo1);
        const int sw_row = (r32 >> 2) & 1;
        const int half_blk = (sub_ld >> 1) ^ sw_row;
        const int h2_idx = kt_ld * 8 + half_blk * 4 + (sub_ld & 1) * 2;
        s_H_hi[r32][h2_idx + 0] = hi0; s_H_hi[r32][h2_idx + 1] = hi1;
        s_H_lo[r32][h2_idx + 0] = lo0; s_H_lo[r32][h2_idx + 1] = lo1;
    }
    __syncthreads();

    // 2) Ozaki 3-term FP16 Tensor Core GEMM (4-warp balanced 8-col split for M<=16, 16-col split for 17..24!)
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int b_cl = lane >> 1;
    const int b_c4 = lane & 1;
    const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
    const int gid = lane >> 2, t4 = lane & 3;
    const float rsc = s_row_sc[lane];
    const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;
    const __half2* kq_lo_h = tw_kq_lo + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;

    const int w_cols = (N_col <= 32) ? 8 : 16;
    const int col_base = wid * w_cols;
    if (col_base >= N_col) return;
    const bool has_nt1 = (w_cols == 16) && (col_base + 8 < N_col);
    const int b_lim = has_nt1 ? 16 : 8;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
    float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;
    float dh0_0 = 0.0f, dh0_1 = 0.0f, dh0_2 = 0.0f, dh0_3 = 0.0f;
    float dh1_0 = 0.0f, dh1_1 = 0.0f, dh1_2 = 0.0f, dh1_3 = 0.0f;
    float dl0_0 = 0.0f, dl0_1 = 0.0f, dl0_2 = 0.0f, dl0_3 = 0.0f;
    float dl1_0 = 0.0f, dl1_1 = 0.0f, dl1_2 = 0.0f, dl1_3 = 0.0f;

    #pragma unroll 2
    for (int kt = 0; kt < 8; ++kt) {
        if (b_cl < b_lim) {
            const int col = col_base + b_cl;
            reinterpret_cast<uint4*>(sm_w[wid].b.B_hi[b_cl])[b_dst_c4] =
                (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                              : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(sm_w[wid].b.B_lo[b_cl])[b_dst_c4] =
                (col < N_col) ? reinterpret_cast<const uint4*>(kq_lo_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                              : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();

        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
        uint32_t bh0, bh1, bl0, bl1;
        // Row-tile 0 (rows 0..15)
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].b.B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_w[wid].b.B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, bl0, bl1);
        if (has_nt1) {
            eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].b.B_hi[8 + xb_r][xb_c]);
            eng_ldmatrix_x2(bl0, bl1, &sm_w[wid].b.B_lo[8 + xb_r][xb_c]);
            eng_mma_m16n8k16_f32_f16(dh0_0, dh0_1, dh0_2, dh0_3, ah0, ah1, ah2, ah3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(dl0_0, dl0_1, dl0_2, dl0_3, al0, al1, al2, al3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(dl0_0, dl0_1, dl0_2, dl0_3, ah0, ah1, ah2, ah3, bl0, bl1);
        }
        // Row-tile 1 (rows 16..31)
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[16 + ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].b.B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_w[wid].b.B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, ah0, ah1, ah2, ah3, bl0, bl1);
        if (has_nt1) {
            eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].b.B_hi[8 + xb_r][xb_c]);
            eng_ldmatrix_x2(bl0, bl1, &sm_w[wid].b.B_lo[8 + xb_r][xb_c]);
            eng_mma_m16n8k16_f32_f16(dh1_0, dh1_1, dh1_2, dh1_3, ah0, ah1, ah2, ah3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(dl1_0, dl1_1, dl1_2, dl1_3, al0, al1, al2, al3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(dl1_0, dl1_1, dl1_2, dl1_3, ah0, ah1, ah2, ah3, bl0, bl1);
        }
        __syncwarp();
    }

    auto flush_cols = [&](int c_base,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        float* my_r = &sm_w[wid].out[0][0];
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        const int c_cnt = min(8, N_col - c_base);
        #pragma unroll
        for (int cl = 0; cl < 8; ++cl) {
            if (cl < c_cnt) {
                const int col = c_base + cl;
                const float qm = (col >= M) ? scale_q : 1.0f;
                tw_ab[(static_cast<int64_t>(i_hv) * (2 * ENG_MAX_TREEWY_M) + col) * ENG_GDN_V + v0 + lane] =
                    my_r[cl * 32 + lane] * rsc * qm;
            }
        }
        __syncwarp();
    };
    constexpr float INV_2048 = 1.0f / 2048.0f;
    flush_cols(col_base,
               fmaf(INV_2048, l0_0, h0_0), fmaf(INV_2048, l0_1, h0_1),
               fmaf(INV_2048, l0_2, h0_2), fmaf(INV_2048, l0_3, h0_3),
               fmaf(INV_2048, l1_0, h1_0), fmaf(INV_2048, l1_1, h1_1),
               fmaf(INV_2048, l1_2, h1_2), fmaf(INV_2048, l1_3, h1_3));
    if (has_nt1) {
        flush_cols(col_base + 8,
                   fmaf(INV_2048, dl0_0, dh0_0), fmaf(INV_2048, dl0_1, dh0_1),
                   fmaf(INV_2048, dl0_2, dh0_2), fmaf(INV_2048, dl0_3, dh0_3),
                   fmaf(INV_2048, dl1_0, dh1_0), fmaf(INV_2048, dl1_1, dh1_1),
                   fmaf(INV_2048, dl1_2, dh1_2), fmaf(INV_2048, dl1_3, dh1_3));
    }
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(64, 4)
gdn_treewy_solve_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ tw_gkk,            // [HK, ENG_MAX_SPEC_M, ENG_MAX_SPEC_M]
    const float* __restrict__ tw_gkq,            // [HK, ENG_MAX_SPEC_M, ENG_MAX_SPEC_M]
    const float* __restrict__ tw_ab,             // [HV, 2*ENG_MAX_SPEC_M, 128]
    const float* __restrict__ tw_ell,            // [HV, ENG_MAX_SPEC_M]
    const float* __restrict__ tw_beta,           // [HV, ENG_MAX_SPEC_M]
    const uint32_t* __restrict__ tw_anc,         // [ENG_MAX_SPEC_M]
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    float* __restrict__ stash_vt_all,            // [2, 30, ENG_MAX_SPEC_M, HV, 128]
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,// [2, 30, ENG_MAX_SPEC_M, HV, 128]
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    int M, int HK, int HV, int commit_direct,
    int tok_off = 0
) {
    const int d_half = blockIdx.x; // 0 or 1 -> 64 V-dims each
    const int i_hv   = blockIdx.y; // 0..HV-1
    const int tid    = threadIdx.x; // 0..63
    const int d      = d_half * 64 + tid;
    const int i_h    = i_hv >> 1;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;

    if (tok_off > 0) {
        qkv    += static_cast<int64_t>(tok_off) * qkv_stride;
        out    += static_cast<int64_t>(tok_off) * HV * ENG_GDN_V;
        sum_sq += static_cast<int64_t>(tok_off) * HV * ENG_GDN_NV;
    }

    const int parity = d_pending ? d_pending->parity : 0;
    const int64_t vt_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t vt_buf_stride   = c_num_gdn_slots * vt_layer_stride;
    float* stash_vt = (!STATE_FP16 && !commit_direct && stash_vt_all)
        ? (stash_vt_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride + static_cast<int64_t>(tok_off) * HV * ENG_GDN_V)
        : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && !commit_direct && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride + static_cast<int64_t>(tok_off) * HV * ENG_GDN_V)
        : nullptr;

    // 11,928 B static SMEM (< 12 KB -> 4+ CTAs/SM -> ALL 64 CTAs active in 1 wave!)
    __shared__ float    s_vt[ENG_MAX_TREEWY_M][65];
    __shared__ float    s_gkk[ENG_MAX_TREEWY_M][ENG_MAX_TREEWY_M];
    __shared__ float    s_gkq[ENG_MAX_TREEWY_M][ENG_MAX_TREEWY_M];
    __shared__ float    s_kq_self[ENG_MAX_TREEWY_M];
    __shared__ float    s_ell[ENG_MAX_TREEWY_M];
    __shared__ float    s_exp_ell[ENG_MAX_TREEWY_M];
    __shared__ float    s_beta[ENG_MAX_TREEWY_M];
    __shared__ uint32_t s_anc[ENG_MAX_TREEWY_M];
    __shared__ uint8_t  s_aidx[ENG_MAX_TREEWY_M][ENG_MAX_TREEWY_M];
    __shared__ uint8_t  s_acnt[ENG_MAX_TREEWY_M];

    if (tid < M) {
        const float el = tw_ell[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_ell[tid]     = el;
        s_exp_ell[tid] = expf(el);
        s_beta[tid]    = tw_beta[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_anc[tid]     = tw_anc[tid];
        s_kq_self[tid] = tw_gkq[(static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M + tid];
    }
    __syncthreads();

    if (tid < M) {
        const float ell_u = s_ell[tid];
        const int64_t g_row = (static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M;
        uint32_t pm = s_anc[tid] & ~(1u << tid);
        int cnt = 0;
        while (pm) {
            const int a = __ffs(static_cast<int>(pm)) - 1;
            pm &= (pm - 1u);
            const float dec_ua = expf(ell_u - s_ell[a]);
            s_aidx[tid][cnt] = static_cast<uint8_t>(a);
            s_gkk[tid][cnt]  = dec_ua * tw_gkk[g_row + a];
            s_gkq[tid][cnt]  = dec_ua * tw_gkq[g_row + a];
            ++cnt;
        }
        s_acnt[tid] = static_cast<uint8_t>(cnt);
    }
    __syncthreads();

    const float* ab_hv = tw_ab + static_cast<int64_t>(i_hv) * (2 * ENG_MAX_TREEWY_M) * ENG_GDN_V;

    #pragma unroll 1
    for (int u = 0; u < M; ++u) {
        const float e_u = s_exp_ell[u];
        const float beta_u = s_beta[u];
        const float A_u = ab_hv[static_cast<int64_t>(u) * ENG_GDN_V + d];
        const float B_u = ab_hv[static_cast<int64_t>(M + u) * ENG_GDN_V + d];
        const float v_u = __bfloat162float(qkv[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
        float sum_hk = 0.0f, sum_hq = 0.0f;
        const int cnt = static_cast<int>(s_acnt[u]);
        #pragma unroll 4
        for (int i = 0; i < cnt; ++i) {
            const int a = static_cast<int>(s_aidx[u][i]);
            const float vta = s_vt[a][tid];
            sum_hk = fmaf(s_gkk[u][i], vta, sum_hk);
            sum_hq = fmaf(s_gkq[u][i], vta, sum_hq);
        }
        const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
        s_vt[u][tid] = vt_u;
        const float ov = fmaf(e_u, B_u, fmaf(s_kq_self[u], vt_u, sum_hq));
        const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
        const float of = __bfloat162float(ob);
        const int64_t out_off = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
        out[out_off] = ob;
        if constexpr (STATE_FP16) {
            if (stash_vt_b) stash_vt_b[out_off] = __float2bfloat16_rn(vt_u);
        } else {
            if (stash_vt) stash_vt[out_off] = vt_u;
        }
        float sq = of * of;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 15) == 0) {
            sum_sq[(static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_NV + (d >> 4)] = sq;
        }
    }
}

// ============================================================================

// sm_120a 256-CTA 4/4-Warp Fused Ozaki TC + In-SMEM TreeWY Solve (M <= 8)!
template <bool STATE_FP16>
__global__ void __launch_bounds__(128, 6)
gdn_treewy_hkq_solve_sm120_k(
    float* __restrict__ state,
    __half* __restrict__ state_f16,
    float* __restrict__ state_scales_f16,
    const __half2* __restrict__ tw_kq_hi,
    const __half2* __restrict__ tw_kq_lo,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ tw_gkk,
    const float* __restrict__ tw_gkq,
    const float* __restrict__ tw_ell,
    const float* __restrict__ tw_beta,
    const uint32_t* __restrict__ tw_anc,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    const float* __restrict__ stash_k_all,
    float* __restrict__ stash_vt_all,
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    const int32_t* __restrict__ d_pending_path,
    int M, int HK, int HV
) {
    const int r_blk = blockIdx.x; // 0..7 -> 16 V-rows (exact 1 ENG_GDN_NV group!)
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = r_blk * 16;
    const float scale_q = 1.0f / sqrtf(128.0f);

    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = d_pending ? d_pending->L : 0;
    const int pUseP  = d_pending ? d_pending->use_path : 0;
    const int replay_par = parity ^ 1;
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    const float* prev_sk   = (!STATE_FP16 && pL > 0 && stash_k_all)
        ? (stash_k_all   + static_cast<int64_t>(replay_par) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const float* prev_svt  = (!STATE_FP16 && pL > 0 && stash_vt_all)
        ? (stash_vt_all  + static_cast<int64_t>(replay_par) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const __nv_bfloat16* prev_skb  = (STATE_FP16 && pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + static_cast<int64_t>(replay_par) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const __nv_bfloat16* prev_svtb = (STATE_FP16 && pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(replay_par) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + static_cast<int64_t>(replay_par) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    float* stash_vt = (!STATE_FP16 && stash_vt_all)
        ? (stash_vt_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    __shared__ __half2 s_H_hi[16][64]; // 4 KB (reused as float s_ab_part[4][8][16] = 2 KB!)
    __shared__ __half2 s_H_lo[16][64]; // 4 KB
    __shared__ float   s_row_sc[16];
    __shared__ struct {
        __half2 B_hi[8][8];
        __half2 B_lo[8][8];
    } sm_b[4];                         // 2 KB
    __shared__ float    s_ell[8], s_exp_ell[8], s_beta[8], s_kq_self[8];
    __shared__ uint32_t s_anc[8];
    __shared__ float    s_gkk[8][8], s_gkq[8][8], s_vt[8][17];
    __shared__ uint8_t  s_aidx[8][8], s_acnt[8];

    // 1. H_0 DRAM load + ReplaySSM depends ONLY on previous step -> overlaps 100% with prep_gram BEFORE ENG_PDL_WAIT()!!
    // V5.6 sm_121a: software-pipeline next row's FP32 gdn_ssm_state load across rr=0..3 to hide DRAM latency behind replay+Ozaki!
    const int kt_ld = lane >> 2;
    const int sub_ld = lane & 3;
    float4 hv_pref = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!STATE_FP16) {
        const int64_t row_off0 = static_cast<int64_t>(i_hv) * ENG_GDN_V + (v0 + wid * 4);
        hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + row_off0 * ENG_GDN_K) + lane);
    }
    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int r16 = wid * 4 + rr;
        const int v_row = v0 + r16;
        const int64_t row_off = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_row;
        float4 hv;
        if constexpr (STATE_FP16) {
            const float st_rsc = state_scales_f16[row_off];
            const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(state_f16 + row_off * ENG_GDN_K) + lane);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            hv = make_float4(f0.x * st_rsc, f0.y * st_rsc, f1.x * st_rsc, f1.y * st_rsc);
            if (prev_skb && prev_svtb && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const uint2 pk = reinterpret_cast<const uint2*>(prev_skb + st_k * ENG_GDN_K)[lane];
                    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&pk);
                    const float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                    const float vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_row]);
                    hv.x = fmaf(vt, kf0.x, hv.x * dec);
                    hv.y = fmaf(vt, kf0.y, hv.y * dec);
                    hv.z = fmaf(vt, kf1.x, hv.z * dec);
                    hv.w = fmaf(vt, kf1.y, hv.w * dec);
                }
            }
        } else {
            float* h_row = state + row_off * ENG_GDN_K;
            hv = hv_pref;
            if (rr + 1 < 4) {
                hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + (row_off + 1) * ENG_GDN_K) + lane);
            }
            if (prev_sk && prev_svt && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const float4 k4 = reinterpret_cast<const float4*>(prev_sk + st_k * ENG_GDN_K)[lane];
                    const float vt = prev_svt[st_v * ENG_GDN_V + v_row];
                    hv.x = fmaf(vt, k4.x, hv.x * dec);
                    hv.y = fmaf(vt, k4.y, hv.y * dec);
                    hv.z = fmaf(vt, k4.z, hv.z * dec);
                    hv.w = fmaf(vt, k4.w, hv.w * dec);
                }
                eng_st_cs_f4(reinterpret_cast<float4*>(h_row) + lane, hv);
            }
        }
        float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if constexpr (STATE_FP16) {
            if (prev_skb && prev_svtb && prev_sdec) {
                const float st_sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                const float st_inv = (am > 0.0f) ? (1.0f / st_sc) : 0.0f;
                __half2 sh0 = __floats2half2_rn(hv.x * st_inv, hv.y * st_inv);
                __half2 sh1 = __floats2half2_rn(hv.z * st_inv, hv.w * st_inv);
                uint2 spk; memcpy(&spk.x, &sh0, 4); memcpy(&spk.y, &sh1, 4);
                eng_st_cs_u2(reinterpret_cast<uint2*>(state_f16 + row_off * ENG_GDN_K) + lane, spk);
                if (lane == 0) state_scales_f16[row_off] = (am > 0.0f) ? st_sc : 0.0f;
            }
        }
        const float sc = fmaxf(am, 1e-30f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) s_row_sc[r16] = sc;
        __half2 hi0, lo0, hi1, lo1;
        eng_pack_ozaki_h2(hv.x * inv_sc, hv.y * inv_sc, hi0, lo0);
        eng_pack_ozaki_h2(hv.z * inv_sc, hv.w * inv_sc, hi1, lo1);
        const int sw_row = (r16 >> 2) & 1;
        const int half_blk = (sub_ld >> 1) ^ sw_row;
        const int h2_idx = kt_ld * 8 + half_blk * 4 + (sub_ld & 1) * 2;
        s_H_hi[r16][h2_idx + 0] = hi0; s_H_hi[r16][h2_idx + 1] = hi1;
        s_H_lo[r16][h2_idx + 0] = lo0; s_H_lo[r16][h2_idx + 1] = lo1;
    }

    ENG_PDL_WAIT();

    if (tid < M) {
        const float el = tw_ell[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_ell[tid]     = el;
        s_exp_ell[tid] = expf(el);
        s_beta[tid]    = tw_beta[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_anc[tid]     = tw_anc[tid];
        s_kq_self[tid] = tw_gkq[(static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M + tid];
    }
    __syncthreads();
    if (tid < M) {
        const float ell_u = s_ell[tid];
        const int64_t g_row = (static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M;
        uint32_t pm = s_anc[tid] & ~(1u << tid);
        int cnt = 0;
        while (pm) {
            const int a = __ffs(static_cast<int>(pm)) - 1;
            pm &= (pm - 1u);
            const float dec_ua = expf(ell_u - s_ell[a]);
            s_aidx[tid][cnt] = static_cast<uint8_t>(a);
            s_gkk[tid][cnt]  = dec_ua * tw_gkk[g_row + a];
            s_gkq[tid][cnt]  = dec_ua * tw_gkq[g_row + a];
            ++cnt;
        }
        s_acnt[tid] = static_cast<uint8_t>(cnt);
    }

    const int c_half = wid & 1;
    const int k_half = wid >> 1;
    const int col_base = c_half * M;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int b_cl = lane >> 1;
    const int b_c4 = lane & 1;
    const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
    const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;
    const __half2* kq_lo_h = tw_kq_lo + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;

    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        const int kt = k_half * 4 + k_step;
        if (b_cl < 8) {
            const int col = col_base + b_cl;
            reinterpret_cast<uint4*>(sm_b[wid].B_hi[b_cl])[b_dst_c4] =
                (b_cl < M) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                           : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(sm_b[wid].B_lo[b_cl])[b_dst_c4] =
                (b_cl < M) ? reinterpret_cast<const uint4*>(kq_lo_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                           : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1;
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x2(bh0, bh1, &sm_b[wid].B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_b[wid].B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, bl0, bl1);
        __syncwarp();
    }
    __syncthreads();

    constexpr float INV_2048 = 1.0f / 2048.0f;
    float* s_ab_part = reinterpret_cast<float*>(&s_H_hi[0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_p = s_ab_part + wid * 128;
    my_p[(t4 * 2 + 0) * 16 + gid]     = fmaf(INV_2048, l0_0, h0_0);
    my_p[(t4 * 2 + 1) * 16 + gid]     = fmaf(INV_2048, l0_1, h0_1);
    my_p[(t4 * 2 + 0) * 16 + gid + 8] = fmaf(INV_2048, l0_2, h0_2);
    my_p[(t4 * 2 + 1) * 16 + gid + 8] = fmaf(INV_2048, l0_3, h0_3);
    __syncthreads();

    if (tid < 16) {
        const int d = v0 + tid;
        const float rsc = s_row_sc[tid];
        const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
        const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;
        #pragma unroll 1
        for (int u = 0; u < M; ++u) {
            const float e_u = s_exp_ell[u];
            const float beta_u = s_beta[u];
            const float A_u = (s_ab_part[0 * 128 + u * 16 + tid] + s_ab_part[2 * 128 + u * 16 + tid]) * rsc;
            const float B_u = (s_ab_part[1 * 128 + u * 16 + tid] + s_ab_part[3 * 128 + u * 16 + tid]) * rsc * scale_q;
            const float v_u = __bfloat162float(qkv[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
            float sum_hk = 0.0f, sum_hq = 0.0f;
            const int cnt = static_cast<int>(s_acnt[u]);
            #pragma unroll 4
            for (int i = 0; i < cnt; ++i) {
                const int a = static_cast<int>(s_aidx[u][i]);
                const float vta = s_vt[a][tid];
                sum_hk = fmaf(s_gkk[u][i], vta, sum_hk);
                sum_hq = fmaf(s_gkq[u][i], vta, sum_hq);
            }
            const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
            s_vt[u][tid] = vt_u;
            const float ov = fmaf(e_u, B_u, fmaf(s_kq_self[u], vt_u, sum_hq));
            const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
            const float of = __bfloat162float(ob);
            const int64_t out_off = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
            out[out_off] = ob;
            if constexpr (STATE_FP16) {
                if (stash_vt_b) stash_vt_b[out_off] = __float2bfloat16_rn(vt_u);
            } else {
                if (stash_vt) stash_vt[out_off] = vt_u;
            }
            float sq = of * of;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0x0000ffffu, sq, o);
            if (tid == 0) {
                sum_sq[(static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_NV + r_blk] = sq;
            }
        }
    }
    ENG_PDL_TRIGGER();
}


template <bool STATE_FP16>
__global__ void __launch_bounds__(128, 4)
w8_treewy_hkq_solve32_k(
    float* __restrict__ state,
    __half* __restrict__ state_f16,
    float* __restrict__ state_scales_f16,
    const __half2* __restrict__ tw_kq_hi,
    const __half2* __restrict__ tw_kq_lo,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ tw_gkk,
    const float* __restrict__ tw_gkq,
    const float* __restrict__ tw_ell,
    const float* __restrict__ tw_beta,
    const uint32_t* __restrict__ tw_anc,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    const float* __restrict__ stash_k_all,
    float* __restrict__ stash_vt_all,
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    const int32_t* __restrict__ d_pending_path,
    int M, int HK, int HV
) {
    const int r_blk = blockIdx.x; // 0..7 -> 16 V-rows
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = r_blk * 16;
    const float scale_q = 1.0f / sqrtf(128.0f);

    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = d_pending ? d_pending->L : 0;
    const int pUseP  = d_pending ? d_pending->use_path : 0;
    const int replay_par = parity ^ 1;
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    const float* prev_sk   = (!STATE_FP16 && pL > 0 && stash_k_all)
        ? (stash_k_all   + static_cast<int64_t>(replay_par) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const float* prev_svt  = (!STATE_FP16 && pL > 0 && stash_vt_all)
        ? (stash_vt_all  + static_cast<int64_t>(replay_par) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const __nv_bfloat16* prev_skb  = (STATE_FP16 && pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + static_cast<int64_t>(replay_par) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const __nv_bfloat16* prev_svtb = (STATE_FP16 && pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(replay_par) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + static_cast<int64_t>(replay_par) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    float* stash_vt = (!STATE_FP16 && stash_vt_all)
        ? (stash_vt_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    __shared__ alignas(16) __half2 s_H_hi[16][64]; // 4096 B (reused after MMA loop as float s_ab_part[64][16] = 4096 B!)
    __shared__ alignas(16) __half2 s_H_lo[16][64]; // 4096 B
    __shared__ float   s_row_sc[16];
    __shared__ struct alignas(16) {
        __half2 B_hi[8][8];
        __half2 B_lo[8][8];
    } sm_b[4];
    __shared__ float    s_ell[32], s_exp_ell[32], s_beta[32], s_kq_self[32];
    __shared__ uint32_t s_anc[32];
    __shared__ float    s_gkk[32][32], s_gkq[32][32], s_vt[32][17];
    __shared__ uint8_t  s_aidx[32][32], s_acnt[32];

    const int kt_ld = lane >> 2;
    const int sub_ld = lane & 3;
    float4 hv_pref = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!STATE_FP16) {
        const int64_t row_off0 = static_cast<int64_t>(i_hv) * ENG_GDN_V + (v0 + wid * 4);
        hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + row_off0 * ENG_GDN_K) + lane);
    }
    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int r16 = wid * 4 + rr;
        const int v_row = v0 + r16;
        const int64_t row_off = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_row;
        float4 hv;
        if constexpr (STATE_FP16) {
            const float st_rsc = state_scales_f16[row_off];
            const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(state_f16 + row_off * ENG_GDN_K) + lane);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            hv = make_float4(f0.x * st_rsc, f0.y * st_rsc, f1.x * st_rsc, f1.y * st_rsc);
            if (prev_skb && prev_svtb && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const uint2 pk = reinterpret_cast<const uint2*>(prev_skb + st_k * ENG_GDN_K)[lane];
                    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&pk);
                    const float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                    const float vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_row]);
                    hv.x = fmaf(vt, kf0.x, hv.x * dec);
                    hv.y = fmaf(vt, kf0.y, hv.y * dec);
                    hv.z = fmaf(vt, kf1.x, hv.z * dec);
                    hv.w = fmaf(vt, kf1.y, hv.w * dec);
                }
            }
        } else {
            float* h_row = state + row_off * ENG_GDN_K;
            hv = hv_pref;
            if (rr + 1 < 4) {
                hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + (row_off + 1) * ENG_GDN_K) + lane);
            }
            if (prev_sk && prev_svt && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const float4 k4 = reinterpret_cast<const float4*>(prev_sk + st_k * ENG_GDN_K)[lane];
                    const float vt = prev_svt[st_v * ENG_GDN_V + v_row];
                    hv.x = fmaf(vt, k4.x, hv.x * dec);
                    hv.y = fmaf(vt, k4.y, hv.y * dec);
                    hv.z = fmaf(vt, k4.z, hv.z * dec);
                    hv.w = fmaf(vt, k4.w, hv.w * dec);
                }
                eng_st_cs_f4(reinterpret_cast<float4*>(h_row) + lane, hv);
            }
        }
        float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if constexpr (STATE_FP16) {
            if (prev_skb && prev_svtb && prev_sdec) {
                const float st_sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                const float st_inv = (am > 0.0f) ? (1.0f / st_sc) : 0.0f;
                __half2 sh0 = __floats2half2_rn(hv.x * st_inv, hv.y * st_inv);
                __half2 sh1 = __floats2half2_rn(hv.z * st_inv, hv.w * st_inv);
                uint2 spk; memcpy(&spk.x, &sh0, 4); memcpy(&spk.y, &sh1, 4);
                eng_st_cs_u2(reinterpret_cast<uint2*>(state_f16 + row_off * ENG_GDN_K) + lane, spk);
                if (lane == 0) state_scales_f16[row_off] = (am > 0.0f) ? st_sc : 0.0f;
            }
        }
        const float sc = fmaxf(am, 1e-30f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) s_row_sc[r16] = sc;
        __half2 hi0, lo0, hi1, lo1;
        eng_pack_ozaki_h2(hv.x * inv_sc, hv.y * inv_sc, hi0, lo0);
        eng_pack_ozaki_h2(hv.z * inv_sc, hv.w * inv_sc, hi1, lo1);
        const int sw_row = (r16 >> 2) & 1;
        const int half_blk = (sub_ld >> 1) ^ sw_row;
        const int h2_idx = kt_ld * 8 + half_blk * 4 + (sub_ld & 1) * 2;
        s_H_hi[r16][h2_idx + 0] = hi0; s_H_hi[r16][h2_idx + 1] = hi1;
        s_H_lo[r16][h2_idx + 0] = lo0; s_H_lo[r16][h2_idx + 1] = lo1;
    }

    ENG_PDL_WAIT();

    if (tid < M) {
        const float el = tw_ell[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_ell[tid]     = el;
        s_exp_ell[tid] = expf(el);
        s_beta[tid]    = tw_beta[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_anc[tid]     = tw_anc[tid];
        s_kq_self[tid] = tw_gkq[(static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M + tid];
    }
    __syncthreads();
    if (tid < M) {
        const float ell_u = s_ell[tid];
        const int64_t g_row = (static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M;
        uint32_t pm = s_anc[tid] & ~(1u << tid);
        int cnt = 0;
        while (pm) {
            const int a = __ffs(static_cast<int>(pm)) - 1;
            pm &= (pm - 1u);
            const float dec_ua = expf(ell_u - s_ell[a]);
            s_aidx[tid][cnt] = static_cast<uint8_t>(a);
            s_gkk[tid][cnt]  = dec_ua * tw_gkk[g_row + a];
            s_gkq[tid][cnt]  = dec_ua * tw_gkq[g_row + a];
            ++cnt;
        }
        s_acnt[tid] = static_cast<uint8_t>(cnt);
    }

    const int N_col = 2 * M;
    const int col_base0 = wid * 8;
    const int col_base1 = 32 + wid * 8;
    const bool has_p1 = (col_base1 < N_col);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int b_cl = lane >> 1;
    const int b_c4 = lane & 1;
    const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
    const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;
    const __half2* kq_lo_h = tw_kq_lo + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;

    #pragma unroll 2
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1;
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
        if (b_cl < 8) {
            const int col = col_base0 + b_cl;
            reinterpret_cast<uint4*>(sm_b[wid].B_hi[b_cl])[b_dst_c4] =
                (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                              : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(sm_b[wid].B_lo[b_cl])[b_dst_c4] =
                (col < N_col) ? reinterpret_cast<const uint4*>(kq_lo_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                              : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
        eng_ldmatrix_x2(bh0, bh1, &sm_b[wid].B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_b[wid].B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, bl0, bl1);
        __syncwarp();
        if (has_p1) {
            if (b_cl < 8) {
                const int col = col_base1 + b_cl;
                reinterpret_cast<uint4*>(sm_b[wid].B_hi[b_cl])[b_dst_c4] =
                    (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                                  : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(sm_b[wid].B_lo[b_cl])[b_dst_c4] =
                    (col < N_col) ? reinterpret_cast<const uint4*>(kq_lo_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                                  : make_uint4(0, 0, 0, 0);
            }
            __syncwarp();
            eng_ldmatrix_x2(bh0, bh1, &sm_b[wid].B_hi[xb_r][xb_c]);
            eng_ldmatrix_x2(bl0, bl1, &sm_b[wid].B_lo[xb_r][xb_c]);
            eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, al0, al1, al2, al3, bh0, bh1);
            eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, ah0, ah1, ah2, ah3, bl0, bl1);
            __syncwarp();
        }
    }
    __syncthreads();

    constexpr float INV_2048 = 1.0f / 2048.0f;
    float* s_ab_part = reinterpret_cast<float*>(&s_H_hi[0][0]); // [64][16] = 4096 B!
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_p0 = s_ab_part + wid * 128;
    my_p0[(t4 * 2 + 0) * 16 + gid]     = fmaf(INV_2048, l0_0, h0_0);
    my_p0[(t4 * 2 + 1) * 16 + gid]     = fmaf(INV_2048, l0_1, h0_1);
    my_p0[(t4 * 2 + 0) * 16 + gid + 8] = fmaf(INV_2048, l0_2, h0_2);
    my_p0[(t4 * 2 + 1) * 16 + gid + 8] = fmaf(INV_2048, l0_3, h0_3);
    if (has_p1) {
        float* my_p1 = s_ab_part + 512 + wid * 128;
        my_p1[(t4 * 2 + 0) * 16 + gid]     = fmaf(INV_2048, l1_0, h1_0);
        my_p1[(t4 * 2 + 1) * 16 + gid]     = fmaf(INV_2048, l1_1, h1_1);
        my_p1[(t4 * 2 + 0) * 16 + gid + 8] = fmaf(INV_2048, l1_2, h1_2);
        my_p1[(t4 * 2 + 1) * 16 + gid + 8] = fmaf(INV_2048, l1_3, h1_3);
    }
    __syncthreads();

    if (tid < 16) {
        const int d = v0 + tid;
        const float rsc = s_row_sc[tid];
        const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
        const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;
        #pragma unroll 1
        for (int u = 0; u < M; ++u) {
            const float e_u = s_exp_ell[u];
            const float beta_u = s_beta[u];
            const float A_u = s_ab_part[u * 16 + tid] * rsc;
            const float B_u = s_ab_part[(M + u) * 16 + tid] * rsc * scale_q;
            const float v_u = __bfloat162float(qkv[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
            float sum_hk = 0.0f, sum_hq = 0.0f;
            const int cnt = static_cast<int>(s_acnt[u]);
            #pragma unroll 4
            for (int i = 0; i < cnt; ++i) {
                const int a = static_cast<int>(s_aidx[u][i]);
                const float vta = s_vt[a][tid];
                sum_hk = fmaf(s_gkk[u][i], vta, sum_hk);
                sum_hq = fmaf(s_gkq[u][i], vta, sum_hq);
            }
            const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
            s_vt[u][tid] = vt_u;
            const float ov = fmaf(e_u, B_u, fmaf(s_kq_self[u], vt_u, sum_hq));
            const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
            const float of = __bfloat162float(ob);
            const int64_t out_off = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
            out[out_off] = ob;
            if constexpr (STATE_FP16) {
                if (stash_vt_b) stash_vt_b[out_off] = __float2bfloat16_rn(vt_u);
            } else {
                if (stash_vt) stash_vt[out_off] = vt_u;
            }
            float sq = of * of;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0x0000ffffu, sq, o);
            if (tid == 0) {
                sum_sq[(static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_NV + r_blk] = sq;
            }
        }
    }
    ENG_PDL_TRIGGER();
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(128, 4)
w4_treewy_hkq_solve16_k(
    float* __restrict__ state,
    __half* __restrict__ state_f16,
    float* __restrict__ state_scales_f16,
    const __half2* __restrict__ tw_kq_hi,
    const __half2* __restrict__ tw_kq_lo,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ tw_gkk,
    const float* __restrict__ tw_gkq,
    const float* __restrict__ tw_ell,
    const float* __restrict__ tw_beta,
    const uint32_t* __restrict__ tw_anc,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    const float* __restrict__ stash_k_all,
    float* __restrict__ stash_vt_all,
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const PendingGdnCommit* __restrict__ d_pending,
    const int32_t* __restrict__ d_pending_path,
    int M, int HK, int HV
) {
    const int r_blk = blockIdx.x; // 0..7 -> 16 V-rows (exact 1 ENG_GDN_NV group!)
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = r_blk * 16;
    const float scale_q = 1.0f / sqrtf(128.0f);

    const int parity = d_pending ? d_pending->parity : 0;
    const int pL     = d_pending ? d_pending->L : 0;
    const int pUseP  = d_pending ? d_pending->use_path : 0;
    const int replay_par = parity ^ 1;
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;

    const float* prev_sk   = (!STATE_FP16 && pL > 0 && stash_k_all)
        ? (stash_k_all   + static_cast<int64_t>(replay_par) * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const float* prev_svt  = (!STATE_FP16 && pL > 0 && stash_vt_all)
        ? (stash_vt_all  + static_cast<int64_t>(replay_par) * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const __nv_bfloat16* prev_skb  = (STATE_FP16 && pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + static_cast<int64_t>(replay_par) * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    const __nv_bfloat16* prev_svtb = (STATE_FP16 && pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(replay_par) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + static_cast<int64_t>(replay_par) * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    float* stash_vt = (!STATE_FP16 && stash_vt_all)
        ? (stash_vt_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + static_cast<int64_t>(parity) * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    __shared__ alignas(16) __half2 s_H_hi[16][64]; // 4 KB (reused as float s_ab_part[4][8][16] = 2 KB!)
    __shared__ alignas(16) __half2 s_H_lo[16][64]; // 4 KB
    __shared__ float   s_row_sc[16];
    __shared__ struct alignas(16) {
        __half2 B_hi[8][8];
        __half2 B_lo[8][8];
    } sm_b[4];                         // 2 KB
    __shared__ float    s_ell[16], s_exp_ell[16], s_beta[16], s_kq_self[16];
    __shared__ uint32_t s_anc[16];
    __shared__ float    s_gkk[16][16], s_gkq[16][16], s_vt[16][17];
    __shared__ uint8_t  s_aidx[16][16], s_acnt[16];

    // 1. H_0 DRAM load + ReplaySSM depends ONLY on previous step -> overlaps 100% with prep_gram BEFORE ENG_PDL_WAIT()!!
    // V5.6 sm_121a: software-pipeline next row's FP32 gdn_ssm_state load across rr=0..3 to hide DRAM latency behind replay+Ozaki!
    const int kt_ld = lane >> 2;
    const int sub_ld = lane & 3;
    float4 hv_pref = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!STATE_FP16) {
        const int64_t row_off0 = static_cast<int64_t>(i_hv) * ENG_GDN_V + (v0 + wid * 4);
        hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + row_off0 * ENG_GDN_K) + lane);
    }
    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int r16 = wid * 4 + rr;
        const int v_row = v0 + r16;
        const int64_t row_off = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_row;
        float4 hv;
        if constexpr (STATE_FP16) {
            const float st_rsc = state_scales_f16[row_off];
            const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(state_f16 + row_off * ENG_GDN_K) + lane);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            hv = make_float4(f0.x * st_rsc, f0.y * st_rsc, f1.x * st_rsc, f1.y * st_rsc);
            if (prev_skb && prev_svtb && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const uint2 pk = reinterpret_cast<const uint2*>(prev_skb + st_k * ENG_GDN_K)[lane];
                    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&pk);
                    const float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                    const float vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_row]);
                    hv.x = fmaf(vt, kf0.x, hv.x * dec);
                    hv.y = fmaf(vt, kf0.y, hv.y * dec);
                    hv.z = fmaf(vt, kf1.x, hv.z * dec);
                    hv.w = fmaf(vt, kf1.y, hv.w * dec);
                }
            }
        } else {
            float* h_row = state + row_off * ENG_GDN_K;
            hv = hv_pref;
            if (rr + 1 < 4) {
                hv_pref = eng_ld_cs_f4(reinterpret_cast<const float4*>(state + (row_off + 1) * ENG_GDN_K) + lane);
            }
            if (prev_sk && prev_svt && prev_sdec) {
                for (int step = 0; step < pL; ++step) {
                    const int pt = pUseP ? d_pending_path[step] : step;
                    const int64_t st_v = static_cast<int64_t>(pt) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(pt) * HK + i_h;
                    const float dec = prev_sdec[st_v];
                    const float4 k4 = reinterpret_cast<const float4*>(prev_sk + st_k * ENG_GDN_K)[lane];
                    const float vt = prev_svt[st_v * ENG_GDN_V + v_row];
                    hv.x = fmaf(vt, k4.x, hv.x * dec);
                    hv.y = fmaf(vt, k4.y, hv.y * dec);
                    hv.z = fmaf(vt, k4.z, hv.z * dec);
                    hv.w = fmaf(vt, k4.w, hv.w * dec);
                }
                eng_st_cs_f4(reinterpret_cast<float4*>(h_row) + lane, hv);
            }
        }
        float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if constexpr (STATE_FP16) {
            if (prev_skb && prev_svtb && prev_sdec) {
                const float st_sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                const float st_inv = (am > 0.0f) ? (1.0f / st_sc) : 0.0f;
                __half2 sh0 = __floats2half2_rn(hv.x * st_inv, hv.y * st_inv);
                __half2 sh1 = __floats2half2_rn(hv.z * st_inv, hv.w * st_inv);
                uint2 spk; memcpy(&spk.x, &sh0, 4); memcpy(&spk.y, &sh1, 4);
                eng_st_cs_u2(reinterpret_cast<uint2*>(state_f16 + row_off * ENG_GDN_K) + lane, spk);
                if (lane == 0) state_scales_f16[row_off] = (am > 0.0f) ? st_sc : 0.0f;
            }
        }
        const float sc = fmaxf(am, 1e-30f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) s_row_sc[r16] = sc;
        __half2 hi0, lo0, hi1, lo1;
        eng_pack_ozaki_h2(hv.x * inv_sc, hv.y * inv_sc, hi0, lo0);
        eng_pack_ozaki_h2(hv.z * inv_sc, hv.w * inv_sc, hi1, lo1);
        const int sw_row = (r16 >> 2) & 1;
        const int half_blk = (sub_ld >> 1) ^ sw_row;
        const int h2_idx = kt_ld * 8 + half_blk * 4 + (sub_ld & 1) * 2;
        s_H_hi[r16][h2_idx + 0] = hi0; s_H_hi[r16][h2_idx + 1] = hi1;
        s_H_lo[r16][h2_idx + 0] = lo0; s_H_lo[r16][h2_idx + 1] = lo1;
    }

    ENG_PDL_WAIT();

    if (tid < M) {
        const float el = tw_ell[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_ell[tid]     = el;
        s_exp_ell[tid] = expf(el);
        s_beta[tid]    = tw_beta[static_cast<int64_t>(i_hv) * ENG_MAX_TREEWY_M + tid];
        s_anc[tid]     = tw_anc[tid];
        s_kq_self[tid] = tw_gkq[(static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M + tid];
    }
    __syncthreads();
    if (tid < M) {
        const float ell_u = s_ell[tid];
        const int64_t g_row = (static_cast<int64_t>(i_h) * ENG_MAX_TREEWY_M + tid) * ENG_MAX_TREEWY_M;
        uint32_t pm = s_anc[tid] & ~(1u << tid);
        int cnt = 0;
        while (pm) {
            const int a = __ffs(static_cast<int>(pm)) - 1;
            pm &= (pm - 1u);
            const float dec_ua = expf(ell_u - s_ell[a]);
            s_aidx[tid][cnt] = static_cast<uint8_t>(a);
            s_gkk[tid][cnt]  = dec_ua * tw_gkk[g_row + a];
            s_gkq[tid][cnt]  = dec_ua * tw_gkq[g_row + a];
            ++cnt;
        }
        s_acnt[tid] = static_cast<uint8_t>(cnt);
    }

    const int col_base = wid * 8;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int b_cl = lane >> 1;
    const int b_c4 = lane & 1;
    const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
    const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;
    const __half2* kq_lo_h = tw_kq_lo + static_cast<int64_t>(i_h) * (2 * ENG_MAX_TREEWY_M) * 64;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;

    #pragma unroll 2
    for (int kt = 0; kt < 8; ++kt) {
        if (b_cl < 8) {
            const int col = col_base + b_cl;
            reinterpret_cast<uint4*>(sm_b[wid].B_hi[b_cl])[b_dst_c4] =
                (col < 2*M) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                           : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(sm_b[wid].B_lo[b_cl])[b_dst_c4] =
                (col < 2*M) ? reinterpret_cast<const uint4*>(kq_lo_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                           : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1;
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x2(bh0, bh1, &sm_b[wid].B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_b[wid].B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, bl0, bl1);
        __syncwarp();
    }
    __syncthreads();

    constexpr float INV_2048 = 1.0f / 2048.0f;
    float* s_ab_part = reinterpret_cast<float*>(&s_H_hi[0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_p = s_ab_part + wid * 128;
    my_p[(t4 * 2 + 0) * 16 + gid]     = fmaf(INV_2048, l0_0, h0_0);
    my_p[(t4 * 2 + 1) * 16 + gid]     = fmaf(INV_2048, l0_1, h0_1);
    my_p[(t4 * 2 + 0) * 16 + gid + 8] = fmaf(INV_2048, l0_2, h0_2);
    my_p[(t4 * 2 + 1) * 16 + gid + 8] = fmaf(INV_2048, l0_3, h0_3);
    __syncthreads();

    if (tid < 16) {
        const int d = v0 + tid;
        const float rsc = s_row_sc[tid];
        const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
        const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;
        #pragma unroll 1
        for (int u = 0; u < M; ++u) {
            const float e_u = s_exp_ell[u];
            const float beta_u = s_beta[u];
            const float A_u = s_ab_part[u*16 + tid] * rsc;
            const float B_u = s_ab_part[(M+u)*16 + tid] * rsc * scale_q;
            const float v_u = __bfloat162float(qkv[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
            float sum_hk = 0.0f, sum_hq = 0.0f;
            const int cnt = static_cast<int>(s_acnt[u]);
            #pragma unroll 4
            for (int i = 0; i < cnt; ++i) {
                const int a = static_cast<int>(s_aidx[u][i]);
                const float vta = s_vt[a][tid];
                sum_hk = fmaf(s_gkk[u][i], vta, sum_hk);
                sum_hq = fmaf(s_gkq[u][i], vta, sum_hq);
            }
            const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
            s_vt[u][tid] = vt_u;
            const float ov = fmaf(e_u, B_u, fmaf(s_kq_self[u], vt_u, sum_hq));
            const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
            const float of = __bfloat162float(ob);
            const int64_t out_off = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
            out[out_off] = ob;
            if constexpr (STATE_FP16) {
                if (stash_vt_b) stash_vt_b[out_off] = __float2bfloat16_rn(vt_u);
            } else {
                if (stash_vt) stash_vt[out_off] = vt_u;
            }
            float sq = of * of;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0x0000ffffu, sq, o);
            if (tid == 0) {
                sum_sq[(static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_NV + r_blk] = sq;
            }
        }
    }
    ENG_PDL_TRIGGER();
}

// v27: Continuous-Batched Packed M<=24 Ozaki 3-Term TC TreeWY GDN + Exact Fallback (B in 1..4, M_b <= 16)
//   - 100% isolated per-slot SSM state & double-buffered lazy commit stashes via BatchPackMeta!

// Fused GDN Gated RMSNorm -> Direct FP8 E4M3 OR Direct BF16 (--dense-nvfp4) OR Direct Had-32/Had-64 FP16x2 (--dense-3bit / --dense-qtip!)
__global__ void gdn_gated_rmsnorm_fused_z_fp8_k(
    const __nv_bfloat16* in_out,
    const float* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ nw,
    __nv_fp8_e4m3* __restrict__ fp8_out,
    __nv_bfloat16* bf16_out, // non-null -> write BF16 directly (dense-nvfp4!, may alias in_out)
    int M, int HV, int qkv_dim, int qkvz_stride, float z_scale_ratio, float inv_ins_out, float eps,
    __half2* __restrict__ had_h2_out = nullptr, // non-null -> fuse Had-32 (had_mode=1) or Had-64 (had_mode=2)!
    int had_mode = 1
) {
    const int i_hv = blockIdx.x;
    const int t = blockIdx.y;
    const int v = threadIdx.x; // 0..127 (4 warps = 4 Had-32 or 2 Had-64 groups!)
    const float w = __bfloat162float(nw[v]);
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const float* ss = sum_sq + (static_cast<int64_t>(t) * HV + i_hv) * ENG_GDN_NV;
    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ENG_GDN_NV; ++i) ssq += ss[i];
    float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);
    const int64_t o_idx = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v;
    float o = __bfloat162float(in_out[o_idx]);
    float zv = __bfloat162float(qkvz[static_cast<int64_t>(t) * qkvz_stride + qkv_dim + i_hv * 128 + v]) * z_scale_ratio;
    float gate = eng_sigmoid(zv);
    __nv_bfloat16 y_bf16 = __float2bfloat16_rn(o * rstd * w * gate);
    if (had_h2_out) {
        __shared__ float s_h[128];
        const int wid = v >> 5, lane = v & 31;
        if (had_mode == 2) {
            s_h[v] = __bfloat162float(y_bf16);
            __syncthreads();
            if (wid < 2) {
                float a = s_h[wid * 64 + lane];
                float b = s_h[wid * 64 + 32 + lane];
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65000.0f), 65000.0f);
                b = fminf(fmaxf(b, -65000.0f), 65000.0f);
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    const int64_t h2_base = (static_cast<int64_t>(t) * HV + i_hv) * 64 + wid * 32;
                    had_h2_out[h2_base + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    had_h2_out[h2_base + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
        } else {
            s_h[v] = eng_had32_warp(__bfloat162float(y_bf16), lane);
            __syncwarp();
            if (lane < 16) {
                const int64_t h2_idx = (static_cast<int64_t>(t) * HV + i_hv) * 64 + wid * 16 + lane;
                had_h2_out[h2_idx] = __floats2half2_rn(s_h[wid * 32 + 2 * lane], s_h[wid * 32 + 2 * lane + 1]);
            }
        }
    } else if (bf16_out) {
        bf16_out[o_idx] = y_bf16;
    } else {
        fp8_out[o_idx] = eng_f32_to_fp8_clamp(__bfloat162float(y_bf16) * inv_ins_out);
    }
}

// Milestone 9: Zero-Barrier Full-Grid (HV x M = 96 CTAs!) Fused GDN Gated RMSNorm -> Direct __half2 (0.025 ms!)
__global__ void gdn_gated_rmsnorm_h2_k(
    const __nv_bfloat16* __restrict__ in_out,
    const float* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ nw,
    __half2* __restrict__ out_h2,
    int HV, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps
) {
    const int i_hv = blockIdx.x;
    const int t = blockIdx.y;
    const int v = threadIdx.x; // 0..127
    const float nw_v = __bfloat162float(nw[v]);
    const float zv = __bfloat162float(qkvz[static_cast<int64_t>(t) * qkvz_stride + qkv_dim + i_hv * 128 + v]) * z_scale_ratio;
    const float sig_z = eng_sigmoid(zv);
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const float* ss = sum_sq + (static_cast<int64_t>(t) * HV + i_hv) * ENG_GDN_NV;
    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ENG_GDN_NV; ++i) ssq += ss[i];
    const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);
    const int64_t o_idx = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v;
    const float o = __bfloat162float(in_out[o_idx]);
    float y = __bfloat162float(__float2bfloat16_rn(o * rstd * nw_v * sig_z));
    y = fminf(fmaxf(y, -65000.0f), 65000.0f);
    const float p = __shfl_xor_sync(0xffffffffu, y, 1);
    if ((v & 1) == 0) {
        out_h2[(static_cast<int64_t>(t) * HV + i_hv) * 64 + (v >> 1)] = __floats2half2_rn(y, p);
    }
}

template <bool STATE_FP16 = false>
__global__ void __launch_bounds__(256, 3)
gdn_ssm_commit_all30_k(
    float* __restrict__ all_states,
    const float* __restrict__ all_sk,
    const float* __restrict__ all_svt,
    const float* __restrict__ all_sdec,
    const int32_t* __restrict__ d_commit_path, // nullptr -> linear [0..L-1]; else path[0..L-1]
    int HK, int HV, int L,
    __half* __restrict__ all_states_f16 = nullptr,
    float* __restrict__ all_scales_f16 = nullptr,
    const __nv_bfloat16* __restrict__ all_sk_bf16 = nullptr,
    const __nv_bfloat16* __restrict__ all_svt_bf16 = nullptr,
    int8_t* __restrict__ all_states_i8 = nullptr
) {
    const int i_v = blockIdx.x;
    const int lh = blockIdx.y;
    const int layer = lh / HV;
    const int i_hv = lh % HV;
    const int i_h = i_hv >> 1;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int v_base = i_v * ENG_GDN_BV;

    const int64_t row_off_base = (static_cast<int64_t>(layer) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
    float* s_ptr = all_states ? (all_states + row_off_base * ENG_GDN_K) : nullptr;
    __half* s_ptr_f16 = all_states_f16 ? (all_states_f16 + row_off_base * ENG_GDN_K) : nullptr;
    int8_t* s_ptr_i8  = all_states_i8  ? (all_states_i8  + row_off_base * ENG_GDN_K) : nullptr;
    float4 h_reg[ENG_GDN_RPW];
    if constexpr (STATE_FP16) {
        if (s_ptr_i8) {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float rsc = all_scales_f16[row_off_base + r];
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(s_ptr_i8 + r * ENG_GDN_K) + lane);
                h_reg[r] = eng_unpack_i8x4(u, rsc);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float rsc = all_scales_f16[row_off_base + r];
                const uint2 u = eng_ld_cs_u2(reinterpret_cast<const uint2*>(s_ptr_f16 + r * ENG_GDN_K) + lane);
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
                h_reg[r] = make_float4(f0.x * rsc, f0.y * rsc, f1.x * rsc, f1.y * rsc);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) h_reg[r] = reinterpret_cast<const float4*>(s_ptr + r * ENG_GDN_K)[lane];
    }

    __shared__ float sk[ENG_GDN_K], svt[ENG_GDN_BV], sdec;
    for (int step = 0; step < L; ++step) {
        const int t = d_commit_path ? d_commit_path[step] : step;
        const int64_t st_v = (static_cast<int64_t>(layer) * ENG_MAX_SPEC_M + t) * HV + i_hv;
        const int64_t st_k = (static_cast<int64_t>(layer) * ENG_MAX_SPEC_M + t) * HK + i_h;
        if (tid < ENG_GDN_K) {
            if constexpr (STATE_FP16) sk[tid] = __bfloat162float(all_sk_bf16[st_k * ENG_GDN_K + tid]);
            else                      sk[tid] = all_sk[st_k * ENG_GDN_K + tid];
        }
        if (tid < ENG_GDN_BV) {
            if constexpr (STATE_FP16) svt[tid] = __bfloat162float(all_svt_bf16[st_v * ENG_GDN_V + v_base + tid]);
            else                      svt[tid] = all_svt[st_v * ENG_GDN_V + v_base + tid];
        }
        if (tid == 0) sdec = all_sdec[st_v];
        __syncthreads();
        const float dec = sdec;
        const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) {
            float vt = svt[wid * ENG_GDN_RPW + r];
            float4 h = h_reg[r];
            h.x = fmaf(vt, k4.x, h.x * dec); h.y = fmaf(vt, k4.y, h.y * dec);
            h.z = fmaf(vt, k4.z, h.z * dec); h.w = fmaf(vt, k4.w, h.w * dec);
            h_reg[r] = h;
        }
        __syncthreads();
    }
    if constexpr (STATE_FP16) {
        if (s_ptr_i8) {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float4 h = h_reg[r];
                float am = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                const float sc = fmaxf(am * (1.0f / 127.0f), 1e-12f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                uint32_t pk = eng_pack_i8x4(h.x, h.y, h.z, h.w, inv);
                eng_st_cs_u32(reinterpret_cast<uint32_t*>(s_ptr_i8 + r * ENG_GDN_K) + lane, pk);
                if (lane == 0) all_scales_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float4 h = h_reg[r];
                float am = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                const float sc = fmaxf(am * (1.0f / 32768.0f), 1e-12f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                __half2 h2_0 = __floats2half2_rn(h.x * inv, h.y * inv);
                __half2 h2_1 = __floats2half2_rn(h.z * inv, h.w * inv);
                uint2 pk; memcpy(&pk.x, &h2_0, 4); memcpy(&pk.y, &h2_1, 4);
                eng_st_cs_u2(reinterpret_cast<uint2*>(s_ptr_f16 + r * ENG_GDN_K) + lane, pk);
                if (lane == 0) all_scales_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) reinterpret_cast<float4*>(s_ptr + r * ENG_GDN_K)[lane] = h_reg[r];
    }
}


// ============================================================================
// Full-Attention Kernels: FP8 E4M3 KV Cache + GQA Shared-KV Split-K Decode + Fast Tiled Prefill + TreeWY!
// ============================================================================

__global__ void attn_prep_qkv_rope_dynpos_fp8_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullptr -> depth=t; else tree depth[t]
    int M, int HQ, int HKV, int max_ctx, float k_ratio, float v_ratio, float eps
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const int pos_base = *d_pos_base;
    const int rope_pos = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    const int kv_slot  = pos_base + t;
    const int qgate_dim = HQ * 512;
    const int kv_dim = HKV * 256;
    const int qkv_stride = qgate_dim + 2 * kv_dim;
    __shared__ float sw[8];
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    if (h < HQ) {
        const __nv_bfloat16* src = qkv + static_cast<int64_t>(t) * qkv_stride + h * 512;
        float qv = __bfloat162float(src[d]);
        gate_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d] = src[256 + d];
        float sq = eng_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        float qn = qv * sw[0] * (1.0f + __bfloat162float(q_nw[d]));
        __shared__ float sqr[64];
        if (d < 64) sqr[d] = qn;
        __syncthreads();
        if (d < 32) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
            float ang = static_cast<float>(q4_mrope_pos(rope_pos, d)) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float x0 = sqr[d], x1 = sqr[d + 32];
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
        } else if (d >= 64) {
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d] = __float2bfloat16_rn(qn);
        }
    } else {
        const int kh = h - HQ;
        const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * qkv_stride + qgate_dim + kh * 256;
        const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * qkv_stride + qgate_dim + kv_dim + kh * 256;
        float kv = __bfloat162float(ksrc[d]) * k_ratio;
        float sq = eng_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        float kn = kv * sw[0] * (1.0f + __bfloat162float(k_nw[d]));
        __shared__ float skr[64];
        if (d < 64) skr[d] = kn;
        __syncthreads();
        if (kv_slot < max_ctx) {
            if (d < 32) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
                float ang = static_cast<float>(q4_mrope_pos(rope_pos, d)) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float x0 = skr[d], x1 = skr[d + 32];
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d]      = eng_f32_to_fp8_clamp(x0 * cs - x1 * sn);
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d + 32] = eng_f32_to_fp8_clamp(x1 * cs + x0 * sn);
            } else if (d >= 64) {
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] = eng_f32_to_fp8_clamp(kn);
            }
            v_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] = eng_f32_to_fp8_clamp(__bfloat162float(vsrc[d]) * v_ratio);
        }
    }
}

// Wave A.2: 1-Warp-per-Head 0-Barrier 128-bit Vectorized Large-M Prefill QKV Norm + Partial RoPE-64 + FP8 KV Store!
//   - Cuts CTA count by 18x (737,280 -> 40,960 CTAs across 10 layers at M=4096) and eliminates 2.2M __syncthreads()!
//   - Precomputes RoPE-64 sin/cos ONCE per token warp instead of 18x per token, and uses __shfl_xor_sync(..., 4) in-register!
// Grid: (M), Block: 256 (8 warps/token).
__global__ void __launch_bounds__(256, 2)
attn_prep_qkv_rope_pf_fp8_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_base,
    int M, int HQ, int HKV, int max_ctx, float k_ratio, float v_ratio, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid  = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31 (each lane owns 8 elements = d0..d0+7!)
    const int d0   = lane * 8;
    const int pos_base   = *d_pos_base;
    const int rope_pos   = pos_base + t;
    const int kv_slot    = rope_pos;
    const int qgate_dim  = HQ * 512;
    const int kv_dim     = HKV * 256;
    const int qkv_stride = qgate_dim + 2 * kv_dim;
    const int n_heads    = HQ + HKV;

    float sn[8], cs[8];
    if (lane < 8) {
        const int rd_base = (lane & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rd = rd_base + i;
            const float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * rd) * (1.0f / 64.0f));
            sincosf(static_cast<float>(q4_mrope_pos(rope_pos, rd)) * inv_freq, &sn[i], &cs[i]);
        }
    }

    const uint4 qnw_u4 = reinterpret_cast<const uint4*>(q_nw)[lane];
    const uint4 knw_u4 = reinterpret_cast<const uint4*>(k_nw)[lane];
    const __nv_bfloat162* qnw_b2 = reinterpret_cast<const __nv_bfloat162*>(&qnw_u4);
    const __nv_bfloat162* knw_b2 = reinterpret_cast<const __nv_bfloat162*>(&knw_u4);
    float qnw_f[8], knw_f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 qf = __bfloat1622float2(qnw_b2[i]);
        const float2 kf = __bfloat1622float2(knw_b2[i]);
        qnw_f[2 * i] = 1.0f + qf.x; qnw_f[2 * i + 1] = 1.0f + qf.y;
        knw_f[2 * i] = 1.0f + kf.x; knw_f[2 * i + 1] = 1.0f + kf.y;
    }

    const __nv_bfloat16* row_qkv = qkv + static_cast<int64_t>(t) * qkv_stride;
    for (int h = wid; h < n_heads; h += 8) {
        if (h < HQ) {
            const __nv_bfloat16* src = row_qkv + h * 512;
            const uint4 q_u4 = reinterpret_cast<const uint4*>(src)[lane];
            const uint4 g_u4 = reinterpret_cast<const uint4*>(src + 256)[lane];
            if (gate_out != nullptr)
                reinterpret_cast<uint4*>(gate_out + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = g_u4;

            const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
            float v[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(qb2[i]);
                v[2 * i]     = f.x;
                v[2 * i + 1] = f.y;
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
            sq = eng_warp_sum(sq);
            const float rstd = rsqrtf(sq * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = v[i] * rstd * qnw_f[i];

            float vp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vp[i] = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] - vp[i] * sn[i];
            } else if (lane < 8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] + vp[i] * sn[i];
            }

            uint4 out_u4;
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ob2[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
            reinterpret_cast<uint4*>(q_out + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = out_u4;
        } else {
            const int kh = h - HQ;
            const __nv_bfloat16* ksrc = row_qkv + qgate_dim + kh * 256;
            const __nv_bfloat16* vsrc = row_qkv + qgate_dim + kv_dim + kh * 256;
            const uint4 k_u4 = reinterpret_cast<const uint4*>(ksrc)[lane];
            const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
            float v[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(kb2[i]);
                v[2 * i]     = f.x * k_ratio;
                v[2 * i + 1] = f.y * k_ratio;
                sq = fmaf(v[2 * i], v[2 * i], fmaf(v[2 * i + 1], v[2 * i + 1], sq));
            }
            sq = eng_warp_sum(sq);
            const float rstd = rsqrtf(sq * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = v[i] * rstd * knw_f[i];

            float vp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vp[i] = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] - vp[i] * sn[i];
            } else if (lane < 8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] + vp[i] * sn[i];
            }

            if (kv_slot < max_ctx) {
                const uint4 v_u4 = reinterpret_cast<const uint4*>(vsrc)[lane];
                const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
                uint2 kp8, vp8;
                __nv_fp8_e4m3* kd = reinterpret_cast<__nv_fp8_e4m3*>(&kp8);
                __nv_fp8_e4m3* vd = reinterpret_cast<__nv_fp8_e4m3*>(&vp8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kd[2 * i]     = eng_f32_to_fp8_clamp(v[2 * i]);
                    kd[2 * i + 1] = eng_f32_to_fp8_clamp(v[2 * i + 1]);
                    const float2 vf = __bfloat1622float2(vb2[i]);
                    vd[2 * i]     = eng_f32_to_fp8_clamp(vf.x * v_ratio);
                    vd[2 * i + 1] = eng_f32_to_fp8_clamp(vf.y * v_ratio);
                }
                const int64_t kv_idx = (static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d0;
                *reinterpret_cast<uint2*>(k_cache + kv_idx) = kp8;
                *reinterpret_cast<uint2*>(v_cache + kv_idx) = vp8;
            }
        }
    }
}


// The input row is either [Q0 gate0 ... Q15 gate15 K0 K1 V0 V1] or
// [K0 K1 V0 V1] on a KV-state-only terminal layer. Each head owns all
// four aligned lines of its raw projection. Leave strided gates untouched.
__global__ void __launch_bounds__(288, 3)
w11_rope_k(const __nv_bfloat16* __restrict__ raw,
           const __nv_bfloat16* __restrict__ qw,
           const __nv_bfloat16* __restrict__ kw,
           __nv_bfloat16* __restrict__ query,
           __nv_fp8_e4m3* __restrict__ key,
           __nv_fp8_e4m3* __restrict__ value,
           const int32_t* __restrict__ base, int row, int max_ctx,
           float kr, float vr, float eps, bool kv_only) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = blockIdx.x & 1, t = blockIdx.x >> 1;
    const int pos = *base + row + t;
    const bool kv = kv_only || warp == 8;
    const int h = group * 8 + warp;
    const auto* src = raw + t * (kv_only ? 1024 : 9216)
                   + (kv ? (kv_only ? 0 : 8192) + group * 256 : h * 512);
    const uint4 uv = reinterpret_cast<const uint4*>(src)[lane];
    const uint4 uw = reinterpret_cast<const uint4*>(kv ? kw : qw)[lane];
    uint4 vv;
    if (kv) vv = reinterpret_cast<const uint4*>(src+512)[lane];

    // One sine/cosine pair per position dimension per CTA instead of
    // eight pairs on eight lanes of every warp. Preserve 3D M-RoPE.
    __shared__ float2 phase[32];
    if (warp == 0) {
        const float inv = exp2f(-23.253496664211536f * float(2*lane) * (1.f/64.f));
        float sn, cs;
        sincosf(float(q4_mrope_pos(pos,lane)) * inv, &sn, &cs);
        phase[lane] = make_float2(sn,cs);
    }
    float v[8], sq = 0.f;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&uv)[i]);
        if (kv) { f.x *= kr; f.y *= kr; }
        v[2*i] = f.x;
        v[2*i+1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    const float r = rsqrtf(eng_warp_sum(sq) * (1.f/256.f) + eps);
    #pragma unroll
    for (int i=0; i<8; ++i)
        v[i] = v[i] * r * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&uw)[i]));
    __syncthreads();
    #pragma unroll
    for (int i=0; i<8; ++i) {
        float vp = __shfl_xor_sync(0xffffffffu, v[i], 4);
        if (lane < 8) {
            const float2 sc = phase[(lane&3)*8+i];
            v[i] = lane < 4 ? v[i]*sc.y - vp*sc.x : fmaf(v[i],sc.y,vp*sc.x);
        }
    }
    if (!kv) {
        uint4 out;
        #pragma unroll
        for (int i=0; i<4; ++i)
            reinterpret_cast<__nv_bfloat162*>(&out)[i] = __floats2bfloat162_rn(v[2*i],v[2*i+1]);
        reinterpret_cast<uint4*>(query + (row+t)*4096 + h*256)[lane] = out;
    } else if (pos < max_ctx) {
        uint2 k8, v8;
        #pragma unroll
        for (int i=0; i<8; ++i) {
            reinterpret_cast<__nv_fp8_e4m3*>(&k8)[i] = eng_f32_to_fp8_clamp(v[i]);
            float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&vv)[i]);
            reinterpret_cast<__nv_fp8_e4m3*>(&v8)[i] = eng_f32_to_fp8_clamp(x*vr);
        }
        const int off = pos * 512 + group*256 + lane*8;
        *reinterpret_cast<uint2*>(key+off) = k8;
        *reinterpret_cast<uint2*>(value+off) = v8;
    }
    __syncwarp();
    // This is scratch. The next producer overwrites every line before use.
    // The warp barrier guarantees that the vector loads are complete in all lanes.
    if (lane < 4) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(src + 64*lane) : "memory");
        if (kv) asm volatile("discard.global.L2 [%0], 128;" :: "l"(src + 512 + 64*lane) : "memory");
    }
}


// Direct TP1 large prefill. One warp per head, two groups per row.
// Never touch the interleaved gate. A 32-thread block commits K/V only
// (narrow projection or an earlier row in the terminal 16-query slab).
// The full block adds eight query warps. Reuse the same 32 phases for all.
template<class KV, bool PACK, bool QKV_FP8 = false>
__global__ void __launch_bounds__(288, 3)
w14_rope_k(const __nv_bfloat16* __restrict__ raw,
           const __nv_bfloat16* __restrict__ qw,
           const __nv_bfloat16* __restrict__ kw,
           __nv_bfloat16* __restrict__ query,
           KV* __restrict__ key, KV* __restrict__ value,
           const int32_t* __restrict__ base, int row, int stride, int M, int max_ctx,
           float kr, float vr, float eps) {
    constexpr bool BF = sizeof(KV)==2;
    static_assert(!BF || !PACK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = blockIdx.x & 1, t = blockIdx.x >> 1;
    const int pos = *base + row + t;
    const bool kv = warp == 0;
    const int h = group*8 + warp - 1;
    const size_t src_elem_off = size_t(t)*stride + (kv ? stride-1024 + group*256 : h*512);
    uint4 uv{}; uint2 uv8{};
    if constexpr (QKV_FP8) {
        const auto* src8 = reinterpret_cast<const uint8_t*>(raw) + src_elem_off;
        uv8 = reinterpret_cast<const uint2*>(src8)[lane];
    } else {
        uv = reinterpret_cast<const uint4*>(raw + src_elem_off)[lane];
    }
    const uint4 uw = reinterpret_cast<const uint4*>(kv ? kw : qw)[lane];
    __shared__ float2 phase[32];
    uint4 vv{}; uint2 vv8{};
    if (kv) {
        if constexpr (QKV_FP8) {
            const auto* src8 = reinterpret_cast<const uint8_t*>(raw) + src_elem_off + 512;
            vv8 = reinterpret_cast<const uint2*>(src8)[lane];
        } else {
            vv = reinterpret_cast<const uint4*>(raw + src_elem_off + 512)[lane];
        }
        const float inv = exp2f(-23.253496664211536f * float(2*lane) * (1.f/64.f));
        float sn, cs;
        sincosf(float(q4_mrope_pos(pos,lane)) * inv, &sn, &cs);
        phase[lane] = make_float2(sn,cs);
    }
    float v[8], sq = 0.f;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float2 f;
        if constexpr (QKV_FP8) {
            f = eng_decode_fp8x2_f2(reinterpret_cast<const uint16_t*>(&uv8)[i]);
        } else {
            f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&uv)[i]);
        }
        if (kv) { f.x *= kr; f.y *= kr; }
        v[2*i] = f.x;
        v[2*i+1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    const float r = rsqrtf(eng_warp_sum(sq) * (1.f/256.f) + eps);
    #pragma unroll
    for (int i=0; i<8; ++i) {
        v[i] = v[i] * r * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&uw)[i]));
        // Wave 13 BF16 KV rounds both Q and K *before* RoPE. FP8 KV does not.
        if constexpr (BF) v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const float vp = __shfl_xor_sync(0xffffffffu, v[i], 4);
        if (lane < 8) {
            const float2 sc = phase[(lane&3)*8+i];
            v[i] = lane < 4 ? v[i]*sc.y - vp*sc.x : fmaf(v[i],sc.y,vp*sc.x);
        }
    }
    if (!kv) {
        uint4 out;
        #pragma unroll
        for (int i=0; i<4; ++i)
            reinterpret_cast<__nv_bfloat162*>(&out)[i] = __floats2bfloat162_rn(v[2*i],v[2*i+1]);
        if constexpr (!PACK) {
            reinterpret_cast<uint4*>(query + (row+t)*4096 + h*256)[lane] = out;
        } else {
            // Match the consumer's BF16 boundary, amax, scale and FP8 values.
            // attn_q has 8192 bytes/row. Use 4096 bytes plus 16 float scales.
            // Consecutive queries for the same warp sit in adjacent 256B rows.
            float mx = 0.f;
            #pragma unroll
            for (int i=0; i<8; ++i) {
                v[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&out)[i]);
                mx = fmaxf(mx, fabsf(v[i]));
            }
            mx = eng_warp_max(mx);
            const float inv = mx>1.e-12f ? 256.f/mx : 0.f;
            const int qh = (((row+t)>>4)*16+h)*16 + ((row+t)&15);
            if (!lane) reinterpret_cast<float*>(query)[M*1024+qh] =
                mx>1.e-12f ? (mx*(1.f/256.f))*((1.f/16.f)*1.4426950408889634f) : 0.f;
            uint2 packed;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                uint16_t bits;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits)
                    : "f"(v[2*i]*inv), "f"(v[2*i+1]*inv));
                reinterpret_cast<uint16_t*>(&packed)[i] = bits;
            }
            reinterpret_cast<uint2*>(query)[qh*32+lane] = packed;
        }
    } else if (pos < max_ctx) {
        const int off = pos*512 + group*256 + lane*8;
        if constexpr (BF) {
            uint4 k16, v16 = vv;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                reinterpret_cast<__nv_bfloat162*>(&k16)[i] = __floats2bfloat162_rn(v[2*i],v[2*i+1]);
                if constexpr (QKV_FP8) {
                    float2 f = eng_decode_fp8x2_f2(reinterpret_cast<const uint16_t*>(&vv8)[i]);
                    reinterpret_cast<__nv_bfloat162*>(&v16)[i] = __floats2bfloat162_rn(f.x*vr, f.y*vr);
                } else if (vr != 1.f) {
                    float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&vv)[i]);
                    reinterpret_cast<__nv_bfloat162*>(&v16)[i] = __floats2bfloat162_rn(f.x*vr, f.y*vr);
                }
            }
            *reinterpret_cast<uint4*>(key+off) = k16;
            *reinterpret_cast<uint4*>(value+off) = v16;
        } else {
            uint2 k8, v8;
            if constexpr (QKV_FP8) {
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    reinterpret_cast<__nv_fp8_e4m3*>(&k8)[2*i]   = eng_f32_to_fp8_clamp(v[2*i]);
                    reinterpret_cast<__nv_fp8_e4m3*>(&k8)[2*i+1] = eng_f32_to_fp8_clamp(v[2*i+1]);
                    float2 f = eng_decode_fp8x2_f2(reinterpret_cast<const uint16_t*>(&vv8)[i]);
                    reinterpret_cast<__nv_fp8_e4m3*>(&v8)[2*i]   = eng_f32_to_fp8_clamp(f.x*vr);
                    reinterpret_cast<__nv_fp8_e4m3*>(&v8)[2*i+1] = eng_f32_to_fp8_clamp(f.y*vr);
                }
            } else {
                #pragma unroll
                for (int i=0; i<8; ++i) {
                    reinterpret_cast<__nv_fp8_e4m3*>(&k8)[i] = eng_f32_to_fp8_clamp(v[i]);
                    float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&vv)[i]);
                    reinterpret_cast<__nv_fp8_e4m3*>(&v8)[i] = eng_f32_to_fp8_clamp(x*vr);
                }
            }
            *reinterpret_cast<uint2*>(key+off) = k8;
            *reinterpret_cast<uint2*>(value+off) = v8;
        }
    }
}

// V8 Wave 8.8: 1-CTA-per-Token Vectorized BF16 KV Attention QKV RMSNorm + RoPE-64 + KV Store (M >= 2048, --kv-dtype bf16)
//   - Cuts CTA count by 18x (737,280 -> 40,960 CTAs across 10 layers at M=4096), removes 2.2M __syncthreads(),
//     and precomputes RoPE-64 sin/cos ONCE per token warp with 100% exact BF16 intermediate rounding!
__global__ void __launch_bounds__(256, 2)
attn_prep_qkv_rope_pf_bf16_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_base,
    int M, int HQ, int HKV, int max_ctx, float k_ratio, float v_ratio, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid  = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31 (each lane owns 8 elements = d0..d0+7!)
    const int pos_base   = *d_pos_base;
    const int rope_pos   = pos_base + t;
    const int kv_slot    = rope_pos;
    const int qgate_dim  = HQ * 512;
    const int kv_dim     = HKV * 256;
    const int qkv_stride = qgate_dim + 2 * kv_dim;
    const int n_heads    = HQ + HKV;

    float sn[8], cs[8];
    if (lane < 8) {
        const int rd_base = (lane & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rd = rd_base + i;
            const float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * rd) * (1.0f / 64.0f));
            sincosf(static_cast<float>(q4_mrope_pos(rope_pos, rd)) * inv_freq, &sn[i], &cs[i]);
        }
    }

    const uint4 qnw_u4 = reinterpret_cast<const uint4*>(q_nw)[lane];
    const uint4 knw_u4 = reinterpret_cast<const uint4*>(k_nw)[lane];
    const __nv_bfloat162* qnw_b2 = reinterpret_cast<const __nv_bfloat162*>(&qnw_u4);
    const __nv_bfloat162* knw_b2 = reinterpret_cast<const __nv_bfloat162*>(&knw_u4);
    float qnw_f[8], knw_f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 qf = __bfloat1622float2(qnw_b2[i]);
        const float2 kf = __bfloat1622float2(knw_b2[i]);
        qnw_f[2 * i] = 1.0f + qf.x; qnw_f[2 * i + 1] = 1.0f + qf.y;
        knw_f[2 * i] = 1.0f + kf.x; knw_f[2 * i + 1] = 1.0f + kf.y;
    }

    const __nv_bfloat16* row_qkv = qkv + static_cast<int64_t>(t) * qkv_stride;
    for (int h = wid; h < n_heads; h += 8) {
        if (h < HQ) {
            const __nv_bfloat16* src = row_qkv + h * 512;
            const uint4 q_u4 = reinterpret_cast<const uint4*>(src)[lane];
            if (gate_out != nullptr) {
                const uint4 g_u4 = reinterpret_cast<const uint4*>(src + 256)[lane];
                reinterpret_cast<uint4*>(gate_out + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = g_u4;
            }
            const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
            float v[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(qb2[i]);
                v[2 * i]     = f.x;
                v[2 * i + 1] = f.y;
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
            sq = eng_warp_sum(sq);
            const float rstd = rsqrtf(sq * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = __bfloat162float(__float2bfloat16_rn(v[i] * rstd * qnw_f[i]));
            }

            float vp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vp[i] = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] - vp[i] * sn[i];
            } else if (lane < 8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] + vp[i] * sn[i];
            }

            uint4 out_u4;
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ob2[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
            reinterpret_cast<uint4*>(q_out + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = out_u4;
        } else {
            const int kh = h - HQ;
            const __nv_bfloat16* ksrc = row_qkv + qgate_dim + kh * 256;
            const __nv_bfloat16* vsrc = row_qkv + qgate_dim + kv_dim + kh * 256;
            const uint4 k_u4 = reinterpret_cast<const uint4*>(ksrc)[lane];
            const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
            float v[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(kb2[i]);
                v[2 * i]     = f.x * k_ratio;
                v[2 * i + 1] = f.y * k_ratio;
                sq = fmaf(v[2 * i], v[2 * i], fmaf(v[2 * i + 1], v[2 * i + 1], sq));
            }
            sq = eng_warp_sum(sq);
            const float rstd = rsqrtf(sq * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = __bfloat162float(__float2bfloat16_rn(v[i] * rstd * knw_f[i]));
            }

            float vp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vp[i] = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] - vp[i] * sn[i];
            } else if (lane < 8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = v[i] * cs[i] + vp[i] * sn[i];
            }

            if (kv_slot < max_ctx) {
                uint4 k_out4;
                __nv_bfloat162* kob2 = reinterpret_cast<__nv_bfloat162*>(&k_out4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) kob2[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);

                uint4 v_u4 = reinterpret_cast<const uint4*>(vsrc)[lane];
                if (v_ratio != 1.0f) {
                    const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
                    uint4 v_out4;
                    __nv_bfloat162* vob2 = reinterpret_cast<__nv_bfloat162*>(&v_out4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 vf = __bfloat1622float2(vb2[i]);
                        vob2[i] = __floats2bfloat162_rn(vf.x * v_ratio, vf.y * v_ratio);
                    }
                    v_u4 = v_out4;
                }
                const int64_t kv_base = (static_cast<int64_t>(kv_slot) * HKV + kh) * 256;
                reinterpret_cast<uint4*>(k_cache + kv_base)[lane] = k_out4;
                reinterpret_cast<uint4*>(v_cache + kv_base)[lane] = v_u4;
            }
        }
    }
}


template <int M_W>
__global__ void __launch_bounds__(256, 2)
attn_causal_fp8_gqa_splitk_t_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask, // nullptr -> causal; else bitmask[M]
    int M, int HQ, int hq_off, int HKV, int hkv_off, int n_splits = ENG_ATTN_SPLIT_K
) {
    const int sp = blockIdx.x;
    const int kvg = blockIdx.y;
    const int mc = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h = global_kv_h - hkv_off;
    const int q_g0 = max(hq_off, global_kv_h * 8);
    const int q_g1 = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start = q_g0 - hq_off;
    const int nh = q_g1 - q_g0;

    const int h_local = wid;
    const bool active_warp = (h_local < nh);
    const int h = h_start + h_local;

    const int pos_base = *d_pos_base;
    const int total_len = pos_base + M;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int p_start = sp * chunk;
    const int p_end = min(total_len, p_start + chunk);

    if (p_start >= p_end) {
        if (active_warp) {
            #pragma unroll
            for (int u = 0; u < M_W; ++u) {
                int t = mc * M_W + u;
                if (t < M) {
                    const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                    if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                    float* po = part_o + idx * 256 + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) po[i] = 0.0f;
                }
            }
        }
        return;
    }

    const float scale = 1.0f / 16.0f;
    float qr[M_W][8];
    float acc[M_W][8];
    float m_i[M_W], l_i[M_W];
    uint64_t amask[M_W];

    if (active_warp) {
        #pragma unroll
        for (int u = 0; u < M_W; ++u) {
            m_i[u] = -1e30f; l_i[u] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[u][i] = 0.0f;
            int t = mc * M_W + u;
            if (t < M) {
                amask[u] = d_tree_anc_mask ? d_tree_anc_mask[t] : ((t >= 63) ? ~0ULL : ((1ULL << (t + 1)) - 1ULL));
                const uint4 qv = reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t) * HQ + h) * 256)[lane];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(qb[i]);
                    qr[u][2*i] = f.x * scale; qr[u][2*i+1] = f.y * scale;
                }
            } else {
                amask[u] = 0ULL;
            }
        }
    }

    __shared__ uint4 s_K[8][16];
    __shared__ uint4 s_V[8][16];

    for (int p_tile = p_start; p_tile < p_end; p_tile += 8) {
        const int n_rows = min(8, p_end - p_tile);
        const int total_u4 = n_rows * 16;
        for (int idx = tid; idx < total_u4; idx += blockDim.x) {
            int r = idx >> 4, c = idx & 15;
            const int64_t koff = (static_cast<int64_t>(p_tile + r) * HKV + kv_h) * 256;
            s_K[r][c] = reinterpret_cast<const uint4*>(k_cache + koff)[c];
            s_V[r][c] = reinterpret_cast<const uint4*>(v_cache + koff)[c];
        }
        __syncthreads();

        if (active_warp) {
            #pragma unroll 1
            for (int r = 0; r < n_rows; ++r) {
                const int pos = p_tile + r;
                const uint2 k2 = reinterpret_cast<const uint2*>(s_K[r])[lane];
                const uint2 v2 = reinterpret_cast<const uint2*>(s_V[r])[lane];
                float kf[8], vf[8];
                eng_unpack8_fp8_hw(k2, kf);
                eng_unpack8_fp8_hw(v2, vf);

                #pragma unroll
                for (int u = 0; u < M_W; ++u) {
                    int t = mc * M_W + u;
                    if (t < M) {
                        bool ok = (pos < pos_base) || (((amask[u] >> (pos - pos_base)) & 1ULL) != 0ULL);
                        if (ok) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) dot = fmaf(qr[u][i], kf[i], dot);
                            dot = eng_warp_sum(dot);
                            float m_new = fmaxf(m_i[u], dot);
                            float alpha = expf(m_i[u] - m_new);
                            float p = expf(dot - m_new);
                            l_i[u] = l_i[u] * alpha + p;
                            m_i[u] = m_new;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[u][i] = fmaf(p, vf[i], acc[u][i] * alpha);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_warp) {
        #pragma unroll
        for (int u = 0; u < M_W; ++u) {
            int t = mc * M_W + u;
            if (t < M) {
                const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = m_i[u]; part_l[idx] = l_i[u]; }
                float* po = part_o + idx * 256 + lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) po[i] = acc[u][i];
            }
        }
    }
}


// Milestone 9 / Phase 13D / Phase 18 Track D: Blackwell sm_121 Tensor Core Flash-Decoding (Dense OR Quest Page-Sparse!)
__global__ void __launch_bounds__(256, 2)
attn_causal_fp8_gqa_splitk_tc_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask,
    int M, int HQ, int hq_off, int HKV, int hkv_off, int n_splits = ENG_ATTN_SPLIT_K,
    const uint16_t* __restrict__ d_active_pages = nullptr,
    const int32_t* __restrict__ d_n_active_pages = nullptr
) {
    const int sp = blockIdx.x;
    const int kvg = blockIdx.y;
    const int t0 = blockIdx.z * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h = global_kv_h - hkv_off;
    const int q_g0 = max(hq_off, global_kv_h * 8);
    const int q_g1 = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start = q_g0 - hq_off;
    const int nh = q_g1 - q_g0;

    const bool active_warp = (wid < nh);
    const int h = h_start + wid;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int pos_base = *d_pos_base;
    const int total_len = pos_base + M;
    const int n_act_pg = (d_n_active_pages != nullptr) ? d_n_active_pages[kvg] : -1;
    const bool use_sparse = (n_act_pg >= 0);

    int p_start = 0, p_end = 0;
    int sp_t0 = 0, sp_t1 = 0;
    if (!use_sparse) {
        const int chunk = (total_len + n_splits - 1) / n_splits;
        p_start = sp * chunk;
        p_end = min(total_len, p_start + chunk);
    } else {
        const int n_act_tiles = n_act_pg * (ENG_KV_PAGE_SZ / 16);
        const int t_chunk = (n_act_tiles + n_splits - 1) / n_splits;
        sp_t0 = sp * t_chunk;
        sp_t1 = min(n_act_tiles, sp_t0 + t_chunk);
    }

    const bool empty_split = (!use_sparse) ? (p_start >= p_end) : (sp != 0 && sp_t0 >= sp_t1);
    if (empty_split) {
        if (active_warp) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int t = t0 + u;
                if (t < M) {
                    const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                    if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                    float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                    po4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[16][2];
    float o0[16], o1[16], o2[16], o3[16];
    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;

    __shared__ uint4 s_KV[2][16][32]; // 16 KB XOR-swizzled: [0]=K (reused for epilogue), [1]=V (2 barriers/tile!)
    __shared__ __half2 s_P[8][16][4]; // 1 KB (0 bank conflicts, supports up to 8 warps!)
    __shared__ uint64_t s_amask[8];   // 64 B: supports M <= 64!

    if (tid < 8) {
        int qm = t0 + tid;
        s_amask[tid] = (qm < M) ? (d_tree_anc_mask ? d_tree_anc_mask[qm] : ((qm >= 63) ? ~0ULL : ((1ULL << (qm + 1)) - 1ULL))) : 0ULL;
    }

    if (active_warp) {
        const int t_q = t0 + gid;
        const __nv_bfloat16* qp = (t_q < M) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f;
            if (qp) {
                __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
                __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
                float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
                __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
                memcpy(&q_b[d][0], &h0, 4);
                memcpy(&q_b[d][1], &h1, 4);
            } else {
                q_b[d][0] = 0u; q_b[d][1] = 0u;
            }
        }
    }

    auto process_tile = [&](int p_tile, int n_rows) {
        for (int idx = tid; idx < 256; idx += blockDim.x) {
            const int r = idx >> 4, c16 = idx & 15;
            const int c4_0 = (c16 * 2) ^ (r & 7);
            const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
            if (r < n_rows) {
                const int64_t row_off = (static_cast<int64_t>(p_tile + r) * HKV + kv_h) * 256;
                __half2 hv[8];
                {
                    const uint4 raw_k = eng_ld_cs_u4(reinterpret_cast<const uint4*>(k_cache + row_off) + c16);
                    eng_unpack4_fp8_h2_hw(raw_k.x, &hv[0]);
                    eng_unpack4_fp8_h2_hw(raw_k.y, &hv[2]);
                    eng_unpack4_fp8_h2_hw(raw_k.z, &hv[4]);
                    eng_unpack4_fp8_h2_hw(raw_k.w, &hv[6]);
                    s_KV[0][r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
                    s_KV[0][r][c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
                }
                {
                    const uint4 raw_v = eng_ld_cs_u4(reinterpret_cast<const uint4*>(v_cache + row_off) + c16);
                    eng_unpack4_fp8_h2_hw(raw_v.x, &hv[0]);
                    eng_unpack4_fp8_h2_hw(raw_v.y, &hv[2]);
                    eng_unpack4_fp8_h2_hw(raw_v.z, &hv[4]);
                    eng_unpack4_fp8_h2_hw(raw_v.w, &hv[6]);
                    s_KV[1][r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
                    s_KV[1][r][c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
                }
            } else {
                s_KV[0][r][c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[0][r][c4_1] = make_uint4(0, 0, 0, 0);
                s_KV[1][r][c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[1][r][c4_1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (active_warp) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const int ld_r = lane & 15, ld_hi = lane >> 4;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
            }

            const int q0 = t0 + t4 * 2, q1 = q0 + 1;
            const uint64_t amask0 = s_amask[t4 * 2];
            const uint64_t amask1 = s_amask[t4 * 2 + 1];
            const int pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
            const bool ok0_lo = (gid < n_rows) && (q0 < M) && ((pos_lo < pos_base) || ((pos_lo - pos_base < 64) && (((amask0 >> (pos_lo - pos_base)) & 1ULL) != 0ULL)));
            const bool ok1_lo = (gid < n_rows) && (q1 < M) && ((pos_lo < pos_base) || ((pos_lo - pos_base < 64) && (((amask1 >> (pos_lo - pos_base)) & 1ULL) != 0ULL)));
            const bool ok0_hi = (gid + 8 < n_rows) && (q0 < M) && ((pos_hi < pos_base) || ((pos_hi - pos_base < 64) && (((amask0 >> (pos_hi - pos_base)) & 1ULL) != 0ULL)));
            const bool ok1_hi = (gid + 8 < n_rows) && (q1 < M) && ((pos_hi < pos_base) || ((pos_hi - pos_base < 64) && (((amask1 >> (pos_hi - pos_base)) & 1ULL) != 0ULL)));
            if (!ok0_lo) s0 = -1e20f;
            if (!ok1_lo) s1 = -1e20f;
            if (!ok0_hi) s2 = -1e20f;
            if (!ok1_hi) s3 = -1e20f;

            float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
            }
            const bool v0 = (mt0 > -1e19f);
            const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
            const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
            const float p0 = (v0 && ok0_lo) ? eng_exp2f(s0 - m_new0) : 0.0f;
            const float p2 = (v0 && ok0_hi) ? eng_exp2f(s2 - m_new0) : 0.0f;
            float lt0 = p0 + p2;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
            if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

            const bool v1 = (mt1 > -1e19f);
            const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
            const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
            const float p1 = (v1 && ok1_lo) ? eng_exp2f(s1 - m_new1) : 0.0f;
            const float p3 = (v1 && ok1_hi) ? eng_exp2f(s3 - m_new1) : 0.0f;
            float lt1 = p1 + p3;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
            if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }
            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o0[d] *= alpha0; o2[d] *= alpha0;
                    o1[d] *= alpha1; o3[d] *= alpha1;
                }
            }
            s_P[wid][gid][t4]     = __floats2half2_rn(p0, p1);
            s_P[wid][gid + 8][t4] = __floats2half2_rn(p2, p3);
            __syncwarp();
            uint32_t pb0, pb1;
            eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
            const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
            }
        }
        __syncthreads();
    };

    if (!use_sparse) {
        #pragma unroll 1
        for (int p_tile = p_start; p_tile < p_end; p_tile += 16) {
            process_tile(p_tile, min(16, p_end - p_tile));
        }
    } else {
        const uint16_t* pg_list = d_active_pages + static_cast<int64_t>(kvg) * ENG_KV_MAX_ACT_PAGES;
        #pragma unroll 1
        for (int ti = sp_t0; ti < sp_t1; ++ti) {
            const int pg = static_cast<int>(pg_list[ti >> 2]);
            process_tile(pg * ENG_KV_PAGE_SZ + (ti & 3) * 16, 16);
        }
        if (sp == 0) {
            const int tail_start = (pos_base / ENG_KV_PAGE_SZ) * ENG_KV_PAGE_SZ;
            #pragma unroll 1
            for (int p_tile = tail_start; p_tile < total_len; p_tile += 16) {
                process_tile(p_tile, min(16, total_len - p_tile));
            }
        }
    }

    if (active_warp) {
        const int q0 = t0 + t4 * 2, q1 = q0 + 1;
        if (gid == 0) {
            if (q0 < M) {
                const int64_t idx0 = (static_cast<int64_t>(q0) * HQ + h) * n_splits + sp;
                part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
                part_l[idx0] = l_i0;
            }
            if (q1 < M) {
                const int64_t idx1 = (static_cast<int64_t>(q1) * HQ + h) * n_splits + sp;
                part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
                part_l[idx1] = l_i1;
            }
        }
        float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256; // 8 warps * 256 floats = 8 KB == sizeof(s_KV[0])!
        for (int u = 0; u < 8; ++u) {
            const int t = t0 + u;
            if (t >= M) break;
            if (t4 == (u >> 1)) {
                const bool odd = (u & 1) != 0;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s_out[d * 16 + gid]     = odd ? o1[d] : o0[d];
                    s_out[d * 16 + gid + 8] = odd ? o3[d] : o2[d];
                }
            }
            __syncwarp();
            const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
            float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
            const float4* so4 = reinterpret_cast<const float4*>(s_out);
            po4[lane]      = so4[lane];
            po4[32 + lane] = so4[32 + lane];
            __syncwarp();
        }
    }
}

// Phase 19A-v2: Blackwell sm_121 cp.async 16B Helpers (2-Stage Raw FP8 KV Software Pipeline!)
__device__ __forceinline__ void eng_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    if (pred) {
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}
__device__ __forceinline__ void eng_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void eng_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Phase 19A-v7 / v31 Track #2: Zero-Spill Split K/V 2-Slot cp.async Pipelined Single-Pass Multi-Tile Blackwell sm_121 TC Flash-Decoding
// (ZT=1: M=2..8, ZT=2: M=9..16, ZT=3: M=17..24!)
// - Grid = 24 splits x 2 KVg = 48 CTAs = 1 CTA/SM on GB10 (48 SMs), so launch_bounds(256, 1) gives 255 regs/thread & 0 B spills!
// - Alternates 4 KB raw-FP8 cp.async.cg.shared.global (bypasses L1!) into 8 KB s_raw[2] (slot 0=K, slot 1=V).
// - ZT=1,2: 100% registers + fast register loop geometry, 0 B dynamic SMEM, 4 barriers/tile, 0 B spills!
// - ZT=3 (v31): ZERO __ldg(Q) in KV loop, ZERO BF16->FP16 in KV loop, ZERO s_O2_tail SMEM RMW (ALL 192 o[3][16][4] in RF!),
//   dedicated 2 KB s_P_sep (4 CTA barriers/tile!), 79,872 B dyn SMEM (64 KB s_Q12 + 14 KB s_Q0_hi; total 99,984 B <= 101,376 B)!
template <int ZT>
__global__ void __launch_bounds__(256, 1)
attn_causal_fp8_gqa_splitk_tc_mp_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask,
    int M, int HQ, int hq_off, int HKV, int hkv_off, int n_splits = ENG_ATTN_SPLIT_K,
    const uint16_t* __restrict__ d_active_pages = nullptr,
    const int32_t* __restrict__ d_n_active_pages = nullptr
) {
    const int sp = blockIdx.x;
    const int kvg = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h = global_kv_h - hkv_off;
    const int q_g0 = max(hq_off, global_kv_h * 8);
    const int q_g1 = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start = q_g0 - hq_off;
    const int nh = q_g1 - q_g0;

    const bool active_warp = (wid < nh);
    const int h = h_start + wid;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int pos_base = *d_pos_base;
    const int total_len = pos_base + M;
    const int n_act_pg = (d_n_active_pages != nullptr) ? d_n_active_pages[kvg] : -1;
    const bool use_sparse = (n_act_pg >= 0);

    int p_start = 0, p_end = 0;
    int sp_t0 = 0, sp_t1 = 0;
    if (!use_sparse) {
        const int chunk = (total_len + n_splits - 1) / n_splits;
        p_start = sp * chunk;
        p_end = min(total_len, p_start + chunk);
    } else {
        const int n_act_tiles = n_act_pg * (ENG_KV_PAGE_SZ / 16);
        const int t_chunk = (n_act_tiles + n_splits - 1) / n_splits;
        sp_t0 = sp * t_chunk;
        sp_t1 = min(n_act_tiles, sp_t0 + t_chunk);
    }

    const bool empty_split = (!use_sparse) ? (p_start >= p_end) : (sp != 0 && sp_t0 >= sp_t1);
    if (empty_split) {
        if (active_warp) {
            for (int t = 0; t < M; ++t) {
                const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                po4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr int REG_Q_ZT = (ZT <= 2) ? ZT : 1;
    constexpr int REG_Q0_D = (ZT == 3) ? 9 : 16; // ZT=3: q[0][0..8] in 18 regs + q[0][9..15] in 14 KB s_Q0_hi SMEM (ZERO __ldg!)

    // ZT==3 dynamic SMEM = 79,872 B (0 B for ZT=1,2! Total 99,984 B <= 101,376 B!):
    //   [0..65535]:     uint2 s_Q12[8 warps][2 (zt=1,2)][16 d][32 lanes] = 65,536 B (0-way bank conflict!)
    //   [65536..79871]: uint2 s_Q0_hi[8 warps][7 (d=9..15)][32 lanes]    = 14,336 B (0-way bank conflict!)
    extern __shared__ uint32_t s_dyn[];
    uint2* s_Q12   = reinterpret_cast<uint2*>(s_dyn);
    uint2* s_Q0_hi = s_Q12 + 8192;

    __shared__ alignas(16) uint4    s_raw[2][16][16];  // 8,192 B: slot 0 = raw FP8 K, slot 1 = raw FP8 V (cp.async.cg target!)
    __shared__ alignas(16) uint4    s_KV[16][32];      // 8,192 B XOR-swizzled FP16: reused for K -> V -> epilogue s_out!
    __shared__ alignas(16) __half2  s_P[8][16][4];     // 2,048 B dedicated s_P for ALL ZT=1,2,3 -> 4 CTA barriers/tile!
    __shared__ alignas(16) float    s_ML[8][ZT][4][4]; // 512/1024/1536 B: [wid][zt][t4][{m0,l0,m1,l1}]
    __shared__ alignas(16) uint32_t s_amask[24];       // 96 B
    __shared__ alignas(16) int      s_cfg[12];         // 48 B: used by ZT==3 only for zero-spill!

    if (tid < 24) {
        s_amask[tid] = (tid < M) ? (d_tree_anc_mask ? static_cast<uint32_t>(d_tree_anc_mask[tid]) : ((tid >= 31) ? 0xFFFFFFFFu : ((1u << (tid + 1)) - 1u))) : 0u;
    }
    const int n_main_tiles = (!use_sparse) ? ((p_end - p_start + 15) >> 4) : (sp_t1 - sp_t0);
    const int tail_start = (pos_base / ENG_KV_PAGE_SZ) * ENG_KV_PAGE_SZ;
    const int n_tail_tiles = (use_sparse && sp == 0 && tail_start < total_len) ? ((total_len - tail_start + 15) >> 4) : 0;
    const int n_tot_tiles = n_main_tiles + n_tail_tiles;
    const uint16_t* pg_list = use_sparse ? (d_active_pages + static_cast<int64_t>(kvg) * ENG_KV_MAX_ACT_PAGES) : nullptr;
    if constexpr (ZT == 3) {
        if (tid == 0) {
            s_cfg[0] = pos_base; s_cfg[1] = total_len; s_cfg[2] = p_start; s_cfg[3] = p_end;
            s_cfg[4] = sp_t0; s_cfg[5] = n_main_tiles; s_cfg[6] = tail_start; s_cfg[7] = n_tot_tiles;
            s_cfg[8] = kv_h; s_cfg[9] = use_sparse ? 1 : 0; s_cfg[10] = nh; s_cfg[11] = h_start;
        }
        __syncthreads();
    }

    // ALL ZT tiles x 16 d-slices x 4 FP32 = 64/128/192 regs -> 100% IN REGISTERS (ZERO s_O2_tail SMEM RMW!)
    float o0[ZT][16], o1[ZT][16], o2[ZT][16], o3[ZT][16];
    #pragma unroll
    for (int zt = 0; zt < ZT; ++zt) {
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[zt][d] = 0.0f; o1[zt][d] = 0.0f; o2[zt][d] = 0.0f; o3[zt][d] = 0.0f;
        }
    }

    if (active_warp && gid == 0) {
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            s_ML[wid][zt][t4][0] = -1e30f; s_ML[wid][zt][t4][1] = 0.0f;
            s_ML[wid][zt][t4][2] = -1e30f; s_ML[wid][zt][t4][3] = 0.0f;
        }
    }

    // Preload & pre-scale ALL Q queries ONCE before the KV loop (ZERO __ldg & ZERO BF16-conv inside loop!)
    uint32_t q_b[REG_Q_ZT][REG_Q0_D][2];
    if (active_warp) {
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            const int t_q = zt * 8 + gid;
            const __nv_bfloat16* qp = (t_q < M) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t b_lo = 0u, b_hi = 0u;
                if (qp) {
                    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
                    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
                    float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                    __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
                    __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
                    memcpy(&b_lo, &h0, 4);
                    memcpy(&b_hi, &h1, 4);
                }
                if (zt < REG_Q_ZT && d < REG_Q0_D) {
                    q_b[zt][d][0] = b_lo;
                    q_b[zt][d][1] = b_hi;
                } else if constexpr (ZT == 3) {
                    if (zt == 0) {
                        s_Q0_hi[((wid * (16 - REG_Q0_D) + (d - REG_Q0_D)) * 32) + lane] = make_uint2(b_lo, b_hi);
                    } else {
                        s_Q12[(((wid * 2 + (zt - 1)) * 16 + d) * 32) + lane] = make_uint2(b_lo, b_hi);
                    }
                }
            }
        }
    }

    auto issue_cp_half = [&](int slot, const __nv_fp8_e4m3* cache_ptr, int p_tile, int n_rows) {
        const int kv_h_s = (ZT == 3) ? s_cfg[8] : kv_h;
        for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int r = idx >> 4, c16 = idx & 15;
            const bool valid = (r < n_rows);
            const int64_t row_off = valid ? ((static_cast<int64_t>(p_tile + r) * HKV + kv_h_s) * 256) : 0;
            eng_cp_async_cg_16(&s_raw[slot][r][c16], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c16, valid);
        }
        eng_cp_async_commit();
    };

    auto unpack_raw_to_sKV = [&](int slot) {
        for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int r = idx >> 4, c16 = idx & 15;
            const int c4_0 = (c16 * 2) ^ (r & 7);
            const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
            const uint4 raw = s_raw[slot][r][c16];
            __half2 hv[4];
            eng_unpack4_fp8_h2_hw(raw.x, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
            s_KV[r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
            eng_unpack4_fp8_h2_hw(raw.z, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw.w, &hv[2]);
            s_KV[r][c4_1] = *reinterpret_cast<const uint4*>(&hv[0]);
        }
    };

    auto tile_geom = [&](int k, int& out_p, int& out_nr) {
        if constexpr (ZT == 3) {
            if (!s_cfg[9]) {
                out_p = s_cfg[2] + k * 16;
                out_nr = min(16, s_cfg[3] - out_p);
            } else if (k < s_cfg[5]) {
                const int ti = s_cfg[4] + k;
                const uint16_t* pg_l = d_active_pages + static_cast<int64_t>(blockIdx.y) * ENG_KV_MAX_ACT_PAGES;
                const int pg = static_cast<int>(pg_l[ti >> 2]);
                out_p = pg * ENG_KV_PAGE_SZ + (ti & 3) * 16;
                out_nr = 16;
            } else {
                out_p = s_cfg[6] + (k - s_cfg[5]) * 16;
                out_nr = min(16, s_cfg[1] - out_p);
            }
        } else {
            if (!use_sparse) {
                out_p = p_start + k * 16;
                out_nr = min(16, p_end - out_p);
            } else if (k < n_main_tiles) {
                const int ti = sp_t0 + k;
                const int pg = static_cast<int>(pg_list[ti >> 2]);
                out_p = pg * ENG_KV_PAGE_SZ + (ti & 3) * 16;
                out_nr = 16;
            } else {
                out_p = tail_start + (k - n_main_tiles) * 16;
                out_nr = min(16, total_len - out_p);
            }
        }
    };

    const int n_loop_tiles = (ZT == 3) ? s_cfg[7] : n_tot_tiles;
    if (n_loop_tiles > 0) {
        {
            int p0, nr0;
            tile_geom(0, p0, nr0);
            issue_cp_half(0, k_cache, p0, nr0); // Group 0: K[0] -> slot 0
            issue_cp_half(1, v_cache, p0, nr0); // Group 1: V[0] -> slot 1
        }
        const volatile int* vs_cfg = s_cfg;
        #pragma unroll 1
        for (int k = 0; k < ((ZT == 3) ? vs_cfg[7] : n_tot_tiles); ++k) {
            const int w_id = (ZT == 3) ? (threadIdx.x >> 5) : wid;
            const int ln = (ZT == 3) ? (threadIdx.x & 31) : lane;
            const bool act_w = (ZT == 3) ? (w_id < vs_cfg[10]) : active_warp;
            const bool has_nxt = (k + 1 < ((ZT == 3) ? vs_cfg[7] : n_tot_tiles));

            // --- Phase 1: Unpack K[k], prefetch K[k+1], compute Q @ K[k]^T + online softmax ---
            eng_cp_async_wait<1>(); // K[k] ready in slot 0 while V[k] streams into slot 1!
            __syncthreads();
            unpack_raw_to_sKV(0);
            __syncthreads();
            if (has_nxt) {
                int pn, nrn;
                tile_geom(k + 1, pn, nrn);
                issue_cp_half(0, k_cache, pn, nrn); // K[k+1] overlaps Q@K[k]^T + softmax!
            }

            float s0[ZT], s1[ZT], s2[ZT], s3[ZT];
            if (act_w) {
                const int ld_r = ln & 15, ld_hi = ln >> 4;
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) { s0[zt] = 0.0f; s1[zt] = 0.0f; s2[zt] = 0.0f; s3[zt] = 0.0f; }
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    uint32_t a0, a1, a2, a3;
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                    if constexpr (ZT < 3) {
                        #pragma unroll
                        for (int zt = 0; zt < ZT; ++zt) {
                            eng_mma_m16n8k16_f32_f16(s0[zt], s1[zt], s2[zt], s3[zt], a0, a1, a2, a3, q_b[zt][d][0], q_b[zt][d][1]);
                        }
                    } else {
                        if (d < REG_Q0_D) {
                            eng_mma_m16n8k16_f32_f16(s0[0], s1[0], s2[0], s3[0], a0, a1, a2, a3, q_b[0][d][0], q_b[0][d][1]);
                        } else {
                            const uint2 q0v = s_Q0_hi[((w_id * (16 - REG_Q0_D) + (d - REG_Q0_D)) * 32) + ln];
                            eng_mma_m16n8k16_f32_f16(s0[0], s1[0], s2[0], s3[0], a0, a1, a2, a3, q0v.x, q0v.y);
                        }
                        const uint2 q1v = s_Q12[(((w_id * 2 + 0) * 16 + d) * 32) + ln];
                        eng_mma_m16n8k16_f32_f16(s0[1], s1[1], s2[1], s3[1], a0, a1, a2, a3, q1v.x, q1v.y);
                        const uint2 q2v = s_Q12[(((w_id * 2 + 1) * 16 + d) * 32) + ln];
                        eng_mma_m16n8k16_f32_f16(s0[2], s1[2], s2[2], s3[2], a0, a1, a2, a3, q2v.x, q2v.y);
                    }
                }
            }

            uint32_t pb0[ZT], pb1[ZT];
            if (act_w) {
                int pk, nrk;
                tile_geom(k, pk, nrk);
                const int g_id = ln >> 2, t_4 = ln & 3;
                const int pb_cfg = (ZT == 3) ? s_cfg[0] : pos_base;
                const bool full_past = (nrk == 16) && (pk + 16 <= pb_cfg);
                const int pos_lo = pk + g_id, pos_hi = pk + g_id + 8;
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) {
                    const int q0 = zt * 8 + t_4 * 2, q1 = q0 + 1;
                    bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
                    if (full_past) {
                        ok0_lo = ok0_hi = (q0 < M);
                        ok1_lo = ok1_hi = (q1 < M);
                    } else {
                        const uint32_t amask0 = s_amask[q0];
                        const uint32_t amask1 = s_amask[q1];
                        ok0_lo = (g_id < nrk) && (q0 < M) && ((pos_lo < pb_cfg) || (((amask0 >> (pos_lo - pb_cfg)) & 1u) != 0u));
                        ok1_lo = (g_id < nrk) && (q1 < M) && ((pos_lo < pb_cfg) || (((amask1 >> (pos_lo - pb_cfg)) & 1u) != 0u));
                        ok0_hi = (g_id + 8 < nrk) && (q0 < M) && ((pos_hi < pb_cfg) || (((amask0 >> (pos_hi - pb_cfg)) & 1u) != 0u));
                        ok1_hi = (g_id + 8 < nrk) && (q1 < M) && ((pos_hi < pb_cfg) || (((amask1 >> (pos_hi - pb_cfg)) & 1u) != 0u));
                    }
                    if (!ok0_lo) s0[zt] = -1e20f;
                    if (!ok1_lo) s1[zt] = -1e20f;
                    if (!ok0_hi) s2[zt] = -1e20f;
                    if (!ok1_hi) s3[zt] = -1e20f;

                    float mt0 = fmaxf(s0[zt], s2[zt]), mt1 = fmaxf(s1[zt], s3[zt]);
                    #pragma unroll
                    for (int off = 4; off <= 16; off <<= 1) {
                        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                    }
                    float m_i0 = s_ML[w_id][zt][t_4][0], l_i0 = s_ML[w_id][zt][t_4][1];
                    float m_i1 = s_ML[w_id][zt][t_4][2], l_i1 = s_ML[w_id][zt][t_4][3];

                    const bool v0 = (mt0 > -1e19f);
                    const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
                    const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
                    const float p0_w = (v0 && ok0_lo) ? eng_exp2f(s0[zt] - m_new0) : 0.0f;
                    const float p2_w = (v0 && ok0_hi) ? eng_exp2f(s2[zt] - m_new0) : 0.0f;
                    float lt0 = p0_w + p2_w;
                    #pragma unroll
                    for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                    if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

                    const bool v1 = (mt1 > -1e19f);
                    const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
                    const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
                    const float p1_w = (v1 && ok1_lo) ? eng_exp2f(s1[zt] - m_new1) : 0.0f;
                    const float p3_w = (v1 && ok1_hi) ? eng_exp2f(s3[zt] - m_new1) : 0.0f;
                    float lt1 = p1_w + p3_w;
                    #pragma unroll
                    for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                    if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

                    if (g_id == 0) {
                        s_ML[w_id][zt][t_4][0] = m_i0; s_ML[w_id][zt][t_4][1] = l_i0;
                        s_ML[w_id][zt][t_4][2] = m_i1; s_ML[w_id][zt][t_4][3] = l_i1;
                    }
                    if (alpha0 != 1.0f || alpha1 != 1.0f) {
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            o0[zt][d] *= alpha0; o2[zt][d] *= alpha0;
                            o1[zt][d] *= alpha1; o3[zt][d] *= alpha1;
                        }
                    }
                    s_P[w_id][g_id][t_4]     = __floats2half2_rn(p0_w, p1_w);
                    s_P[w_id][g_id + 8][t_4] = __floats2half2_rn(p2_w, p3_w);
                    __syncwarp();
                    eng_ldmatrix_x2_trans(pb0[zt], pb1[zt], &s_P[w_id][ln & 15][0]);
                    __syncwarp();
                }
            }

            // --- Phase 2: Unpack V[k], prefetch V[k+1], compute P @ V[k] ---
            if (has_nxt) { eng_cp_async_wait<1>(); } else { eng_cp_async_wait<0>(); }
            __syncthreads(); // V[k] ready in slot 1 AND all warps done reading s_KV!
            unpack_raw_to_sKV(1);
            __syncthreads();
            if (has_nxt) {
                int pn, nrn;
                tile_geom(k + 1, pn, nrn);
                issue_cp_half(1, v_cache, pn, nrn); // V[k+1] overlaps P@V[k]!
            }

            if (act_w) {
                const int tv_r = (ln & 7) + ((ln >> 4) * 8), tv_hi = (ln >> 3) & 1;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    uint32_t a0, a1, a2, a3;
                    eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                    #pragma unroll
                    for (int zt = 0; zt < ZT; ++zt) {
                        eng_mma_m16n8k16_f32_f16(o0[zt][d], o1[zt][d], o2[zt][d], o3[zt][d], a0, a1, a2, a3, pb0[zt], pb1[zt]);
                    }
                }
            }
        }
        __syncthreads(); // Ensure all warps done reading V from s_KV before epilogue reuses s_KV!
    }

    {
        const int w_id = (ZT == 3) ? (threadIdx.x >> 5) : wid;
        const int ln = (ZT == 3) ? (threadIdx.x & 31) : lane;
        const int g_id = ln >> 2, t_4 = ln & 3;
        const int h_ep = (ZT == 3) ? (s_cfg[11] + w_id) : h;
        const int sp_ep = blockIdx.x;
        if (w_id < ((ZT == 3) ? s_cfg[10] : nh)) {
            float* s_out = reinterpret_cast<float*>(&s_KV[0][0]) + w_id * 256;
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                const int t0 = zt * 8;
                const int q0 = t0 + t_4 * 2, q1 = q0 + 1;
                if (g_id == 0) {
                    const float m0 = s_ML[w_id][zt][t_4][0], l0 = s_ML[w_id][zt][t_4][1];
                    const float m1 = s_ML[w_id][zt][t_4][2], l1 = s_ML[w_id][zt][t_4][3];
                    if (q0 < M) {
                        const int64_t idx0 = (static_cast<int64_t>(q0) * HQ + h_ep) * n_splits + sp_ep;
                        part_m[idx0] = (m0 > -1e19f) ? (m0 * LN2) : -1e30f;
                        part_l[idx0] = l0;
                    }
                    if (q1 < M) {
                        const int64_t idx1 = (static_cast<int64_t>(q1) * HQ + h_ep) * n_splits + sp_ep;
                        part_m[idx1] = (m1 > -1e19f) ? (m1 * LN2) : -1e30f;
                        part_l[idx1] = l1;
                    }
                }
                for (int u = 0; u < 8; ++u) {
                    const int t = t0 + u;
                    if (t >= M) break;
                    if (t_4 == (u >> 1)) {
                        const bool odd = (u & 1) != 0;
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            s_out[d * 16 + g_id]     = odd ? o1[zt][d] : o0[zt][d];
                            s_out[d * 16 + g_id + 8] = odd ? o3[zt][d] : o2[zt][d];
                        }
                    }
                    __syncwarp();
                    const int64_t idx = (static_cast<int64_t>(t) * HQ + h_ep) * n_splits + sp_ep;
                    float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                    const float4* so4 = reinterpret_cast<const float4*>(s_out);
                    po4[ln]      = so4[ln];
                    po4[32 + ln] = so4[32 + ln];
                    __syncwarp();
                }
            }
        }
    }
}

static constexpr size_t ENG_MP3_DYN_SMEM_BYTES = 79872; // 65,536 B s_Q12 + 14,336 B s_Q0_hi (total 99,984 B <= 101,376 B!)

static inline void launch_attn_causal_fp8_gqa_splitk_tc(
    const __nv_bfloat16* q, const __nv_fp8_e4m3* kc, const __nv_fp8_e4m3* vc,
    float* part_o, float* part_m, float* part_l,
    const int32_t* d_pos_base, const uint64_t* t_msk,
    int M, int HQ, int hq_off, int HKV, int hkv_off,
    int attn_ns, int num_kvg, int max_nh,
    const uint16_t* active_pages, const int32_t* n_active_pages,
    bool singlepass, cudaStream_t stream
) {
    static bool s_mp3_attr_set = false;
    if (singlepass && M >= 2 && M <= 24) {
        dim3 ga1(attn_ns, num_kvg, 1);
        if (M <= 8) {
            eng_launch_pdl(ga1, max_nh * 32, 0, stream, attn_causal_fp8_gqa_splitk_tc_mp_k<1>,
                q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
                M, HQ, hq_off, HKV, hkv_off, attn_ns, active_pages, n_active_pages);
        } else if (M <= 16) {
            attn_causal_fp8_gqa_splitk_tc_mp_k<2><<<ga1, max_nh * 32, 0, stream>>>(
                q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
                M, HQ, hq_off, HKV, hkv_off, attn_ns, active_pages, n_active_pages);
        } else {
            if (!s_mp3_attr_set) {
                ENG_CUDA_CHECK(cudaFuncSetAttribute(
                    attn_causal_fp8_gqa_splitk_tc_mp_k<3>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    ENG_MP3_DYN_SMEM_BYTES));
                s_mp3_attr_set = true;
            }
            attn_causal_fp8_gqa_splitk_tc_mp_k<3><<<ga1, max_nh * 32, ENG_MP3_DYN_SMEM_BYTES, stream>>>(
                q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
                M, HQ, hq_off, HKV, hkv_off, attn_ns, active_pages, n_active_pages);
        }
    } else {
        dim3 ga1(attn_ns, num_kvg, (M + 7) / 8);
        attn_causal_fp8_gqa_splitk_tc_k<<<ga1, max_nh * 32, 0, stream>>>(
            q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
            M, HQ, hq_off, HKV, hkv_off, attn_ns, active_pages, n_active_pages);
    }
}

static constexpr size_t ENG_BF16_MP2_DYN_SMEM_BYTES = 32768; // 8 warps * 16 d * 32 lanes * sizeof(uint2)

// V8 Exact BF16 KV GQA Split-K Blackwell TC Flash-Decoding (<= 2050 tokens, M=1..64, ZT in {1, 2}!)
// Single-pass GQA-across-M KV reuse (ZT=2 shares 1 KV load across 16 query rows x 8 Q-heads = 128 queries!)
// + cp.async 16B double-buffered DMA + Exact BF16xBF16->FP32 Q@K^T + 2-term Ozaki BF16 split P=P_hi+P_lo P@V!
template <int ZT = 1>
__global__ void __launch_bounds__(256, (ZT == 1 ? 2 : 1))
attn_causal_bf16_gqa_splitk_tc_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask,
    int M, int HQ, int hq_off, int HKV, int hkv_off, int n_splits
) {
    static_assert(ZT == 1 || ZT == 2, "ZT must be 1 or 2");
    extern __shared__ uint2 s_Q1_bf16[];

    const int sp      = blockIdx.x;
    const int kvg     = blockIdx.y;
    const int t0_base = blockIdx.z * (8 * ZT);
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2, t4 = lane & 3;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h        = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int pos_base  = *d_pos_base;
    const int total_len = pos_base + M;
    const int p_first   = sp * 16;
    const int p_stride  = n_splits * 16;

    if (p_first >= total_len) {
        if (active_warp) {
            #pragma unroll
            for (int u = 0; u < 8 * ZT; ++u) {
                const int t = t0_base + u;
                if (t < M) {
                    const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                    if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                    float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                    po4[lane]      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;

    uint32_t q_b0[16][2];
    float o0[ZT][16], o1[ZT][16], o2[ZT][16], o3[ZT][16];
    float m_i0[ZT], l_i0[ZT], m_i1[ZT], l_i1[ZT];

    __shared__ alignas(16) uint4          s_KV[2][16][32];  // 16 KB XOR-swizzled BF16: [0]=K, [1]=V
    __shared__ alignas(16) __nv_bfloat162 s_P[2][8][16][4]; // 4 KB: [0]=P_hi, [1]=P_lo
    __shared__ alignas(16) uint64_t       s_amask[8 * ZT];

    if (tid < 8 * ZT) {
        const int qm = t0_base + tid;
        s_amask[tid] = (qm < M) ? (d_tree_anc_mask ? d_tree_anc_mask[qm] : ((qm >= 63) ? ~0ULL : ((1ULL << (qm + 1)) - 1ULL))) : 0ULL;
    }

    #pragma unroll
    for (int zt = 0; zt < ZT; ++zt) {
        m_i0[zt] = -1e30f; l_i0[zt] = 0.0f;
        m_i1[zt] = -1e30f; l_i1[zt] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[zt][d] = 0.0f; o1[zt][d] = 0.0f; o2[zt][d] = 0.0f; o3[zt][d] = 0.0f;
        }
    }

    if (active_warp) {
        const int t_q0 = t0_base + gid;
        const __nv_bfloat16* qp0 = (t_q0 < M) ? (q + (static_cast<int64_t>(t_q0) * HQ + h) * 256) : nullptr;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (qp0) {
                q_b0[d][0] = *reinterpret_cast<const uint32_t*>(qp0 + d * 16 + t4 * 2);
                q_b0[d][1] = *reinterpret_cast<const uint32_t*>(qp0 + d * 16 + 8 + t4 * 2);
            } else {
                q_b0[d][0] = 0u;
                q_b0[d][1] = 0u;
            }
        }
        if constexpr (ZT >= 2) {
            const int t_q1 = t0_base + 8 + gid;
            const __nv_bfloat16* qp1 = (t_q1 < M) ? (q + (static_cast<int64_t>(t_q1) * HQ + h) * 256) : nullptr;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint2 q1v = make_uint2(0u, 0u);
                if (qp1) {
                    q1v.x = *reinterpret_cast<const uint32_t*>(qp1 + d * 16 + t4 * 2);
                    q1v.y = *reinterpret_cast<const uint32_t*>(qp1 + d * 16 + 8 + t4 * 2);
                }
                s_Q1_bf16[((wid * 16 + d) * 32) + lane] = q1v;
            }
        }
    }

    auto issue_cp_bf16 = [&](int slot, const __nv_bfloat16* cache_ptr, int p_tile) {
        const int r = tid >> 4, c16 = tid & 15;
        const bool valid = (p_tile + r < total_len);
        const int64_t row_off = valid ? ((static_cast<int64_t>(p_tile + r) * HKV + kv_h) * 256) : 0;
        const uint4* src = reinterpret_cast<const uint4*>(cache_ptr + row_off);
        const int c32_0 = c16;
        const int c32_1 = c16 + 16;
        eng_cp_async_cg_16(&s_KV[slot][r][c32_0 ^ (r & 7)], src + c32_0, valid);
        eng_cp_async_cg_16(&s_KV[slot][r][c32_1 ^ (r & 7)], src + c32_1, valid);
        eng_cp_async_commit();
    };

    issue_cp_bf16(0, k_cache, p_first);
    issue_cp_bf16(1, v_cache, p_first);

    #pragma unroll 1
    for (int p_tile = p_first; p_tile < total_len; p_tile += p_stride) {
        const int p_nxt = p_tile + p_stride;
        const bool has_nxt = (p_nxt < total_len);
        const int n_rows = min(16, total_len - p_tile);

        eng_cp_async_wait<1>();
        __syncthreads();

        uint32_t pb0_hi[ZT], pb1_hi[ZT], pb0_lo[ZT], pb1_lo[ZT];
        if (active_warp) {
            float s0[ZT], s1[ZT], s2[ZT], s3[ZT];
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                s0[zt] = 0.0f; s1[zt] = 0.0f; s2[zt] = 0.0f; s3[zt] = 0.0f;
            }
            const int ld_r = lane & 15, ld_hi = lane >> 4;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k16_f32_bf16(s0[0], s1[0], s2[0], s3[0], a0, a1, a2, a3, q_b0[d][0], q_b0[d][1]);
                if constexpr (ZT >= 2) {
                    const uint2 q1v = s_Q1_bf16[((wid * 16 + d) * 32) + lane];
                    eng_mma_m16n8k16_f32_bf16(s0[1], s1[1], s2[1], s3[1], a0, a1, a2, a3, q1v.x, q1v.y);
                }
            }

            const int pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
            const bool full_past = (n_rows == 16) && (p_tile + 16 <= pos_base);
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                s0[zt] *= SCALE_LOG2; s1[zt] *= SCALE_LOG2; s2[zt] *= SCALE_LOG2; s3[zt] *= SCALE_LOG2;
                const int q0 = t0_base + zt * 8 + t4 * 2, q1 = q0 + 1;
                bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
                if (full_past) {
                    ok0_lo = ok0_hi = (q0 < M);
                    ok1_lo = ok1_hi = (q1 < M);
                } else {
                    const uint64_t amask0 = s_amask[zt * 8 + t4 * 2];
                    const uint64_t amask1 = s_amask[zt * 8 + t4 * 2 + 1];
                    ok0_lo = (gid < n_rows) && (q0 < M) && ((pos_lo < pos_base) || ((pos_lo - pos_base < 64) && (((amask0 >> (pos_lo - pos_base)) & 1ULL) != 0ULL)));
                    ok1_lo = (gid < n_rows) && (q1 < M) && ((pos_lo < pos_base) || ((pos_lo - pos_base < 64) && (((amask1 >> (pos_lo - pos_base)) & 1ULL) != 0ULL)));
                    ok0_hi = (gid + 8 < n_rows) && (q0 < M) && ((pos_hi < pos_base) || ((pos_hi - pos_base < 64) && (((amask0 >> (pos_hi - pos_base)) & 1ULL) != 0ULL)));
                    ok1_hi = (gid + 8 < n_rows) && (q1 < M) && ((pos_hi < pos_base) || ((pos_hi - pos_base < 64) && (((amask1 >> (pos_hi - pos_base)) & 1ULL) != 0ULL)));
                }
                if (!ok0_lo) s0[zt] = -1e20f;
                if (!ok1_lo) s1[zt] = -1e20f;
                if (!ok0_hi) s2[zt] = -1e20f;
                if (!ok1_hi) s3[zt] = -1e20f;

                float mt0 = fmaxf(s0[zt], s2[zt]), mt1 = fmaxf(s1[zt], s3[zt]);
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0[zt], mt0) : m_i0[zt];
                const float alpha0 = (v0 && m_i0[zt] > -1e19f && m_new0 > m_i0[zt]) ? exp2f(m_i0[zt] - m_new0) : 1.0f;
                const float p0 = (v0 && ok0_lo) ? exp2f(s0[zt] - m_new0) : 0.0f;
                const float p2 = (v0 && ok0_hi) ? exp2f(s2[zt] - m_new0) : 0.0f;
                float lt0 = p0 + p2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0[zt] = l_i0[zt] * alpha0 + lt0; m_i0[zt] = m_new0; }

                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1[zt], mt1) : m_i1[zt];
                const float alpha1 = (v1 && m_i1[zt] > -1e19f && m_new1 > m_i1[zt]) ? exp2f(m_i1[zt] - m_new1) : 1.0f;
                const float p1 = (v1 && ok1_lo) ? exp2f(s1[zt] - m_new1) : 0.0f;
                const float p3 = (v1 && ok1_hi) ? exp2f(s3[zt] - m_new1) : 0.0f;
                float lt1 = p1 + p3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1[zt] = l_i1[zt] * alpha1 + lt1; m_i1[zt] = m_new1; }

                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[zt][d] *= alpha0; o2[zt][d] *= alpha0;
                        o1[zt][d] *= alpha1; o3[zt][d] *= alpha1;
                    }
                }
                const __nv_bfloat162 p01_hi = __floats2bfloat162_rn(p0, p1);
                const __nv_bfloat162 p23_hi = __floats2bfloat162_rn(p2, p3);
                const float2 f01_hi = __bfloat1622float2(p01_hi);
                const float2 f23_hi = __bfloat1622float2(p23_hi);
                s_P[0][wid][gid][t4]     = p01_hi;
                s_P[0][wid][gid + 8][t4] = p23_hi;
                s_P[1][wid][gid][t4]     = __floats2bfloat162_rn(p0 - f01_hi.x, p1 - f01_hi.y);
                s_P[1][wid][gid + 8][t4] = __floats2bfloat162_rn(p2 - f23_hi.x, p3 - f23_hi.y);
                __syncwarp();
                eng_ldmatrix_x2_trans(pb0_hi[zt], pb1_hi[zt], &s_P[0][wid][lane & 15][0]);
                eng_ldmatrix_x2_trans(pb0_lo[zt], pb1_lo[zt], &s_P[1][wid][lane & 15][0]);
                if constexpr (ZT > 1) __syncwarp();
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (has_nxt) issue_cp_bf16(0, k_cache, p_nxt);

        if (active_warp) {
            const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) {
                    eng_mma_m16n8k16_f32_bf16(o0[zt][d], o1[zt][d], o2[zt][d], o3[zt][d], a0, a1, a2, a3, pb0_hi[zt], pb1_hi[zt]);
                    eng_mma_m16n8k16_f32_bf16(o0[zt][d], o1[zt][d], o2[zt][d], o3[zt][d], a0, a1, a2, a3, pb0_lo[zt], pb1_lo[zt]);
                }
            }
        }
        __syncthreads();
        if (has_nxt) issue_cp_bf16(1, v_cache, p_nxt);
    }

    if (active_warp) {
        float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            const int t0 = t0_base + zt * 8;
            const int q0 = t0 + t4 * 2, q1 = q0 + 1;
            if (gid == 0) {
                if (q0 < M) {
                    const int64_t idx0 = (static_cast<int64_t>(q0) * HQ + h) * n_splits + sp;
                    part_m[idx0] = (m_i0[zt] > -1e19f) ? (m_i0[zt] * LN2) : -1e30f;
                    part_l[idx0] = l_i0[zt];
                }
                if (q1 < M) {
                    const int64_t idx1 = (static_cast<int64_t>(q1) * HQ + h) * n_splits + sp;
                    part_m[idx1] = (m_i1[zt] > -1e19f) ? (m_i1[zt] * LN2) : -1e30f;
                    part_l[idx1] = l_i1[zt];
                }
            }
            for (int u = 0; u < 8; ++u) {
                const int t = t0 + u;
                if (t >= M) break;
                if (t4 == (u >> 1)) {
                    const bool odd = (u & 1) != 0;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        s_out[d * 16 + gid]     = odd ? o1[zt][d] : o0[zt][d];
                        s_out[d * 16 + gid + 8] = odd ? o3[zt][d] : o2[zt][d];
                    }
                }
                __syncwarp();
                const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                const float4* so4 = reinterpret_cast<const float4*>(s_out);
                po4[lane]      = so4[lane];
                po4[32 + lane] = so4[32 + lane];
                __syncwarp();
            }
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
// One CTA per affected split, physical query and KV head. Unlike the
// prefix kernel, the eight B columns are heads of a single query, so
// they share a causal path even if the tree is not a single chain.
__global__ void __launch_bounds__(128)

w6_attn_tail_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask,
    int M, int HQ, int hq_off, int HKV, int hkv_off, int n_splits
) {

    constexpr int ZT=1;
    constexpr float SCALE_LOG2=(1.f/16.f)*1.4426950408889634f;
    constexpr float LN2=0.6931471805599453f;
    const int kv_h=blockIdx.y, t=blockIdx.z, h=kv_h*8;
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31;
    const int gid=lane>>2,t4=lane&3;
    const bool active_warp=wid==0;
    const int pos_base=*d_pos_base;
    const int first_tree_tile=(pos_base>>4)+blockIdx.x;
    if(first_tree_tile*16>=pos_base+M)return;
    const int sp=first_tree_tile%n_splits;
    const uint64_t mask=d_tree_anc_mask[t];
    const int total_len=pos_base+__popcll(mask);
    const int p_stride=n_splits*16;
    const int p_first=sp*16;
    __shared__ alignas(16) uint4 s_KV[2][16][32];
    __shared__ alignas(16) __nv_bfloat162 s_P[2][1][16][4];
    __shared__ int path[64];
    // In a topologically ordered tree, ascending set bits are exactly
    // the ancestor chain. Each lane writes a distinct path rank.
    if(tid<M && ((mask>>tid)&1ULL))
        path[__popcll(mask & ((1ULL<<tid)-1ULL))]=pos_base+tid;
    __syncthreads();

    uint32_t q_b0[16][2];
    float o0[ZT][16],o1[ZT][16],o2[ZT][16],o3[ZT][16];
    float m_i0[ZT]={-1e30f}, l_i0[ZT]={0.f}, m_i1[ZT]={-1e30f}, l_i1[ZT]={0.f};
    if(active_warp) {
        const __nv_bfloat16 *qp=q+(int64_t(t)*HQ+h+gid)*256;
        #pragma unroll
        for(int d=0;d<16;++d) {
            q_b0[d][0]=*reinterpret_cast<const uint32_t*>(qp+16*d+2*t4);
            q_b0[d][1]=*reinterpret_cast<const uint32_t*>(qp+16*d+2*t4+8);
            o0[0][d]=o1[0][d]=o2[0][d]=o3[0][d]=0.f;
        }
    }
    auto issue_cp_bf16=[&](int slot,const __nv_bfloat16* cache,int tile) {
        const int c=tid&15;
        #pragma unroll
        for(int k=0;k<2;++k) {
            const int r=(tid>>4)+k*8, p=tile+r;
            const bool valid=p<total_len;
            const int phys=!valid?0:(p<pos_base?p:path[p-pos_base]);
            const auto *v=reinterpret_cast<const uint4*>(cache+(int64_t(phys)*HKV+kv_h)*256);
            eng_cp_async_cg_16(&s_KV[slot][r][c^(r&7)],v+c,valid);
            eng_cp_async_cg_16(&s_KV[slot][r][(c+16)^(r&7)],v+c+16,valid);
        }
        eng_cp_async_commit();
    };
    // An affected split may also hold older tiles at positions separated
    // by n_splits*16. Start at the same p_first as the linear verifier.
    if(p_first<total_len) {
        issue_cp_bf16(0,k_cache,p_first);
        issue_cp_bf16(1,v_cache,p_first);
    }
    #pragma unroll 1
    for(int p_tile=p_first;p_tile<total_len;p_tile+=p_stride) {
        const int p_nxt=p_tile+p_stride;
        const bool has_nxt=p_nxt<total_len;
        const int n_rows=min(16,total_len-p_tile);
        eng_cp_async_wait<1>();
        __syncthreads();
        uint32_t pb0_hi[ZT], pb1_hi[ZT], pb0_lo[ZT], pb1_lo[ZT];
        if (active_warp) {
            float s0[ZT], s1[ZT], s2[ZT], s3[ZT];
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                s0[zt] = 0.0f; s1[zt] = 0.0f; s2[zt] = 0.0f; s3[zt] = 0.0f;
            }
            const int ld_r = lane & 15, ld_hi = lane >> 4;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k16_f32_bf16(s0[0], s1[0], s2[0], s3[0], a0, a1, a2, a3, q_b0[d][0], q_b0[d][1]);

            }

            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                s0[zt] *= SCALE_LOG2; s1[zt] *= SCALE_LOG2;
                s2[zt] *= SCALE_LOG2; s3[zt] *= SCALE_LOG2;
                const bool ok0_lo = gid < n_rows, ok1_lo = ok0_lo;
                const bool ok0_hi = gid+8 < n_rows, ok1_hi = ok0_hi;
                if (!ok0_lo) s0[zt] = -1e20f;
                if (!ok1_lo) s1[zt] = -1e20f;
                if (!ok0_hi) s2[zt] = -1e20f;
                if (!ok1_hi) s3[zt] = -1e20f;

                float mt0 = fmaxf(s0[zt], s2[zt]), mt1 = fmaxf(s1[zt], s3[zt]);
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0[zt], mt0) : m_i0[zt];
                const float alpha0 = (v0 && m_i0[zt] > -1e19f && m_new0 > m_i0[zt]) ? exp2f(m_i0[zt] - m_new0) : 1.0f;
                const float p0 = (v0 && ok0_lo) ? exp2f(s0[zt] - m_new0) : 0.0f;
                const float p2 = (v0 && ok0_hi) ? exp2f(s2[zt] - m_new0) : 0.0f;
                float lt0 = p0 + p2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0[zt] = l_i0[zt] * alpha0 + lt0; m_i0[zt] = m_new0; }

                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1[zt], mt1) : m_i1[zt];
                const float alpha1 = (v1 && m_i1[zt] > -1e19f && m_new1 > m_i1[zt]) ? exp2f(m_i1[zt] - m_new1) : 1.0f;
                const float p1 = (v1 && ok1_lo) ? exp2f(s1[zt] - m_new1) : 0.0f;
                const float p3 = (v1 && ok1_hi) ? exp2f(s3[zt] - m_new1) : 0.0f;
                float lt1 = p1 + p3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1[zt] = l_i1[zt] * alpha1 + lt1; m_i1[zt] = m_new1; }

                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[zt][d] *= alpha0; o2[zt][d] *= alpha0;
                        o1[zt][d] *= alpha1; o3[zt][d] *= alpha1;
                    }
                }
                const __nv_bfloat162 p01_hi = __floats2bfloat162_rn(p0, p1);
                const __nv_bfloat162 p23_hi = __floats2bfloat162_rn(p2, p3);
                const float2 f01_hi = __bfloat1622float2(p01_hi);
                const float2 f23_hi = __bfloat1622float2(p23_hi);
                s_P[0][wid][gid][t4]     = p01_hi;
                s_P[0][wid][gid + 8][t4] = p23_hi;
                s_P[1][wid][gid][t4]     = __floats2bfloat162_rn(p0 - f01_hi.x, p1 - f01_hi.y);
                s_P[1][wid][gid + 8][t4] = __floats2bfloat162_rn(p2 - f23_hi.x, p3 - f23_hi.y);
                __syncwarp();
                eng_ldmatrix_x2_trans(pb0_hi[zt], pb1_hi[zt], &s_P[0][wid][lane & 15][0]);
                eng_ldmatrix_x2_trans(pb0_lo[zt], pb1_lo[zt], &s_P[1][wid][lane & 15][0]);
                if constexpr (ZT > 1) __syncwarp();
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (has_nxt) issue_cp_bf16(0, k_cache, p_nxt);

        if (active_warp) {
            const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) {
                    eng_mma_m16n8k16_f32_bf16(o0[zt][d], o1[zt][d], o2[zt][d], o3[zt][d], a0, a1, a2, a3, pb0_hi[zt], pb1_hi[zt]);
                    eng_mma_m16n8k16_f32_bf16(o0[zt][d], o1[zt][d], o2[zt][d], o3[zt][d], a0, a1, a2, a3, pb0_lo[zt], pb1_lo[zt]);
                }
            }
        }
        __syncthreads();
        if (has_nxt) issue_cp_bf16(1, v_cache, p_nxt);
    }


    if(active_warp) {
        const int64_t idx0=(int64_t(t)*HQ+h+2*t4)*n_splits+sp;
        const int64_t idx1=idx0+n_splits;
        if(!gid) {
            part_m[idx0]=m_i0[0]>-1e19f?m_i0[0]*LN2:-1e30f;
            part_m[idx1]=m_i1[0]>-1e19f?m_i1[0]*LN2:-1e30f;
            part_l[idx0]=l_i0[0];part_l[idx1]=l_i1[0];
        }
        #pragma unroll
        for(int d=0;d<16;++d) {
            const int c=d*16+gid;
            part_o[idx0*256+c]=o0[0][d];part_o[idx0*256+c+8]=o2[0][d];
            part_o[idx1*256+c]=o1[0][d];part_o[idx1*256+c+8]=o3[0][d];
        }
    }
}

static inline void w6_attn_tail(
    const __nv_bfloat16* q,const __nv_bfloat16* kc,const __nv_bfloat16* vc,
    float* po,float* pm,float* pl,const int32_t* pos,const uint64_t* anc,
    int M,int HQ,int hq_off,int HKV,int hkv_off,int ns,int nkv,cudaStream_t stream) {
    // ceil((M+15)/16) covers the worst possible offset modulo 16.
    // At TP1 this is at most 5 affected splits out of 24.
    w6_attn_tail_k<<<dim3((M+30)/16,nkv,M),128,0,stream>>>(
        q,kc,vc,po,pm,pl,pos,anc,M,HQ,hq_off,HKV,hkv_off,ns);
}

static inline void ensure_attn_causal_bf16_mp2_attr() {
    static bool s_bf16_mp2_attr_set = false;
    if (!s_bf16_mp2_attr_set) {
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            attn_causal_bf16_gqa_splitk_tc_k<2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(ENG_BF16_MP2_DYN_SMEM_BYTES)));
        s_bf16_mp2_attr_set = true;
    }
}

static inline void launch_attn_causal_bf16_gqa_splitk_tc(
    const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
    float* part_o, float* part_m, float* part_l,
    const int32_t* d_pos_base, const uint64_t* t_msk,
    int M, int HQ, int hq_off, int HKV, int hkv_off,
    int attn_ns, int num_kvg, cudaStream_t stream
) {
    if (M <= 8) {
        eng_launch_pdl(dim3(attn_ns, num_kvg, 1), 256, 0, stream, attn_causal_bf16_gqa_splitk_tc_k<1>,
            q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
            M, HQ, hq_off, HKV, hkv_off, attn_ns);
    } else {
        ensure_attn_causal_bf16_mp2_attr();
        attn_causal_bf16_gqa_splitk_tc_k<2><<<dim3(attn_ns, num_kvg, (M + 15) / 16), 256, ENG_BF16_MP2_DYN_SMEM_BYTES, stream>>>(
            q, kc, vc, part_o, part_m, part_l, d_pos_base, t_msk,
            M, HQ, hq_off, HKV, hkv_off, attn_ns);
    }
}


// Fused Merge + Sigmoid Gate -> Direct FP8 E4M3 OR BF16 (--dense-nvfp4) OR Had-32 FP16x2 (--dense-3bit!)
__global__ void attn_causal_merge_gated_fp8_k(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_fp8_e4m3* __restrict__ fp8_out,
    __nv_bfloat16* __restrict__ bf16_out, // non-null -> write BF16 directly (dense-nvfp4!)
    int HQ, float inv_ins_o,
    __half2* __restrict__ had_h2_out = nullptr, // non-null -> fuse Had-32 (had_mode=1) or Had-64 (had_mode=2)!
    int n_splits = ENG_ATTN_SPLIT_K,
    int had_mode = 1
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (each thread owns 2 channels out of 256!)
    const int64_t base_ml = (static_cast<int64_t>(t) * HQ + h) * n_splits;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    __shared__ float s_w[64];
    __shared__ float s_inv_l;
    if (tid < 32) {
        float ms0 = (tid < n_splits) ? part_m[base_ml + tid] : -1e30f;
        float ls0 = (tid < n_splits) ? part_l[base_ml + tid] : 0.0f;
        float ms1 = (tid + 32 < n_splits) ? part_m[base_ml + tid + 32] : -1e30f;
        float ls1 = (tid + 32 < n_splits) ? part_l[base_ml + tid + 32] : 0.0f;
        float mg = fmaxf((ls0 > 0.0f) ? ms0 : -1e30f, (ls1 > 0.0f) ? ms1 : -1e30f);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xFFFFFFFFu, mg, o));
        float w0 = (ls0 > 0.0f) ? expf(ms0 - mg) : 0.0f;
        float w1 = (ls1 > 0.0f) ? expf(ms1 - mg) : 0.0f;
        if (tid < n_splits) s_w[tid] = w0;
        if (tid + 32 < n_splits) s_w[tid + 32] = w1;
        float lw = ls0 * w0 + ls1 * w1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xFFFFFFFFu, lw, o);
        if (tid == 0) s_inv_l = 1.0f / (lw + 1e-12f);
    }
    __syncthreads();
    const float inv_l = s_inv_l;

    float a0 = 0.0f, a1 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float wsp = s_w[sp];
        if (wsp == 0.0f) continue;
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_ml + sp) * 256)[tid];
        a0 = fmaf(po.x, wsp, a0);
        a1 = fmaf(po.y, wsp, a1);
    }

    const __nv_bfloat162 gv = reinterpret_cast<const __nv_bfloat162*>(gate + (static_cast<int64_t>(t) * HQ + h) * 256)[tid];
    float2 gf = __bfloat1622float2(gv);
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(a0 * inv_l * eng_sigmoid(gf.x), a1 * inv_l * eng_sigmoid(gf.y));
    if (had_h2_out) {
        __shared__ float s_y[256];
        float2 bf = __bfloat1622float2(bf2);
        s_y[tid * 2 + 0] = bf.x;
        s_y[tid * 2 + 1] = bf.y;
        __syncthreads();
        const int wid = tid >> 5, lane = tid & 31;
        if (had_mode == 2) {
            // 4 warps = 4 exact Had-64 blocks covering all 256 head channels!
            float a = s_y[wid * 64 + lane];
            float b = s_y[wid * 64 + 32 + lane];
            qtip_had64_warp(a, b, lane);
            a = fminf(fmaxf(a, -65000.0f), 65000.0f);
            b = fminf(fmaxf(b, -65000.0f), 65000.0f);
            float ap = __shfl_xor_sync(0xffffffffu, a, 1);
            float bp = __shfl_xor_sync(0xffffffffu, b, 1);
            if ((lane & 1) == 0) {
                const int64_t h2_base = (static_cast<int64_t>(t) * HQ + h) * 128 + wid * 32;
                had_h2_out[h2_base + (lane >> 1)]      = __floats2half2_rn(a, ap);
                had_h2_out[h2_base + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
            }
        } else {
            for (int p = 0; p < 2; ++p) {
                int g = wid * 2 + p; // 0..7 (8 groups of 32 = 256)
                float hy = eng_had32_warp(s_y[g * 32 + lane], lane);
                s_y[g * 32 + lane] = hy;
                __syncwarp();
                if (lane < 16) {
                    const int64_t h2_idx = (static_cast<int64_t>(t) * HQ + h) * 128 + g * 16 + lane;
                    had_h2_out[h2_idx] = __floats2half2_rn(s_y[g * 32 + 2 * lane], s_y[g * 32 + 2 * lane + 1]);
                }
            }
        }
    } else if (bf16_out) {
        reinterpret_cast<__nv_bfloat162*>(bf16_out + (static_cast<int64_t>(t) * HQ + h) * 256)[tid] = bf2;
    } else {
        float2 bf = __bfloat1622float2(bf2);
        __nv_fp8_e4m3* dst = fp8_out + (static_cast<int64_t>(t) * HQ + h) * 256 + tid * 2;
        dst[0] = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
        dst[1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
    }
}

// Milestone 9 / Phase 13D: Full-Grid Fused Attn Split-K Merge + Sigmoid Gate -> Direct __half2 (parameterized n_splits!)
__global__ void attn_causal_merge_gated_h2_k(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const __nv_bfloat16* __restrict__ gate,
    __half2* __restrict__ out_h2,
    int HQ, int n_splits = ENG_ATTN_SPLIT_K
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (each thread owns 2 channels -> 1 __half2!)
    const int64_t base_ml = (static_cast<int64_t>(t) * HQ + h) * n_splits;
    // gate was produced by attn_prep_qkv (before attn_causal) -> preload before PDL wait!
    const __nv_bfloat162 gv_pre = reinterpret_cast<const __nv_bfloat162*>(gate + (static_cast<int64_t>(t) * HQ + h) * 256)[tid];
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    __shared__ float s_w[64];
    __shared__ float s_inv_l;
    if (tid < 32) {
        float ms0 = (tid < n_splits) ? part_m[base_ml + tid] : -1e30f;
        float ls0 = (tid < n_splits) ? part_l[base_ml + tid] : 0.0f;
        float ms1 = (tid + 32 < n_splits) ? part_m[base_ml + tid + 32] : -1e30f;
        float ls1 = (tid + 32 < n_splits) ? part_l[base_ml + tid + 32] : 0.0f;
        float mg = fmaxf((ls0 > 0.0f) ? ms0 : -1e30f, (ls1 > 0.0f) ? ms1 : -1e30f);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xFFFFFFFFu, mg, o));
        float w0 = (ls0 > 0.0f) ? expf(ms0 - mg) : 0.0f;
        float w1 = (ls1 > 0.0f) ? expf(ms1 - mg) : 0.0f;
        if (tid < n_splits) s_w[tid] = w0;
        if (tid + 32 < n_splits) s_w[tid + 32] = w1;
        float lw = ls0 * w0 + ls1 * w1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xFFFFFFFFu, lw, o);
        if (tid == 0) s_inv_l = 1.0f / (lw + 1e-12f);
    }
    __syncthreads();
    const float inv_l = s_inv_l;

    float a0 = 0.0f, a1 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float wsp = s_w[sp];
        if (wsp == 0.0f) continue;
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_ml + sp) * 256)[tid];
        a0 = fmaf(po.x, wsp, a0);
        a1 = fmaf(po.y, wsp, a1);
    }
    const __nv_bfloat162 gv = gv_pre;
    const float2 gf = __bfloat1622float2(gv);
    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(a0 * inv_l * eng_sigmoid(gf.x), a1 * inv_l * eng_sigmoid(gf.y));
    const float2 bf = __bfloat1622float2(bf2);
    out_h2[(static_cast<int64_t>(t) * HQ + h) * 128 + tid] = __floats2half2_rn(
        fmaxf(-65000.0f, fminf(65000.0f, bf.x)),
        fmaxf(-65000.0f, fminf(65000.0f, bf.y)));
}


// SPARSE=false: 100% untouched dense path (0..thresh or --prefill-sparse-budget 0)
// SPARSE=true : Loop 1 attends to sorted active 64-tok pages (< pos_base_aligned, zero causal masking!),
//               Loop 2 attends to trailing partial past page [pos_base_aligned..pos_base) + causal chunk!
// Grid: dim3((M + 7) / 8, num_kvg), Block: 256 (8 warps = 1 warp/Q-head sharing 16x256 FP8 K&V in smem!)
template <bool SPARSE = false>
__global__ void __launch_bounds__(256, 1)
attn_prefill_fp8_gqa_tc_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_fp8_e4m3* __restrict__ fp8_out,
    const int32_t* __restrict__ d_pos_base,
    int M, int HQ, int hq_off, int HKV, int hkv_off, float inv_ins_o,
    const int32_t* __restrict__ active_pages = nullptr,
    const int32_t* __restrict__ n_active_pages = nullptr,
    int max_active_pages = 0,
    int num_kvg_stride = 0,
    __nv_bfloat16* __restrict__ bf16_out = nullptr
) {
    const int t0 = blockIdx.x * 8;
    const int kvg = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h = global_kv_h - hkv_off;
    const int q_g0 = max(hq_off, global_kv_h * 8);
    const int q_g1 = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start = q_g0 - hq_off;
    const int nh = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h = h_start + wid;

    const int pos_base = *d_pos_base;
    const int q_cnt = min(8, M - t0);
    if (q_cnt <= 0) return;
    const int p_end = pos_base + t0 + q_cnt; // strict causal upper bound!
    const int p_full_end = pos_base + t0;    // all tiles ending <= p_full_end need ZERO causal masking!

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    uint32_t q_b[16][2];
    float o0[16], o1[16], o2[16], o3[16];
    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;

    __shared__ alignas(16) uint4 s_KV[2][16][32]; // 16 KB XOR-swizzled: [0]=K (reused as s_out), [1]=V
    __shared__ alignas(16) __half2 s_P[8][16][4]; // 1 KB

    if (active_warp) {
        const int t_q = t0 + gid;
        const __nv_bfloat16* qp = (t_q < M) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f;
            if (qp) {
                __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
                __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
                float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
                __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
                memcpy(&q_b[d][0], &h0, 4);
                memcpy(&q_b[d][1], &h1, 4);
            } else {
                q_b[d][0] = 0u; q_b[d][1] = 0u;
            }
        }
    }

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int q0_pos = pos_base + q0, q1_pos = pos_base + q1;
    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    auto process_tile = [&](int p_tile, int n_rows, bool force_full) {
        const int r = tid >> 4, c16 = tid & 15;
        const int c4_0 = (c16 * 2) ^ (r & 7);
        const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
        if (r < n_rows) {
            const int64_t row_off = (static_cast<int64_t>(p_tile + r) * HKV + kv_h) * 256;
            __half2 hv[8];
            const uint4 raw_k = eng_ld_cs_u4(reinterpret_cast<const uint4*>(k_cache + row_off) + c16);
            eng_unpack4_fp8_h2_hw(raw_k.x, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw_k.y, &hv[2]);
            eng_unpack4_fp8_h2_hw(raw_k.z, &hv[4]);
            eng_unpack4_fp8_h2_hw(raw_k.w, &hv[6]);
            s_KV[0][r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
            s_KV[0][r][c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);

            const uint4 raw_v = eng_ld_cs_u4(reinterpret_cast<const uint4*>(v_cache + row_off) + c16);
            eng_unpack4_fp8_h2_hw(raw_v.x, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw_v.y, &hv[2]);
            eng_unpack4_fp8_h2_hw(raw_v.z, &hv[4]);
            eng_unpack4_fp8_h2_hw(raw_v.w, &hv[6]);
            s_KV[1][r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
            s_KV[1][r][c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
        } else {
            s_KV[0][r][c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[0][r][c4_1] = make_uint4(0, 0, 0, 0);
            s_KV[1][r][c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[1][r][c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (active_warp) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
            }

            const bool full_tile = force_full ? (q_cnt == 8) : ((p_tile + 16 <= p_full_end) && (q_cnt == 8));
            bool ok0_lo = true, ok1_lo = true, ok0_hi = true, ok1_hi = true;
            if (!full_tile) {
                const int pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
                ok0_lo = (gid < n_rows) && (q0 < M) && (force_full || (pos_lo <= q0_pos));
                ok1_lo = (gid < n_rows) && (q1 < M) && (force_full || (pos_lo <= q1_pos));
                ok0_hi = (gid + 8 < n_rows) && (q0 < M) && (force_full || (pos_hi <= q0_pos));
                ok1_hi = (gid + 8 < n_rows) && (q1 < M) && (force_full || (pos_hi <= q1_pos));
                if (!ok0_lo) s0 = -1e20f;
                if (!ok1_lo) s1 = -1e20f;
                if (!ok0_hi) s2 = -1e20f;
                if (!ok1_hi) s3 = -1e20f;
            }

            float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
            }
            const bool v0 = (mt0 > -1e19f);
            const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
            const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
            const float p0 = (v0 && ok0_lo) ? eng_exp2f(s0 - m_new0) : 0.0f;
            const float p2 = (v0 && ok0_hi) ? eng_exp2f(s2 - m_new0) : 0.0f;
            float lt0 = p0 + p2;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
            if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

            const bool v1 = (mt1 > -1e19f);
            const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
            const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
            const float p1 = (v1 && ok1_lo) ? eng_exp2f(s1 - m_new1) : 0.0f;
            const float p3 = (v1 && ok1_hi) ? eng_exp2f(s3 - m_new1) : 0.0f;
            float lt1 = p1 + p3;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
            if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o0[d] *= alpha0; o2[d] *= alpha0;
                    o1[d] *= alpha1; o3[d] *= alpha1;
                }
            }
            s_P[wid][gid][t4]     = __floats2half2_rn(p0, p1);
            s_P[wid][gid + 8][t4] = __floats2half2_rn(p2, p3);
            __syncwarp();
            uint32_t pb0, pb1;
            eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
            }
        }
        __syncthreads();
    };

    if constexpr (!SPARSE) {
        #pragma unroll 1
        for (int p_tile = 0; p_tile < p_end; p_tile += 16) {
            process_tile(p_tile, min(16, p_end - p_tile), false);
        }
    } else {
        const int qblk = t0 >> 7; // 128-token query block!
        const int qk_idx = qblk * num_kvg_stride + kvg;
        const int n_act = (n_active_pages != nullptr) ? n_active_pages[qk_idx] : -1;
        if (n_act < 0) {
            #pragma unroll 1
            for (int p_tile = 0; p_tile < p_end; p_tile += 16) {
                process_tile(p_tile, min(16, p_end - p_tile), false);
            }
        } else {
            const int32_t* pg_list = active_pages + static_cast<int64_t>(qk_idx) * max_active_pages;
            const int pos_base_aligned = (pos_base / ENG_KV_PAGE_SZ) * ENG_KV_PAGE_SZ;
            // Loop 1: Selected past 64-tok pages (strictly < pos_base_aligned <= pos_base + t0 -> ZERO causal masking!)
            #pragma unroll 1
            for (int ip = 0; ip < n_act; ++ip) {
                const int pg_base = pg_list[ip] * ENG_KV_PAGE_SZ;
                #pragma unroll 1
                for (int sub = 0; sub < ENG_KV_PAGE_SZ; sub += 16) {
                    process_tile(pg_base + sub, 16, true);
                }
            }
            // Loop 2: Trailing partial past page [pos_base_aligned .. pos_base) + current causal chunk [pos_base .. p_end)
            #pragma unroll 1
            for (int p_tile = pos_base_aligned; p_tile < p_end; p_tile += 16) {
                process_tile(p_tile, min(16, p_end - p_tile), false);
            }
        }
    }

    if (active_warp) {
        float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
        for (int u = 0; u < q_cnt; ++u) {
            const int t = t0 + u;
            const bool odd = (u & 1) != 0;
            const float lu = __shfl_sync(0xffffffffu, odd ? l_i1 : l_i0, u >> 1);
            const float inv_l = 1.0f / (lu + 1e-12f);
            if (t4 == (u >> 1)) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s_out[d * 16 + gid]     = odd ? o1[d] : o0[d];
                    s_out[d * 16 + gid + 8] = odd ? o3[d] : o2[d];
                }
            }
            __syncwarp();
            const float4 ov0 = reinterpret_cast<const float4*>(s_out)[lane * 2 + 0];
            const float4 ov1 = reinterpret_cast<const float4*>(s_out)[lane * 2 + 1];
            const uint4 gv = reinterpret_cast<const uint4*>(gate + (static_cast<int64_t>(t) * HQ + h) * 256)[lane];
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const float ov_arr[8] = {ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w};
            uint4 obf;
            __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
            uint2 op8;
            __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 gf = __bfloat1622float2(gb[i]);
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                    ov_arr[2 * i]     * inv_l * eng_sigmoid(gf.x),
                    ov_arr[2 * i + 1] * inv_l * eng_sigmoid(gf.y));
                obf2[i] = bf2;
                if (fp8_out) {
                    float2 bf = __bfloat1622float2(bf2);
                    dst[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                    dst[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
                }
            }
            if (bf16_out) reinterpret_cast<uint4*>(bf16_out + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = obf;
            if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + (static_cast<int64_t>(t) * HQ + h) * 256)[lane] = op8;
            __syncwarp();
        }
    }
}

// TreeWY Winning-Path Compaction for 10L Full-Attn FP8 KV Cache (when Branch wins!)
__global__ void attn_compact_kv_path_k(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ d_commit_path,
    int pos_base, int L_commit, int max_ctx, int HKV = 2
) {
    const int layer = blockIdx.x; // 0..9
    const int tid = threadIdx.x;  // 0..31 (16*HKV uint4s = 256*HKV bytes)
    if (tid >= HKV * 16) return;
    const int kv_dim = HKV * 256;
    __nv_fp8_e4m3* kc = k_cache + static_cast<int64_t>(layer) * max_ctx * kv_dim;
    __nv_fp8_e4m3* vc = v_cache + static_cast<int64_t>(layer) * max_ctx * kv_dim;
    for (int step = 1; step < L_commit; ++step) {
        int src_t = d_commit_path[step];
        if (src_t != step && (pos_base + step) < max_ctx && (pos_base + src_t) < max_ctx) {
            reinterpret_cast<uint4*>(kc + static_cast<int64_t>(pos_base + step) * kv_dim)[tid] =
                reinterpret_cast<const uint4*>(kc + static_cast<int64_t>(pos_base + src_t) * kv_dim)[tid];
            reinterpret_cast<uint4*>(vc + static_cast<int64_t>(pos_base + step) * kv_dim)[tid] =
                reinterpret_cast<const uint4*>(vc + static_cast<int64_t>(pos_base + src_t) * kv_dim)[tid];
        }
    }
}



__global__ void moe_router_topk_warp_k(
    const float* __restrict__ router_shg, // [M, 272] (padded multiple of 16 for cuBLASLt FP8/BF16 TC!)
    int32_t* __restrict__ topk_ids,       // [M, 8] (-1 for pruned slots!)
    float* __restrict__ topk_wts,         // [M, 8]
    float* __restrict__ sh_gate_sig,      // [M]
    int M, int moe_topk, float moe_topp,
    float moe_wmin_pf = 0.0f, int kmin_pf = 4, int moe_eq4 = 1, float w4_cap = -1.f
) {
    const int m = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (m >= M) return;
    const int lane = threadIdx.x & 31; // 32 lanes per token warp, each owns 8 experts!
    const float* row_p = router_shg + static_cast<int64_t>(m) * 272;
    if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row_p[256]);

    const float4 r4_lo = reinterpret_cast<const float4*>(row_p)[lane * 2 + 0];
    const float4 r4_hi = reinterpret_cast<const float4*>(row_p)[lane * 2 + 1];
    float v[8] = { r4_lo.x, r4_lo.y, r4_lo.z, r4_lo.w, r4_hi.x, r4_hi.y, r4_hi.z, r4_hi.w };
    float lmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                       fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - lmax);
        lsum += v[i];
    }
    lsum = eng_warp_sum(lsum);
    float inv = 1.0f / (lsum + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;

    const int K_sel = (moe_topk >= 1 && moe_topk <= 8) ? moe_topk : 8;
    float wsum = 0.0f;
    // Compile-time unrolled 8 iterations -> 0 bytes local stack frame!
    int best_ids[8];
    float best_wts[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1.0f;
        int bi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
        }
        const uint32_t lu = (bv >= 0.0f) ? (__float_as_uint(bv) + 1u) : 0u;
        const uint32_t u_max = __reduce_max_sync(0xffffffffu, lu);
        const int win_lane = __ffs(static_cast<int>(__ballot_sync(0xffffffffu, lu == u_max))) - 1;
        bi = __shfl_sync(0xffffffffu, bi, win_lane);
        bv = __uint_as_float(u_max - 1u);
        best_ids[k] = bi;
        best_wts[k] = bv;
        if (k < K_sel) wsum += bv;
        if ((bi >> 3) == lane) v[bi & 7] = -2.0f;
    }
    // Apache-2.0 EMNLP 2026 "Watch Your Norms" Eq. 4: rescaling from the
    // trained top-8 set to any test-time r keeps the ORIGINAL S_8 = top_8(p).sum()
    // denominator: w_i = p_(i) / S_8, NEVER p_(i) / S_r.
    const float inv_w_s8 = 1.0f / (wsum + 1e-12f);
    float inv_w = inv_w_s8;
    int keep = K_sel;
    if (moe_topp < 0.99999f && moe_topp > 0.0f) {
        float cum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_sel) {
                cum += best_wts[k] * inv_w;
                if (cum >= moe_topp && keep == K_sel) keep = k + 1;
            }
        }
        float wsum2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (k < keep) wsum2 += best_wts[k];
        inv_w = 1.0f / (wsum2 + 1e-12f);
    }
    // SQUAD-28: prefill-only router tail-slot pruning (decode always calls with 0).
    if (w4_cap >= 0.f && moe_eq4 && K_sel == 8 && moe_topp == 1.f) {
        float lost = 0.f;
        const int floor_k = max(4, min(kmin_pf,8));
        #pragma unroll
        for (int k=7; k>=4; --k) {
            lost = __fadd_rn(lost, __fmul_rn(best_wts[k],inv_w_s8));
            if (k >= floor_k && lost <= w4_cap && w4_cap > 0.f) keep=k;
        }
        inv_w = inv_w_s8;
    } else if (moe_wmin_pf > 0.0f && kmin_pf > 0 && kmin_pf < 8) {
        int keep_pf = keep;
        while (keep_pf > kmin_pf && (best_wts[keep_pf - 1] * inv_w) < moe_wmin_pf) --keep_pf;
        if (keep_pf < keep) {
            keep = keep_pf;
            // Eq. 4 (default): keep the original S_8 denominator so pruning never
            // inflates the routed mass.  Legacy "no rescale" is opt-out only.
            if (moe_eq4) {
                inv_w = inv_w_s8;
            } else {
                float wsum_pf = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) if (k < keep_pf) wsum_pf += best_wts[k];
                inv_w = 1.0f / (wsum_pf + 1e-12f);
            }
        }
    }
    if (lane < 8) {
        int my_id = -1;
        float my_wt = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (lane == k && k < keep) {
                my_id = best_ids[k];
                my_wt = best_wts[k] * inv_w;
            }
        }
        topk_ids[m * 8 + lane] = my_id;
        topk_wts[m * 8 + lane] = my_wt;
    }
}

// Parallel 256-Thread Shared-Memory Histogram + Heavy-First Bucket Builder (512x less work on M=512 prefill!)
template<int Pitch=8>
__global__ void moe_build_buckets_dyn_k(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,  // compact flat [M * 8]
    int32_t* __restrict__ exp_slots, // compact flat [M * 8]
    float* __restrict__ exp_wts,     // compact flat [M * 8]
    int M, bool w18_heavy = false
) {
    const int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    const int wid = tid >> 5, lane = tid & 31;
    static_assert(Pitch == 8 || Pitch == 12);
    const int total = M * Pitch;

    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_wc[8], s_wa[8];
    s_cnt[tid] = 0;
    __syncthreads();

    const int total4 = total >> 2;
    const int4* ids4_p = reinterpret_cast<const int4*>(topk_ids);
    for (int i4 = tid; i4 < total4; i4 += 256) {
        const int4 e4 = ids4_p[i4];
        if (static_cast<uint32_t>(e4.x) < 256u) atomicAdd(&s_cnt[e4.x], 1);
        if (static_cast<uint32_t>(e4.y) < 256u) atomicAdd(&s_cnt[e4.y], 1);
        if (static_cast<uint32_t>(e4.z) < 256u) atomicAdd(&s_cnt[e4.z], 1);
        if (static_cast<uint32_t>(e4.w) < 256u) atomicAdd(&s_cnt[e4.w], 1);
    }
    for (int i = (total4 << 2) + tid; i < total; i += 256) {
        const int e = topk_ids[i];
        if (static_cast<uint32_t>(e) < 256u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = s_cnt[tid];
    exp_counts[tid] = cnt;

    // Parallel warp-level exclusive scan for BOTH element offset AND active-expert index!
    // For heavy-first wave scheduling (M > 24), bucket active_exps into 3 tiers: cnt>=32, 16..31, 1..15!
    const int act = (cnt > 0) ? 1 : 0;
    int c_scan = cnt;
    int a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, c_scan, off);
        int va = __shfl_up_sync(0xffffffffu, a_scan, off);
        if (lane >= off) { c_scan += vc; a_scan += va; }
    }
    if (lane == 31) { s_wc[wid] = c_scan; s_wa[wid] = a_scan; }
    __syncthreads();

    if (wid == 0) {
        int wc = (lane < 8) ? s_wc[lane] : 0;
        int wa = (lane < 8) ? s_wa[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, wc, off);
            int va = __shfl_up_sync(0xffffffffu, wa, off);
            if (lane >= off) { wc += vc; wa += va; }
        }
        if (lane < 8) { s_wc[lane] = wc; s_wa[lane] = wa; }
    }
    __syncthreads();

    const int c_base = (wid > 0) ? s_wc[wid - 1] : 0;
    const int a_base = (wid > 0) ? s_wa[wid - 1] : 0;
    const int my_off = c_base + c_scan - cnt;
    const int my_pos = a_base + a_scan - act;
    s_off[tid] = my_off;

    __shared__ int s_nact;
    __shared__ uint16_t s_act_ids[256];
    if (tid == 255) {
        const int na = a_base + a_scan;
        *num_active_out = na;
        if constexpr (Pitch==12) num_active_out[1] = c_base + c_scan;
        s_nact = na;
    }
    if (act) s_act_ids[my_pos] = static_cast<uint16_t>(tid);
    __syncthreads();

    const int n_act_tot = s_nact;
    // Long TP1 bypasses often have >64 active experts, but still put
    // as many as five sequential M32 tiles behind a single expert CTA.
    // Extend the existing stable descending dispatcher when requested.
    if (M >= 32 && n_act_tot > 1 && (n_act_tot <= 64 || w18_heavy)) {
        // Engine V5.4.2 Exact LPT Descending Sort (0.2 us in SMEM, eliminates +3.4 ms MOE wave-tail stragglers!)
        if (act) {
            int rk = 0;
            #pragma unroll 4
            for (int j = 0; j < n_act_tot; ++j) {
                const int oe = static_cast<int>(s_act_ids[j]);
                const int oc = s_cnt[oe];
                if (oc > cnt || (oc == cnt && oe < tid)) ++rk;
            }
            active_exps[rk] = tid;
            active_offsets[rk] = my_off;
        }
    } else if (M > ENG_MAX_SPEC_M) {
        // 3-tier heavy-first active_exps ordering so large-cnt experts launch FIRST (eliminates wave-tail stragglers!)
        __shared__ int s_tier_cnt[3];
        if (tid < 3) s_tier_cnt[tid] = 0;
        __syncthreads();
        const int tier = (cnt >= 32) ? 0 : ((cnt >= 16) ? 1 : 2);
        int t_local = 0;
        if (act) t_local = atomicAdd(&s_tier_cnt[tier], 1);
        __syncthreads();
        if (act) {
            int t_base = (tier == 0) ? 0 : ((tier == 1) ? s_tier_cnt[0] : (s_tier_cnt[0] + s_tier_cnt[1]));
            int pos_hf = t_base + t_local;
            active_exps[pos_hf] = tid;
            active_offsets[pos_hf] = my_off;
        }
    } else if (act) {
        active_exps[my_pos] = tid;
        active_offsets[my_pos] = my_off;
    }
    __syncthreads();

    // Parallel 256-thread vectorized scatter into compact buckets
    const float4* wts4_p = reinterpret_cast<const float4*>(topk_wts);
    for (int i4 = tid; i4 < total4; i4 += 256) {
        const int4   e4 = ids4_p[i4];
        const float4 w4 = wts4_p[i4];
        const int base = i4 << 2;
        if (static_cast<uint32_t>(e4.x) < 256u) {
            const int dst = atomicAdd(&s_off[e4.x], 1);
            exp_toks[dst] = base / Pitch; exp_slots[dst] = base - (base / Pitch)*8; exp_wts[dst] = w4.x;
        }
        if (static_cast<uint32_t>(e4.y) < 256u) {
            const int dst = atomicAdd(&s_off[e4.y], 1);
            exp_toks[dst] = base / Pitch; exp_slots[dst] = (base + 1) - (base / Pitch)*8; exp_wts[dst] = w4.y;
        }
        if (static_cast<uint32_t>(e4.z) < 256u) {
            const int dst = atomicAdd(&s_off[e4.z], 1);
            exp_toks[dst] = base / Pitch; exp_slots[dst] = (base + 2) - (base / Pitch)*8; exp_wts[dst] = w4.z;
        }
        if (static_cast<uint32_t>(e4.w) < 256u) {
            const int dst = atomicAdd(&s_off[e4.w], 1);
            exp_toks[dst] = base / Pitch; exp_slots[dst] = (base + 3) - (base / Pitch)*8; exp_wts[dst] = w4.w;
        }
    }
}

// Paired Half-Warp 128-bit ld.global.cs uint4 MoE Stage 1 + Overflow-Proof FP32 FMA + Fused SwiGLU + Blackwell PDL!
__global__ void __launch_bounds__(128, 4)
moe_nvfp4_stage1_fused_swiglu_k(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W13_q,         // [256, n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,      // [256, n_blks, 64, 32] packed 2-FP8 scales
    const float* __restrict__ W13_ws2,       // [256, 2]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,    // compact flat [M * 8]
    float* __restrict__ inter_out,           // compact flat [M * 8, I_r]
    int I_r, int n_blks, int use_pdl
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const float ws2 = W13_ws2[e * 2 + (lane >= 16 ? 1 : 0)];
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 64 * 32;

    __shared__ int s_toks[ENG_LEGACY_SMEM_TOK_CAP];
    __shared__ float s_X[4][4][64]; // Overflow-proof FP32 X tile (4 KB SMEM -> full 24-bit mantissa FMA!)
    __shared__ float s_red[4][4][32];

    if (cnt == 1) {
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        float acc = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const int gp_start = kwid * 16 + sub * 2;
            const int k_base = gp_start * 32;
            const uint4* px4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * 2048 + k_base);
            if (lane < 8) {
                uint4 v = px4[lane];
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f = __bfloat1622float2(b[q]);
                    s_X[kwid][0][lane * 8 + q * 2]     = f.x;
                    s_X[kwid][0][lane * 8 + q * 2 + 1] = f.y;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int64_t off = w_base + (gp_start + p) * 32 + lane;
                const uint4 wq = eng_ld_cs_u4(W13_q + off);
                const uint16_t sp = W13_s[off];
                const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp & 0xFFu));
                const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp >> 8));
                float wf[16];
                eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
                acc = fmaf(sc0, eng_dot16_f32(wf, &s_X[kwid][0][p * 32]), acc);
                eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
                acc = fmaf(sc1, eng_dot16_f32(wf, &s_X[kwid][0][p * 32 + 16]), acc);
            }
        }
        s_red[kwid][0][lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float val = (s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane]) * ws2;
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            if (lane < 16) {
                inter_out[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = eng_silu(val) * partner;
            }
        }
        __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    for (int i = tid; i < cnt; i += 128) s_toks[i] = eng_ld_cg_i32(exp_toks + off_base + i);
    __syncthreads();

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int nc = min(4, cnt - c0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const int gp_start = kwid * 16 + sub * 2;
            const int k_base = gp_start * 32;
            for (int c = 0; c < nc; ++c) {
                const uint4* px4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(s_toks[c0 + c]) * 2048 + k_base);
                if (lane < 8) {
                    uint4 v = px4[lane];
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f = __bfloat1622float2(b[q]);
                        s_X[kwid][c][lane * 8 + q * 2]     = f.x;
                        s_X[kwid][c][lane * 8 + q * 2 + 1] = f.y;
                    }
                }
            }
            __syncwarp();
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int64_t off = w_base + (gp_start + p) * 32 + lane;
                const uint4 wq = eng_ld_cs_u4(W13_q + off);
                const uint16_t sp = W13_s[off];
                const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp & 0xFFu));
                const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp >> 8));
                float wf[16];
                eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < nc) acc[c] = fmaf(sc0, eng_dot16_f32(wf, &s_X[kwid][c][p * 32]), acc[c]);
                }
                eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < nc) acc[c] = fmaf(sc1, eng_dot16_f32(wf, &s_X[kwid][c][p * 32 + 16]), acc[c]);
                }
            }
        }
        for (int c = 0; c < nc; ++c) s_red[kwid][c][lane] = acc[c];
        __syncthreads();
        if (kwid == 0) {
            for (int c = 0; c < nc; ++c) {
                float val = (s_red[0][c][lane] + s_red[1][c][lane] + s_red[2][c][lane] + s_red[3][c][lane]) * ws2;
                float partner = __shfl_xor_sync(0xffffffffu, val, 16);
                if (lane < 16) {
                    inter_out[static_cast<int64_t>(off_base + c0 + c) * I_r + n_blk * 16 + lane] = eng_silu(val) * partner;
                }
            }
        }
        __syncthreads();
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
}

// Deterministic NON-ATOMIC MoE Stage 2: ld.global.cs + Overflow-Proof FP32 FMA + BF16 Slot Out (2x less DRAM!) + PDL
template <int G_DOWN>
__global__ void __launch_bounds__(128, (G_DOWN >= 32 ? 4 : 6))
moe_nvfp4_stage2_det_t_k(
    const float* __restrict__ inter_in,
    const uint2* __restrict__ W2_q,
    const uint8_t* __restrict__ W2_s,
    const float* __restrict__ W2_ws2,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048] BF16 (20.5 MB vs 41 MB FP32!)
    int I_r, int use_pdl
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.y * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float ws2 = W2_ws2[e];
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * 32;

    constexpr int S_I_STRIDE = (G_DOWN <= 11) ? 192 : (G_DOWN * 16);
    __shared__ float s_I[4][S_I_STRIDE]; // Overflow-proof FP32 intermediate (3-8 KB SMEM!)

    if (cnt == 1) {
        const float* p_in = inter_in + static_cast<int64_t>(off_base) * I_r;
        for (int i = tid; i < I_r; i += 128) s_I[0][i] = eng_ld_cg_f32(p_in + i);
        __syncthreads();
        float acc = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < G_DOWN; ++g) {
            const int64_t off = w_base + g * 32 + lane;
            const uint2 w = eng_ld_cs_u2(W2_q + off);
            const float sc = eng_decode_fp8_e4m3(W2_s[off]);
            float wf[16];
            eng_unpack16_fp4_hw(w, wf);
            acc = fmaf(sc, eng_dot16_f32(wf, &s_I[0][g * 16]), acc);
        }
        int tok = eng_ld_cg_i32(exp_toks + off_base);
        int slt = eng_ld_cg_i32(exp_slots + off_base);
        float wt = eng_ld_cg_f32(exp_wts + off_base) * ws2;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        return;
    }

    __shared__ int s_toks[ENG_LEGACY_SMEM_TOK_CAP];
    __shared__ int s_slots[ENG_LEGACY_SMEM_TOK_CAP];
    __shared__ float s_wts[ENG_LEGACY_SMEM_TOK_CAP];
    for (int i = tid; i < cnt; i += 128) {
        s_toks[i] = eng_ld_cg_i32(exp_toks + off_base + i);
        s_slots[i] = eng_ld_cg_i32(exp_slots + off_base + i);
        s_wts[i] = eng_ld_cg_f32(exp_wts + off_base + i) * ws2;
    }
    __syncthreads();

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int nc = min(4, cnt - c0);
        for (int idx = tid; idx < nc * I_r; idx += 128) {
            int c = idx / I_r;
            int k = idx - c * I_r;
            s_I[c][k] = eng_ld_cg_f32(inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + k);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int g = 0; g < G_DOWN; ++g) {
            const int64_t off = w_base + g * 32 + lane;
            const uint2 w = eng_ld_cs_u2(W2_q + off);
            const float sc = eng_decode_fp8_e4m3(W2_s[off]);
            float wf[16];
            eng_unpack16_fp4_hw(w, wf);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < nc) acc[c] = fmaf(sc, eng_dot16_f32(wf, &s_I[c][g * 16]), acc[c]);
            }
        }
        for (int c = 0; c < nc; ++c) {
            int tok = s_toks[c0 + c];
            int slt = s_slots[c0 + c];
            slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc[c] * s_wts[c0 + c]);
        }
        __syncthreads();
    }
}

// Phase 13D: Deterministic NON-ATOMIC MoE Stage 2 for paired 128-bit uint4 W2 (even G_DOWN: TP=1 32, TP=2 16, TP=3 R2 10; prefill/M>16!)
template <int G_DOWN>
__global__ void __launch_bounds__(128, (G_DOWN >= 32 ? 4 : 6))
moe_nvfp4_stage2_det_u4_k(
    const float* __restrict__ inter_in,
    const uint4* __restrict__ W2_q4,       // [256, 64, G_DOWN/2, 32] uint4
    const uint16_t* __restrict__ W2_s4,    // [256, 64, G_DOWN/2, 32] packed 2-FP8 scales
    const float* __restrict__ W2_ws2,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16,
    int I_r, int use_pdl
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.y * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float ws2 = W2_ws2[e];
    constexpr int G_PAIRS = G_DOWN / 2;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * G_PAIRS * 32;

    constexpr int S_I_STRIDE = (G_DOWN <= 11) ? 192 : (G_DOWN * 16);
    __shared__ float s_I[4][S_I_STRIDE];

    if (cnt == 1) {
        const float* p_in = inter_in + static_cast<int64_t>(off_base) * I_r;
        for (int i = tid; i < I_r; i += 128) s_I[0][i] = eng_ld_cg_f32(p_in + i);
        __syncthreads();
        float acc = 0.0f;
        #pragma unroll 1
        for (int p = 0; p < G_PAIRS; ++p) {
            const int64_t off = w_base + p * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W2_q4 + off);
            const float2 sc = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + off));
            float wf[16];
            eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
            acc = fmaf(sc.x, eng_dot16_f32(wf, &s_I[0][p * 32]), acc);
            eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
            acc = fmaf(sc.y, eng_dot16_f32(wf, &s_I[0][p * 32 + 16]), acc);
        }
        int tok = eng_ld_cg_i32(exp_toks + off_base);
        int slt = eng_ld_cg_i32(exp_slots + off_base);
        float wt = eng_ld_cg_f32(exp_wts + off_base) * ws2;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        return;
    }

    __shared__ int s_toks[ENG_LEGACY_SMEM_TOK_CAP];
    __shared__ int s_slots[ENG_LEGACY_SMEM_TOK_CAP];
    __shared__ float s_wts[ENG_LEGACY_SMEM_TOK_CAP];
    for (int i = tid; i < cnt; i += 128) {
        s_toks[i] = eng_ld_cg_i32(exp_toks + off_base + i);
        s_slots[i] = eng_ld_cg_i32(exp_slots + off_base + i);
        s_wts[i] = eng_ld_cg_f32(exp_wts + off_base + i) * ws2;
    }
    __syncthreads();

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int nc = min(4, cnt - c0);
        for (int idx = tid; idx < nc * I_r; idx += 128) {
            int c = idx / I_r;
            int k = idx - c * I_r;
            s_I[c][k] = eng_ld_cg_f32(inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + k);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int p = 0; p < G_PAIRS; ++p) {
            const int64_t off = w_base + p * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W2_q4 + off);
            const float2 sc = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + off));
            float wf[16];
            eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
            #pragma unroll
            for (int c = 0; c < 4; ++c) if (c < nc) acc[c] = fmaf(sc.x, eng_dot16_f32(wf, &s_I[c][p * 32]), acc[c]);
            eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
            #pragma unroll
            for (int c = 0; c < 4; ++c) if (c < nc) acc[c] = fmaf(sc.y, eng_dot16_f32(wf, &s_I[c][p * 32 + 16]), acc[c]);
        }
        for (int c = 0; c < nc; ++c) {
            int tok = s_toks[c0 + c], slt = s_slots[c0 + c];
            slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc[c] * s_wts[c0 + c]);
        }
        if (c0 + 4 < cnt) __syncthreads();
    }
}

template <int V> struct EngIntTag { static constexpr int value = V; };

// Milestone 9 / Phase 14A P0: Single-Read Blackwell sm_121 Tensor Core W4A16 (mma.m16n8k16) NVFP4 MoE Stage 1 (M <= 24, 0 spills!)
// Eliminates 2x/3x W13 DRAM weight re-read whenever cnt > 8 by holding M_TILE=16 (c+d) or M_TILE=24 (c+d+e) in registers!
template <int M_TILES, bool PREFILL_LOOP = false>
__global__ void __launch_bounds__(128, 4)
moe_nvfp4_stage1_tc_k(
    const __half2* __restrict__ X_h2,        // [M, 1024] overflow-proof pre-scaled __half2
    const float* __restrict__ X_sc,          // [M] per-token scale
    const uint4* __restrict__ W13_q,         // [256, n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,      // [256, n_blks, 64, 32] packed 2-FP8 scales
    const float* __restrict__ W13_ws2,       // [256, 2]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    int I_r, int n_blks, int use_pdl,
    float* __restrict__ inter_amax = nullptr // [M * 8] zeroed by router -> single-pass Stage 2!
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.y;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 64 * 32;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ int s_toks[ENG_MAX_SPEC_M];
    __shared__ __half2 s_W[4][32][8];     // 4 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ __half2 s_X[4][M_CAP][16]; // 2/4/6 KB XOR-swizzled

    if (cnt == 1) {
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const float ws2 = W13_ws2[e * 2 + (lane >= 16 ? 1 : 0)];
        const __half2* px = X_h2 + static_cast<int64_t>(tok) * 1024;
        float acc = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < 16; sub += 2) {
            const int gp0 = kwid * 16 + sub;
            const int64_t off0 = w_base + gp0 * 32 + lane;
            const uint4 wq0 = eng_ld_cs_u4(W13_q + off0);
            const uint4 wq1 = eng_ld_cs_u4(W13_q + off0 + 32);
            const uint16_t sp0 = eng_ld_cs_u16(W13_s + off0);
            const uint16_t sp1 = eng_ld_cs_u16(W13_s + off0 + 32);
            __half2* sx0 = &s_X[kwid][0][0];
            __half2* sx1 = &s_X[kwid][1][0];
            if (lane < 16) {
                sx0[lane] = px[gp0 * 16 + lane];
                sx1[lane] = px[(gp0 + 1) * 16 + lane];
            }
            __syncwarp();
            const float2 sc0 = eng_decode_fp8x2_f2(sp0);
            const float2 sc1 = eng_decode_fp8x2_f2(sp1);
            __half2 wh[8];
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
            acc = fmaf(sc0.x, eng_dot16_h2_f32(wh, sx0 + 0), acc);
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
            acc = fmaf(sc0.y, eng_dot16_h2_f32(wh, sx0 + 8), acc);
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.x, wq1.y), wh);
            acc = fmaf(sc1.x, eng_dot16_h2_f32(wh, sx1 + 0), acc);
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.z, wq1.w), wh);
            acc = fmaf(sc1.y, eng_dot16_h2_f32(wh, sx1 + 8), acc);
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] + s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * ws2 * X_sc[tok];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (eng_silu(val) * partner) : 0.0f;
            if (lane < 16) {
                inter_out[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = y;
            }
            if (inter_amax) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) eng_atomic_max_pos_f32(&inter_amax[off_base], am);
            }
        }
        __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto cvt_sc_u32 = [](uint32_t byte_val, __half2 sc) -> uint32_t {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
        __half2 h; memcpy(&h, &r, 4);
        h = __hmul2(h, sc);
        uint32_t u; memcpy(&u, &h, 4);
        return u;
    };
    auto store_16_fp4 = [&](uint32_t lo, uint32_t hi, __half2 sc) {
        reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0] = make_uint4(
            cvt_sc_u32(lo & 0xFFu, sc), cvt_sc_u32((lo >> 8) & 0xFFu, sc),
            cvt_sc_u32((lo >> 16) & 0xFFu, sc), cvt_sc_u32((lo >> 24) & 0xFFu, sc));
        reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = make_uint4(
            cvt_sc_u32(hi & 0xFFu, sc), cvt_sc_u32((hi >> 8) & 0xFFu, sc),
            cvt_sc_u32((hi >> 16) & 0xFFu, sc), cvt_sc_u32((hi >> 24) & 0xFFu, sc));
    };

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;

    const int n_chunks = PREFILL_LOOP ? ((cnt + M_CAP - 1) / M_CAP) : 1;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int c_base = PREFILL_LOOP ? (ch * M_CAP) : 0;
        const int nc = PREFILL_LOOP ? min(M_CAP, cnt - c_base) : cnt;
        if (tid < nc) s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c_base + tid);
        __syncthreads();

        auto flush_tile = [&](int c0_off, int nc_tile,
                              float r0_0, float r0_1, float r0_2, float r0_3,
                              float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            int c = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (c < nc_tile) {
                const float ws2_g = W13_ws2[e * 2 + 0], ws2_u = W13_ws2[e * 2 + 1];
                float sc_t = X_sc[s_toks[c0_off + c]];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * ws2_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * ws2_u * sc_t;
                y = eng_silu(g) * u;
                inter_out[static_cast<int64_t>(off_base + c_base + c0_off + c) * I_r + n_blk * 16 + col] = y;
            }
            if (inter_amax) {
                float am = (c < nc_tile) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < nc_tile && col == 0) eng_atomic_max_pos_f32(&inter_amax[off_base + c_base + c0_off + c], am);
            }
        };

        auto run_nt = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
            float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
            float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
            float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
            float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
            #pragma unroll 1
            for (int sub = 0; sub < 16; ++sub) {
                const int gp = kwid * 16 + sub;
                const int64_t off = w_base + gp * 32 + lane;
                const uint4 wq = eng_ld_cs_u4(W13_q + off);
                const __half2 sc_h2 = eng_decode_fp8x2_h2(eng_ld_cs_u16(W13_s + off));
                {
                    int m = lane >> 2, c4 = lane & 3;
                    int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                    uint4 xv = (m < nc) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(s_toks[m]) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                    if constexpr (NT >= 2) {
                        int m2 = 8 + m;
                        uint4 xv2 = (m2 < nc) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(s_toks[m2]) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                    }
                    if constexpr (NT >= 3) {
                        int m3 = 16 + m;
                        uint4 xv3 = (m3 < nc) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(s_toks[m3]) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                    }
                }
                {
                    store_16_fp4(wq.x, wq.y, __low2half2(sc_h2));
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
                    if constexpr (NT >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
                    if constexpr (NT >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                {
                    store_16_fp4(wq.z, wq.w, __high2half2(sc_h2));
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                    eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
                    if constexpr (NT >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][8 + xb_c0]);
                    if constexpr (NT >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
            }
            flush_tile(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
            if constexpr (NT >= 2) flush_tile(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            if constexpr (NT >= 3) flush_tile(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        };

        if constexpr (M_TILES == 1) {
            run_nt(EngIntTag<1>{});
        } else if constexpr (M_TILES == 2) {
            if (nc <= 8) run_nt(EngIntTag<1>{});
            else         run_nt(EngIntTag<2>{});
        } else {
            if (nc <= 8)       run_nt(EngIntTag<1>{});
            else if (nc <= 16) run_nt(EngIntTag<2>{});
            else               run_nt(EngIntTag<3>{});
        }
        if constexpr (PREFILL_LOOP) {
            if (ch + 1 < n_chunks) __syncthreads();
        }
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
}

// Phase 14A P0: Single-Read 128-bit uint4 + MLP=2 + K-Tiled + Single-Pass inter_amax NVFP4 MoE Stage 2 TC (M <= 24, 0 spills!)
// Eliminates 2x/3x W2 DRAM weight re-read whenever cnt > 8!
template <int G_DOWN, int M_TILES, bool PREFILL_LOOP = false>
__global__ void __launch_bounds__(128, (M_TILES == 3 ? 4 : 6))
moe_nvfp4_stage2_tc_u4_k(
    const float* __restrict__ inter_in,
    const uint4* __restrict__ W2_q4,        // [256, 64, G_DOWN/2, 32] uint4
    const uint16_t* __restrict__ W2_s4,     // [256, 64, G_DOWN/2, 32] packed 2-FP8 scales
    const float* __restrict__ W2_ws2,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16,
    int I_r, int use_pdl,
    const float* __restrict__ inter_amax = nullptr
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.y * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float ws2 = W2_ws2[e];

    constexpr int M_CAP = M_TILES * 8;
    constexpr int G_PAIRS = G_DOWN / 2;
    constexpr int K_TILE_PAIRS = (G_DOWN == 10) ? 5 : 4; // 10->5 pairs(1 tile), 16->4 pairs(2 tiles), 32->4 pairs(4 tiles)
    constexpr int N_KTILES = G_PAIRS / K_TILE_PAIRS;
    constexpr int K_TILE_G = K_TILE_PAIRS * 2;
    constexpr int K_TILE_E = K_TILE_G * 16;   // 160 (G=10) or 128 (G=16,32)
    constexpr int K_TILE_H2 = K_TILE_E / 2;   // 80  (G=10) or 64  (G=16,32)
    constexpr int S_I_H2 = K_TILE_H2 + 4;     // 84  (G=10) or 68  (G=16,32) -> 0-way ldmatrix.x2 bank conflicts!
    constexpr int V4_PER_ROW = K_TILE_E / 4;  // 40  (G=10) or 32  (G=16,32)
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * G_PAIRS * 32;

    __shared__ __half2 s_I[M_CAP][S_I_H2]; // 2.18 / 4.35 / 6.53 KB (G=16/32)
    __shared__ float s_Isc[M_CAP];
    __shared__ __half2 s_W[4][32][8];      // 4 KB XOR-swizzled

    if (cnt == 1) {
        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
        float sc;
        if (inter_amax) {
            sc = fmaxf(eng_ld_cg_f32(inter_amax + off_base) * (1.0f / 512.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_r; i += 128) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[wid] = am;
            __syncthreads();
            if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 512.0f), 1e-6f);
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;
        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (tid < V4_PER_ROW) {
                float4 v4 = eng_ld_cg_f4(reinterpret_cast<const float4*>(pin + kt * K_TILE_E) + tid);
                s_I[0][tid * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
                s_I[0][tid * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
            }
            __syncthreads();
            const int gp0 = kt * K_TILE_PAIRS;
            #pragma unroll 1
            for (int p = 0; p < (K_TILE_PAIRS & ~1); p += 2) {
                const int64_t o0 = w_base + (gp0 + p) * 32 + lane;
                const uint4 wq0 = eng_ld_cs_u4(W2_q4 + o0);
                const uint4 wq1 = eng_ld_cs_u4(W2_q4 + o0 + 32);
                const float2 sc0 = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + o0));
                const float2 sc1 = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + o0 + 32));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
                acc = fmaf(sc0.x, eng_dot16_h2_f32(wh, &s_I[0][p * 16 + 0]), acc);
                eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
                acc = fmaf(sc0.y, eng_dot16_h2_f32(wh, &s_I[0][p * 16 + 8]), acc);
                eng_unpack16_fp4_h2_hw(make_uint2(wq1.x, wq1.y), wh);
                acc = fmaf(sc1.x, eng_dot16_h2_f32(wh, &s_I[0][(p + 1) * 16 + 0]), acc);
                eng_unpack16_fp4_h2_hw(make_uint2(wq1.z, wq1.w), wh);
                acc = fmaf(sc1.y, eng_dot16_h2_f32(wh, &s_I[0][(p + 1) * 16 + 8]), acc);
            }
            if constexpr ((K_TILE_PAIRS & 1) != 0) {
                const int p = K_TILE_PAIRS - 1;
                const int64_t o0 = w_base + (gp0 + p) * 32 + lane;
                const uint4 wq0 = eng_ld_cs_u4(W2_q4 + o0);
                const float2 sc0 = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + o0));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
                acc = fmaf(sc0.x, eng_dot16_h2_f32(wh, &s_I[0][p * 16 + 0]), acc);
                eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
                acc = fmaf(sc0.y, eng_dot16_h2_f32(wh, &s_I[0][p * 16 + 8]), acc);
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }
        int tok = eng_ld_cg_i32(exp_toks + off_base);
        int slt = eng_ld_cg_i32(exp_slots + off_base);
        float wt = eng_ld_cg_f32(exp_wts + off_base) * ws2 * sc;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) { __syncthreads(); cudaTriggerProgrammaticLaunchCompletion(); }
        #endif
        return;
    }

    __shared__ int s_toks[ENG_MAX_SPEC_M], s_slots[ENG_MAX_SPEC_M];
    __shared__ float s_wts[ENG_MAX_SPEC_M];
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c_off = ((lane >> 3) & 1) * 4;

    auto cvt_sc_u32 = [](uint32_t byte_val, __half2 sc) -> uint32_t {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
        __half2 h; memcpy(&h, &r, 4);
        h = __hmul2(h, sc);
        uint32_t u; memcpy(&u, &h, 4);
        return u;
    };
    auto store_16_fp4 = [&](uint32_t lo, uint32_t hi, __half2 sc) {
        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = make_uint4(
            cvt_sc_u32(lo & 0xFFu, sc), cvt_sc_u32((lo >> 8) & 0xFFu, sc),
            cvt_sc_u32((lo >> 16) & 0xFFu, sc), cvt_sc_u32((lo >> 24) & 0xFFu, sc));
        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = make_uint4(
            cvt_sc_u32(hi & 0xFFu, sc), cvt_sc_u32((hi >> 8) & 0xFFu, sc),
            cvt_sc_u32((hi >> 16) & 0xFFu, sc), cvt_sc_u32((hi >> 24) & 0xFFu, sc));
    };

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int n_chunks = PREFILL_LOOP ? ((cnt + M_CAP - 1) / M_CAP) : 1;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int c_base = PREFILL_LOOP ? (ch * M_CAP) : 0;
        const int nc = PREFILL_LOOP ? min(M_CAP, cnt - c_base) : cnt;
        if (tid < nc) {
            s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c_base + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c_base + tid);
            s_wts[tid] = eng_ld_cg_f32(exp_wts + off_base + c_base + tid) * ws2;
        }
        if (inter_amax) {
            if (tid < M_CAP) {
                s_Isc[tid] = (tid < nc) ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c_base + tid) * (1.0f / 2048.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c_base + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 2048.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_CAP) s_Isc[tid] = 1.0f;
        }
        const int pad_m = (nc <= 8) ? 8 : ((nc <= 16) ? 16 : 24);
        if (nc < pad_m) {
            for (int c = nc + wid; c < pad_m; c += 4) {
                for (int i = lane; i < K_TILE_H2; i += 32) s_I[c][i] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();

        auto flush_out = [&](int c0_off, int nc_tile,
                             float r0_0, float r0_1, float r0_2, float r0_3,
                             float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            for (int c = 0; c < nc_tile; ++c) {
                int tok = s_toks[c0_off + c], slt = s_slots[c0_off + c];
                slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] =
                    __float2bfloat16_rn(s_out[c * 32 + lane] * s_wts[c0_off + c] * s_Isc[c0_off + c]);
            }
            __syncwarp();
        };

        auto run_nt = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
            float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
            float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
            float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
            float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

            auto run_pair = [&](const uint4& wq, uint16_t sp, int local_p) {
                const __half2 sc_h2 = eng_decode_fp8x2_h2(sp);
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                store_16_fp4(wq.x, wq.y, __low2half2(sc_h2));
                __syncwarp();
                eng_ldmatrix_x2(b0, b1, &s_I[xb_r][(local_p * 2 + 0) * 8 + xb_c_off]);
                if constexpr (NT >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_I[8 + xb_r][(local_p * 2 + 0) * 8 + xb_c_off]);
                if constexpr (NT >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][(local_p * 2 + 0) * 8 + xb_c_off]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);

                store_16_fp4(wq.z, wq.w, __high2half2(sc_h2));
                __syncwarp();
                eng_ldmatrix_x2(b0, b1, &s_I[xb_r][(local_p * 2 + 1) * 8 + xb_c_off]);
                if constexpr (NT >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_I[8 + xb_r][(local_p * 2 + 1) * 8 + xb_c_off]);
                if constexpr (NT >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][(local_p * 2 + 1) * 8 + xb_c_off]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            };

            #pragma unroll 1
            for (int kt = 0; kt < N_KTILES; ++kt) {
                for (int c = wid; c < nc; c += 4) {
                    const float inv = 1.0f / s_Isc[c];
                    const float4* pin4 = reinterpret_cast<const float4*>(inter_in + static_cast<int64_t>(off_base + c_base + c) * I_r + kt * K_TILE_E);
                    for (int j = lane; j < V4_PER_ROW; j += 32) {
                        float4 v4 = eng_ld_cg_f4(pin4 + j);
                        s_I[c][j * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
                        s_I[c][j * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
                    }
                }
                __syncthreads();
                const int gp0 = kt * K_TILE_PAIRS;
                #pragma unroll 1
                for (int p = 0; p < (K_TILE_PAIRS & ~1); p += 2) {
                    const int64_t o0 = w_base + (gp0 + p) * 32 + lane;
                    const uint4 wq0 = eng_ld_cs_u4(W2_q4 + o0);
                    const uint4 wq1 = eng_ld_cs_u4(W2_q4 + o0 + 32);
                    const uint16_t sp0 = eng_ld_cs_u16(W2_s4 + o0);
                    const uint16_t sp1 = eng_ld_cs_u16(W2_s4 + o0 + 32);
                    run_pair(wq0, sp0, p);
                    run_pair(wq1, sp1, p + 1);
                }
                if constexpr ((K_TILE_PAIRS & 1) != 0) {
                    const int p = K_TILE_PAIRS - 1;
                    const int64_t o0 = w_base + (gp0 + p) * 32 + lane;
                    const uint4 wq0 = eng_ld_cs_u4(W2_q4 + o0);
                    const uint16_t sp0 = eng_ld_cs_u16(W2_s4 + o0);
                    run_pair(wq0, sp0, p);
                }
                if (kt + 1 < N_KTILES) __syncthreads();
            }
            flush_out(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
            if constexpr (NT >= 2) flush_out(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            if constexpr (NT >= 3) flush_out(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        };

        if constexpr (M_TILES == 1) {
            run_nt(EngIntTag<1>{});
        } else if constexpr (M_TILES == 2) {
            if (nc <= 8) run_nt(EngIntTag<1>{});
            else         run_nt(EngIntTag<2>{});
        } else {
            if (nc <= 8)       run_nt(EngIntTag<1>{});
            else if (nc <= 16) run_nt(EngIntTag<2>{});
            else               run_nt(EngIntTag<3>{});
        }
        if constexpr (PREFILL_LOOP) {
            if (ch + 1 < n_chunks) __syncthreads();
        }
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) { __syncthreads(); cudaTriggerProgrammaticLaunchCompletion(); }
    #endif
}

// Milestone 9 / Phase 14A P0: Single-Read Blackwell sm_121 Tensor Core W4A16 (mma.m16n8k16) NVFP4 MoE Stage 2 (odd G_DOWN=11 on TP=3 R0/R1!)
template <int G_DOWN, int M_TILES>
__global__ void __launch_bounds__(128, (G_DOWN >= 32 || M_TILES == 3 ? 4 : 6))
moe_nvfp4_stage2_tc_t_k(
    const float* __restrict__ inter_in,
    const uint2* __restrict__ W2_q,
    const uint8_t* __restrict__ W2_s,
    const float* __restrict__ W2_ws2,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16,
    int I_r, int use_pdl,
    const float* __restrict__ inter_amax = nullptr
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.y * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float ws2 = W2_ws2[e];
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * 32;
    const int half_ir = I_r >> 1;

    constexpr int M_CAP = M_TILES * 8;
    constexpr int S_I_H2 = (G_DOWN <= 11) ? 100 : (G_DOWN * 8 + 4);
    __shared__ __half2 s_I[M_CAP][S_I_H2]; // Stride == 4 mod 32 -> 0 bank conflicts on ldmatrix.x2!
    __shared__ float s_Isc[M_CAP];
    __shared__ __half2 s_W[4][32][8]; // 4 KB XOR-swizzled

    if (cnt == 1) {
        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
        float sc;
        if (inter_amax) {
            sc = fmaxf(eng_ld_cg_f32(inter_amax + off_base) * (1.0f / 512.0f), 1e-6f);
            const float inv = 1.0f / sc;
            if (tid < (I_r >> 2)) {
                float4 v4 = eng_ld_cg_f4(reinterpret_cast<const float4*>(pin) + tid);
                s_I[0][tid * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
                s_I[0][tid * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
            }
            __syncthreads();
        } else {
            __shared__ float s_am[4];
            if constexpr (G_DOWN <= 16) {
                float v0 = eng_ld_cg_f32(pin + tid);
                float v1 = (tid < I_r - 128) ? eng_ld_cg_f32(pin + 128 + tid) : 0.0f;
                float am = fmaxf(fabsf(v0), fabsf(v1));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_am[wid] = am;
                __syncthreads();
                if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 512.0f), 1e-6f);
                __syncthreads();
                sc = s_Isc[0];
                float inv = 1.0f / sc;
                float a0 = v0 * inv, p0 = __shfl_xor_sync(0xffffffffu, a0, 1);
                if ((lane & 1) == 0) s_I[0][tid >> 1] = __floats2half2_rn(a0, p0);
                float a1 = v1 * inv, p1 = __shfl_xor_sync(0xffffffffu, a1, 1);
                if (tid < I_r - 128 && (lane & 1) == 0) s_I[0][64 + (tid >> 1)] = __floats2half2_rn(a1, p1);
            } else {
                float am = 0.0f;
                #pragma unroll 1
                for (int s = 0; s < G_DOWN / 8; ++s) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + s * 128 + tid)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_am[wid] = am;
                __syncthreads();
                if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 512.0f), 1e-6f);
                __syncthreads();
                sc = s_Isc[0];
                float inv = 1.0f / sc;
                #pragma unroll 1
                for (int s = 0; s < G_DOWN / 8; ++s) {
                    float a = eng_ld_cg_f32(pin + s * 128 + tid) * inv;
                    float p = __shfl_xor_sync(0xffffffffu, a, 1);
                    if ((lane & 1) == 0) s_I[0][s * 64 + (tid >> 1)] = __floats2half2_rn(a, p);
                }
            }
            __syncthreads();
        }

        float acc = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < G_DOWN; ++g) {
            const int64_t off = w_base + g * 32 + lane;
            const uint2 w = eng_ld_cs_u2(W2_q + off);
            const float wsc = eng_decode_fp8_e4m3(W2_s[off]);
            __half2 wh[8];
            eng_unpack16_fp4_h2_hw(w, wh);
            acc = fmaf(wsc, eng_dot16_h2_f32(wh, &s_I[0][g * 8]), acc);
        }
        int tok = eng_ld_cg_i32(exp_toks + off_base);
        int slt = eng_ld_cg_i32(exp_slots + off_base);
        float wt = eng_ld_cg_f32(exp_wts + off_base) * ws2 * sc;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) { __syncthreads(); cudaTriggerProgrammaticLaunchCompletion(); }
        #endif
        return;
    }

    __shared__ int s_toks[ENG_MAX_SPEC_M], s_slots[ENG_MAX_SPEC_M];
    __shared__ float s_wts[ENG_MAX_SPEC_M];
    if (tid < cnt) {
        s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + tid);
        s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + tid);
        s_wts[tid] = eng_ld_cg_f32(exp_wts + off_base + tid) * ws2;
    }
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c_off = ((lane >> 3) & 1) * 4;

    // Load & convert ALL cnt rows ONCE into s_I[0..cnt-1]
    if (inter_amax) {
        for (int c = wid; c < cnt; c += 4) {
            float sc = fmaxf(eng_ld_cg_f32(inter_amax + off_base + c) * (1.0f / 2048.0f), 1e-6f);
            if (lane == 0) s_Isc[c] = sc;
            const float inv = 1.0f / sc;
            const float4* pin4 = reinterpret_cast<const float4*>(inter_in + static_cast<int64_t>(off_base + c) * I_r);
            for (int j = lane; j < (I_r >> 2); j += 32) {
                float4 v4 = eng_ld_cg_f4(pin4 + j);
                s_I[c][j * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
                s_I[c][j * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
            }
        }
    } else {
        for (int c = wid; c < cnt; c += 4) {
            const float* pin = inter_in + static_cast<int64_t>(off_base + c) * I_r;
            if constexpr (G_DOWN <= 11) {
                float am = 0.0f, vals[6];
                #pragma unroll
                for (int s = 0; s < 6; ++s) {
                    int i = s * 32 + lane;
                    float v = (i < I_r) ? eng_ld_cg_f32(pin + i) : 0.0f;
                    vals[s] = v;
                    am = fmaxf(am, fabsf(v));
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                float sc = fmaxf(am * (1.0f / 2048.0f), 1e-6f);
                if (lane == 0) s_Isc[c] = sc;
                float inv = 1.0f / sc;
                #pragma unroll
                for (int s = 0; s < 6; ++s) {
                    float vs = vals[s] * inv, p = __shfl_xor_sync(0xffffffffu, vs, 1);
                    int h2_i = s * 16 + (lane >> 1);
                    if ((lane & 1) == 0 && h2_i < half_ir) s_I[c][h2_i] = __floats2half2_rn(vs, p);
                }
            } else {
                float am = 0.0f;
                #pragma unroll 1
                for (int s = 0; s < G_DOWN / 2; ++s) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + s * 32 + lane)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                float sc = fmaxf(am * (1.0f / 2048.0f), 1e-6f);
                if (lane == 0) s_Isc[c] = sc;
                float inv = 1.0f / sc;
                #pragma unroll 1
                for (int s = 0; s < G_DOWN / 2; ++s) {
                    float vs = eng_ld_cg_f32(pin + s * 32 + lane) * inv;
                    float p = __shfl_xor_sync(0xffffffffu, vs, 1);
                    if ((lane & 1) == 0) s_I[c][s * 16 + (lane >> 1)] = __floats2half2_rn(vs, p);
                }
            }
        }
    }
    const int pad_m = (cnt <= 8) ? 8 : ((cnt <= 16) ? 16 : 24);
    if (cnt < pad_m) {
        for (int c = cnt + wid; c < pad_m; c += 4) {
            for (int i = lane; i < half_ir; i += 32) s_I[c][i] = __floats2half2_rn(0.0f, 0.0f);
            if (lane == 0) s_Isc[c] = 1.0f;
        }
    }
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_out = [&](int c0_off, int nc_tile,
                         float r0_0, float r0_1, float r0_2, float r0_3,
                         float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        for (int c = 0; c < nc_tile; ++c) {
            int tok = s_toks[c0_off + c], slt = s_slots[c0_off + c];
            slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] =
                __float2bfloat16_rn(s_out[c * 32 + lane] * s_wts[c0_off + c] * s_Isc[c0_off + c]);
        }
        __syncwarp();
    };

    auto run_nt = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < G_DOWN; ++g) {
            const int64_t off = w_base + g * 32 + lane;
            const uint2 w = eng_ld_cs_u2(W2_q + off);
            __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(W2_s[off]));
            __half2 wh[8];
            eng_unpack16_fp4_h2_hw(w, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
            eng_ldmatrix_x2(b0, b1, &s_I[xb_r][g * 8 + xb_c_off]);
            if constexpr (NT >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_I[8 + xb_r][g * 8 + xb_c_off]);
            if constexpr (NT >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][g * 8 + xb_c_off]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (NT >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (NT >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        flush_out(0, min(8, cnt), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (NT >= 2) flush_out(8, min(8, cnt - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if constexpr (NT >= 3) flush_out(16, cnt - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    };

    if constexpr (M_TILES == 1) {
        run_nt(EngIntTag<1>{});
    } else if constexpr (M_TILES == 2) {
        if (cnt <= 8) run_nt(EngIntTag<1>{});
        else          run_nt(EngIntTag<2>{});
    } else {
        if (cnt <= 8)       run_nt(EngIntTag<1>{});
        else if (cnt <= 16) run_nt(EngIntTag<2>{});
        else                run_nt(EngIntTag<3>{});
    }
}


// Milestone 8/9: All-32-Lane FP16x2 (with optional pre-scaled X_h2/X_sc!) + MLP=2 Shared Expert NVFP4 Stage 1
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
shared_nvfp4_stage1_splitk_t_k(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W13_q,         // [n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,      // [n_blks, 64, 32] packed 2-FP8 scales
    float ws2_g, float ws2_u,
    float* __restrict__ sh_part,             // [M, 4, 2 * I_r]
    int M, int I_r,
    const __half2* __restrict__ X_h2 = nullptr,
    const float* __restrict__ X_sc = nullptr
) {
    const int n_blk = blockIdx.x;
    const int split = blockIdx.y;
    const int m0 = blockIdx.z * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const float ws2 = (lane < 16) ? ws2_g : ws2_u;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    __shared__ __half2 s_X[4][M_STATIC][32];
    __shared__ float s_red[4][M_STATIC][32];

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int gp_start = split * 16 + kwid * 4 + sub * 2;
        const int k_base = gp_start * 32;
        const int64_t off0 = w_base + gp_start * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(W13_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(W13_q + off0 + 32);
        const uint16_t sp0 = W13_s[off0];
        const uint16_t sp1 = W13_s[off0 + 32];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                if (X_h2) {
                    s_X[kwid][m][lane] = X_h2[static_cast<int64_t>(m0 + m) * 1024 + gp_start * 16 + lane];
                } else {
                    const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(X + static_cast<int64_t>(m0 + m) * 2048 + k_base);
                    s_X[kwid][m][lane] = __float22half2_rn(__bfloat1622float2(px2[lane]));
                }
            }
        }
        __syncwarp();
        __half2 wh[8];
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp0 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.x, wq0.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[kwid][m][0]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq0.z, wq0.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[kwid][m][8]), acc[m]);
            }
        }
        {
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp1 >> 8));
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.x, wq1.y), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc0, eng_dot16_h2_f32(wh, &s_X[kwid][m][16]), acc[m]);
            }
            eng_unpack16_fp4_h2_hw(make_uint2(wq1.z, wq1.w), wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < mc) acc[m] = fmaf(sc1, eng_dot16_h2_f32(wh, &s_X[kwid][m][24]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) s_red[kwid][m][lane] = acc[m];
    }
    __syncthreads();
    if (kwid == 0) {
        const int out_col = (lane < 16) ? (n_blk * 16 + lane) : (I_r + n_blk * 16 + (lane - 16));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                const float xsc = (X_h2 && X_sc) ? X_sc[m0 + m] : 1.0f;
                float tot = (s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane]) * ws2 * xsc;
                sh_part[(static_cast<int64_t>(m0 + m) * 4 + split) * (2 * I_r) + out_col] = tot;
            }
        }
    }
}

// Milestone 8/9: Zero-Spill Middle-32L 3-Bit Had-32 Shared Expert Stage 1 (shares scaled X_had_h2 + X_sc with Routed MoE!)

// Phase 13D/14A: 1-Split Blackwell TC Shared Expert NVFP4 Stage 1 -> Compact sh_inter[M, I_r] + sh_blk_amax[M, 32] (2 <= M <= 24!)
template <int M_TILES = 1>
__global__ void __launch_bounds__(256, M_TILES == 1 ? 3 : 2)
shared_nvfp4_stage1_tc_k(
    const __half2* __restrict__ X_h2,        // [M, 1024] pre-scaled __half2
    const float* __restrict__ X_sc,          // [M]
    const uint4* __restrict__ W13_q,         // [n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,      // [n_blks, 64, 32] packed 2-FP8 scales
    float ws2_g, float ws2_u,
    float* __restrict__ sh_inter,            // [M, I_r] FP32 SwiGLU output!
    float* __restrict__ sh_blk_amax,         // [M, 32] per-block max abs (ZERO atomics!)
    int M, int I_r
) {
    const int n_blk = blockIdx.x;
    const int m_off = blockIdx.y * (M_TILES * 8);
    const int M_loc = min(M_TILES * 8, M - m_off);
    if (M_loc <= 0) return;
    X_h2 += static_cast<int64_t>(m_off) * 1024;
    if (X_sc) X_sc += m_off;
    sh_inter += static_cast<int64_t>(m_off) * I_r;
    sh_blk_amax += static_cast<int64_t>(m_off) * 32;
    M = M_loc;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 s_W[8][32][8];    // 8 KB XOR-swizzled, reused as float s_red[8][8][32]!
    __shared__ __half2 s_X[8][SX_M][16]; // 4/8/12 KB XOR-swizzled

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto cvt_sc_u32 = [](uint32_t byte_val, __half2 sc) -> uint32_t {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
        __half2 h; memcpy(&h, &r, 4);
        h = __hmul2(h, sc);
        uint32_t u; memcpy(&u, &h, 4);
        return u;
    };
    auto store_16_fp4 = [&](uint32_t lo, uint32_t hi, __half2 sc) {
        reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0] = make_uint4(
            cvt_sc_u32(lo & 0xFFu, sc), cvt_sc_u32((lo >> 8) & 0xFFu, sc),
            cvt_sc_u32((lo >> 16) & 0xFFu, sc), cvt_sc_u32((lo >> 24) & 0xFFu, sc));
        reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = make_uint4(
            cvt_sc_u32(hi & 0xFFu, sc), cvt_sc_u32((hi >> 8) & 0xFFu, sc),
            cvt_sc_u32((hi >> 16) & 0xFFu, sc), cvt_sc_u32((hi >> 24) & 0xFFu, sc));
    };

    #pragma unroll 1
    for (int sub = 0; sub < 8; ++sub) {
        const int gp = kwid * 8 + sub;
        const int64_t off = w_base + gp * 32 + lane;
        const uint4 wq = eng_ld_cs_u4(W13_q + off);
        const __half2 sc_h2 = eng_decode_fp8x2_h2(eng_ld_cs_u16(W13_s + off));
        {
            int m = lane >> 2, c4 = lane & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
            if constexpr (M_TILES >= 2) {
                int m2 = 8 + m;
                uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m2) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
            }
            if constexpr (M_TILES >= 3) {
                int m3 = 16 + m;
                uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m3) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
            }
        }
        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0;
        store_16_fp4(wq.x, wq.y, __low2half2(sc_h2));
        __syncwarp();
        eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][xb_c0]);
        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);

        store_16_fp4(wq.z, wq.w, __high2half2(sc_h2));
        __syncwarp();
        eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][8 + xb_c0]);
        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_sh = [&](int m_base, int m_cnt,
                        float r0_0, float r0_1, float r0_2, float r0_3,
                        float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        if (tid < 128) {
            int ml = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (ml < m_cnt) {
                const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                float g = (s_red[0*256+ml*32+col] + s_red[1*256+ml*32+col] + s_red[2*256+ml*32+col] + s_red[3*256+ml*32+col] +
                           s_red[4*256+ml*32+col] + s_red[5*256+ml*32+col] + s_red[6*256+ml*32+col] + s_red[7*256+ml*32+col]) * ws2_g * xsc;
                float u = (s_red[0*256+ml*32+16+col] + s_red[1*256+ml*32+16+col] + s_red[2*256+ml*32+16+col] + s_red[3*256+ml*32+16+col] +
                           s_red[4*256+ml*32+16+col] + s_red[5*256+ml*32+16+col] + s_red[6*256+ml*32+16+col] + s_red[7*256+ml*32+16+col]) * ws2_u * xsc;
                y = eng_silu(g) * u;
                sh_inter[static_cast<int64_t>(m_base + ml) * I_r + n_blk * 16 + col] = y;
            }
            float am = (ml < m_cnt) ? fabsf(y) : 0.0f;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (ml < m_cnt && col == 0) sh_blk_amax[(m_base + ml) * 32 + n_blk] = am;
        }
    };
    flush_sh(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_sh(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_sh(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

// Phase 13D/14A: 1-Split Blackwell TC Shared Expert 3-Bit Had-32 Stage 1 -> Compact sh_inter + sh_blk_amax (2 <= M <= 24!)

// Shared Descending Top-32 Packing & Warp-Bitonic Helpers (used by MoE Router, lm_head, and DSpark Markov v3!)
__device__ __forceinline__ uint64_t pack_max_val_id(float val, uint32_t id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | id;
}

__device__ __forceinline__ uint64_t eng_warp_bitonic_desc32(uint64_t val, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, val, j);
            bool dir = ((lane & k) == 0);
            bool lo  = ((lane & j) == 0);
            bool take_max = (dir == lo);
            val = take_max ? (val >= other ? val : other) : (val <= other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t eng_warp_merge_top32_desc(uint64_t a, uint64_t b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t v = (a >= b_rev) ? a : b_rev;
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        bool lo = ((lane & j) == 0);
        v = lo ? (v >= o ? v : o) : (v <= o ? v : o);
    }
    return v;
}

// Exact warp-level split: (a[0..31], b[0..31]) both descending -> (top32, bot32) both descending!
__device__ __forceinline__ void eng_warp_split_desc32(uint64_t& a, uint64_t& b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t top32 = (a >= b_rev) ? a : b_rev;
    uint64_t bot32 = (a >= b_rev) ? b_rev : a;
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o_t = __shfl_xor_sync(0xffffffffu, top32, j);
        uint64_t o_b = __shfl_xor_sync(0xffffffffu, bot32, j);
        bool lo_lane = ((lane & j) == 0);
        top32 = lo_lane ? (top32 >= o_t ? top32 : o_t) : (top32 <= o_t ? top32 : o_t);
        bot32 = lo_lane ? (bot32 >= o_b ? bot32 : o_b) : (bot32 <= o_b ? bot32 : o_b);
    }
    a = top32;
    b = bot32;
}

// Exact warp-level Top-64 merge: (hi[0..31] >= lo[0..31]) U inc[0..31] -> exact new descending (hi, lo)!
__device__ __forceinline__ void eng_warp_merge_top64_desc(uint64_t& hi, uint64_t& lo, uint64_t inc, int lane) {
    eng_warp_split_desc32(hi, inc, lane);
    lo = eng_warp_merge_top32_desc(lo, inc, lane);
}

// Phase 14D-1: Exact warp-level Top-128 merge: (r0>=r1>=r2>=r3) U inc[0..31] -> exact new descending Top-128!
__device__ __forceinline__ void eng_warp_merge_top128_desc(
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3, uint64_t inc, int lane
) {
    eng_warp_split_desc32(r0, inc, lane);
    eng_warp_split_desc32(r1, inc, lane);
    eng_warp_split_desc32(r2, inc, lane);
    r3 = eng_warp_merge_top32_desc(r3, inc, lane);
}

// Phase 13B: Compute exact on-GPU cumulative survival probabilities d_tok_reach[M] for Prob-Weighted MoE-Spec!
__global__ void compute_tok_reach_k(
    const float* __restrict__ d_dr_top1_probs,   // [K] (nullable -> default geometric decay)
    const float* __restrict__ d_alt_ratios,      // [main_len] (nullable; for DDTree branch nodes)
    const int32_t* __restrict__ d_tree_parent,   // [M] (nullable)
    const int32_t* __restrict__ d_tree_is_branch,// [M] (nullable)
    const int32_t* __restrict__ d_tree_depth,    // [M] (nullable)
    float* __restrict__ d_tok_reach,             // [ENG_MAX_SPEC_M]
    int M, int is_sam, int is_ddtree
) {
    if (threadIdx.x != 0) return;
    d_tok_reach[0] = 1.0f;
    for (int m = 1; m < M && m < ENG_MAX_SPEC_M; ++m) {
        if (is_sam || !d_dr_top1_probs) {
            int dep = d_tree_depth ? d_tree_depth[m] : m;
            // Engine V5.2: Smooth front-to-back SAM decay (0.985^dep) covers M=192 without underflowing tail tokens!
            d_tok_reach[m] = powf(is_sam ? 0.985f : 0.92f, static_cast<float>(dep));
        } else if (is_ddtree && d_tree_parent && d_tree_is_branch && d_tree_is_branch[m] != 0) {
            int par = d_tree_parent[m];
            float r_par = (par >= 0 && par < m) ? d_tok_reach[par] : 0.25f;
            bool par_is_br = (par >= 0 && d_tree_is_branch[par] != 0);
            if (!par_is_br) {
                float p_main = fminf(1.0f, fmaxf(0.05f, d_dr_top1_probs[par]));
                float ar = d_alt_ratios ? fmaxf(0.0f, d_alt_ratios[par]) : 0.35f;
                float p_br = fminf(0.45f, fmaxf(0.05f, p_main * ar));
                d_tok_reach[m] = r_par * p_br;
            } else {
                float p_ch = fminf(1.0f, fmaxf(0.05f, d_dr_top1_probs[m - 1]));
                d_tok_reach[m] = r_par * p_ch;
            }
        } else {
            float p = fminf(1.0f, fmaxf(0.01f, d_dr_top1_probs[m - 1]));
            d_tok_reach[m] = d_tok_reach[m - 1] * p;
        }
    }
    for (int m = M; m < ENG_MAX_SPEC_M; ++m) d_tok_reach[m] = 0.0f;
}

// Milestone 9 / Phase 14A P1: 1-CTA Fused MoE Router (M <= 24, 256-bit Mask Bucketing, 8-Warp Bitonic ecap, Faster Top-8, Outer-8L Soft Cap!)

// sm_120a Wave 4A: Ultra-Lean 8-Warp Register-Only M<=16 MoE Router + LPT Bucket Builder!
// 100% bit-exact to moe_router_topk_and_buckets_fused_k when M<=16, ecap=0, sticky=0, topp=1, wmin=0, topk=8.
// Zero 6KB s_emask/s_escore/s_btop/s_kept_list overhead -> ~2.2 us (M<=8) / ~3.5 us (M<=16) instead of 7.2 us!
__global__ void moe_router_topk_fast_m8_k(
    const float* __restrict__ router_shg, // [M, 272]
    int32_t* __restrict__ topk_ids,       // [M, 8]
    float* __restrict__ topk_wts,         // [M, 8]
    float* __restrict__ sh_gate_sig,      // [M]
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    float* __restrict__ moe_inter_amax,   // [M * 8] zeroed here before PDL wait!
    int M
) {
    const int tid = threadIdx.x; // 0..255 (8 warps = 1 warp/token for M<=8, 2 tokens/warp for M<=16!)
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t  s_tids[128];
    __shared__ float    s_twts[128];
    __shared__ uint32_t s_emask[256];
    __shared__ int32_t  s_max_c;
    __shared__ uint8_t  s_bwc[17][8];
    __shared__ int16_t  s_bwp[17][8];
    __shared__ int16_t  s_bwo[17][8];

    s_emask[tid] = 0u;
    if (tid == 0) s_max_c = 0;
    if (moe_inter_amax && tid < M * 8) moe_inter_amax[tid] = 0.0f;

    ENG_PDL_WAIT();
    for (int m = wid; m < M; m += 8) {
            const float* row = router_shg + static_cast<int64_t>(m) * 272;
            if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row[256]);
            const float4 a = reinterpret_cast<const float4*>(row)[lane * 2 + 0];
            const float4 b = reinterpret_cast<const float4*>(row)[lane * 2 + 1];
            float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float my_bv = -1e38f;
            int   my_bi = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
            }
            int   best_ids[8];
            float best_logits[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float bv = my_bv;
                int   bi = my_bi;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                best_ids[k] = bi;
                best_logits[k] = bv;
                if ((bi >> 3) == lane) {
                    v[bi & 7] = -1e38f;
                    my_bv = -1e38f;
                    my_bi = 256;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
                }
            }
            if (lane == 0) {
                const float m0 = best_logits[0];
                float bw[8];
                float wsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float w = __expf(best_logits[k] - m0);
                    bw[k] = w;
                    wsum += w;
                }
                const float inv_w = 1.0f / (wsum + 1e-12f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int id = best_ids[k];
                    const float wt = bw[k] * inv_w;
                    s_tids[m * 8 + k] = id;
                    s_twts[m * 8 + k] = wt;
                    topk_ids[m * 8 + k] = id;
                    topk_wts[m * 8 + k] = wt;
                }
            }
    }
    __syncthreads();
    if (tid < M * 8) {
        const int e = s_tids[tid];
        if (e >= 0) atomicOr(&s_emask[e], 1u << (tid >> 3));
    }
    __syncthreads();

    uint32_t mask = s_emask[tid];
    const int cnt = __popc(mask);
    exp_counts[tid] = cnt;
    int wmax = cnt;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    if (lane == 0 && wmax > 0) atomicMax(&s_max_c, wmax);
    __syncthreads();

    const int max_c = s_max_c;
    int my_rank = 0;
    for (int c = 1; c <= max_c; ++c) {
        const uint32_t bm = __ballot_sync(0xffffffffu, cnt == c);
        if (lane == 0) s_bwc[c][wid] = static_cast<uint8_t>(__popc(bm));
        if (cnt == c) my_rank = __popc(bm & ((1u << lane) - 1u));
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int run_pos = 0, run_off = 0;
        for (int c = max_c; c >= 1; --c) {
            const int wcnt = static_cast<int>(s_bwc[c][lane]);
            int pref = wcnt;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                int pv = __shfl_up_sync(0xFFu, pref, o);
                if (lane >= o) pref += pv;
            }
            const int excl = pref - wcnt;
            s_bwp[c][lane] = static_cast<int16_t>(run_pos + excl);
            s_bwo[c][lane] = static_cast<int16_t>(run_off + excl * c);
            const int tot_c = __shfl_sync(0xFFu, pref, 7);
            run_pos += tot_c;
            run_off += tot_c * c;
        }
        if (lane == 7) *num_active_out = run_pos;
    }
    __syncthreads();

    if (cnt > 0) {
        const int aidx = static_cast<int>(s_bwp[cnt][wid]) + my_rank;
        int off = static_cast<int>(s_bwo[cnt][wid]) + my_rank * cnt;
        active_exps[aidx] = tid;
        active_offsets[aidx] = off;
        while (mask) {
            const int m = __ffs(mask) - 1;
            mask &= (mask - 1u);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (s_tids[m * 8 + k] == tid) {
                    exp_toks[off]  = m;
                    exp_slots[off] = k;
                    exp_wts[off]   = s_twts[m * 8 + k];
                    ++off;
                    break;
                }
            }
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

__global__ void __launch_bounds__(512, 1) moe_router_topk_fast_m16_k(
    const float* __restrict__ router_shg, // [M, 272]
    int32_t* __restrict__ topk_ids,       // [M, 8]
    float* __restrict__ topk_wts,         // [M, 8]
    float* __restrict__ sh_gate_sig,      // [M]
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    float* __restrict__ moe_inter_amax,   // [M * 8] zeroed here before PDL wait!
    int M, const uint32_t* __restrict__ keep_mask = nullptr
) {
    const int tid = threadIdx.x; // 0..511 (16 warps = 1 warp/token for 9<=M<=16; first 8 warps own the 256 experts!)
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t  s_tids[128];
    __shared__ float    s_twts[128];
    __shared__ uint32_t s_emask[256];
    __shared__ int32_t  s_max_c;
    __shared__ uint8_t  s_bwc[17][8];
    __shared__ int16_t  s_bwp[17][8];
    __shared__ int16_t  s_bwo[17][8];

    if (tid < 256) s_emask[tid] = 0u;
    if (tid == 0) s_max_c = 0;
    if (moe_inter_amax && tid < M * 8) moe_inter_amax[tid] = 0.0f;

    ENG_PDL_WAIT();
    for (int m = wid; m < M; m += 16) {
            const float* row = router_shg + static_cast<int64_t>(m) * 272;
            if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row[256]);
            const float4 a = reinterpret_cast<const float4*>(row)[lane * 2 + 0];
            const float4 b = reinterpret_cast<const float4*>(row)[lane * 2 + 1];
            float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float my_bv = -1e38f;
            int   my_bi = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
            }
            int   best_ids[8];
            float best_logits[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float bv = my_bv;
                int   bi = my_bi;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                best_ids[k] = bi;
                best_logits[k] = bv;
                if ((bi >> 3) == lane) {
                    v[bi & 7] = -1e38f;
                    my_bv = -1e38f;
                    my_bi = 256;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
                }
            }
            if (lane == 0) {
                const float m0 = best_logits[0];
                float bw[8];
                float wsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float w = __expf(best_logits[k] - m0);
                    bw[k] = w;
                    wsum += w;
                }
                const float inv_w = 1.0f / (wsum + 1e-12f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const bool live = !keep_mask || (*keep_mask & (1u << m));
                    const int id = live ? best_ids[k] : -1;
                    const float wt = live ? bw[k] * inv_w : 0.f;
                    s_tids[m * 8 + k] = id;
                    s_twts[m * 8 + k] = wt;
                    topk_ids[m * 8 + k] = id;
                    topk_wts[m * 8 + k] = wt;
                }
            }
    }
    __syncthreads();
    if (tid < M * 8) {
        const int e = s_tids[tid];
        if (e >= 0) atomicOr(&s_emask[e], 1u << (tid >> 3));
    }
    __syncthreads();

    uint32_t mask = 0u;
    int cnt = 0;
    int my_rank = 0;
    if (tid < 256) {
        mask = s_emask[tid];
        cnt = __popc(mask);
        exp_counts[tid] = cnt;
        int wmax = cnt;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
        if (lane == 0 && wmax > 0) atomicMax(&s_max_c, wmax);
    }
    __syncthreads();

    const int max_c = s_max_c;
    if (tid < 256) {
        for (int c = 1; c <= max_c; ++c) {
            const uint32_t bm = __ballot_sync(0xffffffffu, cnt == c);
            if (lane == 0) s_bwc[c][wid] = static_cast<uint8_t>(__popc(bm));
            if (cnt == c) my_rank = __popc(bm & ((1u << lane) - 1u));
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int run_pos = 0, run_off = 0;
        for (int c = max_c; c >= 1; --c) {
            const int wcnt = static_cast<int>(s_bwc[c][lane]);
            int pref = wcnt;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                int pv = __shfl_up_sync(0xFFu, pref, o);
                if (lane >= o) pref += pv;
            }
            const int excl = pref - wcnt;
            s_bwp[c][lane] = static_cast<int16_t>(run_pos + excl);
            s_bwo[c][lane] = static_cast<int16_t>(run_off + excl * c);
            const int tot_c = __shfl_sync(0xFFu, pref, 7);
            run_pos += tot_c;
            run_off += tot_c * c;
        }
        if (lane == 7) *num_active_out = run_pos;
    }
    __syncthreads();

    if (tid < 256 && cnt > 0) {
        const int aidx = static_cast<int>(s_bwp[cnt][wid]) + my_rank;
        int off = static_cast<int>(s_bwo[cnt][wid]) + my_rank * cnt;
        active_exps[aidx] = tid;
        active_offsets[aidx] = off;
        while (mask) {
            const int m = __ffs(mask) - 1;
            mask &= (mask - 1u);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (s_tids[m * 8 + k] == tid) {
                    exp_toks[off]  = m;
                    exp_slots[off] = k;
                    exp_wts[off]   = s_twts[m * 8 + k];
                    ++off;
                    break;
                }
            }
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

__global__ void moe_router_topk_and_buckets_fused_k(
    const float* __restrict__ router_shg, // [M, 272] (ignored if router_part3_f32 != nullptr!)
    int32_t* __restrict__ topk_ids,       // [M, 8]
    float* __restrict__ topk_wts,         // [M, 8]
    float* __restrict__ sh_gate_sig,      // [M]
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    const int32_t* __restrict__ d_tree_depth,     // optional [M]
    const int32_t* __restrict__ d_tree_is_branch, // optional [M]
    int M, int moe_topk, float moe_topp, int moe_ecap,
    const float* __restrict__ d_tok_reach = nullptr,      // optional [M]
    const float* __restrict__ router_part3_f32 = nullptr, // optional [3 or 4, M, 272] Split-K TC router partials!
    float* __restrict__ moe_inter_amax = nullptr,         // optional [M * 8] zeroed here for Single-Pass Stage 2!
    int outer_exact_depth = 0,                            // Phase 14A P1: >0 protects Pos 0 + Depths 1..outer_exact_depth + Depth-0 branches as 100% Exact Top-8!
    int use_pdl = 0,                                      // Phase 14C B3: Early PDL trigger so Stage 1 overlaps CTA exit!
    int router_split_k = 0,                               // Phase 14D-3: 4 => 4-way split-K reduction; 0/3 => 3-way
    int use_pdl_in = 0,                                   // Phase 14D-3: Wait for router_bf16_tc_sk4_k via PDL after SMEM init!
    int ecap_coalesce = 0,                                // v14 Stage A1: PW-ecap + Root-Coalesced Leaf Fallback (refills dropped slots from kept experts!)
    int batch_Mb = 0,                                     // v28 Fix 1: >0 => packed multi-stream depth = tid % batch_Mb (100% root-exact for all B streams!)
    uint8_t* __restrict__ exp_hero_mask = nullptr,        // ALDRISE Anisotropic Mipmap: [256] 1=Hero (MIP-0 QTIP), 0=Tail (MIP-2 2-bit)!
    int hero_k = 0,                                       // Top-hero_k experts per token get MIP-0 Hero precision!
    int hero_ecap_prot = 0,                               // >0: protect every token's Top-hero_ecap_prot experts from ecap eviction!
    float sticky_eps = 0.0f,                              // Game-Dev VRS Sticky-Expert L2 Hysteresis: +eps logit bias to L2-hot experts across M!
    int32_t* __restrict__ hero_active_exps = nullptr,     // Bindless Compact Hero list [256] (LPT-ordered, ZERO early-exit CTAs!)
    int32_t* __restrict__ hero_active_offs = nullptr,     // [256]
    int32_t* __restrict__ hero_num_active  = nullptr,     // [1]
    int32_t* __restrict__ tail_active_exps = nullptr,     // Bindless Compact Tail list [256] (LPT-ordered, ZERO early-exit CTAs!)
    int32_t* __restrict__ tail_active_offs = nullptr,     // [256]
    int32_t* __restrict__ tail_num_active  = nullptr,     // [1]
    int depth_start = 0,                                  // Game-Dev Cascaded Shadow Maps / Distance Culling: apply depth_topk/depth_sticky for d >= depth_start!
    int depth_topk = 0,                                   // Far-camera Top-K for tree depth >= depth_start (0=off)
    float depth_sticky_eps = 0.0f,                        // Far-camera +eps L2-hot hysteresis for depth >= depth_start!
    float moe_weight_min = 0.0f, const uint32_t* __restrict__ keep_mask = nullptr
) {
    const int tid = threadIdx.x; // 0..255 (8 warps!)
    const int wid = tid >> 5, lane = tid & 31;
    const int K_sel = (moe_topk >= 1 && moe_topk <= 8) ? moe_topk : 8;
    const int total = M * 8;

    extern __shared__ __half s_rlogits_dyn[]; // [M * 256] dynamic SMEM when M <= 128 (0 B for M > 128 -> L2 router_shg!)
    const bool use_smem_rlogits = (M <= 128);
    __shared__ int32_t s_tids[ENG_MAX_SPEC_M * 8];
    __shared__ float   s_twts[ENG_MAX_SPEC_M * 8];
    __shared__ int32_t s_dep[ENG_MAX_SPEC_M];
    __shared__ int32_t s_isb[ENG_MAX_SPEC_M];
    __shared__ int32_t s_nact_raw;
    __shared__ int32_t s_max_c;
    __shared__ int32_t s_ecnt[256];
    __shared__ unsigned long long s_emask[3][256];     // 6 KiB: 192-bit per-token mask (M <= 192; experts are distinct per token!)
    __shared__ float s_escore[256];
    __shared__ int32_t s_keep[256];
    __shared__ int32_t s_act_raw[256];
    __shared__ uint64_t s_btop[8][32];
    __shared__ int32_t s_kept_list[256];               // 1 KiB: compact kept expert IDs
    __shared__ int32_t s_nkept;

    // Zero SMEM + moe_inter_amax + load tree metadata BEFORE PDL wait so it overlaps 100% with router GEMM tail!
    if (tid == 0) { s_nact_raw = 0; s_max_c = 0; s_nkept = 0; }
    if (moe_inter_amax) {
        for (int i = tid; i < total; i += 256) moe_inter_amax[i] = 0.0f;
    }
    if (tid < M) {
        s_dep[tid] = d_tree_depth ? d_tree_depth[tid] : ((batch_Mb > 0) ? (tid % batch_Mb) : tid);
        s_isb[tid] = (d_tree_is_branch && d_tree_is_branch[tid] != 0) ? 1 : 0;
    }
    s_ecnt[tid] = 0;
    s_emask[0][tid] = 0ULL;
    s_emask[1][tid] = 0ULL;
    s_emask[2][tid] = 0ULL;
    s_escore[tid] = 0.0f;
    s_keep[tid] = 0;

    #if __CUDA_ARCH__ >= 900
    if (use_pdl_in) cudaGridDependencySynchronize();
    #else
    (void)use_pdl_in;
    #endif

    // Phase 1: Single-Pass Register-Cached Raw-Logit Top-8 (float4 vectorized loads + uint4 SMEM logit pack!)
    const int64_t r_sp_stride = static_cast<int64_t>(M) * 272;
    for (int m = wid; m < M; m += 8) {
        float v[8];
        if (router_part3_f32) {
            const float* r0 = router_part3_f32 + 0 * r_sp_stride + static_cast<int64_t>(m) * 272;
            const float* r1 = router_part3_f32 + 1 * r_sp_stride + static_cast<int64_t>(m) * 272;
            const float* r2 = router_part3_f32 + 2 * r_sp_stride + static_cast<int64_t>(m) * 272;
            const float4 a0 = reinterpret_cast<const float4*>(r0)[lane * 2 + 0];
            const float4 b0 = reinterpret_cast<const float4*>(r0)[lane * 2 + 1];
            const float4 a1 = reinterpret_cast<const float4*>(r1)[lane * 2 + 0];
            const float4 b1 = reinterpret_cast<const float4*>(r1)[lane * 2 + 1];
            const float4 a2 = reinterpret_cast<const float4*>(r2)[lane * 2 + 0];
            const float4 b2 = reinterpret_cast<const float4*>(r2)[lane * 2 + 1];
            if (router_split_k == 4) {
                const float* r3 = router_part3_f32 + 3 * r_sp_stride + static_cast<int64_t>(m) * 272;
                if (lane == 0) sh_gate_sig[m] = eng_sigmoid((r0[256] + r1[256]) + (r2[256] + r3[256]));
                const float4 a3 = reinterpret_cast<const float4*>(r3)[lane * 2 + 0];
                const float4 b3 = reinterpret_cast<const float4*>(r3)[lane * 2 + 1];
                v[0] = (a0.x + a1.x) + (a2.x + a3.x);
                v[1] = (a0.y + a1.y) + (a2.y + a3.y);
                v[2] = (a0.z + a1.z) + (a2.z + a3.z);
                v[3] = (a0.w + a1.w) + (a2.w + a3.w);
                v[4] = (b0.x + b1.x) + (b2.x + b3.x);
                v[5] = (b0.y + b1.y) + (b2.y + b3.y);
                v[6] = (b0.z + b1.z) + (b2.z + b3.z);
                v[7] = (b0.w + b1.w) + (b2.w + b3.w);
            } else {
                if (lane == 0) sh_gate_sig[m] = eng_sigmoid(r0[256] + r1[256] + r2[256]);
                v[0] = a0.x + a1.x + a2.x;
                v[1] = a0.y + a1.y + a2.y;
                v[2] = a0.z + a1.z + a2.z;
                v[3] = a0.w + a1.w + a2.w;
                v[4] = b0.x + b1.x + b2.x;
                v[5] = b0.y + b1.y + b2.y;
                v[6] = b0.z + b1.z + b2.z;
                v[7] = b0.w + b1.w + b2.w;
            }
        } else {
            const float* row_p = router_shg + static_cast<int64_t>(m) * 272;
            if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row_p[256]);
            const float4 a0 = reinterpret_cast<const float4*>(row_p)[lane * 2 + 0];
            const float4 b0 = reinterpret_cast<const float4*>(row_p)[lane * 2 + 1];
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = b0.x; v[5] = b0.y; v[6] = b0.z; v[7] = b0.w;
        }
        const bool use_vrs_sticky = ((sticky_eps > 0.0f || (depth_start > 0 && depth_sticky_eps > 0.0f)) && M >= 2);
        if (use_smem_rlogits && ((ecap_coalesce && moe_ecap > 0) || use_vrs_sticky)) {
            __half2 h0 = __floats2half2_rn(v[0], v[1]);
            __half2 h1 = __floats2half2_rn(v[2], v[3]);
            __half2 h2 = __floats2half2_rn(v[4], v[5]);
            __half2 h3 = __floats2half2_rn(v[6], v[7]);
            uint4 pk;
            memcpy(&pk.x, &h0, 4);
            memcpy(&pk.y, &h1, 4);
            memcpy(&pk.z, &h2, 4);
            memcpy(&pk.w, &h3, 4);
            reinterpret_cast<uint4*>(s_rlogits_dyn + m * 256)[lane] = pk;
        }
        if (use_vrs_sticky) continue;

        const int m_dep = d_tree_depth ? d_tree_depth[m] : m;
        const int K_m = (depth_start > 0 && depth_topk >= 2 && depth_topk < K_sel && m_dep >= depth_start) ? depth_topk : K_sel;

        float my_bv = -1e38f;
        int my_bi = 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }

        int best_ids[8];
        float best_logits[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_bv;
            int bi = my_bi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            best_ids[k] = bi;
            best_logits[k] = bv;
            if ((bi >> 3) == lane) {
                v[bi & 7] = -1e38f;
                my_bv = -1e38f;
                my_bi = 256;
                #pragma unroll
                for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
            }
        }
        if (lane == 0) {
            const float m0 = best_logits[0];
            float best_wts[8];
            float wsum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float w = expf(best_logits[k] - m0);
                best_wts[k] = w;
                if (k < K_m) wsum += w;
            }
            float inv_w = 1.0f / (wsum + 1e-12f);
            int keep = K_m;
            if (moe_topp < 0.99999f && moe_topp > 0.0f) {
                float cum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < K_m) {
                        cum += best_wts[k] * inv_w;
                        if (cum >= moe_topp && keep == K_m) keep = k + 1;
                    }
                }
                if (keep < 2 && K_m >= 2) keep = 2; // Always protect at least Top-2 hero experts!
                float wsum2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) if (k < keep) wsum2 += best_wts[k];
                inv_w = 1.0f / (wsum2 + 1e-12f);
            }
            if (moe_weight_min > 0.0f) {
                int keep_oc = keep;
                while (keep_oc > 2 && (best_wts[keep_oc - 1] * inv_w) < moe_weight_min) {
                    --keep_oc;
                }
                if (keep_oc < keep) {
                    keep = keep_oc;
                    float wsum2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) if (k < keep) wsum2 += best_wts[k];
                    inv_w = 1.0f / (wsum2 + 1e-12f);
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const bool live = k < keep && (!keep_mask || (*keep_mask & (1u << m)));
                int id_out = live ? best_ids[k] : -1;
                float wt_out = live ? (best_wts[k] * inv_w) : 0.0f;
                s_tids[m * 8 + k] = id_out;
                s_twts[m * 8 + k] = wt_out;
                if (moe_ecap <= 0) {
                    topk_ids[m * 8 + k] = id_out;
                    topk_wts[m * 8 + k] = wt_out;
                }
            }
        }
    }
    __syncthreads();

    // Game-Dev VRS Sticky-Expert L2 Hysteresis (256-thread cooperative Top-K, 1 thread per expert, ~4 us total!)
    // Token 0 picks exact Top-8 -> marks L2-hot; tokens 1..M-1 add +sticky_eps to L2-hot experts,
    // snapping borderline tail ties to already-loaded experts while strong Hero experts always win!
    // Softmax weights are ALWAYS computed from TRUE unbiased logits!
    __shared__ float   s_vrs_wmax[8];
    __shared__ int32_t s_vrs_widx[8];
    if ((sticky_eps > 0.0f || (depth_start > 0 && depth_sticky_eps > 0.0f)) && M >= 2) {
        bool my_hot = false;
        for (int m = 0; m < M; ++m) {
            const int m_dep = d_tree_depth ? d_tree_depth[m] : m;
            const int K_m = (depth_start > 0 && depth_topk >= 2 && depth_topk < K_sel && m_dep >= depth_start) ? depth_topk : K_sel;
            const float eps_m = (depth_start > 0 && depth_sticky_eps > 0.0f && m_dep >= depth_start)
                ? fmaxf(sticky_eps, depth_sticky_eps) : sticky_eps;
            const float raw_lg = __half2float(s_rlogits_dyn[m * 256 + tid]);
            float sc = (m > 0 && my_hot && eps_m > 0.0f) ? (raw_lg + eps_m) : raw_lg;
            int   best_ids_0[8];
            float best_lgs_0[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k >= K_m) {
                    if (tid == 0) { best_ids_0[k] = -1; best_lgs_0[k] = -1e38f; }
                    continue;
                }
                float bv = sc;
                int   bi = tid;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_vrs_wmax[wid] = bv; s_vrs_widx[wid] = bi; }
                __syncthreads();
                if (wid == 0) {
                    float wb = (lane < 8) ? s_vrs_wmax[lane] : -1e38f;
                    int   wi = (lane < 8) ? s_vrs_widx[lane] : 256;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffffu, wb, o);
                        int   oi = __shfl_xor_sync(0xffffffffu, wi, o);
                        if (ov > wb || (ov == wb && oi < wi)) { wb = ov; wi = oi; }
                    }
                    if (lane == 0) {
                        s_tids[m * 8 + k] = wi;
                        best_ids_0[k] = wi;
                        best_lgs_0[k] = __half2float(s_rlogits_dyn[m * 256 + wi]);
                    }
                }
                __syncthreads();
                if (tid == s_tids[m * 8 + k]) {
                    sc = -1e38f;
                    my_hot = true;
                }
            }
            if (tid == 0) {
                float m0 = best_lgs_0[0];
                #pragma unroll
                for (int k = 1; k < 8; ++k) if (k < K_m && best_lgs_0[k] > m0) m0 = best_lgs_0[k];
                float best_wts[8];
                float wsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float w = (k < K_m) ? expf(best_lgs_0[k] - m0) : 0.0f;
                    best_wts[k] = w;
                    if (k < K_m) wsum += w;
                }
                float inv_w = 1.0f / (wsum + 1e-12f);
                int keep = K_m;
                if (moe_topp < 0.99999f && moe_topp > 0.0f) {
                    float cum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < K_m) {
                            cum += best_wts[k] * inv_w;
                            if (cum >= moe_topp && keep == K_m) keep = k + 1;
                        }
                    }
                    if (keep < 2 && K_m >= 2) keep = 2;
                    float wsum2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) if (k < keep) wsum2 += best_wts[k];
                    inv_w = 1.0f / (wsum2 + 1e-12f);
                }
                if (moe_weight_min > 0.0f) {
                    // Occlusion culling: drop any expert beyond Top-2 whose normalized weight < moe_weight_min
                    float wsum_oc = 0.0f;
                    int kept_oc = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < keep && (k < 2 || (best_wts[k] * inv_w) >= moe_weight_min)) {
                            wsum_oc += best_wts[k];
                            ++kept_oc;
                        } else if (k < keep) {
                            best_ids_0[k] = -1;
                            best_wts[k] = 0.0f;
                        }
                    }
                    if (kept_oc < keep) inv_w = 1.0f / (wsum_oc + 1e-12f);
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int id_out = (k < keep) ? best_ids_0[k] : -1;
                    float wt_out = (id_out >= 0) ? (best_wts[k] * inv_w) : 0.0f;
                    s_tids[m * 8 + k] = id_out;
                    s_twts[m * 8 + k] = wt_out;
                    if (moe_ecap <= 0) {
                        topk_ids[m * 8 + k] = id_out;
                        topk_wts[m * 8 + k] = wt_out;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 1b: 128-bit Per-Token Bitmask Scatter-Score (M <= 128!) + 8-Warp Bitonic ecap (n_raw <= 256) + 2-Barrier Full-Histogram LPT!
    // (s_ecnt/s_emask/s_escore/s_keep were already zeroed above before PDL sync!)
    for (int idx = tid; idx < total; idx += 256) {
        const int e = s_tids[idx];
        if (e >= 0) {
            const int m = idx >> 3;
            atomicAdd(&s_ecnt[e], 1);
            atomicOr(&s_emask[m >> 6][e], 1ULL << (m & 63));
            if (moe_ecap > 0) {
                const int k = idx & 7;
                const int dep = s_dep[m];
                const bool is_br = (s_isb[m] != 0);
                const float p_reach = d_tok_reach
                    ? d_tok_reach[m]
                    : (is_br ? 0.25f : powf(0.85f, static_cast<float>(dep)));
                if (ecap_coalesce) {
                    if (dep == 0 && !is_br) {
                        atomicAdd(&s_escore[e], 1e8f + s_twts[idx]);
                    } else if (hero_ecap_prot > 0 && k < hero_ecap_prot) {
                        // Engine V5.3 Shared-Hero + Front-to-Back Tie-Break: multi-token heroes always win; equal-hit heroes break ties F2B!
                        atomicAdd(&s_escore[e], 1e6f * (1.0f + 0.05f * p_reach) + s_twts[idx]);
                    } else {
                        atomicAdd(&s_escore[e], p_reach * (s_twts[idx] + (k == 0 ? 0.25f : 0.0f)));
                    }
                } else {
                    if (dep == 0 && !is_br) {
                        atomicAdd(&s_escore[e], 1e8f + s_twts[idx]);
                    } else if (hero_ecap_prot > 0 && k < hero_ecap_prot) {
                        atomicAdd(&s_escore[e], 1e6f * (1.0f + 0.05f * p_reach) + s_twts[idx]);
                    } else if (outer_exact_depth > 0 && ((!is_br && dep <= outer_exact_depth) || (is_br && dep <= 1))) {
                        atomicAdd(&s_escore[e], 1e7f + s_twts[idx]);
                    } else {
                        int min_k;
                        if (is_br) {
                            min_k = 2;
                        } else if (M < 4) {
                            min_k = (dep == 1) ? 6 : 5;
                        } else {
                            if      (dep == 1) min_k = 6;
                            else if (dep == 2) min_k = 5;
                            else if (dep == 3) min_k = 4;
                            else if (dep == 4) min_k = 3;
                            else if (dep <= 6) min_k = 2;
                            else               min_k = 1;
                        }
                        const float bonus = (k < min_k) ? 1000.0f : 0.0f;
                        atomicAdd(&s_escore[e], p_reach * (s_twts[idx] + bonus));
                    }
                }
            }
        }
    }
    __syncthreads();

    int cnt = s_ecnt[tid];
    uint64_t m_mask[3];
    m_mask[0] = static_cast<uint64_t>(s_emask[0][tid]);
    m_mask[1] = static_cast<uint64_t>(s_emask[1][tid]);
    m_mask[2] = static_cast<uint64_t>(s_emask[2][tid]);
    if (moe_ecap > 0) {
        const int raw_cnt = cnt;
        const float score = (raw_cnt > 0) ? s_escore[tid] : -1.0f;
        if (raw_cnt > 0) {
            int pos = atomicAdd(&s_nact_raw, 1);
            s_act_raw[pos] = tid;
        }
        __syncthreads();

        const int n_raw = s_nact_raw;
        if (n_raw <= moe_ecap) {
            if (raw_cnt > 0) s_keep[tid] = 1;
            for (int idx = tid; idx < total; idx += 256) {
                topk_ids[idx] = s_tids[idx];
                topk_wts[idx] = s_twts[idx];
            }
        } else {
            if (n_raw <= 256 && moe_ecap <= 32) {
                const int e_idx = (tid < n_raw) ? s_act_raw[tid] : -1;
                const uint64_t pkt = (e_idx >= 0) ? pack_max_val_id(s_escore[e_idx], static_cast<uint32_t>(255 - e_idx)) : 0ULL;
                uint64_t ws = eng_warp_bitonic_desc32(pkt, lane);
                s_btop[wid][lane] = ws;
                __syncthreads();
                if (n_raw > 128) {
                    if (wid < 4) s_btop[wid][lane] = eng_warp_merge_top32_desc(ws, s_btop[wid + 4][lane], lane);
                    __syncthreads();
                    ws = s_btop[wid][lane];
                }
                if (n_raw <= 64) {
                    if (wid == 0) {
                        uint64_t top = eng_warp_merge_top32_desc(ws, s_btop[1][lane], lane);
                        const bool valid_k = (lane < moe_ecap && top > 0ULL);
                        if (valid_k) {
                            int keep_e = 255 - static_cast<int>(top & 0xFFFFFFFFull);
                            s_keep[keep_e] = 1;
                            if (ecap_coalesce) s_kept_list[lane] = keep_e;
                        }
                        if (ecap_coalesce) {
                            const int nk_w = __popc(__ballot_sync(0xffffffffu, valid_k));
                            if (lane == 0) s_nkept = nk_w;
                        }
                    }
                } else {
                    if (wid < 2) {
                        s_btop[wid][lane] = eng_warp_merge_top32_desc(ws, s_btop[wid + 2][lane], lane);
                    }
                    __syncthreads();
                    if (wid == 0) {
                        uint64_t top = eng_warp_merge_top32_desc(s_btop[0][lane], s_btop[1][lane], lane);
                        const bool valid_k = (lane < moe_ecap && top > 0ULL);
                        if (valid_k) {
                            int keep_e = 255 - static_cast<int>(top & 0xFFFFFFFFull);
                            s_keep[keep_e] = 1;
                            if (ecap_coalesce) s_kept_list[lane] = keep_e;
                        }
                        if (ecap_coalesce) {
                            const int nk_w = __popc(__ballot_sync(0xffffffffu, valid_k));
                            if (lane == 0) s_nkept = nk_w;
                        }
                    }
                }
            } else if (n_raw <= 256 && moe_ecap <= 64) {
                // Phase 14C B3: 8-Warp Bitonic Top-64 (reuses s_btop[0..3]=hi, s_btop[4..7]=lo -> 0 extra SMEM!)
                const int e_idx = (tid < n_raw) ? s_act_raw[tid] : -1;
                const uint64_t pkt = (e_idx >= 0) ? pack_max_val_id(s_escore[e_idx], static_cast<uint32_t>(255 - e_idx)) : 0ULL;
                uint64_t ws = eng_warp_bitonic_desc32(pkt, lane);
                s_btop[wid][lane] = ws;
                __syncthreads();
                if (wid < 4) {
                    uint64_t hi = ws, lo = 0ULL;
                    eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 4][lane], lane);
                    s_btop[wid][lane] = hi;
                    s_btop[wid + 4][lane] = lo;
                }
                __syncthreads();
                if (wid < 2) {
                    uint64_t hi = s_btop[wid][lane], lo = s_btop[wid + 4][lane];
                    eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 2][lane], lane);
                    eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 6][lane], lane);
                    s_btop[wid][lane] = hi;
                    s_btop[wid + 4][lane] = lo;
                }
                __syncthreads();
                if (wid == 0) {
                    uint64_t hi = s_btop[0][lane], lo = s_btop[4][lane];
                    eng_warp_merge_top64_desc(hi, lo, s_btop[1][lane], lane);
                    eng_warp_merge_top64_desc(hi, lo, s_btop[5][lane], lane);
                    const bool valid_hi = (hi > 0ULL);
                    const bool valid_lo = (32 + lane < moe_ecap && lo > 0ULL);
                    if (valid_hi) {
                        int keep_e = 255 - static_cast<int>(hi & 0xFFFFFFFFull);
                        s_keep[keep_e] = 1;
                        if (ecap_coalesce) s_kept_list[lane] = keep_e;
                    }
                    if (valid_lo) {
                        int keep_e = 255 - static_cast<int>(lo & 0xFFFFFFFFull);
                        s_keep[keep_e] = 1;
                        if (ecap_coalesce) s_kept_list[32 + lane] = keep_e;
                    }
                    if (ecap_coalesce) {
                        const int nk_w = __popc(__ballot_sync(0xffffffffu, valid_hi)) +
                                         __popc(__ballot_sync(0xffffffffu, valid_lo));
                        if (lane == 0) s_nkept = nk_w;
                    }
                }
            } else if (raw_cnt > 0) {
                int rk = 0;
                for (int j = 0; j < n_raw; ++j) {
                    int oe = s_act_raw[j];
                    float os = s_escore[oe];
                    if (os > score || (os == score && oe < tid)) rk++;
                }
                const int keep_me = (rk < moe_ecap) ? 1 : 0;
                s_keep[tid] = keep_me;
                if (ecap_coalesce && keep_me) {
                    int kp = atomicAdd(&s_nkept, 1);
                    s_kept_list[kp] = tid;
                }
            }
            __syncthreads();

            if (ecap_coalesce) {
                // v16 Upgrade 2: All-8-Warp Parallel Warp-Bitonic Coalescer (0 serial loops, 100% bit-exact to v14!)
                const int nk_tot = s_nkept;
                for (int m = wid; m < M; m += 8) {
                    const int orig_id = (lane < 8) ? s_tids[m * 8 + lane] : -1;
                    const bool orig_kept = (orig_id >= 0) && (s_keep[orig_id] != 0);
                    const bool orig_drop = (orig_id >= 0) && !orig_kept;
                    const uint32_t drop_mask = __ballot_sync(0xffffffffu, orig_drop);
                    if (drop_mask == 0u) {
                        if (lane < 8) {
                            topk_ids[m * 8 + lane] = orig_id;
                            topk_wts[m * 8 + lane] = s_twts[m * 8 + lane];
                        }
                        continue;
                    }
                    const int kept_e = orig_kept ? orig_id : -1;
                    const int k0 = __shfl_sync(0xffffffffu, kept_e, 0);
                    const int k1 = __shfl_sync(0xffffffffu, kept_e, 1);
                    const int k2 = __shfl_sync(0xffffffffu, kept_e, 2);
                    const int k3 = __shfl_sync(0xffffffffu, kept_e, 3);
                    const int k4 = __shfl_sync(0xffffffffu, kept_e, 4);
                    const int k5 = __shfl_sync(0xffffffffu, kept_e, 5);
                    const int k6 = __shfl_sync(0xffffffffu, kept_e, 6);
                    const int k7 = __shfl_sync(0xffffffffu, kept_e, 7);

                    uint64_t top_rep = 0ULL;
                    for (int base = 0; base < nk_tot; base += 32) {
                        const int idx = base + lane;
                        uint64_t pkt = 0ULL;
                        if (idx < nk_tot) {
                            const int cand_e = s_kept_list[idx];
                            const bool used = (cand_e == k0 || cand_e == k1 || cand_e == k2 || cand_e == k3 ||
                                               cand_e == k4 || cand_e == k5 || cand_e == k6 || cand_e == k7);
                            if (!used) {
                                float lv = use_smem_rlogits
                                    ? __half2float(s_rlogits_dyn[m * 256 + cand_e])
                                    : router_shg[static_cast<int64_t>(m) * 272 + cand_e];
                                if (lv == 0.0f) lv = 0.0f;
                                pkt = pack_max_val_id(lv, static_cast<uint32_t>(255 - cand_e));
                            }
                        }
                        uint64_t chunk_s = eng_warp_bitonic_desc32(pkt, lane);
                        top_rep = (base == 0) ? chunk_s : eng_warp_merge_top32_desc(top_rep, chunk_s, lane);
                    }

                    const int drop_rank = orig_drop ? __popc(drop_mask & ((1u << lane) - 1u)) : 0;
                    const uint64_t my_rep = __shfl_sync(0xffffffffu, top_rep, drop_rank);
                    int final_id = orig_kept ? orig_id : -1;
                    if (orig_drop && my_rep != 0ULL) {
                        final_id = 255 - static_cast<int>(my_rep & 0xFFFFFFFFull);
                        atomicAdd(&s_ecnt[final_id], 1);
                        atomicOr(&s_emask[m >> 6][final_id], 1ULL << (m & 63));
                    }
                    if (lane < 8) {
                        float lv = (final_id >= 0)
                            ? (use_smem_rlogits ? __half2float(s_rlogits_dyn[m * 256 + final_id])
                                                : router_shg[static_cast<int64_t>(m) * 272 + final_id])
                            : -1e38f;
                        float lmax = lv;
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            lmax = fmaxf(lmax, __shfl_xor_sync(0xFFu, lmax, off));
                        }
                        float w = (final_id >= 0) ? expf(lv - lmax) : 0.0f;
                        float wsum = w;
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            wsum += __shfl_xor_sync(0xFFu, wsum, off);
                        }
                        const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 0.0f;
                        const float w_out = w * inv_w;
                        s_tids[m * 8 + lane] = final_id;
                        s_twts[m * 8 + lane] = w_out;
                        topk_ids[m * 8 + lane] = final_id;
                        topk_wts[m * 8 + lane] = w_out;
                    }
                }
                __syncthreads();
                if (s_keep[tid]) {
                    cnt = s_ecnt[tid];
                    m_mask[0] = static_cast<uint64_t>(s_emask[0][tid]);
                    m_mask[1] = static_cast<uint64_t>(s_emask[1][tid]);
                    m_mask[2] = static_cast<uint64_t>(s_emask[2][tid]);
                } else {
                    cnt = 0;
                    m_mask[0] = 0ULL;
                    m_mask[1] = 0ULL;
                    m_mask[2] = 0ULL;
                }
            } else {
                for (int m = wid; m < M; m += 8) {
                    if (lane < 8) {
                        const int id = s_tids[m * 8 + lane];
                        const bool kept = (id >= 0 && s_keep[id] != 0);
                        const bool dropped = (id >= 0 && !kept);
                        const bool any_drop = (__ballot_sync(0xFFu, dropped) != 0u);
                        int out_id = kept ? id : -1;
                        float w = kept ? s_twts[m * 8 + lane] : 0.0f;
                        if (any_drop) {
                            float wsum = w;
                            #pragma unroll
                            for (int off = 4; off > 0; off >>= 1) {
                                wsum += __shfl_xor_sync(0xFFu, wsum, off);
                            }
                            const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 0.0f;
                            w *= inv_w;
                        }
                        s_tids[m * 8 + lane] = out_id;
                        s_twts[m * 8 + lane] = w;
                        topk_ids[m * 8 + lane] = out_id;
                        topk_wts[m * 8 + lane] = w;
                    }
                }
                if (!s_keep[tid]) {
                    cnt = 0;
                    m_mask[0] = 0ULL;
                    m_mask[1] = 0ULL;
                    m_mask[2] = 0ULL;
                }
            }
        }
        int wmax = cnt;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        if (lane == 0 && wmax > 0) atomicMax(&s_max_c, wmax);
        __syncthreads();
    } else {
        int wmax = cnt;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        if (lane == 0 && wmax > 0) atomicMax(&s_max_c, wmax);
        __syncthreads();
    }
    exp_counts[tid] = cnt;

    // ALDRISE Anisotropic Per-Expert Mipmap Tagging: mark any expert selected in any token's Top-hero_k as MIP-0 Hero!
    __shared__ uint8_t s_hero_mip[256];
    if (exp_hero_mask && hero_k > 0) {
        s_hero_mip[tid] = 0;
        __syncthreads();
        for (int idx = tid; idx < total; idx += 256) {
            if ((idx & 7) < hero_k) {
                const int he = s_tids[idx];
                if (he >= 0) s_hero_mip[he] = 1;
            }
        }
        __syncthreads();
        exp_hero_mask[tid] = s_hero_mip[tid];
    }

    // Phase 2: 2-Barrier Full-Histogram LPT bounded by exact max_c <= M (skips empty tail buckets!)
    const int max_c = s_max_c;
    __shared__ uint8_t s_bwc[ENG_MAX_SPEC_M + 1][8];
    __shared__ int16_t s_bwp[ENG_MAX_SPEC_M + 1][8];
    __shared__ int16_t s_bwo[ENG_MAX_SPEC_M + 1][8];
    int my_rank = 0;
    for (int c = 1; c <= max_c; ++c) {
        const uint32_t mask = __ballot_sync(0xffffffffu, cnt == c);
        if (lane == 0) s_bwc[c][wid] = static_cast<uint8_t>(__popc(mask));
        if (cnt == c) my_rank = __popc(mask & ((1u << lane) - 1u));
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int run_pos = 0, run_off = 0;
        for (int c = max_c; c >= 1; --c) {
            const int wcnt = static_cast<int>(s_bwc[c][lane]);
            int pref = wcnt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int v = __shfl_up_sync(0xFFu, pref, off);
                if (lane >= off) pref += v;
            }
            const int tot_c = __shfl_sync(0xFFu, pref, 7);
            s_bwp[c][lane] = static_cast<int16_t>(run_pos + (pref - wcnt));
            s_bwo[c][lane] = static_cast<int16_t>(run_off + (pref - wcnt) * c);
            run_pos += tot_c;
            run_off += tot_c * c;
        }
        if (lane == 0) *num_active_out = run_pos;
    }
    __syncthreads();

    if (cnt > 0) {
        const int my_pos = static_cast<int>(s_bwp[cnt][wid]) + my_rank;
        const int my_off = static_cast<int>(s_bwo[cnt][wid]) + my_rank * cnt;
        active_exps[my_pos] = tid;
        active_offsets[my_pos] = my_off;
        int c = 0;
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            uint64_t mm = m_mask[w];
            const int base = w * 64;
            while (mm) {
                const int m = base + (__ffsll(static_cast<long long>(mm)) - 1);
                mm &= (mm - 1ULL);
                int slot = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (s_tids[m * 8 + j] == tid) { slot = j; break; }
                }
                exp_toks[my_off + c]  = m;
                exp_slots[my_off + c] = slot;
                exp_wts[my_off + c]   = s_twts[m * 8 + slot];
                c++;
            }
        }
    }
    // Bindless Rendering / Mesh Merging: compact active_exps into contiguous LPT-sorted Hero & Tail lists (<0.5 us)!
    if (hero_active_exps && tail_active_exps && hero_k > 0) {
        __syncthreads();
        if (tid == 0) {
            const int n_tot = *num_active_out;
            int nh = 0, nt = 0;
            for (int p = 0; p < n_tot; ++p) {
                const int e = active_exps[p];
                const int o = active_offsets[p];
                if (s_hero_mip[e]) {
                    hero_active_exps[nh] = e;
                    hero_active_offs[nh] = o;
                    ++nh;
                } else {
                    tail_active_exps[nt] = e;
                    tail_active_offs[nt] = o;
                    ++nt;
                }
            }
            *hero_num_active = nh;
            *tail_num_active = nt;
        }
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    #endif
}

// ============================================================================
// Engine V5.4 Multi-CTA Parallel SAM Router (M >= 64, Linear ecap_coalesce <= 64):
//   Replaces 1-CTA sequential M=128..192 Top-8 + Coalesce (~4.9 ms) with M-CTA all-SM parallel (~0.9 ms)!
//   100% mathematically bit-exact to moe_router_topk_and_buckets_fused_k!
// ============================================================================
__global__ void moe_sam_route_pass1_k(
    const float* __restrict__ router_shg,     // [M, 272]
    int32_t* __restrict__ topk_ids,           // [M, 8]
    float* __restrict__ topk_wts,             // [M, 8]
    float* __restrict__ sh_gate_sig,          // [M]
    const float* __restrict__ d_tok_reach,    // [M] (nullable)
    float* __restrict__ rt_escore,            // [256] (pre-zeroed)
    int32_t* __restrict__ rt_ecnt,            // [256] (pre-zeroed)
    float* __restrict__ moe_inter_amax,       // [M * 8] (nullable)
    int M, int hero_ecap_prot
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x; // 0..31
    if (moe_inter_amax && lane < 8) moe_inter_amax[m * 8 + lane] = 0.0f;

    const float* row_p = router_shg + static_cast<int64_t>(m) * 272;
    if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row_p[256]);
    const float4 a0 = reinterpret_cast<const float4*>(row_p)[lane * 2 + 0];
    const float4 b0 = reinterpret_cast<const float4*>(row_p)[lane * 2 + 1];
    float v[8] = {a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w};

    float my_bv = -1e38f;
    int my_bi = 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }

    int best_ids[8];
    float best_logits[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_bv;
        int bi = my_bi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        best_ids[k] = bi;
        best_logits[k] = bv;
        if ((bi >> 3) == lane) {
            v[bi & 7] = -1e38f;
            my_bv = -1e38f;
            my_bi = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (v[i] > my_bv) { my_bv = v[i]; my_bi = lane * 8 + i; }
        }
    }
    if (lane == 0) {
        const float m0 = best_logits[0];
        float bw[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bw[k] = expf(best_logits[k] - m0);
            wsum += bw[k];
        }
        const float inv_w = 1.0f / (wsum + 1e-12f);
        const float p_reach = d_tok_reach ? d_tok_reach[m] : powf(0.985f, static_cast<float>(m));
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = best_ids[k];
            const float w = bw[k] * inv_w;
            topk_ids[m * 8 + k] = e;
            topk_wts[m * 8 + k] = w;
            atomicAdd(&rt_ecnt[e], 1);
            float sc;
            if (m == 0) sc = 1e8f + w;
            else if (hero_ecap_prot > 0 && k < hero_ecap_prot) sc = 1e6f * (1.0f + 0.05f * p_reach) + w;
            else sc = p_reach * (w + (k == 0 ? 0.25f : 0.0f));
            atomicAdd(&rt_escore[e], sc);
        }
    }
}

__global__ void moe_sam_route_select_k(
    float* __restrict__ rt_escore,       // [256] read & zeroed for next layer!
    int32_t* __restrict__ rt_ecnt,       // [256] read & zeroed for next layer!
    uint8_t* __restrict__ rt_keep,       // [256]
    int32_t* __restrict__ rt_kept_list,  // [64]
    int32_t* __restrict__ rt_nkept,      // [1] (0 => no experts dropped!)
    int moe_ecap
) {
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int raw_cnt = rt_ecnt[tid];
    const float my_sc = (raw_cnt > 0) ? rt_escore[tid] : 0.0f;
    // Immediately clear for next layer (ZERO extra memset kernel!)
    rt_ecnt[tid] = 0;
    rt_escore[tid] = 0.0f;

    __shared__ int s_nraw;
    __shared__ uint64_t s_btop[8][32];
    if (tid == 0) s_nraw = 0;
    __syncthreads();
    if (raw_cnt > 0) atomicAdd(&s_nraw, 1);
    __syncthreads();

    const int n_raw = s_nraw;
    if (n_raw <= moe_ecap) {
        rt_keep[tid] = (raw_cnt > 0) ? 1 : 0;
        if (tid == 0) rt_nkept[0] = 0;
        return;
    }

    rt_keep[tid] = 0;
    const uint64_t pkt = (raw_cnt > 0) ? pack_max_val_id(my_sc, static_cast<uint32_t>(255 - tid)) : 0ULL;
    uint64_t ws = eng_warp_bitonic_desc32(pkt, lane);
    s_btop[wid][lane] = ws;
    __syncthreads();

    if (moe_ecap <= 32) {
        if (wid < 4) s_btop[wid][lane] = eng_warp_merge_top32_desc(ws, s_btop[wid + 4][lane], lane);
        __syncthreads();
        if (wid < 2) s_btop[wid][lane] = eng_warp_merge_top32_desc(s_btop[wid][lane], s_btop[wid + 2][lane], lane);
        __syncthreads();
        if (wid == 0) {
            uint64_t top = eng_warp_merge_top32_desc(s_btop[0][lane], s_btop[1][lane], lane);
            const bool valid_k = (lane < moe_ecap && top > 0ULL);
            if (valid_k) {
                const int keep_e = 255 - static_cast<int>(top & 0xFFFFFFFFull);
                rt_keep[keep_e] = 1;
                rt_kept_list[lane] = keep_e;
            }
            const int nk_w = __popc(__ballot_sync(0xffffffffu, valid_k));
            if (lane == 0) rt_nkept[0] = nk_w;
        }
    } else {
        if (wid < 4) {
            uint64_t hi = ws, lo = 0ULL;
            eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 4][lane], lane);
            s_btop[wid][lane] = hi;
            s_btop[wid + 4][lane] = lo;
        }
        __syncthreads();
        if (wid < 2) {
            uint64_t hi = s_btop[wid][lane], lo = s_btop[wid + 4][lane];
            eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 2][lane], lane);
            eng_warp_merge_top64_desc(hi, lo, s_btop[wid + 6][lane], lane);
            s_btop[wid][lane] = hi;
            s_btop[wid + 4][lane] = lo;
        }
        __syncthreads();
        if (wid == 0) {
            uint64_t hi = s_btop[0][lane], lo = s_btop[4][lane];
            eng_warp_merge_top64_desc(hi, lo, s_btop[1][lane], lane);
            eng_warp_merge_top64_desc(hi, lo, s_btop[5][lane], lane);
            const bool valid_hi = (hi > 0ULL);
            const bool valid_lo = (32 + lane < moe_ecap && lo > 0ULL);
            if (valid_hi) {
                const int keep_e = 255 - static_cast<int>(hi & 0xFFFFFFFFull);
                rt_keep[keep_e] = 1;
                rt_kept_list[lane] = keep_e;
            }
            if (valid_lo) {
                const int keep_e = 255 - static_cast<int>(lo & 0xFFFFFFFFull);
                rt_keep[keep_e] = 1;
                rt_kept_list[32 + lane] = keep_e;
            }
            const int nk_w = __popc(__ballot_sync(0xffffffffu, valid_hi)) + __popc(__ballot_sync(0xffffffffu, valid_lo));
            if (lane == 0) rt_nkept[0] = nk_w;
        }
    }
}

__global__ void moe_sam_route_coalesce_k(
    const float* __restrict__ router_shg,    // [M, 272]
    const uint8_t* __restrict__ rt_keep,     // [256]
    const int32_t* __restrict__ rt_kept_list,// [64]
    const int32_t* __restrict__ rt_nkept,    // [1]
    int32_t* __restrict__ topk_ids,          // [M, 8]
    float* __restrict__ topk_wts,            // [M, 8]
    int M
) {
    const int nk_tot = rt_nkept[0];
    if (nk_tot <= 0) return;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x;

    const int orig_id = (lane < 8) ? topk_ids[m * 8 + lane] : -1;
    const bool orig_kept = (orig_id >= 0) && (rt_keep[orig_id] != 0);
    const bool orig_drop = (orig_id >= 0) && !orig_kept;
    const uint32_t drop_mask = __ballot_sync(0xffffffffu, orig_drop);
    if (drop_mask == 0u) return;

    const int kept_e = orig_kept ? orig_id : -1;
    const int k0 = __shfl_sync(0xffffffffu, kept_e, 0);
    const int k1 = __shfl_sync(0xffffffffu, kept_e, 1);
    const int k2 = __shfl_sync(0xffffffffu, kept_e, 2);
    const int k3 = __shfl_sync(0xffffffffu, kept_e, 3);
    const int k4 = __shfl_sync(0xffffffffu, kept_e, 4);
    const int k5 = __shfl_sync(0xffffffffu, kept_e, 5);
    const int k6 = __shfl_sync(0xffffffffu, kept_e, 6);
    const int k7 = __shfl_sync(0xffffffffu, kept_e, 7);

    const float* row_p = router_shg + static_cast<int64_t>(m) * 272;
    uint64_t top_rep = 0ULL;
    for (int base = 0; base < nk_tot; base += 32) {
        const int idx = base + lane;
        uint64_t pkt = 0ULL;
        if (idx < nk_tot) {
            const int cand_e = rt_kept_list[idx];
            const bool used = (cand_e == k0 || cand_e == k1 || cand_e == k2 || cand_e == k3 ||
                               cand_e == k4 || cand_e == k5 || cand_e == k6 || cand_e == k7);
            if (!used) {
                float lv = row_p[cand_e];
                if (lv == 0.0f) lv = 0.0f;
                pkt = pack_max_val_id(lv, static_cast<uint32_t>(255 - cand_e));
            }
        }
        uint64_t chunk_s = eng_warp_bitonic_desc32(pkt, lane);
        top_rep = (base == 0) ? chunk_s : eng_warp_merge_top32_desc(top_rep, chunk_s, lane);
    }

    const int drop_rank = orig_drop ? __popc(drop_mask & ((1u << lane) - 1u)) : 0;
    const uint64_t my_rep = __shfl_sync(0xffffffffu, top_rep, drop_rank);
    int final_id = orig_kept ? orig_id : -1;
    if (orig_drop && my_rep != 0ULL) {
        final_id = 255 - static_cast<int>(my_rep & 0xFFFFFFFFull);
    }
    if (lane < 8) {
        float lv = (final_id >= 0) ? row_p[final_id] : -1e38f;
        float lmax = lv;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFu, lmax, off));
        float w = (final_id >= 0) ? expf(lv - lmax) : 0.0f;
        float wsum = w;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFu, wsum, off);
        const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 0.0f;
        topk_ids[m * 8 + lane] = final_id;
        topk_wts[m * 8 + lane] = w * inv_w;
    }
}

// Phase 13D: High-Occupancy 64-CTA Shared Expert NVFP4 Stage 2 (paired uint4 W2 for even G_DOWN, M==1 or prefill M>16!)
template <int M_STATIC, int G_DOWN>
__global__ void __launch_bounds__(128, 4)
shared_nvfp4_down_combine_det_u4_t_k(
    const float* __restrict__ sh_part,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ sh_gate_sig,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ slot_out_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int I_r, float ws2
) {
    const int h_blk = blockIdx.x;
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;
    const int tid = threadIdx.x;
    const int kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;
    constexpr int G_PAIRS = G_DOWN / 2;
    constexpr int S_I_STRIDE = (G_DOWN <= 11) ? 192 : (G_DOWN * 16);
    __shared__ float s_I[M_STATIC][S_I_STRIDE];
    __shared__ float s_red[4][M_STATIC][32];

    for (int idx = tid; idx < mc * I_r; idx += 128) {
        int c = idx / I_r, i = idx - c * I_r;
        const float* base = sh_part + static_cast<int64_t>(m0 + c) * 4 * (2 * I_r);
        float g = base[0 * (2 * I_r) + i] + base[1 * (2 * I_r) + i] + base[2 * (2 * I_r) + i] + base[3 * (2 * I_r) + i];
        float u = base[0 * (2 * I_r) + I_r + i] + base[1 * (2 * I_r) + I_r + i] + base[2 * (2 * I_r) + I_r + i] + base[3 * (2 * I_r) + I_r + i];
        s_I[c][i] = eng_silu(g) * u;
    }
    __syncthreads();

    const int64_t w_base = static_cast<int64_t>(h_blk) * G_PAIRS * 32;
    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int p = kwid; p < G_PAIRS; p += 4) {
        const int64_t off = w_base + p * 32 + lane;
        const uint4 wq = eng_ld_cs_u4(W2_q4 + off);
        const float2 sc = eng_decode_fp8x2_f2(eng_ld_cs_u16(W2_s4 + off));
        float wf[16];
        eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) if (m < mc) acc[m] = fmaf(sc.x, eng_dot16_f32(wf, &s_I[m][p * 32]), acc[m]);
        eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) if (m < mc) acc[m] = fmaf(sc.y, eng_dot16_f32(wf, &s_I[m][p * 32 + 16]), acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) if (m < mc) s_red[kwid][m][lane] = acc[m];
    __syncthreads();

    for (int m = kwid; m < mc; m += 4) {
        int tok = m0 + m;
        float sh_dot = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane];
        const int32_t* tids = topk_ids + tok * 8;
        const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(tok) * 8 * 2048 + h;
        float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
        float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
        float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
        float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
        float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
        float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
        float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
        float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
        float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        out_bf16[static_cast<int64_t>(tok) * 2048 + h] = __float2bfloat16_rn(rtot + sh_dot * ws2 * sh_gate_sig[tok]);
    }
}

// High-Occupancy 64-CTA x 4-Warp Split-K Shared Expert NVFP4 Stage 2 + Deterministic BF16 Slot Combine (odd G_DOWN=11)!
template <int M_STATIC, int G_DOWN>
__global__ void __launch_bounds__(128, 4)
shared_nvfp4_down_combine_det_t_k(
    const float* __restrict__ sh_part,            // [M, 4, 2 * I_r]
    const uint2* __restrict__ W2_q,
    const uint8_t* __restrict__ W2_s,
    const float* __restrict__ sh_gate_sig,
    const int32_t* __restrict__ topk_ids,         // [M, 8]
    const __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048] BF16
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int I_r, float ws2
) {
    const int h_blk = blockIdx.x; // 0..63
    const int m0 = blockIdx.y * M_STATIC;
    const int mc = min(M_STATIC, M - m0);
    if (mc <= 0) return;
    const int tid = threadIdx.x;  // 0..127
    const int kwid = tid >> 5;    // 0..3 -> splits G_DOWN across 4 warps!
    const int lane = tid & 31;
    const int h = h_blk * 32 + lane;

    constexpr int S_I_STRIDE = (G_DOWN <= 11) ? 192 : (G_DOWN * 16);
    __shared__ float s_I[M_STATIC][S_I_STRIDE];
    __shared__ float s_red[4][M_STATIC][32];

    for (int idx = tid; idx < mc * I_r; idx += 128) {
        int c = idx / I_r, i = idx - c * I_r;
        const float* base = sh_part + static_cast<int64_t>(m0 + c) * 4 * (2 * I_r);
        float g = base[0 * (2 * I_r) + i] + base[1 * (2 * I_r) + i] + base[2 * (2 * I_r) + i] + base[3 * (2 * I_r) + i];
        float u = base[0 * (2 * I_r) + I_r + i] + base[1 * (2 * I_r) + I_r + i] + base[2 * (2 * I_r) + I_r + i] + base[3 * (2 * I_r) + I_r + i];
        s_I[c][i] = eng_silu(g) * u;
    }
    __syncthreads();

    const int64_t w_base = static_cast<int64_t>(h_blk) * G_DOWN * 32;
    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int g = kwid; g < G_DOWN; g += 4) {
        const int64_t off = w_base + g * 32 + lane;
        const uint2 w = eng_ld_cs_u2(W2_q + off);
        const float sc = eng_decode_fp8_e4m3(W2_s[off]);
        float wf[16];
        eng_unpack16_fp4_hw(w, wf);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) acc[m] = fmaf(sc, eng_dot16_f32(wf, &s_I[m][g * 16]), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) s_red[kwid][m][lane] = acc[m];
    }
    __syncthreads();

    for (int m = kwid; m < mc; m += 4) {
        int tok = m0 + m;
        float sh_dot = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane];
        const int32_t* tids = topk_ids + tok * 8;
        const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(tok) * 8 * 2048 + h;
        float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
        float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
        float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
        float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
        float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
        float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
        float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
        float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
        float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        float sh_v = sh_dot * ws2 * sh_gate_sig[tok];
        out_bf16[static_cast<int64_t>(tok) * 2048 + h] = __float2bfloat16_rn(rtot + sh_v);
    }
}

// Milestone 8: High-Occupancy 64-CTA x 4-Warp Split-K 3-Bit Had-16 Shared Expert Stage 2 + sLUT_f2[64] + BF16 Combine!

// Phase 13D/14A: Single-Pass 128-bit uint4 + MLP=2 + K-Tiled Shared Expert NVFP4 Stage 2 TC (even G_DOWN: 10/16/32, 2 <= M <= 24!)
template <int G_DOWN, int M_TILES = 1>
__global__ void __launch_bounds__(128, M_TILES == 1 ? 6 : 4)
shared_nvfp4_down_combine_tc_u4_k(
    const float* __restrict__ sh_inter,              // [M, I_r]
    const float* __restrict__ sh_blk_amax,           // [M, 32]
    const uint4* __restrict__ W2_q4,                 // [64, G_DOWN/2, 32]
    const uint16_t* __restrict__ W2_s4,              // [64, G_DOWN/2, 32]
    const float* __restrict__ sh_gate_sig,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ slot_out_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int I_r, float ws2,
    float* __restrict__ sh_down_only_f32 = nullptr
) {
    const int h_blk = blockIdx.x;
    const int m_off = blockIdx.y * (M_TILES * 8);
    const int M_loc = min(M_TILES * 8, M - m_off);
    if (M_loc <= 0) return;
    sh_inter += static_cast<int64_t>(m_off) * I_r;
    sh_blk_amax += static_cast<int64_t>(m_off) * 32;
    if (sh_gate_sig) sh_gate_sig += m_off;
    if (topk_ids) topk_ids += static_cast<int64_t>(m_off) * 8;
    if (slot_out_bf16) slot_out_bf16 += static_cast<int64_t>(m_off) * 8 * 2048;
    if (out_bf16) out_bf16 += static_cast<int64_t>(m_off) * 2048;
    if (sh_down_only_f32) sh_down_only_f32 += static_cast<int64_t>(m_off) * 2048;
    M = M_loc;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;
    constexpr int G_PAIRS = G_DOWN / 2;
    constexpr int K_TILE_PAIRS = (G_DOWN == 32) ? 8 : G_PAIRS;
    constexpr int N_KTILES = G_PAIRS / K_TILE_PAIRS;
    constexpr int K_TILE_E = K_TILE_PAIRS * 32;
    constexpr int K_TILE_H2 = K_TILE_E / 2;
    constexpr int S_I_H2 = K_TILE_H2 + 4;
    constexpr int V4_PER_ROW = K_TILE_E / 4;
    constexpr int SI_M = M_TILES * 8;
    const int n_blks = I_r >> 4;

    __shared__ __half2 s_I[SI_M][S_I_H2];
    __shared__ float s_Isc[SI_M];
    __shared__ __half2 s_W[4][32][8]; // reused as float s_red[4][8][32]!

    for (int m = kwid; m < M; m += 4) {
        float am = (lane < n_blks) ? sh_blk_amax[m * 32 + lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) s_Isc[m] = fmaxf(am * (1.0f / 2048.0f), 1e-6f);
    }
    if (M < SI_M) {
        for (int m = M + kwid; m < SI_M; m += 4) {
            for (int i = lane; i < K_TILE_H2; i += 32) s_I[m][i] = __floats2half2_rn(0.0f, 0.0f);
            if (lane == 0) s_Isc[m] = 1.0f;
        }
    }
    __syncthreads();

    const int64_t w_base = static_cast<int64_t>(h_blk) * G_PAIRS * 32;
    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c_off = ((lane >> 3) & 1) * 4;

    auto cvt_sc_u32 = [](uint32_t byte_val, __half2 sc) -> uint32_t {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
        __half2 h; memcpy(&h, &r, 4);
        h = __hmul2(h, sc);
        uint32_t u; memcpy(&u, &h, 4);
        return u;
    };
    auto store_16_fp4 = [&](uint32_t lo, uint32_t hi, __half2 sc) {
        reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0] = make_uint4(
            cvt_sc_u32(lo & 0xFFu, sc), cvt_sc_u32((lo >> 8) & 0xFFu, sc),
            cvt_sc_u32((lo >> 16) & 0xFFu, sc), cvt_sc_u32((lo >> 24) & 0xFFu, sc));
        reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = make_uint4(
            cvt_sc_u32(hi & 0xFFu, sc), cvt_sc_u32((hi >> 8) & 0xFFu, sc),
            cvt_sc_u32((hi >> 16) & 0xFFu, sc), cvt_sc_u32((hi >> 24) & 0xFFu, sc));
    };

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        for (int m = kwid; m < M; m += 4) {
            const float inv = 1.0f / s_Isc[m];
            const float4* pin4 = reinterpret_cast<const float4*>(sh_inter + static_cast<int64_t>(m) * I_r + kt * K_TILE_E);
            for (int j = lane; j < V4_PER_ROW; j += 32) {
                float4 v4 = pin4[j];
                s_I[m][j * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
                s_I[m][j * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
            }
        }
        __syncthreads();

        const int gp0 = kt * K_TILE_PAIRS;
        #pragma unroll 1
        for (int lp = kwid; lp < K_TILE_PAIRS; lp += 4) {
            const int64_t off = w_base + (gp0 + lp) * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W2_q4 + off);
            const __half2 sc_h2 = eng_decode_fp8x2_h2(eng_ld_cs_u16(W2_s4 + off));
            uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0;

            store_16_fp4(wq.x, wq.y, __low2half2(sc_h2));
            __syncwarp();
            eng_ldmatrix_x2(b0, b1, &s_I[xb_r][(lp * 2 + 0) * 8 + xb_c_off]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_I[8 + xb_r][(lp * 2 + 0) * 8 + xb_c_off]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][(lp * 2 + 0) * 8 + xb_c_off]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);

            store_16_fp4(wq.z, wq.w, __high2half2(sc_h2));
            __syncwarp();
            eng_ldmatrix_x2(b0, b1, &s_I[xb_r][(lp * 2 + 1) * 8 + xb_c_off]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_I[8 + xb_r][(lp * 2 + 1) * 8 + xb_c_off]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][(lp * 2 + 1) * 8 + xb_c_off]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        if (kt + 1 < N_KTILES) __syncthreads();
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_comb = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int ml = kwid; ml < m_cnt; ml += 4) {
            const int m = m_base + ml;
            float sh_dot = (s_red[0 * 256 + ml * 32 + lane] + s_red[1 * 256 + ml * 32 + lane] +
                            s_red[2 * 256 + ml * 32 + lane] + s_red[3 * 256 + ml * 32 + lane]) * s_Isc[m];
            if (sh_down_only_f32) {
                sh_down_only_f32[static_cast<int64_t>(m) * 2048 + h] = sh_dot * ws2;
            } else {
                const int32_t* tids = topk_ids + m * 8;
                const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(m) * 8 * 2048 + h;
                float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
                float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
                float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
                float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
                float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
                float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
                float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
                float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
                float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                out_bf16[static_cast<int64_t>(m) * 2048 + h] = __float2bfloat16_rn(rtot + sh_dot * ws2 * sh_gate_sig[m]);
            }
        }
    };
    flush_comb(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_comb(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_comb(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

// Milestone 9 / Phase 14A: Single-Pass 4-Warp Split-K TC NVFP4 Shared Expert Stage 2 (odd G_DOWN=11 on TP=3 R0/R1, 2 <= M <= 24!)
template <int G_DOWN, int M_TILES = 1>
__global__ void __launch_bounds__(128, M_TILES == 1 ? 6 : 4)
shared_nvfp4_down_combine_tc_k(
    const float* __restrict__ sh_inter,
    const float* __restrict__ sh_blk_amax,
    const uint2* __restrict__ W2_q,
    const uint8_t* __restrict__ W2_s,
    const float* __restrict__ sh_gate_sig,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ slot_out_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int I_r, float ws2
) {
    const int h_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;
    const int half_ir = I_r >> 1;
    const int n_blks = I_r >> 4;
    constexpr int SI_M = M_TILES * 8;
    constexpr int S_I_H2 = (G_DOWN <= 11) ? 100 : (G_DOWN * 8 + 4);
    __shared__ __half2 s_I[SI_M][S_I_H2];
    __shared__ float s_Isc[SI_M];
    __shared__ __half2 s_W[4][32][8];

    for (int m = kwid; m < M; m += 4) {
        float am = (lane < n_blks) ? sh_blk_amax[m * 32 + lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        float sc = fmaxf(am * (1.0f / 2048.0f), 1e-6f);
        if (lane == 0) s_Isc[m] = sc;
        const float inv = 1.0f / sc;
        const float4* pin4 = reinterpret_cast<const float4*>(sh_inter + static_cast<int64_t>(m) * I_r);
        for (int j = lane; j < (I_r >> 2); j += 32) {
            float4 v4 = pin4[j];
            s_I[m][j * 2 + 0] = __floats2half2_rn(v4.x * inv, v4.y * inv);
            s_I[m][j * 2 + 1] = __floats2half2_rn(v4.z * inv, v4.w * inv);
        }
    }
    if (M < SI_M) {
        for (int m = M + kwid; m < SI_M; m += 4) {
            for (int i = lane; i < half_ir; i += 32) s_I[m][i] = __floats2half2_rn(0.0f, 0.0f);
            if (lane == 0) s_Isc[m] = 1.0f;
        }
    }
    __syncthreads();

    const int64_t w_base = static_cast<int64_t>(h_blk) * G_DOWN * 32;
    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c_off = ((lane >> 3) & 1) * 4;

    #pragma unroll 1
    for (int g = kwid; g < G_DOWN; g += 4) {
        const int64_t off = w_base + g * 32 + lane;
        const uint2 w = eng_ld_cs_u2(W2_q + off);
        __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(W2_s[off]));
        __half2 wh[8];
        eng_unpack16_fp4_h2_hw(w, wh);
        #pragma unroll
        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
        reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
        reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
        __syncwarp();
        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0;
        eng_ldmatrix_x2(b0, b1, &s_I[xb_r][g * 8 + xb_c_off]);
        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_I[8 + xb_r][g * 8 + xb_c_off]);
        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][g * 8 + xb_c_off]);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
    }
    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_comb = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int ml = kwid; ml < m_cnt; ml += 4) {
            const int m = m_base + ml;
            float sh_dot = (s_red[0 * 256 + ml * 32 + lane] + s_red[1 * 256 + ml * 32 + lane] +
                            s_red[2 * 256 + ml * 32 + lane] + s_red[3 * 256 + ml * 32 + lane]) * s_Isc[m];
            const int32_t* tids = topk_ids + m * 8;
            const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(m) * 8 * 2048 + h;
            float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
            float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
            float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
            float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
            float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
            float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
            float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
            float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
            float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            out_bf16[static_cast<int64_t>(m) * 2048 + h] = __float2bfloat16_rn(rtot + sh_dot * ws2 * sh_gate_sig[m]);
        }
    };
    flush_comb(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_comb(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_comb(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

// Milestone 9 / Phase 14A: Single-Pass 4-Warp Split-K TC 3-Bit Had-16 Shared Expert Stage 2 (2 <= M <= 24!)

static inline void launch_shared_stage1_nvfp4(
    const __nv_bfloat16* X, const uint4* W13_q, const uint16_t* W13_s,
    float ws2_g, float ws2_u, float* sh_part, int M, int I_r, cudaStream_t stream,
    const __half2* X_h2 = nullptr, const float* X_sc = nullptr,
    float* sh_inter = nullptr, float* sh_blk_amax = nullptr
) {
    const int n_blks = I_r / 16;
    if (M >= 1 && X_h2 != nullptr && sh_inter != nullptr && sh_blk_amax != nullptr) {
        if (M <= 8)       shared_nvfp4_stage1_tc_k<1><<<n_blks, 256, 0, stream>>>(X_h2, X_sc, W13_q, W13_s, ws2_g, ws2_u, sh_inter, sh_blk_amax, M, I_r);
        else if (M <= 16) shared_nvfp4_stage1_tc_k<2><<<n_blks, 256, 0, stream>>>(X_h2, X_sc, W13_q, W13_s, ws2_g, ws2_u, sh_inter, sh_blk_amax, M, I_r);
        else if (M <= 24) shared_nvfp4_stage1_tc_k<3><<<n_blks, 256, 0, stream>>>(X_h2, X_sc, W13_q, W13_s, ws2_g, ws2_u, sh_inter, sh_blk_amax, M, I_r);
        else              shared_nvfp4_stage1_tc_k<3><<<dim3(n_blks, (M + 23) / 24), 256, 0, stream>>>(X_h2, X_sc, W13_q, W13_s, ws2_g, ws2_u, sh_inter, sh_blk_amax, M, I_r);
        return;
    }
    if (M <= 1)       shared_nvfp4_stage1_splitk_t_k<1> <<<dim3(n_blks, 4, 1), 128, 0, stream>>>(X, W13_q, W13_s, ws2_g, ws2_u, sh_part, M, I_r, X_h2, X_sc);
    else if (M <= 4)  shared_nvfp4_stage1_splitk_t_k<4> <<<dim3(n_blks, 4, 1), 128, 0, stream>>>(X, W13_q, W13_s, ws2_g, ws2_u, sh_part, M, I_r, X_h2, X_sc);
    else if (M <= 8)  shared_nvfp4_stage1_splitk_t_k<8> <<<dim3(n_blks, 4, 1), 128, 0, stream>>>(X, W13_q, W13_s, ws2_g, ws2_u, sh_part, M, I_r, X_h2, X_sc);
    else if (M <= 12) shared_nvfp4_stage1_splitk_t_k<12><<<dim3(n_blks, 4, 1), 128, 0, stream>>>(X, W13_q, W13_s, ws2_g, ws2_u, sh_part, M, I_r, X_h2, X_sc);
    else {
        int gy = (M + 15) / 16;
        shared_nvfp4_stage1_splitk_t_k<16><<<dim3(n_blks, 4, gy), 128, 0, stream>>>(X, W13_q, W13_s, ws2_g, ws2_u, sh_part, M, I_r, X_h2, X_sc);
    }
}


template <int G_DOWN>
static inline void launch_shared_stage2_combine_nvfp4(
    const float* sh_part, const float* sh_inter, const float* sh_blk_amax,
    const uint2* W2_q, const uint8_t* W2_s, const uint4* W2_q4, const uint16_t* W2_s4, float ws2_down,
    const float* sh_gate_sig, const int32_t* topk_ids, const __nv_bfloat16* slot_out_bf16,
    __nv_bfloat16* out_bf16, int M, int I_r, cudaStream_t stream,
    float* sh_down_only_f32 = nullptr
) {
    if constexpr ((G_DOWN & 1) == 0) {
        if (M >= 1 && sh_inter != nullptr && sh_blk_amax != nullptr) {
            if (M <= 8)       shared_nvfp4_down_combine_tc_u4_k<G_DOWN, 1><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down, sh_down_only_f32);
            else if (M <= 16) shared_nvfp4_down_combine_tc_u4_k<G_DOWN, 2><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down, sh_down_only_f32);
            else if (M <= 24) shared_nvfp4_down_combine_tc_u4_k<G_DOWN, 3><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down, sh_down_only_f32);
            else              shared_nvfp4_down_combine_tc_u4_k<G_DOWN, 3><<<dim3(64, (M + 23) / 24), 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down, sh_down_only_f32);
            return;
        }
        if (M <= 1) {
            shared_nvfp4_down_combine_det_u4_t_k<1, G_DOWN><<<dim3(64, 1), 128, 0, stream>>>(sh_part, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        } else if constexpr (G_DOWN >= 32) {
            int gy = (M + 7) / 8;
            shared_nvfp4_down_combine_det_u4_t_k<8, G_DOWN><<<dim3(64, gy), 128, 0, stream>>>(sh_part, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        } else if (M <= 12) {
            shared_nvfp4_down_combine_det_u4_t_k<12, G_DOWN><<<dim3(64, 1), 128, 0, stream>>>(sh_part, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        } else {
            int gy = (M + 15) / 16;
            shared_nvfp4_down_combine_det_u4_t_k<16, G_DOWN><<<dim3(64, gy), 128, 0, stream>>>(sh_part, W2_q4, W2_s4, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        }
    } else {
        if (M >= 1 && M <= ENG_MAX_SPEC_M && sh_inter != nullptr && sh_blk_amax != nullptr) {
            if (M <= 8)       shared_nvfp4_down_combine_tc_k<G_DOWN, 1><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
            else if (M <= 16) shared_nvfp4_down_combine_tc_k<G_DOWN, 2><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
            else              shared_nvfp4_down_combine_tc_k<G_DOWN, 3><<<64, 128, 0, stream>>>(sh_inter, sh_blk_amax, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
            return;
        }
        if (M <= 1) {
            shared_nvfp4_down_combine_det_t_k<1, G_DOWN><<<dim3(64, 1), 128, 0, stream>>>(sh_part, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        } else if (M <= 12) {
            shared_nvfp4_down_combine_det_t_k<12, G_DOWN><<<dim3(64, 1), 128, 0, stream>>>(sh_part, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        } else {
            int gy = (M + 15) / 16;
            shared_nvfp4_down_combine_det_t_k<16, G_DOWN><<<dim3(64, gy), 128, 0, stream>>>(sh_part, W2_q, W2_s, sh_gate_sig, topk_ids, slot_out_bf16, out_bf16, M, I_r, ws2_down);
        }
    }
}


//   2. 1-CTA Exact Histogram Top-128 Candidate Extractor
//   3. Exact FP32-accum BF16 Top-128 Refinement (+0.02 ms -> 0.000 lm_head error!)
//   4. Full-Vocab BF16 lm_head + Distributed FP64 LogSumExp + Philox Gumbel-Max!
// ============================================================================

__host__ __device__ __forceinline__ float unpack_packed_val(uint64_t p) {
    uint32_t ord = static_cast<uint32_t>(p >> 32);
    uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

__global__ void reset_top1_k(unsigned long long* top1_packed, int M) {
    int m = threadIdx.x + blockIdx.x * blockDim.x;
    if (m < M) top1_packed[m] = 0ULL;
}

template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
lm_head_nvfp4_top1_t_k(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W_q,      // [V_r/32, 64, 32] uint4
    const uint16_t* __restrict__ W_s,   // [V_r/32, 64, 32] packed 2-FP8 scales
    float* __restrict__ logits_out,
    unsigned long long* __restrict__ top1_packed,
    int M, int V_r, int vocab_off, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int v_blk = blockIdx.x * 4 + wid;
    const int row = v_blk * 32 + lane;
    if (row >= V_r) return;

    __shared__ float s_X[M_STATIC][64];
    const int64_t w_base = static_cast<int64_t>(v_blk) * 64 * 32;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int kt = 0; kt < 32; ++kt) {
        const int k_base = kt * 64;
        for (int idx = tid; idx < M * 64; idx += 128) {
            int m = idx >> 6, k = idx & 63;
            s_X[m][k] = __bfloat162float(X[m * 2048 + k_base + k]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int64_t off = w_base + (kt * 2 + p) * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W_q + off);
            const uint16_t sp = W_s[off];
            const float sc0 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp & 0xFFu));
            const float sc1 = eng_decode_fp8_e4m3(static_cast<uint8_t>(sp >> 8));
            float wf[16];
            eng_unpack16_fp4_hw(make_uint2(wq.x, wq.y), wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc0, eng_dot16_f32(wf, &s_X[m][p * 32]), acc[m]);
            }
            eng_unpack16_fp4_hw(make_uint2(wq.z, wq.w), wf);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc1, eng_dot16_f32(wf, &s_X[m][p * 32 + 16]), acc[m]);
            }
        }
        __syncthreads();
    }

    const uint32_t gid = static_cast<uint32_t>(vocab_off + row);
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
            float val = acc[m] * ws2;
            if (logits_out) logits_out[static_cast<int64_t>(m) * V_r + row] = val;
            uint64_t best = pack_max_val_id(val, gid);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t other = __shfl_xor_sync(0xffffffffu, best, off);
                if (other > best) best = other;
            }
            if (lane == 0) atomicMax(&top1_packed[m], static_cast<unsigned long long>(best));
        }
    }
}

static inline void launch_lm_head_nvfp4_top1(
    const __nv_bfloat16* X, const uint4* W_q, const uint16_t* W_s,
    float* logits_out, unsigned long long* top1_packed,
    int M, int V_r, int vocab_off, float ws2, cudaStream_t stream
) {
    int grid = (V_r / 32) / 4;
    for (int off = 0; off < M; off += 16) {
        const int mc = std::min(16, M - off);
        const __nv_bfloat16* Xc = X + static_cast<int64_t>(off) * 2048;
        float* Lc = logits_out ? (logits_out + static_cast<int64_t>(off) * V_r) : nullptr;
        unsigned long long* Tc = top1_packed + off;
        if (mc <= 1)       lm_head_nvfp4_top1_t_k<1> <<<grid, 128, 0, stream>>>(Xc, W_q, W_s, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 4)  lm_head_nvfp4_top1_t_k<4> <<<grid, 128, 0, stream>>>(Xc, W_q, W_s, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 8)  lm_head_nvfp4_top1_t_k<8> <<<grid, 128, 0, stream>>>(Xc, W_q, W_s, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 12) lm_head_nvfp4_top1_t_k<12><<<grid, 128, 0, stream>>>(Xc, W_q, W_s, Lc, Tc, mc, V_r, vocab_off, ws2);
        else               lm_head_nvfp4_top1_t_k<16><<<grid, 128, 0, stream>>>(Xc, W_q, W_s, Lc, Tc, mc, V_r, vocab_off, ws2);
    }
}

// Milestone 8: Zero-Spill 4-Warp-Across-N 3-Bit Lloyd-Max Had-32 Pass-1 lm_head (~0.31 ms @ 209+ GB/s -> Exact BF16 R=32!)
template <int M_STATIC>
__global__ void __launch_bounds__(128, 6)
lm_head_3bit_had32_top1_t_k(
    const __half2* __restrict__ X_had_h2, // [M, 1024] pre-rotated Had-32 FP16x2
    const uint4* __restrict__ W_q3,       // [V_r/32, 16, 3, 32] uint4
    const uint32_t* __restrict__ W_s3,    // [V_r/32, 16, 32] packed 4-FP8 scales
    float* __restrict__ logits_out,
    unsigned long long* __restrict__ top1_packed,
    int M, int V_r, int vocab_off, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int v_blk = blockIdx.x * 4 + wid;
    const int row = v_blk * 32 + lane;
    if (row >= V_r) return;

    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_X[M_STATIC][64];
    eng_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();

    const int64_t q_blk_base = static_cast<int64_t>(v_blk) * 16 * 3 * 32;
    const int64_t s_blk_base = static_cast<int64_t>(v_blk) * 16 * 32;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sg = 0; sg < 16; ++sg) {
        const int64_t qoff = q_blk_base + static_cast<int64_t>(sg) * 3 * 32 + lane;
        const uint4 q0 = eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = W_s3[s_blk_base + static_cast<int64_t>(sg) * 32 + lane];
        for (int idx = tid; idx < M * 32; idx += 128) {
            int m = idx >> 5, k2 = idx & 31;
            reinterpret_cast<uint2*>(s_X[m])[k2] = reinterpret_cast<const uint2*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64)[k2];
        }
        __syncthreads();
        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
            const float sc = eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu));
            __half2 wh[8];
            eng_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[m][g4 * 16]), acc[m]);
            }
            eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[m][g4 * 16 + 8]), acc[m]);
            }
        }
        __syncthreads();
    }

    const uint32_t gid = static_cast<uint32_t>(vocab_off + row);
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
            float val = acc[m] * ws2;
            if (logits_out) logits_out[static_cast<int64_t>(m) * V_r + row] = val;
            uint64_t best = pack_max_val_id(val, gid);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t other = __shfl_xor_sync(0xffffffffu, best, off);
                if (other > best) best = other;
            }
            if (lane == 0) atomicMax(&top1_packed[m], static_cast<unsigned long long>(best));
        }
    }
}

static inline void launch_lm_head_3bit_top1(
    const __half2* X_had_h2, const uint4* W_q3, const uint32_t* W_s3,
    float* logits_out, unsigned long long* top1_packed,
    int M, int V_r, int vocab_off, float ws2, cudaStream_t stream
) {
    int grid = (V_r / 32) / 4;
    for (int off = 0; off < M; off += 16) {
        const int mc = std::min(16, M - off);
        const __half2* Xc = X_had_h2 + static_cast<int64_t>(off) * 1024;
        float* Lc = logits_out ? (logits_out + static_cast<int64_t>(off) * V_r) : nullptr;
        unsigned long long* Tc = top1_packed + off;
        if (mc <= 1)       lm_head_3bit_had32_top1_t_k<1> <<<grid, 128, 0, stream>>>(Xc, W_q3, W_s3, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 4)  lm_head_3bit_had32_top1_t_k<4> <<<grid, 128, 0, stream>>>(Xc, W_q3, W_s3, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 8)  lm_head_3bit_had32_top1_t_k<8> <<<grid, 128, 0, stream>>>(Xc, W_q3, W_s3, Lc, Tc, mc, V_r, vocab_off, ws2);
        else if (mc <= 12) lm_head_3bit_had32_top1_t_k<12><<<grid, 128, 0, stream>>>(Xc, W_q3, W_s3, Lc, Tc, mc, V_r, vocab_off, ws2);
        else               lm_head_3bit_had32_top1_t_k<16><<<grid, 128, 0, stream>>>(Xc, W_q3, W_s3, Lc, Tc, mc, V_r, vocab_off, ws2);
    }
}

// Phase 13D/14A: Persistent 240-CTA Blackwell TC 4-Across-N 3-Bit Had-32 lm_head with On-the-Fly Top-32 (2 <= M <= 24, 0 spills!)
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1 ? 6 : (M_TILES == 2 ? 5 : 4)))
lm_head_3bit_had32_tc_top32_k(
    const __half2* __restrict__ X_had_h2, // [M, 1024] pre-scaled Had-32 FP16x2
    const float* __restrict__ X_sc,       // [M] per-token scale (nullable -> 1.0f)
    const uint4* __restrict__ W_q3,       // [V_r/32, 16, 3, 32] uint4
    const uint32_t* __restrict__ W_s3,    // [V_r/32, 16, 32] packed 4-FP8 scales
    uint64_t* __restrict__ cta_top32,     // [M, ENG_LM_CTA_GRID, 32] per-CTA descending Top-32
    int M, int V_r, int vocab_off, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_vblk = V_r >> 5;
    const int n_tiles = (n_vblk + 3) >> 2;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT[64];             // 256 B
    __shared__ __half2 s_W[4][32][8];        // 4096 B XOR-swizzled, reused as float s_out[4][8][32]!
    __shared__ __half2 s_X[SX_M][64];        // 2/4/6 KB (all 4 g4 groups per sg -> 1 sync/sg!)
    __shared__ uint64_t s_cta_top[SX_M][32]; // 2/4/6 KB
    __shared__ uint64_t s_inc[4][32];        // 1024 B
    __shared__ uint64_t s_min_top[SX_M];     // 64/128/192 B

    eng_init_lm3_lut_h2(sLUT, tid);
    for (int m = wid; m < SX_M; m += 4) s_cta_top[m][lane] = 0ULL;
    if (tid < SX_M) s_min_top[tid] = 0ULL;
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    #pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < n_tiles; t_idx += ENG_LM_CTA_GRID) {
        const int v_blk = t_idx * 4 + wid;
        const bool valid_w = (v_blk < n_vblk);
        const int64_t qb = static_cast<int64_t>(v_blk) * 16 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(v_blk) * 16 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
            uint32_t sp = 0u;
            if (valid_w) {
                const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
                q0 = eng_ld_cs_u4(W_q3 + qoff + 0 * 32);
                q1 = eng_ld_cs_u4(W_q3 + qoff + 1 * 32);
                q2 = eng_ld_cs_u4(W_q3 + qoff + 2 * 32);
                sp = eng_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m = idx >> 4;
                int g4 = (idx >> 2) & 3;
                int c4 = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
                #pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                    else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                    else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                    else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                    const __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        eng_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    {
                        __half2 wh[8];
                        eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                }
            }
            __syncthreads();
        }

        const int row = v_blk * 32 + lane;
        auto flush_top32 = [&](int m_base, int m_cnt,
                               float r0_0, float r0_1, float r0_2, float r0_3,
                               float r1_0, float r1_1, float r1_2, float r1_3) {
            my_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            #pragma unroll 1
            for (int ml = 0; ml < m_cnt; ++ml) {
                const int m = m_base + ml;
                const float xsc = X_sc ? X_sc[m] : 1.0f;
                const uint64_t pkt = (valid_w && row < V_r)
                    ? pack_max_val_id(my_out[ml * 32 + lane] * ws2 * xsc, static_cast<uint32_t>(vocab_off + row))
                    : 0ULL;
                if (!__syncthreads_or(pkt > s_min_top[m])) continue;
                s_inc[wid][lane] = eng_warp_bitonic_desc32(pkt, lane);
                __syncthreads();
                if (wid == 0) {
                    uint64_t top = s_cta_top[m][lane];
                    top = eng_warp_merge_top32_desc(top, s_inc[0][lane], lane);
                    top = eng_warp_merge_top32_desc(top, s_inc[1][lane], lane);
                    top = eng_warp_merge_top32_desc(top, s_inc[2][lane], lane);
                    top = eng_warp_merge_top32_desc(top, s_inc[3][lane], lane);
                    s_cta_top[m][lane] = top;
                    if (lane == 31) s_min_top[m] = top;
                }
                __syncthreads();
            }
        };
        flush_top32(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) {
                __syncthreads();
                flush_top32(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            }
        }
        if constexpr (M_TILES >= 3) {
            if (M > 16) {
                __syncthreads();
                flush_top32(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
            }
        }
        __syncthreads();
    }

    for (int m = wid; m < M; m += 4) {
        cta_top32[(static_cast<int64_t>(m) * ENG_LM_CTA_GRID + blockIdx.x) * 32 + lane] = s_cta_top[m][lane];
    }
}

// Phase 13D P3: Merge ENG_LM_CTA_GRID x 32 per-CTA Top-32 -> exact Top-32 cand_vals/cand_ids + top1_packed + d_local_top32!
// Grid: (M), Block: 256 (8 warps)
__global__ void lm_head_merge_cta_top32_k(
    const uint64_t* __restrict__ cta_top32,      // [M, ENG_LM_CTA_GRID, 32]
    float* __restrict__ cand_vals,               // [M, 32] (nullable)
    int32_t* __restrict__ cand_ids,              // [M, 32] (nullable)
    unsigned long long* __restrict__ top1_packed,// [M] (nullable)
    uint64_t* __restrict__ d_local_top32         // [M, 32] (nullable)
) {
    static_assert(ENG_LM_CTA_GRID % 8 == 0, "ENG_LM_CTA_GRID must be divisible by 8 warps");
    constexpr int B_PER_W = ENG_LM_CTA_GRID / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * ENG_LM_CTA_GRID * 32;

    __shared__ uint64_t s_wtop[8][32];
    uint64_t cur = cta_top32[base + (wid * B_PER_W + 0) * 32 + lane];
    #pragma unroll 1
    for (int blk = 1; blk < B_PER_W; ++blk) {
        cur = eng_warp_merge_top32_desc(cur, cta_top32[base + (wid * B_PER_W + blk) * 32 + lane], lane);
    }
    s_wtop[wid][lane] = cur;
    __syncthreads();
    if (wid < 4) s_wtop[wid][lane] = eng_warp_merge_top32_desc(s_wtop[wid][lane], s_wtop[wid + 4][lane], lane);
    __syncthreads();
    if (wid < 2) s_wtop[wid][lane] = eng_warp_merge_top32_desc(s_wtop[wid][lane], s_wtop[wid + 2][lane], lane);
    __syncthreads();
    if (wid == 0) {
        uint64_t top = eng_warp_merge_top32_desc(s_wtop[0][lane], s_wtop[1][lane], lane);
        if (cand_vals)     cand_vals[m * 32 + lane]     = unpack_packed_val(top);
        if (cand_ids)      cand_ids[m * 32 + lane]      = static_cast<int32_t>(top & 0xFFFFFFFFull);
        if (d_local_top32) d_local_top32[m * 32 + lane] = top;
        if (lane == 0 && top1_packed) top1_packed[m]    = static_cast<unsigned long long>(top);
    }
}

// ============================================================================
// Phase 14A P2: 2-Bit Lloyd-Max Had-32 Pass-1 lm_head (2.25 bpw, 143 MB @ TP=1)
// Paired with On-the-Fly Top-64 Persistent 240-CTA Blackwell TC + Exact BF16 R=64 Refinement!
// ============================================================================


__device__ __forceinline__ uint32_t eng_u1_pair_h2_u32(uint32_t w16, int shift) {
    const uint32_t b2 = (w16 >> shift);
    return 0x3C003C00u | ((b2 & 1u) << 15) | ((b2 & 2u) << 30);
}

__device__ __forceinline__ void eng_unpack16_u1_h2(uint32_t w16, __half2 out[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t u = eng_u1_pair_h2_u32(w16, 2 * i);
        memcpy(&out[i], &u, 4);
    }
}

__device__ __forceinline__ void eng_store16_u1_sW(uint32_t w16, __half2* sW_row, int sw_lane) {
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = make_uint4(
        eng_u1_pair_h2_u32(w16, 0), eng_u1_pair_h2_u32(w16, 2),
        eng_u1_pair_h2_u32(w16, 4), eng_u1_pair_h2_u32(w16, 6));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        eng_u1_pair_h2_u32(w16, 8),  eng_u1_pair_h2_u32(w16, 10),
        eng_u1_pair_h2_u32(w16, 12), eng_u1_pair_h2_u32(w16, 14));
}

template <int M_STATIC>
__global__ void __launch_bounds__(128, (M_STATIC >= 16 ? 5 : 6))
lm_head_1bit_had32_top1_t_k(
    const __half2* __restrict__ X_had_h2, // [M, 1024] unscaled Had-32 FP16x2
    const uint4* __restrict__ W_q3_hot,   // [hot_total/32, 16, 3, 32] uint4 (nullable)
    const uint32_t* __restrict__ W_s3_hot,// [hot_total/32, 16, 32] uint32_t (nullable)
    const int32_t* __restrict__ W_hot_ids,// [hot_total] global vocab IDs (interleaved across tiles!)
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1,       // [(V_r-hot_total)/32, 16, 32] uint4
    const __half* __restrict__ W_rs1,     // [V_r-hot_total] __half unbiased per-row scale
    const int32_t* __restrict__ W_cold_ids,// [V_r-hot_total] global vocab IDs
    float* __restrict__ logits_out,
    unsigned long long* __restrict__ top1_packed,
    int M, int V_r, int vocab_off
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int v_blk = blockIdx.x * 4 + wid;
    const int row = v_blk * 32 + lane;
    if (row >= V_r) return;

    __shared__ __half2 sLUT3[64];
    __shared__ __half2 s_X[M_STATIC][64];
    eng_init_lm3_lut_h2(sLUT3, tid);
    __syncthreads();

    const int hot_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const bool is_hot = (v_blk < hot_vblk);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    float row_sc = 0.0f;
    uint32_t gid = 0u;
    if (is_hot) {
        const int64_t q_blk_base = static_cast<int64_t>(v_blk) * 16 * 3 * 32;
        const int64_t s_blk_base = static_cast<int64_t>(v_blk) * 16 * 32;
        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            const int64_t qoff = q_blk_base + static_cast<int64_t>(sg) * 3 * 32 + lane;
            const uint4 q0 = eng_ld_cs_u4(W_q3_hot + qoff + 0 * 32);
            const uint4 q1 = eng_ld_cs_u4(W_q3_hot + qoff + 1 * 32);
            const uint4 q2 = eng_ld_cs_u4(W_q3_hot + qoff + 2 * 32);
            const uint32_t sp = eng_ld_cs_u32(W_s3_hot + s_blk_base + static_cast<int64_t>(sg) * 32 + lane);
            for (int idx = tid; idx < M * 32; idx += 128) {
                int m = idx >> 5, k2 = idx & 31;
                reinterpret_cast<uint2*>(s_X[m])[k2] = reinterpret_cast<const uint2*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64)[k2];
            }
            __syncthreads();
            #pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u0, u1, u2;
                if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                const float sc = eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu));
                __half2 wh[8];
                eng_unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[m][g4 * 16]), acc[m]);
                }
                eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) acc[m] = fmaf(sc, eng_dot16_h2_f32(wh, &s_X[m][g4 * 16 + 8]), acc[m]);
                }
            }
            __syncthreads();
        }
        row_sc = ws2_3b;
        gid = static_cast<uint32_t>(W_hot_ids[row]);
    } else {
        const int c_vblk = v_blk - hot_vblk;
        const int c_row = c_vblk * 32 + lane;
        const int64_t q_blk_base = static_cast<int64_t>(c_vblk) * 16 * 32;
        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            const uint4 q0 = eng_ld_cs_u4(W_q1 + q_blk_base + static_cast<int64_t>(sg) * 32 + lane);
            for (int idx = tid; idx < M * 32; idx += 128) {
                int m = idx >> 5, k2 = idx & 31;
                reinterpret_cast<uint2*>(s_X[m])[k2] = reinterpret_cast<const uint2*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64)[k2];
            }
            __syncthreads();
            #pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                __half2 wh[8];
                eng_unpack16_u1_h2(u & 0xFFFFu, wh);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) acc[m] += eng_dot16_h2_f32(wh, &s_X[m][g4 * 16]);
                }
                eng_unpack16_u1_h2(u >> 16, wh);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) acc[m] += eng_dot16_h2_f32(wh, &s_X[m][g4 * 16 + 8]);
                }
            }
            __syncthreads();
        }
        row_sc = __half2float(W_rs1[c_row]);
        gid = static_cast<uint32_t>(W_cold_ids[c_row]);
    }

    const int local_out_row = static_cast<int>(gid) - vocab_off;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
            float val = acc[m] * row_sc;
            if (logits_out) logits_out[static_cast<int64_t>(m) * V_r + local_out_row] = val;
            uint64_t best = pack_max_val_id(val, gid);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t other = __shfl_xor_sync(0xffffffffu, best, off);
                if (other > best) best = other;
            }
            if (lane == 0) atomicMax(&top1_packed[m], static_cast<unsigned long long>(best));
        }
    }
}

static inline void launch_lm_head_1bit_top1(
    const __half2* X_had_h2,
    const uint4* W_q3_hot, const uint32_t* W_s3_hot, const int32_t* W_hot_ids, int hot_total, float ws2_3b,
    const uint4* W_q1, const __half* W_rs1, const int32_t* W_cold_ids,
    float* logits_out, unsigned long long* top1_packed,
    int M, int V_r, int vocab_off, cudaStream_t stream
) {
    int grid = (V_r / 32) / 4;
    for (int off = 0; off < M; off += 16) {
        const int mc = std::min(16, M - off);
        const __half2* Xc = X_had_h2 + static_cast<int64_t>(off) * 1024;
        float* Lc = logits_out ? (logits_out + static_cast<int64_t>(off) * V_r) : nullptr;
        unsigned long long* Tc = top1_packed + off;
        if (mc <= 1)       lm_head_1bit_had32_top1_t_k<1> <<<grid, 128, 0, stream>>>(Xc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, Lc, Tc, mc, V_r, vocab_off);
        else if (mc <= 4)  lm_head_1bit_had32_top1_t_k<4> <<<grid, 128, 0, stream>>>(Xc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, Lc, Tc, mc, V_r, vocab_off);
        else if (mc <= 8)  lm_head_1bit_had32_top1_t_k<8> <<<grid, 128, 0, stream>>>(Xc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, Lc, Tc, mc, V_r, vocab_off);
        else if (mc <= 12) lm_head_1bit_had32_top1_t_k<12><<<grid, 128, 0, stream>>>(Xc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, Lc, Tc, mc, V_r, vocab_off);
        else               lm_head_1bit_had32_top1_t_k<16><<<grid, 128, 0, stream>>>(Xc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, Lc, Tc, mc, V_r, vocab_off);
    }
}

// Phase 14D-1: Persistent ENG_LM_CTA_GRID-CTA Blackwell TC Tiered Interleaved Freq-32K+384spec 3-Bit + Cold Unbiased 1.008-Bit Row-FP16!
// Per-CTA Top-32 (288 x 32 = 9,216 cands -> exact global Top-128 via lm_head_merge_cta_top128_k!)
// Halves per-CTA SMEM vs Top-64 -> 6/6/5 CTAs/SM occupancy across M=1..24, 0 bytes spills!
template <int M_TILES, bool WARP_TOPK = false>
__global__ void __launch_bounds__(128, (M_TILES <= 2 ? 6 : (M_TILES == 3 ? 5 : 4)))
lm_head_1bit_had32_tc_top32_k(
    const __half2* __restrict__ X_had_h2, // [M, 1024] pre-scaled Had-32 FP16x2
    const float* __restrict__ X_sc,       // [M] per-token scale (nullable -> 1.0f)
    const uint4* __restrict__ W_q3_hot,   // [hot_total/32, 16, 3, 32] uint4 (nullable)
    const uint32_t* __restrict__ W_s3_hot,// [hot_total/32, 16, 32] uint32_t (nullable)
    const int32_t* __restrict__ W_hot_ids,// [hot_total] interleaved global vocab IDs
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1,       // [cold_rows/32, 16, 32] uint4 (1.000 bpw!)
    const __half* __restrict__ W_rs1,     // [cold_rows] __half unbiased per-row scale (0.008 bpw!)
    const int32_t* __restrict__ W_cold_ids,// [cold_rows] global vocab IDs
    uint64_t* __restrict__ cta_top32,     // [M, ENG_LM_CTA_GRID, 32] per-CTA descending Top-32
    int M, int V_r
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + 3) >> 2;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + 3) >> 2;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];            // 256 B
    __shared__ __half2 s_W[4][32][8];        // 4096 B XOR-swizzled, reused as float s_out[4][8][32]!
    __shared__ __half2 s_X[SX_M][64];        // 2/4/6 KB
    __shared__ uint64_t s_cta_top[WARP_TOPK ? 4 : 1][SX_M][32]; // per-warp Top-32 (WARP_TOPK) or block Top-32
    __shared__ uint64_t s_inc[4][32];        // 1024 B
    __shared__ uint64_t s_min_top[WARP_TOPK ? 4 : 1][SX_M];     // per-warp / block Top-32 thresholds

    eng_init_lm3_lut_h2(sLUT3, tid);
    if constexpr (WARP_TOPK) {
        for (int idx = tid; idx < 4 * SX_M * 32; idx += 128) (&s_cta_top[0][0][0])[idx] = 0ULL;
        for (int idx = tid; idx < 4 * SX_M; idx += 128) (&s_min_top[0][0])[idx] = 0ULL;
    } else {
        for (int m = wid; m < SX_M; m += 4) s_cta_top[0][m][lane] = 0ULL;
        if (tid < SX_M) s_min_top[0][tid] = 0ULL;
    }
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r = lane >> 2, t4 = lane & 3;
    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto flush_top32 = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
        #pragma unroll 1
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const float xsc = X_sc ? X_sc[m] : 1.0f;
            const uint64_t pkt = valid_w
                ? pack_max_val_id(my_out[ml * 32 + lane] * row_sc * xsc, vocab_gid)
                : 0ULL;
            if (!__syncthreads_or(pkt > s_min_top[0][m])) continue;
            s_inc[wid][lane] = eng_warp_bitonic_desc32(pkt, lane);
            __syncthreads();
            if (wid == 0) {
                uint64_t top = s_cta_top[0][m][lane];
                top = eng_warp_merge_top32_desc(top, s_inc[0][lane], lane);
                top = eng_warp_merge_top32_desc(top, s_inc[1][lane], lane);
                top = eng_warp_merge_top32_desc(top, s_inc[2][lane], lane);
                top = eng_warp_merge_top32_desc(top, s_inc[3][lane], lane);
                s_cta_top[0][m][lane] = top;
                if (lane == 31) s_min_top[0][m] = top;
            }
            __syncthreads();
        }
    };

    // Per-warp running Top-32: each warp owns its 32 candidate rows and merges into a warp-private
    // descending Top-32 entirely with shuffles (NO block-wide __syncthreads in the hot loop!).
    // The final CTA Top-32 = merge of the 4 warp Top-32 lists -> bit-identical to the block merge.
    auto flush_top32_warp = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                                float r0_0, float r0_1, float r0_2, float r0_3,
                                float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
        #pragma unroll 1
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const float xsc = X_sc ? X_sc[m] : 1.0f;
            const uint64_t pkt = valid_w
                ? pack_max_val_id(my_out[ml * 32 + lane] * row_sc * xsc, vocab_gid)
                : 0ULL;
            if (!__any_sync(0xffffffffu, pkt > s_min_top[wid][m])) { __syncwarp(); continue; }
            const uint64_t inc = eng_warp_bitonic_desc32(pkt, lane);
            uint64_t top = eng_warp_merge_top32_desc(s_cta_top[wid][m][lane], inc, lane);
            s_cta_top[wid][m][lane] = top;
            if (lane == 31) s_min_top[wid][m] = top;
            __syncwarp();
        }
    };

    auto flush_pick = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        if constexpr (WARP_TOPK) flush_top32_warp(vocab_gid, valid_w, row_sc, m_base, m_cnt, r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3);
        else flush_top32(vocab_gid, valid_w, row_sc, m_base, m_cnt, r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3);
    };

    // Tier 1: Interleaved Freq-32K + 384 tail specials in 3-bit Had-32
    #pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < hot_total_tiles; t_idx += ENG_LM_CTA_GRID) {
        const int h_vblk = t_idx * 4 + wid;
        const bool valid_w = (h_vblk < hot_total_vblk);
        const int64_t qb = static_cast<int64_t>(h_vblk) * 16 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * 16 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
            uint32_t sp = 0u;
            if (valid_w) {
                const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
                q0 = eng_ld_cs_u4(W_q3_hot + qoff + 0 * 32);
                q1 = eng_ld_cs_u4(W_q3_hot + qoff + 1 * 32);
                q2 = eng_ld_cs_u4(W_q3_hot + qoff + 2 * 32);
                sp = eng_ld_cs_u32(W_s3_hot + sb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m = idx >> 4;
                int g4 = (idx >> 2) & 3;
                int c4 = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
                #pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                    else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                    else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                    else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                    const __half2 sc = __float2half2_rn(eng_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        eng_unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        __half2 wh[8];
                        eng_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]) : 0u;
        flush_pick(vgid, valid_w, ws2_3b, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) { if (M > 8)  { __syncthreads(); flush_pick(vgid, valid_w, ws2_3b, 8,  min(8, M - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); } }
        if constexpr (M_TILES >= 3) { if (M > 16) { __syncthreads(); flush_pick(vgid, valid_w, ws2_3b, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); } }
        if constexpr (M_TILES >= 4) { if (M > 24) { __syncthreads(); flush_pick(vgid, valid_w, ws2_3b, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); } }
        __syncthreads();
    }

    // Tier 2: Cold rows in Unbiased 1.008-Bit Row-FP16 Had-32 (1 uint4 per sg, ZERO SMEM LUT, ZERO inner-loop scales!)
    const int c_start = (blockIdx.x + (hot_total_tiles % ENG_LM_CTA_GRID)) % ENG_LM_CTA_GRID;
    #pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += ENG_LM_CTA_GRID) {
        const int c_vblk = t_idx * 4 + wid;
        const bool valid_w = (c_vblk < cold_vblk);
        const int64_t qb = static_cast<int64_t>(c_vblk) * 16 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0);
            if (valid_w) {
                q0 = eng_ld_cs_u4(W_q1 + qb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m = idx >> 4;
                int g4 = (idx >> 2) & 3;
                int c4 = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
                #pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                    const int xoff = g4 * 16;
                    {
                        eng_store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        eng_store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_cold_ids[c_row]) : 0u;
        const float row_sc = valid_w ? __half2float(W_rs1[c_row]) : 0.0f;
        flush_pick(vgid, valid_w, row_sc, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) { if (M > 8)  { __syncthreads(); flush_pick(vgid, valid_w, row_sc, 8,  min(8, M - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); } }
        if constexpr (M_TILES >= 3) { if (M > 16) { __syncthreads(); flush_pick(vgid, valid_w, row_sc, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); } }
        if constexpr (M_TILES >= 4) { if (M > 24) { __syncthreads(); flush_pick(vgid, valid_w, row_sc, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); } }
        __syncthreads();
    }

    if constexpr (WARP_TOPK) {
        __syncthreads();
        for (int m = wid; m < M; m += 4) {
            const int64_t dst = (static_cast<int64_t>(m) * ENG_LM_CTA_GRID + blockIdx.x) * 32;
            uint64_t top = s_cta_top[0][m][lane];
            top = eng_warp_merge_top32_desc(top, s_cta_top[1][m][lane], lane);
            top = eng_warp_merge_top32_desc(top, s_cta_top[2][m][lane], lane);
            top = eng_warp_merge_top32_desc(top, s_cta_top[3][m][lane], lane);
            cta_top32[dst + lane] = top;
        }
    } else {
        for (int m = wid; m < M; m += 4) {
            const int64_t dst = (static_cast<int64_t>(m) * ENG_LM_CTA_GRID + blockIdx.x) * 32;
            cta_top32[dst + lane] = s_cta_top[0][m][lane];
        }
    }
}

// Phase 14D-1: Exact 1-CTA Global Top-128 Merge from 240 x 32 = 7,680 Per-CTA Top-32 Candidates!
// Grid: (M), Block: 256 (8 warps, 8 KB SMEM, 0 bytes spills!)
__global__ void lm_head_merge_cta_top128_k(
    const uint64_t* __restrict__ cta_top32,      // [M, ENG_LM_CTA_GRID, 32]
    float* __restrict__ cand_vals,               // [M, R_out] (nullable)
    int32_t* __restrict__ cand_ids,              // [M, R_out] (nullable)
    unsigned long long* __restrict__ top1_packed,// [M] (nullable)
    uint64_t* __restrict__ d_local_top32,        // [M, 32] (nullable)
    int R_out = 128,
    int zero_top1 = 0                            // 1 -> write 0 (lets the refine kernel atomicMax without a separate reset launch!)
) {
    static_assert(ENG_LM_CTA_GRID % 8 == 0, "ENG_LM_CTA_GRID must be divisible by 8 warps");
    constexpr int B_PER_W = ENG_LM_CTA_GRID / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * ENG_LM_CTA_GRID * 32;

    __shared__ uint64_t s_w[8][4][32]; // 8 KB SMEM
    uint64_t r0 = cta_top32[base + (wid * B_PER_W + 0) * 32 + lane];
    uint64_t r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
    #pragma unroll 1
    for (int blk = 1; blk < B_PER_W; ++blk) {
        eng_warp_merge_top128_desc(r0, r1, r2, r3, cta_top32[base + (wid * B_PER_W + blk) * 32 + lane], lane);
    }
    s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    __syncthreads();
    if (wid < 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) eng_warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 4][k][lane], lane);
        s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid < 2) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) eng_warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 2][k][lane], lane);
        s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) eng_warp_merge_top128_desc(r0, r1, r2, r3, s_w[1][k][lane], lane);
        if (cand_vals) {
            cand_vals[m * R_out + lane] = unpack_packed_val(r0);
            if (R_out >= 64)  cand_vals[m * R_out + 32 + lane] = unpack_packed_val(r1);
            if (R_out >= 96)  cand_vals[m * R_out + 64 + lane] = unpack_packed_val(r2);
            if (R_out >= 128) cand_vals[m * R_out + 96 + lane] = unpack_packed_val(r3);
        }
        if (cand_ids) {
            cand_ids[m * R_out + lane] = static_cast<int32_t>(r0 & 0xFFFFFFFFull);
            if (R_out >= 64)  cand_ids[m * R_out + 32 + lane] = static_cast<int32_t>(r1 & 0xFFFFFFFFull);
            if (R_out >= 96)  cand_ids[m * R_out + 64 + lane] = static_cast<int32_t>(r2 & 0xFFFFFFFFull);
            if (R_out >= 128) cand_ids[m * R_out + 96 + lane] = static_cast<int32_t>(r3 & 0xFFFFFFFFull);
        }
        if (d_local_top32) d_local_top32[m * 32 + lane] = r0;
        if (zero_top1) { if (lane == 0 && top1_packed) top1_packed[m] = 0ULL; }
        else if (lane == 0 && top1_packed) top1_packed[m] = static_cast<unsigned long long>(r0);
    }
}

// Merge ENG_LM_CTA_GRID x 64 per-CTA Top-64 -> exact Top-R_out (32 or 64) cand_vals/cand_ids + top1_packed + d_local_top32!
// Grid: (M), Block: 256 (8 warps)
__global__ void lm_head_merge_cta_top64_k(
    const uint64_t* __restrict__ cta_top64,      // [M, ENG_LM_CTA_GRID, 64]
    float* __restrict__ cand_vals,               // [M, R_out] (nullable)
    int32_t* __restrict__ cand_ids,              // [M, R_out] (nullable)
    unsigned long long* __restrict__ top1_packed,// [M] (nullable)
    uint64_t* __restrict__ d_local_top32,        // [M, 32] (nullable)
    int R_out = 64
) {
    static_assert(ENG_LM_CTA_GRID % 8 == 0, "ENG_LM_CTA_GRID must be divisible by 8 warps");
    constexpr int B_PER_W = ENG_LM_CTA_GRID / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * ENG_LM_CTA_GRID * 64;

    __shared__ uint64_t s_whi[8][32];
    __shared__ uint64_t s_wlo[8][32];
    uint64_t cur_hi = cta_top64[base + (wid * B_PER_W + 0) * 64 + lane];
    uint64_t cur_lo = cta_top64[base + (wid * B_PER_W + 0) * 64 + 32 + lane];
    #pragma unroll 1
    for (int blk = 1; blk < B_PER_W; ++blk) {
        const int64_t off = base + (wid * B_PER_W + blk) * 64;
        eng_warp_merge_top64_desc(cur_hi, cur_lo, cta_top64[off + lane], lane);
        eng_warp_merge_top64_desc(cur_hi, cur_lo, cta_top64[off + 32 + lane], lane);
    }
    s_whi[wid][lane] = cur_hi;
    s_wlo[wid][lane] = cur_lo;
    __syncthreads();
    if (wid < 4) {
        uint64_t hi = s_whi[wid][lane], lo = s_wlo[wid][lane];
        eng_warp_merge_top64_desc(hi, lo, s_whi[wid + 4][lane], lane);
        eng_warp_merge_top64_desc(hi, lo, s_wlo[wid + 4][lane], lane);
        s_whi[wid][lane] = hi; s_wlo[wid][lane] = lo;
    }
    __syncthreads();
    if (wid < 2) {
        uint64_t hi = s_whi[wid][lane], lo = s_wlo[wid][lane];
        eng_warp_merge_top64_desc(hi, lo, s_whi[wid + 2][lane], lane);
        eng_warp_merge_top64_desc(hi, lo, s_wlo[wid + 2][lane], lane);
        s_whi[wid][lane] = hi; s_wlo[wid][lane] = lo;
    }
    __syncthreads();
    if (wid == 0) {
        uint64_t hi = s_whi[0][lane], lo = s_wlo[0][lane];
        eng_warp_merge_top64_desc(hi, lo, s_whi[1][lane], lane);
        eng_warp_merge_top64_desc(hi, lo, s_wlo[1][lane], lane);
        if (cand_vals) {
            cand_vals[m * R_out + lane] = unpack_packed_val(hi);
            if (R_out >= 64) cand_vals[m * R_out + 32 + lane] = unpack_packed_val(lo);
        }
        if (cand_ids) {
            cand_ids[m * R_out + lane] = static_cast<int32_t>(hi & 0xFFFFFFFFull);
            if (R_out >= 64) cand_ids[m * R_out + 32 + lane] = static_cast<int32_t>(lo & 0xFFFFFFFFull);
        }
        if (d_local_top32) d_local_top32[m * 32 + lane] = hi;
        if (lane == 0 && top1_packed) top1_packed[m] = static_cast<unsigned long long>(hi);
    }
}

// ============================================================================
// Milestone 6A: On-GPU Distributed Top-32 RDMA AllGather + 1-CTA Exact Verifier!
// Eliminates 1.29 ms/step CPU/TCP T=0.6 overhead -> <= 0.05 ms/step (100% bit-exact!)
// ============================================================================

// Re-sort R_cand (32..128, optionally BF16-refined) local candidates and pack top-32 into uint64_t[M * 32]
// Grid: (M), Block: 128
__global__ void lm_head_pack_top32_u64_k(
    const float* __restrict__ cand_vals,    // [M, R_cand]
    const int32_t* __restrict__ cand_ids,   // [M, R_cand]
    uint64_t* __restrict__ out_packed,      // [M, 32]
    int already_sorted, int R_cand
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    if (already_sorted) {
        if (tid < ENG_RDMA_TOPK) {
            int idx = min(tid, R_cand - 1);
            out_packed[m * ENG_RDMA_TOPK + tid] = pack_max_val_id(
                cand_vals[m * R_cand + idx],
                static_cast<uint32_t>(cand_ids[m * R_cand + idx]));
        }
        return;
    }
    __shared__ float sv[ENG_LM_TOPK_CAND];
    __shared__ int32_t si[ENG_LM_TOPK_CAND];
    if (tid < R_cand) {
        sv[tid] = cand_vals[m * R_cand + tid];
        si[tid] = cand_ids[m * R_cand + tid];
    }
    __syncthreads();
    if (tid < R_cand) {
        float mv = sv[tid];
        int32_t mi = si[tid];
        int rnk = 0;
        for (int j = 0; j < R_cand; ++j) {
            float ov = sv[j];
            if (ov > mv || (ov == mv && si[j] < mi)) rnk++;
        }
        if (rnk < ENG_RDMA_TOPK) {
            out_packed[m * ENG_RDMA_TOPK + rnk] = pack_max_val_id(mv, static_cast<uint32_t>(mi));
        }
    }
}


// Merge tp_size x 32 (32/64/96) allgathered candidates per row -> exact FP64 softmax + top_k + top_p + raw logits + Shannon entropy!
// Optionally samples 1 token per row via Philox4x32-10 AND reports top-1/top-2 for TreeWY 2-branch!
// Grid: (M), Block: 128
__global__ void q4_mark_seen_tok_k(uint8_t* __restrict__ d_gen_seen, int32_t tok) {
    if (threadIdx.x == 0 && d_gen_seen != nullptr && tok >= 0 && tok < Q4Plan::VOCAB_SIZE) {
        d_gen_seen[tok] = 1u;
    }
}

__global__ void q4_mark_seen_vout_k(uint8_t* __restrict__ d_gen_seen, const int32_t* __restrict__ d_vout) {
    if (d_gen_seen == nullptr) return;
    const int tid = threadIdx.x;
    const int n_acc = d_vout[0];
    if (tid == 0) {
        const int32_t bt = d_vout[1];
        if (bt >= 0 && bt < Q4Plan::VOCAB_SIZE) d_gen_seen[bt] = 1u;
    }
    for (int i = tid; i < n_acc; i += 32) {
        const int32_t tk = d_vout[3 + i];
        if (tk >= 0 && tk < Q4Plan::VOCAB_SIZE) d_gen_seen[tk] = 1u;
    }
}

__global__ void q4_mark_seen_buf_k(uint8_t* __restrict__ d_gen_seen, const int32_t* __restrict__ toks, int n) {
    if (d_gen_seen == nullptr || toks == nullptr) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int32_t tk = toks[i];
        if (tk >= 0 && tk < Q4Plan::VOCAB_SIZE) d_gen_seen[tk] = 1u;
    }
}

__global__ void gpu_build_dist_top96_k(
    const uint64_t* __restrict__ gathered, // [tp_size, M * 32]
    int M, float temperature, int32_t top_k, float top_p,
    int32_t* __restrict__ out_ids,         // [M, 32]
    double* __restrict__ out_probs,        // [M, 32]
    int32_t* __restrict__ out_lens,        // [M]
    float* __restrict__ out_logits,        // [M, 32] (optional: raw sorted logits for soft-margin/SafeFLy guard!)
    float* __restrict__ out_ent,           // [M] (optional: exact Shannon entropy H(p_m) in nats!)
    int do_sample, uint64_t seed, uint64_t stream_base, int stream_stride,
    int32_t* __restrict__ out_sampled,     // [M] (optional)
    int32_t* __restrict__ out_b2_cand,     // [1] (optional: 2nd-best token at row 0 for TreeWY!)
    float* __restrict__ out_b1_prob,       // [1] (optional: q[0](sampled[0]) prob for TreeWY gate!)
    float* __restrict__ out_top1_probs = nullptr, // [M] (optional: top-1 prob per pos for --adaptive-k!)
    int tp_size = 3,
    float presence_penalty = 0.0f,
    const uint8_t* __restrict__ d_gen_seen = nullptr,
    const int32_t* __restrict__ d_draft_toks = nullptr,
    const int32_t* __restrict__ d_tree_parent = nullptr,
    int rank_stride_m = 0, bool certified_tp1=false,
    float repetition_penalty = 1.0f
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int n_cand = tp_size * ENG_RDMA_TOPK; // 32 (TP1), 64 (TP2), 96 (TP3), 128 (TP4)
    const int eff_M = (rank_stride_m > 0) ? rank_stride_m : M;
    const bool has_rep = (repetition_penalty != 1.0f && repetition_penalty > 0.0f);
    const bool has_pen = (presence_penalty != 0.0f || has_rep);
    __shared__ float sv[128];
    __shared__ int32_t si[128];
    __shared__ float sorted_v[32];
    __shared__ int32_t sorted_i[32];

    if (tid < n_cand) {
        int r = tid >> 5;
        int c = tid & 31;
        uint64_t p = gathered[r * (eff_M * ENG_RDMA_TOPK) + m * ENG_RDMA_TOPK + c];
        float v = unpack_packed_val(p);
        int32_t id = static_cast<int32_t>(p & 0xFFFFFFFFull);
        if (has_pen && d_gen_seen != nullptr && id >= 0 && id < Q4Plan::VOCAB_SIZE) {
            bool seen = (d_gen_seen[id] != 0u);
            if (!seen && d_draft_toks != nullptr && m > 0) {
                if (d_tree_parent != nullptr) {
                    int cur = m;
                    while (cur > 0) {
                        if (d_draft_toks[cur - 1] == id) { seen = true; break; }
                        cur = d_tree_parent[cur];
                    }
                } else {
                    for (int j = 0; j < m; ++j) {
                        if (d_draft_toks[j] == id) { seen = true; break; }
                    }
                }
            }
            if (seen) {
                if (has_rep) v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
                if (presence_penalty != 0.0f) v -= presence_penalty;
            }
        }
        sv[tid] = v;
        si[tid] = id;
    }
    __syncthreads();

    if (tp_size == 1 && !has_pen) {
        // Phase 13D: on TP=1, d_local_top32 is already sorted descending Top-32 -> skip O(32^2) rank sort!
        if (tid < 32) {
            sorted_v[tid] = sv[tid];
            sorted_i[tid] = si[tid];
        }
    } else if (tid < n_cand) {
        float mv = sv[tid];
        int32_t mi = si[tid];
        int rnk = 0;
        #pragma unroll 8
        for (int j = 0; j < n_cand; ++j) {
            float ov = sv[j];
            if (ov > mv || (ov == mv && si[j] < mi)) rnk++;
        }
        if (rnk < 32) {
            sorted_v[rnk] = mv;
            sorted_i[rnk] = mi;
        }
    }
    __syncthreads();

    // Wave 20 TP1. Use the same FP64 weights and crossing rule as the
    // Wave 29 walk. This entry only serves strict standard rejection.
    if (certified_tp1) {
        __shared__ double weights[32];
        if (tid<top_k) weights[tid]=exp((double(sorted_v[tid])-double(sorted_v[0]))/double(temperature));
        __syncthreads();
        if(!tid) {
            double z=0.;
            for(int j=0;j<top_k;++j)z+=weights[j];
            int n=top_k;
            if (top_p>0 && top_p<1) {
                n=0;
                const double threshold=double(top_p)*z;
                z=0.;
                do{z+=weights[n++];}while(n<top_k && z<threshold);
            }
            out_lens[m]=n;
            out_ent[m]=0.f;
            for(int j=0;j<n;++j) {
                out_ids[m*32+j]=sorted_i[j];
                out_probs[m*32+j]=weights[j]/z;
                out_logits[m*32+j]=sorted_v[j];
            }
        }
        return;
    }

    if (tid == 0) {
        int keep = (top_k > 0 && top_k < 32) ? top_k : 32;
        if (temperature <= 0.0f) {
            // Compute exact T=1.0 top-32 distribution for SafeFLy W=1 / Adaptive-K / TreeWY while keeping sorted_i[0] exact greedy!
            float mx = sorted_v[0];
            float ps0[32];
            float z0 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                ps0[i] = __expf(sorted_v[i] - mx);
                z0 += ps0[i];
            }
            float inv_z0 = 1.0f / z0;
            if (out_logits && out_ent) {
                float ent0 = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float pi = ps0[i] * inv_z0;
                    out_ids[m * 32 + i] = sorted_i[i];
                    out_probs[m * 32 + i] = static_cast<double>(pi);
                    out_logits[m * 32 + i] = sorted_v[i];
                    if (pi > 1e-15f) ent0 -= pi * __logf(pi);
                }
                out_lens[m] = 32;
                out_ent[m] = static_cast<float>(ent0);
            } else {
                out_ids[m * 32 + 0] = sorted_i[0];
                out_probs[m * 32 + 0] = 1.0;
                out_lens[m] = 1;
                if (out_logits) out_logits[m * 32 + 0] = sorted_v[0];
                if (out_ent) out_ent[m] = 0.0f;
            }
            if (out_top1_probs) out_top1_probs[m] = static_cast<float>(inv_z0);
            if (do_sample && out_sampled) out_sampled[m] = sorted_i[0];
            if (m == 0 && out_b2_cand) *out_b2_cand = sorted_i[1];
            if (m == 0 && out_b1_prob) *out_b1_prob = static_cast<float>(inv_z0);
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float max_v = sorted_v[0];
        float ps[32];
        float z = 0.0f;
        for (int i = 0; i < keep; ++i) {
            ps[i] = __expf((sorted_v[i] - max_v) * inv_t);
            z += ps[i];
        }
        float inv_z = 1.0f / z;
        for (int i = 0; i < keep; ++i) ps[i] *= inv_z;

        int keep_p = keep;
        if (top_p < 1.0f && top_p > 0.0f) {
            float cum = 0.0f;
            for (int i = 0; i < keep; ++i) {
                cum += ps[i];
                if (cum >= top_p) { keep_p = i + 1; break; }
            }
        }
        float z2 = 0.0f;
        for (int i = 0; i < keep_p; ++i) z2 += ps[i];
        float inv_z2 = 1.0f / z2;
        float ent = 0.0f;
        for (int i = 0; i < keep_p; ++i) {
            float pi = ps[i] * inv_z2;
            out_ids[m * 32 + i] = sorted_i[i];
            out_probs[m * 32 + i] = static_cast<double>(pi);
            if (out_logits) out_logits[m * 32 + i] = sorted_v[i];
            if (pi > 1e-15f) ent -= pi * __logf(pi);
        }
        // Car #2 v3: preserve remaining raw sorted top-32 (id, logit) beyond top_p cutoff for untruncated Judge!
        // Exact lossless loops strictly iterate i < out_lens[m] (= keep_p), so 100% bit-identical when Judge is OFF!
        if (out_logits) {
            for (int i = keep_p; i < 32; ++i) {
                out_ids[m * 32 + i] = sorted_i[i];
                out_probs[m * 32 + i] = 0.0;
                out_logits[m * 32 + i] = sorted_v[i];
            }
        }
        out_lens[m] = keep_p;
        if (out_ent) out_ent[m] = static_cast<float>(ent);
        if (out_top1_probs) out_top1_probs[m] = static_cast<float>(out_probs[m * 32 + 0]);

        if (do_sample && out_sampled) {
            double u = philox_u01_f64(seed, stream_base + static_cast<uint64_t>(m * stream_stride), 0);
            double cum = 0.0;
            int32_t chosen = out_ids[m * 32 + keep_p - 1];
            double chosen_p = out_probs[m * 32 + keep_p - 1];
            for (int i = 0; i < keep_p; ++i) {
                cum += out_probs[m * 32 + i];
                if (u <= cum) { chosen = out_ids[m * 32 + i]; chosen_p = out_probs[m * 32 + i]; break; }
            }
            out_sampled[m] = chosen;
            if (m == 0 && out_b1_prob) *out_b1_prob = static_cast<float>(chosen_p);
            if (m == 0 && out_b2_cand) {
                int32_t alt = (sorted_i[0] != chosen) ? sorted_i[0] : sorted_i[1];
                *out_b2_cand = alt;
            }
        }
    }
}

// Milestone 7: Entropy-Gated SafeFLy W=1 Guard (NEVER bridges special tokens >=248000, low-entropy syntax, or low-prob tokens!)
__device__ __forceinline__ bool dev_safefly_ok(
    int32_t tok, double pt,
    const int32_t* p_ids, const float* p_logits, int p_len, float p_ent,
    float hmin, float dz, float pmin
) {
    if (tok >= 248000) return false;
    if (p_ent < hmin) return false;
    if (pt < static_cast<double>(pmin)) return false;
    if (!p_logits || p_len <= 0) return false;
    float z_max = p_logits[0];
    float z_tok = -1e30f;
    for (int i = 0; i < p_len; ++i) {
        if (p_ids[i] == tok) { z_tok = p_logits[i]; break; }
    }
    return ((z_max - z_tok) <= dz);
}


// Car #2 v3: Compute untruncated T=1.0 raw top-32 margin dz, prob p_t1, and Shannon entropy H_raw (<20 ns!)
__device__ __forceinline__ void dev_raw_top32_stats(
    int32_t tok, const int32_t* p_ids, const float* p_logits,
    float& out_dz, float& out_pt1, float& out_ent1
) {
    const float z_max = p_logits[0];
    float z_tok = -1e30f;
    float sum_e = 0.0f;
    float es[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (p_ids[i] == tok && z_tok < -1e20f) z_tok = p_logits[i];
        float e = expf(fmaxf(-30.0f, p_logits[i] - z_max));
        es[i] = e;
        sum_e += e;
    }
    const float inv_s = (sum_e > 1e-12f) ? (1.0f / sum_e) : 1.0f;
    float ent = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float pi = es[i] * inv_s;
        if (pi > 1e-7f) ent -= pi * logf(pi);
    }
    out_dz = (z_tok > -1e20f) ? (z_max - z_tok) : 1e30f;
    out_pt1 = (out_dz < 30.0f) ? (expf(-out_dz) * inv_s) : 0.0f;
    out_ent1 = ent;
}

// Car #2 v5 Hard Anti-Repetition Invariant:
// Returns true if proposing `dt` after `prev_tok` forms an immediate 1-token stutter,
// a repeated bigram (prev_tok, dt) anywhere in the last 64 committed tokens + current draft prefix
// `block_toks[0..cur_s-1]`, or a >=3x unigram burst within the last 24 tokens.
// When true, Car #2 Direct Judge, Bridge Judge, and soft_beta MUST NOT relax verification
// (forces 100% exact lossless Sun Block Verification on that token so repetition loops cannot form!).
__device__ __forceinline__ bool dev_is_repeat_for_judge(
    int32_t dt, int32_t prev_tok,
    const int32_t* recent_hist, int recent_len,
    const int32_t* block_toks, int cur_s
) {
    if (!recent_hist || recent_len <= 0) return false;
    if (dt == prev_tok) return true;
    const int total_len = recent_len + cur_s;
    auto get_tok = [&](int idx) -> int32_t {
        return (idx < recent_len) ? recent_hist[idx] : block_toks[idx - recent_len];
    };
    for (int i = 0; i + 1 < total_len; ++i) {
        if (get_tok(i) == prev_tok && get_tok(i + 1) == dt) return true;
    }
    int cnt = 0;
    const int lo24 = (total_len > 24) ? (total_len - 24) : 0;
    for (int i = lo24; i < total_len; ++i) {
        if (get_tok(i) == dt) {
            if (++cnt >= 3) return true;
        }
    }
    return false;
}

// Car #2 v4/v5/v6: Dual-Class Token Safety Check (backward-compatible with v1/v2/v3 & Dual-Class v4/v5/v6!)
// LUT v6: 0=HARD_STRICT (+ .attr), 1=THINK_SAFE_ONLY (+ no-leading-space alnum continuations), 2=PROSE_SAFE_ALL.
//         bit 4 (0x10)=IS_RAW_CODE_START, bit 5 (0x20)=HAS_NEWLINE, bit 6 (0x40)=IS_INLINE_BACKTICK, bit 7 (0x80)=IS_CODE_FENCE.
__device__ __forceinline__ bool dev_lut_tok_safe(uint8_t entry, int ctx_mode, int lut_ver) {
    const int cls = entry & 3;
    if (lut_ver >= 4) {
        if (cls == 2) return true;
        if (cls == 1) return (ctx_mode == 2); // Only eligible inside <think>, NEVER in visible code/JSON!
        return false;
    }
    return (cls == 1);
}

// Car #2 v6: Live In-Step GPU Code-Fence, Inline-Backtick, </think>, and Raw-Code Context Tracker (0 B spills!)
// Active ONLY when judge_code_strict && tok_lut != nullptr && lut_ver >= 6 (100% bit-exact no-op for v1..v5 & T=0!).
struct DevLiveCtxV6 {
    int  base_ctx;
    bool active;
    bool locked_code;
    bool in_inline;
    bool at_line_start;

    __device__ __forceinline__ void init(
        int init_ctx, const uint8_t* tok_lut, int code_strict, int lut_ver,
        const int32_t* recent_hist = nullptr, int recent_len = 0
    ) {
        base_ctx      = init_ctx;
        active        = (code_strict != 0) && (tok_lut != nullptr) && (lut_ver >= 6);
        locked_code   = (init_ctx == 0);
        in_inline     = false;
        at_line_start = false;
        if (active && recent_hist && recent_len > 0) {
            int32_t last = recent_hist[recent_len - 1];
            if (last == 248069 || (last >= 0 && last < 248320 && (tok_lut[last] & 0x20u))) {
                at_line_start = true;
            }
        }
    }

    __device__ __forceinline__ int ctx_for_tok(int32_t tok, const uint8_t* tok_lut) const {
        if (!active) return base_ctx;
        if (locked_code || base_ctx == 0) return 0;
        if (base_ctx == 2) {
            if (tok == 248069) return 0;
            if (tok >= 0 && tok < 248320 && (tok_lut[tok] & 0x80u)) return 0;
            return 2;
        }
        if (in_inline) return 0;
        if (tok >= 0 && tok < 248320) {
            const uint8_t fl = tok_lut[tok];
            if (fl & 0x80u) return 0;
            if (fl & 0x40u) return 0;
            if (at_line_start && (fl & 0x10u)) return 0;
        }
        return 1;
    }

    __device__ __forceinline__ void advance(int32_t tok, const uint8_t* tok_lut) {
        if (!active) return;
        if (tok == 248068) {
            base_ctx = 2;
            in_inline = false;
            at_line_start = true;
            return;
        }
        if (tok == 248069) {
            base_ctx = 1;
            locked_code = false;
            in_inline = false;
            at_line_start = true;
            return;
        }
        if (tok < 0 || tok >= 248320) {
            at_line_start = false;
            return;
        }
        const uint8_t fl = tok_lut[tok];
        if (fl & 0x80u) {
            // Monotonic in-step lock: opening ``` locks rest of step to ctx=0; closing ``` stays strict until next step!
            locked_code = true;
            in_inline = false;
            at_line_start = false;
            return;
        }
        if (base_ctx == 1 && !locked_code) {
            if (at_line_start && (fl & 0x10u)) {
                locked_code = true;
                in_inline = false;
            } else if (fl & 0x40u) {
                in_inline = !in_inline;
            }
            if (fl & 0x20u) in_inline = false;
        }
        at_line_start = ((fl & 0x20u) != 0u);
    }
};

// Entropy-Gated Soft-Margin Boost Helper (+ Car #2 v4 Dual-Class Untruncated Top-32 Plausibility & <think> Judge!)
// Returns >= 1e6 when Car #2 Direct Target-Plausibility Judge approves a prose/think near-tie outright!
__device__ __forceinline__ double dev_soft_boost(
    int32_t tok, double pt,
    const int32_t* p_ids, const float* p_logits, int p_len, float p_ent,
    float soft_beta, float soft_hmin, float soft_dz, float soft_pmin,
    const uint8_t* tok_lut = nullptr, int ctx_mode = 1, int code_strict = 0, float judge_soft_beta = 0.0f,
    float emb_cos = 0.0f, float j_direct_p = 0.0f, float j_direct_dz = 0.0f, float j_cos_min = 0.25f,
    float j_think_mult = 1.0f, int lut_ver = 3
) {
    float eff_beta = soft_beta;
    bool lut_safe = false;
    if (tok_lut) {
        if (code_strict && ctx_mode == 0) return 1.0; // 100% strict inside ```code``` fences!
        if (ctx_mode == 2 && j_think_mult < 0.0f) return 1.0; // Visible-prose-only mode: 100% strict inside <think>!
        if (tok < 0 || tok >= 248000) return 1.0;
        const int32_t t1 = (p_len > 0) ? p_ids[0] : -1;
        if (t1 < 0 || t1 >= 248000) return 1.0;
        if (!dev_lut_tok_safe(tok_lut[tok], ctx_mode, lut_ver) ||
            !dev_lut_tok_safe(tok_lut[t1], ctx_mode, lut_ver)) return 1.0;
        lut_safe = true;
        if (judge_soft_beta > 1.0f) eff_beta = judge_soft_beta;
    }
    if (tok >= 248000) return 1.0;
    if (!p_logits || p_len <= 0) return 1.0;

    // Car #2 v3: Untruncated Top-32 Direct Target-Plausibility Judge (sees ALL 32 raw 35B candidates, not just top_p!)
    if (lut_safe && j_direct_dz > 0.0f) {
        float raw_dz = 1e30f, raw_pt1 = 0.0f, raw_ent = 0.0f;
        dev_raw_top32_stats(tok, p_ids, p_logits, raw_dz, raw_pt1, raw_ent);
        const bool sem = (emb_cos >= j_cos_min);
        const float tmult = (ctx_mode == 2 && j_think_mult > 1.0f) ? j_think_mult : 1.0f;
        const float eff_ddz = j_direct_dz * (sem ? 1.35f : 1.0f) * tmult;
        const float eff_dp  = j_direct_p / tmult;
        const float eff_dhmin = soft_hmin * (sem ? 0.70f : 1.0f) / tmult;
        if (raw_dz <= eff_ddz && raw_pt1 >= eff_dp && raw_ent >= eff_dhmin) return 1e6;
    }

    if (eff_beta <= 1.0f) return 1.0;
    if (p_ent < soft_hmin) return 1.0;
    if (pt < static_cast<double>(soft_pmin)) return 1.0;
    float z_max = p_logits[0];
    float z_tok = -1e30f;
    for (int i = 0; i < p_len; ++i) {
        if (p_ids[i] == tok) { z_tok = p_logits[i]; break; }
    }
    if ((z_max - z_tok) > soft_dz) return 1.0;
    return static_cast<double>(eff_beta);
}

// Car #2 v3: Untruncated Top-32 Semantic + Hidden-State Bridge Eligibility Check (ONLY safe prose words!)
__device__ __forceinline__ bool dev_judge_bridge_ok(
    int32_t tok, double /*pt*/,
    const int32_t* p_ids, const float* p_logits, int p_len, float /*p_ent*/,
    const uint8_t* tok_lut, int ctx_mode, int code_strict,
    float emb_cos, float h_cos,
    float j_hmin, float j_dz, float j_pmin, float j_cos_min,
    float j_think_mult = 1.0f, int lut_ver = 3
) {
    if (tok < 0 || tok >= 248000) return false;
    if (code_strict && ctx_mode == 0) return false;
    if (!tok_lut) return false; // Never override target rejections without a loaded safety LUT!
    if (!dev_lut_tok_safe(tok_lut[tok], ctx_mode, lut_ver)) return false;
    const int32_t t1 = (p_len > 0) ? p_ids[0] : -1;
    if (t1 < 0 || t1 >= 248000 || !dev_lut_tok_safe(tok_lut[t1], ctx_mode, lut_ver)) return false;
    if (!p_logits || p_len <= 0) return false;
    if (h_cos < -0.10f) return false;
    float raw_dz = 1e30f, raw_pt1 = 0.0f, raw_ent = 0.0f;
    dev_raw_top32_stats(tok, p_ids, p_logits, raw_dz, raw_pt1, raw_ent);
    const bool sem_match = (emb_cos >= j_cos_min);
    const float tmult = (ctx_mode == 2 && j_think_mult > 1.0f) ? j_think_mult : 1.0f;
    const float eff_dz = j_dz * (sem_match ? 1.35f : 1.0f) * tmult;
    const float eff_hmin = j_hmin * (sem_match ? 0.75f : 1.0f) / tmult;
    const float eff_pmin = j_pmin / tmult;
    if (raw_ent < eff_hmin) return false;
    if (raw_dz <= eff_dz && raw_pt1 >= eff_pmin) return true;
    // Strong embedding + hidden continuity rescue if still in top-32 within 1.4x dz
    if (emb_cos >= 0.45f && h_cos >= 0.65f && raw_dz <= eff_dz * 1.4f) return true;
    return false;
}

// Car #2 v3: Untruncated continuation plausibility check for lookahead positions s+1..s+min_cont
__device__ __forceinline__ bool dev_judge_cont_raw_ok(
    int32_t dt, const int32_t* p_ids, const float* p_logits, float max_dz = 2.4f
) {
    if (!p_logits) return false;
    if (p_ids[0] == dt) return true;
    const float z_max = p_logits[0];
    for (int i = 1; i < 32; ++i) {
        if (p_ids[i] == dt) return ((z_max - p_logits[i]) <= max_dz);
    }
    return false;
}

__device__ __forceinline__ double dev_sparse_prob(const int32_t* ids, const double* probs, int len, int32_t tok) {
    for (int i = 0; i < len; ++i) if (ids[i] == tok) return probs[i];
    return 0.0;
}

__device__ __forceinline__ int32_t dev_sample_dist(const int32_t* ids, const double* probs, int len, uint64_t seed, uint64_t stream_id) {
    if (len <= 0) return 0;
    double u = philox_u01_f64(seed, stream_id, 0);
    double cum = 0.0;
    for (int i = 0; i < len; ++i) {
        cum += probs[i];
        if (u <= cum) return ids[i];
    }
    return ids[len - 1];
}

__device__ __forceinline__ int32_t dev_sample_residual(
    const int32_t* p_ids, const double* p_probs, int p_len,
    const int32_t* q_ids, const double* q_probs, int q_len,
    double p_prev, int32_t exclude_tok, uint64_t seed, uint64_t stream_id
) {
    double w[32];
    double sum = 0.0;
    for (int i = 0; i < p_len; ++i) {
        if (p_ids[i] == exclude_tok) { w[i] = 0.0; continue; }
        double val = p_prev * p_probs[i] - dev_sparse_prob(q_ids, q_probs, q_len, p_ids[i]);
        if (val > 0.0) { w[i] = val; sum += val; } else w[i] = 0.0;
    }
    if (sum <= 1e-15) return dev_sample_dist(p_ids, p_probs, p_len, seed, stream_id);
    double u = philox_u01_f64(seed, stream_id, 0) * sum;
    double cum = 0.0;
    for (int i = 0; i < p_len; ++i) {
        cum += w[i];
        if (u <= cum && w[i] > 0.0) return p_ids[i];
    }
    for (int i = p_len - 1; i >= 0; --i) if (w[i] > 0.0) return p_ids[i];
    return p_ids[0];
}

// Car #2 v6: Embedding & Hidden-State Cosine Signals for Semantic Bridge Verification (<3 us!)
__global__ void judge_compute_signals_k(
    const __nv_bfloat16* __restrict__ embed_tokens, // [248320, 2048]
    const __nv_bfloat16* __restrict__ x_bf16,       // [M, 2048] post-norm 40L target hidden states
    const int32_t* __restrict__ draft_toks,         // [M - 1]
    const int32_t* __restrict__ d_tree_parent,      // [M] (nullable -> linear c-1)
    const int32_t* __restrict__ p_ids,              // [M, 32]
    float* __restrict__ out_emb_cos,                // [M]
    float* __restrict__ out_h_cos,                  // [M]
    int M, int is_tree
) {
    const int c = blockIdx.x;
    const int lane = threadIdx.x;
    if (c >= M) return;
    if (c == 0) {
        if (lane == 0) { out_emb_cos[0] = 1.0f; out_h_cos[0] = 1.0f; }
        return;
    }
    const int pn = (is_tree && d_tree_parent) ? d_tree_parent[c] : (c - 1);
    if (pn < 0 || pn >= M) {
        if (lane == 0) { out_emb_cos[c] = 0.0f; out_h_cos[c] = 0.0f; }
        return;
    }
    const int32_t dt = draft_toks[c - 1];
    const int32_t t1 = p_ids[pn * 32 + 0];
    float de = 0.0f, ae = 0.0f, be = 0.0f;
    float dh = 0.0f, ah = 0.0f, bh = 0.0f;
    const bool ok_e = (embed_tokens != nullptr && dt >= 0 && dt < Q4Plan::VOCAB_SIZE && t1 >= 0 && t1 < Q4Plan::VOCAB_SIZE);
    const uint2* e_dt = ok_e ? reinterpret_cast<const uint2*>(embed_tokens + static_cast<int64_t>(dt) * 2048) : nullptr;
    const uint2* e_t1 = ok_e ? reinterpret_cast<const uint2*>(embed_tokens + static_cast<int64_t>(t1) * 2048) : nullptr;
    const uint2* h_pn = x_bf16 ? reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(pn) * 2048) : nullptr;
    const uint2* h_cn = x_bf16 ? reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(c) * 2048) : nullptr;
    #pragma unroll 4
    for (int i = lane; i < 512; i += 32) {
        if (ok_e) {
            const uint2 u0 = e_dt[i], u1 = e_t1[i];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            float2 fa0 = __bfloat1622float2(b0[0]), fa1 = __bfloat1622float2(b0[1]);
            float2 fb0 = __bfloat1622float2(b1[0]), fb1 = __bfloat1622float2(b1[1]);
            de += fa0.x * fb0.x + fa0.y * fb0.y + fa1.x * fb1.x + fa1.y * fb1.y;
            ae += fa0.x * fa0.x + fa0.y * fa0.y + fa1.x * fa1.x + fa1.y * fa1.y;
            be += fb0.x * fb0.x + fb0.y * fb0.y + fb1.x * fb1.x + fb1.y * fb1.y;
        }
        if (h_pn && h_cn) {
            const uint2 v0 = h_pn[i], v1 = h_cn[i];
            const __nv_bfloat162* c0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* c1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 ga0 = __bfloat1622float2(c0[0]), ga1 = __bfloat1622float2(c0[1]);
            float2 gb0 = __bfloat1622float2(c1[0]), gb1 = __bfloat1622float2(c1[1]);
            dh += ga0.x * gb0.x + ga0.y * gb0.y + ga1.x * gb1.x + ga1.y * gb1.y;
            ah += ga0.x * ga0.x + ga0.y * ga0.y + ga1.x * ga1.x + ga1.y * ga1.y;
            bh += gb0.x * gb0.x + gb0.y * gb0.y + gb1.x * gb1.x + gb1.y * gb1.y;
        }
    }
    de = eng_warp_sum(de); ae = eng_warp_sum(ae); be = eng_warp_sum(be);
    dh = eng_warp_sum(dh); ah = eng_warp_sum(ah); bh = eng_warp_sum(bh);
    if (lane == 0) {
        out_emb_cos[c] = (ae > 1e-9f && be > 1e-9f) ? (de * rsqrtf(ae * be)) : 0.0f;
        out_h_cos[c]   = (ah > 1e-9f && bh > 1e-9f) ? (dh * rsqrtf(ah * bh)) : 0.0f;
    }
}

// 1-CTA On-GPU Exact Sun et al. Block Verify / Leviathan Standard Verify (+ Soft-Margin + Milestone 7 SafeFLy W=1!)
// Bit-identical to host verify_sparse_block_or_standard when fly_tau == 0.0 && soft_beta <= 1.0 && !safefly_w1!
// Writes out_pkt = [n_acc, bonus_tok, branch_id(0/1/2), draft_toks[0..K-1]]
// Wave A4: 0-TV Lossless In-Graph VL1 Survival Cutoff & MoE Tail Expert-ID Dedup!
//   - Device-computed draft horizon K_eff <= K based purely on drafter confidence (0-TV exact!)
//   - Copies last surviving token's router logits onto cutoff tail rows so 0 extra MoE experts wake up!
__global__ void q4_vl1_build_mask_b1_k(
    const float* __restrict__ dr_conf,    // [K]
    int32_t* __restrict__ out_src_row,    // [M]
    int32_t* __restrict__ out_k_cap,      // [1]
    int M, float tau
) {
    if (threadIdx.x != 0) return;
    const int K = M - 1;
    int k_eff = K;
    if (tau > 0.0f && dr_conf != nullptr) {
        float surv = 1.0f;
        for (int j = 0; j < K; ++j) {
            surv *= fmaxf(0.0f, fminf(1.0f, dr_conf[j]));
            if (surv < tau) {
                k_eff = j;
                break;
            }
        }
    }
    out_k_cap[0] = k_eff;
    for (int m = 0; m < M; ++m) {
        out_src_row[m] = (m <= k_eff) ? m : k_eff;
    }
}

__global__ void q4_vl1_build_mask_batched_k(
    const double* __restrict__ b_q_probs, // [B, ENG_MAX_SPEC_M, 32]
    const int32_t* __restrict__ b_q_lens, // [B, ENG_MAX_SPEC_M]
    int32_t* __restrict__ out_src_row,    // [B * M_b]
    int32_t* __restrict__ out_k_cap,      // [B]
    int B, int M_b, float tau
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int K = M_b - 1;
    int k_eff = K;
    if (tau > 0.0f && b_q_probs != nullptr && b_q_lens != nullptr && K > 0) {
        float surv = 1.0f;
        for (int j = 0; j < K; ++j) {
            const int ql = b_q_lens[b * ENG_MAX_SPEC_M + j];
            const double* qp = b_q_probs + (b * ENG_MAX_SPEC_M + j) * 32;
            float pmax = (ql <= 1) ? 1.0f : 0.0f;
            if (ql > 1) {
                for (int i = 0; i < ql; ++i) pmax = fmaxf(pmax, static_cast<float>(qp[i]));
            }
            surv *= fmaxf(0.0f, fminf(1.0f, pmax));
            if (surv < tau) {
                k_eff = j;
                break;
            }
        }
    }
    out_k_cap[b] = k_eff;
    const int base = b * M_b;
    for (int r = 0; r < M_b; ++r) {
        out_src_row[base + r] = base + ((r <= k_eff) ? r : k_eff);
    }
}

// Grid: (M), Block: 64 (4 floats/thread = 256 expert logits; preserves row's own sh_gate at [256]!)
__global__ void q4_vl1_copy_router_rows_k(
    float* __restrict__ router_shg,       // [M, 272]
    const int32_t* __restrict__ src_rows, // [M]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int src = src_rows[m];
    if (src < 0 || src == m) return;
    const int tid = threadIdx.x; // 0..63
    reinterpret_cast<float4*>(router_shg + static_cast<int64_t>(m) * 272)[tid] =
        reinterpret_cast<const float4*>(router_shg + static_cast<int64_t>(src) * 272)[tid];
}

__global__ void gpu_verify_block_or_std_k(
    const int32_t* __restrict__ draft_toks, // [K]
    const int32_t* __restrict__ q_ids,      // [K, 32]
    const double* __restrict__ q_probs,     // [K, 32]
    const int32_t* __restrict__ q_lens,     // [K]
    const int32_t* __restrict__ p_ids,      // [K+1, 32]
    const double* __restrict__ p_probs,     // [K+1, 32]
    const int32_t* __restrict__ p_lens,     // [K+1]
    const float* __restrict__ p_logits,     // [K+1, 32]
    const float* __restrict__ p_ent,        // [K+1]
    int K, int rsm_standard, float fly_tau,
    float soft_beta, float soft_hmin, float soft_dz, float soft_pmin,
    uint64_t seed, uint64_t step_idx,
    int32_t* __restrict__ out_pkt,          // [3 + K]
    int is_greedy = 0, int safefly_w1 = 0, int safefly_max_bridges = 1,
    const uint8_t* __restrict__ d_tok_lut = nullptr,
    const float* __restrict__ d_judge_emb_cos = nullptr,
    const float* __restrict__ d_judge_h_cos = nullptr,
    int ctx_mode = 1, int judge_code_strict = 0,
    int judge_max_bridges = 0, int judge_min_cont = 1,
    float judge_hmin = 0.45f, float judge_dz = 3.0f, float judge_pmin = 0.01f,
    float judge_cos_min = 0.25f, float judge_soft_beta = 0.0f,
    float judge_direct_p = 0.0f, float judge_direct_dz = 0.0f,
    float judge_think_mult = 1.0f, int judge_lut_ver = 3,
    const int32_t* __restrict__ d_recent_hist = nullptr, int recent_hist_len = 0,
    const VerifyStepMeta* __restrict__ d_vmeta = nullptr,
    const int32_t* __restrict__ d_vl1_k_cap = nullptr
) {
    if (threadIdx.x != 0) return;
    if (d_vl1_k_cap) K = min(K, max(0, d_vl1_k_cap[0]));
    if (d_vmeta) {
        step_idx        = d_vmeta->step_idx;
        seed            = d_vmeta->seed;
        soft_beta       = d_vmeta->soft_beta;
        ctx_mode        = d_vmeta->ctx_mode;
        recent_hist_len = d_vmeta->recent_hist_len;
    }
    const double tau_tol = static_cast<double>(fly_tau);
    int n_acc = 0;
    int32_t bonus_tok = 0;

    if (is_greedy) {
        int tau = 0;
        int bridges = 0;
        for (int s = 0; s < K; ++s) {
            int32_t dt = draft_toks[s];
            if (p_ids[s * 32 + 0] == dt) {
                tau = s + 1;
            } else if (safefly_w1 && bridges < safefly_max_bridges && (s + 1) < K &&
                       p_ids[(s + 1) * 32 + 0] == draft_toks[s + 1]) {
                double pt = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt);
                if (dev_safefly_ok(dt, pt, p_ids + s * 32, p_logits ? (p_logits + s * 32) : nullptr,
                                   p_lens[s], p_ent ? p_ent[s] : 0.0f, soft_hmin, soft_dz, soft_pmin)) {
                    bridges++;
                    tau = s + 2;
                    s++; // pos s+1 already verified!
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        n_acc = tau;
        bonus_tok = p_ids[tau * 32 + 0];
        out_pkt[0] = n_acc;
        out_pkt[1] = bonus_tok;
        out_pkt[2] = 1;
        for (int i = 0; i < K; ++i) out_pkt[3 + i] = draft_toks[i];
        return;
    }

    __shared__ int8_t s_ctx_pos[ENG_MAX_SPEC_M];
    {
        DevLiveCtxV6 lctx;
        lctx.init(ctx_mode, d_tok_lut, judge_code_strict, judge_lut_ver, d_recent_hist, recent_hist_len);
        for (int s = 0; s < K && s < ENG_MAX_SPEC_M; ++s) {
            s_ctx_pos[s] = static_cast<int8_t>(lctx.ctx_for_tok(draft_toks[s], d_tok_lut));
            lctx.advance(draft_toks[s], d_tok_lut);
        }
    }

    auto is_rep_pos = [&](int s) -> bool {
        if (!d_recent_hist || recent_hist_len <= 0) return false;
        int32_t ptok = (s == 0) ? d_recent_hist[recent_hist_len - 1] : draft_toks[s - 1];
        return dev_is_repeat_for_judge(draft_toks[s], ptok, d_recent_hist, recent_hist_len, draft_toks, s);
    };

    auto std_accept_pos = [&](int s) -> bool {
        int32_t dt = draft_toks[s];
        double pt = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt);
        double qd = dev_sparse_prob(q_ids + s * 32, q_probs + s * 32, q_lens[s], dt);
        float ec = d_judge_emb_cos ? d_judge_emb_cos[s + 1] : 0.0f;
        const int eff_ctx = static_cast<int>(s_ctx_pos[s]);
        double boost = is_rep_pos(s) ? 1.0 : dev_soft_boost(
            dt, pt, p_ids + s * 32, p_logits ? (p_logits + s * 32) : nullptr,
            p_lens[s], p_ent ? p_ent[s] : 0.0f, soft_beta, soft_hmin, soft_dz, soft_pmin,
            d_tok_lut, eff_ctx, judge_code_strict, judge_soft_beta,
            ec, judge_direct_p, judge_direct_dz, judge_cos_min, judge_think_mult, judge_lut_ver);
        if (boost >= 1e5) return true;
        double u = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
        bool lenient = (tau_tol > 0.0 && dt < 248000 && pt > 0.0 && pt >= (1.0 - tau_tol) * qd);
        return lenient || ((pt > 0.0) && ((qd <= 0.0) || (u <= (pt * boost) / qd)));
    };

    int tau = 0;
    double p_prev_for_res = 1.0;
    if (rsm_standard) {
        for (int s = 0; s < K; ++s) {
            if (std_accept_pos(s)) tau = s + 1; else break;
        }
    } else {
        double log_p[ENG_MAX_SPEC_M];
        double cur_lp = 0.0;
        for (int s = 0; s < K; ++s) {
            int32_t dt = draft_toks[s];
            double pt = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt);
            double qd = dev_sparse_prob(q_ids + s * 32, q_probs + s * 32, q_lens[s], dt);
            float ec = d_judge_emb_cos ? d_judge_emb_cos[s + 1] : 0.0f;
            const int eff_ctx = static_cast<int>(s_ctx_pos[s]);
            double boost = is_rep_pos(s) ? 1.0 : dev_soft_boost(
                dt, pt, p_ids + s * 32, p_logits ? (p_logits + s * 32) : nullptr,
                p_lens[s], p_ent ? p_ent[s] : 0.0f, soft_beta, soft_hmin, soft_dz, soft_pmin,
                d_tok_lut, eff_ctx, judge_code_strict, judge_soft_beta,
                ec, judge_direct_p, judge_direct_dz, judge_cos_min, judge_think_mult, judge_lut_ver);
            if (boost >= 1e5) {
                // Car #2 v3 Direct Judge approved (0 penalty for THIS pos, ZERO retroactive forgiveness of prior STRICT!)
            } else if (pt <= 0.0) {
                cur_lp = -1e300;
            } else if (qd <= 0.0 || (tau_tol > 0.0 && dt < 248000 && pt >= (1.0 - tau_tol) * qd)) {
                if (cur_lp > -1e200) cur_lp = 0.0;
            } else if (cur_lp > -1e200) {
                double raw_lr = log(pt) - log(qd);
                double eff_lr = (boost > 1.0) ? fmax(raw_lr, fmin(0.0, log(pt * boost) - log(qd))) : raw_lr;
                cur_lp = fmin(cur_lp + eff_lr, 0.0);
            }
            log_p[s] = cur_lp;
        }
        bool decided = false;
        if (K > 0) {
            double p_last = (log_p[K - 1] > -1e200) ? exp(log_p[K - 1]) : 0.0;
            double u_last = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(K - 1));
            if (u_last <= p_last) { tau = K; decided = true; }
        }
        if (!decided) {
            for (int s = K - 2; s >= 0; --s) {
                double lp = log_p[s];
                double p_s = (lp > -1e200) ? exp(lp) : 0.0;
                double u_s = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
                if (lp >= 0.0) { tau = s + 1; break; }
                if (u_s > p_s) continue;
                double overlap = 0.0;
                int plen1 = p_lens[s + 1];
                for (int i = 0; i < plen1; ++i) {
                    double qv = dev_sparse_prob(q_ids + (s + 1) * 32, q_probs + (s + 1) * 32, q_lens[s + 1], p_ids[(s + 1) * 32 + i]);
                    if (qv > 0.0) overlap += fmin(p_s * p_probs[(s + 1) * 32 + i], qv);
                }
                double R_val = fmax(0.0, p_s - overlap);
                double denom = R_val + 1.0 - p_s;
                double h_s = (denom > 0.0) ? (R_val / denom) : 1.0;
                if (u_s <= h_s) { tau = s + 1; break; }
            }
        }
        p_prev_for_res = (tau == 0) ? 1.0 : ((tau < K) ? exp(log_p[tau - 1]) : 1.0);
    }

    // Car #2: Hidden-State + Lookahead Continuation Multi-Bridge Judge (Linear buckets!)
    if (judge_max_bridges > 0 && judge_min_cont > 0) {
        int jbr = 0;
        while (tau + judge_min_cont < K && jbr < judge_max_bridges) {
            int s = tau;
            if (is_rep_pos(s)) break;
            int32_t dt_s = draft_toks[s];
            double pt_s = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt_s);
            float ec = d_judge_emb_cos ? d_judge_emb_cos[s + 1] : 0.0f;
            float hc = d_judge_h_cos ? d_judge_h_cos[s + 1] : 1.0f;
            if (!dev_judge_bridge_ok(dt_s, pt_s, p_ids + s * 32, p_logits ? (p_logits + s * 32) : nullptr,
                                     p_lens[s], p_ent ? p_ent[s] : 0.0f,
                                     d_tok_lut, static_cast<int>(s_ctx_pos[s]), judge_code_strict, ec, hc,
                                     judge_hmin, judge_dz, judge_pmin, judge_cos_min, judge_think_mult, judge_lut_ver)) {
                break;
            }
            bool cont_ok = true;
            for (int c = 1; c <= judge_min_cont; ++c) {
                int sd = s + c;
                if (p_ent && p_ent[sd] > 4.5f) { cont_ok = false; break; }
                int32_t dtd = draft_toks[sd];
                double ptd = dev_sparse_prob(p_ids + sd * 32, p_probs + sd * 32, p_lens[sd], dtd);
                const bool rep_sd = is_rep_pos(sd);
                if (!(p_ids[sd * 32 + 0] == dtd || (!rep_sd && (ptd >= 0.20 ||
                      dev_judge_cont_raw_ok(dtd, p_ids + sd * 32, p_logits ? (p_logits + sd * 32) : nullptr, 2.4f))) ||
                      std_accept_pos(sd))) {
                    cont_ok = false;
                    break;
                }
            }
            if (!cont_ok) break;
            jbr++;
            tau = s + 1 + judge_min_cont;
            p_prev_for_res = 1.0;
            while (tau < K && std_accept_pos(tau)) tau++;
        }
    } else if (safefly_w1 && safefly_max_bridges > 0) {
        int bridges = 0;
        while (tau + 1 < K && bridges < safefly_max_bridges) {
            int s = tau;
            int32_t dt_s = draft_toks[s];
            double pt_s = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt_s);
            if (!dev_safefly_ok(dt_s, pt_s, p_ids + s * 32, p_logits ? (p_logits + s * 32) : nullptr,
                                p_lens[s], p_ent ? p_ent[s] : 0.0f, soft_hmin, soft_dz, soft_pmin)) {
                break;
            }
            if (!std_accept_pos(s + 1)) break;
            bridges++;
            tau = s + 2;
            p_prev_for_res = 1.0;
            while (tau < K && std_accept_pos(tau)) tau++;
        }
    }

    n_acc = tau;
    if (tau == K) {
        bonus_tok = dev_sample_dist(p_ids + K * 32, p_probs + K * 32, p_lens[K], seed,
                             q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(K)));
    } else {
        bonus_tok = dev_sample_residual(p_ids + tau * 32, p_probs + tau * 32, p_lens[tau],
                                        q_ids + tau * 32, q_probs + tau * 32, q_lens[tau],
                                        p_prev_for_res, -1, seed, q4_rng_stream_id(step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau)));
    }
    out_pkt[0] = n_acc;
    out_pkt[1] = bonus_tok;
    out_pkt[2] = 1; // linear/Branch 1
    for (int i = 0; i < K; ++i) out_pkt[3 + i] = draft_toks[i];
}


// All dynamically-indexed arrays live in __shared__ -> 0 B PTX spills!
__global__ void gpu_verify_ubtree_k(
    const int32_t* __restrict__ tree_drafts,   // [M-1]: node c (1..M-1) has token tree_drafts[c - 1]
    const int32_t* __restrict__ d_tree_parent, // [M]
    const int32_t* __restrict__ q_ids,         // [M-1, 32]
    const double*  __restrict__ q_probs,       // [M-1, 32]
    const int32_t* __restrict__ q_lens,        // [M-1]
    const int32_t* __restrict__ p_ids,         // [M, 32]
    const double*  __restrict__ p_probs,       // [M, 32]
    const int32_t* __restrict__ p_lens,        // [M]
    const float*   __restrict__ p_logits,      // [M, 32] (nullable)
    const float*   __restrict__ p_ent,         // [M] (nullable)
    int M, int is_stoch, float fly_tau,
    float soft_beta, float soft_hmin, float soft_dz, float soft_pmin,
    uint64_t seed, uint64_t step_idx,
    int32_t* __restrict__ out_pkt,             // [3 + ENG_MAX_SPEC_M]
    int32_t* __restrict__ d_commit_path,       // [ENG_MAX_SPEC_M]
    int safefly_w1 = 0, int safefly_max_bridges = 1,
    const uint8_t* __restrict__ d_tok_lut = nullptr,
    const float* __restrict__ d_judge_emb_cos = nullptr,
    const float* __restrict__ d_judge_h_cos = nullptr,
    int ctx_mode = 1, int judge_code_strict = 0,
    int judge_max_bridges = 0, int judge_min_cont = 1,
    float judge_hmin = 0.45f, float judge_dz = 3.0f, float judge_pmin = 0.01f,
    float judge_cos_min = 0.25f, float judge_soft_beta = 0.0f,
    float judge_direct_p = 0.0f, float judge_direct_dz = 0.0f,
    float judge_think_mult = 1.0f, int judge_lut_ver = 3,
    const int32_t* __restrict__ d_recent_hist = nullptr, int recent_hist_len = 0,
    int tree_car2_primary_only = 0,
    const int32_t* __restrict__ d_tree_is_branch = nullptr,
    const VerifyStepMeta* __restrict__ d_vmeta = nullptr,
    int rsm_block = 0
) {
    if (threadIdx.x != 0) return;
    if (d_vmeta) {
        step_idx        = d_vmeta->step_idx;
        seed            = d_vmeta->seed;
        soft_beta       = d_vmeta->soft_beta;
        ctx_mode        = d_vmeta->ctx_mode;
        recent_hist_len = d_vmeta->recent_hist_len;
    }
    __shared__ int32_t s_children[ENG_MAX_SPEC_M];
    __shared__ double  s_w_res[32];
    __shared__ double  s_log_p[ENG_MAX_SPEC_M];
    __shared__ int32_t s_acc_toks[ENG_MAX_SPEC_M];
    __shared__ int32_t s_cont_nodes[8];
    __shared__ int32_t s_best_cont[8];

    const double tau_tol = static_cast<double>(fly_tau);
    int n_acc = 0;
    int non_ident_path = 0;
    int bridges = 0;
    int32_t bonus_tok = 0;
    d_commit_path[0] = 0;

    auto is_rep_at = [&](int32_t cand_tok) -> bool {
        if (!d_recent_hist || recent_hist_len <= 0) return false;
        int32_t ptok = (n_acc == 0) ? d_recent_hist[recent_hist_len - 1] : s_acc_toks[n_acc - 1];
        return dev_is_repeat_for_judge(cand_tok, ptok, d_recent_hist, recent_hist_len, s_acc_toks, n_acc);
    };

    DevLiveCtxV6 lctx;
    lctx.init(ctx_mode, d_tok_lut, judge_code_strict, judge_lut_ver, d_recent_hist, recent_hist_len);

    int cur = 0;
    int start_step = 0;
    // Block-DTFork (0-TV Exact): Sun Joint Block Verification along Spine S_0 + Dependent Multi-Branch Residual Rescue at tau!
    if (is_stoch && rsm_block != 0 && soft_beta <= 1.0f && tau_tol <= 0.0 && judge_max_bridges == 0 && !safefly_w1) {
        int L_sp = 0;
        for (int i = 1; i < M; ++i) {
            if (d_tree_parent[i] == i - 1 && tree_drafts[i - 1] >= 0 && (!d_tree_is_branch || d_tree_is_branch[i] == 0)) L_sp = i;
            else break;
        }
        if (L_sp >= 1) {
            double cur_lp = 0.0;
            for (int s = 0; s < L_sp; ++s) {
                const int32_t dt = tree_drafts[s];
                const double pt = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt);
                const double qd = (q_ids && q_probs && q_lens)
                                ? dev_sparse_prob(q_ids + s * 32, q_probs + s * 32, q_lens[s], dt)
                                : 1.0;
                if (pt <= 0.0) {
                    cur_lp = -1e300;
                } else if (qd <= 0.0) {
                    if (cur_lp > -1e200) cur_lp = 0.0;
                } else if (cur_lp > -1e200) {
                    cur_lp = fmin(cur_lp + (log(pt) - log(qd)), 0.0);
                }
                s_log_p[s] = cur_lp;
            }
            int tau = 0;
            bool decided = false;
            {
                const double p_last = (s_log_p[L_sp - 1] > -1e200) ? exp(s_log_p[L_sp - 1]) : 0.0;
                const double u_last = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(L_sp - 1));
                if (u_last <= p_last) { tau = L_sp; decided = true; }
            }
            if (!decided) {
                for (int s = L_sp - 2; s >= 0; --s) {
                    const double lp = s_log_p[s];
                    const double p_s = (lp > -1e200) ? exp(lp) : 0.0;
                    const double u_s = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
                    if (lp >= 0.0) { tau = s + 1; break; }
                    if (u_s > p_s) continue;
                    double overlap = 0.0;
                    const int plen1 = p_lens[s + 1];
                    const int ql1 = q_lens ? q_lens[s + 1] : 1;
                    for (int i = 0; i < plen1; ++i) {
                        const double qv = (q_ids && q_probs)
                                        ? dev_sparse_prob(q_ids + (s + 1) * 32, q_probs + (s + 1) * 32, ql1, p_ids[(s + 1) * 32 + i])
                                        : ((p_ids[(s + 1) * 32 + i] == tree_drafts[s + 1]) ? 1.0 : 0.0);
                        if (qv > 0.0) overlap += fmin(p_s * p_probs[(s + 1) * 32 + i], qv);
                    }
                    const double R_val = fmax(0.0, p_s - overlap);
                    const double denom = R_val + 1.0 - p_s;
                    const double h_s = (denom > 0.0) ? (R_val / denom) : 1.0;
                    if (u_s <= h_s) { tau = s + 1; break; }
                }
            }
            for (int i = 0; i < tau; ++i) {
                const int32_t tk = tree_drafts[i];
                out_pkt[3 + i] = tk;
                s_acc_toks[i] = tk;
                d_commit_path[i + 1] = i + 1;
                lctx.advance(tk, d_tok_lut);
            }
            n_acc = tau;
            cur = tau;
            if (tau == L_sp) {
                start_step = n_acc;
            } else {
                const double p_prev = (tau == 0) ? 1.0 : ((s_log_p[tau - 1] > -1e200) ? exp(s_log_p[tau - 1]) : 0.0);
                const int32_t* pi = p_ids + tau * 32;
                const double*  pp = p_probs + tau * 32;
                const int      pl = p_lens[tau];
                const int      qlt = q_lens ? q_lens[tau] : 1;
                double z_res = 0.0;
                for (int i = 0; i < pl; ++i) {
                    const double qv = (q_ids && q_probs)
                                    ? dev_sparse_prob(q_ids + tau * 32, q_probs + tau * 32, qlt, pi[i])
                                    : ((pi[i] == tree_drafts[tau]) ? 1.0 : 0.0);
                    const double v = p_prev * pp[i] - qv;
                    if (v > 0.0) { s_w_res[i] = v; z_res += v; } else s_w_res[i] = 0.0;
                }
                int matched_br = -1;
                int br_idx = 0;
                for (int c = tau + 2; c < M && matched_br < 0; ++c) {
                    if (d_tree_parent[c] != tau || tree_drafts[c - 1] < 0) continue;
                    const int32_t tj = tree_drafts[c - 1];
                    double wj = 0.0;
                    int idx_j = -1;
                    for (int i = 0; i < pl; ++i) {
                        if (pi[i] == tj) { wj = s_w_res[i]; idx_j = i; break; }
                    }
                    if (z_res > 1e-15 && wj > 0.0) {
                        const double rj = wj / z_res;
                        const double uj = q4_rng_u01_f64(seed, step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau), static_cast<uint32_t>(br_idx + 1));
                        if (uj <= rj) { matched_br = c; break; }
                        z_res -= wj;
                        if (idx_j >= 0) s_w_res[idx_j] = 0.0;
                    }
                    br_idx++;
                }
                if (matched_br >= 0) {
                    const int32_t tk = tree_drafts[matched_br - 1];
                    out_pkt[3 + n_acc] = tk;
                    s_acc_toks[n_acc] = tk;
                    n_acc++;
                    d_commit_path[n_acc] = matched_br;
                    if (matched_br != n_acc) non_ident_path = 1;
                    cur = matched_br;
                    lctx.advance(tk, d_tok_lut);
                    start_step = n_acc;
                } else {
                    if (z_res <= 1e-15) {
                        bonus_tok = dev_sample_dist(pi, pp, pl, seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(tau)));
                    } else {
                        double ur = q4_rng_u01_f64(seed, step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau), 0u) * z_res;
                        double cum = 0.0;
                        int32_t pick = -1;
                        for (int i = 0; i < pl; ++i) {
                            cum += s_w_res[i];
                            if (ur <= cum && s_w_res[i] > 0.0) { pick = pi[i]; break; }
                        }
                        if (pick < 0) {
                            for (int i = pl - 1; i >= 0; --i) if (s_w_res[i] > 0.0) { pick = pi[i]; break; }
                            if (pick < 0) pick = pi[0];
                        }
                        bonus_tok = pick;
                    }
                    start_step = M;
                }
            }
        }
    }
    for (int step = start_step; step < M - 1; ++step) {
        int n_ch = 0;
        for (int c = cur + 1; c < M; ++c) {
            if (d_tree_parent[c] == cur && tree_drafts[c - 1] >= 0 && n_ch < ENG_MAX_SPEC_M) {
                s_children[n_ch++] = c;
            }
        }
        const int32_t* pi   = p_ids + cur * 32;
        const double*  pp   = p_probs + cur * 32;
        const int      pl   = p_lens[cur];
        const float*   plog = p_logits ? (p_logits + cur * 32) : nullptr;
        const float    pent = p_ent ? p_ent[cur] : 0.0f;

        if (n_ch == 0) {
            bonus_tok = is_stoch ? dev_sample_dist(pi, pp, pl, seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(step))) : pi[0];
            break;
        }

        if (!is_stoch) {
            const int32_t best = pi[0];
            int matched = -1;
            for (int j = 0; j < n_ch; ++j) {
                const int c = s_children[j];
                if (tree_drafts[c - 1] == best) { matched = c; break; }
            }
            if (matched >= 0) {
                out_pkt[3 + n_acc] = best;
                s_acc_toks[n_acc] = best;
                n_acc++;
                d_commit_path[n_acc] = matched;
                if (matched != n_acc) non_ident_path = 1;
                cur = matched;
                continue;
            }
            if (safefly_w1 && bridges < safefly_max_bridges) {
                int br_c = -1, br_gc = -1;
                for (int j = 0; j < n_ch && br_c < 0; ++j) {
                    const int cj = s_children[j];
                    if (tree_car2_primary_only && d_tree_is_branch && d_tree_is_branch[cj] != 0) continue;
                    const int32_t tj = tree_drafts[cj - 1];
                    const double ptj = dev_sparse_prob(pi, pp, pl, tj);
                    if (!dev_safefly_ok(tj, ptj, pi, plog, pl, pent, soft_hmin, soft_dz, soft_pmin)) continue;
                    const int32_t gc_target = p_ids[cj * 32 + 0];
                    for (int g = cj + 1; g < M; ++g) {
                        if (d_tree_parent[g] == cj && tree_drafts[g - 1] == gc_target) {
                            if (tree_car2_primary_only && d_tree_is_branch && d_tree_is_branch[g] != 0) continue;
                            br_c = cj; br_gc = g; break;
                        }
                    }
                }
                if (br_c >= 0 && br_gc >= 0) {
                    bridges++;
                    out_pkt[3 + n_acc] = tree_drafts[br_c - 1]; s_acc_toks[n_acc] = tree_drafts[br_c - 1];
                    n_acc++; d_commit_path[n_acc] = br_c; if (br_c != n_acc) non_ident_path = 1;
                    out_pkt[3 + n_acc] = tree_drafts[br_gc - 1]; s_acc_toks[n_acc] = tree_drafts[br_gc - 1];
                    n_acc++; d_commit_path[n_acc] = br_gc; if (br_gc != n_acc) non_ident_path = 1;
                    cur = br_gc;
                    step++;
                    continue;
                }
            }
            bonus_tok = best;
            break;
        }

        // Exact 0-TV Stochastic Arbitrary-Depth Tree Rejection Sampling
        double z_res = 0.0;
        for (int i = 0; i < pl; ++i) { s_w_res[i] = pp[i]; z_res += pp[i]; }

        const int c0 = s_children[0];
        const int ql0 = q_lens ? q_lens[c0 - 1] : 1;
        int start_j = 0;
        int matched_c = -1;

        if (ql0 > 1 && q_ids && q_probs) {
            // Multi-token stochastic primary proposal q_0 + exact residual w_res = max(0, p - q_0)
            const int32_t t0 = tree_drafts[c0 - 1];
            const int32_t* qi0 = q_ids + (c0 - 1) * 32;
            const double*  qp0 = q_probs + (c0 - 1) * 32;
            const double pt0 = dev_sparse_prob(pi, pp, pl, t0);
            const double qd0 = dev_sparse_prob(qi0, qp0, ql0, t0);
            const float ec0 = d_judge_emb_cos ? d_judge_emb_cos[c0] : 0.0f;
            const bool rep0 = is_rep_at(t0);
            const bool c0_lockout = (tree_car2_primary_only != 0) && (d_tree_is_branch != nullptr) && (d_tree_is_branch[c0] != 0);
            const double boost0 = (rep0 || c0_lockout) ? 1.0 : dev_soft_boost(
                t0, pt0, pi, plog, pl, pent, soft_beta, soft_hmin, soft_dz, soft_pmin,
                d_tok_lut, lctx.ctx_for_tok(t0, d_tok_lut), judge_code_strict, judge_soft_beta,
                ec0, judge_direct_p, judge_direct_dz, judge_cos_min, judge_think_mult, judge_lut_ver);
            const double u0 = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(step), 1u);
            const bool lenient0 = (!c0_lockout && tau_tol > 0.0 && t0 < 248000 && pt0 > 0.0 && pt0 >= (1.0 - tau_tol) * qd0);
            const bool acc0 = (boost0 >= 1e5) || lenient0 || ((pt0 > 0.0) && ((qd0 <= 0.0) || (u0 <= (pt0 * boost0) / qd0)));
            if (acc0) {
                matched_c = c0;
            } else {
                z_res = 0.0;
                for (int i = 0; i < pl; ++i) {
                    double v = pp[i] - dev_sparse_prob(qi0, qp0, ql0, pi[i]);
                    if (v > 0.0) { s_w_res[i] = v; z_res += v; } else s_w_res[i] = 0.0;
                }
                start_j = 1;
            }
        }

        // Test remaining distinct children sequentially without replacement against w_res / z_res (exact 0-TV!)
        for (int j = start_j; j < n_ch && matched_c < 0; ++j) {
            const int cj = s_children[j];
            const int32_t tj = tree_drafts[cj - 1];
            double wj = 0.0;
            int idx_j = -1;
            for (int i = 0; i < pl; ++i) {
                if (pi[i] == tj) { wj = s_w_res[i]; idx_j = i; break; }
            }
            const float ecj = d_judge_emb_cos ? d_judge_emb_cos[cj] : 0.0f;
            const bool repj = is_rep_at(tj);
            const double ptj = (idx_j >= 0) ? pp[idx_j] : 0.0;
            const bool cj_lockout = (tree_car2_primary_only != 0) && (d_tree_is_branch ? (d_tree_is_branch[cj] != 0) : true);
            const double boostj = (cj_lockout || repj) ? 1.0 : dev_soft_boost(
                tj, ptj, pi, plog, pl, pent, soft_beta, soft_hmin, soft_dz, soft_pmin,
                d_tok_lut, lctx.ctx_for_tok(tj, d_tok_lut), judge_code_strict, judge_soft_beta,
                ecj, judge_direct_p, judge_direct_dz, judge_cos_min, judge_think_mult, judge_lut_ver);
            if (!cj_lockout && boostj >= 1e5 && ptj > 0.0) {
                matched_c = cj;
                break;
            }
            if (z_res > 1e-15 && wj > 0.0) {
                const double rj = (wj * boostj) / z_res;
                const double uj = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(step), static_cast<uint32_t>(j + 2));
                const bool lenj = (!cj_lockout && tau_tol > 0.0 && tj < 248000 && wj >= (1.0 - tau_tol) * z_res);
                if (lenj || uj <= rj) {
                    matched_c = cj;
                    break;
                }
                z_res -= wj;
                if (idx_j >= 0) s_w_res[idx_j] = 0.0;
            }
        }

        if (matched_c >= 0) {
            const int32_t tok = tree_drafts[matched_c - 1];
            out_pkt[3 + n_acc] = tok;
            s_acc_toks[n_acc] = tok;
            n_acc++;
            d_commit_path[n_acc] = matched_c;
            if (matched_c != n_acc) non_ident_path = 1;
            cur = matched_c;
            lctx.advance(tok, d_tok_lut);
            continue;
        }

        // Optional Car #2 v5/v6 Multi-Bridge Judge (when tree_car2_primary_only: ONLY primary child s_children[0] with ql0 > 1!)
        bool bridged = false;
        if (judge_max_bridges > 0 && judge_min_cont > 0 && judge_min_cont <= 6 && bridges < judge_max_bridges) {
            int best_br_root = -1;
            double best_br_pt = -1.0;
            for (int j = 0; j < n_ch; ++j) {
                const int cj = s_children[j];
                if (tree_car2_primary_only && (d_tree_is_branch ? (d_tree_is_branch[cj] != 0) : (j > 0 || ql0 <= 1))) continue;
                const int32_t tj = tree_drafts[cj - 1];
                if (is_rep_at(tj)) continue;
                const double ptj = dev_sparse_prob(pi, pp, pl, tj);
                const float ec = d_judge_emb_cos ? d_judge_emb_cos[cj] : 0.0f;
                const float hc = d_judge_h_cos ? d_judge_h_cos[cj] : 1.0f;
                if (!dev_judge_bridge_ok(tj, ptj, pi, plog, pl, pent,
                                         d_tok_lut, lctx.ctx_for_tok(tj, d_tok_lut), judge_code_strict, ec, hc,
                                         judge_hmin, judge_dz, judge_pmin, judge_cos_min, judge_think_mult, judge_lut_ver)) {
                    continue;
                }
                // Verify a continuation chain of length judge_min_cont inside cj's subtree
                int pnd = cj;
                bool cont_ok = true;
                for (int c = 0; c < judge_min_cont; ++c) {
                    if (p_ent && p_ent[pnd] > 4.5f) { cont_ok = false; break; }
                    int best_gn = -1;
                    double best_gp = -1.0;
                    const int32_t* pgi = p_ids + pnd * 32;
                    const double*  pgp = p_probs + pnd * 32;
                    const int      pgl = p_lens[pnd];
                    const float*   pglog = p_logits ? (p_logits + pnd * 32) : nullptr;
                    for (int g = pnd + 1; g < M; ++g) {
                        if (d_tree_parent[g] != pnd) continue;
                        if (tree_car2_primary_only && (d_tree_is_branch ? (d_tree_is_branch[g] != 0) : (g != pnd + 1))) continue;
                        const int32_t dtd = tree_drafts[g - 1];
                        const double ptd = dev_sparse_prob(pgi, pgp, pgl, dtd);
                        bool ok_g = (pgi[0] == dtd) || (ptd >= 0.20) ||
                                    dev_judge_cont_raw_ok(dtd, pgi, pglog, 2.4f);
                        if (ok_g && ptd > best_gp) { best_gp = ptd; best_gn = g; }
                    }
                    if (best_gn < 0) { cont_ok = false; break; }
                    s_cont_nodes[c] = best_gn;
                    pnd = best_gn;
                }
                if (cont_ok && ptj > best_br_pt) {
                    best_br_pt = ptj;
                    best_br_root = cj;
                    for (int c = 0; c < judge_min_cont; ++c) s_best_cont[c] = s_cont_nodes[c];
                }
            }
            if (best_br_root >= 0) {
                bridges++;
                bridged = true;
                const int32_t rt = tree_drafts[best_br_root - 1];
                out_pkt[3 + n_acc] = rt; s_acc_toks[n_acc] = rt;
                n_acc++; d_commit_path[n_acc] = best_br_root; if (best_br_root != n_acc) non_ident_path = 1;
                lctx.advance(rt, d_tok_lut);
                for (int c = 0; c < judge_min_cont; ++c) {
                    const int gn = s_best_cont[c];
                    const int32_t gt = tree_drafts[gn - 1];
                    out_pkt[3 + n_acc] = gt; s_acc_toks[n_acc] = gt;
                    n_acc++; d_commit_path[n_acc] = gn; if (gn != n_acc) non_ident_path = 1;
                    lctx.advance(gt, d_tok_lut);
                }
                cur = s_best_cont[judge_min_cont - 1];
                step += judge_min_cont;
                continue;
            }
        }
        if (bridged) continue;

        // Sample exact residual bonus token from remaining w_res / z_res
        if (z_res <= 1e-15) {
            bonus_tok = dev_sample_dist(pi, pp, pl, seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(step)));
        } else {
            double ur = q4_rng_u01_f64(seed, step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(step), 0u) * z_res;
            double cum = 0.0;
            int32_t pick = -1;
            for (int i = 0; i < pl; ++i) {
                cum += s_w_res[i];
                if (ur <= cum && s_w_res[i] > 0.0) { pick = pi[i]; break; }
            }
            if (pick < 0) {
                for (int i = pl - 1; i >= 0; --i) {
                    if (s_w_res[i] > 0.0) { pick = pi[i]; break; }
                }
                if (pick < 0) pick = pi[0];
            }
            bonus_tok = pick;
        }
        break;
    }

    if (n_acc == M - 1) {
        const int32_t* pi = p_ids + cur * 32;
        const double*  pp = p_probs + cur * 32;
        const int      pl = p_lens[cur];
        bonus_tok = is_stoch ? dev_sample_dist(pi, pp, pl, seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(cur))) : pi[0];
    }

    out_pkt[0] = n_acc;
    out_pkt[1] = bonus_tok;
    out_pkt[2] = non_ident_path;
}

// Phase 14A P5: Deterministic On-GPU 1 MiB L2-Resident Token Recycling Update (<1 us, 1 CTA)!

// Assemble verify_ids = [anchor, draft[0..K-1]] directly on GPU (zero CPU sync between DFlash & Target!)
__global__ void gpu_prep_verify_ids_k(int32_t anchor, const int32_t* __restrict__ drafts, int32_t* __restrict__ verify_ids, int K) {
    for (int i = threadIdx.x; i <= K; i += blockDim.x) {
        if (i == 0) {
            verify_ids[0] = (anchor >= 0 && anchor < Q4Plan::VOCAB_SIZE) ? anchor : 0;
        } else {
            const int32_t dt = drafts[i - 1];
            verify_ids[i] = (dt >= 0 && dt < Q4Plan::VOCAB_SIZE) ? dt : 0;
        }
    }
}

// Packed TP1. Higher finite score wins, then lower token ID. ±0 tie.
// Inverting the ID makes the key unique, even for a constant logit row.
__device__ __forceinline__ uint64_t packed32_key(float value, int32_t id) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (uint64_t(ord) << 32) | ~uint32_t(id);
}

// Rank is one-based within the current prefix. Return its next radix byte
// and the residual rank within that byte for the next iteration.
__device__ __forceinline__ int packed32_byte(const int* histogram, int& rank) {
    int byte = 255;
    while (byte > 0 && rank > histogram[byte]) rank -= histogram[byte--];
    return byte;
}

// Exact 1-CTA-per-position Histogram Top-R_cand Extractor (512 threads + 2-pass single-scan -> 2x faster!)
__global__ void lm_head_extract_top_cands_k(
    const float* __restrict__ logits,              // [M, V_r]
    const unsigned long long* __restrict__ top1_p, // [M]
    float* __restrict__ out_vals,                  // [M, R_cand]
    int32_t* __restrict__ out_ids,                 // [M, R_cand]
    int V_r, int vocab_off, int R_cand, bool packed_tp1 = false
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const float* row = logits + static_cast<int64_t>(m) * V_r;
    const float max_v = unpack_packed_val(static_cast<uint64_t>(top1_p[m]));

    __shared__ int s_hist[256];
    __shared__ int s_bcut;
    __shared__ int s_cnt;
    __shared__ int s_eq_cnt;
    __shared__ float s_vals[512];
    __shared__ int32_t s_ids[512];
    __shared__ float s_eq_vals[256];
    __shared__ int32_t s_eq_ids[256];

    if (tid < 256) s_hist[tid] = 0;
    for (int r = tid; r < R_cand; r += 512) {
        out_vals[m * R_cand + r] = -1e30f;
        out_ids[m * R_cand + r]  = -1;
    }
    if (tid == 0) { s_bcut = 255; s_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    // Pass 1: 256-bin histogram (512 threads, vectorized float4 loads!)
    const int V4 = V_r >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < V4; i += 512) {
        float4 v4 = row4[i];
        float vs[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float d = max_v - vs[k];
            int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
            if (b < 255) atomicAdd(&s_hist[b], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int bc = 255;
        for (int b = 0; b < 255; ++b) {
            acc += s_hist[b];
            if (acc >= R_cand) { bc = b; break; }
        }
        // Bin 255 is implicit. With fewer than 32 scores above it the
        // entire remaining vocabulary lands in the uncounted last bin.
        s_bcut = packed_tp1 && (bc == 255 || s_hist[bc] > 256) ? -1 : bc;
    }
    __syncthreads();
    const int b_cut = s_bcut;

    if (b_cut < 0) {
        // Rare overflow. Select the exact 32nd key using the existing CTA
        // histogram. All threads follow the same branch and shared barriers.
        uint64_t prefix = 0, mask = 0;
        int remaining = 32;
        #pragma unroll 1
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) s_hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < V_r; i += 512) {
                const uint64_t key = packed32_key(row[i], i);
                if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1);
            }
            __syncthreads();
            if (tid == 0) s_bcut = packed32_byte(s_hist, remaining);
            __syncthreads();
            prefix |= uint64_t(s_bcut) << shift;
            mask |= uint64_t(255) << shift;
        }
        // Exactly 32 keys survive. Their atomic arrival order cannot affect
        // the rank comparison below. No extra global workspace or host sync.
        for (int i = tid; i < V_r; i += 512) {
            const float value = row[i];
            if (packed32_key(value, i) >= prefix) {
                const int pos = atomicAdd(&s_cnt, 1);
                s_vals[pos] = value;
                s_ids[pos] = i;
            }
        }
    } else {
        // Pass 2 (SINGLE PASS!): collect (< b_cut) into s_vals and (== b_cut) into s_eq_vals simultaneously!
        for (int i = tid; i < V4; i += 512) {
            float4 v4 = row4[i];
            float vs[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = vs[k];
                float d = max_v - v;
                int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
                if (b < b_cut) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 512) { s_vals[pos] = v; s_ids[pos] = vocab_off + i * 4 + k; }
                } else if (b == b_cut && (packed_tp1 || s_eq_cnt < 256)) {
                    int pos = atomicAdd(&s_eq_cnt, 1);
                    if (pos < 256) { s_eq_vals[pos] = v; s_eq_ids[pos] = vocab_off + i * 4 + k; }
                }
            }
        }
    }
    __syncthreads();

    const int n_lt = min(s_cnt, 512);
    const int n_eq = min(min(s_eq_cnt, 256), 512 - n_lt);
    if (tid < n_eq) {
        s_vals[n_lt + tid] = s_eq_vals[tid];
        s_ids[n_lt + tid]  = s_eq_ids[tid];
    }
    __syncthreads();

    const int n_col = n_lt + n_eq;
    if (tid < n_col) {
        float mv = s_vals[tid];
        int32_t mi = s_ids[tid];
        int rnk = 0;
        for (int j = 0; j < n_col; ++j) {
            float ov = s_vals[j];
            if (packed_tp1 ? (packed32_key(ov, s_ids[j]) > packed32_key(mv, mi))
                           : (ov > mv || (ov == mv && s_ids[j] < mi))) rnk++;
        }
        if (rnk < R_cand) {
            out_vals[m * R_cand + rnk] = mv;
            out_ids[m * R_cand + rnk] = mi;
        }
    }
}

// Pass 2 Exact FP32-accum BF16 Refinement on Top-R_cand Candidates!
// Grid: (R_cand, M), Block: 32 (1 warp/candidate -> vectorized uint4 loads -> +0.02 ms total!)
__global__ void lm_head_bf16_refine_cands_k(
    const __nv_bfloat16* __restrict__ X,           // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16,     // [V_r, 2048]
    const int32_t* __restrict__ cand_ids,          // [M, R_cand]
    float* __restrict__ cand_vals,                 // [M, R_cand] (overwritten with EXACT BF16 logit!)
    unsigned long long* __restrict__ top1_packed,  // [M] (updated with exact refined top-1!)
    int vocab_off, int R_cand, int V_r = Q4Plan::VOCAB_SIZE
) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int32_t gid = cand_ids[m * R_cand + c];
    const int local_row = gid - vocab_off;
    if (gid < 0 || local_row < 0 || local_row >= V_r) {
        if (lane == 0) cand_vals[m * R_cand + c] = -1e30f;
        return;
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<int64_t>(local_row) * 2048);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        uint4 xv = x4[idx];
        uint4 wv = w4[idx];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xb[k]);
            float2 wf = __bfloat1622float2(wb[k]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    acc = eng_warp_sum(acc);
    if (lane == 0) {
        cand_vals[m * R_cand + c] = acc;
        atomicMax(&top1_packed[m], static_cast<unsigned long long>(pack_max_val_id(acc, static_cast<uint32_t>(gid))));
    }
}

// Full-Vocab Exact BF16 lm_head -> FP32 logits + top-1 (used when T>0 && top_k==0 && exact mode!)
// Grid: (V_r / 4, 1), Block: 128 (4 warps/block -> 4 rows/block, shared X tile!)
__global__ void __launch_bounds__(128, 4)
lm_head_bf16_full_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_bf16, // [V_r, 2048]
    float* __restrict__ logits_out,           // [M, V_r]
    unsigned long long* __restrict__ top1_packed,
    int M, int V_r, int vocab_off
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= V_r) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(row) * 2048);
    float acc[ENG_MAX_SPEC_M];
    #pragma unroll
    for (int m = 0; m < ENG_MAX_SPEC_M; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        uint4 wv = w4[idx];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(wb[k]);
            wf[2*k] = f.x; wf[2*k+1] = f.y;
        }
        for (int m = 0; m < M; ++m) {
            uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * 2048)[idx];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = acc[m];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                s = fmaf(xf.x, wf[2*k], fmaf(xf.y, wf[2*k+1], s));
            }
            acc[m] = s;
        }
    }
    const uint32_t gid = static_cast<uint32_t>(vocab_off + row);
    for (int m = 0; m < M; ++m) {
        float val = eng_warp_sum(acc[m]);
        if (lane == 0) {
            logits_out[static_cast<int64_t>(m) * V_r + row] = val;
            atomicMax(&top1_packed[m], static_cast<unsigned long long>(pack_max_val_id(val, gid)));
        }
    }
}

// Distributed Full-Vocab FP64 Local Partition Sum Z_r[m] = sum_v exp((logit[m,v] - max_g[m]) * inv_temp)


struct CachedLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    // Persistent-cache metadata (only populated for disk-cacheable plans).
    uint32_t op_kind = 0;
    int key_m = 0;      // cache-key M (M_lt for FP8, raw M for BF16)
    int eff_m = 0;      // actual B/C row count used by the descriptors
    int n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
};

static constexpr uint32_t LT_OP_FP8_BF16 = 0;
static constexpr uint32_t LT_OP_FP8_F32  = 1;
static constexpr uint32_t LT_OP_BF16     = 2;
static constexpr uint32_t LT_OP_BF16_F32 = 3;
static constexpr uint32_t LT_OP_NVFP4_BF16 = 4;
static constexpr uint32_t LT_OP_NVFP4_F32  = 5;
static constexpr uint32_t LT_OP_FP8_F16    = 6;

struct LtDiskHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_entries;
};

struct LtDiskEntry {
    uint32_t op_kind;
    int32_t key_m;
    int32_t eff_m;
    int32_t n;
    int32_t k;
    int64_t lda;
    int64_t ldb;
    int64_t ldc;
    cublasLtMatmulAlgo_t algo;
};
static_assert(sizeof(cublasLtMatmulAlgo_t) == 64, "cuBLASLt algo on-disk format expects 64 bytes");

struct DynLtFp8 {
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    float* d_one = nullptr;
    std::unordered_map<uint64_t, CachedLtPlan> cache;
    std::unordered_map<uint64_t, CachedLtPlan> fp8_f32_cache;
    std::unordered_map<uint64_t, CachedLtPlan> bf16_cache;
    std::unordered_map<uint64_t, CachedLtPlan> bf16_f32_cache;
    std::unordered_map<uint64_t, CachedLtPlan> nvfp4_bf16_cache;
    std::unordered_map<uint64_t, CachedLtPlan> nvfp4_f32_cache;
    std::unordered_map<uint64_t, CachedLtPlan> fp8_f16_cache;
    std::string disk_path;

    std::unordered_map<uint64_t, CachedLtPlan>& cache_for_op(uint32_t op) {
        switch (op) {
            case LT_OP_FP8_F32:  return fp8_f32_cache;
            case LT_OP_BF16:     return bf16_cache;
            case LT_OP_BF16_F32: return bf16_f32_cache;
            case LT_OP_NVFP4_BF16: return nvfp4_bf16_cache;
            case LT_OP_NVFP4_F32:  return nvfp4_f32_cache;
            case LT_OP_FP8_F16:    return fp8_f16_cache;
            default:             return cache;
        }
    }

    void init_disk_cache(const std::string& dir, const std::string& arch) {
        std::string d = dir.empty() ? std::string("/tmp") : dir;
        mkdir(d.c_str(), 0755);
        disk_path = d + "/q4_lt_algos_" + arch + ".bin";
    }

    // Reconstruct descriptors exactly as the runtime get_*_plan helpers do.
    bool build_plan_descs(uint32_t op, int M, int N, int K, CachedLtPlan& p) {
        p = CachedLtPlan{};
        const bool fp8 = (op == LT_OP_FP8_BF16 || op == LT_OP_FP8_F32 || op == LT_OP_FP8_F16);
        const bool nvfp4 = (op == LT_OP_NVFP4_BF16 || op == LT_OP_NVFP4_F32);
        const bool out_f32 = (op == LT_OP_FP8_F32 || op == LT_OP_BF16_F32 || op == LT_OP_NVFP4_F32);
        const cudaDataType_t ab_type = nvfp4 ? CUDA_R_4F_E2M1 : (fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF);
        const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : ((op == LT_OP_FP8_F16) ? CUDA_R_16F : CUDA_R_16BF);
        if (cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            p = CachedLtPlan{};
            return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) {
            goto fail;
        }
        if (fp8) {
            if (op == LT_OP_FP8_BF16 || op == LT_OP_FP8_F16) {
                int8_t fast_acc = (N == Q4Plan::VOCAB_SIZE && K == 2048) ? 0 : 1; // W19 LM guard assumes FP32 accumulation
                if (cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)) != CUBLAS_STATUS_SUCCESS) {
                    goto fail;
                }
            }
            if (cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)) != CUBLAS_STATUS_SUCCESS) {
                goto fail;
            }
        } else if (nvfp4) {
            cublasLtMatmulMatrixScale_t vec16 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            cublasLtMatmulMatrixScale_t scalar = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
            if (cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &vec16, sizeof(vec16)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &vec16, sizeof(vec16)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_C_SCALE_MODE, &scalar, sizeof(scalar)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_D_SCALE_MODE, &scalar, sizeof(scalar)) != CUBLAS_STATUS_SUCCESS) {
                goto fail;
            }
            // W13: AlgoCheck rejects NVFP4 descriptors with unbound scales.
            // No multiplication is issued here. run_nvfp4 binds both operands.
            const void* check_scale = ws;
            if (!check_scale) goto fail;
            if (cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &check_scale, sizeof(check_scale)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &check_scale, sizeof(check_scale)) != CUBLAS_STATUS_SUCCESS) {
                goto fail;
            }
        }
        if (cublasLtMatrixLayoutCreate(&p.a_desc, ab_type, K, N, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.b_desc, ab_type, K, M, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.c_desc, c_type, N, M, N) != CUBLAS_STATUS_SUCCESS) {
            goto fail;
        }
        return true;
    fail:
        if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
        if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
        if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
        p = CachedLtPlan{};
        return false;
    }

    bool load_disk_cache() {
        if (disk_path.empty()) return false;
        FILE* fp = fopen(disk_path.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "[lt_cache] no persistent cache at %s (first run will tune)\n", disk_path.c_str());
            return false;
        }
        LtDiskHeader h{};
        bool ok = (fread(&h, sizeof(h), 1, fp) == 1) &&
                  (memcmp(h.magic, "Q4LTALG1", 8) == 0) && (h.version == 1u);
        if (!ok) {
            fclose(fp);
            fprintf(stderr, "[lt_cache] ignoring invalid cache %s\n", disk_path.c_str());
            return false;
        }
        int loaded = 0, rejected = 0;
        for (uint32_t i = 0; i < h.n_entries; ++i) {
            LtDiskEntry e{};
            if (fread(&e, sizeof(e), 1, fp) != 1) { ok = false; break; }
            // lda/ldb/ldc are part of the cache key: reject rows written with a different layout.
            if (e.n <= 0 || e.k <= 0 || e.eff_m <= 0 ||
                e.lda != static_cast<int64_t>(e.k) ||
                e.ldb != static_cast<int64_t>(e.k) ||
                e.ldc != static_cast<int64_t>(e.n)) { ++rejected; continue; }
            CachedLtPlan p;
            if (!build_plan_descs(e.op_kind, e.eff_m, e.n, e.k, p)) { ++rejected; continue; }
            cublasLtMatmulHeuristicResult_t chk{};
            cublasStatus_t st = cublasLtMatmulAlgoCheck(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, &e.algo, &chk);
            if (st != CUBLAS_STATUS_SUCCESS || chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
                if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
                if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
                if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
                if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
                ++rejected;
                continue;
            }
            p.algo = e.algo;
            p.has_algo = true;
            p.op_kind = e.op_kind;
            p.key_m = e.key_m; p.eff_m = e.eff_m; p.n = e.n; p.k = e.k;
            p.lda = e.lda; p.ldb = e.ldb; p.ldc = e.ldc;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(e.key_m)) << 40) |
                                 (static_cast<uint64_t>(static_cast<uint32_t>(e.n)) << 20) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(e.k));
            auto& mp = cache_for_op(e.op_kind);
            auto ins = mp.emplace(key, p);
            if (!ins.second) {
                if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
                if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
                if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
                if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
            } else {
                ++loaded;
            }
        }
        fclose(fp);
        if (!ok) fprintf(stderr, "[lt_cache] truncated cache %s (kept %d entries)\n", disk_path.c_str(), loaded);
        fprintf(stderr, "[lt_cache] preloaded %d/%u cuBLASLt algos (%d rejected) from %s\n",
                loaded, h.n_entries, rejected, disk_path.c_str());
        return loaded > 0;
    }

    void save_disk_cache() {
        if (disk_path.empty()) return;
        std::vector<LtDiskEntry> ents;
        auto collect = [&](const std::unordered_map<uint64_t, CachedLtPlan>& mp) {
            ents.reserve(ents.size() + mp.size());
            for (const auto& kv : mp) {
                const CachedLtPlan& p = kv.second;
                if (!p.has_algo || p.eff_m <= 0) continue;
                LtDiskEntry e{};
                e.op_kind = p.op_kind;
                e.key_m = p.key_m; e.eff_m = p.eff_m; e.n = p.n; e.k = p.k;
                e.lda = p.lda; e.ldb = p.ldb; e.ldc = p.ldc;
                e.algo = p.algo;
                ents.push_back(e);
            }
        };
        collect(cache);
        collect(fp8_f32_cache);
        collect(bf16_cache);
        collect(bf16_f32_cache);
        collect(nvfp4_bf16_cache);
        collect(nvfp4_f32_cache);
        collect(fp8_f16_cache);
        if (ents.empty()) return;
        const std::string tmp = disk_path + ".tmp." + std::to_string(static_cast<int>(getpid()));
        FILE* fp = fopen(tmp.c_str(), "wb");
        if (!fp) return;
        LtDiskHeader h{};
        memcpy(h.magic, "Q4LTALG1", 8);
        h.version = 1;
        h.n_entries = static_cast<uint32_t>(ents.size());
        bool ok = (fwrite(&h, sizeof(h), 1, fp) == 1);
        if (ok) ok = (fwrite(ents.data(), sizeof(LtDiskEntry), ents.size(), fp) == ents.size());
        if (fclose(fp) != 0) ok = false;
        if (ok) std::rename(tmp.c_str(), disk_path.c_str());
        else    std::remove(tmp.c_str());
    }

    void tune_algo_inplace(
        const CachedLtPlan& p_in, cublasLtMatmulAlgo_t& best_algo,
        const cublasLtMatmulHeuristicResult_t* res, int ret,
        const void* A, const void* B, void* C, float alpha, cudaStream_t stream,
        const char* tag, int M, int N, int K
    ) {
        if (ret <= 1 || !A || !B || !C || M < 192 || (M & 63) != 0) return;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) return;
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        float beta = 0.0f;
        float best_ms = 1e30f, h0_ms = 0.0f;
        int best_k = 0;
        // Exhaustive search: up to 32 heuristic candidates, 5 timed warm reps each.
        const int n_try = (ret < 32) ? ret : 32;
        constexpr int kReps = 5;
        if (M >= 1024 && res[0].state == CUBLAS_STATUS_SUCCESS && res[0].workspaceSize <= ws_bytes) {
            cublasLtMatmul(lt, p_in.op_desc, &alpha, A, p_in.a_desc, B, p_in.b_desc, &beta,
                           C, p_in.c_desc, C, p_in.c_desc, &res[0].algo, ws, ws_bytes, stream);
            cudaStreamSynchronize(stream);
        }
        for (int k = 0; k < n_try; ++k) {
            if (res[k].state != CUBLAS_STATUS_SUCCESS || res[k].workspaceSize > ws_bytes) continue;
            const bool try_sk = (N <= 512 && K >= 4096 && M <= 1024);
            uint32_t sk_cap = 0;
            if (try_sk) cublasLtMatmulAlgoCapGetAttribute(&res[k].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sk_cap, sizeof(sk_cap), nullptr);
            const int sk_list[3] = {1, 2, 4};
            const int n_sk = (try_sk && sk_cap) ? 3 : 1;
            for (int si = 0; si < n_sk; ++si) {
                cublasLtMatmulAlgo_t cand = res[k].algo;
                const int sk = sk_list[si];
                if (sk > 1) {
                    if (cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) != CUBLAS_STATUS_SUCCESS) continue;
                    uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) != CUBLAS_STATUS_SUCCESS) continue;
                }
                // One untimed warm-up launch to fault in the candidate's code/workspace.
                cublasStatus_t st = cublasLtMatmul(lt, p_in.op_desc, &alpha, A, p_in.a_desc, B, p_in.b_desc, &beta,
                                                   C, p_in.c_desc, C, p_in.c_desc, &cand, ws, ws_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int it = 0; it < kReps; ++it) {
                    cublasLtMatmul(lt, p_in.op_desc, &alpha, A, p_in.a_desc, B, p_in.b_desc, &beta,
                                   C, p_in.c_desc, C, p_in.c_desc, &cand, ws, ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                ms *= (1.0f / static_cast<float>(kReps));
                if (k == 0 && sk == 1) h0_ms = ms;
                if (ms < best_ms) { best_ms = ms; best_k = k; best_algo = cand; }
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        // Only override the heuristic's first choice on a >=2% repeatable win. This keeps
        // the frozen (persisted) selection from latching onto sub-2% timing noise.
        if (h0_ms > 0.0f && best_k != 0 && best_ms >= h0_ms * 0.98f) {
            best_k = 0;
            best_ms = h0_ms;
            best_algo = res[0].algo;
        }
        if (best_k != 0 && best_ms < h0_ms * 0.98f) {
            fprintf(stderr, "[lt_tune] %s M=%d N=%d K=%d: best=%d/%d %.1f us (vs h0 %.1f us, -%.1f%%)\n",
                    tag, M, N, K, best_k, n_try, best_ms * 1000.0f, h0_ms * 1000.0f, (1.0f - best_ms / h0_ms) * 100.0f);
        }
    }

    const CachedLtPlan& get_plan(int M, int N, int K, const void* W = nullptr, const void* X = nullptr, void* Y = nullptr, float alpha = 1.0f, cudaStream_t stream = nullptr) {
        int M_lt = (M <= 1) ? 1 : ((M + 3) & ~3);
        uint64_t key = (static_cast<uint64_t>(M_lt) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;

        CachedLtPlan p{};
        int eff_m = M_lt;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_acc = (N == Q4Plan::VOCAB_SIZE && K == 2048) ? 0 : 1; // W19 LM guard assumes FP32 accumulation
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_8F_E4M3, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M_lt, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, N, M_lt, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        const int want_algos = 32;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, want_algos, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || ret == 0) {
            cublasLtMatrixLayoutDestroy(p.b_desc); cublasLtMatrixLayoutDestroy(p.c_desc);
            int M_pad16 = (M + 15) & ~15;
            eff_m = M_pad16;
            ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M_pad16, K));
            ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, N, M_pad16, N));
            ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
            st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, want_algos, res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
            tune_algo_inplace(p, p.algo, res, ret, W, X, Y, alpha, stream, "FP8", M, N, K);
        }
        p.op_kind = LT_OP_FP8_BF16;
        p.key_m = M_lt; p.eff_m = eff_m; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = cache.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    const CachedLtPlan& get_bf16_plan(int M, int N, int K, const void* W = nullptr, const void* X = nullptr, void* Y = nullptr, cudaStream_t stream = nullptr) {
        uint64_t key = (static_cast<uint64_t>(M) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = bf16_cache.find(key);
        if (it != bf16_cache.end()) return it->second;

        CachedLtPlan p{};
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, M, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, N, M, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        const int want_algos = 32;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, want_algos, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
            tune_algo_inplace(p, p.algo, res, ret, W, X, Y, 1.0f, stream, "BF16", M, N, K);
        }
        p.op_kind = LT_OP_BF16;
        p.key_m = M; p.eff_m = M; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = bf16_cache.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    const CachedLtPlan& get_bf16_f32_plan(int M, int N, int K, const void* W = nullptr, const void* X = nullptr, void* Y = nullptr, cudaStream_t stream = nullptr) {
        uint64_t key = (static_cast<uint64_t>(M) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = bf16_f32_cache.find(key);
        if (it != bf16_f32_cache.end()) return it->second;

        CachedLtPlan p{};
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, M, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, M, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        const int want_algos = 32;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, want_algos, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
            tune_algo_inplace(p, p.algo, res, ret, W, X, Y, 1.0f, stream, "BF16F32", M, N, K);
        }
        p.op_kind = LT_OP_BF16_F32;
        p.key_m = M; p.eff_m = M; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = bf16_f32_cache.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    const CachedLtPlan& get_fp8_f32_plan(int M, int N, int K) {
        int M_lt = (M <= 1) ? 1 : ((M + 3) & ~3);
        uint64_t key = (static_cast<uint64_t>(M_lt) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = fp8_f32_cache.find(key);
        if (it != fp8_f32_cache.end()) return it->second;

        CachedLtPlan p{};
        int eff_m = M_lt;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_8F_E4M3, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M_lt, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, M_lt, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 32, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || ret == 0) {
            cublasLtMatrixLayoutDestroy(p.b_desc); cublasLtMatrixLayoutDestroy(p.c_desc);
            int M_pad16 = (M + 15) & ~15;
            eff_m = M_pad16;
            ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M_pad16, K));
            ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, M_pad16, N));
            ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
            st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 32, res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
        }
        p.op_kind = LT_OP_FP8_F32;
        p.key_m = M_lt; p.eff_m = eff_m; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = fp8_f32_cache.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    // ---- Native CUDA 13 NVFP4 block-scaled GEMM (CUDA_R_4F_E2M1 + VEC16_UE4M3) ----
    // W_q / X_q: packed e2m1 (2 values/byte, hi-first nibble order), [rows, K/2].
    // W_s / X_s: swizzled 128x4 UE4M3 block scales (see q4_nvfp4_sf_offset below).
    const CachedLtPlan& get_nvfp4_plan(int M, int N, int K, bool out_f32,
                                       const void* Wq, const void* Ws,
                                       const void* Xq, const void* Xs,
                                       void* Y, cudaStream_t stream) {
        auto& mp = out_f32 ? nvfp4_f32_cache : nvfp4_bf16_cache;
        const uint64_t key = (static_cast<uint64_t>(M) << 40) |
                             (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = mp.find(key);
        if (it != mp.end()) return it->second;

        CachedLtPlan p{};
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t vec16 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulMatrixScale_t scalar = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &vec16, sizeof(vec16)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &vec16, sizeof(vec16)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_C_SCALE_MODE, &scalar, sizeof(scalar)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_D_SCALE_MODE, &scalar, sizeof(scalar)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &Ws, sizeof(Ws)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &Xs, sizeof(Xs)));
        const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_4F_E2M1, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_4F_E2M1, K, M, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, c_type, N, M, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 32, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
            tune_algo_inplace(p, p.algo, res, ret, Wq, Xq, Y, 1.0f, stream,
                              out_f32 ? "NVFP4F32" : "NVFP4", M, N, K);
        }
        p.op_kind = out_f32 ? LT_OP_NVFP4_F32 : LT_OP_NVFP4_BF16;
        p.key_m = M; p.eff_m = M; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = mp.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    // Returns false (leaving Y untouched) if no NVFP4 kernel is available.
    bool run_nvfp4(const void* W_q, const void* W_s, const void* X_q, const void* X_s,
                   void* Y, int M, int N, int K, bool out_f32, cudaStream_t stream) {
        if (M <= 0 || N <= 0 || K <= 0 || (M & 127) != 0 || (N & 7) != 0 || (K & 31) != 0) return false;
        const CachedLtPlan& p = get_nvfp4_plan(M, N, K, out_f32, W_q, W_s, X_q, X_s, Y, stream);
        if (!p.has_algo) return false;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_s, sizeof(W_s)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_s, sizeof(X_s)));
        float alpha = 1.0f, beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_q, p.a_desc, X_q, p.b_desc, &beta, Y, p.c_desc, Y, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
        return true;
    }

    void run_fp8_f32(const void* W_fp8, const void* X_fp8, float* Y_f32, int M, int N, int K, float alpha, cudaStream_t stream) {
        const CachedLtPlan& p = get_fp8_f32_plan(M, N, K);
        float beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_fp8, p.a_desc, X_fp8, p.b_desc, &beta, Y_f32, p.c_desc, Y_f32, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
    }

    const CachedLtPlan& get_fp8_f16_plan(int M, int N, int K, const void* W = nullptr, const void* X = nullptr, void* Y = nullptr, float alpha = 1.0f, cudaStream_t stream = nullptr) {
        int M_lt = (M <= 1) ? 1 : ((M + 3) & ~3);
        uint64_t key = (static_cast<uint64_t>(M_lt) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = fp8_f16_cache.find(key);
        if (it != fp8_f16_cache.end()) return it->second;

        CachedLtPlan p{};
        int eff_m = M_lt;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_acc = 1;
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_8F_E4M3, K, N, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M_lt, K));
        ENG_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16F, N, M_lt, N));

        cublasLtMatmulPreference_t pref;
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ENG_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[32];
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 32, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = res[0].algo;
            p.has_algo = true;
            tune_algo_inplace(p, p.algo, res, ret, W, X, Y, alpha, stream, "FP8F16", M, N, K);
        }
        p.op_kind = LT_OP_FP8_F16;
        p.key_m = M_lt; p.eff_m = eff_m; p.n = N; p.k = K;
        p.lda = K; p.ldb = K; p.ldc = N;
        auto ins = fp8_f16_cache.emplace(key, p);
        if (ins.second && p.has_algo) save_disk_cache();
        return ins.first->second;
    }

    void run_f16(const void* W_fp8, const void* X_fp8, void* Y_f16, int M, int N, int K, float alpha, cudaStream_t stream) {
        const CachedLtPlan& p = get_fp8_f16_plan(M, N, K, W_fp8, X_fp8, Y_f16, alpha, stream);
        float beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_fp8, p.a_desc, X_fp8, p.b_desc, &beta, Y_f16, p.c_desc, Y_f16, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
    }

    void run(const void* W_fp8, const void* X_fp8, void* Y_bf16, int M, int N, int K, float alpha, cudaStream_t stream) {
        const CachedLtPlan& p = get_plan(M, N, K, W_fp8, X_fp8, Y_bf16, alpha, stream);
        float beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_fp8, p.a_desc, X_fp8, p.b_desc, &beta, Y_bf16, p.c_desc, Y_bf16, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
    }

    void run_bf16(const void* W_bf16, const void* X_bf16, void* Y_bf16, int M, int N, int K, cudaStream_t stream) {
        const CachedLtPlan& p = get_bf16_plan(M, N, K, W_bf16, X_bf16, Y_bf16, stream);
        float alpha = 1.0f, beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_bf16, p.a_desc, X_bf16, p.b_desc, &beta, Y_bf16, p.c_desc, Y_bf16, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
    }

    void run_bf16_f32(const void* W_bf16, const void* X_bf16, float* Y_f32, int M, int N, int K, cudaStream_t stream) {
        const CachedLtPlan& p = get_bf16_f32_plan(M, N, K, W_bf16, X_bf16, Y_f32, stream);
        float alpha = 1.0f, beta = 0.0f;
        ENG_CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, W_bf16, p.a_desc, X_bf16, p.b_desc, &beta, Y_f32, p.c_desc, Y_f32, p.c_desc,
                                        p.has_algo ? &p.algo : nullptr, ws, ws_bytes, stream));
    }

    void destroy_cache() {
        auto clr = [](std::unordered_map<uint64_t, CachedLtPlan>& mp) {
            for (auto& kv : mp) {
                if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
                if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
                if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
                if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
            }
            mp.clear();
        };
        clr(cache);
        clr(fp8_f32_cache);
        clr(bf16_cache);
        clr(bf16_f32_cache);
        clr(nvfp4_bf16_cache);
        clr(nvfp4_f32_cache);
        clr(fp8_f16_cache);
    }
};

// ============================================================================
// Native NVFP4 quantization (CUDA_R_4F_E2M1 + VEC16_UE4M3, 128x4 swizzled scales)
// ============================================================================
__device__ __forceinline__ uint8_t q4_nvfp4_e2m1(float x) {
    const float ax = fabsf(x);
    int c;
    if (ax < 0.25f) c = 0;
    else if (ax < 0.75f) c = 1;
    else if (ax < 1.25f) c = 2;
    else if (ax < 1.75f) c = 3;
    else if (ax < 2.5f) c = 4;
    else if (ax < 3.5f) c = 5;
    else if (ax < 5.0f) c = 6;
    else c = 7;
    return x < 0.0f ? static_cast<uint8_t>(c | 8) : static_cast<uint8_t>(c);
}

__device__ __forceinline__ size_t q4_nvfp4_sf_offset(int row, int col, int padded_cols) {
    const size_t tile = static_cast<size_t>(row / 128) * (padded_cols / 4) + col / 4;
    return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (col % 4);
}

// X [M, K] BF16 -> packed e2m1 [M, K/2] + swizzled UE4M3 scales. One CTA per row.
__global__ void q4_quant_bf16_to_nvfp4_swz_k(
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ Xq,
    uint8_t* __restrict__ Xs, int M, int K, int hi_first) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int ng = K >> 4;
    const int pc = (ng + 3) & ~3;
    const int64_t row = static_cast<int64_t>(r) * K;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const __nv_bfloat16* p = X + row + (g << 4);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(__bfloat162float(p[j])));
        const float raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        const __nv_fp8_e4m3 sc(raw);
        const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
        Xs[q4_nvfp4_sf_offset(r, g, pc)] = sb;
        const float sf = static_cast<float>(sc);
        const float inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
        uint8_t* qp = Xq + static_cast<int64_t>(r) * (K >> 1) + (g << 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = q4_nvfp4_e2m1(__bfloat162float(p[2 * j]) * inv);
            const uint8_t hi = q4_nvfp4_e2m1(__bfloat162float(p[2 * j + 1]) * inv);
            qp[j] = hi_first ? static_cast<uint8_t>((hi << 4) | lo)
                             : static_cast<uint8_t>((lo << 4) | hi);
        }
    }
}

// W [N, K] FP8 E4M3 (dequant multiplier ws) -> packed e2m1 + swizzled scales.
__global__ void q4_quant_fp8_to_nvfp4_swz_k(
    const __nv_fp8_e4m3* __restrict__ W, float ws, uint8_t* __restrict__ Wq,
    uint8_t* __restrict__ Ws, int N, int K, int hi_first) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int ng = K >> 4;
    const int pc = (ng + 3) & ~3;
    const int64_t row = static_cast<int64_t>(r) * K;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const __nv_fp8_e4m3* p = W + row + (g << 4);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(static_cast<float>(p[j]) * ws));
        const float raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        const __nv_fp8_e4m3 sc(raw);
        const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
        Ws[q4_nvfp4_sf_offset(r, g, pc)] = sb;
        const float sf = static_cast<float>(sc);
        const float inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
        uint8_t* qp = Wq + static_cast<int64_t>(r) * (K >> 1) + (g << 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = q4_nvfp4_e2m1(static_cast<float>(p[2 * j]) * ws * inv);
            const uint8_t hi = q4_nvfp4_e2m1(static_cast<float>(p[2 * j + 1]) * ws * inv);
            qp[j] = hi_first ? static_cast<uint8_t>((hi << 4) | lo)
                             : static_cast<uint8_t>((lo << 4) | hi);
        }
    }
}

// Zero ONLY the padding rows' swizzled scale bytes (rows r0..r1-1).  Used when
// activations are prepacked and the last valid 128-row scale tile is partial:
// a full-tile memset would wipe the valid rows M%128.
__global__ void q4_nvfp4_zero_scale_rows_k(uint8_t* __restrict__ Xs, int r0, int r1, int pc) {
    const int rows = r1 - r0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (; idx < rows * pc; idx += stride) {
        const int r = r0 + idx / pc;
        const int g = idx - (idx / pc) * pc;
        Xs[q4_nvfp4_sf_offset(r, g, pc)] = 0;
    }
}

static inline void launch_q4_quant_bf16_to_nvfp4(
    const __nv_bfloat16* X, uint8_t* Xq, uint8_t* Xs, int M, int K,
    bool hi_first, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    q4_quant_bf16_to_nvfp4_swz_k<<<M, 256, 0, stream>>>(X, Xq, Xs, M, K, hi_first ? 1 : 0);
}

static inline void launch_q4_quant_fp8_to_nvfp4(
    const __nv_fp8_e4m3* W, float ws, uint8_t* Wq, uint8_t* Ws, int N, int K,
    bool hi_first, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    q4_quant_fp8_to_nvfp4_swz_k<<<N, 256, 0, stream>>>(W, ws, Wq, Ws, N, K, hi_first ? 1 : 0);
}

static inline size_t q4_nvfp4_packed_bytes(int rows, int K) {
    return static_cast<size_t>(rows) * (K >> 1);
}
static inline size_t q4_nvfp4_scale_bytes(int rows, int K) {
    const int padded_rows = (rows + 127) & ~127;
    const int padded_cols = ((K >> 4) + 3) & ~3;
    return static_cast<size_t>(padded_rows) * padded_cols;
}

// ============================================================================
// 6L DSpark / z-lab DFlash Drafter CUDA Kernels (CUDA-Graph Position-Invariant!)
// ============================================================================

// Position-invariant Drafter QKV RMSNorm + Full NeoX RoPE (D=128, theta=1e7) -> FP8 E4M3 KV Cache!
// Phase 13D P4: When store_ctx != 0, qkv holds ONLY [M, 2*hkv*128] K+V (skips 67% wasted Q projection)!
__global__ void draft_prep_qkv_rope_dynpos_fp8_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_fp8_e4m3* __restrict__ k_out,
    __nv_fp8_e4m3* __restrict__ v_out,
    const int32_t* __restrict__ d_pos_base,
    int M, int hq, int hkv, int max_dst, int store_ctx,
    int branch_mb = 0 // v30: >0 => shared-prefix packed branches (RoPE pos = pos_base + t % branch_mb)
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const int pos_base = *d_pos_base;
    const int pos = pos_base + ((branch_mb > 0) ? (t % branch_mb) : t);
    const int qkv_stride = store_ctx ? (2 * hkv * 128) : ((hq + 2 * hkv) * 128);
    __shared__ float sw[4], sr[128];

    if (!store_ctx && h < hq) {
        const __nv_bfloat16* src = qkv + static_cast<int64_t>(t) * qkv_stride + h * 128;
        float qv = __bfloat162float(src[d]);
        float sq = eng_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        float qn = __bfloat162float(__float2bfloat16_rn(qv * sw[0])) * __bfloat162float(q_nw[d]);
        sr[d] = qn;
        __syncthreads();
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
    } else {
        const int kh = store_ctx ? h : (h - hq);
        const int kv_off_h = store_ctx ? 0 : hq;
        const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * qkv_stride + (kv_off_h + kh) * 128;
        const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * qkv_stride + (kv_off_h + hkv + kh) * 128;
        float kv = __bfloat162float(ksrc[d]);
        float sq = eng_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16_rn(kv * sw[0])) * __bfloat162float(k_nw[d]);
        sr[d] = kn;
        __syncthreads();
        const int dst_p = store_ctx ? pos : t;
        if (dst_p < max_dst) {
            if (d < 64) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
                float ang = static_cast<float>(pos) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
                float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
                float x0 = sr[d], x1 = sr[d + 64];
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = eng_f32_to_fp8_clamp(x0 * c_bf - x1 * s_bf);
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = eng_f32_to_fp8_clamp(x1 * c_bf + x0 * s_bf);
            }
            v_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = eng_f32_to_fp8_clamp(__bfloat162float(vsrc[d]));
        }
    }
}


// Merge n_splits (<=16) splits in parallel across lanes 0..15 -> BF16 OR FP8 OR Had-32 FP16x2!
__global__ void draft_attn_fp8_merge_k(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int hq,
    __half2* __restrict__ out_had_h2 = nullptr,
    int n_splits = ENG_DR_ATTN_SPLIT_K
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t base_ml = (static_cast<int64_t>(t) * hq + h) * n_splits;

    __shared__ float s_w[ENG_DR_ATTN_SPLIT_K];
    __shared__ float s_inv_l;
    if (lane < ENG_DR_ATTN_SPLIT_K) {
        float ms = (lane < n_splits) ? part_m[base_ml + lane] : -1e30f;
        float ls = (lane < n_splits) ? part_l[base_ml + lane] : 0.0f;
        float mg = (ls > 0.0f) ? ms : -1e30f;
        #pragma unroll
        for (int o = ENG_DR_ATTN_SPLIT_K / 2; o > 0; o >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xFFFFu, mg, o));
        float w = (ls > 0.0f) ? expf(ms - mg) : 0.0f;
        if (lane < n_splits) s_w[lane] = w;
        float lw = ls * w;
        #pragma unroll
        for (int o = ENG_DR_ATTN_SPLIT_K / 2; o > 0; o >>= 1) lw += __shfl_xor_sync(0xFFFFu, lw, o);
        if (lane == 0) s_inv_l = 1.0f / (lw + 1e-12f);
    }
    __syncwarp();
    const float inv_l = s_inv_l;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float wsp = s_w[sp];
        if (wsp == 0.0f) continue;
        const float4 po = reinterpret_cast<const float4*>(part_o + (base_ml + sp) * 128)[lane];
        a0 = fmaf(po.x, wsp, a0); a1 = fmaf(po.y, wsp, a1);
        a2 = fmaf(po.z, wsp, a2); a3 = fmaf(po.w, wsp, a3);
    }

    uint2 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
    ob[1] = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
    if (out_had_h2) {
        __shared__ float s_y[128];
        float2 f0 = __bfloat1622float2(ob[0]), f1 = __bfloat1622float2(ob[1]);
        s_y[lane * 4 + 0] = f0.x; s_y[lane * 4 + 1] = f0.y;
        s_y[lane * 4 + 2] = f1.x; s_y[lane * 4 + 3] = f1.y;
        __syncwarp();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float hy = eng_had32_warp(s_y[g * 32 + lane], lane);
            s_y[g * 32 + lane] = hy;
            __syncwarp();
            if (lane < 16) {
                out_had_h2[(static_cast<int64_t>(t) * hq + h) * 64 + g * 16 + lane] =
                    __floats2half2_rn(s_y[g * 32 + 2 * lane], s_y[g * 32 + 2 * lane + 1]);
            }
        }
    }
    if (out_bf16) reinterpret_cast<uint2*>(out_bf16 + (t * hq + h) * 128)[lane] = ov;
    if (out_fp8) {
        float2 f0 = __bfloat1622float2(ob[0]), f1 = __bfloat1622float2(ob[1]);
        uint32_t p4;
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&p4);
        dst[0] = eng_f32_to_fp8_clamp(f0.x); dst[1] = eng_f32_to_fp8_clamp(f0.y);
        dst[2] = eng_f32_to_fp8_clamp(f1.x); dst[3] = eng_f32_to_fp8_clamp(f1.y);
        reinterpret_cast<uint32_t*>(out_fp8 + (t * hq + h) * 128)[lane] = p4;
    }
}

__global__ void draft_swiglu_bf16_k(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int M, int I,
    __half2* __restrict__ out_had_h2 = nullptr
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * I) return;
    int m = idx / I, i = idx - m * I;
    float g = __bfloat162float(gu[m * (2 * I) + i]);
    float u = __bfloat162float(gu[m * (2 * I) + I + i]);
    __nv_bfloat16 y = __float2bfloat16_rn(eng_silu(g) * u);
    if (out_had_h2) {
        __shared__ float s_h[256];
        const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
        s_h[threadIdx.x] = eng_had32_warp(__bfloat162float(y), lane);
        __syncwarp();
        if (lane < 16) {
            int h2_base = (blockIdx.x * 256 + wid * 32) >> 1;
            out_had_h2[h2_base + lane] = __floats2half2_rn(s_h[wid * 32 + 2 * lane], s_h[wid * 32 + 2 * lane + 1]);
        }
    }
    if (out_bf16) out_bf16[idx] = y;
    if (out_fp8)  out_fp8[idx] = eng_f32_to_fp8_clamp(__bfloat162float(y));
}


// v17 Upgrade 3: 1-Sync On-GPU Greedy Linear Verify for TP=1 (eliminates double sync in T=0 decode!)
__global__ void gpu_verify_greedy_lin_k(
    const unsigned long long* __restrict__ top1_packed, // [K + 1]
    const int32_t* __restrict__ draft_toks,             // [K]
    int K,
    int32_t* __restrict__ out_pkt,                      // [3 + K]
    const int32_t* __restrict__ d_vl1_k_cap = nullptr
) {
    if (threadIdx.x != 0) return;
    if (d_vl1_k_cap) K = min(K, max(0, d_vl1_k_cap[0]));
    int n_acc = 0;
    for (int s = 0; s < K; ++s) {
        const int32_t target_tok = static_cast<int32_t>(top1_packed[s] & 0xFFFFFFFFull);
        const int32_t dt = draft_toks[s];
        out_pkt[3 + s] = dt;
        if (target_tok == dt) n_acc = s + 1;
        else break;
    }
    const int32_t bonus_tok = static_cast<int32_t>(top1_packed[n_acc] & 0xFFFFFFFFull);
    out_pkt[0] = n_acc;
    out_pkt[1] = bonus_tok;
    out_pkt[2] = 1;
}

// v31 Track #2: 1-CTA Pure Greedy Tree Verifier reading Target top1_packed directly (eliminates pack_top32 & build_dist_top96 @ T=0!)
__global__ void gpu_verify_greedy_tree_k(
    const unsigned long long* __restrict__ top1_packed, // [M]
    const int32_t* __restrict__ tree_drafts,            // [M - 1]
    const int32_t* __restrict__ d_tree_parent,          // [M]
    int M,
    int32_t* __restrict__ out_pkt,                      // [ENG_MAX_SPEC_M + 8]
    int32_t* __restrict__ d_commit_path,
    const uint32_t* __restrict__ keep = nullptr
) {
    if (threadIdx.x != 0) return;
    int n_acc = 0;
    int non_ident_path = 0;
    int cur = 0;
    int32_t bonus_tok = 0;
    d_commit_path[0] = 0;
    for (int step = 0; step < M - 1; ++step) {
        const int32_t t_tok = static_cast<int32_t>(top1_packed[cur] & 0xFFFFFFFFull);
        int match_c = -1;
        for (int c = cur + 1; c < M; ++c) {
            if ((!keep || (*keep & (1u << c))) && d_tree_parent[c] == cur && tree_drafts[c - 1] >= 0 && tree_drafts[c - 1] == t_tok) {
                match_c = c;
                break;
            }
        }
        if (match_c >= 0) {
            out_pkt[3 + n_acc] = t_tok;
            n_acc++;
            d_commit_path[n_acc] = match_c;
            if (match_c != n_acc) non_ident_path = 1;
            cur = match_c;
        } else {
            bonus_tok = t_tok;
            break;
        }
    }
    if (n_acc == M - 1) {
        bonus_tok = static_cast<int32_t>(top1_packed[cur] & 0xFFFFFFFFull);
    }
    out_pkt[0] = n_acc;
    out_pkt[1] = bonus_tok;
    out_pkt[2] = non_ident_path;
}



// Stream kernel_projection[512, 2048] (BF16, 2.0 MB) ONCE across all bs tokens (L2-resident!) -> dyn[bs, 512] BF16.
// Grid: (64), Block: 256 (8 warps/CTA -> 512 warps = 1 warp per output row r in 0..511!)
__global__ void dflash2_conv_proj_k(
    const __nv_bfloat16* __restrict__ x,    // [bs, 2048] BF16
    const __nv_bfloat16* __restrict__ w,    // [512, 2048] BF16
    __nv_bfloat16* __restrict__ dyn_out,    // [bs, 512] BF16
    int bs
) {
    // Supports both legacy (64x256: 8 rows/CTA) AND sm_120a wide (256x128: 2 rows/CTA x 2 warps/row, 100% W preload)!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (gridDim.x == 512) {
        const int r = blockIdx.x;
        const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(r) * 2048);
        const int c8_0 = (wid * 2 + 0) * 32 + lane;
        const int c8_1 = (wid * 2 + 1) * 32 + lane;
        const uint4 wv0 = w_row[c8_0];
        const uint4 wv1 = w_row[c8_1];
        ENG_PDL_WAIT();
        __shared__ float sw[4][8];
        for (int t0 = 0; t0 < bs; t0 += 8) {
            const int nt = min(8, bs - t0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int c8 = (k == 0) ? c8_0 : c8_1;
                const uint4 wv = (k == 0) ? wv0 : wv1;
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const float2 wf0 = __bfloat1622float2(wb[0]);
                const float2 wf1 = __bfloat1622float2(wb[1]);
                const float2 wf2 = __bfloat1622float2(wb[2]);
                const float2 wf3 = __bfloat1622float2(wb[3]);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < nt) {
                        const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + u) * 2048)[c8];
                        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        const float2 xf0 = __bfloat1622float2(xb[0]);
                        const float2 xf1 = __bfloat1622float2(xb[1]);
                        const float2 xf2 = __bfloat1622float2(xb[2]);
                        const float2 xf3 = __bfloat1622float2(xb[3]);
                        acc[u] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                                  fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                                  fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                                  fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < nt) {
                    float s = eng_warp_sum(acc[u]);
                    if (lane == 0) sw[wid][u] = s;
                }
            }
            __syncthreads();
            if (tid < nt) {
                dyn_out[static_cast<int64_t>(t0 + tid) * 512 + r] = __float2bfloat16_rn((sw[0][tid] + sw[1][tid]) + (sw[2][tid] + sw[3][tid]));
            }
            if (t0 + 8 < bs) __syncthreads();
        }
        ENG_PDL_TRIGGER();
        return;
    }
    const int r = blockIdx.x * 8 + wid;
    if (r >= 512) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(r) * 2048);

    for (int t0 = 0; t0 < bs; t0 += 8) {
        const int nt = min(8, bs - t0);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int k = 0; k < 8; ++k) {
            const int c8 = k * 32 + lane;
            const uint4 wv = w_row[c8];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < nt) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + u) * 2048)[c8];
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xf0 = __bfloat1622float2(xb[0]);
                    const float2 xf1 = __bfloat1622float2(xb[1]);
                    const float2 xf2 = __bfloat1622float2(xb[2]);
                    const float2 xf3 = __bfloat1622float2(xb[3]);
                    float s = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                              fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                              fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                              fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                    acc[u] += s;
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < nt) {
                float sum = eng_warp_sum(acc[u]);
                if (lane == 0) dyn_out[static_cast<int64_t>(t0 + u) * 512 + r] = __float2bfloat16_rn(sum);
            }
        }
    }
}

// DFlash2 GroupedDynamicCausalConv::prepare() (stage 0, kernel_size=2, group_size=16) + Fused FP8 / Had-32 / h2 Prescale!
// Exact BF16 semantics matching dflash2_model.py::_grouped_dynamic_convolve.
// Grid: (bs), Block: 256 (8 warps x 8 Had-32 groups = 2048!)
__global__ void dflash2_conv_prepare_k(
    const __nv_bfloat16* __restrict__ x,          // [bs, 2048] BF16
    const __nv_bfloat16* __restrict__ base_kern,  // [2, 2, 2048] BF16 (reads stage 0: [0..1, 2048])
    const __nv_bfloat16* __restrict__ dyn,        // [bs, 512] BF16 (reads stage 0: [t, 0..1, 128])
    __nv_bfloat16* __restrict__ out,              // [bs, 2048] BF16
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [bs, 2048]
    __half2* __restrict__ out_h2,                 // nullable [bs, 1024]
    float* __restrict__ out_sc,                   // nullable [bs]
    int bs, int post_mode                         // 0=none, 1=h2_prescale, 2=had32_scaled, 3=had32_unscaled
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int row = blockIdx.x;
    if (row >= bs) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* dyn_row = dyn + static_cast<int64_t>(row) * 512;

    float xf[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4; // group_size = 16 -> 0..127
        const float x0 = __bfloat162float(x[row_off + idx]);
        const float b0 = __bfloat162float(base_kern[idx]);
        const float d0 = __bfloat162float(dyn_row[grp]);
        float y = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        y = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, y)));
        if (row > 0) {
            const float x1 = __bfloat162float(x[prev_off + idx]);
            const float b1 = __bfloat162float(base_kern[2048 + idx]);
            const float d1 = __bfloat162float(dyn_row[128 + grp]);
            y = __bfloat162float(__float2bfloat16_rn(y + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            y = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, y)));
        }
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(y);
        out[row_off + idx] = y_bf;
        float yf = __bfloat162float(y_bf);
        if (fp8_out) fp8_out[row_off + idx] = eng_f32_to_fp8_clamp(yf);
        if (post_mode == 2 || post_mode == 3) {
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float o = __shfl_xor_sync(0xffffffffu, yf, s);
                yf = (lane & s) ? (o - yf) : (yf + o);
            }
            yf *= 0.17677669529663688f;
        }
        xf[p] = yf;
        if (post_mode == 1 || post_mode == 2) am = fmaxf(am, fabsf(yf));
    }
    if (post_mode > 0 && out_h2) {
        __shared__ float sw_am[8];
        float inv_sc = 1.0f;
        if (post_mode == 1 || post_mode == 2) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) sw_am[wid] = am;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? sw_am[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (lane == 0) {
                    float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
                    sw_am[0] = sc;
                    if (out_sc) out_sc[row] = sc;
                }
            }
            __syncthreads();
            inv_sc = out_sc ? (1.0f / sw_am[0]) : 1.0f;
        }
        __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g = wid * 8 + p;
            const float vs = xf[p] * inv_sc;
            const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
            if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

// DFlash2 GroupedDynamicCausalConv::finish() (stage 1) + Residual Add + Next RMSNorm (optional Split-K=3 reduce)!
// Grid: (bs), Block: 256
__global__ void dflash2_conv_finish_res_norm_k(
    const __nv_bfloat16* __restrict__ sub_out,    // [bs, 2048] BF16 (ignored if part3_f32 != nullptr)
    const float* __restrict__ part3_f32,          // nullable [3, bs, 2048] FP32 Split-K=3 partials
    const __nv_bfloat16* __restrict__ base_kern,  // [2, 2, 2048] BF16 (reads stage 1: offsets +4096, +6144)
    const __nv_bfloat16* __restrict__ dyn,        // [bs, 512] BF16 (reads stage 1: offsets +256, +384)
    __nv_bfloat16* __restrict__ res_io,           // [bs, 2048] BF16 updated in-place!
    const __nv_bfloat16* __restrict__ norm_w,     // [2048] standard Qwen3 RMSNorm (w_offset=0.0f)
    __nv_bfloat16* __restrict__ norm_out,         // [bs, 2048] BF16
    int bs, float eps
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int row = blockIdx.x;
    if (row >= bs) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t stride = static_cast<int64_t>(bs) * 2048;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* base_s1 = base_kern + 4096;
    const __nv_bfloat16* dyn_s1 = dyn + static_cast<int64_t>(row) * 512 + 256;

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        float x0;
        if (part3_f32) {
            float s0 = part3_f32[0 * stride + row_off + idx] +
                       part3_f32[1 * stride + row_off + idx] +
                       part3_f32[2 * stride + row_off + idx];
            x0 = __bfloat162float(__float2bfloat16_rn(s0));
        } else {
            x0 = __bfloat162float(sub_out[row_off + idx]);
        }
        const float b0 = __bfloat162float(base_s1[idx]);
        const float d0 = __bfloat162float(dyn_s1[grp]);
        float cy = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        cy = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, cy)));
        if (row > 0) {
            float x1;
            if (part3_f32) {
                float s1 = part3_f32[0 * stride + prev_off + idx] +
                           part3_f32[1 * stride + prev_off + idx] +
                           part3_f32[2 * stride + prev_off + idx];
                x1 = __bfloat162float(__float2bfloat16_rn(s1));
            } else {
                x1 = __bfloat162float(sub_out[prev_off + idx]);
            }
            const float b1 = __bfloat162float(base_s1[2048 + idx]);
            const float d1 = __bfloat162float(dyn_s1[128 + grp]);
            cy = __bfloat162float(__float2bfloat16_rn(cy + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            cy = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, cy)));
        }
        const float r_old = __bfloat162float(res_io[row_off + idx]);
        const __nv_bfloat16 r_bf = __float2bfloat16_rn(r_old + cy);
        res_io[row_off + idx] = r_bf;
        const float rv = __bfloat162float(r_bf);
        rf[p] = rv;
        sq = fmaf(rv, rv, sq);
    }
    sq = eng_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const float wf = __bfloat162float(norm_w[idx]);
        norm_out[row_off + idx] = __float2bfloat16_rn(rf[p] * inv * wf);
    }
}

// Helper for TP>1 DFlash2 loopback BF16 sum into ranks[0].partial_out before conv_finish_res_norm
__global__ void dflash2_sum_partials_bf16_k(
    __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    const __nv_bfloat16* __restrict__ p2,
    const __nv_bfloat16* __restrict__ p3,
    int n_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float f0 = __bfloat162float(p0[idx]);
    float f1 = p1 ? __bfloat162float(p1[idx]) : 0.0f;
    float f2 = p2 ? __bfloat162float(p2[idx]) : 0.0f;
    float f3 = p3 ? __bfloat162float(p3[idx]) : 0.0f;
    float s = p3 ? __fadd_rn(__fadd_rn(f0, f1), __fadd_rn(f2, f3))
                 : __fadd_rn(__fadd_rn(f0, f1), f2);
    p0[idx] = __float2bfloat16_rn(s);
}

// Extract sorted descending Top-K (K=16) unary candidates (ids + logits) per draft depth from gathered top-32 u64!
// Grid: (K_depth), Block: 128
__global__ void dflash2_extract_top16_k(
    const uint64_t* __restrict__ gathered, // [tp_size, K_depth * 32]
    int K_depth, int K_cand, int tp_size,
    int32_t* __restrict__ out_cand_ids,    // [K_depth, K_cand]
    float*   __restrict__ out_cand_unary,  // [K_depth, K_cand]
    int rank_stride_m = 0
) {
    const int d = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_cand = tp_size * ENG_RDMA_TOPK;
    const int eff_M = (rank_stride_m > 0) ? rank_stride_m : K_depth;
    __shared__ float sv[128];
    __shared__ int32_t si[128];

    if (tid < n_cand) {
        int r = tid >> 5;
        int c = tid & 31;
        uint64_t p = gathered[r * (eff_M * ENG_RDMA_TOPK) + d * ENG_RDMA_TOPK + c];
        sv[tid] = unpack_packed_val(p);
        si[tid] = static_cast<int32_t>(p & 0xFFFFFFFFull);
    }
    __syncthreads();

    if (tp_size == 1) {
        if (tid < K_cand) {
            out_cand_ids[d * K_cand + tid] = si[tid];
            out_cand_unary[d * K_cand + tid] = sv[tid];
        }
    } else if (tid < n_cand) {
        float mv = sv[tid];
        int32_t mi = si[tid];
        int rnk = 0;
        #pragma unroll 8
        for (int j = 0; j < n_cand; ++j) {
            float ov = sv[j];
            if (ov > mv || (ov == mv && si[j] < mi)) rnk++;
        }
        if (rnk < K_cand) {
            out_cand_ids[d * K_cand + rnk] = mi;
            out_cand_unary[d * K_cand + rnk] = mv;
        }
    }
}

// Project draft_hidden[K_depth, 2048] @ sel_hidden_proj[256, 2048]^T -> d_ub_hproj[K_depth, 256] BF16.
// Streams 1.0 MB sel_hidden_proj ONCE across all K_depth <= 8 rows! Grid: (32), Block: 256
__global__ void dflash2_sel_hproj_k(
    const __nv_bfloat16* __restrict__ pred_h,   // [K_depth, 2048]
    const __nv_bfloat16* __restrict__ w_proj,   // [rank, 2048] (rank=256)
    __nv_bfloat16* __restrict__ out_hproj,      // [K_depth, rank]
    int K_depth, int rank
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wid;
    if (r >= rank) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_proj + static_cast<int64_t>(r) * 2048);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int nd = min(8, K_depth);
    #pragma unroll 4
    for (int k = 0; k < 8; ++k) {
        const int c8 = k * 32 + lane;
        const uint4 wv = w_row[c8];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const float2 wf2 = __bfloat1622float2(wb[2]);
        const float2 wf3 = __bfloat1622float2(wb[3]);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (d < nd) {
                const uint4 xv = reinterpret_cast<const uint4*>(pred_h + static_cast<int64_t>(d) * 2048)[c8];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 xf0 = __bfloat1622float2(xb[0]);
                const float2 xf1 = __bfloat1622float2(xb[1]);
                const float2 xf2 = __bfloat1622float2(xb[2]);
                const float2 xf3 = __bfloat1622float2(xb[3]);
                acc[d] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                          fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                          fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                          fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
            }
        }
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (d < nd) {
            float sum = eng_warp_sum(acc[d]);
            if (lane == 0) out_hproj[static_cast<int64_t>(d) * rank + r] = __float2bfloat16_rn(sum);
        }
    }
}

// Exact CP-Factorized Bigram Transition Scorer (ubtree_selector.py::build_edge_log_probs):
//   logit[d, p, k] = unary[d, k] + dot(pred_cb[pred(d,p)] * h_proj[d], succ_cb[cand_ids[d, k]])
//   edge_log_probs[d, p, :] = log_softmax(logit[d, p, :] / eff_temp)
// Grid: (1 + (K_depth - 1) * K_cand) [= 97 CTAs for K_depth=7, K_cand=16], Block: 256 (rank=256!)
__global__ void dflash2_bigram_score_k(
    const DrHeadMeta* __restrict__ d_meta,
    const __nv_bfloat16* __restrict__ h_proj,       // [K_depth, 256] BF16
    const __nv_bfloat16* __restrict__ pred_cb,      // [vocab, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb,      // [vocab, 256] BF16
    const int32_t* __restrict__ cand_ids,           // [K_depth, 16]
    const float*   __restrict__ cand_unary,         // [K_depth, 16]
    float* __restrict__ out_edge_lprobs,            // [K_depth, 16, 16]
    int K_depth, int K_cand, int rank, float temperature
) {
    const int b = blockIdx.x;
    const int d = (b == 0) ? 0 : (1 + (b - 1) / K_cand);
    const int p = (b == 0) ? 0 : ((b - 1) % K_cand);
    if (d >= K_depth) return;

    const int tid = threadIdx.x; // 0..255 (rank=256)
    const int wid = tid >> 5, lane = tid & 31;

    __shared__ int32_t s_cid[16];
    __shared__ float   s_unary[16];
    __shared__ float   s_warp[16][8];
    __shared__ float   s_logit[16];

    if (tid < K_cand) {
        s_cid[tid]   = cand_ids[d * K_cand + tid];
        s_unary[tid] = cand_unary[d * K_cand + tid];
    }
    __syncthreads();

    const int32_t pred_tok = (d == 0) ? d_meta->bonus_tok : cand_ids[(d - 1) * K_cand + p];
    const int32_t safe_pred = (pred_tok >= 0 && pred_tok < Q4Plan::VOCAB_SIZE) ? pred_tok : 0;
    float ph = 0.0f;
    if (tid < rank) {
        float pf = __bfloat162float(pred_cb[static_cast<int64_t>(safe_pred) * rank + tid]);
        float hf = __bfloat162float(h_proj[static_cast<int64_t>(d) * rank + tid]);
        ph = __bfloat162float(__float2bfloat16_rn(pf * hf));
    }

    for (int k = 0; k < K_cand; ++k) {
        const int32_t ctok = s_cid[k];
        const int32_t safe_c = (ctok >= 0 && ctok < Q4Plan::VOCAB_SIZE) ? ctok : 0;
        float sv = (tid < rank) ? __bfloat162float(succ_cb[static_cast<int64_t>(safe_c) * rank + tid]) : 0.0f;
        float ws = eng_warp_sum(ph * sv);
        if (lane == 0) s_warp[k][wid] = ws;
    }
    __syncthreads();

    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    if (tid < K_cand) {
        float dot = (s_warp[tid][0] + s_warp[tid][1] + s_warp[tid][2] + s_warp[tid][3]) +
                    (s_warp[tid][4] + s_warp[tid][5] + s_warp[tid][6] + s_warp[tid][7]);
        s_logit[tid] = (s_unary[tid] + dot) * inv_t;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int k = 0; k < K_cand; ++k) mx = fmaxf(mx, s_logit[k]);
        float z = 0.0f;
        for (int k = 0; k < K_cand; ++k) z += expf(s_logit[k] - mx);
        const float lse = mx + logf(fmaxf(z, 1e-30f));
        float* dst = out_edge_lprobs + (d * K_cand + p) * K_cand;
        for (int k = 0; k < K_cand; ++k) dst[k] = s_logit[k] - lse;
    }
}

// 1-Warp On-GPU Exact Best-First Pruned UBTree Builder + Dual-SAM Tree Grafting + DFS Pre-Order Layout!
// Matches ubtree_tree.py::_build_best_first_tree_cached_kernel (exact (parent, candidate) tie-breaking),
// optionally grafts Dual-SAM match spans (deduping shared prefix nodes!), reorders into DFS pre-order so:
//   - parent[t] < t (strict topological order)
//   - leftmost spine 0 -> 1 -> ... is highest-probability path
//   - every fork parent has active-ancestor stack depth <= 6 < 8 (fits 100% in 8-slot L2 FP16 gdn_tree_snap!)
// ============================================================================
// Stage 2C: Online Session TAGE-Engram (L2-resident 2-Way Set-Associative,
//   4 tables T2/T3/T4/T5 x 32,768 sets x 2 ways x 32B = 8 MiB, FULL 248,320 vocab!)
// ============================================================================
__host__ __device__ __forceinline__ uint64_t tage_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ void tage_compute_key(
    int tbl, int32_t t1, int32_t t2, int32_t t3, int32_t t4,
    uint64_t& out_tag, uint32_t& out_set
) {
    const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFull;
    const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFull;
    const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFull;
    const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFull;
    if (tbl == 0) {
        out_tag = (1ull << 62) | a1;
        out_set = static_cast<uint32_t>(tage_splitmix64(a1 ^ 0x1111222233334444ull)) & ENG_TAGE_SET_MASK;
    } else if (tbl == 1) {
        const uint64_t k2 = (a2 << 18) | a1;
        out_tag = (2ull << 62) | k2;
        out_set = static_cast<uint32_t>(tage_splitmix64(k2 ^ 0x5555666677778888ull)) & ENG_TAGE_SET_MASK;
    } else if (tbl == 2) {
        const uint64_t k3 = (a3 << 36) | (a2 << 18) | a1;
        out_tag = (3ull << 62) | k3;
        out_set = static_cast<uint32_t>(tage_splitmix64(k3 ^ 0x9999AAAABBBBCCCCull)) & ENG_TAGE_SET_MASK;
    } else {
        const uint64_t k_lo = (a2 << 18) | a1;
        const uint64_t k_hi = (a4 << 18) | a3;
        const uint64_t fp = tage_splitmix64(k_lo ^ tage_splitmix64(k_hi ^ 0xD1B54A32D192ED03ull));
        out_tag = fp | 1ull;
        const uint64_t sh = tage_splitmix64((k_hi * 0x9E3779B97F4A7C15ull) ^ (k_lo * 0xBF58476D1CE4E5B9ull) ^ 0x7F4A7C159E3779B9ull);
        out_set = static_cast<uint32_t>(sh) & ENG_TAGE_SET_MASK;
    }
}

__host__ __device__ __forceinline__ void tage_update_set(
    SessionTageSlot* set_ptr, uint64_t tag, int32_t next_tok, uint32_t weight, uint32_t seq_pos
) {
    int way = -1;
    for (int w = 0; w < ENG_TAGE_WAYS; ++w) {
        if (set_ptr[w].tag == tag) { way = w; break; }
    }
    if (way >= 0) {
        SessionTageSlot& s = set_ptr[way];
        const uint32_t new_tot = s.total_cnt + weight;
        s.total_cnt = (new_tot > 65535u) ? 65535u : new_tot;
        s.last_pos = seq_pos;
        if (s.tok0 == next_tok) {
            const uint32_t nc0 = s.cnt0 + weight;
            s.cnt0 = (nc0 > 65535u) ? 65535u : nc0;
        } else if (s.tok1 == next_tok) {
            const uint32_t nc1 = s.cnt1 + weight;
            s.cnt1 = (nc1 > 65535u) ? 65535u : nc1;
            if (s.cnt1 > s.cnt0) {
                const int32_t tt = s.tok0; s.tok0 = s.tok1; s.tok1 = tt;
                const uint32_t tc = s.cnt0; s.cnt0 = s.cnt1; s.cnt1 = tc;
            }
        } else if (s.tok1 < 0) {
            s.tok1 = next_tok;
            s.cnt1 = weight;
            if (s.cnt1 > s.cnt0) {
                const int32_t tt = s.tok0; s.tok0 = s.tok1; s.tok1 = tt;
                const uint32_t tc = s.cnt0; s.cnt0 = s.cnt1; s.cnt1 = tc;
            }
        } else {
            if (s.cnt1 <= weight) {
                s.tok1 = next_tok;
                s.cnt1 = weight;
                if (s.cnt1 > s.cnt0) {
                    const int32_t tt = s.tok0; s.tok0 = s.tok1; s.tok1 = tt;
                    const uint32_t tc = s.cnt0; s.cnt0 = s.cnt1; s.cnt1 = tc;
                }
            } else {
                s.cnt1 -= 1u;
            }
        }
        return;
    }
    int dst = (set_ptr[0].tag == 0ull) ? 0
            : ((set_ptr[1].tag == 0ull) ? 1
               : ((set_ptr[0].last_pos <= set_ptr[1].last_pos) ? 0 : 1));
    SessionTageSlot& s = set_ptr[dst];
    s.tag = tag; s.tok0 = next_tok; s.tok1 = -1;
    s.cnt0 = weight; s.cnt1 = 0u; s.total_cnt = weight; s.last_pos = seq_pos;
}

__host__ __device__ __forceinline__ int tage_probe_longest(
    const SessionTageSlot* __restrict__ tables,
    int32_t t1, int32_t t2, int32_t t3, int32_t t4,
    float scale, int min_l,
    int32_t& out_tok0, int32_t& out_tok1,
    double& out_w0, double& out_w1, float& out_lam_eff
) {
    out_tok0 = -1; out_tok1 = -1; out_w0 = 0.0; out_w1 = 0.0; out_lam_eff = 0.0f;
    if (!tables || scale <= 0.0f || t1 < 0) return 0;
    const int eff_min = (min_l < 2) ? 2 : ((min_l > 5) ? 5 : min_l);

    #pragma unroll
    for (int L = 5; L >= 2; --L) {
        if (L < eff_min) break;
        if (L >= 3 && t2 < 0) continue;
        if (L >= 4 && t3 < 0) continue;
        if (L >= 5 && t4 < 0) continue;
        const int tbl = L - 2;
        uint64_t tg = 0ull; uint32_t st = 0u;
        tage_compute_key(tbl, t1, t2, t3, t4, tg, st);
        const SessionTageSlot* sp = tables + (static_cast<size_t>(tbl) * ENG_TAGE_SETS + st) * ENG_TAGE_WAYS;
        const SessionTageSlot* hit = nullptr;
        if (sp[0].tag == tg) hit = &sp[0];
        else if (sp[1].tag == tg) hit = &sp[1];
        if (!hit || hit->tok0 < 0) continue;

        const uint32_t min_cnt = (L >= 4) ? 1u : ((L == 3) ? 2u : 4u);
        if (hit->cnt0 < min_cnt) continue;

        const float c0 = static_cast<float>(hit->cnt0);
        const float c1 = (hit->tok1 >= 0) ? static_cast<float>(hit->cnt1) : 0.0f;
        const float ct = static_cast<float>(hit->total_cnt);
        float lam = 0.0f;
        if (L == 5)      lam = fminf(0.90f, scale * (0.88f * c0 / (c0 + 0.25f)));
        else if (L == 4) lam = fminf(0.82f, scale * (0.78f * c0 / (c0 + 0.50f)));
        else if (L == 3) lam = fminf(0.55f, scale * (0.55f * c0 / (c0 + 2.00f)));
        else             lam = fminf(0.25f, scale * (0.25f * c0 / (c0 + 6.00f)));

        const float c01 = fmaxf(1.0f, c0 + c1);
        const float p0 = c0 / c01;
        const float p1 = (hit->tok1 >= 0 && c1 > 0.0f) ? (c1 / c01) : 0.0f;
        const float purity = c0 / fmaxf(c01, ct);
        const float lam_eff = fminf(0.95f, fmaxf(0.0f, lam * (0.5f + 0.5f * purity)));
        if (lam_eff <= 0.0f) continue;

        out_tok0 = hit->tok0;
        out_tok1 = (hit->tok1 >= 0 && p1 > 0.0f) ? hit->tok1 : -1;
        out_w0 = static_cast<double>(lam_eff) * static_cast<double>(p0);
        out_w1 = static_cast<double>(lam_eff) * static_cast<double>(p1);
        out_lam_eff = lam_eff;
        return L;
    }
    return 0;
}

__host__ __device__ __forceinline__ void tage_mix_into_top32(
    int32_t* ids, double* probs, int& q_len,
    float lam_eff, int32_t tok0, double w0, int32_t tok1, double w1
) {
    const double keep_scale = 1.0 - static_cast<double>(lam_eff);
    for (int i = 0; i < q_len; ++i) probs[i] *= keep_scale;
    for (int j = 0; j < 2; ++j) {
        const int32_t tj = (j == 0) ? tok0 : tok1;
        const double  wj = (j == 0) ? w0   : w1;
        if (tj < 0 || tj >= Q4Plan::VOCAB_SIZE || wj <= 0.0) continue;
        int found = -1;
        for (int i = 0; i < q_len; ++i) if (ids[i] == tj) { found = i; break; }
        if (found >= 0) {
            probs[found] += wj;
        } else if (q_len < 32) {
            ids[q_len] = tj; probs[q_len] = wj; q_len++;
        } else {
            int min_i = 0; double min_p = probs[0];
            for (int i = 1; i < 32; ++i) if (probs[i] < min_p) { min_p = probs[i]; min_i = i; }
            if (wj > min_p) { ids[min_i] = tj; probs[min_i] = wj; }
        }
    }
    double z = 0.0;
    for (int i = 0; i < q_len; ++i) z += probs[i];
    if (z > 0.0) {
        const double inv_z = 1.0 / z;
        for (int i = 0; i < q_len; ++i) probs[i] *= inv_z;
    }
    for (int i = 1; i < q_len; ++i) {
        const double kp = probs[i]; const int32_t ki = ids[i];
        int j = i - 1;
        while (j >= 0 && probs[j] < kp) { probs[j + 1] = probs[j]; ids[j + 1] = ids[j]; --j; }
        probs[j + 1] = kp; ids[j + 1] = ki;
    }
}

__global__ void session_tage_ingest_k(
    SessionTageSlot* __restrict__ tables,
    const int32_t* __restrict__ toks,
    int n_toks, int start_idx, uint32_t seq_pos_base, uint32_t bonus_weight_last
) {
    const int tbl    = blockIdx.x >> 4; // 0..3
    const int stripe = blockIdx.x & 15; // 0..15
    const int tid    = threadIdx.x;     // 0..127
    const int min_i  = max(start_idx, tbl + 1);
    if (tbl >= ENG_TAGE_TABLES || min_i >= n_toks) return;

    SessionTageSlot* my_tbl = tables + static_cast<size_t>(tbl) * ENG_TAGE_SETS * ENG_TAGE_WAYS;
    __shared__ int32_t  s_tok[132];
    __shared__ uint64_t s_tag[128];
    __shared__ int32_t  s_set[128];
    __shared__ int32_t  s_ntok[128];
    __shared__ int8_t   s_owner[128];

    for (int base = min_i; base < n_toks; base += 128) {
        const int n_tile = min(128, n_toks - base);
        if (tid < 4) {
            const int gi = base - 4 + tid;
            s_tok[tid] = (gi >= 0 && gi < n_toks) ? toks[gi] : -1;
        }
        if (tid < n_tile) s_tok[4 + tid] = toks[base + tid];
        __syncthreads();

        if (tid < n_tile) {
            const int32_t nt = s_tok[4 + tid];
            const int32_t t1 = s_tok[3 + tid];
            const int32_t t2 = s_tok[2 + tid];
            const int32_t t3 = s_tok[1 + tid];
            const int32_t t4 = s_tok[0 + tid];
            bool ok = (nt >= 0 && nt < Q4Plan::VOCAB_SIZE && t1 >= 0);
            if (tbl >= 1) ok = ok && (t2 >= 0);
            if (tbl >= 2) ok = ok && (t3 >= 0);
            if (tbl >= 3) ok = ok && (t4 >= 0);
            if (ok) {
                uint64_t tg = 0ull; uint32_t st = 0u;
                tage_compute_key(tbl, t1, t2, t3, t4, tg, st);
                if (static_cast<int>(st & 15u) == stripe) {
                    s_tag[tid] = tg; s_set[tid] = static_cast<int32_t>(st);
                    s_ntok[tid] = nt; s_owner[tid] = static_cast<int8_t>((st >> 4) & 127u);
                } else {
                    s_owner[tid] = -1;
                }
            } else {
                s_owner[tid] = -1;
            }
        } else {
            s_owner[tid] = -1;
        }
        __syncthreads();

        for (int j = 0; j < n_tile; ++j) {
            if (static_cast<int>(s_owner[j]) == tid) {
                const int gi = base + j;
                const uint32_t w = (bonus_weight_last > 1u && gi == n_toks - 1) ? bonus_weight_last : 1u;
                tage_update_set(my_tbl + static_cast<size_t>(s_set[j]) * ENG_TAGE_WAYS,
                                s_tag[j], s_ntok[j], w, seq_pos_base + static_cast<uint32_t>(gi));
            }
        }
        __syncthreads();
    }
}

__global__ void session_tage_step_update_and_probe_k(
    SessionTageSlot* __restrict__ tables,
    const VerifyStepMeta* __restrict__ d_vmeta,
    int32_t* __restrict__ d_verify_out,
    const int32_t* __restrict__ d_pos_base,
    float tage_scale, int tage_min_l
) {
    const int tbl = threadIdx.x; // 0..3
    __shared__ int32_t s_seq[ENG_MAX_SPEC_M + 6];
    __shared__ int32_t s_n_pre;
    __shared__ int32_t s_n_tot;
    __shared__ uint32_t s_pos_b;

    if (tbl == 0) {
        int n_pre = d_vmeta->hist_tail_len;
        if (n_pre < 0) n_pre = 0;
        if (n_pre > 4) n_pre = 4;
        for (int i = 0; i < n_pre; ++i) s_seq[i] = d_vmeta->hist_tail4[4 - n_pre + i];
        int n_acc = d_verify_out[0];
        if (n_acc < 0) n_acc = 0;
        if (n_acc > ENG_MAX_SPEC_M - 1) n_acc = ENG_MAX_SPEC_M - 1;
        for (int i = 0; i < n_acc; ++i) s_seq[n_pre + i] = d_verify_out[3 + i];
        s_seq[n_pre + n_acc] = d_verify_out[1];
        s_n_pre = n_pre;
        s_n_tot = n_pre + n_acc + 1;
        const int pb = *d_pos_base;
        s_pos_b = static_cast<uint32_t>(pb > 0 ? pb : 0);
    }
    __syncthreads();

    if (tbl < ENG_TAGE_TABLES) {
        const int n_pre = s_n_pre;
        const int n_tot = s_n_tot;
        SessionTageSlot* my_tbl = tables + static_cast<size_t>(tbl) * ENG_TAGE_SETS * ENG_TAGE_WAYS;
        const int start_i = max(n_pre, tbl + 1);
        for (int i = start_i; i < n_tot; ++i) {
            const int32_t nt = s_seq[i];
            const int32_t t1 = s_seq[i - 1];
            const int32_t t2 = (i >= 2) ? s_seq[i - 2] : -1;
            const int32_t t3 = (i >= 3) ? s_seq[i - 3] : -1;
            const int32_t t4 = (i >= 4) ? s_seq[i - 4] : -1;
            if (nt < 0 || nt >= Q4Plan::VOCAB_SIZE || t1 < 0) continue;
            if ((tbl >= 1 && t2 < 0) || (tbl >= 2 && t3 < 0) || (tbl >= 3 && t4 < 0)) continue;
            uint64_t tg = 0ull; uint32_t st = 0u;
            tage_compute_key(tbl, t1, t2, t3, t4, tg, st);
            const uint32_t w = (i == n_tot - 1) ? 2u : 1u;
            tage_update_set(my_tbl + static_cast<size_t>(st) * ENG_TAGE_WAYS,
                            tg, nt, w, s_pos_b + static_cast<uint32_t>(i - n_pre + 1));
        }
    }
}

//   - d_tok_reach[t] = exp(path_log_prob[t]) for PW-ecap!
// Grid: (1), Block: 32 (ALL arrays in __shared__ -> 0 B PTX spills!)
__global__ void ubtree_build_tree_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ cand_ids,          // [K_depth, 16]
    const float*   __restrict__ edge_lprobs,       // [K_depth, 16, 16]
    int K_depth, int K_cand, int M_budget, float depth_bonus,
    int32_t* __restrict__ d_draft_toks,            // [M_budget - 1]
    int32_t* __restrict__ d_tree_parent,           // [ENG_MAX_SPEC_M]
    int32_t* __restrict__ d_tree_depth,            // [ENG_MAX_SPEC_M]
    uint64_t* __restrict__ d_tree_anc_mask,        // [ENG_MAX_SPEC_M]
    int32_t* __restrict__ d_tree_fork_slot,        // [ENG_MAX_SPEC_M]
    int32_t* __restrict__ d_tree_is_branch,        // [ENG_MAX_SPEC_M]
    float*   __restrict__ d_tok_reach,             // [ENG_MAX_SPEC_M]
    float*   __restrict__ d_dr_top1_probs,         // [ENG_MAX_SPEC_M] (nullable)
    int32_t* __restrict__ d_q_ids,                 // [ENG_MAX_SPEC_M, 32] (nullable)
    double*  __restrict__ d_q_probs,               // [ENG_MAX_SPEC_M, 32] (nullable)
    int32_t* __restrict__ d_q_lens,                // [ENG_MAX_SPEC_M] (nullable)
    const SessionTageSlot* __restrict__ d_tage_tbl = nullptr,
    float tage_scale = 0.0f, int tage_min_l = 3
) {
    if (threadIdx.x != 0) return;
    const int M = min(ENG_MAX_SPEC_M, max(2, M_budget));
    const int32_t anchor = d_meta->bonus_tok;

    __shared__ int32_t  s_tok[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_par[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_dep[ENG_MAX_SPEC_M];
    __shared__ float    s_sc[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_cidx[ENG_MAX_SPEC_M];
    __shared__ uint32_t s_used[ENG_MAX_SPEC_M];
    __shared__ float    s_rbest[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_rcand[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_act[ENG_MAX_SPEC_M];

    // DFS reorder scratch in SMEM (0 B local spills!)
    __shared__ int8_t   s_first_ch[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_next_sib[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_nch[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_old2new[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_new2old[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_stk[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_fdep[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_isbr[ENG_MAX_SPEC_M];
    __shared__ uint64_t s_amask[ENG_MAX_SPEC_M];
    __shared__ int8_t   s_ch_tmp[ENG_MAX_SPEC_M];

    auto refresh_node_best = [&](int u) {
        const int dep = s_dep[u];
        const int cidx = s_cidx[u];
        if (dep >= K_depth || cidx < 0) {
            s_act[u] = 0;
            s_rbest[u] = -1e30f;
            s_rcand[u] = 0;
            return;
        }
        const float* row = edge_lprobs + (dep * K_cand + cidx) * K_cand;
        const float base_p = s_sc[u] + depth_bonus * static_cast<float>(dep + 1);
        const uint32_t um = s_used[u];
        float best_v = -1e38f;
        int best_k = -1;
        for (int k = 0; k < K_cand; ++k) {
            if (um & (1u << k)) continue;
            float pr = base_p + row[k];
            if (best_k < 0 || pr > best_v) {
                best_v = pr;
                best_k = k;
            }
        }
        if (best_k >= 0) {
            s_act[u] = 1;
            s_rbest[u] = best_v;
            s_rcand[u] = best_k;
        } else {
            s_act[u] = 0;
            s_rbest[u] = -1e30f;
            s_rcand[u] = 0;
        }
    };

    // Initialize root node 0
    s_tok[0] = anchor;
    s_par[0] = -1;
    s_dep[0] = 0;
    s_sc[0] = 0.0f;
    s_cidx[0] = 0;
    s_used[0] = 0u;
    refresh_node_best(0);
    int n_nodes = 1;

    auto expand_bf_until = [&](int target_n) {
        while (n_nodes < target_n) {
            int best_u = -1;
            float best_p = -1e38f;
            for (int u = 0; u < n_nodes; ++u) {
                if (!s_act[u]) continue;
                if (best_u < 0 || s_rbest[u] > best_p) {
                    best_p = s_rbest[u];
                    best_u = u;
                }
            }
            if (best_u < 0) break;
            const int cand = s_rcand[best_u];
            const int pdep = s_dep[best_u];
            const int pcidx = s_cidx[best_u];
            const float edge = edge_lprobs[(pdep * K_cand + pcidx) * K_cand + cand];
            const int32_t tok = cand_ids[pdep * K_cand + cand];

            s_used[best_u] |= (1u << cand);
            refresh_node_best(best_u);

            const int nid = n_nodes++;
            s_tok[nid] = tok;
            s_par[nid] = best_u;
            s_dep[nid] = pdep + 1;
            s_sc[nid] = s_sc[best_u] + edge;
            s_cidx[nid] = cand;
            s_used[nid] = 0u;
            refresh_node_best(nid);
        }
    };

    // Stage 2C: Probe Session-TAGE (L=2..5) for up to 6-token continuation from (anchor, prev2, prev3, prev4)
    __shared__ int32_t s_tage_toks[8];
    int tage_n = 0;
    if (d_tage_tbl && tage_scale > 0.0f) {
        int32_t t1 = anchor;
        int32_t t2 = d_meta->prev2_tok;
        int32_t t3 = d_meta->prev3_tok;
        int32_t t4 = d_meta->prev4_tok;
        const int max_tage = min(K_depth, 6);
        for (int s = 0; s < max_tage; ++s) {
            int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
            int hit_l = tage_probe_longest(d_tage_tbl, t1, t2, t3, t4, tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam);
            if (hit_l < tage_min_l || mt0 < 0 || mt0 >= Q4Plan::VOCAB_SIZE || mlam < 0.25f) break;
            s_tage_toks[tage_n++] = mt0;
            t4 = t3; t3 = t2; t2 = t1; t1 = mt0;
        }
    }

    auto graft_chain = [&](const int32_t* chain, int clen, float default_lp) {
        int cur = 0;
        for (int s = 0; s < clen && s_dep[cur] < K_depth; ++s) {
            const int32_t st = chain[s];
            if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
            int found = -1;
            for (int u = 1; u < n_nodes; ++u) {
                if (s_par[u] == cur && s_tok[u] == st) { found = u; break; }
            }
            if (found >= 0) {
                cur = found;
                continue;
            }
            if (n_nodes >= M) break;
            const int cdep = s_dep[cur];
            int match_k = -1;
            for (int k = 0; k < K_cand; ++k) {
                if (cand_ids[cdep * K_cand + k] == st) { match_k = k; break; }
            }
            float edge_lp = default_lp;
            if (match_k >= 0 && s_cidx[cur] >= 0) {
                edge_lp = fmaxf(-0.40f, edge_lprobs[(cdep * K_cand + s_cidx[cur]) * K_cand + match_k]);
                s_used[cur] |= (1u << match_k);
                refresh_node_best(cur);
            }
            const int nid = n_nodes++;
            s_tok[nid] = st;
            s_par[nid] = cur;
            s_dep[nid] = cdep + 1;
            s_sc[nid] = s_sc[cur] + edge_lp;
            s_cidx[nid] = match_k;
            s_used[nid] = 0u;
            refresh_node_best(nid);
            cur = nid;
        }
    };

    const int sam_n = min(d_meta->sam_graft_len, min(K_depth, max(0, M - 2)));
    const int tot_graft = sam_n + tage_n;
    if (tot_graft > 0) {
        // Zero-Downside DT-Fork Reservation: keep >= min(M, 8) slots for Best-First DFlash2 spine + forks,
        // merge shared prefixes with Dual-SAM & Session-TAGE, and return ALL unused slots to Best-First!
        const int max_res = max(0, M - min(M, 8));
        const int eff_res = (sam_n >= 4) ? min(tot_graft, max(max_res, min(sam_n, max(0, M - 6)))) : min(tot_graft, max_res);
        expand_bf_until(M - eff_res);
        if (sam_n > 0)  graft_chain(d_meta->sam_graft_toks, sam_n, -0.22f);
        if (tage_n > 0) graft_chain(s_tage_toks, tage_n, -0.28f);
        expand_bf_until(M);
    } else {
        expand_bf_until(M);
    }

    // Build per-parent child lists (ordered by descending path score; selection order breaks ties)
    for (int i = 0; i < n_nodes; ++i) {
        s_first_ch[i] = -1;
        s_next_sib[i] = -1;
        s_nch[i] = 0;
    }
    for (int u = 0; u < n_nodes; ++u) {
        int nc = 0;
        for (int c = u + 1; c < n_nodes; ++c) {
            if (s_par[c] == u) s_ch_tmp[nc++] = static_cast<int8_t>(c);
        }
        // Insertion sort children by descending s_sc[c] (stable on selection order)
        for (int i = 1; i < nc; ++i) {
            int8_t key = s_ch_tmp[i];
            float ksc = s_sc[key];
            int j = i - 1;
            while (j >= 0 && s_sc[s_ch_tmp[j]] < ksc) {
                s_ch_tmp[j + 1] = s_ch_tmp[j];
                j--;
            }
            s_ch_tmp[j + 1] = key;
        }
        s_nch[u] = static_cast<int8_t>(nc);
        for (int i = nc - 1; i >= 0; --i) {
            int c = s_ch_tmp[i];
            s_next_sib[c] = s_first_ch[u];
            s_first_ch[u] = static_cast<int8_t>(c);
        }
    }

    // Iterative DFS pre-order traversal -> guarantees parent < child, first_child == u+1, fork_depth <= 6 < 8!
    int sp = 0;
    s_stk[sp++] = 0;
    int dfs_n = 0;
    while (sp > 0) {
        int u = s_stk[--sp];
        s_old2new[u] = static_cast<int8_t>(dfs_n);
        s_new2old[dfs_n] = static_cast<int8_t>(u);
        dfs_n++;
        // Push children in reverse order so highest-score child is popped first!
        int nc = 0;
        for (int c = s_first_ch[u]; c >= 0; c = s_next_sib[c]) s_ch_tmp[nc++] = static_cast<int8_t>(c);
        for (int i = nc - 1; i >= 0; --i) s_stk[sp++] = s_ch_tmp[i];
    }

    // Emit final tree metadata + exact d_tok_reach[t] + 1-hot d_q_* (0-TV multi-child verification!)
    for (int t = 0; t < dfs_n; ++t) {
        const int old_u = s_new2old[t];
        const int old_p = s_par[old_u];
        const int new_p = (old_p >= 0) ? static_cast<int>(s_old2new[old_p]) : -1;
        const int dep   = s_dep[old_u];
        const int nch   = s_nch[old_u];
        const int fdep  = (new_p >= 0) ? (static_cast<int>(s_fdep[new_p]) + (s_nch[s_new2old[new_p]] >= 2 ? 1 : 0)) : 0;
        s_fdep[t] = static_cast<int8_t>(fdep);
        const int fslot = (nch >= 2 && fdep < 8) ? fdep : -1;
        const uint64_t amask = (new_p >= 0) ? (s_amask[new_p] | (1ULL << t)) : 1ULL;
        s_amask[t] = amask;
        const int is_br = (t == 0) ? 0 : ((new_p == t - 1 && s_isbr[new_p] == 0) ? 0 : 1);
        s_isbr[t] = static_cast<int8_t>(is_br);

        d_tree_parent[t]    = new_p;
        d_tree_depth[t]     = dep;
        d_tree_anc_mask[t]  = amask;
        d_tree_fork_slot[t] = fslot;
        d_tree_is_branch[t] = is_br;
        d_tok_reach[t]      = (t == 0) ? 1.0f : fminf(1.0f, fmaxf(1e-4f, expf(s_sc[old_u])));

        if (t > 0) {
            const int32_t tok = s_tok[old_u];
            d_draft_toks[t - 1] = tok;
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[(t - 1) * 32 + 0] = tok;
                d_q_probs[(t - 1) * 32 + 0] = 1.0;
                d_q_lens[t - 1] = 1;
            }
        }
    }
    for (int t = dfs_n; t < ENG_MAX_SPEC_M; ++t) {
        d_tree_parent[t] = t - 1;
        d_tree_depth[t] = t;
        d_tree_anc_mask[t] = (t >= 63) ? ~0ULL : ((1ULL << (t + 1)) - 1ULL);
        d_tree_fork_slot[t] = -1;
        d_tree_is_branch[t] = 0;
        d_tok_reach[t] = 0.0f;
    }
    if (d_dr_top1_probs) {
        for (int d = 0; d < K_depth && d < ENG_MAX_SPEC_M; ++d) {
            const float* row = edge_lprobs + (d * K_cand + 0) * K_cand;
            float mx = -1e30f;
            for (int k = 0; k < K_cand; ++k) mx = fmaxf(mx, row[k]);
            d_dr_top1_probs[d] = fminf(1.0f, fmaxf(1e-4f, expf(mx)));
        }
    }
}

// ============================================================================
// v16 Upgrade 1 (Exact Full-sub_vocab): Persistent 48-CTA On-GPU DSpark-UBTree Builder
//   ZERO unary pruning! At EVERY expanded node u, ALL n_ctas (<=48) CTAs scan ALL 16K/32K
//   sub_vocab rows with EXACT INT8 DP4A Markov v4 + 62-bit 4-Head Engram (bit-identical to
//   dspark_markov_v4_persistent_k!) + EXACT full-sub_vocab log-sum-exp!
//   - Guarantees 100.000% bit-identical greedy spine to linear V16_LIN_K15 + strictly higher
//     expected tree acceptance via calibrated high-probability forks!
//   - Dual-SAM grafting (mlen >= 3, incl. OOV SAM tokens expanding full Markov+Engram children!)
//   - fork_slot < 8 guard for ALL M <= 24 + optional Adaptive M=8 vs M_budget in BF selection order!

// Stage 3A: Stochastic-Primary DT-Fork Builder for DFlash2 (Fixes 1-Hot UBTree-12 + Spine Hijacking!)
//   - Primary Spine S_0 (nodes 0..spine_len, is_branch=0): 100% pure neural DFlash2 stochastic chain
//     with FULL 16-entry q_ids/q_probs/q_lens=16 (T>0) and exact d_meta->seed (NEVER baked into CUDA graph!).
//   - Dual-SAM and Session-TAGE NEVER mutate Spine S_0! When active (and anti-loop lock == 0), they ONLY
//     attach as lossless secondary forks (is_branch=1, q_lens=1) verified strictly against residual w_res=max(0,p-q_0)
//     with Car #2 locked out via --tree-car2-primary-only!
//   - Remaining budget M - 1 - spine_len filled with highest-value neural runner-up forks from edge_lprobs!
//   - Strict topological ordering: spine [0..spine_len] ALWAYS precedes branches [spine_len+1..M-1], so
//     parent[t] < t AND s_children[0] of every spine node is guaranteed to be its primary spine child!
__global__ void dflash2_dtfork_build_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ cand_ids,          // [K_depth, 16]
    const float*   __restrict__ edge_lprobs,       // [K_depth, 16, 16]
    int K_depth, int K_cand, int M_budget, float temperature, uint64_t fallback_seed,
    int32_t*  __restrict__ d_draft_toks,           // [M - 1]
    int32_t*  __restrict__ d_tree_parent,          // [M]
    int32_t*  __restrict__ d_tree_depth,           // [M]
    uint64_t* __restrict__ d_tree_anc_mask,        // [M]
    int32_t*  __restrict__ d_tree_fork_slot,       // [M]
    int32_t*  __restrict__ d_tree_is_branch,       // [M]
    float*    __restrict__ d_tok_reach,            // [M]
    float*    __restrict__ d_dr_top1_probs,        // [K_depth] (nullable)
    int32_t*  __restrict__ d_q_ids,                // [M - 1, 32]
    double*   __restrict__ d_q_probs,              // [M - 1, 32]
    int32_t*  __restrict__ d_q_lens,               // [M - 1]
    const SessionTageSlot* __restrict__ d_tage_tbl = nullptr,
    float tage_scale = 0.0f, int tage_min_l = 3
) {
    if (threadIdx.x != 0) return;
    const int M = min(ENG_MAX_SPEC_M, max(2, M_budget));
    const int spine_len = min(K_depth, M - 1);
    const uint64_t seed = d_meta ? d_meta->seed : fallback_seed;
    const uint64_t sidx = d_meta ? d_meta->step_idx : 0ull;
    const int32_t anchor = d_meta ? d_meta->bonus_tok : 0;

    __shared__ int32_t  s_tok[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_par[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_dep[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_cidx[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_isbr[ENG_MAX_SPEC_M];
    __shared__ float    s_reach[ENG_MAX_SPEC_M];
    __shared__ uint32_t s_used[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_nch[ENG_MAX_SPEC_M];
    __shared__ uint64_t s_amask[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_fdep[ENG_MAX_SPEC_M];
    __shared__ double   s_qprb[16];

    // 1. Node 0 = anchor root
    s_tok[0] = anchor;
    s_par[0] = -1;
    s_dep[0] = 0;
    s_cidx[0] = 0;
    s_isbr[0] = 0;
    s_reach[0] = 1.0f;
    s_used[0] = 0u;
    s_nch[0] = 0;

    // 2. Pure Neural Stochastic Primary Spine S_0 (nodes 1..spine_len, is_branch=0, FULL 16-entry q_probs!)
    int prev_cidx = 0;
    float r_acc = 1.0f;
    for (int d = 0; d < spine_len; ++d) {
        const float* row = edge_lprobs + (d * K_cand + prev_cidx) * K_cand;
        int best_k = 0;
        float best_lp = row[0];
        for (int k = 1; k < K_cand; ++k) {
            if (row[k] > best_lp) { best_lp = row[k]; best_k = k; }
        }
        int pick_k = best_k;
        float pick_p = fminf(1.0f, fmaxf(1e-4f, expf(best_lp)));

        if (temperature > 0.0f) {
            double z = 0.0;
            for (int k = 0; k < K_cand; ++k) {
                s_qprb[k] = exp(static_cast<double>(row[k]));
                z += s_qprb[k];
            }
            const double inv_z = (z > 0.0) ? (1.0 / z) : (1.0 / static_cast<double>(K_cand));
            for (int k = 0; k < K_cand; ++k) s_qprb[k] *= inv_z;

            if (d_q_ids && d_q_probs && d_q_lens) {
                for (int k = 0; k < K_cand; ++k) {
                    d_q_ids[d * 32 + k] = cand_ids[d * K_cand + k];
                    d_q_probs[d * 32 + k] = s_qprb[k];
                }
                d_q_lens[d] = K_cand;
            }
            const double u = q4_rng_u01_f64(seed, sidx, Q4_RNG_DRAFT, static_cast<uint32_t>(d));
            double cum = 0.0;
            pick_k = K_cand - 1;
            for (int k = 0; k < K_cand; ++k) {
                cum += s_qprb[k];
                if (u <= cum) { pick_k = k; break; }
            }
            pick_p = fminf(1.0f, fmaxf(1e-4f, static_cast<float>(s_qprb[pick_k])));
        } else {
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[d * 32 + 0] = cand_ids[d * K_cand + pick_k];
                d_q_probs[d * 32 + 0] = 1.0;
                d_q_lens[d] = 1;
            }
        }

        const int nid = d + 1;
        const int par = d;
        const int32_t tok = cand_ids[d * K_cand + pick_k];
        r_acc *= pick_p;
        s_tok[nid] = tok;
        s_par[nid] = par;
        s_dep[nid] = d + 1;
        s_cidx[nid] = pick_k;
        s_isbr[nid] = 0;
        s_reach[nid] = fmaxf(1e-4f, r_acc);
        s_used[nid] = 0u;
        s_nch[nid] = 0;
        s_used[par] |= (1u << pick_k);
        s_nch[par]++;
        if (d_dr_top1_probs) d_dr_top1_probs[d] = pick_p;
        prev_cidx = pick_k;
    }

    int n_nodes = 1 + spine_len;

    auto add_branch_node = [&](int par, int32_t tok, int cidx, float reach_val) -> int {
        if (n_nodes >= M || par < 0 || par >= n_nodes) return -1;
        const int cdep = s_dep[par];
        if (cdep >= K_depth) return -1;
        // Deduplicate against existing children of par
        for (int u = par + 1; u < n_nodes; ++u) {
            if (s_par[u] == par && s_tok[u] == tok) return u;
        }
        if (cidx >= 0 && cidx < K_cand) s_used[par] |= (1u << cidx);
        const int nid = n_nodes++;
        s_tok[nid] = tok;
        s_par[nid] = par;
        s_dep[nid] = cdep + 1;
        s_cidx[nid] = cidx;
        s_isbr[nid] = 1;
        s_reach[nid] = fminf(1.0f, fmaxf(1e-4f, reach_val));
        s_used[nid] = 0u;
        s_nch[nid] = 0;
        s_nch[par]++;
        if (d_q_ids && d_q_probs && d_q_lens) {
            d_q_ids[(nid - 1) * 32 + 0] = tok;
            d_q_probs[(nid - 1) * 32 + 0] = 1.0;
            d_q_lens[nid - 1] = 1;
        }
        return nid;
    };

    // 3a. Lossless Dual-SAM Secondary Branch (NEVER mutates Spine S_0! Attaches at first divergence d in 0..2)
    if (d_meta && d_meta->sam_graft_len >= 1 && n_nodes < M) {
        const int gl = min(d_meta->sam_graft_len, min(K_depth, 8));
        int div_d = -1;
        for (int d = 0; d < min(gl, 3) && d < spine_len; ++d) {
            const int32_t st = d_meta->sam_graft_toks[d];
            if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
            if (st != s_tok[d + 1]) { div_d = d; break; }
        }
        if (div_d >= 0) {
            int cur = div_d; // spine node at depth div_d
            float br_r = s_reach[cur] * 0.50f;
            const int max_sam_nodes = min(M - n_nodes, min(4, gl - div_d));
            for (int j = 0; j < max_sam_nodes; ++j) {
                const int32_t st = d_meta->sam_graft_toks[div_d + j];
                if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
                const int dep = s_dep[cur];
                int mk = -1;
                for (int k = 0; k < K_cand; ++k) if (cand_ids[dep * K_cand + k] == st) { mk = k; break; }
                int nxt = add_branch_node(cur, st, mk, br_r);
                if (nxt < 0) break;
                cur = nxt;
                br_r *= 0.75f;
            }
        }
    }

    // 3b. Lossless Session-TAGE Secondary Branch at d=0 (and d=1 if budget remains; NEVER mutates Spine S_0!)
    if (d_tage_tbl && tage_scale > 0.0f && d_meta && n_nodes < M) {
        const int32_t btok = anchor;
        const int32_t p2_i = d_meta->prev2_tok;
        const int32_t p3_i = d_meta->prev3_tok;
        const int32_t p4_i = d_meta->prev4_tok;
        for (int f = 0; f < 2 && f < spine_len && n_nodes < M; ++f) {
            int32_t t1 = (f == 0) ? btok : s_tok[1];
            int32_t t2 = (f == 0) ? p2_i : btok;
            int32_t t3 = (f == 0) ? p3_i : p2_i;
            int32_t t4 = (f == 0) ? p4_i : p3_i;
            int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
            const int hit = tage_probe_longest(d_tage_tbl, t1, t2, t3, t4, tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam);
            if (hit >= tage_min_l && mt0 >= 0 && mt0 < Q4Plan::VOCAB_SIZE && mt0 != s_tok[f + 1] && mlam >= 0.25f) {
                int cur = f;
                float br_r = s_reach[cur] * fminf(0.60f, mlam);
                const int max_tg = min(M - n_nodes, 3);
                for (int j = 0; j < max_tg; ++j) {
                    const int dep = s_dep[cur];
                    if (dep >= K_depth) break;
                    int mk = -1;
                    for (int k = 0; k < K_cand; ++k) if (cand_ids[dep * K_cand + k] == mt0) { mk = k; break; }
                    int nxt = add_branch_node(cur, mt0, mk, br_r);
                    if (nxt < 0) break;
                    t4 = t3; t3 = t2; t2 = t1; t1 = mt0;
                    cur = nxt;
                    br_r *= 0.75f;
                    int32_t nmt0 = -1, nmt1 = -1; double nmw0 = 0.0, nmw1 = 0.0; float nmlam = 0.0f;
                    int nhit = tage_probe_longest(d_tage_tbl, t1, t2, t3, t4, tage_scale, tage_min_l, nmt0, nmt1, nmw0, nmw1, nmlam);
                    if (nhit >= tage_min_l && nmt0 >= 0 && nmt0 < Q4Plan::VOCAB_SIZE && nmlam >= 0.25f) {
                        mt0 = nmt0;
                    } else if (mk >= 0 && dep + 1 < K_depth) {
                        // Continue with DFlash2 bigram argmax!
                        const float* nrow = edge_lprobs + ((dep + 1) * K_cand + mk) * K_cand;
                        int bk = 0; float blp = nrow[0];
                        for (int k = 1; k < K_cand; ++k) if (nrow[k] > blp) { blp = nrow[k]; bk = k; }
                        mt0 = cand_ids[(dep + 1) * K_cand + bk];
                    } else {
                        break;
                    }
                }
            }
        }
    }

    // 3c. Fill Remaining Slots with Highest-Value Lossless Neural Runner-Up Forks from edge_lprobs!
    while (n_nodes < M) {
        int best_u = -1;
        int best_k = -1;
        float best_val = -1.0f;
        for (int u = 0; u < n_nodes; ++u) {
            const int dep = s_dep[u];
            const int cidx = s_cidx[u];
            if (dep >= K_depth || cidx < 0) continue;
            // Limit new forks off spine to high-reach depths 0..4; allow extending existing branches freely
            if (s_isbr[u] == 0 && dep > 4) continue;
            const float* row = edge_lprobs + (dep * K_cand + cidx) * K_cand;
            const uint32_t um = s_used[u];
            for (int k = 0; k < K_cand; ++k) {
                if (um & (1u << k)) continue;
                const float val = s_reach[u] * expf(row[k]);
                if (val > best_val) { best_val = val; best_u = u; best_k = k; }
            }
        }
        if (best_u < 0 || best_k < 0) break;
        const int32_t tok = cand_ids[s_dep[best_u] * K_cand + best_k];
        int nid = add_branch_node(best_u, tok, best_k, best_val);
        if (nid < 0) break;
    }

    // 4. Emit Exact Topological Tree Metadata (Spine 0..spine_len ALWAYS first -> parent[t] < t & s_children[0] == spine!)
    for (int t = 0; t < n_nodes; ++t) {
        const int p = s_par[t];
        const int dep = s_dep[t];
        const int fdep = (p >= 0) ? (s_fdep[p] + (s_nch[p] >= 2 ? 1 : 0)) : 0;
        s_fdep[t] = fdep;
        const int fslot = (s_nch[t] >= 2 && fdep < 8) ? fdep : -1;
        const uint64_t amask = (p >= 0) ? (s_amask[p] | (1ULL << t)) : 1ULL;
        s_amask[t] = amask;

        d_tree_parent[t]    = p;
        d_tree_depth[t]     = dep;
        d_tree_anc_mask[t]  = amask;
        d_tree_fork_slot[t] = fslot;
        d_tree_is_branch[t] = s_isbr[t];
        d_tok_reach[t]      = s_reach[t];
        if (t > 0) d_draft_toks[t - 1] = s_tok[t];
    }
    for (int t = n_nodes; t < ENG_MAX_SPEC_M; ++t) {
        d_tree_parent[t]    = t - 1;
        d_tree_depth[t]     = t;
        d_tree_anc_mask[t]  = (t >= 63) ? ~0ULL : ((1ULL << (t + 1)) - 1ULL);
        d_tree_fork_slot[t] = -1;
        d_tree_is_branch[t] = 0;
        d_tok_reach[t]      = 0.0f;
    }
}

// Linear DFlash2 chain selector (used when --drafter <dflash2_dir> is run with --tree-mode none!)
// Follows CandidateSelector::select() verbatim + optional Stage 2C Session-TAGE probability-space mixture!
__global__ void dflash2_linear_select_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ cand_ids,          // [K_depth, 16]
    const float*   __restrict__ edge_lprobs,       // [K_depth, 16, 16]
    int K_depth, int K_cand, float temperature, uint64_t fallback_seed,
    int32_t* __restrict__ d_draft_toks,            // [K_depth]
    int32_t* __restrict__ d_q_ids,                 // [K_depth, 32]
    double*  __restrict__ d_q_probs,               // [K_depth, 32]
    int32_t* __restrict__ d_q_lens,                // [K_depth]
    float*   __restrict__ d_dr_top1_probs,         // [K_depth] (nullable)
    const SessionTageSlot* __restrict__ d_tage_tbl = nullptr,
    float tage_scale = 0.0f, int tage_min_l = 3
) {
    if (threadIdx.x != 0) return;
    int prev_cidx = 0;
    const uint64_t sidx = d_meta->step_idx;
    const uint64_t seed = d_meta ? d_meta->seed : fallback_seed;
    int32_t t1 = d_meta->bonus_tok;
    int32_t t2 = d_meta->prev2_tok;
    int32_t t3 = d_meta->prev3_tok;
    int32_t t4 = d_meta->prev4_tok;
    __shared__ int32_t s_qids[32];
    __shared__ double  s_qprb[32];

    for (int d = 0; d < K_depth; ++d) {
        const float* row = edge_lprobs + (d * K_cand + prev_cidx) * K_cand;
        int best_k = 0;
        float best_lp = row[0];
        for (int k = 1; k < K_cand; ++k) {
            if (row[k] > best_lp) { best_lp = row[k]; best_k = k; }
        }
        int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
        const int hit_l = (d_tage_tbl && tage_scale > 0.0f)
            ? tage_probe_longest(d_tage_tbl, t1, t2, t3, t4, tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam)
            : 0;

        int32_t chosen_tok = cand_ids[d * K_cand + best_k];
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(best_lp)));
        int pick_k = best_k;

        if (temperature > 0.0f) {
            double z = 0.0;
            for (int k = 0; k < K_cand; ++k) {
                s_qids[k] = cand_ids[d * K_cand + k];
                s_qprb[k] = exp(static_cast<double>(row[k]));
                z += s_qprb[k];
            }
            double inv_z = (z > 0.0) ? (1.0 / z) : (1.0 / static_cast<double>(K_cand));
            for (int k = 0; k < K_cand; ++k) s_qprb[k] *= inv_z;
            int ql = K_cand;
            if (hit_l >= tage_min_l && mlam > 0.0f) {
                tage_mix_into_top32(s_qids, s_qprb, ql, mlam, mt0, mw0, mt1, mw1);
                top1_p = fminf(1.0f, fmaxf(1e-4f, static_cast<float>(s_qprb[0])));
            }
            if (d_q_ids && d_q_probs && d_q_lens) {
                for (int k = 0; k < ql; ++k) {
                    d_q_ids[d * 32 + k] = s_qids[k];
                    d_q_probs[d * 32 + k] = s_qprb[k];
                }
                d_q_lens[d] = ql;
            }
            double u = q4_rng_u01_f64(seed, sidx, Q4_RNG_DRAFT, static_cast<uint32_t>(d));
            double cum = 0.0;
            int pick_q = ql - 1;
            for (int k = 0; k < ql; ++k) {
                cum += s_qprb[k];
                if (u <= cum) { pick_q = k; break; }
            }
            chosen_tok = s_qids[pick_q];
            pick_k = best_k;
            for (int k = 0; k < K_cand; ++k) if (cand_ids[d * K_cand + k] == chosen_tok) { pick_k = k; break; }
        } else {
            if (hit_l >= tage_min_l && mlam >= 0.45f && mt0 >= 0 && mt0 < Q4Plan::VOCAB_SIZE) {
                chosen_tok = mt0;
                top1_p = fmaxf(top1_p, mlam);
                for (int k = 0; k < K_cand; ++k) if (cand_ids[d * K_cand + k] == chosen_tok) { pick_k = k; break; }
            }
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[d * 32 + 0] = chosen_tok;
                d_q_probs[d * 32 + 0] = 1.0;
                d_q_lens[d] = 1;
            }
        }
        d_draft_toks[d] = chosen_tok;
        if (d_dr_top1_probs) d_dr_top1_probs[d] = top1_p;
        prev_cidx = pick_k;
        t4 = t3; t3 = t2; t2 = t1; t1 = chosen_tok;
    }
}


struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double> probs;

    double prob_of(int32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }

    int32_t sample_philox(uint64_t seed, uint64_t stream_id) const {
        if (ids.empty()) return 0;
        double u = philox_u01_f64(seed, stream_id, 0);
        double cum = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += probs[i];
            if (u <= cum) return ids[i];
        }
        return ids.back();
    }
};

// Build exact filtered FP64 distribution from candidate (val, id) pairs applying temperature, top_k, top_p!
static SparseDist build_filtered_dist(
    std::vector<std::pair<float, int32_t>>& cands,
    float temperature, int32_t top_k, float top_p
) {
    SparseDist d;
    if (cands.empty()) return d;
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    if (temperature <= 0.0f) {
        d.ids.push_back(cands[0].second);
        d.probs.push_back(1.0);
        return d;
    }

    int keep = static_cast<int>(cands.size());
    if (top_k > 0 && top_k < keep) keep = top_k;
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double max_v = static_cast<double>(cands[0].first);

    std::vector<double> ps(keep);
    double z = 0.0;
    for (int i = 0; i < keep; ++i) {
        ps[i] = std::exp((static_cast<double>(cands[i].first) - max_v) * inv_t);
        z += ps[i];
    }
    double inv_z = 1.0 / z;
    for (int i = 0; i < keep; ++i) ps[i] *= inv_z;

    // Nucleus (top_p) filter: keep smallest prefix whose cumulative prob >= top_p (always keep >= 1 token)
    int keep_p = keep;
    if (top_p < 1.0f && top_p > 0.0f) {
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += ps[i];
            if (cum >= static_cast<double>(top_p)) {
                keep_p = i + 1;
                break;
            }
        }
    }
    double z2 = 0.0;
    for (int i = 0; i < keep_p; ++i) z2 += ps[i];
    double inv_z2 = 1.0 / z2;
    d.ids.resize(keep_p);
    d.probs.resize(keep_p);
    for (int i = 0; i < keep_p; ++i) {
        d.ids[i] = cands[i].second;
        d.probs[i] = ps[i] * inv_z2;
    }
    return d;
}

static int32_t sample_residual_sparse(
    const SparseDist& p_t, const SparseDist& q_d, double p_prev,
    uint64_t seed, uint64_t stream_id
) {
    std::vector<double> w(p_t.ids.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < p_t.ids.size(); ++i) {
        double val = p_prev * p_t.probs[i] - q_d.prob_of(p_t.ids[i]);
        if (val > 0.0) { w[i] = val; sum += val; }
    }
    if (sum <= 1e-15) return p_t.sample_philox(seed, stream_id);
    double u = philox_u01_f64(seed, stream_id, 0) * sum;
    double cum = 0.0;
    for (size_t i = 0; i < p_t.ids.size(); ++i) {
        cum += w[i];
        if (u <= cum && w[i] > 0.0) return p_t.ids[i];
    }
    for (int i = static_cast<int>(p_t.ids.size()) - 1; i >= 0; --i) {
        if (w[i] > 0.0) return p_t.ids[i];
    }
    return p_t.ids[0];
}

// Exact Sun et al. (2024) Block Verification OR Leviathan et al. (2023) Standard Verification on SparseDist!
static void verify_sparse_block_or_standard(
    const std::vector<int32_t>& draft_toks,
    const std::vector<SparseDist>& q_draft,
    const std::vector<SparseDist>& p_target, // length K + 1
    RsmMode rsm, uint64_t seed, uint64_t step_idx,
    int& out_n_acc, int32_t& out_bonus_tok, float fly_tau = 0.0f
) {
    const int K = static_cast<int>(draft_toks.size());
    const double tau_tol = static_cast<double>(fly_tau);
    if (rsm == RsmMode::STANDARD) {
        int tau = 0;
        for (int s = 0; s < K; ++s) {
            double pt = p_target[s].prob_of(draft_toks[s]);
            double qd = q_draft[s].prob_of(draft_toks[s]);
            double u = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
            bool lenient = (tau_tol > 0.0 && pt > 0.0 && pt >= (1.0 - tau_tol) * qd);
            bool acc = lenient || ((pt > 0.0) && ((qd <= 0.0) || (u <= pt / qd)));
            if (acc) tau = s + 1; else break;
        }
        out_n_acc = tau;
        if (tau == K) out_bonus_tok = p_target[K].sample_philox(seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(K)));
        else out_bonus_tok = sample_residual_sparse(p_target[tau], q_draft[tau], 1.0, seed, q4_rng_stream_id(step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau)));
        return;
    }

    // Exact Sun et al. 2024 Block Verification (FP64, bit-identical math to fast_block_verify.cu!)
    double log_p[ENG_MAX_SPEC_M];
    double cur_lp = 0.0;
    for (int s = 0; s < K; ++s) {
        double pt = p_target[s].prob_of(draft_toks[s]);
        double qd = q_draft[s].prob_of(draft_toks[s]);
        if (pt <= 0.0) {
            cur_lp = -std::numeric_limits<double>::infinity();
        } else if (qd <= 0.0 || (tau_tol > 0.0 && pt >= (1.0 - tau_tol) * qd)) {
            if (cur_lp > -std::numeric_limits<double>::infinity()) cur_lp = 0.0;
        } else if (cur_lp > -std::numeric_limits<double>::infinity()) {
            cur_lp = std::min(cur_lp + (std::log(pt) - std::log(qd)), 0.0);
        }
        log_p[s] = cur_lp;
    }

    int tau = 0;
    bool decided = false;
    if (K > 0) {
        double p_last = (log_p[K - 1] > -std::numeric_limits<double>::infinity()) ? std::exp(log_p[K - 1]) : 0.0;
        double u_last = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(K - 1));
        if (u_last <= p_last) { tau = K; decided = true; }
    }
    if (!decided) {
        for (int s = K - 2; s >= 0; --s) {
            double lp = log_p[s];
            double p_s = (lp > -std::numeric_limits<double>::infinity()) ? std::exp(lp) : 0.0;
            double u_s = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
            if (lp >= 0.0) { tau = s + 1; break; }
            if (u_s > p_s) continue;
            // Exact overlap = sum_v min(p_s * p_target[s+1](v), q_draft[s+1](v))
            double overlap = 0.0;
            for (size_t i = 0; i < p_target[s + 1].ids.size(); ++i) {
                double qv = q_draft[s + 1].prob_of(p_target[s + 1].ids[i]);
                if (qv > 0.0) overlap += std::min(p_s * p_target[s + 1].probs[i], qv);
            }
            double R_val = std::max(0.0, p_s - overlap);
            double denom = R_val + 1.0 - p_s;
            double h_s = (denom > 0.0) ? (R_val / denom) : 1.0;
            if (u_s <= h_s) { tau = s + 1; break; }
        }
    }

    out_n_acc = tau;
    if (tau == K) {
        out_bonus_tok = p_target[K].sample_philox(seed, q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(K)));
    } else {
        double p_prev = (tau == 0) ? 1.0 : std::exp(log_p[tau - 1]);
        out_bonus_tok = sample_residual_sparse(p_target[tau], q_draft[tau], p_prev, seed, q4_rng_stream_id(step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau)));
    }
}



} // namespace q4_eng
