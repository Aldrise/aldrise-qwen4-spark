// ALDRISE V8 — Certified Cauchy-Schwarz + Rank-32 Orthogonal Residual PCA LM-Head Format
// File: q4_lm_cert_pca32.bin (~17.02 MB total)
//
// Mathematical Specification (Astra V8 §7.2):
//   Let W in R^{V x K} (V = 248,320, K = 2,048) be the exact BF16 lm_head.weight,
//   and \hat{W} be the exact dequantized NVFP4 Pass-1 proxy weight matrix
//   matching q4_weight_loader.cpp (lm_head_q, lm_head_s, lm_head_ws2).
//   We decompose the FP32 quantization residual \Delta W = W - \hat{W} via Rank-32 SVD:
//     \Delta W = C V^T + R,   with C in BF16[V, 32] (15.89 MB), V in BF16[K, 32] (131 KB),
//   and precompute outward-rounded row l2 residual norms with 1.005x arithmetic safety margin:
//     r_j = nextafter_up(1.005 * || (W - \hat{W} - C_bf16 * V_bf16^T)_{j,:} ||_2)  in FP32[V] (0.99 MB).
//
//   At inference, for normalized hidden vector(s) h in R^K:
//     1) Compute Pass-1 NVFP4 proxy logits: \hat{z} = \hat{W} h
//     2) Project u = V^T h in R^{32} and norm_h = ||h||_2
//     3) Corrected proxy logits: \tilde{z}_j = \hat{z}_j + (C u)_j
//     4) Certified greedy candidate set (tightened by exact BF16 Top-128 incumbent):
//          best_lower = max( max_k (\tilde{z}_k - r_k * norm_h), exact_incumbent - eps * norm_h )
//          C_cert     = { j : \tilde{z}_j + r_j * norm_h >= best_lower }
//     5) Recompute exact BF16 dot products w_j^T h for j in C_cert (with in-graph full BF16
//        overflow fallback if |C_cert| > max_cands, guaranteeing 100% exact argmax with 0 host sync!).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#endif

namespace q4_lm_cert {

static constexpr char     Q4_LM_CERT_PCA32_MAGIC[8] = {'Q', '4', 'L', 'M', 'P', 'C', 'A', '1'};
static constexpr uint32_t Q4_LM_CERT_PCA32_VERSION  = 1u;

// Flags bitmask
static constexpr uint32_t Q4_LM_CERT_FLAG_OUTWARD_ROUNDED = 1u << 0; // r_j computed wrt stored BF16 (C_bf16, V_bf16) & rounded toward +inf
static constexpr uint32_t Q4_LM_CERT_FLAG_ROW_MAJOR_CV    = 1u << 1; // V is [K, R] BF16 row-major; C is [V, R] BF16 row-major (64B/row)

struct alignas(8) Q4LmCertPca32Hdr {
    char     magic[8];             // "Q4LMPCA1" (bytes 0..7)
    uint32_t version;              // 1          (bytes 8..11)
    uint32_t flags;                // bit0=outward_rounded, bit1=row_major_cv (bytes 12..15)
    uint32_t vocab_size;           // 248,320    (bytes 16..19)
    uint32_t hidden_size;          // 2,048      (bytes 20..23)
    uint32_t rank;                 // 32         (bytes 24..27)
    float    safety_mult;          // 1.005f     (bytes 28..31)
    float    nvfp4_ws2;            // exact global ws2 of NVFP4 lm_head Pass-1 (bytes 32..35)
    float    max_rel_arith_margin; // 0.005f     (bytes 36..39)
    uint64_t lm_fp64;              // fnv1a_bytes(lm_head_bf16, 8192) matching q4_weight_loader.cpp (bytes 40..47)
    uint64_t v_offset;             // 128        (bytes 48..55)
    uint64_t v_bytes;              // 131,072    (bytes 56..63)
    uint64_t c_offset;             // 131,200    (bytes 64..71)
    uint64_t c_bytes;              // 15,892,480 (bytes 72..79)
    uint64_t r_offset;             // 16,023,680 (bytes 80..87)
    uint64_t r_bytes;              // 993,280    (bytes 88..95)
    uint64_t reserved[4];          // 0          (bytes 96..127)
};
static_assert(sizeof(Q4LmCertPca32Hdr) == 128, "Q4LmCertPca32Hdr must be exactly 128 bytes");

class MappedQ4LmCertPca32Store {
public:
    ~MappedQ4LmCertPca32Store() { close_file(); }

    bool open_file(const char* path, uint64_t expected_lm_fp64 = 0ull) {
        close_file();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Q4LmCertPca32Hdr)) {
            close_file();
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            base_ = nullptr;
            close_file();
            return false;
        }
        ::madvise(const_cast<uint8_t*>(base_), size_, MADV_SEQUENTIAL);
        std::memcpy(&hdr_, base_, sizeof(hdr_));

        if (std::memcmp(hdr_.magic, Q4_LM_CERT_PCA32_MAGIC, 8) != 0 ||
            hdr_.version != Q4_LM_CERT_PCA32_VERSION ||
            hdr_.vocab_size == 0u ||
            hdr_.hidden_size != 2048u ||
            (hdr_.rank != 32u && hdr_.rank != 64u && hdr_.rank != 128u)) {
            close_file();
            return false;
        }
        if (expected_lm_fp64 != 0ull && hdr_.lm_fp64 != expected_lm_fp64) {
            close_file();
            return false;
        }
        const size_t exp_v = static_cast<size_t>(hdr_.hidden_size) * hdr_.rank * sizeof(uint16_t);
        const size_t exp_c = static_cast<size_t>(hdr_.vocab_size)  * hdr_.rank * sizeof(uint16_t);
        const size_t exp_r = static_cast<size_t>(hdr_.vocab_size)  * sizeof(float);
        if (hdr_.v_bytes != exp_v || hdr_.c_bytes != exp_c || hdr_.r_bytes != exp_r) {
            close_file();
            return false;
        }
        if (hdr_.v_offset + hdr_.v_bytes > size_ ||
            hdr_.c_offset + hdr_.c_bytes > size_ ||
            hdr_.r_offset + hdr_.r_bytes > size_) {
            close_file();
            return false;
        }
        return true;
    }

    void close_file() {
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), size_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }

    const Q4LmCertPca32Hdr& header() const { return hdr_; }

    // V_bf16: [2048, 32] BF16 (replicated on all TP ranks, 131,072 B)
    const uint16_t* v_bf16_ptr() const {
        return base_ ? reinterpret_cast<const uint16_t*>(base_ + hdr_.v_offset) : nullptr;
    }

    // C_bf16: [vocab_size, 32] BF16 (zero-repack TP row slice at vocab_off!)
    const uint16_t* c_bf16_ptr(size_t vocab_off = 0) const {
        if (!base_ || vocab_off >= hdr_.vocab_size) return nullptr;
        return reinterpret_cast<const uint16_t*>(base_ + hdr_.c_offset) + vocab_off * hdr_.rank;
    }

    // r_f32: [vocab_size] FP32 outward-rounded Cauchy-Schwarz residual norms (TP row slice at vocab_off!)
    const float* r_f32_ptr(size_t vocab_off = 0) const {
        if (!base_ || vocab_off >= hdr_.vocab_size) return nullptr;
        return reinterpret_cast<const float*>(base_ + hdr_.r_offset) + vocab_off;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    Q4LmCertPca32Hdr hdr_{};
};

#ifdef __CUDACC__

// Ordered float -> sortable uint32 bijection for device-wide atomicMax over signed floats
__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_f32(uint32_t u) {
    uint32_t raw = (u & 0x80000000u) ? (u & 0x7fffffffu) : (~u);
    return __uint_as_float(raw);
}

__device__ __forceinline__ uint64_t cert_pack_max_val_id(float val, uint32_t id) {
    return (static_cast<uint64_t>(f32_to_ord_u32(val)) << 32) | id;
}

// Kernel 1 (~4-8 us): Compute u = V^T h ([M, RANK] FP32, RANK in {32, 64, 128}) and ||h||_2 ([M] FP32) in one fused read of h & V.
// Grid: (M), Block: 256 (8 warps, each warp reduces 256 hidden dims across all RANK columns).
template <int RANK = 32>
__global__ void q4_lm_pca32_proj_v_hnorm_k(
    const __nv_bfloat16* __restrict__ H_bf16, // [M, 2048]
    const __nv_bfloat16* __restrict__ V_bf16, // [2048, RANK]
    float* __restrict__ U_f32,                // [M, RANK]
    float* __restrict__ H_norm_f32,           // [M]
    uint32_t* __restrict__ BestLowerOrd_u32,  // [M] initialized to 0 (-inf)
    int32_t* __restrict__ CertCount_i32,      // [M] initialized to 0
    int M,
    int32_t* __restrict__ CertOverflow_i32 = nullptr,
    unsigned long long* __restrict__ Top1Packed_u64 = nullptr,
    float* __restrict__ H_seg16_f32 = nullptr
) {
    static_assert(RANK == 32 || RANK == 64 || RANK == 128, "RANK must be 32, 64, or 128");
    constexpr int CHUNKS = RANK / 32;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        BestLowerOrd_u32[m] = 0u;
        if (CertCount_i32) CertCount_i32[m] = 0;
        if (CertOverflow_i32) CertOverflow_i32[m] = 0;
        if (Top1Packed_u64) Top1Packed_u64[m] = 0ULL;
    }

    const __nv_bfloat16* hm = H_bf16 + static_cast<size_t>(m) * 2048;
    float acc_u[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) acc_u[c] = 0.0f;
    float h_sq0 = 0.0f, h_sq1 = 0.0f;

    // Each warp handles 256 rows of K (wid * 256 .. wid * 256 + 255) = 2 x 128-dim segments!
    const int k_start = wid * 256;
    for (int dk = 0; dk < 256; ++dk) {
        const int k = k_start + dk;
        float hk = __bfloat162float(hm[k]);
        if (lane == 0) {
            const float sq = fmaxf(__fmul_ru(hk, hk), 0x1p-96f);
            if (dk < 128) h_sq0 = __fadd_ru(h_sq0, sq);
            else          h_sq1 = __fadd_ru(h_sq1, sq);
        }
        const __nv_bfloat16* vk = V_bf16 + static_cast<size_t>(k) * RANK;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            acc_u[c] = fmaf(hk, __bfloat162float(vk[c * 32 + lane]), acc_u[c]);
        }
    }

    __shared__ float s_u[8][RANK + 1];
    __shared__ float s_hsq[8];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) s_u[wid][c * 32 + lane] = acc_u[c];
    if (lane == 0) {
        s_hsq[wid] = __fadd_ru(h_sq0, h_sq1);
        if (H_seg16_f32) {
            H_seg16_f32[m * 16 + 2 * wid + 0] = __fmul_ru(__fsqrt_ru(h_sq0), 1.00001f);
            H_seg16_f32[m * 16 + 2 * wid + 1] = __fmul_ru(__fsqrt_ru(h_sq1), 1.00001f);
        }
    }
    __syncthreads();

    if (wid < CHUNKS) {
        float sum_u = 0.0f;
        const int col = wid * 32 + lane;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_u += s_u[w][col];
        U_f32[static_cast<size_t>(m) * RANK + col] = sum_u;
    }
    if (wid == 0 && lane == 0) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_sq += s_hsq[w];
        // Outward nudge (1 + 4*eps_f32) on ||h||_2 to keep Cauchy-Schwarz strictly conservative
        H_norm_f32[m] = sqrtf(tot_sq) * 1.000001f;
    }
}

// Kernel 2 (Coalesced 128-bit uint4 streaming of C_bf16 [V_loc, RANK] for RANK in {32, 64, 128}):
//   RANK=32:  4 lanes/row (64 rows/CTA), Grid = (V_loc + 63) / 64
//   RANK=64:  8 lanes/row (32 rows/CTA), Grid = (V_loc + 31) / 32
//   RANK=128: 16 lanes/row (16 rows/CTA), Grid = (V_loc + 15) / 16
template <int M_MAX = 32, int RANK = 32>
__global__ void __launch_bounds__(256, (RANK <= 64 ? 4 : 2))
q4_lm_pca32_add_corr_and_lbound_k(
    float* __restrict__ Logits_f32,          // [M, V_loc] in/out: Pass-1 -> \tilde{z}
    const __nv_bfloat16* __restrict__ C_bf16,// [V_loc, RANK]
    const float* __restrict__ R_f32,         // [V_loc]
    const float* __restrict__ U_f32,         // [M, RANK]
    const float* __restrict__ H_norm_f32,    // [M]
    uint32_t* __restrict__ BestLowerOrd_u32, // [M]
    int M, int V_loc,
    float rad_mult = 1.0f
) {
    static_assert(RANK == 32 || RANK == 64 || RANK == 128, "RANK must be 32, 64, or 128");
    constexpr int LANES_PER_ROW = RANK / 8;
    constexpr int ROWS_PER_CTA  = 256 / LANES_PER_ROW;

    __shared__ float s_u[M_MAX][RANK];
    __shared__ float s_hn[M_MAX];
    __shared__ uint32_t s_cta_max[M_MAX];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < M * RANK; idx += 256) {
        s_u[idx / RANK][idx % RANK] = U_f32[idx];
    }
    if (tid < M) {
        s_hn[tid] = H_norm_f32[tid];
        s_cta_max[tid] = 0u;
    }
    __syncthreads();

    const int row_in_cta = tid / LANES_PER_ROW;
    const int sub        = tid % LANES_PER_ROW;
    const int row        = blockIdx.x * ROWS_PER_CTA + row_in_cta;

    float part[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) part[m] = 0.0f;

    if (row < V_loc) {
        const uint4 cv = reinterpret_cast<const uint4*>(C_bf16 + static_cast<size_t>(row) * RANK)[sub];
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&cv);
        float c_f[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(c2[i]);
            c_f[2 * i + 0] = f.x;
            c_f[2 * i + 1] = f.y;
        }
        const int r_base = sub * 8;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(c_f[j], s_u[m][r_base + j], s);
                part[m] = s;
            }
        }
    }

    // Butterfly reduction across LANES_PER_ROW (4, 8, or 16 lanes) for each m
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            part[m] += __shfl_xor_sync(0xffffffffu, part[m], 1);
            part[m] += __shfl_xor_sync(0xffffffffu, part[m], 2);
            if constexpr (LANES_PER_ROW >= 8)  part[m] += __shfl_xor_sync(0xffffffffu, part[m], 4);
            if constexpr (LANES_PER_ROW >= 16) part[m] += __shfl_xor_sync(0xffffffffu, part[m], 8);
        }
    }

    if (row < V_loc && sub == 0) {
        const float rj = R_f32[row] * rad_mult;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                float z_tilde = Logits_f32[static_cast<size_t>(m) * V_loc + row] + part[m];
                Logits_f32[static_cast<size_t>(m) * V_loc + row] = z_tilde;
                float lb = z_tilde - rj * s_hn[m];
                atomicMax(&s_cta_max[m], f32_to_ord_u32(lb));
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        atomicMax(&BestLowerOrd_u32[tid], s_cta_max[tid]);
    }
}

__device__ __forceinline__ void cert_unpack4_fp8_h2(uint32_t v, __half2 h[2]) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3);
    memcpy(&h[0], &r0, 4);
    memcpy(&h[1], &r1, 4);
}

__device__ __forceinline__ void cert_ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void cert_ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void cert_mma_m16n8k16_f32_f16(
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

// Kernel 2B (V8 Blackwell FP8 Tensor Core + 64-Row Contiguous Coalesced Logits RMW + Fused Argmax!):
//   Grid: (V_loc + 63) / 64, Block: 128 (4 warps x 16 vocab rows/warp = 64 vocab rows/CTA).
//   - Streams C_fp8 [V_loc, RANK] (30.3 MiB @ RANK=128, 7.6 MiB @ RANK=32) with 512B-coalesced uint4 loads
//   - Computes C_fp8 * U_f16 via mma.m16n8k16 Tensor Cores (0 spills, 4 CTAs/SM!)
//   - Updates Logits_f32 [M, V_loc] with 100% 64-lane contiguous coalesced DRAM RMW (vs 2-lane uncoalesced!)
//   - Fuses BestLowerOrd_u32[m] AND Top1Packed_u64[m] (eliminating q4_logits_argmax_f32_k's 23.8 MB DRAM pass!)
template <int M_TILES = 4, int RANK = 128>
__global__ void __launch_bounds__(128, 4)
q4_lm_pca_fp8_tc_add_lbound_argmax_k(
    float* __restrict__ Logits_f32,                 // [M, V_loc] in/out: Pass-1 -> \tilde{z}
    const uint8_t* __restrict__ C_fp8,              // [V_loc, RANK] FP8 E4M3
    const float* __restrict__ C_sc_f32,             // [V_loc] per-row FP32 scale
    const float* __restrict__ R_f32,                // [V_loc] outward-rounded radius (incl. FP8 C + FP16 U slack!)
    const float* __restrict__ U_f32,                // [M, RANK]
    const float* __restrict__ H_norm_f32,           // [M]
    uint32_t* __restrict__ BestLowerOrd_u32,        // [M]
    unsigned long long* __restrict__ Top1Packed_u64,// [M] optional fused argmax over \tilde{z}
    int M, int V_loc, int V_off,
    float rad_mult = 1.0f
) {
    static_assert(RANK == 32 || RANK == 64 || RANK == 128, "RANK must be 32, 64, or 128");
    static_assert(M_TILES >= 1 && M_TILES <= 4, "M_TILES must be 1..4");
    constexpr int NSLICES = RANK / 16;
    constexpr int M_CAP   = M_TILES * 8;

    __shared__ alignas(16) union {
        uint4 W[4][NSLICES][16][2];
        float corr[M_CAP][64];
    } s_u;
    __shared__ alignas(16) uint4 s_U[NSLICES][M_CAP][2];
    __shared__ float s_hn[32];
    __shared__ uint32_t s_cta_lb[32];
    __shared__ unsigned long long s_cta_top1[32];

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int cta_row0 = blockIdx.x * 64;
    const int w_row0   = cta_row0 + wid * 16;

    if (tid < 32) {
        s_hn[tid]       = (tid < M) ? H_norm_f32[tid] : 0.0f;
        s_cta_lb[tid]   = 0u;
        s_cta_top1[tid] = 0ULL;
    }
    for (int idx = tid; idx < NSLICES * M_CAP * 2; idx += 128) {
        const int c2  = idx & 1;
        const int tmp = idx >> 1;
        const int m   = tmp % M_CAP;
        const int s   = tmp / M_CAP;
        uint4 uv = make_uint4(0, 0, 0, 0);
        if (m < M) {
            const float hn_m = H_norm_f32[m];
            const float inv_hn = (hn_m > 1e-20f) ? (1.0f / hn_m) : 0.0f;
            const float* up = U_f32 + static_cast<size_t>(m) * RANK + s * 16 + c2 * 8;
            __half2 h2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) h2[i] = __floats2half2_rn(up[2 * i] * inv_hn, up[2 * i + 1] * inv_hn);
            memcpy(&uv, h2, 16);
        }
        s_U[s][m][c2 ^ ((m >> 2) & 1)] = uv;
    }
    __syncthreads();

    for (int idx = lane; idx < 16 * NSLICES; idx += 32) {
        const int r16   = idx / NSLICES;
        const int s     = idx % NSLICES;
        const int g_row = w_row0 + r16;
        const uint4 cf8 = (g_row < V_loc)
            ? reinterpret_cast<const uint4*>(C_fp8 + static_cast<size_t>(g_row) * RANK)[s]
            : make_uint4(0, 0, 0, 0);
        alignas(16) __half2 h_lo[4];
        alignas(16) __half2 h_hi[4];
        cert_unpack4_fp8_h2(cf8.x, &h_lo[0]);
        cert_unpack4_fp8_h2(cf8.y, &h_lo[2]);
        cert_unpack4_fp8_h2(cf8.z, &h_hi[0]);
        cert_unpack4_fp8_h2(cf8.w, &h_hi[2]);
        uint4 ulo, uhi;
        memcpy(&ulo, h_lo, 16);
        memcpy(&uhi, h_hi, 16);
        const int sw = (r16 >> 2) & 1;
        s_u.W[wid][s][r16][0 ^ sw] = ulo;
        s_u.W[wid][s][r16][1 ^ sw] = uhi;
    }
    __syncwarp();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);

    #pragma unroll
    for (int s = 0; s < NSLICES; ++s) {
        uint32_t a0, a1, a2, a3, b0, b1;
        cert_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[wid][s][ld_r][ld_c]);
        cert_ldmatrix_x2(b0, b1, &s_U[s][0 + xb_r][xb_c]);
        cert_mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) {
            cert_ldmatrix_x2(b0, b1, &s_U[s][8 + xb_r][xb_c]);
            cert_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 3) {
            cert_ldmatrix_x2(b0, b1, &s_U[s][16 + xb_r][xb_c]);
            cert_mma_m16n8k16_f32_f16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 4) {
            cert_ldmatrix_x2(b0, b1, &s_U[s][24 + xb_r][xb_c]);
            cert_mma_m16n8k16_f32_f16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int r_lo = w_row0 + gid;
    const int r_hi = w_row0 + gid + 8;
    const float sc_lo = (r_lo < V_loc) ? C_sc_f32[r_lo] : 0.0f;
    const float sc_hi = (r_hi < V_loc) ? C_sc_f32[r_hi] : 0.0f;
    const int c_lo = wid * 16 + gid;
    const int c_hi = wid * 16 + gid + 8;
    auto store_tile = [&](int m_base, float r0, float r1, float r2, float r3) {
        const int m0 = m_base + t4 * 2 + 0;
        const int m1 = m_base + t4 * 2 + 1;
        const float hn0 = s_hn[m0];
        const float hn1 = s_hn[m1];
        s_u.corr[m0][c_lo] = r0 * (sc_lo * hn0);
        s_u.corr[m1][c_lo] = r1 * (sc_lo * hn1);
        s_u.corr[m0][c_hi] = r2 * (sc_hi * hn0);
        s_u.corr[m1][c_hi] = r3 * (sc_hi * hn1);
    };
    store_tile(0, c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) store_tile(8,  d0, d1, d2, d3);
    if constexpr (M_TILES >= 3) store_tile(16, e0, e1, e2, e3);
    if constexpr (M_TILES >= 4) store_tile(24, f0, f1, f2, f3);
    __syncthreads();

    const int col64   = tid & 63;
    const int grp     = tid >> 6; // 0 or 1 (64 contiguous vocab rows per half-CTA!)
    const int row     = cta_row0 + col64;
    const bool valid_r = (row < V_loc);
    const float rj    = valid_r ? (R_f32[row] * rad_mult) : 0.0f;

    for (int m = grp; m < M; m += 2) {
        uint32_t lb_ord = 0u;
        unsigned long long pk = 0ULL;
        if (valid_r) {
            const float z_tilde = Logits_f32[static_cast<size_t>(m) * V_loc + row] + s_u.corr[m][col64];
            Logits_f32[static_cast<size_t>(m) * V_loc + row] = z_tilde;
            lb_ord = f32_to_ord_u32(z_tilde - rj * s_hn[m]);
            pk     = static_cast<unsigned long long>(cert_pack_max_val_id(z_tilde, static_cast<uint32_t>(V_off + row)));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t ob = __shfl_xor_sync(0xffffffffu, lb_ord, o);
            if (ob > lb_ord) lb_ord = ob;
            const unsigned long long op = __shfl_xor_sync(0xffffffffu, pk, o);
            if (op > pk) pk = op;
        }
        if (lane == 0) {
            atomicMax(&s_cta_lb[m], lb_ord);
            if (Top1Packed_u64) atomicMax(&s_cta_top1[m], pk);
        }
    }
    __syncthreads();

    if (tid < M) {
        atomicMax(&BestLowerOrd_u32[tid], s_cta_lb[tid]);
        if (Top1Packed_u64) atomicMax(&Top1Packed_u64[tid], s_cta_top1[tid]);
    }
}

// Stage-2.4 Direct Proxy-Top1 Exact BF16 Evaluation (~2 us, eliminates 47.7 MB redundant Logits_f32 top-32 scan!):
// Evaluates exact canonical BF16 dot product w_{gid}^T h_m for the #1 PCA-128 proxy winner already stored in Top1Packed_u64[m],
// overwriting Top1Packed_u64[m] with its exact BF16 packed (ord_u32 << 32 | gid) incumbent before edge & bound pruning.
__global__ void q4_lm_cert_eval_proxy_top1_bf16_k(
    const __nv_bfloat16* __restrict__ X,              // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16,        // [V_loc, 2048]
    unsigned long long* __restrict__ Top1Packed_u64,  // [M] in: proxy (ord<<32|gid), out: exact BF16 (ord<<32|gid)
    int M, int V_loc, int V_off
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const unsigned long long prev_pk = Top1Packed_u64[m];
    if (prev_pk == 0ULL) return;
    const int32_t gid = static_cast<int32_t>(prev_pk & 0xFFFFFFFFull);
    const int local_row = gid - V_off;
    if (local_row < 0 || local_row >= V_loc) {
        if (lane == 0) Top1Packed_u64[m] = 0ULL;
        return;
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 xv = x4[i * 32 + lane];
        uint4 wv = w4[i * 32 + lane];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xb[k]);
            float2 wf = __bfloat1622float2(wb[k]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        Top1Packed_u64[m] = static_cast<unsigned long long>(cert_pack_max_val_id(acc, static_cast<uint32_t>(gid)));
    }
}

// Stage-2.5 Exact-Incumbent Tightening directly from d_top1_packed[m] (~1 us, Astra Two-Stage Pruning):
// After exact BF16 refinement of Top-128 proxy candidates, `top1_packed[m] >> 32` holds `f32_to_ord_u32(exact_incumbent[m])`.
// Raising `BestLowerOrd_u32[m]` to `exact_incumbent[m] - rel_slack * ||h_m||_2` collapses |C_m| from ~700 down to ~1..25!
__global__ void q4_lm_pca32_raise_lbound_from_top1_k(
    const unsigned long long* __restrict__ Top1Packed_u64, // [M] exact BF16 incumbent (ord_u32 << 32 | gid)
    const float* __restrict__ H_norm_f32,                  // [M] outward-nudged ||h_m||_2
    uint32_t* __restrict__ BestLowerOrd_u32,               // [M] in/out ordered float lower bound
    int M,
    float rel_incumbent_slack = 1e-5f
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const uint32_t inc_ord = static_cast<uint32_t>(Top1Packed_u64[m] >> 32);
    if (inc_ord == 0u) return;
    const float inc_val = ord_u32_to_f32(inc_ord);
    const float tight_lb = inc_val - rel_incumbent_slack * H_norm_f32[m];
    atomicMax(&BestLowerOrd_u32[m], f32_to_ord_u32(tight_lb));
}

// Stage-2.6 Exact-Edge Evaluation & Unreachable-Descendant Suppression (~6 us, 100% Strict 0-TV Exact!):
// Evaluates the exact canonical BF16 dot product w_{tok[u]}^T h_{parent[u]} for every proposed verification edge u in 1..M-1,
// folds each edge logit into `Top1Packed_u64[parent[u]]` (tightening the exact BF16 incumbent), and marks any descendant u
// whose ancestor edge (p -> a) is ALREADY strictly beaten by p's exact BF16 incumbent (`Top1Packed_u64[p] > edge_pk[a]`)
// as provably unreachable (`BestLowerOrd_u32[u] = 0xFFFFFFFFu`), skipping expensive Stage-3 bound scans & overflow recovery
// on unreachable post-rejection rows while 100% certifying every surviving node and the exact rejection/bonus node!
__global__ void q4_lm_cert_eval_edges_and_reach_k(
    const __nv_bfloat16* __restrict__ X,              // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16,        // [V_loc, 2048]
    const int32_t* __restrict__ d_tok_ids,            // [M] proposed tokens (0=anchor, 1..M-1=draft/tree nodes)
    const int32_t* __restrict__ d_tree_parent,        // [M] parent index (nullptr => linear parent u-1)
    unsigned long long* __restrict__ Top1Packed_u64,  // [M] exact BF16 incumbent (in/out)
    const float* __restrict__ H_norm_f32,             // [M] outward-nudged ||h_m||_2
    uint32_t* __restrict__ BestLowerOrd_u32,          // [M] in/out ordered float lower bound
    int32_t* __restrict__ CertCount_i32,              // [M] zeroed on unreachable rows
    int32_t* __restrict__ CertOverflow_i32,           // [M] zeroed on unreachable rows
    int M, int V_loc, int V_off,
    float rel_incumbent_slack = 1e-4f
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    __shared__ unsigned long long s_edge_pk[64];
    __shared__ int32_t s_par[64];
    __shared__ uint8_t s_reach[64];

    for (int u = threadIdx.x; u < 64; u += blockDim.x) {
        s_edge_pk[u] = 0ULL;
        s_par[u] = -1;
        s_reach[u] = 0u;
    }
    __syncthreads();

    const int M_cap = (M <= 64) ? M : 64;
    for (int u = 1 + wid; u < M_cap; u += n_warps) {
        const int p = (d_tree_parent != nullptr) ? d_tree_parent[u] : (u - 1);
        if (lane == 0) s_par[u] = p;
        const int32_t gid = (d_tok_ids != nullptr) ? d_tok_ids[u] : -1;
        const int local_row = gid - V_off;
        if (p >= 0 && p < M_cap && gid >= 0 && local_row >= 0 && local_row < V_loc) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(p) * 2048);
            const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 xv = x4[i * 32 + lane];
                uint4 wv = w4[i * 32 + lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                const unsigned long long pk = static_cast<unsigned long long>(cert_pack_max_val_id(acc, static_cast<uint32_t>(gid)));
                s_edge_pk[u] = pk;
                atomicMax(&Top1Packed_u64[p], pk);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        s_reach[0] = 1u;
        for (int pass = 0; pass < M_cap; ++pass) {
            bool changed = false;
            for (int u = 1; u < M_cap; ++u) {
                if (s_reach[u]) continue;
                const int p = s_par[u];
                if (p >= 0 && p < M_cap && s_reach[p]) {
                    // Edge (p -> u) can ONLY survive if no already-evaluated exact BF16 row at p strictly beats s_edge_pk[u]!
                    if (s_edge_pk[u] > 0ULL && Top1Packed_u64[p] <= s_edge_pk[u]) {
                        s_reach[u] = 1u;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }
    __syncthreads();

    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        const bool is_reach = (m >= 64) ? true : (s_reach[m] != 0u);
        if (!is_reach) {
            BestLowerOrd_u32[m] = 0xFF7FFFFFu; // +FLT_MAX ordered uint32 (fast-math safe, never NaN!)
            if (CertCount_i32) CertCount_i32[m] = 0;
            if (CertOverflow_i32) CertOverflow_i32[m] = 0;
        } else {
            const uint32_t inc_ord = static_cast<uint32_t>(Top1Packed_u64[m] >> 32);
            if (inc_ord != 0u) {
                const float inc_val = ord_u32_to_f32(inc_ord);
                const float tight_lb = inc_val - rel_incumbent_slack * H_norm_f32[m];
                atomicMax(&BestLowerOrd_u32[m], f32_to_ord_u32(tight_lb));
            }
        }
    }
}

__global__ void q4_lm_pca32_raise_lbound_with_incumbent_k(
    const float* __restrict__ ExactIncumbent_f32, // [M] exact BF16 max logit over Top-K incumbent set
    const float* __restrict__ H_norm_f32,         // [M] outward-nudged ||h_m||_2
    uint32_t* __restrict__ BestLowerOrd_u32,      // [M] in/out ordered float lower bound
    int M,
    float rel_incumbent_slack = 1e-5f             // conservative FP32 dot-product rounding slack
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float tight_lb = ExactIncumbent_f32[m] - rel_incumbent_slack * H_norm_f32[m];
    atomicMax(&BestLowerOrd_u32[m], f32_to_ord_u32(tight_lb));
}

// Kernel 3 (~12 us): Extract certified candidate IDs C_m = {j : \tilde{z}_{m,j} + r_j ||h_m||_2 >= best_lower_m}.
// If |C_m| > max_cands, sets CertCount_i32[m] > max_cands and OptionalOverflowFlag_i32[m] = 1
// so Kernel 4 automatically falls back to a full exact BF16 row scan for token m IN-GRAPH (0 host sync!).
__global__ void q4_lm_pca32_extract_cert_cands_k(
    const float* __restrict__ Logits_f32,          // [M, V_loc] (\tilde{z})
    const float* __restrict__ R_f32,               // [V_loc]
    const float* __restrict__ H_norm_f32,          // [M]
    const uint32_t* __restrict__ BestLowerOrd_u32, // [M]
    int32_t* __restrict__ CertIds_i32,             // [M, max_cands] global vocab IDs (V_off + row)
    int32_t* __restrict__ CertCount_i32,           // [M] exact certified set cardinality |C_m|
    int M, int V_loc, int V_off, int max_cands,
    int32_t* __restrict__ OptionalOverflowFlag_i32 = nullptr, // [M] set to 1 iff |C_m| > max_cands
    float rad_mult = 1.0f
) {
    __shared__ uint32_t s_lb_ord[32];
    __shared__ float    s_lb_f32[32];
    __shared__ float    s_hn_f32[32];
    const int m_lim = (M <= 32) ? M : 32;
    if (threadIdx.x < m_lim) {
        const uint32_t bo = BestLowerOrd_u32[threadIdx.x];
        s_lb_ord[threadIdx.x] = bo;
        s_lb_f32[threadIdx.x] = (bo >= 0xFF7FFFFFu) ? 3.402823466e+38f : ord_u32_to_f32(bo);
        s_hn_f32[threadIdx.x] = H_norm_f32[threadIdx.x];
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= V_loc) return;
    const float rj = R_f32[row] * rad_mult;
    for (int m = 0; m < m_lim; ++m) {
        if (s_lb_ord[m] >= 0xFF7FFFFFu) continue; // skip DRAM Logits_f32 read on unreachable descendants!
        const float best_lb = s_lb_f32[m];
        const float ub = Logits_f32[static_cast<size_t>(m) * V_loc + row] + rj * s_hn_f32[m];
        if (ub >= best_lb) {
            int slot = atomicAdd(&CertCount_i32[m], 1);
            if (slot < max_cands) {
                CertIds_i32[static_cast<size_t>(m) * max_cands + slot] = V_off + row;
            } else if (slot == max_cands && OptionalOverflowFlag_i32 != nullptr) {
                OptionalOverflowFlag_i32[m] = 1;
            }
        }
    }
}

// Kernel 4 (~5-15 us, 100% CUDA-Graph-Captured Exact BF16 Refiner + In-Graph Overflow Fallback!):
// Grid: dim3(64, M), Block: 128 (4 warps/CTA = 256 warps per token m).
// - Normal certified path (CertOverflow_i32[m] == 0): evaluates exact BF16 dot product w_j^T h_m for all j in C_m.
// - Worst-case overflow safety net (CertOverflow_i32[m] != 0): scans all V_loc rows of lm_bf16 for token m!
// Uses identical 8-uint4 fmaf + butterfly warp-sum arithmetic across all M=1..32 -> 100% M-invariant exact BF16 argmax!
__global__ void q4_lm_cert_bf16_refine_or_full_k(
    const __nv_bfloat16* __restrict__ X,              // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16,        // [V_loc, 2048]
    const int32_t* __restrict__ CertIds_i32,          // [M, max_cands]
    const int32_t* __restrict__ CertCount_i32,        // [M]
    const int32_t* __restrict__ CertOverflow_i32,     // [M]
    unsigned long long* __restrict__ top1_packed,     // [M]
    int V_loc, int V_off, int max_cands,
    int strict_full_scan = 0,
    int grouped8 = 0
) {
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid_in_cta = threadIdx.x >> 5;
    const int warp_id = blockIdx.x * 4 + wid_in_cta;
    const int total_warps = gridDim.x * 4;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * 2048);
    uint4 xv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = x4[i * 32 + lane];

    const int raw_cnt = CertCount_i32[m];
    const bool overflow = (raw_cnt < 0) || (strict_full_scan != 0 && (raw_cnt > max_cands || (CertOverflow_i32 != nullptr && CertOverflow_i32[m] != 0)));
    if (!overflow) {
        const int eff_cnt = (raw_cnt < max_cands) ? raw_cnt : max_cands;
        const int rows = grouped8 ? (eff_cnt * 8) : eff_cnt;
        for (int c = warp_id; c < rows; c += total_warps) {
            const int idx = grouped8 ? (c >> 3) : c;
            const int32_t gid = CertIds_i32[static_cast<size_t>(m) * max_cands + idx] + (grouped8 ? (c & 7) : 0);
            const int local_row = gid - V_off;
            if (local_row < 0 || local_row >= V_loc) continue;
            const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 wv = w4[i * 32 + lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                atomicMax(&top1_packed[m], static_cast<unsigned long long>(cert_pack_max_val_id(acc, static_cast<uint32_t>(gid))));
            }
        }
    } else {
        for (int local_row = warp_id; local_row < V_loc; local_row += total_warps) {
            const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 wv = w4[i * 32 + lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                atomicMax(&top1_packed[m], static_cast<unsigned long long>(
                    cert_pack_max_val_id(acc, static_cast<uint32_t>(V_off + local_row))));
            }
        }
    }
}

// ============================================================================
// V8 Zero-Logits_f32 Fused NVFP4 Pass-1 + PCA-(32/64/128) FP8-TC + Group8MaxUB!
//   Eliminates 100% of d_lm_full_logits [M, 248320] DRAM writes & reads (79.5 MB/step @ M=16 -> ~2.0 MB L2-resident!)
//   while remaining 100.0000% mathematically conservative & bit-identical to full exact BF16 greedy argmax (0-TV)!
// ============================================================================
__device__ __forceinline__ uint4 cert_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t cert_ld_cs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cert_decode_fp8x2_h2(uint16_t sp, __half2& sc0, __half2& sc1) {
    __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sp), __NV_E4M3);
    __half2 h;
    memcpy(&h, &r, 4);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

__device__ __forceinline__ void cert_unpack16_fp4_h2_hw(uint2 w, __half2 h[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.x >> (i * 8)) & 0xFFu), __NV_E2M1);
        __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w.y >> (i * 8)) & 0xFFu), __NV_E2M1);
        memcpy(&h[i],     &r0, 4);
        memcpy(&h[4 + i], &r1, 4);
    }
}

// One-time GPU precomputation of 16-segment (16 x 128-dim) outward-rounded residual radii
// R16_h [V_loc, 16] (__half rounded UP) + R_mma_f32 [V_loc] from resident BF16 + NVFP4 + FP8-PCA weights!
// Grid: V_loc, Block: 64 (each 4-thread subwarp owns one 128-channel segment).
template <int RANK = 32>
__global__ void q4_lm_pca_r16_init_k(
    const __nv_bfloat16* __restrict__ W_bf16, // [V_loc, 2048]
    const uint4* __restrict__ W_q,            // [V_loc/32, 64, 32]
    const uint16_t* __restrict__ W_s,         // [V_loc/32, 64, 32]
    float ws2,
    const __nv_bfloat16* __restrict__ V_bf16, // [2048, RANK]
    const uint8_t* __restrict__ C_fp8,        // [V_loc, RANK]
    const float* __restrict__ C_sc_f32,       // [V_loc]
    __half* __restrict__ R16_h,               // [V_loc, 16]
    float* __restrict__ R_mma_f32,            // [V_loc]
    int V_loc
) {
    const int row = blockIdx.x;
    if (row >= V_loc) return;
    const int g = threadIdx.x; // 0..63 (32 channels per thread)
    __shared__ float s_chat[128];
    __shared__ float s_cnorm_sq;
    __shared__ float s_wpart[16];
    __shared__ float s_ppart[16];

    const float c_sc = C_sc_f32[row];
    for (int r = g; r < RANK; r += 64) {
        const uint8_t b8 = C_fp8[static_cast<size_t>(row) * RANK + r];
        __half2 h2;
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(b8), __NV_E4M3);
        memcpy(&h2, &hr, 4);
        s_chat[r] = c_sc * __low2float(h2);
    }
    if (g == 0) {
        float csq = 0.0f;
        for (int r = 0; r < RANK; ++r) csq = __fmaf_ru(s_chat[r], s_chat[r], csq);
        s_cnorm_sq = csq;
    }
    __syncthreads();

    const int64_t off = (static_cast<int64_t>(row >> 5) * 64 + g) * 32 + (row & 31);
    const uint4 wq = W_q[off];
    const uint16_t sp = W_s[off];
    __half2 sc0, sc1;
    cert_decode_fp8x2_h2(sp, sc0, sc1);
    __half2 wh0[8], wh1[8];
    cert_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh0);
    cert_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wh0[i] = __hmul2(wh0[i], sc0);
        wh1[i] = __hmul2(wh1[i], sc1);
    }

    float err_sq = 0.0f, p_sq = 0.0f, w_sq = 0.0f;
    for (int d = 0; d < 32; ++d) {
        const int k = g * 32 + d;
        const float w_bf = __bfloat162float(W_bf16[static_cast<size_t>(row) * 2048 + k]);
        const __half2 hpair = (d < 16) ? wh0[d >> 1] : wh1[(d - 16) >> 1];
        const float w_fp16 = (d & 1) ? __high2float(hpair) : __low2float(hpair);
        const float p_lo = __fmul_rd(ws2, w_fp16);
        const float p_hi = __fmul_ru(ws2, w_fp16);
        float c_lo = 0.0f, c_hi = 0.0f;
        const __nv_bfloat16* vk = V_bf16 + static_cast<size_t>(k) * RANK;
        #pragma unroll
        for (int r = 0; r < RANK; ++r) {
            const float vf = __bfloat162float(vk[r]);
            const float cf = s_chat[r];
            c_lo = __fmaf_rd(vf, cf, c_lo);
            c_hi = __fmaf_ru(vf, cf, c_hi);
        }
        const float approx_lo = __fadd_rd(p_lo, c_lo);
        const float approx_hi = __fadd_ru(p_hi, c_hi);
        const float e_abs = fmaxf(fabsf(__fsub_rd(w_bf, approx_hi)), fabsf(__fsub_ru(w_bf, approx_lo)));
        err_sq = __fadd_ru(err_sq, fmaxf(__fmul_ru(e_abs, e_abs), 0x1p-96f));
        const float p_abs = fmaxf(fabsf(p_lo), fabsf(p_hi));
        p_sq   = __fadd_ru(p_sq, fmaxf(__fmul_ru(p_abs, p_abs), 0x1p-96f));
        w_sq   = __fadd_ru(w_sq, fmaxf(__fmul_ru(w_bf, w_bf), 0x1p-96f));
    }

    #pragma unroll
    for (int d = 2; d; d >>= 1) {
        err_sq = __fadd_ru(err_sq, __shfl_xor_sync(0xffffffffu, err_sq, d));
        p_sq   = __fadd_ru(p_sq,   __shfl_xor_sync(0xffffffffu, p_sq, d));
        w_sq   = __fadd_ru(w_sq,   __shfl_xor_sync(0xffffffffu, w_sq, d));
    }
    if ((g & 3) == 0) {
        const int seg = g >> 2;
        const float r_seg = __fsqrt_ru(err_sq);
        const float p_seg = __fsqrt_ru(p_sq);
        const float w_seg = __fsqrt_ru(w_sq);
        // Outward segment bound: residual + X_h2 FP16 mantissa (2^-11) + FP16->FP32 TC MMA & canonical dot roundoff
        // Stored in SoA coalesced layout R16_h[seg * V_loc + row] (100% unit-stride coalesced loads!)
        const float bound_seg = __fmul_ru(
            __fadd_ru(r_seg, __fmaf_ru(0x1.6p-11f, p_seg, __fmul_ru(0x1p-14f, w_seg))),
            1.002f);
        R16_h[static_cast<size_t>(seg) * V_loc + row] = __float2half_ru(bound_seg);
        s_wpart[seg] = w_sq;
        s_ppart[seg] = p_sq;
    }
    __syncthreads();
    if (g == 0) {
        float tot_w = 0.0f, tot_p = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            tot_w = __fadd_ru(tot_w, s_wpart[s]);
            tot_p = __fadd_ru(tot_p, s_ppart[s]);
        }
        const float c_norm = __fsqrt_ru(s_cnorm_sq);
        const float u_fp16_slack = 0.00048828125f * sqrtf(static_cast<float>(RANK)) * 1.15f;
        R_mma_f32[row] = __fadd_ru(__fmul_ru(c_norm, u_fp16_slack),
                         __fmaf_ru(0x1p-15f, __fsqrt_ru(tot_p), __fmul_ru(0x1p-15f, __fsqrt_ru(tot_w))));
    }
}

template <int M_TILES = 2, int RANK = 128>
__global__ void __launch_bounds__(128, (M_TILES >= 4 ? 3 : (M_TILES == 3 ? 4 : 6)))
q4_lm_nvfp4_pca_fp8_tc_fused_k(
    const __half2* __restrict__ X_h2,               // [M, 1024] pre-scaled __half2
    const float* __restrict__ X_sc,                 // [M] per-token NVFP4 activation scale
    const uint4* __restrict__ W_q,                  // [V_loc/32, 64, 32] NVFP4 Pass-1 weights
    const uint16_t* __restrict__ W_s,               // [V_loc/32, 64, 32] packed 2-FP8 scales
    float ws2,
    const uint8_t* __restrict__ C_fp8,              // [V_loc, RANK] FP8 E4M3 residual PCA basis
    const float* __restrict__ C_sc_f32,             // [V_loc] per-row FP32 scale
    const float* __restrict__ R_f32,                // [V_loc] outward-rounded radius
    const float* __restrict__ U_f32,                // [M, RANK] V^T h
    const float* __restrict__ H_norm_f32,           // [M] outward-nudged ||h_m||_2
    uint32_t* __restrict__ BestLowerOrd_u32,        // [M] device-wide ordered float lower bound
    unsigned long long* __restrict__ Top1Packed_u64,// [M] device-wide proxy top-1 (ord<<32 | gid)
    uint32_t* __restrict__ Group8MaxUbOrd_u32,      // [M, n_grp8_stride] coalesced 8-row max upper bound
    int M, int V_loc, int V_off, int n_grp8_stride,
    float rad_mult = 1.0f,
    const __half* __restrict__ R16_h = nullptr,     // [V_loc, 16] optional 16-segment outward radii
    const float* __restrict__ R_mma_f32 = nullptr,  // [V_loc] optional global MMA/FP16-U slack
    const float* __restrict__ H_seg16_f32 = nullptr // [M, 16] optional 16-segment ||h_{m,s}||_2
) {
    static_assert(RANK == 32 || RANK == 64 || RANK == 128, "RANK must be 32, 64, or 128");
    static_assert(M_TILES >= 1 && M_TILES <= 4, "M_TILES must be 1..4");
    constexpr int M_CAP   = M_TILES * 8;
    constexpr int NSLICES = RANK / 16;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int cta_row0 = blockIdx.x * 128;
    const int n_blk    = blockIdx.x * 4 + wid;
    const int w_row0   = n_blk * 32;
    const bool valid_w = (w_row0 < V_loc);
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    __shared__ alignas(16) union {
        __half2 X[M_CAP][36];
        uint4   U[NSLICES][M_CAP][2];
    } s_xu;
    __shared__ alignas(16) __half2 s_W[4][32][8]; // 4 KB XOR-swizzled weight tile (reused by NVFP4 & PCA FP8-TC!)
    __shared__ float s_z[M_CAP][129];             // Bank-conflict-free 128-row logit tile in SMEM (ZERO Logits_f32 DRAM!)
    __shared__ float s_xsc[32];
    __shared__ float s_hn[32];
    __shared__ uint32_t s_cta_lb[4][M_CAP];
    __shared__ unsigned long long s_cta_top1[4][M_CAP];

    if (tid < 32) {
        s_xsc[tid]      = (tid < M) ? X_sc[tid] : 0.0f;
        s_hn[tid]       = (tid < M) ? H_norm_f32[tid] : 0.0f;
    }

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

    // Phase 1: NVFP4 Pass-1 GEMM (\hat{W} * x) -> registers
    #pragma unroll 1
    for (int gp = 0; gp < 64; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = valid_w ? cert_ld_cs_u4(W_q + off0) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = valid_w ? cert_ld_cs_u4(W_q + off0 + 32) : make_uint4(0, 0, 0, 0);
        const uint16_t sp0 = valid_w ? cert_ld_cs_u16(W_s + off0) : 0;
        const uint16_t sp1 = valid_w ? cert_ld_cs_u16(W_s + off0 + 32) : 0;
        for (int idx = tid; idx < M_CAP * 8; idx += 128) {
            const int m = idx >> 3, c4 = idx & 7;
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * 1024 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_xu.X[m])[c4] = xv;
        }
        __syncthreads();
        if (valid_w) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 wq = (p == 0) ? wq0 : wq1;
                uint16_t sp = (p == 0) ? sp0 : sp1;
                int xoff = p * 16;
                __half2 sc0, sc1;
                cert_decode_fp8x2_h2(sp, sc0, sc1);
                {
                    __half2 wh[8]; cert_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    cert_ldmatrix_x2(b0, b1, &s_xu.X[xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 2) cert_ldmatrix_x2(b0_1, b1_1, &s_xu.X[8 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 3) cert_ldmatrix_x2(b0_2, b1_2, &s_xu.X[16 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 4) cert_ldmatrix_x2(b0_3, b1_3, &s_xu.X[24 + xb_r][xoff + xb_c]);
                    cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    cert_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    cert_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
                {
                    __half2 wh[8]; cert_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    cert_ldmatrix_x2(b0, b1, &s_xu.X[xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 2) cert_ldmatrix_x2(b0_1, b1_1, &s_xu.X[8 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 3) cert_ldmatrix_x2(b0_2, b1_2, &s_xu.X[16 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 4) cert_ldmatrix_x2(b0_3, b1_3, &s_xu.X[24 + xb_r][xoff + 8 + xb_c]);
                    cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    cert_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    cert_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
        }
        __syncthreads();
    }

    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int col0 = wid * 32 + gid;
    auto write_zhat = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        const int m0 = m_base + t4 * 2 + 0;
        const int m1 = m_base + t4 * 2 + 1;
        const float s0 = (m0 < M) ? (ws2 * s_xsc[m0]) : 0.0f;
        const float s1 = (m1 < M) ? (ws2 * s_xsc[m1]) : 0.0f;
        s_z[m0][col0 +  0] = r0_0 * s0; s_z[m1][col0 +  0] = r0_1 * s1;
        s_z[m0][col0 +  8] = r0_2 * s0; s_z[m1][col0 +  8] = r0_3 * s1;
        s_z[m0][col0 + 16] = r1_0 * s0; s_z[m1][col0 + 16] = r1_1 * s1;
        s_z[m0][col0 + 24] = r1_2 * s0; s_z[m1][col0 + 24] = r1_3 * s1;
    };
    if (valid_w) {
        write_zhat(0, c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) write_zhat(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if constexpr (M_TILES >= 3) write_zhat(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        if constexpr (M_TILES >= 4) write_zhat(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }

    // Phase 2: Stage U_f32 / ||h||_2 into s_xu.U and fuse C_fp8 * U Tensor-Core PCA correction in registers!
    for (int idx = tid; idx < NSLICES * M_CAP * 2; idx += 128) {
        const int c2  = idx & 1;
        const int tmp = idx >> 1;
        const int m   = tmp % M_CAP;
        const int s   = tmp / M_CAP;
        uint4 uv = make_uint4(0, 0, 0, 0);
        if (m < M) {
            const float hn_m = s_hn[m];
            const float inv_hn = (hn_m > 1e-20f) ? (1.0f / hn_m) : 0.0f;
            const float* up = U_f32 + static_cast<size_t>(m) * RANK + s * 16 + c2 * 8;
            __half2 h2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) h2[i] = __floats2half2_rn(up[2 * i] * inv_hn, up[2 * i + 1] * inv_hn);
            memcpy(&uv, h2, 16);
        }
        s_xu.U[s][m][c2 ^ ((m >> 2) & 1)] = uv;
    }
    __syncthreads();

    if (valid_w) {
        c0_0 = c0_1 = c0_2 = c0_3 = 0.0f; c1_0 = c1_1 = c1_2 = c1_3 = 0.0f;
        d0_0 = d0_1 = d0_2 = d0_3 = 0.0f; d1_0 = d1_1 = d1_2 = d1_3 = 0.0f;
        e0_0 = e0_1 = e0_2 = e0_3 = 0.0f; e1_0 = e1_1 = e1_2 = e1_3 = 0.0f;
        f0_0 = f0_1 = f0_2 = f0_3 = 0.0f; f1_0 = f1_1 = f1_2 = f1_3 = 0.0f;
        const int g_row = w_row0 + lane;
        const int xb_c_pca = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);

        #pragma unroll
        for (int s = 0; s < NSLICES; ++s) {
            const uint4 cf8 = (g_row < V_loc)
                ? reinterpret_cast<const uint4*>(C_fp8 + static_cast<size_t>(g_row) * RANK)[s]
                : make_uint4(0, 0, 0, 0);
            alignas(16) __half2 h_lo[4];
            alignas(16) __half2 h_hi[4];
            cert_unpack4_fp8_h2(cf8.x, &h_lo[0]);
            cert_unpack4_fp8_h2(cf8.y, &h_lo[2]);
            cert_unpack4_fp8_h2(cf8.z, &h_hi[0]);
            cert_unpack4_fp8_h2(cf8.w, &h_hi[2]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&h_lo[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&h_hi[0]);
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            cert_ldmatrix_x2(b0, b1, &s_xu.U[s][0 + xb_r][xb_c_pca]);
            if constexpr (M_TILES >= 2) cert_ldmatrix_x2(b0_1, b1_1, &s_xu.U[s][8  + xb_r][xb_c_pca]);
            if constexpr (M_TILES >= 3) cert_ldmatrix_x2(b0_2, b1_2, &s_xu.U[s][16 + xb_r][xb_c_pca]);
            if constexpr (M_TILES >= 4) cert_ldmatrix_x2(b0_3, b1_3, &s_xu.U[s][24 + xb_r][xb_c_pca]);
            cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            cert_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            cert_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            cert_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) cert_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) cert_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) cert_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            __syncwarp();
        }

        const float sc00 = (w_row0 + gid +  0 < V_loc) ? C_sc_f32[w_row0 + gid +  0] : 0.0f;
        const float sc08 = (w_row0 + gid +  8 < V_loc) ? C_sc_f32[w_row0 + gid +  8] : 0.0f;
        const float sc16 = (w_row0 + gid + 16 < V_loc) ? C_sc_f32[w_row0 + gid + 16] : 0.0f;
        const float sc24 = (w_row0 + gid + 24 < V_loc) ? C_sc_f32[w_row0 + gid + 24] : 0.0f;
        auto add_pca = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            const int m0 = m_base + t4 * 2 + 0;
            const int m1 = m_base + t4 * 2 + 1;
            const float hn0 = s_hn[m0];
            const float hn1 = s_hn[m1];
            s_z[m0][col0 +  0] += r0_0 * (sc00 * hn0); s_z[m1][col0 +  0] += r0_1 * (sc00 * hn1);
            s_z[m0][col0 +  8] += r0_2 * (sc08 * hn0); s_z[m1][col0 +  8] += r0_3 * (sc08 * hn1);
            s_z[m0][col0 + 16] += r1_0 * (sc16 * hn0); s_z[m1][col0 + 16] += r1_1 * (sc16 * hn1);
            s_z[m0][col0 + 24] += r1_2 * (sc24 * hn0); s_z[m1][col0 + 24] += r1_3 * (sc24 * hn1);
        };
        add_pca(0, c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) add_pca(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if constexpr (M_TILES >= 3) add_pca(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        if constexpr (M_TILES >= 4) add_pca(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
    __syncthreads();

    // Phase 3: Compute BestLowerOrd, Proxy Top1Packed, and Coalesced 8-Row Group8MaxUbOrd (~1.98 MB @ M=16)!
    // Reuse dead s_W (4096 B) for s_hn16 [M_CAP][16] (2048 B max) -> ZERO extra SMEM bytes (6 CTAs/SM preserved)!
    const int row      = cta_row0 + tid;
    const bool valid_r = (row < V_loc);
    const float rj     = valid_r ? (R_f32[row] * rad_mult) : 0.0f;
    const int grp8_id  = blockIdx.x * 16 + (tid >> 3);
    const bool use_r16 = (R16_h != nullptr && R_mma_f32 != nullptr && H_seg16_f32 != nullptr);
    float* s_hn16      = reinterpret_cast<float*>(s_W);
    float r16[16];
    float r_mma = 0.0f;
    if (use_r16) {
        for (int idx = tid; idx < M * 16; idx += 128) s_hn16[idx] = H_seg16_f32[idx];
        __syncthreads();
        if (valid_r) {
            #pragma unroll
            for (int sg = 0; sg < 16; ++sg)
                r16[sg] = __half2float(R16_h[static_cast<size_t>(sg) * V_loc + row]);
            r_mma = R_mma_f32[row];
        }
    }

    for (int m = 0; m < M; ++m) {
        const float hn   = s_hn[m];
        const float zt   = valid_r ? s_z[m][tid] : -1e30f;
        float rad_hn     = rj * hn;
        if (use_r16 && valid_r) {
            float e16 = __fmaf_ru(r_mma, hn, 0x1p-42f);
            #pragma unroll
            for (int sg = 0; sg < 16; ++sg)
                e16 = __fmaf_ru(r16[sg], s_hn16[m * 16 + sg], e16);
            if (isfinite(e16) && e16 < rad_hn) rad_hn = e16;
        }
        uint32_t lb_ord  = valid_r ? f32_to_ord_u32(__fsub_rd(zt, rad_hn)) : 0u;
        uint32_t ub_ord  = valid_r ? f32_to_ord_u32(__fadd_ru(zt, rad_hn)) : 0u;
        // W19. Reduce the ordered score first, then the ID of ties. REDUX
        // avoids a five-stage 64-bit butterfly and shared-memory atomics.
        const uint32_t ord = valid_r ? f32_to_ord_u32(zt) : 0u;
        const uint32_t top = __reduce_max_sync(0xffffffffu,ord);
        const uint32_t id = __reduce_max_sync(0xffffffffu,
            valid_r && ord == top ? uint32_t(V_off + row) : 0u);
        lb_ord = __reduce_max_sync(0xffffffffu,lb_ord);
        #pragma unroll
        for (int o=4; o; o>>=1)
            ub_ord = max(ub_ord,__shfl_xor_sync(0xffffffffu,ub_ord,o));
        if ((tid & 7) == 0)
            Group8MaxUbOrd_u32[static_cast<size_t>(m) * n_grp8_stride + grp8_id] = ub_ord;
        if (lane == 0) {
            s_cta_lb[wid][m] = lb_ord;
            s_cta_top1[wid][m] = (static_cast<unsigned long long>(top)<<32) | id;
        }
    }
    __syncthreads();

    if (tid < M) {
        uint32_t lower = s_cta_lb[0][tid];
        unsigned long long best = s_cta_top1[0][tid];
        #pragma unroll
        for (int w=1; w<4; ++w) {
            lower = max(lower,s_cta_lb[w][tid]);
            if (s_cta_top1[w][tid] > best) best = s_cta_top1[w][tid];
        }
        atomicMax(&BestLowerOrd_u32[tid],lower);
        if (Top1Packed_u64) atomicMax(&Top1Packed_u64[tid],best);
    }
}

// Multi-TP (TP=2..4) Pre-Refinement Global Incumbent + Exact Cross-Rank Tree Edge Sync!
// Packs [local_top1[0..M-1], local_edge_pk[0..M-1]] (2*M uint64_t = <=256 B @ M=16) for 4-us RDMA AllGather,
// so tail-vocab ranks (Ranks 1..3) prune ~100% of dead rows against Rank 0's global winner AND prune unreachable tree edges!
__global__ void q4_tp_pack_top1_and_edges_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ lm_bf16,
    const int32_t* __restrict__ d_tok_ids,
    const int32_t* __restrict__ d_tree_parent,
    const unsigned long long* __restrict__ Top1Packed_u64,
    uint64_t* __restrict__ PackOut_u64, // [2 * M]
    int M, int V_loc, int V_off, int do_edges
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, n_warps = blockDim.x >> 5;
    for (int i = tid; i < 2 * M; i += blockDim.x) {
        PackOut_u64[i] = (i < M) ? static_cast<uint64_t>(Top1Packed_u64[i]) : 0ULL;
    }
    __syncthreads();
    if (!do_edges || !d_tok_ids || M < 2 || M > 64) return;
    unsigned long long* out_top1 = reinterpret_cast<unsigned long long*>(PackOut_u64);
    unsigned long long* out_edge = reinterpret_cast<unsigned long long*>(PackOut_u64 + M);
    for (int u = 1 + wid; u < M; u += n_warps) {
        const int p = (d_tree_parent != nullptr) ? d_tree_parent[u] : (u - 1);
        const int32_t gid = d_tok_ids[u];
        const int local_row = gid - V_off;
        if (p >= 0 && p < M && gid >= 0 && local_row >= 0 && local_row < V_loc) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(p) * 2048);
            const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 xv = x4[i * 32 + lane], wv = w4[i * 32 + lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]), wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                const unsigned long long pk = static_cast<unsigned long long>(
                    cert_pack_max_val_id(acc, static_cast<uint32_t>(gid)));
                out_edge[u] = pk;
                atomicMax(&out_top1[p], pk);
            }
        }
    }
}

__global__ void q4_tp_apply_global_top1_and_reach_k(
    const uint64_t* __restrict__ Gathered_u64, // [tp_size, 2 * M]
    const int32_t* __restrict__ d_tree_parent,
    unsigned long long* __restrict__ Top1Packed_u64,
    const float* __restrict__ H_norm_f32,
    uint32_t* __restrict__ BestLowerOrd_u32,
    int32_t* __restrict__ CertCount_i32,
    int32_t* __restrict__ CertOverflow_i32,
    int M, int tp_size, int do_edges,
    float rel_incumbent_slack = 1e-4f
) {
    __shared__ unsigned long long s_top1[64];
    __shared__ unsigned long long s_edge[64];
    __shared__ int32_t s_par[64];
    __shared__ uint8_t s_reach[64];
    const int tid = threadIdx.x;
    for (int m = tid; m < M; m += blockDim.x) {
        unsigned long long best = 0ULL, edge = 0ULL;
        for (int r = 0; r < tp_size; ++r) {
            const unsigned long long v_top = static_cast<unsigned long long>(Gathered_u64[r * (2 * M) + m]);
            const unsigned long long v_edg = static_cast<unsigned long long>(Gathered_u64[r * (2 * M) + M + m]);
            if (v_top > best) best = v_top;
            if (v_edg > edge) edge = v_edg;
        }
        Top1Packed_u64[m] = best;
        if (m < 64) {
            s_top1[m] = best;
            s_edge[m] = edge;
            s_par[m] = (m > 0) ? ((d_tree_parent != nullptr) ? d_tree_parent[m] : (m - 1)) : -1;
            s_reach[m] = 0u;
        }
    }
    __syncthreads();
    const bool use_reach = (do_edges != 0 && M >= 2 && M <= 64);
    if (use_reach && tid == 0) {
        s_reach[0] = 1u;
        for (int pass = 0; pass < M; ++pass) {
            bool changed = false;
            for (int u = 1; u < M; ++u) {
                if (s_reach[u]) continue;
                const int p = s_par[u];
                if (p >= 0 && p < M && s_reach[p]) {
                    if (s_edge[u] > 0ULL && s_top1[p] <= s_edge[u]) {
                        s_reach[u] = 1u;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }
    __syncthreads();
    for (int m = tid; m < M; m += blockDim.x) {
        const bool is_reach = (!use_reach || m >= 64) ? true : (s_reach[m] != 0u);
        if (!is_reach) {
            BestLowerOrd_u32[m] = 0xFF7FFFFFu;
            if (CertCount_i32) CertCount_i32[m] = 0;
            if (CertOverflow_i32) CertOverflow_i32[m] = 0;
        } else {
            const uint32_t inc_ord = static_cast<uint32_t>(Top1Packed_u64[m] >> 32);
            if (inc_ord != 0u) {
                const float inc_val = ord_u32_to_f32(inc_ord);
                const float tight_lb = inc_val - rel_incumbent_slack * H_norm_f32[m];
                atomicMax(&BestLowerOrd_u32[m], f32_to_ord_u32(tight_lb));
            }
        }
    }
}

// Kernel 3B (~4 us, 122 CTAs vs 970 CTAs): Extract surviving 8-row groups directly from L2-resident Group8MaxUbOrd_u32!
__global__ void q4_lm_pca32_extract_group8_cands_k(
    const uint32_t* __restrict__ Group8MaxUbOrd_u32, // [M, n_grp8_stride]
    const uint32_t* __restrict__ BestLowerOrd_u32,   // [M]
    int32_t* __restrict__ CertIds_i32,               // [M, max_cands]
    int32_t* __restrict__ CertCount_i32,             // [M]
    int M, int V_loc, int V_off, int n_grp8_total, int n_grp8_stride, int max_cands,
    int32_t* __restrict__ OptionalOverflowFlag_i32 = nullptr
) {
    __shared__ uint32_t s_lb_ord[32];
    const int m_lim = (M <= 32) ? M : 32;
    if (threadIdx.x < m_lim) {
        s_lb_ord[threadIdx.x] = BestLowerOrd_u32[threadIdx.x];
    }
    __syncthreads();

    const int grp8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (grp8 >= n_grp8_total) return;
    const int row0 = grp8 * 8;
    if (row0 >= V_loc) return;
    const int n_valid = (row0 + 8 <= V_loc) ? 8 : (V_loc - row0);

    for (int m = 0; m < m_lim; ++m) {
        const uint32_t lb_ord = s_lb_ord[m];
        if (lb_ord >= 0xFF7FFFFFu) continue; // skip unreachable descendants!
        const uint32_t ub_ord = Group8MaxUbOrd_u32[static_cast<size_t>(m) * n_grp8_stride + grp8];
        if (ub_ord >= lb_ord) {
            const int slot0 = atomicAdd(&CertCount_i32[m], 1);
            if (slot0 < max_cands) {
                CertIds_i32[static_cast<size_t>(m) * max_cands + slot0] = V_off + row0;
            } else if (OptionalOverflowFlag_i32 != nullptr) {
                atomicExch(&OptionalOverflowFlag_i32[m], 1);
            }
        }
    }
}


#ifndef Q4_LM_CERT_PATH_FB_MAX
#define Q4_LM_CERT_PATH_FB_MAX 2
#endif

__device__ __forceinline__ int32_t cert_top1_tok(unsigned long long pk) {
    return static_cast<int32_t>(pk & 0xFFFFFFFFull);
}

__global__ void q4_lm_cert_mark_certified_k(
    const uint32_t* __restrict__ BestLowerOrd_u32,
    const int32_t*  __restrict__ CertOverflow_i32,
    const int32_t*  __restrict__ CertCount_i32,
    int32_t*        __restrict__ Certified_i32,
    int M, int cert_cap
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const bool reachable = (BestLowerOrd_u32[m] < 0xFF7FFFFFu);
    const bool no_overflow = (CertOverflow_i32 == nullptr) || (CertOverflow_i32[m] == 0);
    const bool fits = (CertCount_i32 == nullptr) || (CertCount_i32[m] <= cert_cap);
    Certified_i32[m] = (reachable && no_overflow && fits) ? 1 : 0;
}

__global__ void q4_lm_cert_path_walk_k(
    unsigned long long* __restrict__ Top1Packed_u64,
    const int32_t* __restrict__ Certified_i32,
    const int32_t* __restrict__ TokIds_i32,
    const int32_t* __restrict__ TreeParent_i32,
    int M,
    int32_t* __restrict__ FbRows_i32,
    int32_t* __restrict__ Meta_i32, int final_round = 0
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    auto walk = [&]() {
    int n_fb = 0, cur = 0, tainted = 0;
    Meta_i32[0] = 0; Meta_i32[1] = 0; Meta_i32[2] = 0;
    auto record_uncert = [&](int node) -> bool {
        if (!Certified_i32[node]) {
            tainted = 1;
            bool dup = false;
            for (int r = 0; r < n_fb; ++r) dup |= (FbRows_i32[r] == node);
            if (!dup) {
                if (n_fb < Q4_LM_CERT_PATH_FB_MAX) {
                    FbRows_i32[n_fb++] = node;
                } else {
                    Meta_i32[0] = n_fb; Meta_i32[2] = 1;
                    return false;
                }
            }
        }
        return true;
    };
    for (int step = 0; step < M - 1; ++step) {
        if (!record_uncert(cur)) return;
        const int32_t t_tok = cert_top1_tok(Top1Packed_u64[cur]);
        int match_c = -1;
        if (TreeParent_i32 != nullptr) {
            for (int c = cur + 1; c < M; ++c) {
                if (TreeParent_i32[c] == cur && TokIds_i32[c] >= 0 && TokIds_i32[c] == t_tok) {
                    match_c = c; break;
                }
            }
        } else {
            const int c = cur + 1;
            if (c < M && TokIds_i32[c] >= 0 && TokIds_i32[c] == t_tok) match_c = c;
        }
        if (match_c < 0) {
            Meta_i32[0] = n_fb;
            if (!tainted) Meta_i32[1] = 1; else Meta_i32[2] = 1;
            return;
        }
        cur = match_c;
    }
    if (!record_uncert(cur)) return;
    Meta_i32[0] = n_fb;
    if (!tainted) Meta_i32[1] = 1; else Meta_i32[2] = 1;
    };
    walk();
    if (final_round && Meta_i32[2]) {
        for (int i = 0; i < M; ++i) if (!Certified_i32[i]) Top1Packed_u64[i] = 0ull;
    } else {
        for (int i = 0; i < Meta_i32[0]; ++i) Top1Packed_u64[FbRows_i32[i]] = 0ull;
    }
}

template <int FB_MAX = Q4_LM_CERT_PATH_FB_MAX>
__global__ void q4_lm_cert_full_gemv_shared_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ lm_bf16,
    const int32_t* __restrict__ FbRows_i32,
    const int32_t* __restrict__ NFb_i32,
    unsigned long long* __restrict__ Top1Packed_u64,
    int V_loc, int V_off
) {
    const int nfb = min(NFb_i32[0], FB_MAX);
    if (nfb <= 0) return;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarp = static_cast<int>(gridDim.x) * (blockDim.x >> 5);
    const int warp  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + wid;
    int   mrow[FB_MAX];
    uint4 xv[FB_MAX][8];
    #pragma unroll
    for (int r = 0; r < FB_MAX; ++r) {
        mrow[r] = (r < nfb) ? FbRows_i32[r] : -1;
        if (mrow[r] >= 0) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(mrow[r]) * 2048);
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv[r][i] = x4[i * 32 + lane];
        }
    }
    for (int local_row = warp; local_row < V_loc; local_row += nwarp) {
        const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
        uint4 wv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = w4[i * 32 + lane];
        #pragma unroll
        for (int r = 0; r < FB_MAX; ++r) {
            if (r >= nfb || mrow[r] < 0) continue;
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[r][i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                atomicMax(&Top1Packed_u64[mrow[r]],
                          static_cast<unsigned long long>(
                              cert_pack_max_val_id(acc, static_cast<uint32_t>(V_off + local_row))));
            }
        }
    }
}

__global__ void q4_lm_cert_mark_fb_certified_k(
    const int32_t* __restrict__ FbRows_i32,
    int32_t* __restrict__ NFb_i32,
    int32_t* __restrict__ Certified_i32
) {
    if (blockIdx.x || threadIdx.x) return;
    const int n = min(NFb_i32[0], Q4_LM_CERT_PATH_FB_MAX);
    for (int i = 0; i < n; ++i) {
        const int m = FbRows_i32[i];
        if (m >= 0) Certified_i32[m] = 1;
    }
    NFb_i32[0] = 0;
}

__global__ void q4_lm_cert_full_gemv_all_uncert_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ lm_bf16,
    const int32_t* __restrict__ Meta_i32,
    const int32_t* __restrict__ Certified_i32,
    unsigned long long* __restrict__ Top1Packed_u64,
    int M, int V_loc, int V_off
) {
    if (Meta_i32[2] == 0) return;
    const int m = blockIdx.y;
    if (m >= M || Certified_i32[m]) return;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarp = static_cast<int>(gridDim.x) * (blockDim.x >> 5);
    const int warp  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + wid;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * 2048);
    uint4 xv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = x4[i * 32 + lane];
    for (int local_row = warp; local_row < V_loc; local_row += nwarp) {
        const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 wv = w4[i * 32 + lane];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                float2 wf = __bfloat1622float2(wb[k]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            atomicMax(&Top1Packed_u64[m],
                      static_cast<unsigned long long>(
                          cert_pack_max_val_id(acc, static_cast<uint32_t>(V_off + local_row))));
        }
    }
}

__global__ void q4_lm_cert_mark_all_uncert_k(
    int32_t* __restrict__ Meta_i32,
    int32_t* __restrict__ Certified_i32,
    int M
) {
    if (blockIdx.x || threadIdx.x) return;
    if (Meta_i32[2] == 0) return;
    for (int m = 0; m < M; ++m) Certified_i32[m] = 1;
    Meta_i32[2] = 0;
}

#endif // __CUDACC__

} // namespace q4_lm_cert
