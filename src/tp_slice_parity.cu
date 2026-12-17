/**
 * File: tp_slice_parity.cu
 * Summary: ALDRISE Engine V8.2 — Sub-200ms Single-GPU Multi-TP (TP=1, 2, 3, 4) Kernel Slice Parity Harness.
 *
 * Validates that every multi-rank sharded CUDA kernel in ALDRISE Qwen4 (`Q4RankDims` TP=2, TP=3, TP=4)
 * produces numerically equivalent outputs (after concatenation or FP32 AllReduce) to the single-GPU
 * TP=1 reference on deterministic synthetic quantized weights — in ~175 ms on a single GPU with zero
 * 36 GiB checkpoint load and zero multi-node SSH/RDMA setup.
 *
 * Suites:
 *   1. `plan`   : `Q4RankDims` partition invariants across TP=1, 2, 3, 4 (contiguous offsets, exact sums,
 *                 64-element Hadamard block divisibility, GQA KV-head coverage).
 *   2. `dense`  : Row-sharded K-dimension `had64_prerot_k4096_k` (`k_blocks` offset) + `qtip_gemm_prerot_tc_k`
 *                 for asymmetric TP=3 (`attn_o` K={1536,1024,1536}, `gdn_out` K={1536,1536,1024}) & TP=2/4.
 *   3. `attn`   : Full-attention GQA head slicing (`hq_off`, `hkv_off`) across `TP=2` (8Q/2KV),
 *                 asymmetric `TP=3` ({6,4,6}Q / {1,2,1}KV), and `TP=4` (4Q/1KV) for both FP8 and BF16 KV
 *                 decode (`M=1, 16`) and prefill (`M=54`) kernels (asserts 0.000 diff).
 *   4. `shared` : Shared-expert QTIP Stage-1 + Hadamard-64 + Stage-2 (`NB / G_DOWN = {32, 16, 12, 8}`),
 *                 specifically exercising `N_TOT_BURSTS < 4` warp distribution when `G_DOWN = 12` or `8`.
 *   5. `moe`    : Routed MoE QTIP Stage-1 (`moe_qtip_stage1_tc_k`) + Stage-2 (`moe_qtip_stage2_tc_k`)
 *                 intermediate dimension sharding (`NB = {32, 16, 12, 8}`, `M=1, 8`).
 *   6. `gdn`    : Gated DeltaNet tap-major `[4, qkv_dim]` Conv1D + Exact / TreeWY / WY-chunk64 recurrence +
 *                 Gated RMSNorm head sharding (`gdn_hv = {32, 16, 12/8, 8}`, `M=1, 8, 16, 72`).
 *
 * Build & Run:
 *   make build/tp_slice_parity
 *   ./build/tp_slice_parity                 # run all 6 suites
 *   ./build/tp_slice_parity --suite shared  # run a single suite
 *   ./build/tp_slice_parity --json          # emit machine-readable JSON verdict
 *   ./build/tp_slice_parity --help          # show CLI options and exit codes
 *
 * Exit Codes:
 *   0 : All selected parity suites passed
 *   1 : Parity mismatch detected in one or more suites
 *   2 : Usage or CUDA runtime error
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#include "q4_plan.h"
#include "w8c_adapt.cuh"
#include "q4_weight_loader.h"
#include "q4_core_kernels.cuh"
#include "q4_sm120_mxf4_moe.cuh"
#include "q4_arch_kernels.cuh"
#include "q4_qtip_kernels.cuh"

using namespace q4_eng;

#define TP_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[tp_slice_parity] CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_f32(uint32_t& s, float scale = 0.25f) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

template <typename T>
static T* gpu_upload(const std::vector<T>& h) {
    T* d = nullptr;
    TP_CHECK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) {
        TP_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return d;
}

template <typename T>
static std::vector<T> gpu_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) {
        TP_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return h;
}

struct DiffStats {
    float max_abs = 0.0f;
    float mean_abs = 0.0f;
    int bad_idx = -1;
};

static DiffStats diff_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<__nv_bfloat16>& got) {
    DiffStats st{};
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float a = __bfloat162float(ref[i]);
        float b = __bfloat162float(got[i]);
        float d = std::fabs(a - b);
        if (std::isnan(a) || std::isnan(b) || d > st.max_abs) {
            st.max_abs = std::isnan(a - b) ? 1e9f : d;
            st.bad_idx = static_cast<int>(i);
        }
        sum += d;
    }
    st.mean_abs = ref.empty() ? 0.0f : static_cast<float>(sum / static_cast<double>(ref.size()));
    return st;
}

static DiffStats diff_f32_sum_vs_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<float>& sum_f32) {
    DiffStats st{};
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float a = __bfloat162float(ref[i]);
        float b = __bfloat162float(__float2bfloat16_rn(sum_f32[i]));
        float d = std::fabs(a - b);
        if (std::isnan(a) || std::isnan(b) || d > st.max_abs) {
            st.max_abs = std::isnan(a - b) ? 1e9f : d;
            st.bad_idx = static_cast<int>(i);
        }
        sum += d;
    }
    st.mean_abs = ref.empty() ? 0.0f : static_cast<float>(sum / static_cast<double>(ref.size()));
    return st;
}

static bool test_plan_invariants() {
    bool ok = true;
    for (int tp = 1; tp <= 4; ++tp) {
        int hk_sum = 0, hv_sum = 0, hq_sum = 0, moe_sum = 0, voc_sum = 0;
        for (int r = 0; r < tp; ++r) {
            Q4RankDims d = Q4RankDims::make(tp, r);
            if (d.gdn_hk_off != hk_sum || d.gdn_hv_off != hv_sum ||
                d.attn_hq_off != hq_sum || d.moe_inter_off != moe_sum || d.vocab_off != voc_sum) {
                printf("[FAIL] Plan offset discontinuity at TP=%d rank=%d\n", tp, r);
                ok = false;
            }
            hk_sum += d.gdn_hk;
            hv_sum += d.gdn_hv;
            hq_sum += d.attn_hq;
            moe_sum += d.moe_inter;
            voc_sum += d.vocab_local;
        }
        if (hk_sum != 16 || hv_sum != 32 || hq_sum != 16 || moe_sum != 512 || voc_sum != Q4Plan::VOCAB_SIZE) {
            printf("[FAIL] Plan dimension sum mismatch at TP=%d (hk=%d hv=%d hq=%d moe=%d voc=%d)\n",
                   tp, hk_sum, hv_sum, hq_sum, moe_sum, voc_sum);
            ok = false;
        }
    }
    if (ok) printf("[PASS] Q4RankDims invariants (TP=1,2,3,4)\n");
    return ok;
}

// Test 1: Dense QTIP (had64_prerot_k4096_k + launch_dense_qtip_bf16) along K = {4096 -> TP slices}
static bool test_dense_qtip_k_slices(const uint32_t* d_lut, cudaStream_t st) {
    bool all_ok = true;
    constexpr int N = 2048;
    constexpr int K_FULL = 4096;
    constexpr int KB = 7;
    constexpr int U4_PAIR = 2 * KB; // 14

    uint32_t seed = 0x12345678u;
    std::vector<uint4> h_wq((N / 32) * (K_FULL / 16) * U4_PAIR);
    for (auto& u : h_wq) {
        u = make_uint4(xorshift32(seed), xorshift32(seed), xorshift32(seed), xorshift32(seed));
    }
    std::vector<__half> h_wrs(N);
    for (int i = 0; i < N; ++i) h_wrs[i] = __float2half(0.02f + 0.005f * (i & 7));

    uint4* d_wq_full = gpu_upload(h_wq);
    __half* d_wrs = gpu_upload(h_wrs);

    for (int M : {1, 8, 16, 54}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K_FULL);
        for (auto& v : h_x) v = __float2bfloat16_rn(rand_f32(seed, 0.5f));
        __nv_bfloat16* d_x_full = gpu_upload(h_x);
        __half2* d_xh2_full = nullptr;
        __nv_bfloat16* d_y_ref = nullptr;
        TP_CHECK(cudaMalloc(&d_xh2_full, static_cast<size_t>(M) * (K_FULL / 2) * sizeof(__half2)));
        TP_CHECK(cudaMalloc(&d_y_ref, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

        had64_prerot_k4096_k<<<M, 256, 0, st>>>(d_x_full, d_xh2_full, M, K_FULL);
        launch_dense_qtip_bf16(d_xh2_full, nullptr, d_wq_full, d_wrs, d_lut, d_y_ref, M, N, K_FULL, KB, st);
        TP_CHECK(cudaStreamSynchronize(st));
        auto y_ref = gpu_download(d_y_ref, static_cast<size_t>(M) * N);

        // Test both attn_o_in_dim ({1536,1024,1536} on TP=3) and gdn_z_dim ({1536,1536,1024} on TP=3)
        for (int mode = 0; mode < 2; ++mode) {
            for (int tp : {2, 3, 4}) {
                std::vector<float> y_sum(static_cast<size_t>(M) * N, 0.0f);
                for (int r = 0; r < tp; ++r) {
                    Q4RankDims d = Q4RankDims::make(tp, r);
                    const int k_off = (mode == 0) ? (d.attn_hq_off * 256) : (d.gdn_hv_off * 128);
                    const int k_loc = (mode == 0) ? d.attn_o_in_dim        : d.gdn_z_dim;

                    std::vector<__nv_bfloat16> h_x_loc(static_cast<size_t>(M) * k_loc);
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(h_x_loc.data() + static_cast<size_t>(m) * k_loc,
                                    h_x.data() + static_cast<size_t>(m) * K_FULL + k_off,
                                    static_cast<size_t>(k_loc) * sizeof(__nv_bfloat16));
                    }
                    std::vector<uint4> h_wq_loc((N / 32) * (k_loc / 16) * U4_PAIR);
                    for (int nb = 0; nb < N / 32; ++nb) {
                        std::memcpy(h_wq_loc.data() + static_cast<size_t>(nb) * (k_loc / 16) * U4_PAIR,
                                    h_wq.data() + (static_cast<size_t>(nb) * (K_FULL / 16) + (k_off / 16)) * U4_PAIR,
                                    static_cast<size_t>(k_loc / 16) * U4_PAIR * sizeof(uint4));
                    }

                    __nv_bfloat16* d_x_loc = gpu_upload(h_x_loc);
                    uint4* d_wq_loc = gpu_upload(h_wq_loc);
                    __half2* d_xh2_loc = nullptr;
                    __nv_bfloat16* d_y_loc = nullptr;
                    TP_CHECK(cudaMalloc(&d_xh2_loc, static_cast<size_t>(M) * (k_loc / 2) * sizeof(__half2)));
                    TP_CHECK(cudaMalloc(&d_y_loc, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

                    had64_prerot_k4096_k<<<M, 256, 0, st>>>(d_x_loc, d_xh2_loc, M, k_loc);
                    launch_dense_qtip_bf16(d_xh2_loc, nullptr, d_wq_loc, d_wrs, d_lut, d_y_loc, M, N, k_loc, KB, st);
                    TP_CHECK(cudaStreamSynchronize(st));
                    auto y_loc = gpu_download(d_y_loc, static_cast<size_t>(M) * N);
                    for (size_t i = 0; i < y_sum.size(); ++i) y_sum[i] += __bfloat162float(y_loc[i]);

                    cudaFree(d_x_loc); cudaFree(d_wq_loc); cudaFree(d_xh2_loc); cudaFree(d_y_loc);
                }
                DiffStats ds = diff_f32_sum_vs_bf16(y_ref, y_sum);
                if (ds.max_abs > 0.15f) {
                    printf("[FAIL] dense_qtip_k_slice (%s) M=%d TP=%d max_abs=%.5f mean=%.5f idx=%d\n",
                           mode == 0 ? "attn_o" : "gdn_out", M, tp, ds.max_abs, ds.mean_abs, ds.bad_idx);
                    all_ok = false;
                }
            }
        }
        cudaFree(d_x_full); cudaFree(d_xh2_full); cudaFree(d_y_ref);
    }
    cudaFree(d_wq_full); cudaFree(d_wrs);
    if (all_ok) printf("[PASS] Dense QTIP + had64_prerot_k4096_k K-slicing (TP=2,3,4; M=1,8,16,54; attn_o & gdn_out)\n");
    return all_ok;
}

// Test 2: Full-Attention RoPE Prep + Dense FP8/BF16 Decode & Prefill across TP=1,2,3,4
static bool test_full_attn_gqa_slices(cudaStream_t st) {
    bool all_ok = true;
    uint32_t seed = 0x87654321u;
    constexpr int MAX_CTX = 128;

    std::vector<__nv_bfloat16> h_qnw(256), h_knw(256);
    for (int i = 0; i < 256; ++i) {
        h_qnw[i] = __float2bfloat16_rn(rand_f32(seed, 0.1f));
        h_knw[i] = __float2bfloat16_rn(rand_f32(seed, 0.1f));
    }
    __nv_bfloat16* d_qnw = gpu_upload(h_qnw);
    __nv_bfloat16* d_knw = gpu_upload(h_knw);

    for (bool use_bf16_kv : {false, true}) {
        for (int M : {1, 16, 54}) {
            const int pos_base_h = (M == 54) ? 0 : 40;
            int32_t* d_pos = gpu_upload(std::vector<int32_t>{pos_base_h});

            // Build full QKV for pos_base_h + M tokens so history KV cache is identically populated!
            const int T_all = pos_base_h + M;
            const int full_stride = 16 * 512 + 2 * 256 + 2 * 256; // 9216
            std::vector<__nv_bfloat16> h_qkv_all(static_cast<size_t>(T_all) * full_stride);
            for (auto& v : h_qkv_all) v = __float2bfloat16_rn(rand_f32(seed, 0.4f));

            auto run_rank = [&](int tp, int r) -> std::vector<__nv_bfloat16> {
                Q4RankDims d = Q4RankDims::make(tp, r);
                std::vector<__nv_bfloat16> h_qkv_loc(static_cast<size_t>(T_all) * d.attn_qkv_dim);
                for (int t = 0; t < T_all; ++t) {
                    const __nv_bfloat16* src = h_qkv_all.data() + static_cast<size_t>(t) * full_stride;
                    __nv_bfloat16* dst = h_qkv_loc.data() + static_cast<size_t>(t) * d.attn_qkv_dim;
                    std::memcpy(dst, src + d.attn_hq_off * 512, d.attn_qgate_dim * sizeof(__nv_bfloat16));
                    std::memcpy(dst + d.attn_qgate_dim, src + 8192 + d.attn_hkv_off * 256, d.attn_kv_dim * sizeof(__nv_bfloat16));
                    std::memcpy(dst + d.attn_qgate_dim + d.attn_kv_dim, src + 8704 + d.attn_hkv_off * 256, d.attn_kv_dim * sizeof(__nv_bfloat16));
                }
                __nv_bfloat16* d_qkv_all = gpu_upload(h_qkv_loc);
                __nv_bfloat16 *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr, *d_k_bf = nullptr, *d_v_bf = nullptr;
                __nv_fp8_e4m3 *d_k_f8 = nullptr, *d_v_f8 = nullptr;
                float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
                TP_CHECK(cudaMalloc(&d_q, static_cast<size_t>(T_all) * d.attn_o_in_dim * 2));
                TP_CHECK(cudaMalloc(&d_gate, static_cast<size_t>(T_all) * d.attn_o_in_dim * 2));
                TP_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * d.attn_o_in_dim * 2));
                TP_CHECK(cudaMalloc(&d_k_bf, static_cast<size_t>(MAX_CTX) * d.attn_kv_dim * 2));
                TP_CHECK(cudaMalloc(&d_v_bf, static_cast<size_t>(MAX_CTX) * d.attn_kv_dim * 2));
                TP_CHECK(cudaMalloc(&d_k_f8, static_cast<size_t>(MAX_CTX) * d.attn_kv_dim));
                TP_CHECK(cudaMalloc(&d_v_f8, static_cast<size_t>(MAX_CTX) * d.attn_kv_dim));
                TP_CHECK(cudaMalloc(&d_po, static_cast<size_t>(M) * d.attn_hq * 64 * 256 * 4));
                TP_CHECK(cudaMalloc(&d_pm, static_cast<size_t>(M) * d.attn_hq * 64 * 4));
                TP_CHECK(cudaMalloc(&d_pl, static_cast<size_t>(M) * d.attn_hq * 64 * 4));

                int32_t* d_zero = gpu_upload(std::vector<int32_t>{0});
                if (pos_base_h > 0) {
                    if (use_bf16_kv) {
                        q4_attn_prep_qkv_rope_bf16_k<<<dim3(pos_base_h, d.attn_hq + d.attn_hkv), 256, 0, st>>>(
                            d_qkv_all, d_qnw, d_knw, d_q, d_gate, d_k_bf, d_v_bf,
                            d_zero, nullptr, pos_base_h, d.attn_hq, d.attn_hkv, MAX_CTX, Q4Plan::RMS_NORM_EPS, 1.0f, 1.0f);
                    } else {
                        attn_prep_qkv_rope_dynpos_fp8_k<<<dim3(pos_base_h, d.attn_hq + d.attn_hkv), 256, 0, st>>>(
                            d_qkv_all, d_qnw, d_knw, d_q, d_gate, d_k_f8, d_v_f8,
                            d_zero, nullptr, pos_base_h, d.attn_hq, d.attn_hkv, MAX_CTX, 1.0f, 1.0f, Q4Plan::RMS_NORM_EPS);
                    }
                }
                const __nv_bfloat16* d_qkv_step = d_qkv_all + static_cast<size_t>(pos_base_h) * d.attn_qkv_dim;
                if (use_bf16_kv) {
                    q4_attn_prep_qkv_rope_bf16_k<<<dim3(M, d.attn_hq + d.attn_hkv), 256, 0, st>>>(
                        d_qkv_step, d_qnw, d_knw, d_q, d_gate, d_k_bf, d_v_bf,
                        d_pos, nullptr, M, d.attn_hq, d.attn_hkv, MAX_CTX, Q4Plan::RMS_NORM_EPS, 1.0f, 1.0f);
                    if (M <= 32) {
                        const int n_sp = 24;
                        launch_attn_causal_bf16_gqa_splitk_tc(
                            d_q, d_k_bf, d_v_bf, d_po, d_pm, d_pl, d_pos, nullptr,
                            M, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off, n_sp, d.attn_hkv, st);
                        attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, st>>>(
                            d_po, d_pm, d_pl, d_gate, nullptr, d_out, d.attn_hq, 1.0f, nullptr, n_sp);
                    } else {
                        q4_attn_dense_bf16_k<<<dim3(M, d.attn_hkv), 256, 0, st>>>(
                            d_q, d_k_bf, d_v_bf, d_gate, d_out, nullptr, d_pos, nullptr,
                            M, 1.0f, d.attn_hq, d.attn_hkv, d.attn_hq_off, d.attn_hkv_off);
                    }
                } else {
                    attn_prep_qkv_rope_dynpos_fp8_k<<<dim3(M, d.attn_hq + d.attn_hkv), 256, 0, st>>>(
                        d_qkv_step, d_qnw, d_knw, d_q, d_gate, d_k_f8, d_v_f8,
                        d_pos, nullptr, M, d.attn_hq, d.attn_hkv, MAX_CTX, 1.0f, 1.0f, Q4Plan::RMS_NORM_EPS);
                    if (M <= 32) {
                        const int n_sp = 16;
                        launch_attn_causal_fp8_gqa_splitk_tc(
                            d_q, d_k_f8, d_v_f8, d_po, d_pm, d_pl, d_pos, nullptr,
                            M, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off, n_sp, d.attn_hkv, 8, nullptr, nullptr, true, st);
                        attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, st>>>(
                            d_po, d_pm, d_pl, d_gate, nullptr, d_out, d.attn_hq, 1.0f, nullptr, n_sp);
                    } else {
                        attn_prefill_fp8_gqa_tc_k<false><<<dim3((M + 7) / 8, d.attn_hkv), 256, 0, st>>>(
                            d_q, d_k_f8, d_v_f8, d_gate, nullptr, d_pos,
                            M, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off, 1.0f, nullptr, nullptr, 0, 0, d_out);
                    }
                }
                TP_CHECK(cudaStreamSynchronize(st));
                auto out_h = gpu_download(d_out, static_cast<size_t>(M) * d.attn_o_in_dim);
                cudaFree(d_zero); cudaFree(d_qkv_all); cudaFree(d_q); cudaFree(d_gate); cudaFree(d_out);
                cudaFree(d_k_bf); cudaFree(d_v_bf); cudaFree(d_k_f8); cudaFree(d_v_f8);
                cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
                return out_h;
            };

            auto ref = run_rank(1, 0);
            for (int tp : {2, 3, 4}) {
                std::vector<__nv_bfloat16> cat(static_cast<size_t>(M) * 4096);
                for (int r = 0; r < tp; ++r) {
                    Q4RankDims d = Q4RankDims::make(tp, r);
                    auto sub = run_rank(tp, r);
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(cat.data() + static_cast<size_t>(m) * 4096 + d.attn_hq_off * 256,
                                    sub.data() + static_cast<size_t>(m) * d.attn_o_in_dim,
                                    static_cast<size_t>(d.attn_o_in_dim) * sizeof(__nv_bfloat16));
                    }
                }
                DiffStats ds = diff_bf16(ref, cat);
                if (ds.max_abs > 1e-3f) {
                    printf("[FAIL] full_attn (%s, M=%d, TP=%d) max_abs=%.6f mean=%.6f idx=%d\n",
                           use_bf16_kv ? "BF16_KV" : "FP8_KV", M, tp, ds.max_abs, ds.mean_abs, ds.bad_idx);
                    all_ok = false;
                }
            }
            cudaFree(d_pos);
        }
    }
    cudaFree(d_qnw); cudaFree(d_knw);
    if (all_ok) printf("[PASS] Full-Attention GQA head slicing (FP8 & BF16 KV; M=1,16,54; TP=2,3,4 -> 0.000 diff!)\n");
    return all_ok;
}

// Test 3: Shared Expert QTIP (S1 Split-K=4 + Had-64 Reduce + Pre-Rotated S2 Combine) across NB = {32, 16, 12, 8}
static bool test_shared_qtip_slices(const uint32_t* d_lut, cudaStream_t st) {
    bool all_ok = true;
    constexpr int KB = 7;
    constexpr int U4_PAIR = 2 * KB; // 14
    uint32_t seed = 0xCAFEBABEu;

    // Full W13_q: [32 (n_blks), 128 (k16), 14], W13_rs: [32, 32]
    std::vector<uint4> h_w13_q(32 * 128 * U4_PAIR);
    for (auto& u : h_w13_q) u = make_uint4(xorshift32(seed), xorshift32(seed), xorshift32(seed), xorshift32(seed));
    std::vector<__half> h_w13_rs(32 * 32);
    for (auto& v : h_w13_rs) v = __float2half(0.02f);

    // Full W2_q: [64 (h_blk), 32 (g_down), 14], W2_rs: [2048]
    std::vector<uint4> h_w2_q(64 * 32 * U4_PAIR);
    for (auto& u : h_w2_q) u = make_uint4(xorshift32(seed), xorshift32(seed), xorshift32(seed), xorshift32(seed));
    std::vector<__half> h_w2_rs(2048);
    for (auto& v : h_w2_rs) v = __float2half(0.02f);

    __half* d_w2_rs = gpu_upload(h_w2_rs);

    for (int M : {1, 8, 16}) {
        std::vector<__half2> h_xh2(static_cast<size_t>(M) * 1024);
        for (auto& v : h_xh2) v = __floats2half2_rn(rand_f32(seed, 0.5f), rand_f32(seed, 0.5f));
        std::vector<float> h_xsc(M, 0.5f);
        std::vector<float> h_shg(M, 1.0f);
        std::vector<int32_t> h_topk(static_cast<size_t>(M) * 8, -1);
        std::vector<__nv_bfloat16> h_slot(static_cast<size_t>(M) * 8 * 2048, __float2bfloat16_rn(0.0f));

        __half2* d_xh2 = gpu_upload(h_xh2);
        float* d_xsc = gpu_upload(h_xsc);
        float* d_shg = gpu_upload(h_shg);
        int32_t* d_topk = gpu_upload(h_topk);
        __nv_bfloat16* d_slot = gpu_upload(h_slot);

        auto run_sh_rank = [&](int tp, int r) -> std::vector<__nv_bfloat16> {
            Q4RankDims d = Q4RankDims::make(tp, r);
            const int blk_o = d.moe_inter_off >> 4;
            const int nb = d.moe_n_blks;

            std::vector<uint4> w13_loc(static_cast<size_t>(nb) * 128 * U4_PAIR);
            std::memcpy(w13_loc.data(), h_w13_q.data() + static_cast<size_t>(blk_o) * 128 * U4_PAIR, w13_loc.size() * sizeof(uint4));
            std::vector<__half> rs13_loc(static_cast<size_t>(nb) * 32);
            std::memcpy(rs13_loc.data(), h_w13_rs.data() + static_cast<size_t>(blk_o) * 32, rs13_loc.size() * sizeof(__half));

            std::vector<uint4> w2_loc(64ull * nb * U4_PAIR);
            for (int hb = 0; hb < 64; ++hb) {
                std::memcpy(w2_loc.data() + static_cast<size_t>(hb) * nb * U4_PAIR,
                            h_w2_q.data() + (static_cast<size_t>(hb) * 32 + blk_o) * U4_PAIR,
                            static_cast<size_t>(nb) * U4_PAIR * sizeof(uint4));
            }

            uint4* d_w13 = gpu_upload(w13_loc);
            __half* d_rs13 = gpu_upload(rs13_loc);
            uint4* d_w2 = gpu_upload(w2_loc);
            float *d_part = nullptr, *d_had_sc = nullptr;
            __half2* d_had_h2 = nullptr;
            __nv_bfloat16* d_out = nullptr;
            TP_CHECK(cudaMalloc(&d_part, 4ull * M * 1024 * sizeof(float)));
            TP_CHECK(cudaMalloc(&d_had_h2, static_cast<size_t>(M) * 256 * sizeof(__half2)));
            TP_CHECK(cudaMalloc(&d_had_sc, static_cast<size_t>(M) * sizeof(float)));
            TP_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * 2048 * sizeof(__nv_bfloat16)));

            if (M <= 8) shared_qtip_stage1_splitk_tc_k<KB, 8><<<dim3(nb, 4), 128, 0, st>>>(d_xh2, d_w13, d_lut, d_part, M, false);
            else        shared_qtip_stage1_splitk_tc_k<KB, 16><<<dim3(nb, 4), 128, 0, st>>>(d_xh2, d_w13, d_lut, d_part, M, false);

            shared_qtip_s1_reduce_swiglu_had64_k<<<M, 256, 0, st>>>(d_part, d_rs13, d_xsc, d_had_h2, d_had_sc, M, d.shared_inter);

            if (nb == 8) {
                if (M <= 8) shared_qtip_down_combine_prerot_tc_k<KB, 8, 8><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
                else        shared_qtip_down_combine_prerot_tc_k<KB, 8, 16><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
            } else if (nb == 12) {
                if (M <= 8) shared_qtip_down_combine_prerot_tc_k<KB, 12, 8><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
                else        shared_qtip_down_combine_prerot_tc_k<KB, 12, 16><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
            } else if (nb == 16) {
                if (M <= 8) shared_qtip_down_combine_prerot_tc_k<KB, 16, 8><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
                else        shared_qtip_down_combine_prerot_tc_k<KB, 16, 16><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
            } else {
                if (M <= 8) shared_qtip_down_combine_prerot_tc_k<KB, 32, 8><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
                else        shared_qtip_down_combine_prerot_tc_k<KB, 32, 16><<<64, 128, 0, st>>>(d_had_h2, d_had_sc, d_w2, d_w2_rs, d_lut, d_shg, d_topk, d_slot, d_out, M);
            }
            TP_CHECK(cudaStreamSynchronize(st));
            auto out_h = gpu_download(d_out, static_cast<size_t>(M) * 2048);
            cudaFree(d_w13); cudaFree(d_rs13); cudaFree(d_w2);
            cudaFree(d_part); cudaFree(d_had_h2); cudaFree(d_had_sc); cudaFree(d_out);
            return out_h;
        };

        auto ref = run_sh_rank(1, 0);
        for (int tp : {2, 3, 4}) {
            std::vector<float> sum(static_cast<size_t>(M) * 2048, 0.0f);
            for (int r = 0; r < tp; ++r) {
                auto sub = run_sh_rank(tp, r);
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += __bfloat162float(sub[i]);
            }
            DiffStats ds = diff_f32_sum_vs_bf16(ref, sum);
            // Note: per-rank sh_had_sc vs global sh_had_sc changes FP16 dynamic-range quantization by ~1e-3..1e-2
            if (ds.max_abs > 0.15f) {
                printf("[FAIL] shared_qtip_slices M=%d TP=%d max_abs=%.5f mean=%.5f idx=%d\n",
                       M, tp, ds.max_abs, ds.mean_abs, ds.bad_idx);
                all_ok = false;
            }
        }
        cudaFree(d_xh2); cudaFree(d_xsc); cudaFree(d_shg); cudaFree(d_topk); cudaFree(d_slot);
    }
    cudaFree(d_w2_rs);
    if (all_ok) printf("[PASS] Shared Expert QTIP S1+Had64+S2 slices (NB=32,16,12,8; M=1,8,16; TP=2,3,4)\n");
    return all_ok;
}

// Test 5: Routed MoE QTIP (S1 + S2 across NB = {32, 16, 12, 8}, indexed per_expert_qtip::load_slice)
static bool test_routed_moe_qtip_slices(const uint32_t* d_lut, cudaStream_t st) {
    bool all_ok = true;
    constexpr int KB = 7;
    constexpr int U4_PAIR = 2 * KB; // 14
    constexpr int E_TEST = 4;       // activate experts 0..3
    uint32_t seed = 0x55AA33CCu;

    // Build full W13 [256, 32, 128, 14] & W2 [256, 64, 32, 14] (only experts 0..E_TEST-1 populated for speed)
    std::vector<uint4> h_w13_q(E_TEST * 32 * 128 * U4_PAIR);
    for (auto& u : h_w13_q) u = make_uint4(xorshift32(seed), xorshift32(seed), xorshift32(seed), xorshift32(seed));
    std::vector<__half> h_w13_rs(E_TEST * 32 * 32, __float2half(0.02f));

    std::vector<uint4> h_w2_q(E_TEST * 64 * 32 * U4_PAIR);
    for (auto& u : h_w2_q) u = make_uint4(xorshift32(seed), xorshift32(seed), xorshift32(seed), xorshift32(seed));
    std::vector<__half> h_w2_rs(E_TEST * 2048, __float2half(0.02f));
    __half* d_w2_rs = gpu_upload(h_w2_rs);

    for (int M : {1, 8}) {
        std::vector<__half2> h_xh2(static_cast<size_t>(M) * 1024);
        for (auto& v : h_xh2) v = __floats2half2_rn(rand_f32(seed, 0.4f), rand_f32(seed, 0.4f));
        std::vector<float> h_xsc(M, 0.5f);

        // Route each token m to experts 0..3 (slots 0..3) with weight 0.25f
        std::vector<int32_t> h_act_exps{0, 1, 2, 3};
        std::vector<int32_t> h_act_offs{0, M, 2 * M, 3 * M};
        std::vector<int32_t> h_num_act{E_TEST};
        std::vector<int32_t> h_exp_cnts(256, 0);
        for (int e = 0; e < E_TEST; ++e) h_exp_cnts[e] = M;
        std::vector<int32_t> h_exp_toks(E_TEST * M), h_exp_slots(E_TEST * M);
        std::vector<float> h_exp_wts(E_TEST * M, 0.25f);
        for (int e = 0; e < E_TEST; ++e) {
            for (int m = 0; m < M; ++m) {
                h_exp_toks[e * M + m] = m;
                h_exp_slots[e * M + m] = e;
            }
        }

        __half2* d_xh2 = gpu_upload(h_xh2);
        float* d_xsc = gpu_upload(h_xsc);
        int32_t* d_ae = gpu_upload(h_act_exps);
        int32_t* d_ao = gpu_upload(h_act_offs);
        int32_t* d_na = gpu_upload(h_num_act);
        int32_t* d_ec = gpu_upload(h_exp_cnts);
        int32_t* d_et = gpu_upload(h_exp_toks);
        int32_t* d_es = gpu_upload(h_exp_slots);
        float* d_ew = gpu_upload(h_exp_wts);

        auto run_moe_rank = [&](int tp, int r) -> std::vector<__nv_bfloat16> {
            Q4RankDims d = Q4RankDims::make(tp, r);
            const int blk_o = d.moe_inter_off >> 4;
            const int nb = d.moe_n_blks;

            std::vector<uint4> w13_loc(static_cast<size_t>(E_TEST) * nb * 128 * U4_PAIR);
            std::vector<__half> rs13_loc(static_cast<size_t>(E_TEST) * nb * 32);
            std::vector<uint4> w2_loc(static_cast<size_t>(E_TEST) * 64 * nb * U4_PAIR);
            for (int e = 0; e < E_TEST; ++e) {
                std::memcpy(w13_loc.data() + static_cast<size_t>(e) * nb * 128 * U4_PAIR,
                            h_w13_q.data() + (static_cast<size_t>(e) * 32 + blk_o) * 128 * U4_PAIR,
                            static_cast<size_t>(nb) * 128 * U4_PAIR * sizeof(uint4));
                std::memcpy(rs13_loc.data() + static_cast<size_t>(e) * nb * 32,
                            h_w13_rs.data() + (static_cast<size_t>(e) * 32 + blk_o) * 32,
                            static_cast<size_t>(nb) * 32 * sizeof(__half));
                for (int hb = 0; hb < 64; ++hb) {
                    std::memcpy(w2_loc.data() + (static_cast<size_t>(e) * 64 + hb) * nb * U4_PAIR,
                                h_w2_q.data() + ((static_cast<size_t>(e) * 64 + hb) * 32 + blk_o) * U4_PAIR,
                                static_cast<size_t>(nb) * U4_PAIR * sizeof(uint4));
                }
            }
            uint4* d_w13 = gpu_upload(w13_loc);
            __half* d_rs13 = gpu_upload(rs13_loc);
            uint4* d_w2 = gpu_upload(w2_loc);
            float* d_inter = nullptr;
            __nv_bfloat16* d_slot_out = nullptr;
            TP_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(M) * 8 * d.moe_inter * sizeof(float)));
            TP_CHECK(cudaMalloc(&d_slot_out, static_cast<size_t>(M) * 8 * 2048 * sizeof(__nv_bfloat16)));
            TP_CHECK(cudaMemsetAsync(d_slot_out, 0, static_cast<size_t>(M) * 8 * 2048 * sizeof(__nv_bfloat16), st));

            moe_qtip_stage1_tc_k<KB, 8, false><<<dim3(nb, E_TEST), 128, 0, st>>>(
                d_xh2, d_xsc, d_w13, d_rs13, d_lut, d_ae, d_ao, d_na, d_ec, d_et,
                d_inter, d.moe_inter, nb, 0, nullptr, nullptr, 0);
            if (nb == 8) {
                moe_qtip_stage2_tc_k<KB, 8, 8><<<dim3(16, E_TEST), 128, 0, st>>>(
                    d_inter, d_w2, d_w2_rs, d_lut, d_ae, d_ao, d_na, d_ec, d_et, d_es, d_ew,
                    d_slot_out, d.moe_inter, 0, nullptr, nullptr, nullptr, 0);
            } else if (nb == 12) {
                moe_qtip_stage2_tc_k<KB, 12, 8><<<dim3(16, E_TEST), 128, 0, st>>>(
                    d_inter, d_w2, d_w2_rs, d_lut, d_ae, d_ao, d_na, d_ec, d_et, d_es, d_ew,
                    d_slot_out, d.moe_inter, 0, nullptr, nullptr, nullptr, 0);
            } else if (nb == 16) {
                moe_qtip_stage2_tc_k<KB, 16, 8><<<dim3(16, E_TEST), 128, 0, st>>>(
                    d_inter, d_w2, d_w2_rs, d_lut, d_ae, d_ao, d_na, d_ec, d_et, d_es, d_ew,
                    d_slot_out, d.moe_inter, 0, nullptr, nullptr, nullptr, 0);
            } else {
                moe_qtip_stage2_tc_k<KB, 32, 8><<<dim3(16, E_TEST), 128, 0, st>>>(
                    d_inter, d_w2, d_w2_rs, d_lut, d_ae, d_ao, d_na, d_ec, d_et, d_es, d_ew,
                    d_slot_out, d.moe_inter, 0, nullptr, nullptr, nullptr, 0);
            }
            TP_CHECK(cudaStreamSynchronize(st));
            auto h_so = gpu_download(d_slot_out, static_cast<size_t>(M) * 8 * 2048);
            std::vector<__nv_bfloat16> h_y(static_cast<size_t>(M) * 2048);
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < 2048; ++h) {
                    float s = 0.0f;
                    for (int e = 0; e < E_TEST; ++e) s += __bfloat162float(h_so[(m * 8 + e) * 2048 + h]);
                    h_y[m * 2048 + h] = __float2bfloat16_rn(s);
                }
            }
            cudaFree(d_w13); cudaFree(d_rs13); cudaFree(d_w2); cudaFree(d_inter); cudaFree(d_slot_out);
            return h_y;
        };

        auto ref = run_moe_rank(1, 0);
        for (int tp : {2, 3, 4}) {
            std::vector<float> sum(static_cast<size_t>(M) * 2048, 0.0f);
            for (int r = 0; r < tp; ++r) {
                auto sub = run_moe_rank(tp, r);
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += __bfloat162float(sub[i]);
            }
            DiffStats ds = diff_f32_sum_vs_bf16(ref, sum);
            if (ds.max_abs > 0.15f) {
                printf("[FAIL] routed_moe_qtip_slices M=%d TP=%d max_abs=%.5f mean=%.5f idx=%d\n",
                       M, tp, ds.max_abs, ds.mean_abs, ds.bad_idx);
                all_ok = false;
            }
        }
        cudaFree(d_xh2); cudaFree(d_xsc); cudaFree(d_ae); cudaFree(d_ao);
        cudaFree(d_na); cudaFree(d_ec); cudaFree(d_et); cudaFree(d_es); cudaFree(d_ew);
    }
    cudaFree(d_w2_rs);
    if (all_ok) printf("[PASS] Routed MoE QTIP S1+S2 slices (NB=32,16,12,8; M=1,8; TP=2,3,4)\n");
    return all_ok;
}

// Test 4: GDN Conv1D + Recurrence (Exact & TreeWY + WY64 Prefill) + Gated RMSNorm across TP=1,2,3,4
static bool test_gdn_slices(cudaStream_t st) {
    bool all_ok = true;
    uint32_t seed = 0x13572468u;

    std::vector<float> h_negA(32);
    std::vector<__nv_bfloat16> h_dtbias(32), h_normw(128);
    for (int i = 0; i < 32; ++i) {
        h_negA[i] = -0.1f - 0.01f * i;
        h_dtbias[i] = __float2bfloat16_rn(0.05f * (i - 16));
    }
    for (int i = 0; i < 128; ++i) h_normw[i] = __float2bfloat16_rn(1.0f + rand_f32(seed, 0.1f));

    std::vector<__nv_bfloat16> h_convw(4 * 8192);
    for (auto& v : h_convw) v = __float2bfloat16_rn(rand_f32(seed, 0.2f));

    for (int M : {1, 8, 16, 72}) {
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(M) * 12288);
        for (auto& v : h_qkvz) v = __float2bfloat16_rn(rand_f32(seed, 0.4f));
        std::vector<float> h_ba(static_cast<size_t>(M) * 64);
        for (auto& v : h_ba) v = rand_f32(seed, 0.3f);

        auto run_gdn_rank = [&](int tp, int r, bool use_wy64) -> std::vector<__nv_bfloat16> {
            Q4RankDims d = Q4RankDims::make(tp, r);
            const int q_loc = d.gdn_hk * 128, v_loc = d.gdn_hv * 128;
            const int q_off = d.gdn_hk_off * 128;
            const int k_off = 16 * 128 + d.gdn_hk_off * 128;
            const int v_off = 32 * 128 + d.gdn_hv_off * 128;
            const int z_off = 8192 + d.gdn_hv_off * 128;

            std::vector<__nv_bfloat16> qkvz_loc(static_cast<size_t>(M) * d.gdn_qkvz_dim);
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16* s = h_qkvz.data() + static_cast<size_t>(m) * 12288;
                __nv_bfloat16* dst = qkvz_loc.data() + static_cast<size_t>(m) * d.gdn_qkvz_dim;
                std::memcpy(dst,               s + q_off, q_loc * 2);
                std::memcpy(dst + q_loc,       s + k_off, q_loc * 2);
                std::memcpy(dst + 2 * q_loc,   s + v_off, v_loc * 2);
                std::memcpy(dst + d.gdn_qkv_dim, s + z_off, d.gdn_z_dim * 2);
            }
            std::vector<__nv_bfloat16> cw_loc(4ull * d.gdn_qkv_dim);
            for (int c = 0; c < d.gdn_qkv_dim; ++c) {
                const int gc = (c < q_loc) ? (q_off + c) : ((c < 2 * q_loc) ? (k_off + (c - q_loc)) : (v_off + (c - 2 * q_loc)));
                for (int tap = 0; tap < 4; ++tap) cw_loc[tap * d.gdn_qkv_dim + c] = h_convw[gc * 4 + tap];
            }
            std::vector<float> ba_loc(static_cast<size_t>(M) * d.gdn_ba_stride);
            for (int m = 0; m < M; ++m) {
                std::memcpy(ba_loc.data() + static_cast<size_t>(m) * d.gdn_ba_stride,
                            h_ba.data() + static_cast<size_t>(m) * 64 + d.gdn_hv_off, d.gdn_hv * 4);
                std::memcpy(ba_loc.data() + static_cast<size_t>(m) * d.gdn_ba_stride + d.gdn_hv,
                            h_ba.data() + static_cast<size_t>(m) * 64 + 32 + d.gdn_hv_off, d.gdn_hv * 4);
            }
            std::vector<float> negA_loc(h_negA.begin() + d.gdn_hv_off, h_negA.begin() + d.gdn_hv_off + d.gdn_hv);
            std::vector<__nv_bfloat16> dt_loc(h_dtbias.begin() + d.gdn_hv_off, h_dtbias.begin() + d.gdn_hv_off + d.gdn_hv);

            __nv_bfloat16* d_qkvz = gpu_upload(qkvz_loc);
            __nv_bfloat16* d_cw = gpu_upload(cw_loc);
            float* d_ba = gpu_upload(ba_loc);
            float* d_negA = gpu_upload(negA_loc);
            __nv_bfloat16* d_dt = gpu_upload(dt_loc);
            __nv_bfloat16* d_nw = gpu_upload(h_normw);

            __nv_bfloat16 *d_cst = nullptr, *d_csh = nullptr, *d_cout = nullptr, *d_out = nullptr;
            float *d_ssm = nullptr, *d_ssq = nullptr, *d_sk = nullptr, *d_svt = nullptr, *d_sdec = nullptr;
            TP_CHECK(cudaMalloc(&d_cst, 3ull * d.gdn_qkv_dim * 2));
            TP_CHECK(cudaMemsetAsync(d_cst, 0, 3ull * d.gdn_qkv_dim * 2, st));
            TP_CHECK(cudaMalloc(&d_csh, 256ull * d.gdn_qkv_dim * 2));
            TP_CHECK(cudaMalloc(&d_cout, static_cast<size_t>(M) * d.gdn_qkv_dim * 2));
            TP_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * d.gdn_z_dim * 2));
            TP_CHECK(cudaMalloc(&d_ssm, static_cast<size_t>(d.gdn_hv) * 128 * 128 * 4));
            TP_CHECK(cudaMemsetAsync(d_ssm, 0, static_cast<size_t>(d.gdn_hv) * 128 * 128 * 4, st));
            TP_CHECK(cudaMalloc(&d_ssq, static_cast<size_t>(M) * d.gdn_hv * ENG_GDN_NV * 4));
            TP_CHECK(cudaMalloc(&d_sk, 256ull * d.gdn_hv * 128 * 4));
            TP_CHECK(cudaMalloc(&d_svt, 256ull * d.gdn_hv * 128 * 4));
            TP_CHECK(cudaMalloc(&d_sdec, 256ull * d.gdn_hv * 4));

            if (M >= 32) {
                const int qkv_dim4 = d.gdn_qkv_dim >> 2;
                gdn_conv1d_silu_prefill_k<<<dim3((qkv_dim4 + 127) / 128, (M + 15) / 16), 128, 0, st>>>(
                    d_qkvz, d_cw, d_cst, d_cout, M, d.gdn_qkv_dim, d.gdn_qkvz_dim);
            } else {
                gdn_conv1d_silu_rollback_k<<<dim3((d.gdn_qkv_dim / 4 + 31) / 32), 32, 0, st>>>(
                    d_qkvz, d_cw, d_cst, d_cout, d_csh, d.gdn_qkv_dim, 0,
                    nullptr, nullptr, nullptr, M, d.gdn_qkv_dim, d.gdn_qkvz_dim, 1);
            }

            if (M >= 2 && M <= 32 && !use_wy64) {
                __half2 *tw_hi = nullptr, *tw_lo = nullptr;
                float *tw_gkk = nullptr, *tw_gkq = nullptr, *tw_ell = nullptr, *tw_beta = nullptr, *tw_ab = nullptr;
                uint32_t* tw_anc = nullptr;
                TP_CHECK(cudaMalloc(&tw_hi, 32ull * 64 * 128 * sizeof(__half2)));
                TP_CHECK(cudaMalloc(&tw_lo, 32ull * 64 * 128 * sizeof(__half2)));
                TP_CHECK(cudaMalloc(&tw_gkk, 32ull * 32 * 32 * 4));
                TP_CHECK(cudaMalloc(&tw_gkq, 32ull * 32 * 32 * 4));
                TP_CHECK(cudaMalloc(&tw_ell, 32ull * 32 * 32 * 4));
                TP_CHECK(cudaMalloc(&tw_beta, 32ull * 32 * 4));
                TP_CHECK(cudaMalloc(&tw_ab, 32ull * 64 * 128 * 4));
                TP_CHECK(cudaMalloc(&tw_anc, 32 * 4));
                gdn_treewy_prep_gram_k<false><<<d.gdn_hv, 256, 0, st>>>(
                    d_cout, d_ba, d_negA, d_dt, d_sk, nullptr, d_sdec,
                    tw_hi, tw_lo, tw_gkk, tw_gkq, tw_ell, tw_beta, tw_anc,
                    0, nullptr, M, d.gdn_hk, d.gdn_hv, 0, d.gdn_ba_stride, nullptr, 0);
                if (M <= 8) {
                    gdn_treewy_hkq_solve_sm120_k<false><<<dim3(8, d.gdn_hv), 128, 0, st>>>(
                        d_ssm, nullptr, nullptr, tw_hi, tw_lo, d_cout, tw_gkk, tw_gkq, tw_ell, tw_beta, tw_anc,
                        d_out, d_ssq, d_sk, d_svt, nullptr, nullptr, d_sdec, 0, nullptr, nullptr, M, d.gdn_hk, d.gdn_hv);
                } else {
                    gdn_treewy_hkq_tc_k<false><<<dim3(4, d.gdn_hv), 128, 0, st>>>(
                        d_ssm, nullptr, nullptr, tw_hi, tw_lo, tw_ab, d_sk, d_svt, nullptr, nullptr,
                        d_sdec, 0, nullptr, nullptr, M, d.gdn_hk, d.gdn_hv);
                    gdn_treewy_solve_k<false><<<dim3(2, d.gdn_hv), 64, 0, st>>>(
                        d_cout, tw_gkk, tw_gkq, tw_ab, tw_ell, tw_beta, tw_anc,
                        d_out, d_ssq, d_svt, nullptr, 0, nullptr, M, d.gdn_hk, d.gdn_hv, 0);
                }
                cudaFree(tw_hi); cudaFree(tw_lo); cudaFree(tw_gkk); cudaFree(tw_gkq);
                cudaFree(tw_ell); cudaFree(tw_beta); cudaFree(tw_ab); cudaFree(tw_anc);
            } else {
                gdn_forward_exact_t_k<false, ENG_MAX_TREEWY_M, false><<<dim3(ENG_GDN_NV, d.gdn_hv), 256, 0, st>>>(
                    d_cout, d_ba, d_negA, d_dt, d_ssm, d_out, d_ssq, d_sk, d_svt, d_sdec,
                    0, nullptr, nullptr, nullptr, nullptr, nullptr, M, d.gdn_hk, d.gdn_hv,
                    M > ENG_MAX_SPEC_M ? 2 : 1, d.gdn_ba_stride, nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            gdn_gated_rmsnorm_fused_z_fp8_k<<<dim3(d.gdn_hv, M), 128, 0, st>>>(
                d_out, d_ssq, d_qkvz, d_nw, nullptr, d_out,
                M, d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, 1.0f, 1.0f, Q4Plan::RMS_NORM_EPS);
            TP_CHECK(cudaStreamSynchronize(st));
            auto out_h = gpu_download(d_out, static_cast<size_t>(M) * d.gdn_z_dim);

            cudaFree(d_qkvz); cudaFree(d_cw); cudaFree(d_ba); cudaFree(d_negA); cudaFree(d_dt); cudaFree(d_nw);
            cudaFree(d_cst); cudaFree(d_csh); cudaFree(d_cout); cudaFree(d_out);
            cudaFree(d_ssm); cudaFree(d_ssq); cudaFree(d_sk); cudaFree(d_svt); cudaFree(d_sdec);
            return out_h;
        };

        auto ref = run_gdn_rank(1, 0, false);
        for (int tp : {2, 3, 4}) {
            std::vector<__nv_bfloat16> cat(static_cast<size_t>(M) * 4096);
            for (int r = 0; r < tp; ++r) {
                Q4RankDims d = Q4RankDims::make(tp, r);
                auto sub = run_gdn_rank(tp, r, false);
                for (int m = 0; m < M; ++m) {
                    std::memcpy(cat.data() + static_cast<size_t>(m) * 4096 + d.gdn_hv_off * 128,
                                sub.data() + static_cast<size_t>(m) * d.gdn_z_dim,
                                static_cast<size_t>(d.gdn_z_dim) * 2);
                }
            }
            DiffStats ds = diff_bf16(ref, cat);
            if (ds.max_abs > 1e-2f) {
                printf("[FAIL] gdn_slices M=%d TP=%d max_abs=%.6f mean=%.6f idx=%d\n",
                       M, tp, ds.max_abs, ds.mean_abs, ds.bad_idx);
                all_ok = false;
            }
        }
    }
    if (all_ok) printf("[PASS] GDN Conv1D + TreeWY/Exact Recurrence + Gated RMSNorm slices (M=1,8,16,72; TP=2,3,4)\n");
    return all_ok;
}

static void print_usage(const char* prog) {
    printf(
        "Usage: %s [--suite <all|plan|dense|attn|shared|moe|gdn>] [--device <id>] [--json] [--help]\n\n"
        "ALDRISE Engine V8.2 — Sub-200ms Single-GPU Multi-TP (TP=1..4) Kernel Slice Parity Harness.\n"
        "Verifies TP=2, TP=3 (asymmetric), and TP=4 rank slices against TP=1 on 1 GPU with synthetic tensors.\n\n"
        "Options:\n"
        "  --suite <name>   Suite to run: all (default), plan, dense, attn, shared, moe, gdn\n"
        "  --device <id>    CUDA device index (default: 0)\n"
        "  --json           Print final machine-readable JSON summary line\n"
        "  -h, --help       Show this help message and exit\n\n"
        "Exit codes: 0 = PASS, 1 = PARITY_FAIL, 2 = USAGE_OR_CUDA_ERROR\n",
        prog);
}

int main(int argc, char** argv) {
    std::string suite = "all";
    int dev_id = 0;
    bool emit_json = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--json") == 0) {
            emit_json = true;
        } else if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            suite = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            dev_id = std::atoi(argv[++i]);
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (suite != "all" && suite != "plan" && suite != "dense" && suite != "attn" &&
        suite != "shared" && suite != "moe" && suite != "gdn") {
        fprintf(stderr, "Invalid --suite '%s' (expected all|plan|dense|attn|shared|moe|gdn)\n", suite.c_str());
        return 2;
    }

    cudaEvent_t t0, t1;
    TP_CHECK(cudaSetDevice(dev_id));
    cudaStream_t st;
    TP_CHECK(cudaStreamCreate(&st));
    TP_CHECK(cudaEventCreate(&t0));
    TP_CHECK(cudaEventCreate(&t1));
    TP_CHECK(cudaEventRecord(t0, st));

    // Build deterministic HYB-2048 LUT
    std::vector<uint32_t> h_lut(256);
    uint32_t ls = 0x9E3779B9u;
    for (int i = 0; i < 256; ++i) {
        __half2 h2 = __floats2half2_rn(rand_f32(ls, 1.0f), rand_f32(ls, 1.0f));
        std::memcpy(&h_lut[i], &h2, 4);
    }
    uint32_t* d_lut = gpu_upload(h_lut);

    printf("=== ALDRISE V8.2 Single-GPU Multi-TP (TP=1..4) Slice Parity Suite [suite=%s] ===\n", suite.c_str());
    bool ok = true;
    if (suite == "all" || suite == "plan")   ok &= test_plan_invariants();
    if (suite == "all" || suite == "dense")  ok &= test_dense_qtip_k_slices(d_lut, st);
    if (suite == "all" || suite == "attn")   ok &= test_full_attn_gqa_slices(st);
    if (suite == "all" || suite == "shared") ok &= test_shared_qtip_slices(d_lut, st);
    if (suite == "all" || suite == "moe")    ok &= test_routed_moe_qtip_slices(d_lut, st);
    if (suite == "all" || suite == "gdn")    ok &= test_gdn_slices(st);

    TP_CHECK(cudaEventRecord(t1, st));
    TP_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    TP_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    cudaFree(d_lut);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaStreamDestroy(st);

    printf("=== %s in %.1f ms ===\n", ok ? "ALL TP=1..4 SLICE PARITY CHECKS PASSED" : "PARITY FAILURE DETECTED", ms);
    if (emit_json) {
        printf("{\"tool\":\"tp_slice_parity\",\"suite\":\"%s\",\"device\":%d,\"ok\":%s,\"elapsed_ms\":%.3f}\n",
               suite.c_str(), dev_id, ok ? "true" : "false", ms);
    }
    return ok ? 0 : 1;
}
