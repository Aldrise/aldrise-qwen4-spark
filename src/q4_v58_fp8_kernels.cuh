// ALDRISE Engine V5.8 — Fast sm_121a / sm_120a Zero-Spill 128B-Cacheline-Coalesced FP8 Decode Kernels (M <= 24)
// Every global weight & activation load uses lr4 = lane >> 3, lc8 = lane & 7 (8 consecutive uint4s = 128 contiguous bytes
// = 100.0% DRAM cacheline utilization, zero sector overfetch, zero L2 thrashing!) feeding m16n8k32.f32.e4m3.e4m3.f32!

#pragma once

#include "q4_core_kernels.cuh"

namespace q4_eng {

// Plain 128B streaming load without 256B over-prefetch when splits/rows are 128B-tiled
__device__ __forceinline__ uint4 eng_ld_128b_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

// Dynamic per-row BF16 -> FP8 E4M3 quantization (used for Layer-1 PLE ple_emb [M, 2048])
// Grid: dim3(M), Block: 256
__global__ void __launch_bounds__(256, 4)
q4_prescale_bf16_to_fp8_k(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    __nv_fp8_e4m3* __restrict__ X_fp8,        // [M, K]
    float* __restrict__ X_sc,                 // [M]
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int k8 = K >> 3;
    const uint4* px = reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(m) * K);

    // Index/pointer setup above is predecessor-independent -> only wait before touching X_bf16.
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    float am = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 v = px[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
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
            const float sc = fmaxf(v * (1.0f / 448.0f), 1e-8f);
            sw[0] = sc;
            X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = 1.0f / sw[0];
    uint2* dst = reinterpret_cast<uint2*>(X_fp8 + static_cast<int64_t>(m) * K);
    for (int i = tid; i < k8; i += 256) {
        const uint4 v = px[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        __nv_fp8_e4m3 q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            q[2 * j + 0] = eng_f32_to_fp8_clamp(f.x * inv);
            q[2 * j + 1] = eng_f32_to_fp8_clamp(f.y * inv);
        }
        uint2 out_u2;
        memcpy(&out_u2, q, sizeof(uint2));
        dst[i] = out_u2;
    }
}

// ============================================================================
// 1. 128B-Cacheline-Coalesced Contiguous-Warp Split-K=4 FP8 Tensor-Core GEMM (M <= 24)
//    - Grid: dim3(N / 16), Block: 128 (4 warps split K/128 into 4 contiguous ranges)
//    - Each warp step loads 16 rows x 128 contiguous bytes (4 x 128B cachelines, 100% coalesced!)
//      and executes 4 back-to-back m16n8k32.f32.e4m3.e4m3.f32 instructions!
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
dense_fp8_tc_splitk_k(
    const __nv_fp8_e4m3* __restrict__ X_fp8, // [M, K]
    const float* __restrict__ X_sc,          // nullable [M]
    const __nv_fp8_e4m3* __restrict__ W_fp8, // [N, K]
    __nv_bfloat16* __restrict__ Y_bf16,      // [M, N]
    int M, int N, int K,
    int split1, int split2,
    float ws0, float ws1, float ws2
) {
    const int n_blk16 = blockIdx.x; // 0 .. N/16 - 1
    const int tid     = threadIdx.x; // 0..127
    const int kwid    = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    const int k_u4      = K >> 4;       // K / 16 uint4s per row
    const int kb128_tot = K >> 7;       // K / 128 (16 for K=2048, 32 for K=4096)
    const int kb_per_w  = kb128_tot >> 2;
    const int kb_s      = kwid * kb_per_w;
    const int kb_e      = kb_s + kb_per_w;

    const int lr4   = lane >> 3; // 0..3 (4 rows per LDG.128)
    const int lc8   = lane & 7;  // 0..7 (128 contiguous bytes = 1 exact cacheline!)
    const int sub_s = lc8 >> 1;  // 0..3 (k32 sub-step within 128B)
    const int wc    = lc8 & 1;   // 0..1
    const int row_base = n_blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W_fp8 + static_cast<int64_t>(row_base) * K);

    // 2-Stage Register Double-Buffered 128B-Coalesced Preload BEFORE ENG_PDL_WAIT() (2x DRAM MLP, zero bubble!)
    uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + kb_s * 8 + lc8);
    uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + kb_s * 8 + lc8);
    uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + kb_s * 8 + lc8);
    uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + kb_s * 8 + lc8);
    uint4 wn0 = make_uint4(0, 0, 0, 0), wn1 = make_uint4(0, 0, 0, 0);
    uint4 wn2 = make_uint4(0, 0, 0, 0), wn3 = make_uint4(0, 0, 0, 0);
    if (kb_s + 1 < kb_e) {
        const int off1 = (kb_s + 1) * 8 + lc8;
        wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off1);
        wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off1);
        wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off1);
        wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off1);
    }

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2]; // 8,192 B: [4 warps, 4 k32-substeps, 16 rows, 32B]
        float red[4][8][16];  // 2,048 B
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2]; // 4 / 8 / 12 / 16 KB

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_fp8);

    // Shared-memory/index setup above is predecessor-independent -> wait as late as possible.
    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
        s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * k_u4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        w0 = wn0; w1 = wn1; w2 = wn2; w3 = wn3;
        if (kb + 2 < kb_e) {
            const int off2 = (kb + 2) * 8 + lc8;
            wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off2);
            wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off2);
            wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off2);
            wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off2);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    const int out_row = row_base + lane;
    const float w_scale = (out_row < split1) ? ws0 : ((out_row < split2) ? ws1 : ws2);

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && out_row < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                const float xsc = X_sc ? X_sc[m] : 1.0f;
                Y_bf16[static_cast<int64_t>(m) * N + out_row] = __float2bfloat16_rn(tot * w_scale * xsc);
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

// ============================================================================
// 2. 384-CTA Split-K=3 128B-Coalesced FP8 Out-Projection (N=2048, K=4096 -> 8.00 x 48 SMs!)
//    Fuses reduction directly inside q4_hc_combine_norm_k (y_part3), zero y_buf round-trip!
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
dense_fp8_tc_sk3_part_k(
    const __nv_fp8_e4m3* __restrict__ X_fp8, // [M, K]
    const float* __restrict__ X_sc,          // nullable [M]
    const __nv_fp8_e4m3* __restrict__ W_fp8, // [N, K] (N=2048, K=4096)
    float* __restrict__ part3_f32,           // [3, M, 2048]
    int M, int N, int K,
    float ws
) {
    const int n_blk16 = blockIdx.x; // 0..127
    const int sp      = blockIdx.y; // 0..2
    const int tid     = threadIdx.x; // 0..127
    const int kwid    = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    const int k_u4      = K >> 4;
    const int kb128_tot = K >> 7; // 32
    const int sp_s      = (sp * kb128_tot) / 3;
    const int sp_e      = ((sp + 1) * kb128_tot) / 3;
    const int sp_len    = sp_e - sp_s;
    const int kb_s      = sp_s + (kwid * sp_len) / 4;
    const int kb_e      = sp_s + ((kwid + 1) * sp_len) / 4;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = n_blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W_fp8 + static_cast<int64_t>(row_base) * K);

    uint4 w0 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w1 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w2 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w3 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 wn0 = make_uint4(0, 0, 0, 0), wn1 = make_uint4(0, 0, 0, 0);
    uint4 wn2 = make_uint4(0, 0, 0, 0), wn3 = make_uint4(0, 0, 0, 0);
    if (kb_s + 1 < kb_e) {
        const int off1 = (kb_s + 1) * 8 + lc8;
        wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off1);
        wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off1);
        wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off1);
        wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off1);
    }

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_fp8);

    // Shared-memory/index setup above is predecessor-independent -> wait as late as possible.
    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
        s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * k_u4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        w0 = wn0; w1 = wn1; w2 = wn2; w3 = wn3;
        if (kb + 2 < kb_e) {
            const int off2 = (kb + 2) * 8 + lc8;
            wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off2);
            wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off2);
            wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off2);
            wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off2);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    const int out_row = row_base + lane;
    float* dst_sp = part3_f32 + static_cast<int64_t>(sp) * M * N;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && out_row < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                const float xsc = X_sc ? X_sc[m] : 1.0f;
                dst_sp[static_cast<int64_t>(m) * N + out_row] = tot * ws * xsc;
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

// ============================================================================
// 2b. Full-K, 8-warp direct-BF16 FP8 Out-Projection (N=2048, K=4096 -> 128 CTAs)
//     - No Split-K FP32 partials, no reduce kernel: reads W once and writes
//       Y_bf16 directly (removes ~3*M*N*4 B of partial write + read per layer).
//     - 8 warps each own K/8 (4 x 128B chunks), 2-stage register pipeline.
//     - BF16 output is bit-identical to the Split-K=3 path for real weights
//       (verified 0 ULP across M=1..16 vs both the production kernel and FP64).
//     - Gated by Q4_FAST_FP8_GEMM (default on); caller passes part3_f32=nullptr.
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 4) ? 2 : 3)
dense_fp8_tc_full8_k(
    const __nv_fp8_e4m3* __restrict__ X_fp8, // [M, K]
    const __nv_fp8_e4m3* __restrict__ W_fp8, // [N, K] (N=2048, K=4096)
    __nv_bfloat16* __restrict__ Y_bf16,      // [M, N]
    int M, int N, int K,
    float ws
) {
    const int n_blk16 = blockIdx.x; // 0 .. N/16 - 1
    const int tid     = threadIdx.x; // 0..255
    const int kwid    = tid >> 5;    // 0..7
    const int lane    = tid & 31;

    const int k_u4      = K >> 4;
    const int kb128_tot = K >> 7;    // 32
    const int kb_per_w  = kb128_tot >> 3;
    const int kb_s      = kwid * kb_per_w;
    const int kb_e      = kb_s + kb_per_w;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = n_blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W_fp8 + static_cast<int64_t>(row_base) * K);

    // 2-stage 128B-coalesced preload BEFORE ENG_PDL_WAIT().
    uint4 w0 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w1 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w2 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 w3 = (kb_s < kb_e) ? eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + kb_s * 8 + lc8) : make_uint4(0, 0, 0, 0);
    uint4 wn0 = make_uint4(0, 0, 0, 0), wn1 = make_uint4(0, 0, 0, 0);
    uint4 wn2 = make_uint4(0, 0, 0, 0), wn3 = make_uint4(0, 0, 0, 0);
    if (kb_s + 1 < kb_e) {
        const int off1 = (kb_s + 1) * 8 + lc8;
        wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off1);
        wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off1);
        wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off1);
        wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off1);
    }

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[8][4][16][2]; // 16,384 B
        float red[8][8][16];  //  4,096 B
    } s_u;
    __shared__ alignas(16) uint4 s_X[8][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_fp8);

    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
        s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * k_u4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        w0 = wn0; w1 = wn1; w2 = wn2; w3 = wn3;
        if (kb + 2 < kb_e) {
            const int off2 = (kb + 2) * 8 + lc8;
            wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * k_u4 + off2);
            wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * k_u4 + off2);
            wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * k_u4 + off2);
            wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * k_u4 + off2);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    const int out_row = row_base + lane;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && out_row < N) {
            for (int ml = kwid; ml < m_cnt; ml += 8) {
                const int m = m_base + ml;
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_u.red[w][ml][lane];
                Y_bf16[static_cast<int64_t>(m) * N + out_row] = __float2bfloat16_rn(tot * ws);
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

static inline bool eng_fast_fp8_gemm() {
    static int s = -1;
    if (s < 0) {
        const char* e = getenv("Q4_FAST_FP8_GEMM");
        s = (e && atoi(e) == 0) ? 0 : 1;
    }
    return s != 0;
}

static inline void launch_dense_fp8_tc_bf16(
    const __nv_fp8_e4m3* X_fp8, const __nv_fp8_e4m3* W_fp8, __nv_bfloat16* Y_bf16,
    int M, int N, int K, int split1, int split2, float ws0, float ws1, float ws2,
    cudaStream_t stream, const float* X_sc = nullptr, float* part3_f32 = nullptr
) {
    if (part3_f32 == nullptr && X_sc == nullptr && N == 2048 && K == 4096 && eng_fast_fp8_gemm()) {
        const dim3 g8(N / 16);
        if (M <= 8)       eng_launch_pdl(g8, 256, 0, stream, dense_fp8_tc_full8_k<1>, X_fp8, W_fp8, Y_bf16, M, N, K, ws0);
        else if (M <= 16) eng_launch_pdl(g8, 256, 0, stream, dense_fp8_tc_full8_k<2>, X_fp8, W_fp8, Y_bf16, M, N, K, ws0);
        else if (M <= 24) eng_launch_pdl(g8, 256, 0, stream, dense_fp8_tc_full8_k<3>, X_fp8, W_fp8, Y_bf16, M, N, K, ws0);
        else              eng_launch_pdl(g8, 256, 0, stream, dense_fp8_tc_full8_k<4>, X_fp8, W_fp8, Y_bf16, M, N, K, ws0);
        return;
    }
    if (part3_f32 != nullptr && N == 2048 && K == 4096) {
        const dim3 g3(128, 3);
        if (M <= 8)       eng_launch_pdl(g3, 128, 0, stream, dense_fp8_tc_sk3_part_k<1>, X_fp8, X_sc, W_fp8, part3_f32, M, N, K, ws0);
        else if (M <= 16) eng_launch_pdl(g3, 128, 0, stream, dense_fp8_tc_sk3_part_k<2>, X_fp8, X_sc, W_fp8, part3_f32, M, N, K, ws0);
        else if (M <= 24) eng_launch_pdl(g3, 128, 0, stream, dense_fp8_tc_sk3_part_k<3>, X_fp8, X_sc, W_fp8, part3_f32, M, N, K, ws0);
        else              eng_launch_pdl(g3, 128, 0, stream, dense_fp8_tc_sk3_part_k<4>, X_fp8, X_sc, W_fp8, part3_f32, M, N, K, ws0);
        return;
    }
    const dim3 gx(N / 16);
    if (M <= 8)       eng_launch_pdl(gx, 128, 0, stream, dense_fp8_tc_splitk_k<1>, X_fp8, X_sc, W_fp8, Y_bf16, M, N, K, split1, split2, ws0, ws1, ws2);
    else if (M <= 16) eng_launch_pdl(gx, 128, 0, stream, dense_fp8_tc_splitk_k<2>, X_fp8, X_sc, W_fp8, Y_bf16, M, N, K, split1, split2, ws0, ws1, ws2);
    else if (M <= 24) eng_launch_pdl(gx, 128, 0, stream, dense_fp8_tc_splitk_k<3>, X_fp8, X_sc, W_fp8, Y_bf16, M, N, K, split1, split2, ws0, ws1, ws2);
    else              eng_launch_pdl(gx, 128, 0, stream, dense_fp8_tc_splitk_k<4>, X_fp8, X_sc, W_fp8, Y_bf16, M, N, K, split1, split2, ws0, ws1, ws2);
}

// ============================================================================
// 3. 128B-Coalesced BF16 Tensor-Core GEMM for QSA Indexer qsa_w_qk (N=640, K=2048)
//    Grid: dim3(N / 16) = 40 CTAs, Block: 128 (4 warps x 8 128B-steps = 4096B/row!)
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
q4_bf16_gemm_k2048_tc_bf16_k(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, 2048]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, 2048]
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N]
    int M, int N
) {
    const int n_blk16 = blockIdx.x; // 0 .. N/16 - 1
    const int tid     = threadIdx.x; // 0..127
    const int kwid    = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    constexpr int K = 2048;
    constexpr int K_U4 = K >> 3;      // 256 uint4s per row
    constexpr int KB_PER_W = 8;       // 32 128B-chunks / 4 warps = 8 steps/warp
    const int kb_s = kwid * KB_PER_W;
    const int kb_e = kb_s + KB_PER_W;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = n_blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(row_base) * K);

    uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_bf16);

    // Shared-memory/index setup above is predecessor-independent -> wait as late as possible.
    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
        s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * K_U4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        w0 = wn0; w1 = wn1; w2 = wn2; w3 = wn3;
        if (kb + 2 < kb_e) {
            const int off2 = (kb + 2) * 8 + lc8;
            wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + off2);
            wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + off2);
            wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + off2);
            wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + off2);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k16_f32_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && (row_base + lane) < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                Y_bf16[static_cast<int64_t>(m) * N + row_base + lane] = __float2bfloat16_rn(tot);
            }
        }
    };
    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

static inline void launch_qsa_bf16_gemm_tc(
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_bf16, __nv_bfloat16* Y_bf16,
    int M, int N, cudaStream_t stream
) {
    const dim3 gx(N / 16);
    if (M <= 8)       eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k2048_tc_bf16_k<1>, X_bf16, W_bf16, Y_bf16, M, N);
    else if (M <= 16) eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k2048_tc_bf16_k<2>, X_bf16, W_bf16, Y_bf16, M, N);
    else if (M <= 24) eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k2048_tc_bf16_k<3>, X_bf16, W_bf16, Y_bf16, M, N);
    else              eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k2048_tc_bf16_k<4>, X_bf16, W_bf16, Y_bf16, M, N);
}

// V8 Unified 11/12-Quality Decode BF16 Output Projection (gdn_out & attn_o: N=2048, K=4096, M <= 32, 0 spills, 0 cuBLASLt stall!)
// Grid: dim3(N / 16) = 128 CTAs, Block: 128 (4 warps x 16 128B-steps = 8192B/row!)
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
q4_bf16_gemm_k4096_tc_bf16_k(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, 4096]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, 4096]
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N]
    int M, int N
) {
    const int n_blk16 = blockIdx.x; // 0 .. N/16 - 1
    const int tid     = threadIdx.x; // 0..127
    const int kwid    = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    constexpr int K = 4096;
    constexpr int K_U4 = K >> 3;      // 512 uint4s per row
    constexpr int KB_PER_W = 16;      // 64 128B-chunks / 4 warps = 16 steps/warp
    const int kb_s = kwid * KB_PER_W;
    const int kb_e = kb_s + KB_PER_W;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = n_blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(row_base) * K);

    uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + kb_s * 8 + lc8);
    uint4 wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);
    uint4 wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + (kb_s + 1) * 8 + lc8);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_bf16);

    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
        s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * K_U4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        w0 = wn0; w1 = wn1; w2 = wn2; w3 = wn3;
        if (kb + 2 < kb_e) {
            const int off2 = (kb + 2) * 8 + lc8;
            wn0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + off2);
            wn1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + off2);
            wn2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + off2);
            wn3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + off2);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k16_f32_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && (row_base + lane) < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                Y_bf16[static_cast<int64_t>(m) * N + row_base + lane] = __float2bfloat16_rn(tot);
            }
        }
    };
    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

static inline void launch_dense_bf16_k4096_tc_bf16(
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_bf16, __nv_bfloat16* Y_bf16,
    int M, int N, cudaStream_t stream
) {
    const dim3 gx(N / 16);
    if (M <= 8)       eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k4096_tc_bf16_k<1>, X_bf16, W_bf16, Y_bf16, M, N);
    else if (M <= 16) eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k4096_tc_bf16_k<2>, X_bf16, W_bf16, Y_bf16, M, N);
    else if (M <= 24) eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k4096_tc_bf16_k<3>, X_bf16, W_bf16, Y_bf16, M, N);
    else              eng_launch_pdl(gx, 128, 0, stream, q4_bf16_gemm_k4096_tc_bf16_k<4>, X_bf16, W_bf16, Y_bf16, M, N);
}

// V8 Weight-Only Symmetric INT8 Group-32 + BF16 Scale (W8A16, 340 MiB vs 640 MiB BF16 = -1.25 ms/step, ~49.5 dB SQNR, 100% BF16 activations!)
__device__ __forceinline__ uint4 q4_dequant_w8_u2_to_bf16_u4(uint2 q8, float sc) {
    const int8_t* b = reinterpret_cast<const int8_t*>(&q8);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(b[0]) * sc, static_cast<float>(b[1]) * sc);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(b[2]) * sc, static_cast<float>(b[3]) * sc);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(static_cast<float>(b[4]) * sc, static_cast<float>(b[5]) * sc);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(static_cast<float>(b[6]) * sc, static_cast<float>(b[7]) * sc);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    out.z = *reinterpret_cast<const uint32_t*>(&p2);
    out.w = *reinterpret_cast<const uint32_t*>(&p3);
    return out;
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
q4_w8g32_gemm_k4096_tc_bf16_k(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, 4096]
    const int8_t* __restrict__ W_i8,          // [N, 4096]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 128] (1 BF16 scale per 32 weights)
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N]
    int M, int N
) {
    const int n_blk16 = blockIdx.x;
    const int tid     = threadIdx.x;
    const int kwid    = tid >> 5;
    const int lane    = tid & 31;

    constexpr int K = 4096;
    constexpr int K_U2 = K >> 3;      // 512 uint2s (8 int8s each) per row
    constexpr int K_U4 = K >> 3;      // 512 uint4s (8 bf16s each) per X row
    constexpr int KB_PER_W = 16;      // 64 64-elem steps / 4 warps = 16 steps/warp
    const int kb_s = kwid * KB_PER_W;
    const int kb_e = kb_s + KB_PER_W;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int g_sub = lc8 >> 2;       // 0 for cols 0..31, 1 for cols 32..63
    const int row_base = n_blk16 * 16;
    const uint2* W_base = reinterpret_cast<const uint2*>(W_i8 + static_cast<int64_t>(row_base) * K);
    const __nv_bfloat16* S_base = W_sc + static_cast<int64_t>(row_base) * 128;

    uint2 q0 = W_base[static_cast<int64_t>(0  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q1 = W_base[static_cast<int64_t>(4  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q2 = W_base[static_cast<int64_t>(8  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q3 = W_base[static_cast<int64_t>(12 + lr4) * K_U2 + kb_s * 8 + lc8];
    float sc0 = __bfloat162float(S_base[(0  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc1 = __bfloat162float(S_base[(4  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc2 = __bfloat162float(S_base[(8  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc3 = __bfloat162float(S_base[(12 + lr4) * 128 + kb_s * 2 + g_sub]);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_bf16);

    ENG_PDL_WAIT();

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        const int k_off = kb * 8;
        s_u.W[kwid][sub_s][0  + lr4][wc]     = q4_dequant_w8_u2_to_bf16_u4(q0, sc0);
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = q4_dequant_w8_u2_to_bf16_u4(q1, sc1);
        s_u.W[kwid][sub_s][8  + lr4][wc]     = q4_dequant_w8_u2_to_bf16_u4(q2, sc2);
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = q4_dequant_w8_u2_to_bf16_u4(q3, sc3);

        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * K_U4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
        }

        if (kb + 1 < kb_e) {
            const int off1 = (kb + 1) * 8 + lc8;
            const int goff1 = (kb + 1) * 2 + g_sub;
            q0 = W_base[static_cast<int64_t>(0  + lr4) * K_U2 + off1];
            q1 = W_base[static_cast<int64_t>(4  + lr4) * K_U2 + off1];
            q2 = W_base[static_cast<int64_t>(8  + lr4) * K_U2 + off1];
            q3 = W_base[static_cast<int64_t>(12 + lr4) * K_U2 + off1];
            sc0 = __bfloat162float(S_base[(0  + lr4) * 128 + goff1]);
            sc1 = __bfloat162float(S_base[(4  + lr4) * 128 + goff1]);
            sc2 = __bfloat162float(S_base[(8  + lr4) * 128 + goff1]);
            sc3 = __bfloat162float(S_base[(12 + lr4) * 128 + goff1]);
        }
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k16_f32_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && (row_base + lane) < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                Y_bf16[static_cast<int64_t>(m) * N + row_base + lane] = __float2bfloat16_rn(tot);
            }
        }
    };
    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

static inline void launch_dense_w8g32_k4096_tc_bf16(
    const __nv_bfloat16* X_bf16, const int8_t* W_i8, const __nv_bfloat16* W_sc, __nv_bfloat16* Y_bf16,
    int M, int N, cudaStream_t stream
) {
    const dim3 gx(N / 16);
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int mc = std::min(32, M - m0);
        const __nv_bfloat16* Xs = X_bf16 + static_cast<size_t>(m0) * 4096;
        __nv_bfloat16*       Ys = Y_bf16 + static_cast<size_t>(m0) * N;
        if (mc <= 8)       eng_launch_pdl(gx, 128, 0, stream, q4_w8g32_gemm_k4096_tc_bf16_k<1>, Xs, W_i8, W_sc, Ys, mc, N);
        else if (mc <= 16) eng_launch_pdl(gx, 128, 0, stream, q4_w8g32_gemm_k4096_tc_bf16_k<2>, Xs, W_i8, W_sc, Ys, mc, N);
        else if (mc <= 24) eng_launch_pdl(gx, 128, 0, stream, q4_w8g32_gemm_k4096_tc_bf16_k<3>, Xs, W_i8, W_sc, Ys, mc, N);
        else               eng_launch_pdl(gx, 128, 0, stream, q4_w8g32_gemm_k4096_tc_bf16_k<4>, Xs, W_i8, W_sc, Ys, mc, N);
    }
}

// ============================================================================
// 4. 81x Hyper-Connections 128B-Coalesced Preloaded FP8 Mega-Fusion (M <= 32)
//    - q4_hc_down_inj_splitk_fp8_k<M_TILES, 16>: dim3(17, 16) = 272 CTAs!
//      100% of W_down_fp8 (2.00 MiB) preloaded in 4 x 128B-coalesced uint4/thread BEFORE PDL wait (NO K-LOOP)!
//    - q4_hc_down_silu_reduce_sk16_fp8_k: M CTAs, triggers 128-CTA W_up preload via PDL!
//    - q4_hc_up_128cta_fp8_k<M_TILES>: 128 CTAs, 100% of W_up_fp8 (2.00 MiB) preloaded in 4 x 128B-coalesced
//      uint4/thread BEFORE PDL wait, fused Sigmoid + 4-Stream Mean + BF16/FP8/Tap!
// ============================================================================
template <int M_TILES, int SPLIT_K = 16>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
q4_hc_down_inj_splitk_fp8_k(
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192] FP8 E4M3
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192] BF16 (for W_inj slice)
    const __nv_fp8_e4m3* __restrict__ w_down_fp8, // [256, 8192] FP8 E4M3
    float ws_down,
    const __nv_bfloat16* __restrict__ w_inj,      // nullable [4, 8192] BF16
    float* __restrict__ part_down,                // [SPLIT_K, M, 256]
    float* __restrict__ part_inj,                 // nullable [SPLIT_K, M, 4]
    int M
) {
    const int bx   = blockIdx.x; // 0..15 = W_down 16-row blk, 16 = W_inj (4 rows)
    const int sp   = blockIdx.y; // 0..15 -> 512 cols/split (128 cols = 1 cacheline per warp!)
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    constexpr int M_CAP = M_TILES * 8;

    if (bx == 16) {
        if (!w_inj || !part_inj) {
            ENG_PDL_TRIGGER();
            return;
        }
        const int b = wid; // 0..3 -> row b of W_inj [4, 8192]
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + static_cast<int64_t>(b) * 8192);
        constexpr int INJ_ITERS = (SPLIT_K == 16) ? 2 : 4;
        const int c8_base = sp * (INJ_ITERS * 32) + lane;
        uint4 wv_pre[INJ_ITERS];
        #pragma unroll
        for (int k = 0; k < INJ_ITERS; ++k) {
            wv_pre[k] = eng_ld_128b_cs_u4(w_row + c8_base + k * 32);
        }
        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        ENG_PDL_WAIT();
        ENG_PDL_TRIGGER();
        #pragma unroll
        for (int k = 0; k < INJ_ITERS; ++k) {
            const int c8 = c8_base + k * 32;
            const uint4 wv = wv_pre[k];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            for (int m = 0; m < M; ++m) {
                const uint4 xv = reinterpret_cast<const uint4*>(hn_bf + static_cast<int64_t>(m) * 8192)[c8];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 xf0 = __bfloat1622float2(xb[0]);
                const float2 xf1 = __bfloat1622float2(xb[1]);
                const float2 xf2 = __bfloat1622float2(xb[2]);
                const float2 xf3 = __bfloat1622float2(xb[3]);
                acc[m] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                          fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                          fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                          fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
            }
        }
        for (int m = 0; m < M; ++m) {
            const float s = eng_warp_sum(acc[m]);
            if (lane == 0) part_inj[(static_cast<int64_t>(sp) * M + m) * 4 + b] = s;
        }
        return;
    }

    constexpr int K = 8192;
    constexpr int K_U4 = K >> 4; // 512 uint4s per row
    const int lr4   = lane >> 3; // 0..3
    const int lc8   = lane & 7;  // 0..7 (128 contiguous bytes!)
    const int sub_s = lc8 >> 1;  // 0..3
    const int wc    = lc8 & 1;   // 0..1
    const int row_base = bx * 16;
    const int k_off = (sp * 4 + wid) * 8; // exact 128B chunk owned by warp wid!
    const uint4* W_base = reinterpret_cast<const uint4*>(w_down_fp8 + static_cast<int64_t>(row_base) * K);

    // 100% of W_down_fp8 preloaded in 4 x 128B-coalesced loads BEFORE ENG_PDL_WAIT()!
    const uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + k_off + lc8);
    const uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + k_off + lc8);
    const uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + k_off + lc8);
    const uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + k_off + lc8);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    s_u.W[wid][sub_s][0  + lr4][wc]     = w0;
    s_u.W[wid][sub_s][4  + lr4][wc ^ 1] = w1;
    s_u.W[wid][sub_s][8  + lr4][wc]     = w2;
    s_u.W[wid][sub_s][12 + lr4][wc ^ 1] = w3;

    const uint4* X_u4 = reinterpret_cast<const uint4*>(hn_fp8);
    if constexpr (M_TILES == 2) {
        // cp.async bypasses the register round-trip and overlaps the X tile fetch
        // with the W_down SMEM stores. Bit-exact: the same uint4 words land in SMEM.
        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const bool ok = (m < M);
            const uint4* src = X_u4 + static_cast<int64_t>(ok ? m : 0) * K_U4 + k_off + lc8;
            eng_cp_async_cg_16(&s_X[wid][sub_s][m][wc ^ (g & 1)], src, ok);
        }
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
    } else {
        #pragma unroll
        for (int g = 0; g < M_TILES * 2; ++g) {
            const int m = g * 4 + lr4;
            const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * K_U4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
            s_X[wid][sub_s][m][wc ^ (g & 1)] = xv;
        }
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
    for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[wid][s][ld_r][ld_c]);
        eng_ldmatrix_x2(b0, b1, &s_X[wid][s][xb_r][xb_c]);
        eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) {
            eng_ldmatrix_x2(b0, b1, &s_X[wid][s][8 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 3) {
            eng_ldmatrix_x2(b0, b1, &s_X[wid][s][16 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 4) {
            eng_ldmatrix_x2(b0, b1, &s_X[wid][s][24 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
        }
    }

    const int gid = lane >> 2, t4 = lane & 3;
    const int out_row = row_base + lane;
    float* dst_sp = part_down + static_cast<int64_t>(sp) * M * 256;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[wid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16) {
            for (int ml = wid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                dst_sp[static_cast<int64_t>(m) * 256 + out_row] = tot * ws_down;
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

__global__ void __launch_bounds__(256, 4)
q4_hc_down_silu_reduce_sk16_fp8_k(
    const float* __restrict__ part_down,   // [16, M, 256]
    const float* __restrict__ part_inj,    // nullable [16, M, 4]
    __nv_fp8_e4m3* __restrict__ u_fp8,     // [M, 256]
    __nv_bfloat16* __restrict__ hc_inj,    // nullable [M, 4]
    int M
) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (m >= M) return;

    const int64_t sp_stride = static_cast<int64_t>(M) * 256;
    const int64_t row_off   = static_cast<int64_t>(m) * 256 + tid;

    // Only the partial-buffer reads below depend on the predecessor kernels.
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    const float s0 = (part_down[ 0 * sp_stride + row_off] + part_down[ 1 * sp_stride + row_off]) +
                     (part_down[ 2 * sp_stride + row_off] + part_down[ 3 * sp_stride + row_off]);
    const float s1 = (part_down[ 4 * sp_stride + row_off] + part_down[ 5 * sp_stride + row_off]) +
                     (part_down[ 6 * sp_stride + row_off] + part_down[ 7 * sp_stride + row_off]);
    const float s2 = (part_down[ 8 * sp_stride + row_off] + part_down[ 9 * sp_stride + row_off]) +
                     (part_down[10 * sp_stride + row_off] + part_down[11 * sp_stride + row_off]);
    const float s3 = (part_down[12 * sp_stride + row_off] + part_down[13 * sp_stride + row_off]) +
                     (part_down[14 * sp_stride + row_off] + part_down[15 * sp_stride + row_off]);
    const float v      = __bfloat162float(__float2bfloat16_rn((s0 + s1) + (s2 + s3)));
    const float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
    const float yf     = __bfloat162float(__float2bfloat16_rn(eng_silu(v_div4)));
    u_fp8[row_off]     = eng_f32_to_fp8_clamp(yf);

    if (m == 0 && part_inj && hc_inj && tid < M * 4) {
        const int64_t isp  = static_cast<int64_t>(M) * 4;
        const int64_t ioff = tid;
        const float j0 = (part_inj[ 0 * isp + ioff] + part_inj[ 1 * isp + ioff]) + (part_inj[ 2 * isp + ioff] + part_inj[ 3 * isp + ioff]);
        const float j1 = (part_inj[ 4 * isp + ioff] + part_inj[ 5 * isp + ioff]) + (part_inj[ 6 * isp + ioff] + part_inj[ 7 * isp + ioff]);
        const float j2 = (part_inj[ 8 * isp + ioff] + part_inj[ 9 * isp + ioff]) + (part_inj[10 * isp + ioff] + part_inj[11 * isp + ioff]);
        const float j3 = (part_inj[12 * isp + ioff] + part_inj[13 * isp + ioff]) + (part_inj[14 * isp + ioff] + part_inj[15 * isp + ioff]);
        const float lin_bf = __bfloat162float(__float2bfloat16_rn((j0 + j1) + (j2 + j3)));
        hc_inj[ioff] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(256, 3)
q4_hc_up_128cta_fp8_k(
    const __nv_fp8_e4m3* __restrict__ u_fp8,    // [M, 256] L2-hot (2..6 KB!)
    const __nv_fp8_e4m3* __restrict__ w_up_fp8, // [8192, 256] FP8 E4M3
    float ws_up,
    const __nv_bfloat16* __restrict__ hn_bf,    // [M, 8192] BF16
    __nv_bfloat16* __restrict__ x_bf16,         // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,          // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,      // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int blk16  = blockIdx.x;  // 0..127 (16 channels per CTA)
    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7 -> b_st = wid & 3, k_half = wid >> 2
    const int lane   = tid & 31;

    const int b_st   = wid & 3;     // stream 0..3
    const int k_half = wid >> 2;    // 0 or 1 (128 contiguous FP8 bytes = 1 exact cacheline!)
    const int lr4    = lane >> 3;   // 0..3
    const int lc8    = lane & 7;    // 0..7
    const int sub_s  = lc8 >> 1;    // 0..3
    const int wc     = lc8 & 1;     // 0..1
    const int row_base = b_st * 2048 + blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(w_up_fp8 + static_cast<int64_t>(row_base) * 256) + k_half * 8;

    // 100% of W_up_fp8 (all 2.00 MiB) preloaded via 100% 128B-cacheline-coalesced loads BEFORE ENG_PDL_WAIT()!
    const uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * 16 + lc8);
    const uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * 16 + lc8);
    const uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * 16 + lc8);
    const uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * 16 + lc8);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) uint4 s_X[M_CAP][16];
    __shared__ alignas(16) union {
        uint4 W[8][4][16][2]; // 16,384 B
        float out[8][8][16];  //  4,096 B
    } s_u;

    s_u.W[wid][sub_s][0  + lr4][wc]     = w0;
    s_u.W[wid][sub_s][4  + lr4][wc ^ 1] = w1;
    s_u.W[wid][sub_s][8  + lr4][wc]     = w2;
    s_u.W[wid][sub_s][12 + lr4][wc ^ 1] = w3;

    for (int idx = tid; idx < M_CAP * 16; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const uint4 xv = (r < M)
            ? reinterpret_cast<const uint4*>(u_fp8 + static_cast<int64_t>(r) * 256)[c]
            : make_uint4(0, 0, 0, 0);
        s_X[r][c ^ (r & 7)] = xv;
    }
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_h = (lane >> 3) & 1;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[wid][s][ld_r][ld_c]);
        const int x_csw = ((k_half * 4 + s) * 2 + xb_h) ^ xb_r;

        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][x_csw]);
        eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) {
            eng_ldmatrix_x2(b0, b1, &s_X[8 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 3) {
            eng_ldmatrix_x2(b0, b1, &s_X[16 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 4) {
            eng_ldmatrix_x2(b0, b1, &s_X[24 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
        }
    }

    const int gid = lane >> 2, t4 = lane & 3;
    const int ch  = blk16 * 16 + lane;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_o = &s_u.out[wid][0][0];
        my_o[(t4 * 2 + 0) * 16 + gid]     = r0; my_o[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_o[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_o[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (wid < m_cnt && lane < 16) {
            const int m = m_base + wid;
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float raw = s_u.out[sb][wid][lane] + s_u.out[4 + sb][wid][lane];
                const float lg  = __bfloat162float(__float2bfloat16_rn(raw * ws_up));
                const float sg  = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg)));
                const float h0  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg * h0));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const int64_t x_off = static_cast<int64_t>(m) * 2048 + ch;
            x_bf16[x_off] = bf_a;
            if (x_fp8) {
                x_fp8[x_off] = eng_f32_to_fp8_clamp(__bfloat162float(bf_a));
            }
            if (tap_feats && tap_idx >= 0) {
                tap_feats[static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch] = bf_a;
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

// ============================================================================
// 5. 40x Shared Expert 128B-Coalesced Preloaded FP8 Split-K=4 S1 + SwiGLU + S2 (M <= 32, TP=1 I_SH=512 & TP=2 I_SH=256)
//    100% of W13_fp8 AND W2_fp8 preloaded in 4 x 128B-coalesced uint4/thread before PDL wait!
// ============================================================================
template <int M_TILES, int SPLIT_K = 4, int I_SH = 512>
__global__ void __launch_bounds__(128, (M_TILES == 4) ? 4 : 6)
shared_fp8_stage1_splitk_tc_k(
    const __nv_fp8_e4m3* __restrict__ X_fp8,   // [M, 2048]
    const __nv_fp8_e4m3* __restrict__ W13_fp8, // [2 * I_SH, 2048]
    float* __restrict__ sh_s1_part,            // [SPLIT_K, M, 2 * I_SH]
    float ws_w13,
    int M
) {
    const int n_blk16 = blockIdx.x; // 0..(2*I_SH/16 - 1) (16 rows/CTA)
    const int sp      = blockIdx.y; // 0..3  (512 cols/CTA = 128B/warp!)
    const int tid     = threadIdx.x; // 0..127
    const int kwid    = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    constexpr int K = 2048;
    constexpr int K_U4 = K >> 4; // 128
    constexpr int OUT_DIM = 2 * I_SH;
    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = n_blk16 * 16;
    const int k_off = (sp * 4 + kwid) * 8;
    const uint4* W_base = reinterpret_cast<const uint4*>(W13_fp8 + static_cast<int64_t>(row_base) * K);

    // 100% of W13_fp8 preloaded via 128B-coalesced loads BEFORE ENG_PDL_WAIT() (NO K-LOOP)!
    const uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + k_off + lc8);
    const uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + k_off + lc8);
    const uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + k_off + lc8);
    const uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + k_off + lc8);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[4][4][M_CAP][2];

    s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
    s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
    s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
    s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_fp8);
    #pragma unroll
    for (int g = 0; g < M_TILES * 2; ++g) {
        const int m = g * 4 + lr4;
        const uint4 xv = (m < M) ? X_u4[static_cast<int64_t>(m) * K_U4 + k_off + lc8] : make_uint4(0, 0, 0, 0);
        s_X[kwid][sub_s][m][wc ^ (g & 1)] = xv;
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
    for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
        eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][xb_r][xb_c]);
        eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) {
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][8 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 3) {
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][16 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 4) {
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][s][24 + xb_r][xb_c]);
            eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
        }
    }

    const int gid = lane >> 2, t4 = lane & 3;
    const int out_row = row_base + lane;
    float* dst_sp = sh_s1_part + static_cast<int64_t>(sp) * M * OUT_DIM;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                dst_sp[static_cast<int64_t>(m) * OUT_DIM + out_row] = tot * ws_w13;
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

template <int I_SH = 512>
__global__ void __launch_bounds__(256, 4)
shared_fp8_s1_reduce_swiglu_k(
    const float* __restrict__ sh_s1_part, // [4, M, 2 * I_SH]
    __nv_fp8_e4m3* __restrict__ act_fp8,  // [M, I_SH]
    float* __restrict__ act_sc,           // [M] per-row dynamic FP8 scale
    int M
) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    constexpr int OUT_DIM = 2 * I_SH;
    const int64_t sp_s = static_cast<int64_t>(M) * OUT_DIM;
    const int64_t base = static_cast<int64_t>(m) * OUT_DIM;

    auto eval_ch = [&](int c) -> float {
        const float g_sum = (sh_s1_part[0 * sp_s + base + c] + sh_s1_part[1 * sp_s + base + c]) +
                            (sh_s1_part[2 * sp_s + base + c] + sh_s1_part[3 * sp_s + base + c]);
        const float u_sum = (sh_s1_part[0 * sp_s + base + I_SH + c] + sh_s1_part[1 * sp_s + base + I_SH + c]) +
                            (sh_s1_part[2 * sp_s + base + I_SH + c] + sh_s1_part[3 * sp_s + base + I_SH + c]);
        const float g = __bfloat162float(__float2bfloat16_rn(g_sum));
        const float u = __bfloat162float(__float2bfloat16_rn(u_sum));
        return eng_silu(g) * u;
    };

    // Index/lambda setup is predecessor-independent; wait only before the first sh_s1_part read.
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    const bool active = (tid < I_SH);
    const float a0 = active ? eval_ch(tid) : 0.0f;
    const float a1 = (I_SH == 512) ? eval_ch(tid + 256) : 0.0f;

    float am = (I_SH == 512) ? fmaxf(fabsf(a0), fabsf(a1)) : (active ? fabsf(a0) : 0.0f);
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
            const float sc = fmaxf(v * (1.0f / 448.0f), 1e-8f);
            sw[0] = sc;
            act_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = 1.0f / sw[0];
    if (active) act_fp8[static_cast<int64_t>(m) * I_SH + tid] = eng_f32_to_fp8_clamp(a0 * inv);
    if constexpr (I_SH == 512) {
        act_fp8[static_cast<int64_t>(m) * 512 + tid + 256] = eng_f32_to_fp8_clamp(a1 * inv);
    }
}

template <int M_TILES, int N_WARPS = 4>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 4) ? 4 : 6)
shared_fp8_stage2_tc_k(
    const __nv_fp8_e4m3* __restrict__ act_fp8, // [M, N_WARPS * 128]
    const float* __restrict__ act_sc,          // [M]
    const __nv_fp8_e4m3* __restrict__ W2_fp8,  // [2048, N_WARPS * 128]
    float ws_w2,
    float* __restrict__ sh_down_f32_out,       // nullable [M, 2048]
    const float* __restrict__ sh_gate_sig,     // nullable [M]
    const int32_t* __restrict__ topk_ids,      // nullable [M, 8]
    const __nv_bfloat16* __restrict__ moe_slots, // nullable [M, 8, 2048]
    __nv_bfloat16* __restrict__ y_out,         // nullable [M, 2048]
    int M
) {
    const int blk16 = blockIdx.x;  // 0..127
    const int tid   = threadIdx.x; // 0..(N_WARPS*32 - 1)
    const int kwid  = tid >> 5;    // 0..(N_WARPS - 1) (128 contiguous FP8 bytes per warp!)
    const int lane  = tid & 31;

    constexpr int K_ELEMS = N_WARPS * 128; // 512 on TP=1, 256 on TP=2
    constexpr int K_U4    = N_WARPS * 8;   // 32 on TP=1, 16 on TP=2
    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int row_base = blk16 * 16;
    const uint4* W_base = reinterpret_cast<const uint4*>(W2_fp8 + static_cast<int64_t>(row_base) * K_ELEMS) + kwid * 8;

    // 100% of W2_fp8 preloaded via 128B-coalesced loads BEFORE ENG_PDL_WAIT() (NO K-LOOP)!
    const uint4 w0 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(0  + lr4) * K_U4 + lc8);
    const uint4 w1 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(4  + lr4) * K_U4 + lc8);
    const uint4 w2 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(8  + lr4) * K_U4 + lc8);
    const uint4 w3 = eng_ld_128b_cs_u4(W_base + static_cast<int64_t>(12 + lr4) * K_U4 + lc8);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) uint4 s_X[M_CAP][K_U4];
    __shared__ float s_xsc[M_CAP];
    __shared__ alignas(16) union {
        uint4 W[N_WARPS][4][16][2];
        float red[N_WARPS][8][16];
    } s_u;

    s_u.W[kwid][sub_s][0  + lr4][wc]     = w0;
    s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = w1;
    s_u.W[kwid][sub_s][8  + lr4][wc]     = w2;
    s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = w3;

    for (int idx = tid; idx < M_CAP * K_U4; idx += N_WARPS * 32) {
        const int r = idx / K_U4;
        const int c = idx % K_U4;
        const uint4 xv = (r < M)
            ? reinterpret_cast<const uint4*>(act_fp8 + static_cast<int64_t>(r) * K_ELEMS)[c]
            : make_uint4(0, 0, 0, 0);
        s_X[r][c ^ (r & 7)] = xv;
    }
    if (tid < M_CAP) s_xsc[tid] = (tid < M) ? act_sc[tid] : 0.0f;
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_h = (lane >> 3) & 1;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
        const int x_csw = ((kwid * 4 + s) * 2 + xb_h) ^ xb_r;

        eng_ldmatrix_x2(b0, b1, &s_X[xb_r][x_csw]);
        eng_mma_m16n8k32_f32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILES >= 2) {
            eng_ldmatrix_x2(b0, b1, &s_X[8 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 3) {
            eng_ldmatrix_x2(b0, b1, &s_X[16 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
        }
        if constexpr (M_TILES >= 4) {
            eng_ldmatrix_x2(b0, b1, &s_X[24 + xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
        }
    }

    const int gid = lane >> 2, t4 = lane & 3;
    const int ch  = row_base + lane;

    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16) {
            for (int ml = kwid; ml < m_cnt; ml += N_WARPS) {
                const int m = m_base + ml;
                float tot = 0.0f;
                if constexpr (N_WARPS == 4) {
                    tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                          (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                } else if constexpr (N_WARPS == 2) {
                    tot = s_u.red[0][ml][lane] + s_u.red[1][ml][lane];
                } else {
                    tot = s_u.red[0][ml][lane];
                }
                const float sh_val = tot * ws_w2 * s_xsc[m];
                const int64_t y_off = static_cast<int64_t>(m) * 2048 + ch;
                if (sh_down_f32_out) {
                    sh_down_f32_out[y_off] = sh_val;
                } else if (y_out && sh_gate_sig && topk_ids && moe_slots) {
                    const int32_t* tids = topk_ids + m * 8;
                    const __nv_bfloat16* slot_m = moe_slots + static_cast<int64_t>(m) * 8 * 2048;
                    float s0 = (tids[0] >= 0) ? __bfloat162float(slot_m[0 * 2048 + ch]) : 0.0f;
                    float s1 = (tids[1] >= 0) ? __bfloat162float(slot_m[1 * 2048 + ch]) : 0.0f;
                    float s2 = (tids[2] >= 0) ? __bfloat162float(slot_m[2 * 2048 + ch]) : 0.0f;
                    float s3 = (tids[3] >= 0) ? __bfloat162float(slot_m[3 * 2048 + ch]) : 0.0f;
                    float s4 = (tids[4] >= 0) ? __bfloat162float(slot_m[4 * 2048 + ch]) : 0.0f;
                    float s5 = (tids[5] >= 0) ? __bfloat162float(slot_m[5 * 2048 + ch]) : 0.0f;
                    float s6 = (tids[6] >= 0) ? __bfloat162float(slot_m[6 * 2048 + ch]) : 0.0f;
                    float s7 = (tids[7] >= 0) ? __bfloat162float(slot_m[7 * 2048 + ch]) : 0.0f;
                    const float routed = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                    y_out[y_off] = __float2bfloat16_rn(__fadd_rn(routed, __fmul_rn(sh_val, sh_gate_sig[m])));
                }
            }
        }
    };

    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}

static inline void launch_shared_fp8_s1_tc(
    const __nv_fp8_e4m3* x_fp8,
    const __nv_fp8_e4m3* sh_w13_fp8, float sh_w13_s,
    float* sh_s1_part, __nv_fp8_e4m3* sh_act_fp8, float* sh_act_sc,
    int M, cudaStream_t stream, int shared_inter = 512
) {
    if (shared_inter == 128) {
        const dim3 g1(16, 4);
        if (M <= 8)       eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<1, 4, 128>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 16) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<2, 4, 128>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 24) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<3, 4, 128>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else              eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<4, 4, 128>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        eng_launch_pdl(dim3(M), 256, 0, stream, shared_fp8_s1_reduce_swiglu_k<128>, sh_s1_part, sh_act_fp8, sh_act_sc, M);
    } else if (shared_inter == 256) {
        const dim3 g1(32, 4);
        if (M <= 8)       eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<1, 4, 256>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 16) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<2, 4, 256>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 24) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<3, 4, 256>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else              eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<4, 4, 256>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        eng_launch_pdl(dim3(M), 256, 0, stream, shared_fp8_s1_reduce_swiglu_k<256>, sh_s1_part, sh_act_fp8, sh_act_sc, M);
    } else {
        const dim3 g1(64, 4);
        if (M <= 8)       eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<1, 4, 512>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 16) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<2, 4, 512>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else if (M <= 24) eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<3, 4, 512>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        else              eng_launch_pdl(g1, 128, 0, stream, shared_fp8_stage1_splitk_tc_k<4, 4, 512>, x_fp8, sh_w13_fp8, sh_s1_part, sh_w13_s, M);
        eng_launch_pdl(dim3(M), 256, 0, stream, shared_fp8_s1_reduce_swiglu_k<512>, sh_s1_part, sh_act_fp8, sh_act_sc, M);
    }
}

static inline void launch_shared_fp8_s2_tc(
    const __nv_fp8_e4m3* sh_act_fp8, const float* sh_act_sc,
    const __nv_fp8_e4m3* sh_w2_fp8, float sh_w2_s,
    int M, cudaStream_t stream,
    float* sh_down_f32_out,
    const float* sh_gate_sig = nullptr,
    const int32_t* topk_ids = nullptr,
    const __nv_bfloat16* moe_slots = nullptr,
    __nv_bfloat16* y_out = nullptr,
    int shared_inter = 512
) {
    const dim3 g2(128);
    if (shared_inter == 128) {
        if (M <= 8)       eng_launch_pdl(g2, 32, 0, stream, shared_fp8_stage2_tc_k<1, 1>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 16) eng_launch_pdl(g2, 32, 0, stream, shared_fp8_stage2_tc_k<2, 1>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 24) eng_launch_pdl(g2, 32, 0, stream, shared_fp8_stage2_tc_k<3, 1>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else              eng_launch_pdl(g2, 32, 0, stream, shared_fp8_stage2_tc_k<4, 1>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
    } else if (shared_inter == 256) {
        if (M <= 8)       eng_launch_pdl(g2, 64, 0, stream, shared_fp8_stage2_tc_k<1, 2>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 16) eng_launch_pdl(g2, 64, 0, stream, shared_fp8_stage2_tc_k<2, 2>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 24) eng_launch_pdl(g2, 64, 0, stream, shared_fp8_stage2_tc_k<3, 2>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else              eng_launch_pdl(g2, 64, 0, stream, shared_fp8_stage2_tc_k<4, 2>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
    } else {
        if (M <= 8)       eng_launch_pdl(g2, 128, 0, stream, shared_fp8_stage2_tc_k<1, 4>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 16) eng_launch_pdl(g2, 128, 0, stream, shared_fp8_stage2_tc_k<2, 4>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else if (M <= 24) eng_launch_pdl(g2, 128, 0, stream, shared_fp8_stage2_tc_k<3, 4>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
        else              eng_launch_pdl(g2, 128, 0, stream, shared_fp8_stage2_tc_k<4, 4>, sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, M);
    }
}

static inline void launch_shared_fp8_fast_tc(
    const __nv_fp8_e4m3* x_fp8,
    const __nv_fp8_e4m3* sh_w13_fp8, float sh_w13_s,
    const __nv_fp8_e4m3* sh_w2_fp8,  float sh_w2_s,
    float* sh_s1_part, __nv_fp8_e4m3* sh_act_fp8, float* sh_act_sc,
    int M, cudaStream_t stream,
    float* sh_down_f32_out,
    const float* sh_gate_sig = nullptr,
    const int32_t* topk_ids = nullptr,
    const __nv_bfloat16* moe_slots = nullptr,
    __nv_bfloat16* y_out = nullptr,
    int shared_inter = 512
) {
    launch_shared_fp8_s1_tc(x_fp8, sh_w13_fp8, sh_w13_s, sh_s1_part, sh_act_fp8, sh_act_sc, M, stream, shared_inter);
    launch_shared_fp8_s2_tc(sh_act_fp8, sh_act_sc, sh_w2_fp8, sh_w2_s, M, stream, sh_down_f32_out, sh_gate_sig, topk_ids, moe_slots, y_out, shared_inter);
}

} // namespace q4_eng
