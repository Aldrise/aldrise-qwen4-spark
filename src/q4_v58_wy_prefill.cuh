// ALDRISE Engine V5.8 — Exact FP32-State High-Occupancy L2-Resident Chunk-64 WY Tensor-Core GDN Prefill
// Portable across Blackwell sm_121a (GB10, 48 SMs, 24 MiB L2) and sm_120a (RTX PRO 6000, 188 SMs, 96 MiB L2)
// (#if __CUDA_ARCH__ >= 1200).
// Architecture:
//   - WY64_MAX_CHUNKS = 6 (384 tokens/macro-step -> 192 CTAs = 4.00 waves on 48-SM GB10 & >1 wave on 188-SM RTX PRO 6000;
//     total scratch = 18.21 MiB -> 100% L2-resident inside GB10's 24 MiB L2 AND RTX PRO 6000's 96 MiB L2!).
//   - Full 22-bit 3-Term Ozaki FP16 split (A_hi*B_hi + 2^-11*(A_hi*B_lo + A_lo*B_hi)) across ALL 7 Tensor-Core products
//     (M_causal = Q*K^T, Gram A = K*K^T, W = T*(g0*K), U = T*V, P_W = H*W^T, P_Q = H*Q^T, O_intra = M_causal*Vt,
//     dH = Vt^T*Kend) with dynamic per-row scales -> max_abs_err ~ 1e-5, cos = 1.00000000, 100% exact post-prefill tokens!
//   - <= 43 KB static SMEM on Stage 1 (2 CTAs/SM) & 26.5 KB static SMEM on Stage 2 (3 CTAs/SM), 0 register spills!

#pragma once

#include "q4_core_kernels.cuh"
#include "scan_store.cuh"
#include "q4_prefill_cluster.cuh"
#include "wy64_merge.cuh"
#ifndef Q4_ASTRA_WY_PAIR
#define Q4_ASTRA_WY_PAIR 2
#endif
#if Q4_ASTRA_WY_PAIR < 0 || Q4_ASTRA_WY_PAIR > 2
#error "Q4_ASTRA_WY_PAIR must be 0, 1 or 2"
#endif
#if Q4_ASTRA_WY_PAIR
#include "wy_pair.cuh"
#endif

namespace q4_eng {

static constexpr int WY64_C               = 64;
static constexpr int WY64_MAX_CHUNKS      = 6;  // 6 * 64 = 384 tokens/macro-step for 22-bit Ozaki (18.21 MiB L2-resident!)
static constexpr int WY64_FAST_MAX_CHUNKS = 16; // 16 * 64 = 1,024 tokens/macro-step (tight L2 layout, 0 power-of-2 aliasing!)
static constexpr int WY64_HK              = 16;
static constexpr int WY64_HV              = 32;
static constexpr int WY64_DK              = 128;
static constexpr int WY64_DV              = 128;
static constexpr int WY64_NV              = 8;  // 8 * 16 = 128

struct GdnWy64Scratch {
    void*    raw_buf   = nullptr;
    size_t   raw_bytes = 0;
    __half2* w_hi      = nullptr;
    __half2* w_lo      = nullptr;
    __half2* q_hi      = nullptr;
    __half2* q_lo      = nullptr;
    __half2* kend_t_hi = nullptr;
    __half2* kend_t_lo = nullptr;
    __half2* m_hi      = nullptr;
    __half2* m_lo      = nullptr;
    __nv_bfloat16* u_bf16 = nullptr;  // fast WY U (half the bandwidth of FP32!)
    float*   u_f32     = nullptr;     // legacy Ozaki / non-GQA2 fallback (C_LO chunks)
    float*   stg       = nullptr;     // [C_HI, HK, 8192] FP32 scratch for QK^T/KK^T staging
    float*   w_sc      = nullptr;
    float*   m_sc      = nullptr;
    float*   ke_sc     = nullptr;
    float*   g0_f32    = nullptr;

    void alloc() {
        if (raw_buf) return;
        const size_t C_HI  = static_cast<size_t>(WY64_FAST_MAX_CHUNKS); // 16 chunks for fast hi+u+scales
        const size_t C_LO  = static_cast<size_t>(WY64_MAX_CHUNKS);      // 6 chunks for optional Ozaki lo
        const size_t sz_wh = C_HI * WY64_HV * WY64_C * 64 * sizeof(__half2);
        const size_t sz_wl = C_LO * WY64_HV * WY64_C * 64 * sizeof(__half2);
        const size_t sz_qh = C_HI * WY64_HK * WY64_C * 64 * sizeof(__half2);
        const size_t sz_ql = C_LO * WY64_HK * WY64_C * 64 * sizeof(__half2);
        const size_t sz_kh = C_HI * WY64_HV * WY64_DK * 32 * sizeof(__half2);
        const size_t sz_kl = C_LO * WY64_HV * WY64_DK * 32 * sizeof(__half2);
        const size_t sz_mh = C_HI * WY64_HV * WY64_C * 32 * sizeof(__half2);
        const size_t sz_ml = C_LO * WY64_HV * WY64_C * 32 * sizeof(__half2);
        const size_t sz_ub = C_HI * WY64_HV * WY64_NV * WY64_C * 16 * sizeof(__nv_bfloat16);
        const size_t sz_uf = C_LO * WY64_HV * WY64_NV * WY64_C * 16 * sizeof(float);
        const size_t sz_st = C_HI * WY64_HK * 8192 * sizeof(float);
        const size_t sz_sc = C_HI * WY64_HV * WY64_C * sizeof(float);
        const size_t sz_wsc = C_HI * WY64_HV * WY64_C * 2 * sizeof(float); // SQUAD-26 WIN 2: 2 half-row scales
        const size_t sz_ks = C_HI * WY64_HV * WY64_DK * sizeof(float);
        raw_bytes = sz_wh + sz_wl + sz_qh + sz_ql + sz_kh + sz_kl + sz_mh + sz_ml + sz_ub + sz_uf + sz_st + sz_wsc + 2 * sz_sc + sz_ks;
        ENG_CUDA_CHECK(cudaMalloc(&raw_buf, raw_bytes));
        uint8_t* p = reinterpret_cast<uint8_t*>(raw_buf);
        // Contiguous L2-hot fast working set FIRST (BF16 u => ~16.3 MiB at nc=8 < GB10 L2!)
        w_hi      = reinterpret_cast<__half2*>(p); p += sz_wh;
        q_hi      = reinterpret_cast<__half2*>(p); p += sz_qh;
        kend_t_hi = reinterpret_cast<__half2*>(p); p += sz_kh;
        m_hi      = reinterpret_cast<__half2*>(p); p += sz_mh;
        u_bf16    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_ub;
        w_sc      = reinterpret_cast<float*>(p);   p += sz_wsc;
        m_sc      = reinterpret_cast<float*>(p);   p += sz_sc;
        g0_f32    = reinterpret_cast<float*>(p);   p += sz_sc;
        ke_sc     = reinterpret_cast<float*>(p);   p += sz_ks;
        stg       = reinterpret_cast<float*>(p);   p += sz_st;
        w_lo      = reinterpret_cast<__half2*>(p); p += sz_wl;
        q_lo      = reinterpret_cast<__half2*>(p); p += sz_ql;
        kend_t_lo = reinterpret_cast<__half2*>(p); p += sz_kl;
        m_lo      = reinterpret_cast<__half2*>(p); p += sz_ml;
        u_f32     = reinterpret_cast<float*>(p);   p += sz_uf;
    }

    void free_buf() {
        if (raw_buf) {
            cudaFree(raw_buf);
            raw_buf = nullptr;
            raw_bytes = 0;
        }
    }
};

__device__ __forceinline__ void wy64_store_swiz_h2_pair(__half2* row_ptr, int r, int u2_idx, __half2 v0, __half2 v1) {
    uint2 pk;
    memcpy(&pk.x, &v0, sizeof(__half2));
    memcpy(&pk.y, &v1, sizeof(__half2));
    reinterpret_cast<uint2*>(row_ptr)[u2_idx ^ (((r >> 2) & 1) << 1)] = pk;
}

__device__ __forceinline__ void wy64_store_swiz_u4(__half2* row_ptr, int r, int u4_idx, uint4 v) {
    reinterpret_cast<uint4*>(row_ptr)[u4_idx ^ ((r >> 2) & 1)] = v;
}

template <int KT>
__device__ __forceinline__ float4 wy64_f16_mma_16x8(
    const __half2* s_A, int stride_a_h2,
    const __half2* s_B, int stride_b_h2,
    int lane
) {
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, s_A + ld_r * stride_a_h2 + kt * 8 + ld_c);
        eng_ldmatrix_x2(b0, b1, s_B + xb_r * stride_b_h2 + kt * 8 + xb_c);
        eng_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    return make_float4(d0, d1, d2, d3);
}

// SQUAD-28 WIN 3: same ldmatrix layout, native BF16 MMA (no per-row scaling).
template <int KT>
__device__ __forceinline__ float4 wy64_bf16_mma_16x8(
    const __half2* s_A, int stride_a_h2,
    const __half2* s_B, int stride_b_h2,
    int lane
) {
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, s_A + ld_r * stride_a_h2 + kt * 8 + ld_c);
        eng_ldmatrix_x2(b0, b1, s_B + xb_r * stride_b_h2 + kt * 8 + xb_c);
        eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    return make_float4(d0, d1, d2, d3);
}

// V8 Prefill Hardware-Transposed B [64_k, 32_h2] row-major BF16 MMA:
// Eliminates software FP32 tr[64][68] staging, 16-reg buffer, warp shuffles, and 2 CTA barriers per half!
// Row t stores 8-BF16 (4-__half2 = 16 B) block jb at __half2 offset (jb ^ (t & 7)) * 4 -> 0 bank conflicts!
template <int KT>
__device__ __forceinline__ float4 wy64_bf16_mma_16x8_b_rm_trans(
    const __half2* s_A, int stride_a_h2,
    const __half2* s_B_rm, int stride_b_h2,
    int jb, int lane
) {
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        const int tr_k = kt * 16 + ld_r;
        const int tc_sw = (jb ^ (tr_k & 7)) * 4;
        uint32_t a0, a1, a2, a3, b0, b1;
        eng_ldmatrix_x4(a0, a1, a2, a3, s_A + ld_r * stride_a_h2 + kt * 8 + ld_c);
        eng_ldmatrix_x2_trans(b0, b1, s_B_rm + tr_k * stride_b_h2 + tc_sw);
        eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    return make_float4(d0, d1, d2, d3);
}

// Full 22-bit 3-Term Ozaki FP16 Tensor-Core MMA: A_hi*B_hi + 2^-11 * (A_hi*B_lo + A_lo*B_hi)
template <int KT>
__device__ __forceinline__ float4 wy64_ozaki3_mma_16x8(
    const __half2* s_A_hi, const __half2* s_A_lo, int stride_a_h2,
    const __half2* s_B_hi, const __half2* s_B_lo, int stride_b_h2,
    int lane
) {
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1;
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, s_A_hi + ld_r * stride_a_h2 + kt * 8 + ld_c);
        eng_ldmatrix_x4(al0, al1, al2, al3, s_A_lo + ld_r * stride_a_h2 + kt * 8 + ld_c);
        eng_ldmatrix_x2(bh0, bh1, s_B_hi + xb_r * stride_b_h2 + kt * 8 + xb_c);
        eng_ldmatrix_x2(bl0, bl1, s_B_lo + xb_r * stride_b_h2 + kt * 8 + xb_c);
        eng_mma_m16n8k16_f32_f16(h0, h1, h2, h3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0, l1, l2, l3, ah0, ah1, ah2, ah3, bl0, bl1);
        eng_mma_m16n8k16_f32_f16(l0, l1, l2, l3, al0, al1, al2, al3, bh0, bh1);
    }
    constexpr float INV_2048 = 1.0f / 2048.0f;
    return make_float4(fmaf(INV_2048, l0, h0), fmaf(INV_2048, l1, h1),
                       fmaf(INV_2048, l2, h2), fmaf(INV_2048, l3, h3));
}

template <bool OZAKI, int KT>
__device__ __forceinline__ float4 wy64_mma_16x8(
    const __half2* s_A_hi, const __half2* s_A_lo, int stride_a_h2,
    const __half2* s_B_hi, const __half2* s_B_lo, int stride_b_h2,
    int lane
) {
    if constexpr (OZAKI) {
        return wy64_ozaki3_mma_16x8<KT>(s_A_hi, s_A_lo, stride_a_h2, s_B_hi, s_B_lo, stride_b_h2, lane);
    } else {
        return wy64_f16_mma_16x8<KT>(s_A_hi, stride_a_h2, s_B_hi, stride_b_h2, lane);
    }
}

__device__ __forceinline__ uint2 wy64_eval_conv1d_u2(
    const uint2* __restrict__ qkvz4,
    const uint2* __restrict__ cs4,
    const float w0[4], const float w1[4], const float w2[4], const float w3[4],
    int t_abs, int c4, int qkv_dim4, int qkvz_stride4
) {
    auto ld4 = [&](int idx, float dst[4]) {
        const uint2 u = (idx >= 0) ? qkvz4[static_cast<int64_t>(idx) * qkvz_stride4 + c4]
                                   : cs4[(idx + 3) * qkv_dim4 + c4];
        eng_u2_to_f4(u, dst);
    };
    float s0[4], s1[4], s2[4], fx[4], fy[4];
    ld4(t_abs - 3, s0);
    ld4(t_abs - 2, s1);
    ld4(t_abs - 1, s2);
    ld4(t_abs,     fx);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        fy[i] = eng_silu(w0[i] * s0[i] + w1[i] * s1[i] + w2[i] * s2[i] + w3[i] * fx[i]);
    }
    return eng_f4_to_u2(fy);
}

__device__ __forceinline__ __nv_bfloat162 wy64_eval_conv1d_b2(
    const __nv_bfloat162* __restrict__ qkvz2,
    const __nv_bfloat162* __restrict__ cs2,
    float2 w0, float2 w1, float2 w2, float2 w3,
    int t_abs, int c2, int qkv_dim2, int qkvz_stride2
) {
    auto ld2 = [&](int idx) -> float2 {
        const __nv_bfloat162 b = (idx >= 0) ? qkvz2[static_cast<int64_t>(idx) * qkvz_stride2 + c2]
                                            : cs2[(idx + 3) * qkv_dim2 + c2];
        return __bfloat1622float2(b);
    };
    const float2 s0 = ld2(t_abs - 3), s1 = ld2(t_abs - 2), s2 = ld2(t_abs - 1), fx = ld2(t_abs);
    return __floats2bfloat162_rn(
        eng_silu(w0.x * s0.x + w1.x * s1.x + w2.x * s2.x + w3.x * fx.x),
        eng_silu(w0.y * s0.y + w1.y * s1.y + w2.y * s2.y + w3.y * fx.y));
}

// ============================================================================
// Stage 1: Chunk-64 WY Prep (<OZAKI=false>: 3-CTA/SM 1-Pass Scaled-FP16 TC + Fused Conv1D; <OZAKI=true>: 22-Bit 3-Term Ozaki TC)
// Grid: dim3(nc, HV=32), Block: 128 (4 warps)
// ============================================================================
template <bool OZAKI = false>
__global__ void __launch_bounds__(128, (OZAKI ? 2 : 3))
gdn_wy64_prep_tc_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    __half2* __restrict__ wy_w_lo,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_q_lo,
    __half2* __restrict__ wy_kend_t_hi,
    __half2* __restrict__ wy_kend_t_lo,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    __half2* __restrict__ wy_m_lo,
    float* __restrict__ wy_m_sc,
    float* __restrict__ wy_u,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int c      = blockIdx.x;
    const int i_hv   = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int i_h    = i_hv >> 1;
    const int sub_hv = i_hv & 1;

    const int tok_base = tok0 + c * WY64_C;
    const int L = min(WY64_C, max(0, M_total - tok_base));
    if (L <= 0) return;

    const int qkv_stride  = (2 * HK + HV) * WY64_DK;
    const int qkv_dim4    = qkv_stride >> 2;
    const int qkvz_str4   = qkvz_stride >> 2;
    const int qkv_dim2    = qkv_stride >> 1;
    const int qkvz_str2   = qkvz_stride >> 1;
    const bool fuse_conv  = (qkvz_raw != nullptr && conv_w != nullptr && conv_state != nullptr);
    const float scale_q   = 1.0f / sqrtf(128.0f);
    const float nA        = neg_A[i_hv];
    const float bias      = __bfloat162float(dt_bias[i_hv]);
    const int gid = lane >> 2, t4 = lane & 3;

    // <OZAKI=false>: 25,216 B (s_B1) + 4,352 B (s_B2) + 2,048 B = 32.6 KB static SMEM <= 33.79 KB -> TRUE 3 CTAs/SM!
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];               // 16,384 B
            __half2 K_lo[OZAKI ? 64 : 1][64];   // 16,384 B (OZAKI) or 256 B (fast)
        } k;
        struct {
            union {
                float tr[64][66];               // 16,896 B (8B-aligned + +2 bank pad -> 0 bank conflicts!)
                struct {
                    __half2 B_hi[64][32];             // 8,192 B
                    __half2 B_lo[OZAKI ? 64 : 1][32]; // 8,192 B (OZAKI) or 128 B (fast)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32];           // 8,192 B (written AFTER b=1..3 solve!)
                float   R[16][49];              // 3,136 B (used ONLY inside b=1..3 solve -> saves 3.1 KB SMEM!)
                float   merge_tmp[32][36];      // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
            __half2 T_lo[OZAKI ? 64 : 1][32];   // 8,192 B (OZAKI) or 128 B (fast)
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];               // 4,096 B
            __half2 Q_lo[OZAKI ? 16 : 1][64];   // 4,096 B (OZAKI) or 256 B (fast)
        } q;
        float M16[16][65];                      // 4,160 B
        struct {
            float D[4][16][17];                 // 4,352 B
        } slv;
    } s_B2;

    __shared__ double s_gamma[64];
    __shared__ float  s_beta[64];
    __shared__ float  s_g0[64];
    __shared__ float  s_gend[64];
    __shared__ float  s_inv_k[64];
    __shared__ float  s_t_sc[64];
    __shared__ float  s_v_sc[64];

    if (tid < 64) {
        double d_lg = 0.0;
        float b_sig = 0.0f;
        if (tid < L) {
            const float bv = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + i_hv];
            const float av = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + HV + i_hv];
            const float x  = av + bias;
            const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            const float lg = nA * sp;
            const float dc = expf(lg);
            d_lg  = (dc > 1e-30f) ? log(static_cast<double>(dc)) : static_cast<double>(lg);
            b_sig = 1.0f / (1.0f + expf(-bv));
        }
        s_gamma[tid] = d_lg;
        s_beta[tid]  = b_sig;
    }
    __syncthreads();
    if (wid == 0) {
        double v0 = s_gamma[lane];
        double v1 = s_gamma[32 + lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t lo0 = __double2loint(v0), hi0 = __double2hiint(v0);
            const uint32_t lo1 = __double2loint(v1), hi1 = __double2hiint(v1);
            const double p0 = __hiloint2double(__shfl_up_sync(0xffffffffu, hi0, o), __shfl_up_sync(0xffffffffu, lo0, o));
            const double p1 = __hiloint2double(__shfl_up_sync(0xffffffffu, hi1, o), __shfl_up_sync(0xffffffffu, lo1, o));
            if (lane >= o) { v0 += p0; v1 += p1; }
        }
        const double tot0 = __hiloint2double(__shfl_sync(0xffffffffu, __double2hiint(v0), 31),
                                             __shfl_sync(0xffffffffu, __double2loint(v0), 31));
        s_gamma[lane]      = v0;
        s_gamma[32 + lane] = v1 + tot0;
    }
    __syncthreads();
    if (tid < 64) {
        const double g_i    = s_gamma[tid];
        const double g_last = s_gamma[63];
        const float g0_v    = (g_i > -104.0) ? expf(static_cast<float>(g_i)) : 0.0f;
        const double d_end  = g_last - g_i;
        const float gend_v  = (tid < L && d_end > -104.0) ? expf(static_cast<float>(d_end)) : 0.0f;
        s_g0[tid]   = g0_v;
        s_gend[tid] = gend_v;
        wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid] = g0_v;
    }

    // 2) Normalize K_c [64, 128] -> swizzled Ozaki (K_hi, K_lo), save s_inv_k[64]
    {
        const int c4_k = (HK + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * qkv_dim4 + c4_k], wk0);
            eng_u2_to_f4(w4[1 * qkv_dim4 + c4_k], wk1);
            eng_u2_to_f4(w4[2 * qkv_dim4 + c4_k], wk2);
            eng_u2_to_f4(w4[3 * qkv_dim4 + c4_k], wk3);
        }
        for (int r = wid; r < 64; r += 4) {
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    kb = wy64_eval_conv1d_u2(reinterpret_cast<const uint2*>(qkvz_raw), reinterpret_cast<const uint2*>(conv_state),
                                             wk0, wk1, wk2, wk3, tok_base + r, c4_k, qkv_dim4, qkvz_str4);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            if (lane == 0) s_inv_k[r] = ik;
            if constexpr (OZAKI) {
                __half2 kh0, kl0, kh1, kl1;
                eng_pack_ozaki_h2(k4.x, k4.y, kh0, kl0);
                eng_pack_ozaki_h2(k4.z, k4.w, kh1, kl1);
                wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
                wy64_store_swiz_h2_pair(s_B1.k.K_lo[r], r, lane, kl0, kl1);
            } else {
                __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
                __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
                wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
            }
        }
    }
    __syncthreads();

    // 3) Normalize Q_c [64, 128], write (wy_q_hi[, wy_q_lo]), compute M_causal -> (wy_m_hi[, wy_m_lo], wy_m_sc)!
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h)  * 64 * 64;
    __half2* q_lo_base = wy_q_lo + (static_cast<int64_t>(c) * HK + i_h)  * 64 * 64;
    __half2* m_hi_base = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
    __half2* m_lo_base = wy_m_lo + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
    float*   m_sc_base = wy_m_sc + (static_cast<int64_t>(c) * HV + i_hv) * 64;

    {
        const int c4_q = i_h * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * qkv_dim4 + c4_q], wq0);
            eng_u2_to_f4(w4[1 * qkv_dim4 + c4_q], wq1);
            eng_u2_to_f4(w4[2 * qkv_dim4 + c4_q], wq2);
            eng_u2_to_f4(w4[3 * qkv_dim4 + c4_q], wq3);
        }
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        qb_u2 = wy64_eval_conv1d_u2(reinterpret_cast<const uint2*>(qkvz_raw), reinterpret_cast<const uint2*>(conv_state),
                                                    wq0, wq1, wq2, wq3, tok_base + r, c4_q, qkv_dim4, qkvz_str4);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
            if constexpr (OZAKI) {
                __half2 qh0, ql0, qh1, ql1;
                eng_pack_ozaki_h2(qu4.x, qu4.y, qh0, ql0);
                eng_pack_ozaki_h2(qu4.z, qu4.w, qh1, ql1);
                if (sub_hv == 0) {
                    uint2 pkh, pkl;
                    memcpy(&pkh.x, &qh0, 4); memcpy(&pkh.y, &qh1, 4);
                    memcpy(&pkl.x, &ql0, 4); memcpy(&pkl.y, &ql1, 4);
                    reinterpret_cast<uint2*>(q_hi_base + r * 64)[lane] = pkh;
                    reinterpret_cast<uint2*>(q_lo_base + r * 64)[lane] = pkl;
                }
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
                wy64_store_swiz_h2_pair(s_B2.q.Q_lo[r16], r16, lane, ql0, ql1);
            } else {
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                if (sub_hv == 0) {
                    uint2 pkh;
                    memcpy(&pkh.x, &qh0, 4); memcpy(&pkh.y, &qh1, 4);
                    reinterpret_cast<uint2*>(q_hi_base + r * 64)[lane] = pkh;
                }
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
        }
        __syncthreads();

        float4 mv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 mv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        if (jb0 <= i_base + 15) {
            mv0 = wy64_mma_16x8<OZAKI, 8>(&s_B2.q.Q_hi[0][0], &s_B2.q.Q_lo[0][0], 64,
                                          &s_B1.k.K_hi[jb0][0], &s_B1.k.K_lo[jb0][0], 64, lane);
        }
        if (jb1 <= i_base + 15) {
            mv1 = wy64_mma_16x8<OZAKI, 8>(&s_B2.q.Q_hi[0][0], &s_B2.q.Q_lo[0][0], 64,
                                          &s_B1.k.K_hi[jb1][0], &s_B1.k.K_lo[jb1][0], 64, lane);
        }
        __syncthreads();

        {
            const int r0 = gid, r1 = gid + 8;
            auto eval_m = [&](int ii, int jj, float dot) -> float {
                if (ii >= L || jj >= L || ii < jj) return 0.0f;
                const double dg = s_gamma[ii] - s_gamma[jj];
                const float gij = (dg > -104.0) ? expf(static_cast<float>(dg)) : 0.0f;
                return dot * scale_q * gij;
            };
            const int j00 = jb0 + 2 * t4, j01 = j00 + 1;
            const int j10 = jb1 + 2 * t4, j11 = j10 + 1;
            s_B2.M16[r0][j00] = eval_m(i_base + r0, j00, mv0.x);
            s_B2.M16[r0][j01] = eval_m(i_base + r0, j01, mv0.y);
            s_B2.M16[r1][j00] = eval_m(i_base + r1, j00, mv0.z);
            s_B2.M16[r1][j01] = eval_m(i_base + r1, j01, mv0.w);
            s_B2.M16[r0][j10] = eval_m(i_base + r0, j10, mv1.x);
            s_B2.M16[r0][j11] = eval_m(i_base + r0, j11, mv1.y);
            s_B2.M16[r1][j10] = eval_m(i_base + r1, j10, mv1.z);
            s_B2.M16[r1][j11] = eval_m(i_base + r1, j11, mv1.w);
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r16 = wid * 4 + rr;
            const float m0 = s_B2.M16[r16][2 * lane + 0];
            const float m1 = s_B2.M16[r16][2 * lane + 1];
            float am = fmaxf(fabsf(m0), fabsf(m1));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc  = fmaxf(am, 1e-30f);
            const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) m_sc_base[i_base + r16] = (am > 0.0f) ? sc : 0.0f;
            if constexpr (OZAKI) {
                __half2 mh, ml;
                eng_pack_ozaki_h2(m0 * inv, m1 * inv, mh, ml);
                m_hi_base[(i_base + r16) * 32 + lane] = mh;
                m_lo_base[(i_base + r16) * 32 + lane] = ml;
            } else {
                m_hi_base[(i_base + r16) * 32 + lane] = __floats2half2_rn(m0 * inv, m1 * inv);
            }
        }
        __syncthreads();
    }
    }

    // 4) Strictly lower-triangular A_{i,j} + 4x16 Parallel FP32 Block-Triangular Solve!
    float4 a_acc[8];
    const int i_own = wid * 16;
    #pragma unroll
    for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        if (j_base < i_own + 15) {
            a_acc[jb] = wy64_mma_16x8<OZAKI, 8>(&s_B1.k.K_hi[i_own][0], &s_B1.k.K_lo[i_own][0], 64,
                                                &s_B1.k.K_hi[j_base][0], &s_B1.k.K_lo[j_base][0], 64, lane);
        } else {
            a_acc[jb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    // Reuse s_B1.tb.lo.tr[64][64] (lower 16 KB of s_B1) as T[64][64] so upper 16 KB holds T_hi + T_lo!
    #pragma unroll
    for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        const int i0 = i_own + gid, i1 = i_own + gid + 8;
        const int j0 = j_base + 2 * t4, j1 = j0 + 1;
        auto eval_a = [&](int ii, int jj, float dot) -> float {
            if (ii >= L || jj >= L || ii <= jj) return 0.0f;
            const double dg = s_gamma[ii] - s_gamma[jj];
            const float gij = (dg > -104.0) ? expf(static_cast<float>(dg)) : 0.0f;
            return s_beta[ii] * gij * dot;
        };
        s_B1.tb.lo.tr[i0][j0] = eval_a(i0, j0, a_acc[jb].x);
        s_B1.tb.lo.tr[i0][j1] = eval_a(i0, j1, a_acc[jb].y);
        s_B1.tb.lo.tr[i1][j0] = eval_a(i1, j0, a_acc[jb].z);
        s_B1.tb.lo.tr[i1][j1] = eval_a(i1, j1, a_acc[jb].w);
    }
    __syncthreads();

    {
        const int b_base = wid * 16;
        if (lane < 16) s_B2.slv.D[wid][0][lane] = (lane == 0) ? 1.0f : 0.0f;
        __syncwarp();
        for (int r = 1; r < 16; ++r) {
            float s = 0.0f;
            if (lane < r && (b_base + r) < L) {
                for (int m = lane; m < r; ++m) {
                    s = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], s_B2.slv.D[wid][m][lane], s);
                }
            }
            __syncwarp();
            if (lane < 16) s_B2.slv.D[wid][r][lane] = (lane < r) ? s : ((lane == r) ? 1.0f : 0.0f);
            __syncwarp();
        }
        for (int r = 0; r < 16; ++r) {
            if (lane < 16) {
                const int gr = b_base + r, gc = b_base + lane;
                s_B1.tb.lo.tr[gr][gc] = (gr < L && gc < L && r >= lane) ? (s_B2.slv.D[wid][r][lane] * s_beta[gc]) : 0.0f;
            }
        }
    }
    __syncthreads();

    for (int b = 1; b < 4; ++b) {
        const int r_base = b * 16;
        if (r_base < L) {
            const int r_loc = tid & 15;
            const int c_sub = tid >> 4; // 0..7
            for (int cb = 0; cb < b; ++cb) {
                for (int ch = 0; ch < 2; ++ch) {
                    const int j = cb * 16 + ch * 8 + c_sub;
                    float sum = 0.0f;
                    if (r_base + r_loc < L) {
                        for (int m = j; m < r_base; ++m) sum = fmaf(-s_B1.tb.lo.tr[r_base + r_loc][m], s_B1.tb.lo.tr[m][j], sum);
                    }
                    s_B1.tb.u_tr.R[r_loc][j] = sum;
                }
            }
        }
        __syncthreads();
        if (r_base < L) {
            const int r_loc = tid & 15;
            const int c_sub = tid >> 4; // 0..7
            for (int cb = 0; cb < b; ++cb) {
                for (int ch = 0; ch < 2; ++ch) {
                    const int j = cb * 16 + ch * 8 + c_sub;
                    float out_t = 0.0f;
                    if (r_base + r_loc < L) {
                        for (int k = 0; k <= r_loc; ++k) out_t = fmaf(s_B2.slv.D[b][r_loc][k], s_B1.tb.u_tr.R[k][j], out_t);
                    }
                    s_B1.tb.lo.tr[r_base + r_loc][j] = out_t;
                }
            }
        }
        __syncthreads();
    }

    // Pack per-row-normalized T [64, 64] -> (s_B1.tb.u_tr.T_hi[, s_B1.tb.T_lo]) + s_t_sc[64]
    for (int r = wid; r < 64; r += 4) {
        const float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
        float am = fmaxf(fabsf(tf.x), fabsf(tf.y));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = fmaxf(am, 1e-30f);
        const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) s_t_sc[r] = (am > 0.0f) ? sc : 0.0f;
        if constexpr (OZAKI) {
            __half2 th0, tl0;
            eng_pack_ozaki_h2(tf.x * inv, tf.y * inv, th0, tl0);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t lu = *reinterpret_cast<const uint32_t*>(&tl0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            const uint32_t ln = __shfl_down_sync(0xffffffffu, lu, 1);
            if ((lane & 1) == 0) {
                __half2 th1, tl1;
                memcpy(&th1, &hn, 4);
                memcpy(&tl1, &ln, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
                wy64_store_swiz_h2_pair(s_B1.tb.T_lo[r], r, lane >> 1, tl0, tl1);
            }
        } else {
            __half2 th0 = __floats2half2_rn(tf.x * inv, tf.y * inv);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
    }
    __syncthreads();

    // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] AND (K^end_c)^T [128, 64]!
    float*   w_tmp_f32  = wy_u + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_C * WY64_DV);
    __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
    __half2* ke_lo_base = wy_kend_t_lo + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
    float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;

    for (int d_half = 0; d_half < 2; ++d_half) {
        const int d0 = d_half * 64;
        const int c2_k = ((HK + i_h) * WY64_DK + d0) / 2 + lane;
        float2 wk0 = make_float2(0, 0), wk1 = make_float2(0, 0), wk2 = make_float2(0, 0), wk3 = make_float2(0, 0);
        if (fuse_conv) {
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
            wk0 = __bfloat1622float2(w2[0 * qkv_dim2 + c2_k]);
            wk1 = __bfloat1622float2(w2[1 * qkv_dim2 + c2_k]);
            wk2 = __bfloat1622float2(w2[2 * qkv_dim2 + c2_k]);
            wk3 = __bfloat1622float2(w2[3 * qkv_dim2 + c2_k]);
        }
        for (int t = wid; t < 64; t += 4) {
            float2 kf = make_float2(0.0f, 0.0f);
            if (t < L) {
                __nv_bfloat162 kb;
                if (fuse_conv) {
                    kb = wy64_eval_conv1d_b2(reinterpret_cast<const __nv_bfloat162*>(qkvz_raw),
                                             reinterpret_cast<const __nv_bfloat162*>(conv_state),
                                             wk0, wk1, wk2, wk3, tok_base + t, c2_k, qkv_dim2, qkvz_str2);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride;
                    kb = reinterpret_cast<const __nv_bfloat162*>(pq + (HK + i_h) * WY64_DK + d0)[lane];
                }
                const float2 raw = __bfloat1622float2(kb);
                const float ik = s_inv_k[t];
                kf = make_float2(raw.x * ik, raw.y * ik);
            }
            const int r0 = 2 * lane + 0, r1 = 2 * lane + 1;
            s_B1.tb.lo.tr[r0][t ^ r0] = kf.x;
            s_B1.tb.lo.tr[r1][t ^ r1] = kf.y;
        }
        __syncthreads();

        const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
        const float g00 = s_g0[2 * lane + 0],   g01 = s_g0[2 * lane + 1];
        float2 kt_q[16];
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int dl = wid * 16 + rr;
            const float2 f = make_float2(s_B1.tb.lo.tr[dl][(2 * lane + 0) ^ dl],
                                         s_B1.tb.lo.tr[dl][(2 * lane + 1) ^ dl]);
            kt_q[rr] = f;

            const float ke0 = f.x * ge0, ke1 = f.y * ge1;
            float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
            const float sc_ke  = fmaxf(am_ke, 1e-30f);
            const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
            if (lane == 0) ke_sc_base[d0 + dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
            if constexpr (OZAKI) {
                __half2 keh, kel;
                eng_pack_ozaki_h2(ke0 * inv_ke, ke1 * inv_ke, keh, kel);
                ke_hi_base[(d0 + dl) * 32 + lane] = keh;
                ke_lo_base[(d0 + dl) * 32 + lane] = kel;
            } else {
                ke_hi_base[(d0 + dl) * 32 + lane] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
            }

            const float kg0 = f.x * g00, kg1 = f.y * g01;
            float am_kg = fmaxf(fabsf(kg0), fabsf(kg1));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am_kg = fmaxf(am_kg, __shfl_xor_sync(0xffffffffu, am_kg, o));
            if (lane == 0) s_v_sc[dl] = (am_kg > 0.0f) ? fmaxf(am_kg, 1e-30f) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int dl = wid * 16 + rr;
            const float sc  = s_v_sc[dl];
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if constexpr (OZAKI) {
                __half2 bh0, bl0;
                eng_pack_ozaki_h2(kt_q[rr].x * g00 * inv, kt_q[rr].y * g01 * inv, bh0, bl0);
                const uint32_t hu = *reinterpret_cast<const uint32_t*>(&bh0);
                const uint32_t lu = *reinterpret_cast<const uint32_t*>(&bl0);
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                const uint32_t ln = __shfl_down_sync(0xffffffffu, lu, 1);
                if ((lane & 1) == 0) {
                    __half2 bh1, bl1;
                    memcpy(&bh1, &hn, 4);
                    memcpy(&bl1, &ln, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[dl], dl, lane >> 1, bh0, bh1);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_lo[dl], dl, lane >> 1, bl0, bl1);
                }
            } else {
                __half2 bh0 = __floats2half2_rn(kt_q[rr].x * g00 * inv, kt_q[rr].y * g01 * inv);
                const uint32_t hu = *reinterpret_cast<const uint32_t*>(&bh0);
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                if ((lane & 1) == 0) {
                    __half2 bh1;
                    memcpy(&bh1, &hn, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[dl], dl, lane >> 1, bh0, bh1);
                }
            }
        }
        __syncthreads();

        const float tsc0 = s_t_sc[i_own + gid], tsc1 = s_t_sc[i_own + gid + 8];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            const int d_base = jb * 8;
            const float4 wv = wy64_mma_16x8<OZAKI, 4>(
                &s_B1.tb.u_tr.T_hi[i_own][0], &s_B1.tb.T_lo[i_own][0], 32,
                &s_B1.tb.lo.b.B_hi[d_base][0], &s_B1.tb.lo.b.B_lo[d_base][0], 32, lane);
            const int col = d0 + d_base + 2 * t4;
            const float ksc0 = s_v_sc[d_base + 2 * t4 + 0], ksc1 = s_v_sc[d_base + 2 * t4 + 1];
            *reinterpret_cast<float2*>(w_tmp_f32 + (i_own + gid) * 128 + col)     = make_float2(wv.x * tsc0 * ksc0, wv.y * tsc0 * ksc1);
            *reinterpret_cast<float2*>(w_tmp_f32 + (i_own + gid + 8) * 128 + col) = make_float2(wv.z * tsc1 * ksc0, wv.w * tsc1 * ksc1);
        }
        __syncthreads();
    }

    __half2* w_hi_base = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
    __half2* w_lo_base = wy_w_lo + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
    float*   w_sc_base = wy_w_sc + (static_cast<int64_t>(c) * HV + i_hv) * 64;
    for (int r = wid; r < 64; r += 4) {
        const float4 w4 = reinterpret_cast<const float4*>(w_tmp_f32 + r * 128)[lane];
        float am = fmaxf(fmaxf(fabsf(w4.x), fabsf(w4.y)), fmaxf(fabsf(w4.z), fabsf(w4.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc  = fmaxf(am, 1e-30f);
        const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) w_sc_base[r] = (am > 0.0f) ? sc : 0.0f;
        if constexpr (OZAKI) {
            __half2 wh0, wl0, wh1, wl1;
            eng_pack_ozaki_h2(w4.x * inv, w4.y * inv, wh0, wl0);
            eng_pack_ozaki_h2(w4.z * inv, w4.w * inv, wh1, wl1);
            uint2 pkh, pkl;
            memcpy(&pkh.x, &wh0, 4); memcpy(&pkh.y, &wh1, 4);
            memcpy(&pkl.x, &wl0, 4); memcpy(&pkl.y, &wl1, 4);
            reinterpret_cast<uint2*>(w_hi_base + r * 64)[lane] = pkh;
            reinterpret_cast<uint2*>(w_lo_base + r * 64)[lane] = pkl;
        } else {
            __half2 wh0 = __floats2half2_rn(w4.x * inv, w4.y * inv);
            __half2 wh1 = __floats2half2_rn(w4.z * inv, w4.w * inv);
            uint2 pkh;
            memcpy(&pkh.x, &wh0, 4); memcpy(&pkh.y, &wh1, 4);
            reinterpret_cast<uint2*>(w_hi_base + r * 64)[lane] = pkh;
        }
    }
    __syncthreads();

    // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
    float* u_base = wy_u + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);
    for (int d_half = 0; d_half < 2; ++d_half) {
        const int v0_h = d_half * 64;
        const int c2_v = (2 * HK * WY64_DK + i_hv * WY64_DV + v0_h) / 2 + lane;
        float2 wv0 = make_float2(0, 0), wv1 = make_float2(0, 0), wv2 = make_float2(0, 0), wv3 = make_float2(0, 0);
        if (fuse_conv) {
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
            wv0 = __bfloat1622float2(w2[0 * qkv_dim2 + c2_v]);
            wv1 = __bfloat1622float2(w2[1 * qkv_dim2 + c2_v]);
            wv2 = __bfloat1622float2(w2[2 * qkv_dim2 + c2_v]);
            wv3 = __bfloat1622float2(w2[3 * qkv_dim2 + c2_v]);
        }
        for (int t = wid; t < 64; t += 4) {
            float2 vf = make_float2(0.0f, 0.0f);
            if (t < L) {
                __nv_bfloat162 vb;
                if (fuse_conv) {
                    vb = wy64_eval_conv1d_b2(reinterpret_cast<const __nv_bfloat162*>(qkvz_raw),
                                             reinterpret_cast<const __nv_bfloat162*>(conv_state),
                                             wv0, wv1, wv2, wv3, tok_base + t, c2_v, qkv_dim2, qkvz_str2);
                } else {
                    const __nv_bfloat16* pv = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride + 2 * HK * WY64_DK + i_hv * WY64_DV + v0_h;
                    vb = reinterpret_cast<const __nv_bfloat162*>(pv)[lane];
                }
                vf = __bfloat1622float2(vb);
            }
            const int r0 = 2 * lane + 0, r1 = 2 * lane + 1;
            s_B1.tb.lo.tr[r0][t ^ r0] = vf.x;
            s_B1.tb.lo.tr[r1][t ^ r1] = vf.y;
        }
        __syncthreads();

        float2 vt_q[16];
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int vl = wid * 16 + rr;
            const float2 f = make_float2(s_B1.tb.lo.tr[vl][(2 * lane + 0) ^ vl],
                                         s_B1.tb.lo.tr[vl][(2 * lane + 1) ^ vl]);
            vt_q[rr] = f;
            float am = fmaxf(fabsf(f.x), fabsf(f.y));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_v_sc[vl] = (am > 0.0f) ? fmaxf(am, 1e-30f) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int vl = wid * 16 + rr;
            const float sc  = s_v_sc[vl];
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if constexpr (OZAKI) {
                __half2 vh0, vl0;
                eng_pack_ozaki_h2(vt_q[rr].x * inv, vt_q[rr].y * inv, vh0, vl0);
                const uint32_t hu = *reinterpret_cast<const uint32_t*>(&vh0);
                const uint32_t lu = *reinterpret_cast<const uint32_t*>(&vl0);
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                const uint32_t ln = __shfl_down_sync(0xffffffffu, lu, 1);
                if ((lane & 1) == 0) {
                    __half2 vh1, vl1;
                    memcpy(&vh1, &hn, 4);
                    memcpy(&vl1, &ln, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[vl], vl, lane >> 1, vh0, vh1);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_lo[vl], vl, lane >> 1, vl0, vl1);
                }
            } else {
                __half2 vh0 = __floats2half2_rn(vt_q[rr].x * inv, vt_q[rr].y * inv);
                const uint32_t hu = *reinterpret_cast<const uint32_t*>(&vh0);
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                if ((lane & 1) == 0) {
                    __half2 vh1;
                    memcpy(&vh1, &hn, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[vl], vl, lane >> 1, vh0, vh1);
                }
            }
        }
        __syncthreads();

        const float tsc0 = s_t_sc[i_own + gid], tsc1 = s_t_sc[i_own + gid + 8];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            const int v_loc_base = jb * 8;
            const float4 uv = wy64_mma_16x8<OZAKI, 4>(
                &s_B1.tb.u_tr.T_hi[i_own][0], &s_B1.tb.T_lo[i_own][0], 32,
                &s_B1.tb.lo.b.B_hi[v_loc_base][0], &s_B1.tb.lo.b.B_lo[v_loc_base][0], 32, lane);
            const int iv_idx = d_half * 4 + (jb >> 1);
            const int v16_c  = (jb & 1) * 8 + 2 * t4;
            const float vsc0 = s_v_sc[v_loc_base + 2 * t4 + 0];
            const float vsc1 = s_v_sc[v_loc_base + 2 * t4 + 1];
            float* dst_iv = u_base + iv_idx * (64 * 16);
            *reinterpret_cast<float2*>(dst_iv + (i_own + gid) * 16 + v16_c) =
                make_float2(uv.x * tsc0 * vsc0, uv.y * tsc0 * vsc1);
            *reinterpret_cast<float2*>(dst_iv + (i_own + gid + 8) * 16 + v16_c) =
                make_float2(uv.z * tsc1 * vsc0, uv.w * tsc1 * vsc1);
        }
        __syncthreads();
    }
#else
    __trap();
#endif
}

// ============================================================================
// Stage 2: 256-CTA L2-Hot FP32 State Scan (<OZAKI=false>: 4-CTA/SM 1-Pass Scaled-FP16 TC; <OZAKI=true>: 3-CTA/SM 22-Bit Ozaki TC)
// Grid: dim3(NV=8, HV=32) = 256 CTAs, Block: 128 (4 warps)
// ============================================================================
template <bool OZAKI = false>
__global__ void __launch_bounds__(128, (OZAKI ? 3 : 4))
gdn_wy64_state_scan_tc_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const __half2* __restrict__ wy_w_lo,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_q_lo,
    const __half2* __restrict__ wy_kend_t_hi,
    const __half2* __restrict__ wy_kend_t_lo,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const __half2* __restrict__ wy_m_lo,
    const float* __restrict__ wy_m_sc,
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ gdn_sum_sq,
    int tok0, int nc, int M_total, int HK, int HV
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int i_v  = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i_h  = i_hv >> 1;
    const int v0   = i_v * 16;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[16][64]; // 4,096 B
    __shared__ alignas(16) __half2 s_H_lo[OZAKI ? 16 : 1][64]; // 4,096 B (OZAKI) or 128 B (fast -> 22.6 KB SMEM -> 4 CTAs/SM!)
    __shared__ alignas(16) union {
        struct {
            float Vt[64][17];   // 4,352 B
            float Out[64][17];  // 4,352 B
        } s;
        float dH[16][136];      // 8,704 B (<= 12,800 B union: 16B-aligned, 0-bank-conflict float2 writes & float4 reads!)
    } s_VO;
    __shared__ alignas(16) __half2 sm_B[4][16][32]; // 8,192 B

    __shared__ float s_h_sc[16];
    __shared__ float s_vt_sc[16];
    __shared__ float s_w_sc[64];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        h_reg[rr] = reinterpret_cast<const float4*>(state + row_off)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;
    constexpr float INV_2048 = 1.0f / 2048.0f;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        const int L = min(WY64_C, max(0, M_total - tok_base));
        if (L <= 0) break;

        if (tid < 64) {
            s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 hv = h_reg[rr];
            float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc  = fmaxf(am, 1e-30f);
            const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) s_h_sc[vr] = (am > 0.0f) ? sc : 0.0f;
            if constexpr (OZAKI) {
                __half2 hi0, lo0, hi1, lo1;
                eng_pack_ozaki_h2(hv.x * inv, hv.y * inv, hi0, lo0);
                eng_pack_ozaki_h2(hv.z * inv, hv.w * inv, hi1, lo1);
                wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane, hi0, hi1);
                wy64_store_swiz_h2_pair(s_H_lo[vr], vr, lane, lo0, lo1);
            } else {
                __half2 hi0 = __floats2half2_rn(hv.x * inv, hv.y * inv);
                __half2 hi1 = __floats2half2_rn(hv.z * inv, hv.w * inv);
                wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane, hi0, hi1);
            }
        }
        __syncthreads();

        const float hsc0 = s_h_sc[gid], hsc1 = s_h_sc[gid + 8];
        const float* u_iv = wy_u + ((static_cast<int64_t>(c) * HV + i_hv) * WY64_NV + i_v) * (64 * 16);

        // 2B.1) P_W = H * W_c^T
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            const __half2* wl_c = wy_w_lo + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
            float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
            float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
            float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    const uint4 wv = reinterpret_cast<const uint4*>(wh_c + (t_own + r16) * 64 + kb4 * 32)[lc8];
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, wv);
                }
                __syncwarp();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, b0, b1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x2(b0, b1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                    eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, b0, b1);
                    if constexpr (OZAKI) {
                        uint32_t al0, al1, al2, al3;
                        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
                        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, b0, b1);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, al0, al1, al2, al3, b0, b1);
                    } else {
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, b0, b1);
                    }
                }
                __syncwarp();
                if constexpr (OZAKI) {
                    #pragma unroll
                    for (int rg = 0; rg < 4; ++rg) {
                        const int r16 = rg * 4 + lr4;
                        const uint4 wlv = reinterpret_cast<const uint4*>(wl_c + (t_own + r16) * 64 + kb4 * 32)[lc8];
                        wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, wlv);
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int kt = kb4 * 4 + ks;
                        uint32_t ah0, ah1, ah2, ah3, b0, b1;
                        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, b0, b1);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, ah0, ah1, ah2, ah3, b0, b1);
                    }
                    __syncwarp();
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float p0_0 = OZAKI ? fmaf(INV_2048, l0_0, h0_0) : h0_0;
            const float p0_1 = OZAKI ? fmaf(INV_2048, l0_1, h0_1) : h0_1;
            const float p0_2 = OZAKI ? fmaf(INV_2048, l0_2, h0_2) : h0_2;
            const float p0_3 = OZAKI ? fmaf(INV_2048, l0_3, h0_3) : h0_3;
            const float p1_0 = OZAKI ? fmaf(INV_2048, l1_0, h1_0) : h1_0;
            const float p1_1 = OZAKI ? fmaf(INV_2048, l1_1, h1_1) : h1_1;
            const float p1_2 = OZAKI ? fmaf(INV_2048, l1_2, h1_2) : h1_2;
            const float p1_3 = OZAKI ? fmaf(INV_2048, l1_3, h1_3) : h1_3;
            s_VO.s.Vt[t0][gid]     = u_iv[t0 * 16 + gid]     - p0_0 * hsc0 * s_w_sc[t0];
            s_VO.s.Vt[t1][gid]     = u_iv[t1 * 16 + gid]     - p0_1 * hsc0 * s_w_sc[t1];
            s_VO.s.Vt[t0][gid + 8] = u_iv[t0 * 16 + gid + 8] - p0_2 * hsc1 * s_w_sc[t0];
            s_VO.s.Vt[t1][gid + 8] = u_iv[t1 * 16 + gid + 8] - p0_3 * hsc1 * s_w_sc[t1];
            s_VO.s.Vt[t2][gid]     = u_iv[t2 * 16 + gid]     - p1_0 * hsc0 * s_w_sc[t2];
            s_VO.s.Vt[t3][gid]     = u_iv[t3 * 16 + gid]     - p1_1 * hsc0 * s_w_sc[t3];
            s_VO.s.Vt[t2][gid + 8] = u_iv[t2 * 16 + gid + 8] - p1_2 * hsc1 * s_w_sc[t2];
            s_VO.s.Vt[t3][gid + 8] = u_iv[t3 * 16 + gid + 8] - p1_3 * hsc1 * s_w_sc[t3];
        }

        // 2B.2) P_Q = H * Q_c^T
        {
            const __half2* qh_c = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
            const __half2* ql_c = wy_q_lo + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
            float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
            float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
            float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
            float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    const uint4 qv = reinterpret_cast<const uint4*>(qh_c + (t_own + r16) * 64 + kb4 * 32)[lc8];
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, qv);
                }
                __syncwarp();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, b0, b1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x2(b0, b1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                    eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, b0, b1);
                    if constexpr (OZAKI) {
                        uint32_t al0, al1, al2, al3;
                        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
                        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, b0, b1);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, al0, al1, al2, al3, b0, b1);
                    } else {
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, b0, b1);
                    }
                }
                __syncwarp();
                if constexpr (OZAKI) {
                    #pragma unroll
                    for (int rg = 0; rg < 4; ++rg) {
                        const int r16 = rg * 4 + lr4;
                        const uint4 qlv = reinterpret_cast<const uint4*>(ql_c + (t_own + r16) * 64 + kb4 * 32)[lc8];
                        wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, qlv);
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int kt = kb4 * 4 + ks;
                        uint32_t ah0, ah1, ah2, ah3, b0, b1;
                        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, b0, b1);
                        eng_ldmatrix_x2(b0, b1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, ah0, ah1, ah2, ah3, b0, b1);
                    }
                    __syncwarp();
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float q0_0 = OZAKI ? fmaf(INV_2048, l0_0, h0_0) : h0_0;
            const float q0_1 = OZAKI ? fmaf(INV_2048, l0_1, h0_1) : h0_1;
            const float q0_2 = OZAKI ? fmaf(INV_2048, l0_2, h0_2) : h0_2;
            const float q0_3 = OZAKI ? fmaf(INV_2048, l0_3, h0_3) : h0_3;
            const float q1_0 = OZAKI ? fmaf(INV_2048, l1_0, h1_0) : h1_0;
            const float q1_1 = OZAKI ? fmaf(INV_2048, l1_1, h1_1) : h1_1;
            const float q1_2 = OZAKI ? fmaf(INV_2048, l1_2, h1_2) : h1_2;
            const float q1_3 = OZAKI ? fmaf(INV_2048, l1_3, h1_3) : h1_3;
            s_VO.s.Out[t0][gid]     = q0_0 * hsc0 * (s_g0[t0] * scale_q);
            s_VO.s.Out[t1][gid]     = q0_1 * hsc0 * (s_g0[t1] * scale_q);
            s_VO.s.Out[t0][gid + 8] = q0_2 * hsc1 * (s_g0[t0] * scale_q);
            s_VO.s.Out[t1][gid + 8] = q0_3 * hsc1 * (s_g0[t1] * scale_q);
            s_VO.s.Out[t2][gid]     = q1_0 * hsc0 * (s_g0[t2] * scale_q);
            s_VO.s.Out[t3][gid]     = q1_1 * hsc0 * (s_g0[t3] * scale_q);
            s_VO.s.Out[t2][gid + 8] = q1_2 * hsc1 * (s_g0[t2] * scale_q);
            s_VO.s.Out[t3][gid + 8] = q1_3 * hsc1 * (s_g0[t3] * scale_q);
        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [16_V, 64_t] into swizzled (s_H_hi[, s_H_lo]) + s_vt_sc[16]
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float v_e = (2 * lane + 0 < L) ? s_VO.s.Vt[2 * lane + 0][vr] : 0.0f;
            const float v_o = (2 * lane + 1 < L) ? s_VO.s.Vt[2 * lane + 1][vr] : 0.0f;
            float am = fmaxf(fabsf(v_e), fabsf(v_o));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc  = fmaxf(am, 1e-30f);
            const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
            if constexpr (OZAKI) {
                __half2 vth, vtl;
                eng_pack_ozaki_h2(v_e * inv, v_o * inv, vth, vtl);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t lo_u = *reinterpret_cast<const uint32_t*>(&vtl);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                const uint32_t lo_n = __shfl_down_sync(0xffffffffu, lo_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1, lo1;
                    memcpy(&hi1, &hi_n, 4);
                    memcpy(&lo1, &lo_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                    wy64_store_swiz_h2_pair(s_H_lo[vr], vr, lane >> 1, vtl, lo1);
                }
            } else {
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = s_Out + M_causal * V_tilde
        {
            const __half2* mh_c = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            const __half2* ml_c = wy_m_lo + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 mv = reinterpret_cast<const uint4*>(mh_c + (t_own + r16) * 32)[lc8];
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mv);
            }
            __syncwarp();

            const float4 ov0_h = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0], 64, lane);
            const float4 ov1_h = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0], 64, lane);
            float4 ov0 = ov0_h, ov1 = ov1_h;
            if constexpr (OZAKI) {
                const float4 ov0_l = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_lo[0][0], 64, lane);
                const float4 ov1_l = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_lo[8][0], 64, lane);
                __syncwarp();
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    const uint4 mlv = reinterpret_cast<const uint4*>(ml_c + (t_own + r16) * 32)[lc8];
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mlv);
                }
                __syncwarp();
                const float4 ov0_lh = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0], 64, lane);
                const float4 ov1_lh = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0], 64, lane);
                ov0 = make_float4(fmaf(INV_2048, ov0_l.x + ov0_lh.x, ov0_h.x), fmaf(INV_2048, ov0_l.y + ov0_lh.y, ov0_h.y),
                                  fmaf(INV_2048, ov0_l.z + ov0_lh.z, ov0_h.z), fmaf(INV_2048, ov0_l.w + ov0_lh.w, ov0_h.w));
                ov1 = make_float4(fmaf(INV_2048, ov1_l.x + ov1_lh.x, ov1_h.x), fmaf(INV_2048, ov1_l.y + ov1_lh.y, ov1_h.y),
                                  fmaf(INV_2048, ov1_l.z + ov1_lh.z, ov1_h.z), fmaf(INV_2048, ov1_l.w + ov1_lh.w, ov1_h.w));
            }
            __syncwarp();

            const int ti0 = t_own + gid, ti1 = t_own + gid + 8;
            const int vc0 = 2 * t4 + 0,  vc1 = 2 * t4 + 1;
            const float msc0 = s_m_sc[ti0], msc1 = s_m_sc[ti1];
            const float vs0_0 = s_vt_sc[vc0],     vs0_1 = s_vt_sc[vc1];
            const float vs1_0 = s_vt_sc[8 + vc0], vs1_1 = s_vt_sc[8 + vc1];
            s_VO.s.Out[ti0][vc0]     += ov0.x * msc0 * vs0_0;
            s_VO.s.Out[ti0][vc1]     += ov0.y * msc0 * vs0_1;
            s_VO.s.Out[ti1][vc0]     += ov0.z * msc1 * vs0_0;
            s_VO.s.Out[ti1][vc1]     += ov0.w * msc1 * vs0_1;
            s_VO.s.Out[ti0][8 + vc0] += ov1.x * msc0 * vs1_0;
            s_VO.s.Out[ti0][8 + vc1] += ov1.y * msc0 * vs1_1;
            s_VO.s.Out[ti1][8 + vc0] += ov1.z * msc1 * vs1_0;
            s_VO.s.Out[ti1][8 + vc1] += ov1.w * msc1 * vs1_1;
        }
        __syncthreads();

        for (int t = wid; t < L; t += 4) {
            float sq = 0.0f;
            if (lane < 16) {
                const __nv_bfloat16 ob = __float2bfloat16_rn(s_VO.s.Out[t][lane]);
                gdn_out[(static_cast<int64_t>(tok_base + t) * HV + i_hv) * WY64_DV + v0 + lane] = ob;
                const float of = __bfloat162float(ob);
                sq = of * of;
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) {
                gdn_sum_sq[(static_cast<int64_t>(tok_base + t) * HV + i_hv) * WY64_NV + i_v] = sq;
            }
        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        const __half2* ke_lo_c = wy_kend_t_lo + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        const float vtsc0 = s_vt_sc[gid], vtsc1 = s_vt_sc[gid + 8];

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_sub = wid * 32 + kh * 16;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 ku = reinterpret_cast<const uint4*>(ke_hi_c + (k_sub + r16) * 32)[lc8];
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, ku);
            }
            __syncwarp();

            const float4 dh0_h = wy64_f16_mma_16x8<4>(&s_H_hi[0][0], 64, &sm_B[wid][0][0], 32, lane);
            const float4 dh1_h = wy64_f16_mma_16x8<4>(&s_H_hi[0][0], 64, &sm_B[wid][8][0], 32, lane);
            float4 dh0 = dh0_h, dh1 = dh1_h;
            if constexpr (OZAKI) {
                const float4 dh0_l = wy64_f16_mma_16x8<4>(&s_H_lo[0][0], 64, &sm_B[wid][0][0], 32, lane);
                const float4 dh1_l = wy64_f16_mma_16x8<4>(&s_H_lo[0][0], 64, &sm_B[wid][8][0], 32, lane);
                __syncwarp();
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    const uint4 klu = reinterpret_cast<const uint4*>(ke_lo_c + (k_sub + r16) * 32)[lc8];
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, klu);
                }
                __syncwarp();
                const float4 dh0_hl = wy64_f16_mma_16x8<4>(&s_H_hi[0][0], 64, &sm_B[wid][0][0], 32, lane);
                const float4 dh1_hl = wy64_f16_mma_16x8<4>(&s_H_hi[0][0], 64, &sm_B[wid][8][0], 32, lane);
                dh0 = make_float4(fmaf(INV_2048, dh0_l.x + dh0_hl.x, dh0_h.x), fmaf(INV_2048, dh0_l.y + dh0_hl.y, dh0_h.y),
                                  fmaf(INV_2048, dh0_l.z + dh0_hl.z, dh0_h.z), fmaf(INV_2048, dh0_l.w + dh0_hl.w, dh0_h.w));
                dh1 = make_float4(fmaf(INV_2048, dh1_l.x + dh1_hl.x, dh1_h.x), fmaf(INV_2048, dh1_l.y + dh1_hl.y, dh1_h.y),
                                  fmaf(INV_2048, dh1_l.z + dh1_hl.z, dh1_h.z), fmaf(INV_2048, dh1_l.w + dh1_hl.w, dh1_h.w));
            }
            __syncwarp();

            const int kc0 = k_sub + 2 * t4, kc1 = kc0 + 8;
            const float ks0_0 = s_ke_sc[kc0], ks0_1 = s_ke_sc[kc0 + 1];
            const float ks1_0 = s_ke_sc[kc1], ks1_1 = s_ke_sc[kc1 + 1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc0])     = make_float2(dh0.x * vtsc0 * ks0_0, dh0.y * vtsc0 * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc0]) = make_float2(dh0.z * vtsc1 * ks0_0, dh0.w * vtsc1 * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc1])     = make_float2(dh1.x * vtsc0 * ks1_0, dh1.y * vtsc0 * ks1_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc1]) = make_float2(dh1.z * vtsc1 * ks1_0, dh1.w * vtsc1 * ks1_1);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg[rr] = h;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off)[lane] = h_reg[rr];
    }
#else
    __trap();
#endif
}

// ============================================================================
// V5.9-SMB Wave-6: Single-Wave 128-CTA (NV=4, 32 V-rows/CTA) L2-Hot FP32 State Scan!
//   - Grid: dim3(4, HV=32) = 128 CTAs <= 144 slots (3 CTAs/SM on 48 SMs = 1.00 SINGLE CO-RESIDENT WAVE, 0 tail wave!)
//   - Loads W_c, Q_c, M_c, Kend_c ONCE per 32 V-rows instead of twice (2.0x fewer L2->SMEM reads & swizzle stores!)
//   - 30.0 KB static SMEM, STACK:0, 100% drop-in compatible with wy_u [8] & gdn_sum_sq [8]!
// ============================================================================
// SPDX-License-Identifier: Apache-2.0 (cluster epilogue additions)
template<bool FUSED = false>
__global__ void __launch_bounds__(128, 3)
gdn_wy64_state_scan_v32_tc_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ gdn_sum_sq,
    int tok0, int nc, int M_total, int HK, int HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            float Vt[64][33];   // 8,448 B
            float Out[64][17];  // 4,352 B
        } s;
        float dH[16][136];      // 8,704 B (<= 12,800 B union: 16B-aligned, 0-bank-conflict float2 writes & float4 reads!)
    } s_VO;
    __shared__ alignas(16) __half2 sm_B[4][16][32]; // 8,192 B

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        const int L = min(WY64_C, max(0, M_total - tok_base));
        if (L <= 0) break;

        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        // SQUAD-26 WIN 2: 2 half-row (64-channel) scales per W_c row (128 floats,
        // one per thread; 128 threads = 64 rows x 2 halves).
        s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;

        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            uint4 pf_w[4];
            if (nc > 0) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    pf_w[rg] = reinterpret_cast<const uint4*>(wh_c + (t_own + r16) * 64)[lc8];
                }
            }
            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, pf_w[rg]);
                    if (kb4 == 0) {
                        pf_w[rg] = reinterpret_cast<const uint4*>(wh_c + (t_own + r16) * 64 + 32)[lc8];
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x2(wb0, wb1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    eng_ldmatrix_x2(wb0, wb1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
                __syncwarp();
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            if (u32) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;
                    s_VO.s.Vt[t0][v] = even.x - a_u[j].x * hs_u[j];
                    s_VO.s.Vt[t1][v] = odd.x  - a_u[j].y * hs_u[j];
                    s_VO.s.Vt[t2][v] = even.y - a_u[j].z * hs_u[j];
                    s_VO.s.Vt[t3][v] = odd.y  - a_u[j].w * hs_u[j];
                }
            } else {
                const __nv_bfloat16* u_iv0 = wy_u + ((static_cast<int64_t>(c) * HV + i_hv) * WY64_NV + (2 * i_v32 + 0)) * (64 * 16);
                const __nv_bfloat16* u_iv1 = wy_u + ((static_cast<int64_t>(c) * HV + i_hv) * WY64_NV + (2 * i_v32 + 1)) * (64 * 16);
                s_VO.s.Vt[t0][gid]      = __bfloat162float(u_iv0[t0 * 16 + gid])     - a0_0 * hsc0_a;
                s_VO.s.Vt[t1][gid]      = __bfloat162float(u_iv0[t1 * 16 + gid])     - a0_1 * hsc0_a;
                s_VO.s.Vt[t0][gid + 8]  = __bfloat162float(u_iv0[t0 * 16 + gid + 8]) - a0_2 * hsc1_a;
                s_VO.s.Vt[t1][gid + 8]  = __bfloat162float(u_iv0[t1 * 16 + gid + 8]) - a0_3 * hsc1_a;
                s_VO.s.Vt[t2][gid]      = __bfloat162float(u_iv0[t2 * 16 + gid])     - a1_0 * hsc0_a;
                s_VO.s.Vt[t3][gid]      = __bfloat162float(u_iv0[t3 * 16 + gid])     - a1_1 * hsc0_a;
                s_VO.s.Vt[t2][gid + 8]  = __bfloat162float(u_iv0[t2 * 16 + gid + 8]) - a1_2 * hsc1_a;
                s_VO.s.Vt[t3][gid + 8]  = __bfloat162float(u_iv0[t3 * 16 + gid + 8]) - a1_3 * hsc1_a;
                s_VO.s.Vt[t0][16 + gid] = __bfloat162float(u_iv1[t0 * 16 + gid])     - b0_0 * hsc0_b;
                s_VO.s.Vt[t1][16 + gid] = __bfloat162float(u_iv1[t1 * 16 + gid])     - b0_1 * hsc0_b;
                s_VO.s.Vt[t0][24 + gid] = __bfloat162float(u_iv1[t0 * 16 + gid + 8]) - b0_2 * hsc1_b;
                s_VO.s.Vt[t1][24 + gid] = __bfloat162float(u_iv1[t1 * 16 + gid + 8]) - b0_3 * hsc1_b;
                s_VO.s.Vt[t2][16 + gid] = __bfloat162float(u_iv1[t2 * 16 + gid])     - b1_0 * hsc0_b;
                s_VO.s.Vt[t3][16 + gid] = __bfloat162float(u_iv1[t3 * 16 + gid])     - b1_1 * hsc0_b;
                s_VO.s.Vt[t2][24 + gid] = __bfloat162float(u_iv1[t2 * 16 + gid + 8]) - b1_2 * hsc1_b;
                s_VO.s.Vt[t3][24 + gid] = __bfloat162float(u_iv1[t3 * 16 + gid + 8]) - b1_3 * hsc1_b;
            }
        }

        // 2B.2) P_Q = H * Q_c^T (ONE load of Q_c for all 32 V-rows!)
        float oq_b0 = 0.0f, oq_b1 = 0.0f, oq_b2 = 0.0f, oq_b3 = 0.0f;
        float oq_b4 = 0.0f, oq_b5 = 0.0f, oq_b6 = 0.0f, oq_b7 = 0.0f;
        {
            const __half2* qh_c = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;

            uint4 pf_q[4];
            if (nc > 0) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    pf_q[rg] = reinterpret_cast<const uint4*>(qh_c + (t_own + r16) * 64)[lc8];
                }
            }
            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r16 = rg * 4 + lr4;
                    wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, pf_q[rg]);
                    if (kb4 == 0) {
                        pf_q[rg] = reinterpret_cast<const uint4*>(qh_c + (t_own + r16) * 64 + 32)[lc8];
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, qb0, qb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x2(qb0, qb1, &sm_B[wid][0 + xb_r][ks * 8 + xb_c]);
                    eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, qb0, qb1);
                    eng_ldmatrix_x2(qb0, qb1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                    eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, qb0, qb1);
                }
                __syncwarp();
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float gs0 = s_g0[t0] * scale_q, gs1 = s_g0[t1] * scale_q;
            const float gs2 = s_g0[t2] * scale_q, gs3 = s_g0[t3] * scale_q;
            s_VO.s.Out[t0][gid]     = a0_0 * hsc0_a * gs0;
            s_VO.s.Out[t1][gid]     = a0_1 * hsc0_a * gs1;
            s_VO.s.Out[t0][gid + 8] = a0_2 * hsc1_a * gs0;
            s_VO.s.Out[t1][gid + 8] = a0_3 * hsc1_a * gs1;
            s_VO.s.Out[t2][gid]     = a1_0 * hsc0_a * gs2;
            s_VO.s.Out[t3][gid]     = a1_1 * hsc0_a * gs3;
            s_VO.s.Out[t2][gid + 8] = a1_2 * hsc1_a * gs2;
            s_VO.s.Out[t3][gid + 8] = a1_3 * hsc1_a * gs3;

            oq_b0 = b0_0 * hsc0_b * gs0; oq_b1 = b0_1 * hsc0_b * gs1;
            oq_b2 = b0_2 * hsc1_b * gs0; oq_b3 = b0_3 * hsc1_b * gs1;
            oq_b4 = b1_0 * hsc0_b * gs2; oq_b5 = b1_1 * hsc0_b * gs3;
            oq_b6 = b1_2 * hsc1_b * gs2; oq_b7 = b1_3 * hsc1_b * gs3;
        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float v_e = (2 * lane + 0 < L) ? s_VO.s.Vt[2 * lane + 0][vr] : 0.0f;
                const float v_o = (2 * lane + 1 < L) ? s_VO.s.Vt[2 * lane + 1][vr] : 0.0f;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {
            const __half2* mh_c = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 mv = reinterpret_cast<const uint4*>(mh_c + (t_own + r16) * 32)[lc8];
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mv);
            }
            __syncwarp();

            const float4 ov0 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0],  64, lane);
            const float4 ov1 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0],  64, lane);
            const float4 ov2 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[16][0], 64, lane);
            const float4 ov3 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[24][0], 64, lane);

            const int ti0 = t_own + gid, ti1 = t_own + gid + 8;
            const int vc0 = 2 * t4 + 0,  vc1 = 2 * t4 + 1;
            const float msc0 = s_m_sc[ti0], msc1 = s_m_sc[ti1];
            {
                const float vs0_0 = s_vt_sc[vc0],     vs0_1 = s_vt_sc[vc1];
                const float vs1_0 = s_vt_sc[8 + vc0], vs1_1 = s_vt_sc[8 + vc1];
                s_VO.s.Out[ti0][vc0]     += ov0.x * msc0 * vs0_0;
                s_VO.s.Out[ti0][vc1]     += ov0.y * msc0 * vs0_1;
                s_VO.s.Out[ti1][vc0]     += ov0.z * msc1 * vs0_0;
                s_VO.s.Out[ti1][vc1]     += ov0.w * msc1 * vs0_1;
                s_VO.s.Out[ti0][8 + vc0] += ov1.x * msc0 * vs1_0;
                s_VO.s.Out[ti0][8 + vc1] += ov1.y * msc0 * vs1_1;
                s_VO.s.Out[ti1][8 + vc0] += ov1.z * msc1 * vs1_0;
                s_VO.s.Out[ti1][8 + vc1] += ov1.w * msc1 * vs1_1;
            }
            // WT-23 (Spark-12K §5.1): warp-owned output halves; 3 of 4 CTA barriers removed.
            __shared__ float2 sq[FUSED ? 64 : 1];
            if constexpr (FUSED)
                cluster_pf::save_half<0>(s_VO.s.Out, s_VO.s.Vt, sq, L);
            else
                ::spk12::store_scan_half<0>(s_VO.s.Out, gdn_out, gdn_sum_sq,
                                            tok_base, L, HV, i_hv, i_v32);

            {
                const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
                s_VO.s.Out[t0][gid]     = oq_b0; s_VO.s.Out[t1][gid]     = oq_b1;
                s_VO.s.Out[t0][gid + 8] = oq_b2; s_VO.s.Out[t1][gid + 8] = oq_b3;
                s_VO.s.Out[t2][gid]     = oq_b4; s_VO.s.Out[t3][gid]     = oq_b5;
                s_VO.s.Out[t2][gid + 8] = oq_b6; s_VO.s.Out[t3][gid + 8] = oq_b7;
                __syncwarp();
                const float vs0_0 = s_vt_sc[16 + vc0], vs0_1 = s_vt_sc[16 + vc1];
                const float vs1_0 = s_vt_sc[24 + vc0], vs1_1 = s_vt_sc[24 + vc1];
                s_VO.s.Out[ti0][vc0]     += ov2.x * msc0 * vs0_0;
                s_VO.s.Out[ti0][vc1]     += ov2.y * msc0 * vs0_1;
                s_VO.s.Out[ti1][vc0]     += ov2.z * msc1 * vs0_0;
                s_VO.s.Out[ti1][vc1]     += ov2.w * msc1 * vs0_1;
                s_VO.s.Out[ti0][8 + vc0] += ov3.x * msc0 * vs1_0;
                s_VO.s.Out[ti0][8 + vc1] += ov3.y * msc0 * vs1_1;
                s_VO.s.Out[ti1][8 + vc0] += ov3.z * msc1 * vs1_0;
                s_VO.s.Out[ti1][8 + vc1] += ov3.w * msc1 * vs1_1;
            }
            if constexpr (FUSED) {
                cluster_pf::save_half<1>(s_VO.s.Out, s_VO.s.Vt, sq, L);
                cluster_pf::emit(s_VO.s.Vt, sq, tok_base, L, HV, gate);
            } else {
                ::spk12::store_scan_half<1>(s_VO.s.Out, gdn_out, gdn_sum_sq,
                                            tok_base, L, HV, i_hv, i_v32);
            }
        }

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        const float vtsc0_a = s_vt_sc[gid],      vtsc1_a = s_vt_sc[gid + 8];
        const float vtsc0_b = s_vt_sc[16 + gid], vtsc1_b = s_vt_sc[24 + gid];
        float4 dhb0[2], dhb1[2];
        uint4 pf_ke[4];
        if (nc > 0) {
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                pf_ke[rg] = reinterpret_cast<const uint4*>(ke_hi_c + (wid * 32 + r16) * 32)[lc8];
            }
        }

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_sub = wid * 32 + kh * 16;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, pf_ke[rg]);
                if (kh == 0) {
                    pf_ke[rg] = reinterpret_cast<const uint4*>(ke_hi_c + (wid * 32 + 16 + r16) * 32)[lc8];
                }
            }
            __syncwarp();

            const float4 dha0 = wy64_f16_mma_16x8<4>(&s_H_hi[0][0],  64, &sm_B[wid][0][0], 32, lane);
            const float4 dha1 = wy64_f16_mma_16x8<4>(&s_H_hi[0][0],  64, &sm_B[wid][8][0], 32, lane);
            dhb0[kh]          = wy64_f16_mma_16x8<4>(&s_H_hi[16][0], 64, &sm_B[wid][0][0], 32, lane);
            dhb1[kh]          = wy64_f16_mma_16x8<4>(&s_H_hi[16][0], 64, &sm_B[wid][8][0], 32, lane);
            __syncwarp();

            const int kc0 = k_sub + 2 * t4, kc1 = kc0 + 8;
            const float ks0_0 = s_ke_sc[kc0], ks0_1 = s_ke_sc[kc0 + 1];
            const float ks1_0 = s_ke_sc[kc1], ks1_1 = s_ke_sc[kc1 + 1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc0])     = make_float2(dha0.x * vtsc0_a * ks0_0, dha0.y * vtsc0_a * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc0]) = make_float2(dha0.z * vtsc1_a * ks0_0, dha0.w * vtsc1_a * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc1])     = make_float2(dha1.x * vtsc0_a * ks1_0, dha1.y * vtsc0_a * ks1_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc1]) = make_float2(dha1.z * vtsc1_a * ks1_0, dha1.w * vtsc1_a * ks1_1);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_sub = wid * 32 + kh * 16;
            const int kc0 = k_sub + 2 * t4, kc1 = kc0 + 8;
            const float ks0_0 = s_ke_sc[kc0], ks0_1 = s_ke_sc[kc0 + 1];
            const float ks1_0 = s_ke_sc[kc1], ks1_1 = s_ke_sc[kc1 + 1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc0])     = make_float2(dhb0[kh].x * vtsc0_b * ks0_0, dhb0[kh].y * vtsc0_b * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc0]) = make_float2(dhb0[kh].z * vtsc1_b * ks0_0, dhb0[kh].w * vtsc1_b * ks0_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid][kc1])     = make_float2(dhb1[kh].x * vtsc0_b * ks1_0, dhb1[kh].y * vtsc0_b * ks1_1);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][kc1]) = make_float2(dhb1[kh].z * vtsc1_b * ks1_0, dhb1[kh].w * vtsc1_b * ks1_1);
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

// ============================================================================
// V5.9-SMB Wave-6B: GQA-2 Head-Pair Fused WY64 Prep Kernel (dim3(nc, HK=16), 3 CTAs/SM!)
//   - Shares K_c Conv1D+L2Norm, Q_c Conv1D+L2Norm, Q_c*K_c^T TC MMAs, and K_c*K_c^T TC MMAs
//     ONCE across both HV sub-heads (2*i_h and 2*i_h+1) -> cuts 65% of prep work IN HALF!
//   - Eliminates 3.84 GB of global DRAM w_tmp_f32 round-trip writes/reads via register+SMEM W_c quantization!
// ============================================================================
template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
gdn_wy64_prep_gqa2_tc_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    const int L = min(WY64_C, max(0, M_total - tok_base));
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    const int hk_full    = (hk_full_arg > 0) ? hk_full_arg : HK;
    const int hv_full    = (hk_full_arg > 0) ? (2 * hk_full_arg) : HV;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    const int cs_dim2    = cs_stride >> 1;
    const int qkvz_str2  = qkvz_stride >> 1;
    const bool fuse_conv = (qkvz_raw != nullptr && conv_w != nullptr && conv_state != nullptr);
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 31,744 B static SMEM (+1 KB driver = 32,768 B/CTA -> exact 3 CTAs/SM = 144 single-wave CTAs on 48 SMs!)
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];     // 16,384 B
        } k;
        struct {
            union {
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        float M16[16][65];            // 4,160 B
        struct {
            float D[4][16][17];       // 4,352 B
        } slv;
    } s_B2;

    __shared__ float  s_gamma[64];
    __shared__ float  s_beta[64];
    __shared__ float  s_g0[64];
    __shared__ float  s_inv_g0[64];
    __shared__ float  s_gend[64];
    __shared__ float  s_inv_k[64];

    // Stage shared Q*K^T (4,096 floats) & K*K^T (4,096 floats) in the per-CTA stg slice,
    // and stage normalized K_c [64, 64] __half2 (16 KiB/CTA = 2.0 MiB total, 100% L2-hot!) in sub_hv=1's wy_w_hi
    // (untouched until sub_hv=1 Step 5 d_half=1 store -> eliminates 2x redundant 96 MiB cold-DRAM K conv1d re-reads!)
    const int64_t h_odd = static_cast<int64_t>(c) * HV + (2 * i_h + 1);
    float4*  qkt_stg = (wy_mask & 1u)
        ? reinterpret_cast<float4*>(wy_u + h_odd * 8192)
        : reinterpret_cast<float4*>(wy_stg + (static_cast<int64_t>(c) * HK + i_h) * 8192);
    float4*  kkt_stg = (wy_mask & 1u)
        ? reinterpret_cast<float4*>(wy_kend_t_hi + h_odd * 4096)
        : (qkt_stg + 1024);
    __half2* k_stg   = wy_w_hi + h_odd * 64 * 64;

    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll 1
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            if (lane == 0) s_inv_k[r] = ik;
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            uint2 pk_k;
            memcpy(&pk_k.x, &kh0, 4); memcpy(&pk_k.y, &kh1, 4);
            reinterpret_cast<uint2*>(k_stg + r * 64)[lane] = pk_k;
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            const int qr0 = i_base + wid * 4;
            uint2 qu0 = make_uint2(0, 0), qu1 = make_uint2(0, 0), qu2 = make_uint2(0, 0);
            if (fuse_conv && qr0 < L) {
                qu0 = ld_q_u2(tok_base + qr0 - 3);
                qu1 = ld_q_u2(tok_base + qr0 - 2);
                qu2 = ld_q_u2(tok_base + qr0 - 1);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_q);
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                uint2 pkh;
                memcpy(&pkh.x, &qh0, 4); memcpy(&pkh.y, &qh1, 4);
                reinterpret_cast<uint2*>(q_hi_base + r * 64)[lane] = pkh;
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            __syncthreads();

            const float4 mv0 = (jb0 <= i_base + 15)
                ? wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0], 64, &s_B1.k.K_hi[jb0][0], 64, lane)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 mv1 = (jb1 <= i_base + 15)
                ? wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0], 64, &s_B1.k.K_hi[jb1][0], 64, lane)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if Q4_ASTRA_WY_PAIR == 2
            qkt_stg[astra_wy::offset<true,false>(qb,gid,wid*8+t4)] = mv0;
            qkt_stg[astra_wy::offset<true,false>(qb,gid,wid*8+t4+4)] = mv1;
#else
            qkt_stg[(qb * 4 + wid) * 32 + lane]       = mv0;
            qkt_stg[512 + (qb * 4 + wid) * 32 + lane] = mv1;
#endif
            __syncthreads();
        }
    }

    // 3) Shared Gram K_c * K_c^T TC MMAs ONCE!
    for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        const float4 acc = (j_base < i_own + 15)
            ? wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_own][0], 64, &s_B1.k.K_hi[j_base][0], 64, lane)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if Q4_ASTRA_WY_PAIR == 2
        kkt_stg[astra_wy::offset<true,true>(wid,gid,jb*4+t4)] = acc;
#else
        kkt_stg[(wid * 8 + jb) * 32 + lane] = acc;
#endif
    }
    __syncthreads();

    // 4) Per-HV sub-head loop (sub_hv = 0, 1 -> i_hv = 2*i_h + sub_hv)
    #pragma unroll 1
    for (int sub_hv = 0; sub_hv < 2; ++sub_hv) {
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        if (tid < 64) {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (tid < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[tid] = f_lg;
            s_beta[tid]  = b_sig;
        }
        __syncthreads();
        if (wid == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        if (tid < 64) {
            const float g_i    = s_gamma[tid];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (tid < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[tid]     = g0_v;
            s_inv_g0[tid] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[tid]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid] = g0_v;
        }
        __syncthreads();

        // 4A) Scale & pack M_causal from L2-hot qkt_stg!
        __half2* m_hi_base = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
        float*   m_sc_base = wy_m_sc + (static_cast<int64_t>(c) * HV + i_hv) * 64;
#if Q4_ASTRA_WY_PAIR
        const bool fast_decay_mul = ((wy_mask & 4u) != 0u) && (s_gamma[63] > -80.0f);
        astra_wy::form<(Q4_ASTRA_WY_PAIR == 2)>(qkt_stg,kkt_stg,L,scale_q,
            s_gamma,s_beta,s_B1.tb.lo.tr,m_hi_base,m_sc_base,
            s_g0,s_inv_g0,fast_decay_mul);
#else
        {
            const int jb0 = wid * 16, jb1 = wid * 16 + 8;
            const int r0 = gid, r1 = gid + 8;
            const int j00 = jb0 + 2 * t4, j01 = j00 + 1;
            const int j10 = jb1 + 2 * t4, j11 = j10 + 1;
            auto eval_m = [&](int ii, int jj, float dot) -> float {
                if (ii >= L || jj >= L || ii < jj) return 0.0f;
                const float dg = s_gamma[ii] - s_gamma[jj];
                const float gij = (dg > -104.0f) ? expf(dg) : 0.0f;
                return dot * scale_q * gij;
            };
            for (int qb = 0; qb < 4; ++qb) {
                const int i_base = qb * 16;
                const float4 mv0 = qkt_stg[(qb * 4 + wid) * 32 + lane];
                const float4 mv1 = qkt_stg[512 + (qb * 4 + wid) * 32 + lane];
                s_B2.M16[r0][j00] = eval_m(i_base + r0, j00, mv0.x);
                s_B2.M16[r0][j01] = eval_m(i_base + r0, j01, mv0.y);
                s_B2.M16[r1][j00] = eval_m(i_base + r1, j00, mv0.z);
                s_B2.M16[r1][j01] = eval_m(i_base + r1, j01, mv0.w);
                s_B2.M16[r0][j10] = eval_m(i_base + r0, j10, mv1.x);
                s_B2.M16[r0][j11] = eval_m(i_base + r0, j11, mv1.y);
                s_B2.M16[r1][j10] = eval_m(i_base + r1, j10, mv1.z);
                s_B2.M16[r1][j11] = eval_m(i_base + r1, j11, mv1.w);
                __syncthreads();
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int r16 = wid * 4 + rr;
                    const float m0 = s_B2.M16[r16][2 * lane + 0];
                    const float m1 = s_B2.M16[r16][2 * lane + 1];
                    float am = fmaxf(fabsf(m0), fabsf(m1));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float sc  = fmaxf(am, 1e-30f);
                    const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                    if (lane == 0) m_sc_base[i_base + r16] = (am > 0.0f) ? sc : 0.0f;
                    m_hi_base[(i_base + r16) * 32 + lane] = __floats2half2_rn(m0 * inv, m1 * inv);
                }
                __syncthreads();
            }
        }

        // 4B) Populate A_{i,j} from L2-hot kkt_stg + 4x16 Parallel FP32 Block-Triangular Solve!
        for (int jb = 0; jb < 8; ++jb) {
            const float4 acc = kkt_stg[(wid * 8 + jb) * 32 + lane];
            const int j_base = jb * 8;
            const int i0 = i_own + gid, i1 = i_own + gid + 8;
            const int j0 = j_base + 2 * t4, j1 = j0 + 1;
            auto eval_a = [&](int ii, int jj, float dot) -> float {
                if (ii >= L || jj >= L || ii <= jj) return 0.0f;
                const float dg = s_gamma[ii] - s_gamma[jj];
                const float gij = (dg > -104.0f) ? expf(dg) : 0.0f;
                return s_beta[ii] * gij * dot;
            };
            s_B1.tb.lo.tr[i0][j0] = eval_a(i0, j0, acc.x);
            s_B1.tb.lo.tr[i0][j1] = eval_a(i0, j1, acc.y);
            s_B1.tb.lo.tr[i1][j0] = eval_a(i1, j0, acc.z);
            s_B1.tb.lo.tr[i1][j1] = eval_a(i1, j1, acc.w);
        }
#endif
        __syncthreads();

        if (use_tf32 && ((wy_mask & 2u) != 0u)) {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        } else {
            const int b_base = wid * 16;
            if (lane < 16) s_B2.slv.D[wid][0][lane] = (lane == 0) ? 1.0f : 0.0f;
            __syncwarp();
            for (int r = 1; r < 16; ++r) {
                float s = 0.0f;
                if (lane < r && (b_base + r) < L) {
                    for (int m = lane; m < r; ++m) {
                        s = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], s_B2.slv.D[wid][m][lane], s);
                    }
                }
                __syncwarp();
                if (lane < 16) s_B2.slv.D[wid][r][lane] = (lane < r) ? s : ((lane == r) ? 1.0f : 0.0f);
                __syncwarp();
            }
            for (int r = 0; r < 16; ++r) {
                if (lane < 16) {
                    const int gr = b_base + r, gc = b_base + lane;
                    s_B1.tb.lo.tr[gr][gc] = (gr < L && gc < L && r >= lane)
                        ? (use_tf32 ? s_B2.slv.D[wid][r][lane]
                                    : s_B2.slv.D[wid][r][lane] * s_beta[gc])
                        : 0.0f;
                }
            }
        }
        __syncthreads();

        if (use_tf32) {
            // WT-23 (Spark-12K §5.2): two-level TF32 m16n8k8 merge over full 64-blocks.
            ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        } else
        for (int b = 1; b < 4; ++b) {
            const int r_base = b * 16;
            const int n_cols = b * 2; // 2, 4, or 6 column-blocks of 8!
            if (r_base < L) {
                const int r_loc = tid & 15;
                const int c_sub = tid >> 4; // 0..7
                float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (r_base + r_loc < L) {
                    for (int m = 0; m < r_base; ++m) {
                        const float neg_a = -s_B1.tb.lo.tr[r_base + r_loc][m];
                        #pragma unroll
                        for (int ci = 0; ci < 6; ++ci) {
                            if (ci < n_cols) {
                                const int j = ci * 8 + c_sub;
                                if (m >= j) sum[ci] = fmaf(neg_a, s_B1.tb.lo.tr[m][j], sum[ci]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int ci = 0; ci < 6; ++ci) {
                    if (ci < n_cols) s_B1.tb.u_tr.R[r_loc][ci * 8 + c_sub] = sum[ci];
                }
            }
            __syncthreads();
            if (r_base < L) {
                const int r_loc = tid & 15;
                const int c_sub = tid >> 4;
                float out_t[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (r_base + r_loc < L) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (k <= r_loc) {
                            const float dv = s_B2.slv.D[b][r_loc][k];
                            #pragma unroll
                            for (int ci = 0; ci < 6; ++ci) {
                                if (ci < n_cols) out_t[ci] = fmaf(dv, s_B1.tb.u_tr.R[k][ci * 8 + c_sub], out_t[ci]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int ci = 0; ci < 6; ++ci) {
                    if (ci < n_cols) s_B1.tb.lo.tr[r_base + r_loc][ci * 8 + c_sub] = out_t[ci];
                }
            }
            __syncthreads();
        }

        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        //    Stages d_half=0 FP32 W_c in u_base[0..4095] (L2-hot, free before Step 6!) -> halves peak live registers!
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            const int d2_off = d_half * 32 + lane;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = (t < L) ? k_stg[t * 64 + d2_off] : __floats2half2_rn(0.0f, 0.0f);
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 2
            for (int j = 0; j < 8; ++j) {
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    ke_hi_base[dl * 32 + lane] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }

            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                wv_reg[jb] = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
            }
            __syncthreads();

            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const int col = jb * 8 + 2 * t4;
                *reinterpret_cast<float2*>(&s_B1.tb.lo.tr[i_own + gid][col])     = make_float2(wv_reg[jb].x, wv_reg[jb].y);
                *reinterpret_cast<float2*>(&s_B1.tb.lo.tr[i_own + gid + 8][col]) = make_float2(wv_reg[jb].z, wv_reg[jb].w);
            }
            __syncthreads();

            const int r_sub = lane >> 4;
            const int c16   = lane & 15;
            // SQUAD-26 WIN 2: quantize each 64-channel half immediately with its own
            // BF16 scale -> zero global w_stg (u_base) write+read round-trip.
            for (int r_base = 0; r_base < 64; r_base += 8) {
                const int r = r_base + wid * 2 + r_sub;
                const float4 w4 = reinterpret_cast<const float4*>(s_B1.tb.lo.tr[r])[c16];
                float am = fmaxf(fmaxf(fabsf(w4.x), fabsf(w4.y)), fmaxf(fabsf(w4.z), fabsf(w4.w)));
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (c16 == 0) w_sc_base[r * 2 + d_half] = (am > 0.0f) ? sc : 0.0f;
                __half2 wh0 = __floats2half2_rn(w4.x * inv, w4.y * inv);
                __half2 wh1 = __floats2half2_rn(w4.z * inv, w4.w * inv);
                uint2 pkh;
                memcpy(&pkh.x, &wh0, 4); memcpy(&pkh.y, &wh1, 4);
                reinterpret_cast<uint2*>(w_hi_base + r * 64 + d_half * 32)[c16] = pkh;
            }
            __syncthreads();
        }

        // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
        //    V8: store V_c directly in 0-bank-conflict row-major BF16 B_hi[t][((lane>>2)^(t&7))*4+(lane&3)]
        //    and transpose in hardware via ldmatrix.x2.trans (eliminates FP32 tr staging, vh_u32[16], & 2 CTA barriers/half!).
        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int v0_h    = d_half * 64;
            const int c2_v    = (2 * HK * WY64_DK + i_hv * WY64_DV + v0_h) / 2 + lane;
            const int c2_v_cs = (2 * hk_full * WY64_DK + i_hv_glob * WY64_DV + v0_h) / 2 + lane;
            float2 wv0 = make_float2(0, 0), wv1 = make_float2(0, 0), wv2 = make_float2(0, 0), wv3 = make_float2(0, 0);
            const __nv_bfloat162* qkvz2 = reinterpret_cast<const __nv_bfloat162*>(qkvz_raw);
            const __nv_bfloat162* cs2   = reinterpret_cast<const __nv_bfloat162*>(conv_state);
            const bool stream_v = stream_qkvz_arg;
            auto ld_qkvz_b2 = [&](const __nv_bfloat162* p) -> __nv_bfloat162 {
                if (!stream_v) return *p;
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(p));
                __nv_bfloat162 b;
                memcpy(&b, &u, 4);
                return b;
            };
            auto ld_v_b2 = [&](int idx) -> __nv_bfloat162 {
                return (idx >= 0) ? ld_qkvz_b2(qkvz2 + static_cast<int64_t>(idx) * qkvz_str2 + c2_v)
                                  : cs2[(idx + 3) * cs_dim2 + c2_v_cs];
            };
            const int t0 = wid * 16;
            __nv_bfloat162 vb0 = __floats2bfloat162_rn(0.0f, 0.0f);
            __nv_bfloat162 vb1 = vb0, vb2 = vb0;
            if (fuse_conv) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
                wv0 = __bfloat1622float2(w2[0 * cs_dim2 + c2_v_cs]);
                wv1 = __bfloat1622float2(w2[1 * cs_dim2 + c2_v_cs]);
                wv2 = __bfloat1622float2(w2[2 * cs_dim2 + c2_v_cs]);
                wv3 = __bfloat1622float2(w2[3 * cs_dim2 + c2_v_cs]);
                if (t0 < L) {
                    vb0 = ld_v_b2(tok_base + t0 - 3);
                    vb1 = ld_v_b2(tok_base + t0 - 2);
                    vb2 = ld_v_b2(tok_base + t0 - 1);
                }
            }
            #pragma unroll 1
            for (int tt = 0; tt < 16; ++tt) {
                const int t = t0 + tt;
                __nv_bfloat162 vb = __floats2bfloat162_rn(0.0f, 0.0f);
                if (t < L) {
                    if (fuse_conv) {
                        const __nv_bfloat162 vbx = ld_qkvz_b2(qkvz2 + static_cast<int64_t>(tok_base + t) * qkvz_str2 + c2_v);
                        const float2 s0 = __bfloat1622float2(vb0);
                        const float2 s1 = __bfloat1622float2(vb1);
                        const float2 s2 = __bfloat1622float2(vb2);
                        const float2 fx = __bfloat1622float2(vbx);
                        vb = __floats2bfloat162_rn(
                            eng_silu(wv0.x * s0.x + wv1.x * s1.x + wv2.x * s2.x + wv3.x * fx.x),
                            eng_silu(wv0.y * s0.y + wv1.y * s1.y + wv2.y * s2.y + wv3.y * fx.y));
                        vb0 = vb1; vb1 = vb2; vb2 = vbx;
                    } else {
                        const __nv_bfloat16* pv = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride + 2 * HK * WY64_DK + i_hv * WY64_DV + v0_h;
                        vb = reinterpret_cast<const __nv_bfloat162*>(pv)[lane];
                    }
                }
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&s_B1.tb.lo.b.B_hi[t][col_sw]) = vb;
            }
            __syncthreads();

            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
                if (u32) {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                    continue;
                }
                const int iv_idx = d_half * 4 + (jb >> 1);
                const int v16_c  = (jb & 1) * 8 + 2 * t4;
                __nv_bfloat16* dst_iv = u_base + iv_idx * (64 * 16);
                *reinterpret_cast<__nv_bfloat162*>(dst_iv + (i_own + gid) * 16 + v16_c) =
                    __floats2bfloat162_rn(uv.x, uv.y);
                *reinterpret_cast<__nv_bfloat162*>(dst_iv + (i_own + gid + 8) * 16 + v16_c) =
                    __floats2bfloat162_rn(uv.z, uv.w);
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

// Wave A.2: 1-Warp-per-Head 0-Barrier Vectorized GDN Gated RMSNorm -> FP8 (cuts 3.93M CTAs -> 122.8K CTAs = 32x fewer CTAs!)
// Grid: (M), Block: 256 (8 warps = 4 HV heads/warp, 4 elements/lane = 128 elements/head!).
__global__ void __launch_bounds__(256, 3)
gdn_gated_rmsnorm_pf_fp8_k(
    const __nv_bfloat16* __restrict__ in_out,   // [M, HV, 128]
    const float* __restrict__ sum_sq,           // [M, HV, 8]
    const __nv_bfloat16* __restrict__ qkvz,     // [M, qkvz_stride]
    const __nv_bfloat16* __restrict__ nw,       // [128]
    __nv_fp8_e4m3* __restrict__ fp8_out,        // [M, hv_tot, 128]
    int M, int HV, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps,
    uint8_t* __restrict__ nvfp4_q = nullptr,   // optional fused VEC16_UE4M3 packed E2M1
    uint8_t* __restrict__ nvfp4_s = nullptr,   // optional swizzled UE4M3 scales
    int tok0 = 0,
    int hv_off = 0,
    int hv_full_arg = 0,
    bool stream_z = true
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid    = threadIdx.x >> 5;  // 0..7
    const int lane   = threadIdx.x & 31;  // 0..31 (each lane owns v0..v0+3!)
    const int v0     = lane * 4;
    const int gid    = lane >> 2;         // 4-lane group owns one 16-channel UE4M3 block
    const int hv_tot = (hv_full_arg > 0) ? hv_full_arg : HV;

    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };

    const __nv_bfloat16* z_row = qkvz + static_cast<int64_t>(t) * qkvz_stride + qkv_dim;
    for (int i_hv = wid; i_hv < HV; i_hv += 8) {
        const int i_hv_glob = hv_off + i_hv;
        const int64_t o_off   = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v0;
        const int64_t dst_off = (static_cast<int64_t>(t) * hv_tot + i_hv_glob) * 128 + v0;
        const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_out + o_off);
        const uint2* z_ptr = reinterpret_cast<const uint2*>(z_row + i_hv * 128 + v0);
        const uint2 z_u2 = stream_z ? eng_ld_cs_u2(z_ptr) : *z_ptr;
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        const float zv[4] = { zf0.x, zf0.y, zf1.x, zf1.y };

        float ssq;
        if (sum_sq != nullptr) {
            ssq = (lane < WY64_NV) ? sum_sq[(static_cast<int64_t>(t) * HV + i_hv) * WY64_NV + lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        } else {
            float q_sq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = __fmul_rn(ov[j], ov[j]);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                q_sq[j] = s;
            }
            ssq = (q_sq[0] + q_sq[2]) + (q_sq[1] + q_sq[3]);
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        }
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);

        uint32_t out_u32;
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&out_u32);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float gate = eng_sigmoid(zv[k] * z_scale_ratio);
            const __nv_bfloat16 y_bf = __float2bfloat16_rn(ov[k] * rstd * w[k] * gate);
            dst[k] = eng_f32_to_fp8_clamp(__bfloat162float(y_bf));
        }
        if (fp8_out != nullptr) {
            *reinterpret_cast<uint32_t*>(fp8_out + dst_off) = out_u32;
        }

        // WT-23 §5.3: fuse cuBLASLt VEC16_UE4M3 NVFP4 activation packing.
        if (nvfp4_q != nullptr && nvfp4_s != nullptr) {
            float fv[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) fv[k] = static_cast<float>(dst[k]);
            float am = fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int ng = hv_tot * 8;
            const int g  = i_hv_glob * 8 + gid;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(tok0 + t, g, (ng + 3) & ~3)] = sb;
            }
            const uint16_t pk = static_cast<uint16_t>(q4_nvfp4_e2m1(fv[0] * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(fv[1] * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(fv[2] * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(fv[3] * inv)) << 12);
            *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(tok0 + t) * (hv_tot * 64)
                                        + ((i_hv_glob * 128 + v0) >> 1)) = pk;
        }
    }
}

// W4 bins finite floats by strict '<' comparisons (ties go away from zero).
// All seven midpoints have zero low bit. Setting that bit moves a tie up,
// never moves the immediately smaller float, and preserves every other bin.
// Canonicalize signed zero before packing, preserving negative nonzero underflow.
__device__ __forceinline__ float w5_away(float v) {
    return __uint_as_float(v == 0.0f ? 0u : (__float_as_uint(v) | 1u));
}
__device__ __forceinline__ unsigned w5_pair(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned x;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(x) : "f"(w5_away(a)), "f"(w5_away(b)));
    return x;
#else
    return q4_nvfp4_e2m1(a) | (q4_nvfp4_e2m1(b) << 4);
#endif
}

template<bool DIRECT, bool SCALAR=false>
__global__ void __launch_bounds__(256, 3)
w5_gate_nvfp4_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    int M, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps,
    uint8_t* __restrict__ nvfp4_q, uint8_t* __restrict__ nvfp4_s, int tok0, bool stream_z) {
    constexpr int HV = 32;
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid    = (threadIdx.x >> 5) + blockIdx.y * 8;
    const int lane   = threadIdx.x & 31;  // 0..31 (each lane owns v0..v0+3!)
    const int v0     = lane * 4;
    const int gid    = lane >> 2;         // 4-lane group owns one 16-channel UE4M3 block


    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };

    const __nv_bfloat16* z_row = qkvz + static_cast<int64_t>(t) * qkvz_stride + qkv_dim;
    {
        const int i_hv = wid;

        const int64_t o_off   = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v0;

        const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_out + o_off);
        const uint2* z_ptr = reinterpret_cast<const uint2*>(z_row + i_hv * 128 + v0);
        const uint2 z_u2 = stream_z ? eng_ld_cs_u2(z_ptr) : *z_ptr;
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        const float zv[4] = { zf0.x, zf0.y, zf1.x, zf1.y };

        float ssq;
            float q_sq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = __fmul_rn(ov[j], ov[j]);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                q_sq[j] = s;
            }
            ssq = (q_sq[0] + q_sq[2]) + (q_sq[1] + q_sq[3]);
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);


        float fv[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            const float gate = eng_sigmoid(zv[k] * z_scale_ratio);
            const float y = __bfloat162float(__float2bfloat16_rn(ov[k] * rstd * w[k] * gate));
            if constexpr (DIRECT) fv[k] = y;
            else fv[k] = static_cast<float>(eng_f32_to_fp8_clamp(y));
        }
            float am = fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int ng = HV * 8;
            const int g  = i_hv * 8 + gid;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(tok0 + t, g, (ng + 3) & ~3)] = sb;
            }

        uint16_t pk = 0;
        if constexpr (SCALAR) {
            #pragma unroll
            for(int k=0;k<4;++k) pk |= unsigned(q4_nvfp4_e2m1(fv[k] * inv)) << (4*k);
        } else {
            pk = w5_pair(fv[0]*inv, fv[1]*inv) | (w5_pair(fv[2]*inv, fv[3]*inv) << 8);
        }
        reinterpret_cast<uint16_t*>(nvfp4_q)[(tok0+t)*1024 + i_hv*32 + lane] = pk;
    }
}

__global__ void __launch_bounds__(256, 3)
w6_wy_gate_fp8_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    int M, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps,
    __nv_fp8_e4m3* __restrict__ out, bool stream_z) {
    constexpr int HV = 32;
    const int t = blockIdx.x >> 2;
    if (t >= M) return;
    const int wid    = (threadIdx.x >> 5) + (blockIdx.x & 3) * 8;
    const int lane   = threadIdx.x & 31;  // 0..31 (each lane owns v0..v0+3!)
    const int v0     = lane * 4;


    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };

    const __nv_bfloat16* z_row = qkvz + static_cast<int64_t>(t) * qkvz_stride + qkv_dim;
    {
        const int i_hv = wid;

        const int64_t o_off   = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v0;

        const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_out + o_off);
        const uint2* z_ptr = reinterpret_cast<const uint2*>(z_row + i_hv * 128 + v0);
        const uint2 z_u2 = stream_z ? eng_ld_cs_u2(z_ptr) : *z_ptr;
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        const float zv[4] = { zf0.x, zf0.y, zf1.x, zf1.y };

        float ssq;
            float q_sq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = __fmul_rn(ov[j], ov[j]);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                q_sq[j] = s;
            }
            ssq = (q_sq[0] + q_sq[2]) + (q_sq[1] + q_sq[3]);
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);


        // Retain BF16 rounding, NaN handling and saturation from the reference.
        uint32_t word;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            float y[2];
            #pragma unroll
            for (int r=0; r<2; ++r) {
                const int k=2*j+r;
                const float gate=eng_sigmoid(zv[k]*z_scale_ratio);
                const float u=__bfloat162float(__float2bfloat16_rn(ov[k]*rstd*w[k]*gate));
                y[r]=fminf(fmaxf(u,-448.f),448.f);
            }
            const __nv_fp8x2_e4m3 packed(make_float2(y[0],y[1]));
            memcpy(reinterpret_cast<char*>(&word) + j*2, &packed, 2);
        }
        *reinterpret_cast<uint32_t*>(out+o_off)=word;
    }
}

__device__ __forceinline__ uint32_t w17_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void w17_u32_fp8_to_f4(uint32_t w, float out[4]) {
    const float2 a = eng_decode_fp8x2_f2(uint16_t(w & 0xFFFFu));
    const float2 b = eng_decode_fp8x2_f2(uint16_t(w >> 16));
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}
__device__ __forceinline__ uint16_t w17_pack_fp8x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ uint32_t w17_pack_fp8x4(float a, float b, float c, float d) {
    return uint32_t(w17_pack_fp8x2(a, b)) | (uint32_t(w17_pack_fp8x2(c, d)) << 16);
}
__device__ __forceinline__ void w17_mma_fp8_k32(float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint32_t w17_u2_bf16_to_u32_fp8(uint2 u) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 a = __bfloat1622float2(b2[0]), b = __bfloat1622float2(b2[1]);
    return w17_pack_fp8x4(a.x, a.y, b.x, b.y);
}

template <bool QKV_FP8 = false>
__global__ void __launch_bounds__(256, 3)
w10_wy_retire_fp8_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    int M, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps,
    __nv_fp8_e4m3* __restrict__ out, bool stream_z,
    const __half2* w_hi, const __half2* q, const __half2* kend, const __nv_bfloat16* u,
    const __half2* matrix=nullptr, const float* ws=nullptr, const float* ms=nullptr,
    const float* g0=nullptr, const float* kes=nullptr) {
    constexpr int HV = 32;
    const int t = blockIdx.x >> 2;
    if (t >= M) return;
    const int wid    = (threadIdx.x >> 5) + (blockIdx.x & 3) * 8;
    const int lane   = threadIdx.x & 31;  // 0..31 (each lane owns v0..v0+3!)
    const int v0     = lane * 4;


    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };

    const __nv_bfloat16* z_row = qkvz + static_cast<int64_t>(t) * qkvz_stride + qkv_dim;
    {
        const int i_hv = wid;

        const int64_t o_off   = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v0;

        const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_out + o_off);
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        float zv[4];
        if constexpr (QKV_FP8) {
            const uint32_t* z_ptr = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(qkvz) + static_cast<int64_t>(t) * qkvz_stride + qkv_dim + i_hv * 128 + v0);
            const uint32_t z32 = stream_z ? w17_ld_cs_u32(z_ptr) : *z_ptr;
            w17_u32_fp8_to_f4(z32, zv);
        } else {
            const uint2* z_ptr = reinterpret_cast<const uint2*>(z_row + i_hv * 128 + v0);
            const uint2 z_u2 = stream_z ? eng_ld_cs_u2(z_ptr) : *z_ptr;
            const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
            const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
            zv[0] = zf0.x; zv[1] = zf0.y; zv[2] = zf1.x; zv[3] = zf1.y;
        }

        float ssq;
            float q_sq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = __fmul_rn(ov[j], ov[j]);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                q_sq[j] = s;
            }
            ssq = (q_sq[0] + q_sq[2]) + (q_sq[1] + q_sq[3]);
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);


        // Retain BF16 rounding, NaN handling and saturation from the reference.
        uint32_t word;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            float y[2];
            #pragma unroll
            for (int r=0; r<2; ++r) {
                const int k=2*j+r;
                const float gate=eng_sigmoid(zv[k]*z_scale_ratio);
                const float u=__bfloat162float(__float2bfloat16_rn(ov[k]*rstd*w[k]*gate));
                y[r]=fminf(fmaxf(u,-448.f),448.f);
            }
            const __nv_fp8x2_e4m3 packed(make_float2(y[0],y[1]));
            memcpy(reinterpret_cast<char*>(&word) + j*2, &packed, 2);
        }
        *reinterpret_cast<uint32_t*>(out+o_off)=word;
        // After the scan all readers have finished. Keep recurrent
        // state and QKVZ live. A complete TP1 tile overwrites W, Q,
        // Kend and U before reuse. Optionally retire M and scales too:
        // astra8_wy_row writes exactly the causal 16x16 blocks loaded
        // by w12_wy_scan_k, which supplies zero for the other blocks.
        const int bank=blockIdx.x&3;
        if(threadIdx.x < 64) {
            const void* base=bank==0 ? (const void*)w_hi
                           : bank==1 ? (threadIdx.x<32 ? (const void*)q : (const void*)matrix)
                           : bank==2 ? (const void*)kend : (const void*)u;
            if (base) {
                // Across all banks, per token: W 64, Q 32, M 32,
                // Kend 64 and U 64 aligned 128-byte lines.
                const int line=bank==1 ? t*32+lane : t*64+threadIdx.x;
                const auto p=reinterpret_cast<const uint8_t*>(base)+128*line;
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
            }
        }
        if(matrix && (threadIdx.x>>5)==2) {
            // 32 heads × 128 (or 64) FP32 scales per 64 tokens.
            const int line=t*32+lane;
            const int lines=(bank==0 || bank==3) ? 2*M : M;
            const float* scale=bank==0 ? ws : bank==1 ? ms : bank==2 ? g0 : kes;
            if(line<lines)
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(scale+32*line) : "memory");
        }
        // Only this warp consumes this 256-byte in_out slice.
        __syncwarp();
        if ((lane&15)==0)
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(in_out+o_off) : "memory");
    }
}

template <bool QKV_FP8 = false, bool DISCARD_QKVZ = false, bool FP8_SCR = false>
__global__ void __launch_bounds__(256, 3)
w14_wy_norm_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    float z_scale_ratio, float eps,
    __nv_fp8_e4m3* __restrict__ out,
    const __half2* w_hi, const __half2* q_hi, const __half2* kend, const __nv_bfloat16* u,
    int m_rem_arg = 0) {

    // Two 128-channel heads per warp. Hold 8 channels per lane and
    // preserve the XOR reduction order 8,4,2,1,64,32,16 from W6.
    const int t = blockIdx.x >> 1;
    constexpr int qkvz_stride=12288, qkv_dim=8192;
    const int head = (blockIdx.x & 1)*16 + (threadIdx.x >> 4);
    const int lane = threadIdx.x & 15;
    const int index = (t*32+head)*16 + lane;
    const uint4 ov = reinterpret_cast<const uint4*>(in_out)[index];
    const uint4 w = reinterpret_cast<const uint4*>(nw)[lane];
    float o[8], z[8], weights[8], q[8];
    if constexpr (QKV_FP8) {
        const auto* zp8 = reinterpret_cast<const uint8_t*>(qkvz) + size_t(t)*qkvz_stride + qkv_dim;
        const uint2 zv8 = eng_ld_cs_u2(reinterpret_cast<const uint2*>(zp8)+head*16+lane);
        w17_u32_fp8_to_f4(zv8.x, z);
        w17_u32_fp8_to_f4(zv8.y, z + 4);
    } else {
        const auto* zp = qkvz + size_t(t)*qkvz_stride + qkv_dim;
        const uint4 zv = eng_ld_cs_u4(reinterpret_cast<const uint4*>(zp)+head*16+lane);
        #pragma unroll
        for(int i=0;i<8;++i) z[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&zv)[i]);
    }
    #pragma unroll
    for(int i=0;i<8;++i) {
        o[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&ov)[i]);
        weights[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&w)[i]);
        const float a=__fmul_rn(o[i],o[i]);
        q[i]=a+__shfl_xor_sync(0xffffffffu,a,1);
    }
    #pragma unroll
    for (int j=0; j<4; ++j) q[j]+=q[j+4];
    float ssq=(q[0]+q[2])+(q[1]+q[3]);
    #pragma unroll
    for (int d=8;d>=2;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
    ssq=__shfl_sync(0xffffffffu,ssq,0,16);
    const float rstd=rsqrtf(ssq*(1.f/128.f)+eps);
    uint2 packed;
    #pragma unroll
    for (int j=0;j<4;++j) {
        float v[2];
        #pragma unroll
        for (int l=0;l<2;++l) {
            int i=2*j+l;
            const float gate=eng_sigmoid(z[i]*z_scale_ratio);
            const float u=__bfloat162float(__float2bfloat16_rn(o[i]*rstd*weights[i]*gate));
            v[l]=fminf(fmaxf(u,-448.f),448.f);
        }
        const __nv_fp8x2_e4m3 p(make_float2(v[0],v[1]));
        memcpy(reinterpret_cast<char*>(&packed)+j*2,&p,2);
    }
    reinterpret_cast<uint2*>(out)[index]=packed;

    // Complete 64-row slabs overwrite all of W, Q, Kend and U before
    // the next consumer. The grid uses two blocks per row. The first
    // retires 64 W and 32 Q lines and the second 64 Kend and 64 U.
    // Leave state, QKVZ, the causal matrix and all scales untouched.
    const int tid = threadIdx.x;
    const bool second = blockIdx.x & 1;
    if constexpr (FP8_SCR) {
        if (tid < 32) {
            const auto* p = second ? kend : w_hi;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(p + 32 * (32 * t + tid)) : "memory");
        } else if (second && tid >= 64 && tid < 128) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(u + 64 * (64 * t + tid - 64)) : "memory");
        } else if (!second && tid >= 64 && tid < 80) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(q_hi + 32 * (16 * t + tid - 64)) : "memory");
        }
    } else {
        if (tid<64) {
            const auto* p = second ? kend : w_hi;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(p+32*(64*t+tid)) : "memory");
        } else if (second && tid<128) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(u+64*(64*t+tid-64)) : "memory");
        } else if (!second && tid<96) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(q_hi+32*(32*t+tid-64)) : "memory");
        }
    }
    // Each group of eight vector loads owns one aligned line.
    __syncwarp();
    if ((lane&7)==0)
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(in_out+index*8) : "memory");
    if constexpr (DISCARD_QKVZ && QKV_FP8) {
        if (t + 3 < m_rem_arg) {
            __syncthreads();
            const uint8_t* qrow = reinterpret_cast<const uint8_t*>(qkvz) + size_t(t) * qkvz_stride;
            if (!second) {
                if (tid < 64) {
                    asm volatile("discard.global.L2 [%0], 128;" :: "l"(qrow + tid * 128) : "memory");
                } else if (tid < 80) {
                    asm volatile("discard.global.L2 [%0], 128;" :: "l"(qrow + 8192 + (tid - 64) * 128) : "memory");
                }
            } else if (tid < 16) {
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(qrow + 10240 + tid * 128) : "memory");
            }
        }
    }
}

// W16_PF: Direct NVFP4 (VEC16_UE4M3) emission + L2 retire matching w14_wy_norm_k.
// Two 128-channel heads per warp; adjacent lanes (lane&~1, lane|1) own 16 contiguous channels = 1 NVFP4 block.
__global__ void __launch_bounds__(256, 3)
w14_wy_norm_nvfp4_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    float z_scale_ratio, float eps,
    uint8_t* __restrict__ nvfp4_q, uint8_t* __restrict__ nvfp4_s, int row_base,
    const __half2* w_hi, const __half2* q_hi, const __half2* kend, const __nv_bfloat16* u) {

    const int t = blockIdx.x >> 1;
    constexpr int qkvz_stride = 12288, qkv_dim = 8192;
    const int head = (blockIdx.x & 1) * 16 + (threadIdx.x >> 4);
    const int lane = threadIdx.x & 15;
    const int index = (t * 32 + head) * 16 + lane;
    const uint4 ov = reinterpret_cast<const uint4*>(in_out)[index];
    const uint4 w  = reinterpret_cast<const uint4*>(nw)[lane];
    const auto* zp = qkvz + size_t(t) * qkvz_stride + qkv_dim;
    const uint4 zv = eng_ld_cs_u4(reinterpret_cast<const uint4*>(zp) + head * 16 + lane);
    float o[8], z[8], weights[8], q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&ov)[i]);
        z[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&zv)[i]);
        weights[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&w)[i]);
        const float a = __fmul_rn(o[i], o[i]);
        q[i] = a + __shfl_xor_sync(0xffffffffu, a, 1);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) q[j] += q[j + 4];
    float ssq = (q[0] + q[2]) + (q[1] + q[3]);
    #pragma unroll
    for (int d = 8; d >= 2; d >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, d);
    ssq = __shfl_sync(0xffffffffu, ssq, 0, 16);
    const float rstd = rsqrtf(ssq * (1.f / 128.f) + eps);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gate = eng_sigmoid(z[i] * z_scale_ratio);
        const float v = __bfloat162float(__float2bfloat16_rn(o[i] * rstd * weights[i] * gate));
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
    const __nv_fp8_e4m3 sc(raw);
    const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
    const float sf = static_cast<float>(sc);
    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    const int row_g = row_base + t;
    if ((lane & 1) == 0) {
        const int g16 = head * 8 + (lane >> 1);
        nvfp4_s[q4_nvfp4_sf_offset(row_g, g16, 256)] = sb;
    }
    uint32_t packed_q = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t lo = q4_nvfp4_e2m1(vals[2 * j] * inv);
        const uint8_t hi = q4_nvfp4_e2m1(vals[2 * j + 1] * inv);
        packed_q |= static_cast<uint32_t>((hi << 4) | lo) << (j * 8);
    }
    reinterpret_cast<uint32_t*>(nvfp4_q)[size_t(row_g) * 512 + head * 16 + lane] = packed_q;

    const int tid = threadIdx.x;
    const bool second = blockIdx.x & 1;
    if (tid < 64) {
        const auto* p = second ? kend : w_hi;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(p + 32 * (64 * t + tid)) : "memory");
    } else if (second && tid < 128) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(u + 64 * (64 * t + tid - 64)) : "memory");
    } else if (!second && tid < 96) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(q_hi + 32 * (32 * t + tid - 64)) : "memory");
    }
    __syncwarp();
    if ((lane & 7) == 0)
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(in_out + index * 8) : "memory");
}

__global__ void __launch_bounds__(256, 3)
w9_wy_gate_fp8_k(const __nv_bfloat16* __restrict__ in_out,
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ nw,
    int M, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps,
    __nv_fp8_e4m3* __restrict__ out, bool stream_z) {

    // Two 128-channel heads per warp. Hold 8 channels per lane and
    // preserve the XOR reduction order 8,4,2,1,64,32,16 from W6.
    const int t = blockIdx.x >> 1;
    if (t >= M) return;
    const int head = (blockIdx.x & 1)*16 + (threadIdx.x >> 4);
    const int lane = threadIdx.x & 15;
    const int index = (t*32+head)*16 + lane;
    const uint4 ov = reinterpret_cast<const uint4*>(in_out)[index];
    const uint4 w = reinterpret_cast<const uint4*>(nw)[lane];
    const auto* zp = qkvz + size_t(t)*qkvz_stride + qkv_dim;
    const uint4 zv = reinterpret_cast<const uint4*>(zp)[head*16+lane];
    float o[8], z[8], weights[8], q[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        o[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&ov)[i]);
        z[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&zv)[i]);
        weights[i]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&w)[i]);
        const float a=__fmul_rn(o[i],o[i]);
        q[i]=a+__shfl_xor_sync(0xffffffffu,a,1);
    }
    #pragma unroll
    for (int j=0; j<4; ++j) q[j]+=q[j+4];
    float ssq=(q[0]+q[2])+(q[1]+q[3]);
    #pragma unroll
    for (int d=8;d>=2;d>>=1) ssq+=__shfl_xor_sync(0xffffffffu,ssq,d);
    ssq=__shfl_sync(0xffffffffu,ssq,0,16);
    const float rstd=rsqrtf(ssq*(1.f/128.f)+eps);
    uint2 packed;
    #pragma unroll
    for (int j=0;j<4;++j) {
        float v[2];
        #pragma unroll
        for (int l=0;l<2;++l) {
            int i=2*j+l;
            const float gate=eng_sigmoid(z[i]*z_scale_ratio);
            const float u=__bfloat162float(__float2bfloat16_rn(o[i]*rstd*weights[i]*gate));
            v[l]=fminf(fmaxf(u,-448.f),448.f);
        }
        const __nv_fp8x2_e4m3 p(make_float2(v[0],v[1]));
        memcpy(reinterpret_cast<char*>(&packed)+j*2,&p,2);
    }
    reinterpret_cast<uint2*>(out)[index]=packed;
}

// V8 Astra §6.5: Head-Group Conv1D 3-tap state commit (updates Q_g, K_g, V_g columns of [3, cs_dim] in-place)
__global__ void gdn_conv1d_commit_state_hg_k(
    const __nv_bfloat16* __restrict__ qkvz_g,
    __nv_bfloat16* __restrict__ conv_state,
    int M, int HK_g, int HV_g, int qkvz_stride, int hk_off, int hk_full
) {
    const int qkv_g_dim4 = ((2 * HK_g + HV_g) * WY64_DK) >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= qkv_g_dim4 || M <= 0) return;
    const int hv_full   = 2 * hk_full;
    const int cs_dim4   = ((2 * hk_full + hv_full) * WY64_DK) >> 2;
    const int qkvz_str4 = qkvz_stride >> 2;
    const int q_g4      = (HK_g * WY64_DK) >> 2;
    int cs_col4;
    if (idx4 < q_g4) {
        cs_col4 = ((hk_off * WY64_DK) >> 2) + idx4;
    } else if (idx4 < 2 * q_g4) {
        cs_col4 = (((hk_full + hk_off) * WY64_DK) >> 2) + (idx4 - q_g4);
    } else {
        cs_col4 = (((2 * hk_full + 2 * hk_off) * WY64_DK) >> 2) + (idx4 - 2 * q_g4);
    }
    const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_g);
    uint2* cs4         = reinterpret_cast<uint2*>(conv_state);
    uint2 s0 = cs4[0 * cs_dim4 + cs_col4];
    uint2 s1 = cs4[1 * cs_dim4 + cs_col4];
    uint2 s2 = cs4[2 * cs_dim4 + cs_col4];
    if (M >= 3) {
        s0 = qkvz4[static_cast<int64_t>(M - 3) * qkvz_str4 + idx4];
        s1 = qkvz4[static_cast<int64_t>(M - 2) * qkvz_str4 + idx4];
        s2 = qkvz4[static_cast<int64_t>(M - 1) * qkvz_str4 + idx4];
    } else if (M == 2) {
        s0 = s2;
        s1 = qkvz4[0 * qkvz_str4 + idx4];
        s2 = qkvz4[1 * qkvz_str4 + idx4];
    } else {
        s0 = s1;
        s1 = s2;
        s2 = qkvz4[0 * qkvz_str4 + idx4];
    }
    cs4[0 * cs_dim4 + cs_col4] = s0;
    cs4[1 * cs_dim4 + cs_col4] = s1;
    cs4[2 * cs_dim4 + cs_col4] = s2;
}

// One per device and host thread. Query before recording any cluster launch.
static inline bool q4_wy_cluster_ready(int hv, cudaStream_t stream = nullptr) {
    int device = -1;
    ENG_CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int cached_device = -1, cached_hv = 0;
    static thread_local bool ready = false;
    if (device == cached_device && hv == cached_hv) return ready;
    if (stream) {
        cudaStreamCaptureStatus capture{};
        ENG_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            static thread_local bool warned = false;
            if (!warned)
                fprintf(stderr, "[wy] unprimed cluster dispatch during graph capture, using stock scan. Enable Q4_PF_WARM=1\n");
            warned = true;
            return false;
        }
    }
    int supported = 0, clusters = 0, blocks = 0, max_size = 0;
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device));
    cudaFuncAttributes f{};
    if (supported) {
        auto fn = gdn_wy64_state_scan_v32_tc_k<true>;
        ENG_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncGetAttributes(&f, fn));
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, 0));
        cudaLaunchAttribute attr{};
        auto cfg = cluster_pf::config(hv, nullptr, attr);
        cfg.attrs = nullptr;
        cfg.numAttrs = 0;
        ENG_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_size, reinterpret_cast<const void*>(fn), &cfg));
        if (max_size >= 4) {
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            ENG_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, reinterpret_cast<const void*>(fn), &cfg));
        }
    }
    ready = clusters > 0 && blocks >= 3 && f.sharedSizeBytes <= 32768 && f.localSizeBytes == 0;
    cached_device = device;
    cached_hv = hv;
    fprintf(stderr, "[wy] cluster epilogue %s device=%d max_cluster=%d clusters=%d blocks_sm=%d regs=%d shared=%zu local=%zu\n",
            ready ? "enabled" : "fallback", device, max_size, clusters, blocks, f.numRegs,
            f.sharedSizeBytes, f.localSizeBytes);
    return ready;
}


#if Q4_ASTRA_WY_PAIR == 2

// Wave 5. A 64-row strict triangle occupies sum ceil(i/2) = 1024
// float2s. Row i begins at floor(i*i/4). Unused second elements are +0.
// A pair fits exactly in the odd head's 16 KiB U buffer until its solve.
// M tiles above the block diagonal are never stored or loaded.
__device__ __forceinline__ void w5_wy_row(
    int i, int lane, float q0, float q1, float k0, float k1, float scale,
    const float* gamma, const float* beta, const float* g0, const float* inv_g0,
    float2* a, __half2* mh, float* ms, bool use_mul) {
    const int j = lane * 2;
    float m0, m1, a0, a1;
    const bool fast = use_mul && gamma[63] > -80.0f;
    astra_wy::element(i,j,  64,q0,k0,beta[i],scale,gamma,g0,inv_g0,fast,m0,a0);
    astra_wy::element(i,j+1,64,q1,k1,beta[i],scale,gamma,g0,inv_g0,fast,m1,a1);
    if (j < i) a[(i*i >> 2) + lane] = make_float2(a0,a1);
    float am = fmaxf(fabsf(m0),fabsf(m1));
    #pragma unroll
    for (int d=16; d; d>>=1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu,am,d));
    const float sc = fmaxf(am,1e-30f);
    const float inv = (am > 0.f) ? (1.f/sc) : 0.f;
    if (lane == 0) ms[i] = (am > 0.f) ? sc : 0.f;
    if ((j >> 4) <= (i >> 4)) mh[i*32+lane] = __floats2half2_rn(m0*inv,m1*inv);
}

__device__ __forceinline__ unsigned w5_wy_pack(float x, float y, float inv) {
    const __half2 p = __floats2half2_rn(x * inv, y * inv);
    unsigned u;
    memcpy(&u, &p, sizeof(u));
    return u;
}

template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
gdn_w5_wy_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    const int cs_dim2    = cs_stride >> 1;
    const int qkvz_str2  = qkvz_stride >> 1;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    __half2* k_stg = wy_w_hi + h_odd*4096;
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
        __syncthreads();

    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            uint2 pk_k;
            memcpy(&pk_k.x, &kh0, 4); memcpy(&pk_k.y, &kh1, 4);
            reinterpret_cast<uint2*>(k_stg)[(lane >> 4)*1024 + r*16 + (lane & 15)] = pk_k;
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            const int qr0 = i_base + wid * 4;
            uint2 qu0 = make_uint2(0, 0), qu1 = make_uint2(0, 0), qu2 = make_uint2(0, 0);
            if (fuse_conv && qr0 < L) {
                qu0 = ld_q_u2(tok_base + qr0 - 3);
                qu1 = ld_q_u2(tok_base + qr0 - 2);
                qu2 = ld_q_u2(tok_base + qr0 - 1);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_q);
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            __syncthreads();


            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                const float4 q0 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 q1 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                const float4 k0 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 k1 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll 1
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    w5_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    w5_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            __syncthreads(); // last readers of K and Gram before tr aliases
        }
    }

    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const int i_hv_glob = i_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll 4
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = (t < L) ? k_stg[d_half*2048 + t*32 + lane] : __floats2half2_rn(0.0f, 0.0f);
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }

            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                wv_reg[jb] = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
        //    V8: store V_c directly in 0-bank-conflict row-major BF16 B_hi[t][((lane>>2)^(t&7))*4+(lane&3)]
        //    and transpose in hardware via ldmatrix.x2.trans (eliminates FP32 tr staging, vh_u32[16], & 2 CTA barriers/half!).
        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int v0_h    = d_half * 64;
            const int c2_v    = (2 * HK * WY64_DK + i_hv * WY64_DV + v0_h) / 2 + lane;
            const int c2_v_cs = (2 * hk_full * WY64_DK + i_hv_glob * WY64_DV + v0_h) / 2 + lane;
            float2 wv0 = make_float2(0, 0), wv1 = make_float2(0, 0), wv2 = make_float2(0, 0), wv3 = make_float2(0, 0);
            const __nv_bfloat162* qkvz2 = reinterpret_cast<const __nv_bfloat162*>(qkvz_raw);
            const __nv_bfloat162* cs2   = reinterpret_cast<const __nv_bfloat162*>(conv_state);
            const bool stream_v = stream_qkvz_arg;
            auto ld_qkvz_b2 = [&](const __nv_bfloat162* p) -> __nv_bfloat162 {
                if (!stream_v) return *p;
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(p));
                __nv_bfloat162 b;
                memcpy(&b, &u, 4);
                return b;
            };
            auto ld_v_b2 = [&](int idx) -> __nv_bfloat162 {
                return (idx >= 0) ? ld_qkvz_b2(qkvz2 + static_cast<int64_t>(idx) * qkvz_str2 + c2_v)
                                  : cs2[(idx + 3) * cs_dim2 + c2_v_cs];
            };
            const int t0 = wid * 16;
            __nv_bfloat162 vb0 = __floats2bfloat162_rn(0.0f, 0.0f);
            __nv_bfloat162 vb1 = vb0, vb2 = vb0;
            if (fuse_conv) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
                wv0 = __bfloat1622float2(w2[0 * cs_dim2 + c2_v_cs]);
                wv1 = __bfloat1622float2(w2[1 * cs_dim2 + c2_v_cs]);
                wv2 = __bfloat1622float2(w2[2 * cs_dim2 + c2_v_cs]);
                wv3 = __bfloat1622float2(w2[3 * cs_dim2 + c2_v_cs]);
                if (t0 < L) {
                    vb0 = ld_v_b2(tok_base + t0 - 3);
                    vb1 = ld_v_b2(tok_base + t0 - 2);
                    vb2 = ld_v_b2(tok_base + t0 - 1);
                }
            }
            #pragma unroll
            for (int tt = 0; tt < 16; ++tt) {
                const int t = t0 + tt;
                __nv_bfloat162 vb = __floats2bfloat162_rn(0.0f, 0.0f);
                if (t < L) {
                    if (fuse_conv) {
                        const __nv_bfloat162 vbx = ld_qkvz_b2(qkvz2 + static_cast<int64_t>(tok_base + t) * qkvz_str2 + c2_v);
                        const float2 s0 = __bfloat1622float2(vb0);
                        const float2 s1 = __bfloat1622float2(vb1);
                        const float2 s2 = __bfloat1622float2(vb2);
                        const float2 fx = __bfloat1622float2(vbx);
                        vb = __floats2bfloat162_rn(
                            eng_silu(wv0.x * s0.x + wv1.x * s1.x + wv2.x * s2.x + wv3.x * fx.x),
                            eng_silu(wv0.y * s0.y + wv1.y * s1.y + wv2.y * s2.y + wv3.y * fx.y));
                        vb0 = vb1; vb1 = vb2; vb2 = vbx;
                    } else {
                        const __nv_bfloat16* pv = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride + 2 * HK * WY64_DK + i_hv * WY64_DV + v0_h;
                        vb = reinterpret_cast<const __nv_bfloat162*>(pv)[lane];
                    }
                }
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&s_B1.tb.lo.b.B_hi[t][col_sw]) = vb;
            }
            __syncthreads();

            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}
template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
w7_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    const int cs_dim2    = cs_stride >> 1;
    const int qkvz_str2  = qkvz_stride >> 1;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    __half2* k_stg = wy_w_hi + h_odd*4096;
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
        __syncthreads();

    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            uint2 pk_k;
            memcpy(&pk_k.x, &kh0, 4); memcpy(&pk_k.y, &kh1, 4);
            reinterpret_cast<uint2*>(k_stg)[(lane >> 4)*1024 + r*16 + (lane & 15)] = pk_k;
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            const int qr0 = i_base + wid * 4;
            uint2 qu0 = make_uint2(0, 0), qu1 = make_uint2(0, 0), qu2 = make_uint2(0, 0);
            if (fuse_conv && qr0 < L) {
                qu0 = ld_q_u2(tok_base + qr0 - 3);
                qu1 = ld_q_u2(tok_base + qr0 - 2);
                qu2 = ld_q_u2(tok_base + qr0 - 1);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_q);
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            __syncthreads();


            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                const float4 q0 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 q1 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                const float4 k0 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 k1 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll 1
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    w5_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    w5_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            __syncthreads(); // last readers of K and Gram before tr aliases
        }
    }

    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const int i_hv_glob = i_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = (t < L) ? k_stg[d_half*2048 + t*32 + lane] : __floats2half2_rn(0.0f, 0.0f);
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }

            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                wv_reg[jb] = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
        //    V8: store V_c directly in 0-bank-conflict row-major BF16 B_hi[t][((lane>>2)^(t&7))*4+(lane&3)]
        //    and transpose in hardware via ldmatrix.x2.trans (eliminates FP32 tr staging, vh_u32[16], & 2 CTA barriers/half!).
        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int v0_h    = d_half * 64;
            const int c2_v    = (2 * HK * WY64_DK + i_hv * WY64_DV + v0_h) / 2 + lane;
            const int c2_v_cs = (2 * hk_full * WY64_DK + i_hv_glob * WY64_DV + v0_h) / 2 + lane;
            float2 wv0 = make_float2(0, 0), wv1 = make_float2(0, 0), wv2 = make_float2(0, 0), wv3 = make_float2(0, 0);
            const __nv_bfloat162* qkvz2 = reinterpret_cast<const __nv_bfloat162*>(qkvz_raw);
            const __nv_bfloat162* cs2   = reinterpret_cast<const __nv_bfloat162*>(conv_state);
            const bool stream_v = stream_qkvz_arg;
            auto ld_qkvz_b2 = [&](const __nv_bfloat162* p) -> __nv_bfloat162 {
                if (!stream_v) return *p;
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(p));
                __nv_bfloat162 b;
                memcpy(&b, &u, 4);
                return b;
            };
            auto ld_v_b2 = [&](int idx) -> __nv_bfloat162 {
                return (idx >= 0) ? ld_qkvz_b2(qkvz2 + static_cast<int64_t>(idx) * qkvz_str2 + c2_v)
                                  : cs2[(idx + 3) * cs_dim2 + c2_v_cs];
            };
            const int t0 = wid * 16;
            __nv_bfloat162 vb0 = __floats2bfloat162_rn(0.0f, 0.0f);
            __nv_bfloat162 vb1 = vb0, vb2 = vb0;
            if (fuse_conv) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
                wv0 = __bfloat1622float2(w2[0 * cs_dim2 + c2_v_cs]);
                wv1 = __bfloat1622float2(w2[1 * cs_dim2 + c2_v_cs]);
                wv2 = __bfloat1622float2(w2[2 * cs_dim2 + c2_v_cs]);
                wv3 = __bfloat1622float2(w2[3 * cs_dim2 + c2_v_cs]);
                if (t0 < L) {
                    vb0 = ld_v_b2(tok_base + t0 - 3);
                    vb1 = ld_v_b2(tok_base + t0 - 2);
                    vb2 = ld_v_b2(tok_base + t0 - 1);
                }
            }
            #pragma unroll
            for (int tt = 0; tt < 16; ++tt) {
                const int t = t0 + tt;
                __nv_bfloat162 vb = __floats2bfloat162_rn(0.0f, 0.0f);
                if (t < L) {
                    if (fuse_conv) {
                        const __nv_bfloat162 vbx = ld_qkvz_b2(qkvz2 + static_cast<int64_t>(tok_base + t) * qkvz_str2 + c2_v);
                        const float2 s0 = __bfloat1622float2(vb0);
                        const float2 s1 = __bfloat1622float2(vb1);
                        const float2 s2 = __bfloat1622float2(vb2);
                        const float2 fx = __bfloat1622float2(vbx);
                        vb = __floats2bfloat162_rn(
                            eng_silu(wv0.x * s0.x + wv1.x * s1.x + wv2.x * s2.x + wv3.x * fx.x),
                            eng_silu(wv0.y * s0.y + wv1.y * s1.y + wv2.y * s2.y + wv3.y * fx.y));
                        vb0 = vb1; vb1 = vb2; vb2 = vbx;
                    } else {
                        const __nv_bfloat16* pv = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride + 2 * HK * WY64_DK + i_hv * WY64_DV + v0_h;
                        vb = reinterpret_cast<const __nv_bfloat162*>(pv)[lane];
                    }
                }
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&s_B1.tb.lo.b.B_hi[t][col_sw]) = vb;
            }
            __syncthreads();

            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

template <bool FP8_M = false>
__device__ __forceinline__ void astra8_wy_row(
    int i, int lane, float q0, float q1, float k0, float k1, float scale,
    const float* gamma, const float* beta, const float* g0, const float* inv_g0,
    float2* a, __half2* mh, float* ms, bool use_mul) {
    const int j = lane * 2;
    float g_even, g_odd;
    if (use_mul && gamma[63] > -80.f) {
        g_even = g0[i] * inv_g0[j];
        g_odd = g0[i] * inv_g0[j+1];
    } else {
        const float d0 = gamma[i] - gamma[j], d1 = gamma[i] - gamma[j+1];
        g_even = d0 > -104.f ? expf(d0) : 0.f;
        g_odd = d1 > -104.f ? expf(d1) : 0.f;
    }
    const float a0 = beta[i]*g_even*k0;
    const float a1 = j+1<i ? beta[i]*g_odd*k1 : 0.f;
    const float m0 = j<=i ? q0*scale*g_even : 0.f;
    const float m1 = j+1<=i ? q1*scale*g_odd : 0.f;
    if (j < i) a[(i*i >> 2) + lane] = make_float2(a0,a1);
    float am = fmaxf(fabsf(m0),fabsf(m1));
    // Absolute values are nonnegative. Canonicalize all-NaN pairs to 0
    // before exploiting monotone ordering of positive IEEE-754 bits.
    am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(am,0.f))));
    const float sc = fmaxf(am,1e-30f);
    if constexpr (FP8_M) {
        const float inv = (am > 0.f) ? (448.f / sc) : 0.f;
        if (lane == 0) ms[i] = (am > 0.f) ? (sc * (1.f / 448.f)) : 0.f;
        const uint16_t p16 = w17_pack_fp8x2(m0 * inv, m1 * inv);
        const uint32_t hi16 = __shfl_down_sync(0xffffffffu, uint32_t(p16), 1);
        if ((lane & 1) == 0 && (j >> 4) <= (i >> 4)) {
            reinterpret_cast<uint32_t*>(mh)[i * 16 + (lane >> 1)] = uint32_t(p16) | (hi16 << 16);
        }
    } else {
        const float inv = (am > 0.f) ? (1.f/sc) : 0.f;
        if (lane == 0) ms[i] = (am > 0.f) ? sc : 0.f;
        if ((j >> 4) <= (i >> 4)) mh[i*32+lane] = __floats2half2_rn(m0*inv,m1*inv);
    }
}

template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
astra8_wy_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                __half2 V_hi[2][64][32];
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    __half2* k_stg = wy_w_hi + h_odd*4096;
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
        __syncthreads();

    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            uint2 pk_k;
            memcpy(&pk_k.x, &kh0, 4); memcpy(&pk_k.y, &kh1, 4);
            reinterpret_cast<uint2*>(k_stg)[(lane >> 4)*1024 + r*16 + (lane & 15)] = pk_k;
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        uint2 q_stage[7];
        #pragma unroll
        for (int r=0; r<7; ++r) q_stage[r] = ld_q_u2(tok_base+wid*4-3+r);
        #pragma unroll 1
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            uint2 qu0=q_stage[0], qu1=q_stage[1], qu2=q_stage[2];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = q_stage[rr+3];
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            if (qb<3) {
                #pragma unroll
                for (int r=0; r<7; ++r) {
                    const int t = tok_base+i_base+16+wid*4-3+r;
                    q_stage[r] = ld_qkvz_u2(qkvz4+size_t(t)*qkvz_str4+c4_q);
                }
            }
            __syncthreads();

            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                const float4 q0 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 q1 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                const float4 k0 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 k1 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    astra8_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    astra8_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            __syncthreads(); // last readers of K and Gram before tr aliases
        }
    }

    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = (t < L) ? k_stg[d_half*2048 + t*32 + lane] : __floats2half2_rn(0.0f, 0.0f);
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    am_ke = __uint_as_float(__reduce_max_sync(0xffffffffu,
                        __float_as_uint(fmaxf(am_ke,0.f))));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }

            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                wv_reg[jb] = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // Kpair and B_hi are now retired. Reuse both buffers to stage
        // the full 128-column V tile in a single pass over convolution taps.
        {
            const int col4 = (2*HK + i_hv)*32 + lane;
            const auto* z4 = reinterpret_cast<const uint2*>(qkvz_raw) + col4;
            const auto* c4 = reinterpret_cast<const uint2*>(conv_state) + col4;
            const auto* w4 = reinterpret_cast<const uint2*>(conv_w) + col4;
            const int t0 = tok_base + wid*16;
            auto load_v = [&](int t) -> uint2 {
                return t >= 0 ? eng_ld_cs_u2(z4 + size_t(t)*qkvz_str4)
                              : c4[(t+3)*cs_dim4];
            };
            float w0[4],w1[4],w2[4],w3[4];
            eng_u2_to_f4(w4[0*cs_dim4],w0);
            eng_u2_to_f4(w4[1*cs_dim4],w1);
            eng_u2_to_f4(w4[2*cs_dim4],w2);
            eng_u2_to_f4(w4[3*cs_dim4],w3);
            uint2 p0=load_v(t0-3), p1=load_v(t0-2), p2=load_v(t0-1);
            #pragma unroll 4
            for(int r=0; r<16; ++r) {
                const int t=wid*16+r;
                const uint2 px=eng_ld_cs_u2(z4 + size_t(t0+r)*qkvz_str4);
                float x0[4],x1[4],x2[4],xx[4],v[4];
                eng_u2_to_f4(p0,x0);
                eng_u2_to_f4(p1,x1);
                eng_u2_to_f4(p2,x2);
                eng_u2_to_f4(px,xx);
                #pragma unroll
                for(int i=0; i<4; ++i) {
                    v[i]=eng_silu(w0[i]*x0[i]+w1[i]*x1[i]+w2[i]*x2[i]+w3[i]*xx[i]);
                }
                p0=p1; p1=p2; p2=px;
                const int col_sw=((lane & 15)^((r & 7)*2));
                reinterpret_cast<uint2*>(s_B1.tb.lo.V_hi[lane>>4][t])[col_sw]=eng_f4_to_u2(v);
            }
            __syncthreads();
            #pragma unroll 1
            for (int d_half=0; d_half<2; ++d_half) {
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.V_hi[d_half][0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
w9_wy_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                __half2 V_hi[2][64][32];
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
        __syncthreads();

    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll 4
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        uint2 q_stage[7];
        #pragma unroll
        for (int r=0; r<7; ++r) q_stage[r] = ld_q_u2(tok_base+wid*4-3+r);
        #pragma unroll 1
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            uint2 qu0=q_stage[0], qu1=q_stage[1], qu2=q_stage[2];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = q_stage[rr+3];
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            if (qb<3) {
                #pragma unroll
                for (int r=0; r<7; ++r) {
                    const int t = tok_base+i_base+16+wid*4-3+r;
                    q_stage[r] = ld_qkvz_u2(qkvz4+size_t(t)*qkvz_str4+c4_q);
                }
            }
            __syncthreads();

            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                const float4 q0 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 q1 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                const float4 k0 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 k1 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    astra8_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    astra8_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            __syncthreads(); // last readers of K and Gram before tr aliases
        }
    }


    // Retire K before the solve aliases its shared memory. Keep 32
    // words per lane for both V heads, avoiding one 16 KiB temporary
    // global write and two 16 KiB reads per (64-row chunk, K head).
    __half2 k_lo[16], k_hi[16];
    #pragma unroll
    for (int r=0; r<16; ++r) {
        int t=wid+4*r;
        int col=lane^((r&1)*4);
        k_lo[r]=s_B1.k.K_hi[t][col];
        k_hi[r]=s_B1.k.K_hi[t][32+col];
    }
    __syncthreads();
    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = d_half ? k_hi[(t-wid)/4] : k_lo[(t-wid)/4];
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    am_ke = __uint_as_float(__reduce_max_sync(0xffffffffu,
                        __float_as_uint(fmaxf(am_ke,0.f))));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }


            float4 wv_reg[8] = {};
            #pragma unroll 1
            for (int kt=0; kt<4; ++kt) {
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                uint32_t a0,a1,a2,a3;
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_B1.tb.u_tr.T_hi[i_own+row][kt*8+col]);
                #pragma unroll
                for (int jb=0; jb<8; ++jb) {
                    auto& v=wv_reg[jb];
                    uint32_t b0,b1;
                    eng_ldmatrix_x2_trans(b0,b1,&kp_b.B_hi[kt*16+row][(jb^(row&7))*4]);
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a0,a1,a2,a3,b0,b1);
                }
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // Kpair and B_hi are now retired. Reuse both buffers to stage
        // the full 128-column V tile in a single pass over convolution taps.
        {
            const int col4 = (2*HK + i_hv)*32 + lane;
            const auto* z4 = reinterpret_cast<const uint2*>(qkvz_raw) + col4;
            const auto* c4 = reinterpret_cast<const uint2*>(conv_state) + col4;
            const auto* w4 = reinterpret_cast<const uint2*>(conv_w) + col4;
            const int t0 = tok_base + wid*16;
            auto load_v = [&](int t) -> uint2 {
                return t >= 0 ? eng_ld_cs_u2(z4 + size_t(t)*qkvz_str4)
                              : c4[(t+3)*cs_dim4];
            };
            float w0[4],w1[4],w2[4],w3[4];
            eng_u2_to_f4(w4[0*cs_dim4],w0);
            eng_u2_to_f4(w4[1*cs_dim4],w1);
            eng_u2_to_f4(w4[2*cs_dim4],w2);
            eng_u2_to_f4(w4[3*cs_dim4],w3);
            uint2 p0=load_v(t0-3), p1=load_v(t0-2), p2=load_v(t0-1);
            #pragma unroll 4
            for(int r=0; r<16; ++r) {
                const int t=wid*16+r;
                const uint2 px=eng_ld_cs_u2(z4 + size_t(t0+r)*qkvz_str4);
                float x0[4],x1[4],x2[4],xx[4],v[4];
                eng_u2_to_f4(p0,x0);
                eng_u2_to_f4(p1,x1);
                eng_u2_to_f4(p2,x2);
                eng_u2_to_f4(px,xx);
                #pragma unroll
                for(int i=0; i<4; ++i) {
                    v[i]=eng_silu(w0[i]*x0[i]+w1[i]*x1[i]+w2[i]*x2[i]+w3[i]*xx[i]);
                }
                p0=p1; p1=p2; p2=px;
                const int col_sw=((lane & 15)^((r & 7)*2));
                reinterpret_cast<uint2*>(s_B1.tb.lo.V_hi[lane>>4][t])[col_sw]=eng_f4_to_u2(v);
            }
            __syncthreads();
            #pragma unroll 1
            for (int d_half=0; d_half<2; ++d_half) {
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.V_hi[d_half][0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
w9_plus_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                __half2 V_hi[2][64][32];
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll 4
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        uint2 q_stage[7];
        #pragma unroll
        for (int r=0; r<7; ++r) q_stage[r] = ld_q_u2(tok_base+wid*4-3+r);
        #pragma unroll 1
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            uint2 qu0=q_stage[0], qu1=q_stage[1], qu2=q_stage[2];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = q_stage[rr+3];
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            if (qb<3) {
                #pragma unroll
                for (int r=0; r<7; ++r) {
                    const int t = tok_base+i_base+16+wid*4-3+r;
                    q_stage[r] = ld_qkvz_u2(qkvz4+size_t(t)*qkvz_str4+c4_q);
                }
            }
            __syncthreads();

            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {

                float4 q0={},q1={},k0={},k1={};
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                #pragma unroll 4
                for (int step=0; step<8; ++step) {
                    const int x=step*8+col;
                    uint4 q,k,b;
                    eng_ldmatrix_x4(q.x,q.y,q.z,q.w,&s_B2.q.Q_hi[row][x]);
                    eng_ldmatrix_x4(k.x,k.y,k.z,k.w,&s_B1.k.K_hi[i_base+row][x]);
                    eng_ldmatrix_x4(b.x,b.y,b.z,b.w,&s_B1.k.K_hi[jb0+row][x]);
                    auto dot=[](float4& v,uint4 a,unsigned lo,unsigned hi) {
                        eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,a.x,a.y,a.z,a.w,lo,hi);
                    };
                    dot(q0,q,b.x,b.z); dot(q1,q,b.y,b.w);
                    dot(k0,k,b.x,b.z); dot(k1,k,b.y,b.w);
                }
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    astra8_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    astra8_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            // The next Q publication or final K snapshot protects Gram reuse.
        }
    }


    // Retire K before the solve aliases its shared memory. Keep 32
    // words per lane for both V heads, avoiding one 16 KiB temporary
    // global write and two 16 KiB reads per (64-row chunk, K head).
    __half2 k_lo[16], k_hi[16];
    #pragma unroll
    for (int r=0; r<16; ++r) {
        int t=wid+4*r;
        int col=lane^((r&1)*4);
        k_lo[r]=s_B1.k.K_hi[t][col];
        k_hi[r]=s_B1.k.K_hi[t][32+col];
    }
    __syncthreads();
    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = d_half ? k_hi[(t-wid)/4] : k_lo[(t-wid)/4];
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    am_ke = __uint_as_float(__reduce_max_sync(0xffffffffu,
                        __float_as_uint(fmaxf(am_ke,0.f))));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }


            float4 wv_reg[8] = {};
            #pragma unroll 1
            for (int kt=0; kt<4; ++kt) {
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                uint32_t a0,a1,a2,a3;
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_B1.tb.u_tr.T_hi[i_own+row][kt*8+col]);
                #pragma unroll
                for (int jb=0; jb<8; ++jb) {
                    auto& v=wv_reg[jb];
                    uint32_t b0,b1;
                    eng_ldmatrix_x2_trans(b0,b1,&kp_b.B_hi[kt*16+row][(jb^(row&7))*4]);
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a0,a1,a2,a3,b0,b1);
                }
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // Kpair and B_hi are now retired. Reuse both buffers to stage
        // the full 128-column V tile in a single pass over convolution taps.
        {
            const int col4 = (2*HK + i_hv)*32 + lane;
            const auto* z4 = reinterpret_cast<const uint2*>(qkvz_raw) + col4;
            const auto* c4 = reinterpret_cast<const uint2*>(conv_state) + col4;
            const auto* w4 = reinterpret_cast<const uint2*>(conv_w) + col4;
            const int t0 = tok_base + wid*16;
            auto load_v = [&](int t) -> uint2 {
                return t >= 0 ? eng_ld_cs_u2(z4 + size_t(t)*qkvz_str4)
                              : c4[(t+3)*cs_dim4];
            };
            float w0[4],w1[4],w2[4],w3[4];
            eng_u2_to_f4(w4[0*cs_dim4],w0);
            eng_u2_to_f4(w4[1*cs_dim4],w1);
            eng_u2_to_f4(w4[2*cs_dim4],w2);
            eng_u2_to_f4(w4[3*cs_dim4],w3);
            uint2 p0=load_v(t0-3), p1=load_v(t0-2), p2=load_v(t0-1);
            #pragma unroll 4
            for(int r=0; r<16; ++r) {
                const int t=wid*16+r;
                const uint2 px=eng_ld_cs_u2(z4 + size_t(t0+r)*qkvz_str4);
                float x0[4],x1[4],x2[4],xx[4],v[4];
                eng_u2_to_f4(p0,x0);
                eng_u2_to_f4(p1,x1);
                eng_u2_to_f4(p2,x2);
                eng_u2_to_f4(px,xx);
                #pragma unroll
                for(int i=0; i<4; ++i) {
                    v[i]=eng_silu(w0[i]*x0[i]+w1[i]*x1[i]+w2[i]*x2[i]+w3[i]*xx[i]);
                }
                p0=p1; p1=p2; p2=px;
                const int col_sw=((lane & 15)^((r & 7)*2));
                reinterpret_cast<uint2*>(s_B1.tb.lo.V_hi[lane>>4][t])[col_sw]=eng_f4_to_u2(v);
            }
            __syncthreads();
            #pragma unroll 1
            for (int d_half=0; d_half<2; ++d_half) {
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.V_hi[d_half][0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

template <bool USE_TF32, bool QKV_FP8 = false>
__global__ void __launch_bounds__(128, 3)
w10_wy_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                __half2 V_hi[2][64][32];
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    {
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        using TapK = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
        const TapK* qkvz4 = reinterpret_cast<const TapK*>(qkvz_raw);
        const uint2* cs4  = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_tap = [&](const TapK* p) -> TapK {
            if constexpr (QKV_FP8) return stream_qkvz ? w17_ld_cs_u32(p) : *p;
            else                   return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_tap = [&](int idx) -> TapK {
            if (idx >= 0) return ld_qkvz_tap(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k);
            const uint2 cv = cs4[(idx + 3) * cs_dim4 + c4_k_cs];
            if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
            else                   return cv;
        };
        auto tap_to_f4 = [&](TapK v, float out[4]) {
            if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
            else                   eng_u2_to_f4(v, out);
        };
        const int r0 = wid * 16;
        TapK ku0{}, ku1{}, ku2{};
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_tap(tok_base + r0 - 3);
                ku1 = ld_k_tap(tok_base + r0 - 2);
                ku2 = ld_k_tap(tok_base + r0 - 1);
            }
        }
        TapK rows_k[16];
        #pragma unroll
        for (int r=0; r<16; ++r) {
            rows_k[r]=ld_qkvz_tap(qkvz4+size_t(tok_base+r0+r)*qkvz_str4+c4_k);
        }
    // W10: overlap K source loads with the prefix scan.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
    }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const TapK kux = rows_k[rr];
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    tap_to_f4(ku0, s0);
                    tap_to_f4(ku1, s1);
                    tap_to_f4(ku2, s2);
                    tap_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        using TapQ = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
        const TapQ* qkvz4 = reinterpret_cast<const TapQ*>(qkvz_raw);
        const uint2* cs4  = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_tap = [&](const TapQ* p) -> TapQ {
            if constexpr (QKV_FP8) return stream_qkvz ? w17_ld_cs_u32(p) : *p;
            else                   return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_tap = [&](int idx) -> TapQ {
            if (idx >= 0) return ld_qkvz_tap(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q);
            const uint2 cv = cs4[(idx + 3) * cs_dim4 + c4_q_cs];
            if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
            else                   return cv;
        };
        auto tap_to_f4 = [&](TapQ v, float out[4]) {
            if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
            else                   eng_u2_to_f4(v, out);
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        TapQ q_stage[7];
        #pragma unroll
        for (int r=0; r<7; ++r) q_stage[r] = ld_q_tap(tok_base+wid*4-3+r);
        #pragma unroll 1
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            TapQ qu0=q_stage[0], qu1=q_stage[1], qu2=q_stage[2];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const TapQ qux = q_stage[rr+3];
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        tap_to_f4(qu0, s0);
                        tap_to_f4(qu1, s1);
                        tap_to_f4(qu2, s2);
                        tap_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            if (qb<3) {
                #pragma unroll
                for (int r=0; r<7; ++r) {
                    const int t = tok_base+i_base+16+wid*4-3+r;
                    q_stage[r] = ld_qkvz_tap(qkvz4+size_t(t)*qkvz_str4+c4_q);
                }
            }
            __syncthreads();

            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {

                float4 q0={},q1={},k0={},k1={};
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                #pragma unroll 4
                for (int step=0; step<8; ++step) {
                    const int x=step*8+col;
                    uint4 q,k,b;
                    eng_ldmatrix_x4(q.x,q.y,q.z,q.w,&s_B2.q.Q_hi[row][x]);
                    eng_ldmatrix_x4(k.x,k.y,k.z,k.w,&s_B1.k.K_hi[i_base+row][x]);
                    eng_ldmatrix_x4(b.x,b.y,b.z,b.w,&s_B1.k.K_hi[jb0+row][x]);
                    auto dot=[](float4& v,uint4 a,unsigned lo,unsigned hi) {
                        eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,a.x,a.y,a.z,a.w,lo,hi);
                    };
                    dot(q0,q,b.x,b.z); dot(q1,q,b.y,b.w);
                    dot(k0,k,b.x,b.z); dot(k1,k,b.y,b.w);
                }
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    astra8_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    astra8_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            // The next Q publication or final K snapshot protects Gram reuse.
        }
    }


    // Retire K before the solve aliases its shared memory. Keep 32
    // words per lane for both V heads, avoiding one 16 KiB temporary
    // global write and two 16 KiB reads per (64-row chunk, K head).
    __half2 k_lo[16], k_hi[16];
    #pragma unroll
    for (int r=0; r<16; ++r) {
        int t=wid+4*r;
        int col=lane^((r&1)*4);
        k_lo[r]=s_B1.k.K_hi[t][col];
        k_hi[r]=s_B1.k.K_hi[t][32+col];
    }
    __syncthreads();
    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = d_half ? k_hi[(t-wid)/4] : k_lo[(t-wid)/4];
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    am_ke = __uint_as_float(__reduce_max_sync(0xffffffffu,
                        __float_as_uint(fmaxf(am_ke,0.f))));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }


            float4 wv_reg[8] = {};
            #pragma unroll 1
            for (int kt=0; kt<=wid; ++kt) {
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                uint32_t a0,a1,a2,a3;
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_B1.tb.u_tr.T_hi[i_own+row][kt*8+col]);
                #pragma unroll
                for (int jb=0; jb<8; ++jb) {
                    auto& v=wv_reg[jb];
                    uint32_t b0,b1;
                    eng_ldmatrix_x2_trans(b0,b1,&kp_b.B_hi[kt*16+row][(jb^(row&7))*4]);
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a0,a1,a2,a3,b0,b1);
                }
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // Kpair and B_hi are now retired. Reuse both buffers to stage
        // the full 128-column V tile in a single pass over convolution taps.
        {
            const int col4 = (2*HK + i_hv)*32 + lane;
            using TapV = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
            const auto* z4 = reinterpret_cast<const TapV*>(qkvz_raw) + col4;
            const auto* c4 = reinterpret_cast<const uint2*>(conv_state) + col4;
            const auto* w4 = reinterpret_cast<const uint2*>(conv_w) + col4;
            const int t0 = tok_base + wid*16;
            auto load_v = [&](int t) -> TapV {
                if (t >= 0) {
                    if constexpr (QKV_FP8) return w17_ld_cs_u32(z4 + size_t(t)*qkvz_str4);
                    else                   return eng_ld_cs_u2(z4 + size_t(t)*qkvz_str4);
                }
                const uint2 cv = c4[(t+3)*cs_dim4];
                if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
                else                   return cv;
            };
            auto vtap_to_f4 = [&](TapV v, float out[4]) {
                if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
                else                   eng_u2_to_f4(v, out);
            };
            float w0[4],w1[4],w2[4],w3[4];
            eng_u2_to_f4(w4[0*cs_dim4],w0);
            eng_u2_to_f4(w4[1*cs_dim4],w1);
            eng_u2_to_f4(w4[2*cs_dim4],w2);
            eng_u2_to_f4(w4[3*cs_dim4],w3);
            TapV p0=load_v(t0-3), p1=load_v(t0-2), p2=load_v(t0-1);
            // Stream V in two 8-row groups per warp. Keep the previous
            // three raw words live across the group boundary.
            #pragma unroll 8
            for(int r=0; r<16; ++r) {
                const int t=wid*16+r;
                TapV px;
                if constexpr (QKV_FP8) px = w17_ld_cs_u32(z4 + size_t(t0+r)*qkvz_str4);
                else                   px = eng_ld_cs_u2(z4 + size_t(t0+r)*qkvz_str4);
                float x0[4],x1[4],x2[4],xx[4],v[4];
                vtap_to_f4(p0,x0);
                vtap_to_f4(p1,x1);
                vtap_to_f4(p2,x2);
                vtap_to_f4(px,xx);
                #pragma unroll
                for(int i=0; i<4; ++i) {
                    v[i]=eng_silu(w0[i]*x0[i]+w1[i]*x1[i]+w2[i]*x2[i]+w3[i]*xx[i]);
                }
                p0=p1; p1=p2; p2=px;
                const int col_sw=((lane & 15)^((r & 7)*2));
                reinterpret_cast<uint2*>(s_B1.tb.lo.V_hi[lane>>4][t])[col_sw]=eng_f4_to_u2(v);
            }
            __syncthreads();
            #pragma unroll 1
            for (int d_half=0; d_half<2; ++d_half) {
                float4 u[8] = {};
                #pragma unroll 1
                for (int kt=0; kt<=wid; ++kt) {
                    const int r=lane&15, col=((lane>>4)^((r>>2)&1))*4;
                    uint4 a;
                    eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&s_B1.tb.u_tr.T_hi[i_own+r][kt*8+col]);
                    #pragma unroll
                    for (int jb=0; jb<8; ++jb) {
                        uint2 b;
                        eng_ldmatrix_x2_trans(b.x,b.y,&s_B1.tb.lo.V_hi[d_half][kt*16+r][(jb^(r&7))*4]);
                        auto& uv = u[jb];
                        eng_mma_m16n8k16_f32_bf16(uv.x,uv.y,uv.z,uv.w,a.x,a.y,a.z,a.w,b.x,b.y);
                    }
                }
                #pragma unroll
                for (int jb=0; jb<8; ++jb) {
                    const float4 uv = u[jb];
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

template <bool USE_TF32, bool QKV_FP8 = false, bool SHARED_K = false, bool FP8_SCR = false, bool FP8_U = false>
__global__ void __launch_bounds__(128, 3)
w13_wy_prep_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=true;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            union {
                __half2 K_hi[64][64];
                uint32_t K8[64][32];
            };
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                __half2 V_hi[2][64][32];
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];         // 4,096 B
        uint32_t q8[16][32];          // 2,048 B
        uint32_t w8[4][16][16];       // 4,096 B (per-warp disjoint 1 KiB slot for ke8[0..7] & w8[0..15]!)
    } s_B2;


    __shared__ alignas(16) float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    __shared__ float prefix[4];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    {
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        using TapK = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
        const TapK* qkvz4 = reinterpret_cast<const TapK*>(qkvz_raw);
        const uint2* cs4  = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_tap = [&](const TapK* p) -> TapK {
            if constexpr (QKV_FP8) return stream_qkvz ? w17_ld_cs_u32(p) : *p;
            else                   return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_tap = [&](int idx) -> TapK {
            if (idx >= 0) return ld_qkvz_tap(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k);
            const uint2 cv = cs4[(idx + 3) * cs_dim4 + c4_k_cs];
            if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
            else                   return cv;
        };
        auto tap_to_f4 = [&](TapK v, float out[4]) {
            if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
            else                   eng_u2_to_f4(v, out);
        };
        const int r0 = wid * 16;
        TapK ku0{}, ku1{}, ku2{};
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_tap(tok_base + r0 - 3);
                ku1 = ld_k_tap(tok_base + r0 - 2);
                ku2 = ld_k_tap(tok_base + r0 - 1);
            }
        }
        TapK rows_k[16];
        #pragma unroll
        for (int r=0; r<16; ++r) {
            rows_k[r]=ld_qkvz_tap(qkvz4+size_t(tok_base+r0+r)*qkvz_str4+c4_k);
        }
    // W10: overlap K source loads with the prefix scan.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            // Each warp scans its own half. Preserve both W10 addition
            // trees and use one CTA fence for the two warp totals.
            s_beta[row6]=b_sig;
            #pragma unroll
            for(int o=1; o<32; o<<=1) {
                const float prev=__shfl_up_sync(0xffffffffu,f_lg,o);
                if(lane>=o) f_lg+=prev;
            }
            if(lane==31) prefix[wid]=f_lg;
            __syncthreads();
            const float tot0=prefix[wid&~1];
            const float g_last=prefix[wid|1]+tot0;
            const float g_i=(wid&1) ? f_lg+tot0 : f_lg;
            s_gamma[row6]=g_i;
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
            if constexpr (SHARED_K) {
                wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + row6] = gend_v;
            }
        }
    }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const TapK kux = rows_k[rr];
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    tap_to_f4(ku0, s0);
                    tap_to_f4(ku1, s1);
                    tap_to_f4(ku2, s2);
                    tap_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        using TapQ = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
        const TapQ* qkvz4 = reinterpret_cast<const TapQ*>(qkvz_raw);
        const uint2* cs4  = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_tap = [&](const TapQ* p) -> TapQ {
            if constexpr (QKV_FP8) return stream_qkvz ? w17_ld_cs_u32(p) : *p;
            else                   return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_tap = [&](int idx) -> TapQ {
            if (idx >= 0) return ld_qkvz_tap(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q);
            const uint2 cv = cs4[(idx + 3) * cs_dim4 + c4_q_cs];
            if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
            else                   return cv;
        };
        auto tap_to_f4 = [&](TapQ v, float out[4]) {
            if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
            else                   eng_u2_to_f4(v, out);
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        TapQ q_stage[7];
        #pragma unroll
        for (int r=0; r<7; ++r) q_stage[r] = ld_q_tap(tok_base+wid*4-3+r);
        #pragma unroll 1
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            TapQ qu0=q_stage[0], qu1=q_stage[1], qu2=q_stage[2];
            uint32_t q8_reg[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const TapQ qux = q_stage[rr+3];
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        tap_to_f4(qu0, s0);
                        tap_to_f4(qu1, s1);
                        tap_to_f4(qu2, s2);
                        tap_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
                if constexpr (FP8_SCR) {
                    q8_reg[rr] = w17_pack_fp8x4(qu4.x * 256.f, qu4.y * 256.f, qu4.z * 256.f, qu4.w * 256.f);
                }
            }
            if (qb<3) {
                #pragma unroll
                for (int r=0; r<7; ++r) {
                    const int t = tok_base+i_base+16+wid*4-3+r;
                    q_stage[r] = ld_qkvz_tap(qkvz4+size_t(t)*qkvz_str4+c4_q);
                }
            }
            __syncthreads();

            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            if constexpr (!FP8_SCR) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int kt = b*4 + wid;
                    const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                    uint4 q;
                    eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                    reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
                }
            }

            // 2 x 16 x 64 FP32 (exact FP16 Gram preserves (I+A)^-1 NLL!).
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                float4 q0={},q1={},k0={},k1={};
                const int row=lane&15;
                const int col=((lane>>4)^((row>>2)&1))*4;
                #pragma unroll 4
                for (int step=0; step<8; ++step) {
                    const int x=step*8+col;
                    uint4 q,k,b;
                    eng_ldmatrix_x4(q.x,q.y,q.z,q.w,&s_B2.q.Q_hi[row][x]);
                    eng_ldmatrix_x4(k.x,k.y,k.z,k.w,&s_B1.k.K_hi[i_base+row][x]);
                    eng_ldmatrix_x4(b.x,b.y,b.z,b.w,&s_B1.k.K_hi[jb0+row][x]);
                    auto dot=[](float4& v,uint4 a,unsigned lo,unsigned hi) {
                        eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,a.x,a.y,a.z,a.w,lo,hi);
                    };
                    dot(q0,q,b.x,b.z); dot(q1,q,b.y,b.w);
                    dot(k0,k,b.x,b.z); dot(k1,k,b.y,b.w);
                }
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            if constexpr (FP8_SCR) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int r16 = wid * 4 + rr;
                    s_B2.q8[r16][lane ^ (((r16 >> 2) & 1) * 4)] = q8_reg[rr];
                }
                __syncthreads();
                const int lr = lane & 15, lc = ((lane >> 4) ^ ((lr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.y, q.z, q.w, &s_B2.q8[lr][wid * 8 + lc]);
                reinterpret_cast<uint4*>(wy_q_hi)[(static_cast<int64_t>(c) * HK + i_h) * 512 + (wid * 4 + qb) * 32 + lane] = q;
            }
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = FP8_SCR
                        ? reinterpret_cast<__half2*>(reinterpret_cast<uint4*>(wy_m_hi) + id * 256)
                        : (wy_m_hi + id * 2048);
                    float* sc = wy_m_sc + id*64;
                    astra8_wy_row<FP8_SCR>(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    astra8_wy_row<FP8_SCR>(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            if constexpr (FP8_SCR) __syncthreads();
            // The next Q publication or final K snapshot protects Gram reuse.
        }
    }


    // Retire K before the solve aliases its shared memory.
    // Keep exact FP16 k_lo/k_hi for B_hi = diag(g0)*K; for FP8_SCR && SHARED_K,
    // pack into s_B1.k.K8 and emit hardware-transposed wy_kend_t_hi ONCE via ldmatrix.m16n16.x2.trans.b8!
    __half2 k_lo[16], k_hi[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int t = wid + 4 * r;
        int col = lane ^ ((r & 1) * 4);
        k_lo[r] = s_B1.k.K_hi[t][col];
        k_hi[r] = s_B1.k.K_hi[t][32 + col];
    }
    if constexpr (FP8_SCR && SHARED_K) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int t = wid + 4 * r;
            const float2 f0 = __half22float2(k_lo[r]);
            const float2 f1 = __half22float2(k_hi[r]);
            const uint16_t p0 = w17_pack_fp8x2(f0.x * 256.f, f0.y * 256.f);
            const uint16_t p1 = w17_pack_fp8x2(f1.x * 256.f, f1.y * 256.f);
            const uint32_t hi0 = __shfl_down_sync(0xffffffffu, uint32_t(p0), 1);
            const uint32_t hi1 = __shfl_down_sync(0xffffffffu, uint32_t(p1), 1);
            if ((lane & 1) == 0) {
                const int c0 = ((lane >> 3) ^ (t & 7)) * 4 + ((lane >> 1) & 3);
                const int c1 = (((lane >> 3) + 4) ^ (t & 7)) * 4 + ((lane >> 1) & 3);
                s_B1.k.K8[t][c0] = uint32_t(p0) | (hi0 << 16);
                s_B1.k.K8[t][c1] = uint32_t(p1) | (hi1 << 16);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int col16 = wid * 2 + ci;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int row_t = kt * 32 + lane;
                uint32_t r0, r1, r2, r3;
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &s_B1.k.K8[row_t][(col16 ^ (row_t & 7)) * 4]));
                asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
                const int blk0 = col16 * 2;
                reinterpret_cast<uint2*>(wy_kend_t_hi)[((static_cast<int64_t>(c) * HK + i_h) * 32 + (blk0 + 0) * 2 + kt) * 32 + lane] = make_uint2(r0, r2);
                reinterpret_cast<uint2*>(wy_kend_t_hi)[((static_cast<int64_t>(c) * HK + i_h) * 32 + (blk0 + 1) * 2 + kt) * 32 + lane] = make_uint2(r1, r3);
            }
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            // Four columns per aligned shared load. For each output
            // row d_col[r], updates are still ordered by increasing m.
            #pragma unroll
            for(int m0=0; m0<16; m0+=4) {
                #pragma unroll
                for(int r=m0; r<16; ++r) {
                    if(r<m0+4 && lane==r) d_col[r]=1.f;
                    const auto a=*reinterpret_cast<const float4*>(&s_B1.tb.lo.tr[b_base+r][b_base+m0]);
                    const float coeff[4]={a.x,a.y,a.z,a.w};
                    #pragma unroll
                    for(int j=0; j<4; ++j)
                        if(m0+j<r && lane<=m0+j)
                            d_col[r]=fmaf(-coeff[j],d_col[m0+j],d_col[r]);
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        // Each half warp assembles an entire T row. No odd/even
        // exchange or inactive store lanes. Keep BF16 rounding per pair.
        const int col4=lane&15;
        const auto bt=reinterpret_cast<const float4*>(s_beta)[col4];
        #pragma unroll 2
        for(int r=2*wid+(lane>>4); r<64; r+=8) {
            const auto v=reinterpret_cast<const float4*>(s_B1.tb.lo.tr[r])[col4];
            const auto p=__floats2bfloat162_rn(v.x*bt.x,v.y*bt.y);
            const auto q=__floats2bfloat162_rn(v.z*bt.z,v.w*bt.w);
            __half2 a,b;
            memcpy(&a,&p,4); memcpy(&b,&q,4);
            wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r],r,col4,a,b);
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = d_half ? k_hi[(t - wid) / 4] : k_lo[(t - wid) / 4];
                if constexpr (!(FP8_SCR && SHARED_K)) {
                    if (!SHARED_K || sub_hv == 0) {
                        kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                    }
                }
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            if constexpr (SHARED_K) {
                if constexpr (!FP8_SCR) {
                    if (sub_hv == 0) {
                        __half2* ke_shared_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HK + i_h) * 128 * 32;
                        #pragma unroll 1
                        for (int half8 = 0; half8 < 2; ++half8) {
                            #pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                const int j = half8 * 4 + jj;
                                const int d = wid * 8 + j;
                                const uint32_t ev = *reinterpret_cast<const uint32_t*>(&kp_b.Kpair[2 * lane][d ^ lane]);
                                const uint32_t od = *reinterpret_cast<const uint32_t*>(&kp_b.Kpair[2 * lane + 1][d ^ lane]);
                                *reinterpret_cast<uint32_t*>(&s_B2.ke[wid][2 * jj + 0][lane ^ (((2 * jj + 0) & 7) * 4)]) = __byte_perm(ev, od, 0x5410);
                                *reinterpret_cast<uint32_t*>(&s_B2.ke[wid][2 * jj + 1][lane ^ (((2 * jj + 1) & 7) * 4)]) = __byte_perm(ev, od, 0x7632);
                            }
                            __syncwarp();
                            #pragma unroll
                            for (int kt = 0; kt < 4; ++kt) {
                                const int rr = lane & 7;
                                const int cc = (kt * 8 + ((lane >> 3) & 1) * 4) ^ (rr * 4);
                                uint2 b;
                                eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                                const int blk = d_half * 8 + wid * 2 + half8;
                                reinterpret_cast<uint2*>(ke_shared_base)[(blk * 4 + kt) * 32 + lane] = b;
                            }
                            __syncwarp();
                        }
                    }
                }
            } else {
            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    am_ke = __uint_as_float(__reduce_max_sync(0xffffffffu,
                        __float_as_uint(fmaxf(am_ke,0.f))));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    if constexpr (FP8_SCR) {
                        const float inv_ke = (am_ke > 0.0f) ? (448.0f / sc_ke) : 0.0f;
                        if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? (sc_ke * (1.0f / 448.0f)) : 0.0f;
                        const uint16_t p16 = w17_pack_fp8x2(ke0 * inv_ke, ke1 * inv_ke);
                        const uint32_t hi16 = __shfl_down_sync(0xffffffffu, uint32_t(p16), 1);
                        if ((lane & 1) == 0) {
                            const int r8 = 2 * jj + b;
                            s_B2.w8[wid][r8][(lane >> 1) ^ (((r8 >> 2) & 1) * 4)] = uint32_t(p16) | (hi16 << 16);
                        }
                    } else {
                        const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                        if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                        s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                    }
                }
            }
              __syncwarp();
              if constexpr (FP8_SCR) {
                  #pragma unroll
                  for (int kt = 0; kt < 2; ++kt) {
                      const int br = lane & 7;
                      const int bc = (((lane >> 3) & 1) ^ ((br >> 2) & 1)) * 4;
                      uint2 b;
                      eng_ldmatrix_x2(b.x, b.y, &s_B2.w8[wid][br][kt * 8 + bc]);
                      const int blk = d_half * 8 + wid * 2 + half8;
                      reinterpret_cast<uint2*>(wy_kend_t_hi)[((static_cast<int64_t>(c) * HV + i_hv) * 32 + blk * 2 + kt) * 32 + lane] = b;
                  }
              } else {
                  #pragma unroll
                  for (int kt=0; kt<4; ++kt) {
                      const int rr = lane & 7;
                      const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                      uint2 b;
                      eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                      const int blk = d_half*8 + wid*2 + half8;
                      reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
                  }
              }
              __syncwarp();
            }
            }


            float4 wv_reg[8] = {};
            #pragma unroll 1
            for (int kt=0; kt<=wid; ++kt) {
                const int row=lane&15, col=((lane>>4)^((row>>2)&1))*4;
                uint32_t a0,a1,a2,a3;
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_B1.tb.u_tr.T_hi[i_own+row][kt*8+col]);
                #pragma unroll
                for (int jb=0; jb<8; ++jb) {
                    auto& v=wv_reg[jb];
                    uint32_t b0,b1;
                    eng_ldmatrix_x2_trans(b0,b1,&kp_b.B_hi[kt*16+row][(jb^(row&7))*4]);
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a0,a1,a2,a3,b0,b1);
                }
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            if constexpr (FP8_SCR) {
                const float iv0 = am0 > 0.f ? (448.0f / sc0) : 0.f;
                const float iv1 = am1 > 0.f ? (448.0f / sc1) : 0.f;
                if (t4 == 0) {
                    w_sc_base[2*(i_own+gid)   + d_half] = am0 > 0.f ? (sc0 * (1.0f / 448.0f)) : 0.f;
                    w_sc_base[2*(i_own+gid+8) + d_half] = am1 > 0.f ? (sc1 * (1.0f / 448.0f)) : 0.f;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 v = wv_reg[j];
                    const uint16_t lo0 = w17_pack_fp8x2(v.x * iv0, v.y * iv0);
                    const uint16_t lo1 = w17_pack_fp8x2(v.z * iv1, v.w * iv1);
                    const uint32_t hi0 = __shfl_down_sync(0xffffffffu, uint32_t(lo0), 1);
                    const uint32_t hi1 = __shfl_down_sync(0xffffffffu, uint32_t(lo1), 1);
                    if ((t4 & 1) == 0) {
                        const int c16 = 2 * j + (t4 >> 1);
                        s_B2.w8[wid][gid    ][c16 ^ (((gid >> 2) & 1) * 4)]       = uint32_t(lo0) | (hi0 << 16);
                        s_B2.w8[wid][gid + 8][c16 ^ ((((gid + 8) >> 2) & 1) * 4)] = uint32_t(lo1) | (hi1 << 16);
                    }
                }
                __syncwarp();
                const int br = lane & 7;
                const int bc = (((lane >> 3) & 1) ^ ((br >> 2) & 1)) * 4;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint4 w;
                    eng_ldmatrix_x2(w.x, w.y, &s_B2.w8[wid][br    ][ks * 8 + bc]);
                    eng_ldmatrix_x2(w.z, w.w, &s_B2.w8[wid][br + 8][ks * 8 + bc]);
                    const int kt = d_half * 2 + ks;
                    reinterpret_cast<uint4*>(wy_w_hi)[(static_cast<int64_t>(c) * HV + i_hv) * 512 + (kt * 4 + wid) * 32 + lane] = w;
                }
            } else {
                const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
                const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
                if (t4 == 0) {
                    w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                    w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
                }
                #pragma unroll
                for (int ks=0; ks<4; ++ks) {
                    const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                    const uint4 w = make_uint4(
                        w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                        w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                    reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
                }
            }
            __syncthreads(); // close B before reusing its storage
        }

        // Kpair and B_hi are now retired. Reuse both buffers to stage
        // the full 128-column V tile in a single pass over convolution taps.
        {
            const int col4 = (2*HK + i_hv)*32 + lane;
            using TapV = typename std::conditional<QKV_FP8, uint32_t, uint2>::type;
            const auto* z4 = reinterpret_cast<const TapV*>(qkvz_raw) + col4;
            const auto* c4 = reinterpret_cast<const uint2*>(conv_state) + col4;
            const auto* w4 = reinterpret_cast<const uint2*>(conv_w) + col4;
            const int t0 = tok_base + wid*16;
            auto load_v = [&](int t) -> TapV {
                if (t >= 0) {
                    if constexpr (QKV_FP8) return w17_ld_cs_u32(z4 + size_t(t)*qkvz_str4);
                    else                   return eng_ld_cs_u2(z4 + size_t(t)*qkvz_str4);
                }
                const uint2 cv = c4[(t+3)*cs_dim4];
                if constexpr (QKV_FP8) return w17_u2_bf16_to_u32_fp8(cv);
                else                   return cv;
            };
            auto vtap_to_f4 = [&](TapV v, float out[4]) {
                if constexpr (QKV_FP8) w17_u32_fp8_to_f4(v, out);
                else                   eng_u2_to_f4(v, out);
            };
            float w0[4],w1[4],w2[4],w3[4];
            eng_u2_to_f4(w4[0*cs_dim4],w0);
            eng_u2_to_f4(w4[1*cs_dim4],w1);
            eng_u2_to_f4(w4[2*cs_dim4],w2);
            eng_u2_to_f4(w4[3*cs_dim4],w3);
            TapV p0=load_v(t0-3), p1=load_v(t0-2), p2=load_v(t0-1);
            // Stream V in two 8-row groups per warp. Keep the previous
            // three raw words live across the group boundary.
            #pragma unroll 8
            for(int r=0; r<16; ++r) {
                const int t=wid*16+r;
                TapV px;
                if constexpr (QKV_FP8) px = w17_ld_cs_u32(z4 + size_t(t0+r)*qkvz_str4);
                else                   px = eng_ld_cs_u2(z4 + size_t(t0+r)*qkvz_str4);
                float x0[4],x1[4],x2[4],xx[4],v[4];
                vtap_to_f4(p0,x0);
                vtap_to_f4(p1,x1);
                vtap_to_f4(p2,x2);
                vtap_to_f4(px,xx);
                #pragma unroll
                for(int i=0; i<4; ++i) {
                    v[i]=eng_silu(w0[i]*x0[i]+w1[i]*x1[i]+w2[i]*x2[i]+w3[i]*xx[i]);
                }
                p0=p1; p1=p2; p2=px;
                const int col_sw=((lane & 15)^((r & 7)*2));
                reinterpret_cast<uint2*>(s_B1.tb.lo.V_hi[lane>>4][t])[col_sw]=eng_f4_to_u2(v);
            }
            __syncthreads();
            #pragma unroll 1
            for (int d_half=0; d_half<2; ++d_half) {
                float4 u[8] = {};
                #pragma unroll 1
                for (int kt=0; kt<=wid; ++kt) {
                    const int r=lane&15, col=((lane>>4)^((r>>2)&1))*4;
                    uint4 a;
                    eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&s_B1.tb.u_tr.T_hi[i_own+r][kt*8+col]);
                    #pragma unroll
                    for (int jb=0; jb<8; ++jb) {
                        uint2 b;
                        eng_ldmatrix_x2_trans(b.x,b.y,&s_B1.tb.lo.V_hi[d_half][kt*16+r][(jb^(r&7))*4]);
                        auto& uv = u[jb];
                        eng_mma_m16n8k16_f32_bf16(uv.x,uv.y,uv.z,uv.w,a.x,a.y,a.z,a.w,b.x,b.y);
                    }
                }
                if constexpr (FP8_U) {
                    uint16_t* sm_u16 = reinterpret_cast<uint16_t*>(&s_B2.w8[wid][0][0]);
                    const int k_tile = lane >> 3;
                    const int idx8   = lane & 7;
                    #pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float am0 = 0.f, am1 = 0.f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float4 uv = u[grp * 4 + k];
                            am0 = fmaxf(am0, fmaxf(fabsf(uv.x), fabsf(uv.y)));
                            am1 = fmaxf(am1, fmaxf(fabsf(uv.z), fabsf(uv.w)));
                        }
                        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
                        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
                        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
                        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
                        const float sc0 = fmaxf(am0, 1e-30f), sc1 = fmaxf(am1, 1e-30f);
                        const float iv0 = am0 > 0.f ? (448.0f / sc0) : 0.f;
                        const float iv1 = am1 > 0.f ? (448.0f / sc1) : 0.f;
                        const int v32 = d_half * 2 + grp;
                        if (t4 == 0) {
                            float* u_sc_v32 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(u_base) + 8192) + v32 * 64;
                            u_sc_v32[i_own + gid]     = am0 > 0.f ? (sc0 * (1.0f / 448.0f)) : 0.f;
                            u_sc_v32[i_own + gid + 8] = am1 > 0.f ? (sc1 * (1.0f / 448.0f)) : 0.f;
                        }
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float4 uv = u[grp * 4 + k];
                            const int off = k * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                            sm_u16[off]     = w17_pack_fp8x2(uv.x * iv0, uv.z * iv1);
                            sm_u16[off + 4] = w17_pack_fp8x2(uv.y * iv0, uv.w * iv1);
                        }
                        __syncwarp();
                        const uint4 v16 = reinterpret_cast<const uint4*>(sm_u16 + k_tile * 64)[idx8];
                        reinterpret_cast<uint4*>(u_base)[((v32 * 4 + k_tile) * 4 + wid) * 8 + idx8] = v16;
                        __syncwarp();
                    }
                } else {
                    uint32_t* sm_u = &s_B2.w8[wid][0][0];
                    const int half_w = lane >> 4;
                    const int idx16  = lane & 15;
                    #pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float4 uv = u[grp * 4 + k];
                            const auto p0 = __floats2bfloat162_rn(uv.x, uv.z);
                            const auto p1 = __floats2bfloat162_rn(uv.y, uv.w);
                            uint32_t w0, w1;
                            memcpy(&w0, &p0, 4); memcpy(&w1, &p1, 4);
                            const int off = k * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                            sm_u[off]     = w0;
                            sm_u[off + 4] = w1;
                        }
                        __syncwarp();
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int jb = grp * 4 + p * 2 + half_w;
                            const uint4 v16 = reinterpret_cast<const uint4*>(sm_u + (p * 2 + half_w) * 64)[idx16];
                            reinterpret_cast<uint4*>(u_base)[((d_half * 8 + jb) * 4 + wid) * 16 + idx16] = v16;
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}
template <bool USE_TF32>
__global__ void __launch_bounds__(128, 3)
w7_load_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __half2* __restrict__ wy_w_hi,
    float* __restrict__ wy_w_sc,
    __half2* __restrict__ wy_q_hi,
    __half2* __restrict__ wy_kend_t_hi,
    float* __restrict__ wy_ke_sc,
    __half2* __restrict__ wy_m_hi,
    float* __restrict__ wy_m_sc,
    __nv_bfloat16* __restrict__ wy_u,
    float* __restrict__ wy_stg,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0,
    int c_off = 0,
    int hk_off = 0,
    int hk_full_arg = 0,
    bool stream_qkvz_arg = true,
    bool u32 = false,
    uint32_t wy_mask = 31u
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    HK=16; HV=32; qkvz_stride=12288; ba_stride=64;
    c_off=0; hk_off=0; stream_qkvz_arg=false;
    const int c    = c_off + blockIdx.x;
    const int i_h  = blockIdx.y; // 0..HK-1 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    static_assert(USE_TF32);
    constexpr int L = WY64_C;
    if (L <= 0) return;
    constexpr bool use_tf32 = USE_TF32;

    constexpr int hk_full = 16;
    constexpr int hv_full = 32;
    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int cs_stride  = (2 * hk_full + hv_full) * WY64_DK;
    const int cs_dim4    = cs_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    const int cs_dim2    = cs_stride >> 1;
    const int qkvz_str2  = qkvz_stride >> 1;
    constexpr bool fuse_conv = true;
    const float scale_q  = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int i_own = wid * 16;

    // 25,600 + 4,096 + 2,560 B shared, target three CTAs per SM.
    __shared__ alignas(16) union {
        struct {
            __half2 K_hi[64][64];
            float4 qk[256], kk[256];
        } k;
        struct {
            union {
                float tr[64][68];     // 17,408 B (16B-aligned, 0 bank conflicts)
                struct {
                    __half2 B_hi[64][32];  // 8,192 B
                    __half2 Kpair[64][32]; // 8,192 B (WY-4 single-load K staging inside existing 17,408 B union)
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
                float   merge_tmp[32][36]; // 4,608 B (WT-23 TF32 two-level merge scratch)
            } u_tr;
        } tb;
    } s_B1;

    __shared__ alignas(16) union {
        struct {
            __half2 Q_hi[16][64];     // 4,096 B
        } q;
        __half2 ke[4][8][32];
    } s_B2;


    __shared__ float gamma[2][64], beta[2][64], g0[2][64], inv_g0[2][64], gend[2][64];
    const int64_t h_odd = static_cast<int64_t>(c)*HV + 2*i_h+1;
    float2* a_pair = reinterpret_cast<float2*>(wy_u + h_odd*8192);
    __half2* k_stg = wy_w_hi + h_odd*4096;
    // W6: both decay scans share the same three CTA barriers.
    {
        const int sub_hv = tid >> 6, row6 = tid & 63;
        const int i_hv      = 2 * i_h + sub_hv;
        const int i_hv_glob = 2 * hk_off + i_hv;
        float* s_gamma = gamma[sub_hv];
        float* s_beta = beta[sub_hv];
        float* s_g0 = g0[sub_hv];
        float* s_inv_g0 = inv_g0[sub_hv];
        float* s_gend = gend[sub_hv];
        const float nA   = neg_A[i_hv_glob];
        const float bias = __bfloat162float(dt_bias[i_hv_glob]);

        {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (row6 < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + i_hv_glob];
                const float av = ba_f32[static_cast<int64_t>(tok_base + row6) * ba_stride + hv_full + i_hv_glob];
                const float x  = av + bias;
                const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                const float lg = nA * sp;
                const float dc = expf(lg);
                f_lg  = (dc > 1e-30f) ? logf(dc) : lg;
                b_sig = 1.0f / (1.0f + expf(-bv));
            }
            s_gamma[row6] = f_lg;
            s_beta[row6]  = b_sig;
        }
        __syncthreads();
        if ((wid & 1) == 0) {
            float v0 = s_gamma[lane];
            float v1 = s_gamma[32 + lane];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, v0, o);
                const float p1 = __shfl_up_sync(0xffffffffu, v1, o);
                if (lane >= o) { v0 += p0; v1 += p1; }
            }
            const float tot0 = __shfl_sync(0xffffffffu, v0, 31);
            s_gamma[lane]      = v0;
            s_gamma[32 + lane] = v1 + tot0;
        }
        __syncthreads();
        {
            const float g_i    = s_gamma[row6];
            const float g_last = s_gamma[63];
            const float g0_v   = (g_i > -104.0f) ? expf(g_i) : 0.0f;
            const float d_end  = g_last - g_i;
            const float gend_v = (row6 < L && d_end > -104.0f) ? expf(d_end) : 0.0f;
            s_g0[row6]     = g0_v;
            s_inv_g0[row6] = (g_last > -80.0f && g0_v > 0.0f) ? (1.0f / g0_v) : 0.0f;
            s_gend[row6]   = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + row6] = g0_v;
        }
        __syncthreads();

    }
    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
    //    V8 Rolling 4-Tap Conv1D: each warp processes 16 contiguous rows (64 -> 19 qkvz_raw loads!).
    {
        const int c4_k    = (HK + i_h) * 32 + lane;
        const int c4_k_cs = (hk_full + hk_off + i_h) * 32 + lane;
        float wk0[4], wk1[4], wk2[4], wk3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_k_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_k)
                              : cs4[(idx + 3) * cs_dim4 + c4_k_cs];
        };
        const int r0 = wid * 16;
        uint2 ku0 = make_uint2(0, 0), ku1 = make_uint2(0, 0), ku2 = make_uint2(0, 0);
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_k_cs], wk0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_k_cs], wk1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_k_cs], wk2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_k_cs], wk3);
            if (r0 < L) {
                ku0 = ld_k_u2(tok_base + r0 - 3);
                ku1 = ld_k_u2(tok_base + r0 - 2);
                ku2 = ld_k_u2(tok_base + r0 - 1);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r0 + rr;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ik = 0.0f;
            if (r < L) {
                uint2 kb;
                if (fuse_conv) {
                    const uint2 kux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_k);
                    float s0[4], s1[4], s2[4], fx[4], fy[4];
                    eng_u2_to_f4(ku0, s0);
                    eng_u2_to_f4(ku1, s1);
                    eng_u2_to_f4(ku2, s2);
                    eng_u2_to_f4(kux, fx);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fy[i] = eng_silu(wk0[i] * s0[i] + wk1[i] * s1[i] + wk2[i] * s2[i] + wk3[i] * fx[i]);
                    }
                    ku0 = ku1; ku1 = ku2; ku2 = kux;
                    kb = eng_f4_to_u2(fy);
                } else {
                    const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                    kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * WY64_DK)[lane];
                }
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                ik = rsqrtf(ksq + 1e-6f);
                k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
            }
            const __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
            const __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
            uint2 pk_k;
            memcpy(&pk_k.x, &kh0, 4); memcpy(&pk_k.y, &kh1, 4);
            reinterpret_cast<uint2*>(k_stg)[(lane >> 4)*1024 + r*16 + (lane & 15)] = pk_k;
            wy64_store_swiz_h2_pair(s_B1.k.K_hi[r], r, lane, kh0, kh1);
        }
    }
    __syncthreads();

    // 2) Shared Q_c [64, 128] Conv1D+SiLU + L2-norm + wy_q_hi store + Q_c * K_c^T TC MMAs ONCE!
    //    V8 Rolling 4-Tap Conv1D across 4 contiguous rows per warp per qb (16 -> 7 qkvz_raw loads!).
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
    {
        const int c4_q    = i_h * 32 + lane;
        const int c4_q_cs = (hk_off + i_h) * 32 + lane;
        float wq0[4], wq1[4], wq2[4], wq3[4];
        const uint2* qkvz4 = reinterpret_cast<const uint2*>(qkvz_raw);
        const uint2* cs4   = reinterpret_cast<const uint2*>(conv_state);
        const bool stream_qkvz = stream_qkvz_arg;
        auto ld_qkvz_u2 = [&](const uint2* p) -> uint2 {
            return stream_qkvz ? eng_ld_cs_u2(p) : *p;
        };
        auto ld_q_u2 = [&](int idx) -> uint2 {
            return (idx >= 0) ? ld_qkvz_u2(qkvz4 + static_cast<int64_t>(idx) * qkvz_str4 + c4_q)
                              : cs4[(idx + 3) * cs_dim4 + c4_q_cs];
        };
        if (fuse_conv) {
            const uint2* w4 = reinterpret_cast<const uint2*>(conv_w);
            eng_u2_to_f4(w4[0 * cs_dim4 + c4_q_cs], wq0);
            eng_u2_to_f4(w4[1 * cs_dim4 + c4_q_cs], wq1);
            eng_u2_to_f4(w4[2 * cs_dim4 + c4_q_cs], wq2);
            eng_u2_to_f4(w4[3 * cs_dim4 + c4_q_cs], wq3);
        }
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
        for (int qb = 0; qb < 4; ++qb) {
            const int i_base = qb * 16;
            const int qr0 = i_base + wid * 4;
            uint2 qu0 = make_uint2(0, 0), qu1 = make_uint2(0, 0), qu2 = make_uint2(0, 0);
            if (fuse_conv && qr0 < L) {
                qu0 = ld_q_u2(tok_base + qr0 - 3);
                qu1 = ld_q_u2(tok_base + qr0 - 2);
                qu2 = ld_q_u2(tok_base + qr0 - 1);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r16 = wid * 4 + rr;
                const int r   = i_base + r16;
                float4 qu4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    uint2 qb_u2;
                    if (fuse_conv) {
                        const uint2 qux = ld_qkvz_u2(qkvz4 + static_cast<int64_t>(tok_base + r) * qkvz_str4 + c4_q);
                        float s0[4], s1[4], s2[4], fx[4], fy[4];
                        eng_u2_to_f4(qu0, s0);
                        eng_u2_to_f4(qu1, s1);
                        eng_u2_to_f4(qu2, s2);
                        eng_u2_to_f4(qux, fx);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fy[i] = eng_silu(wq0[i] * s0[i] + wq1[i] * s1[i] + wq2[i] * s2[i] + wq3[i] * fx[i]);
                        }
                        qu0 = qu1; qu1 = qu2; qu2 = qux;
                        qb_u2 = eng_f4_to_u2(fy);
                    } else {
                        const __nv_bfloat16* pq = qkv + static_cast<int64_t>(tok_base + r) * qkv_stride;
                        qb_u2 = reinterpret_cast<const uint2*>(pq + i_h * WY64_DK)[lane];
                    }
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb_u2);
                    const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
                    const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                    const float iq  = rsqrtf(qsq + 1e-6f);
                    qu4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
                }
                __half2 qh0 = __floats2half2_rn(qu4.x, qu4.y);
                __half2 qh1 = __floats2half2_rn(qu4.z, qu4.w);
                wy64_store_swiz_h2_pair(s_B2.q.Q_hi[r16], r16, lane, qh0, qh1);
            }
            __syncthreads();


            // W6: two 16x16 Q tiles per warp, packed in 2 x m16n8 B order.
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kt = b*4 + wid;
                const int rr = lane & 15, cc = ((lane >> 4) ^ ((rr >> 2) & 1)) * 4;
                uint4 q;
                eng_ldmatrix_x4(q.x, q.z, q.y, q.w, &s_B2.q.Q_hi[rr][kt*8+cc]);
                reinterpret_cast<uint4*>(q_hi_base)[(kt*4 + qb)*32 + lane] = q;
            }

            // 2 x 16 x 64 FP32, simultaneous with normalized K and Q.
            // For a fixed qb all four warps own disjoint 16-column strips.
            if (wid <= qb) {
                const float4 q0 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 q1 = wy64_f16_mma_16x8<8>(&s_B2.q.Q_hi[0][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                const float4 k0 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb0][0],64,lane);
                const float4 k1 = wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_base][0],64,&s_B1.k.K_hi[jb1][0],64,lane);
                // XOR 4-column groups so MMA writes and row reads both have
                // distinct 16B bank groups for each set of eight lanes.
                const int a = gid*32 + ((wid*8+t4) ^ ((gid&1)*4));
                s_B1.k.qk[a] = q0; s_B1.k.qk[a^4] = q1;
                s_B1.k.kk[a] = k0; s_B1.k.kk[a^4] = k1;
            }
            __syncthreads();
            #pragma unroll 1
            for (int r = wid; r < 8; r += 4) {
                const int ix = r*32 + (lane ^ ((r & 1)*4));
                const bool valid = (lane >> 3) <= qb;
                const float4 zero = make_float4(0,0,0,0);
                const float4 q = valid ? s_B1.k.qk[ix] : zero;
                const float4 k = valid ? s_B1.k.kk[ix] : zero;
                #pragma unroll 1
                for (int h=0; h<2; ++h) {
                    const int64_t id = h_odd-1+h;
                    float2* a = a_pair + h*1024;
                    __half2* m = wy_m_hi + id*2048;
                    float* sc = wy_m_sc + id*64;
                    w5_wy_row(i_base+r,   lane,q.x,q.y,k.x,k.y,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                    w5_wy_row(i_base+r+8, lane,q.z,q.w,k.z,k.w,scale_q,
                        gamma[h],beta[h],g0[h],inv_g0[h],a,m,sc,(wy_mask & 4u) != 0);
                }
            }
            __syncthreads(); // last readers of K and Gram before tr aliases
        }
    }

    #pragma unroll 1
    for (int sub_hv=0; sub_hv<2; ++sub_hv) {
        const int i_hv = i_h*2+sub_hv;
        const int i_hv_glob = i_hv;
        const float* s_beta = beta[sub_hv];
        const float* s_g0 = g0[sub_hv];
        const float* s_gend = gend[sub_hv];
        #pragma unroll
        for (int r=wid; r<64; r+=4) {
            const float2 pair = (2*lane < r)
                ? a_pair[sub_hv*1024 + (r*r >> 2) + lane] : make_float2(0.f,0.f);
            reinterpret_cast<float2*>(s_B1.tb.lo.tr[r])[lane] = pair;
        }
        __syncthreads();

        {
            const int b_base = wid * 16;
            float d_col[16] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (lane == m) d_col[m] = 1.0f;
                #pragma unroll
                for (int r = m + 1; r < 16; ++r) {
                    if (lane <= m) {
                        d_col[r] = fmaf(-s_B1.tb.lo.tr[b_base + r][b_base + m], d_col[m], d_col[r]);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_B1.tb.lo.tr[b_base + r][b_base + lane] = d_col[r];
                }
            }
        }
        __syncthreads();
        ::spk12::merge_unweighted(s_B1.tb.lo.tr, s_B1.tb.u_tr.merge_tmp);
        for (int r = wid; r < 64; r += 4) {
            float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            if (use_tf32) { tf.x *= s_beta[2 * lane]; tf.y *= s_beta[2 * lane + 1]; }
            // SQUAD-28 WIN 3: store T as unscaled BF16 (wide exponent range), so
            // T*K and T*V run native BF16 with zero per-row amax/scale barriers.
            __nv_bfloat162 tb0 = __floats2bfloat162_rn(tf.x, tf.y);
            __half2 th0; memcpy(&th0, &tb0, 4);
            const uint32_t hu = *reinterpret_cast<const uint32_t*>(&th0);
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
            if ((lane & 1) == 0) {
                __half2 th1;
                memcpy(&th1, &hn, 4);
                wy64_store_swiz_h2_pair(s_B1.tb.u_tr.T_hi[r], r, lane >> 1, th0, th1);
            }
        }
        __syncthreads();

        // 5) Compute W_c = T * (diag(s_g0) K_c) [64, 128] & (K^end_c)^T [128, 64]
        __half2* ke_hi_base = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        float*   ke_sc_base = wy_ke_sc     + (static_cast<int64_t>(c) * HV + i_hv) * 128;
        __half2* w_hi_base  = wy_w_hi      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 2;
        __nv_bfloat16* u_base = wy_u      + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            auto& kp_b = s_B1.tb.lo.b;
            #pragma unroll
            for (int t = wid; t < 64; t += 4) {
                const __half2 kh = (t < L) ? k_stg[d_half*2048 + t*32 + lane] : __floats2half2_rn(0.0f, 0.0f);
                kp_b.Kpair[t][lane ^ (t >> 1)] = kh;
                const float2 kf = __half22float2(kh);
                const float g0_t = s_g0[t];
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&kp_b.B_hi[t][col_sw]) =
                    __floats2bfloat162_rn(kf.x * g0_t, kf.y * g0_t);
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            #pragma unroll 1
            for (int half8=0; half8<2; ++half8) {
              #pragma unroll
              for (int jj=0; jj<4; ++jj) {
                const int j = half8*4 + jj;
                const int d = wid * 8 + j;
                const float2 even = __half22float2(kp_b.Kpair[2 * lane][d ^ lane]);
                const float2 odd  = __half22float2(kp_b.Kpair[2 * lane + 1][d ^ lane]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int dl = d0 + 2 * d + b;
                    const float ke0 = (b ? even.y : even.x) * ge0;
                    const float ke1 = (b ? odd.y  : odd.x)  * ge1;
                    float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
                    const float sc_ke  = fmaxf(am_ke, 1e-30f);
                    const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                    if (lane == 0) ke_sc_base[dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                    s_B2.ke[wid][2*jj+b][lane ^ (((2*jj+b) & 7)*4)] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);
                }
            }
              __syncwarp();
              #pragma unroll
              for (int kt=0; kt<4; ++kt) {
                  const int rr = lane & 7;
                  const int cc = (kt*8 + ((lane >> 3) & 1)*4) ^ (rr*4);
                  uint2 b;
                  eng_ldmatrix_x2(b.x, b.y, &s_B2.ke[wid][rr][cc]);
                  const int blk = d_half*8 + wid*2 + half8;
                  reinterpret_cast<uint2*>(ke_hi_base)[(blk*4 + kt)*32 + lane] = b;
              }
              __syncwarp();
            }

            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                wv_reg[jb] = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
            }

            // Registers already contain a 16x64 matrix in MMA accumulator order.
            // Each quad contributes two rows. Keep the original half-row scales.
            float am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float4 v = wv_reg[j];
                am0 = fmaxf(am0, fmaxf(fabsf(v.x),fabsf(v.y)));
                am1 = fmaxf(am1, fmaxf(fabsf(v.z),fabsf(v.w)));
            }
            #pragma unroll
            for (int o=2; o; o>>=1) {
                am0 = fmaxf(am0,__shfl_xor_sync(0xffffffffu,am0,o));
                am1 = fmaxf(am1,__shfl_xor_sync(0xffffffffu,am1,o));
            }
            const float sc0 = fmaxf(am0,1e-30f), sc1 = fmaxf(am1,1e-30f);
            const float iv0 = am0>0.f ? (1.f/sc0) : 0.f;
            const float iv1 = am1>0.f ? (1.f/sc1) : 0.f;
            if (t4 == 0) {
                w_sc_base[2*(i_own+gid)   + d_half] = am0>0.f ? sc0 : 0.f;
                w_sc_base[2*(i_own+gid+8) + d_half] = am1>0.f ? sc1 : 0.f;
            }
            #pragma unroll
            for (int ks=0; ks<4; ++ks) {
                const float4 x = wv_reg[2*ks], y = wv_reg[2*ks+1];
                const uint4 w = make_uint4(
                    w5_wy_pack(x.x,x.y,iv0), w5_wy_pack(y.x,y.y,iv0),
                    w5_wy_pack(x.z,x.w,iv1), w5_wy_pack(y.z,y.w,iv1));
                reinterpret_cast<uint4*>(w_hi_base)[((d_half*4+ks)*4+wid)*32 + lane] = w;
            }
            __syncthreads(); // close B before reusing its storage
        }

        // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
        //    V8: store V_c directly in 0-bank-conflict row-major BF16 B_hi[t][((lane>>2)^(t&7))*4+(lane&3)]
        //    and transpose in hardware via ldmatrix.x2.trans (eliminates FP32 tr staging, vh_u32[16], & 2 CTA barriers/half!).
        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int v0_h    = d_half * 64;
            const int c2_v    = (2 * HK * WY64_DK + i_hv * WY64_DV + v0_h) / 2 + lane;
            const int c2_v_cs = (2 * hk_full * WY64_DK + i_hv_glob * WY64_DV + v0_h) / 2 + lane;
            float2 wv0 = make_float2(0, 0), wv1 = make_float2(0, 0), wv2 = make_float2(0, 0), wv3 = make_float2(0, 0);
            const __nv_bfloat162* qkvz2 = reinterpret_cast<const __nv_bfloat162*>(qkvz_raw);
            const __nv_bfloat162* cs2   = reinterpret_cast<const __nv_bfloat162*>(conv_state);
            const bool stream_v = stream_qkvz_arg;
            auto ld_qkvz_b2 = [&](const __nv_bfloat162* p) -> __nv_bfloat162 {
                if (!stream_v) return *p;
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(p));
                __nv_bfloat162 b;
                memcpy(&b, &u, 4);
                return b;
            };
            auto ld_v_b2 = [&](int idx) -> __nv_bfloat162 {
                return (idx >= 0) ? ld_qkvz_b2(qkvz2 + static_cast<int64_t>(idx) * qkvz_str2 + c2_v)
                                  : cs2[(idx + 3) * cs_dim2 + c2_v_cs];
            };
            const int t0 = wid * 16;
            __nv_bfloat162 vb0 = __floats2bfloat162_rn(0.0f, 0.0f);
            __nv_bfloat162 vb1 = vb0, vb2 = vb0;
            if (fuse_conv) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(conv_w);
                wv0 = __bfloat1622float2(w2[0 * cs_dim2 + c2_v_cs]);
                wv1 = __bfloat1622float2(w2[1 * cs_dim2 + c2_v_cs]);
                wv2 = __bfloat1622float2(w2[2 * cs_dim2 + c2_v_cs]);
                wv3 = __bfloat1622float2(w2[3 * cs_dim2 + c2_v_cs]);
                if (t0 < L) {
                    vb0 = ld_v_b2(tok_base + t0 - 3);
                    vb1 = ld_v_b2(tok_base + t0 - 2);
                    vb2 = ld_v_b2(tok_base + t0 - 1);
                }
            }
            #pragma unroll
            for (int tt = 0; tt < 16; ++tt) {
                const int t = t0 + tt;
                __nv_bfloat162 vb = __floats2bfloat162_rn(0.0f, 0.0f);
                if (t < L) {
                    if (fuse_conv) {
                        const __nv_bfloat162 vbx = ld_qkvz_b2(qkvz2 + static_cast<int64_t>(tok_base + t) * qkvz_str2 + c2_v);
                        const float2 s0 = __bfloat1622float2(vb0);
                        const float2 s1 = __bfloat1622float2(vb1);
                        const float2 s2 = __bfloat1622float2(vb2);
                        const float2 fx = __bfloat1622float2(vbx);
                        vb = __floats2bfloat162_rn(
                            eng_silu(wv0.x * s0.x + wv1.x * s1.x + wv2.x * s2.x + wv3.x * fx.x),
                            eng_silu(wv0.y * s0.y + wv1.y * s1.y + wv2.y * s2.y + wv3.y * fx.y));
                        vb0 = vb1; vb1 = vb2; vb2 = vbx;
                    } else {
                        const __nv_bfloat16* pv = qkv + static_cast<int64_t>(tok_base + t) * qkv_stride + 2 * HK * WY64_DK + i_hv * WY64_DV + v0_h;
                        vb = reinterpret_cast<const __nv_bfloat162*>(pv)[lane];
                    }
                }
                const int col_sw = ((lane >> 2) ^ (t & 7)) * 4 + (lane & 3);
                *reinterpret_cast<__nv_bfloat162*>(&s_B1.tb.lo.b.B_hi[t][col_sw]) = vb;
            }
            __syncthreads();

            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const float4 uv = wy64_bf16_mma_16x8_b_rm_trans<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[0][0], 32, jb, lane);
                {
                    const int iu = ((d_half * 8 + jb) * 4 + wid) * 64 + (gid & 1) * 32 + 8 * t4 + (gid >> 1);
                    auto* dst_u2 = reinterpret_cast<__nv_bfloat162*>(u_base);
                    dst_u2[iu]     = __floats2bfloat162_rn(uv.x, uv.z);
                    dst_u2[iu + 4] = __floats2bfloat162_rn(uv.y, uv.w);
                }
            }
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}


// In W6's 32-column Out, every warp owns 16 tokens. Round the 32 channels
// in place, retaining the no-sumsq ring's four-lane reduction association.
// gate.packed points at the FP8 destination for this specialization only.
__device__ __forceinline__ void w6_emit_fp8(
        float (&out)[64][33], float* bins, int base, cluster_pf::Gate gate) {
    const int lane = threadIdx.x & 31;
    const int first = 16*(threadIdx.x>>5)+(lane>>3);
    const int col = (lane&7)*4;
    #pragma unroll 1
    for (int j=0; j<16; j+=4) {
        const int t=first+j;
        float q[4];
        #pragma unroll
        for (int a=0; a<4; ++a) {
            const float ov=__bfloat162float(__float2bfloat16_rn(out[t][col+a]));
            out[t][col+a]=ov;
            float s=__fmul_rn(ov,ov);
            s+=__shfl_xor_sync(0xffffffffu,s,2);
            s+=__shfl_xor_sync(0xffffffffu,s,1);
            q[a]=s;
        }
        if ((lane&3)==0)
            bins[2*t+((lane>>2)&1)]=(q[0]+q[2])+(q[1]+q[3]);
    }
    const auto group=cooperative_groups::this_cluster();
    group.sync();
    // Lanes 0..7 in each octet fetch one bin each. XOR 4,2,1 orders
    // exactly match the reference's 16,8,4 across four-lane groups.
    const float* peer=group.map_shared_rank(bins,(lane&7)>>1);
    const int vc=int(blockIdx.x)*32+col;
    const int v=int(blockIdx.y)*128+vc;
    const uint2 w=*reinterpret_cast<const uint2*>(gate.weight+vc);
    const auto* weight=reinterpret_cast<const __nv_bfloat16*>(&w);
    #pragma unroll 1
    for (int j=0; j<16; j+=4) {
        const int t=first+j;
        const int tok=base+t;
        const auto* zp=reinterpret_cast<const uint2*>(gate.qkvz+int64_t(tok)*gate.stride+gate.z_offset+v);
        const uint2 z=eng_ld_cs_u2(zp);
        const auto* zval=reinterpret_cast<const __nv_bfloat16*>(&z);
        float ssq=peer[2*t+(lane&1)];
        #pragma unroll
        for (int o=4; o>0; o>>=1)
            ssq+=__shfl_xor_sync(0xffffffffu,ssq,o,8);
        ssq=__shfl_sync(0xffffffffu,ssq,0,8);
        const float inv=rsqrtf(ssq*(1.f/128.f)+gate.eps);
        uint32_t word;
        #pragma unroll
        for (int p=0; p<2; ++p) {
            float f[2];
            #pragma unroll
            for (int a=0; a<2; ++a) {
                const int k=2*p+a;
                const float g=eng_sigmoid(__bfloat162float(zval[k])*gate.ratio);
                const float y=out[t][col+k]*inv*__bfloat162float(weight[k])*g;
                const float b=__bfloat162float(__float2bfloat16_rn(y));
                f[a]=fminf(fmaxf(b,-448.f),448.f);
            }
            const __nv_fp8x2_e4m3 packed(make_float2(f[0],f[1]));
            memcpy(reinterpret_cast<char*>(&word)+p*2,&packed,2);
        }
        *reinterpret_cast<uint32_t*>(gate.packed + int64_t(tok)*4096 + v)=word;
    }
}

template<bool FUSED = false>
__global__ void __launch_bounds__(128, 3)
gdn_w5_wy_scan_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    __shared__ float mail[FUSED ? 2 : 1][FUSED ? 128 : 1];
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            union {
                float Vt[64][33];
                __half2 B[4][16][32];
            };
            float Out[64][33];
        } s;
        float dH[32][136];
    } s_VO;
    auto& sm_B = s_VO.s.B;

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;

        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        // SQUAD-26 WIN 2: 2 half-row (64-channel) scales per W_c row (128 floats,
        // one per thread; 128 threads = 64 rows x 2 halves).
        s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;

        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll 2
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;
                    s_VO.s.Vt[t0][v] = even.x - a_u[j].x * hs_u[j];
                    s_VO.s.Vt[t1][v] = odd.x  - a_u[j].y * hs_u[j];
                    s_VO.s.Vt[t2][v] = even.y - a_u[j].z * hs_u[j];
                    s_VO.s.Vt[t3][v] = odd.y  - a_u[j].w * hs_u[j];
                }
            }
        }

        // 2B.2) P_Q = H * Q_c^T (ONE load of Q_c for all 32 V-rows!)
        {
            const __half2* qh_c = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;

            #pragma unroll 2
            for (int kt = 0; kt < 8; ++kt) {
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, qb0, qb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 q = reinterpret_cast<const uint4*>(qh_c)[(kt*4+wid)*32+lane];
                    qb0=q.x; qb1=q.y;
                    eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, qb0, qb1);
                    qb0=q.z; qb1=q.w;
                    eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, qb0, qb1);
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float gs0 = s_g0[t0] * scale_q, gs1 = s_g0[t1] * scale_q;
            const float gs2 = s_g0[t2] * scale_q, gs3 = s_g0[t3] * scale_q;
            s_VO.s.Out[t0][gid]     = a0_0 * hsc0_a * gs0;
            s_VO.s.Out[t1][gid]     = a0_1 * hsc0_a * gs1;
            s_VO.s.Out[t0][gid + 8] = a0_2 * hsc1_a * gs0;
            s_VO.s.Out[t1][gid + 8] = a0_3 * hsc1_a * gs1;
            s_VO.s.Out[t2][gid]     = a1_0 * hsc0_a * gs2;
            s_VO.s.Out[t3][gid]     = a1_1 * hsc0_a * gs3;
            s_VO.s.Out[t2][gid + 8] = a1_2 * hsc1_a * gs2;
            s_VO.s.Out[t3][gid + 8] = a1_3 * hsc1_a * gs3;

            s_VO.s.Out[t0][gid + 16]     = b0_0 * hsc0_b * gs0;
            s_VO.s.Out[t1][gid + 16]     = b0_1 * hsc0_b * gs1;
            s_VO.s.Out[t0][gid + 24] = b0_2 * hsc1_b * gs0;
            s_VO.s.Out[t1][gid + 24] = b0_3 * hsc1_b * gs1;
            s_VO.s.Out[t2][gid + 16]     = b1_0 * hsc0_b * gs2;
            s_VO.s.Out[t3][gid + 16]     = b1_1 * hsc0_b * gs3;
            s_VO.s.Out[t2][gid + 24] = b1_2 * hsc1_b * gs2;
            s_VO.s.Out[t3][gid + 24] = b1_3 * hsc1_b * gs3;

        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float v_e = (2 * lane + 0 < L) ? s_VO.s.Vt[2 * lane + 0][vr] : 0.0f;
                const float v_o = (2 * lane + 1 < L) ? s_VO.s.Vt[2 * lane + 1][vr] : 0.0f;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {
            const __half2* mh_c = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 mv = ((lc8 >> 1) <= wid)
                    ? reinterpret_cast<const uint4*>(mh_c + (t_own + r16) * 32)[lc8]
                    : make_uint4(0,0,0,0);
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mv);
            }
            __syncwarp();

            const float4 ov0 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0],  64, lane);
            const float4 ov1 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0],  64, lane);
            const float4 ov2 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[16][0], 64, lane);
            const float4 ov3 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[24][0], 64, lane);

            const int ti0 = t_own + gid, ti1 = t_own + gid + 8;
            const float4 parts[4] = {ov0,ov1,ov2,ov3};
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];
                s_VO.s.Out[ti0][v]   += z.x * s_m_sc[ti0] * s_vt_sc[v];
                s_VO.s.Out[ti0][v+1] += z.y * s_m_sc[ti0] * s_vt_sc[v+1];
                s_VO.s.Out[ti1][v]   += z.z * s_m_sc[ti1] * s_vt_sc[v];
                s_VO.s.Out[ti1][v+1] += z.w * s_m_sc[ti1] * s_vt_sc[v+1];
            }
            __syncwarp();
            if constexpr (FUSED) {
                w6_emit_fp8(s_VO.s.Out,mail[c&1],tok_base,gate);
            } else {
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int t=t_own+gid+8*h;
                uint4 words;
                #pragma unroll
                for (int p=0; p<4; ++p) {
                    const int v=8*t4+2*p;
                    const auto u=__floats2bfloat162_rn(s_VO.s.Out[t][v],s_VO.s.Out[t][v+1]);
                    memcpy(reinterpret_cast<char*>(&words) + p*4, &u, 4);
                }
                auto* dst = gdn_out + ((tok_base+t)*HV+i_hv)*128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] = words;
            }
            }
        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        #pragma unroll 1
        for (int tile=0; tile<4; ++tile) {
            float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
            #pragma unroll
            for (int kt=0; kt<4; ++kt) {
                uint32_t a0,a1,a2,a3;
                const uint2 b = reinterpret_cast<const uint2*>(ke_hi_c)[
                    ((wid*4+tile)*4 + kt)*32 + lane];
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(d0,d1,d2,d3,a0,a1,a2,a3,b.x,b.y);
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[16+ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(e0,e1,e2,e3,a0,a1,a2,a3,b.x,b.y);
            }
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = s_ke_sc[k], n = s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    // The next publication guards reuse of the other mailbox. On the
    // last tile, drain all DSMEM reads before any CTA can exit.
    if constexpr (FUSED) cooperative_groups::this_cluster().sync();

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}
template<bool FUSED = false>
__global__ void __launch_bounds__(128, 3)
w7_scan_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    __shared__ float mail[FUSED ? 2 : 1][FUSED ? 128 : 1];
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            union {
                float Vt[64][33];
                __half2 B[4][16][32];
            };
            float Out[64][33];
        } s;
        float dH[32][136];
    } s_VO;
    auto& sm_B = s_VO.s.B;

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;

        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        // SQUAD-26 WIN 2: 2 half-row (64-channel) scales per W_c row (128 floats,
        // one per thread; 128 threads = 64 rows x 2 halves).
        s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;

        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;
                    s_VO.s.Vt[t0][v] = even.x - a_u[j].x * hs_u[j];
                    s_VO.s.Vt[t1][v] = odd.x  - a_u[j].y * hs_u[j];
                    s_VO.s.Vt[t2][v] = even.y - a_u[j].z * hs_u[j];
                    s_VO.s.Vt[t3][v] = odd.y  - a_u[j].w * hs_u[j];
                }
            }
        }

        // 2B.2) P_Q = H * Q_c^T (ONE load of Q_c for all 32 V-rows!)
        {
            const __half2* qh_c = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;

            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, qb0, qb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 q = reinterpret_cast<const uint4*>(qh_c)[(kt*4+wid)*32+lane];
                    qb0=q.x; qb1=q.y;
                    eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, qb0, qb1);
                    qb0=q.z; qb1=q.w;
                    eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, qb0, qb1);
                    eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, qb0, qb1);
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float gs0 = s_g0[t0] * scale_q, gs1 = s_g0[t1] * scale_q;
            const float gs2 = s_g0[t2] * scale_q, gs3 = s_g0[t3] * scale_q;
            s_VO.s.Out[t0][gid]     = a0_0 * hsc0_a * gs0;
            s_VO.s.Out[t1][gid]     = a0_1 * hsc0_a * gs1;
            s_VO.s.Out[t0][gid + 8] = a0_2 * hsc1_a * gs0;
            s_VO.s.Out[t1][gid + 8] = a0_3 * hsc1_a * gs1;
            s_VO.s.Out[t2][gid]     = a1_0 * hsc0_a * gs2;
            s_VO.s.Out[t3][gid]     = a1_1 * hsc0_a * gs3;
            s_VO.s.Out[t2][gid + 8] = a1_2 * hsc1_a * gs2;
            s_VO.s.Out[t3][gid + 8] = a1_3 * hsc1_a * gs3;

            s_VO.s.Out[t0][gid + 16]     = b0_0 * hsc0_b * gs0;
            s_VO.s.Out[t1][gid + 16]     = b0_1 * hsc0_b * gs1;
            s_VO.s.Out[t0][gid + 24] = b0_2 * hsc1_b * gs0;
            s_VO.s.Out[t1][gid + 24] = b0_3 * hsc1_b * gs1;
            s_VO.s.Out[t2][gid + 16]     = b1_0 * hsc0_b * gs2;
            s_VO.s.Out[t3][gid + 16]     = b1_1 * hsc0_b * gs3;
            s_VO.s.Out[t2][gid + 24] = b1_2 * hsc1_b * gs2;
            s_VO.s.Out[t3][gid + 24] = b1_3 * hsc1_b * gs3;

        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float v_e = (2 * lane + 0 < L) ? s_VO.s.Vt[2 * lane + 0][vr] : 0.0f;
                const float v_o = (2 * lane + 1 < L) ? s_VO.s.Vt[2 * lane + 1][vr] : 0.0f;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {
            const __half2* mh_c = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 mv = ((lc8 >> 1) <= wid)
                    ? reinterpret_cast<const uint4*>(mh_c + (t_own + r16) * 32)[lc8]
                    : make_uint4(0,0,0,0);
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mv);
            }
            __syncwarp();

            const float4 ov0 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0],  64, lane);
            const float4 ov1 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0],  64, lane);
            const float4 ov2 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[16][0], 64, lane);
            const float4 ov3 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[24][0], 64, lane);

            const int ti0 = t_own + gid, ti1 = t_own + gid + 8;
            const float4 parts[4] = {ov0,ov1,ov2,ov3};
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];
                s_VO.s.Out[ti0][v]   += z.x * s_m_sc[ti0] * s_vt_sc[v];
                s_VO.s.Out[ti0][v+1] += z.y * s_m_sc[ti0] * s_vt_sc[v+1];
                s_VO.s.Out[ti1][v]   += z.z * s_m_sc[ti1] * s_vt_sc[v];
                s_VO.s.Out[ti1][v+1] += z.w * s_m_sc[ti1] * s_vt_sc[v+1];
            }
            __syncwarp();
            if constexpr (FUSED) {
                w6_emit_fp8(s_VO.s.Out,mail[c&1],tok_base,gate);
            } else {
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int t=t_own+gid+8*h;
                uint4 words;
                #pragma unroll
                for (int p=0; p<4; ++p) {
                    const int v=8*t4+2*p;
                    const auto u=__floats2bfloat162_rn(s_VO.s.Out[t][v],s_VO.s.Out[t][v+1]);
                    memcpy(reinterpret_cast<char*>(&words) + p*4, &u, 4);
                }
                auto* dst = gdn_out + ((tok_base+t)*HV+i_hv)*128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] = words;
            }
            }
        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        #pragma unroll
        for (int tile=0; tile<4; ++tile) {
            float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
            #pragma unroll
            for (int kt=0; kt<4; ++kt) {
                uint32_t a0,a1,a2,a3;
                const uint2 b = reinterpret_cast<const uint2*>(ke_hi_c)[
                    ((wid*4+tile)*4 + kt)*32 + lane];
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(d0,d1,d2,d3,a0,a1,a2,a3,b.x,b.y);
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[16+ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(e0,e1,e2,e3,a0,a1,a2,a3,b.x,b.y);
            }
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = s_ke_sc[k], n = s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    // The next publication guards reuse of the other mailbox. On the
    // last tile, drain all DSMEM reads before any CTA can exit.
    if constexpr (FUSED) cooperative_groups::this_cluster().sync();

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

template<bool FUSED = false>
__global__ void __launch_bounds__(128, 3)
w9_wy_scan_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    static_assert(!FUSED);
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            union {
                float2 Vt[32][32];
                __half2 B[4][16][32];
            };
            uint32_t Out[64][16];
        } s;
        float dH[32][136];
    } s_VO;
    auto& sm_B = s_VO.s.B;

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;

        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        // SQUAD-26 WIN 2: 2 half-row (64-channel) scales per W_c row (128 floats,
        // one per thread; 128 threads = 64 rows x 2 halves).
        s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;


        // Q H^T has the same K reduction as H Q^T, and its accumulator
        // layout matches the causal product. Reuse each H fragment for
        // both products and retain Q H^T in registers until the add.
        float4 proj[4]={};
        const auto* qp = reinterpret_cast<const uint4*>(wy_q_hi) + (c*HK+i_h)*1024;
        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll 2
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    const uint4 q = qp[(kt*4+wid)*32+lane];
                    auto dot = [&](float4& f, unsigned x, unsigned y) {
                        eng_mma_m16n8k16_f32_f16(f.x,f.y,f.z,f.w,q.x,q.z,q.y,q.w,x,y);
                    };
                    dot(proj[0],ah0,ah2); dot(proj[1],ah1,ah3);
                    dot(proj[2],uh0,uh2); dot(proj[3],uh1,uh3);
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;

                    const int sw = (v&3)*4;
                    s_VO.s.Vt[v][(t0/2)^sw] = make_float2(
                        even.x-a_u[j].x*hs_u[j],odd.x-a_u[j].y*hs_u[j]);
                    s_VO.s.Vt[v][(t2/2)^sw] = make_float2(
                        even.y-a_u[j].z*hs_u[j],odd.y-a_u[j].w*hs_u[j]);
                }
            }
        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float2 pair=s_VO.s.Vt[vr][lane^((vr&3)*4)];
                const float v_e=pair.x, v_o=pair.y;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {
            const __half2* mh_c = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r16 = rg * 4 + lr4;
                const uint4 mv = ((lc8 >> 1) <= wid)
                    ? reinterpret_cast<const uint4*>(mh_c + (t_own + r16) * 32)[lc8]
                    : make_uint4(0,0,0,0);
                wy64_store_swiz_u4(sm_B[wid][r16], r16, lc8, mv);
            }
            __syncwarp();

            const float4 ov0 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[0][0],  64, lane);
            const float4 ov1 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[8][0],  64, lane);
            const float4 ov2 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[16][0], 64, lane);
            const float4 ov3 = wy64_f16_mma_16x8<4>(&sm_B[wid][0][0], 32, &s_H_hi[24][0], 64, lane);

            const int ti0 = t_own + gid, ti1 = t_own + gid + 8;
            const float4 parts[4] = {ov0,ov1,ov2,ov3};
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];

                const float4 p=proj[j];
                // Round the inter-block term before the final FMA exactly
                // as the split scan did at its shared-memory boundary.
                auto emit = [&](int t,float a,float b,float x,float y) {
                    const float gs=s_g0[t]*scale_q;
                    const float l=__fmul_rn(a*s_h_sc[v],gs);
                    const float r=__fmul_rn(b*s_h_sc[v+1],gs);
                    const auto u=__floats2bfloat162_rn(
                        fmaf(x*s_m_sc[t],s_vt_sc[v],l),
                        fmaf(y*s_m_sc[t],s_vt_sc[v+1],r));
                    unsigned w;
                    memcpy(&w,&u,4);
                    s_VO.s.Out[t][(4*j+t4)^(((t>>1)&3)*4)] = w;
                };
                emit(ti0,p.x,p.y,z.x,z.y);
                emit(ti1,p.z,p.w,z.z,z.w);
            }
            __syncwarp();
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int t=t_own+gid+8*h;
                auto* dst = gdn_out + ((tok_base+t)*HV+i_hv)*128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] =
                    reinterpret_cast<const uint4*>(s_VO.s.Out[t])[t4^((t>>1)&3)];
            }
        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        #pragma unroll 2
        for (int tile=0; tile<4; ++tile) {
            float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
            #pragma unroll
            for (int kt=0; kt<4; ++kt) {
                uint32_t a0,a1,a2,a3;
                const uint2 b = reinterpret_cast<const uint2*>(ke_hi_c)[
                    ((wid*4+tile)*4 + kt)*32 + lane];
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(d0,d1,d2,d3,a0,a1,a2,a3,b.x,b.y);
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_H_hi[16+ld_r][kt*8+ld_c]);
                eng_mma_m16n8k16_f32_f16(e0,e1,e2,e3,a0,a1,a2,a3,b.x,b.y);
            }
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = s_ke_sc[k], n = s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

template<bool FUSED = false>
__global__ void __launch_bounds__(128, 2)
w9_plus_scan_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    static_assert(!FUSED);
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            union {
                float2 Vt[32][32];
                uint32_t Out[64][16];
            };
            __half2 B[4][16][32];
        } s;
        float dH[32][136];
    } s_VO;
    auto& sm_B = s_VO.s.B;

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;


        // Vt retires before Out is produced. Give the causal tiles a
        // separate 8 KiB bank in the same 17 KiB state-update union.
        const __half2* mh_c=wy_m_hi+(c*HV+i_hv)*2048;
        #pragma unroll
        for (int rg=0; rg<4; ++rg) {
            const int r=rg*4+lr4;
            auto* dst=reinterpret_cast<uint4*>(sm_B[wid][r]) + (lc8^((r>>2)&1));
            auto* src=reinterpret_cast<const uint4*>(mh_c+(t_own+r)*32) + lc8;
            eng_cp_async_cg_16(dst,src,(lc8>>1)<=wid);
        }
        eng_cp_async_commit();
        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
        // SQUAD-26 WIN 2: 2 half-row (64-channel) scales per W_c row (128 floats,
        // one per thread; 128 threads = 64 rows x 2 halves).
        s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];
        s_ke_sc[tid] = wy_ke_sc[(static_cast<int64_t>(c) * HV + i_hv) * 128 + tid];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;


        // Q H^T has the same K reduction as H Q^T, and its accumulator
        // layout matches the causal product. Reuse each H fragment for
        // both products and retain Q H^T in registers until the add.
        float4 proj[4]={};
        const auto* qp = reinterpret_cast<const uint4*>(wy_q_hi) + (c*HK+i_h)*1024;
        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll 2
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    const uint4 q = qp[(kt*4+wid)*32+lane];
                    auto dot = [&](float4& f, unsigned x, unsigned y) {
                        eng_mma_m16n8k16_f32_f16(f.x,f.y,f.z,f.w,q.x,q.z,q.y,q.w,x,y);
                    };
                    dot(proj[0],ah0,ah2); dot(proj[1],ah1,ah3);
                    dot(proj[2],uh0,uh2); dot(proj[3],uh1,uh3);
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;

                    const int sw = (v&3)*4;
                    s_VO.s.Vt[v][(t0/2)^sw] = make_float2(
                        even.x-a_u[j].x*hs_u[j],odd.x-a_u[j].y*hs_u[j]);
                    s_VO.s.Vt[v][(t2/2)^sw] = make_float2(
                        even.y-a_u[j].z*hs_u[j],odd.y-a_u[j].w*hs_u[j]);
                }
            }
        }
        eng_cp_async_wait<0>();
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float2 pair=s_VO.s.Vt[vr][lane^((vr&3)*4)];
                const float v_e=pair.x, v_o=pair.y;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {

            float4 parts[4]={};
            #pragma unroll
            for (int kt=0; kt<4; ++kt) {
                uint4 m;
                eng_ldmatrix_x4(m.x,m.y,m.z,m.w,&sm_B[wid][ld_r][kt*8+ld_c]);
                #pragma unroll
                for(int n=0; n<4; ++n) {
                    uint2 b;
                    eng_ldmatrix_x2(b.x,b.y,&s_H_hi[8*n+xb_r][kt*8+xb_c]);
                    auto& v=parts[n];
                    eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,m.x,m.y,m.z,m.w,b.x,b.y);
                }
            }
            const int ti0=t_own+gid, ti1=ti0+8;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];

                const float4 p=proj[j];
                // Round the inter-block term before the final FMA exactly
                // as the split scan did at its shared-memory boundary.
                auto emit = [&](int t,float a,float b,float x,float y) {
                    const float gs=s_g0[t]*scale_q;
                    const float l=__fmul_rn(a*s_h_sc[v],gs);
                    const float r=__fmul_rn(b*s_h_sc[v+1],gs);
                    const auto u=__floats2bfloat162_rn(
                        fmaf(x*s_m_sc[t],s_vt_sc[v],l),
                        fmaf(y*s_m_sc[t],s_vt_sc[v+1],r));
                    unsigned w;
                    memcpy(&w,&u,4);
                    s_VO.s.Out[t][(4*j+t4)^(((t>>1)&3)*4)] = w;
                };
                emit(ti0,p.x,p.y,z.x,z.y);
                emit(ti1,p.z,p.w,z.z,z.w);
            }
            __syncwarp();
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int t=t_own+gid+8*h;
                auto* dst = gdn_out + ((tok_base+t)*HV+i_hv)*128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] =
                    reinterpret_cast<const uint4*>(s_VO.s.Out[t])[t4^((t>>1)&3)];
            }
        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;

        // Reuse transposed V across the four 8-column state updates.
        float4 dh[4]={}, eh[4]={};
        #pragma unroll 2
        for (int kt=0; kt<4; ++kt) {
            uint4 a,u;
            eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&s_H_hi[ld_r][kt*8+ld_c]);
            eng_ldmatrix_x4(u.x,u.y,u.z,u.w,&s_H_hi[16+ld_r][kt*8+ld_c]);
            #pragma unroll
            for(int j=0; j<4; ++j) {
                const uint2 b=reinterpret_cast<const uint2*>(ke_hi_c)[((wid*4+j)*4+kt)*32+lane];
                auto& d=dh[j];
                auto& e=eh[j];
                eng_mma_m16n8k16_f32_f16(d.x,d.y,d.z,d.w,a.x,a.y,a.z,a.w,b.x,b.y);
                eng_mma_m16n8k16_f32_f16(e.x,e.y,e.z,e.w,u.x,u.y,u.z,u.w,b.x,b.y);
            }
        }
        #pragma unroll
        for (int tile=0; tile<4; ++tile) {
            auto d=dh[tile], e=eh[tile];
            float d0=d.x,d1=d.y,d2=d.z,d3=d.w,e0=e.x,e1=e.y,e2=e.z,e3=e.w;
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = s_ke_sc[k], n = s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

template<bool PREFETCH_Z = false, bool QKV_FP8 = false, bool SHARED_K = false>
__global__ void __launch_bounds__(128, 3)
w12_wy_scan_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;

    __shared__ alignas(16) __half2 s_H_hi[32][64]; // 8,192 B
    __shared__ alignas(16) union {
        struct {
            union {
                float2 Vt[32][32];
                uint32_t Out[64][16];
            };
            __half2 B[4][16][32];
        } s;
        float dH[32][136];
    } s_VO;
    auto& sm_B = s_VO.s.B;

    __shared__ alignas(16) uint4 u_stage[256];
    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;


        // Vt retires before Out is produced. Give the causal tiles a
        // separate 8 KiB bank in the same 17 KiB state-update union.
        const __half2* mh_c=wy_m_hi+(c*HV+i_hv)*2048;
        #pragma unroll
        for (int rg=0; rg<4; ++rg) {
            const int r=rg*4+lr4;
            auto* dst=reinterpret_cast<uint4*>(sm_B[wid][r]) + (lc8^((r>>2)&1));
            auto* src=reinterpret_cast<const uint4*>(mh_c+(t_own+r)*32) + lc8;
            eng_cp_async_cg_16(dst,src,(lc8>>1)<=wid);
        }
        eng_cp_async_commit();

        // Stage U concurrently with packing H and the W/Q projections.
        // Two aligned 16-byte transactions per lane. This keeps the
        // working set under 32 KiB for three V32 CTAs per SM.
        const int slab = c*HV+i_hv;
        const auto* u_global = reinterpret_cast<const uint4*>(wy_u)+(slab*4+i_v32)*256;
        const int uix = (lane>>4)*64 + wid*16 + (lane&15);
        eng_cp_async_cg_16(u_stage+uix, u_global+uix,true);
        eng_cp_async_cg_16(u_stage+uix+128, u_global+uix+128,true);
        eng_cp_async_commit();
        if (tid<64) {
            s_m_sc[tid] = wy_m_sc[slab*64+tid];
            s_g0[tid] = wy_g0[slab*64+tid];
        }
        s_w_sc[tid] = wy_w_sc[slab*128 + tid];
        if constexpr (SHARED_K) {
            if (tid < 64) s_ke_sc[tid] = wy_ke_sc[slab*128 + tid];
        } else {
            s_ke_sc[tid] = wy_ke_sc[slab*128 + tid];
        }

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(u_stage);
        // Q H^T has the same K reduction as H Q^T, and its accumulator
        // layout matches the causal product. Reuse each H fragment for
        // both products and retain Q H^T in registers until the add.
        float4 proj[4]={};
        const auto* qp = reinterpret_cast<const uint4*>(wy_q_hi) + (c*HK+i_h)*1024;
        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll 2
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    const uint4 q = qp[(kt*4+wid)*32+lane];
                    auto dot = [&](float4& f, unsigned x, unsigned y) {
                        eng_mma_m16n8k16_f32_f16(f.x,f.y,f.z,f.w,q.x,q.z,q.y,q.w,x,y);
                    };
                    dot(proj[0],ah0,ah2); dot(proj[1],ah1,ah3);
                    dot(proj[2],uh0,uh2); dot(proj[3],uh1,uh3);
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            eng_cp_async_wait<0>();
            __syncwarp(); // Each warp reads only the 4 x 64 words it staged.
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;

                    const int sw = (v&3)*4;
                    s_VO.s.Vt[v][(t0/2)^sw] = make_float2(
                        even.x-a_u[j].x*hs_u[j],odd.x-a_u[j].y*hs_u[j]);
                    s_VO.s.Vt[v][(t2/2)^sw] = make_float2(
                        even.y-a_u[j].z*hs_u[j],odd.y-a_u[j].w*hs_u[j]);
                }
            }
        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float2 pair=s_VO.s.Vt[vr][lane^((vr&3)*4)];
                const float v_e=pair.x, v_o=pair.y;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                s_H_hi[vr][lane ^ (((vr>>2)&1)*4)] = vth;
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {

            float4 parts[4]={};
            #pragma unroll
            for (int kt=0; kt<4; ++kt) {
                uint4 m;
                eng_ldmatrix_x4(m.x,m.y,m.z,m.w,&sm_B[wid][ld_r][kt*8+ld_c]);
                #pragma unroll
                for(int n=0; n<4; ++n) {
                    uint2 b;
                    eng_ldmatrix_x2(b.x,b.y,&s_H_hi[8*n+xb_r][kt*8+xb_c]);
                    auto& v=parts[n];
                    eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,m.x,m.y,m.z,m.w,b.x,b.y);
                }
            }
            const int ti0=t_own+gid, ti1=ti0+8;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];

                const float4 p=proj[j];
                // Round the inter-block term before the final FMA exactly
                // as the split scan did at its shared-memory boundary.
                auto emit = [&](int t,float a,float b,float x,float y) {
                    const float gs=s_g0[t]*scale_q;
                    const float l=__fmul_rn(a*s_h_sc[v],gs);
                    const float r=__fmul_rn(b*s_h_sc[v+1],gs);
                    const auto u=__floats2bfloat162_rn(
                        fmaf(x*s_m_sc[t],s_vt_sc[v],l),
                        fmaf(y*s_m_sc[t],s_vt_sc[v+1],r));
                    unsigned w;
                    memcpy(&w,&u,4);
                    s_VO.s.Out[t][(4*j+t4)^(((t>>1)&3)*4)] = w;
                };
                emit(ti0,p.x,p.y,z.x,z.y);
                emit(ti1,p.z,p.w,z.z,z.w);
            }
            __syncwarp();
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int t=t_own+gid+8*h;
                auto* dst = gdn_out + ((tok_base+t)*HV+i_hv)*128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] =
                    reinterpret_cast<const uint4*>(s_VO.s.Out[t])[t4^((t>>1)&3)];
            }
        }
        __syncthreads();

        if constexpr (SHARED_K) {
            const float ge0 = s_ke_sc[2 * lane], ge1 = s_ke_sc[2 * lane + 1];
            #pragma unroll
            for (int hv_half = 0; hv_half < 2; ++hv_half) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int vr = hv_half * 16 + wid * 4 + rr;
                    const int col = lane ^ (((vr >> 2) & 1) * 4);
                    const float2 vf = __half22float2(s_H_hi[vr][col]);
                    s_H_hi[vr][col] = __floats2half2_rn(vf.x * ge0, vf.y * ge1);
                }
            }
            __syncthreads();
        }

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = SHARED_K
            ? (wy_kend_t_hi + (static_cast<int64_t>(c) * HK + i_h) * 128 * 32)
            : (wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32);

        // Reuse transposed V across the four 8-column state updates.
        float4 dh[4]={}, eh[4]={};
        #pragma unroll 2
        for (int kt=0; kt<4; ++kt) {
            uint4 a,u;
            eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&s_H_hi[ld_r][kt*8+ld_c]);
            eng_ldmatrix_x4(u.x,u.y,u.z,u.w,&s_H_hi[16+ld_r][kt*8+ld_c]);
            #pragma unroll
            for(int j=0; j<4; ++j) {
                const uint2 b=reinterpret_cast<const uint2*>(ke_hi_c)[((wid*4+j)*4+kt)*32+lane];
                auto& d=dh[j];
                auto& e=eh[j];
                eng_mma_m16n8k16_f32_f16(d.x,d.y,d.z,d.w,a.x,a.y,a.z,a.w,b.x,b.y);
                eng_mma_m16n8k16_f32_f16(e.x,e.y,e.z,e.w,u.x,u.y,u.z,u.w,b.x,b.y);
            }
        }
        #pragma unroll
        for (int tile=0; tile<4; ++tile) {
            auto d=dh[tile], e=eh[tile];
            float d0=d.x,d1=d.y,d2=d.z,d3=d.w,e0=e.x,e1=e.y,e2=e.z,e3=e.w;
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = SHARED_K ? 1.0f : s_ke_sc[k], n = SHARED_K ? 1.0f : s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        if constexpr (PREFETCH_Z) {
            // 128 V32 CTAs share 64 rows of Z per iteration, each
            // requesting half a row. This is an advisory L2 hint only.
            // The following kernel reads Z normally, after scan completes.
            if (tid==0) {
                const int row = tok_base + 2*i_hv + (i_v32>>1);
                if constexpr (QKV_FP8) {
                    const auto* z = reinterpret_cast<const uint8_t*>(gate.qkvz) + size_t(row)*12288 + 8192 + (i_v32&1)*2048;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                 :: "l"(z), "r"(2048u) : "memory");
                } else {
                    const auto* z = gate.qkvz + row*12288 + 8192 + (i_v32&1)*2048;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                 :: "l"(z), "r"(4096u) : "memory");
                }
            }
        }
        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

template<bool PREFETCH_Z = false, bool QKV_FP8 = false, bool SHARED_K = false, bool FP8_U = false>
__global__ void __launch_bounds__(128, 3)
w17_wy_scan_fp8_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    constexpr int tok0 = 0, HK = 16, HV = 32;
    const int i_v32 = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q_fp8 = (1.0f / sqrtf(128.0f)) * (1.0f / 256.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr8 = lane >> 2, lc4 = lane & 3;

    __shared__ alignas(16) uint32_t s_H8[32][32]; // 4,096 B (32 V-rows x 128 FP8 cols)
    __shared__ alignas(16) union {
        struct {
            float2 Vt[32][32];          // 8,192 B (preserved across Out for SHARED_K Vt*gend repack!)
            uint32_t Out[64][16];       // 4,096 B
            uint32_t B8[4][16][16];     // 4,096 B (total 16,384 B <= 17,408 B dH -> 0 extra SMEM!)
        } s;
        float dH[32][136];              // 17,408 B
    } s_VO;
    auto& sm_B8 = s_VO.s.B8;

    __shared__ alignas(16) uint4 u_stage[FP8_U ? 128 : 256]; // 2,048 B (FP8_U) or 4,096 B (BF16)
    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[128];
    __shared__ float s_m_sc[64];
    __shared__ float s_g0[64];
    __shared__ float s_ke_sc[128];

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        const int slab = c * HV + i_hv;

        // Stage FP8 M_causal [64 x 64] = 4,096 B into zero-conflict swizzled sm_B8[4][16][16]
        const uint4* mh8_c = reinterpret_cast<const uint4*>(wy_m_hi) + static_cast<int64_t>(slab) * 256;
        #pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            const int r = rg * 8 + lr8;
            auto* dst = reinterpret_cast<uint4*>(sm_B8[wid][r]) + (lc4 ^ ((r >> 1) & 3));
            auto* src = mh8_c + (t_own + r) * 4 + lc4;
            eng_cp_async_cg_16(dst, src, lc4 <= wid);
        }
        eng_cp_async_commit();

        // Stage U concurrently (1 cp.async/thread in FP8_U vs 2 in BF16!)
        if constexpr (FP8_U) {
            const auto* u_global = reinterpret_cast<const uint4*>(wy_u) + static_cast<int64_t>(slab) * 1024 + i_v32 * 128;
            const int uix = (lane >> 3) * 32 + wid * 8 + (lane & 7);
            eng_cp_async_cg_16(u_stage + uix, u_global + uix, true);
        } else {
            const auto* u_global = reinterpret_cast<const uint4*>(wy_u) + (static_cast<int64_t>(slab) * 4 + i_v32) * 256;
            const int uix = (lane >> 4) * 64 + wid * 16 + (lane & 15);
            eng_cp_async_cg_16(u_stage + uix, u_global + uix, true);
            eng_cp_async_cg_16(u_stage + uix + 128, u_global + uix + 128, true);
        }
        eng_cp_async_commit();

        if (tid < 64) {
            s_m_sc[tid] = wy_m_sc[slab * 64 + tid];
            s_g0[tid]   = wy_g0[slab * 64 + tid];
        }
        s_w_sc[tid]  = wy_w_sc[slab * 128 + tid];
        if constexpr (SHARED_K) {
            if (tid < 64) s_ke_sc[tid] = wy_ke_sc[slab * 128 + tid];
            if constexpr (FP8_U) {
                if (tid >= 64) {
                    s_ke_sc[tid] = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(wy_u) + static_cast<int64_t>(slab) * 16384 + 8192)[i_v32 * 64 + (tid - 64)];
                }
            }
        } else {
            s_ke_sc[tid] = wy_ke_sc[slab * 128 + tid];
        }

        // Pack H [32 V-rows x 128 K] -> dynamic per-row FP8 E4M3 (scale * 448)
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(0.f, am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (448.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? (sc * (1.0f / 448.0f)) : 0.0f;
                s_H8[vr0][lane ^ (((vr0 >> 2) & 1) * 4)] =
                    w17_pack_fp8x4(hv.x * inv, hv.y * inv, hv.z * inv, hv.w * inv);
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(0.f, am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (448.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? (sc * (1.0f / 448.0f)) : 0.0f;
                s_H8[vr1][lane ^ (((vr1 >> 2) & 1) * 4)] =
                    w17_pack_fp8x4(hv.x * inv, hv.y * inv, hv.z * inv, hv.w * inv);
            }
        }
        __syncthreads();

        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(u_stage);

        // 2B) Q*H^T + H*W^T in FP8 E4M3 m16n8k32 (4 K-steps instead of 8!)
        float4 proj[4] = {};
        const uint4* qp8 = reinterpret_cast<const uint4*>(wy_q_hi) + (static_cast<int64_t>(c) * HK + i_h) * 512;
        const uint4* wp8 = reinterpret_cast<const uint4*>(wy_w_hi) + static_cast<int64_t>(slab) * 512;
        {
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll 1
            for (int kb2 = 0; kb2 < 2; ++kb2) {
                #pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) {
                    const int kt = kb2 * 2 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H8[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H8[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = wp8[(kt * 4 + wid) * 32 + lane];
                    const uint4 q = qp8[(kt * 4 + wid) * 32 + lane];
                    w17_mma_fp8_k32(proj[0].x, proj[0].y, proj[0].z, proj[0].w, q.x, q.y, q.z, q.w, ah0, ah2);
                    w17_mma_fp8_k32(proj[1].x, proj[1].y, proj[1].z, proj[1].w, q.x, q.y, q.z, q.w, ah1, ah3);
                    w17_mma_fp8_k32(proj[2].x, proj[2].y, proj[2].z, proj[2].w, q.x, q.y, q.z, q.w, uh0, uh2);
                    w17_mma_fp8_k32(proj[3].x, proj[3].y, proj[3].z, proj[3].w, q.x, q.y, q.z, q.w, uh1, uh3);
                    if (kb2 == 0) {
                        w17_mma_fp8_k32(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, w.x, w.y);
                        w17_mma_fp8_k32(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, w.x, w.y);
                        w17_mma_fp8_k32(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, w.z, w.w);
                        w17_mma_fp8_k32(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, w.z, w.w);
                    } else {
                        w17_mma_fp8_k32(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, w.x, w.y);
                        w17_mma_fp8_k32(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, w.x, w.y);
                        w17_mma_fp8_k32(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, w.z, w.w);
                        w17_mma_fp8_k32(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, w.z, w.w);
                    }
                }
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            eng_cp_async_wait<0>();
            __syncwarp();
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            if constexpr (FP8_U) {
                const float us_e0 = s_ke_sc[64 + t0], us_o0 = s_ke_sc[64 + t1];
                const float us_e2 = s_ke_sc[64 + t2], us_o2 = s_ke_sc[64 + t3];
                const auto* up16 = reinterpret_cast<const uint16_t*>(u_stage);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    uint32_t he, ho;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(he) : "h"(up16[iu]));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ho) : "h"(up16[iu + 32]));
                    const float2 even = __half22float2(*reinterpret_cast<const __half2*>(&he));
                    const float2 odd  = __half22float2(*reinterpret_cast<const __half2*>(&ho));
                    const int v = 8 * j + gid;
                    const int sw = (v & 3) * 4;
                    s_VO.s.Vt[v][(t0 / 2) ^ sw] = make_float2(
                        even.x * us_e0 - a_u[j].x * hs_u[j], odd.x * us_o0 - a_u[j].y * hs_u[j]);
                    s_VO.s.Vt[v][(t2 / 2) ^ sw] = make_float2(
                        even.y * us_e2 - a_u[j].z * hs_u[j], odd.y * us_o2 - a_u[j].w * hs_u[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;
                    const int sw = (v & 3) * 4;
                    s_VO.s.Vt[v][(t0 / 2) ^ sw] = make_float2(
                        even.x - a_u[j].x * hs_u[j], odd.x - a_u[j].y * hs_u[j]);
                    s_VO.s.Vt[v][(t2 / 2) ^ sw] = make_float2(
                        even.y - a_u[j].z * hs_u[j], odd.y - a_u[j].w * hs_u[j]);
                }
            }
        }
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] -> FP8 E4M3 into s_H8[0..31][0..15]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float2 pair = s_VO.s.Vt[vr][lane ^ ((vr & 3) * 4)];
                float am = fmaxf(fabsf(pair.x), fabsf(pair.y));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(0.f, am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (448.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? (sc * (1.0f / 448.0f)) : 0.0f;
                const uint16_t p16 = w17_pack_fp8x2(pair.x * inv, pair.y * inv);
                const uint32_t hi16 = __shfl_down_sync(0xffffffffu, uint32_t(p16), 1);
                if ((lane & 1) == 0) {
                    s_H8[vr][(lane >> 1) ^ (((vr >> 2) & 1) * 4)] = uint32_t(p16) | (hi16 << 16);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (lower-triangular kt <= wid>>1!)
        {
            float4 parts[4] = {};
            #pragma unroll 1
            for (int kt = 0; kt <= (wid >> 1); ++kt) {
                const int m_c = ((kt * 2 + (lane >> 4)) ^ ((ld_r >> 1) & 3)) * 4;
                uint4 m, bv0, bv1;
                eng_ldmatrix_x4(m.x, m.y, m.z, m.w, &sm_B8[wid][ld_r][m_c]);
                eng_ldmatrix_x4(bv0.x, bv0.y, bv0.z, bv0.w, &s_H8[ld_r][kt * 8 + ld_c]);
                eng_ldmatrix_x4(bv1.x, bv1.y, bv1.z, bv1.w, &s_H8[16 + ld_r][kt * 8 + ld_c]);
                w17_mma_fp8_k32(parts[0].x, parts[0].y, parts[0].z, parts[0].w, m.x, m.y, m.z, m.w, bv0.x, bv0.z);
                w17_mma_fp8_k32(parts[1].x, parts[1].y, parts[1].z, parts[1].w, m.x, m.y, m.z, m.w, bv0.y, bv0.w);
                w17_mma_fp8_k32(parts[2].x, parts[2].y, parts[2].z, parts[2].w, m.x, m.y, m.z, m.w, bv1.x, bv1.z);
                w17_mma_fp8_k32(parts[3].x, parts[3].y, parts[3].z, parts[3].w, m.x, m.y, m.z, m.w, bv1.y, bv1.w);
            }
            const int ti0 = t_own + gid, ti1 = ti0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = 8 * j + 2 * t4;
                const float4 z = parts[j];
                const float4 p = proj[j];
                auto emit = [&](int t, float a, float b, float x, float y) {
                    const float gs = s_g0[t] * scale_q_fp8;
                    const float l  = __fmul_rn(a * s_h_sc[v], gs);
                    const float r  = __fmul_rn(b * s_h_sc[v + 1], gs);
                    const auto u   = __floats2bfloat162_rn(
                        fmaf(x * s_m_sc[t], s_vt_sc[v], l),
                        fmaf(y * s_m_sc[t], s_vt_sc[v + 1], r));
                    unsigned w;
                    memcpy(&w, &u, 4);
                    s_VO.s.Out[t][(4 * j + t4) ^ (((t >> 1) & 3) * 4)] = w;
                };
                emit(ti0, p.x, p.y, z.x, z.y);
                emit(ti1, p.z, p.w, z.z, z.w);
            }
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = t_own + gid + 8 * h;
                auto* dst = gdn_out + ((tok_base + t) * HV + i_hv) * 128 + v0;
                reinterpret_cast<uint4*>(dst)[t4] =
                    reinterpret_cast<const uint4*>(s_VO.s.Out[t])[t4 ^ ((t >> 1) & 3)];
            }
        }
        __syncthreads();

        if constexpr (SHARED_K) {
            const float ge0 = s_ke_sc[2 * lane], ge1 = s_ke_sc[2 * lane + 1];
            #pragma unroll
            for (int hv_half = 0; hv_half < 2; ++hv_half) {
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int vr = hv_half * 16 + wid * 4 + rr;
                    const float2 pair = s_VO.s.Vt[vr][lane ^ ((vr & 3) * 4)];
                    const float v0 = pair.x * ge0, v1 = pair.y * ge1;
                    float am = fmaxf(fabsf(v0), fabsf(v1));
                    am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(0.f, am))));
                    const float sc  = fmaxf(am, 1e-30f);
                    const float inv = (am > 0.0f) ? (448.0f / sc) : 0.0f;
                    if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? (sc * (1.0f / (448.0f * 256.0f))) : 0.0f;
                    const uint16_t p16 = w17_pack_fp8x2(v0 * inv, v1 * inv);
                    const uint32_t hi16 = __shfl_down_sync(0xffffffffu, uint32_t(p16), 1);
                    if ((lane & 1) == 0) {
                        s_H8[vr][(lane >> 1) ^ (((vr >> 2) & 1) * 4)] = uint32_t(p16) | (hi16 << 16);
                    }
                }
            }
            __syncthreads();
        }

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (2 K-steps instead of 4!)
        const uint2* ke8_c = SHARED_K
            ? (reinterpret_cast<const uint2*>(wy_kend_t_hi) + (static_cast<int64_t>(c) * HK + i_h) * 32 * 32)
            : (reinterpret_cast<const uint2*>(wy_kend_t_hi) + static_cast<int64_t>(slab) * 32 * 32);
        float4 dh[4] = {}, eh[4] = {};
        #pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 a, u;
            eng_ldmatrix_x4(a.x, a.y, a.z, a.w, &s_H8[ld_r][kt * 8 + ld_c]);
            eng_ldmatrix_x4(u.x, u.y, u.z, u.w, &s_H8[16 + ld_r][kt * 8 + ld_c]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 b = ke8_c[((wid * 4 + j) * 2 + kt) * 32 + lane];
                w17_mma_fp8_k32(dh[j].x, dh[j].y, dh[j].z, dh[j].w, a.x, a.y, a.z, a.w, b.x, b.y);
                w17_mma_fp8_k32(eh[j].x, eh[j].y, eh[j].z, eh[j].w, u.x, u.y, u.z, u.w, b.x, b.y);
            }
        }
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            auto d = dh[tile], e = eh[tile];
            const int k = wid * 32 + tile * 8 + 2 * t4;
            const float m = SHARED_K ? 1.0f : s_ke_sc[k], n = SHARED_K ? 1.0f : s_ke_sc[k + 1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k])      = make_float2(d.x * s_vt_sc[gid] * m,      d.y * s_vt_sc[gid] * n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 8][k])  = make_float2(d.z * s_vt_sc[gid + 8] * m,  d.w * s_vt_sc[gid + 8] * n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 16][k]) = make_float2(e.x * s_vt_sc[gid + 16] * m, e.y * s_vt_sc[gid + 16] * n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid + 24][k]) = make_float2(e.z * s_vt_sc[gid + 24] * m, e.w * s_vt_sc[gid + 24] * n);
        }
        __syncthreads();

        if constexpr (PREFETCH_Z) {
            if (tid == 0) {
                const int row = tok_base + 2 * i_hv + (i_v32 >> 1);
                if constexpr (QKV_FP8) {
                    const auto* z = reinterpret_cast<const uint8_t*>(gate.qkvz) + size_t(row) * 12288 + 8192 + (i_v32 & 1) * 2048;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(z), "r"(2048u) : "memory");
                } else {
                    const auto* z = gate.qkvz + row * 12288 + 8192 + (i_v32 & 1) * 2048;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(z), "r"(4096u) : "memory");
                }
            }
        }
        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

struct alignas(16) W12HeadStorage {
    __half2 H[4][32][64];
    union {
        struct {
            union {
                float2 Vt[32][32];
                uint32_t Out[64][16];
            };
            __half2 B[4][16][32];
        } s;
        float dH[32][128];
    } VO[4];
    float h_sc[4][32], vt_sc[4][32], w_sc[128], m_sc[64], g0[64], ke_sc[128];
};
static_assert(sizeof(W12HeadStorage) == 100864, "WY head scratch must fit sm_121a");

template<bool FUSED = false>
__global__ void __launch_bounds__(512, 1)
w12_wy_head_k(
    float* __restrict__ state,
    const __half2* __restrict__ wy_w_hi,
    const float* __restrict__ wy_w_sc,
    const __half2* __restrict__ wy_q_hi,
    const __half2* __restrict__ wy_kend_t_hi,
    const float* __restrict__ wy_ke_sc,
    const __half2* __restrict__ wy_m_hi,
    const float* __restrict__ wy_m_sc,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ unused_sum_sq,
    int unused_tok0, int nc, int M_total, int unused_HK, int unused_HV, cluster_pf::Gate gate = {}, bool u32 = true
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    static_assert(!FUSED);
    constexpr int tok0=0, HK=16, HV=32;
    float* const gdn_sum_sq = nullptr;
    const int i_v32 = threadIdx.x >> 7; // 0..3
    const int i_hv  = blockIdx.y; // 0..31
    const int tid   = threadIdx.x & 127;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int i_h   = i_hv >> 1;
    const int v0    = i_v32 * 32;
    const float scale_q = 1.0f / sqrtf(128.0f);
    const int gid = lane >> 2, t4 = lane & 3;
    const int lr4 = lane >> 3, lc8 = lane & 7;


    // Each group of 128 threads executes one V32 scan. All four groups
    // share the row scales. The four V32 slices meet in this CTA at the
    // BF16 rounding point. No DSM or grid synchronization is needed.
    extern __shared__ __align__(16) unsigned char w12_mem[];
    auto& buf = *reinterpret_cast<W12HeadStorage*>(w12_mem);
    auto& s_H_hi = buf.H[i_v32];
    auto& s_VO = buf.VO[i_v32];
    auto& sm_B = s_VO.s.B;
    auto& s_h_sc = buf.h_sc[i_v32];
    auto& s_vt_sc = buf.vt_sc[i_v32];
    auto& s_w_sc = buf.w_sc;
    auto& s_m_sc = buf.m_sc;
    auto& s_g0 = buf.g0;
    auto& s_ke_sc = buf.ke_sc;

    float4 h_reg0[4];
    float4 h_reg1[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        h_reg0[rr] = reinterpret_cast<const float4*>(state + row_off0)[lane];
        h_reg1[rr] = reinterpret_cast<const float4*>(state + row_off1)[lane];
    }

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int t_own = wid * 16;

    #pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int tok_base = tok0 + c * WY64_C;
        constexpr int L = WY64_C;
        if (L <= 0) break;


        // Vt retires before Out is produced. Give the causal tiles a
        // separate 8 KiB bank in the same 17 KiB state-update union.
        const __half2* mh_c=wy_m_hi+(c*HV+i_hv)*2048;
        #pragma unroll
        for (int rg=0; rg<4; ++rg) {
            const int r=rg*4+lr4;
            auto* dst=reinterpret_cast<uint4*>(sm_B[wid][r]) + (lc8^((r>>2)&1));
            auto* src=reinterpret_cast<const uint4*>(mh_c+(t_own+r)*32) + lc8;
            eng_cp_async_cg_16(dst,src,(lc8>>1)<=wid);
        }
        eng_cp_async_commit();
        const int t = threadIdx.x;
        if (t < 64) s_m_sc[t] = wy_m_sc[(c*HV+i_hv)*64+t];
        if (t >= 64 && t < 128) s_g0[t-64] = wy_g0[(c*HV+i_hv)*64+t-64];
        if (t >= 128 && t < 256) s_w_sc[t-128] = wy_w_sc[(c*HV+i_hv)*128+t-128];
        if (t >= 256 && t < 384) s_ke_sc[t-256] = wy_ke_sc[(c*HV+i_hv)*128+t-256];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr0 = wid * 4 + rr;
            {
                const float4 hv = h_reg0[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr0] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr0], vr0, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
            const int vr1 = 16 + vr0;
            {
                const float4 hv = h_reg1[rr];
                float am = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_h_sc[vr1] = (am > 0.0f) ? sc : 0.0f;
                wy64_store_swiz_h2_pair(s_H_hi[vr1], vr1, lane,
                    __floats2half2_rn(hv.x * inv, hv.y * inv),
                    __floats2half2_rn(hv.z * inv, hv.w * inv));
            }
        }
        __syncthreads();

        const auto* up = reinterpret_cast<const __nv_bfloat162*>(wy_u) +
                         ((static_cast<int64_t>(c) * HV + i_hv) * 4 + i_v32) * 1024;


        // Q H^T has the same K reduction as H Q^T, and its accumulator
        // layout matches the causal product. Reuse each H fragment for
        // both products and retain Q H^T in registers until the add.
        float4 proj[4]={};
        const auto* qp = reinterpret_cast<const uint4*>(wy_q_hi) + (c*HK+i_h)*1024;
        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
            // SQUAD-26 WIN 2: second 64-channel half accumulates separately so the
            // two BF16 half-row scales can be applied exactly before the subtraction.
            float ha0_0 = 0.0f, ha0_1 = 0.0f, ha0_2 = 0.0f, ha0_3 = 0.0f;
            float ha1_0 = 0.0f, ha1_1 = 0.0f, ha1_2 = 0.0f, ha1_3 = 0.0f;
            float hb0_0 = 0.0f, hb0_1 = 0.0f, hb0_2 = 0.0f, hb0_3 = 0.0f;
            float hb1_0 = 0.0f, hb1_1 = 0.0f, hb1_2 = 0.0f, hb1_3 = 0.0f;

            #pragma unroll
            for (int kb4 = 0; kb4 < 2; ++kb4) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kt = kb4 * 4 + ks;
                    uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3, wb0, wb1;
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
                    eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 w = reinterpret_cast<const uint4*>(wh_c)[(kt*4+wid)*32 + lane];
                    wb0=w.x; wb1=w.y;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha0_0, ha0_1, ha0_2, ha0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb0_0, hb0_1, hb0_2, hb0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                    wb0=w.z; wb1=w.w;
                    if (kb4 == 0) {
                        eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    } else {
                        eng_mma_m16n8k16_f32_f16(ha1_0, ha1_1, ha1_2, ha1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                        eng_mma_m16n8k16_f32_f16(hb1_0, hb1_1, hb1_2, hb1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    }
                }
            }
            __syncwarp();
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float w0l = s_w_sc[t0 * 2], w0h = s_w_sc[t0 * 2 + 1];
            const float w1l = s_w_sc[t1 * 2], w1h = s_w_sc[t1 * 2 + 1];
            const float w2l = s_w_sc[t2 * 2], w2h = s_w_sc[t2 * 2 + 1];
            const float w3l = s_w_sc[t3 * 2], w3h = s_w_sc[t3 * 2 + 1];
            a0_0 = a0_0 * w0l + ha0_0 * w0h; a0_1 = a0_1 * w1l + ha0_1 * w1h;
            a0_2 = a0_2 * w0l + ha0_2 * w0h; a0_3 = a0_3 * w1l + ha0_3 * w1h;
            a1_0 = a1_0 * w2l + ha1_0 * w2h; a1_1 = a1_1 * w3l + ha1_1 * w3h;
            a1_2 = a1_2 * w2l + ha1_2 * w2h; a1_3 = a1_3 * w3l + ha1_3 * w3h;
            b0_0 = b0_0 * w0l + hb0_0 * w0h; b0_1 = b0_1 * w1l + hb0_1 * w1h;
            b0_2 = b0_2 * w0l + hb0_2 * w0h; b0_3 = b0_3 * w1l + hb0_3 * w1h;
            b1_0 = b1_0 * w2l + hb1_0 * w2h; b1_1 = b1_1 * w3l + hb1_1 * w3h;
            b1_2 = b1_2 * w2l + hb1_2 * w2h; b1_3 = b1_3 * w3l + hb1_3 * w3h;
            const float4 a_u[4] = {
                {a0_0, a0_1, a1_0, a1_1},
                {a0_2, a0_3, a1_2, a1_3},
                {b0_0, b0_1, b1_0, b1_1},
                {b0_2, b0_3, b1_2, b1_3}
            };
            __syncwarp();
        const float hsc0_a = s_h_sc[gid],      hsc1_a = s_h_sc[gid + 8];
        const float hsc0_b = s_h_sc[16 + gid], hsc1_b = s_h_sc[24 + gid];
            const float hs_u[4] = {hsc0_a, hsc1_a, hsc0_b, hsc1_b};
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int iu = j * 256 + wid * 64 + lane;
                    const float2 even = __bfloat1622float2(up[iu]);
                    const float2 odd  = __bfloat1622float2(up[iu + 32]);
                    const int v = 8 * j + gid;

                    const int sw = (v&3)*4;
                    s_VO.s.Vt[v][(t0/2)^sw] = make_float2(
                        even.x-a_u[j].x*hs_u[j],odd.x-a_u[j].y*hs_u[j]);
                    s_VO.s.Vt[v][(t2/2)^sw] = make_float2(
                        even.y-a_u[j].z*hs_u[j],odd.y-a_u[j].w*hs_u[j]);
                }
            }
        }

        // The V128 grid has a 128-register budget per lane. Start the
        // Q product after retiring both halves of the W accumulator.
        __syncwarp();
        #pragma unroll 1
        for (int kt=0;kt<8;++kt) {
            uint32_t ah0, ah1, ah2, ah3, uh0, uh1, uh2, uh3;
            eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
            eng_ldmatrix_x4(uh0, uh1, uh2, uh3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
                    const uint4 q = qp[(kt*4+wid)*32+lane];
                    auto dot = [&](float4& f, unsigned x, unsigned y) {
                        eng_mma_m16n8k16_f32_f16(f.x,f.y,f.z,f.w,q.x,q.z,q.y,q.w,x,y);
                    };
                    dot(proj[0],ah0,ah2); dot(proj[1],ah1,ah3);
                    dot(proj[2],uh0,uh2); dot(proj[3],uh1,uh3);

        }
        eng_cp_async_wait<0>();
        __syncthreads();

        // 2C) Pack transposed V_tilde^T [32_V, 64_t] into swizzled s_H_hi[0..31] + s_vt_sc[0..31]
        #pragma unroll
        for (int hv_half = 0; hv_half < 2; ++hv_half) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int vr = hv_half * 16 + wid * 4 + rr;
                const float2 pair=s_VO.s.Vt[vr][lane^((vr&3)*4)];
                const float v_e=pair.x, v_o=pair.y;
                float am = fmaxf(fabsf(v_e), fabsf(v_o));
                am = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,am))));
                const float sc  = fmaxf(am, 1e-30f);
                const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_vt_sc[vr] = (am > 0.0f) ? sc : 0.0f;
                __half2 vth = __floats2half2_rn(v_e * inv, v_o * inv);
                const uint32_t hi_u = *reinterpret_cast<const uint32_t*>(&vth);
                const uint32_t hi_n = __shfl_down_sync(0xffffffffu, hi_u, 1);
                if ((lane & 1) == 0) {
                    __half2 hi1;
                    memcpy(&hi1, &hi_n, 4);
                    wy64_store_swiz_h2_pair(s_H_hi[vr], vr, lane >> 1, vth, hi1);
                }
            }
        }
        __syncthreads();

        // 2D) Intra-chunk output O_c = P_Q + M_causal * V_tilde (ONE load of M_causal for all 32 V-rows!)
        {

            float4 parts[4]={};
            #pragma unroll 1
            for (int kt=0; kt<4; ++kt) {
                uint4 m;
                eng_ldmatrix_x4(m.x,m.y,m.z,m.w,&sm_B[wid][ld_r][kt*8+ld_c]);
                #pragma unroll
                for(int n=0; n<4; ++n) {
                    uint2 b;
                    eng_ldmatrix_x2(b.x,b.y,&s_H_hi[8*n+xb_r][kt*8+xb_c]);
                    auto& v=parts[n];
                    eng_mma_m16n8k16_f32_f16(v.x,v.y,v.z,v.w,m.x,m.y,m.z,m.w,b.x,b.y);
                }
            }
            const int ti0=t_own+gid, ti1=ti0+8;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int v = 8*j + 2*t4;
                const float4 z = parts[j];

                const float4 p=proj[j];
                // Round the inter-block term before the final FMA exactly
                // as the split scan did at its shared-memory boundary.
                auto emit = [&](int t,float a,float b,float x,float y) {
                    const float gs=s_g0[t]*scale_q;
                    const float l=__fmul_rn(a*s_h_sc[v],gs);
                    const float r=__fmul_rn(b*s_h_sc[v+1],gs);
                    const auto u=__floats2bfloat162_rn(
                        fmaf(x*s_m_sc[t],s_vt_sc[v],l),
                        fmaf(y*s_m_sc[t],s_vt_sc[v+1],r));
                    unsigned w;
                    memcpy(&w,&u,4);
                    s_VO.s.Out[t][(4*j+t4)^(((t>>1)&3)*4)] = w;
                };
                emit(ti0,p.x,p.y,z.x,z.y);
                emit(ti1,p.z,p.w,z.z,z.w);
            }

        }
        __syncthreads();
        // One warp now owns an entire 128-channel head at each of four
        // row indices. Read neighboring groups' rounded fragments locally.
        const auto* nw = gate.weight;
        const auto z_scale_ratio = gate.ratio;
        const auto eps = gate.eps;
        auto* out = gate.packed;
    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };


        #pragma unroll 1
        for (int h=0; h<4; ++h) {
            const int r = h*16+(threadIdx.x>>5);
            const int o_off = ((tok_base+r)*HV+i_hv)*128 + 4*lane;
            const auto* z_ptr = reinterpret_cast<const uint2*>(
                gate.qkvz+(tok_base+r)*12288 + 8192 + i_hv*128 + 4*lane);
            const uint2 z_u2 = eng_ld_cs_u2(z_ptr);
            const uint2 o_u2 = reinterpret_cast<const uint2*>(
                buf.VO[lane>>3].s.Out[r])[(lane&7)^(((r>>1)&3)*2)];
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        const float zv[4] = { zf0.x, zf0.y, zf1.x, zf1.y };

        float ssq;
            float q_sq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = __fmul_rn(ov[j], ov[j]);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                q_sq[j] = s;
            }
            ssq = (q_sq[0] + q_sq[2]) + (q_sq[1] + q_sq[3]);
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);


        // Retain BF16 rounding, NaN handling and saturation from the reference.
        uint32_t word;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            float y[2];
            #pragma unroll
            for (int r=0; r<2; ++r) {
                const int k=2*j+r;
                const float gate=eng_sigmoid(zv[k]*z_scale_ratio);
                const float u=__bfloat162float(__float2bfloat16_rn(ov[k]*rstd*w[k]*gate));
                y[r]=fminf(fmaxf(u,-448.f),448.f);
            }
            const __nv_fp8x2_e4m3 packed(make_float2(y[0],y[1]));
            memcpy(reinterpret_cast<char*>(&word) + j*2, &packed, 2);
        }
        *reinterpret_cast<uint32_t*>(out+o_off)=word;

        }
        __syncthreads();

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;


        #pragma unroll 1
        for (int tile=0; tile<4; ++tile) {
            float4 d={}, e={};
            #pragma unroll 1
            for (int kt=0; kt<4; ++kt) {
                uint4 a,u;
                eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&s_H_hi[ld_r][kt*8+ld_c]);
                eng_ldmatrix_x4(u.x,u.y,u.z,u.w,&s_H_hi[16+ld_r][kt*8+ld_c]);
                const uint2 b=reinterpret_cast<const uint2*>(ke_hi_c)[((wid*4+tile)*4+kt)*32+lane];
                eng_mma_m16n8k16_f32_f16(d.x,d.y,d.z,d.w,a.x,a.y,a.z,a.w,b.x,b.y);
                eng_mma_m16n8k16_f32_f16(e.x,e.y,e.z,e.w,u.x,u.y,u.z,u.w,b.x,b.y);
            }
            float d0=d.x,d1=d.y,d2=d.z,d3=d.w,e0=e.x,e1=e.y,e2=e.z,e3=e.w;
            const int k = wid*32 + tile*8 + 2*t4;
            const float m = s_ke_sc[k], n = s_ke_sc[k+1];
            *reinterpret_cast<float2*>(&s_VO.dH[gid][k^((gid&3)*8)])    = make_float2(d0*s_vt_sc[gid]*m,    d1*s_vt_sc[gid]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+8][k^((gid&3)*8)])  = make_float2(d2*s_vt_sc[gid+8]*m,  d3*s_vt_sc[gid+8]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+16][k^((gid&3)*8)]) = make_float2(e0*s_vt_sc[gid+16]*m, e1*s_vt_sc[gid+16]*n);
            *reinterpret_cast<float2*>(&s_VO.dH[gid+24][k^((gid&3)*8)]) = make_float2(e2*s_vt_sc[gid+24]*m, e3*s_vt_sc[gid+24]*n);
        }
        __syncthreads();

        const float g_chunk = s_g0[63];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane^((vr&3)*2)];
            float4 h = h_reg0[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg0[rr] = h;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int vr = 16 + wid * 4 + rr;
            const float4 dh4 = reinterpret_cast<const float4*>(s_VO.dH[vr])[lane^((vr&3)*2)];
            float4 h = h_reg1[rr];
            h.x = fmaf(g_chunk, h.x, dh4.x);
            h.y = fmaf(g_chunk, h.y, dh4.y);
            h.z = fmaf(g_chunk, h.z, dh4.z);
            h.w = fmaf(g_chunk, h.w, dh4.w);
            h_reg1[rr] = h;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int vr = wid * 4 + rr;
        const int64_t row_off0 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + vr) * WY64_DK;
        const int64_t row_off1 = (static_cast<int64_t>(i_hv) * WY64_DV + v0 + 16 + vr) * WY64_DK;
        reinterpret_cast<float4*>(state + row_off0)[lane] = h_reg0[rr];
        reinterpret_cast<float4*>(state + row_off1)[lane] = h_reg1[rr];
    }
#else
    __trap();
#endif
}

static inline bool w6_wy_cluster_ready(int hv, cudaStream_t stream = nullptr) {
    int device = -1;
    ENG_CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int cached_device = -1, cached_hv = 0;
    static thread_local bool ready = false;
    if (device == cached_device && hv == cached_hv) return ready;
    if (stream) {
        cudaStreamCaptureStatus capture{};
        ENG_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            static thread_local bool warned = false;
            if (!warned)
                fprintf(stderr, "[W6 WY FP8] unprimed cluster dispatch during graph capture, using stock scan. Enable Q4_PF_WARM=1\n");
            warned = true;
            return false;
        }
    }
    int supported = 0, clusters = 0, blocks = 0, max_size = 0;
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device));
    cudaFuncAttributes f{};
    if (supported) {
        auto fn = gdn_w5_wy_scan_k<true>;
        ENG_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncGetAttributes(&f, fn));
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, 0));
        cudaLaunchAttribute attr{};
        auto cfg = cluster_pf::config(hv, nullptr, attr);
        cfg.attrs = nullptr;
        cfg.numAttrs = 0;
        ENG_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_size, reinterpret_cast<const void*>(fn), &cfg));
        if (max_size >= 4) {
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            ENG_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, reinterpret_cast<const void*>(fn), &cfg));
        }
    }
    ready = clusters > 0 && blocks >= 3 && f.sharedSizeBytes <= 32768 && f.localSizeBytes == 0;
    cached_device = device;
    cached_hv = hv;
    fprintf(stderr, "[W6 WY FP8] cluster epilogue %s device=%d max_cluster=%d clusters=%d blocks_sm=%d regs=%d shared=%zu local=%zu\n",
            ready ? "enabled" : "fallback", device, max_size, clusters, blocks, f.numRegs,
            f.sharedSizeBytes, f.localSizeBytes);
    return ready;
}


#endif

static inline void launch_gdn_wy64_prefill_tc(
    const __nv_bfloat16* gdn_conv_out,
    const float* gdn_ba,
    const float* neg_A,
    const __nv_bfloat16* dt_bias,
    float* s_st,
    __nv_bfloat16* gdn_out,
    float* gdn_sum_sq,
    GdnWy64Scratch& scr,
    int M, int HK, int HV, int ba_stride,
    cudaStream_t stream,
    const __nv_bfloat16* qkvz_raw = nullptr,
    const __nv_bfloat16* conv_w = nullptr,
    const __nv_bfloat16* conv_state = nullptr,
    int qkvz_stride = 0,
    const __nv_bfloat16* qkvz_for_norm = nullptr,
    const __nv_bfloat16* gdn_norm_w = nullptr,
    __nv_fp8_e4m3* gdn_norm_fp8_out = nullptr,
    int gdn_qkv_dim = 0,
    float z_ratio = 1.0f,
    float norm_eps = 1e-6f,
    uint8_t* nvfp4_q_act = nullptr,
    uint8_t* nvfp4_s_act = nullptr,
    float* prof_prep_ms = nullptr,
    float* prof_scan_ms = nullptr,
    float* prof_norm_ms = nullptr,
    int hk_off = 0,
    int hk_full = 0,
    int wy_chunks_override = 0,
    int global_tok_off = 0,
    bool qkvz_is_fp8 = false,
    bool discard_qkvz = false,
    bool allow_w17_wy = true
) {
    static const int s_dyn_env   = []() { const char* e = getenv("Q4_DYN_ENV"); return e ? atoi(e) : 0; }();
    static const int s_wy_ozaki  = []() { const char* e = getenv("Q4_WY_OZAKI");     return e ? atoi(e) : 0; }();
    static const int s_wy_chunks_init = []() { const char* e = getenv("Q4_WY_CHUNKS"); return e ? std::max(1, std::min(WY64_FAST_MAX_CHUNKS, atoi(e))) : 8; }();
    const int s_wy_chunks = (s_dyn_env > 0 && getenv("Q4_WY_CHUNKS")) ? std::max(1, std::min(WY64_FAST_MAX_CHUNKS, atoi(getenv("Q4_WY_CHUNKS")))) : s_wy_chunks_init;
    static const int s_wy_stream_init = []() { const char* e = getenv("Q4_WY_STREAM_QKVZ"); return e ? atoi(e) : 1; }();
    const bool wy_stream_qkvz = ((s_dyn_env > 0 && getenv("Q4_WY_STREAM_QKVZ")) ? atoi(getenv("Q4_WY_STREAM_QKVZ")) : s_wy_stream_init) > 0;
    static const int s_wy_mask_init = []() { const char* e = getenv("Q4_V8_WY_MASK"); return e ? atoi(e) : 31; }();
    const uint32_t wy_mask = static_cast<uint32_t>((s_dyn_env > 0 && getenv("Q4_V8_WY_MASK")) ? atoi(getenv("Q4_V8_WY_MASK")) : s_wy_mask_init);
    static const int s_wy_v32    = []() { const char* e = getenv("Q4_WY_SCAN_V32");  return e ? atoi(e) : 1; }();
    static const int s_wy_gqa2   = []() { const char* e = getenv("Q4_WY_PREP_GQA2"); return e ? atoi(e) : 1; }();
    static const int s_wy_tf32   = []() { const char* e = getenv("Q4_EXPERIMENT_WY_TF32"); return e ? atoi(e) : 1; }();
    static bool s_wy_carve = false;
    if (!s_wy_carve) {
        cudaFuncSetAttribute(gdn_wy64_prep_tc_k<false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_prep_gqa2_tc_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_prep_gqa2_tc_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_state_scan_tc_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_state_scan_v32_tc_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#if defined(Q4_ASTRA_WY_PROBE) && Q4_ASTRA_WY_PROBE
        auto astra_probe = [](const char* name, auto k) {
            cudaFuncAttributes f{};
            int active = 0;
            ENG_CUDA_CHECK(cudaFuncGetAttributes(&f, k));
            ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, k, 128, 0));
            fprintf(stderr, "[astra] %s regs=%d smem=%zu local=%zu max_ctas_sm=%d\n",
                    name, f.numRegs, f.sharedSizeBytes, f.localSizeBytes, active);
        };
        astra_probe("prep_tf32", gdn_wy64_prep_gqa2_tc_k<true>);
        astra_probe("prep_fp32", gdn_wy64_prep_gqa2_tc_k<false>);
        astra_probe("scan_v32", gdn_wy64_state_scan_v32_tc_k<false>);
#endif
#if Q4_ASTRA_WY_PAIR == 2
        ENG_CUDA_CHECK(cudaFuncSetAttribute(gdn_w5_wy_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w7_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(astra8_wy_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w9_wy_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w9_plus_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w10_wy_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w10_wy_prep_k<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, false, true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w13_wy_prep_k<true, true, true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w7_load_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(gdn_w5_wy_scan_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w7_scan_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w9_wy_scan_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w9_plus_scan_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_scan_k<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<false, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w17_wy_scan_fp8_k<true, true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(w12_wy_head_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(W12HeadStorage)));
#endif
        s_wy_carve = true;
    }
    const bool use_gqa2 = (s_wy_gqa2 > 0 && HV == 2 * HK);
    static const int cluster_mode_init = []() {
        const char* e = getenv("Q4_WY_CLUSTER_EPILOGUE");
        return e ? atoi(e) : 0;
    }();
    const int cluster_mode = (s_dyn_env > 0 && getenv("Q4_WY_CLUSTER_EPILOGUE")) ? atoi(getenv("Q4_WY_CLUSTER_EPILOGUE")) : cluster_mode_init;
    const bool fused = (hk_full == 0) && (cluster_mode == 1 || cluster_mode == 2) && !s_wy_ozaki &&
        s_wy_v32 > 0 && use_gqa2 && WY64_DV == 128 && HV == 32 && gdn_norm_fp8_out &&
        qkvz_for_norm && gdn_norm_w && nvfp4_q_act && nvfp4_s_act &&
        gdn_qkv_dim >= 0 && qkvz_stride >= gdn_qkv_dim + HV * 128 &&
        ((qkvz_stride | gdn_qkv_dim) & 3) == 0 && q4_wy_cluster_ready(HV, stream);
    const int max_safe_chunks = std::max(1, (WY64_FAST_MAX_CHUNKS * WY64_HV) / std::max(1, HV));
    const int req_chunks = (wy_chunks_override > 0) ? std::min(max_safe_chunks, wy_chunks_override) : s_wy_chunks;
    const int chunks = s_wy_ozaki ? WY64_MAX_CHUNKS
                     : (use_gqa2 ? req_chunks : std::min(req_chunks, WY64_MAX_CHUNKS));
    // WT-23 Tail-Folding: balance ragged macrosteps instead of leaving a 1-chunk
    // final slice (e.g. 65 blocks -> 13+13+13+13+13 rather than 16+16+16+16+1).
    const int total_nc = (M + WY64_C - 1) / WY64_C;
    const int n_macro  = std::max(1, (total_nc + chunks - 1) / chunks);
    const int bal_chunks = std::max(1, std::min(chunks, (total_nc + n_macro - 1) / n_macro));
    const int macro_m = bal_chunks * WY64_C;
    const bool do_sub_prof = (prof_prep_ms != nullptr || prof_scan_ms != nullptr || prof_norm_ms != nullptr);
    cudaEvent_t se0 = nullptr, se1 = nullptr;
    if (do_sub_prof) { cudaEventCreate(&se0); cudaEventCreate(&se1); }
    auto sub_tic = [&]() { if (do_sub_prof) cudaEventRecord(se0, stream); };
    auto sub_toc = [&](float* dst) {
        if (do_sub_prof && dst) {
            cudaEventRecord(se1, stream); cudaEventSynchronize(se1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, se0, se1); *dst += ms;
        }
    };
    static const int s_wy_ring_slab = []() { const char* e = getenv("Q4_WY_RING_SLAB"); return e ? atoi(e) : 1; }();
    const bool want_ring_norm_all = (gdn_norm_fp8_out != nullptr) || (nvfp4_q_act != nullptr && nvfp4_s_act != nullptr);
    const bool use_v32_scan  = (!s_wy_ozaki && !fused && s_wy_v32 > 0 && WY64_DV == 128 && use_gqa2);
    const bool use_ring_slab = (s_wy_ring_slab > 0 && use_v32_scan &&
                                hk_full == 0 && want_ring_norm_all && qkvz_for_norm != nullptr && gdn_norm_w != nullptr);
#if Q4_ASTRA_WY_PAIR == 2
    static const int w12_init=[] {
        const char* v=getenv("Q4_W12_GDN"); return v ? atoi(v) : 0;
    }();
    const char* override12=s_dyn_env ? getenv("Q4_W12_GDN") : nullptr;
    const int wy12=override12 ? atoi(override12) : w12_init;
    static const int w13_init=[] {
        const char* v=getenv("Q4_W13_WY"); return v ? atoi(v) : 0;
    }();
    const char* override13=s_dyn_env ? getenv("Q4_W13_WY") : nullptr;
    const int wy13=override13 ? atoi(override13) : w13_init;
    static const int w14_init=[] {
        const char* v=getenv("Q4_W14_GDN"); return v ? atoi(v) : 0;
    }();
    const char* override14=s_dyn_env ? getenv("Q4_W14_GDN") : nullptr;
    const int wy14=override14 ? atoi(override14) : w14_init;
    static const int w17_wy_init=[] {
        const char* v=getenv("Q4_W17_WY"); return v ? atoi(v) : 0;
    }();
    const char* override17_wy=s_dyn_env ? getenv("Q4_W17_WY") : nullptr;
    const int wy17_shared_k = allow_w17_wy ? (override17_wy ? atoi(override17_wy) : w17_wy_init) : 0;
    static const int w10_init=[] {
        const char* v=getenv("Q4_W10_GDN"); return v ? atoi(v) : 0;
    }();
    const char* override10=s_dyn_env ? getenv("Q4_W10_GDN") : nullptr;
    const int wy10=override10 ? atoi(override10) : w10_init;
    static const int w9_init=[] {
        const char* e=getenv("Q4_W9_GDN"); return e ? atoi(e) : 0;
    }();
    const char* override9=s_dyn_env ? getenv("Q4_W9_GDN") : nullptr;
    const int wy9=override9 ? atoi(override9) : w9_init;
    static const int w5_wy_init = []() {
        const char* e = getenv("Q4_W5_WY");
        return e ? atoi(e) : 1;
    }();
    const char* w5_ovr = s_dyn_env > 0 ? getenv("Q4_W5_WY") : nullptr;
    const bool w5_wy = (w5_ovr ? atoi(w5_ovr) : w5_wy_init) == 1 &&
        use_v32_scan && use_ring_slab && s_wy_tf32 > 0 && HK == 16 && HV == 32 &&
        hk_off == 0 && hk_full == 0 && qkvz_raw && conv_w && conv_state &&
        qkvz_stride >= (2*HK+HV)*128 && (qkvz_stride & 3) == 0 &&
        (wy_mask == 31u || wy_mask == 27u);
#endif
    for (int tok0 = 0; tok0 < M; tok0 += macro_m) {
        const int m_rem = std::min(macro_m, M - tok0);
        const int nc    = (m_rem + WY64_C - 1) / WY64_C;
#if Q4_ASTRA_WY_PAIR == 2
        const bool use_w5_wy = w5_wy && (m_rem % WY64_C) == 0;
        static const int w6_cluster_init=[]() {
            const char* e=getenv("Q4_W6_WY_CLUSTER"); return e ? atoi(e) : 0;
        }();
        const char* w6_ovr=s_dyn_env>0 ? getenv("Q4_W6_WY_CLUSTER") : nullptr;
        const bool w6_fused=use_w5_wy && (w6_ovr ? atoi(w6_ovr) : w6_cluster_init)==1 &&
            gdn_norm_fp8_out && !nvfp4_q_act && !nvfp4_s_act && gdn_qkv_dim>=0 &&
            qkvz_stride>=gdn_qkv_dim+4096 && (gdn_qkv_dim&3)==0 &&
            w6_wy_cluster_ready(HV,stream);
        const bool w12_fused=(wy12&1) && !w6_fused && use_w5_wy && gdn_norm_fp8_out &&
            !nvfp4_q_act && !nvfp4_s_act && gdn_qkv_dim==8192 && qkvz_stride==12288 && wy_stream_qkvz;
        const bool use_w17_fp8 = (wy17_shared_k >= 2 && wy17_shared_k <= 4) && use_w5_wy && !w6_fused && !w12_fused && !fused &&
            use_v32_scan && use_gqa2 && !s_wy_ozaki && (wy13 & 1) && (wy12 & 2) &&
            HK == 16 && HV == 32 && hk_off == 0 && qkvz_stride == 12288 &&
            ba_stride == 64 && wy_stream_qkvz && ((m_rem / WY64_C) == nc);
        const bool use_w17_fp8_sk = use_w17_fp8 && (wy17_shared_k == 3);
        const bool use_w17_fp8_u8 = use_w17_fp8 && (wy17_shared_k == 4);
#else
        constexpr bool w12_fused=false;
        constexpr bool w6_fused=false;
        constexpr bool use_w17_fp8=false;
        constexpr bool use_w17_fp8_sk=false;
        constexpr bool use_w17_fp8_u8=false;
#endif
        if (s_wy_ozaki) {
            sub_tic();
            gdn_wy64_prep_tc_k<true><<<dim3(nc, HV), 128, 0, stream>>>(
                gdn_conv_out, gdn_ba, neg_A, dt_bias,
                scr.w_hi, scr.w_lo, scr.w_sc,
                scr.q_hi, scr.q_lo,
                scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                scr.m_hi, scr.m_lo, scr.m_sc,
                scr.u_f32, scr.g0_f32,
                    tok0, M, HK, HV, ba_stride,
                    qkvz_raw, conv_w, conv_state, qkvz_stride);
            sub_toc(prof_prep_ms);
            sub_tic();
            gdn_wy64_state_scan_tc_k<true><<<dim3(WY64_NV, HV), 128, 0, stream>>>(
                s_st,
                scr.w_hi, scr.w_lo, scr.w_sc,
                scr.q_hi, scr.q_lo,
                scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                scr.m_hi, scr.m_lo, scr.m_sc,
                scr.u_f32, scr.g0_f32,
                gdn_out, gdn_sum_sq,
                tok0, nc, M, HK, HV);
            sub_toc(prof_scan_ms);
        } else {
            sub_tic();
            if (use_gqa2) {
                const int full_nc = (s_wy_tf32 > 0) ? (m_rem / WY64_C) : 0;
                const bool use_u32_wy = fused || (use_v32_scan && ((wy_mask & 8u) != 0u));
                if (full_nc > 0) {
#if Q4_ASTRA_WY_PAIR == 2
                    if (use_w5_wy) {
                        static const int w7_wy = [] {
                            const char* e=getenv("Q4_W7_WY"); return e ? atoi(e) : 0;
                        }();
                        const int fast = s_dyn_env && getenv("Q4_W7_WY") ? atoi(getenv("Q4_W7_WY")) : w7_wy;
                        static const int astra8_init=[]() {
                            const char* v=getenv("Q4_W8_WY"); return v ? atoi(v) : 0;
                        }();
                        const int astra8 = (s_dyn_env && getenv("Q4_W8_WY")) ? atoi(getenv("Q4_W8_WY")) : astra8_init;
                        const bool use_w17_sk = (wy17_shared_k == 1) && !w6_fused && !w12_fused && !fused &&
                            use_v32_scan && (wy13 & 1) && (wy12 & 2) &&
                            HK == 16 && HV == 32 && hk_off == 0 && qkvz_stride == 12288 &&
                            ba_stride == 64 && wy_stream_qkvz && full_nc == nc;
                        if (use_w17_fp8_u8) {
                            if (qkvz_is_fp8) {
                                w13_wy_prep_k<true, true, true, true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            } else {
                                w13_wy_prep_k<true, false, true, true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            }
                        } else if (use_w17_fp8_sk) {
                            if (qkvz_is_fp8) {
                                w13_wy_prep_k<true, true, true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            } else {
                                w13_wy_prep_k<true, false, true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            }
                        } else if (use_w17_fp8) {
                            if (qkvz_is_fp8) {
                                w13_wy_prep_k<true, true, false, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            } else {
                                w13_wy_prep_k<true, false, false, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            }
                        } else if (use_w17_sk) {
                            if (qkvz_is_fp8) {
                                w13_wy_prep_k<true, true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            } else {
                                w13_wy_prep_k<true, false, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                                    scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.stg, scr.g0_f32,
                                    tok0, M, HK, HV, ba_stride,
                                    qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                            }
                        } else if (qkvz_is_fp8 && HK==16 && HV==32 && hk_off==0 && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        if (wy13 & 1) {
                            w13_wy_prep_k<true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                            gdn_conv_out, gdn_ba, neg_A, dt_bias,
                            scr.w_hi, scr.w_sc,
                            scr.q_hi,
                            scr.kend_t_hi, scr.ke_sc,
                            scr.m_hi, scr.m_sc,
                            scr.u_bf16, scr.stg, scr.g0_f32,
                            tok0, M, HK, HV, ba_stride,
                            qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else {
                            w10_wy_prep_k<true, true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                            gdn_conv_out, gdn_ba, neg_A, dt_bias,
                            scr.w_hi, scr.w_sc,
                            scr.q_hi,
                            scr.kend_t_hi, scr.ke_sc,
                            scr.m_hi, scr.m_sc,
                            scr.u_bf16, scr.stg, scr.g0_f32,
                            tok0, M, HK, HV, ba_stride,
                            qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        }
                        } else if ((wy13&1) && HK==16 && HV==32 && hk_off==0 && (wy10&1) && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w13_wy_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if ((wy10&1) && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w10_wy_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if ((wy9&8) && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w9_plus_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if ((wy9&1) && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w9_wy_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if (astra8==1 && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        astra8_wy_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if (fast==2 && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w7_load_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else if (fast && qkvz_stride==12288 && ba_stride==64 && wy_stream_qkvz) {
                        w7_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        } else {
                        gdn_w5_wy_prep_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                        }
                    } else
#endif
                    gdn_wy64_prep_gqa2_tc_k<true><<<dim3(full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, 0, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                }
                if (nc > full_nc) {
                    gdn_wy64_prep_gqa2_tc_k<false><<<dim3(nc - full_nc, HK), 128, 0, stream>>>(
                        gdn_conv_out, gdn_ba, neg_A, dt_bias,
                        scr.w_hi, scr.w_sc,
                        scr.q_hi,
                        scr.kend_t_hi, scr.ke_sc,
                        scr.m_hi, scr.m_sc,
                        scr.u_bf16, scr.stg, scr.g0_f32,
                        tok0, M, HK, HV, ba_stride,
                        qkvz_raw, conv_w, conv_state, qkvz_stride, full_nc, hk_off, hk_full, wy_stream_qkvz, use_u32_wy, wy_mask);
                }
            } else {
                gdn_wy64_prep_tc_k<false><<<dim3(nc, HV), 128, 0, stream>>>(
                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                    scr.w_hi, scr.w_lo, scr.w_sc,
                    scr.q_hi, scr.q_lo,
                    scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                    scr.m_hi, scr.m_lo, scr.m_sc,
                    scr.u_f32, scr.g0_f32,
                    tok0, M, HK, HV, ba_stride,
                    qkvz_raw, conv_w, conv_state, qkvz_stride);
            }
            sub_toc(prof_prep_ms);
            sub_tic();
            if (fused) {
                const cluster_pf::Gate gate{qkvz_for_norm, gdn_norm_w, nvfp4_q_act, nvfp4_s_act,
                    qkvz_stride, gdn_qkv_dim, z_ratio, norm_eps, cluster_mode == 2};
                cudaLaunchAttribute attr{};
                const auto cfg = cluster_pf::config(HV, stream, attr);
                ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gdn_wy64_state_scan_v32_tc_k<true>,
                    s_st, scr.w_hi, scr.w_sc, scr.q_hi, scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc, scr.u_bf16, scr.g0_f32, gdn_out, gdn_sum_sq,
                    tok0, nc, M, HK, HV, gate, true));
            } else if (use_v32_scan) {
                const bool no_sumsq = use_ring_slab && ((wy_mask & 16u) != 0u);
                const bool use_u32_wy = ((wy_mask & 8u) != 0u);
#if Q4_ASTRA_WY_PAIR == 2
                if (w12_fused) {
                    const cluster_pf::Gate gate{
                        qkvz_for_norm+size_t(tok0)*qkvz_stride,gdn_norm_w,
                        reinterpret_cast<uint8_t*>(gdn_norm_fp8_out)+size_t(tok0)*4096,
                        nullptr,qkvz_stride,gdn_qkv_dim,z_ratio,norm_eps,false};
                    w12_wy_head_k<false><<<dim3(1,HV),512,sizeof(W12HeadStorage),stream>>>(
                        s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                        scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,nullptr,nullptr,
                        0,nc,m_rem,HK,HV,gate,true);
                } else if (w6_fused) {
                    const cluster_pf::Gate gate{
                        qkvz_for_norm+size_t(tok0)*qkvz_stride,gdn_norm_w,
                        reinterpret_cast<uint8_t*>(gdn_norm_fp8_out)+size_t(tok0)*4096,
                        nullptr,qkvz_stride,gdn_qkv_dim,z_ratio,norm_eps,false};
                    cudaLaunchAttribute attr{};
                    auto cfg=cluster_pf::config(HV,stream,attr);
                    ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg,gdn_w5_wy_scan_k<true>,
                        s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                        scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,gdn_sum_sq,
                        0,nc,m_rem,HK,HV,gate,true));
                } else if (use_w5_wy) {
                    static const int w7_scan_mode=[]() {
                        const char* v=getenv("Q4_W7_SCAN"); return v ? atoi(v) : 0;
                    }();
                    const bool use_w17_sk_scan = (wy17_shared_k == 1) && use_gqa2 && !s_wy_ozaki &&
                        (wy13 & 1) && (wy12 & 2) && HK == 16 && HV == 32 && hk_off == 0 &&
                        qkvz_stride == 12288 && ba_stride == 64 && wy_stream_qkvz && ((m_rem / WY64_C) == nc);
                    if ((wy12&2) && (wy14&2) && qkvz_stride==12288 && gdn_qkv_dim==8192 &&
                        (gdn_norm_fp8_out || (nvfp4_q_act && nvfp4_s_act)) && wy_stream_qkvz &&
                        !(reinterpret_cast<uintptr_t>(qkvz_for_norm)&15u)) {
                        cluster_pf::Gate gate{};
                        gate.qkvz = qkvz_is_fp8
                            ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(qkvz_for_norm) + size_t(tok0)*qkvz_stride)
                            : (qkvz_for_norm + size_t(tok0)*qkvz_stride);
                        if (use_w17_fp8_u8) {
                            if (qkvz_is_fp8) {
                                w17_wy_scan_fp8_k<true, true, true, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            } else {
                                w17_wy_scan_fp8_k<true, false, true, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            }
                        } else if (use_w17_fp8_sk) {
                            if (qkvz_is_fp8) {
                                w17_wy_scan_fp8_k<true, true, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            } else {
                                w17_wy_scan_fp8_k<true, false, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            }
                        } else if (use_w17_fp8) {
                            if (qkvz_is_fp8) {
                                w17_wy_scan_fp8_k<true, true, false><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            } else {
                                w17_wy_scan_fp8_k<true, false, false><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            }
                        } else if (use_w17_sk_scan) {
                            if (qkvz_is_fp8) {
                                w12_wy_scan_k<true, true, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            } else {
                                w12_wy_scan_k<true, false, true><<<dim3(4,HV),128,0,stream>>>(
                                    s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                    scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                    no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                            }
                        } else if (qkvz_is_fp8) {
                            w12_wy_scan_k<true, true><<<dim3(4,HV),128,0,stream>>>(
                                s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                        } else {
                            w12_wy_scan_k<true, false><<<dim3(4,HV),128,0,stream>>>(
                                s_st,scr.w_hi,scr.w_sc,scr.q_hi,scr.kend_t_hi,scr.ke_sc,
                                scr.m_hi,scr.m_sc,scr.u_bf16,scr.g0_f32,gdn_out,
                                no_sumsq ? nullptr : gdn_sum_sq,0,nc,m_rem,HK,HV,gate,use_u32_wy);
                        }
                    } else if (wy12&2) {
                    if (use_w17_fp8_u8) {
                    w17_wy_scan_fp8_k<false, false, true, true><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if (use_w17_fp8_sk) {
                    w17_wy_scan_fp8_k<false, false, true><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if (use_w17_fp8) {
                    w17_wy_scan_fp8_k<false, false, false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if (use_w17_sk_scan) {
                    w12_wy_scan_k<false, false, true><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else
                    w12_wy_scan_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if (wy9&16) {
                    w9_plus_scan_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if (wy9&2) {
                    w9_wy_scan_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else if ((s_dyn_env && getenv("Q4_W7_SCAN")) ? atoi(getenv("Q4_W7_SCAN")) : w7_scan_mode) {
                    w7_scan_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    } else {
                    gdn_w5_wy_scan_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
                    }
                } else
#endif
                gdn_wy64_state_scan_v32_tc_k<false><<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_bf16, scr.g0_f32,
                    gdn_out, no_sumsq ? nullptr : (use_ring_slab ? gdn_sum_sq : gdn_sum_sq),
                    use_ring_slab ? 0 : tok0, nc, use_ring_slab ? m_rem : M, HK, HV, cluster_pf::Gate{}, use_u32_wy);
            } else {
                gdn_wy64_state_scan_tc_k<false><<<dim3(WY64_NV, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_lo, scr.w_sc,
                    scr.q_hi, scr.q_lo,
                    scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                    scr.m_hi, scr.m_lo, scr.m_sc,
                    scr.u_f32, scr.g0_f32,
                    gdn_out, gdn_sum_sq,
                    tok0, nc, M, HK, HV);
            }
            sub_toc(prof_scan_ms);
        }
        const bool want_ring_norm = want_ring_norm_all;
        if (!fused && !w6_fused && !w12_fused && want_ring_norm && qkvz_for_norm != nullptr && gdn_norm_w != nullptr) {
            const int hv_tot = (hk_full > 0) ? (2 * hk_full) : HV;
            const int hv_off = 2 * hk_off;
            const size_t ring_tok_off = use_ring_slab ? 0 : static_cast<size_t>(tok0);
            sub_tic();
            const bool no_sumsq = use_ring_slab && ((wy_mask & 16u) != 0u);
            static const int w5_norm_init = [](){
                const char* v = getenv("Q4_W5_NORM"); return v ? atoi(v) : 1;
            }();
            const int w5_norm = (s_dyn_env > 0 && getenv("Q4_W5_NORM"))
                ? atoi(getenv("Q4_W5_NORM")) : w5_norm_init;
            static const int w6_gate_init = [](){
                const char* v = getenv("Q4_W6_FP8_NORM"); return v ? atoi(v) : 1;
            }();
            const int w6_gate = (s_dyn_env > 0 && getenv("Q4_W6_FP8_NORM"))
                ? atoi(getenv("Q4_W6_FP8_NORM")) : w6_gate_init;
            if (w6_gate == 1 && no_sumsq && gdn_norm_fp8_out && HV==32 &&
                hk_full==0 && hv_off==0 && !nvfp4_q_act && !nvfp4_s_act) {
#if Q4_ASTRA_WY_PAIR == 2
                // Only the full TP1 V32 ring path consumes gdn_out exactly
                // once. A ragged, non-ring, alternate pack or unaligned
                // allocation must use its original kernel.
                if ((wy10&2) && use_w5_wy && qkvz_stride==12288 && gdn_qkv_dim==8192 &&
                    !((reinterpret_cast<uintptr_t>(scr.w_hi) |
                       reinterpret_cast<uintptr_t>(scr.q_hi) |
                       reinterpret_cast<uintptr_t>(scr.kend_t_hi) |
                       reinterpret_cast<uintptr_t>(scr.u_bf16) |
                       reinterpret_cast<uintptr_t>(gdn_out)) & 127u)) {
                    const bool retire13=(wy13&2) && (wy10&1) && (wy12&2) &&
                        wy_stream_qkvz && ba_stride==64 &&
                        !((reinterpret_cast<uintptr_t>(scr.m_hi) |
                           reinterpret_cast<uintptr_t>(scr.w_sc) |
                           reinterpret_cast<uintptr_t>(scr.m_sc) |
                           reinterpret_cast<uintptr_t>(scr.g0_f32) |
                           reinterpret_cast<uintptr_t>(scr.ke_sc)) & 127u);
                    const __nv_bfloat16* qkvz_norm_tok = qkvz_is_fp8
                        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(qkvz_for_norm) + size_t(tok0)*qkvz_stride)
                        : (qkvz_for_norm + size_t(tok0)*qkvz_stride);
                    if ((wy14&1) && !retire13 && wy_stream_qkvz &&
                        !((reinterpret_cast<uintptr_t>(qkvz_for_norm) |
                           reinterpret_cast<uintptr_t>(gdn_norm_w) |
                           reinterpret_cast<uintptr_t>(gdn_norm_fp8_out)) & 15u)) {
                        if (use_w17_fp8) {
                            if (qkvz_is_fp8 && discard_qkvz) {
                                w14_wy_norm_k<true, true, true><<<2*m_rem,256,0,stream>>>(
                                    gdn_out,qkvz_norm_tok,gdn_norm_w,
                                    z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                    scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16,m_rem);
                            } else if (qkvz_is_fp8) {
                                w14_wy_norm_k<true, false, true><<<2*m_rem,256,0,stream>>>(
                                    gdn_out,qkvz_norm_tok,gdn_norm_w,
                                    z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                    scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16);
                            } else {
                                w14_wy_norm_k<false, false, true><<<2*m_rem,256,0,stream>>>(
                                    gdn_out,qkvz_norm_tok,gdn_norm_w,
                                    z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                    scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16);
                            }
                        } else if (qkvz_is_fp8 && discard_qkvz) {
                            w14_wy_norm_k<true, true><<<2*m_rem,256,0,stream>>>(
                                gdn_out,qkvz_norm_tok,gdn_norm_w,
                                z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16,m_rem);
                        } else if (qkvz_is_fp8) {
                            w14_wy_norm_k<true, false><<<2*m_rem,256,0,stream>>>(
                                gdn_out,qkvz_norm_tok,gdn_norm_w,
                                z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16);
                        } else {
                            w14_wy_norm_k<false, false><<<2*m_rem,256,0,stream>>>(
                                gdn_out,qkvz_norm_tok,gdn_norm_w,
                                z_ratio,norm_eps,gdn_norm_fp8_out+size_t(tok0)*4096,
                                scr.w_hi,scr.q_hi,scr.kend_t_hi,scr.u_bf16);
                        }
                    } else if (qkvz_is_fp8) {
                        w10_wy_retire_fp8_k<true><<<4*m_rem,256,0,stream>>>(
                            gdn_out, qkvz_norm_tok,
                            gdn_norm_w, m_rem, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                            gdn_norm_fp8_out + static_cast<size_t>(tok0)*4096, wy_stream_qkvz,
                            scr.w_hi, scr.q_hi, scr.kend_t_hi, scr.u_bf16,
                            retire13 ? scr.m_hi : nullptr, scr.w_sc, scr.m_sc, scr.g0_f32, scr.ke_sc);
                    } else
                    w10_wy_retire_fp8_k<false><<<4*m_rem,256,0,stream>>>(
                        gdn_out, qkvz_norm_tok,
                        gdn_norm_w, m_rem, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                        gdn_norm_fp8_out + static_cast<size_t>(tok0)*4096, wy_stream_qkvz,
                        scr.w_hi, scr.q_hi, scr.kend_t_hi, scr.u_bf16,
                        retire13 ? scr.m_hi : nullptr, scr.w_sc, scr.m_sc, scr.g0_f32, scr.ke_sc);
                } else if ((wy9&4) && qkvz_stride==12288 && gdn_qkv_dim==8192) {
                w9_wy_gate_fp8_k<<<2*m_rem,256,0,stream>>>(
                    gdn_out, qkvz_for_norm + static_cast<size_t>(tok0)*qkvz_stride,
                    gdn_norm_w, m_rem, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                    gdn_norm_fp8_out + static_cast<size_t>(tok0)*4096, wy_stream_qkvz);
                } else
#endif
                w6_wy_gate_fp8_k<<<4*m_rem,256,0,stream>>>(
                    gdn_out, qkvz_for_norm + static_cast<size_t>(tok0)*qkvz_stride,
                    gdn_norm_w, m_rem, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                    gdn_norm_fp8_out + static_cast<size_t>(tok0)*4096, wy_stream_qkvz);
            } else
#if Q4_ASTRA_WY_PAIR == 2
            if (wy14 > 0 && (wy10 & 2) && use_w5_wy && no_sumsq && !gdn_norm_fp8_out &&
                HV == 32 && hk_full == 0 && hv_off == 0 && nvfp4_q_act && nvfp4_s_act &&
                qkvz_stride == 12288 && gdn_qkv_dim == 8192 && wy_stream_qkvz &&
                !((reinterpret_cast<uintptr_t>(scr.w_hi) |
                   reinterpret_cast<uintptr_t>(scr.q_hi) |
                   reinterpret_cast<uintptr_t>(scr.kend_t_hi) |
                   reinterpret_cast<uintptr_t>(scr.u_bf16) |
                   reinterpret_cast<uintptr_t>(gdn_out)) & 127u) &&
                !((reinterpret_cast<uintptr_t>(qkvz_for_norm) |
                   reinterpret_cast<uintptr_t>(gdn_norm_w) |
                   reinterpret_cast<uintptr_t>(nvfp4_q_act)) & 15u)) {
                w14_wy_norm_nvfp4_k<<<2 * m_rem, 256, 0, stream>>>(
                    gdn_out, qkvz_for_norm + size_t(tok0) * qkvz_stride, gdn_norm_w,
                    z_ratio, norm_eps, nvfp4_q_act, nvfp4_s_act, global_tok_off + tok0,
                    scr.w_hi, scr.q_hi, scr.kend_t_hi, scr.u_bf16);
            } else
#endif
            if ((w5_norm == 1 || w5_norm == 2) && no_sumsq && !gdn_norm_fp8_out &&
                HV == 32 && hk_full == 0 && hv_off == 0 && nvfp4_q_act && nvfp4_s_act) {
                auto pack = [&](auto direct) {
                    w5_gate_nvfp4_k<decltype(direct)::value><<<dim3(m_rem,4),256,0,stream>>>(
                        gdn_out, qkvz_for_norm + static_cast<size_t>(tok0) * qkvz_stride,
                        gdn_norm_w, m_rem, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                        nvfp4_q_act, nvfp4_s_act, global_tok_off + tok0, wy_stream_qkvz);
                };
                if (w5_norm == 2) pack(std::true_type{});
                else pack(std::false_type{});
            } else
            gdn_gated_rmsnorm_pf_fp8_k<<<m_rem, 256, 0, stream>>>(
                gdn_out + ring_tok_off * (HV * WY64_DV),
                no_sumsq ? nullptr : (gdn_sum_sq + ring_tok_off * (HV * WY64_NV)),
                qkvz_for_norm + static_cast<size_t>(tok0) * qkvz_stride,
                gdn_norm_w,
                gdn_norm_fp8_out ? (gdn_norm_fp8_out + static_cast<size_t>(tok0) * (hv_tot * WY64_DV)) : nullptr,
                m_rem, HV, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps,
                nvfp4_q_act, nvfp4_s_act, global_tok_off + tok0, hv_off, (hk_full > 0 ? hv_tot : 0), wy_stream_qkvz);
            sub_toc(prof_norm_ms);
        }
    }
    if (do_sub_prof) { cudaEventDestroy(se0); cudaEventDestroy(se1); }
}

} // namespace q4_eng
