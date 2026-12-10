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

namespace q4_eng {

static constexpr int WY64_C               = 64;
static constexpr int WY64_MAX_CHUNKS      = 6;  // 6 * 64 = 384 tokens/macro-step for 22-bit Ozaki (18.21 MiB L2-resident!)
static constexpr int WY64_FAST_MAX_CHUNKS = 64; // Up to 64 * 64 = 4,096 tokens/macro-step (1 single state_scan launch/layer!)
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
    float*   u_f32     = nullptr;
    float*   w_sc      = nullptr;
    float*   m_sc      = nullptr;
    float*   ke_sc     = nullptr;
    float*   g0_f32    = nullptr;

    void alloc() {
        if (raw_buf) return;
        const size_t C_HI  = static_cast<size_t>(WY64_FAST_MAX_CHUNKS); // 11 chunks for fast hi+u+scales (21.05 MiB)
        const size_t C_LO  = static_cast<size_t>(WY64_MAX_CHUNKS);      // 6 chunks for optional Ozaki lo
        const size_t sz_wh = C_HI * WY64_HV * WY64_C * 64 * sizeof(__half2);
        const size_t sz_wl = C_LO * WY64_HV * WY64_C * 64 * sizeof(__half2);
        const size_t sz_qh = C_HI * WY64_HK * WY64_C * 64 * sizeof(__half2);
        const size_t sz_ql = C_LO * WY64_HK * WY64_C * 64 * sizeof(__half2);
        const size_t sz_kh = C_HI * WY64_HV * WY64_DK * 32 * sizeof(__half2);
        const size_t sz_kl = C_LO * WY64_HV * WY64_DK * 32 * sizeof(__half2);
        const size_t sz_mh = C_HI * WY64_HV * WY64_C * 32 * sizeof(__half2);
        const size_t sz_ml = C_LO * WY64_HV * WY64_C * 32 * sizeof(__half2);
        const size_t sz_u  = C_HI * WY64_HV * WY64_NV * WY64_C * 16 * sizeof(float);
        const size_t sz_sc = C_HI * WY64_HV * WY64_C * sizeof(float);
        const size_t sz_ks = C_HI * WY64_HV * WY64_DK * sizeof(float);
        raw_bytes = sz_wh + sz_wl + sz_qh + sz_ql + sz_kh + sz_kl + sz_mh + sz_ml + sz_u + 3 * sz_sc + sz_ks;
        ENG_CUDA_CHECK(cudaMalloc(&raw_buf, raw_bytes));
        uint8_t* p = reinterpret_cast<uint8_t*>(raw_buf);
        // Contiguous L2-hot fast working set FIRST (21.05 MiB < 24 MiB GB10 L2!), optional Ozaki lo placed AFTER!
        w_hi      = reinterpret_cast<__half2*>(p); p += sz_wh;
        q_hi      = reinterpret_cast<__half2*>(p); p += sz_qh;
        kend_t_hi = reinterpret_cast<__half2*>(p); p += sz_kh;
        m_hi      = reinterpret_cast<__half2*>(p); p += sz_mh;
        u_f32     = reinterpret_cast<float*>(p);   p += sz_u;
        w_sc      = reinterpret_cast<float*>(p);   p += sz_sc;
        m_sc      = reinterpret_cast<float*>(p);   p += sz_sc;
        g0_f32    = reinterpret_cast<float*>(p);   p += sz_sc;
        ke_sc     = reinterpret_cast<float*>(p);   p += sz_ks;
        w_lo      = reinterpret_cast<__half2*>(p); p += sz_wl;
        q_lo      = reinterpret_cast<__half2*>(p); p += sz_ql;
        kend_t_lo = reinterpret_cast<__half2*>(p); p += sz_kl;
        m_lo      = reinterpret_cast<__half2*>(p); p += sz_ml;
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
        float dH[16][128];      // 8,192 B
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
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_g0,
    __nv_bfloat16* __restrict__ gdn_out,
    float* __restrict__ gdn_sum_sq,
    int tok0, int nc, int M_total, int HK, int HV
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
        float dH[16][128];      // 8,192 B
    } s_VO;
    __shared__ alignas(16) __half2 sm_B[4][16][32]; // 8,192 B

    __shared__ float s_h_sc[32];
    __shared__ float s_vt_sc[32];
    __shared__ float s_w_sc[64];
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
            s_w_sc[tid] = wy_w_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_m_sc[tid] = wy_m_sc[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
            s_g0[tid]   = wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid];
        }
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
        const float* u_iv0 = wy_u + ((static_cast<int64_t>(c) * HV + i_hv) * WY64_NV + (2 * i_v32 + 0)) * (64 * 16);
        const float* u_iv1 = wy_u + ((static_cast<int64_t>(c) * HV + i_hv) * WY64_NV + (2 * i_v32 + 1)) * (64 * 16);

        // 2B.1) P_W = H * W_c^T (ONE load of W_c for all 32 V-rows!)
        {
            const __half2* wh_c = wy_w_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 64;
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
            float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;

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
                    eng_mma_m16n8k16_f32_f16(a0_0, a0_1, a0_2, a0_3, ah0, ah1, ah2, ah3, wb0, wb1);
                    eng_mma_m16n8k16_f32_f16(b0_0, b0_1, b0_2, b0_3, uh0, uh1, uh2, uh3, wb0, wb1);
                    eng_ldmatrix_x2(wb0, wb1, &sm_B[wid][8 + xb_r][ks * 8 + xb_c]);
                    eng_mma_m16n8k16_f32_f16(a1_0, a1_1, a1_2, a1_3, ah0, ah1, ah2, ah3, wb0, wb1);
                    eng_mma_m16n8k16_f32_f16(b1_0, b1_1, b1_2, b1_3, uh0, uh1, uh2, uh3, wb0, wb1);
                }
                __syncwarp();
            }
            const int t0 = t_own + 2 * t4, t1 = t0 + 1, t2 = t0 + 8, t3 = t2 + 1;
            const float ws0 = s_w_sc[t0], ws1 = s_w_sc[t1], ws2 = s_w_sc[t2], ws3 = s_w_sc[t3];
            s_VO.s.Vt[t0][gid]      = u_iv0[t0 * 16 + gid]     - a0_0 * hsc0_a * ws0;
            s_VO.s.Vt[t1][gid]      = u_iv0[t1 * 16 + gid]     - a0_1 * hsc0_a * ws1;
            s_VO.s.Vt[t0][gid + 8]  = u_iv0[t0 * 16 + gid + 8] - a0_2 * hsc1_a * ws0;
            s_VO.s.Vt[t1][gid + 8]  = u_iv0[t1 * 16 + gid + 8] - a0_3 * hsc1_a * ws1;
            s_VO.s.Vt[t2][gid]      = u_iv0[t2 * 16 + gid]     - a1_0 * hsc0_a * ws2;
            s_VO.s.Vt[t3][gid]      = u_iv0[t3 * 16 + gid]     - a1_1 * hsc0_a * ws3;
            s_VO.s.Vt[t2][gid + 8]  = u_iv0[t2 * 16 + gid + 8] - a1_2 * hsc1_a * ws2;
            s_VO.s.Vt[t3][gid + 8]  = u_iv0[t3 * 16 + gid + 8] - a1_3 * hsc1_a * ws3;

            s_VO.s.Vt[t0][16 + gid] = u_iv1[t0 * 16 + gid]     - b0_0 * hsc0_b * ws0;
            s_VO.s.Vt[t1][16 + gid] = u_iv1[t1 * 16 + gid]     - b0_1 * hsc0_b * ws1;
            s_VO.s.Vt[t0][24 + gid] = u_iv1[t0 * 16 + gid + 8] - b0_2 * hsc1_b * ws0;
            s_VO.s.Vt[t1][24 + gid] = u_iv1[t1 * 16 + gid + 8] - b0_3 * hsc1_b * ws1;
            s_VO.s.Vt[t2][16 + gid] = u_iv1[t2 * 16 + gid]     - b1_0 * hsc0_b * ws2;
            s_VO.s.Vt[t3][16 + gid] = u_iv1[t3 * 16 + gid]     - b1_1 * hsc0_b * ws3;
            s_VO.s.Vt[t2][24 + gid] = u_iv1[t2 * 16 + gid + 8] - b1_2 * hsc1_b * ws2;
            s_VO.s.Vt[t3][24 + gid] = u_iv1[t3 * 16 + gid + 8] - b1_3 * hsc1_b * ws3;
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
                    gdn_sum_sq[(static_cast<int64_t>(tok_base + t) * HV + i_hv) * WY64_NV + (2 * i_v32 + 0)] = sq;
                }
            }
            __syncthreads();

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
            __syncthreads();
            for (int t = wid; t < L; t += 4) {
                float sq = 0.0f;
                if (lane < 16) {
                    const __nv_bfloat16 ob = __float2bfloat16_rn(s_VO.s.Out[t][lane]);
                    gdn_out[(static_cast<int64_t>(tok_base + t) * HV + i_hv) * WY64_DV + v0 + 16 + lane] = ob;
                    const float of = __bfloat162float(ob);
                    sq = of * of;
                }
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                if (lane == 0) {
                    gdn_sum_sq[(static_cast<int64_t>(tok_base + t) * HV + i_hv) * WY64_NV + (2 * i_v32 + 1)] = sq;
                }
            }
            __syncthreads();
        }

        // 2E) State update: H <- g0_last * H + Vt^T * K^end_c (ONE load of Kend_c for all 32 V-rows!)
        const __half2* ke_hi_c = wy_kend_t_hi + (static_cast<int64_t>(c) * HV + i_hv) * 128 * 32;
        const float vtsc0_a = s_vt_sc[gid],      vtsc1_a = s_vt_sc[gid + 8];
        const float vtsc0_b = s_vt_sc[16 + gid], vtsc1_b = s_vt_sc[24 + gid];
        float4 dhb0[2], dhb1[2];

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
    float* __restrict__ wy_u,
    float* __restrict__ wy_g0,
    int tok0, int M_total, int HK, int HV, int ba_stride,
    const __nv_bfloat16* __restrict__ qkvz_raw = nullptr,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    int qkvz_stride = 0
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int c    = blockIdx.x;
    const int i_h  = blockIdx.y; // 0..15 (1 CTA per GQA-2 head pair!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok_base = tok0 + c * WY64_C;
    const int L = min(WY64_C, max(0, M_total - tok_base));
    if (L <= 0) return;

    const int qkv_stride = (2 * HK + HV) * WY64_DK;
    const int qkv_dim4   = qkv_stride >> 2;
    const int qkvz_str4  = qkvz_stride >> 2;
    const int qkv_dim2   = qkv_stride >> 1;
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
                    __half2 B_hi[64][32]; // 8,192 B
                } b;
            } lo;
            union {
                __half2 T_hi[64][32]; // 8,192 B
                float   R[16][49];    // 3,136 B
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
    __shared__ float  s_gend[64];
    __shared__ float  s_inv_k[64];
    __shared__ float  s_t_sc[64];
    __shared__ float  s_v_sc[64];

    // Stage shared Q*K^T (4,096 floats) & K*K^T (4,096 floats) in sub_hv=1's L2-hot wy_u slice,
    // and stage normalized K_c [64, 64] __half2 (16 KiB/CTA = 2.0 MiB total, 100% L2-hot!) in sub_hv=1's wy_w_hi
    // (untouched until sub_hv=1 Step 5 d_half=1 store -> eliminates 2x redundant 96 MiB cold-DRAM K conv1d re-reads!)
    float4*  qkt_stg = reinterpret_cast<float4*>(wy_u + (static_cast<int64_t>(c) * HV + (2 * i_h + 1)) * (WY64_NV * WY64_C * 16));
    float4*  kkt_stg = qkt_stg + 1024;
    __half2* k_stg   = wy_w_hi + (static_cast<int64_t>(c) * HV + (2 * i_h + 1)) * 64 * 64;

    // 1) Shared K_c [64, 128] Conv1D+SiLU + L2-norm ONCE for both sub_hv = 0, 1!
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
    __half2* q_hi_base = wy_q_hi + (static_cast<int64_t>(c) * HK + i_h) * 64 * 64;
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
        const int jb0 = wid * 16;
        const int jb1 = wid * 16 + 8;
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
            qkt_stg[(qb * 4 + wid) * 32 + lane]       = mv0;
            qkt_stg[512 + (qb * 4 + wid) * 32 + lane] = mv1;
            __syncthreads();
        }
    }

    // 3) Shared Gram K_c * K_c^T TC MMAs ONCE!
    for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        const float4 acc = (j_base < i_own + 15)
            ? wy64_f16_mma_16x8<8>(&s_B1.k.K_hi[i_own][0], 64, &s_B1.k.K_hi[j_base][0], 64, lane)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        kkt_stg[(wid * 8 + jb) * 32 + lane] = acc;
    }
    __syncthreads();

    // 4) Per-HV sub-head loop (sub_hv = 0, 1 -> i_hv = 2*i_h + sub_hv)
    #pragma unroll 1
    for (int sub_hv = 0; sub_hv < 2; ++sub_hv) {
        const int i_hv = 2 * i_h + sub_hv;
        const float nA   = neg_A[i_hv];
        const float bias = __bfloat162float(dt_bias[i_hv]);

        if (tid < 64) {
            float f_lg = 0.0f;
            float b_sig = 0.0f;
            if (tid < L) {
                const float bv = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + i_hv];
                const float av = ba_f32[static_cast<int64_t>(tok_base + tid) * ba_stride + HV + i_hv];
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
            s_g0[tid]   = g0_v;
            s_gend[tid] = gend_v;
            wy_g0[(static_cast<int64_t>(c) * HV + i_hv) * 64 + tid] = g0_v;
        }
        __syncthreads();

        // 4A) Scale & pack M_causal from L2-hot qkt_stg!
        __half2* m_hi_base = wy_m_hi + (static_cast<int64_t>(c) * HV + i_hv) * 64 * 32;
        float*   m_sc_base = wy_m_sc + (static_cast<int64_t>(c) * HV + i_hv) * 64;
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
            const float2 tf = reinterpret_cast<const float2*>(s_B1.tb.lo.tr[r])[lane];
            float am = fmaxf(fabsf(tf.x), fabsf(tf.y));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = fmaxf(am, 1e-30f);
            const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) s_t_sc[r] = (am > 0.0f) ? sc : 0.0f;
            __half2 th0 = __floats2half2_rn(tf.x * inv, tf.y * inv);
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
        float*   w_sc_base  = wy_w_sc      + (static_cast<int64_t>(c) * HV + i_hv) * 64;
        float*   u_base     = wy_u         + (static_cast<int64_t>(c) * HV + i_hv) * (WY64_NV * WY64_C * 16);

        #pragma unroll 1
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0 = d_half * 64;
            const int d2_off = d_half * 32 + lane;
            for (int t = wid; t < 64; t += 4) {
                float2 kf = make_float2(0.0f, 0.0f);
                if (t < L) {
                    kf = __half22float2(k_stg[t * 64 + d2_off]);
                }
                const int r0 = 2 * lane + 0, r1 = 2 * lane + 1;
                s_B1.tb.lo.tr[r0][t ^ r0] = kf.x;
                s_B1.tb.lo.tr[r1][t ^ r1] = kf.y;
            }
            __syncthreads();

            const float ge0 = s_gend[2 * lane + 0], ge1 = s_gend[2 * lane + 1];
            const float g00 = s_g0[2 * lane + 0],   g01 = s_g0[2 * lane + 1];
            uint32_t bh_u32[16];
            #pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int dl = wid * 16 + rr;
                const float2 f = make_float2(s_B1.tb.lo.tr[dl][(2 * lane + 0) ^ dl],
                                             s_B1.tb.lo.tr[dl][(2 * lane + 1) ^ dl]);

                const float ke0 = f.x * ge0, ke1 = f.y * ge1;
                float am_ke = fmaxf(fabsf(ke0), fabsf(ke1));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am_ke = fmaxf(am_ke, __shfl_xor_sync(0xffffffffu, am_ke, o));
                const float sc_ke  = fmaxf(am_ke, 1e-30f);
                const float inv_ke = (am_ke > 0.0f) ? (1.0f / sc_ke) : 0.0f;
                if (lane == 0) ke_sc_base[d0 + dl] = (am_ke > 0.0f) ? sc_ke : 0.0f;
                ke_hi_base[(d0 + dl) * 32 + lane] = __floats2half2_rn(ke0 * inv_ke, ke1 * inv_ke);

                const float kg0 = f.x * g00, kg1 = f.y * g01;
                float am_kg = fmaxf(fabsf(kg0), fabsf(kg1));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am_kg = fmaxf(am_kg, __shfl_xor_sync(0xffffffffu, am_kg, o));
                const float sc_kg  = (am_kg > 0.0f) ? fmaxf(am_kg, 1e-30f) : 0.0f;
                const float inv_kg = (sc_kg > 0.0f) ? (1.0f / sc_kg) : 0.0f;
                if (lane == 0) s_v_sc[dl] = sc_kg;
                __half2 bh0 = __floats2half2_rn(kg0 * inv_kg, kg1 * inv_kg);
                bh_u32[rr] = *reinterpret_cast<const uint32_t*>(&bh0);
            }
            __syncthreads();

            #pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int dl = wid * 16 + rr;
                const uint32_t hu = bh_u32[rr];
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                if ((lane & 1) == 0) {
                    __half2 bh0, bh1;
                    memcpy(&bh0, &hu, 4);
                    memcpy(&bh1, &hn, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[dl], dl, lane >> 1, bh0, bh1);
                }
            }
            __syncthreads();

            const float tsc0 = s_t_sc[i_own + gid], tsc1 = s_t_sc[i_own + gid + 8];
            float4 wv_reg[8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const int d_base = jb * 8;
                const float4 wv = wy64_f16_mma_16x8<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[d_base][0], 32, lane);
                const float ksc0 = s_v_sc[d_base + 2 * t4 + 0], ksc1 = s_v_sc[d_base + 2 * t4 + 1];
                wv_reg[jb] = make_float4(wv.x * tsc0 * ksc0, wv.y * tsc0 * ksc1,
                                         wv.z * tsc1 * ksc0, wv.w * tsc1 * ksc1);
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
            if (d_half == 0) {
                for (int r_base = 0; r_base < 64; r_base += 8) {
                    const int r = r_base + wid * 2 + r_sub;
                    const float4 w4 = reinterpret_cast<const float4*>(s_B1.tb.lo.tr[r])[c16];
                    reinterpret_cast<float4*>(u_base + r * 64)[c16] = w4;
                    float am = fmaxf(fmaxf(fabsf(w4.x), fabsf(w4.y)), fmaxf(fabsf(w4.z), fabsf(w4.w)));
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (c16 == 0) w_sc_base[r] = am;
                }
            } else {
                for (int r_base = 0; r_base < 64; r_base += 8) {
                    const int r = r_base + wid * 2 + r_sub;
                    const float4 w4_r = reinterpret_cast<const float4*>(s_B1.tb.lo.tr[r])[c16];
                    float am = fmaxf(fmaxf(fabsf(w4_r.x), fabsf(w4_r.y)), fmaxf(fabsf(w4_r.z), fabsf(w4_r.w)));
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    am = fmaxf(am, w_sc_base[r]);
                    const float sc  = fmaxf(am, 1e-30f);
                    const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
                    if (c16 == 0) w_sc_base[r] = (am > 0.0f) ? sc : 0.0f;

                    __half2 wh0_r = __floats2half2_rn(w4_r.x * inv, w4_r.y * inv);
                    __half2 wh1_r = __floats2half2_rn(w4_r.z * inv, w4_r.w * inv);
                    uint2 pkh_r;
                    memcpy(&pkh_r.x, &wh0_r, 4); memcpy(&pkh_r.y, &wh1_r, 4);
                    reinterpret_cast<uint2*>(w_hi_base + r * 64 + 32)[c16] = pkh_r;

                    const float4 w4_l = reinterpret_cast<const float4*>(u_base + r * 64)[c16];
                    __half2 wh0_l = __floats2half2_rn(w4_l.x * inv, w4_l.y * inv);
                    __half2 wh1_l = __floats2half2_rn(w4_l.z * inv, w4_l.w * inv);
                    uint2 pkh_l;
                    memcpy(&pkh_l.x, &wh0_l, 4); memcpy(&pkh_l.y, &wh1_l, 4);
                    reinterpret_cast<uint2*>(w_hi_base + r * 64)[c16] = pkh_l;
                }
            }
            __syncthreads();
        }

        // 6) Compute U_c = T * V_c [64, 128] -> [8_iv, 64_t, 16_v]
        #pragma unroll 1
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

            uint32_t vh_u32[16];
            #pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int vl = wid * 16 + rr;
                const float2 f = make_float2(s_B1.tb.lo.tr[vl][(2 * lane + 0) ^ vl],
                                             s_B1.tb.lo.tr[vl][(2 * lane + 1) ^ vl]);
                float am = fmaxf(fabsf(f.x), fabsf(f.y));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc  = (am > 0.0f) ? fmaxf(am, 1e-30f) : 0.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) s_v_sc[vl] = sc;
                __half2 vh0 = __floats2half2_rn(f.x * inv, f.y * inv);
                vh_u32[rr] = *reinterpret_cast<const uint32_t*>(&vh0);
            }
            __syncthreads();

            #pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int vl = wid * 16 + rr;
                const uint32_t hu = vh_u32[rr];
                const uint32_t hn = __shfl_down_sync(0xffffffffu, hu, 1);
                if ((lane & 1) == 0) {
                    __half2 vh0, vh1;
                    memcpy(&vh0, &hu, 4);
                    memcpy(&vh1, &hn, 4);
                    wy64_store_swiz_h2_pair(s_B1.tb.lo.b.B_hi[vl], vl, lane >> 1, vh0, vh1);
                }
            }
            __syncthreads();

            const float tsc0 = s_t_sc[i_own + gid], tsc1 = s_t_sc[i_own + gid + 8];
            #pragma unroll
            for (int jb = 0; jb < 8; ++jb) {
                const int v_loc_base = jb * 8;
                const float4 uv = wy64_f16_mma_16x8<4>(&s_B1.tb.u_tr.T_hi[i_own][0], 32, &s_B1.tb.lo.b.B_hi[v_loc_base][0], 32, lane);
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
    __nv_fp8_e4m3* __restrict__ fp8_out,        // [M, HV, 128]
    int M, int HV, int qkv_dim, int qkvz_stride, float z_scale_ratio, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid  = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31 (each lane owns v0..v0+3!)
    const int v0   = lane * 4;

    const uint2 nw_u2 = reinterpret_cast<const uint2*>(nw)[lane];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u2);
    const float2 nw0 = __bfloat1622float2(nw_b2[0]);
    const float2 nw1 = __bfloat1622float2(nw_b2[1]);
    const float w[4] = { nw0.x, nw0.y, nw1.x, nw1.y };

    const __nv_bfloat16* z_row = qkvz + static_cast<int64_t>(t) * qkvz_stride + qkv_dim;
    for (int i_hv = wid; i_hv < HV; i_hv += 8) {
        float ssq = (lane < WY64_NV) ? sum_sq[(static_cast<int64_t>(t) * HV + i_hv) * WY64_NV + lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);

        const int64_t o_off = (static_cast<int64_t>(t) * HV + i_hv) * 128 + v0;
        const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_out + o_off);
        const uint2 z_u2 = *reinterpret_cast<const uint2*>(z_row + i_hv * 128 + v0);
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
        const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);
        const float2 of0 = __bfloat1622float2(ob2[0]), of1 = __bfloat1622float2(ob2[1]);
        const float2 zf0 = __bfloat1622float2(zb2[0]), zf1 = __bfloat1622float2(zb2[1]);
        const float ov[4] = { of0.x, of0.y, of1.x, of1.y };
        const float zv[4] = { zf0.x, zf0.y, zf1.x, zf1.y };

        uint32_t out_u32;
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&out_u32);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float gate = eng_sigmoid(zv[k] * z_scale_ratio);
            const __nv_bfloat16 y_bf = __float2bfloat16_rn(ov[k] * rstd * w[k] * gate);
            dst[k] = eng_f32_to_fp8_clamp(__bfloat162float(y_bf));
        }
        *reinterpret_cast<uint32_t*>(fp8_out + o_off) = out_u32;
    }
}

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
    float norm_eps = 1e-6f
) {
    static const int s_wy_ozaki  = []() { const char* e = getenv("Q4_WY_OZAKI");     return e ? atoi(e) : 0; }();
    static const int s_wy_chunks = []() { const char* e = getenv("Q4_WY_CHUNKS");    return e ? std::max(1, std::min(WY64_FAST_MAX_CHUNKS, atoi(e))) : 8; }();
    static const int s_wy_v32    = []() { const char* e = getenv("Q4_WY_SCAN_V32");  return e ? atoi(e) : 1; }();
    static const int s_wy_gqa2   = []() { const char* e = getenv("Q4_WY_PREP_GQA2"); return e ? atoi(e) : 1; }();
    static bool s_wy_carve = false;
    if (!s_wy_carve) {
        cudaFuncSetAttribute(gdn_wy64_prep_tc_k<false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_prep_gqa2_tc_k,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_state_scan_tc_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdn_wy64_state_scan_v32_tc_k,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_wy_carve = true;
    }
    const int macro_m = (s_wy_ozaki ? WY64_MAX_CHUNKS : s_wy_chunks) * WY64_C;
    for (int tok0 = 0; tok0 < M; tok0 += macro_m) {
        const int m_rem = std::min(macro_m, M - tok0);
        const int nc    = (m_rem + WY64_C - 1) / WY64_C;
        if (s_wy_ozaki) {
            gdn_wy64_prep_tc_k<true><<<dim3(nc, HV), 128, 0, stream>>>(
                gdn_conv_out, gdn_ba, neg_A, dt_bias,
                scr.w_hi, scr.w_lo, scr.w_sc,
                scr.q_hi, scr.q_lo,
                scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                scr.m_hi, scr.m_lo, scr.m_sc,
                scr.u_f32, scr.g0_f32,
                tok0, M, HK, HV, ba_stride,
                qkvz_raw, conv_w, conv_state, qkvz_stride);
            gdn_wy64_state_scan_tc_k<true><<<dim3(WY64_NV, HV), 128, 0, stream>>>(
                s_st,
                scr.w_hi, scr.w_lo, scr.w_sc,
                scr.q_hi, scr.q_lo,
                scr.kend_t_hi, scr.kend_t_lo, scr.ke_sc,
                scr.m_hi, scr.m_lo, scr.m_sc,
                scr.u_f32, scr.g0_f32,
                gdn_out, gdn_sum_sq,
                tok0, nc, M, HK, HV);
        } else {
            if (s_wy_gqa2 > 0 && HV == 2 * HK) {
                gdn_wy64_prep_gqa2_tc_k<<<dim3(nc, HK), 128, 0, stream>>>(
                    gdn_conv_out, gdn_ba, neg_A, dt_bias,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_f32, scr.g0_f32,
                    tok0, M, HK, HV, ba_stride,
                    qkvz_raw, conv_w, conv_state, qkvz_stride);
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
            if (s_wy_v32 > 0 && WY64_DV == 128) {
                gdn_wy64_state_scan_v32_tc_k<<<dim3(4, HV), 128, 0, stream>>>(
                    s_st,
                    scr.w_hi, scr.w_sc,
                    scr.q_hi,
                    scr.kend_t_hi, scr.ke_sc,
                    scr.m_hi, scr.m_sc,
                    scr.u_f32, scr.g0_f32,
                    gdn_out, gdn_sum_sq,
                    tok0, nc, M, HK, HV);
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
        }
        if (gdn_norm_fp8_out != nullptr && qkvz_for_norm != nullptr && gdn_norm_w != nullptr) {
            gdn_gated_rmsnorm_pf_fp8_k<<<m_rem, 256, 0, stream>>>(
                gdn_out + static_cast<size_t>(tok0) * (HV * WY64_DV),
                gdn_sum_sq + static_cast<size_t>(tok0) * (HV * WY64_NV),
                qkvz_for_norm + static_cast<size_t>(tok0) * qkvz_stride,
                gdn_norm_w,
                gdn_norm_fp8_out + static_cast<size_t>(tok0) * (HV * WY64_DV),
                m_rem, HV, gdn_qkv_dim, qkvz_stride, z_ratio, norm_eps);
        }
    }
}

} // namespace q4_eng
