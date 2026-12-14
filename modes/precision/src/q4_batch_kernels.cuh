// ALDRISE Engine Q4 — Continuous-Batched B=1..4 Packed M<=24 Kernels (Stage 2D)
#pragma once
#include "q4_core_kernels.cuh"
#include "q4_arch_kernels.cuh"

namespace q4_eng {

// Increment E3: 128-bit uint4 (8 BF16/thread) Continuous-Batched GDN Conv1D + SiLU + Per-Slot Lazy Commit!
__global__ void gdn_conv1d_silu_batched_k(
    const __nv_bfloat16* __restrict__ qkvz,           // [B*M_b, qkvz_stride]
    const __nv_bfloat16* __restrict__ w,              // [4, qkv_dim]
    __nv_bfloat16* __restrict__ conv_states_all,      // [max_batch, 30, 3, qkv_dim]
    __nv_bfloat16* __restrict__ qkv_out,              // [B*M_b, qkv_dim]
    __nv_bfloat16* __restrict__ conv_stash_all,       // [max_batch, 2, 30, ENG_MAX_SPEC_M, qkv_dim]
    int64_t conv_buf_stride,                          // 30 * ENG_MAX_SPEC_M * qkv_dim
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int qkv_dim, int qkvz_stride
) {
    const int qkv_dim8 = qkv_dim >> 3;
    const int qkvz_stride8 = qkvz_stride >> 3;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int b  = blockIdx.y;
    if (c8 >= qkv_dim8 || b >= d_bmeta->B) { ENG_PDL_TRIGGER(); return; }

    const int slot   = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int pL     = d_bmeta->pend_L[b];
    const int parity = d_bmeta->pend_parity[b];
    const int tok_off = d_bmeta->first(b);

    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    const int64_t slot_conv_stride8 = c_num_gdn_slots * 3 * qkv_dim8;
    uint4* cs8 = reinterpret_cast<uint4*>(conv_states_all)
               + static_cast<int64_t>(slot) * slot_conv_stride8
               + static_cast<int64_t>(gdn_idx) * 3 * qkv_dim8;
    const uint4* qkvz8 = reinterpret_cast<const uint4*>(qkvz) + static_cast<int64_t>(tok_off) * qkvz_stride8;
    uint4* qkv_out8    = reinterpret_cast<uint4*>(qkv_out) + static_cast<int64_t>(tok_off) * qkv_dim8;

    auto u4_to_f8 = [](uint4 u, float f[8]) {
        eng_u2_to_f4(make_uint2(u.x, u.y), f);
        eng_u2_to_f4(make_uint2(u.z, u.w), f + 4);
    };
    auto f8_to_u4 = [](const float f[8]) -> uint4 {
        uint2 a = eng_f4_to_u2(f);
        uint2 b = eng_f4_to_u2(f + 4);
        return make_uint4(a.x, a.y, b.x, b.y);
    };

    float w0[8], w1[8], w2[8], w3[8];
    u4_to_f8(w8[0 * qkv_dim8 + c8], w0);
    u4_to_f8(w8[1 * qkv_dim8 + c8], w1);
    u4_to_f8(w8[2 * qkv_dim8 + c8], w2);
    u4_to_f8(w8[3 * qkv_dim8 + c8], w3);

    const int64_t layer_off8 = static_cast<int64_t>(gdn_idx) * ENG_MAX_SPEC_M * qkv_dim8;
    const int64_t buf_stride8 = conv_buf_stride >> 3;
    const int64_t slot_st_off8 = static_cast<int64_t>(slot) * 2ll * buf_stride8;

    uint4 cs0_u, cs1_u, cs2_u;
    if (pL > 0 && conv_stash_all) {
        const uint4* prev_st8 = reinterpret_cast<const uint4*>(conv_stash_all)
                              + slot_st_off8 + static_cast<int64_t>(parity ^ 1) * buf_stride8 + layer_off8;
        if (pL >= 3) {
            cs0_u = prev_st8[static_cast<int64_t>(pL - 3) * qkv_dim8 + c8];
            cs1_u = prev_st8[static_cast<int64_t>(pL - 2) * qkv_dim8 + c8];
            cs2_u = prev_st8[static_cast<int64_t>(pL - 1) * qkv_dim8 + c8];
        } else if (pL == 2) {
            cs0_u = cs8[2 * qkv_dim8 + c8];
            cs1_u = prev_st8[0 * qkv_dim8 + c8];
            cs2_u = prev_st8[1 * qkv_dim8 + c8];
        } else {
            cs0_u = cs8[1 * qkv_dim8 + c8];
            cs1_u = cs8[2 * qkv_dim8 + c8];
            cs2_u = prev_st8[0 * qkv_dim8 + c8];
        }
        cs8[0 * qkv_dim8 + c8] = cs0_u;
        cs8[1 * qkv_dim8 + c8] = cs1_u;
        cs8[2 * qkv_dim8 + c8] = cs2_u;
    } else {
        cs0_u = cs8[0 * qkv_dim8 + c8];
        cs1_u = cs8[1 * qkv_dim8 + c8];
        cs2_u = cs8[2 * qkv_dim8 + c8];
    }

    uint4* conv_stash8 = conv_stash_all
        ? (reinterpret_cast<uint4*>(conv_stash_all) + slot_st_off8 + static_cast<int64_t>(parity) * buf_stride8 + layer_off8)
        : nullptr;
    float s0[8], s1[8], s2[8];
    u4_to_f8(cs0_u, s0);
    u4_to_f8(cs1_u, s1);
    u4_to_f8(cs2_u, s2);

    // Wait for preceding gdn_w_qkvz GEMM AFTER preloading static conv weights & previous-step conv state!
    ENG_PDL_WAIT();

    for (int t = 0; t < M_b; ++t) {
        uint4 u_x = qkvz8[static_cast<int64_t>(t) * qkvz_stride8 + c8];
        if (conv_stash8) conv_stash8[static_cast<int64_t>(t) * qkv_dim8 + c8] = u_x;
        float fx[8], fy[8];
        u4_to_f8(u_x, fx);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = fmaf(w0[i], s0[i], fmaf(w1[i], s1[i], fmaf(w2[i], s2[i], w3[i] * fx[i])));
            fy[i] = eng_silu(y);
            s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = fx[i];
        }
        qkv_out8[static_cast<int64_t>(t) * qkv_dim8 + c8] = f8_to_u4(fy);
    }
    ENG_PDL_TRIGGER();
}

// v27: Continuous-Batched Packed M<=24 Ozaki 3-Term TC TreeWY GDN + Exact Fallback (B in 1..4, M_b <= 16)
//   - 100% isolated per-slot SSM state & double-buffered lazy commit stashes via BatchPackMeta!
//   - ZERO extra tw_* VRAM (B * M_b <= 24 == ENG_MAX_SPEC_M), 0 B spills, 16-byte aligned SMEM!
// ============================================================================
template <bool STATE_FP16>
__global__ void __launch_bounds__(256, 2)
gdn_treewy_prep_gram_batched_k(
    const __nv_bfloat16* __restrict__ qkv,           // [B*M_b, (2*HK+HV)*128]
    const float* __restrict__ ba_f32,                // [B*M_b, ba_stride]
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ stash_k_all,                 // [max_batch, 2, 30, ENG_MAX_SPEC_M, HK, 128]
    __nv_bfloat16* __restrict__ stash_k_bf16_all,
    float* __restrict__ stash_dec_all,               // [max_batch, 2, 30, ENG_MAX_SPEC_M, HV]
    __half2* __restrict__ tw_kq_hi,                  // [B*HK, 2*M_b, 64]
    __half2* __restrict__ tw_kq_lo,                  // [B*HK, 2*M_b, 64]
    float* __restrict__ tw_gkk,                      // [B*HK, M_b, M_b]
    float* __restrict__ tw_gkq,                      // [B*HK, M_b, M_b]
    float* __restrict__ tw_ell,                      // [B*HV, M_b]
    float* __restrict__ tw_beta,                     // [B*HV, M_b]
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV, int ba_stride
) {
    const int i_hv = blockIdx.x;
    const int b    = blockIdx.y;
    if (i_hv >= HV || b >= d_bmeta->B) return;

    const int slot    = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int parity  = d_bmeta->pend_parity[b];
    const int tok_off = d_bmeta->first(b);
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int i_h     = i_hv >> 1;
    const int sub_hv  = i_hv & 1;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const float scale = 1.0f / sqrtf(128.0f);

    const float nA = neg_A[i_hv];
    const float bias = __bfloat162float(dt_bias[i_hv]);
    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;
    const int64_t buf_idx          = static_cast<int64_t>(slot) * 2ll + parity;

    float* stash_k = (!STATE_FP16 && stash_k_all)
        ? (stash_k_all + buf_idx * k_buf_stride + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    __nv_bfloat16* stash_k_b = (STATE_FP16 && stash_k_bf16_all)
        ? (stash_k_bf16_all + buf_idx * k_buf_stride + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    float* stash_dec = stash_dec_all
        ? (stash_dec_all + buf_idx * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    const __nv_bfloat16* qkv_b = qkv + static_cast<int64_t>(tok_off) * qkv_stride;
    const float* ba_b          = ba_f32 + static_cast<int64_t>(tok_off) * ba_stride;

    __shared__ alignas(16) float s_k[16][ENG_GDN_K]; // 8,192 B (M_b <= 16)
    __shared__ alignas(16) float s_g[16];
    __shared__ alignas(16) float s_ell[16];

    if (tid < M_b) {
        const float bv = ba_b[tid * ba_stride + i_hv];
        const float av = ba_b[tid * ba_stride + HV + i_hv];
        const float x  = av + bias;
        const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        const float gu = nA * sp;
        s_g[tid] = gu;
        tw_beta[static_cast<int64_t>(b * HV + i_hv) * d_bmeta->M_b + tid] = 1.0f / (1.0f + expf(-bv));
        if (stash_dec) stash_dec[tid * HV + i_hv] = expf(gu);
    }

    const int64_t bh_kq_base = static_cast<int64_t>(b * HK + i_h) * (2 * d_bmeta->M_b);
    for (int u = wid; u < M_b; u += 8) {
        const __nv_bfloat16* pq = qkv_b + static_cast<int64_t>(u) * qkv_stride;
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
                    uint2 pk; memcpy(&pk.x, &kb0, 4); memcpy(&pk.y, &kb1, 4);
                    reinterpret_cast<uint2*>(stash_k_b + static_cast<int64_t>(u * HK + i_h) * ENG_GDN_K)[lane] = pk;
                }
            } else {
                if (stash_k) reinterpret_cast<float4*>(stash_k + static_cast<int64_t>(u * HK + i_h) * ENG_GDN_K)[lane] = k4;
            }
            const int64_t dst = (bh_kq_base + u) * 64 + lane * 2;
            if (tw_kq_lo) {
                __half2 hi0, lo0, hi1, lo1;
                eng_pack_ozaki_h2(k4.x, k4.y, hi0, lo0);
                eng_pack_ozaki_h2(k4.z, k4.w, hi1, lo1);
                tw_kq_hi[dst + 0] = hi0; tw_kq_hi[dst + 1] = hi1;
                tw_kq_lo[dst + 0] = lo0; tw_kq_lo[dst + 1] = lo1;
            } else {
                tw_kq_hi[dst + 0] = __floats2half2_rn(k4.x, k4.y);
                tw_kq_hi[dst + 1] = __floats2half2_rn(k4.z, k4.w);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int u = 0; u < M_b; ++u) {
            acc += s_g[u];
            s_ell[u] = acc;
            tw_ell[static_cast<int64_t>(b * HV + i_hv) * d_bmeta->M_b + u] = acc;
        }
    }
    __syncthreads();

    for (int u = sub_hv + wid * 2; u < M_b; u += 16) {
        const __nv_bfloat16* pq = qkv_b + static_cast<int64_t>(u) * qkv_stride;
        const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
        const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
        const float iq_unit = rsqrtf(qsq + 1e-6f);
        const float4 qu4 = make_float4(qf0.x * iq_unit, qf0.y * iq_unit, qf1.x * iq_unit, qf1.y * iq_unit);
        {
            const int64_t dst = (bh_kq_base + M_b + u) * 64 + lane * 2;
            if (tw_kq_lo) {
                __half2 hi0, lo0, hi1, lo1;
                eng_pack_ozaki_h2(qu4.x, qu4.y, hi0, lo0);
                eng_pack_ozaki_h2(qu4.z, qu4.w, hi1, lo1);
                tw_kq_hi[dst + 0] = hi0; tw_kq_hi[dst + 1] = hi1;
                tw_kq_lo[dst + 0] = lo0; tw_kq_lo[dst + 1] = lo1;
            } else {
                tw_kq_hi[dst + 0] = __floats2half2_rn(qu4.x, qu4.y);
                tw_kq_hi[dst + 1] = __floats2half2_rn(qu4.z, qu4.w);
            }
        }
        const float4 qs4 = make_float4(qu4.x * scale, qu4.y * scale, qu4.z * scale, qu4.w * scale);
        const float4 ku4 = reinterpret_cast<const float4*>(s_k[u])[lane];
        const int64_t g_row = (static_cast<int64_t>(b * HK + i_h) * d_bmeta->M_b * d_bmeta->M_b + u * M_b);
        for (int a = 0; a <= u; ++a) {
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
gdn_treewy_hkq_tc_batched_k(
    float* __restrict__ state_all,                   // [max_batch, 30, HV, 128, 128]
    __half* __restrict__ state_f16_all,              // [max_batch, 30, HV, 128, 128]
    float* __restrict__ state_scales_f16_all,        // [max_batch, 30, HV, 128]
    const __half2* __restrict__ tw_kq_hi,            // [B*HK, 2*M_b, 64]
    const __half2* __restrict__ tw_kq_lo,            // [B*HK, 2*M_b, 64]
    float* __restrict__ tw_ab,                       // [B*HV, 2*M_b, 128]
    const float* __restrict__ stash_k_all,
    const float* __restrict__ stash_vt_all,
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    const __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV
) {
    const int r_blk = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..HV-1
    const int b     = blockIdx.z; // 0..B-1
    if (b >= d_bmeta->B) return;

    const int slot   = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int pL     = d_bmeta->pend_L[b];
    const int parity = d_bmeta->pend_parity[b];
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int i_h    = i_hv >> 1;
    const int v0     = r_blk * 32;
    const int N_col  = 2 * M_b; // <= 32 ALWAYS since M_b <= 16!
    const float scale_q = 1.0f / sqrtf(128.0f);

    const int64_t layer_ssm_stride = static_cast<int64_t>(HV) * ENG_GDN_V * ENG_GDN_K;
    const int64_t layer_sc_stride  = static_cast<int64_t>(HV) * ENG_GDN_V;
    const int64_t ssm_off = (static_cast<int64_t>(slot) * c_num_gdn_slots + gdn_idx) * layer_ssm_stride;
    const int64_t sc_off  = (static_cast<int64_t>(slot) * c_num_gdn_slots + gdn_idx) * layer_sc_stride;
    float*  state            = state_all            ? (state_all + ssm_off) : nullptr;
    __half* state_f16        = state_f16_all        ? (state_f16_all + ssm_off) : nullptr;
    float*  state_scales_f16 = state_scales_f16_all ? (state_scales_f16_all + sc_off) : nullptr;

    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;
    const int64_t prev_buf         = static_cast<int64_t>(slot) * 2ll + (parity ^ 1);

    const float* prev_sk   = (!STATE_FP16 && pL > 0 && stash_k_all)
        ? (stash_k_all   + prev_buf * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
    const float* prev_svt  = (!STATE_FP16 && pL > 0 && stash_vt_all)
        ? (stash_vt_all  + prev_buf * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
    const __nv_bfloat16* prev_skb  = (STATE_FP16 && pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + prev_buf * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
    const __nv_bfloat16* prev_svtb = (STATE_FP16 && pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + prev_buf * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + prev_buf * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    __shared__ alignas(16) __half2 s_H_hi[32][64];
    __shared__ alignas(16) __half2 s_H_lo[32][64];
    __shared__ alignas(16) float   s_row_sc[32];
    __shared__ alignas(16) union {
        struct {
            __half2 B_hi[8][8];
            __half2 B_lo[8][8];
        } b;
        float out[8][32];
    } sm_w[4];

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
                    const int64_t st_v = static_cast<int64_t>(step) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(step) * HK + i_h;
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
                    const int64_t st_v = static_cast<int64_t>(step) * HV + i_hv;
                    const int64_t st_k = static_cast<int64_t>(step) * HK + i_h;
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

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int b_cl = lane >> 1;
    const int b_c4 = lane & 1;
    const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
    const int gid = lane >> 2, t4 = lane & 3;
    const float rsc = s_row_sc[lane];
    const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(b * HK + i_h) * (2 * d_bmeta->M_b) * 64;
    const __half2* kq_lo_h = tw_kq_lo + static_cast<int64_t>(b * HK + i_h) * (2 * d_bmeta->M_b) * 64;

    const int col_base = wid * 8;
    if (col_base >= N_col) return;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
    float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;

    #pragma unroll 2
    for (int kt = 0; kt < 8; ++kt) {
        if (b_cl < 8) {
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
        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].b.B_hi[xb_r][xb_c]);
        eng_ldmatrix_x2(bl0, bl1, &sm_w[wid].b.B_lo[xb_r][xb_c]);
        eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l0_0, l0_1, l0_2, l0_3, ah0, ah1, ah2, ah3, bl0, bl1);

        eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_H_hi[16 + ld_r][kt * 8 + ld_c]);
        eng_ldmatrix_x4(al0, al1, al2, al3, &s_H_lo[16 + ld_r][kt * 8 + ld_c]);
        eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, al0, al1, al2, al3, bh0, bh1);
        eng_mma_m16n8k16_f32_f16(l1_0, l1_1, l1_2, l1_3, ah0, ah1, ah2, ah3, bl0, bl1);
        __syncwarp();
    }

    constexpr float INV_2048 = 1.0f / 2048.0f;
    float* my_r = &sm_w[wid].out[0][0];
    my_r[(t4 * 2 + 0) * 32 + gid]      = fmaf(INV_2048, l0_0, h0_0);
    my_r[(t4 * 2 + 1) * 32 + gid]      = fmaf(INV_2048, l0_1, h0_1);
    my_r[(t4 * 2 + 0) * 32 + gid + 8]  = fmaf(INV_2048, l0_2, h0_2);
    my_r[(t4 * 2 + 1) * 32 + gid + 8]  = fmaf(INV_2048, l0_3, h0_3);
    my_r[(t4 * 2 + 0) * 32 + 16 + gid] = fmaf(INV_2048, l1_0, h1_0);
    my_r[(t4 * 2 + 1) * 32 + 16 + gid] = fmaf(INV_2048, l1_1, h1_1);
    my_r[(t4 * 2 + 0) * 32 + 24 + gid] = fmaf(INV_2048, l1_2, h1_2);
    my_r[(t4 * 2 + 1) * 32 + 24 + gid] = fmaf(INV_2048, l1_3, h1_3);
    __syncwarp();
    const int c_cnt = min(8, N_col - col_base);
    #pragma unroll
    for (int cl = 0; cl < 8; ++cl) {
        if (cl < c_cnt) {
            const int col = col_base + cl;
            const float qm = (col >= M_b) ? scale_q : 1.0f;
            tw_ab[(static_cast<int64_t>(b * HV + i_hv) * (2 * d_bmeta->M_b) + col) * ENG_GDN_V + v0 + lane] =
                my_r[cl * 32 + lane] * rsc * qm;
        }
    }
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(64, 4)
gdn_treewy_solve_batched_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ tw_gkk,                // [B*HK, M_b, M_b]
    const float* __restrict__ tw_gkq,                // [B*HK, M_b, M_b]
    const float* __restrict__ tw_ab,                 // [B*HV, 2*M_b, 128]
    const float* __restrict__ tw_ell,                // [B*HV, M_b]
    const float* __restrict__ tw_beta,               // [B*HV, M_b]
    __nv_bfloat16* __restrict__ out,                 // [B*M_b, HV, 128]
    float* __restrict__ sum_sq,                      // [B*M_b, HV, ENG_GDN_NV]
    float* __restrict__ stash_vt_all,                // [max_batch, 2, 30, ENG_MAX_SPEC_M, HV, 128]
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV
) {
    const int d_half = blockIdx.x;
    const int i_hv   = blockIdx.y;
    const int b      = blockIdx.z;
    if (b >= d_bmeta->B) return;

    const int slot    = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int parity  = d_bmeta->pend_parity[b];
    const int tok_off = d_bmeta->first(b);
    const int tid     = threadIdx.x;
    const int d       = d_half * 64 + tid;
    const int i_h     = i_hv >> 1;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;

    const int64_t vt_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t vt_buf_stride   = c_num_gdn_slots * vt_layer_stride;
    const int64_t buf_idx         = static_cast<int64_t>(slot) * 2ll + parity;
    float* stash_vt = (!STATE_FP16 && stash_vt_all)
        ? (stash_vt_all + buf_idx * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + buf_idx * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    __shared__ alignas(16) float s_vt[16][65];
    __shared__ alignas(16) float s_gkk[16][16];
    __shared__ alignas(16) float s_gkq[16][16];
    __shared__ alignas(16) float s_kq_self[16];
    __shared__ alignas(16) float s_ell[16];
    __shared__ alignas(16) float s_exp_ell[16];
    __shared__ alignas(16) float s_beta[16];

    if (tid < M_b) {
        const float el = tw_ell[static_cast<int64_t>(b * HV + i_hv) * d_bmeta->M_b + tid];
        s_ell[tid]     = el;
        s_exp_ell[tid] = expf(el);
        s_beta[tid]    = tw_beta[static_cast<int64_t>(b * HV + i_hv) * d_bmeta->M_b + tid];
        s_kq_self[tid] = tw_gkq[(static_cast<int64_t>(b * HK + i_h) * d_bmeta->M_b * d_bmeta->M_b + tid * M_b) + tid];
    }
    __syncthreads();

    if (tid < M_b) {
        const float ell_u = s_ell[tid];
        const int64_t g_row = (static_cast<int64_t>(b * HK + i_h) * d_bmeta->M_b * d_bmeta->M_b + tid * M_b);
        for (int a = 0; a < tid; ++a) {
            const float dec_ua = expf(ell_u - s_ell[a]);
            s_gkk[tid][a] = dec_ua * tw_gkk[g_row + a];
            s_gkq[tid][a] = dec_ua * tw_gkq[g_row + a];
        }
    }
    __syncthreads();

    const float* ab_hv = tw_ab + static_cast<int64_t>(b * HV + i_hv) * (2 * d_bmeta->M_b) * ENG_GDN_V;
    const __nv_bfloat16* qkv_b = qkv + static_cast<int64_t>(tok_off) * qkv_stride;

    #pragma unroll 1
    for (int u = 0; u < M_b; ++u) {
        const float e_u = s_exp_ell[u];
        const float beta_u = s_beta[u];
        const float A_u = ab_hv[static_cast<int64_t>(u) * ENG_GDN_V + d];
        const float B_u = ab_hv[static_cast<int64_t>(M_b + u) * ENG_GDN_V + d];
        const float v_u = __bfloat162float(qkv_b[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
        float sum_hk = 0.0f, sum_hq = 0.0f;
        #pragma unroll 4
        for (int a = 0; a < u; ++a) {
            const float vta = s_vt[a][tid];
            sum_hk = fmaf(s_gkk[u][a], vta, sum_hk);
            sum_hq = fmaf(s_gkq[u][a], vta, sum_hq);
        }
        const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
        s_vt[u][tid] = vt_u;
        const float ov = fmaf(e_u, B_u, fmaf(s_kq_self[u], vt_u, sum_hq));
        const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
        const float of = __bfloat162float(ob);
        const int64_t glob_off = (static_cast<int64_t>(tok_off + u) * HV + i_hv) * ENG_GDN_V + d;
        const int64_t loc_off  = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
        out[glob_off] = ob;
        if constexpr (STATE_FP16) {
            if (stash_vt_b) stash_vt_b[loc_off] = __float2bfloat16_rn(vt_u);
        } else {
            if (stash_vt) stash_vt[loc_off] = vt_u;
        }
        float sq = of * of;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 15) == 0) {
            sum_sq[(static_cast<int64_t>(tok_off + u) * HV + i_hv) * ENG_GDN_NV + (d >> 4)] = sq;
        }
    }
}

// v27: Exact Batched Linear GDN Fallback (used when !enable_gdn_treewy or M_b == 1!)
// Wave 7: 4 CTAs/SM (was 2) hides cold FP32 SSM-state DRAM latency at M=1..12
// (bit-exact: __launch_bounds__ only changes scheduling/registers, never arithmetic).
template <bool STATE_FP16>
__global__ void __launch_bounds__(256, 4)
gdn_forward_exact_batched_k(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ ba_f32,
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state_all,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    float* __restrict__ stash_k_all,
    float* __restrict__ stash_vt_all,
    float* __restrict__ stash_dec_all,
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV, int ba_stride,
    __half* __restrict__ state_f16_all = nullptr,
    float* __restrict__ state_scales_f16_all = nullptr,
    __nv_bfloat16* __restrict__ stash_k_bf16_all = nullptr,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all = nullptr,
    int8_t* __restrict__ state_i8_all = nullptr
) {
    const int i_v  = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int b    = blockIdx.z;
    if (b >= d_bmeta->B) return;

    const int slot    = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int pL      = d_bmeta->pend_L[b];
    const int parity  = d_bmeta->pend_parity[b];
    const int tok_off = d_bmeta->first(b);
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int i_h     = i_hv >> 1;
    const int v_base  = i_v * ENG_GDN_BV;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const float scale = 1.0f / sqrtf(128.0f);

    const int64_t layer_ssm_stride = static_cast<int64_t>(HV) * ENG_GDN_V * ENG_GDN_K;
    const int64_t layer_sc_stride  = static_cast<int64_t>(HV) * ENG_GDN_V;
    const int64_t ssm_off = (static_cast<int64_t>(slot) * c_num_gdn_slots + gdn_idx) * layer_ssm_stride;
    const int64_t sc_off  = (static_cast<int64_t>(slot) * c_num_gdn_slots + gdn_idx) * layer_sc_stride;
    const int64_t row_off_base = static_cast<int64_t>(i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
    const int64_t head_row_off = row_off_base * ENG_GDN_K;
    float*  s_base     = state_all ? (state_all + ssm_off + head_row_off) : nullptr;
    __half* s_base_f16 = state_f16_all ? (state_f16_all + ssm_off + head_row_off) : nullptr;
    int8_t* s_base_i8  = state_i8_all  ? (state_i8_all  + ssm_off + head_row_off) : nullptr;
    float*  s_sc_f16   = state_scales_f16_all ? (state_scales_f16_all + sc_off) : nullptr;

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
                    if (lane == 0) s_sc_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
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
                    eng_st_cs_u2(reinterpret_cast<uint2*>(s_base_f16 + r * ENG_GDN_K) + lane, pk);
                    if (lane == 0) s_sc_f16[row_off_base + r] = (am > 0.0f) ? sc : 0.0f;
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
                const float rsc = s_sc_f16[row_off_base + r];
                const uint32_t u = eng_ld_cs_u32(reinterpret_cast<const uint32_t*>(s_base_i8 + r * ENG_GDN_K) + lane);
                h_reg[r] = eng_unpack_i8x4(u, rsc);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ENG_GDN_RPW; ++r) {
                const float rsc = s_sc_f16[row_off_base + r];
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

    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;
    const int64_t cur_buf          = static_cast<int64_t>(slot) * 2ll + parity;
    const int64_t prev_buf         = static_cast<int64_t>(slot) * 2ll + (parity ^ 1);

    if (pL > 0 && (STATE_FP16 ? (stash_k_bf16_all != nullptr) : (stash_k_all != nullptr))) {
        const float* prev_sk   = stash_k_all   ? (stash_k_all   + prev_buf * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
        const float* prev_svt  = stash_vt_all  ? (stash_vt_all  + prev_buf * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
        const float* prev_sdec = stash_dec_all + prev_buf * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride;
        const __nv_bfloat16* prev_skb  = stash_k_bf16_all  ? (stash_k_bf16_all  + prev_buf * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
        const __nv_bfloat16* prev_svtb = stash_vt_bf16_all ? (stash_vt_bf16_all + prev_buf * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
        for (int step = 0; step < pL; ++step) {
            const int64_t st_v = static_cast<int64_t>(step) * HV + i_hv;
            const int64_t st_k = static_cast<int64_t>(step) * HK + i_h;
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
                if constexpr (STATE_FP16) vt = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_base + wid * ENG_GDN_RPW + r]);
                else                      vt = prev_svt[st_v * ENG_GDN_V + v_base + wid * ENG_GDN_RPW + r];
                float4 h = h_reg[r];
                h.x = fmaf(vt, k4.x, h.x * dec); h.y = fmaf(vt, k4.y, h.y * dec);
                h.z = fmaf(vt, k4.z, h.z * dec); h.w = fmaf(vt, k4.w, h.w * dec);
                h_reg[r] = h;
            }
        }
        store_state_regs();
    }

    float* stash_k   = (!STATE_FP16 && stash_k_all)   ? (stash_k_all   + cur_buf * k_buf_stride   + static_cast<int64_t>(gdn_idx) * k_layer_stride)   : nullptr;
    float* stash_vt  = (!STATE_FP16 && stash_vt_all)  ? (stash_vt_all  + cur_buf * vt_buf_stride  + static_cast<int64_t>(gdn_idx) * vt_layer_stride)  : nullptr;
    float* stash_dec = stash_dec_all                  ? (stash_dec_all + cur_buf * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;
    __nv_bfloat16* stash_k_b  = (STATE_FP16 && stash_k_bf16_all)  ? (stash_k_bf16_all  + cur_buf * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
    __nv_bfloat16* stash_vt_b = (STATE_FP16 && stash_vt_bf16_all) ? (stash_vt_bf16_all + cur_buf * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;

    __shared__ alignas(16) float s_q[16][ENG_GDN_K];
    __shared__ alignas(16) float s_k[16][ENG_GDN_K];
    __shared__ alignas(16) float s_v[16][ENG_GDN_BV];
    __shared__ alignas(16) float s_dec[16];
    __shared__ alignas(16) float s_beta[16];
    __shared__ alignas(16) float s_osq[16][8];

    const float nA = neg_A[i_hv];
    const float bias = __bfloat162float(dt_bias[i_hv]);
    const __nv_bfloat16* qkv_b = qkv + static_cast<int64_t>(tok_off) * qkv_stride;
    const float* ba_b          = ba_f32 + static_cast<int64_t>(tok_off) * ba_stride;

    for (int t = wid; t < M_b; t += 8) {
        const __nv_bfloat16* pq = qkv_b + static_cast<int64_t>(t) * qkv_stride;
        const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
        const uint2 kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * ENG_GDN_K)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
        const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
        const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
        const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
        const float iq = rsqrtf(qsq + 1e-6f) * scale;
        const float ik = rsqrtf(ksq + 1e-6f);
        const float4 q4 = make_float4(qf0.x * iq, qf0.y * iq, qf1.x * iq, qf1.y * iq);
        const float4 k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
        reinterpret_cast<float4*>(s_q[t])[lane] = q4;
        reinterpret_cast<float4*>(s_k[t])[lane] = k4;
        if (i_v == 0 && (i_hv & 1) == 0) {
            if constexpr (STATE_FP16) {
                if (stash_k_b) {
                    __nv_bfloat162 kb0 = __floats2bfloat162_rn(k4.x, k4.y);
                    __nv_bfloat162 kb1 = __floats2bfloat162_rn(k4.z, k4.w);
                    uint2 pk; memcpy(&pk.x, &kb0, 4); memcpy(&pk.y, &kb1, 4);
                    reinterpret_cast<uint2*>(stash_k_b + static_cast<int64_t>(t * HK + i_h) * ENG_GDN_K)[lane] = pk;
                }
            } else {
                if (stash_k) reinterpret_cast<float4*>(stash_k + static_cast<int64_t>(t * HK + i_h) * ENG_GDN_K)[lane] = k4;
            }
        }
        if (lane < ENG_GDN_BV) {
            s_v[t][lane] = __bfloat162float(pq[2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + v_base + lane]);
        }
        if (lane == 0) {
            const float bv = ba_b[t * ba_stride + i_hv];
            const float av = ba_b[t * ba_stride + HV + i_hv];
            const float x  = av + bias;
            const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            const float dc = expf(nA * sp);
            s_dec[t]  = dc;
            s_beta[t] = 1.0f / (1.0f + expf(-bv));
            if (i_v == 0 && stash_dec) stash_dec[static_cast<int64_t>(t) * HV + i_hv] = dc;
        }
    }
    __syncthreads();

    for (int t = 0; t < M_b; ++t) {
        const float dec = s_dec[t], beta = s_beta[t];
        const float4 k4 = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4 q4 = reinterpret_cast<const float4*>(s_q[t])[lane];
        float wsq = 0.0f;
        __nv_bfloat16 ob_r[ENG_GDN_RPW];
        float vt_r[ENG_GDN_RPW];
        #pragma unroll
        for (int r = 0; r < ENG_GDN_RPW; ++r) {
            float4 h = h_reg[r];
            h.x *= dec; h.y *= dec; h.z *= dec; h.w *= dec;
            float hk = eng_warp_sum(h.x * k4.x + h.y * k4.y + h.z * k4.z + h.w * k4.w);
            float vt = (s_v[t][wid * ENG_GDN_RPW + r] - hk) * beta;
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
            const int64_t glob_off = (static_cast<int64_t>(tok_off + t) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
            const int64_t loc_off  = (static_cast<int64_t>(t) * HV + i_hv) * ENG_GDN_V + v_base + wid * ENG_GDN_RPW;
            *reinterpret_cast<__nv_bfloat162*>(out + glob_off) = __nv_bfloat162{ob_r[0], ob_r[1]};
            if constexpr (STATE_FP16) {
                if (stash_vt_b) *reinterpret_cast<__nv_bfloat162*>(stash_vt_b + loc_off) = __floats2bfloat162_rn(vt_r[0], vt_r[1]);
            } else {
                if (stash_vt) *reinterpret_cast<float2*>(stash_vt + loc_off) = make_float2(vt_r[0], vt_r[1]);
            }
            s_osq[t][wid] = wsq;
        }
    }
    __syncthreads();
    if (tid < M_b) {
        sum_sq[(static_cast<int64_t>(tok_off + tid) * HV + i_hv) * ENG_GDN_NV + i_v] =
            (s_osq[tid][0] + s_osq[tid][1] + s_osq[tid][2] + s_osq[tid][3]) +
            (s_osq[tid][4] + s_osq[tid][5] + s_osq[tid][6] + s_osq[tid][7]);
    }
}

// v27: Continuous-Batched QKV Norm + Partial RoPE + Per-Slot FP8 KV Store (B in 1..4, 0 B spills!)
__global__ void attn_prep_qkv_rope_batched_fp8_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_fp8_e4m3* __restrict__ k_cache_all, // [max_batch, 10, max_ctx, HKV*256]
    __nv_fp8_e4m3* __restrict__ v_cache_all,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HQ, int HKV, int max_ctx, float k_ratio, float v_ratio, float eps
) {
    const int t   = blockIdx.x; // 0 .. B*M_b - 1
    const int h   = blockIdx.y; // 0 .. HQ + HKV - 1
    const int d   = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot     = d_bmeta->slot_id[b];
    const int pos_base = d_bmeta->pos_base[b];
    const int rope_pos = pos_base + t_loc;
    const int kv_slot  = pos_base + t_loc;
    const int qgate_dim = HQ * 512;
    const int kv_dim = HKV * 256;
    const int qkv_stride = qgate_dim + 2 * kv_dim;
    __shared__ float sw[8];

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
            float ang = static_cast<float>(rope_pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float x0 = sqr[d], x1 = sqr[d + 32];
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
        } else if (d >= 64) {
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d] = __float2bfloat16_rn(qn);
        }
    } else {
        const int kh = h - HQ;
        const int64_t slot_kv_off = (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * max_ctx * kv_dim;
        __nv_fp8_e4m3* k_cache = k_cache_all + slot_kv_off;
        __nv_fp8_e4m3* v_cache = v_cache_all + slot_kv_off;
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
                float ang = static_cast<float>(rope_pos) * inv_freq;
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

// V8: Continuous-Batched QKV Norm + Partial RoPE + Per-Slot Exact BF16 KV Store (supports max_batch = 2..8 with --kv-dtype bf16!)
__global__ void attn_prep_qkv_rope_batched_bf16_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache_all, // [max_batch, 10, max_ctx, HKV*256]
    __nv_bfloat16* __restrict__ v_cache_all,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HQ, int HKV, int max_ctx, float k_ratio, float v_ratio, float eps
) {
    const int t   = blockIdx.x; // 0 .. B*M_b - 1
    const int h   = blockIdx.y; // 0 .. HQ + HKV - 1
    const int d   = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot     = d_bmeta->slot_id[b];
    const int pos_base = d_bmeta->pos_base[b];
    const int rope_pos = pos_base + t_loc;
    const int kv_slot  = pos_base + t_loc;
    const int qgate_dim = HQ * 512;
    const int kv_dim = HKV * 256;
    const int qkv_stride = qgate_dim + 2 * kv_dim;
    __shared__ float sw[8];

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
            float ang = static_cast<float>(rope_pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float x0 = sqr[d], x1 = sqr[d + 32];
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
        } else if (d >= 64) {
            q_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d] = __float2bfloat16_rn(qn);
        }
    } else {
        const int kh = h - HQ;
        const int64_t slot_kv_off = (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * max_ctx * kv_dim;
        __nv_bfloat16* k_cache = k_cache_all + slot_kv_off;
        __nv_bfloat16* v_cache = v_cache_all + slot_kv_off;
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
                float ang = static_cast<float>(rope_pos) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float x0 = skr[d], x1 = skr[d + 32];
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
            } else if (d >= 64) {
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] = __float2bfloat16_rn(kn);
            }
            v_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] = __float2bfloat16_rn(__bfloat162float(vsrc[d]) * v_ratio);
        }
    }
}

// v27: Continuous-Batched Packed M<=24 Flash-Decoding FP8 GQA TC (grid.z = B in 1..4, ZT in {1,2}, 48 CTAs ALWAYS, 0 B spills!)
template <int ZT>
__global__ void __launch_bounds__(256, 1)
attn_causal_fp8_gqa_splitk_batched_tc_k(
    const __nv_bfloat16* __restrict__ q_all,      // [B*M_b, HQ, 256]
    const __nv_fp8_e4m3* __restrict__ kc_all,     // [max_batch, 10, max_ctx, HKV*256]
    const __nv_fp8_e4m3* __restrict__ vc_all,
    float* __restrict__ part_o_all,               // [B*M_b, HQ, n_splits, 256]
    float* __restrict__ part_m_all,               // [B*M_b, HQ, n_splits]
    float* __restrict__ part_l_all,               // [B*M_b, HQ, n_splits]
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HQ, int hq_off, int HKV, int hkv_off, int max_ctx, int n_splits
) {
    const int sp   = blockIdx.x;
    const int kvg  = blockIdx.y;
    const int b    = blockIdx.z;
    if (b >= d_bmeta->B) return;

    const int slot     = d_bmeta->slot_id[b];
    const int M_b = d_bmeta->width(b);
    const int pos_base = d_bmeta->pos_base[b];
    const int tok_off = d_bmeta->first(b);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2, t4 = lane & 3;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h = global_kv_h - hkv_off;
    const int q_g0 = max(hq_off, global_kv_h * 8);
    const int q_g1 = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start = q_g0 - hq_off;
    const int nh = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h = h_start + wid;

    const int kv_dim = HKV * 256;
    const int64_t slot_kv_off = (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * max_ctx * kv_dim;
    const __nv_fp8_e4m3* k_cache = kc_all + slot_kv_off;
    const __nv_fp8_e4m3* v_cache = vc_all + slot_kv_off;
    const __nv_bfloat16* q = q_all + static_cast<int64_t>(tok_off) * HQ * 256;
    float* part_o = part_o_all + static_cast<int64_t>(tok_off) * HQ * n_splits * 256;
    float* part_m = part_m_all + static_cast<int64_t>(tok_off) * HQ * n_splits;
    float* part_l = part_l_all + static_cast<int64_t>(tok_off) * HQ * n_splits;

    const int total_len = pos_base + M_b;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int p_start = sp * chunk;
    const int p_end = min(total_len, p_start + chunk);

    if (p_start >= p_end) {
        if (active_warp) {
            for (int t = 0; t < M_b; ++t) {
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

    __shared__ alignas(16) uint4   s_raw[2][16][16]; // 8 KB
    __shared__ alignas(16) uint4   s_KV[16][32];     // 8 KB
    __shared__ alignas(16) __half2 s_P[8][16][4];    // 2 KB
    __shared__ alignas(16) float   s_ML[8][ZT][4][4];

    const int n_tot_tiles = (p_end - p_start + 15) >> 4;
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

    uint32_t q_b[ZT][16][2];
    if (active_warp) {
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            const int t_q = zt * 8 + gid;
            const __nv_bfloat16* qp = (t_q < M_b) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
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
                q_b[zt][d][0] = b_lo;
                q_b[zt][d][1] = b_hi;
            }
        }
    }

    auto issue_cp_half = [&](int buf_slot, const __nv_fp8_e4m3* cache_ptr, int p_tile, int n_rows) {
        for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int r = idx >> 4, c16 = idx & 15;
            const bool valid = (r < n_rows);
            const int64_t row_off = valid ? ((static_cast<int64_t>(p_tile + r) * HKV + kv_h) * 256) : 0;
            eng_cp_async_cg_16(&s_raw[buf_slot][r][c16], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c16, valid);
        }
        eng_cp_async_commit();
    };
    auto unpack_raw_to_sKV = [&](int buf_slot) {
        for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int r = idx >> 4, c16 = idx & 15;
            const int c4_0 = (c16 * 2) ^ (r & 7);
            const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
            const uint4 raw = s_raw[buf_slot][r][c16];
            __half2 hv[8];
            eng_unpack4_fp8_h2_hw(raw.x, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
            eng_unpack4_fp8_h2_hw(raw.z, &hv[4]);
            eng_unpack4_fp8_h2_hw(raw.w, &hv[6]);
            s_KV[r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
            s_KV[r][c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
        }
    };

    if (n_tot_tiles > 0) {
        const int nr0 = min(16, p_end - p_start);
        issue_cp_half(0, k_cache, p_start, nr0);
        issue_cp_half(1, v_cache, p_start, nr0);
        #pragma unroll 1
        for (int k = 0; k < n_tot_tiles; ++k) {
            const bool has_nxt = (k + 1 < n_tot_tiles);
            const int pk = p_start + k * 16;
            const int nrk = min(16, p_end - pk);

            eng_cp_async_wait<1>();
            __syncthreads();
            unpack_raw_to_sKV(0);
            __syncthreads();
            if (has_nxt) {
                const int pn = p_start + (k + 1) * 16;
                issue_cp_half(0, k_cache, pn, min(16, p_end - pn));
            }

            float s0[ZT], s1[ZT], s2[ZT], s3[ZT];
            if (active_warp) {
                const int ld_r = lane & 15, ld_hi = lane >> 4;
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) { s0[zt] = 0.0f; s1[zt] = 0.0f; s2[zt] = 0.0f; s3[zt] = 0.0f; }
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    uint32_t a0, a1, a2, a3;
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                    #pragma unroll
                    for (int zt = 0; zt < ZT; ++zt) {
                        eng_mma_m16n8k16_f32_f16(s0[zt], s1[zt], s2[zt], s3[zt], a0, a1, a2, a3, q_b[zt][d][0], q_b[zt][d][1]);
                    }
                }
            }

            uint32_t pb0[ZT], pb1[ZT];
            if (active_warp) {
                const bool full_past = (nrk == 16) && (pk + 16 <= pos_base);
                const int pos_lo = pk + gid, pos_hi = pk + gid + 8;
                #pragma unroll
                for (int zt = 0; zt < ZT; ++zt) {
                    const int q0 = zt * 8 + t4 * 2, q1 = q0 + 1;
                    bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
                    if (full_past) {
                        ok0_lo = ok0_hi = (q0 < M_b);
                        ok1_lo = ok1_hi = (q1 < M_b);
                    } else {
                        ok0_lo = (gid < nrk)     && (q0 < M_b) && (pos_lo <= pos_base + q0);
                        ok1_lo = (gid < nrk)     && (q1 < M_b) && (pos_lo <= pos_base + q1);
                        ok0_hi = (gid + 8 < nrk) && (q0 < M_b) && (pos_hi <= pos_base + q0);
                        ok1_hi = (gid + 8 < nrk) && (q1 < M_b) && (pos_hi <= pos_base + q1);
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
                    float m_i0 = s_ML[wid][zt][t4][0], l_i0 = s_ML[wid][zt][t4][1];
                    float m_i1 = s_ML[wid][zt][t4][2], l_i1 = s_ML[wid][zt][t4][3];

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

                    if (gid == 0) {
                        s_ML[wid][zt][t4][0] = m_i0; s_ML[wid][zt][t4][1] = l_i0;
                        s_ML[wid][zt][t4][2] = m_i1; s_ML[wid][zt][t4][3] = l_i1;
                    }
                    if (alpha0 != 1.0f || alpha1 != 1.0f) {
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            o0[zt][d] *= alpha0; o2[zt][d] *= alpha0;
                            o1[zt][d] *= alpha1; o3[zt][d] *= alpha1;
                        }
                    }
                    s_P[wid][gid][t4]     = __floats2half2_rn(p0_w, p1_w);
                    s_P[wid][gid + 8][t4] = __floats2half2_rn(p2_w, p3_w);
                    __syncwarp();
                    eng_ldmatrix_x2_trans(pb0[zt], pb1[zt], &s_P[wid][lane & 15][0]);
                    __syncwarp();
                }
            }

            if (has_nxt) { eng_cp_async_wait<1>(); } else { eng_cp_async_wait<0>(); }
            __syncthreads();
            unpack_raw_to_sKV(1);
            __syncthreads();
            if (has_nxt) {
                const int pn = p_start + (k + 1) * 16;
                issue_cp_half(1, v_cache, pn, min(16, p_end - pn));
            }

            if (active_warp) {
                const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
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
        __syncthreads();
    }

    if (active_warp) {
        float* s_out = reinterpret_cast<float*>(&s_KV[0][0]) + wid * 256;
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            const int t0 = zt * 8;
            const int q0 = t0 + t4 * 2, q1 = q0 + 1;
            if (gid == 0) {
                const float m0 = s_ML[wid][zt][t4][0], l0 = s_ML[wid][zt][t4][1];
                const float m1 = s_ML[wid][zt][t4][2], l1 = s_ML[wid][zt][t4][3];
                if (q0 < M_b) {
                    const int64_t idx0 = (static_cast<int64_t>(q0) * HQ + h) * n_splits + sp;
                    part_m[idx0] = (m0 > -1e19f) ? (m0 * LN2) : -1e30f;
                    part_l[idx0] = l0;
                }
                if (q1 < M_b) {
                    const int64_t idx1 = (static_cast<int64_t>(q1) * HQ + h) * n_splits + sp;
                    part_m[idx1] = (m1 > -1e19f) ? (m1 * LN2) : -1e30f;
                    part_l[idx1] = l1;
                }
            }
            for (int u = 0; u < 8; ++u) {
                const int t = t0 + u;
                if (t >= M_b) break;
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

static inline void launch_attn_causal_fp8_gqa_splitk_batched_tc(
    const __nv_bfloat16* q, const __nv_fp8_e4m3* kc_all, const __nv_fp8_e4m3* vc_all,
    float* part_o, float* part_m, float* part_l,
    int attn_idx, const BatchPackMeta* d_bmeta,
    int B, int M_b, int HQ, int hq_off, int HKV, int hkv_off,
    int max_ctx, int attn_ns, int num_kvg, int max_nh, cudaStream_t stream
) {
    dim3 ga1(attn_ns, num_kvg, B);
    if (M_b <= 8) {
        attn_causal_fp8_gqa_splitk_batched_tc_k<1><<<ga1, max_nh * 32, 0, stream>>>(
            q, kc_all, vc_all, part_o, part_m, part_l,
            attn_idx, d_bmeta, HQ, hq_off, HKV, hkv_off, max_ctx, attn_ns);
    } else {
        attn_causal_fp8_gqa_splitk_batched_tc_k<2><<<ga1, max_nh * 32, 0, stream>>>(
            q, kc_all, vc_all, part_o, part_m, part_l,
            attn_idx, d_bmeta, HQ, hq_off, HKV, hkv_off, max_ctx, attn_ns);
    }
}


// ============================================================================
// Qwen4-Specific Continuous-Batched Kernels (Layer-1 PLE + 10L QSA Indexer + QSA Sparse SplitK!)
//   100% isolated per-slot state via BatchPackMeta (B in 1..4, B * M_b <= 24, 0 B spills!)
// ============================================================================

// Batched Layer-1 PLE N-gram Gather (Grid: dim3(B*M_b, 16), Block: 128)
__global__ void q4_ple_ngram_gather_batched_k(
    const int32_t* __restrict__ tok_ids,            // [B * M_b]
    const int32_t* __restrict__ ple_prev_all,       // [max_batch, 2]
    const BatchPackMeta* __restrict__ d_bmeta,
    const int64_t* __restrict__ layer_multipliers,  // [3]
    const int64_t* __restrict__ head_vocab_sizes,   // [16]
    const int64_t* __restrict__ head_offsets,       // [16]
    const __nv_fp8_e4m3* __restrict__ ngram_fp8,
    const __nv_bfloat16* __restrict__ ngram_bf16,
    float ngram_scale, int64_t total_rows,
    __nv_bfloat16* __restrict__ ple_emb_out,        // [B * M_b, 2048]
    int32_t* __restrict__ ple_stash_toks_all,       // [max_batch, ENG_MAX_SPEC_M]
    const uint8_t* __restrict__ ngram_q4 = nullptr,
    const uint8_t* __restrict__ ngram_q4_rs = nullptr,
    const float* __restrict__ ngram_lut16 = nullptr,
    float ngram_q4_scale_mult = 1.0f
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int d = threadIdx.x; // 0..127
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];
    const int tok_off = d_bmeta->first(b);
    const int32_t* prev2 = ple_prev_all + static_cast<int64_t>(slot) * 2;
    const int32_t eos = Q4Plan::EOS_TOKEN_ID;
    const int32_t cur = tok_ids[t];
    if (h == 0 && d == 0 && ple_stash_toks_all) {
        ple_stash_toks_all[static_cast<int64_t>(slot) * ENG_MAX_SPEC_M + t_loc] = cur;
    }
    const int32_t p1 = (t_loc >= 1) ? tok_ids[tok_off + t_loc - 1] : prev2[1];
    const int32_t p2 = (t_loc >= 2) ? tok_ids[tok_off + t_loc - 2] : ((t_loc == 1) ? prev2[1] : prev2[0]);

    const int64_t t0 = static_cast<int64_t>(cur);
    const int64_t t1 = static_cast<int64_t>(p1);
    const int64_t t2 = (p1 == eos || p2 == eos) ? static_cast<int64_t>(eos) : static_cast<int64_t>(p2);
    int64_t mixed = (t0 * layer_multipliers[0]) ^ (t1 * layer_multipliers[1]);
    if (h >= 8) mixed ^= (t2 * layer_multipliers[2]);
    const int64_t vsz = head_vocab_sizes[h];
    int64_t rem = mixed % vsz;
    if (rem < 0) rem += vsz;
    int64_t row = rem + head_offsets[h];
    if (row < 0 || row >= total_rows) row = 0;

    __nv_bfloat16 out_val;
    if (ngram_q4 && ngram_lut16) {
        const uint8_t bv = ngram_q4[row * 64 + (d >> 1)];
        const uint8_t q = (d & 1) ? (bv >> 4) : (bv & 0x0Fu);
        float val = ngram_lut16[q];
        if (ngram_q4_rs) val *= eng_decode_fp8_e4m3(ngram_q4_rs[row]) * ngram_q4_scale_mult;
        out_val = __float2bfloat16_rn(val);
    } else if (ngram_fp8) {
        uint8_t bv = reinterpret_cast<const uint8_t*>(ngram_fp8)[row * 128 + d];
        out_val = __float2bfloat16_rn(eng_decode_fp8_e4m3(bv) * ngram_scale);
    } else if (ngram_bf16) {
        out_val = ngram_bf16[row * 128 + d];
    } else {
        out_val = __float2bfloat16_rn(0.0f);
    }
    ple_emb_out[static_cast<int64_t>(t) * 2048 + h * 128 + d] = out_val;
}

// Batched Layer-1 PLE Dilated Conv1D (k=4, d=3, state=9) + Residual Add (Grid: dim3(32, B*M_b), Block: 256)
__global__ void q4_ple_dilated_conv_add_batched_k(
    __nv_bfloat16* __restrict__ h_io,                // [B*M_b, 8192]
    const __nv_bfloat16* __restrict__ gv_in,         // [B*M_b, 8192]
    const __nv_bfloat16* __restrict__ gv_norm_in,    // [B*M_b, 8192]
    const __nv_bfloat16* __restrict__ conv_w,        // [4, 8192]
    const __nv_bfloat16* __restrict__ conv_state_all,// [max_batch, 9, 8192]
    __nv_bfloat16* __restrict__ ple_stash_gv_all,    // [max_batch, ENG_MAX_SPEC_M, 8192]
    const BatchPackMeta* __restrict__ d_bmeta
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int b = d_bmeta->owner(t);
    if (c >= 8192 || b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];
    const int tok_off = d_bmeta->first(b);
    const __nv_bfloat16* conv_state = conv_state_all + static_cast<int64_t>(slot) * 9 * 8192;

    const float w0 = __bfloat162float(conv_w[0 * 8192 + c]);
    const float w1 = __bfloat162float(conv_w[1 * 8192 + c]);
    const float w2 = __bfloat162float(conv_w[2 * 8192 + c]);
    const float w3 = __bfloat162float(conv_w[3 * 8192 + c]);
    const __nv_bfloat16 x0_bf = gv_norm_in[static_cast<int64_t>(t) * 8192 + c];
    if (ple_stash_gv_all) {
        ple_stash_gv_all[(static_cast<int64_t>(slot) * ENG_MAX_SPEC_M + t_loc) * 8192 + c] = x0_bf;
    }
    auto fetch_lag = [&](int lag) -> float {
        const int idx = t_loc - lag;
        if (idx >= 0) return __bfloat162float(gv_norm_in[static_cast<int64_t>(tok_off + idx) * 8192 + c]);
        return __bfloat162float(conv_state[static_cast<int64_t>(9 + idx) * 8192 + c]);
    };
    const float conv_raw = fmaf(w0, fetch_lag(9), fmaf(w1, fetch_lag(6), fmaf(w2, fetch_lag(3), w3 * __bfloat162float(x0_bf))));
    const float conv_act = __bfloat162float(__float2bfloat16_rn(eng_silu(conv_raw)));
    const float gv_val   = __bfloat162float(gv_in[static_cast<int64_t>(t) * 8192 + c]);
    const float ple_out  = __bfloat162float(__float2bfloat16_rn(gv_val + conv_act));
    const float h_old    = __bfloat162float(h_io[static_cast<int64_t>(t) * 8192 + c]);
    h_io[static_cast<int64_t>(t) * 8192 + c] = __float2bfloat16_rn(h_old + ple_out);
}

// Batched QSA Prep QK + Group Mean Compression (Grid: dim3(B*M_b, 5), Block: 128)
__global__ void q4_qsa_prep_qk_batched_k(
    const __nv_bfloat16* __restrict__ qk_raw,        // [B*M_b, 640]
    const __nv_bfloat16* __restrict__ q_nw,          // [128]
    const __nv_bfloat16* __restrict__ k_nw,          // [128]
    __nv_bfloat16* __restrict__ qsa_q_out,           // [B*M_b, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_k_tail_all,// [max_batch, 10, 4, 128]
    __nv_bfloat16* __restrict__ qsa_k_cache_all,     // nullable [max_batch, 10, max_groups, 128]
    __nv_bfloat16* __restrict__ qsa_stash_k_all,     // [max_batch, 10, ENG_MAX_SPEC_M, 128]
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_groups, float eps,
    uint4* __restrict__ qsa_k_q4_all = nullptr,      // nullable [max_batch, 10, max_groups, 4]
    uint32_t* __restrict__ qsa_k_s8_all = nullptr   // nullable [max_batch, 10, max_groups, 2]
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..3 = Q, 4 = K
    const int d = threadIdx.x; // 0..127
    const int wid = d >> 5, lane = d & 31;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int tok_off = d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];
    const int pos_base = d_bmeta->pos_base[b];
    const int rope_pos = pos_base + t_loc;
    __shared__ float sw[4], sr[64], sr_rot[64];
    __shared__ uint8_t s_sc8[8];

    if (h < 4) {
        const __nv_bfloat16* src = qk_raw + static_cast<int64_t>(t) * 640 + h * 128;
        float qv = __bfloat162float(src[d]);
        float sq = eng_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        float qn = __bfloat162float(__float2bfloat16_rn(qv * sw[0] * (1.0f + __bfloat162float(q_nw[d]))));
        if (d < 64) sr[d] = qn;
        __syncthreads();
        __nv_bfloat16* dst = qsa_q_out + (static_cast<int64_t>(t) * 4 + h) * 128;
        if (d < 32) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
            float ang = static_cast<float>(rope_pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float x0 = sr[d], x1 = sr[d + 32];
            dst[d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
            dst[d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
        } else if (d >= 64) {
            dst[d] = __float2bfloat16_rn(qn);
        }
    } else {
        const int64_t s_a = static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx;
        const __nv_bfloat16* qsa_k_tail  = qsa_k_tail_all  + s_a * 4 * 128;
        __nv_bfloat16*       qsa_k_cache = qsa_k_cache_all ? (qsa_k_cache_all + s_a * max_groups * 128) : nullptr;
        uint4*               qsa_k_q4    = qsa_k_q4_all    ? (qsa_k_q4_all    + s_a * max_groups * 4)   : nullptr;
        uint32_t*            qsa_k_s8    = qsa_k_s8_all    ? (qsa_k_s8_all    + s_a * max_groups * 2)   : nullptr;
        __nv_bfloat16*       qsa_stash_k = qsa_stash_k_all + s_a * ENG_MAX_SPEC_M * 128;
        qsa_stash_k[static_cast<int64_t>(t_loc) * 128 + d] = qk_raw[static_cast<int64_t>(t) * 640 + 512 + d];

        const int g0 = pos_base >> 2;
        if ((rope_pos & 3) == 3) {
            const int g = rope_pos >> 2;
            if (g < max_groups) {
                const int p0 = g * 4;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pj = p0 + j;
                    if (pj < pos_base) {
                        sum += __bfloat162float(qsa_k_tail[(pj - g0 * 4) * 128 + d]);
                    } else {
                        sum += __bfloat162float(qk_raw[static_cast<int64_t>(tok_off + (pj - pos_base)) * 640 + 512 + d]);
                    }
                }
                float km = __bfloat162float(__float2bfloat16_rn(sum * 0.25f));
                float sq = eng_warp_sum(km * km);
                if (lane == 0) sw[wid] = sq;
                __syncthreads();
                if (wid == 0) {
                    float s = (lane < 4) ? sw[lane] : 0.0f;
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + eps);
                }
                __syncthreads();
                float kn = __bfloat162float(__float2bfloat16_rn(km * sw[0] * (1.0f + __bfloat162float(k_nw[d]))));
                if (d < 64) sr[d] = kn;
                __syncthreads();
                if (d < 32) {
                    float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
                    float ang = static_cast<float>(p0) * inv_freq;
                    float sn, cs; sincosf(ang, &sn, &cs);
                    float x0 = sr[d], x1 = sr[d + 32];
                    sr_rot[d]      = __bfloat162float(__float2bfloat16_rn(x0 * cs - x1 * sn));
                    sr_rot[d + 32] = __bfloat162float(__float2bfloat16_rn(x1 * cs + x0 * sn));
                }
                __syncthreads();
                const float kval = (d < 64) ? sr_rot[d] : kn;
                if (qsa_k_cache) qsa_k_cache[static_cast<int64_t>(g) * 128 + d] = __float2bfloat16_rn(kval);
                if (qsa_k_q4 && qsa_k_s8) {
                    q4_qsa_store_k_nvfp4(d, kval, qsa_k_q4 + static_cast<int64_t>(g) * 4,
                                         qsa_k_s8 + static_cast<int64_t>(g) * 2, s_sc8);
                }
            }
        }
    }
}

// Batched QSA Group Scoring (Strided Grid: dim3(B*M_b, 64), Block: 256; supports NVFP4 & BF16!)
__global__ void q4_qsa_score_batched_k(
    const __nv_bfloat16* __restrict__ qsa_q,          // [B*M_b, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_k_cache_all,// nullable [max_batch, 10, max_groups, 128]
    float* __restrict__ scores_out,                   // [B*M_b, scores_stride]
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_groups,
    const uint4* __restrict__ qsa_k_q4_all = nullptr,    // nullable [max_batch, 10, max_groups, 4]
    const uint32_t* __restrict__ qsa_k_s8_all = nullptr  // nullable [max_batch, 10, max_groups, 2]
) {
    const int t = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];
    const int pos_t = d_bmeta->pos_base[b] + t_loc;
    const int comp_groups = min(max_groups, (pos_t + 1) >> 2);
    if (blockIdx.y * 64 >= comp_groups) return;

    const int64_t s_a = static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx;
    const __nv_bfloat16* qk_c = qsa_k_cache_all ? (qsa_k_cache_all + s_a * max_groups * 128) : nullptr;
    const uint4*         qk_q4 = qsa_k_q4_all   ? (qsa_k_q4_all    + s_a * max_groups * 4)   : nullptr;
    const uint32_t*      qk_s8 = qsa_k_s8_all   ? (qsa_k_s8_all    + s_a * max_groups * 2)   : nullptr;

    float q0[4], q1[4], q2[4], q3[4];
    const __nv_bfloat16* qbase = qsa_q + static_cast<int64_t>(t) * 512;
    auto ld4 = [&](const __nv_bfloat16* p, float out[4]) {
        uint2 u = reinterpret_cast<const uint2*>(p)[lane];
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(bb[0]), f1 = __bfloat1622float2(bb[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    };
    ld4(qbase + 0 * 128, q0); ld4(qbase + 1 * 128, q1);
    ld4(qbase + 2 * 128, q2); ld4(qbase + 3 * 128, q3);

    const int blk16 = lane >> 2; // 0..7 (16-elem scale block)
    const int s8_w  = blk16 >> 2;
    const int s8_sh = (blk16 & 3) * 8;
    const int nib_sh = (lane & 1) * 16;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    for (int gb = blockIdx.y; gb * 64 < comp_groups; gb += gridDim.y) {
        const int g_blk_start = gb * 64;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int g = g_blk_start + u * 8 + wid;
            if (g >= comp_groups) break;
            float kf[4];
            if (qk_q4 && qk_s8) {
                const uint32_t w32 = reinterpret_cast<const uint32_t*>(qk_q4 + static_cast<int64_t>(g) * 4)[lane >> 1];
                const uint32_t sw8 = qk_s8[static_cast<int64_t>(g) * 2 + s8_w];
                const float sc = eng_decode_fp8_e4m3(static_cast<uint8_t>((sw8 >> s8_sh) & 0xFFu));
                const uint32_t p16 = (w32 >> nib_sh) & 0xFFFFu;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t nib = (p16 >> (i * 4)) & 0xFu;
                    const uint32_t c = nib & 7u;
                    const float mag = (c <= 4u) ? (0.5f * static_cast<float>(c))
                                    : ((c == 5u) ? 3.0f : ((c == 6u) ? 4.0f : 6.0f));
                    kf[i] = ((nib & 8u) ? -mag : mag) * sc;
                }
            } else {
                ld4(qk_c + static_cast<int64_t>(g) * 128, kf);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = fmaf(q0[i], kf[i], d0); d1 = fmaf(q1[i], kf[i], d1);
                d2 = fmaf(q2[i], kf[i], d2); d3 = fmaf(q3[i], kf[i], d3);
            }
            d0 = eng_warp_sum(d0); d1 = eng_warp_sum(d1); d2 = eng_warp_sum(d2); d3 = eng_warp_sum(d3);
            if (lane == 0) {
                scores_out[static_cast<int64_t>(t) * max_groups + g] =
                    (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * INV_SQRT128;
            }
        }
    }
}

// Per-Sequence Block-M_b (M_b <= 8) Batched QSA Union Deduplication (Grid: B, Block: 256, 16 KB SMEM!)
__global__ void q4_qsa_union_merge_batched_k(
    const int32_t* __restrict__ sel_groups, // [B*M_b, 512]
    const int32_t* __restrict__ n_sel_arr,  // [B*M_b]
    const BatchPackMeta* __restrict__ d_bmeta,
    int32_t* __restrict__ b_ugroups,        // [B, 4096]
    uint8_t* __restrict__ b_umasks,         // [B, 4096]
    int32_t* __restrict__ b_ulen,           // [B]
    uint8_t* __restrict__ b_loc_mask        // [B*M_b]
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (b >= d_bmeta->B) return;
    const int mt = d_bmeta->width(b);
    if (mt <= 0 || mt > 8) return;
    const int t0 = d_bmeta->first(b);

    __shared__ int32_t  s_sel[8][Q4Plan::QSA_GROUP_BUDGET];
    __shared__ int32_t  s_nsel[8];
    __shared__ uint32_t s_ulen;

    if (tid < 8) s_nsel[tid] = (tid < mt) ? n_sel_arr[t0 + tid] : 0;
    if (tid == 0) s_ulen = 0u;
    const int tot_u4 = mt * 128;
    for (int idx = tid; idx < tot_u4; idx += 256) {
        reinterpret_cast<uint4*>(&s_sel[0][0])[idx] =
            reinterpret_cast<const uint4*>(sel_groups + static_cast<int64_t>(t0) * Q4Plan::QSA_GROUP_BUDGET)[idx];
    }
    __syncthreads();

    const int pos_base = d_bmeta->pos_base[b];
    const int g0_blk   = pos_base >> 2;
    int32_t* dst_g = b_ugroups + static_cast<int64_t>(b) * 4096;
    uint8_t* dst_m = b_umasks  + static_cast<int64_t>(b) * 4096;

    auto has_group = [&](int tt, int32_t g) -> bool {
        const int n = s_nsel[tt];
        const int32_t* row = s_sel[tt];
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (row[mid] < g) lo = mid + 1;
            else hi = mid;
        }
        return (lo < n && row[lo] == g);
    };

    if (wid < mt) {
        const int my_n = s_nsel[wid];
        const int32_t* my_row = s_sel[wid];
        const uint32_t lane_mask = (1u << lane) - 1u;
        uint32_t loc_bits = 0u;

        for (int base = 0; base < my_n; base += 32) {
            const int i = base + lane;
            bool emit = false;
            int32_t g = 0;
            uint32_t msk = 0u;
            if (i < my_n) {
                g = my_row[i];
                if (g >= g0_blk) {
                    const int diff = g - g0_blk;
                    if (diff < 8) loc_bits |= (1u << diff);
                } else {
                    bool dup = false;
                    for (int tt = 0; tt < wid; ++tt) {
                        if (has_group(tt, g)) { dup = true; break; }
                    }
                    if (!dup) {
                        emit = true;
                        msk = 1u << wid;
                        for (int tt = wid + 1; tt < mt; ++tt) {
                            if (has_group(tt, g)) msk |= (1u << tt);
                        }
                    }
                }
            }
            const uint32_t bm = __ballot_sync(0xffffffffu, emit);
            const uint32_t wcnt = static_cast<uint32_t>(__popc(bm));
            uint32_t wbase = 0u;
            if (lane == 0 && wcnt > 0u) wbase = atomicAdd(&s_ulen, wcnt);
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (emit) {
                const uint32_t pos = wbase + static_cast<uint32_t>(__popc(bm & lane_mask));
                dst_g[pos] = g;
                dst_m[pos] = static_cast<uint8_t>(msk & 0xFFu);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) loc_bits |= __shfl_xor_sync(0xffffffffu, loc_bits, o);
        if (lane == 0) b_loc_mask[t0 + wid] = static_cast<uint8_t>(loc_bits & 0xFFu);
    }
    __syncthreads();
    if (tid == 0) b_ulen[b] = static_cast<int32_t>(s_ulen);
}

// Per-Sequence Union-Deduplicated Blackwell FP16 TC Split-K Batched QSA Sparse Attention (Grid: dim3(n_splits, HKV=2, B), Block: 256)
__global__ void __launch_bounds__(256, 1)
q4_attn_qsa_union_splitk_batched_fp8_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [B*M_b, HQ, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache_all,// [max_batch, 10, max_ctx, HKV, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache_all,
    const int32_t* __restrict__ b_ugroups,        // [B, 4096]
    const uint8_t* __restrict__ b_umasks,         // [B, 4096]
    const int32_t* __restrict__ b_ulen,           // [B]
    const uint8_t* __restrict__ b_loc_mask,       // [B*M_b]
    float* __restrict__ part_o,                   // [B*M_b, HQ, n_splits, 256]
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_ctx, int n_splits, int HQ = 16, int HKV = 2
) {
    const int sp   = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int b    = blockIdx.z;
    if (b >= d_bmeta->B) return;
    const int mt = d_bmeta->width(b);
    if (mt <= 0 || mt > 8) return;
    const int t0 = d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2, t4 = lane & 3;
    const int h    = kv_h * 8 + wid;

    const int pb_blk      = d_bmeta->pos_base[b];
    const int g0_blk      = pb_blk >> 2;
    const int loc_p0      = g0_blk * 4;
    const int loc_end     = pb_blk + mt;
    const int U           = b_ulen[b];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_tot_tiles = n_u_tiles + 1;
    const int chunk       = (n_tot_tiles + n_splits - 1) / n_splits;
    const int k_start     = sp * chunk;
    const int k_end       = min(n_tot_tiles, k_start + chunk);

    if (k_start >= k_end) {
        for (int u = 0; u < mt; ++u) {
            const int64_t out_idx = (static_cast<int64_t>(t0 + u) * HQ + h) * n_splits + sp;
            if (lane == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4*>(part_o + out_idx * 256)[lane]      = z;
            reinterpret_cast<float4*>(part_o + out_idx * 256)[32 + lane] = z;
        }
        return;
    }

    const int64_t kv_layer_off = (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * max_ctx * (HKV * 256);
    const __nv_fp8_e4m3* k_cache = k_cache_all + kv_layer_off;
    const __nv_fp8_e4m3* v_cache = v_cache_all + kv_layer_off;
    const int32_t* ug = b_ugroups + static_cast<int64_t>(b) * 4096;
    const uint8_t* um = b_umasks  + static_cast<int64_t>(b) * 4096;

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;
    __shared__ alignas(16) uint4   s_raw[2][16][16];
    __shared__ alignas(16) uint4   s_KV[16][32];
    __shared__ alignas(16) __half2 s_P[8][16][4];
    __shared__ alignas(16) float   s_ML[8][4][4];
    __shared__ alignas(16) uint8_t s_loc[8];

    if (tid < 8) s_loc[tid] = (tid < mt) ? b_loc_mask[t0 + tid] : 0u;
    if (gid == 0) {
        s_ML[wid][t4][0] = -1e30f; s_ML[wid][t4][1] = 0.0f;
        s_ML[wid][t4][2] = -1e30f; s_ML[wid][t4][3] = 0.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    uint32_t q_b[16][2];
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
            __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
            memcpy(&b_lo, &h0, 4); memcpy(&b_hi, &h1, 4);
        }
        q_b[d][0] = b_lo; q_b[d][1] = b_hi;
    }

    auto issue_cp = [&](int s_slot, const __nv_fp8_e4m3* cache_ptr, int tk) {
        const int r = tid >> 4, c16 = tid & 15;
        bool valid = false;
        int phys = 0;
        if (tk < n_u_tiles) {
            const int ui = tk * 4 + (r >> 2);
            if (ui < U) { valid = true; phys = ug[ui] * 4 + (r & 3); }
        } else {
            const int p = loc_p0 + r;
            if (p < loc_end) { valid = true; phys = p; }
        }
        const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_h) * 256) : 0;
        eng_cp_async_cg_16(&s_raw[s_slot][r][c16], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c16, valid);
        eng_cp_async_commit();
    };

    auto unpack_tile = [&](int s_slot) {
        const int r = tid >> 4, c16 = tid & 15;
        const int c4_0 = (c16 * 2) ^ (r & 7);
        const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
        const uint4 raw = s_raw[s_slot][r][c16];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw.x, &hv[0]); eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
        s_KV[r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        eng_unpack4_fp8_h2_hw(raw.z, &hv[0]); eng_unpack4_fp8_h2_hw(raw.w, &hv[2]);
        s_KV[r][c4_1] = *reinterpret_cast<const uint4*>(&hv[0]);
    };

    issue_cp(0, k_cache, k_start);
    issue_cp(1, v_cache, k_start);

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        const bool has_nxt = (k + 1 < k_end);
        eng_cp_async_wait<1>();
        __syncthreads();
        unpack_tile(0);
        __syncthreads();
        if (has_nxt) issue_cp(0, k_cache, k + 1);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
        }

        const int q0 = t4 * 2, q1 = q0 + 1;
        bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
        if (k < n_u_tiles) {
            const int u_lo = k * 4 + (gid >> 2);
            const int u_hi = k * 4 + 2 + (gid >> 2);
            const uint8_t ml = (u_lo < U) ? um[u_lo] : 0u;
            const uint8_t mh = (u_hi < U) ? um[u_hi] : 0u;
            ok0_lo = (q0 < mt) && (((ml >> q0) & 1u) != 0u);
            ok1_lo = (q1 < mt) && (((ml >> q1) & 1u) != 0u);
            ok0_hi = (q0 < mt) && (((mh >> q0) & 1u) != 0u);
            ok1_hi = (q1 < mt) && (((mh >> q1) & 1u) != 0u);
        } else {
            auto loc_ok = [&](int qi, int p) -> bool {
                if (qi >= mt || p >= loc_end) return false;
                const int q_pos = pb_blk + qi;
                if (p > q_pos) return false;
                const int q_comp_end = (q_pos + 1) & ~3;
                if (p >= q_comp_end) return true;
                const int gd = (p >> 2) - g0_blk;
                return (gd >= 0 && gd < 8) && (((s_loc[qi] >> gd) & 1u) != 0u);
            };
            ok0_lo = loc_ok(q0, loc_p0 + gid);
            ok1_lo = loc_ok(q1, loc_p0 + gid);
            ok0_hi = loc_ok(q0, loc_p0 + gid + 8);
            ok1_hi = loc_ok(q1, loc_p0 + gid + 8);
        }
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
        float m_i0 = s_ML[wid][t4][0], l_i0 = s_ML[wid][t4][1];
        float m_i1 = s_ML[wid][t4][2], l_i1 = s_ML[wid][t4][3];

        const bool v0 = (mt0 > -1e19f);
        const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
        const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
        const float p0_w = (v0 && ok0_lo) ? eng_exp2f(s0 - m_new0) : 0.0f;
        const float p2_w = (v0 && ok0_hi) ? eng_exp2f(s2 - m_new0) : 0.0f;
        float lt0 = p0_w + p2_w;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
        if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

        const bool v1 = (mt1 > -1e19f);
        const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
        const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
        const float p1_w = (v1 && ok1_lo) ? eng_exp2f(s1 - m_new1) : 0.0f;
        const float p3_w = (v1 && ok1_hi) ? eng_exp2f(s3 - m_new1) : 0.0f;
        float lt1 = p1_w + p3_w;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

        if (gid == 0) {
            s_ML[wid][t4][0] = m_i0; s_ML[wid][t4][1] = l_i0;
            s_ML[wid][t4][2] = m_i1; s_ML[wid][t4][3] = l_i1;
        }
        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o0[d] *= alpha0; o2[d] *= alpha0;
                o1[d] *= alpha1; o3[d] *= alpha1;
            }
        }
        s_P[wid][gid][t4]     = __floats2half2_rn(p0_w, p1_w);
        s_P[wid][gid + 8][t4] = __floats2half2_rn(p2_w, p3_w);
        __syncwarp();
        uint32_t pb0, pb1;
        eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        __syncwarp();

        if (has_nxt) { eng_cp_async_wait<1>(); } else { eng_cp_async_wait<0>(); }
        __syncthreads();
        unpack_tile(1);
        __syncthreads();
        if (has_nxt) issue_cp(1, v_cache, k + 1);

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    }
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(&s_KV[0][0]) + wid * 256;
    const int q0_ep = t4 * 2, q1_ep = q0_ep + 1;
    if (gid == 0) {
        const float m0 = s_ML[wid][t4][0], l0 = s_ML[wid][t4][1];
        const float m1 = s_ML[wid][t4][2], l1 = s_ML[wid][t4][3];
        if (q0_ep < mt) {
            const int64_t idx0 = (static_cast<int64_t>(t0 + q0_ep) * HQ + h) * n_splits + sp;
            part_m[idx0] = (m0 > -1e19f) ? (m0 * LN2) : -1e30f;
            part_l[idx0] = l0;
        }
        if (q1_ep < mt) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + q1_ep) * HQ + h) * n_splits + sp;
            part_m[idx1] = (m1 > -1e19f) ? (m1 * LN2) : -1e30f;
            part_l[idx1] = l1;
        }
    }
    for (int u = 0; u < mt; ++u) {
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = odd ? o1[d] : o0[d];
                s_out[d * 16 + gid + 8] = odd ? o3[d] : o2[d];
            }
        }
        __syncwarp();
        const int64_t idx = (static_cast<int64_t>(t0 + u) * HQ + h) * n_splits + sp;
        float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        po4[lane]      = so4[lane];
        po4[32 + lane] = so4[32 + lane];
        __syncwarp();
    }
}

// Batched QSA Radix Top-512 (Grid: (B*M_b), Block: 256)
__global__ void q4_qsa_radix_topk512_batched_k(
    const float* __restrict__ scores,         // [B*M_b, max_groups]
    int32_t* __restrict__ sel_groups,         // [B*M_b, 512]
    int32_t* __restrict__ n_sel_out,          // [B*M_b]
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_groups
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int pos_t = d_bmeta->pos_base[b] + t_loc;
    const int comp_groups = min(max_groups, (pos_t + 1) >> 2);
    int32_t* dst = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;

    if (comp_groups <= Q4Plan::QSA_GROUP_BUDGET) {
        for (int i = tid; i < Q4Plan::QSA_GROUP_BUDGET; i += 256) {
            dst[i] = (i < comp_groups) ? i : -1;
        }
        if (tid == 0) n_sel_out[t] = comp_groups;
        return;
    }

    const float* sc = scores + static_cast<int64_t>(t) * max_groups;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt_gt;
    __shared__ uint32_t s_cnt_eq;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_warp_off[8];

    auto f2ord = [](float v) -> uint32_t {
        uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    if (tid == 0) { s_prefix = 0u; s_rem = Q4Plan::QSA_GROUP_BUDGET; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t pref = s_prefix;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int g = tid; g < comp_groups; g += 256) {
            uint32_t ord = f2ord(sc[g]);
            if ((ord & mask) == pref) atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int bb = 255; bb >= 0; --bb) {
                uint32_t c = s_hist[bb];
                if (c >= rem) { chosen = static_cast<uint32_t>(bb); break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int wid = tid >> 5, lane = tid & 31;
    if (tid == 0) { s_cnt_gt = 0u; s_cnt_eq = 0u; }
    __syncthreads();
    for (int g = tid; g < comp_groups; g += 256) {
        if (f2ord(sc[g]) > thresh) atomicAdd(&s_cnt_gt, 1u);
    }
    __syncthreads();
    const uint32_t max_eq = (s_cnt_gt < Q4Plan::QSA_GROUP_BUDGET) ? (Q4Plan::QSA_GROUP_BUDGET - s_cnt_gt) : 0u;
    __syncthreads();
    if (tid == 0) s_cnt_gt = 0u;
    __syncthreads();

    for (int base = 0; base < comp_groups; base += 256) {
        const int g = base + tid;
        int is_gt = 0, is_eq = 0;
        if (g < comp_groups) {
            uint32_t ord = f2ord(sc[g]);
            is_gt = (ord > thresh) ? 1 : 0;
            is_eq = (ord == thresh) ? 1 : 0;
        }
        uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq != 0);
        if (lane == 0) s_warp_cnt[wid] = __popc(eq_m);
        __syncthreads();
        if (tid == 0) {
            int run = static_cast<int>(s_cnt_eq);
            for (int w = 0; w < 8; ++w) { s_warp_off[w] = run; run += s_warp_cnt[w]; }
            s_cnt_eq = static_cast<uint32_t>(run);
        }
        __syncthreads();
        int take = is_gt;
        if (is_eq) {
            int eq_rank = s_warp_off[wid] + __popc(eq_m & ((1u << lane) - 1u));
            if (static_cast<uint32_t>(eq_rank) < max_eq) take = 1;
        }
        uint32_t tk_m = __ballot_sync(0xffffffffu, take != 0);
        if (lane == 0) s_warp_cnt[wid] = __popc(tk_m);
        __syncthreads();
        if (tid == 0) {
            int run = static_cast<int>(s_cnt_gt);
            for (int w = 0; w < 8; ++w) { s_warp_off[w] = run; run += s_warp_cnt[w]; }
            s_cnt_gt = static_cast<uint32_t>(run);
        }
        __syncthreads();
        if (take) {
            int out_idx = s_warp_off[wid] + __popc(tk_m & ((1u << lane) - 1u));
            if (out_idx < Q4Plan::QSA_GROUP_BUDGET) dst[out_idx] = g;
        }
        __syncthreads();
    }
    if (tid == 0) n_sel_out[t] = Q4Plan::QSA_GROUP_BUDGET;
}

// Batched QSA Sparse Split-K Attention (handles mixed short <=2K AND long >2K streams in ONE batch!)
// Grid: dim3(n_splits, HKV=2, B*M_b), Block: 256.
template <bool KV_BF16>
__global__ void __launch_bounds__(256, 2)
q4_attn_qsa_sparse_splitk_batched_k(
    const __nv_bfloat16* __restrict__ q,          // [B*M_b, HQ, 256]
    const void* __restrict__ k_cache_all_v,       // [max_batch, 10, max_ctx, HKV, 256]
    const void* __restrict__ v_cache_all_v,
    const int32_t* __restrict__ sel_groups,       // [B*M_b, 512]
    const int32_t* __restrict__ n_sel_arr,        // [B*M_b]
    float* __restrict__ part_o,                   // [B*M_b, HQ, n_splits, 256]
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_ctx, int n_splits, int HQ = 16, int HKV = 2
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y; // 0..HKV-1
    const int t  = blockIdx.z; // 0..B*M_b - 1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b = d_bmeta->owner(t);
    if (b >= d_bmeta->B) return;
    const int t_loc = t - d_bmeta->first(b);
    const int slot = d_bmeta->slot_id[b];
    const int pos_t = d_bmeta->pos_base[b] + t_loc;
    const int h = kh * 8 + wid;

    const int n_sel = n_sel_arr[t];
    const int chunk = (n_sel + n_splits - 1) / n_splits;
    const int g_start = sp * chunk;
    const int g_end   = min(n_sel, g_start + chunk);
    const int comp_end_pos = ((pos_t + 1) >> 2) * 4;
    const int tail_cnt = (sp == 0) ? ((pos_t + 1) - comp_end_pos) : 0;

    const int64_t out_idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
    if (g_start >= g_end && tail_cnt == 0) {
        if (lane == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 0] = z;
        reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 1] = z;
        return;
    }

    constexpr float SCALE = 1.0f / 16.0f;
    float qf[8];
    const uint4 qv = reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t) * HQ + h) * 256)[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(qb[i]);
        qf[2 * i] = f2.x * SCALE; qf[2 * i + 1] = f2.y * SCALE;
    }
    float m_i = -1e30f, l_i = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    __shared__ __nv_bfloat16 s_K[16][256];
    __shared__ __nv_bfloat16 s_V[16][256];

    const int64_t kv_layer_off = (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * max_ctx * (HKV * 256);
    const __nv_fp8_e4m3* kc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(k_cache_all_v) + kv_layer_off;
    const __nv_fp8_e4m3* vc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(v_cache_all_v) + kv_layer_off;
    const __nv_bfloat16* kc_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_cache_all_v) + kv_layer_off;
    const __nv_bfloat16* vc_bf16 = reinterpret_cast<const __nv_bfloat16*>(v_cache_all_v) + kv_layer_off;

    auto load_row = [&](int sm_row, int phys) {
        const int64_t off = (static_cast<int64_t>(phys) * HKV + kh) * 256;
        const int c16 = tid & 15;
        if constexpr (KV_BF16) {
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 1];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 1];
        } else {
            const uint4 rk = reinterpret_cast<const uint4*>(kc_fp8 + off)[c16];
            const uint4 rv = reinterpret_cast<const uint4*>(vc_fp8 + off)[c16];
            const uint8_t* bk = reinterpret_cast<const uint8_t*>(&rk);
            const uint8_t* bv = reinterpret_cast<const uint8_t*>(&rv);
            __nv_bfloat162 ok[8], ov[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ok[i] = __floats2bfloat162_rn(eng_decode_fp8_e4m3(bk[2 * i]), eng_decode_fp8_e4m3(bk[2 * i + 1]));
                ov[i] = __floats2bfloat162_rn(eng_decode_fp8_e4m3(bv[2 * i]), eng_decode_fp8_e4m3(bv[2 * i + 1]));
            }
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 0] = *reinterpret_cast<const uint4*>(&ok[0]);
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 1] = *reinterpret_cast<const uint4*>(&ok[4]);
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 0] = *reinterpret_cast<const uint4*>(&ov[0]);
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 1] = *reinterpret_cast<const uint4*>(&ov[4]);
        }
    };
    auto proc_rows = [&](int n_rows) {
        float sc_arr[16];
        float m_tile = -1e30f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_rows) {
                const uint4 kv = reinterpret_cast<const uint4*>(s_K[r])[lane];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 k2 = __bfloat1622float2(kb[i]);
                    dot = fmaf(qf[2 * i], k2.x, fmaf(qf[2 * i + 1], k2.y, dot));
                }
                dot = eng_warp_sum(dot);
                sc_arr[r] = dot; m_tile = fmaxf(m_tile, dot);
            }
        }
        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = (m_i > -1e29f) ? __expf(m_i - m_new) : 0.0f;
        l_i *= alpha;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] *= alpha;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_rows) {
                const float p = __expf(sc_arr[r] - m_new);
                l_i += p;
                const uint4 vv = reinterpret_cast<const uint4*>(s_V[r])[lane];
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 v2 = __bfloat1622float2(vb[i]);
                    o[2 * i] = fmaf(p, v2.x, o[2 * i]); o[2 * i + 1] = fmaf(p, v2.y, o[2 * i + 1]);
                }
            }
        }
        m_i = m_new;
    };

    const int32_t* sg = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    const int ld_row = tid >> 4;
    for (int gi = g_start; gi < g_end; gi += 4) {
        const int n_rows = min(4, g_end - gi) * 4;
        if (ld_row < n_rows) load_row(ld_row, sg[gi + (ld_row >> 2)] * 4 + (ld_row & 3));
        __syncthreads();
        proc_rows(n_rows);
        __syncthreads();
    }
    if (tail_cnt > 0) {
        if (ld_row < tail_cnt) load_row(ld_row, comp_end_pos + ld_row);
        __syncthreads();
        proc_rows(tail_cnt);
        __syncthreads();
    }
    if (lane == 0) { part_m[out_idx] = m_i; part_l[out_idx] = l_i; }
    reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 0] = make_float4(o[0], o[1], o[2], o[3]);
    reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 1] = make_float4(o[4], o[5], o[6], o[7]);
}

// Pack predicted hidden rows [b, 1..M_b-1] from [B*M_b, 2048] -> [B*(M_b-1), 2048] for ONE batched drafter lm_head!
__global__ void q4_batch_gather_pred_h_k(
    const __nv_bfloat16* __restrict__ dr_norm,   // [B * M_b, 2048]
    __nv_bfloat16* __restrict__ pred_out,        // [B * (M_b - 1), 2048]
    int B, int M_b
) {
    const int K_b = M_b - 1;
    const int out_row = blockIdx.x; // 0 .. B*K_b - 1
    if (out_row >= B * K_b) return;
    const int b = out_row / K_b;
    const int k = out_row - b * K_b;
    const int src_row = b * M_b + 1 + k;
    const int c8 = threadIdx.x; // 0..255 -> 256 * 8 = 2048 BF16!
    reinterpret_cast<uint4*>(pred_out + static_cast<int64_t>(out_row) * 2048)[c8] =
        reinterpret_cast<const uint4*>(dr_norm + static_cast<int64_t>(src_row) * 2048)[c8];
}

// Zero-sync per-stream draft packer for Stage 2D Continuous Batching (Grid: (1), Block: 32; 100% CUDA-graph safe!)
__global__ void q4_batch_pack_stream_drafts_k(
    int32_t anchor_fallback,
    const DrHeadMeta* __restrict__ d_hm_b,       // nullable; if non-null reads anchor = d_hm_b[b].bonus_tok!
    const int32_t* __restrict__ src_drafts,      // [K_b]
    const float*   __restrict__ src_top1_probs,  // [K_b] (nullable)
    const int32_t* __restrict__ src_q_ids,       // [K_b, 32] (nullable)
    const double*  __restrict__ src_q_probs,     // [K_b, 32] (nullable)
    const int32_t* __restrict__ src_q_lens,      // [K_b] (nullable)
    int32_t* __restrict__ dst_tok_ids,           // [B * M_b]
    float*   __restrict__ dst_tok_reach,         // [B * M_b]
    int32_t* __restrict__ dst_b_drafts,          // [4, 24]
    int32_t* __restrict__ dst_b_q_ids,           // [4, 24, 32]
    double*  __restrict__ dst_b_q_probs,         // [4, 24, 32]
    int32_t* __restrict__ dst_b_q_lens,          // [4, 24]
    int b, int M_b, int copy_q
) {
    const int lane = threadIdx.x;
    const int K_b = M_b - 1;
    const int tok_off = b * M_b;
    const int32_t anchor = d_hm_b ? d_hm_b[b].bonus_tok : anchor_fallback;
    if (lane == 0) {
        dst_tok_ids[tok_off] = anchor;
        dst_tok_reach[tok_off] = 1.0f;
        float r = 1.0f;
        for (int k = 0; k < K_b; ++k) {
            int32_t dk = src_drafts[k];
            dst_tok_ids[tok_off + 1 + k] = dk;
            dst_b_drafts[b * ENG_MAX_SPEC_M + k] = dk;
            float p = src_top1_probs ? fminf(1.0f, fmaxf(0.01f, src_top1_probs[k])) : 0.85f;
            r *= p;
            dst_tok_reach[tok_off + 1 + k] = r;
            if (copy_q && src_q_lens) dst_b_q_lens[b * ENG_MAX_SPEC_M + k] = src_q_lens[k];
        }
    }
    if (copy_q && src_q_ids && src_q_probs) {
        for (int k = 0; k < K_b; ++k) {
            dst_b_q_ids[(b * ENG_MAX_SPEC_M + k) * 32 + lane]   = src_q_ids[k * 32 + lane];
            dst_b_q_probs[(b * ENG_MAX_SPEC_M + k) * 32 + lane] = src_q_probs[k * 32 + lane];
        }
    }
}

} // namespace q4_eng
