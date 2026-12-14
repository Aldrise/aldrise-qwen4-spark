#pragma once
#include "q4_arch_kernels.cuh"
#include "w11_dec_sam.cuh"
#include "w16_wide.cuh"
namespace q4_eng {
// Grid = V_sub / 256, block = 256. Requires V_sub % 256 == 0.
template<int M_TILES>
__global__ void __launch_bounds__(256, 2) w9_draft_unary_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q,      // [N/32, K/32, 32] uint4 (K % 64 == 0)
    const uint16_t* __restrict__ W_s,   // [N/32, K/32, 32] packed 2-FP8 scales
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, int K, float ws2, int V_mk, float ext_bias
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 8 + wid;
    const int gp_k = K >> 5, k_h2 = K >> 1;
    const int64_t w_base = static_cast<int64_t>(n_blk) * gp_k * 32;
    const bool valid_w = (n_blk * 32 < N);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __align__(16) __half2 s_X[M_CAP][36];  // 1.15 / 2.30 / 3.45 KB
    __shared__ __align__(16) __half2 s_W[8][32][8];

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
        for (int idx = tid; idx < M_CAP * 8; idx += 256) {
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

    static_assert(M_TILES >= 1 && M_TILES <= 3);
    static_assert(sizeof(s_W) == 8 * 256 * sizeof(float));
    float* tile = reinterpret_cast<float*>(s_W);
    auto flush_w = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        const int slot = (lane & 3) * 2;
        const int row = wid * 32 + (lane >> 2);
        auto put = [&](int m, int r, float f) { tile[m * 256 + (r ^ (m << 2))] = f; };
        put(slot, row,      r0_0); put(slot+1, row,      r0_1);
        put(slot, row +  8, r0_2); put(slot+1, row +  8, r0_3);
        put(slot, row + 16, r1_0); put(slot+1, row + 16, r1_1);
        put(slot, row + 24, r1_2); put(slot+1, row + 24, r1_3);
        __syncthreads();
        if (wid < m_cnt) {
            const int m = m_base + wid;
            const int dst = m * (N >> 8) + blockIdx.x;
            const int v0 = blockIdx.x * 256;
            float v[8], mx = -1.e30f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float z = tile[wid * 256 + g * 32 + (lane ^ (wid << 2))];
                const float u = __bfloat162float(__float2bfloat16_rn(z * ws2 * X_sc[m]));
                v[g] = u + (v0 + g * 32 + lane >= V_mk ? ext_bias : 0.f);
                mx = fmaxf(mx, v[g]);
            }
            mx = eng_warp_max(mx);
            unsigned key[8];
            float sum = 0.f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                key[g] = unsigned(pack_max_val_id(v[g], 0u) >> 32);
                const float s = eng_warp_sum(__expf(v[g] - mx));
                if (lane == g) sum = s;
            }
            #pragma unroll
            for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
            if (!lane) { blk_max[dst] = mx; blk_sum[dst] = sum; }
            #pragma unroll 1
            for (int rank = 0; rank < 4; ++rank) {
                unsigned best = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g) best = max(best, key[g]);
                best = __reduce_max_sync(0xffffffffu, best);
                unsigned id = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    if (key[g] == best) id = g * 32 + lane;
                id = __reduce_max_sync(0xffffffffu, id);
                if (!lane) {
                    blk_id[4 * dst + rank] = v0 + id;
                    blk_val[4 * dst + rank] = __uint_as_float(
                        (best & 0x80000000u) ? (best ^ 0x80000000u) : ~best);
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    if (g * 32 + lane == id)
                        key[g] = unsigned(pack_max_val_id(-1.e30f, 0u) >> 32);
            }
        }
    };
    flush_w(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_w(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_w(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}


constexpr int W9_DRAFT_SMEM = 128 * 129 * sizeof(unsigned);
struct alignas(16) W9DraftSlot {
    int32_t sub[32];
    float score[32], mx, tail;
};

// Per-slot 256 -> 64 -> 32, including all removed mass. Keep the source
// ranking code and tie conventions. Each block is independent of history.
__global__ void w9_draft_ready_k(
        const int32_t* d_sl_sub256, const float* d_sl_uval256,
        const float* d_sl_tail_max, const float* d_sl_tail_sum,
        W9DraftSlot* slots, int start) {
    const int j = start + blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    constexpr int K_SL = 32;
    __shared__ int32_t s_cand64_sub[64], s_sub32[32];
    __shared__ float s_cand64_uv[64], s_uval32[32], s_sw[8];
    __shared__ float s_slot_tail_max, s_slot_tail_sum;
    // Zero-CTA-barrier 2-stage Warp Top-32 extraction from Top-256 buffer (2 barriers vs 64 barriers/slot!):
    // Stage A: Each of the 8 warps extracts its local Top-8 (8 x 8 = 64) purely via warp shuffles!
    const int32_t my_sub = d_sl_sub256[j * 256 + tid];
    const float   orig_uv = d_sl_uval256[j * 256 + tid];
    float cur_uv = orig_uv;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = pack_max_val_id(cur_uv, static_cast<uint32_t>(lane));
        pk=astra8_tree_id<true>(pk);
        const int win_lane = static_cast<int>(pk & 0xFFFFFFFFull);
        if (lane == win_lane) {
            s_cand64_sub[wid * 8 + k] = my_sub;
            s_cand64_uv[wid * 8 + k]  = cur_uv;
            cur_uv = -1e30f;
        }
    }
    const float t_max0 = d_sl_tail_max[j];
    // Partial tail sum from the 256 - 64 = 192 items already eliminated in Stage A
    float rem_exp = (cur_uv > -1e20f) ? __expf(cur_uv - t_max0) : 0.0f;
    rem_exp = eng_warp_sum(rem_exp);
    if (lane == 0) s_sw[wid] = rem_exp;
    __syncthreads();

    // Stage B: Warp 0 holds all 64 candidates (2 per lane) and extracts exact Global Top-32 with 0 CTA barriers!
    if (wid == 0) {
        float v0 = s_cand64_uv[lane];
        float v1 = s_cand64_uv[lane + 32];
        const int32_t id0 = s_cand64_sub[lane];
        const int32_t id1 = s_cand64_sub[lane + 32];
        for (int k = 0; k < K_SL; ++k) {
            const bool pick1 = (v1 > v0);
            const float best_v = pick1 ? v1 : v0;
            const uint32_t best_idx = static_cast<uint32_t>(pick1 ? (lane + 32) : lane);
            uint64_t pk = pack_max_val_id(best_v, best_idx);
            pk=astra8_tree_id<true>(pk);
            const int win_idx = static_cast<int>(pk & 0xFFFFFFFFull);
            if (win_idx == lane) {
                s_sub32[k]  = id0;
                s_uval32[k] = v0;
                v0 = -1e30f;
            } else if (win_idx == lane + 32) {
                s_sub32[k]  = id1;
                s_uval32[k] = v1;
                v1 = -1e30f;
            }
        }
        float stage_b_rem = ((v0 > -1e20f) ? __expf(v0 - t_max0) : 0.0f)
                          + ((v1 > -1e20f) ? __expf(v1 - t_max0) : 0.0f);
        float sm = stage_b_rem + ((lane < 8) ? s_sw[lane] : 0.0f);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            s_slot_tail_max = t_max0;
            s_slot_tail_sum = d_sl_tail_sum[j] + sm;
        }
    }
    __syncthreads();


    if (!wid) {
        slots[j].sub[lane] = s_sub32[lane];
        slots[j].score[lane] = s_uval32[lane];
        if (!lane) { slots[j].mx = s_slot_tail_max; slots[j].tail = s_slot_tail_sum; }
    }
}

template<bool parallel_gate=false>
__device__ __forceinline__ void w9_draft_engram(const unsigned* w9_proj,
    const float* __restrict__ d_hp,
    const float* __restrict__ d_q34,
    const float* __restrict__ d_q56,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias,
    float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    int32_t t5, int32_t t4, int32_t t3, int32_t t2, int32_t t1,
    int j, int r,
    float* s_e34, float* s_e56, float* s_k34, float* s_k56, float* s_sw,
    int8_t* out_ei8, float& out_esc
) {
    const int wid  = r >> 5;
    const int lane = r & 31;
    // WT-9: safe for blockDim > 256 (fused into topk_reduce with red_threads >= 256).
    // Only the first 256 threads produce outputs; extra warps still hit every barrier.
    const bool act = (r < 256);
    const int rr = act ? r : 255;
    const int32_t t1_cl = max(0, min(Q4Plan::VOCAB_SIZE - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + rr]);
    const float hp = d_hp[j * 256 + rr];
    float e_r = act ? __bfloat162float(__float2bfloat16_rn(p1 * hp)) : 0.0f;

    if (e3_0 && eng_k_proj && d_q34) {
        const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
        const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
        const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
        const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
        const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
        const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
        const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

        const uint64_t key2 = (a2 << 18) | a1;
        const uint64_t key3 = (a3 << 36) | key2;
        const uint64_t key4 = q4_eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const uint64_t key5 = q4_eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

        const uint64_t h3a = q4_eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const uint64_t h3b = q4_eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const uint64_t h4a = q4_eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const uint64_t h4b = q4_eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const uint64_t h5a = q4_eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const uint64_t h5b = q4_eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const uint64_t h6a = q4_eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const uint64_t h6b = q4_eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

        const float v34 = 0.5f * (
            (__bfloat162float(e3_0[h3a * 256 + rr]) + __bfloat162float(e3_1[h3b * 256 + rr])) +
            (__bfloat162float(e4_0[h4a * 256 + rr]) + __bfloat162float(e4_1[h4b * 256 + rr])));
        const float v56 = 0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + rr]) + __bfloat162float(e5_1[h5b * 256 + rr])) +
            (__bfloat162float(e6_0[h6a * 256 + rr]) + __bfloat162float(e6_1[h6b * 256 + rr])));
        if (act) { s_e34[rr] = v34; s_e56[rr] = v56; }
        __syncthreads();

        if constexpr (parallel_gate) {
            // Wave 15 only. Split each 256-component gate projection between
            // two warps with four independent accumulators per output.
            const int col=rr&127;
            const float* x=col<64 ? s_e34 : s_e56;
            float acc[4]={};
            #pragma unroll 4
            for (int b=0;b<64;b+=4) {
                #pragma unroll
                for (int l=0;l<4;++l) {
                    const int pair=(rr>>7)*64+b+l;
                    const float2 w=__bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(w9_proj)[pair*129+col]);
                    acc[l]=fmaf(w.x,x[2*pair],fmaf(w.y,x[2*pair+1],acc[l]));
                }
            }
            float sum=(acc[0]+acc[1])+(acc[2]+acc[3]);
            __syncthreads();
            if (rr>=128) s_e34[col]=sum;
            __syncthreads();
            if (rr<64) s_k34[rr]=sum+s_e34[rr];
            else if (rr<128) s_k56[rr-64]=sum+s_e34[rr];
        } else if (rr < 128) {
            const float* x = rr < 64 ? s_e34 : s_e56;
            float sum = 0.f;
            #pragma unroll 4
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(w9_proj)[(c / 2) * 129 + rr]);
                sum = fmaf(kf.x, x[c], fmaf(kf.y, x[c + 1], sum));
            }
            if (rr < 64) s_k34[rr] = sum;
            else s_k56[rr - 64] = sum;
        }
        __syncthreads();

        if (wid == 0) {
            const float q0 = d_q34[j * 64 + lane], q1 = d_q34[j * 64 + lane + 32];
            const float k0 = s_k34[lane],          k1 = s_k34[lane + 32];
            const float qsq = eng_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = eng_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = eng_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[8] = eng_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
        } else if (wid == 1) {
            const float q0 = d_q56[j * 64 + lane], q1 = d_q56[j * 64 + lane + 32];
            const float k0 = s_k56[lane],          k1 = s_k56[lane + 32];
            const float qsq = eng_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = eng_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = eng_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[9] = eng_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
        }
        __syncthreads();
        if (act) {
            const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
            e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
        }
    }

    float am = act ? fabsf(e_r) : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (act && lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    out_esc = s_sw[0];
    if (act) out_ei8[rr] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / out_esc)))));
}

__global__ void w9_draft_beam_k(
    const DrHeadMeta* __restrict__ d_meta,
    const W9DraftSlot* __restrict__ slots,
    const int32_t* __restrict__ d_sub_ids,         // [V_sub]
    const int8_t*  __restrict__ sel_succ_i8,       // [V_mk, 256]
    const float*   __restrict__ sel_succ_sc,       // [V_mk]
    const float*   __restrict__ d_hp,              // [K_depth, 256]
    const float*   __restrict__ d_q34,             // [K_depth, 64] nullable
    const float*   __restrict__ d_q56,             // [K_depth, 64] nullable
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ d_hist_init,       // [5] (d_hist_init[4] == anchor!)
    int K_depth, int M, int V_mk,
    int32_t*  __restrict__ d_draft_toks,           // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_parent,          // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_depth,           // [ENG_MAX_SPEC_M]
    uint64_t* __restrict__ d_tree_anc_mask,        // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_fork_slot,       // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_is_branch,       // [ENG_MAX_SPEC_M]
    float*    __restrict__ d_tok_reach,            // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_q_ids,                // nullable [ENG_MAX_SPEC_M, 32]
    double*   __restrict__ d_q_probs,              // nullable [ENG_MAX_SPEC_M, 32]
    int32_t*  __restrict__ d_q_lens,               // nullable [ENG_MAX_SPEC_M]
    float     min_node_lp = -1e30f,                // VL1 tree marginal-gain cutoff log(tau_tree)
    int32_t*  __restrict__ d_vl1_src_row = nullptr, // nullable [ENG_MAX_SPEC_M] router dedup for unused slots
    int* __restrict__ w11_counts = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    constexpr int MAX_POOL  = 192;
    constexpr int K_SL      = 32;
    constexpr int TOP_CHILD = 4;

    __shared__ float    s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[16];

    extern __shared__ unsigned w9_proj[];
    if (e3_0 && eng_k_proj && d_q34) {
        #pragma unroll 2
        for (int i = tid; i < 2 * 64 * 128; i += 256) {
            const int row = i / 128, pair = i % 128;
            const auto* src = row >= 64 ? eng_k_proj_56 : eng_k_proj;
            const auto* src32 = reinterpret_cast<const unsigned*>(src);
            w9_proj[pair * 129 + row] = src32[i % (64 * 128)];
        }
    }
    __syncthreads();
    __shared__ alignas(16) uint2  s_succ32[K_SL][32]; // 8 KB SMEM cache for depth-j Markov rows!
    __shared__ alignas(16) int8_t s_ei8[256];
    __shared__ int32_t  s_sub32[K_SL];
    __shared__ float    s_uval32[K_SL];
    __shared__ float    s_lg32[K_SL];
    __shared__ float    s_slot_tail_max;
    __shared__ float    s_slot_tail_sum;

    __shared__ int16_t  s_pool_par[MAX_POOL];
    __shared__ int16_t  s_pool_dep[MAX_POOL];
    __shared__ int32_t  s_pool_tok[MAX_POOL];
    __shared__ float    s_pool_lp[MAX_POOL];
    __shared__ int      s_pool_cnt;

    __shared__ int      s_n_beams;
    __shared__ int      s_beam_pidx[8];
    __shared__ int32_t  s_h5[5];
    __shared__ int      s_cur_u;

    const int mt = min(32, max(2, M));
    const int kd = min(mt - 1, min(31, max(1, K_depth)));

    if (tid == 0) {
        s_pool_par[0] = -1;
        s_pool_dep[0] = 0;
        s_pool_tok[0] = d_hist_init[4];
        s_pool_lp[0]  = 0.0f;
        s_pool_cnt    = 1;
        s_n_beams     = 1;
        s_beam_pidx[0]= 0;
    }
    __syncthreads();

    for (int j = 0; j < kd; ++j) {
        const int nb = s_n_beams;
        if (nb <= 0) break;
        // All future neural nodes have score <= bound, with larger
        // depths on ties. SAM independently inserts or promotes paths after neural expansion.
        if(j>=6 && nb==1) {
            const float bound=s_pool_lp[s_beam_pidx[0]];
            if(__syncthreads_count(tid<s_pool_cnt && s_pool_lp[tid]>=bound)>=mt) break;
        }

        if (!wid) {
            s_sub32[lane] = slots[j].sub[lane];
            s_uval32[lane] = slots[j].score[lane];
            if (!lane) {
                s_slot_tail_max = slots[j].mx;
                s_slot_tail_sum = slots[j].tail;
            }
        }
        __syncthreads();

        // Pre-cache all 32 Markov INT8 rows (8 KB) into SMEM ONCE for all beams at depth j!
        {
            const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
            #pragma unroll
            for (int step = 0; step < (K_SL / 8); ++step) {
                const int c = step * 8 + wid;
                const int sv = s_sub32[c];
                s_succ32[c][lane] = (s_uval32[c] > -1e20f && sv >= 0 && sv < V_mk)
                    ? s8_base[static_cast<int64_t>(sv) * 32 + lane]
                    : make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const int depth_pool_start = s_pool_cnt;

        for (int b = 0; b < nb; ++b) {
            if (tid == 0) {
                const int u = s_beam_pidx[b];
                s_cur_u = u;
                __shared__ int32_t rev[5];
                int cnt = 0;
                int cur = u;
                while (cnt < 5 && cur > 0) {
                    rev[cnt++] = s_pool_tok[cur];
                    cur = s_pool_par[cur];
                }
                int hi = 4;
                while (cnt < 5) {
                    rev[cnt++] = d_hist_init[max(0, hi--)];
                }
                for (int i = 0; i < 5; ++i) s_h5[i] = rev[4 - i];
            }
            __syncthreads();
            const int u = s_cur_u;
            if (s_pool_cnt >= MAX_POOL) break;

            float esc = 1e-8f;
            w9_draft_engram(w9_proj,
                d_hp, d_q34, d_q56, sel_pred_cb,
                e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
                eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
                slots_34, slots_56,
                s_h5[0], s_h5[1], s_h5[2], s_h5[3], s_h5[4],
                j, tid, s_e34, s_e56, s_k34, s_k56, s_sw, s_ei8, esc);
            __syncthreads();

            const uint2 e2 = reinterpret_cast<const uint2*>(s_ei8)[lane];
            const int e_p0 = static_cast<int>(e2.x);
            const int e_p1 = static_cast<int>(e2.y);

            #pragma unroll
            for (int step = 0; step < (K_SL / 8); ++step) {
                const int c = step * 8 + wid;
                const float uv = s_uval32[c];
                const int sv = s_sub32[c];
                if (uv > -1e20f && sv >= 0 && sv < V_mk) {
                    const uint2 w2 = s_succ32[c][lane];
                    int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
                    acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                    if (lane == 0) s_lg32[c] = uv + static_cast<float>(acc) * sel_succ_sc[sv] * esc;
                } else {
                    if (lane == 0) s_lg32[c] = uv;
                }
            }
            __syncthreads();

            // Warp 0 reduces log_Z across K_SL=32 + full-vocab tail and appends Top-4 children to s_pool!
            if (wid == 0) {
                float mv = s_lg32[lane];
                float mx = mv;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                mx = fmaxf(mx, s_slot_tail_max);

                float sm = (mv > -1e20f) ? __expf(mv - mx) : 0.0f;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
                const float tail = s_slot_tail_sum * __expf(s_slot_tail_max - mx);
                const float log_Z = mx + logf(fmaxf(sm + tail, 1e-30f));

                int next_count=s_pool_cnt;
                const float par_lp = s_pool_lp[u];
                const int n_ch = (j == 0) ? 8 : ((j <= 4) ? TOP_CHILD : 2);
                for (int k = 0; k < n_ch; ++k) {
                    uint64_t pk = pack_max_val_id(mv, static_cast<uint32_t>(lane));
                    pk=astra8_tree_id<true>(pk);
                    const int best_c = static_cast<int>(pk & 0xFFFFFFFFull);
                    const float raw_v = __shfl_sync(0xffffffffu, mv, best_c);
                    if (best_c == lane) mv = -1e30f;
                    if (lane == 0 && raw_v > -1e20f && next_count < MAX_POOL) {
                        const int sv = s_sub32[best_c];
                        const int32_t full_id = (d_sub_ids != nullptr) ? d_sub_ids[sv] : sv;
                        const float child_lp = fminf(-1e-5f, raw_v - log_Z);
                        const int pidx = next_count++;
                        s_pool_par[pidx] = static_cast<int16_t>(u);
                        s_pool_dep[pidx] = static_cast<int16_t>(j + 1);
                        s_pool_tok[pidx] = full_id;
                        s_pool_lp[pidx]  = par_lp + child_lp;
                    }
                }
                __syncwarp();
                if(!lane) s_pool_cnt=next_count;
            }
            __syncthreads();
        }

        // At most 5x4 children at any one depth. Rank valid new
        // candidates by score, choosing the earliest pool ID on ties.
        if (wid == 0) {
            const int want_b=(j+1>=kd)?0:(j<3?5:(j<5?3:1));
            const int idx=depth_pool_start+lane;
            const float lp=idx<s_pool_cnt?s_pool_lp[idx]:-1.e30f;
            uint64_t key=lp>-1.e30f?pack_max_val_id(lp,32-lane):0;
            int picked=0;
            for(int b=0;b<want_b;++b) {
                const unsigned id=astra8_tree_id<true>(key);
                if(!id) break;
                if(!lane) s_beam_pidx[b]=depth_pool_start+32-id;
                if(lane==32-id) key=0;
                ++picked;
            }
            if(!lane) s_n_beams=picked;
        }
        __syncthreads();
    }

    // Optional Dual-SAM Graft Injection + Probability-Optimal Subtree Selection + Pre-Order DFS Emission!
    __shared__ int ends[3];
    const bool multi = d_meta && d_meta->sam_n_br>0;
    const bool short_graft = multi && d_meta->sam_graft_len>0 &&
                             d_meta->sam_br_lens[0]<8;
    __shared__ float original_lp[MAX_POOL];
    if (short_graft && !wid) {
        for (int i=lane; i<s_pool_cnt; i+=32) original_lp[i]=s_pool_lp[i];
        __syncwarp();
    }
    if (multi) {
        if (!wid) w11sam::graft(*d_meta,kd,MAX_POOL,s_pool_cnt,s_pool_par,s_pool_dep,
                                s_pool_tok,s_pool_lp,ends);
    } else if (tid == 0) {
        if (d_meta != nullptr && d_meta->sam_graft_len >= 2) {
            const int gl = min(4, min(d_meta->sam_graft_len, kd));
            int cur_p = 0;
            float cur_lp = -0.18f;
            for (int d = 0; d < gl; ++d) {
                const int32_t gtok = d_meta->sam_graft_toks[d];
                if (gtok < 0 || gtok >= Q4Plan::VOCAB_SIZE) break;
                int found = -1;
                for (int i = 1; i < s_pool_cnt; ++i) {
                    if (s_pool_par[i] == cur_p && s_pool_tok[i] == gtok) { found = i; break; }
                }
                if (found >= 0) {
                    cur_p = found;
                    cur_lp = fminf(s_pool_lp[found] - 0.15f, cur_lp - 0.35f);
                } else if (s_pool_cnt < MAX_POOL) {
                    const int pidx = s_pool_cnt++;
                    s_pool_par[pidx] = static_cast<int16_t>(cur_p);
                    s_pool_dep[pidx] = static_cast<int16_t>(d + 1);
                    s_pool_tok[pidx] = gtok;
                    s_pool_lp[pidx]  = cur_lp;
                    cur_p = pidx;
                    cur_lp -= 0.45f;
                } else {
                    break;
                }
            }
        }

    }
    __syncthreads();
    // A child never outranks its parent. Equal LP prefers smaller depth,
    // then smaller pool index, including newly appended SAM grafts.
    // A 32-node tree has <=15 forks, leaving one slot for root padding.
    static_assert(ENG_MAX_TREE_FORK_SLOTS>=16);
    __shared__ unsigned char sel[MAX_POOL];
    const int pcnt=s_pool_cnt;
    if(wid==0) {
        uint64_t ranks[MAX_POOL/32];
        #pragma unroll
        for(int i=0;i<MAX_POOL/32;++i) {
            const int idx=i*32+lane;
            sel[idx]=idx==0;
            ranks[i]=0;
            if(idx && idx<pcnt && s_pool_lp[idx]>=-1.e30f) {
                const unsigned tie=((31-int(s_pool_dep[idx]))<<8)|(255-idx);
                ranks[i]=pack_max_val_id(s_pool_lp[idx],tie);
            }
        }
        __syncwarp();
        for(int j=1;j<mt;++j) {
            uint64_t best=0;
            #pragma unroll
            for(int i=0;i<MAX_POOL/32;++i) {
                uint64_t key=ranks[i];
                if (short_graft && j<=mt/3 && j<ends[0] && key) {
                    const int idx=i*32+lane;
                    key=idx<ends[0] ? pack_max_val_id(original_lp[idx],unsigned(key)) : 0;
                }
                best=key>best?key:best;
            }
            const unsigned id=astra8_tree_id<true>(best);
            if(!id) break;
            const int winner=255-int(id&255u);
            if(j>=4 && s_pool_lp[winner]<min_node_lp) break;
            if(!lane) sel[winner]=1;
            #pragma unroll
            for(int i=0;i<MAX_POOL/32;++i)
                if(i*32+lane==winner) ranks[i]=0;
        }
        __syncwarp();
    }
    __shared__ int16_t first[MAX_POOL], sibling[MAX_POOL];
    if (tid < MAX_POOL) first[tid] = -1;
    __syncthreads();
    if (tid == 0) {
        if (w11_counts) {
            ++w11_counts[w11sam::BEAMS];
            if (multi) {
                int a=0,b=0;
                for (int i=ends[0];i<ends[1];++i) a+=sel[i];
                for (int i=ends[1];i<ends[2];++i) b+=sel[i];
                w11_counts[w11sam::DUAL_NODES]+=a;
                if (short_graft) w11_counts[w11sam::SHORT_NODES]+=a;
                w11_counts[w11sam::SLOT_NODES]+=b;
                w11_counts[w11sam::BOTH_SELECTED]+=int(a && b);
            }
        }
        for (int i = pcnt - 1; i > 0; --i) {
            if (sel[i]) {
                const int p = s_pool_par[i];
                sibling[i] = first[p];
                first[p] = i;
            }
        }
        // Pre-Order DFS traversal (highest cum_logp child visited FIRST -> primary chain at 0..L_0,
        // first child of every node has c == p + 1 -> 0 GDN snapshot cost, and 0 <= t_par[t] < t!)
        __shared__ int16_t pool_to_tree[MAX_POOL];
        for (int i = 0; i < pcnt; ++i) pool_to_tree[i] = -1;
        __shared__ int16_t t_par[32];
        __shared__ int16_t t_dep[32];
        __shared__ int32_t t_tok[32];
        __shared__ uint8_t t_isbr[32];
        __shared__ float   t_reach[32];

        __shared__ int16_t stk[32];
        __shared__ uint8_t stk_br[32];
        int top = 0;
        stk[top] = 0;
        stk_br[top] = 0u;
        top++;
        int n_nodes = 0;

        // Export the original cumulative log probabilities, before the W9
        // reach floor. The caller suppresses grafts for this neural-only beam.
        auto* beam=d_meta ? d_meta->wide_beam : nullptr;
        if (beam) {
            beam->root=0;
            for (int i=0;i<5;++i) beam->hist[i]=d_hist_init[i];
        }
        while (top > 0 && n_nodes < mt) {
            --top;
            const int u = stk[top];
            const uint8_t is_br = stk_br[top];
            const int tidx = n_nodes++;
            pool_to_tree[u] = static_cast<int16_t>(tidx);
            t_par[tidx]   = (u == 0) ? -1 : pool_to_tree[s_pool_par[u]];
            t_dep[tidx]   = s_pool_dep[u];
            t_tok[tidx]   = s_pool_tok[u];
            t_isbr[tidx]  = is_br;
            t_reach[tidx] = (u == 0) ? 1.0f : fminf(1.0f, fmaxf(1e-4f, expf(s_pool_lp[u])));

            if (beam) {
                beam->par[tidx]=t_par[tidx];
                beam->tok[tidx]=s_pool_tok[u];
                beam->dep[tidx]=s_pool_dep[u];
                beam->lp[tidx]=s_pool_lp[u];
            }
            __shared__ int16_t ch[16];
            int n_ch = 0;
            for (int i = first[u]; i >= 0 && n_ch < 16; i = sibling[i]) ch[n_ch++] = i;
            // Sort children by cum_logp ASCENDING so pushing onto LIFO stack pops HIGHEST cum_logp child FIRST!
            for (int a = 0; a < n_ch - 1; ++a) {
                for (int b = a + 1; b < n_ch; ++b) {
                    if (s_pool_lp[ch[b]] < s_pool_lp[ch[a]]) {
                        int16_t tmp = ch[a]; ch[a] = ch[b]; ch[b] = tmp;
                    }
                }
            }
            for (int c = 0; c < n_ch && top < 32; ++c) {
                const bool is_primary_child = (is_br == 0u && c == n_ch - 1);
                stk[top]    = ch[c];
                stk_br[top] = is_primary_child ? 0u : 1u;
                top++;
            }
        }

        if (beam) beam->n=n_nodes;
        uint64_t need_snap_mask = (n_nodes < mt) ? 1ULL : 0ULL;
        for (int c = 1; c < n_nodes; ++c) {
            const int p = t_par[c];
            if (p >= 0 && p != c - 1 && p < 64) need_snap_mask |= (1ULL << p);
        }
        __shared__ uint64_t amask_arr[32];
        int next_fslot = 0;
        for (int t = 0; t < n_nodes; ++t) {
            const int p = t_par[t];
            const bool need_fslot = ((need_snap_mask & (1ULL << t)) != 0ULL);
            const int fslot = (need_fslot && next_fslot < ENG_MAX_TREE_FORK_SLOTS) ? (next_fslot++) : -1;
            const uint64_t self_bit = 1ULL << t;
            const uint64_t amask = (p >= 0) ? (amask_arr[p] | self_bit) : 1ULL;
            amask_arr[t] = amask;

            d_tree_parent[t]    = p;
            d_tree_depth[t]     = t_dep[t];
            d_tree_anc_mask[t]  = amask;
            d_tree_fork_slot[t] = fslot;
            d_tree_is_branch[t] = t_isbr[t];
            d_tok_reach[t]      = t_reach[t];
            if (d_vl1_src_row) d_vl1_src_row[t] = t;
            if (t > 0) {
                d_draft_toks[t - 1] = t_tok[t];
                if (d_q_ids && d_q_probs && d_q_lens) {
                    d_q_ids[(t - 1) * 32 + 0]   = t_tok[t];
                    d_q_probs[(t - 1) * 32 + 0] = 1.0;
                    d_q_lens[t - 1]             = 1;
                }
            }
        }
        for (int t = n_nodes; t < mt; ++t) {
            d_tree_parent[t]    = 0;
            d_tree_depth[t]     = 1;
            d_tree_anc_mask[t]  = 1ULL | (1ULL << t);
            d_tree_fork_slot[t] = -1;
            d_tree_is_branch[t] = 1;
            d_tok_reach[t]      = 0.0f;
            if (d_vl1_src_row) d_vl1_src_row[t] = 0;
            if (t > 0) {
                d_draft_toks[t - 1] = -1;
                if (d_q_ids && d_q_probs && d_q_lens) {
                    d_q_ids[(t - 1) * 32 + 0]   = -1;
                    d_q_probs[(t - 1) * 32 + 0] = 1.0;
                    d_q_lens[t - 1]             = 1;
                }
            }
        }
    }
}

// Second pass conditions on only the DFS primary prefix. Do not copy
// siblings or padding into the input sequence.
// Separate input scratch keeps graph replay and the original anchor intact.
__global__ void w9_draft_chain_input_k(
        const int32_t* original, const int32_t* draft, const int32_t* parent,
        const int32_t* branch, int32_t* input, int mask, int bs, int stem) {
    const int i = threadIdx.x;
    const bool valid = i > 0 && i <= stem && parent[i] == i - 1 && !branch[i] &&
                       draft[i - 1] >= 0 && draft[i - 1] < Q4Plan::VOCAB_SIZE;
    const unsigned keep = __ballot_sync(0xffffffffu, valid) | 1u;
    const unsigned prefix = 0xffffffffu >> (31 - i);
    if (i < bs) input[i] = !i ? original[0] :
        ((keep & prefix) == prefix ? draft[i - 1] : mask);
}

} // namespace q4_eng
