// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "q4_arch_kernels.cuh"
#include "w9_draft.cuh"

namespace q4_eng {

template<bool EMIT_SUB256>
__global__ void __launch_bounds__(256) w82_fused_shortlist_ready_k(
    const int32_t* __restrict__ d_sl_blk_ids,  // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_vals, // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_max,  // [K, n_blks]
    const float*   __restrict__ d_sl_blk_sum,  // [K, n_blks]
    int32_t*       __restrict__ d_sl_sub256,   // [K, 256] (written iff EMIT_SUB256)
    float*         __restrict__ d_sl_uval256,  // [K, 256] (written iff EMIT_SUB256)
    float*         __restrict__ d_sl_tail_max, // [K] (written iff EMIT_SUB256)
    float*         __restrict__ d_sl_tail_sum, // [K] (written iff EMIT_SUB256)
    W9DraftSlot*   __restrict__ slots,
    int j_start, int n_blks
) {
    const int s    = blockIdx.x;
    const int j    = j_start + s;
    const int tid  = threadIdx.x; // 0..255 (handles up to 512 blks via 2 elems/thread!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_sub256[256];
    __shared__ float   s_uval256[256];

    float bmax0 = (tid < n_blks) ? d_sl_blk_max[s * n_blks + tid] : -1e30f;
    float bsum0 = (tid < n_blks) ? d_sl_blk_sum[s * n_blks + tid] : 0.0f;
    float bmax1 = (tid + 256 < n_blks) ? d_sl_blk_max[s * n_blks + tid + 256] : -1e30f;
    float bsum1 = (tid + 256 < n_blks) ? d_sl_blk_sum[s * n_blks + tid + 256] : 0.0f;

    float gmax = fmaxf(bmax0, bmax1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float u_max = sw[0];
    __syncthreads();

    float usum = ((tid < n_blks) ? bsum0 * __expf(bmax0 - u_max) : 0.0f)
               + ((tid + 256 < n_blks) ? bsum1 * __expf(bmax1 - u_max) : 0.0f);
    usum = eng_warp_sum(usum);
    if (lane == 0) sw[wid] = usum;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) sw[0] = sm;
    }
    __syncthreads();
    const float u_tot_sum = sw[0];

    // 256-bin histogram over (u_max - val) with 0.125f bin width to extract Top-256 in O(1)!
    __shared__ int s_hist[256];
    __shared__ int s_bcut, s_lt_cnt, s_eq_cnt;
    s_hist[tid] = 0;
    if (tid == 0) { s_bcut = 255; s_lt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    const int n_cand = n_blks * 4;
    const int base_off = s * n_cand;
    for (int idx = tid; idx < n_cand; idx += 256) {
        const float v = d_sl_blk_vals[base_off + idx];
        if (v > -1e20f) {
            const float d = u_max - v;
            const int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
            atomicAdd(&s_hist[b], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, bc = 255;
        for (int b = 0; b < 256; ++b) {
            acc += s_hist[b];
            if (acc >= 256) { bc = b; break; }
        }
        s_bcut = bc;
    }
    __syncthreads();
    const int bcut = s_bcut;
    // All rows strictly above the cutoff precede its boundary bin.
    // Within each group retain the input order, including ties on the
    // 256th slot. No inter-warp allocation order leaks into the beam.
    // n_blks <= 512, hence <= 64 warps and no carry between 16-bit counts.
    __shared__ unsigned rank_base[64], mask_lt[64], mask_eq[64];
    const int nw = (n_cand + 31) / 32;
    for (int w = wid; w < nw; w += 8) {
        const int i = w * 32 + lane;
        const float v = i < n_cand ? d_sl_blk_vals[base_off + i] : -1.e30f;
        const float d = u_max - v;
        const int b = (d <= 0.f) ? 0 : (d >= 31.875f ? 255 : int(d * 8.f));
        const unsigned lt = __ballot_sync(0xffffffffu, v > -1.e20f && b < bcut);
        const unsigned eq = __ballot_sync(0xffffffffu, v > -1.e20f && b == bcut);
        if (!lane) {
            mask_lt[w] = lt;
            mask_eq[w] = eq;
            rank_base[w] = __popc(lt) + (__popc(eq) << 16);
        }
    }
    __syncthreads();
    if (!wid) {
        unsigned carry = 0;
        #pragma unroll
        for (int a = 0; a < 64; a += 32) {
            const unsigned own = a + lane < nw ? rank_base[a + lane] : 0;
            unsigned sum = own;
            #pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const unsigned prev = __shfl_up_sync(0xffffffffu, sum, offset);
                if (lane >= offset) sum += prev;
            }
            rank_base[a + lane] = carry + sum - own;
            carry += __shfl_sync(0xffffffffu, sum, 31);
        }
        if (!lane) {
            s_lt_cnt = carry & 65535u;
            s_eq_cnt = carry >> 16;
        }
    }
    __syncthreads();
    const int need_eq = max(0, 256 - min(256, s_lt_cnt));
    for (int w = wid; w < nw; w += 8) {
        const unsigned lt = mask_lt[w], eq = mask_eq[w];
        const unsigned pre = rank_base[w];
        const unsigned bit = 1u << lane;
        if ((lt | eq) & bit) {
            const int pos = (lt & bit)
                ? (pre & 65535u) + __popc(lt & (bit - 1u))
                : s_lt_cnt + (pre >> 16) + __popc(eq & (bit - 1u));
            if (pos < 256) {
                const int src = base_off + w * 32 + lane;
                const int32_t id_v = d_sl_blk_ids[src];
                const float   uv_v = d_sl_blk_vals[src];
                s_sub256[pos]  = id_v;
                s_uval256[pos] = uv_v;
                if constexpr (EMIT_SUB256) {
                    d_sl_sub256[j * 256 + pos] = id_v;
                    d_sl_uval256[j * 256 + pos] = uv_v;
                }
            }
        }
    }
    const int n_filled = min(256, min(256, s_lt_cnt) + min(need_eq, s_eq_cnt));
    if (tid >= n_filled) {
        s_sub256[tid]  = 0;
        s_uval256[tid] = -1e30f;
        if constexpr (EMIT_SUB256) {
            d_sl_sub256[j * 256 + tid]  = 0;
            d_sl_uval256[j * 256 + tid] = -1e30f;
        }
    }
    __syncthreads();
    float t_exp = (tid < n_filled) ? __expf(s_uval256[tid] - u_max) : 0.0f;
    t_exp = eng_warp_sum(t_exp);
    if (lane == 0) sw[wid] = t_exp;
    __syncthreads();
    float tail_sum0 = 0.0f;
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            tail_sum0 = fmaxf(0.0f, u_tot_sum - sm);
            if constexpr (EMIT_SUB256) {
                d_sl_tail_max[j] = u_max;
                d_sl_tail_sum[j] = tail_sum0;
            }
        }
    }
    constexpr int K_SL = 32;
    __shared__ int32_t s_cand64_sub[64], s_sub32[32];
    __shared__ float s_cand64_uv[64], s_uval32[32], s_sw[8];
    __shared__ float s_slot_tail_max, s_slot_tail_sum;
    const int32_t my_sub = s_sub256[tid];
    const float   orig_uv = s_uval256[tid];
    float cur_uv = orig_uv;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = pack_max_val_id(cur_uv, static_cast<uint32_t>(lane));
        pk = astra8_tree_id<true>(pk);
        const int win_lane = static_cast<int>(pk & 0xFFFFFFFFull);
        if (lane == win_lane) {
            s_cand64_sub[wid * 8 + k] = my_sub;
            s_cand64_uv[wid * 8 + k]  = cur_uv;
            cur_uv = -1e30f;
        }
    }
    const float t_max0 = u_max;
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
            pk = astra8_tree_id<true>(pk);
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
            s_slot_tail_sum = tail_sum0 + sm;
        }
    }
    __syncthreads();

    if (!wid) {
        slots[j].sub[lane] = s_sub32[lane];
        slots[j].score[lane] = s_uval32[lane];
        if (!lane) { slots[j].mx = s_slot_tail_max; slots[j].tail = s_slot_tail_sum; }
    }
}

} // namespace q4_eng
