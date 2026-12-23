#pragma once
// ============================================================================
// ALDRISE Engine Q4 — Zero-Loop High-Concurrency B=64 Batched Kernels
//   1. Fast Exact Target lm_head (FP8 Pass-1 -> 1-Pass BF16 Top-64 -> Exact BF16 Refine)
//   2. Zero-Loop Batched 5L Drafter Backbone (Conv Prepare/Finish + Ring QKV/Attn)
//   3. Zero-Loop Batched ALDRISE Q4-DSpark-16 + WideEngram-56 + 8x L2-Broadcast INT8 DP4A Markov
//   4. Zero-Loop Batched 0-TV Exact Verify + Batched PLE/QSA Commit + Batched StoreCtxKV
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

#include "q4_sm120_mxf4_moe.cuh"

namespace q4_eng {

// ----------------------------------------------------------------------------
// 1. Fast Exact Target lm_head Helpers (M > 24)
// ----------------------------------------------------------------------------

__global__ void q4_bf16_to_fp8_e4m3_k(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    int64_t n
) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ll;
    if (idx + 7 >= n) {
        for (int64_t i = idx; i < n; ++i) {
            dst[i] = eng_f32_to_fp8_clamp(__bfloat162float(src[i]));
        }
        return;
    }
    const uint4 v = *reinterpret_cast<const uint4*>(src + idx);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint8_t out8[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(b2[k]);
        __nv_fp8_e4m3 a = eng_f32_to_fp8_clamp(f.x);
        __nv_fp8_e4m3 b = eng_f32_to_fp8_clamp(f.y);
        out8[k * 2 + 0] = *reinterpret_cast<const uint8_t*>(&a);
        out8[k * 2 + 1] = *reinterpret_cast<const uint8_t*>(&b);
    }
    *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(out8);
}

// Single-pass BF16 Top-R Candidate Extractor (Grid: M, Block: 512, R <= 128)
// Reads [M, V] BF16 logits ONCE (254 MB @ M=512 vs 1.52 GB FP32 3-pass!), extracts exact Top-R!
__global__ void q4_lm_bf16_extract_top_cands_k(
    const __nv_bfloat16* __restrict__ logits_bf16, // [M, V]
    float* __restrict__ cand_vals,                 // [M, ENG_LM_TOPK_CAND]
    int32_t* __restrict__ cand_ids,                // [M, ENG_LM_TOPK_CAND]
    int V, int R, int vocab_off = 0
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int wid = tid >> 5;    // 0..15
    const int lane = tid & 31;
    const __nv_bfloat16* row = logits_bf16 + static_cast<int64_t>(m) * V;

    // Maintain Top-4 per thread in registers (512 * 4 = 2048 candidates -> 16 KB SMEM!)
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    auto push = [&](float val, int32_t id) {
        if (val > v3) {
            if (val > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = id; }
            else if (val > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = val; i1 = id; }
            else if (val > v2) { v3 = v2; i3 = i2; v2 = val; i2 = id; }
            else               { v3 = val; i3 = id; }
        }
    };

    const int V8 = V >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int c8 = tid; c8 < V8; c8 += 512) {
        const uint4 raw = row4[c8];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const int base = c8 << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(b2[k]);
            push(f.x, base + k * 2 + 0);
            push(f.y, base + k * 2 + 1);
        }
    }
    for (int c = (V8 << 3) + tid; c < V; c += 512) {
        push(__bfloat162float(row[c]), c);
    }

    __shared__ float   s_val[2048];
    __shared__ int32_t s_id[2048];
    __shared__ uint64_t sw_pk[16];
    s_val[tid * 4 + 0] = v0; s_id[tid * 4 + 0] = i0;
    s_val[tid * 4 + 1] = v1; s_id[tid * 4 + 1] = i1;
    s_val[tid * 4 + 2] = v2; s_id[tid * 4 + 2] = i2;
    s_val[tid * 4 + 3] = v3; s_id[tid * 4 + 3] = i3;
    __syncthreads();

    float*   out_v = cand_vals + static_cast<int64_t>(m) * R;
    int32_t* out_i = cand_ids  + static_cast<int64_t>(m) * R;

    for (int r = 0; r < R; ++r) {
        float bv = s_val[tid * 4 + 0];
        int   bi = tid * 4 + 0;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            const float tv = s_val[tid * 4 + k];
            if (tv > bv) { bv = tv; bi = tid * 4 + k; }
        }
        uint64_t pk = pack_max_val_id(bv, bi);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        if (wid == 0) {
            uint64_t wpk = (lane < 16) ? sw_pk[lane] : 0ull;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, wpk, o);
                if (o2 > wpk) wpk = o2;
            }
            if (lane == 0) {
                const int best_idx = static_cast<int>(wpk & 0xFFFFFFFFull);
                out_v[r] = s_val[best_idx];
                out_i[r] = s_id[best_idx] + vocab_off;
                s_val[best_idx] = -1e30f;
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 2. Zero-Loop Batched 5L Drafter Backbone Kernels (Grid uses B directly!)
// ----------------------------------------------------------------------------

// Grid: dim3(M_b, B), Block: 256
__global__ void q4_dflash2_conv_prepare_batched_k(
    const __nv_bfloat16* __restrict__ x_all,     // [B * M_b, 2048]
    const __nv_bfloat16* __restrict__ base_kern, // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ dyn_all,   // [B * M_b, 512]
    __nv_bfloat16* __restrict__ out_all,         // [B * M_b, 2048]
    __nv_fp8_e4m3* __restrict__ fp8_out_all,     // nullable [B * M_b, 2048]
    int M_b
) {
    const int row = blockIdx.x;
    const int b   = blockIdx.y;
    if (row >= M_b) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t b_off   = static_cast<int64_t>(b) * M_b;
    const int64_t row_off = (b_off + row) * 2048ll;
    const int64_t prev_off = (b_off + row - 1) * 2048ll;
    const __nv_bfloat16* dyn_row = dyn_all + (b_off + row) * 512ll;

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(x_all[row_off + idx]);
        const float b0 = __bfloat162float(base_kern[idx]);
        const float d0 = __bfloat162float(dyn_row[grp]);
        float y = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        y = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, y)));
        if (row > 0) {
            const float x1 = __bfloat162float(x_all[prev_off + idx]);
            const float b1 = __bfloat162float(base_kern[2048 + idx]);
            const float d1 = __bfloat162float(dyn_row[128 + grp]);
            y = __bfloat162float(__float2bfloat16_rn(y + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            y = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, y)));
        }
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(y);
        out_all[row_off + idx] = y_bf;
        if (fp8_out_all) fp8_out_all[row_off + idx] = eng_f32_to_fp8_clamp(__bfloat162float(y_bf));
    }
}

// Grid: dim3(M_b, B), Block: 256
__global__ void q4_dflash2_conv_finish_res_norm_batched_k(
    const __nv_bfloat16* __restrict__ sub_out_all, // [B * M_b, 2048]
    const __nv_bfloat16* __restrict__ base_kern,   // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ dyn_all,     // [B * M_b, 512]
    __nv_bfloat16* __restrict__ res_io_all,        // [B * M_b, 2048]
    const __nv_bfloat16* __restrict__ norm_w,      // [2048]
    __nv_bfloat16* __restrict__ norm_out_all,      // [B * M_b, 2048]
    int M_b, float eps
) {
    const int row = blockIdx.x;
    const int b   = blockIdx.y;
    if (row >= M_b) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t b_off    = static_cast<int64_t>(b) * M_b;
    const int64_t row_off  = (b_off + row) * 2048ll;
    const int64_t prev_off = (b_off + row - 1) * 2048ll;
    const __nv_bfloat16* base_s1 = base_kern + 4096;
    const __nv_bfloat16* dyn_s1  = dyn_all + (b_off + row) * 512ll + 256;

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(sub_out_all[row_off + idx]);
        const float b0 = __bfloat162float(base_s1[idx]);
        const float d0 = __bfloat162float(dyn_s1[grp]);
        float cy = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        cy = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, cy)));
        if (row > 0) {
            const float x1 = __bfloat162float(sub_out_all[prev_off + idx]);
            const float b1 = __bfloat162float(base_s1[2048 + idx]);
            const float d1 = __bfloat162float(dyn_s1[128 + grp]);
            cy = __bfloat162float(__float2bfloat16_rn(cy + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            cy = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, cy)));
        }
        const float r_old = __bfloat162float(res_io_all[row_off + idx]);
        const __nv_bfloat16 r_bf = __float2bfloat16_rn(r_old + cy);
        res_io_all[row_off + idx] = r_bf;
        const float rv = __bfloat162float(r_bf);
        rf[p] = rv;
        sq = fmaf(rv, rv, sq);
    }
    sq = eng_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sw[0] = rsqrtf(s / 2048.0f + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        norm_out_all[row_off + idx] = __float2bfloat16_rn(rf[p] * inv * __bfloat162float(norm_w[idx]));
    }
}

// Batched Drafter Ring QKV Norm + RoPE (Grid: dim3(M_b, hq+hkv or hkv, B), Block: 128)
// Handles BOTH draft block (store_ctx=0) AND StoreCtxKV commit (store_ctx=1)!
__global__ void q4_draft_prep_qkv_rope_batched_ring_k(
    const __nv_bfloat16* __restrict__ qkv_all,   // [B * M_b, qkv_stride]
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out_all,       // nullable [B * M_b, hq, 128]
    __nv_bfloat16* __restrict__ k_out_all,       // [max_batch, 5, ENG_DR_RING_CAP, hkv, 128] if store_ctx else [B * M_b, hkv, 128]
    __nv_bfloat16* __restrict__ v_out_all,
    const int32_t* __restrict__ d_slot_ids,      // [B] (used when store_ctx=1)
    const int32_t* __restrict__ d_pos_b,         // [B]
    const int32_t* __restrict__ d_L_b,           // nullable [B] (used when store_ctx=1: active length per stream)
    int M_b, int dl, int64_t slot_dr_kv_elems,
    int hq, int hkv, int store_ctx, int sink_pins = 0
) {
    const int t_loc = blockIdx.x;
    const int h     = blockIdx.y;
    const int b     = blockIdx.z;
    const int d     = threadIdx.x; // 0..127
    const int wid = d >> 5, lane = d & 31;
    if (t_loc >= M_b) return;
    if (store_ctx && d_L_b && t_loc >= d_L_b[b]) return;

    const int t_glob = b * M_b + t_loc;
    const int pos = d_pos_b[b] + t_loc;
    const int qkv_stride = store_ctx ? (2 * hkv * 128) : ((hq + 2 * hkv) * 128);
    __shared__ float sw[4], sr[128];

    if (!store_ctx && h < hq) {
        const float v = __bfloat162float(qkv_all[static_cast<int64_t>(t_glob) * qkv_stride + h * 128 + d]);
        float s = eng_warp_sum(v * v);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? sw[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) sw[0] = rsqrtf(tot / 128.0f + Q4Plan::RMS_NORM_EPS);
        }
        __syncthreads();
        sr[d] = v * sw[0] * __bfloat162float(q_nw[d]);
        __syncthreads();
        // Qwen4 DFlash2 full-128 RoPE (theta = 1e7, matching q4_draft_prep_qkv_rope_bf16_ring_k!)
        float out = sr[d];
        const int half = 64;
        const int k_idx = (d < half) ? d : (d - half);
        const float freq = powf(10000000.0f, -static_cast<float>(2 * k_idx) / 128.0f);
        const float ang  = static_cast<float>(pos) * freq;
        float sv, cv; __sincosf(ang, &sv, &cv);
        out = (d < half) ? (sr[d] * cv - sr[d + half] * sv) : (sr[d] * cv + sr[d - half] * sv);
        q_out_all[(static_cast<int64_t>(t_glob) * hq + h) * 128 + d] = __float2bfloat16_rn(out);
    } else {
        const int kh = store_ctx ? h : (h - hq);
        if (kh < 0 || kh >= hkv) return;
        const int k_col = store_ctx ? (kh * 128 + d) : ((hq + kh) * 128 + d);
        const int v_col = store_ctx ? ((hkv + kh) * 128 + d) : ((hq + hkv + kh) * 128 + d);
        const float kv = __bfloat162float(qkv_all[static_cast<int64_t>(t_glob) * qkv_stride + k_col]);
        float s = eng_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? sw[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) sw[0] = rsqrtf(tot / 128.0f + Q4Plan::RMS_NORM_EPS);
        }
        __syncthreads();
        sr[d] = kv * sw[0] * __bfloat162float(k_nw[d]);
        __syncthreads();
        const int half = 64;
        const int k_idx = (d < half) ? d : (d - half);
        const float freq = powf(10000000.0f, -static_cast<float>(2 * k_idx) / 128.0f);
        const float ang  = static_cast<float>(pos) * freq;
        float sv, cv; __sincosf(ang, &sv, &cv);
        const float k_rot = (d < half) ? (sr[d] * cv - sr[d + half] * sv) : (sr[d] * cv + sr[d - half] * sv);
        const __nv_bfloat16 vv = qkv_all[static_cast<int64_t>(t_glob) * qkv_stride + v_col];

        if (store_ctx) {
            const int64_t l_off = static_cast<int64_t>(d_slot_ids[b]) * slot_dr_kv_elems
                                + static_cast<int64_t>(dl) * ENG_DR_RING_CAP * hkv * 128;
            const int dst_p = (sink_pins > 0)
                ? ((pos < sink_pins) ? pos : (sink_pins + ((pos - sink_pins) % (ENG_DR_RING_CAP - sink_pins))))
                : (pos & ENG_DR_RING_MASK);
            k_out_all[l_off + (static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = __float2bfloat16_rn(k_rot);
            v_out_all[l_off + (static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vv;
        } else {
            k_out_all[(static_cast<int64_t>(t_glob) * hkv + kh) * 128 + d] = __float2bfloat16_rn(k_rot);
            v_out_all[(static_cast<int64_t>(t_glob) * hkv + kh) * 128 + d] = vv;
        }
    }
}

// Batched Drafter Ring SWA-2048 Split-K GQA-8 Attention (Grid: dim3(n_splits, 2, B * n_t8), Block: 256)
// Increment D4: Templated MAX_T (4 or 8) with static #pragma unroll -> ZERO local-memory spills!
template <int MAX_T>
__global__ void __launch_bounds__(256, (MAX_T <= 4 ? 4 : (MAX_T <= 6 ? 3 : 2)))
q4_draft_attn_bf16_splitk_gqa8_batched_ring_k(
    const __nv_bfloat16* __restrict__ q_all,      // [B * M_b, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx_all,  // [max_batch, 5, ENG_DR_RING_CAP, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx_all,
    const __nv_bfloat16* __restrict__ k_blk_all,  // [B * M_b, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk_all,
    float* __restrict__ part_o_all,               // [B * M_b, 16, n_splits, 128]
    float* __restrict__ part_m_all,               // [B * M_b, 16, n_splits]
    float* __restrict__ part_l_all,               // [B * M_b, 16, n_splits]
    const int32_t* __restrict__ d_slot_ids,       // [B]
    const int32_t* __restrict__ d_anchor_pos_b,   // [B]
    int M_b, int n_t8, int dl, int64_t slot_dr_kv_elems,
    int hq, int hkv, int sliding_window, int is_causal, int n_splits,
    int sink_pins = 0
) {
    const int sp   = blockIdx.x;
    const int kh   = blockIdx.y; // 0..1
    const int bz   = blockIdx.z;
    const int b    = bz / n_t8;
    const int t0   = (bz - b * n_t8) * MAX_T;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int t_cnt = min(MAX_T, M_b - t0);
    if (t_cnt <= 0) return;

    const int64_t t_base = static_cast<int64_t>(b) * M_b;
    const int64_t l_off  = static_cast<int64_t>(d_slot_ids[b]) * slot_dr_kv_elems
                         + static_cast<int64_t>(dl) * ENG_DR_RING_CAP * hkv * 128;
    const __nv_bfloat16* q     = q_all     + t_base * hq * 128;
    const __nv_bfloat16* k_ctx = k_ctx_all + l_off;
    const __nv_bfloat16* v_ctx = v_ctx_all + l_off;
    const __nv_bfloat16* k_blk = k_blk_all + t_base * hkv * 128;
    const __nv_bfloat16* v_blk = v_blk_all + t_base * hkv * 128;
    float* part_o = part_o_all + t_base * hq * n_splits * 128;
    float* part_m = part_m_all + t_base * hq * n_splits;
    float* part_l = part_l_all + t_base * hq * n_splits;

    const int h = kh * 8 + wid;
    const int anchor = d_anchor_pos_b[b];
    const int sink = (sink_pins > 0) ? sink_pins : 0;
    const int eff_win = (sliding_window > 0 && sliding_window <= ENG_DR_RING_CAP) ? sliding_window : ENG_DR_RING_CAP;
    const int W_loc = (sink > 0) ? (eff_win - sink) : eff_win;
    const int ctx_len = min(anchor, ENG_DR_RING_CAP);
    const int ctx_start_abs = anchor - ctx_len;
    const int total_keys = ctx_len + M_b;
    const int min_abs_pos = (sink > 0)
        ? ((ctx_start_abs < sink) ? ctx_start_abs : max(sink, anchor - W_loc + 1))
        : ((sliding_window > 0) ? max(0, anchor - sliding_window + 1) : 0);
    const int first_valid_k = max(0, min_abs_pos - ctx_start_abs);
    const int eff_keys = total_keys - first_valid_k;
    const int chunk = (eff_keys + n_splits - 1) / n_splits;
    const int k_start = first_valid_k + sp * chunk;
    const int k_end = min(total_keys, k_start + chunk);

    if (k_start >= k_end) {
        #pragma unroll
        for (int ti = 0; ti < MAX_T; ++ti) {
            if (ti < t_cnt) {
                const int t = t0 + ti;
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 qr[MAX_T];
    float m_max[MAX_T], l_sum[MAX_T];
    float4 o_acc[MAX_T];
    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        m_max[ti] = -1e30f;
        l_sum[ti] = 0.0f;
        o_acc[ti] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ti < t_cnt) {
            const int t = t0 + ti;
            const uint2 qb = reinterpret_cast<const uint2*>(q + (static_cast<int64_t>(t) * hq + h) * 128)[lane];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
            const float2 f0 = __bfloat1622float2(q2[0]);
            const float2 f1 = __bfloat1622float2(q2[1]);
            qr[ti] = make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
        } else {
            qr[ti] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ uint2 s_K[8][32];
    __shared__ uint2 s_V[8][32];

    // WT-12 PHOTON: pinned prefix tiles [0, min(anchor,R) *not already in the local ctx range*)
    // are handled once by sp == 0 (never split, so the split-sum stays exact).
    if (sink > 0 && sp == 0) {
        const int pref_hi = min(min(anchor, sink), ctx_start_abs);
        for (int kp = 0; kp < pref_hi; kp += 8) {
            const int nk = min(8, pref_hi - kp);
            if (wid < nk) {
                const int slot = kp + wid;
                const __nv_bfloat16* pk = k_ctx + (static_cast<int64_t>(slot) * hkv + kh) * 128;
                const __nv_bfloat16* pv = v_ctx + (static_cast<int64_t>(slot) * hkv + kh) * 128;
                s_K[wid][lane] = reinterpret_cast<const uint2*>(pk)[lane];
                s_V[wid][lane] = reinterpret_cast<const uint2*>(pv)[lane];
            }
            __syncthreads();
            for (int jj = 0; jj < nk; ++jj) {
                const uint2 kv_u = s_K[jj][lane];
                const uint2 vv_u = s_V[jj][lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_u);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_u);
                const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
                const float2 vf0 = __bfloat1622float2(v2[0]), vf1 = __bfloat1622float2(v2[1]);
                #pragma unroll
                for (int ti = 0; ti < MAX_T; ++ti) {
                    if (ti >= t_cnt) continue;
                    float dot = fmaf(qr[ti].x, kf0.x, fmaf(qr[ti].y, kf0.y, fmaf(qr[ti].z, kf1.x, qr[ti].w * kf1.y)));
                    dot = eng_warp_sum(dot);
                    const float mn = fmaxf(m_max[ti], dot);
                    const float eo = __expf(m_max[ti] - mn);
                    const float en = __expf(dot - mn);
                    l_sum[ti] = l_sum[ti] * eo + en;
                    o_acc[ti].x = fmaf(o_acc[ti].x, eo, en * vf0.x);
                    o_acc[ti].y = fmaf(o_acc[ti].y, eo, en * vf0.y);
                    o_acc[ti].z = fmaf(o_acc[ti].z, eo, en * vf1.x);
                    o_acc[ti].w = fmaf(o_acc[ti].w, eo, en * vf1.y);
                    m_max[ti] = mn;
                }
            }
            __syncthreads();
        }
    }

    for (int kp = k_start; kp < k_end; kp += 8) {
        const int nk = min(8, k_end - kp);
        if (wid < nk) {
            const int ki = kp + wid;
            const __nv_bfloat16* pk;
            const __nv_bfloat16* pv;
            if (ki < ctx_len) {
                const int abs_pos = ctx_start_abs + ki;
                const int ring_slot = (sink > 0)
                    ? ((abs_pos < sink) ? abs_pos : (sink + ((abs_pos - sink) % (ENG_DR_RING_CAP - sink))))
                    : (abs_pos & ENG_DR_RING_MASK);
                pk = k_ctx + (static_cast<int64_t>(ring_slot) * hkv + kh) * 128;
                pv = v_ctx + (static_cast<int64_t>(ring_slot) * hkv + kh) * 128;
            } else {
                const int bi = ki - ctx_len;
                pk = k_blk + (static_cast<int64_t>(bi) * hkv + kh) * 128;
                pv = v_blk + (static_cast<int64_t>(bi) * hkv + kh) * 128;
            }
            s_K[wid][lane] = reinterpret_cast<const uint2*>(pk)[lane];
            s_V[wid][lane] = reinterpret_cast<const uint2*>(pv)[lane];
        }
        __syncthreads();

        for (int jj = 0; jj < nk; ++jj) {
            const int ki = kp + jj;
            const int abs_k = ctx_start_abs + ki;
            const uint2 kv_u = s_K[jj][lane];
            const uint2 vv_u = s_V[jj][lane];
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_u);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_u);
            const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
            const float2 vf0 = __bfloat1622float2(v2[0]), vf1 = __bfloat1622float2(v2[1]);

            #pragma unroll
            for (int ti = 0; ti < MAX_T; ++ti) {
                if (ti >= t_cnt) continue;
                const int t = t0 + ti;
                const int abs_q = anchor + t;
                if (is_causal && ki >= ctx_len && (ki - ctx_len) > t) continue;
                if (sink > 0) {
                    if (abs_k >= sink && abs_k < abs_q - W_loc + 1) continue;
                } else if (sliding_window > 0 && abs_k < abs_q - sliding_window + 1) continue;

                float dot = fmaf(qr[ti].x, kf0.x, fmaf(qr[ti].y, kf0.y, fmaf(qr[ti].z, kf1.x, qr[ti].w * kf1.y)));
                dot = eng_warp_sum(dot);
                const float mn = fmaxf(m_max[ti], dot);
                const float eo = __expf(m_max[ti] - mn);
                const float en = __expf(dot - mn);
                l_sum[ti] = l_sum[ti] * eo + en;
                o_acc[ti].x = fmaf(o_acc[ti].x, eo, en * vf0.x);
                o_acc[ti].y = fmaf(o_acc[ti].y, eo, en * vf0.y);
                o_acc[ti].z = fmaf(o_acc[ti].z, eo, en * vf1.x);
                o_acc[ti].w = fmaf(o_acc[ti].w, eo, en * vf1.y);
                m_max[ti] = mn;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        if (ti < t_cnt) {
            const int t = t0 + ti;
            const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
            if (lane == 0) { part_m[idx] = m_max[ti]; part_l[idx] = l_sum[ti]; }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = o_acc[ti];
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Zero-Loop Batched ALDRISE Q4-DSpark-16 + WideEngram-56 + 8x L2-Broadcast INT8 DP4A!
// ----------------------------------------------------------------------------

// Grid: (B), Block: 256
__global__ void q4_dspark_engram56_markov_vec_batched_k(
    const float* __restrict__ d_hp_all,           // [B * K_b, 256]
    const float* __restrict__ d_q34_all,          // nullable [B * K_b, 64]
    const float* __restrict__ d_q56_all,          // nullable [B * K_b, 64]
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
    const int32_t* __restrict__ d_hist_init_b,    // [B, 5]
    int32_t* __restrict__ d_hist_cur_b,           // [B, 5]
    int8_t* __restrict__ d_ei8_b,                 // [B, 256]
    __nv_fp8_e4m3* __restrict__ d_efp8_b,         // nullable [B, 256] (for FP8 TC Markov!)
    float* __restrict__ d_esc_b,                  // [B]
    int j, int K_b
) {
    const int b = blockIdx.x;
    const int r = threadIdx.x; // 0..255
    int32_t* hc = d_hist_cur_b + b * 5;
    if (j == 0 && r < 5) hc[r] = d_hist_init_b[b * 5 + r];
    __syncthreads();

    const int64_t b_slot_off = static_cast<int64_t>(b) * K_b;
    const float* hp  = d_hp_all + b_slot_off * 256;
    const float* q34 = d_q34_all ? (d_q34_all + b_slot_off * 64) : nullptr;
    const float* q56 = d_q56_all ? (d_q56_all + b_slot_off * 64) : nullptr;

    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10];
    float esc = 1e-8f;
    q4_dspark_compute_engram_i8_cta(
        hp, q34, q56, sel_pred_cb,
        e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
        eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
        slots_34, slots_56,
        hc[0], hc[1], hc[2], hc[3], hc[4],
        j, r, s_e34, s_e56, s_k34, s_k56, s_sw, d_ei8_b + b * 256, esc);
    if (d_efp8_b) {
        d_efp8_b[b * 256 + r] = eng_f32_to_fp8_clamp(static_cast<float>(d_ei8_b[b * 256 + r]));
    }
    if (r == 0) d_esc_b[b] = esc;
}

// Increment C3: 1-Pass Base + cuBLASLt FP8 TC Markov Epilogue + Exact Per-CTA Top-8 & LSE!
// Both scoring kernels own exactly 256 vocabulary entries per CTA. The
// specialist vocabulary can be larger than the original 32768 rows.
// Grid: dim3(ceil(V_sub/256), B), Block: 128.
__global__ void __launch_bounds__(128, 8)
q4_dspark_add_base_topk_batched_k(
    const __nv_bfloat16* __restrict__ base_bf16_all, // [B * K_b, V_sub]
    const __nv_bfloat16* __restrict__ mk_bf16_all,   // [B, V_sub] (from lt.run(sel_succ_fp8, d_efp8_b))
    const float* __restrict__ sel_succ_sc,           // [V_sub]
    const float* __restrict__ d_esc_b,               // [B]
    int32_t* __restrict__ d_blk_ids_b,               // [B, 128, 8]
    float* __restrict__ d_blk_vals_b,                // [B, 128, 8]
    float* __restrict__ d_blk_max_b,                 // [B, 128]
    float* __restrict__ d_blk_sum_b,                 // [B, 128]
    int B, int j, int K_b, int V_sub, float inv_temp,
    const DrHeadMeta* __restrict__ d_hm_b = nullptr
) {
    const int blk  = blockIdx.x;  // 0..127
    const int b    = blockIdx.y;  // 0..B-1
    if (b >= B) return;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;

    constexpr int rows_per_blk = 256;
    const int tile = b * gridDim.x + blk;
    const int v_blk0 = blk * rows_per_blk;
    const int v_blk1 = min(V_sub, v_blk0 + rows_per_blk);
    const int n_loc  = v_blk1 - v_blk0;
    const float esc  = d_esc_b[b];
    const float tb   = d_hm_b ? d_hm_b[b].temperature : 0.0f;
    const float inv_tb = d_hm_b ? ((tb > 1e-5f) ? (1.0f / tb) : 1.0f) : inv_temp;

    const __nv_bfloat16* brow = base_bf16_all + static_cast<int64_t>(b * K_b + j) * V_sub + v_blk0;
    const __nv_bfloat16* mrow = mk_bf16_all   + static_cast<int64_t>(b) * V_sub + v_blk0;
    const float* wrow         = sel_succ_sc   + v_blk0;

    __shared__ float lg[256];
    __shared__ float sw[4];
    __shared__ uint64_t sw_pk[4];

    const float v_a = (tid < n_loc)
        ? (fmaf(__bfloat162float(mrow[tid]), wrow[tid] * esc, __bfloat162float(brow[tid])) * inv_tb)
        : -1e30f;
    const float v_b = (tid + 128 < n_loc)
        ? (fmaf(__bfloat162float(mrow[tid + 128]), wrow[tid + 128] * esc, __bfloat162float(brow[tid + 128])) * inv_tb)
        : -1e30f;
    lg[tid]       = v_a;
    lg[tid + 128] = v_b;

    float lmax = fmaxf(v_a, v_b);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 4) ? sw[lane] : -1e30f;
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];

    float lsum = 0.0f;
    if (tid < n_loc)       lsum += __expf(v_a - cmax);
    if (tid + 128 < n_loc) lsum += __expf(v_b - cmax);
    lsum = eng_warp_sum(lsum);
    __syncthreads(); // block-wide consumers of sw[0] must finish before its reuse
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        d_blk_max_b[tile] = cmax;
        d_blk_sum_b[tile] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
    }

    int32_t* o_ids  = d_blk_ids_b  + tile * 8;
    float*   o_vals = d_blk_vals_b + tile * 8;
    const int keep = (d_hm_b && tb <= 0.f) ? 1 : 8;
    for (int k = 0; k < keep; ++k) {
        const float la = lg[tid];
        const float lb = lg[tid + 128];
        uint64_t pk = (la >= lb) ? pack_max_val_id(la, tid) : pack_max_val_id(lb, tid + 128);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        if (tid == 0) {
            uint64_t best = sw_pk[0];
            if (sw_pk[1] > best) best = sw_pk[1];
            if (sw_pk[2] > best) best = sw_pk[2];
            if (sw_pk[3] > best) best = sw_pk[3];
            const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
            o_ids[k]  = v_blk0 + best_loc;
            o_vals[k] = lg[best_loc];
            lg[best_loc] = -1e30f;
        }
        __syncthreads();
    }
}

// 8x L2-Broadcast Batched INT8 DP4A Markov + Base Unary Logit Scoring + Exact Per-CTA Top-8 & LSE!
// Reads 8.39 MB sel_succ_i8 ONCE per 8 streams instead of 64x!
// Grid: dim3(ceil(V_sub/256), (B + 7) / 8), Block: 128
__global__ void __launch_bounds__(128, 3)
q4_dspark_dp4a_score_topk_batched_k(
    const __nv_bfloat16* __restrict__ base_bf16_all, // [B * K_b, V_sub]
    const int8_t* __restrict__ sel_succ_i8,          // [V_sub, 256]
    const float* __restrict__ sel_succ_sc,           // [V_sub]
    const int8_t* __restrict__ d_ei8_b,              // [B, 256]
    const float* __restrict__ d_esc_b,               // [B]
    int32_t* __restrict__ d_blk_ids_b,               // [B, 128, 8]
    float* __restrict__ d_blk_vals_b,                // [B, 128, 8]
    float* __restrict__ d_blk_max_b,                 // [B, 128]
    float* __restrict__ d_blk_sum_b,                 // [B, 128]
    int B, int j, int K_b, int V_sub, float inv_temp,
    const DrHeadMeta* __restrict__ d_hm_b = nullptr
) {
    const int blk  = blockIdx.x;  // 0..127
    const int b0   = blockIdx.y * 8;
    const int nb   = min(8, B - b0);
    if (nb <= 0) return;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;

    // Cache up to 8 streams' quantized e_i8 vectors & scales in registers/SMEM
    int e_p0[8], e_p1[8];
    float e_sc[8];
    float inv_tb[8];
    const __nv_bfloat16* brow[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < nb) {
            const int b = b0 + u;
            e_sc[u] = d_esc_b[b];
            const float tb = d_hm_b ? d_hm_b[b].temperature : 0.0f;
            inv_tb[u] = d_hm_b ? ((tb > 1e-5f) ? (1.0f / tb) : 1.0f) : inv_temp;
            const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8_b + b * 256)[lane];
            e_p0[u] = static_cast<int>(e2.x);
            e_p1[u] = static_cast<int>(e2.y);
            brow[u] = base_bf16_all + static_cast<int64_t>(b * K_b + j) * V_sub;
        } else {
            e_sc[u] = 0.0f; inv_tb[u] = 1.0f; e_p0[u] = 0; e_p1[u] = 0; brow[u] = nullptr;
        }
    }

    constexpr int rows_per_blk = 256;
    const int v_blk0 = blk * rows_per_blk;
    const int v_blk1 = min(V_sub, v_blk0 + rows_per_blk);
    const int n_loc  = v_blk1 - v_blk0;
    const int rpw    = (rows_per_blk + 3) / 4; // 64
    const int v0     = v_blk0 + wid * rpw;
    const int v1     = min(v_blk1, v0 + rpw);

    __shared__ float s_lg[8][256]; // 8 KB SMEM!
    for (int v = v0; v < v1; ++v) {
        const uint2 w2 = reinterpret_cast<const uint2*>(sel_succ_i8 + static_cast<int64_t>(v) * 256)[lane];
        const int wx = static_cast<int>(w2.x);
        const int wy = static_cast<int>(w2.y);
        const float wsc = sel_succ_sc[v];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < nb) {
                int acc = __dp4a(wx, e_p0[u], 0);
                acc     = __dp4a(wy, e_p1[u], acc);
                acc = __reduce_add_sync(0xffffffffu, acc);
                if (lane == 0) {
                    const float raw = __bfloat162float(brow[u][v]) + static_cast<float>(acc) * wsc * e_sc[u];
                    s_lg[u][v - v_blk0] = raw * inv_tb[u];
                }
            }
        }
    }
    for (int u = 0; u < nb; ++u) {
        for (int i = n_loc + tid; i < 256; i += 128) s_lg[u][i] = -1e30f;
    }
    __syncthreads();

    __shared__ float sw[4];
    __shared__ uint64_t sw_pk[4];

    for (int u = 0; u < nb; ++u) {
        const int b = b0 + u;
        float* lg = s_lg[u];

        float lmax = fmaxf(lg[tid], lg[tid + 128]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        if (lane == 0) sw[wid] = lmax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 4) ? sw[lane] : -1e30f;
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            if (lane == 0) sw[0] = mx;
        }
        __syncthreads();
        const float cmax = sw[0];

        float lsum = 0.0f;
        if (tid < n_loc)       lsum += __expf(lg[tid] - cmax);
        if (tid + 128 < n_loc) lsum += __expf(lg[tid + 128] - cmax);
        lsum = eng_warp_sum(lsum);
        __syncthreads();
        if (lane == 0) sw[wid] = lsum;
        __syncthreads();
        const int tile = b * gridDim.x + blk;
        if (tid == 0) {
            d_blk_max_b[tile] = cmax;
            d_blk_sum_b[tile] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        }

        int32_t* o_ids  = d_blk_ids_b  + tile * 8;
        float*   o_vals = d_blk_vals_b + tile * 8;
        const int keep = (d_hm_b && d_hm_b[b].temperature <= 0.f) ? 1 : 8;
        for (int k = 0; k < keep; ++k) {
            const float v_a = lg[tid];
            const float v_b = lg[tid + 128];
            uint64_t pk = (v_a >= v_b) ? pack_max_val_id(v_a, tid) : pack_max_val_id(v_b, tid + 128);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
            if (lane == 0) sw_pk[wid] = pk;
            __syncthreads();
            if (tid == 0) {
                uint64_t best = sw_pk[0];
                if (sw_pk[1] > best) best = sw_pk[1];
                if (sw_pk[2] > best) best = sw_pk[2];
                if (sw_pk[3] > best) best = sw_pk[3];
                const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
                o_ids[k]  = v_blk0 + best_loc;
                o_vals[k] = lg[best_loc];
                lg[best_loc] = -1e30f;
            }
            __syncthreads();
        }
    }
}

// The two operands have the same K permutation. Four consecutive lanes
// load a contiguous 64-byte stripe apiece per row. The first MMA consumes
// bytes 0..7 of each lane's vector, the second consumes bytes 8..15.
// Signed INT8 * INT8 summed over 256 terms fits int32 without saturation.
__device__ __forceinline__ void q4_mk_mma32(int4& d, int a, int b, int c, int e, int x, int y) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}

// One 256-row tile per block, 1..8 greedy slots. Each of eight warps
// scores two 16-row fragments. Transpose the integer results in shared
// memory to make base logits and row scales contiguous for the epilogue.
__global__ void __launch_bounds__(256, 2)
q4_dspark_mma_greedy_batched_k(
    const __nv_bfloat16* __restrict__ base, const int8_t* __restrict__ weights,
    const float* __restrict__ scales, const int8_t* __restrict__ act,
    const float* __restrict__ act_sc, int32_t* __restrict__ ids,
    float* __restrict__ vals, float* __restrict__ maxs, float* __restrict__ sums,
    int B, int j, int K_b, int V
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x * 256;
    const int row = warp * 16 + r;
    const auto* w = reinterpret_cast<const int4*>(weights) + (tile + row) * 16 + c;
    const auto* e = reinterpret_cast<const int4*>(act) + (r < B ? r : 0) * 16 + c;
    int4 lo = {}, hi = {};
    #pragma unroll
    for (int s = 0; s < 16; s += 4) {
        int4 x = e[s];
        int4 a = w[s], b = w[s + 8*16];
        int4 u = w[s + 128*16], v = w[s + 136*16];
        q4_mk_mma32(lo,a.x,b.x,a.y,b.y,x.x,x.y);
        q4_mk_mma32(hi,u.x,v.x,u.y,v.y,x.x,x.y);
        q4_mk_mma32(lo,a.z,b.z,a.w,b.w,x.z,x.w);
        q4_mk_mma32(hi,u.z,v.z,u.w,v.w,x.z,x.w);
    }
    __shared__ int dot[8][260];
    dot[2*c    ][row      ] = lo.x;
    dot[2*c + 1][row      ] = lo.y;
    dot[2*c    ][row +   8] = lo.z;
    dot[2*c + 1][row +   8] = lo.w;
    dot[2*c    ][row + 128] = hi.x;
    dot[2*c + 1][row + 128] = hi.y;
    dot[2*c    ][row + 136] = hi.z;
    dot[2*c + 1][row + 136] = hi.w;
    __syncthreads();

    const int b = warp;
    if (b >= B) return;
    const auto* src = base + (b * K_b + j) * V + tile;
    const float esc = act_sc[b];
    uint64_t pk = 0;
    #pragma unroll
    for (int k = 0; k < 128; k += 32) {
        const int i = lane + k;
        const float x = __bfloat162float(src[i]) + float(dot[b][i]) * scales[tile + i] * esc;
        const float y = __bfloat162float(src[i+128]) + float(dot[b][i+128]) * scales[tile + i+128] * esc;
        // Preserve DP4A's lower-half tie, then the larger winning index.
        const uint64_t t = x >= y ? pack_max_val_id(x, i) : pack_max_val_id(y, i+128);
        if (t > pk) pk = t;
    }
    const unsigned ord = unsigned(pk >> 32);
    const unsigned best = __reduce_max_sync(0xffffffffu, ord);
    const unsigned winner = __reduce_max_sync(0xffffffffu, ord == best ? unsigned(pk) : 0u);
    if (!lane) {
        const int out = b * gridDim.x + blockIdx.x;
        const float score = __uint_as_float((best & 0x80000000u) ? best ^ 0x80000000u : ~best);
        ids[out * 8] = tile + winner;
        vals[out * 8] = score;
        // Greedy reduction consumes rank zero only and sets proposal mass 1.
        maxs[out] = score;
        sums[out] = 1.f;
    }
}

// Stage 2 of 2: Merge the sorted tile lists and pack the proposal into d_tok_ids and d_b_*.
// Grid: (B), Block: 128
__global__ void q4_dspark_topk_reduce_batched_k(
    const DrHeadMeta* __restrict__ d_hm_b,        // [B]
    const int32_t* __restrict__ d_blk_ids_b,      // [B, 128, 8]
    const float* __restrict__ d_blk_vals_b,       // [B, 128, 8]
    const float* __restrict__ d_blk_max_b,        // [B, 128]
    const float* __restrict__ d_blk_sum_b,        // [B, 128]
    const int32_t* __restrict__ d_sub_ids,        // [32768]
    int32_t* __restrict__ d_hist_cur_b,           // [B, 5]
    int32_t* __restrict__ dst_tok_ids,            // [B * M_b]
    float* __restrict__ dst_tok_reach,            // [B * M_b]
    int32_t* __restrict__ dst_b_drafts,           // [B, ENG_MAX_SPEC_M]
    int32_t* __restrict__ dst_b_q_ids,            // [B, ENG_MAX_SPEC_M, 32]
    double* __restrict__ dst_b_q_probs,           // [B, ENG_MAX_SPEC_M, 32]
    int32_t* __restrict__ dst_b_q_lens,           // [B, ENG_MAX_SPEC_M]
    int j, int M_b, int K_cand, int ntiles
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int offset = b * ntiles;
    const bool greedy = d_hm_b[b].temperature <= 0.f;
    if (greedy) K_cand = 1;
    float gmax = -1e30f;
    for (int t = tid; t < ntiles; t += 128) gmax = fmaxf(gmax, d_blk_max_b[offset + t]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 4) ? sw[lane] : -1e30f;
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];

    float gsum = 0.f;
    for (int t = tid; t < ntiles; t += 128)
        gsum += d_blk_sum_b[offset + t] * __expf(d_blk_max_b[offset + t] - global_max);
    gsum = eng_warp_sum(gsum);
    __syncthreads();
    if (lane == 0) sw[wid] = gsum;
    __syncthreads();
    if (tid == 0) sw[0] = global_max + logf(fmaxf((sw[0] + sw[1]) + (sw[2] + sw[3]), 1e-30f));
    __syncthreads();
    const float log_Z = sw[0];

    // Keep one cursor per sorted tile. No fixed-size [128][8] copy,
    // and no reads of unwritten ranks when drafting greedily.
    extern __shared__ int cursor[];
    __shared__ uint64_t sw_pk[4];
    __shared__ int32_t s_top_id[32];
    __shared__ float   s_top_lp[32];
    const float*   bv_src = d_blk_vals_b + offset * 8;
    const int32_t* bi_src = d_blk_ids_b  + offset * 8;
    for (int t = tid; t < ntiles; t += 128) cursor[t] = 0;
    __syncthreads();

    for (int k = 0; k < K_cand; ++k) {
        float bv = -1e30f;
        int   bi = 0;
        for (int t = tid; t < ntiles; t += 128) {
            const int rank = cursor[t];
            if (rank >= 8) continue;
            const int idx = t * 8 + rank;
            const float v = bv_src[idx];
            if (v > bv) { bv = v; bi = idx; }
        }
        uint64_t pk = pack_max_val_id(bv, bi);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        if (tid == 0) {
            uint64_t best = sw_pk[0];
            if (sw_pk[1] > best) best = sw_pk[1];
            if (sw_pk[2] > best) best = sw_pk[2];
            if (sw_pk[3] > best) best = sw_pk[3];
            const int best_idx = static_cast<int>(best & 0xFFFFFFFFull);
            const int sub_v    = bi_src[best_idx];
            const float lg     = bv_src[best_idx];
            s_top_id[k] = d_sub_ids[sub_v];
            s_top_lp[k] = lg - log_Z;
            ++cursor[best_idx / 8];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const DrHeadMeta& hm = d_hm_b[b];
        const uint64_t seed = hm.seed;
        const uint64_t sidx = hm.step_idx;
        const float temp_b  = hm.temperature;
        const int tok_off = b * M_b;
        if (j == 0) {
            dst_tok_ids[tok_off] = hm.bonus_tok;
            if (dst_tok_reach) dst_tok_reach[tok_off] = 1.0f;
        }
        int32_t chosen_tok = s_top_id[0];
        if (temp_b > 0.0f) {
            int32_t* qids = dst_b_q_ids   + (b * ENG_MAX_SPEC_M + j) * 32;
            double*  qprb = dst_b_q_probs + (b * ENG_MAX_SPEC_M + j) * 32;
            float zf = 0.0f;
            float qf[32];
            for (int k = 0; k < K_cand; ++k) {
                qids[k] = s_top_id[k];
                qf[k] = __expf(s_top_lp[k]);
                zf += qf[k];
            }
            const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(K_cand));
            for (int k = 0; k < K_cand; ++k) qprb[k] = static_cast<double>(qf[k] * inv_zf);
            dst_b_q_lens[b * ENG_MAX_SPEC_M + j] = K_cand;
            const double u = q4_rng_u01_f64(seed, sidx, Q4_RNG_DRAFT, static_cast<uint32_t>(j));
            double cum = 0.0;
            int pick_q = K_cand - 1;
            for (int k = 0; k < K_cand; ++k) {
                cum += qprb[k];
                if (u <= cum) { pick_q = k; break; }
            }
            chosen_tok = qids[pick_q];
        } else {
            dst_b_q_ids[(b * ENG_MAX_SPEC_M + j) * 32 + 0] = chosen_tok;
            dst_b_q_probs[(b * ENG_MAX_SPEC_M + j) * 32 + 0] = 1.0;
            dst_b_q_lens[b * ENG_MAX_SPEC_M + j] = 1;
        }
        dst_tok_ids[tok_off + 1 + j] = chosen_tok;
        if (dst_tok_reach) dst_tok_reach[tok_off + 1 + j] = 1.0f;
        dst_b_drafts[b * ENG_MAX_SPEC_M + j] = chosen_tok;

        int32_t* hc = d_hist_cur_b + b * 5;
        hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = hc[3]; hc[3] = hc[4]; hc[4] = chosen_tok;
    }
}

// ----------------------------------------------------------------------------
// 4. Zero-Loop Batched 0-TV Exact Verify & Batched PLE/QSA Commit!
// ----------------------------------------------------------------------------

// Grid: (B), Block: 32 (1 warp/stream -> ALL 64 streams verified in 1 launch!)
__global__ void q4_verify_std_batched_k(
    const int32_t* __restrict__ b_draft_toks, // [B, ENG_MAX_SPEC_M]
    const int32_t* __restrict__ b_q_ids,      // [B, ENG_MAX_SPEC_M, 32]
    const double*  __restrict__ b_q_probs,    // [B, ENG_MAX_SPEC_M, 32]
    const int32_t* __restrict__ b_q_lens,     // [B, ENG_MAX_SPEC_M]
    const int32_t* __restrict__ p_ids_all,    // [B * M_b, 32]
    const double*  __restrict__ p_probs_all,  // [B * M_b, 32]
    const int32_t* __restrict__ p_lens_all,   // [B * M_b]
    const VerifyStepMeta* __restrict__ d_vm_b,// [B]
    int32_t* __restrict__ d_vout_b,           // [B, 32]
    int B, int M_b, int is_greedy,
    const int32_t* __restrict__ d_vl1_k_cap = nullptr // optional [B] Wave A4 0-TV VL1 device cutoff!
) {
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    if (b >= B) return;
    const int K = d_vl1_k_cap ? min(M_b - 1, max(0, d_vl1_k_cap[b])) : (M_b - 1);
    const int tok_off = b * M_b;
    const int32_t* draft_toks = b_draft_toks + b * ENG_MAX_SPEC_M;
    const int32_t* q_ids      = b_q_ids      + (b * ENG_MAX_SPEC_M) * 32;
    const double*  q_probs    = b_q_probs    + (b * ENG_MAX_SPEC_M) * 32;
    const int32_t* q_lens     = b_q_lens     + b * ENG_MAX_SPEC_M;
    const int32_t* p_ids      = p_ids_all    + tok_off * 32;
    const double*  p_probs    = p_probs_all  + tok_off * 32;
    const int32_t* p_lens     = p_lens_all   + tok_off;
    int32_t*       out_pkt    = d_vout_b     + b * 32;

    if (is_greedy) {
        int tau = 0;
        for (int s = 0; s < K; ++s) {
            if (p_ids[s * 32 + 0] == draft_toks[s]) tau = s + 1; else break;
        }
        out_pkt[0] = tau;
        out_pkt[1] = p_ids[tau * 32 + 0];
        out_pkt[2] = 1;
        for (int i = 0; i < K; ++i) out_pkt[3 + i] = draft_toks[i];
        return;
    }

    const uint64_t seed     = d_vm_b[b].seed;
    const uint64_t step_idx = d_vm_b[b].step_idx;
    int tau = 0;
    for (int s = 0; s < K; ++s) {
        const int32_t dt = draft_toks[s];
        const double pt = dev_sparse_prob(p_ids + s * 32, p_probs + s * 32, p_lens[s], dt);
        const double qd = dev_sparse_prob(q_ids + s * 32, q_probs + s * 32, q_lens[s], dt);
        const double u  = q4_rng_u01_f64(seed, step_idx, Q4_RNG_ACCEPT, static_cast<uint32_t>(s));
        if (pt > 0.0 && (qd <= 0.0 || u <= pt / qd)) {
            tau = s + 1;
        } else {
            break;
        }
    }
    int32_t bonus_tok;
    if (tau == K) {
        bonus_tok = dev_sample_dist(p_ids + K * 32, p_probs + K * 32, p_lens[K], seed,
                                    q4_rng_stream_id(step_idx, Q4_RNG_BONUS, static_cast<uint32_t>(K)));
    } else {
        bonus_tok = dev_sample_residual(
            p_ids + tau * 32, p_probs + tau * 32, p_lens[tau],
            q_ids + tau * 32, q_probs + tau * 32, q_lens[tau],
            1.0, -1, seed, q4_rng_stream_id(step_idx, Q4_RNG_RESIDUAL, static_cast<uint32_t>(tau)));
    }
    out_pkt[0] = tau;
    out_pkt[1] = bonus_tok;
    out_pkt[2] = 1;
    for (int i = 0; i < K; ++i) out_pkt[3 + i] = draft_toks[i];
}

// Batched PLE Commit across ALL B streams in ONE launch! (Grid: dim3(32, B), Block: 256)
__global__ void q4_ple_commit_batched_k(
    int32_t* __restrict__ ple_prev_all,            // [max_batch, 2]
    __nv_bfloat16* __restrict__ ple_conv_all,      // [max_batch, 9, 8192]
    const int32_t* __restrict__ ple_st_toks_all,   // [max_batch, ENG_MAX_SPEC_M]
    const __nv_bfloat16* __restrict__ ple_st_gv_all,// [max_batch, ENG_MAX_SPEC_M, 8192]
    const int32_t* __restrict__ d_slot_ids,        // [B]
    const int32_t* __restrict__ d_L_b,             // [B]
    int B
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= 8192 || b >= B) return;
    const int L = d_L_b[b];
    if (L <= 0) return;
    const int slot = d_slot_ids[b];
    int32_t* ple_prev_toks = ple_prev_all + static_cast<int64_t>(slot) * 2;
    __nv_bfloat16* ple_conv_state = ple_conv_all + static_cast<int64_t>(slot) * 9ll * 8192ll;
    const int32_t* src_toks = ple_st_toks_all + static_cast<int64_t>(slot) * ENG_MAX_SPEC_M;
    const __nv_bfloat16* src_gv_norm = ple_st_gv_all + static_cast<int64_t>(slot) * ENG_MAX_SPEC_M * 8192ll;

    if (c == 0) {
        const int32_t old1 = ple_prev_toks[1];
        const int32_t new1 = src_toks[L - 1];
        const int32_t new0 = (L >= 2) ? src_toks[L - 2] : old1;
        ple_prev_toks[0] = new0;
        ple_prev_toks[1] = new1;
    }

    __nv_bfloat16 old_st[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) old_st[i] = ple_conv_state[static_cast<int64_t>(i) * 8192 + c];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int vidx = i + L;
        __nv_bfloat16 val;
        if (vidx < 9) {
            val = old_st[vidx];
        } else {
            const int s_pos = vidx - 9;
            val = src_gv_norm[static_cast<int64_t>(s_pos) * 8192 + c];
        }
        ple_conv_state[static_cast<int64_t>(i) * 8192 + c] = val;
    }
}

// Batched 10L QSA Tail Commit across ALL B streams in ONE launch! (Grid: dim3(10, B), Block: 128)
__global__ void q4_qsa_commit_batched_k(
    __nv_bfloat16* __restrict__ qsa_tail_all,      // [max_batch, 10, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_st_all,  // [max_batch, 10, ENG_MAX_SPEC_M, 128]
    const int32_t* __restrict__ d_slot_ids,        // [B]
    const int32_t* __restrict__ d_pos_b,           // [B]
    const int32_t* __restrict__ d_L_b,             // [B]
    int B
) {
    const int attn_idx = blockIdx.x; // 0..9
    const int b = blockIdx.y;
    const int d = threadIdx.x;       // 0..127
    if (b >= B) return;
    const int L = d_L_b[b];
    if (L <= 0) return;
    const int slot = d_slot_ids[b];
    const int pos_base = d_pos_b[b];
    __nv_bfloat16* k_tail = qsa_tail_all + (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * 4 * 128;
    const __nv_bfloat16* stash = qsa_st_all + (static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx) * ENG_MAX_SPEC_M * 128;

    const int old_tail = pos_base & 3;
    const int new_pos  = pos_base + L;
    const int new_tail = new_pos & 3;
    const int tail_start = new_pos - new_tail;

    __nv_bfloat16 old_t[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) old_t[j] = (j < old_tail) ? k_tail[j * 128 + d] : __float2bfloat16_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < new_tail) {
            const int pj = tail_start + j;
            if (pj < pos_base) {
                k_tail[j * 128 + d] = old_t[pj - (pos_base - old_tail)];
            } else {
                k_tail[j * 128 + d] = stash[(pj - pos_base) * 128 + d];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Fast Large-M Shared Expert FP8 SwiGLU & Single-Pass MoE Inter Had-64 Prerot!
// ----------------------------------------------------------------------------

// Grid: ((M * 512 + 255) / 256), Block: 256
__global__ void q4_shared_bf16_swiglu_to_fp8_k(
    const __nv_bfloat16* __restrict__ gu, // [M, 2 * inter_dim] (gate || up)
    __nv_fp8_e4m3* __restrict__ act_fp8,  // [M, inter_dim]
    int M, int inter_dim = 512
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * inter_dim) return;
    const int m = idx / inter_dim, i = idx - m * inter_dim;
    const int64_t base = static_cast<int64_t>(m) * (2 * inter_dim);
    const float g = __bfloat162float(gu[base + i]);
    const float u = __bfloat162float(gu[base + inter_dim + i]);
    act_fp8[idx] = eng_f32_to_fp8_clamp(eng_silu(g) * u);
}

// Wave A.2: 8x Vectorized 128-bit SwiGLU BF16 -> FP8 (eliminates 167M integer divisions & 8x CTAs across 40 layers!)
__global__ void __launch_bounds__(256, 4)
q4_shared_bf16_swiglu_to_fp8_vec8_k(
    const __nv_bfloat16* __restrict__ gu, // [M, 2 * inter_dim] (gate || up), inter_dim % 8 == 0
    __nv_fp8_e4m3* __restrict__ act_fp8,  // [M, inter_dim]
    int M, int inter_dim
) {
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_per_row = inter_dim >> 3;
    if (idx8 >= M * vec_per_row) return;
    const int m = idx8 / vec_per_row;
    const int i8 = (idx8 - m * vec_per_row) << 3;
    const int64_t base = static_cast<int64_t>(m) * (2 * inter_dim);
    const uint4 gu0 = *reinterpret_cast<const uint4*>(gu + base + i8);
    const uint4 gu1 = *reinterpret_cast<const uint4*>(gu + base + inter_dim + i8);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu0);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&gu1);
    uint2 out8;
    __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&out8);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(gb[k]);
        const float2 uf = __bfloat1622float2(ub[k]);
        dst[2 * k]     = eng_f32_to_fp8_clamp(eng_silu(gf.x) * uf.x);
        dst[2 * k + 1] = eng_f32_to_fp8_clamp(eng_silu(gf.y) * uf.y);
    }
    reinterpret_cast<uint2*>(act_fp8)[idx8] = out8;
}

__global__ void __launch_bounds__(256, 4)
w11_shared_gate_k(
    const __nv_bfloat16* __restrict__ gu, // [M, 2 * inter_dim] (gate || up), inter_dim % 8 == 0
    __nv_fp8_e4m3* __restrict__ act_fp8,  // [M, inter_dim]
    int M, int inter_dim,
    const float* __restrict__ sh_gate_sig = nullptr
) {
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_per_row = inter_dim >> 3;
    if (idx8 >= M * vec_per_row) return;
    const int m = idx8 / vec_per_row;
    const int i8 = (idx8 - m * vec_per_row) << 3;
    const float sg = sh_gate_sig ? sh_gate_sig[m] : 1.0f;
    const int64_t base = static_cast<int64_t>(m) * (2 * inter_dim);
    const uint4 gu0 = *reinterpret_cast<const uint4*>(gu + base + i8);
    const uint4 gu1 = *reinterpret_cast<const uint4*>(gu + base + inter_dim + i8);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu0);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&gu1);
    uint2 out8;
    __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&out8);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(gb[k]);
        const float2 uf = __bfloat1622float2(ub[k]);
        dst[2 * k]     = eng_f32_to_fp8_clamp(eng_silu(gf.x) * uf.x * sg);
        dst[2 * k + 1] = eng_f32_to_fp8_clamp(eng_silu(gf.y) * uf.y * sg);
    }
    reinterpret_cast<uint2*>(act_fp8)[idx8] = out8;
    // Each warp has consumed two 512-byte segments in full.
    __syncwarp();
    if (!(threadIdx.x&7)) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(gu+base+i8) : "memory");
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(gu+base+i8+512) : "memory");
    }
}

__global__ void w11_shared_scale_k(
    const __nv_bfloat16* __restrict__ sh_down, // [M, 2048]
    const float* __restrict__ sh_gate_sig,     // [M]
    __nv_bfloat16* __restrict__ out_bf16,      // [M, 2048]
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (m >= M) return;
    const float sg = sh_gate_sig[m];
    const uint4 sv = reinterpret_cast<const uint4*>(sh_down + static_cast<int64_t>(m) * 2048)[tid];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(sb[i]);
        ob[i] = __floats2bfloat162_rn(f2.x * sg, f2.y * sg);
    }
    reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(m) * 2048)[tid] = ov;
    __syncwarp();
    if (!(tid&7)) asm volatile("discard.global.L2 [%0], 128;" :: "l"(sh_down+2048*m+8*tid) : "memory");
}

inline void w11_shared(DynLtFp8& lt, const __nv_fp8_e4m3* w13, const __nv_fp8_e4m3* w2,
    const __nv_fp8_e4m3* x, const float* g, __nv_bfloat16* gu, __nv_fp8_e4m3* act,
    __nv_bfloat16* down, __nv_bfloat16* y, int M, int slab, float a, float b,
    cudaStream_t st, bool defer_gate=false, float y_f16_scale=0.0f) {
    static const int s_w17_sh_gate = []() { const char* e = getenv("Q4_W17_SH_GATE"); return e ? atoi(e) : 0; }();
    const bool fuse_sh_gate = (s_w17_sh_gate > 0) && !defer_gate && (g != nullptr);
    for (int row=0;row<M;row+=slab) {
        const int m=std::min(M-row,slab);
        lt.run(w13,x+2048*row,gu,m,1024,2048,a,st);
        w11_shared_gate_k<<<(m + 3) / 4,256,0,st>>>(gu,act,m,512,fuse_sh_gate ? (g+row) : nullptr);
        // When the paired S2 fold or W17 pre-W2 gate fusion consumes the scale,
        // write directly into y_buf and eliminate the sh_down_bf16 DRAM round-trip.
        auto* dst=y+2048*row;
        if (y_f16_scale > 0.0f && fuse_sh_gate) {
            lt.run_f16(w2,act,dst,m,2048,512,b*y_f16_scale,st);
        } else {
            lt.run(w2,act,(defer_gate || fuse_sh_gate) ? dst : down,m,2048,512,b,st);
            if (!defer_gate && !fuse_sh_gate) w11_shared_scale_k<<<m,256,0,st>>>(down,g+row,dst,m);
        }
    }
}


// Single-Pass Pre-Rotation of moe_inter [M * 8, 512] FP32 -> inter_had_h2 [M * 8, 256] __half2 + inter_amax [M * 8]!
// Eliminates 16x redundant amax scans + 16x redundant Had-64 transforms inside moe_qtip_stage2_tc_k at M > 24!
// Grid: (M * 8), Block: 256 (8 warps x 64 elems = 512 exact!)
__global__ void q4_moe_inter_had64_prerot_k(
    const float* __restrict__ inter_in,      // [M * 8, inter_dim] FP32
    __half2* __restrict__ inter_had_h2,      // [M * 8, inter_dim / 2] __half2 (scaled by 1 / (amax/256))
    float* __restrict__ inter_amax,          // [M * 8] FP32 row amax
    int N_rows,
    int inter_dim = 512, const int* live_rows = nullptr
) {
    const int row = blockIdx.x;
    if (row >= N_rows || (live_rows && row >= *live_rows)) return;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int n_w  = inter_dim >> 6;

    float a = 0.0f, b = 0.0f;
    if (wid < n_w) {
        const float* pin = inter_in + static_cast<int64_t>(row) * inter_dim + wid * 64;
        a = pin[lane];
        b = pin[32 + lane];
    }

    float am = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float s_am[8];
    if (lane == 0) s_am[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            inter_amax[row] = m;
            s_am[0] = 1.0f / fmaxf(m * (1.0f / 256.0f), 1e-6f);
        }
    }
    __syncthreads();
    if (wid >= n_w) return;
    const float inv = s_am[0];

    // Exact Had-64 (bit-identical to qtip_had64_warp in q4_qtip_kernels.cuh!)
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float ao = __shfl_xor_sync(0xffffffffu, a, s);
        float bo = __shfl_xor_sync(0xffffffffu, b, s);
        a = (lane & s) ? (ao - a) : (a + ao);
        b = (lane & s) ? (bo - b) : (b + bo);
    }
    const float na = (a + b) * 0.125f * inv;
    const float nb = (a - b) * 0.125f * inv;
    const float ap = __shfl_xor_sync(0xffffffffu, na, 1);
    const float bp = __shfl_xor_sync(0xffffffffu, nb, 1);
    if ((lane & 1) == 0) {
        __half2* dst = inter_had_h2 + static_cast<int64_t>(row) * (inter_dim >> 1) + wid * 32;
        dst[lane >> 1]      = __floats2half2_rn(na, ap);
        dst[16 + (lane >> 1)] = __floats2half2_rn(nb, bp);
    }
}

// Increment E5: FP16-Input Pre-Rotation of moe_inter [M * 8, inter_dim] FP16 -> inter_had_h2 [M * 8, inter_dim / 2] __half2 + inter_amax!
// Cuts moe_inter write+read traffic in HALF (504 MB -> 252 MB @ M_b=6) with 8x higher mantissa precision than BF16!
__global__ void q4_moe_inter_had64_prerot_bf16_k(
    const __nv_bfloat16* __restrict__ inter_in_raw, // [M * 8, inter_dim] __half (cast from moe_inter!)
    __half2* __restrict__ inter_had_h2,             // [M * 8, inter_dim / 2] __half2
    float* __restrict__ inter_amax,                 // [M * 8] FP32 row amax
    int N_rows,
    int inter_dim = 512
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int n_w  = inter_dim >> 6;

    ENG_PDL_WAIT();
    __shared__ float s_am[8];
    for (int row = blockIdx.x; row < N_rows; row += gridDim.x) {
        float a = 0.0f, b = 0.0f;
        if (wid < n_w) {
            const __half* pin = reinterpret_cast<const __half*>(inter_in_raw) + static_cast<int64_t>(row) * inter_dim + wid * 64;
            a = __half2float(pin[lane]);
            b = __half2float(pin[32 + lane]);
        }

        float am = fmaxf(fabsf(a), fabsf(b));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) s_am[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? s_am[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) {
                inter_amax[row] = m;
                s_am[0] = 1.0f / fmaxf(m * (1.0f / 256.0f), 1e-6f);
            }
        }
        __syncthreads();
        const float inv = s_am[0];

        if (wid < n_w) {
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float ao = __shfl_xor_sync(0xffffffffu, a, s);
                float bo = __shfl_xor_sync(0xffffffffu, b, s);
                a = (lane & s) ? (ao - a) : (a + ao);
                b = (lane & s) ? (bo - b) : (b + bo);
            }
            const float na = (a + b) * 0.125f * inv;
            const float nb = (a - b) * 0.125f * inv;
            const float ap = __shfl_xor_sync(0xffffffffu, na, 1);
            const float bp = __shfl_xor_sync(0xffffffffu, nb, 1);
            if ((lane & 1) == 0) {
                __half2* dst = inter_had_h2 + static_cast<int64_t>(row) * (inter_dim >> 1) + wid * 32;
                dst[lane >> 1]      = __floats2half2_rn(na, ap);
                dst[16 + (lane >> 1)] = __floats2half2_rn(nb, bp);
            }
        }
        __syncthreads();
    }
    ENG_PDL_TRIGGER();
}

// ----------------------------------------------------------------------------
// 6a. Increment E3: Half-Grid HK=16 Batched TreeWY Prep + Gram (2x fewer CTAs, zero duplicate K norms!)
//     Grid: dim3(HK=16, B), Block: 256 (handles BOTH i_hv0=2*i_h and i_hv1=2*i_h+1 in one CTA!)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
gdn_treewy_prep_gram_batched_hk_k(
    const __nv_bfloat16* __restrict__ qkv,           // [B*M_b, (2*HK+HV)*128]
    const float* __restrict__ ba_f32,                // [B*M_b, ba_stride]
    const float* __restrict__ neg_A,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ stash_k_bf16_all,
    float* __restrict__ stash_dec_all,               // [max_batch, 2, 30, ENG_MAX_SPEC_M, HV]
    __half2* __restrict__ tw_kq_hi,                  // [B*HK, 2*M_b, 64]
    float* __restrict__ tw_gkk,                      // [B*HK, M_b, M_b]
    float* __restrict__ tw_gkq,                      // [B*HK, M_b, M_b]
    float* __restrict__ tw_ell,                      // [B*HV, M_b]
    float* __restrict__ tw_beta,                     // [B*HV, M_b]
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV, int ba_stride
) {
    const int i_h = blockIdx.x; // 0..HK-1
    const int b   = blockIdx.y; // 0..B-1
    if (i_h >= HK || b >= d_bmeta->B) { ENG_PDL_TRIGGER(); return; }

    ENG_PDL_WAIT();
    const int slot    = d_bmeta->slot_id[b];
    const int M_b     = d_bmeta->M_b;
    const int parity  = d_bmeta->pend_parity[b];
    const int tok_off = b * M_b;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
    const float scale = 1.0f / sqrtf(128.0f);

    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t buf_idx          = static_cast<int64_t>(slot) * 2ll + parity;
    __nv_bfloat16* stash_k_b = stash_k_bf16_all
        ? (stash_k_bf16_all + buf_idx * (c_num_gdn_slots * k_layer_stride) + static_cast<int64_t>(gdn_idx) * k_layer_stride) : nullptr;
    float* stash_dec = stash_dec_all
        ? (stash_dec_all + buf_idx * (c_num_gdn_slots * dec_layer_stride) + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    const __nv_bfloat16* qkv_b = qkv + static_cast<int64_t>(tok_off) * qkv_stride;
    const float* ba_b          = ba_f32 + static_cast<int64_t>(tok_off) * ba_stride;

    __shared__ alignas(16) float s_k[16][ENG_GDN_K]; // 8,192 B
    __shared__ alignas(16) float s_g[2][16];

    // Compute beta, g, stash_dec for BOTH sub-heads (i_hv = i_h*2 + 0, i_h*2 + 1)
    if (tid < 2 * M_b) {
        const int sub  = (tid < M_b) ? 0 : 1;
        const int u    = tid - sub * M_b;
        const int i_hv = i_h * 2 + sub;
        const float bv = ba_b[u * ba_stride + i_hv];
        const float av = ba_b[u * ba_stride + HV + i_hv];
        const float x  = av + __bfloat162float(dt_bias[i_hv]);
        const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        const float gu = neg_A[i_hv] * sp;
        s_g[sub][u] = gu;
        tw_beta[static_cast<int64_t>(b * HV + i_hv) * M_b + u] = 1.0f / (1.0f + expf(-bv));
        if (stash_dec) stash_dec[u * HV + i_hv] = expf(gu);
    }

    // Load & L2-normalize K ONCE (1 warp per token u)
    const int64_t bh_kq_base = static_cast<int64_t>(b * HK + i_h) * (2 * M_b);
    for (int u = wid; u < M_b; u += 8) {
        const __nv_bfloat16* pq = qkv_b + static_cast<int64_t>(u) * qkv_stride;
        const uint2 kb = reinterpret_cast<const uint2*>(pq + (HK + i_h) * ENG_GDN_K)[lane];
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kb);
        const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
        const float ksq = eng_warp_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
        const float ik = rsqrtf(ksq + 1e-6f);
        const float4 k4 = make_float4(kf0.x * ik, kf0.y * ik, kf1.x * ik, kf1.y * ik);
        reinterpret_cast<float4*>(s_k[u])[lane] = k4;
        if (stash_k_b) {
            __nv_bfloat162 kb0 = __floats2bfloat162_rn(k4.x, k4.y);
            __nv_bfloat162 kb1 = __floats2bfloat162_rn(k4.z, k4.w);
            uint2 pk; memcpy(&pk.x, &kb0, 4); memcpy(&pk.y, &kb1, 4);
            reinterpret_cast<uint2*>(stash_k_b + static_cast<int64_t>(u * HK + i_h) * ENG_GDN_K)[lane] = pk;
        }
        const int64_t dst = (bh_kq_base + u) * 64 + lane * 2;
        tw_kq_hi[dst + 0] = __floats2half2_rn(k4.x, k4.y);
        tw_kq_hi[dst + 1] = __floats2half2_rn(k4.z, k4.w);
    }
    __syncthreads();

    // Prefix sums of ell for BOTH sub-heads in parallel (tid=0 and tid=1)
    if (tid < 2) {
        const int i_hv = i_h * 2 + tid;
        float acc = 0.0f;
        for (int u = 0; u < M_b; ++u) {
            acc += s_g[tid][u];
            tw_ell[static_cast<int64_t>(b * HV + i_hv) * M_b + u] = acc;
        }
    }

    // Load & L2-normalize Q ONCE + Gram matrices G_kk, G_kq ONCE!
    for (int u = wid; u < M_b; u += 8) {
        const __nv_bfloat16* pq = qkv_b + static_cast<int64_t>(u) * qkv_stride;
        const uint2 qb = reinterpret_cast<const uint2*>(pq + i_h * ENG_GDN_K)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qb);
        const float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        const float qsq = eng_warp_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
        const float iq_unit = rsqrtf(qsq + 1e-6f);
        const float4 qu4 = make_float4(qf0.x * iq_unit, qf0.y * iq_unit, qf1.x * iq_unit, qf1.y * iq_unit);
        const int64_t dst = (bh_kq_base + M_b + u) * 64 + lane * 2;
        tw_kq_hi[dst + 0] = __floats2half2_rn(qu4.x, qu4.y);
        tw_kq_hi[dst + 1] = __floats2half2_rn(qu4.z, qu4.w);

        const float4 qs4 = make_float4(qu4.x * scale, qu4.y * scale, qu4.z * scale, qu4.w * scale);
        const float4 ku4 = reinterpret_cast<const float4*>(s_k[u])[lane];
        const int64_t g_row = (static_cast<int64_t>(b * HK + i_h) * M_b + u) * M_b;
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
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// ----------------------------------------------------------------------------
// 6. Increment C1: Fused Per-Row Scaled INT8 GDN SSM State + Single-MMA FP16 TreeWY + Solve!
//    - Eliminates 100% of tw_ab (504-756 MB DRAM R+W) AND all 30 gdn_treewy_solve_batched_k launches!
//    - Reuses s_H SMEM for solve scratchpad -> total SMEM = 12.4 KB (6 CTAs/SM)!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
gdn_treewy_hkq_solve_batched_i8_k(
    int8_t* __restrict__ state_i8_all,               // [max_batch, 30, HV, 128, 128]
    float* __restrict__ state_scales_all,            // [max_batch, 30, HV, 128]
    const __half2* __restrict__ tw_kq_hi,            // [B*HK, 2*M_b, 64]
    const __nv_bfloat16* __restrict__ qkv,           // [B*M_b, (2*HK+HV)*128]
    const float* __restrict__ tw_gkk,                // [B*HK, M_b, M_b]
    const float* __restrict__ tw_gkq,                // [B*HK, M_b, M_b]
    const float* __restrict__ tw_ell,                // [B*HV, M_b]
    const float* __restrict__ tw_beta,               // [B*HV, M_b]
    __nv_bfloat16* __restrict__ out,                 // [B*M_b, HV, 128]
    float* __restrict__ sum_sq,                      // [B*M_b, HV, ENG_GDN_NV]
    const __nv_bfloat16* __restrict__ stash_k_bf16_all,
    __nv_bfloat16* __restrict__ stash_vt_bf16_all,
    const float* __restrict__ stash_dec_all,
    int gdn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int HK, int HV
) {
    const int r_blk = blockIdx.x; // 0..3
    const int i_hv  = blockIdx.y; // 0..HV-1
    const int b     = blockIdx.z; // 0..B-1
    if (b >= d_bmeta->B) { ENG_PDL_TRIGGER(); return; }

    const int slot   = d_bmeta->slot_id[b];
    const int M_b    = d_bmeta->M_b;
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
    int8_t* state_i8    = state_i8_all     + ssm_off;
    float*  state_scale = state_scales_all + sc_off;

    const int64_t k_layer_stride   = static_cast<int64_t>(ENG_MAX_SPEC_M) * HK * ENG_GDN_K;
    const int64_t vt_layer_stride  = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV * ENG_GDN_V;
    const int64_t dec_layer_stride = static_cast<int64_t>(ENG_MAX_SPEC_M) * HV;
    const int64_t k_buf_stride     = c_num_gdn_slots * k_layer_stride;
    const int64_t vt_buf_stride    = c_num_gdn_slots * vt_layer_stride;
    const int64_t dec_buf_stride   = c_num_gdn_slots * dec_layer_stride;
    const int64_t prev_buf         = static_cast<int64_t>(slot) * 2ll + (parity ^ 1);

    const __nv_bfloat16* prev_skb  = (pL > 0 && stash_k_bf16_all)
        ? (stash_k_bf16_all  + prev_buf * k_buf_stride  + static_cast<int64_t>(gdn_idx) * k_layer_stride)  : nullptr;
    const __nv_bfloat16* prev_svtb = (pL > 0 && stash_vt_bf16_all)
        ? (stash_vt_bf16_all + prev_buf * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
    const float* prev_sdec = (pL > 0 && stash_dec_all)
        ? (stash_dec_all + prev_buf * dec_buf_stride + static_cast<int64_t>(gdn_idx) * dec_layer_stride) : nullptr;

    __shared__ alignas(16) union {
        __half2 H[32][64]; // 8,192 B
        struct {
            float vt[16][32];  // 2,048 B
            float gkk[16][16]; // 1,024 B
            float gkq[16][16]; // 1,024 B
            float ell[16];     //    64 B
            float exp_ell[16]; //    64 B
            float beta[16];    //    64 B
            float kq_self[16]; //    64 B
        } slv;                 // 4,352 B <= 8,192 B!
    } s_u;
    __shared__ alignas(16) float s_row_sc[32];
    __shared__ alignas(16) union {
        __half2 B[8][8];
        float   out[8][32];
    } sm_w[4]; // 4,096 B

    // Phase 1 (Increment D2): 2-Pass-In-Flight 128-bit LDG.128/STG.128/STS.128 INT8 SSM State Load + Lazy Commit!
    //   8 lanes = 1 full 128B row via uint4 (4 rows/warp in ONE LDG.128 -> BOTH passes = 4 KB/CTA in flight simultaneously!)
    const int lane_r = lane >> 3; // 0..3 (4 rows simultaneously per warp)
    const int lane_c = lane & 7;  // 0..7 (16 consecutive K cols per lane!)
    const int r32_0 = wid * 8 + lane_r;
    const int r32_1 = wid * 8 + 4 + lane_r;
    const int64_t row_off0 = static_cast<int64_t>(i_hv) * ENG_GDN_V + (v0 + r32_0);
    const int64_t row_off1 = static_cast<int64_t>(i_hv) * ENG_GDN_V + (v0 + r32_1);

    const float st_rsc0 = state_scale[row_off0];
    const float st_rsc1 = state_scale[row_off1];
    const uint4 u0 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(state_i8 + row_off0 * ENG_GDN_K) + lane_c);
    const uint4 u1 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(state_i8 + row_off1 * ENG_GDN_K) + lane_c);

    // Increment E3: Cooperatively cache prev_skb [0..pL-1, 0..127] ONCE into unused sm_w (4 KB) while u0/u1 are in flight!
    uint4* s_pk = reinterpret_cast<uint4*>(&sm_w[0]);
    if (prev_skb && prev_svtb && prev_sdec) {
        const int n_u4 = pL * 16; // 16 uint4s (=128 BF16) per step, pL <= 16 -> <= 256 uint4s == 4 KB!
        for (int idx = tid; idx < n_u4; idx += 128) {
            const int st = idx >> 4;
            const int c  = idx & 15;
            s_pk[idx] = reinterpret_cast<const uint4*>(
                prev_skb + static_cast<int64_t>(st * HK + i_h) * ENG_GDN_K)[c];
        }
    }
    __syncthreads();

    auto proc_row16 = [&](int r32, int64_t row_off, float st_rsc, uint4 u) {
        float4 h0 = eng_unpack_i8x4(u.x, st_rsc);
        float4 h1 = eng_unpack_i8x4(u.y, st_rsc);
        float4 h2 = eng_unpack_i8x4(u.z, st_rsc);
        float4 h3 = eng_unpack_i8x4(u.w, st_rsc);
        if (prev_skb && prev_svtb && prev_sdec) {
            const int v_row = v0 + r32;
            for (int step = 0; step < pL; ++step) {
                const int64_t st_v = static_cast<int64_t>(step) * HV + i_hv;
                const float dec = prev_sdec[st_v];
                const float vt  = __bfloat162float(prev_svtb[st_v * ENG_GDN_V + v_row]);
                const uint4 k_lo = s_pk[step * 16 + lane_c * 2 + 0];
                const uint4 k_hi = s_pk[step * 16 + lane_c * 2 + 1];
                const __nv_bfloat162* kb0 = reinterpret_cast<const __nv_bfloat162*>(&k_lo);
                const __nv_bfloat162* kb1 = reinterpret_cast<const __nv_bfloat162*>(&k_hi);
                float2 f;
                f = __bfloat1622float2(kb0[0]); h0.x = fmaf(vt, f.x, h0.x * dec); h0.y = fmaf(vt, f.y, h0.y * dec);
                f = __bfloat1622float2(kb0[1]); h0.z = fmaf(vt, f.x, h0.z * dec); h0.w = fmaf(vt, f.y, h0.w * dec);
                f = __bfloat1622float2(kb0[2]); h1.x = fmaf(vt, f.x, h1.x * dec); h1.y = fmaf(vt, f.y, h1.y * dec);
                f = __bfloat1622float2(kb0[3]); h1.z = fmaf(vt, f.x, h1.z * dec); h1.w = fmaf(vt, f.y, h1.w * dec);
                f = __bfloat1622float2(kb1[0]); h2.x = fmaf(vt, f.x, h2.x * dec); h2.y = fmaf(vt, f.y, h2.y * dec);
                f = __bfloat1622float2(kb1[1]); h2.z = fmaf(vt, f.x, h2.z * dec); h2.w = fmaf(vt, f.y, h2.w * dec);
                f = __bfloat1622float2(kb1[2]); h3.x = fmaf(vt, f.x, h3.x * dec); h3.y = fmaf(vt, f.y, h3.y * dec);
                f = __bfloat1622float2(kb1[3]); h3.z = fmaf(vt, f.x, h3.z * dec); h3.w = fmaf(vt, f.y, h3.w * dec);
            }
        }
        float am = fmaxf(
            fmaxf(fmaxf(fabsf(h0.x), fabsf(h0.y)), fmaxf(fabsf(h0.z), fabsf(h0.w))),
            fmaxf(fmaxf(fabsf(h1.x), fabsf(h1.y)), fmaxf(fabsf(h1.z), fabsf(h1.w))));
        am = fmaxf(am, fmaxf(
            fmaxf(fmaxf(fabsf(h2.x), fabsf(h2.y)), fmaxf(fabsf(h2.z), fabsf(h2.w))),
            fmaxf(fmaxf(fabsf(h3.x), fabsf(h3.y)), fmaxf(fabsf(h3.z), fabsf(h3.w)))));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (prev_skb && prev_svtb && prev_sdec) {
            const float st_sc  = fmaxf(am * (1.0f / 127.0f), 1e-12f);
            const float st_inv = (am > 0.0f) ? (1.0f / st_sc) : 0.0f;
            uint4 spk = make_uint4(
                eng_pack_i8x4(h0.x, h0.y, h0.z, h0.w, st_inv),
                eng_pack_i8x4(h1.x, h1.y, h1.z, h1.w, st_inv),
                eng_pack_i8x4(h2.x, h2.y, h2.z, h2.w, st_inv),
                eng_pack_i8x4(h3.x, h3.y, h3.z, h3.w, st_inv));
            eng_st_cs_u4(reinterpret_cast<uint4*>(state_i8 + row_off * ENG_GDN_K) + lane_c, spk);
            if (lane_c == 0) state_scale[row_off] = (am > 0.0f) ? st_sc : 0.0f;
        }
        const float sc = fmaxf(am, 1e-30f);
        const float inv_sc = 1.0f / sc;
        if (lane_c == 0) s_row_sc[r32] = sc;
        const int sw_row = (r32 >> 2) & 1;
        __half2 lo4[4] = {
            __floats2half2_rn(h0.x * inv_sc, h0.y * inv_sc),
            __floats2half2_rn(h0.z * inv_sc, h0.w * inv_sc),
            __floats2half2_rn(h1.x * inv_sc, h1.y * inv_sc),
            __floats2half2_rn(h1.z * inv_sc, h1.w * inv_sc)
        };
        __half2 hi4[4] = {
            __floats2half2_rn(h2.x * inv_sc, h2.y * inv_sc),
            __floats2half2_rn(h2.z * inv_sc, h2.w * inv_sc),
            __floats2half2_rn(h3.x * inv_sc, h3.y * inv_sc),
            __floats2half2_rn(h3.z * inv_sc, h3.w * inv_sc)
        };
        *reinterpret_cast<uint4*>(&s_u.H[r32][lane_c * 8 + sw_row * 4])       = *reinterpret_cast<const uint4*>(lo4);
        *reinterpret_cast<uint4*>(&s_u.H[r32][lane_c * 8 + (sw_row ^ 1) * 4]) = *reinterpret_cast<const uint4*>(hi4);
    };

    proc_row16(r32_0, row_off0, st_rsc0, u0);
    proc_row16(r32_1, row_off1, st_rsc1, u1);
    // Phase 1 only touched state_i8 & previous-step (parity^1) stashes -> wait for prep_gram right before Phase 2 reads tw_kq_hi!
    ENG_PDL_WAIT();
    __syncthreads();

    // Phase 2 (Increment E3): 4-Warp Parallel FP16 Tensor Core H * [K, Q] -> sm_w[0..3].out[8][32] (ZERO DRAM!)
    {
        const int ld_r = lane & 15;
        const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
        const int xb_r = lane & 7;
        const int xb_c = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
        const int b_cl = lane >> 1;
        const int b_c4 = lane & 1;
        const int b_dst_c4 = b_c4 ^ ((b_cl >> 2) & 1);
        const int gid = lane >> 2, t4 = lane & 3;
        const __half2* kq_hi_h = tw_kq_hi + static_cast<int64_t>(b * HK + i_h) * N_col * 64;

        if (N_col <= 8) {
            // M_b <= 4: All 4 warps active! wid=0,2 split K for rows 0..15; wid=1,3 split K for rows 16..31 (4x faster!)
            const int r_off = (wid & 1) * 16;
            const int kt0   = (wid >> 1) * 4;
            float h_0 = 0.0f, h_1 = 0.0f, h_2 = 0.0f, h_3 = 0.0f;
            #pragma unroll 4
            for (int kt = kt0; kt < kt0 + 4; ++kt) {
                if (b_cl < 8) {
                    const int col = b_cl;
                    reinterpret_cast<uint4*>(sm_w[wid].B[b_cl])[b_dst_c4] =
                        (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                                      : make_uint4(0, 0, 0, 0);
                }
                __syncwarp();
                uint32_t ah0, ah1, ah2, ah3, bh0, bh1;
                eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].B[xb_r][xb_c]);
                eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_u.H[r_off + ld_r][kt * 8 + ld_c]);
                eng_mma_m16n8k16_f32_f16(h_0, h_1, h_2, h_3, ah0, ah1, ah2, ah3, bh0, bh1);
                __syncwarp();
            }
            __syncthreads();
            float* dst_r = &sm_w[wid >> 1].out[0][0];
            dst_r[(t4 * 2 + 0) * 32 + r_off + gid]     = h_0; dst_r[(t4 * 2 + 1) * 32 + r_off + gid]     = h_1;
            dst_r[(t4 * 2 + 0) * 32 + r_off + gid + 8] = h_2; dst_r[(t4 * 2 + 1) * 32 + r_off + gid + 8] = h_3;
            __syncthreads();
            // Sum kt=0..3 (sm_w[0].out) + kt=4..7 (sm_w[1].out) into sm_w[0].out
            sm_w[0].out[wid * 2 + 0][lane] += sm_w[1].out[wid * 2 + 0][lane];
            sm_w[0].out[wid * 2 + 1][lane] += sm_w[1].out[wid * 2 + 1][lane];
        } else if (N_col <= 16) {
            // M_b = 5..8: All 4 warps active! wid=0,1 handle col 0..7 (rows 0..15, 16..31); wid=2,3 handle col 8..15!
            const int col_base = (wid >> 1) * 8;
            const int r_off    = (wid & 1) * 16;
            float h_0 = 0.0f, h_1 = 0.0f, h_2 = 0.0f, h_3 = 0.0f;
            #pragma unroll 4
            for (int kt = 0; kt < 8; ++kt) {
                if (b_cl < 8) {
                    const int col = col_base + b_cl;
                    reinterpret_cast<uint4*>(sm_w[wid].B[b_cl])[b_dst_c4] =
                        (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                                      : make_uint4(0, 0, 0, 0);
                }
                __syncwarp();
                uint32_t ah0, ah1, ah2, ah3, bh0, bh1;
                eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].B[xb_r][xb_c]);
                eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_u.H[r_off + ld_r][kt * 8 + ld_c]);
                eng_mma_m16n8k16_f32_f16(h_0, h_1, h_2, h_3, ah0, ah1, ah2, ah3, bh0, bh1);
                __syncwarp();
            }
            __syncthreads();
            float* dst_r = &sm_w[wid >> 1].out[0][0];
            dst_r[(t4 * 2 + 0) * 32 + r_off + gid]     = h_0; dst_r[(t4 * 2 + 1) * 32 + r_off + gid]     = h_1;
            dst_r[(t4 * 2 + 0) * 32 + r_off + gid + 8] = h_2; dst_r[(t4 * 2 + 1) * 32 + r_off + gid + 8] = h_3;
        } else {
            const int col_base = wid * 8;
            if (col_base < N_col) {
                float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
                float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
                #pragma unroll 4
                for (int kt = 0; kt < 8; ++kt) {
                    if (b_cl < 8) {
                        const int col = col_base + b_cl;
                        reinterpret_cast<uint4*>(sm_w[wid].B[b_cl])[b_dst_c4] =
                            (col < N_col) ? reinterpret_cast<const uint4*>(kq_hi_h + static_cast<int64_t>(col) * 64 + kt * 8)[b_c4]
                                          : make_uint4(0, 0, 0, 0);
                    }
                    __syncwarp();
                    uint32_t ah0, ah1, ah2, ah3, bh0, bh1;
                    eng_ldmatrix_x2(bh0, bh1, &sm_w[wid].B[xb_r][xb_c]);
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_u.H[ld_r][kt * 8 + ld_c]);
                    eng_mma_m16n8k16_f32_f16(h0_0, h0_1, h0_2, h0_3, ah0, ah1, ah2, ah3, bh0, bh1);
                    eng_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_u.H[16 + ld_r][kt * 8 + ld_c]);
                    eng_mma_m16n8k16_f32_f16(h1_0, h1_1, h1_2, h1_3, ah0, ah1, ah2, ah3, bh0, bh1);
                    __syncwarp();
                }
                float* my_r = &sm_w[wid].out[0][0];
                my_r[(t4 * 2 + 0) * 32 + gid]      = h0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = h0_1;
                my_r[(t4 * 2 + 0) * 32 + gid + 8]  = h0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = h0_3;
                my_r[(t4 * 2 + 0) * 32 + 16 + gid] = h1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = h1_1;
                my_r[(t4 * 2 + 0) * 32 + 24 + gid] = h1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = h1_3;
            }
        }
    }
    __syncthreads();

    // Phase 3: Fused In-SMEM TreeWY Triangular Solve (reuses dead s_u.H SMEM, ZERO tw_ab!)
    if (tid < M_b) {
        const float el = tw_ell[static_cast<int64_t>(b * HV + i_hv) * M_b + tid];
        s_u.slv.ell[tid]     = el;
        s_u.slv.exp_ell[tid] = expf(el);
        s_u.slv.beta[tid]    = tw_beta[static_cast<int64_t>(b * HV + i_hv) * M_b + tid];
        s_u.slv.kq_self[tid] = tw_gkq[(static_cast<int64_t>(b * HK + i_h) * M_b + tid) * M_b + tid];
    }
    __syncthreads();

    if (tid < M_b) {
        const float ell_u = s_u.slv.ell[tid];
        const int64_t g_row = (static_cast<int64_t>(b * HK + i_h) * M_b + tid) * M_b;
        for (int a = 0; a < tid; ++a) {
            const float dec_ua = expf(ell_u - s_u.slv.ell[a]);
            s_u.slv.gkk[tid][a] = dec_ua * tw_gkk[g_row + a];
            s_u.slv.gkq[tid][a] = dec_ua * tw_gkq[g_row + a];
        }
    }
    __syncthreads();

    if (wid == 0) {
        const int d = v0 + lane; // 32 contiguous V-channels!
        const int tok_off = b * M_b;
        const int qkv_stride = (2 * HK + HV) * ENG_GDN_K;
        const int v_off_base = 2 * HK * ENG_GDN_K + i_hv * ENG_GDN_V + d;
        const __nv_bfloat16* qkv_b = qkv + static_cast<int64_t>(tok_off) * qkv_stride;
        const int64_t cur_buf = static_cast<int64_t>(slot) * 2ll + parity;
        __nv_bfloat16* cur_svtb = stash_vt_bf16_all
            ? (stash_vt_bf16_all + cur_buf * vt_buf_stride + static_cast<int64_t>(gdn_idx) * vt_layer_stride) : nullptr;
        const float rsc = s_row_sc[lane];

        #pragma unroll 1
        for (int u = 0; u < M_b; ++u) {
            const float e_u    = s_u.slv.exp_ell[u];
            const float beta_u = s_u.slv.beta[u];
            const float A_u    = sm_w[u >> 3].out[u & 7][lane] * rsc;
            const int col_b    = M_b + u;
            const float B_u    = sm_w[col_b >> 3].out[col_b & 7][lane] * rsc * scale_q;
            const float v_u    = __bfloat162float(qkv_b[static_cast<int64_t>(u) * qkv_stride + v_off_base]);
            float sum_hk = 0.0f, sum_hq = 0.0f;
            #pragma unroll 4
            for (int a = 0; a < u; ++a) {
                const float vta = s_u.slv.vt[a][lane];
                sum_hk = fmaf(s_u.slv.gkk[u][a], vta, sum_hk);
                sum_hq = fmaf(s_u.slv.gkq[u][a], vta, sum_hq);
            }
            const float vt_u = (v_u - fmaf(e_u, A_u, sum_hk)) * beta_u;
            s_u.slv.vt[u][lane] = vt_u;
            const float ov = fmaf(e_u, B_u, fmaf(s_u.slv.kq_self[u], vt_u, sum_hq));
            const __nv_bfloat16 ob = __float2bfloat16_rn(ov);
            const float of = __bfloat162float(ob);
            const int64_t glob_off = (static_cast<int64_t>(tok_off + u) * HV + i_hv) * ENG_GDN_V + d;
            const int64_t loc_off  = (static_cast<int64_t>(u) * HV + i_hv) * ENG_GDN_V + d;
            out[glob_off] = ob;
            if (cur_svtb) cur_svtb[loc_off] = __float2bfloat16_rn(vt_u);
            float sq = of * of;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((lane & 15) == 0) {
                sum_sq[(static_cast<int64_t>(tok_off + u) * HV + i_hv) * ENG_GDN_NV + (d >> 4)] = sq;
            }
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// ----------------------------------------------------------------------------
// 7. Increment C2: L2-Warm FP8-Input Fused HC Sigmoid + Mean + Had-64 + FP8 + Tap Capture
//    & L2-Resident FP8 W_inj + Activation!
//    - Eliminates 79x hn_buf [M, 8192] BF16 writes+reads AND 40x launch_had64_prerot!
//    - Uses hardware cuBLASLt FP8 TC for W_down & W_up (zero register spill!)
// ----------------------------------------------------------------------------

// Grid: (M), Block: 256 (8 warps x 4 Had-64 blocks = 2048 channels exact, ZERO SMEM!)
__global__ void __launch_bounds__(256, 4)
q4_hc_sigmoid_mean_had64_fp8in_k(
    const __nv_bfloat16* __restrict__ hc_up,      // [M, 8192] (L2-warm right after lt.run(w_up_fp8)!)
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192] (HALF bytes of hn_buf, L2-warm!)
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __half2* __restrict__ x_had_h2,               // nullable [M, 1024]
    float* __restrict__ x_had_sc,                 // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const int64_t hn_m = static_cast<int64_t>(m) * 8192;
    const int64_t x_m  = static_cast<int64_t>(m) * 2048;

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int blk64 = wid * 4 + q;
        const int ch0   = blk64 * 64 + lane;
        const int ch1   = ch0 + 32;

        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const int64_t off0 = hn_m + sb * 2048 + ch0;
            const int64_t off1 = hn_m + sb * 2048 + ch1;
            const float lg0 = __bfloat162float(hc_up[off0]);
            const float lg1 = __bfloat162float(hc_up[off1]);
            const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
            const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
            const float h0  = static_cast<float>(hn_fp8[off0]);
            const float h1  = static_cast<float>(hn_fp8[off1]);
            sum_a += __bfloat162float(__float2bfloat16_rn(sg0 * h0));
            sum_b += __bfloat162float(__float2bfloat16_rn(sg1 * h1));
        }

        const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
        const __nv_bfloat16 bf_b = __float2bfloat16_rn(sum_b * 0.25f);
        x_bf16[x_m + ch0] = bf_a;
        x_bf16[x_m + ch1] = bf_b;
        if (tap_feats && tap_idx >= 0) {
            const int64_t t_off = static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048;
            tap_feats[t_off + ch0] = bf_a;
            tap_feats[t_off + ch1] = bf_b;
        }
        float a = __bfloat162float(bf_a);
        float b = __bfloat162float(bf_b);
        if (x_fp8) {
            x_fp8[x_m + ch0] = eng_f32_to_fp8_clamp(a);
            x_fp8[x_m + ch1] = eng_f32_to_fp8_clamp(b);
        }
        if (x_h2) {
            float ac = fminf(fmaxf(a, -65000.0f), 65000.0f);
            float bc = fminf(fmaxf(b, -65000.0f), 65000.0f);
            float ap = __shfl_xor_sync(0xffffffffu, ac, 1);
            float bp = __shfl_xor_sync(0xffffffffu, bc, 1);
            if ((lane & 1) == 0) {
                const int64_t dst_m = static_cast<int64_t>(m) * 1024 + blk64 * 32;
                x_h2[dst_m + (lane >> 1)]      = __floats2half2_rn(ac, ap);
                x_h2[dst_m + 16 + (lane >> 1)] = __floats2half2_rn(bc, bp);
            }
        }
        if (x_had_h2) {
            qtip_had64_warp(a, b, lane);
            a = fminf(fmaxf(a, -65000.0f), 65000.0f);
            b = fminf(fmaxf(b, -65000.0f), 65000.0f);
            float ap = __shfl_xor_sync(0xffffffffu, a, 1);
            float bp = __shfl_xor_sync(0xffffffffu, b, 1);
            if ((lane & 1) == 0) {
                const int64_t dst_m = static_cast<int64_t>(m) * 1024 + blk64 * 32;
                x_had_h2[dst_m + (lane >> 1)]      = __floats2half2_rn(a, ap);
                x_had_h2[dst_m + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
            }
        }
    }
    if (tid == 0) {
        if (x_h2 && x_sc)         x_sc[m]     = 1.0f;
        if (x_had_h2 && x_had_sc) x_had_sc[m] = 1.0f;
    }
}

// Increment E4: Zero-Spill Single-Read Broadcast FP8 W_inj + Fused 2*sigmoid(v*0.25) Activation!
// Reads hn_fp8 [M, 8192] ONCE via uint2 (8 FP8/iter -> 0 spills, 4x less hn_fp8 traffic & 4x fewer FP8 casts!)
// Grid: (M), Block: 128
__global__ void __launch_bounds__(128, 6)
q4_hc_winj_fp8_act_k(
    const __nv_fp8_e4m3* __restrict__ hn_fp8, // [M, 8192]
    const __nv_bfloat16* __restrict__ w_inj,  // [4, 8192]
    __nv_bfloat16* __restrict__ hc_inj,       // [M, 4]
    int M
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    if (m >= M) return;

    const uint2* x8 = reinterpret_cast<const uint2*>(hn_fp8 + static_cast<int64_t>(m) * 8192);
    const uint4* w0 = reinterpret_cast<const uint4*>(w_inj + 0ll * 8192);
    const uint4* w1 = reinterpret_cast<const uint4*>(w_inj + 1ll * 8192);
    const uint4* w2 = reinterpret_cast<const uint4*>(w_inj + 2ll * 8192);
    const uint4* w3 = reinterpret_cast<const uint4*>(w_inj + 3ll * 8192);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 128) {
        const uint2 xv = x8[i];
        const __nv_fp8_e4m3* xf = reinterpret_cast<const __nv_fp8_e4m3*>(&xv);
        const float f0 = static_cast<float>(xf[0]), f1 = static_cast<float>(xf[1]);
        const float f2 = static_cast<float>(xf[2]), f3 = static_cast<float>(xf[3]);
        const float f4 = static_cast<float>(xf[4]), f5 = static_cast<float>(xf[5]);
        const float f6 = static_cast<float>(xf[6]), f7 = static_cast<float>(xf[7]);

        auto dot8 = [&](const uint4* wp, float& acc) {
            const uint4 wv = wp[i];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 t;
            t = __bfloat1622float2(wb[0]); acc = fmaf(f0, t.x, fmaf(f1, t.y, acc));
            t = __bfloat1622float2(wb[1]); acc = fmaf(f2, t.x, fmaf(f3, t.y, acc));
            t = __bfloat1622float2(wb[2]); acc = fmaf(f4, t.x, fmaf(f5, t.y, acc));
            t = __bfloat1622float2(wb[3]); acc = fmaf(f6, t.x, fmaf(f7, t.y, acc));
        };
        dot8(w0, a0);
        dot8(w1, a1);
        dot8(w2, a2);
        dot8(w3, a3);
    }

    a0 = eng_warp_sum(a0);
    a1 = eng_warp_sum(a1);
    a2 = eng_warp_sum(a2);
    a3 = eng_warp_sum(a3);
    __shared__ float sw[4][4];
    if (lane == 0) {
        sw[0][wid] = a0; sw[1][wid] = a1; sw[2][wid] = a2; sw[3][wid] = a3;
    }
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
        hc_inj[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

// ----------------------------------------------------------------------------
// Wave A2: Fused Blackwell FP8 TC W_down [256, 8192] + SiLU(u / 4) -> hc_low_fp8 [M, 256]!
//   - Replaces cuBLASLt w_down_fp8 + q4_hc_down_silu_k (eliminates 648 launches/4K & hc_low BF16 round-trip!)
//   - Grid: dim3(8, (M + 31) / 32), Block: 128 (2 channel-warps x 2 token-warps = 32 ch x 32 tok/CTA!)
//   - 8.0 KB XOR-swizzled SMEM, 6 CTAs/SM, 0 bank conflicts, 100% bit-exact BF16 rounding match!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
q4_hc_wdown_silu_fp8_tc_k(
    const __nv_fp8_e4m3* __restrict__ w_down_fp8, // [256, 8192] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_fp8_e4m3* __restrict__ hc_low_fp8,       // [M, 256]    row-major FP8 E4M3
    float ws_down,
    int M
) {
    const int blk32 = blockIdx.x; // 0..7 (32 channels per CTA -> 256 channels)
    const int m0    = blockIdx.y * 32;
    const int m_cnt = min(32, M - m0);
    if (m_cnt <= 0) return;

    const int tid   = threadIdx.x; // 0..127
    const int wid   = tid >> 5;    // 0..3
    const int lane  = tid & 31;
    const int w_ch  = wid >> 1;    // 0..1 (16 channels per channel-warp)
    const int w_tok = wid & 1;     // 0..1 (16 tokens per token-warp)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    __shared__ alignas(16) union {
        uint4 X[32][8];            // 4,096 B: [32 tokens, 128 FP8] XOR-swizzled c ^ (r & 7)
        __nv_fp8_e4m3 out[32][32]; // 1,024 B: coalesced [32 tokens, 32 channels] output staging
    } s_x;
    __shared__ alignas(16) uint4 s_W[2][16][8]; // 4,096 B: [2 ch-warps, 16 ch, 128 FP8] XOR-swizzled c ^ (r & 7)

    const uint4* X_u4 = reinterpret_cast<const uint4*>(hn_fp8);
    const uint4* W_u4 = reinterpret_cast<const uint4*>(w_down_fp8);

    const int ld_r = lane & 15;
    const int ld_h = (lane >> 4) & 1;
    const int xb_r = lane & 7;
    const int xb_h = (lane >> 3) & 1;
    const int m_w0 = w_tok * 16;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;

    #pragma unroll 1
    for (int k128 = 0; k128 < 64; ++k128) {
        const int k_u4_off = k128 * 8;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + tid;
            const int r   = idx >> 3; // 0..31
            const int c   = idx & 7;  // 0..7
            const int mg  = m0 + r;
            s_x.X[r][c ^ (r & 7)] = (mg < M)
                ? eng_ld_ca_u4(X_u4 + static_cast<int64_t>(mg) * 512 + k_u4_off + c)
                : make_uint4(0, 0, 0, 0);
            const int wg = blk32 * 32 + r;
            s_W[r >> 4][r & 15][c ^ (r & 7)] =
                eng_ld_ca_u4(W_u4 + static_cast<int64_t>(wg) * 512 + k_u4_off + c);
        }
        __syncthreads();

        if (m_w0 < m_cnt) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[w_ch][ld_r][(ks * 2 + ld_h) ^ (ld_r & 7)]);
                const int x_csw = (ks * 2 + xb_h) ^ xb_r;
                eng_ldmatrix_x2(b0, b1, &s_x.X[m_w0 + xb_r][x_csw]);
                eng_mma_m16n8k32_f32_e4m3(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if (m_w0 + 8 < m_cnt) {
                    eng_ldmatrix_x2(b0, b1, &s_x.X[m_w0 + 8 + xb_r][x_csw]);
                    eng_mma_m16n8k32_f32_e4m3(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    auto act_fp8 = [&](float acc) -> __nv_fp8_e4m3 {
        const float v = __bfloat162float(__float2bfloat16_rn(acc * ws_down));
        const float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(eng_silu(v_div4));
        return eng_f32_to_fp8_clamp(__bfloat162float(y_bf));
    };

    const int ch0 = w_ch * 16 + gid;
    const int ch1 = ch0 + 8;
    if (m_w0 < m_cnt) {
        const int me0 = m_w0 + t4 * 2;
        s_x.out[me0][ch0]     = act_fp8(c0_0);
        s_x.out[me0 + 1][ch0] = act_fp8(c0_1);
        s_x.out[me0][ch1]     = act_fp8(c0_2);
        s_x.out[me0 + 1][ch1] = act_fp8(c0_3);
        if (m_w0 + 8 < m_cnt) {
            const int me1 = m_w0 + 8 + t4 * 2;
            s_x.out[me1][ch0]     = act_fp8(c1_0);
            s_x.out[me1 + 1][ch0] = act_fp8(c1_1);
            s_x.out[me1][ch1]     = act_fp8(c1_2);
            s_x.out[me1 + 1][ch1] = act_fp8(c1_3);
        }
    }
    __syncthreads();

    // Coalesced 64-bit stores: 128 threads -> 32 rows x 4 uint2 (32 FP8 bytes/row)
    const int out_r  = tid >> 2; // 0..31
    const int out_c2 = tid & 3;  // 0..3 (8B chunk)
    if (out_r < m_cnt) {
        reinterpret_cast<uint2*>(hc_low_fp8 + static_cast<int64_t>(m0 + out_r) * 256 + blk32 * 32)[out_c2] =
            reinterpret_cast<const uint2*>(s_x.out[out_r])[out_c2];
    }
}

// ----------------------------------------------------------------------------
// 8. Increment E2: Fused Blackwell FP8 TC W_up [8192, 256] + Sigmoid + Mean + Had-64/FP8/Tap!
//    - Eliminates 100% of hc_up [M, 8192] BF16 DRAM write+read (0.68-1.02 GB/step across 81x HC!)
//    - Keeps hn_fp8 [M, 8192] 100% L2-resident across combine_norm -> w_inj -> w_down -> w_up!
//    - Grid: dim3((M + 31) / 32, 32) -> all M-tiles for blk64 share W_up_fp8 (64 KB) in L2!
//    - Block: 128 (4 warps x 16 channels = 1 exact Had-64 block), 10 KB SMEM, 0 spills!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
q4_hc_wup_sigmoid_mean_had64_fp8_tc_k(
    const __nv_fp8_e4m3* __restrict__ w_up_fp8,   // [8192, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // [M, 256]    row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __half2* __restrict__ x_had_h2,               // nullable [M, 1024]
    float* __restrict__ x_had_sc,                 // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0
) {
    // Swapped L2-resident grid: dim3(32, (M + 31) / 32) -> all 32 blk64 CTAs for m0..m0+31 run concurrently!
    // Working set = 2.00 MiB W_up_fp8 (100% L2-pinned!) + 0.25 MiB hn_fp8[m0..m0+31] (eliminates 33.5 MiB > 24 MiB cyclic LRU thrash!)
    const int blk64 = blockIdx.x; // 0..31 (one exact Had-64 block)
    const int m0    = blockIdx.y * 32;
    const int m_cnt = min(32, M - m0);
    if (m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (16 channels per warp)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int ch_base = blk64 * 64 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[32][16];    // 8,192 B: [32 tokens, 256 FP8] XOR-swizzled: X[r][c ^ (r & 7)]
        float out[32][64];  // 8,192 B: coalesced epilogue + Had-64 staging!
    } s_main;

    __shared__ alignas(16) union {
        uint4 W[4][16][2];          // 2,048 B: [4 warps, 16 ch, 32 FP8] XOR-swizzled: W[wid][r][c ^ ((r>>2)&1)]
        __nv_fp8_e4m3 HN[32][64];   // 2,048 B: coalesced [32 tokens, 64 ch] hn_fp8 staging!
    } s_aux;

    // 1. Coalesced 128-bit load of hc_low_fp8 [m0..m0+31, 0..255] into s_main.X (4 uint4/thread!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 128 + tid;
        const int r   = idx >> 4; // 0..31
        const int c   = idx & 15; // 0..15
        const int m_g = m0 + r;
        const uint4 xv = (m_g < M)
            ? reinterpret_cast<const uint4*>(hc_low_fp8 + static_cast<int64_t>(m_g) * 256)[c]
            : make_uint4(0, 0, 0, 0);
        s_main.X[r][c ^ (r & 7)] = xv;
    }
    __syncthreads();

    // Running sum across sb=0..3 for 4 token-tiles x 4 MMA outputs (16 regs/lane)
    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
    float s2_0 = 0.0f, s2_1 = 0.0f, s2_2 = 0.0f, s2_3 = 0.0f;
    float s3_0 = 0.0f, s3_1 = 0.0f, s3_2 = 0.0f, s3_3 = 0.0f;

    const uint4* W_u4 = reinterpret_cast<const uint4*>(w_up_fp8);
    const int wr = lane >> 1;            // 0..15 (channel within warp)
    const int wc = lane & 1;             // 0..1  (16B half of 32B K-slice)
    const int wc_sw = wc ^ ((wr >> 2) & 1);
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_h = (lane >> 3) & 1;

    const int hn_r  = tid >> 2;          // 0..31 (token offset for coalesced 128b hn_fp8 load)
    const int hn_c4 = tid & 3;           // 0..3  (16B chunk in 64B blk64 slice)
    const int hn_mg = m0 + hn_r;

    const int r_out0 = wid * 16 + gid;
    const int r_out1 = wid * 16 + gid + 8;

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const uint4* W_sb = W_u4 + static_cast<int64_t>(sb * 2048 + ch_base + wr) * 16;
        uint4 pref_w = eng_ld_ca_u4(W_sb + wc);

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float c2_0 = 0.0f, c2_1 = 0.0f, c2_2 = 0.0f, c2_3 = 0.0f;
        float c3_0 = 0.0f, c3_1 = 0.0f, c3_2 = 0.0f, c3_3 = 0.0f;

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {
            s_aux.W[wid][wr][wc_sw] = pref_w;
            if (kt + 1 < 8) {
                pref_w = eng_ld_ca_u4(W_sb + (kt + 1) * 2 + wc);
            }
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_aux.W[wid][ld_r][ld_c]);
            const int x_csw = (kt * 2 + xb_h) ^ xb_r;

            eng_ldmatrix_x2(b0, b1, &s_main.X[xb_r][x_csw]);
            eng_mma_m16n8k32_f32_e4m3(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);

            if (m_cnt > 8) {
                eng_ldmatrix_x2(b0, b1, &s_main.X[8 + xb_r][x_csw]);
                eng_mma_m16n8k32_f32_e4m3(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            }
            if (m_cnt > 16) {
                eng_ldmatrix_x2(b0, b1, &s_main.X[16 + xb_r][x_csw]);
                eng_mma_m16n8k32_f32_e4m3(c2_0, c2_1, c2_2, c2_3, a0, a1, a2, a3, b0, b1);
            }
            if (m_cnt > 24) {
                eng_ldmatrix_x2(b0, b1, &s_main.X[24 + xb_r][x_csw]);
                eng_mma_m16n8k32_f32_e4m3(c3_0, c3_1, c3_2, c3_3, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }

        // Reuse s_aux as coalesced [32, 64] hn_fp8 tile (1 LDG.128 per thread!)
        __syncthreads();
        reinterpret_cast<uint4*>(s_aux.HN[hn_r])[hn_c4] = (hn_mg < M)
            ? reinterpret_cast<const uint4*>(hn_fp8 + static_cast<int64_t>(hn_mg) * 8192 + sb * 2048 + blk64 * 64)[hn_c4]
            : make_uint4(0, 0, 0, 0);
        __syncthreads();

        auto acc_tile = [&](int m_base,
                            float d0, float d1, float d2, float d3,
                            float& o0, float& o1, float& o2, float& o3) {
            const int me = m_base + t4 * 2;
            const int mo = me + 1;
            const float lg0 = __bfloat162float(__float2bfloat16_rn(d0 * ws_up));
            const float lg1 = __bfloat162float(__float2bfloat16_rn(d1 * ws_up));
            const float lg2 = __bfloat162float(__float2bfloat16_rn(d2 * ws_up));
            const float lg3 = __bfloat162float(__float2bfloat16_rn(d3 * ws_up));
            const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
            const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
            const float sg2 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg2)));
            const float sg3 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg3)));
            o0 += __bfloat162float(__float2bfloat16_rn(sg0 * static_cast<float>(s_aux.HN[me][r_out0])));
            o1 += __bfloat162float(__float2bfloat16_rn(sg1 * static_cast<float>(s_aux.HN[mo][r_out0])));
            o2 += __bfloat162float(__float2bfloat16_rn(sg2 * static_cast<float>(s_aux.HN[me][r_out1])));
            o3 += __bfloat162float(__float2bfloat16_rn(sg3 * static_cast<float>(s_aux.HN[mo][r_out1])));
        };

        acc_tile(0,  c0_0, c0_1, c0_2, c0_3, s0_0, s0_1, s0_2, s0_3);
        if (m_cnt > 8)  acc_tile(8,  c1_0, c1_1, c1_2, c1_3, s1_0, s1_1, s1_2, s1_3);
        if (m_cnt > 16) acc_tile(16, c2_0, c2_1, c2_2, c2_3, s2_0, s2_1, s2_2, s2_3);
        if (m_cnt > 24) acc_tile(24, c3_0, c3_1, c3_2, c3_3, s3_0, s3_1, s3_2, s3_3);
        __syncthreads();
    }

    // 2. Stage mean * 0.25f into reused s_main.out[32][64] for 100% coalesced writes + Had-64!
    auto store_tile = [&](int m_base, float o0, float o1, float o2, float o3) {
        const int me = m_base + t4 * 2;
        const int mo = me + 1;
        s_main.out[me][r_out0] = __bfloat162float(__float2bfloat16_rn(o0 * 0.25f));
        s_main.out[mo][r_out0] = __bfloat162float(__float2bfloat16_rn(o1 * 0.25f));
        s_main.out[me][r_out1] = __bfloat162float(__float2bfloat16_rn(o2 * 0.25f));
        s_main.out[mo][r_out1] = __bfloat162float(__float2bfloat16_rn(o3 * 0.25f));
    };
    store_tile(0, s0_0, s0_1, s0_2, s0_3);
    if (m_cnt > 8)  store_tile(8,  s1_0, s1_1, s1_2, s1_3);
    if (m_cnt > 16) store_tile(16, s2_0, s2_1, s2_2, s2_3);
    if (m_cnt > 24) store_tile(24, s3_0, s3_1, s3_2, s3_3);
    __syncthreads();

    // 3. Coalesced 64-channel epilogue (1 warp = 1 row at a time, 8 rows/warp!) + In-register Had-64!
    const int ch0 = blk64 * 64 + lane;
    const int ch1 = ch0 + 32;
    for (int m_loc = wid; m_loc < m_cnt; m_loc += 4) {
        const int m_g = m0 + m_loc;
        float a = s_main.out[m_loc][lane];
        float b = s_main.out[m_loc][32 + lane];
        const __nv_bfloat16 bf_a = __float2bfloat16_rn(a);
        const __nv_bfloat16 bf_b = __float2bfloat16_rn(b);
        const int64_t x_m = static_cast<int64_t>(m_g) * 2048;
        x_bf16[x_m + ch0] = bf_a;
        x_bf16[x_m + ch1] = bf_b;
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048;
            tap_feats[t_off + ch0] = bf_a;
            tap_feats[t_off + ch1] = bf_b;
        }
        if (x_fp8) {
            x_fp8[x_m + ch0] = eng_f32_to_fp8_clamp(a);
            x_fp8[x_m + ch1] = eng_f32_to_fp8_clamp(b);
        }
        if (x_had_h2) {
            qtip_had64_warp(a, b, lane);
            a = fminf(fmaxf(a, -65000.0f), 65000.0f);
            b = fminf(fmaxf(b, -65000.0f), 65000.0f);
            const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
            const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
            if ((lane & 1) == 0) {
                const int64_t dst_m = static_cast<int64_t>(m_g) * 1024 + blk64 * 32;
                x_had_h2[dst_m + (lane >> 1)]      = __floats2half2_rn(a, ap);
                x_had_h2[dst_m + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
            }
        }
    }
    if (blk64 == 0 && x_had_h2 && x_had_sc && tid < m_cnt) {
        x_had_sc[m0 + tid] = 1.0f;
    }
}

// ----------------------------------------------------------------------------
// Wave A.2: Large-M Prefill 64-Token x 128-Channel Fused Blackwell FP8 TC W_up + cp.async HN + Vectorized Stores!
//   - Cuts W_up_fp8 L2->SMEM reloads in HALF (10.24 GiB saved across 80 HC blocks at M=4096)
//   - Overlaps hn_fp8 [64, 128] L2/DRAM loads via cp.async.cg.16 behind 64 FP8 Tensor Core MMAs!
//   - Replaces 1-byte/2-byte scalar stores with 0-bank-conflict [64][132] SMEM -> 64-bit/32-bit coalesced vector stores!
//   - Grid: dim3(16, (M + 63) / 64), Block: 256 (8 warps x 16 channels = 128 channels/CTA), 46 KB SMEM (2 CTAs/SM, Carveout=100)!
// ----------------------------------------------------------------------------
template <bool EMIT_NVFP4_SWZ>
__global__ void __launch_bounds__(256, 2)
q4_hc_wup_pf64_128ch_fp8_tc_k(
    const __nv_fp8_e4m3* __restrict__ w_up_fp8,   // [8192, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // nullable [M, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr, // optional fused F.silu(u * 0.25f) -> FP8!
    uint8_t* __restrict__ nvfp4_q = nullptr,      // SQUAD-26 WIN 3: prepacked E2M1 [MP, 1024]
    uint8_t* __restrict__ nvfp4_s = nullptr,      // swizzled UE4M3 block-16 scales [MP, 512]
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,      // SQUAD-33: fused native mxf4 E2M1 [MP, 256]
    uint32_t* __restrict__ mxf4_s = nullptr,      // SQUAD-33: packed UE4M3 block-16 scales [MP, 32]
    float* __restrict__ mxf4_sc = nullptr,         // SQUAD-33: per-row token scale
    float mxf4_tok = 1.0f                          // SQUAD-33: fixed safe token scale
) {
    const int blk128 = blockIdx.x; // 0..15 (128 contiguous output channels)
    const int m0     = blockIdx.y * 64;
    const int m_cnt  = min(64, M - m0);
    if (m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (16 channels per warp = 128 channels/CTA)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int ch_base = blk128 * 128 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[64][16];             // 16,384 B: [64 tokens, 256 FP8] XOR-swizzled: X[r][c ^ (r & 7)]
        __nv_bfloat16 out[64][136];  // 17,408 B: 0-bank-conflict BF16 epilogue (136*2=272B = 68 banks == 4 mod 32)!
    } s_main;
    __shared__ alignas(16) uint4         s_W[8][16][2];      //  4,096 B: [8 warps, 16 ch, 32 FP8]
    __shared__ alignas(16) __nv_fp8_e4m3 s_HN[2][64][144];   // 18,432 B: double-buffered 36-bank stride (39.0 KiB total SMEM -> 2 CTAs/SM, 4 barriers instead of 7!)

    // 1. Coalesced 128-bit load of hc_low_fp8 OR fused F.silu(hc_low_bf16 * 0.25f) -> s_main.X!
    if (hc_low_bf16 != nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int r   = idx >> 4; // 0..63
            const int c   = idx & 15; // 0..15 (16 FP8s = 16 BF16s = 2 uint4s!)
            const int m_g = m0 + r;
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (m_g < M) {
                const uint4* src = reinterpret_cast<const uint4*>(hc_low_bf16 + static_cast<int64_t>(m_g) * 256) + c * 2;
                const uint4 u0 = src[0], u1 = src[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(&xv);
                auto silu_div4_fp8 = [&](float v) -> __nv_fp8_e4m3 {
                    const float vd = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
                    const __nv_bfloat16 yb = __float2bfloat16_rn(eng_silu(vd));
                    return eng_f32_to_fp8_clamp(__bfloat162float(yb));
                };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f0 = __bfloat1622float2(b0[k]);
                    const float2 f1 = __bfloat1622float2(b1[k]);
                    dst[2 * k]         = silu_div4_fp8(f0.x);
                    dst[2 * k + 1]     = silu_div4_fp8(f0.y);
                    dst[8 + 2 * k]     = silu_div4_fp8(f1.x);
                    dst[8 + 2 * k + 1] = silu_div4_fp8(f1.y);
                }
            }
            s_main.X[r][c ^ (r & 7)] = xv;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int r   = idx >> 4; // 0..63
            const int c   = idx & 15; // 0..15
            const int m_g = m0 + r;
            const uint4 xv = (m_g < M)
                ? reinterpret_cast<const uint4*>(hc_low_fp8 + static_cast<int64_t>(m_g) * 256)[c]
                : make_uint4(0, 0, 0, 0);
            s_main.X[r][c ^ (r & 7)] = xv;
        }
    }
    __syncthreads();

    float s_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        s_acc[mt][0] = s_acc[mt][1] = s_acc[mt][2] = s_acc[mt][3] = 0.0f;
    }

    const uint4* W_u4 = reinterpret_cast<const uint4*>(w_up_fp8);
    const int wr    = lane >> 1;            // 0..15
    const int wc    = lane & 1;             // 0..1
    const int wc_sw = wc ^ ((wr >> 2) & 1);
    const int ld_r  = lane & 15;
    const int ld_c  = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r  = lane & 7;
    const int xb_h  = (lane >> 3) & 1;
    const int r_out0 = wid * 16 + gid;
    const int r_out1 = wid * 16 + gid + 8;

    auto issue_cp_hn = [&](int slot, int sb_idx) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int idx  = g * 256 + tid;
            const int hn_r = idx >> 3; // 0..63
            const int hn_c = idx & 7;  // 0..7 (8 x 16B = 128B!)
            const bool ok  = (hn_r < m_cnt);
            const uint4* src = reinterpret_cast<const uint4*>(
                hn_fp8 + static_cast<int64_t>(m0 + (ok ? hn_r : 0)) * 8192 + sb_idx * 2048 + blk128 * 128) + hn_c;
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_HN[slot][hn_r])[hn_c], src, ok);
        }
        eng_cp_async_commit();
    };

    issue_cp_hn(0, 0);

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;
        const uint4* W_sb = W_u4 + static_cast<int64_t>(sb * 2048 + ch_base + wr) * 16;
        uint4 pref_w = eng_ld_ca_u4(W_sb + wc);

        float c_acc[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            c_acc[mt][0] = c_acc[mt][1] = c_acc[mt][2] = c_acc[mt][3] = 0.0f;
        }

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {
            s_W[wid][wr][wc_sw] = pref_w;
            if (kt + 1 < 8) {
                pref_w = eng_ld_ca_u4(W_sb + (kt + 1) * 2 + wc);
            }
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            const int x_csw = (kt * 2 + xb_h) ^ xb_r;

            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                if (mt == 0 || mt * 8 < m_cnt) {
                    eng_ldmatrix_x2(b0, b1, &s_main.X[mt * 8 + xb_r][x_csw]);
                    eng_mma_m16n8k32_f32_e4m3(c_acc[mt][0], c_acc[mt][1], c_acc[mt][2], c_acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncwarp();
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (sb + 1 < 4) {
            // Alternate slot is now guaranteed free (prior sb-1 reads retired at __syncthreads() above);
            // overlaps sb+1's 8 KiB hn_fp8 load across BOTH sb's 32 sigmoids AND sb+1's 64 TC MMAs!
            issue_cp_hn(cur_slot ^ 1, sb + 1);
        }

        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt == 0 || mt * 8 < m_cnt) {
                const int me = mt * 8 + t4 * 2;
                const int mo = me + 1;
                const float lg0 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][0] * ws_up));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][1] * ws_up));
                const float lg2 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][2] * ws_up));
                const float lg3 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][3] * ws_up));
                const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                const float sg2 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg2)));
                const float sg3 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg3)));
                s_acc[mt][0] += __bfloat162float(__float2bfloat16_rn(sg0 * static_cast<float>(s_HN[cur_slot][me][r_out0])));
                s_acc[mt][1] += __bfloat162float(__float2bfloat16_rn(sg1 * static_cast<float>(s_HN[cur_slot][mo][r_out0])));
                s_acc[mt][2] += __bfloat162float(__float2bfloat16_rn(sg2 * static_cast<float>(s_HN[cur_slot][me][r_out1])));
                s_acc[mt][3] += __bfloat162float(__float2bfloat16_rn(sg3 * static_cast<float>(s_HN[cur_slot][mo][r_out1])));
            }
        }
    }
    __syncthreads();

    // 2. Stage mean * 0.25f directly as BF16 into 0-bank-conflict s_main.out[64][136]!
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (mt == 0 || mt * 8 < m_cnt) {
            const int me = mt * 8 + t4 * 2;
            const int mo = me + 1;
            s_main.out[me][r_out0] = __float2bfloat16_rn(s_acc[mt][0] * 0.25f);
            s_main.out[mo][r_out0] = __float2bfloat16_rn(s_acc[mt][1] * 0.25f);
            s_main.out[me][r_out1] = __float2bfloat16_rn(s_acc[mt][2] * 0.25f);
            s_main.out[mo][r_out1] = __float2bfloat16_rn(s_acc[mt][3] * 0.25f);
        }
    }
    __syncthreads();

    // 3. Coalesced 128-channel vectorized epilogue (each lane writes 4 contiguous channels = 8B BF16 + 4B FP8!)
    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = wid; m_loc < m_cnt; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(s_main.out[m_loc])[lane];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) {
            *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        }
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            uint32_t fp8_u32;
            __nv_fp8_e4m3* p8 = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_u32);
            p8[0] = eng_f32_to_fp8_clamp(f0.x);
            p8[1] = eng_f32_to_fp8_clamp(f0.y);
            p8[2] = eng_f32_to_fp8_clamp(f1.x);
            p8[3] = eng_f32_to_fp8_clamp(f1.y);
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
        }
        if constexpr (EMIT_NVFP4_SWZ) {
            // SQUAD-26 WIN 3: fused VEC16_UE4M3 NVFP4 activation pack.  4 adjacent
            // lanes (lane & 3) own 16 contiguous channels -> one UE4M3 block.
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int grp = blk128 * 8 + (lane >> 2);
            const int row = nvfp4_row_base + m_g;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
            }
            const uint16_t pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
            *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

// W4 bins finite floats by strict '<' comparisons (ties go away from zero).
// All seven midpoints have zero low bit. Setting that bit moves a tie up,
// never moves the immediately smaller float, and preserves every other bin.
// Canonicalize signed zero before packing, preserving negative nonzero underflow.
__device__ __forceinline__ float astra8_away(float v) {
    return __uint_as_float(v == 0.0f ? 0u : (__float_as_uint(v) | 1u));
}
__device__ __forceinline__ unsigned astra8_pair(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned x;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(x) : "f"(astra8_away(a)), "f"(astra8_away(b)));
    return x;
#else
    return q4_nvfp4_e2m1(a) | (q4_nvfp4_e2m1(b) << 4);
#endif
}

template <bool EMIT_NVFP4_SWZ, int ASTRA = 0>
__global__ void __launch_bounds__(256, 2)
q4_w5_hc_wup_k(
    const uint4* __restrict__ W_u4, // [512,8,32] A fragments
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // nullable [M, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    uint8_t* __restrict__ nvfp4_q = nullptr,      // SQUAD-26 WIN 3: prepacked E2M1 [MP, 1024]
    uint8_t* __restrict__ nvfp4_s = nullptr,      // swizzled UE4M3 block-16 scales [MP, 512]
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,      // SQUAD-33: fused native mxf4 E2M1 [MP, 256]
    uint32_t* __restrict__ mxf4_s = nullptr,      // SQUAD-33: packed UE4M3 block-16 scales [MP, 32]
    float* __restrict__ mxf4_sc = nullptr,         // SQUAD-33: per-row token scale
    float mxf4_tok = 1.0f,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr                          // SQUAD-33: fixed safe token scale
) {
    const int blk128 = blockIdx.x; // 0..15 (128 contiguous output channels)
    const int m0     = blockIdx.y * 64;
    constexpr int m_cnt = 64;
    if (m0+64 > M) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (16 channels per warp = 128 channels/CTA)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int ch_base = blk128 * 128 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[64][16];             // 16,384 B: [64 tokens, 256 FP8] XOR-swizzled: X[r][c ^ (r & 7)]
        __nv_bfloat16 out[64][136];  // 17,408 B: 0-bank-conflict BF16 epilogue (136*2=272B = 68 banks == 4 mod 32)!
    } s_main;
    __shared__ alignas(16) __nv_fp8_e4m3 s_HN[2][64][144];   // 18,432 B: double-buffered 36-bank stride (39.0 KiB total SMEM -> 2 CTAs/SM, 4 barriers instead of 7!)



    if constexpr (ASTRA == 2) {
        // One 16-byte load per lane, no strided uint4 pairs. Store eight FP8s
        // in the exact XOR layout used by the packed FP8 input path.
        #pragma unroll 2
        for (int i=0; i<8; ++i) {
            const int r = 8*i + (tid >> 5), c = lane >> 1;
            const uint4 v = reinterpret_cast<const uint4*>(hc_low_bf16 + (m0+r)*256)[lane];
            uint2 packed;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const auto x = reinterpret_cast<const __nv_bfloat162*>(&v)[j];
                const auto d = __bfloat1622float2(__hmul2(x, __float2bfloat162_rn(0.25f)));
                const auto z = __floats2bfloat162_rn(eng_silu(d.x), eng_silu(d.y));
                const float2 f = __bfloat1622float2(z);
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x,-448.f),448.f),
                                                     fminf(fmaxf(f.y,-448.f),448.f)));
                reinterpret_cast<uint16_t*>(&packed)[j] = q.__x;
            }
            reinterpret_cast<uint2*>(&s_main.X[r][c ^ (r & 7)])[lane & 1] = packed;
        }
    } else {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const int r = (i*256 + tid) >> 4, c = tid & 15;
            eng_cp_async_cg_16(&s_main.X[r][c ^ (r & 7)],
                reinterpret_cast<const uint4*>(hc_low_fp8 + (m0+r)*256)+c, true);
        }
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
    }
    __syncthreads();

    float s_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        s_acc[mt][0] = s_acc[mt][1] = s_acc[mt][2] = s_acc[mt][3] = 0.0f;
    }

    const int xb_r  = lane & 7;
    const int xb_h  = (lane >> 3) & 1;
    const int r_out0 = wid * 16 + gid;
    const int r_out1 = wid * 16 + gid + 8;

    auto issue_cp_hn = [&](int slot, int sb_idx) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int idx  = g * 256 + tid;
            const int hn_r = idx >> 3; // 0..63
            const int hn_c = idx & 7;  // 0..7 (8 x 16B = 128B!)
            const bool ok  = (hn_r < m_cnt);
            const uint4* src = reinterpret_cast<const uint4*>(
                hn_fp8 + static_cast<int64_t>(m0 + (ok ? hn_r : 0)) * 8192 + sb_idx * 2048 + blk128 * 128) + hn_c;
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_HN[slot][hn_r])[hn_c], src, ok);
        }
        eng_cp_async_commit();
    };

    issue_cp_hn(0, 0);

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;

        const uint4* W_sb = W_u4 + ((sb*2048 + ch_base) >> 4)*256 + lane;
        uint4 pref_w = eng_ld_ca_u4(W_sb);
        float c_acc[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            c_acc[mt][0] = c_acc[mt][1] = c_acc[mt][2] = c_acc[mt][3] = 0.0f;
        }

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {

            const uint32_t a0 = pref_w.x, a1 = pref_w.y, a2 = pref_w.z, a3 = pref_w.w;
            if (kt + 1 < 8) pref_w = eng_ld_ca_u4(W_sb + (kt+1)*32);

            if constexpr (ASTRA != 0) {
                // Exchange the A/B operands. Same ordered K32 products, but
                // ldmatrix.x4 feeds two MMAs and HN arrives in FP8 pairs.
                const int xr = lane & 15;
                const int xc = (kt*2 + (lane >> 4)) ^ (xr & 7);
                #pragma unroll
                for (int j=0;j<4;++j) {
                    uint32_t x0,x1,x2,x3;
                    eng_ldmatrix_x4(x0,x1,x2,x3,&s_main.X[16*j+xr][xc]);
                    auto& lo = c_acc[2*j];
                    auto& hi = c_acc[2*j+1];
                    eng_mma_m16n8k32_f32_e4m3(lo[0],lo[1],lo[2],lo[3],x0,x1,x2,x3,a0,a2);
                    eng_mma_m16n8k32_f32_e4m3(hi[0],hi[1],hi[2],hi[3],x0,x1,x2,x3,a1,a3);
                }
            } else {
                uint32_t b0, b1;
                const int x_csw = (kt * 2 + xb_h) ^ xb_r;

                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    if (mt == 0 || mt * 8 < m_cnt) {
                        eng_ldmatrix_x2(b0, b1, &s_main.X[mt * 8 + xb_r][x_csw]);
                        eng_mma_m16n8k32_f32_e4m3(c_acc[mt][0], c_acc[mt][1], c_acc[mt][2], c_acc[mt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (sb + 1 < 4) {
            // Alternate slot is now guaranteed free (prior sb-1 reads retired at __syncthreads() above);
            // overlaps sb+1's 8 KiB hn_fp8 load across BOTH sb's 32 sigmoids AND sb+1's 64 TC MMAs!
            issue_cp_hn(cur_slot ^ 1, sb + 1);
        }


        if constexpr (ASTRA != 0) {
            #pragma unroll
            for (int mt=0;mt<8;++mt) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    const int r = (mt>>1)*16 + gid + j*8;
                    const int c = wid*16 + (mt&1)*8 + t4*2;
                    const auto hn = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(&s_HN[cur_slot][r][c]));
                    const auto logit = __bfloat1622float2(__floats2bfloat162_rn(
                        c_acc[mt][2*j]*ws_up, c_acc[mt][2*j+1]*ws_up));
                    const auto gate = __floats2bfloat162_rn(eng_sigmoid(logit.x),eng_sigmoid(logit.y));
                    const auto prod = __bfloat1622float2(__hmul2(gate, __float22bfloat162_rn(hn)));
                    s_acc[mt][2*j] += prod.x;
                    s_acc[mt][2*j+1] += prod.y;
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                if (mt == 0 || mt * 8 < m_cnt) {
                    const int me = mt * 8 + t4 * 2;
                    const int mo = me + 1;
                    const float lg0 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][0] * ws_up));
                    const float lg1 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][1] * ws_up));
                    const float lg2 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][2] * ws_up));
                    const float lg3 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][3] * ws_up));
                    const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                    const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                    const float sg2 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg2)));
                    const float sg3 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg3)));
                    s_acc[mt][0] += __bfloat162float(__float2bfloat16_rn(sg0 * static_cast<float>(s_HN[cur_slot][me][r_out0])));
                    s_acc[mt][1] += __bfloat162float(__float2bfloat16_rn(sg1 * static_cast<float>(s_HN[cur_slot][mo][r_out0])));
                    s_acc[mt][2] += __bfloat162float(__float2bfloat16_rn(sg2 * static_cast<float>(s_HN[cur_slot][me][r_out1])));
                    s_acc[mt][3] += __bfloat162float(__float2bfloat16_rn(sg3 * static_cast<float>(s_HN[cur_slot][mo][r_out1])));
                }
            }
        }
    }
    __syncthreads();

    // 2. Stage mean * 0.25f directly as BF16 into 0-bank-conflict s_main.out[64][136]!

    if constexpr (ASTRA != 0) {
        #pragma unroll
        for (int mt=0;mt<8;++mt) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                const int r = (mt>>1)*16 + gid + j*8;
                const int c = wid*16 + (mt&1)*8 + t4*2;
                *reinterpret_cast<__nv_bfloat162*>(&s_main.out[r][c]) =
                    __floats2bfloat162_rn(s_acc[mt][2*j]*0.25f,s_acc[mt][2*j+1]*0.25f);
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt == 0 || mt * 8 < m_cnt) {
                const int me = mt * 8 + t4 * 2;
                const int mo = me + 1;
                s_main.out[me][r_out0] = __float2bfloat16_rn(s_acc[mt][0] * 0.25f);
                s_main.out[mo][r_out0] = __float2bfloat16_rn(s_acc[mt][1] * 0.25f);
                s_main.out[me][r_out1] = __float2bfloat16_rn(s_acc[mt][2] * 0.25f);
                s_main.out[mo][r_out1] = __float2bfloat16_rn(s_acc[mt][3] * 0.25f);
            }
        }
    }
    __syncthreads();

    // 3. Coalesced 128-channel vectorized epilogue (each lane writes 4 contiguous channels = 8B BF16 + 4B FP8!)
    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = wid; m_loc < m_cnt; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(s_main.out[m_loc])[lane];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) {
            *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        }
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            uint32_t fp8_u32;
            __nv_fp8_e4m3* p8 = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_u32);
            p8[0] = eng_f32_to_fp8_clamp(f0.x);
            p8[1] = eng_f32_to_fp8_clamp(f0.y);
            p8[2] = eng_f32_to_fp8_clamp(f1.x);
            p8[3] = eng_f32_to_fp8_clamp(f1.y);
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
        }
        if constexpr (EMIT_NVFP4_SWZ) {
            // SQUAD-26 WIN 3: fused VEC16_UE4M3 NVFP4 activation pack.  4 adjacent
            // lanes (lane & 3) own 16 contiguous channels -> one UE4M3 block.
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int grp = blk128 * 8 + (lane >> 2);
            const int row = nvfp4_row_base + m_g;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
            }
            uint16_t pk;
            if constexpr (ASTRA != 0) {
                pk = astra8_pair(f0.x*inv,f0.y*inv) | (astra8_pair(f1.x*inv,f1.y*inv)<<8);
            } else {
                pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
            }
            *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

// Pack a 16x32 block of W_down into 32 consecutive FP8 MMA fragments.
// W_down is [256,8192], W_up is [8192,256] (2 MiB *each* in FP8).
__global__ void w10_hc_pack_down_k(const __nv_fp8_e4m3* __restrict__ w,
                                    uint4* __restrict__ packed) {
    const int i=blockIdx.x*256+threadIdx.x;
    const int row=(i>>13)*16+((i>>2)&7);
    const int k=((i>>5)&255)*8+(i&3);
    const auto* p=reinterpret_cast<const uint32_t*>(w)+row*2048+k;
    packed[i]=make_uint4(p[0],p[16384],p[4],p[16388]);
}

// Keep one full row-group plane in shared memory at a time, perform W_down
// in ascending K32 order, then redistribute its HN values into the registers
// of the warp which will do the corresponding W_up channels. No HN pointer.
__global__ void __launch_bounds__(256,1)
w10_hc_all_in_one_k(
    const uint4* __restrict__ down, const uint4* __restrict__ up,
    const uint4* __restrict__ planes,
    __nv_fp8_e4m3* __restrict__ h, __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
    float ws_down, float ws_up, float eps,
    __nv_bfloat16* __restrict__ x_bf16, __nv_fp8_e4m3* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ tap_feats, int tap_idx, int tap_min_row, int tap_sink_rows,
    uint8_t* __restrict__ nvfp4_q, uint8_t* __restrict__ nvfp4_s,
    uint32_t* __restrict__ mxf4_q, uint32_t* __restrict__ mxf4_s,
    float* __restrict__ mxf4_sc, float mxf4_tok)
{
    const int base=blockIdx.x*16;
    const int t=threadIdx.x, lane=t&31, warp=t>>5, gid=lane>>2, t4=lane&3;
    const int row4=t>>7, col=t&127;
    __shared__ uint4 hn_tile[16][128];
    __shared__ __nv_bfloat16 out_tile[16][136];
    __shared__ uint4 low[16][16];
    __shared__ __nv_bfloat16 iw[16][4];
    __shared__ float sum[16][4], dots[16][4][4];
    if(t<64) iw[t>>2][t&3]=inj[base*4+t];
    __syncthreads();

    // Match W6's per-thread dot accumulation order, including the
    // 4-stream reduction before the warp butterfly and BF16 rounding.
    float acc[8][4]={}, d[4][4]={};
    uint32_t saved[3][16][2];
    #pragma unroll
    for(int b=0;b<4;++b) {
        #pragma unroll 1
        for(int g=0;g<8;++g) {
            // Rotate the eight dot-product groups in registers. A rolled
            // row loop bounds the number of live loads despite the long
            // lifetimes of the compressed HN fragments.
            float p[4];
            #pragma unroll
            for(int c=0;c<4;++c) p[c]=acc[0][c];
            const int r=g*2+row4, m=base+r;
            auto* hp=reinterpret_cast<uint4*>(h)+(m*4+b)*128+col;
            const uint4 bytes=eng_ld_cs_u4(hp);
            const int8_t* q=reinterpret_cast<const int8_t*>(&bytes);
            auto* sp=sc+(m*4+b)*64+(col>>1);
            const float scale=__bfloat162float(*sp);
            const auto gate=__bfloat162bfloat162(iw[r][b]);
            __nv_bfloat162 x[8];
            float sq=0.f, am=0.f;
            #pragma unroll
            for(int j=0;j<2;++j) {
                const uint4 v=eng_ld_ca_u4(reinterpret_cast<const uint4*>(y+m*2048)+col*2+j);
                #pragma unroll
                for(int i=0;i<4;++i) {
                    const int p=4*j+i;
                    const auto prod=__bfloat1622float2(__hmul2(
                        reinterpret_cast<const __nv_bfloat162*>(&v)[i],gate));
                    x[p]=__floats2bfloat162_rn(float(q[2*p])*scale + prod.x,
                                                float(q[2*p+1])*scale + prod.y);
                    const auto f=__bfloat1622float2(x[p]);
                    sq=fmaf(f.x,f.x,fmaf(f.y,f.y,sq));
                    am=fmaxf(am,fmaxf(fabsf(f.x),fabsf(f.y)));
                }
            }
            sq=eng_warp_sum(sq);
            if(!lane)sum[r][warp&3]=sq;
            __syncwarp();
            am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,1));
            if(!(col&1)) *sp=__float2bfloat16_rn(am>0.f?fmaxf(am*(1.f/127.f),1.e-30f):0.f);
            const float inv=am>0.f?(am>=127.f*1.e-30f?127.f/am:1.f/1.e-30f):0.f;
            uint4 packed;
            #pragma unroll
            for(int i=0;i<8;++i) {
                const auto f=__bfloat1622float2(x[i]);
                reinterpret_cast<int8_t*>(&packed)[2*i]=__float2int_rn(f.x*inv);
                reinterpret_cast<int8_t*>(&packed)[2*i+1]=__float2int_rn(f.y*inv);
            }
            eng_st_cs_u4(hp,packed);
            __syncthreads();
            float tot=sum[r][t4];
            tot+=__shfl_xor_sync(0xffffffffu,tot,2);
            tot+=__shfl_xor_sync(0xffffffffu,tot,1);
            const float inv_rms=rsqrtf(tot*(1.f/2048.f)+eps);
            uint4 normed;
            #pragma unroll
            for(int j=0;j<2;++j) {
                const int off=b*256+j*128+col;
                const uint4 nw=eng_ld_ca_u4(planes+off);
                float2 hf[4];
                #pragma unroll
                for(int i=0;i<4;++i) {
                    const int p=j*4+i;
                    const auto a=__bfloat1622float2(x[p]);
                    const auto w=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw)[i]);
                    const __nv_fp8x2_e4m3 pair(__floats2bfloat162_rn(
                        a.x*inv_rms*(1.f+w.x),a.y*inv_rms*(1.f+w.y)));
                    reinterpret_cast<uint16_t*>(&normed)[p]=pair.__x;
                    hf[i]=eng_decode_fp8x2_f2(pair.__x);
                }
                #pragma unroll
                for(int c=0;c<4;++c) {
                    const uint4 wi=eng_ld_ca_u4(planes+(c+1)*1024+off);
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        const auto u=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&wi)[i]);
                        p[c]=fmaf(hf[i].x,u.x,fmaf(hf[i].y,u.y,p[c]));
                    }
                }
            }
            #pragma unroll
            for(int a=0;a<7;++a) {
                #pragma unroll
                for(int c=0;c<4;++c) acc[a][c]=acc[a+1][c];
            }
            #pragma unroll
            for(int c=0;c<4;++c) acc[7][c]=p[c];
            hn_tile[r][col^(r&7)]=normed;
        }
        __syncthreads();
        #pragma unroll 2
        for(int k=0;k<64;++k) {
            const int r=lane&15;
            uint32_t x0,x1,x2,x3;
            eng_ldmatrix_x4(x0,x1,x2,x3,&hn_tile[r][(k*2+(lane>>4))^(r&7)]);
            #pragma unroll
            for(int ii=0;ii<2;++ii) {
                const uint4 w=eng_ld_ca_u4(down+(((ii*8+warp)*4+b)*64+k)*32+lane);
                auto& a=d[2*ii]; auto& z=d[2*ii+1];
                eng_mma_m16n8k32_f32_e4m3(a[0],a[1],a[2],a[3],x0,x1,x2,x3,w.x,w.z);
                eng_mma_m16n8k32_f32_e4m3(z[0],z[1],z[2],z[3],x0,x1,x2,x3,w.y,w.w);
            }
        }

        #pragma unroll
        for(int j=0;j<16;++j) {
            #pragma unroll
            for(int i=0;i<2;++i) {
                const auto* v=reinterpret_cast<const uint16_t*>(&hn_tile[gid+i*8][(j*8+warp)^gid]);
                if (b<3) {
                    const unsigned q=v[t4]|(uint32_t(v[t4+4])<<16);
                    asm volatile("mov.b32 %0,%1;":"=r"(saved[b][j][i]):"r"(q));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for(int g=0;g<8;++g) {
        const float a0=acc[g][0], a1=acc[g][1], a2=acc[g][2], a3=acc[g][3];
        const float p01=((lane&1)?a1:a0) + __shfl_xor_sync(0xffffffffu,((lane&1)?a0:a1),1);
        const float p23=((lane&1)?a3:a2) + __shfl_xor_sync(0xffffffffu,((lane&1)?a2:a3),1);
        float v=((lane&2)?p23:p01) + __shfl_xor_sync(0xffffffffu,((lane&2)?p01:p23),2);
        v+=__shfl_xor_sync(0xffffffffu,v,4);
        v+=__shfl_xor_sync(0xffffffffu,v,8);
        v+=__shfl_xor_sync(0xffffffffu,v,16);
        if(lane<4) dots[g*2+row4][lane][warp&3]=v;
    }
    #pragma unroll
    for(int i=0;i<2;++i) {
        #pragma unroll
        for(int c=0;c<4;++c) {
            auto raw=__floats2bfloat162_rn(d[c][2*i]*ws_down,d[c][2*i+1]*ws_down);
            auto a=__bfloat1622float2(__hmul2(raw,__float2bfloat162_rn(.25f)));
            __nv_fp8x2_e4m3 z(__floats2bfloat162_rn(eng_silu(a.x),eng_silu(a.y)));
            reinterpret_cast<uint16_t*>(&low[gid+i*8][((c>>1)*8+warp)^gid])[(c&1)*4+t4]=z.__x;
        }
    }
    __syncthreads();
    if(t<64) {
        const auto p=dots[t>>2][t&3];
        inj[base*4+t]=__float2bfloat16_rn(2.f*eng_sigmoid(((p[0]+p[1])+(p[2]+p[3]))*.25f));
    }

    #pragma unroll
    for(int j=0;j<16;++j) {
        float out[2][4]={};
        #pragma unroll
        for(int b=0;b<4;++b) {
            float z[2][4]={};
            #pragma unroll 2
            for(int k=0;k<8;++k) {
                const auto w=eng_ld_ca_u4(up+((b*128+j*8+warp)*8+k)*32+lane);
                const int r=lane&15;
                uint32_t x0,x1,x2,x3;
                eng_ldmatrix_x4(x0,x1,x2,x3,&low[r][(k*2+(lane>>4))^(r&7)]);
                eng_mma_m16n8k32_f32_e4m3(z[0][0],z[0][1],z[0][2],z[0][3],x0,x1,x2,x3,w.x,w.z);
                eng_mma_m16n8k32_f32_e4m3(z[1][0],z[1][1],z[1][2],z[1][3],x0,x1,x2,x3,w.y,w.w);
            }
            #pragma unroll
            for(int i=0;i<2;++i) {
                #pragma unroll
                for(int c=0;c<2;++c) {
                    const auto* v=reinterpret_cast<const uint16_t*>(&hn_tile[gid+i*8][(j*8+warp)^gid]);
                    unsigned bits;
                    if (b<3) asm volatile("mov.b32 %0,%1;":"=r"(bits):"r"(saved[b][j][i]));
                    else bits=uint32_t(v[t4+c*4])<<(c*16);
                    const auto hn=eng_decode_fp8x2_f2(uint16_t(bits>>(c*16)));
                    const auto p=__bfloat1622float2(__floats2bfloat162_rn(
                        z[c][i*2]*ws_up,z[c][i*2+1]*ws_up));
                    const auto gate=__floats2bfloat162_rn(eng_sigmoid(p.x),eng_sigmoid(p.y));
                    const auto prod=__bfloat1622float2(__hmul2(gate,__float22bfloat162_rn(hn)));
                    out[c][i*2]+=prod.x; out[c][i*2+1]+=prod.y;
                }
            }
        }
        #pragma unroll
        for(int i=0;i<2;++i) {
            #pragma unroll
            for(int c=0;c<2;++c) {
                const int r=gid+i*8;
                *reinterpret_cast<__nv_bfloat162*>(&out_tile[r][warp*16+c*8+t4*2])=
                    __floats2bfloat162_rn(.25f*out[c][i*2],.25f*out[c][i*2+1]);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int u=0;u<2;++u) {
            const int r=warp+u*8, m_g=base+r, blk128=j;
            const int ch4=blk128*128+lane*4;
            const uint2 bf_u2=reinterpret_cast<const uint2*>(out_tile[r])[lane];
            constexpr int ASTRA=2, nvfp4_row_base=0;
            const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
            if (x_bf16) {
                *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
            }
            if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
                const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
                *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            if (x_fp8) {
                uint32_t fp8_u32;
                __nv_fp8_e4m3* p8 = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_u32);
                p8[0] = eng_f32_to_fp8_clamp(f0.x);
                p8[1] = eng_f32_to_fp8_clamp(f0.y);
                p8[2] = eng_f32_to_fp8_clamp(f1.x);
                p8[3] = eng_f32_to_fp8_clamp(f1.y);
                *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
            }
            if (nvfp4_q && nvfp4_s) {
                // SQUAD-26 WIN 3: fused VEC16_UE4M3 NVFP4 activation pack.  4 adjacent
                // lanes (lane & 3) own 16 contiguous channels -> one UE4M3 block.
                float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
                const __nv_fp8_e4m3 sc(raw);
                const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
                const float sf = static_cast<float>(sc);
                const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                const int grp = blk128 * 8 + (lane >> 2);
                const int row = nvfp4_row_base + m_g;
                if ((lane & 3) == 0) {
                    nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
                }
                uint16_t pk;
                if constexpr (ASTRA != 0) {
                    pk = astra8_pair(f0.x*inv,f0.y*inv) | (astra8_pair(f1.x*inv,f1.y*inv)<<8);
                } else {
                    pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                                  | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                                  | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                                  | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
                }
                *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
            }
            if (mxf4_q && mxf4_s && mxf4_sc) {
                eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                    nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
            }
        }
        __syncthreads();
    }
}


// Wave 9 last consumer of the aligned HC ring.
template <bool EMIT_NVFP4_SWZ>
__global__ void __launch_bounds__(256, 2)
w9_hc_drop_k(
    const uint4* __restrict__ W_u4, // [512,8,32] A fragments
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // nullable [M, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    uint8_t* __restrict__ nvfp4_q = nullptr,      // SQUAD-26 WIN 3: prepacked E2M1 [MP, 1024]
    uint8_t* __restrict__ nvfp4_s = nullptr,      // swizzled UE4M3 block-16 scales [MP, 512]
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,      // SQUAD-33: fused native mxf4 E2M1 [MP, 256]
    uint32_t* __restrict__ mxf4_s = nullptr,      // SQUAD-33: packed UE4M3 block-16 scales [MP, 32]
    float* __restrict__ mxf4_sc = nullptr,         // SQUAD-33: per-row token scale
    float mxf4_tok = 1.0f,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr                          // SQUAD-33: fixed safe token scale
) {
    constexpr int ASTRA=2;
    const int blk128 = blockIdx.x; // 0..15 (128 contiguous output channels)
    const int m0     = blockIdx.y * 64;
    constexpr int m_cnt = 64;
    if (m0+64 > M) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (16 channels per warp = 128 channels/CTA)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int ch_base = blk128 * 128 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[64][16];             // 16,384 B: [64 tokens, 256 FP8] XOR-swizzled: X[r][c ^ (r & 7)]
        __nv_bfloat16 out[64][136];  // 17,408 B: 0-bank-conflict BF16 epilogue (136*2=272B = 68 banks == 4 mod 32)!
    } s_main;
    __shared__ alignas(16) __nv_fp8_e4m3 s_HN[2][64][144];   // 18,432 B: double-buffered 36-bank stride (39.0 KiB total SMEM -> 2 CTAs/SM, 4 barriers instead of 7!)



    if constexpr (ASTRA == 2) {
        // One 16-byte load per lane, no strided uint4 pairs. Store eight FP8s
        // in the exact XOR layout used by the packed FP8 input path.
        #pragma unroll 2
        for (int i=0; i<8; ++i) {
            const int r = 8*i + (tid >> 5), c = lane >> 1;
            const uint4 v = reinterpret_cast<const uint4*>(hc_low_bf16 + (m0+r)*256)[lane];
            uint2 packed;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const auto x = reinterpret_cast<const __nv_bfloat162*>(&v)[j];
                const auto d = __bfloat1622float2(__hmul2(x, __float2bfloat162_rn(0.25f)));
                const auto z = __floats2bfloat162_rn(eng_silu(d.x), eng_silu(d.y));
                const float2 f = __bfloat1622float2(z);
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x,-448.f),448.f),
                                                     fminf(fmaxf(f.y,-448.f),448.f)));
                reinterpret_cast<uint16_t*>(&packed)[j] = q.__x;
            }
            reinterpret_cast<uint2*>(&s_main.X[r][c ^ (r & 7)])[lane & 1] = packed;
        }
    } else {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const int r = (i*256 + tid) >> 4, c = tid & 15;
            eng_cp_async_cg_16(&s_main.X[r][c ^ (r & 7)],
                reinterpret_cast<const uint4*>(hc_low_fp8 + (m0+r)*256)+c, true);
        }
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
    }
    __syncthreads();

    float s_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        s_acc[mt][0] = s_acc[mt][1] = s_acc[mt][2] = s_acc[mt][3] = 0.0f;
    }

    const int xb_r  = lane & 7;
    const int xb_h  = (lane >> 3) & 1;
    const int r_out0 = wid * 16 + gid;
    const int r_out1 = wid * 16 + gid + 8;

    auto issue_cp_hn = [&](int slot, int sb_idx) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int idx  = g * 256 + tid;
            const int hn_r = idx >> 3; // 0..63
            const int hn_c = idx & 7;  // 0..7 (8 x 16B = 128B!)
            const bool ok  = (hn_r < m_cnt);
            const uint4* src = reinterpret_cast<const uint4*>(
                hn_fp8 + static_cast<int64_t>(m0 + (ok ? hn_r : 0)) * 8192 + sb_idx * 2048 + blk128 * 128) + hn_c;
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_HN[slot][hn_r])[hn_c], src, ok);
        }
        eng_cp_async_commit();
    };

    issue_cp_hn(0, 0);

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;

        const uint4* W_sb = W_u4 + ((sb*2048 + ch_base) >> 4)*256 + lane;
        uint4 pref_w = eng_ld_ca_u4(W_sb);
        float c_acc[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            c_acc[mt][0] = c_acc[mt][1] = c_acc[mt][2] = c_acc[mt][3] = 0.0f;
        }

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {

            const uint32_t a0 = pref_w.x, a1 = pref_w.y, a2 = pref_w.z, a3 = pref_w.w;
            if (kt + 1 < 8) pref_w = eng_ld_ca_u4(W_sb + (kt+1)*32);

            if constexpr (ASTRA != 0) {
                // Exchange the A/B operands. Same ordered K32 products, but
                // ldmatrix.x4 feeds two MMAs and HN arrives in FP8 pairs.
                const int xr = lane & 15;
                const int xc = (kt*2 + (lane >> 4)) ^ (xr & 7);
                #pragma unroll
                for (int j=0;j<4;++j) {
                    uint32_t x0,x1,x2,x3;
                    eng_ldmatrix_x4(x0,x1,x2,x3,&s_main.X[16*j+xr][xc]);
                    auto& lo = c_acc[2*j];
                    auto& hi = c_acc[2*j+1];
                    eng_mma_m16n8k32_f32_e4m3(lo[0],lo[1],lo[2],lo[3],x0,x1,x2,x3,a0,a2);
                    eng_mma_m16n8k32_f32_e4m3(hi[0],hi[1],hi[2],hi[3],x0,x1,x2,x3,a1,a3);
                }
            } else {
                uint32_t b0, b1;
                const int x_csw = (kt * 2 + xb_h) ^ xb_r;

                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    if (mt == 0 || mt * 8 < m_cnt) {
                        eng_ldmatrix_x2(b0, b1, &s_main.X[mt * 8 + xb_r][x_csw]);
                        eng_mma_m16n8k32_f32_e4m3(c_acc[mt][0], c_acc[mt][1], c_acc[mt][2], c_acc[mt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        // W_down has already completed on this stream. For each stream sb
        // and row, one CTA owns one entire 128-byte line. All eight 16-byte
        // copies are now resident in shared memory. HN is scratch and *must*
        // be completely overwritten before any subsequent global read.
        if (tid < 64) {
            const auto line = hn_fp8 + (m0+tid)*8192 + sb*2048 + blk128*128;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
        }
        if (sb + 1 < 4) {
            // Alternate slot is now guaranteed free (prior sb-1 reads retired at __syncthreads() above);
            // overlaps sb+1's 8 KiB hn_fp8 load across BOTH sb's 32 sigmoids AND sb+1's 64 TC MMAs!
            issue_cp_hn(cur_slot ^ 1, sb + 1);
        }


        if constexpr (ASTRA != 0) {
            #pragma unroll
            for (int mt=0;mt<8;++mt) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    const int r = (mt>>1)*16 + gid + j*8;
                    const int c = wid*16 + (mt&1)*8 + t4*2;
                    const auto hn = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(&s_HN[cur_slot][r][c]));
                    const auto logit = __bfloat1622float2(__floats2bfloat162_rn(
                        c_acc[mt][2*j]*ws_up, c_acc[mt][2*j+1]*ws_up));
                    const auto gate = __floats2bfloat162_rn(eng_sigmoid(logit.x),eng_sigmoid(logit.y));
                    const auto prod = __bfloat1622float2(__hmul2(gate, __float22bfloat162_rn(hn)));
                    s_acc[mt][2*j] += prod.x;
                    s_acc[mt][2*j+1] += prod.y;
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                if (mt == 0 || mt * 8 < m_cnt) {
                    const int me = mt * 8 + t4 * 2;
                    const int mo = me + 1;
                    const float lg0 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][0] * ws_up));
                    const float lg1 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][1] * ws_up));
                    const float lg2 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][2] * ws_up));
                    const float lg3 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][3] * ws_up));
                    const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                    const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                    const float sg2 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg2)));
                    const float sg3 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg3)));
                    s_acc[mt][0] += __bfloat162float(__float2bfloat16_rn(sg0 * static_cast<float>(s_HN[cur_slot][me][r_out0])));
                    s_acc[mt][1] += __bfloat162float(__float2bfloat16_rn(sg1 * static_cast<float>(s_HN[cur_slot][mo][r_out0])));
                    s_acc[mt][2] += __bfloat162float(__float2bfloat16_rn(sg2 * static_cast<float>(s_HN[cur_slot][me][r_out1])));
                    s_acc[mt][3] += __bfloat162float(__float2bfloat16_rn(sg3 * static_cast<float>(s_HN[cur_slot][mo][r_out1])));
                }
            }
        }
    }
    __syncthreads();

    // 2. Stage mean * 0.25f directly as BF16 into 0-bank-conflict s_main.out[64][136]!

    if constexpr (ASTRA != 0) {
        #pragma unroll
        for (int mt=0;mt<8;++mt) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                const int r = (mt>>1)*16 + gid + j*8;
                const int c = wid*16 + (mt&1)*8 + t4*2;
                *reinterpret_cast<__nv_bfloat162*>(&s_main.out[r][c]) =
                    __floats2bfloat162_rn(s_acc[mt][2*j]*0.25f,s_acc[mt][2*j+1]*0.25f);
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt == 0 || mt * 8 < m_cnt) {
                const int me = mt * 8 + t4 * 2;
                const int mo = me + 1;
                s_main.out[me][r_out0] = __float2bfloat16_rn(s_acc[mt][0] * 0.25f);
                s_main.out[mo][r_out0] = __float2bfloat16_rn(s_acc[mt][1] * 0.25f);
                s_main.out[me][r_out1] = __float2bfloat16_rn(s_acc[mt][2] * 0.25f);
                s_main.out[mo][r_out1] = __float2bfloat16_rn(s_acc[mt][3] * 0.25f);
            }
        }
    }
    __syncthreads();

    // 3. Coalesced 128-channel vectorized epilogue (each lane writes 4 contiguous channels = 8B BF16 + 4B FP8!)
    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = wid; m_loc < m_cnt; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(s_main.out[m_loc])[lane];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) {
            *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        }
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            uint32_t fp8_u32;
            __nv_fp8_e4m3* p8 = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_u32);
            p8[0] = eng_f32_to_fp8_clamp(f0.x);
            p8[1] = eng_f32_to_fp8_clamp(f0.y);
            p8[2] = eng_f32_to_fp8_clamp(f1.x);
            p8[3] = eng_f32_to_fp8_clamp(f1.y);
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
        }
        if constexpr (EMIT_NVFP4_SWZ) {
            // SQUAD-26 WIN 3: fused VEC16_UE4M3 NVFP4 activation pack.  4 adjacent
            // lanes (lane & 3) own 16 contiguous channels -> one UE4M3 block.
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int grp = blk128 * 8 + (lane >> 2);
            const int row = nvfp4_row_base + m_g;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
            }
            uint16_t pk;
            if constexpr (ASTRA != 0) {
                pk = astra8_pair(f0.x*inv,f0.y*inv) | (astra8_pair(f1.x*inv,f1.y*inv)<<8);
            } else {
                pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
            }
            *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

// Wave 11, prefetch W across the stream gates. EMIT_NVFP4_MODE: 0=off, 1=cuBLASLt swz, 2=W17 K-major.
template <int EMIT_NVFP4_MODE>
__global__ void __launch_bounds__(256, 2)
w11_hc_up_k(
    const uint4* __restrict__ W_u4, // [512,8,32] A fragments
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // nullable [M, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    uint8_t* __restrict__ nvfp4_q = nullptr,      // SQUAD-26 WIN 3 / W17 K-major E2M1
    uint8_t* __restrict__ nvfp4_s = nullptr,      // swizzled or W17 K-major UE4M3 block-16 scales
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,      // SQUAD-33: fused native mxf4 E2M1 [MP, 256]
    uint32_t* __restrict__ mxf4_s = nullptr,      // SQUAD-33: packed UE4M3 block-16 scales [MP, 32]
    float* __restrict__ mxf4_sc = nullptr,         // SQUAD-33: per-row token scale
    float mxf4_tok = 1.0f,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr,
    int nvfp4_m_stride = 0
) {
    constexpr int ASTRA=2;
    const int blk128 = blockIdx.x; // 0..15 (128 contiguous output channels)
    const int m0     = blockIdx.y * 64;
    constexpr int m_cnt = 64;
    if (m0+64 > M) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (16 channels per warp = 128 channels/CTA)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int ch_base = blk128 * 128 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[64][16];             // 16,384 B: [64 tokens, 256 FP8] XOR-swizzled: X[r][c ^ (r & 7)]
        __nv_bfloat16 out[64][136];  // 17,408 B: 0-bank-conflict BF16 epilogue (136*2=272B = 68 banks == 4 mod 32)!
    } s_main;
    __shared__ alignas(16) __nv_fp8_e4m3 s_HN[2][64][144];   // 18,432 B: double-buffered 36-bank stride (39.0 KiB total SMEM -> 2 CTAs/SM, 4 barriers instead of 7!)



    const uint4* weights=W_u4+(ch_base>>4)*256+lane;
    uint4 preload[2]={eng_ld_ca_u4(weights),eng_ld_ca_u4(weights+32)};
    if constexpr (ASTRA == 2) {
        // One 16-byte load per lane, no strided uint4 pairs. Store eight FP8s
        // in the exact XOR layout used by the packed FP8 input path.
        #pragma unroll 2
        for (int i=0; i<8; ++i) {
            const int r = 8*i + (tid >> 5), c = lane >> 1;
            const uint4 v = reinterpret_cast<const uint4*>(hc_low_bf16 + (m0+r)*256)[lane];
            uint2 packed;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const auto x = reinterpret_cast<const __nv_bfloat162*>(&v)[j];
                const auto d = __bfloat1622float2(__hmul2(x, __float2bfloat162_rn(0.25f)));
                const auto z = __floats2bfloat162_rn(eng_silu(d.x), eng_silu(d.y));
                const float2 f = __bfloat1622float2(z);
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x,-448.f),448.f),
                                                     fminf(fmaxf(f.y,-448.f),448.f)));
                reinterpret_cast<uint16_t*>(&packed)[j] = q.__x;
            }
            reinterpret_cast<uint2*>(&s_main.X[r][c ^ (r & 7)])[lane & 1] = packed;
        }
    } else {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const int r = (i*256 + tid) >> 4, c = tid & 15;
            eng_cp_async_cg_16(&s_main.X[r][c ^ (r & 7)],
                reinterpret_cast<const uint4*>(hc_low_fp8 + (m0+r)*256)+c, true);
        }
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
    }
    __syncthreads();

    float s_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        s_acc[mt][0] = s_acc[mt][1] = s_acc[mt][2] = s_acc[mt][3] = 0.0f;
    }

    const int xb_r  = lane & 7;
    const int xb_h  = (lane >> 3) & 1;
    const int r_out0 = wid * 16 + gid;
    const int r_out1 = wid * 16 + gid + 8;

    auto issue_cp_hn = [&](int slot, int sb_idx) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int idx  = g * 256 + tid;
            const int hn_r = idx >> 3; // 0..63
            const int hn_c = idx & 7;  // 0..7 (8 x 16B = 128B!)
            const bool ok  = (hn_r < m_cnt);
            const uint4* src = reinterpret_cast<const uint4*>(
                hn_fp8 + static_cast<int64_t>(m0 + (ok ? hn_r : 0)) * 8192 + sb_idx * 2048 + blk128 * 128) + hn_c;
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_HN[slot][hn_r])[hn_c], src, ok);
        }
        eng_cp_async_commit();
    };

    issue_cp_hn(0, 0);

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;

        const uint4* W_sb=weights+sb*32768;
        float c_acc[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            c_acc[mt][0] = c_acc[mt][1] = c_acc[mt][2] = c_acc[mt][3] = 0.0f;
        }

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {

            const uint4 pref_w=preload[kt&1];
            const uint32_t a0=pref_w.x,a1=pref_w.y,a2=pref_w.z,a3=pref_w.w;
            if (kt+2<8) preload[kt&1]=eng_ld_ca_u4(W_sb+(kt+2)*32);
            else if (sb<3) preload[kt&1]=eng_ld_ca_u4(W_sb+32768+(kt-6)*32);

            if constexpr (ASTRA != 0) {
                // Exchange the A/B operands. Same ordered K32 products, but
                // ldmatrix.x4 feeds two MMAs and HN arrives in FP8 pairs.
                const int xr = lane & 15;
                const int xc = (kt*2 + (lane >> 4)) ^ (xr & 7);
                #pragma unroll
                for (int j=0;j<4;++j) {
                    uint32_t x0,x1,x2,x3;
                    eng_ldmatrix_x4(x0,x1,x2,x3,&s_main.X[16*j+xr][xc]);
                    auto& lo = c_acc[2*j];
                    auto& hi = c_acc[2*j+1];
                    eng_mma_m16n8k32_f32_e4m3(lo[0],lo[1],lo[2],lo[3],x0,x1,x2,x3,a0,a2);
                    eng_mma_m16n8k32_f32_e4m3(hi[0],hi[1],hi[2],hi[3],x0,x1,x2,x3,a1,a3);
                }
            } else {
                uint32_t b0, b1;
                const int x_csw = (kt * 2 + xb_h) ^ xb_r;

                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    if (mt == 0 || mt * 8 < m_cnt) {
                        eng_ldmatrix_x2(b0, b1, &s_main.X[mt * 8 + xb_r][x_csw]);
                        eng_mma_m16n8k32_f32_e4m3(c_acc[mt][0], c_acc[mt][1], c_acc[mt][2], c_acc[mt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        // W_down has already completed on this stream. For each stream sb
        // and row, one CTA owns one entire 128-byte line. All eight 16-byte
        // copies are now resident in shared memory. HN is scratch and *must*
        // be completely overwritten before any subsequent global read.
        if (tid < 64) {
            const auto line = hn_fp8 + (m0+tid)*8192 + sb*2048 + blk128*128;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
        }
        if (sb + 1 < 4) {
            // Alternate slot is now guaranteed free (prior sb-1 reads retired at __syncthreads() above);
            // overlaps sb+1's 8 KiB hn_fp8 load across BOTH sb's 32 sigmoids AND sb+1's 64 TC MMAs!
            issue_cp_hn(cur_slot ^ 1, sb + 1);
        }


        if constexpr (ASTRA != 0) {
            #pragma unroll
            for (int mt=0;mt<8;++mt) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    const int r = (mt>>1)*16 + gid + j*8;
                    const int c = wid*16 + (mt&1)*8 + t4*2;
                    const auto hn = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(&s_HN[cur_slot][r][c]));
                    const auto logit = __bfloat1622float2(__floats2bfloat162_rn(
                        c_acc[mt][2*j]*ws_up, c_acc[mt][2*j+1]*ws_up));
                    const auto gate = __floats2bfloat162_rn(eng_sigmoid(logit.x),eng_sigmoid(logit.y));
                    const auto prod = __bfloat1622float2(__hmul2(gate, __float22bfloat162_rn(hn)));
                    s_acc[mt][2*j] += prod.x;
                    s_acc[mt][2*j+1] += prod.y;
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                if (mt == 0 || mt * 8 < m_cnt) {
                    const int me = mt * 8 + t4 * 2;
                    const int mo = me + 1;
                    const float lg0 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][0] * ws_up));
                    const float lg1 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][1] * ws_up));
                    const float lg2 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][2] * ws_up));
                    const float lg3 = __bfloat162float(__float2bfloat16_rn(c_acc[mt][3] * ws_up));
                    const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                    const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                    const float sg2 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg2)));
                    const float sg3 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg3)));
                    s_acc[mt][0] += __bfloat162float(__float2bfloat16_rn(sg0 * static_cast<float>(s_HN[cur_slot][me][r_out0])));
                    s_acc[mt][1] += __bfloat162float(__float2bfloat16_rn(sg1 * static_cast<float>(s_HN[cur_slot][mo][r_out0])));
                    s_acc[mt][2] += __bfloat162float(__float2bfloat16_rn(sg2 * static_cast<float>(s_HN[cur_slot][me][r_out1])));
                    s_acc[mt][3] += __bfloat162float(__float2bfloat16_rn(sg3 * static_cast<float>(s_HN[cur_slot][mo][r_out1])));
                }
            }
        }
    }
    __syncthreads();

    // 2. Stage mean * 0.25f directly as BF16 into 0-bank-conflict s_main.out[64][136]!

    if constexpr (ASTRA != 0) {
        #pragma unroll
        for (int mt=0;mt<8;++mt) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                const int r = (mt>>1)*16 + gid + j*8;
                const int c = wid*16 + (mt&1)*8 + t4*2;
                *reinterpret_cast<__nv_bfloat162*>(&s_main.out[r][c]) =
                    __floats2bfloat162_rn(s_acc[mt][2*j]*0.25f,s_acc[mt][2*j+1]*0.25f);
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt == 0 || mt * 8 < m_cnt) {
                const int me = mt * 8 + t4 * 2;
                const int mo = me + 1;
                s_main.out[me][r_out0] = __float2bfloat16_rn(s_acc[mt][0] * 0.25f);
                s_main.out[mo][r_out0] = __float2bfloat16_rn(s_acc[mt][1] * 0.25f);
                s_main.out[me][r_out1] = __float2bfloat16_rn(s_acc[mt][2] * 0.25f);
                s_main.out[mo][r_out1] = __float2bfloat16_rn(s_acc[mt][3] * 0.25f);
            }
        }
    }
    __syncthreads();

    // 3. Coalesced 128-channel vectorized epilogue (each lane writes 4 contiguous channels = 8B BF16 + 4B FP8!)
    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = wid; m_loc < m_cnt; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(s_main.out[m_loc])[lane];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) {
            *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        }
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            auto fp8pair = [](float2 v) {
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(v.x,-448.f),448.f),
                                                     fminf(fmaxf(v.y,-448.f),448.f)));
                return uint32_t(q.__x);
            };
            const uint32_t fp8_u32 = fp8pair(f0) | (fp8pair(f1)<<16);
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
        }
        if constexpr (EMIT_NVFP4_MODE != 0) {
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int row = nvfp4_row_base + m_g;
            uint16_t pk;
            if constexpr (ASTRA != 0) {
                pk = astra8_pair(f0.x*inv,f0.y*inv) | (astra8_pair(f1.x*inv,f1.y*inv)<<8);
            } else {
                pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
            }
            if constexpr (EMIT_NVFP4_MODE == 1) {
                const int grp = blk128 * 8 + (lane >> 2);
                if ((lane & 3) == 0) {
                    nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
                }
                *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
            } else {
                // W17_PF: Coalesced K-major layout [k64, M_pad, 32B] + [k64, M_pad] uint32 scales
                const int k64 = blk128 * 2 + (lane >> 4);
                reinterpret_cast<uint16_t*>(nvfp4_q)[(static_cast<int64_t>(k64) * nvfp4_m_stride + row) * 16 + (lane & 15)] = pk;
                const uint32_t s0 = sb;
                const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
                const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
                const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
                if ((lane & 15) == 0) {
                    reinterpret_cast<uint32_t*>(nvfp4_s)[static_cast<int64_t>(k64) * nvfp4_m_stride + row] =
                        s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

// W17_PF: Overlapped MMA/Sigmoid HC W_up (0-ULP exact, 128 regs, 0 spills, 32 KiB SMEM, -3.2 ms/8K).
// Packs sb's BF16-rounded logits into p_acc[8][2] and interleaves sb-1's 32 sigmoids inside sb's kt=0..7 MMA loop!
template <int EMIT_NVFP4_MODE>
__global__ void __launch_bounds__(256, 2)
w17_hc_up_ovl_k(
    const uint4* __restrict__ W_u4,
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8,
    const __nv_fp8_e4m3* __restrict__ hn_fp8,
    __nv_bfloat16* __restrict__ x_bf16,
    __nv_fp8_e4m3* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ tap_feats,
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    uint8_t* __restrict__ nvfp4_q = nullptr,
    uint8_t* __restrict__ nvfp4_s = nullptr,
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,
    uint32_t* __restrict__ mxf4_s = nullptr,
    float* __restrict__ mxf4_sc = nullptr,
    float mxf4_tok = 1.0f,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr,
    int nvfp4_m_stride = 0
) {
    const int blk128 = blockIdx.x;
    const int m0     = blockIdx.y * 64;
    if (m0 + 64 > M) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int ch_base = blk128 * 128 + wid * 16;

    __shared__ alignas(16) union {
        uint4 X[64][16];             // 16,384 B
        uint4 out[64][16];           // 16,384 B (XOR-swizzled BF16 [64][128])
    } s_main;
    __shared__ alignas(16) uint4 s_HN[2][64][8]; // 16,384 B (XOR-swizzled FP8 -> 32,768 B total!)

    const uint4* weights = W_u4 + (ch_base >> 4) * 256 + lane;
    uint4 preload[2] = {eng_ld_ca_u4(weights), eng_ld_ca_u4(weights + 32)};
    if (hc_low_bf16) {
        #pragma unroll 2
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * i + (tid >> 5), c = lane >> 1;
            const uint4 v = reinterpret_cast<const uint4*>(hc_low_bf16 + (m0 + r) * 256)[lane];
            uint2 packed;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = reinterpret_cast<const __nv_bfloat162*>(&v)[j];
                const auto d = __bfloat1622float2(__hmul2(x, __float2bfloat162_rn(0.25f)));
                const auto z = __floats2bfloat162_rn(eng_silu(d.x), eng_silu(d.y));
                const float2 f = __bfloat1622float2(z);
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x, -448.f), 448.f),
                                                     fminf(fmaxf(f.y, -448.f), 448.f)));
                reinterpret_cast<uint16_t*>(&packed)[j] = q.__x;
            }
            reinterpret_cast<uint2*>(&s_main.X[r][c ^ (r & 7)])[lane & 1] = packed;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = (i * 256 + tid) >> 4, c = tid & 15;
            eng_cp_async_cg_16(&s_main.X[r][c ^ (r & 7)],
                reinterpret_cast<const uint4*>(hc_low_fp8 + (m0 + r) * 256) + c, true);
        }
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
    }
    __syncthreads();

    float s_acc[8][4] = {};
    __nv_bfloat162 p_acc[8][2];

    auto issue_cp_hn = [&](int slot, int sb_idx) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int idx  = g * 256 + tid;
            const int hn_r = idx >> 3;
            const int hn_c = idx & 7;
            const uint4* src = reinterpret_cast<const uint4*>(
                hn_fp8 + static_cast<int64_t>(m0 + hn_r) * 8192 + sb_idx * 2048 + blk128 * 128) + hn_c;
            eng_cp_async_cg_16(&s_HN[slot][hn_r][hn_c ^ (hn_r & 7)], src, true);
        }
        eng_cp_async_commit();
    };
    auto do_sig_bf = [&](int slot, int mt, const __nv_bfloat162 lg2[2]) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = (mt >> 1) * 16 + gid + j * 8;
            const int c = wid * 16 + (mt & 1) * 8 + t4 * 2;
            const int c16 = (c >> 4) ^ (r & 7);
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&s_HN[slot][r][c16]) + (c & 15);
            const auto hn = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(ptr));
            const auto lg = __bfloat1622float2(lg2[j]);
            const auto gt = __floats2bfloat162_rn(eng_sigmoid(lg.x), eng_sigmoid(lg.y));
            const auto pr = __bfloat1622float2(__hmul2(gt, __float22bfloat162_rn(hn)));
            s_acc[mt][2 * j]     += pr.x;
            s_acc[mt][2 * j + 1] += pr.y;
        }
    };

    issue_cp_hn(0, 0);

    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;
        const uint4* W_sb = weights + sb * 32768;
        float c_acc[8][4] = {};

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 pref_w = preload[kt & 1];
            const uint32_t a0 = pref_w.x, a1 = pref_w.y, a2 = pref_w.z, a3 = pref_w.w;
            if (kt + 2 < 8) preload[kt & 1] = eng_ld_ca_u4(W_sb + (kt + 2) * 32);
            else if (sb < 3) preload[kt & 1] = eng_ld_ca_u4(W_sb + 32768 + (kt - 6) * 32);

            const int xr = lane & 15;
            const int xc = (kt * 2 + (lane >> 4)) ^ (xr & 7);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t x0, x1, x2, x3;
                eng_ldmatrix_x4(x0, x1, x2, x3, &s_main.X[16 * j + xr][xc]);
                auto& lo = c_acc[2 * j];
                auto& hi = c_acc[2 * j + 1];
                eng_mma_m16n8k32_f32_e4m3(lo[0], lo[1], lo[2], lo[3], x0, x1, x2, x3, a0, a2);
                eng_mma_m16n8k32_f32_e4m3(hi[0], hi[1], hi[2], hi[3], x0, x1, x2, x3, a1, a3);
            }
            if (sb > 0) do_sig_bf(cur_slot ^ 1, kt, p_acc[kt]);
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (tid < 64) {
            const auto* line = hn_fp8 + static_cast<int64_t>(m0 + tid) * 8192 + sb * 2048 + blk128 * 128;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
        }
        if (sb + 1 < 4) {
            issue_cp_hn(cur_slot ^ 1, sb + 1);
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                p_acc[mt][0] = __floats2bfloat162_rn(c_acc[mt][0] * ws_up, c_acc[mt][1] * ws_up);
                p_acc[mt][1] = __floats2bfloat162_rn(c_acc[mt][2] * ws_up, c_acc[mt][3] * ws_up);
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                __nv_bfloat162 lg2[2] = {
                    __floats2bfloat162_rn(c_acc[mt][0] * ws_up, c_acc[mt][1] * ws_up),
                    __floats2bfloat162_rn(c_acc[mt][2] * ws_up, c_acc[mt][3] * ws_up)
                };
                do_sig_bf(cur_slot, mt, lg2);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = (mt >> 1) * 16 + gid + j * 8;
            const int c = wid * 16 + (mt & 1) * 8 + t4 * 2;
            const int c8 = (c >> 3) ^ (r & 7);
            __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&s_main.out[r][c8]) + (c & 7);
            *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(s_acc[mt][2 * j] * 0.25f, s_acc[mt][2 * j + 1] * 0.25f);
        }
    }
    __syncthreads();

    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = wid; m_loc < 64; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const int c8 = (lane >> 1) ^ (m_loc & 7);
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(&s_main.out[m_loc][c8])[lane & 1];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            const __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0.x, -448.f), 448.f), fminf(fmaxf(f0.y, -448.f), 448.f)));
            const __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f1.x, -448.f), 448.f), fminf(fmaxf(f1.y, -448.f), 448.f)));
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = uint32_t(p0.__x) | (uint32_t(p1.__x) << 16);
        }
        if constexpr (EMIT_NVFP4_MODE != 0) {
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int row = nvfp4_row_base + m_g;
            const uint16_t pk = astra8_pair(f0.x * inv, f0.y * inv) | (astra8_pair(f1.x * inv, f1.y * inv) << 8);
            if constexpr (EMIT_NVFP4_MODE == 1) {
                const int grp = blk128 * 8 + (lane >> 2);
                if ((lane & 3) == 0) nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
                *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
            } else {
                const int k64 = blk128 * 2 + (lane >> 4);
                reinterpret_cast<uint16_t*>(nvfp4_q)[(static_cast<int64_t>(k64) * nvfp4_m_stride + row) * 16 + (lane & 15)] = pk;
                const uint32_t s0 = sb;
                const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
                const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
                const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
                if ((lane & 15) == 0) {
                    reinterpret_cast<uint32_t*>(nvfp4_s)[static_cast<int64_t>(k64) * nvfp4_m_stride + row] =
                        s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

// W17_PF: Standalone BF16 [M, 2048] -> K-major NVFP4 [32, M_pad, 32B] + [32, M_pad] uint32 scales
__global__ void __launch_bounds__(256, 2)
w17_quant_bf16_to_k64_k(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_q4_k,
    uint8_t* __restrict__ x_s4_k,
    int M, int M_pad
) {
    const int blk128 = blockIdx.x; // 0..15
    const int m0 = blockIdx.y * 64;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch4 = blk128 * 128 + lane * 4;
    const int k64 = blk128 * 2 + (lane >> 4);
    for (int m_loc = wid; m_loc < 64; m_loc += 8) {
        const int row = m0 + m_loc;
        if (row >= M_pad) continue;
        if (row >= M) {
            reinterpret_cast<uint16_t*>(x_q4_k)[(static_cast<int64_t>(k64) * M_pad + row) * 16 + (lane & 15)] = 0u;
            if ((lane & 15) == 0) reinterpret_cast<uint32_t*>(x_s4_k)[static_cast<int64_t>(k64) * M_pad + row] = 0u;
            continue;
        }
        const uint2 bf_u2 = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(row) * 2048 + ch4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
        const __nv_fp8_e4m3 sc(raw);
        const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
        const float sf = static_cast<float>(sc);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        const uint16_t pk = astra8_pair(f0.x * inv, f0.y * inv) | (astra8_pair(f1.x * inv, f1.y * inv) << 8);
        reinterpret_cast<uint16_t*>(x_q4_k)[(static_cast<int64_t>(k64) * M_pad + row) * 16 + (lane & 15)] = pk;
        const uint32_t s0 = sb;
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
        const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
        if ((lane & 15) == 0) {
            reinterpret_cast<uint32_t*>(x_s4_k)[static_cast<int64_t>(k64) * M_pad + row] =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

// W17_PF: Custom sm_121a 128x128xK128 S=2 2-CTA/SM 0-spill NVFP4 GEMM (268.9 TFLOP/s BF16 / 284.1 TFLOP/s FP8).
template <int SWZ_N = 4, bool OUT_FP8 = false, bool HOT_OUT = false>
__global__ void __launch_bounds__(256, 2)
w17_nvf4_k128_k(
    const uint32_t* __restrict__ X_q4_k,
    const uint32_t* __restrict__ X_s4_k,
    const Q4W17K64Block* __restrict__ W,
    void* __restrict__ Y_out,
    int M, int M_pad, int N_blks, int K,
    int X_M_stride = 0, int m_row_off = 0
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int num_n = N_blks >> 2;
    const int num_m = M_pad >> 7;
    const int grp_sz = SWZ_N * num_m;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_n = grp_id * SWZ_N;
    const int w_n = min(SWZ_N, num_n - first_n);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int m_raw = in_grp / w_n;
    const int m_tile = (grp_id & 1) ? (num_m - 1 - m_raw) : m_raw;
    const int n_tile = first_n + (in_grp - m_raw * w_n);

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int n_warp = wid >> 2, m_warp = wid & 3;
    const int m_cta = m_tile * 128;
    const int k128_steps = K >> 7;

    union SharedMem {
        struct {
            alignas(16) uint32_t s_W[2][2][4][32][8];
            alignas(16) uint32_t s_Ws[2][2][4][32];
            alignas(16) uint32_t s_X[2][2][128][8];
            alignas(16) uint32_t s_Xs[2][2][128];
        } main;
        alignas(16) __nv_bfloat16 s_bf16[128][136];
        alignas(16) uint8_t s_fp8[128][144];
    };
    __shared__ SharedMem sm;

    float c[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.0f;

    const int w_ns = wid >> 1, w_hf = wid & 1;
    const int w_nb = n_tile * 4 + w_ns;
    const int w_dst_c4 = (w_hf ^ ((lane >> 2) & 1)) * 4;
    const int x_ml = tid >> 1, x_hi = (tid & 1) * 4;
    const int x_str = (X_M_stride > 0) ? X_M_stride : M_pad;
    const int x_m = m_row_off + m_cta + x_ml;
    const int x_dst_c4 = ((tid & 1) ^ ((x_ml >> 2) & 1)) * 4;
    const int la_r = lane & 15, la_c = ((lane >> 4) ^ ((la_r >> 2) & 1)) * 4;
    const int lb_r = lane & 7, lb_h = (lane >> 3) & 1;

    auto cp_ca_16 = [](void* smem, const void* gmem) {
        unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem) : "memory");
    };
    auto issue_k128 = [&](int st, int k128) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64 = k128 * 2 + sub;
            const Q4W17K64Block* wp = &W[static_cast<int64_t>(k64) * N_blks + w_nb];
            cp_ca_16(&sm.main.s_W[st][sub][w_ns][lane][w_dst_c4],
                     (w_hf == 0) ? (const void*)&wp->wq0[lane] : (const void*)&wp->wq1[lane]);
            if (w_hf == 0 && lane < 8)
                cp_ca_16(&sm.main.s_Ws[st][sub][w_ns][lane * 4], &wp->ws[lane * 4]);
            cp_ca_16(&sm.main.s_X[st][sub][x_ml][x_dst_c4],
                     X_q4_k + (static_cast<int64_t>(k64) * x_str + x_m) * 8 + x_hi);
            if (tid < 32)
                cp_ca_16(&sm.main.s_Xs[st][sub][tid * 4],
                         X_s4_k + static_cast<int64_t>(k64) * x_str + m_row_off + m_cta + tid * 4);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_k128(0, 0);
    const int nb0 = n_warp * 2, m_off = m_warp * 32;
    const int sa_off = gid + (t4 & 1) * 8;

    #pragma unroll 1
    for (int k128 = 0; k128 < k128_steps; ++k128) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int cur = k128 & 1;
        if (k128 + 1 < k128_steps) issue_k128(cur ^ 1, k128 + 1);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t b0[4], b1[4], sb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int mr = m_off + j * 8 + lb_r;
                const int lc = (lb_h ^ ((mr >> 2) & 1)) * 4;
                eng_ldmatrix_x2(b0[j], b1[j], &sm.main.s_X[cur][sub][mr][lc]);
                sb[j] = sm.main.s_Xs[cur][sub][m_off + j * 8 + gid];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ns = nb0 + (i >> 1);
                const int r0 = (i & 1) * 16;
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &sm.main.s_W[cur][sub][ns][r0 + la_r][la_c]);
                const uint32_t sa = sm.main.s_Ws[cur][sub][ns][r0 + sa_off];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                        : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]), "r"(sa), "r"(sb[j]));
                }
            }
        }
    }
    __syncthreads();

    unsigned long long cold = 0;
    if constexpr (HOT_OUT)
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(cold));
    else
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    const int n_base_w = n_warp * 64;
    const int N_out = N_blks * 32;
    const int n_cta = n_tile * 128;

    if constexpr (OUT_FP8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col0 = n_base_w + i * 16 + gid;
            const int col1 = col0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = m_off + j * 8 + t4 * 2;
                uint16_t p0, p1;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(c[i][j][0]), "f"(c[i][j][1]));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(c[i][j][2]), "f"(c[i][j][3]));
                sm.s_fp8[r0    ][col0] = uint8_t(p0 & 0xFFu);
                sm.s_fp8[r0 + 1][col0] = uint8_t(p0 >> 8);
                sm.s_fp8[r0    ][col1] = uint8_t(p1 & 0xFFu);
                sm.s_fp8[r0 + 1][col1] = uint8_t(p1 >> 8);
            }
        }
        __syncthreads();
        const int r_in32 = tid >> 3, c16 = (tid & 7) * 16;
        uint8_t* Y = reinterpret_cast<uint8_t*>(Y_out);
        #pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 32) {
            const int r = r0 + r_in32;
            if (m_cta + r < M) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sm.s_fp8[r][c16]);
                uint8_t* dst = Y + static_cast<int64_t>(m_cta + r) * N_out + n_cta + c16;
                asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(cold) : "memory");
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col0 = n_base_w + i * 16 + gid;
            const int col1 = col0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = m_off + j * 8 + t4 * 2;
                sm.s_bf16[r0    ][col0] = __float2bfloat16_rn(c[i][j][0]);
                sm.s_bf16[r0 + 1][col0] = __float2bfloat16_rn(c[i][j][1]);
                sm.s_bf16[r0    ][col1] = __float2bfloat16_rn(c[i][j][2]);
                sm.s_bf16[r0 + 1][col1] = __float2bfloat16_rn(c[i][j][3]);
            }
        }
        __syncthreads();
        const int r_in16 = tid >> 4, c8 = (tid & 15) * 8;
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_out);
        #pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 16) {
            const int r = r0 + r_in16;
            if (m_cta + r < M) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sm.s_bf16[r][c8]);
                __nv_bfloat16* dst = Y + static_cast<int64_t>(m_cta + r) * N_out + n_cta + c8;
                asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(cold) : "memory");
            }
        }
    }
#endif
}

__device__ __forceinline__ uint32_t w17_e2m1x2_to_bf16x2(uint8_t byte_q, float sf) {
    uint32_t h2;
    const uint32_t b32 = byte_q;
    asm("{\n.reg .b8 q;\ncvt.u8.u32 q, %1;\ncvt.rn.f16x2.e2m1x2 %0, q;\n}" : "=r"(h2) : "r"(b32));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x * sf, f.y * sf);
    uint32_t out;
    memcpy(&out, &b2, 4);
    return out;
}

// W17_PF: L2-hot K-major NVFP4 X_q4_k/X_s4_k x unquantized BF16 W_bf16 -> FP32 (N=64 gdn_ba) / BF16 (N=640 qsa_w_qk).
// Eliminates x_fp8 write+read on 30 GDN layers (1.01 GB/8K) and x_buf write+read on 10 Attn layers (0.67 GB/8K).
template<int N, bool OUT_BF16>
__global__ void __launch_bounds__(256, 3)
w17_xnvf4_wbf16_k(
    const uint32_t* __restrict__ X_q4_k,
    const uint32_t* __restrict__ X_s4_k,
    const __nv_bfloat16* __restrict__ W_bf16,
    void* __restrict__ Y_out,
    int M, int X_M_stride
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    static_assert(N == 64 || N == 640);
    constexpr int BN = (N == 640) ? 128 : 64;
    constexpr int J  = (N == 640) ? 4 : 2;
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * 64;
    const int wm = (wid >> 2) * 32, wn = (wid & 3) * J * 8;
    const int r = t >> 2, c = t & 3;

    __shared__ alignas(16) uint4 sx[2][64][4];
    __shared__ alignas(16) uint4 sw[2][BN][4];
    float4 acc[J][2] = {};

    auto prefetch_w = [&](int k32) {
        #pragma unroll
        for (int j = 0; j < BN; j += 64) {
            const int i = r + j;
            const auto* src = reinterpret_cast<const uint4*>(W_bf16) + static_cast<size_t>(n0 + i) * 256 + k32 * 4 + c;
            eng_cp_async_cg_16(&sw[k32 & 1][i][c ^ ((i >> 1) & 3)], src, true);
        }
        eng_cp_async_commit();
    };

    const int mr = (m0 + r < M) ? (m0 + r) : (M - 1);
    auto load_x_k32 = [&](int k32, uint32_t& q8, uint8_t& sb) {
        const int k64 = k32 >> 1;
        const int half = k32 & 1;
        q8 = X_q4_k[(static_cast<int64_t>(k64) * X_M_stride + mr) * 8 + half * 4 + c];
        const uint32_t s32 = X_s4_k[static_cast<int64_t>(k64) * X_M_stride + mr];
        sb = static_cast<uint8_t>((s32 >> ((half * 2 + (c >> 1)) * 8)) & 0xFFu);
    };

    uint32_t q8_cur; uint8_t sb_cur;
    load_x_k32(0, q8_cur, sb_cur);
    prefetch_w(0);

    #pragma unroll 1
    for (int k32 = 0; k32 < 64; ++k32) {
        const int slot = k32 & 1;
        __nv_fp8_e4m3 sc_fp8; sc_fp8.__x = sb_cur;
        const float sf = static_cast<float>(sc_fp8);
        uint4 bv;
        bv.x = w17_e2m1x2_to_bf16x2(uint8_t(q8_cur),       sf);
        bv.y = w17_e2m1x2_to_bf16x2(uint8_t(q8_cur >> 8),  sf);
        bv.z = w17_e2m1x2_to_bf16x2(uint8_t(q8_cur >> 16), sf);
        bv.w = w17_e2m1x2_to_bf16x2(uint8_t(q8_cur >> 24), sf);
        sx[slot][r][c ^ ((r >> 1) & 3)] = bv;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (k32 < 63) {
            load_x_k32(k32 + 1, q8_cur, sb_cur);
            prefetch_w(k32 + 1);
        }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint4 a[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int xr = wm + i * 16 + (lane & 15);
                eng_ldmatrix_x4(a[i].x, a[i].y, a[i].z, a[i].w,
                                &sx[slot][xr][(kk * 2 + (lane >> 4)) ^ ((xr >> 1) & 3)]);
            }
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const int wr = wn + j * 8 + (lane & 7);
                uint2 b;
                eng_ldmatrix_x2(b.x, b.y, &sw[slot][wr][(kk * 2 + ((lane >> 3) & 1)) ^ ((wr >> 1) & 3)]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto& v = acc[j][i];
                    eng_mma_m16n8k16_f32_bf16(v.x, v.y, v.z, v.w, a[i].x, a[i].y, a[i].z, a[i].w, b.x, b.y);
                }
            }
        }
    }

    if constexpr (OUT_BF16) {
        auto* Y = reinterpret_cast<__nv_bfloat16*>(Y_out);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const int col = n0 + wn + j * 8 + 2 * (lane & 3);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = m0 + wm + 16 * i + (lane >> 2);
                const auto& v = acc[j][i];
                if (row < M)
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(row) * N + col) = __floats2bfloat162_rn(v.x, v.y);
                if (row + 8 < M)
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(row + 8) * N + col) = __floats2bfloat162_rn(v.z, v.w);
            }
        }
    } else {
        auto* Y = reinterpret_cast<float*>(Y_out);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const int col = n0 + wn + j * 8 + 2 * (lane & 3);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = m0 + wm + 16 * i + (lane >> 2);
                const auto& v = acc[j][i];
                if (row < M)
                    *reinterpret_cast<float2*>(Y + static_cast<size_t>(row) * N + col) = make_float2(v.x, v.y);
                if (row + 8 < M)
                    *reinterpret_cast<float2*>(Y + static_cast<size_t>(row + 8) * N + col) = make_float2(v.z, v.w);
            }
        }
    }
#else
    __trap();
#endif
}

// Wave 9, 64 tokens x 256 channels. Two output groups share X, halving
// BF16 low-vector traffic and replicated SiLU work. The double-buffered
// FP8 residual tile is repurposed as BF16 after its final read barrier.
template<bool EMIT_NVFP4_SWZ>
__global__ void __launch_bounds__(512, 1)
w9_hc_up256_k(
    const uint4* __restrict__ W_u4, // [512,8,32] A fragments
    const __nv_fp8_e4m3* __restrict__ hc_low_fp8, // nullable [M, 256] row-major FP8 E4M3
    const __nv_fp8_e4m3* __restrict__ hn_fp8,     // [M, 8192]   row-major FP8 E4M3
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    float ws_up,
    int M,
    int tap_min_row = 0,
    int tap_sink_rows = 0,
    uint8_t* __restrict__ nvfp4_q = nullptr,      // SQUAD-26 WIN 3: prepacked E2M1 [MP, 1024]
    uint8_t* __restrict__ nvfp4_s = nullptr,      // swizzled UE4M3 block-16 scales [MP, 512]
    int nvfp4_row_base = 0,
    uint32_t* __restrict__ mxf4_q = nullptr,      // SQUAD-33: fused native mxf4 E2M1 [MP, 256]
    uint32_t* __restrict__ mxf4_s = nullptr,      // SQUAD-33: packed UE4M3 block-16 scales [MP, 32]
    float* __restrict__ mxf4_sc = nullptr,         // SQUAD-33: per-row token scale
    float mxf4_tok = 1.0f,
    const __nv_bfloat16* __restrict__ hc_low_bf16 = nullptr                          // SQUAD-33: fixed safe token scale
) {

    constexpr int ASTRA=2, m_cnt=64;
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, gid=lane>>2, t4=lane&3;
    const int m0=blockIdx.y*64, blk128=blockIdx.x*2+(wid>>3);
    const int ch_base=blockIdx.x*256+wid*16;
    if (m0+64 > M) return;
    (void)hc_low_fp8;
    __shared__ uint4 s_X[64][16];
    __shared__ alignas(16) union {
        __nv_fp8_e4m3 hn[2][64][256];
        __nv_bfloat16 out[64][256];
    } stage;

    auto issue_cp_hn = [&](int slot, int sb) {
        #pragma unroll
        for (int i=0; i<2; ++i) {
            const int r=i*32+(tid>>4), c=tid&15;
            const auto src = hn_fp8 + (m0+r)*8192 + sb*2048 + blockIdx.x*256 + c*16;
            eng_cp_async_cg_16(&stage.hn[slot][r][(c^(r&7))*16], src, true);
        }
        eng_cp_async_commit();
    };
    issue_cp_hn(0,0);
        // One 16-byte load per lane, no strided uint4 pairs. Store eight FP8s
        // in the exact XOR layout used by the packed FP8 input path.
        #pragma unroll 2
        for (int i=0; i<4; ++i) {
            const int r = 16*i + wid, c = lane >> 1;
            const uint4 v = reinterpret_cast<const uint4*>(hc_low_bf16 + (m0+r)*256)[lane];
            uint2 packed;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const auto x = reinterpret_cast<const __nv_bfloat162*>(&v)[j];
                const auto d = __bfloat1622float2(__hmul2(x, __float2bfloat162_rn(0.25f)));
                const auto z = __floats2bfloat162_rn(eng_silu(d.x), eng_silu(d.y));
                const float2 f = __bfloat1622float2(z);
                const __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x,-448.f),448.f),
                                                     fminf(fmaxf(f.y,-448.f),448.f)));
                reinterpret_cast<uint16_t*>(&packed)[j] = q.__x;
            }
            reinterpret_cast<uint2*>(&s_X[r][c ^ (r & 7)])[lane & 1] = packed;
        }

    __syncthreads();
    float s_acc[8][4] = {};
    #pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
        const int cur_slot = sb & 1;

        const uint4* W_sb = W_u4 + ((sb*2048 + ch_base) >> 4)*256 + lane;
        uint4 pref_w = eng_ld_ca_u4(W_sb);
        float c_acc[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            c_acc[mt][0] = c_acc[mt][1] = c_acc[mt][2] = c_acc[mt][3] = 0.0f;
        }

        #pragma unroll 8
        for (int kt = 0; kt < 8; ++kt) {

            const uint32_t a0 = pref_w.x, a1 = pref_w.y, a2 = pref_w.z, a3 = pref_w.w;
            if (kt + 1 < 8) pref_w = eng_ld_ca_u4(W_sb + (kt+1)*32);

            {
                // Exchange the A/B operands. Same ordered K32 products, but
                // ldmatrix.x4 feeds two MMAs and HN arrives in FP8 pairs.
                const int xr = lane & 15;
                const int xc = (kt*2 + (lane >> 4)) ^ (xr & 7);
                #pragma unroll
                for (int j=0;j<4;++j) {
                    uint32_t x0,x1,x2,x3;
                    eng_ldmatrix_x4(x0,x1,x2,x3,&s_X[16*j+xr][xc]);
                    auto& lo = c_acc[2*j];
                    auto& hi = c_acc[2*j+1];
                    eng_mma_m16n8k32_f32_e4m3(lo[0],lo[1],lo[2],lo[3],x0,x1,x2,x3,a0,a2);
                    eng_mma_m16n8k32_f32_e4m3(hi[0],hi[1],hi[2],hi[3],x0,x1,x2,x3,a1,a3);
                }
            }
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (sb + 1 < 4) {
            // Alternate slot is now guaranteed free (prior sb-1 reads retired at __syncthreads() above);
            // overlaps sb+1's 16 KiB hn_fp8 load across BOTH sb's 32 sigmoids AND sb+1's 64 TC MMAs!
            issue_cp_hn(cur_slot ^ 1, sb + 1);
        }


        {
            #pragma unroll
            for (int mt=0;mt<8;++mt) {
                #pragma unroll
                for (int j=0;j<2;++j) {
                    const int r = (mt>>1)*16 + gid + j*8;
                    const int c = (wid ^ gid)*16 + (mt&1)*8 + t4*2;
                    const auto hn = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(&stage.hn[cur_slot][r][c]));
                    const auto logit = __bfloat1622float2(__floats2bfloat162_rn(
                        c_acc[mt][2*j]*ws_up, c_acc[mt][2*j+1]*ws_up));
                    const auto gate = __floats2bfloat162_rn(eng_sigmoid(logit.x),eng_sigmoid(logit.y));
                    const auto prod = __bfloat1622float2(__hmul2(gate, __float22bfloat162_rn(hn)));
                    s_acc[mt][2*j] += prod.x;
                    s_acc[mt][2*j+1] += prod.y;
                }
            }
        }
    }
    __syncthreads();


    #pragma unroll
    for (int mt=0; mt<8; ++mt) {
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const int r=(mt>>1)*16 + gid + j*8;
            const int c=((wid*2 + (mt&1)) ^ gid)*8 + t4*2;
            *reinterpret_cast<__nv_bfloat162*>(&stage.out[r][c]) =
                __floats2bfloat162_rn(s_acc[mt][2*j]*0.25f,s_acc[mt][2*j+1]*0.25f);
        }
    }
    __syncthreads();
    // 3. Coalesced 128-channel vectorized epilogue (each lane writes 4 contiguous channels = 8B BF16 + 4B FP8!)
    const int ch4 = blk128 * 128 + lane * 4;
    for (int m_loc = (wid & 7); m_loc < m_cnt; m_loc += 8) {
        const int m_g = m0 + m_loc;
        const uint2 bf_u2 = reinterpret_cast<const uint2*>(stage.out[m_loc])[(wid>>3)*32 + (lane ^ ((m_loc&7)<<1))];
        const int64_t x_off = static_cast<int64_t>(m_g) * 2048 + ch4;
        if (x_bf16) {
            *reinterpret_cast<uint2*>(x_bf16 + x_off) = bf_u2;
        }
        if (tap_feats && tap_idx >= 0 && (m_g < tap_sink_rows || m_g >= tap_min_row)) {
            const int64_t t_off = static_cast<int64_t>(m_g) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch4;
            *reinterpret_cast<uint2*>(tap_feats + t_off) = bf_u2;
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bf_u2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        if (x_fp8) {
            auto fp8pair = [](float2 v) {
                const __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(v.x,-448.f),448.f),
                                                   fminf(fmaxf(v.y,-448.f),448.f)));
                return uint32_t(p.__x);
            };
            const uint32_t fp8_u32 = fp8pair(f0) | (fp8pair(f1)<<16);
            *reinterpret_cast<uint32_t*>(x_fp8 + x_off) = fp8_u32;
        }
        if constexpr (EMIT_NVFP4_SWZ) {
            // SQUAD-26 WIN 3: fused VEC16_UE4M3 NVFP4 activation pack.  4 adjacent
            // lanes (lane & 3) own 16 contiguous channels -> one UE4M3 block.
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float raw = fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc(raw);
            const uint8_t sb = *reinterpret_cast<const uint8_t*>(&sc);
            const float sf = static_cast<float>(sc);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const int grp = blk128 * 8 + (lane >> 2);
            const int row = nvfp4_row_base + m_g;
            if ((lane & 3) == 0) {
                nvfp4_s[q4_nvfp4_sf_offset(row, grp, 128)] = sb;
            }
            uint16_t pk;
            if constexpr (ASTRA != 0) {
                pk = astra8_pair(f0.x*inv,f0.y*inv) | (astra8_pair(f1.x*inv,f1.y*inv)<<8);
            } else {
                pk = static_cast<uint16_t>(q4_nvfp4_e2m1(f0.x * inv))
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f0.y * inv)) << 4)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.x * inv)) << 8)
                              | (static_cast<uint16_t>(q4_nvfp4_e2m1(f1.y * inv)) << 12);
            }
            *reinterpret_cast<uint16_t*>(nvfp4_q + static_cast<int64_t>(row) * 1024 + (ch4 >> 1)) = pk;
        }
        if (mxf4_q && mxf4_s && mxf4_sc) {
            eng_emit_mxf4_128ch(f0.x, f0.y, f1.x, f1.y, lane, blk128,
                                nvfp4_row_base + m_g, mxf4_q, mxf4_s, mxf4_sc, mxf4_tok);
        }
    }
}

} // namespace q4_eng
