// ALDRISE Engine Q4 — Qwen4-35B-A3B Architectural Kernels & GQA-8 DFlash2 Attention
// Exact CUDA implementation matching modeling_qwen4_moe.py + SGLang PR #55182:
//   1. Qwen4MoeTextGatedResidual (hc_count=4, hc_lowrank=256, group-2048 RMSNorm 1+w)
//   2. Layer-1 PLE N-gram Embedding (_shift_right_ignore_eos + 16x128 FP8/BF16 gather +
//      norm_key/norm_query/norm_conv + signed-sqrt gate + dilated causal conv1d k=4, dil=3, state=9)
//   3. Qwen4MoeTextQSAIndexer (4Q+1K D=128, 4-tok group mean->norm->group-start RoPE-64,
//      exact sum(relu(q.k))/sqrt(128), exact 4-pass 8-bit radix Top-512, QSA sparse decode & prefill)
//   4. Exact BF16 KV cache option (--kv-dtype bf16) & BF16 Shared Expert (--dense-mode bf16)
//   5. 5L GQA-8 DFlash2 Attention (256 threads = 8 warps = 8 Q heads per KV head, SWA=2048, causal)

#pragma once

#include "q4_core_kernels.cuh"
#include <cuda_fp4.h>
#include <type_traits>
#include "w5_draft.h"

#ifndef Q4_DSPARK_PRELOAD_ROWS
#define Q4_DSPARK_PRELOAD_ROWS 2
#endif

namespace q4_eng {

// ============================================================================
// 1. Qwen4 Hyper-Connection Kernels (hc_count=4, hc_hidden=8192, hc_lowrank=256)
// ============================================================================

// Embed lookup + widen [M, 2048] -> [M, 8192] (4 identical streams).
// Grid: dim3(M, 4), Block: 256 (each thread copies 1 uint4 = 8 BF16 elements).
__global__ void q4_embed_widen_k(
    const __nv_bfloat16* __restrict__ embed_tokens, // [V, 2048]
    const int32_t* __restrict__ tok_ids,            // [M]
    __nv_bfloat16* __restrict__ h_out,              // [M, 8192]
    int M
) {
    const int m = blockIdx.x;
    const int b = blockIdx.y; // 0..3
    const int tid = threadIdx.x; // 0..255
    if (m >= M) return;
    if (g_q4_vis_state.n_spans > 0 && g_q4_vis_state.chunk_pos_base >= 0 &&
        g_q4_vis_state.embeds != nullptr && g_q4_vis_state.spans != nullptr) {
        const uint32_t abs_pos = static_cast<uint32_t>(g_q4_vis_state.chunk_pos_base + m);
        for (int s = 0; s < g_q4_vis_state.n_spans; ++s) {
            const Q4VisSpanDev sp = g_q4_vis_state.spans[s];
            if (abs_pos >= sp.start_pos && abs_pos < sp.start_pos + sp.num_toks) {
                const uint32_t row = sp.emb_off + (abs_pos - sp.start_pos);
                const uint4 v = reinterpret_cast<const uint4*>(g_q4_vis_state.embeds + static_cast<int64_t>(row) * 2048)[tid];
                reinterpret_cast<uint4*>(h_out + static_cast<int64_t>(m) * 8192 + b * 2048)[tid] = v;
                return;
            }
        }
    }
    int32_t tok = tok_ids[m];
    if (tok < 0 || tok >= Q4Plan::VOCAB_SIZE) tok = 0;
    const uint4 v = reinterpret_cast<const uint4*>(embed_tokens + static_cast<int64_t>(tok) * 2048)[tid];
    reinterpret_cast<uint4*>(h_out + static_cast<int64_t>(m) * 8192 + b * 2048)[tid] = v;
}

// Exact Sylvester Hadamard-64 in-register warp butterfly (matches had64_prerot_k2048_scaled_k!)
__device__ __forceinline__ void q4_had64_warp(float& a, float& b, int lane) {
    float t0 = a + b, t1 = a - b;
    a = t0; b = t1;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, s);
        a = (lane & s) ? (oa - a) : (a + oa);
        float ob = __shfl_xor_sync(0xffffffffu, b, s);
        b = (lane & s) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

// Group-2048 RMSNorm (1 + w) over 4 streams [M, 8192] -> hn_bf16 [M, 8192] (+ optional FP8 / per-stream scaled h2 / Had-64 h2).
// Grid: dim3(M, 4), Block: 256 (8 BF16 elements per thread).
__global__ void q4_hc_group_norm_k(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 8192]
    const __nv_bfloat16* __restrict__ norm_w,   // [8192] (1 + w)
    __nv_bfloat16* __restrict__ hn_bf16,        // [M, 8192]
    __nv_fp8_e4m3* __restrict__ hn_fp8,         // nullable [M, 8192]
    int M, float eps, float inv_fp8_scale,
    __half2* __restrict__ hn_h2 = nullptr,      // nullable [M, 4096] (HC Mega-Fusion C!)
    float* __restrict__ hn_sc4 = nullptr,       // nullable [M, 4] (per-stream scale!)
    bool had64_h2 = false                       // Stage 3C: fuse Had-64 rotation for --hc-qtip!
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int m = blockIdx.x;
    const int b = blockIdx.y; // 0..3
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048;
    const uint4 xv = reinterpret_cast<const uint4*>(h_in + off)[tid];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(xb[i]);
        f[2 * i]     = f2.x;
        f[2 * i + 1] = f2.y;
        sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
    }
    sq = eng_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    // Every warp redundantly reduces the 8 partials (identical order -> bit-exact),
    // then broadcasts lane 0: this removes the second __syncthreads() barrier.
    float v = (lane < 8) ? sw[lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    v = __shfl_sync(0xffffffffu, v, 0);
    const float rstd = rsqrtf(v * (1.0f / 2048.0f) + eps);

    const uint4 wv = reinterpret_cast<const uint4*>(norm_w + b * 2048)[tid];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    uint2 op8;
    __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
    float yf_arr[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wb[i]);
        float y0 = f[2 * i]     * rstd * (1.0f + wf.x);
        float y1 = f[2 * i + 1] * rstd * (1.0f + wf.y);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
        ob[i] = b2;
        if (hn_fp8 || (hn_h2 && hn_sc4)) {
            float2 yf = __bfloat1622float2(b2);
            yf_arr[2 * i]     = yf.x;
            yf_arr[2 * i + 1] = yf.y;
            am = fmaxf(am, fmaxf(fabsf(yf.x), fabsf(yf.y)));
            if (hn_fp8) {
                fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(yf.x * inv_fp8_scale);
                fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(yf.y * inv_fp8_scale);
            }
        }
    }
    if (hn_bf16) reinterpret_cast<uint4*>(hn_bf16 + off)[tid] = ov;
    if (hn_fp8) reinterpret_cast<uint2*>(hn_fp8 + off)[tid] = op8;
    if (hn_h2 && hn_sc4) {
        __shared__ float sw_am[8];
        if (had64_h2) {
            __shared__ float s_yf[2048];
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_yf[tid * 8 + i] = yf_arr[i];
            __syncthreads();
            float hv[8];
            float am_h = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int blk64 = wid * 4 + q;
                float a = s_yf[blk64 * 64 + lane];
                float b = s_yf[blk64 * 64 + 32 + lane];
                q4_had64_warp(a, b, lane);
                hv[2 * q]     = a;
                hv[2 * q + 1] = b;
                am_h = fmaxf(am_h, fmaxf(fabsf(a), fabsf(b)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am_h = fmaxf(am_h, __shfl_xor_sync(0xffffffffu, am_h, o));
            if (lane == 0) sw_am[wid] = am_h;
            __syncthreads();
            if (wid == 0) {
                float mx = (lane < 8) ? sw_am[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (lane == 0) {
                    float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                    sw_am[0] = sc;
                    hn_sc4[m * 4 + b] = sc;
                }
            }
            __syncthreads();
            const float inv_sc = 1.0f / sw_am[0];
            __half2* dst = hn_h2 + static_cast<int64_t>(m) * 4096 + b * 1024;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int g = wid * 8 + p;
                const float vs = hv[p] * inv_sc;
                const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
                if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
            }
        } else {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) sw_am[wid] = am;
            __syncthreads();
            if (wid == 0) {
                float mx = (lane < 8) ? sw_am[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (lane == 0) {
                    float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                    sw_am[0] = sc;
                    hn_sc4[m * 4 + b] = sc;
                }
            }
            __syncthreads();
            const float inv_sc = 1.0f / sw_am[0];
            uint4 h2v;
            __half2* h2p = reinterpret_cast<__half2*>(&h2v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2p[i] = __floats2half2_rn(yf_arr[2 * i] * inv_sc, yf_arr[2 * i + 1] * inv_sc);
            }
            reinterpret_cast<uint4*>(hn_h2 + static_cast<int64_t>(m) * 4096 + b * 1024)[tid] = h2v;
        }
    }
}

// Fast fused W_inj [4, 8192] @ hn [M, 8192]^T -> inj [M, 4] BF16 = 2 * sigmoid((W_inj @ hn) / 4).
// For M <= 24: Grid: (4), Block: 256 — streams 64 KB W_inj ONCE across all M tokens (<0.5 us!).
__global__ void q4_hc_winj_smallm_k(
    const __nv_bfloat16* __restrict__ hn,     // [M, 8192]
    const __nv_bfloat16* __restrict__ w_inj,  // [4, 8192]
    __nv_bfloat16* __restrict__ inj_out,      // [M, 4]
    int M
) {
    const int b = blockIdx.x; // 0..3
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + static_cast<int64_t>(b) * 8192);

    float acc[ENG_MAX_TREEWY_M];
    #pragma unroll
    for (int m = 0; m < ENG_MAX_TREEWY_M; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int k = 0; k < 4; ++k) {
        const int c8 = k * 256 + tid; // 256 * 8 = 2048 elems per iter * 4 = 8192
        const uint4 wv = w_row[c8];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const float2 wf2 = __bfloat1622float2(wb[2]);
        const float2 wf3 = __bfloat1622float2(wb[3]);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(hn + static_cast<int64_t>(m) * 8192)[c8];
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
    __shared__ float sw[8];
    for (int m = 0; m < M; ++m) {
        float ws = eng_warp_sum(acc[m]);
        if (lane == 0) sw[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) {
                float lin_bf = __bfloat162float(__float2bfloat16_rn(s));
                inj_out[m * 4 + b] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
            }
        }
        __syncthreads();
    }
}

// Elementwise activation for prefill W_inj output: inj[i] = bf16(2 * sigmoid(inj[i] / 4)).
__global__ void q4_hc_inj_act_k(__nv_bfloat16* __restrict__ inj, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(inj[i]);
        inj[i] = __float2bfloat16_rn(2.0f * eng_sigmoid(v * 0.25f));
    }
}

// Activation between W_down and W_up: u_act = silu(u / 4.0f) -> BF16 (+ optional FP8 / h2 + sc).
// Grid: (M), Block: 256 (exact hc_lowrank=256!).
__global__ void q4_hc_down_silu_k(
    const __nv_bfloat16* __restrict__ u_in,  // [M, 256]
    __nv_bfloat16* __restrict__ u_bf16,      // [M, 256] (may alias u_in)
    __nv_fp8_e4m3* __restrict__ u_fp8,       // nullable [M, 256]
    __half2* __restrict__ u_h2,              // nullable [M, 128]
    float* __restrict__ u_sc,                // nullable [M]
    int M, float inv_fp8_scale
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t idx = static_cast<int64_t>(m) * 256 + tid;
    float v = __bfloat162float(u_in[idx]);
    // Match PyTorch BF16: F.silu(u / 4)
    float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
    __nv_bfloat16 y_bf = __float2bfloat16_rn(eng_silu(v_div4));
    if (u_bf16) u_bf16[idx] = y_bf;
    float yf = __bfloat162float(y_bf);
    if (u_fp8) u_fp8[idx] = eng_f32_to_fp8_clamp(yf * inv_fp8_scale);
    if (u_h2 && u_sc) {
        float am = fabsf(yf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        __shared__ float sw[8];
        if (lane == 0) sw[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) {
                float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                sw[0] = sc;
                u_sc[m] = sc;
            }
        }
        __syncthreads();
        float ys = yf * (1.0f / sw[0]);
        float yp = __shfl_xor_sync(0xffffffffu, ys, 1);
        if ((tid & 1) == 0) {
            u_h2[static_cast<int64_t>(m) * 128 + (tid >> 1)] = __floats2half2_rn(ys, yp);
        }
    }
}

// Fused HC Sigmoid + 4-Stream Mean + Optional FP8/h2/Had-32 + Optional DFlash2 5-Tap Capture!
// Computes: x[m, i] = mean_{b=0..3}( bf16(sigmoid(mix_logits[m, b*2048+i])) * hn[m, b*2048+i] )
// Grid: (M), Block: 256 (8 elements/thread = 2048!).
__global__ void q4_hc_sigmoid_mean_k(
    const __nv_bfloat16* __restrict__ mix_logits, // [M, 8192]
    const __nv_bfloat16* __restrict__ hn,         // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __nv_fp8_e4m3* __restrict__ x_fp8,            // nullable [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240] (DFlash2 5-tap!)
    int tap_idx,                                  // 0..4 when tap_feats != nullptr
    int M, float inv_fp8_scale
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t base8 = static_cast<int64_t>(m) * 8192;
    const int64_t base2 = static_cast<int64_t>(m) * 2048;

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4 mv = reinterpret_cast<const uint4*>(mix_logits + base8 + b * 2048)[tid];
        const uint4 hv = reinterpret_cast<const uint4*>(hn + base8 + b * 2048)[tid];
        const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&mv);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 mf = __bfloat1622float2(mb[i]);
            float2 hf = __bfloat1622float2(hb[i]);
            // Match PyTorch BF16: (torch.sigmoid(mix_logits) * hn).mean(dim=-2)
            float s0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(mf.x)));
            float s1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(mf.y)));
            float p0 = __bfloat162float(__float2bfloat16_rn(s0 * hf.x));
            float p1 = __bfloat162float(__float2bfloat16_rn(s1 * hf.y));
            sum[2 * i]     += p0;
            sum[2 * i + 1] += p1;
        }
    }

    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    uint2 op8;
    __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
    float xf[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(sum[2 * i] * 0.25f, sum[2 * i + 1] * 0.25f);
        ob[i] = b2;
        float2 yf = __bfloat1622float2(b2);
        xf[2 * i]     = yf.x;
        xf[2 * i + 1] = yf.y;
        am = fmaxf(am, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        if (x_fp8) {
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(yf.x * inv_fp8_scale);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(yf.y * inv_fp8_scale);
        }
    }
    reinterpret_cast<uint4*>(x_bf16 + base2)[tid] = ov;
    if (x_fp8) reinterpret_cast<uint2*>(x_fp8 + base2)[tid] = op8;
    if (tap_feats && tap_idx >= 0) {
        reinterpret_cast<uint4*>(tap_feats + static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048)[tid] = ov;
    }
    if (x_h2 && x_sc) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        __shared__ float sw[8];
        if (lane == 0) sw[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) {
                float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                sw[0] = sc;
                x_sc[m] = sc;
            }
        }
        __syncthreads();
        const float inv_sc = 1.0f / sw[0];
        uint4 h2v;
        __half2* h2p = reinterpret_cast<__half2*>(&h2v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h2p[i] = __floats2half2_rn(xf[2 * i] * inv_sc, xf[2 * i + 1] * inv_sc);
        }
        reinterpret_cast<uint4*>(x_h2 + static_cast<int64_t>(m) * 1024)[tid] = h2v;
    }
}

// Fused HC Residual Combine + Optional Next Group-2048 RMSNorm (+ Optional Fusion-C Per-Stream Scaled h2):
//   h_io[m, b*2048 + i] = bf16(h_io[m, b*2048 + i] + bf16(y[m, i] * inj[m, b]))
//   If next_norm_w != nullptr: also writes next_hn_bf16 (and optional next_hn_fp8 / next_hn_h2 + next_hn_sc4)!
// Grid: dim3(M, 4), Block: 256.
// V5.9-SMB: Single-CTA-per-token Large-M Prefill HC Combine + Group-RMSNorm + Fused W_inj!
//   - Reads y_in [M, 2048] ONCE per token instead of 4x across 4 CTAs (-3.84 GB/4K tok)!
//   - Computes W_inj [4, 8192] dot products in-register from newly-quantized hn_fp8 -> zero hn_fp8 DRAM re-read (-2.68 GB/4K tok) & zero extra launch!
// Grid: dim3(M), Block: 256.
__global__ void __launch_bounds__(256, 3)
q4_hc_combine_norm_winj_pf_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048]
    __nv_bfloat16* __restrict__ inj_io,             // [M, 4] (reads old inj at start, writes next inj at end if next_w_inj != nullptr!)
    const __nv_bfloat16* __restrict__ next_norm_w,  // nullable [8192] (1 + w)
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // nullable [M, 8192]
    const __nv_bfloat16* __restrict__ next_w_inj,   // nullable [4, 8192]
    int M, float eps,
    int M_total_hint = 0
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    const bool stream_cs = ((M_total_hint > 0 ? M_total_hint : M) > 512);

    __shared__ float s_iw[4];
    __shared__ float sw[4][8];
    __shared__ float sw_inj[4][8];

    if (y_in != nullptr && tid < 4) {
        s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    }
    uint4 yv = make_uint4(0, 0, 0, 0);
    if (y_in != nullptr) {
        const uint4* y_ptr = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048) + tid;
        yv = stream_cs ? eng_ld_cs_u4(y_ptr) : *y_ptr;
    }
    uint4 hv_all[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4* h_ptr = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
        hv_all[b] = stream_cs ? eng_ld_cs_u4(h_ptr) : *h_ptr;
    }
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const float2 yf0 = __bfloat1622float2(yb[0]);
    const float2 yf1 = __bfloat1622float2(yb[1]);
    const float2 yf2 = __bfloat1622float2(yb[2]);
    const float2 yf3 = __bfloat1622float2(yb[3]);
    const float y_arr[8] = {yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y};
    if (y_in != nullptr) __syncthreads();

    const bool do_norm = (next_norm_w != nullptr && next_hn_fp8 != nullptr);
    uint4 out_h[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float sq = 0.0f;
        if (y_in != nullptr) {
            const float iw = s_iw[b];
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv_all[b]);
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h[b]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 hf = __bfloat1622float2(hb[i]);
                const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(hf.x + p0, hf.y + p1);
                oh[i] = b2;
                if (do_norm) {
                    const float2 nf = __bfloat1622float2(b2);
                    sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
                }
            }
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            if (stream_cs) eng_st_cs_u4(h_dst, out_h[b]);
            else           *h_dst = out_h[b];
        } else {
            out_h[b] = hv_all[b];
            if (do_norm) {
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&out_h[b]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 nf = __bfloat1622float2(hb[i]);
                    sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
                }
            }
        }
        if (do_norm) {
            sq = eng_warp_sum(sq);
            if (lane == 0) sw[b][wid] = sq;
        }
    }
    if (!do_norm) return;

    __syncthreads();
    if (wid < 4) {
        float v = (lane < 8) ? sw[wid][lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[wid][0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float rstd = sw[b][0];
        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&out_h[b]);
        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(oh[i]);
            const float2 wf = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf.x * rstd * (1.0f + wf.x),
                hf.y * rstd * (1.0f + wf.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

        if (next_w_inj != nullptr) {
            const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
            const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
            const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
            const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
            const int w_idx = b * 256 + tid;
            auto dot8 = [&](int row, float& acc) {
                const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192)[w_idx];
                const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
                float2 t;
                t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
                t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
                t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
                t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
            };
            dot8(0, a0); dot8(1, a1); dot8(2, a2); dot8(3, a3);
        }
    }

    if (next_w_inj != nullptr) {
        a0 = eng_warp_sum(a0); a1 = eng_warp_sum(a1); a2 = eng_warp_sum(a2); a3 = eng_warp_sum(a3);
        if (lane == 0) {
            sw_inj[0][wid] = a0; sw_inj[1][wid] = a1; sw_inj[2][wid] = a2; sw_inj[3][wid] = a3;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = ((sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3])) +
                              ((sw_inj[tid][4] + sw_inj[tid][5]) + (sw_inj[tid][6] + sw_inj[tid][7]));
            inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
        }
    }
}

// SQUAD-26 WIN 1b: prefill-only FP16 4-stream Hyper-Connection residual.
__global__ void __launch_bounds__(256, 3)
q4_hc_combine_norm_winj_pf_h16_k(
    __nv_bfloat16* __restrict__ h_io,
    const __half* __restrict__ h_h_in,
    __half* __restrict__ h_h_out,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    int src_h, int dst_h
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    const bool stream_cs = ((M_total_hint > 0 ? M_total_hint : M) > 512);

    __shared__ float s_iw[4];
    __shared__ float sw[4][8];
    __shared__ float sw_inj[4][8];

    float y_arr[8];
    if (y_in != nullptr) {
        if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
        const uint4* y_ptr = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048) + tid;
        const uint4 yv = stream_cs ? eng_ld_cs_u4(y_ptr) : *y_ptr;
        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float2 yf0 = __bfloat1622float2(yb[0]);
        const float2 yf1 = __bfloat1622float2(yb[1]);
        const float2 yf2 = __bfloat1622float2(yb[2]);
        const float2 yf3 = __bfloat1622float2(yb[3]);
        y_arr[0] = yf0.x; y_arr[1] = yf0.y; y_arr[2] = yf1.x; y_arr[3] = yf1.y;
        y_arr[4] = yf2.x; y_arr[5] = yf2.y; y_arr[6] = yf3.x; y_arr[7] = yf3.y;
        __syncthreads();
    }

    const bool do_norm = (next_norm_w != nullptr && next_hn_fp8 != nullptr);
    uint4 out_h[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float hf[8];
        if (src_h) {
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
            const uint4* hp = reinterpret_cast<const uint4*>(h_h_in + off);
            const uint4 hv = stream_cs ? eng_ld_cs_u4(hp) : *hp;
            const __half2* hb = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __half22float2(hb[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
        } else {
            const uint4* h_ptr = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            const uint4 hv = stream_cs ? eng_ld_cs_u4(h_ptr) : *h_ptr;
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
        }
        __nv_bfloat162 b2v[4];
        float b2f[8];
        float sq = 0.0f;
        if (y_in != nullptr) {
            const float iw = s_iw[b];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                b2v[i] = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                const float2 nf = __bfloat1622float2(b2v[i]);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                if (do_norm) sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                b2v[i] = __floats2bfloat162_rn(hf[2 * i], hf[2 * i + 1]);
                const float2 nf = __bfloat1622float2(b2v[i]);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                if (do_norm) sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
        }
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h[b]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = b2v[i];
        if (dst_h) {
            uint4 hv;
            __half2* hh = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) hh[i] = __floats2half2_rn(b2f[2 * i], b2f[2 * i + 1]);
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
            uint4* hdst = reinterpret_cast<uint4*>(h_h_out + off);
            if (stream_cs) eng_st_cs_u4(hdst, hv); else *hdst = hv;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            if (stream_cs) eng_st_cs_u4(h_dst, out_h[b]); else *h_dst = out_h[b];
        }
        if (do_norm) {
            sq = eng_warp_sum(sq);
            if (lane == 0) sw[b][wid] = sq;
        }
    }
    if (!do_norm) return;

    __syncthreads();
    if (wid < 4) {
        float v = (lane < 8) ? sw[wid][lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[wid][0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float rstd = sw[b][0];
        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&out_h[b]);
        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(oh[i]);
            const float2 wf = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf.x * rstd * (1.0f + wf.x),
                hf.y * rstd * (1.0f + wf.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

        if (next_w_inj != nullptr) {
            const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
            const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
            const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
            const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
            const int w_idx = b * 256 + tid;
            auto dot8 = [&](int row, float& acc) {
                const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192)[w_idx];
                const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
                float2 t;
                t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
                t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
                t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
                t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
            };
            dot8(0, a0); dot8(1, a1); dot8(2, a2); dot8(3, a3);
        }
    }

    if (next_w_inj != nullptr) {
        a0 = eng_warp_sum(a0); a1 = eng_warp_sum(a1); a2 = eng_warp_sum(a2); a3 = eng_warp_sum(a3);
        if (lane == 0) {
            sw_inj[0][wid] = a0; sw_inj[1][wid] = a1; sw_inj[2][wid] = a2; sw_inj[3][wid] = a3;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = ((sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3])) +
                              ((sw_inj[tid][4] + sw_inj[tid][5]) + (sw_inj[tid][6] + sw_inj[tid][7]));
            inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
        }
    }
}

__device__ __forceinline__ float q4_pf_fast_dither(uint32_t seed, uint32_t x) {
    x ^= seed;
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return static_cast<float>(x & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f;
}

// SQUAD-26 WIN 1: prefill-only compressed 4-stream Hyper-Connection residual.
//   mode 2 = E4M3 block-32 BF16 scales (36 B / 32 ch)
//   mode 3 = INT8 block-16 BF16 scales RN (36 B / 32 ch)
//   mode 4 = INT8 block-16 BF16 scales fast 32-bit dither
//   mode 5 = INT8 block-32 BF16 scales RN (34 B / 32 ch, fastest)
//   mode 6 = INT8 block-32 BF16 scales fast 32-bit dither
// h_io is read dequantized from h_fp8/h_sc when src_fp8, and the updated
// residual is written back compressed when dst_fp8 (otherwise exact BF16).
// The ring passes the same addresses for compressed inputs and outputs.
// A scale is shared by up to four lanes within one warp.
template<bool RingI8 = false>
__global__ void __launch_bounds__(256, 3)
q4_hc_combine_norm_winj_pf_fp8_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] BF16 residual
    __nv_fp8_e4m3* h_fp8,              // [M, 8192] compressed residual (fp8 or int8)
    const __nv_bfloat16* h_sc,         // [M, 256 or 512] BF16 scales
    __nv_fp8_e4m3* h_fp8_out,          // [M, 8192] compressed residual output
    __nv_bfloat16* h_sc_out,           // [M, 256 or 512] BF16 scales output
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048]
    __nv_bfloat16* __restrict__ inj_io,             // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w,  // nullable [8192]
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // nullable [M, 8192]
    const __nv_bfloat16* __restrict__ next_w_inj,   // nullable [4, 8192]
    int M, float eps, int M_total_hint,
    int src_fp8, int dst_fp8, int mode
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    if constexpr (RingI8) { mode = 5; src_fp8 = 1; dst_fp8 = 1; }
    const bool i8_mode  = (mode >= 3);
    const bool i8_b32   = (mode == 5 || mode == 6);
    const bool dither   = (mode == 4 || mode == 6);
    const int sc_stride = i8_b32 ? 256 : (i8_mode ? 512 : 256);
    const bool stream_cs = ((M_total_hint > 0 ? M_total_hint : M) > 512) && !src_fp8;

    __shared__ float s_iw[4];
    __shared__ float sw[4][8];
    __shared__ float sw_inj[4][8];

    float y_arr[8];
    if (RingI8 || y_in != nullptr) {
        if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
        const uint4* y_ptr = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048) + tid;
        const uint4 yv = stream_cs ? eng_ld_cs_u4(y_ptr) : *y_ptr;
        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float2 yf0 = __bfloat1622float2(yb[0]);
        const float2 yf1 = __bfloat1622float2(yb[1]);
        const float2 yf2 = __bfloat1622float2(yb[2]);
        const float2 yf3 = __bfloat1622float2(yb[3]);
        y_arr[0] = yf0.x; y_arr[1] = yf0.y; y_arr[2] = yf1.x; y_arr[3] = yf1.y;
        y_arr[4] = yf2.x; y_arr[5] = yf2.y; y_arr[6] = yf3.x; y_arr[7] = yf3.y;
        __syncthreads();
    }

    const bool do_norm = RingI8 || (next_norm_w != nullptr && next_hn_fp8 != nullptr);
    uint4 out_h[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float hf[8];
        if (src_fp8) {
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
            if (i8_mode) {
                const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off);
                const float sc = __bfloat162float(h_sc[static_cast<int64_t>(m) * sc_stride + b * (i8_b32 ? 64 : 128) + (tid >> (i8_b32 ? 2 : 1))]);
                const int8_t* q8 = reinterpret_cast<const int8_t*>(&q);
                #pragma unroll
                for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc;
            } else {
                const uint2 q = *reinterpret_cast<const uint2*>(h_fp8 + off);
                const float sc = __bfloat162float(h_sc[static_cast<int64_t>(m) * sc_stride + b * 64 + (tid >> 2)]);
                __half2 hp0[2], hp1[2];
                eng_unpack4_fp8_h2_hw(q.x, hp0);
                eng_unpack4_fp8_h2_hw(q.y, hp1);
                const float2 f0 = __half22float2(hp0[0]), f1 = __half22float2(hp0[1]);
                const float2 f2 = __half22float2(hp1[0]), f3 = __half22float2(hp1[1]);
                hf[0] = f0.x * sc; hf[1] = f0.y * sc; hf[2] = f1.x * sc; hf[3] = f1.y * sc;
                hf[4] = f2.x * sc; hf[5] = f2.y * sc; hf[6] = f3.x * sc; hf[7] = f3.y * sc;
            }
        } else {
            const uint4* h_ptr = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            const uint4 hv = stream_cs ? eng_ld_cs_u4(h_ptr) : *h_ptr;
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
        }
        __nv_bfloat162 b2v[4];
        float b2f[8];
        float sq = 0.0f;
        if (RingI8 || y_in != nullptr) {
            const float iw = s_iw[b];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                b2v[i] = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                const float2 nf = __bfloat1622float2(b2v[i]);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                if (do_norm) sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                b2v[i] = __floats2bfloat162_rn(hf[2 * i], hf[2 * i + 1]);
                const float2 nf = __bfloat1622float2(b2v[i]);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                if (do_norm) sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
        }
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h[b]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = b2v[i];
        if (dst_fp8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
            // Finish all scale reads before any aliased scale write.
            if (src_fp8) __syncwarp();
            if (i8_mode) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                if (i8_b32) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                      : __float2bfloat16(0.0f);
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if ((tid & (i8_b32 ? 3 : 1)) == 0) {
                    h_sc_out[static_cast<int64_t>(m) * sc_stride + b * (i8_b32 ? 64 : 128) + (tid >> (i8_b32 ? 2 : 1))] = scb;
                }
                int8_t qv[8];
                const uint64_t stream = (static_cast<uint64_t>(m) * 8192ull + b * 2048ull + tid * 8ull);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float d = 0.0f;
                    if (dither) d = q4_pf_fast_dither(static_cast<uint32_t>(stream), static_cast<uint32_t>(i));
                    int qi = __float2int_rn(b2f[i] * inv + d);
                    qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
                }
                const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(h_fp8_out) + off) = *reinterpret_cast<const uint2*>(qv);
            } else {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.004f / 448.0f), 1e-30f))
                                                : __float2bfloat16(0.0f);
                const float inv = (am > 0.0f) ? (1.0f / __bfloat162float(scb)) : 0.0f;
                if ((tid & 3) == 0) {
                    h_sc_out[static_cast<int64_t>(m) * sc_stride + b * 64 + (tid >> 2)] = scb;
                }
                uint32_t qw[2];
                __nv_fp8_e4m3* q8 = reinterpret_cast<__nv_fp8_e4m3*>(qw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) q8[i] = eng_f32_to_fp8_clamp(b2f[i] * inv);
                const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                reinterpret_cast<uint2*>(h_fp8_out + off)[0] = make_uint2(qw[0], qw[1]);
            }
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            if (stream_cs) eng_st_cs_u4(h_dst, out_h[b]);
            else           *h_dst = out_h[b];
        }
        if (do_norm) {
            sq = eng_warp_sum(sq);
            if (lane == 0) sw[b][wid] = sq;
        }
    }
    if (!do_norm) return;

    __syncthreads();
    if (wid < 4) {
        float v = (lane < 8) ? sw[wid][lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[wid][0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float rstd = sw[b][0];
        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&out_h[b]);
        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(oh[i]);
            const float2 wf = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf.x * rstd * (1.0f + wf.x),
                hf.y * rstd * (1.0f + wf.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

        if (RingI8 || next_w_inj != nullptr) {
            const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
            const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
            const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
            const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
            const int w_idx = b * 256 + tid;
            auto dot8 = [&](int row, float& acc) {
                const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192)[w_idx];
                const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
                float2 t;
                t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
                t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
                t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
                t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
            };
            dot8(0, a0); dot8(1, a1); dot8(2, a2); dot8(3, a3);
        }
    }

    if (RingI8 || next_w_inj != nullptr) {
        a0 = eng_warp_sum(a0); a1 = eng_warp_sum(a1); a2 = eng_warp_sum(a2); a3 = eng_warp_sum(a3);
        if (lane == 0) {
            sw_inj[0][wid] = a0; sw_inj[1][wid] = a1; sw_inj[2][wid] = a2; sw_inj[3][wid] = a3;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = ((sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3])) +
                              ((sw_inj[tid][4] + sw_inj[tid][5]) + (sw_inj[tid][6] + sw_inj[tid][7]));
            inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
        }
    }
}

template<bool MOE>
__global__ void w8c_hc_combine_norm_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ inj,          // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w,  // nullable [8192] (1 + w)
    __nv_bfloat16* __restrict__ next_hn_bf16,       // nullable [M, 8192]
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // nullable [M, 8192]
    int M, float eps, float inv_fp8_scale,
    __half2* __restrict__ next_hn_h2 = nullptr,     // nullable [M, 4096] (HC Mega-Fusion C!)
    float* __restrict__ next_hn_sc4 = nullptr,      // nullable [M, 4]
    bool had64_h2 = false,                          // Stage 3C: fuse Had-64 rotation for --hc-qtip!
    const float* __restrict__ y_part3 = nullptr,    // sm_120a: nullable [3, M, 2048] Split-K=3 dense out!
    const __nv_bfloat16* __restrict__ moe_slots = nullptr, // sm_120a: nullable [M, 8, 2048] fused MoE combine!
    const int32_t* __restrict__ moe_tids = nullptr,        // sm_120a: nullable [M, 8]
    const float* __restrict__ sh_down_f32 = nullptr,       // sm_120a: nullable [M, 2048] overlapped shared out!
    const float* __restrict__ sh_gate_sig = nullptr,       // sm_120a: nullable [M]
    const __half* __restrict__ y_part2_rs = nullptr,       // V5.6 sm_121a: nullable [2048] bit-exact Split-K=2/4 QTIP W_rs!
    int y_part_sk = 2                                      // V5.6 sm_121a: 2 or 4 splits when y_part2_rs != nullptr
) {
    const int b = blockIdx.x; // 0..3 (Increment E4: all 4 streams of token m run concurrently -> 4x L2 broadcast of y_in!)
    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
    const int64_t y_off = static_cast<int64_t>(m) * 2048;
    // Static weight preload before PDL wait (overlaps with producer tail!)
    const uint4 nw_pre = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
    const uint4 rs_pre = !MOE && y_part2_rs ? reinterpret_cast<const uint4*>(y_part2_rs)[tid] : make_uint4(0, 0, 0, 0);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const float iw = __bfloat162float(inj[m * 4 + b]);
    const uint4 hv = reinterpret_cast<const uint4*>(h_io + h_off)[tid];
    uint4 yv;
    if (!MOE && y_part3 && y_part2_rs) {
        const int64_t sp_s = static_cast<int64_t>(M) * 2048;
        const int64_t base4 = (y_off >> 2) + tid * 2;
        const float4 p0a = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 0];
        const float4 p1a = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 0];
        const float4 p0b = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 1];
        const float4 p1b = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 1];
        const __half2* rsh = reinterpret_cast<const __half2*>(&rs_pre);
        const float2 rs0 = __half22float2(rsh[0]);
        const float2 rs1 = __half22float2(rsh[1]);
        const float2 rs2 = __half22float2(rsh[2]);
        const float2 rs3 = __half22float2(rsh[3]);
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        if (y_part_sk == 4) {
            const float4 p2a = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 0];
            const float4 p3a = reinterpret_cast<const float4*>(y_part3 + 3 * sp_s)[base4 + 0];
            const float4 p2b = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 1];
            const float4 p3b = reinterpret_cast<const float4*>(y_part3 + 3 * sp_s)[base4 + 1];
            yp[0] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0a.x, p1a.x), __fadd_rn(p2a.x, p3a.x)), rs0.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0a.y, p1a.y), __fadd_rn(p2a.y, p3a.y)), rs0.y));
            yp[1] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0a.z, p1a.z), __fadd_rn(p2a.z, p3a.z)), rs1.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0a.w, p1a.w), __fadd_rn(p2a.w, p3a.w)), rs1.y));
            yp[2] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0b.x, p1b.x), __fadd_rn(p2b.x, p3b.x)), rs2.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0b.y, p1b.y), __fadd_rn(p2b.y, p3b.y)), rs2.y));
            yp[3] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0b.z, p1b.z), __fadd_rn(p2b.z, p3b.z)), rs3.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0b.w, p1b.w), __fadd_rn(p2b.w, p3b.w)), rs3.y));
        } else {
            yp[0] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0a.x, p1a.x), rs0.x), __fmul_rn(__fadd_rn(p0a.y, p1a.y), rs0.y));
            yp[1] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0a.z, p1a.z), rs1.x), __fmul_rn(__fadd_rn(p0a.w, p1a.w), rs1.y));
            yp[2] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0b.x, p1b.x), rs2.x), __fmul_rn(__fadd_rn(p0b.y, p1b.y), rs2.y));
            yp[3] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0b.z, p1b.z), rs3.x), __fmul_rn(__fadd_rn(p0b.w, p1b.w), rs3.y));
        }
    } else if (!MOE && y_part3) {
        const int64_t sp_s = static_cast<int64_t>(M) * 2048;
        const int64_t base4 = (y_off >> 2) + tid * 2;
        const float4 p0a = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 0];
        const float4 p1a = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 0];
        const float4 p2a = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 0];
        const float4 p0b = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 1];
        const float4 p1b = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 1];
        const float4 p2b = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 1];
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        yp[0] = __floats2bfloat162_rn((p0a.x + p1a.x) + p2a.x, (p0a.y + p1a.y) + p2a.y);
        yp[1] = __floats2bfloat162_rn((p0a.z + p1a.z) + p2a.z, (p0a.w + p1a.w) + p2a.w);
        yp[2] = __floats2bfloat162_rn((p0b.x + p1b.x) + p2b.x, (p0b.y + p1b.y) + p2b.y);
        yp[3] = __floats2bfloat162_rn((p0b.z + p1b.z) + p2b.z, (p0b.w + p1b.w) + p2b.w);
    } else if (MOE && moe_slots && moe_tids && sh_down_f32 && sh_gate_sig) {
        const int32_t* tids = moe_tids + m * 8;
        const __nv_bfloat16* slot_m = moe_slots + static_cast<int64_t>(m) * 8 * 2048;
        float s0[8] = {0}, s1[8] = {0}, s2[8] = {0}, s3[8] = {0};
        float s4[8] = {0}, s5[8] = {0}, s6[8] = {0}, s7[8] = {0};
        auto load_slot = [&](int k, float dst[8]) {
            if (tids[k] >= 0) {
                const uint4 sv = reinterpret_cast<const uint4*>(slot_m + k * 2048)[tid];
                const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                float2 f0 = __bfloat1622float2(sb2[0]); float2 f1 = __bfloat1622float2(sb2[1]);
                float2 f2 = __bfloat1622float2(sb2[2]); float2 f3 = __bfloat1622float2(sb2[3]);
                dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
                dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
            }
        };
        load_slot(0, s0); load_slot(1, s1); load_slot(2, s2); load_slot(3, s3);
        load_slot(4, s4); load_slot(5, s5); load_slot(6, s6); load_slot(7, s7);
        float r0 = ((s0[0] + s1[0]) + (s2[0] + s3[0])) + ((s4[0] + s5[0]) + (s6[0] + s7[0]));
        float r1 = ((s0[1] + s1[1]) + (s2[1] + s3[1])) + ((s4[1] + s5[1]) + (s6[1] + s7[1]));
        float r2 = ((s0[2] + s1[2]) + (s2[2] + s3[2])) + ((s4[2] + s5[2]) + (s6[2] + s7[2]));
        float r3 = ((s0[3] + s1[3]) + (s2[3] + s3[3])) + ((s4[3] + s5[3]) + (s6[3] + s7[3]));
        float r4 = ((s0[4] + s1[4]) + (s2[4] + s3[4])) + ((s4[4] + s5[4]) + (s6[4] + s7[4]));
        float r5 = ((s0[5] + s1[5]) + (s2[5] + s3[5])) + ((s4[5] + s5[5]) + (s6[5] + s7[5]));
        float r6 = ((s0[6] + s1[6]) + (s2[6] + s3[6])) + ((s4[6] + s5[6]) + (s6[6] + s7[6]));
        float r7 = ((s0[7] + s1[7]) + (s2[7] + s3[7])) + ((s4[7] + s5[7]) + (s6[7] + s7[7]));
        const float gs = sh_gate_sig[m];
        const float4 sh0 = reinterpret_cast<const float4*>(sh_down_f32 + y_off)[tid * 2 + 0];
        const float4 sh1 = reinterpret_cast<const float4*>(sh_down_f32 + y_off)[tid * 2 + 1];
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        yp[0] = __floats2bfloat162_rn(__fadd_rn(r0, __fmul_rn(sh0.x, gs)), __fadd_rn(r1, __fmul_rn(sh0.y, gs)));
        yp[1] = __floats2bfloat162_rn(__fadd_rn(r2, __fmul_rn(sh0.z, gs)), __fadd_rn(r3, __fmul_rn(sh0.w, gs)));
        yp[2] = __floats2bfloat162_rn(__fadd_rn(r4, __fmul_rn(sh1.x, gs)), __fadd_rn(r5, __fmul_rn(sh1.y, gs)));
        yp[3] = __floats2bfloat162_rn(__fadd_rn(r6, __fmul_rn(sh1.z, gs)), __fadd_rn(r7, __fmul_rn(sh1.w, gs)));
    } else {
        yv = reinterpret_cast<const uint4*>(y_in + y_off)[tid];
    }
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);

    uint4 out_h;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h);
    float f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 hf = __bfloat1622float2(hb[i]);
        float2 yf = __bfloat1622float2(yb[i]);
        float p0 = __bfloat162float(__float2bfloat16_rn(yf.x * iw));
        float p1 = __bfloat162float(__float2bfloat16_rn(yf.y * iw));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(hf.x + p0, hf.y + p1);
        oh[i] = b2;
        {
            float2 nf = __bfloat1622float2(b2);
            f[2 * i]     = nf.x;
            f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
    }
    reinterpret_cast<uint4*>(h_io + h_off)[tid] = out_h;


    // Keep the reference's eight-warp summation order. Each warp repeats
    // the last three additions and broadcasts lane zero, saving a barrier.
    __shared__ float sums[8], maxima[8];
    sq = eng_warp_sum(sq);
    if (!lane) sums[wid] = sq;
    __syncthreads();
    float total = lane < 8 ? sums[lane] : 0.f;
    #pragma unroll
    for (int s = 4; s; s >>= 1) total += __shfl_xor_sync(0xffffffffu, total, s);
    const float rstd = rsqrtf(__shfl_sync(0xffffffffu, total, 0) * (1.f/2048.f) + eps);
    uint4 norm;
    float v[8];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const float2 wf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw_pre)[i]);
        const __nv_bfloat162 n = __floats2bfloat162_rn(
            f[2*i] * rstd * (1.f + wf.x), f[2*i+1] * rstd * (1.f + wf.y));
        reinterpret_cast<__nv_bfloat162*>(&norm)[i] = n;
        const float2 pair = __bfloat1622float2(n);
        v[2*i] = pair.x;
        v[2*i+1] = pair.y;
    }
    reinterpret_cast<uint4*>(next_hn_bf16 + h_off)[tid] = norm;

    // Each group of eight lanes already owns one contiguous 64-wide block.
    // The reference uses butterflies 32,1,2,4,8,16 in this order. Move the
    // three low bits inside each lane and keep the high bits in shuffles.
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, v[i], 4);
        v[i] = (lane & 4) ? other - v[i] : v[i] + other;
    }
    #pragma unroll
    for (int s=1; s<=4; s*=2) {
        #pragma unroll
        for (int i=0; i<8; ++i) if ((i & s) == 0) {
            const float lo = v[i], hi = v[i+s];
            v[i] = lo + hi;
            v[i+s] = lo - hi;
        }
    }
    #pragma unroll
    for (int s=1; s<=2; s*=2) {
        #pragma unroll
        for (int i=0; i<8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], s);
            v[i] = (lane & s) ? other - v[i] : v[i] + other;
        }
    }
    float amax = 0.f;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        v[i] *= .125f;
        amax = fmaxf(amax, fabsf(v[i]));
    }
    // Nonnegative float magnitudes have unsigned-integer ordering.
    const unsigned wm = __reduce_max_sync(0xffffffffu, __float_as_uint(amax));
    if (!lane) maxima[wid] = __uint_as_float(wm);
    __syncthreads();
    const unsigned mx = __reduce_max_sync(0xffffffffu,
        lane < 8 ? __float_as_uint(maxima[lane]) : 0u);
    const float sc = fmaxf(__uint_as_float(mx) * (1.f/512.f), 1.e-6f);
    if (!tid) next_hn_sc4[m * 4 + b] = sc;
    const float inv = 1.f / sc;
    uint4 packed;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        reinterpret_cast<__half2*>(&packed)[i] = __floats2half2_rn(v[2*i]*inv, v[2*i+1]*inv);
    }
    reinterpret_cast<uint4*>(next_hn_h2 + h_off/2)[tid] = packed;
}

__global__ void q4_hc_combine_norm_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ inj,          // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w,  // nullable [8192] (1 + w)
    __nv_bfloat16* __restrict__ next_hn_bf16,       // nullable [M, 8192]
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // nullable [M, 8192]
    int M, float eps, float inv_fp8_scale,
    __half2* __restrict__ next_hn_h2 = nullptr,     // nullable [M, 4096] (HC Mega-Fusion C!)
    float* __restrict__ next_hn_sc4 = nullptr,      // nullable [M, 4]
    bool had64_h2 = false,                          // Stage 3C: fuse Had-64 rotation for --hc-qtip!
    const float* __restrict__ y_part3 = nullptr,    // sm_120a: nullable [3, M, 2048] Split-K=3 dense out!
    const __nv_bfloat16* __restrict__ moe_slots = nullptr, // sm_120a: nullable [M, 8, 2048] fused MoE combine!
    const int32_t* __restrict__ moe_tids = nullptr,        // sm_120a: nullable [M, 8]
    const float* __restrict__ sh_down_f32 = nullptr,       // sm_120a: nullable [M, 2048] overlapped shared out!
    const float* __restrict__ sh_gate_sig = nullptr,       // sm_120a: nullable [M]
    const __half* __restrict__ y_part2_rs = nullptr,       // V5.6 sm_121a: nullable [2048] bit-exact Split-K=2/4 QTIP W_rs!
    int y_part_sk = 2                                      // V5.6 sm_121a: 2 or 4 splits when y_part2_rs != nullptr
) {
    const int b = blockIdx.x; // 0..3 (Increment E4: all 4 streams of token m run concurrently -> 4x L2 broadcast of y_in!)
    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
    const int64_t y_off = static_cast<int64_t>(m) * 2048;
    // Static weight preload before PDL wait (overlaps with producer tail!)
    const uint4 nw_pre = next_norm_w ? reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid] : make_uint4(0, 0, 0, 0);
    const uint4 rs_pre = y_part2_rs ? reinterpret_cast<const uint4*>(y_part2_rs)[tid] : make_uint4(0, 0, 0, 0);

    ENG_PDL_WAIT();
    // 32 CTAs on 188 SMs -> trigger next kernel (hc_down_inj, 144 CTAs) immediately to preload W_down on the 156 free SMs!
    ENG_PDL_TRIGGER();
    const float iw = __bfloat162float(inj[m * 4 + b]);
    const uint4 hv = reinterpret_cast<const uint4*>(h_io + h_off)[tid];
    uint4 yv;
    if (y_part3 && y_part2_rs) {
        const int64_t sp_s = static_cast<int64_t>(M) * 2048;
        const int64_t base4 = (y_off >> 2) + tid * 2;
        const float4 p0a = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 0];
        const float4 p1a = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 0];
        const float4 p0b = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 1];
        const float4 p1b = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 1];
        const __half2* rsh = reinterpret_cast<const __half2*>(&rs_pre);
        const float2 rs0 = __half22float2(rsh[0]);
        const float2 rs1 = __half22float2(rsh[1]);
        const float2 rs2 = __half22float2(rsh[2]);
        const float2 rs3 = __half22float2(rsh[3]);
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        if (y_part_sk == 4) {
            const float4 p2a = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 0];
            const float4 p3a = reinterpret_cast<const float4*>(y_part3 + 3 * sp_s)[base4 + 0];
            const float4 p2b = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 1];
            const float4 p3b = reinterpret_cast<const float4*>(y_part3 + 3 * sp_s)[base4 + 1];
            yp[0] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0a.x, p1a.x), __fadd_rn(p2a.x, p3a.x)), rs0.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0a.y, p1a.y), __fadd_rn(p2a.y, p3a.y)), rs0.y));
            yp[1] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0a.z, p1a.z), __fadd_rn(p2a.z, p3a.z)), rs1.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0a.w, p1a.w), __fadd_rn(p2a.w, p3a.w)), rs1.y));
            yp[2] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0b.x, p1b.x), __fadd_rn(p2b.x, p3b.x)), rs2.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0b.y, p1b.y), __fadd_rn(p2b.y, p3b.y)), rs2.y));
            yp[3] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(__fadd_rn(p0b.z, p1b.z), __fadd_rn(p2b.z, p3b.z)), rs3.x),
                                          __fmul_rn(__fadd_rn(__fadd_rn(p0b.w, p1b.w), __fadd_rn(p2b.w, p3b.w)), rs3.y));
        } else {
            yp[0] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0a.x, p1a.x), rs0.x), __fmul_rn(__fadd_rn(p0a.y, p1a.y), rs0.y));
            yp[1] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0a.z, p1a.z), rs1.x), __fmul_rn(__fadd_rn(p0a.w, p1a.w), rs1.y));
            yp[2] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0b.x, p1b.x), rs2.x), __fmul_rn(__fadd_rn(p0b.y, p1b.y), rs2.y));
            yp[3] = __floats2bfloat162_rn(__fmul_rn(__fadd_rn(p0b.z, p1b.z), rs3.x), __fmul_rn(__fadd_rn(p0b.w, p1b.w), rs3.y));
        }
    } else if (y_part3) {
        const int64_t sp_s = static_cast<int64_t>(M) * 2048;
        const int64_t base4 = (y_off >> 2) + tid * 2;
        const float4 p0a = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 0];
        const float4 p1a = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 0];
        const float4 p2a = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 0];
        const float4 p0b = reinterpret_cast<const float4*>(y_part3 + 0 * sp_s)[base4 + 1];
        const float4 p1b = reinterpret_cast<const float4*>(y_part3 + 1 * sp_s)[base4 + 1];
        const float4 p2b = reinterpret_cast<const float4*>(y_part3 + 2 * sp_s)[base4 + 1];
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        yp[0] = __floats2bfloat162_rn((p0a.x + p1a.x) + p2a.x, (p0a.y + p1a.y) + p2a.y);
        yp[1] = __floats2bfloat162_rn((p0a.z + p1a.z) + p2a.z, (p0a.w + p1a.w) + p2a.w);
        yp[2] = __floats2bfloat162_rn((p0b.x + p1b.x) + p2b.x, (p0b.y + p1b.y) + p2b.y);
        yp[3] = __floats2bfloat162_rn((p0b.z + p1b.z) + p2b.z, (p0b.w + p1b.w) + p2b.w);
    } else if (moe_slots && moe_tids && sh_down_f32 && sh_gate_sig) {
        const int32_t* tids = moe_tids + m * 8;
        const __nv_bfloat16* slot_m = moe_slots + static_cast<int64_t>(m) * 8 * 2048;
        float s0[8] = {0}, s1[8] = {0}, s2[8] = {0}, s3[8] = {0};
        float s4[8] = {0}, s5[8] = {0}, s6[8] = {0}, s7[8] = {0};
        auto load_slot = [&](int k, float dst[8]) {
            if (tids[k] >= 0) {
                const uint4 sv = reinterpret_cast<const uint4*>(slot_m + k * 2048)[tid];
                const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                float2 f0 = __bfloat1622float2(sb2[0]); float2 f1 = __bfloat1622float2(sb2[1]);
                float2 f2 = __bfloat1622float2(sb2[2]); float2 f3 = __bfloat1622float2(sb2[3]);
                dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
                dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
            }
        };
        load_slot(0, s0); load_slot(1, s1); load_slot(2, s2); load_slot(3, s3);
        load_slot(4, s4); load_slot(5, s5); load_slot(6, s6); load_slot(7, s7);
        float r0 = ((s0[0] + s1[0]) + (s2[0] + s3[0])) + ((s4[0] + s5[0]) + (s6[0] + s7[0]));
        float r1 = ((s0[1] + s1[1]) + (s2[1] + s3[1])) + ((s4[1] + s5[1]) + (s6[1] + s7[1]));
        float r2 = ((s0[2] + s1[2]) + (s2[2] + s3[2])) + ((s4[2] + s5[2]) + (s6[2] + s7[2]));
        float r3 = ((s0[3] + s1[3]) + (s2[3] + s3[3])) + ((s4[3] + s5[3]) + (s6[3] + s7[3]));
        float r4 = ((s0[4] + s1[4]) + (s2[4] + s3[4])) + ((s4[4] + s5[4]) + (s6[4] + s7[4]));
        float r5 = ((s0[5] + s1[5]) + (s2[5] + s3[5])) + ((s4[5] + s5[5]) + (s6[5] + s7[5]));
        float r6 = ((s0[6] + s1[6]) + (s2[6] + s3[6])) + ((s4[6] + s5[6]) + (s6[6] + s7[6]));
        float r7 = ((s0[7] + s1[7]) + (s2[7] + s3[7])) + ((s4[7] + s5[7]) + (s6[7] + s7[7]));
        const float gs = sh_gate_sig[m];
        const float4 sh0 = reinterpret_cast<const float4*>(sh_down_f32 + y_off)[tid * 2 + 0];
        const float4 sh1 = reinterpret_cast<const float4*>(sh_down_f32 + y_off)[tid * 2 + 1];
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        yp[0] = __floats2bfloat162_rn(__fadd_rn(r0, __fmul_rn(sh0.x, gs)), __fadd_rn(r1, __fmul_rn(sh0.y, gs)));
        yp[1] = __floats2bfloat162_rn(__fadd_rn(r2, __fmul_rn(sh0.z, gs)), __fadd_rn(r3, __fmul_rn(sh0.w, gs)));
        yp[2] = __floats2bfloat162_rn(__fadd_rn(r4, __fmul_rn(sh1.x, gs)), __fadd_rn(r5, __fmul_rn(sh1.y, gs)));
        yp[3] = __floats2bfloat162_rn(__fadd_rn(r6, __fmul_rn(sh1.z, gs)), __fadd_rn(r7, __fmul_rn(sh1.w, gs)));
    } else {
        yv = reinterpret_cast<const uint4*>(y_in + y_off)[tid];
    }
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);

    uint4 out_h;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h);
    float f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 hf = __bfloat1622float2(hb[i]);
        float2 yf = __bfloat1622float2(yb[i]);
        float p0 = __bfloat162float(__float2bfloat16_rn(yf.x * iw));
        float p1 = __bfloat162float(__float2bfloat16_rn(yf.y * iw));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(hf.x + p0, hf.y + p1);
        oh[i] = b2;
        if (next_norm_w) {
            float2 nf = __bfloat1622float2(b2);
            f[2 * i]     = nf.x;
            f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
    }
    reinterpret_cast<uint4*>(h_io + h_off)[tid] = out_h;

    if (next_norm_w && (next_hn_bf16 || next_hn_fp8)) {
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
        const float rstd = sw[0];
        const uint4 wv = nw_pre;
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 nov;
        __nv_bfloat162* nob = reinterpret_cast<__nv_bfloat162*>(&nov);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        float nf_arr[8];
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wb[i]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                f[2 * i]     * rstd * (1.0f + wf.x),
                f[2 * i + 1] * rstd * (1.0f + wf.y));
            nob[i] = b2;
            if (next_hn_fp8 || (next_hn_h2 && next_hn_sc4)) {
                float2 nf = __bfloat1622float2(b2);
                nf_arr[2 * i]     = nf.x;
                nf_arr[2 * i + 1] = nf.y;
                am = fmaxf(am, fmaxf(fabsf(nf.x), fabsf(nf.y)));
                if (next_hn_fp8) {
                    fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x * inv_fp8_scale);
                    fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y * inv_fp8_scale);
                }
            }
        }
        if (next_hn_bf16) reinterpret_cast<uint4*>(next_hn_bf16 + h_off)[tid] = nov;
        if (next_hn_fp8) reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;
        if (next_hn_h2 && next_hn_sc4) {
            __shared__ float sw_am[8];
            if (had64_h2) {
                __shared__ float s_nf[2048];
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_nf[tid * 8 + i] = nf_arr[i];
                __syncthreads();
                float hv[8];
                float am_h = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int blk64 = wid * 4 + q;
                    float a = s_nf[blk64 * 64 + lane];
                    float b = s_nf[blk64 * 64 + 32 + lane];
                    q4_had64_warp(a, b, lane);
                    hv[2 * q]     = a;
                    hv[2 * q + 1] = b;
                    am_h = fmaxf(am_h, fmaxf(fabsf(a), fabsf(b)));
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am_h = fmaxf(am_h, __shfl_xor_sync(0xffffffffu, am_h, o));
                if (lane == 0) sw_am[wid] = am_h;
                __syncthreads();
                if (wid == 0) {
                    float mx = (lane < 8) ? sw_am[lane] : 0.0f;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    if (lane == 0) {
                        float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                        sw_am[0] = sc;
                        next_hn_sc4[m * 4 + b] = sc;
                    }
                }
                __syncthreads();
                const float inv_sc = 1.0f / sw_am[0];
                __half2* dst = next_hn_h2 + static_cast<int64_t>(m) * 4096 + b * 1024;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int g = wid * 8 + p;
                    const float vs = hv[p] * inv_sc;
                    const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
                    if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
                }
            } else {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) sw_am[wid] = am;
                __syncthreads();
                if (wid == 0) {
                    float mx = (lane < 8) ? sw_am[lane] : 0.0f;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    if (lane == 0) {
                        float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                        sw_am[0] = sc;
                        next_hn_sc4[m * 4 + b] = sc;
                    }
                }
                __syncthreads();
                const float inv_sc = 1.0f / sw_am[0];
                uint4 h2v;
                __half2* h2p = reinterpret_cast<__half2*>(&h2v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h2p[i] = __floats2half2_rn(nf_arr[2 * i] * inv_sc, nf_arr[2 * i + 1] * inv_sc);
                }
                reinterpret_cast<uint4*>(next_hn_h2 + static_cast<int64_t>(m) * 4096 + b * 1024)[tid] = h2v;
            }
        }
    }
}

// Prescale [M, K] BF16 -> __half2 [M, K/2] + sc [M] (for arbitrary K divisible by 2048, e.g. K=8192 HC NVFP4).
// Grid: (M), Block: 256.
__global__ void q4_prescale_k8192_to_h2_k(
    const __nv_bfloat16* __restrict__ X, // [M, 8192]
    __half2* __restrict__ X_h2,          // [M, 4096]
    float* __restrict__ X_sc,            // [M]
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t off = static_cast<int64_t>(m) * 8192;
    float am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 xv = reinterpret_cast<const uint4*>(X + off)[k * 256 + tid];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __bfloat1622float2(xb[i]);
            am = fmaxf(am, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / sw[0];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 xv = reinterpret_cast<const uint4*>(X + off)[k * 256 + tid];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __bfloat1622float2(xb[i]);
            oh[i] = __floats2half2_rn(f2.x * inv_sc, f2.y * inv_sc);
        }
        reinterpret_cast<uint4*>(X_h2 + static_cast<int64_t>(m) * 4096)[k * 256 + tid] = ov;
    }
}

// ============================================================================
// Stage 3A: Qwen4 Hyper-Connection Mega-Fusion A + B (NVFP4 TC, 100% Bit-Exact!)
//   - Fusion A: Split-K=8 W_down [256, 8192] NVFP4 TC + Split-K=8 W_inj [4, 8192] BF16
//               in ONE 64..72-CTA launch (saturates all 48 SMs!), followed by 1 tiny
//               reduction kernel producing BOTH hc_low_h2/sc AND hc_inj!
//   - Fusion B: Fused W_up [8192, 256] NVFP4 TC + sigmoid(mix)*hn + 4-stream mean
//               + x_buf + tap_feats + in-register Had-64 -> x_had_h2!
//               Eliminates hc_up [M, 8192] round-trip, 81 sigmoid_mean, & 80 had64!
// ============================================================================

template <int M_TILES, int SPLIT_K = 8>
__global__ void __launch_bounds__(128, (M_TILES == 3 ? 4 : 6))
q4_hc_down_inj_splitk_nvfp4_k(
    const __half2* __restrict__ hn_h2,        // [M, 4096] per-stream scaled (Fusion C!)
    const float* __restrict__ hn_sc4,         // [M, 4] per-stream scale
    const __nv_bfloat16* __restrict__ hn_bf,  // [M, 8192] BF16 (for W_inj slice!)
    const uint4* __restrict__ w_down_q,       // [8, 256, 32] uint4 (N=256, K=8192)
    const uint16_t* __restrict__ w_down_s,    // [8, 256, 32] uint16_t
    float ws2_down,
    const __nv_bfloat16* __restrict__ w_inj,  // nullable [4, 8192] BF16
    float* __restrict__ part_down,            // [8, M, 256] FP32 (L2-resident!)
    float* __restrict__ part_inj,             // nullable [8, M, 4] FP32 (L2-resident!)
    int M
) {
    const int bx   = blockIdx.x; // 0..7 = W_down n_blk, 8 = W_inj (4 warps = 4 streams!)
    const int sp   = blockIdx.y; // 0..7 -> K-slice of 1024 elems (= 32 NVFP4 groups, strictly inside stream sp>>1!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    constexpr int M_CAP = M_TILES * 8;

    if (bx == 8) {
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
            wv_pre[k] = eng_ld_cs_u4(w_row + c8_base + k * 32);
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
            float ws = eng_warp_sum(acc[m]);
            if (lane == 0) part_inj[(static_cast<int64_t>(sp) * M + m) * 4 + b] = ws;
        }
        return;
    }

    // W_down [256, 8192] NVFP4 TC: 8 n_blks x 8 K-splits = 64 CTAs, 4 warps/CTA = 8 groups/warp!
    const int n_blk = bx;
    const int b_st  = (SPLIT_K == 16) ? (sp >> 2) : (sp >> 1);
    constexpr int GP_PER_SP = 256 / SPLIT_K;
    constexpr int GP_PER_W  = GP_PER_SP / 4;
    const int gp_s  = sp * GP_PER_SP + wid * GP_PER_W;
    const int gp_e  = gp_s + GP_PER_W;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 256 * 32;

    __shared__ __half2 s_W[4][32][8];     // 4 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ __half2 s_X[4][M_CAP][16]; // 2 / 4 / 6 KB XOR-swizzled

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    auto process_gp = [&](const uint4& wq, uint16_t sp_sc, int gp) {
        {
            int m = lane >> 2, c4 = lane & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m) * 4096 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[wid][m])[dst_c4] = xv;
            if constexpr (M_TILES >= 2) {
                int m2 = 8 + m;
                uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m2) * 4096 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[wid][m2])[dst_c4] = xv2;
            }
            if constexpr (M_TILES >= 3) {
                int m3 = 16 + m;
                uint4 xv3 = (m3 < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m3) * 4096 + gp * 16)[c4] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[wid][m3])[dst_c4] = xv3;
            }
        }
        __half2 sc0, sc1;
        eng_decode_fp8x2_h2(sp_sc, sc0, sc1);
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[wid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[wid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[wid][16 + xb_r][xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
            eng_ldmatrix_x2(b0, b1, &s_X[wid][xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[wid][8 + xb_r][8 + xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[wid][16 + xb_r][8 + xb_c0]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        }
    };

    // Static W_down preload BEFORE PDL wait -> overlaps 100% with q4_hc_combine_norm_k on the 156 idle SMs!
    const int64_t pre_off0 = w_base + gp_s * 32 + lane;
    const uint4 wq_pre0 = eng_ld_cs_u4(w_down_q + pre_off0);
    const uint4 wq_pre1 = eng_ld_cs_u4(w_down_q + pre_off0 + 32);
    const uint16_t sp_pre0 = eng_ld_cs_u16(w_down_s + pre_off0);
    const uint16_t sp_pre1 = eng_ld_cs_u16(w_down_s + pre_off0 + 32);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    process_gp(wq_pre0, sp_pre0, gp_s);
    process_gp(wq_pre1, sp_pre1, gp_s + 1);
    #pragma unroll 1
    for (int gp = gp_s + 2; gp < gp_e; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = eng_ld_cs_u4(w_down_q + off0);
        const uint4 wq1 = eng_ld_cs_u4(w_down_q + off0 + 32);
        const uint16_t sp0 = eng_ld_cs_u16(w_down_s + off0);
        const uint16_t sp1 = eng_ld_cs_u16(w_down_s + off0 + 32);
        process_gp(wq0, sp0, gp);
        process_gp(wq1, sp1, gp + 1);
    }

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + wid * 256;
    float* dst_sp = part_down + static_cast<int64_t>(sp) * M * 256;
    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int ml = idx >> 5, r = idx & 31;
            int m = m_base + ml;
            float tot = s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r] +
                        s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r];
            float xsc = hn_sc4[m * 4 + b_st];
            dst_sp[static_cast<int64_t>(m) * 256 + n_blk * 32 + r] = tot * ws2_down * xsc;
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}


// Reduction for HC Mega-Fusion A: sums Split-K=8 part_down -> silu(u/4) -> hc_low_h2 + hc_low_sc,
// AND sums Split-K=8 part_inj -> 2*sigmoid(lin/4) -> hc_inj!
// Grid: (M), Block: 256 (exact hc_lowrank=256!).
__global__ void q4_hc_down_silu_reduce_k(
    const float* __restrict__ part_down,  // [8, M, 256]
    const float* __restrict__ part_inj,   // nullable [8, M, 4]
    __half2* __restrict__ u_h2,           // [M, 128]
    float* __restrict__ u_sc,             // [M]
    __nv_bfloat16* __restrict__ hc_inj,   // nullable [M, 4]
    int M,
    bool had64_u = false                  // Stage 3C: fuse Had-64 rotation on K=256 for --hc-qtip!
) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    if (m >= M) return;

    const int64_t sp_stride = static_cast<int64_t>(M) * 256;
    const int64_t row_off   = static_cast<int64_t>(m) * 256 + tid;
    float s0 = part_down[0 * sp_stride + row_off] + part_down[1 * sp_stride + row_off];
    float s1 = part_down[2 * sp_stride + row_off] + part_down[3 * sp_stride + row_off];
    float s2 = part_down[4 * sp_stride + row_off] + part_down[5 * sp_stride + row_off];
    float s3 = part_down[6 * sp_stride + row_off] + part_down[7 * sp_stride + row_off];
    float v = __bfloat162float(__float2bfloat16_rn((s0 + s1) + (s2 + s3)));

    float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
    float yf = __bfloat162float(__float2bfloat16_rn(eng_silu(v_div4)));

    __shared__ float sw[8];
    if (had64_u) {
        __shared__ float s_u[256];
        s_u[tid] = yf;
        __syncthreads();
        float a = 0.0f, b = 0.0f, am_h = 0.0f;
        if (wid < 4) {
            a = s_u[wid * 64 + lane];
            b = s_u[wid * 64 + 32 + lane];
            q4_had64_warp(a, b, lane);
            am_h = fmaxf(fabsf(a), fabsf(b));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am_h = fmaxf(am_h, __shfl_xor_sync(0xffffffffu, am_h, o));
        }
        if (lane == 0) sw[wid] = (wid < 4) ? am_h : 0.0f;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 4) ? sw[lane] : 0.0f;
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            if (lane == 0) {
                float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                sw[0] = sc;
                u_sc[m] = sc;
            }
        }
        __syncthreads();
        if (wid < 4) {
            const float inv_sc = 1.0f / sw[0];
            const float as = a * inv_sc, bs = b * inv_sc;
            const float ap = __shfl_xor_sync(0xffffffffu, as, 1);
            const float bp = __shfl_xor_sync(0xffffffffu, bs, 1);
            if ((lane & 1) == 0) {
                __half2* dst = u_h2 + static_cast<int64_t>(m) * 128 + wid * 32;
                dst[lane >> 1]      = __floats2half2_rn(as, ap);
                dst[16 + (lane >> 1)] = __floats2half2_rn(bs, bp);
            }
        }
    } else {
        float am = fabsf(yf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) sw[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) {
                float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
                sw[0] = sc;
                u_sc[m] = sc;
            }
        }
        __syncthreads();
        float ys = yf * (1.0f / sw[0]);
        float yp = __shfl_xor_sync(0xffffffffu, ys, 1);
        if ((tid & 1) == 0) {
            u_h2[static_cast<int64_t>(m) * 128 + (tid >> 1)] = __floats2half2_rn(ys, yp);
        }
    }

    if (part_inj && hc_inj && tid < 4) {
        const int64_t isp = static_cast<int64_t>(M) * 4;
        const int64_t ioff = static_cast<int64_t>(m) * 4 + tid;
        float j0 = part_inj[0 * isp + ioff] + part_inj[1 * isp + ioff];
        float j1 = part_inj[2 * isp + ioff] + part_inj[3 * isp + ioff];
        float j2 = part_inj[4 * isp + ioff] + part_inj[5 * isp + ioff];
        float j3 = part_inj[6 * isp + ioff] + part_inj[7 * isp + ioff];
        float lin_bf = __bfloat162float(__float2bfloat16_rn((j0 + j1) + (j2 + j3)));
        hc_inj[ioff] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
    }
}

// HC Mega-Fusion B: Fused W_up [8192, 256] NVFP4 TC + sigmoid(mix)*hn + 4-stream mean
//   + x_buf [M, 2048] + optional tap_feats + optional x_h2/x_sc + optional in-register Had-64 -> x_had_h2/x_had_sc!
// Grid: (32) = 32 Had-64 blocks of 64 channels (32 * 64 = 2048), Block: 256 = 8 warps (4 streams x 2 halves)!
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 3 ? 2 : 3))
q4_hc_up_sigmoid_mean_had64_nvfp4_k(
    const __half2* __restrict__ hc_low_h2,        // [M, 128]
    const float* __restrict__ hc_low_sc,          // [M]
    const uint4* __restrict__ w_up_q,             // [256, 8, 32] uint4 (N=8192, K=256)
    const uint16_t* __restrict__ w_up_s,          // [256, 8, 32] uint16_t
    float ws2_up,
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __half2* __restrict__ x_had_h2,               // nullable [M, 1024]
    float* __restrict__ x_had_sc,                 // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int blk64 = blockIdx.x; // 0..31 (64 channels per CTA)
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7 -> stream b = wid >> 1 (0..3), half h = wid & 1 (0..1)
    const int lane  = tid & 31;
    const int b_st  = wid >> 1;
    const int half  = wid & 1;
    const int n_blk = b_st * 64 + blk64 * 2 + half; // 0..255 (rows n_blk*32 .. n_blk*32+31 in W_up)
    const int64_t w_base = static_cast<int64_t>(n_blk) * 8 * 32;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][132]; // 2.1 / 4.2 / 6.3 KB (holds ENTIRE K=256 hc_low_h2!)
    __shared__ __half2 s_W[8][32][8];   // 8.0 KB XOR-swizzled, reused as float s_out[8][8][32]!

    // Static W_up burst-0 preload BEFORE PDL wait -> overlaps with silu_reduce on idle SMs!
    const uint4 wq_pre0 = eng_ld_cs_u4(w_up_q + w_base + lane);
    const uint4 wq_pre1 = eng_ld_cs_u4(w_up_q + w_base + 32 + lane);
    const uint16_t sp_pre0 = eng_ld_cs_u16(w_up_s + w_base + lane);
    const uint16_t sp_pre1 = eng_ld_cs_u16(w_up_s + w_base + 32 + lane);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    // Load ENTIRE hc_low_h2 [M, 128] into SMEM ONCE (32 uint4s per token = 512 bytes = 128 __half2s)!
    for (int idx = tid; idx < M_CAP * 32; idx += 256) {
        int m = idx >> 5, c4 = idx & 31;
        uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(hc_low_h2 + static_cast<int64_t>(m) * 128)[c4] : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
    }
    __syncthreads();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    // Stream ALL 8 NVFP4 groups (K=256) with ZERO __syncthreads() inside loop!
    #pragma unroll 1
    for (int gp = 0; gp < 8; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = (gp == 0) ? wq_pre0 : eng_ld_cs_u4(w_up_q + off0);
        const uint4 wq1 = (gp == 0) ? wq_pre1 : eng_ld_cs_u4(w_up_q + off0 + 32);
        const uint16_t sp0 = (gp == 0) ? sp_pre0 : eng_ld_cs_u16(w_up_s + off0);
        const uint16_t sp1 = (gp == 0) ? sp_pre1 : eng_ld_cs_u16(w_up_s + off0 + 32);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint4 wq = (p == 0) ? wq0 : wq1;
            const uint16_t sp = (p == 0) ? sp0 : sp1;
            const int xoff = (gp + p) * 16;
            __half2 sc0, sc1;
            eng_decode_fp8x2_h2(sp, sc0, sc1);
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]); // [8 warps][8 tokens][32 ch] = 8 KB!
    float* my_o  = s_out + wid * 256;
    const int gid = lane >> 2, t4 = lane & 3;
    const int ch0 = blk64 * 64 + lane;
    const int ch1 = ch0 + 32;

    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_o[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_o[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_o[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_o[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_o[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();

        // Each warp wid (0..7) owns 1 token (m = m_base + wid) across ALL 64 channels of blk64!
        if (wid < m_cnt) {
            const int m = m_base + wid;
            const float xsc = hc_low_sc[m] * ws2_up;
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float lg0 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 0) * 256 + wid * 32 + lane] * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 1) * 256 + wid * 32 + lane] * xsc));
                const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                const float h0  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch0]);
                const float h1  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch1]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg0 * h0));
                sum_b += __bfloat162float(__float2bfloat16_rn(sg1 * h1));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const __nv_bfloat16 bf_b = __float2bfloat16_rn(sum_b * 0.25f);
            const int64_t x_m = static_cast<int64_t>(m) * 2048;
            x_bf16[x_m + ch0] = bf_a;
            x_bf16[x_m + ch1] = bf_b;
            if (tap_feats && tap_idx >= 0) {
                const int64_t t_off = static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048;
                tap_feats[t_off + ch0] = bf_a;
                tap_feats[t_off + ch1] = bf_b;
            }
            float a = __bfloat162float(bf_a);
            float b = __bfloat162float(bf_b);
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
                if (blk64 == 0 && lane == 0 && x_sc) x_sc[m] = 1.0f;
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
                if (blk64 == 0 && lane == 0 && x_had_sc) x_had_sc[m] = 1.0f;
            }
        }
    };

    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}

// V5.6 sm_121a 100% Bit-Exact Fused SPLIT_K=8 Reduce + SiLU + W_up + Sigmoid + Mean + Had-64!
//   - Eliminates ALL 80 under-utilized dim3(M) q4_hc_down_silu_reduce_k launches + hc_low_h2/hc_low_sc global round-trips!
//   - Exact same 8-way pairwise FP32 sum (s0+s1)+(s2+s3) + BF16 roundings -> 100.000% 512/512 BIT-EXACT!
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 3 ? 2 : 3))
q4_hc_up_fused_red8_had64_nvfp4_k(
    const float* __restrict__ part_down,          // [8, M, 256] L2-resident (32-64 KB!)
    const float* __restrict__ part_inj,           // nullable [8, M, 4] L2-resident
    __nv_bfloat16* __restrict__ hc_inj_out,       // nullable [M, 4]
    const uint4* __restrict__ w_up_q,             // [256, 8, 32] uint4
    const uint16_t* __restrict__ w_up_s,          // [256, 8, 32] uint16_t
    float ws2_up,
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __half2* __restrict__ x_had_h2,               // nullable [M, 1024]
    float* __restrict__ x_had_sc,                 // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int blk64 = blockIdx.x; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int b_st  = wid >> 1;
    const int half  = wid & 1;
    const int n_blk = b_st * 64 + blk64 * 2 + half;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 8 * 32;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][132];
    __shared__ float   s_u_sc[M_CAP];
    __shared__ __half2 s_W[8][32][8];

    // Static W_up burst-0 preload BEFORE PDL wait -> overlaps with q4_hc_down_inj_splitk_nvfp4_k!
    const uint4 wq_pre0 = eng_ld_cs_u4(w_up_q + w_base + lane);
    const uint4 wq_pre1 = eng_ld_cs_u4(w_up_q + w_base + 32 + lane);
    const uint16_t sp_pre0 = eng_ld_cs_u16(w_up_s + w_base + lane);
    const uint16_t sp_pre1 = eng_ld_cs_u16(w_up_s + w_base + 32 + lane);

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    // Warp-per-token fused SPLIT_K=8 reduction (8 warps = 8 tokens in parallel, coalesced float4 L2 loads, 0 inner syncs!)
    const float4* pd4 = reinterpret_cast<const float4*>(part_down);
    const int64_t sp4 = static_cast<int64_t>(M) * 64;
    auto red_silu = [&](float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7) -> float {
        float s0 = p0 + p1, s1 = p2 + p3, s2 = p4 + p5, s3 = p6 + p7;
        float v = __bfloat162float(__float2bfloat16_rn((s0 + s1) + (s2 + s3)));
        float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
        return __bfloat162float(__float2bfloat16_rn(eng_silu(v_div4)));
    };
    #pragma unroll
    for (int m = wid; m < M_CAP; m += 8) {
        if (m < M) {
            const int64_t base4_0 = static_cast<int64_t>(m) * 64 + lane;
            const int64_t base4_1 = base4_0 + 32;
            const float4 a0 = pd4[0 * sp4 + base4_0], a1 = pd4[1 * sp4 + base4_0];
            const float4 a2 = pd4[2 * sp4 + base4_0], a3 = pd4[3 * sp4 + base4_0];
            const float4 a4 = pd4[4 * sp4 + base4_0], a5 = pd4[5 * sp4 + base4_0];
            const float4 a6 = pd4[6 * sp4 + base4_0], a7 = pd4[7 * sp4 + base4_0];
            const float4 b0 = pd4[0 * sp4 + base4_1], b1 = pd4[1 * sp4 + base4_1];
            const float4 b2 = pd4[2 * sp4 + base4_1], b3 = pd4[3 * sp4 + base4_1];
            const float4 b4 = pd4[4 * sp4 + base4_1], b5 = pd4[5 * sp4 + base4_1];
            const float4 b6 = pd4[6 * sp4 + base4_1], b7 = pd4[7 * sp4 + base4_1];

            float y0 = red_silu(a0.x, a1.x, a2.x, a3.x, a4.x, a5.x, a6.x, a7.x);
            float y1 = red_silu(a0.y, a1.y, a2.y, a3.y, a4.y, a5.y, a6.y, a7.y);
            float y2 = red_silu(a0.z, a1.z, a2.z, a3.z, a4.z, a5.z, a6.z, a7.z);
            float y3 = red_silu(a0.w, a1.w, a2.w, a3.w, a4.w, a5.w, a6.w, a7.w);
            float y4 = red_silu(b0.x, b1.x, b2.x, b3.x, b4.x, b5.x, b6.x, b7.x);
            float y5 = red_silu(b0.y, b1.y, b2.y, b3.y, b4.y, b5.y, b6.y, b7.y);
            float y6 = red_silu(b0.z, b1.z, b2.z, b3.z, b4.z, b5.z, b6.z, b7.z);
            float y7 = red_silu(b0.w, b1.w, b2.w, b3.w, b4.w, b5.w, b6.w, b7.w);

            float am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                             fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = fmaxf(am * (1.0f / 512.0f), 1e-6f);
            if (lane == 0) s_u_sc[m] = sc;
            const float inv_sc = 1.0f / sc;
            s_X[m][lane * 2 + 0]      = __floats2half2_rn(y0 * inv_sc, y1 * inv_sc);
            s_X[m][lane * 2 + 1]      = __floats2half2_rn(y2 * inv_sc, y3 * inv_sc);
            s_X[m][64 + lane * 2 + 0] = __floats2half2_rn(y4 * inv_sc, y5 * inv_sc);
            s_X[m][64 + lane * 2 + 1] = __floats2half2_rn(y6 * inv_sc, y7 * inv_sc);

            if (blk64 == 0 && part_inj && hc_inj_out && lane < 4) {
                const int64_t isp = static_cast<int64_t>(M) * 4;
                const int64_t ioff = static_cast<int64_t>(m) * 4 + lane;
                float j0 = part_inj[0 * isp + ioff] + part_inj[1 * isp + ioff];
                float j1 = part_inj[2 * isp + ioff] + part_inj[3 * isp + ioff];
                float j2 = part_inj[4 * isp + ioff] + part_inj[5 * isp + ioff];
                float j3 = part_inj[6 * isp + ioff] + part_inj[7 * isp + ioff];
                float lin_bf = __bfloat162float(__float2bfloat16_rn((j0 + j1) + (j2 + j3)));
                hc_inj_out[ioff] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
            }
        } else {
            s_X[m][lane * 2 + 0]      = __floats2half2_rn(0.0f, 0.0f);
            s_X[m][lane * 2 + 1]      = __floats2half2_rn(0.0f, 0.0f);
            s_X[m][64 + lane * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
            s_X[m][64 + lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
            if (lane == 0) s_u_sc[m] = 1.0f;
        }
    }
    __syncthreads();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    #pragma unroll 1
    for (int gp = 0; gp < 8; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = (gp == 0) ? wq_pre0 : eng_ld_cs_u4(w_up_q + off0);
        const uint4 wq1 = (gp == 0) ? wq_pre1 : eng_ld_cs_u4(w_up_q + off0 + 32);
        const uint16_t sp0 = (gp == 0) ? sp_pre0 : eng_ld_cs_u16(w_up_s + off0);
        const uint16_t sp1 = (gp == 0) ? sp_pre1 : eng_ld_cs_u16(w_up_s + off0 + 32);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint4 wq = (p == 0) ? wq0 : wq1;
            const uint16_t sp = (p == 0) ? sp0 : sp1;
            const int xoff = (gp + p) * 16;
            __half2 sc0, sc1;
            eng_decode_fp8x2_h2(sp, sc0, sc1);
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]);
    float* my_o  = s_out + wid * 256;
    const int gid = lane >> 2, t4 = lane & 3;
    const int ch0 = blk64 * 64 + lane;
    const int ch1 = ch0 + 32;

    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_o[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_o[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_o[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_o[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_o[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();

        if (wid < m_cnt) {
            const int m = m_base + wid;
            const float xsc = s_u_sc[m] * ws2_up;
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float lg0 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 0) * 256 + wid * 32 + lane] * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 1) * 256 + wid * 32 + lane] * xsc));
                const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                const float h0  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch0]);
                const float h1  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch1]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg0 * h0));
                sum_b += __bfloat162float(__float2bfloat16_rn(sg1 * h1));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const __nv_bfloat16 bf_b = __float2bfloat16_rn(sum_b * 0.25f);
            const int64_t x_m = static_cast<int64_t>(m) * 2048;
            x_bf16[x_m + ch0] = bf_a;
            x_bf16[x_m + ch1] = bf_b;
            if (tap_feats && tap_idx >= 0) {
                const int64_t t_off = static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048;
                tap_feats[t_off + ch0] = bf_a;
                tap_feats[t_off + ch1] = bf_b;
            }
            float a = __bfloat162float(bf_a);
            float b = __bfloat162float(bf_b);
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
                if (blk64 == 0 && lane == 0 && x_sc) x_sc[m] = 1.0f;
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
                if (blk64 == 0 && lane == 0 && x_had_sc) x_had_sc[m] = 1.0f;
            }
        }
    };

    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}


// sm_120a 188-SM HC Mega-Fusion B2:
//   - Fuses SPLIT_K=16 part_down reduction + SiLU + part_inj reduction (DELETES 81 q4_hc_down_silu_reduce_k launches!)
//   - Widens grid 32 -> 64 CTAs x 8 warps (2-way Split-K inside CTA -> only 2 loop iters/warp!)
//   - Zero global round-trip of hc_low_h2 / hc_low_sc! (100% bit-exact for Pure NVFP4 when !need_x_had64!)
template <int M_TILES, int SPLIT_K = 16>
__global__ void __launch_bounds__(256, (M_TILES == 3 ? 2 : 3))
q4_hc_up_fused_red_nvfp4_sm120_k(
    const float* __restrict__ part_down,          // [SPLIT_K, M, 256] L2-resident
    const float* __restrict__ part_inj,           // nullable [SPLIT_K, M, 4] L2-resident
    __nv_bfloat16* __restrict__ hc_inj_out,       // nullable [M, 4]
    const uint4* __restrict__ w_up_q,             // [256, 8, 32] uint4 (N=8192, K=256)
    const uint16_t* __restrict__ w_up_s,          // [256, 8, 32] uint16_t
    float ws2_up,
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int blk32 = blockIdx.x; // 0..63 (32 channels per CTA -> 64 CTAs = 2x wider!)
    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7 -> stream b_st = wid & 3, k_half = wid >> 2 (0: gp 0..3, 1: gp 4..7)
    const int lane  = tid & 31;

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][132];
    __shared__ float   s_u_sc[M_CAP];
    __shared__ float   s_sw[8];
    __shared__ __half2 s_W[8][32][8]; // 8 KB XOR-swizzled, reused as float s_out[8][8][32]!

    // Static W_up preload BEFORE PDL wait -> overlaps with q4_hc_down_inj!
    const int b_st_pre   = wid & 3;
    const int k_half_pre = wid >> 2;
    const int n_blk_pre  = b_st_pre * 64 + blk32;
    const int64_t w_base_pre = static_cast<int64_t>(n_blk_pre) * 8 * 32;
    const int gp_start_pre = k_half_pre * 4;
    const int64_t up_off0 = w_base_pre + gp_start_pre * 32 + lane;
    const uint4 up_wq_pre0 = eng_ld_cs_u4(w_up_q + up_off0);
    const uint4 up_wq_pre1 = eng_ld_cs_u4(w_up_q + up_off0 + 32);
    const uint16_t up_sp_pre0 = eng_ld_cs_u16(w_up_s + up_off0);
    const uint16_t up_sp_pre1 = eng_ld_cs_u16(w_up_s + up_off0 + 32);

    // 1. ZERO-INNER-SYNC Warp-Per-Token Fused Prologue (8 warps = 8 tokens in parallel, float4 L2 loads, 0 inner __syncthreads()!)
    ENG_PDL_WAIT();
    // 64 CTAs on 188 SMs -> trigger next kernel (bf16_gemm / splitk8) immediately to preload weights on 124 free SMs!
    ENG_PDL_TRIGGER();
    const int64_t sp4 = static_cast<int64_t>(M) * 64;
    const float4* pd4_base = reinterpret_cast<const float4*>(part_down);
    for (int m = wid; m < M; m += 8) {
        const float4* pd4 = pd4_base + static_cast<int64_t>(m) * 64 + lane * 2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < SPLIT_K; ++sp) {
            float4 va = pd4[sp * sp4 + 0];
            float4 vb = pd4[sp * sp4 + 1];
            a0 += va.x; a1 += va.y; a2 += va.z; a3 += va.w;
            b0 += vb.x; b1 += vb.y; b2 += vb.z; b3 += vb.w;
        }
        auto silu_bf = [](float tot) -> float {
            float v = __bfloat162float(__float2bfloat16_rn(tot));
            float vd4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
            return __bfloat162float(__float2bfloat16_rn(eng_silu(vd4)));
        };
        float y0 = silu_bf(a0), y1 = silu_bf(a1), y2 = silu_bf(a2), y3 = silu_bf(a3);
        float y4 = silu_bf(b0), y5 = silu_bf(b1), y6 = silu_bf(b2), y7 = silu_bf(b3);
        float am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                         fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = fmaxf(am * (1.0f / 512.0f), 1e-6f);
        if (lane == 0) s_u_sc[m] = sc;
        const float inv = 1.0f / sc;
        __half2* dst_m = &s_X[m][lane * 4];
        dst_m[0] = __floats2half2_rn(y0 * inv, y1 * inv);
        dst_m[1] = __floats2half2_rn(y2 * inv, y3 * inv);
        dst_m[2] = __floats2half2_rn(y4 * inv, y5 * inv);
        dst_m[3] = __floats2half2_rn(y6 * inv, y7 * inv);
    }
    for (int m = M; m < M_CAP; ++m) {
        if ((tid & 1) == 0) s_X[m][tid >> 1] = __floats2half2_rn(0.0f, 0.0f);
    }
    if (blk32 == 0 && part_inj && hc_inj_out && tid < M * 4) {
        const int64_t isp = static_cast<int64_t>(M) * 4;
        const int64_t ioff = tid;
        float itot;
        if constexpr (SPLIT_K == 16) {
            float j0 = (part_inj[ 0 * isp + ioff] + part_inj[ 1 * isp + ioff]) + (part_inj[ 2 * isp + ioff] + part_inj[ 3 * isp + ioff]);
            float j1 = (part_inj[ 4 * isp + ioff] + part_inj[ 5 * isp + ioff]) + (part_inj[ 6 * isp + ioff] + part_inj[ 7 * isp + ioff]);
            float j2 = (part_inj[ 8 * isp + ioff] + part_inj[ 9 * isp + ioff]) + (part_inj[10 * isp + ioff] + part_inj[11 * isp + ioff]);
            float j3 = (part_inj[12 * isp + ioff] + part_inj[13 * isp + ioff]) + (part_inj[14 * isp + ioff] + part_inj[15 * isp + ioff]);
            itot = (j0 + j1) + (j2 + j3);
        } else {
            float j0 = part_inj[0 * isp + ioff] + part_inj[1 * isp + ioff];
            float j1 = part_inj[2 * isp + ioff] + part_inj[3 * isp + ioff];
            float j2 = part_inj[4 * isp + ioff] + part_inj[5 * isp + ioff];
            float j3 = part_inj[6 * isp + ioff] + part_inj[7 * isp + ioff];
            itot = (j0 + j1) + (j2 + j3);
        }
        float lin_bf = __bfloat162float(__float2bfloat16_rn(itot));
        hc_inj_out[ioff] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
    }
    __syncthreads();

    // 2. W_up NVFP4 TC Matmul: 64 CTAs x (4 streams x 2 K-halves) -> ONLY 2 loop iters/warp!
    const int b_st   = wid & 3;
    const int k_half = wid >> 2;
    const int n_blk  = b_st * 64 + blk32;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 8 * 32;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    const int gp_start = k_half * 4;
    #pragma unroll
    for (int gp = gp_start; gp < gp_start + 4; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = (gp == gp_start) ? up_wq_pre0 : eng_ld_cs_u4(w_up_q + off0);
        const uint4 wq1 = (gp == gp_start) ? up_wq_pre1 : eng_ld_cs_u4(w_up_q + off0 + 32);
        const uint16_t sp0 = (gp == gp_start) ? up_sp_pre0 : eng_ld_cs_u16(w_up_s + off0);
        const uint16_t sp1 = (gp == gp_start) ? up_sp_pre1 : eng_ld_cs_u16(w_up_s + off0 + 32);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint4 wq = (p == 0) ? wq0 : wq1;
            const uint16_t sp = (p == 0) ? sp0 : sp1;
            const int xoff = (gp + p) * 16;
            __half2 sc0, sc1;
            eng_decode_fp8x2_h2(sp, sc0, sc1);
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            {
                __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();
                uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
                eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]); // [8 warps][8 tokens][32 ch]
    float* my_o  = s_out + wid * 256;
    const int gid = lane >> 2, t4 = lane & 3;
    const int ch = blk32 * 32 + lane;

    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_o[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_o[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_o[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_o[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_o[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();

        if (wid < m_cnt) {
            const int m = m_base + wid;
            const float xsc = s_u_sc[m] * ws2_up;
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float raw = s_out[sb * 256 + wid * 32 + lane] + s_out[(4 + sb) * 256 + wid * 32 + lane];
                const float lg = __bfloat162float(__float2bfloat16_rn(raw * xsc));
                const float sg = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg)));
                const float h0 = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg * h0));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const int64_t x_m = static_cast<int64_t>(m) * 2048;
            x_bf16[x_m + ch] = bf_a;
            if (tap_feats && tap_idx >= 0) {
                tap_feats[static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch] = bf_a;
            }
            if (x_h2) {
                float ac = fminf(fmaxf(__bfloat162float(bf_a), -65000.0f), 65000.0f);
                float ap = __shfl_xor_sync(0xffffffffu, ac, 1);
                if ((lane & 1) == 0) {
                    x_h2[static_cast<int64_t>(m) * 1024 + blk32 * 16 + (lane >> 1)] = __floats2half2_rn(ac, ap);
                }
                if (blk32 == 0 && lane == 0 && x_sc) x_sc[m] = 1.0f;
            }
        }
    };

    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}


// ============================================================================
// 2. Layer-1 PLE N-gram Embedding & Dilated Causal Conv1D (k=4, dilation=3, state=9)
// ============================================================================

// Exact _shift_right_ignore_eos + 16-head N-gram hash + 16x128 FP8/BF16 gather -> ple_emb [M, 2048] BF16.
// Also stashes tok_ids into ple_stash_toks when !commit_direct.
// Grid: dim3(M, 16), Block: 128 (exact PLE_HEAD_DIM=128!).

// sm_120a Wave 4A: 8-CTA Split-K=16 SiLU Reduce (runs concurrently with 128-CTA W_up preload!)
__global__ void q4_hc_down_silu_reduce_sk16_k(
    const float* __restrict__ part_down,  // [16, M, 256]
    const float* __restrict__ part_inj,   // nullable [16, M, 4]
    __half2* __restrict__ u_h2,           // [M, 128]
    float* __restrict__ u_sc,             // [M]
    __nv_bfloat16* __restrict__ hc_inj,   // nullable [M, 4]
    int M
) {
    ENG_PDL_WAIT();
    // 8 CTAs on 188 SMs -> trigger 128-CTA q4_hc_up_128cta_sm120_k immediately to preload 100% of W_up on idle SMs!
    ENG_PDL_TRIGGER();
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t sp_stride = static_cast<int64_t>(M) * 256;
    const int64_t row_off   = static_cast<int64_t>(m) * 256 + tid;
    float s0 = (part_down[ 0 * sp_stride + row_off] + part_down[ 1 * sp_stride + row_off]) +
               (part_down[ 2 * sp_stride + row_off] + part_down[ 3 * sp_stride + row_off]);
    float s1 = (part_down[ 4 * sp_stride + row_off] + part_down[ 5 * sp_stride + row_off]) +
               (part_down[ 6 * sp_stride + row_off] + part_down[ 7 * sp_stride + row_off]);
    float s2 = (part_down[ 8 * sp_stride + row_off] + part_down[ 9 * sp_stride + row_off]) +
               (part_down[10 * sp_stride + row_off] + part_down[11 * sp_stride + row_off]);
    float s3 = (part_down[12 * sp_stride + row_off] + part_down[13 * sp_stride + row_off]) +
               (part_down[14 * sp_stride + row_off] + part_down[15 * sp_stride + row_off]);
    float v = __bfloat162float(__float2bfloat16_rn((s0 + s1) + (s2 + s3)));
    float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
    float yf = __bfloat162float(__float2bfloat16_rn(eng_silu(v_div4)));

    __shared__ float sw[8];
    float am = fabsf(yf);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            u_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / sw[0];
    const float ys = yf * inv_sc;
    const float yp = __shfl_xor_sync(0xffffffffu, ys, 1);
    if ((tid & 1) == 0) {
        u_h2[static_cast<int64_t>(m) * 128 + (tid >> 1)] = __floats2half2_rn(ys, yp);
    }
    if (m == 0 && part_inj && hc_inj && tid < M * 4) {
        const int64_t isp = static_cast<int64_t>(M) * 4;
        const int64_t ioff = tid;
        float j0 = (part_inj[ 0 * isp + ioff] + part_inj[ 1 * isp + ioff]) + (part_inj[ 2 * isp + ioff] + part_inj[ 3 * isp + ioff]);
        float j1 = (part_inj[ 4 * isp + ioff] + part_inj[ 5 * isp + ioff]) + (part_inj[ 6 * isp + ioff] + part_inj[ 7 * isp + ioff]);
        float j2 = (part_inj[ 8 * isp + ioff] + part_inj[ 9 * isp + ioff]) + (part_inj[10 * isp + ioff] + part_inj[11 * isp + ioff]);
        float j3 = (part_inj[12 * isp + ioff] + part_inj[13 * isp + ioff]) + (part_inj[14 * isp + ioff] + part_inj[15 * isp + ioff]);
        float lin_bf = __bfloat162float(__float2bfloat16_rn((j0 + j1) + (j2 + j3)));
        hc_inj[ioff] = __float2bfloat16_rn(2.0f * eng_sigmoid(lin_bf * 0.25f));
    }
}

// sm_120a Wave 4A: 128-CTA x 256-thr (16 ch/CTA, 100% W_up preloaded in 10 regs before PDL_WAIT!)
// Eliminates 64x redundant 128KB part_down reads AND doubles CTA count (64 -> 128 CTAs on 188 SMs!)
template <int M_TILES>
__global__ void __launch_bounds__(256, 3)
q4_hc_up_128cta_sm120_k(
    const __half2* __restrict__ u_h2,             // [M, 128] L2-hot (4 KB!)
    const float* __restrict__ u_sc,               // [M]
    const uint4* __restrict__ w_up_q,             // [256, 8, 32] uint4 (N=8192, K=256)
    const uint16_t* __restrict__ w_up_s,          // [256, 8, 32] uint16_t
    float ws2_up,
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M
) {
    const int blk16  = blockIdx.x; // 0..127 (16 channels per CTA!)
    const int blk32  = blk16 >> 1; // 0..63
    const int sub16  = blk16 & 1;  // 0 or 1
    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7 -> b_st = wid & 3, k_half = wid >> 2
    const int lane   = tid & 31;
    const int lane_r = lane & 15;   // 0..15 (row within 16-ch tile)
    const int lane_g = lane >> 4;   // 0 or 1 (pair of K-groups!)

    const int b_st   = wid & 3;
    const int k_half = wid >> 2;
    const int n_blk  = b_st * 64 + blk32;
    const int64_t w_base = static_cast<int64_t>(n_blk) * 8 * 32;
    const int gp_start = k_half * 4;

    // 100% of W_up (all 4 K-groups!) preloaded into just 2 uint4 + 2 uint16_t BEFORE PDL wait!
    const int64_t off_a = w_base + (gp_start + lane_g) * 32 + (sub16 * 16 + lane_r);
    const int64_t off_b = w_base + (gp_start + 2 + lane_g) * 32 + (sub16 * 16 + lane_r);
    const uint4 wq0 = eng_ld_cs_u4(w_up_q + off_a);
    const uint4 wq1 = eng_ld_cs_u4(w_up_q + off_b);
    const uint16_t sp0 = eng_ld_cs_u16(w_up_s + off_a);
    const uint16_t sp1 = eng_ld_cs_u16(w_up_s + off_b);

    ENG_PDL_WAIT();
    // 128 CTAs on 188 SMs -> trigger next GEMM (bf16_gemm / splitk8) to preload W on 60 free SMs!
    ENG_PDL_TRIGGER();

    constexpr int M_CAP = M_TILES * 8;
    __shared__ __half2 s_X[M_CAP][132];
    __shared__ float   s_u_sc[M_CAP];
    __shared__ __half2 s_W[8][32][8]; // 8 KB XOR-swizzled: rows 0..15 = gp+0, rows 16..31 = gp+1!

    // Load 4 KB u_h2 from L2 (1 uint4 per thread for M=8!)
    for (int idx = tid; idx < M * 32; idx += 256) {
        const int m = idx >> 5;
        const int c4 = idx & 31;
        reinterpret_cast<uint4*>(&s_X[m][c4 * 4])[0] = reinterpret_cast<const uint4*>(u_h2 + static_cast<int64_t>(m) * 128)[c4];
    }
    for (int m = M; m < M_CAP; ++m) {
        if ((tid & 1) == 0) s_X[m][tid >> 1] = __floats2half2_rn(0.0f, 0.0f);
    }
    if (tid < M) s_u_sc[tid] = u_sc[tid];
    __syncthreads();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const uint4 wq = (pair == 0) ? wq0 : wq1;
        const uint16_t sp = (pair == 0) ? sp0 : sp1;
        const int xoff0 = (gp_start + pair * 2) * 16;
        const int xoff1 = xoff0 + 16;
        __half2 sc0, sc1;
        eng_decode_fp8x2_h2(sp, sc0, sc1);
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.x, wq.y), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
            // gp + 0 (rows 0..15 of s_W)
            eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff0 + xb_c]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff0 + xb_c]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff0 + xb_c]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            // gp + 1 (rows 16..31 of s_W)
            eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff1 + xb_c]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff1 + xb_c]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff1 + xb_c]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        {
            __half2 wh[8]; eng_unpack16_fp4_h2_hw(make_uint2(wq.z, wq.w), wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0;
            // gp + 0 hi
            eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff0 + 8 + xb_c]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff0 + 8 + xb_c]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff0 + 8 + xb_c]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            // gp + 1 hi
            eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff1 + 8 + xb_c]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff1 + 8 + xb_c]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff1 + 8 + xb_c]);
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]); // [8 warps][8 tokens][16 ch] = 4 KB
    float* my_o  = s_out + wid * 128;
    const int gid = lane >> 2, t4 = lane & 3;
    const int ch = blk16 * 16 + lane;

    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3) {
        __syncthreads();
        my_o[(t4 * 2 + 0) * 16 + gid]     = r0_0; my_o[(t4 * 2 + 1) * 16 + gid]     = r0_1;
        my_o[(t4 * 2 + 0) * 16 + gid + 8] = r0_2; my_o[(t4 * 2 + 1) * 16 + gid + 8] = r0_3;
        __syncthreads();
        if (wid < m_cnt && lane < 16) {
            const int m = m_base + wid;
            const float xsc = s_u_sc[m] * ws2_up;
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float raw = s_out[sb * 128 + wid * 16 + lane] + s_out[(4 + sb) * 128 + wid * 16 + lane];
                const float lg = __bfloat162float(__float2bfloat16_rn(raw * xsc));
                const float sg = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg)));
                const float h0 = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg * h0));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const int64_t x_m = static_cast<int64_t>(m) * 2048;
            x_bf16[x_m + ch] = bf_a;
            if (tap_feats && tap_idx >= 0) {
                tap_feats[static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048 + ch] = bf_a;
            }
            if (x_h2) {
                float ac = fminf(fmaxf(__bfloat162float(bf_a), -65000.0f), 65000.0f);
                float ap = __shfl_xor_sync(0xFFFFu, ac, 1);
                if ((lane & 1) == 0) {
                    x_h2[static_cast<int64_t>(m) * 1024 + blk16 * 8 + (lane >> 1)] = __floats2half2_rn(ac, ap);
                }
                if (blk16 == 0 && lane == 0 && x_sc) x_sc[m] = 1.0f;
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3);
    if constexpr (M_TILES >= 2) { if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3); }
    if constexpr (M_TILES >= 3) { if (M > 16) flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3); }
}

__global__ void q4_ple_ngram_gather_k(
    const int32_t* __restrict__ tok_ids,            // [M]
    const int32_t* __restrict__ ple_prev_toks,      // [2] = {tok_{pos-2}, tok_{pos-1}}
    const int32_t* __restrict__ d_tree_parent,      // nullable [M]
    const int64_t* __restrict__ layer_multipliers,  // [3]
    const int64_t* __restrict__ head_vocab_sizes,   // [16]
    const int64_t* __restrict__ head_offsets,       // [16]
    const __nv_fp8_e4m3* __restrict__ ngram_fp8,    // [total_rows, 128] (nullable if BF16)
    const __nv_bfloat16* __restrict__ ngram_bf16,   // [total_rows, 128] (nullable if FP8)
    float ngram_scale,
    int64_t total_rows,
    __nv_bfloat16* __restrict__ ple_emb_out,        // [M, 2048]
    int32_t* __restrict__ ple_stash_toks,           // nullable [ENG_MAX_SPEC_M]
    int M,
    const uint8_t* __restrict__ ngram_q4 = nullptr,    // Stage 3C: [total_rows, 64] packed 4-bit nibbles
    const uint8_t* __restrict__ ngram_q4_rs = nullptr, // Stage 3C: optional [total_rows] FP8 E4M3 row scales
    const float* __restrict__ ngram_lut16 = nullptr,   // Stage 3C: [16] FP32 Lloyd-Max LUT
    float ngram_q4_scale_mult = 1.0f
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..15 (0..7 = bigram, 8..15 = trigram)
    const int d = threadIdx.x; // 0..127
    if (t >= M) return;

    const int32_t eos = Q4Plan::EOS_TOKEN_ID;
    const int32_t cur = tok_ids[t];
    if (h == 0 && d == 0 && ple_stash_toks && t < ENG_MAX_SPEC_M) {
        ple_stash_toks[t] = cur;
    }

    int32_t p1, p2;
    if (!d_tree_parent) {
        p1 = (t >= 1) ? tok_ids[t - 1] : ple_prev_toks[1];
        p2 = (t >= 2) ? tok_ids[t - 2] : ((t == 1) ? ple_prev_toks[1] : ple_prev_toks[0]);
    } else {
        const int par1 = d_tree_parent[t];
        p1 = (par1 >= 0) ? tok_ids[par1] : ple_prev_toks[1];
        const int par2 = (par1 >= 0) ? d_tree_parent[par1] : -1;
        p2 = (par1 >= 0) ? ((par2 >= 0) ? tok_ids[par2] : ple_prev_toks[1]) : ple_prev_toks[0];
    }

    // Exact _shift_right_ignore_eos for shift=0, 1, 2
    const int64_t t0 = static_cast<int64_t>(cur);
    const int64_t t1 = static_cast<int64_t>(p1);
    const int64_t t2 = (p1 == eos || p2 == eos) ? static_cast<int64_t>(eos) : static_cast<int64_t>(p2);

    int64_t mixed = (t0 * layer_multipliers[0]) ^ (t1 * layer_multipliers[1]);
    if (h >= 8) {
        mixed ^= (t2 * layer_multipliers[2]);
    }
    const int64_t vsz = head_vocab_sizes[h];
    int64_t rem = mixed % vsz;
    if (rem < 0) rem += vsz;
    int64_t row = rem + head_offsets[h];
    if (row < 0 || row >= total_rows) row = 0;

    __nv_bfloat16 out_val;
    if (ngram_q4 && ngram_lut16) {
        const uint8_t b = ngram_q4[row * 64 + (d >> 1)];
        const uint8_t q = (d & 1) ? (b >> 4) : (b & 0x0Fu);
        float val = ngram_lut16[q];
        if (ngram_q4_rs) val *= eng_decode_fp8_e4m3(ngram_q4_rs[row]) * ngram_q4_scale_mult;
        out_val = __float2bfloat16_rn(val);
    } else if (ngram_fp8) {
        uint8_t b = reinterpret_cast<const uint8_t*>(ngram_fp8)[row * 128 + d];
        out_val = __float2bfloat16_rn(eng_decode_fp8_e4m3(b) * ngram_scale);
    } else if (ngram_bf16) {
        out_val = ngram_bf16[row * 128 + d];
    } else {
        out_val = __float2bfloat16_rn(0.0f);
    }
    ple_emb_out[static_cast<int64_t>(t) * 2048 + h * 128 + d] = out_val;
}

// Fused PLE Gate + Norm-Key + Norm-Query + Norm-Conv:
//   kn = norm_key(key_raw) [group 2048, 1+w]
//   qn = norm_query(h_in)  [group 2048, 1+w]
//   g = sum(kn * qn) / sqrt(2048)
//   g = sign(g) * sqrt(max(|g|, 1e-6))
//   gv = sigmoid(g) * val_in
//   gv_norm = norm_conv(gv) [group 2048, 1+w]
// Grid: dim3(M, 4), Block: 256 (8 elements/thread = 2048!).
__global__ void q4_ple_gate_norm_k(
    const __nv_bfloat16* __restrict__ h_in,       // [M, 8192]
    const __nv_bfloat16* __restrict__ key_raw,    // [M, 8192] (or fused [M, kv_stride]!)
    const __nv_bfloat16* __restrict__ val_in,     // [M, 2048] (or fused [M, kv_stride]!)
    const __nv_bfloat16* __restrict__ norm_key_w, // [8192]
    const __nv_bfloat16* __restrict__ norm_qry_w, // [8192]
    const __nv_bfloat16* __restrict__ norm_cnv_w, // [8192]
    __nv_bfloat16* __restrict__ gv_out,           // [M, 8192]
    __nv_bfloat16* __restrict__ gv_norm_out,      // [M, 8192]
    int M, float eps, int kv_stride = 0
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int m = blockIdx.x;
    const int b = blockIdx.y; // 0..3
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;

    const int64_t off8 = static_cast<int64_t>(m) * 8192 + b * 2048;
    const int64_t off2 = static_cast<int64_t>(m) * 2048;
    const int64_t off_k = (kv_stride > 0) ? (static_cast<int64_t>(m) * kv_stride + b * 2048) : off8;
    const int64_t off_v = (kv_stride > 0) ? (static_cast<int64_t>(m) * kv_stride + 8192) : off2;

    const uint4 kv = reinterpret_cast<const uint4*>(key_raw + off_k)[tid];
    const uint4 qv = reinterpret_cast<const uint4*>(h_in + off8)[tid];
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);

    float kf[8], qf[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 k2 = __bfloat1622float2(kb[i]);
        float2 q2 = __bfloat1622float2(qb[i]);
        kf[2 * i] = k2.x; kf[2 * i + 1] = k2.y;
        qf[2 * i] = q2.x; qf[2 * i + 1] = q2.y;
        sq_k = fmaf(k2.x, k2.x, fmaf(k2.y, k2.y, sq_k));
        sq_q = fmaf(q2.x, q2.x, fmaf(q2.y, q2.y, sq_q));
    }
    sq_k = eng_warp_sum(sq_k);
    sq_q = eng_warp_sum(sq_q);
    __shared__ float swk[8], swq[8], swg[8];
    if (lane == 0) { swk[wid] = sq_k; swq[wid] = sq_q; }
    __syncthreads();
    if (wid == 0) {
        float sk = (lane < 8) ? swk[lane] : 0.0f;
        float sq = (lane < 8) ? swq[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
        }
        if (lane == 0) {
            swk[0] = rsqrtf(sk * (1.0f / 2048.0f) + eps);
            swq[0] = rsqrtf(sq * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    const float rstd_k = swk[0], rstd_q = swq[0];

    const uint4 wkv = reinterpret_cast<const uint4*>(norm_key_w + b * 2048)[tid];
    const uint4 wqv = reinterpret_cast<const uint4*>(norm_qry_w + b * 2048)[tid];
    const __nv_bfloat162* wkb = reinterpret_cast<const __nv_bfloat162*>(&wkv);
    const __nv_bfloat162* wqb = reinterpret_cast<const __nv_bfloat162*>(&wqv);

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wk2 = __bfloat1622float2(wkb[i]);
        float2 wq2 = __bfloat1622float2(wqb[i]);
        // Exact BF16 intermediate matching Qwen4MoeTextRMSNorm returning BF16
        float kn0 = __bfloat162float(__float2bfloat16_rn(kf[2 * i]     * rstd_k * (1.0f + wk2.x)));
        float kn1 = __bfloat162float(__float2bfloat16_rn(kf[2 * i + 1] * rstd_k * (1.0f + wk2.y)));
        float qn0 = __bfloat162float(__float2bfloat16_rn(qf[2 * i]     * rstd_q * (1.0f + wq2.x)));
        float qn1 = __bfloat162float(__float2bfloat16_rn(qf[2 * i + 1] * rstd_q * (1.0f + wq2.y)));
        dot = fmaf(kn0, qn0, fmaf(kn1, qn1, dot));
    }
    dot = eng_warp_sum(dot);
    if (lane == 0) swg[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float dg = (lane < 8) ? swg[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) dg += __shfl_xor_sync(0xffffffffu, dg, o);
        if (lane == 0) {
            float g = dg * 0.02209708691207961f; // 1 / sqrt(2048)
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
            swg[0] = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(gs)));
        }
    }
    __syncthreads();
    const float gate_sig = swg[0];

    const uint4 vv = reinterpret_cast<const uint4*>(val_in + off_v)[tid];
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    uint4 gvv;
    __nv_bfloat162* gvb = reinterpret_cast<__nv_bfloat162*>(&gvv);
    float gvf[8];
    float sq_gv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 v2 = __bfloat1622float2(vb[i]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(gate_sig * v2.x, gate_sig * v2.y);
        gvb[i] = b2;
        float2 f2 = __bfloat1622float2(b2);
        gvf[2 * i] = f2.x; gvf[2 * i + 1] = f2.y;
        sq_gv = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq_gv));
    }
    reinterpret_cast<uint4*>(gv_out + off8)[tid] = gvv;

    sq_gv = eng_warp_sum(sq_gv);
    if (lane == 0) swk[wid] = sq_gv;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? swk[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) swk[0] = rsqrtf(s * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rstd_c = swk[0];

    const uint4 wcv = reinterpret_cast<const uint4*>(norm_cnv_w + b * 2048)[tid];
    const __nv_bfloat162* wcb = reinterpret_cast<const __nv_bfloat162*>(&wcv);
    uint4 gnv;
    __nv_bfloat162* gnb = reinterpret_cast<__nv_bfloat162*>(&gnv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wc2 = __bfloat1622float2(wcb[i]);
        gnb[i] = __floats2bfloat162_rn(
            gvf[2 * i]     * rstd_c * (1.0f + wc2.x),
            gvf[2 * i + 1] * rstd_c * (1.0f + wc2.y));
    }
    reinterpret_cast<uint4*>(gv_norm_out + off8)[tid] = gnv;
}

// Dilated Causal Depthwise Conv1D (k=4, dilation=3, state_len=9, activation=silu) + Residual Add into h_io!
// Also stashes gv_norm into ple_stash_gv_norm when !commit_direct.
// Grid: dim3(32, M), Block: 256 (32 * 256 = 8192 channels!).
__global__ void q4_ple_dilated_conv_add_k(
    __nv_bfloat16* __restrict__ h_io,                // [M, 8192] in-place h += gv + conv_out
    const __nv_bfloat16* __restrict__ gv_in,         // [M, 8192]
    const __nv_bfloat16* __restrict__ gv_norm_in,    // [M, 8192]
    const __nv_bfloat16* __restrict__ conv_w,        // [4, 8192] (0=t-9, 1=t-6, 2=t-3, 3=t)
    const __nv_bfloat16* __restrict__ conv_state,    // [9, 8192] (0=pos-9 .. 8=pos-1)
    const int32_t* __restrict__ d_tree_parent,       // nullable [M]
    __nv_bfloat16* __restrict__ ple_stash_gv_norm,   // nullable [ENG_MAX_SPEC_M, 8192]
    int M
) {
    const int c = blockIdx.x * 256 + threadIdx.x; // 0..8191
    const int t = blockIdx.y; // 0..M-1
    if (c >= 8192 || t >= M) return;

    const float w0 = __bfloat162float(conv_w[0 * 8192 + c]);
    const float w1 = __bfloat162float(conv_w[1 * 8192 + c]);
    const float w2 = __bfloat162float(conv_w[2 * 8192 + c]);
    const float w3 = __bfloat162float(conv_w[3 * 8192 + c]);

    const __nv_bfloat16 x0_bf = gv_norm_in[static_cast<int64_t>(t) * 8192 + c];
    if (ple_stash_gv_norm && t < ENG_MAX_SPEC_M) {
        ple_stash_gv_norm[static_cast<int64_t>(t) * 8192 + c] = x0_bf;
    }

    auto fetch_lag = [&](int lag) -> float {
        if (!d_tree_parent) {
            const int idx = t - lag;
            if (idx >= 0) return __bfloat162float(gv_norm_in[static_cast<int64_t>(idx) * 8192 + c]);
            return __bfloat162float(conv_state[static_cast<int64_t>(9 + idx) * 8192 + c]);
        } else {
            int cur = t;
            int rem = lag;
            while (rem > 0 && cur > 0) {
                cur = d_tree_parent[cur];
                rem--;
            }
            if (rem == 0) return __bfloat162float(gv_norm_in[static_cast<int64_t>(cur) * 8192 + c]);
            return __bfloat162float(conv_state[static_cast<int64_t>(9 - rem) * 8192 + c]);
        }
    };

    const float x_m9 = fetch_lag(9);
    const float x_m6 = fetch_lag(6);
    const float x_m3 = fetch_lag(3);
    const float x_0  = __bfloat162float(x0_bf);

    const float conv_raw = fmaf(w0, x_m9, fmaf(w1, x_m6, fmaf(w2, x_m3, w3 * x_0)));
    const float conv_act = __bfloat162float(__float2bfloat16_rn(eng_silu(conv_raw)));
    const float gv_val   = __bfloat162float(gv_in[static_cast<int64_t>(t) * 8192 + c]);
    const float ple_out  = __bfloat162float(__float2bfloat16_rn(gv_val + conv_act));
    const float h_old    = __bfloat162float(h_io[static_cast<int64_t>(t) * 8192 + c]);
    h_io[static_cast<int64_t>(t) * 8192 + c] = __float2bfloat16_rn(h_old + ple_out);
}

// Wave A.2: 128-bit Vectorized Stride-3 Register-Sliding PLE Dilated Conv + Residual Add (131,072 CTAs -> 500 CTAs = 262x fewer CTAs!)
// Grid: dim3(4, (M + 32) / 33), Block: 256 (each thread owns 8 contiguous BF16 channels = 1 uint4 across 33 tokens!).
__global__ void __launch_bounds__(256, 3)
q4_ple_dilated_conv_add_pf_vec8_k(
    __nv_bfloat16* __restrict__ h_io,             // [M, 8192]
    const __nv_bfloat16* __restrict__ gv_in,      // [M, 8192]
    const __nv_bfloat16* __restrict__ gv_norm_in, // [M, 8192]
    const __nv_bfloat16* __restrict__ conv_w,     // [4, 8192]
    const __nv_bfloat16* __restrict__ conv_state, // [9, 8192]
    int M
) {
    const int c_u4  = blockIdx.x * 256 + threadIdx.x; // 0..1023 (1024 * 8 = 8192)
    const int t0    = blockIdx.y * 33;
    const int t_end = min(M, t0 + 33);
    if (c_u4 >= 1024 || t0 >= M) return;

    const uint4 w0_u = reinterpret_cast<const uint4*>(conv_w + 0 * 8192)[c_u4];
    const uint4 w1_u = reinterpret_cast<const uint4*>(conv_w + 1 * 8192)[c_u4];
    const uint4 w2_u = reinterpret_cast<const uint4*>(conv_w + 2 * 8192)[c_u4];
    const uint4 w3_u = reinterpret_cast<const uint4*>(conv_w + 3 * 8192)[c_u4];
    const __nv_bfloat162* w0_b = reinterpret_cast<const __nv_bfloat162*>(&w0_u);
    const __nv_bfloat162* w1_b = reinterpret_cast<const __nv_bfloat162*>(&w1_u);
    const __nv_bfloat162* w2_b = reinterpret_cast<const __nv_bfloat162*>(&w2_u);
    const __nv_bfloat162* w3_b = reinterpret_cast<const __nv_bfloat162*>(&w3_u);
    float2 w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = __bfloat1622float2(w0_b[i]);
        w1[i] = __bfloat1622float2(w1_b[i]);
        w2[i] = __bfloat1622float2(w2_b[i]);
        w3[i] = __bfloat1622float2(w3_b[i]);
    }

    auto load_gvn = [&](int idx) -> uint4 {
        if (idx >= 0) return reinterpret_cast<const uint4*>(gv_norm_in + static_cast<int64_t>(idx) * 8192)[c_u4];
        return reinterpret_cast<const uint4*>(conv_state + static_cast<int64_t>(9 + idx) * 8192)[c_u4];
    };

    #pragma unroll
    for (int rem = 0; rem < 3; ++rem) {
        if (t0 + rem >= t_end) break;
        uint4 u_m9 = load_gvn(t0 + rem - 9);
        uint4 u_m6 = load_gvn(t0 + rem - 6);
        uint4 u_m3 = load_gvn(t0 + rem - 3);
        for (int t = t0 + rem; t < t_end; t += 3) {
            const uint4 u_0   = reinterpret_cast<const uint4*>(gv_norm_in + static_cast<int64_t>(t) * 8192)[c_u4];
            const uint4 gv_u  = reinterpret_cast<const uint4*>(gv_in      + static_cast<int64_t>(t) * 8192)[c_u4];
            const uint4 ho_u  = reinterpret_cast<const uint4*>(h_io       + static_cast<int64_t>(t) * 8192)[c_u4];
            const __nv_bfloat162* b_m9 = reinterpret_cast<const __nv_bfloat162*>(&u_m9);
            const __nv_bfloat162* b_m6 = reinterpret_cast<const __nv_bfloat162*>(&u_m6);
            const __nv_bfloat162* b_m3 = reinterpret_cast<const __nv_bfloat162*>(&u_m3);
            const __nv_bfloat162* b_0  = reinterpret_cast<const __nv_bfloat162*>(&u_0);
            const __nv_bfloat162* b_gv = reinterpret_cast<const __nv_bfloat162*>(&gv_u);
            const __nv_bfloat162* b_ho = reinterpret_cast<const __nv_bfloat162*>(&ho_u);
            uint4 hn_u;
            __nv_bfloat162* b_hn = reinterpret_cast<__nv_bfloat162*>(&hn_u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f9  = __bfloat1622float2(b_m9[i]);
                const float2 f6  = __bfloat1622float2(b_m6[i]);
                const float2 f3  = __bfloat1622float2(b_m3[i]);
                const float2 f0  = __bfloat1622float2(b_0[i]);
                const float2 fgv = __bfloat1622float2(b_gv[i]);
                const float2 fho = __bfloat1622float2(b_ho[i]);
                const float cr_x = fmaf(w0[i].x, f9.x, fmaf(w1[i].x, f6.x, fmaf(w2[i].x, f3.x, w3[i].x * f0.x)));
                const float cr_y = fmaf(w0[i].y, f9.y, fmaf(w1[i].y, f6.y, fmaf(w2[i].y, f3.y, w3[i].y * f0.y)));
                const float ca_x = __bfloat162float(__float2bfloat16_rn(eng_silu(cr_x)));
                const float ca_y = __bfloat162float(__float2bfloat16_rn(eng_silu(cr_y)));
                const float po_x = __bfloat162float(__float2bfloat16_rn(fgv.x + ca_x));
                const float po_y = __bfloat162float(__float2bfloat16_rn(fgv.y + ca_y));
                b_hn[i] = __floats2bfloat162_rn(fho.x + po_x, fho.y + po_y);
            }
            reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(t) * 8192)[c_u4] = hn_u;
            u_m9 = u_m6;
            u_m6 = u_m3;
            u_m3 = u_0;
        }
    }
}

// Direct n-gram prefill. Half a warp reads each 64-byte packed row and
// writes sixteen contiguous uint4 values. The low nibble comes first.
__global__ void w13_ple_gather_k(
    const int32_t* __restrict__ ids, const int32_t* __restrict__ prev,
    const int64_t* __restrict__ mul, const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets, int64_t rows, const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales, const float* __restrict__ lut, float mult,
    __nv_bfloat16* __restrict__ emb
) {
    const int m=blockIdx.x, tid=threadIdx.x, head=tid>>4, lane=tid&15;
    const int32_t eos=Q4Plan::EOS_TOKEN_ID;
    const int32_t p1=m ? ids[m-1] : prev[1];
    const int32_t p2=m>=2 ? ids[m-2] : prev[m];
    const int32_t p2e=(p1==eos || p2==eos) ? eos : p2;
    int64_t hash=(ids[m]*mul[0])^(p1*mul[1]);
    if (head>=8) hash^=p2e*mul[2];
    int64_t row=hash%sizes[head];
    if (row<0) row+=sizes[head];
    row+=offsets[head];
    if (row<0 || row>=rows) row=0;
    const uint32_t qs=reinterpret_cast<const uint32_t*>(packed+row*64)[lane];
    const float scale=scales ? eng_decode_fp8_e4m3(scales[row])*mult : 1.f;
    const float entry=lut[lane];
    uint4 out;
    auto* dst=reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i=0;i<4;++i) {
        float x=__shfl_sync(0xffffffffu,entry,(qs>>(8*i))&15);
        float y=__shfl_sync(0xffffffffu,entry,(qs>>(8*i+4))&15);
        dst[i]=__floats2bfloat162_rn(x*scale,y*scale);
    }
    reinterpret_cast<uint4*>(emb)[m*256+tid]=out;
}

// Preserve both full-M BF16 GEMMs. Tile by time only after projection.
struct W13PleGate {
    uint4 q,gv;
    float2 stats;
};

__device__ __forceinline__ W13PleGate w13_ple_gate(
    const __nv_bfloat16* h_in, const __nv_bfloat16* key_raw,
    const __nv_bfloat16* val_in, const __nv_bfloat16* norm_key_w,
    const __nv_bfloat16* norm_qry_w, int m, int b, float eps
) {
    constexpr int kv_stride=0;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;

    const int64_t off8 = static_cast<int64_t>(m) * 8192 + b * 2048;
    const int64_t off2 = static_cast<int64_t>(m) * 2048;
    const int64_t off_k = (kv_stride > 0) ? (static_cast<int64_t>(m) * kv_stride + b * 2048) : off8;
    const int64_t off_v = (kv_stride > 0) ? (static_cast<int64_t>(m) * kv_stride + 8192) : off2;

    const uint4 kv = reinterpret_cast<const uint4*>(key_raw + off_k)[tid];
    const uint4 qv = reinterpret_cast<const uint4*>(h_in + off8)[tid];
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);

    float kf[8], qf[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 k2 = __bfloat1622float2(kb[i]);
        float2 q2 = __bfloat1622float2(qb[i]);
        kf[2 * i] = k2.x; kf[2 * i + 1] = k2.y;
        qf[2 * i] = q2.x; qf[2 * i + 1] = q2.y;
        sq_k = fmaf(k2.x, k2.x, fmaf(k2.y, k2.y, sq_k));
        sq_q = fmaf(q2.x, q2.x, fmaf(q2.y, q2.y, sq_q));
    }
    sq_k = eng_warp_sum(sq_k);
    sq_q = eng_warp_sum(sq_q);
    __shared__ float swk[8], swq[8], swg[8];
    if (lane == 0) { swk[wid] = sq_k; swq[wid] = sq_q; }
    __syncthreads();
    if (wid == 0) {
        float sk = (lane < 8) ? swk[lane] : 0.0f;
        float sq = (lane < 8) ? swq[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
        }
        if (lane == 0) {
            swk[0] = rsqrtf(sk * (1.0f / 2048.0f) + eps);
            swq[0] = rsqrtf(sq * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    const float rstd_k = swk[0], rstd_q = swq[0];

    const uint4 wkv = reinterpret_cast<const uint4*>(norm_key_w + b * 2048)[tid];
    const uint4 wqv = reinterpret_cast<const uint4*>(norm_qry_w + b * 2048)[tid];
    const __nv_bfloat162* wkb = reinterpret_cast<const __nv_bfloat162*>(&wkv);
    const __nv_bfloat162* wqb = reinterpret_cast<const __nv_bfloat162*>(&wqv);

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wk2 = __bfloat1622float2(wkb[i]);
        float2 wq2 = __bfloat1622float2(wqb[i]);
        // Exact BF16 intermediate matching Qwen4MoeTextRMSNorm returning BF16
        float kn0 = __bfloat162float(__float2bfloat16_rn(kf[2 * i]     * rstd_k * (1.0f + wk2.x)));
        float kn1 = __bfloat162float(__float2bfloat16_rn(kf[2 * i + 1] * rstd_k * (1.0f + wk2.y)));
        float qn0 = __bfloat162float(__float2bfloat16_rn(qf[2 * i]     * rstd_q * (1.0f + wq2.x)));
        float qn1 = __bfloat162float(__float2bfloat16_rn(qf[2 * i + 1] * rstd_q * (1.0f + wq2.y)));
        dot = fmaf(kn0, qn0, fmaf(kn1, qn1, dot));
    }
    dot = eng_warp_sum(dot);
    if (lane == 0) swg[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float dg = (lane < 8) ? swg[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) dg += __shfl_xor_sync(0xffffffffu, dg, o);
        if (lane == 0) {
            float g = dg * 0.02209708691207961f; // 1 / sqrt(2048)
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
            swg[0] = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(gs)));
        }
    }
    __syncthreads();
    const float gate_sig = swg[0];

    const uint4 vv = reinterpret_cast<const uint4*>(val_in + off_v)[tid];
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    uint4 gvv;
    __nv_bfloat162* gvb = reinterpret_cast<__nv_bfloat162*>(&gvv);
    float sq_gv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 v2 = __bfloat1622float2(vb[i]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(gate_sig * v2.x, gate_sig * v2.y);
        gvb[i] = b2;
        float2 f2 = __bfloat1622float2(b2);
        sq_gv = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq_gv));
    }


    sq_gv = eng_warp_sum(sq_gv);
    if (lane == 0) swk[wid] = sq_gv;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? swk[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) swk[0] = rsqrtf(s * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rstd_c = swk[0];
    // Next iteration uses the same shared reduction scratch.
    __syncthreads();
    return {qv,gvv,make_float2(gate_sig,rstd_c)};
}

__device__ __forceinline__ uint4 w13_ple_norm(uint4 gv, float rstd, uint4 weight) {
    uint4 out;
    auto* g=reinterpret_cast<const __nv_bfloat162*>(&gv);
    auto* w=reinterpret_cast<const __nv_bfloat162*>(&weight);
    auto* o=reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float2 v=__bfloat1622float2(g[i]),c=__bfloat1622float2(w[i]);
        o[i]=__floats2bfloat162_rn(v.x*rstd*(1.f+c.x), v.y*rstd*(1.f+c.y));
    }
    return out;
}

__device__ __forceinline__ uint4 w13_ple_value(uint4 val, float gate) {
    uint4 gv;
    auto* v=reinterpret_cast<const __nv_bfloat162*>(&val);
    auto* g=reinterpret_cast<__nv_bfloat162*>(&gv);
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float2 f=__bfloat1622float2(v[i]);
        g[i]=__floats2bfloat162_rn(gate*f.x,gate*f.y);
    }
    return gv;
}

__device__ __forceinline__ uint4 w13_ple_add(
    uint4 q,uint4 gv,uint4 x9,uint4 x6,uint4 x3,uint4 x0,
    uint4 w0,uint4 w1,uint4 w2,uint4 w3
) {
    auto get=[](const uint4& v, int i) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[i]);
    };
    uint4 out;
    auto* dst=reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float2 a=get(w0,i),b=get(w1,i),c=get(w2,i),d=get(w3,i);
        const float2 u=get(x9,i),v=get(x6,i),w=get(x3,i),x=get(x0,i);
        const float2 y=get(gv,i),h=get(q,i);
        const float rx=fmaf(a.x,u.x,fmaf(b.x,v.x,fmaf(c.x,w.x,d.x*x.x)));
        const float ry=fmaf(a.y,u.y,fmaf(b.y,v.y,fmaf(c.y,w.y,d.y*x.y)));
        const float cx=__bfloat162float(__float2bfloat16_rn(eng_silu(rx)));
        const float cy=__bfloat162float(__float2bfloat16_rn(eng_silu(ry)));
        const float px=__bfloat162float(__float2bfloat16_rn(y.x+cx));
        const float py=__bfloat162float(__float2bfloat16_rn(y.y+cy));
        dst[i]=__floats2bfloat162_rn(h.x+px,h.y+py);
    }
    return out;
}

constexpr int W13_PLE_TILE=96;

// FUSED reserves nine (gv,norm) rows at each internal time boundary, so a
// CTA updating h in-place never reads h written by another CTA. STATS only
// stores four pairs of gate and inverse RMS per token.
template<bool FUSED>
__global__ void __launch_bounds__(256) w13_ple_prepare_k(
    const __nv_bfloat16* h, const __nv_bfloat16* key, const __nv_bfloat16* val,
    const __nv_bfloat16* wk,const __nv_bfloat16* wq,const __nv_bfloat16* wc,
    __nv_bfloat16* scratch, __nv_bfloat16* norm, float eps
) {
    const int i=blockIdx.x, b=blockIdx.y;
    const int m=FUSED ? (i/9+1)*W13_PLE_TILE-9+i%9 : i;
    const W13PleGate a=w13_ple_gate(h,key,val,wk,wq,m,b,eps);
    if constexpr (FUSED) {
        const int u=b*256+threadIdx.x;
        const uint4 weight=reinterpret_cast<const uint4*>(wc)[u];
        reinterpret_cast<uint4*>(scratch)[i*1024+u]=a.gv;
        reinterpret_cast<uint4*>(norm)[i*1024+u]=w13_ple_norm(a.gv,a.stats.y,weight);
    } else if (threadIdx.x==0) {
        reinterpret_cast<float2*>(scratch)[m*4+b]=a.stats;
    }
}

template<bool FUSED>
__global__ void __launch_bounds__(256,2) w13_ple_slide_k(
    __nv_bfloat16* h, const __nv_bfloat16* key, const __nv_bfloat16* val,
    const __nv_bfloat16* wk,const __nv_bfloat16* wq,const __nv_bfloat16* wc,
    const __nv_bfloat16* weights, const __nv_bfloat16* state,
    const __nv_bfloat16* scratch, __nv_bfloat16* norm, int M,float eps
) {
    const int tile=blockIdx.y/3, rem=blockIdx.y%3;
    const int b=blockIdx.x,u=b*256+threadIdx.x;
    const int first=tile*W13_PLE_TILE+rem, edge=(tile+1)*W13_PLE_TILE;
    if (first>=M) return;
    const auto* conv=reinterpret_cast<const uint4*>(weights)+u;
    const uint4 weight=reinterpret_cast<const uint4*>(wc)[u];
    const uint4 w0=conv[0],w1=conv[1024],w2=conv[2048],w3=conv[3072];
    auto stats=[&](int t) { return reinterpret_cast<const float2*>(scratch)[t*4+b]; };
    auto value=[&](int t) { return reinterpret_cast<const uint4*>(val)[t*256+threadIdx.x]; };
    auto lag=[&](int i) {
        const int row=rem+i;
        if (!tile) return reinterpret_cast<const uint4*>(state)[row*1024+u];
        if constexpr (FUSED) {
            return reinterpret_cast<const uint4*>(norm)[((tile-1)*9+row)*1024+u];
        } else {
            const int t=tile*W13_PLE_TILE-9+row;
            const float2 gs=stats(t);
            return w13_ple_norm(w13_ple_value(value(t),gs.x),gs.y,weight);
        }
    };
    uint4 x9=lag(0),x6=lag(3),x3=lag(6);
    #pragma unroll 1
    for (int m=first;m<min(edge,M);m+=3) {
        const int u4=m*1024+u;
        uint4 q,gv,x0;
        if constexpr (FUSED) {
            if (edge<M && m>=edge-9) {
                const int k=(tile*9+m-edge+9)*1024+u;
                q=reinterpret_cast<const uint4*>(h)[u4];
                gv=reinterpret_cast<const uint4*>(scratch)[k];
                x0=reinterpret_cast<const uint4*>(norm)[k];
            } else {
                const W13PleGate a=w13_ple_gate(h,key,val,wk,wq,m,b,eps);
                q=a.q;
                gv=a.gv;
                x0=w13_ple_norm(gv,a.stats.y,weight);
            }
        } else {
            q=reinterpret_cast<const uint4*>(h)[u4];
            const float2 gs=stats(m);
            gv=w13_ple_value(value(m),gs.x);
            x0=w13_ple_norm(gv,gs.y,weight);
        }
        // The original commit reads exactly these final nine rows. They
        // are disjoint from the compact histories, even for M=tile+1.
        if (m>=M-9) reinterpret_cast<uint4*>(norm)[u4]=x0;
        reinterpret_cast<uint4*>(h)[u4]=w13_ple_add(q,gv,x9,x6,x3,x0,w0,w1,w2,w3);
        x9=x6; x6=x3; x3=x0;
    }
}

// Scratch uses the original ple_gv and ple_gv_norm capacity. No new allocation.
inline void w13_ple_launch(
    int mode, __nv_bfloat16* h, const __nv_bfloat16* key, const __nv_bfloat16* val,
    const __nv_bfloat16* wk,const __nv_bfloat16* wq,const __nv_bfloat16* wc,
    const __nv_bfloat16* weights, const __nv_bfloat16* state,
    __nv_bfloat16* scratch, __nv_bfloat16* norm, int M,float eps,cudaStream_t stream
) {
    const int tiles=(M+W13_PLE_TILE-1)/W13_PLE_TILE;
    if (mode==1) {
        if (tiles>1) w13_ple_prepare_k<true><<<dim3((tiles-1)*9,4),256,0,stream>>>(
            h,key,val,wk,wq,wc,scratch,norm,eps);
        w13_ple_slide_k<true><<<dim3(4,tiles*3),256,0,stream>>>(
            h,key,val,wk,wq,wc,weights,state,scratch,norm,M,eps);
    } else {
        w13_ple_prepare_k<false><<<dim3(M,4),256,0,stream>>>(
            h,key,val,wk,wq,wc,scratch,norm,eps);
        w13_ple_slide_k<false><<<dim3(4,tiles*3),256,0,stream>>>(
            h,key,val,wk,wq,wc,weights,state,scratch,norm,M,eps);
    }
}

// Commit L accepted tokens (along optional d_commit_path) into Layer-1 PLE state (prev_toks[2] + conv_state[9, 8192]).
// Supports BOTH direct prefill/AR (src_toks/src_gv_norm = step inputs, L = M) AND speculative commit (src = stash, L = n_acc+1)!
// Grid: (32), Block: 256 (32 * 256 = 8192 channels, <1.5 us!).
__global__ void q4_ple_commit_k(
    int32_t* __restrict__ ple_prev_toks,           // [2]
    __nv_bfloat16* __restrict__ ple_conv_state,    // [9, 8192]
    const int32_t* __restrict__ src_toks,          // [M]
    const __nv_bfloat16* __restrict__ src_gv_norm, // [M, 8192]
    const int32_t* __restrict__ d_commit_path,     // nullable [L]
    int L
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192 || L <= 0) return;

    if (c == 0) {
        const int32_t old1 = ple_prev_toks[1];
        const int last_idx = d_commit_path ? d_commit_path[L - 1] : (L - 1);
        const int32_t new1 = src_toks[last_idx];
        int32_t new0;
        if (L >= 2) {
            const int prev_idx = d_commit_path ? d_commit_path[L - 2] : (L - 2);
            new0 = src_toks[prev_idx];
        } else {
            new0 = old1;
        }
        ple_prev_toks[0] = new0;
        ple_prev_toks[1] = new1;
    }

    // Shift 9-element ring state cleanly in registers (ZERO aliasing hazard!)
    __nv_bfloat16 old_st[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) old_st[i] = ple_conv_state[static_cast<int64_t>(i) * 8192 + c];

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        // New slot i corresponds to position (L - 9 + i) relative to the start of this commit
        const int rel = L - 9 + i;
        __nv_bfloat16 val;
        if (rel < 0) {
            val = old_st[9 + rel];
        } else {
            const int src_t = d_commit_path ? d_commit_path[rel] : rel;
            val = src_gv_norm[static_cast<int64_t>(src_t) * 8192 + c];
        }
        ple_conv_state[static_cast<int64_t>(i) * 8192 + c] = val;
    }
}

// ============================================================================
// 3. Qwen4 QSA Indexer + Exact Radix Top-512 + QSA Sparse Attention (10 Full-Attn Layers)
// ============================================================================

// Stage 3B: Exact nearest FP4 E2M1 nibble encoder (0..15, 0 branches) + 128-thread NVFP4 QSA K store!
// Layout: qsa_k_q4 [max_groups, 4] uint4 (64B/group = 128 FP4 nibbles), qsa_k_s8 [max_groups, 2] uint32_t (8 FP8 E4M3 scales for 16-elem blocks)!
__device__ __forceinline__ uint32_t q4_quant_e2m1_nib(float v) {
    const uint32_t s = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    const uint32_t c = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f)
                     + (a >= 2.5f)  + (a >= 3.5f)  + (a >= 5.0f);
    return s | c;
}

__device__ __forceinline__ void q4_qsa_store_k_nvfp4(
    int d, float kval, uint4* __restrict__ dst_q4, uint32_t* __restrict__ dst_s8, uint8_t s_sc8[8]
) {
    const int blk = d >> 4; // 0..7 (8 blocks of 16 elems)
    const int sub = d & 15; // 0..15 (within 16-lane half-warp)
    float am = fabsf(kval);
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const __nv_fp8_e4m3 sc_fp8 = eng_f32_to_fp8_clamp(fmaxf(am * (1.0f / 6.0f), 1e-6f));
    uint8_t sc_u8 = 0;
    memcpy(&sc_u8, &sc_fp8, 1);
    const float sc = fmaxf(eng_decode_fp8_e4m3(sc_u8), 1e-6f);
    const uint32_t nib = q4_quant_e2m1_nib(kval / sc);
    uint32_t w = nib << ((d & 7) * 4);
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    if ((d & 7) == 0) reinterpret_cast<uint32_t*>(dst_q4)[d >> 3] = w;
    if (sub == 0) s_sc8[blk] = sc_u8;
    __syncthreads();
    if (d < 2) {
        dst_s8[d] = static_cast<uint32_t>(s_sc8[d * 4 + 0])
                  | (static_cast<uint32_t>(s_sc8[d * 4 + 1]) << 8)
                  | (static_cast<uint32_t>(s_sc8[d * 4 + 2]) << 16)
                  | (static_cast<uint32_t>(s_sc8[d * 4 + 3]) << 24);
    }
}

// Wave A.2: 5-Warp 0-Barrier 0-SMEM Prefill QSA Q+K Prep + NVFP4 K Pack (cuts 204,800 CTAs -> 40,960 CTAs = 5x fewer CTAs!)
// Grid: (M), Block: 160 (wid 0..3 = Q heads 0..3; wid 4 = K 4-token group compression + NVFP4 pack!).
__global__ void __launch_bounds__(160, 4)
q4_qsa_prep_qk_pf_k(
    const __nv_bfloat16* __restrict__ qk_raw,     // [M, 640]
    const __nv_bfloat16* __restrict__ q_nw,       // [128]
    const __nv_bfloat16* __restrict__ k_nw,       // [128]
    __nv_bfloat16* __restrict__ qsa_q_out,        // [M, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_k_tail, // [4, 128]
    __nv_bfloat16* __restrict__ qsa_k_cache,      // nullable [max_groups, 128]
    const int32_t* __restrict__ d_pos_base,
    int M, int max_groups, float eps,
    uint4* __restrict__ qsa_k_q4,                 // nullable [max_groups, 4]
    uint32_t* __restrict__ qsa_k_s8               // nullable [max_groups, 2]
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid  = threadIdx.x >> 5; // 0..4
    const int lane = threadIdx.x & 31; // 0..31

    const int pos_base = *d_pos_base;
    const float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * lane) * (1.0f / 64.0f));

    if (wid < 4) {
        const __nv_bfloat16* src = qk_raw + static_cast<int64_t>(t) * 640 + wid * 128;
        const float q0 = __bfloat162float(src[lane]);
        const float q1 = __bfloat162float(src[lane + 32]);
        const float q2 = __bfloat162float(src[lane + 64]);
        const float q3 = __bfloat162float(src[lane + 96]);
        const float sq = eng_warp_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
        const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

        const float qn0 = __bfloat162float(__float2bfloat16_rn(q0 * rstd * (1.0f + __bfloat162float(q_nw[lane]))));
        const float qn1 = __bfloat162float(__float2bfloat16_rn(q1 * rstd * (1.0f + __bfloat162float(q_nw[lane + 32]))));
        const float qn2 = __bfloat162float(__float2bfloat16_rn(q2 * rstd * (1.0f + __bfloat162float(q_nw[lane + 64]))));
        const float qn3 = __bfloat162float(__float2bfloat16_rn(q3 * rstd * (1.0f + __bfloat162float(q_nw[lane + 96]))));

        float sn, cs;
        sincosf(static_cast<float>(q4_mrope_pos(pos_base + t, lane)) * inv_freq, &sn, &cs);
        __nv_bfloat16* dst = qsa_q_out + (static_cast<int64_t>(t) * 4 + wid) * 128;
        dst[lane]      = __float2bfloat16_rn(qn0 * cs - qn1 * sn);
        dst[lane + 32] = __float2bfloat16_rn(qn1 * cs + qn0 * sn);
        dst[lane + 64] = __float2bfloat16_rn(qn2);
        dst[lane + 96] = __float2bfloat16_rn(qn3);
    } else {
        const int pos = pos_base + t;
        if ((pos & 3) != 3) return;
        const int g = pos >> 2;
        if (g >= max_groups) return;

        const int g0 = pos_base >> 2;
        const int p0 = g * 4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pj = p0 + j;
            const __nv_bfloat16* ks = (pj < pos_base)
                ? (qsa_k_tail + (pj - g0 * 4) * 128)
                : (qk_raw + static_cast<int64_t>(pj - pos_base) * 640 + 512);
            s0 += __bfloat162float(ks[lane]);
            s1 += __bfloat162float(ks[lane + 32]);
            s2 += __bfloat162float(ks[lane + 64]);
            s3 += __bfloat162float(ks[lane + 96]);
        }
        const float km0 = __bfloat162float(__float2bfloat16_rn(s0 * 0.25f));
        const float km1 = __bfloat162float(__float2bfloat16_rn(s1 * 0.25f));
        const float km2 = __bfloat162float(__float2bfloat16_rn(s2 * 0.25f));
        const float km3 = __bfloat162float(__float2bfloat16_rn(s3 * 0.25f));
        const float sq = eng_warp_sum(fmaf(km0, km0, fmaf(km1, km1, fmaf(km2, km2, km3 * km3))));
        const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

        const float kn0 = __bfloat162float(__float2bfloat16_rn(km0 * rstd * (1.0f + __bfloat162float(k_nw[lane]))));
        const float kn1 = __bfloat162float(__float2bfloat16_rn(km1 * rstd * (1.0f + __bfloat162float(k_nw[lane + 32]))));
        const float kn2 = __bfloat162float(__float2bfloat16_rn(km2 * rstd * (1.0f + __bfloat162float(k_nw[lane + 64]))));
        const float kn3 = __bfloat162float(__float2bfloat16_rn(km3 * rstd * (1.0f + __bfloat162float(k_nw[lane + 96]))));

        float sn, cs;
        sincosf(static_cast<float>(q4_mrope_pos(p0, lane)) * inv_freq, &sn, &cs);
        const float kv[4] = {
            __bfloat162float(__float2bfloat16_rn(kn0 * cs - kn1 * sn)),
            __bfloat162float(__float2bfloat16_rn(kn1 * cs + kn0 * sn)),
            kn2,
            kn3
        };
        if (qsa_k_cache) {
            __nv_bfloat16* kc = qsa_k_cache + static_cast<int64_t>(g) * 128;
            kc[lane]      = __float2bfloat16_rn(kv[0]);
            kc[lane + 32] = __float2bfloat16_rn(kv[1]);
            kc[lane + 64] = __float2bfloat16_rn(kv[2]);
            kc[lane + 96] = __float2bfloat16_rn(kv[3]);
        }
        if (qsa_k_q4 && qsa_k_s8) {
            uint32_t* dst_q4_u32 = reinterpret_cast<uint32_t*>(qsa_k_q4 + static_cast<int64_t>(g) * 4);
            uint32_t sp[4];
            #pragma unroll
            for (int qtr = 0; qtr < 4; ++qtr) {
                const float kval = kv[qtr];
                float am = fabsf(kval);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const __nv_fp8_e4m3 sc_fp8 = eng_f32_to_fp8_clamp(fmaxf(am * (1.0f / 6.0f), 1e-6f));
                uint8_t sc_u8 = 0;
                memcpy(&sc_u8, &sc_fp8, 1);
                const float sc = fmaxf(eng_decode_fp8_e4m3(sc_u8), 1e-6f);
                uint32_t w = q4_quant_e2m1_nib(kval / sc) << ((lane & 7) * 4);
                w |= __shfl_xor_sync(0xffffffffu, w, 1);
                w |= __shfl_xor_sync(0xffffffffu, w, 2);
                w |= __shfl_xor_sync(0xffffffffu, w, 4);
                if ((lane & 7) == 0) dst_q4_u32[qtr * 4 + (lane >> 3)] = w;
                const uint32_t sc0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 0);
                const uint32_t sc1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 16);
                sp[qtr] = sc0 | (sc1 << 8);
            }
            if (lane == 0) {
                qsa_k_s8[static_cast<int64_t>(g) * 2 + 0] = sp[0] | (sp[1] << 16);
                qsa_k_s8[static_cast<int64_t>(g) * 2 + 1] = sp[2] | (sp[3] << 16);
            }
        }
    }
}

// Step 3A: QSA Q norm+RoPE-64, K stash, and 4-token compressed group key formation -> qsa_k_cache (BF16 or NVFP4)!
// Grid: dim3(M, 5), Block: 128 (h=0..3 -> Q heads; h=4 -> K stash & linear complete-group compression!).
__global__ void q4_qsa_prep_qk_k(
    const __nv_bfloat16* __restrict__ qk_raw,      // [M, 640] (4*128 Q || 1*128 K)
    const __nv_bfloat16* __restrict__ q_nw,        // [128] (1+w)
    const __nv_bfloat16* __restrict__ k_nw,        // [128] (1+w)
    __nv_bfloat16* __restrict__ qsa_q_out,         // [M, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_k_tail,  // [4, 128] (committed incomplete tail!)
    __nv_bfloat16* __restrict__ qsa_k_cache,       // nullable [max_groups, 128] (BF16 mode)
    __nv_bfloat16* __restrict__ qsa_stash_k,       // nullable [ENG_MAX_SPEC_M, 128]
    __nv_bfloat16* __restrict__ qsa_tree_extra_k,  // nullable [ENG_MAX_SPEC_M, 6, 128] (for UBTree/DTFork)
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,      // nullable [M]
    const int32_t* __restrict__ d_tree_parent,     // nullable [M]
    int M, int max_groups, float eps,
    uint4* __restrict__ qsa_k_q4 = nullptr,        // nullable [max_groups, 4] (Stage 3B NVFP4!)
    uint32_t* __restrict__ qsa_k_s8 = nullptr      // nullable [max_groups, 2] (Stage 3B NVFP4!)
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..3 = Q, 4 = K
    const int d = threadIdx.x; // 0..127
    const int wid = d >> 5, lane = d & 31;
    if (t >= M) return;

    const int pos_base = *d_pos_base;
    const int rope_pos = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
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
            float ang = static_cast<float>(q4_mrope_pos(rope_pos, d)) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float x0 = sr[d], x1 = sr[d + 32];
            dst[d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
            dst[d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
        } else if (d >= 64) {
            dst[d] = __float2bfloat16_rn(qn);
        }
    } else {
        // h == 4: stash raw k + form completed 4-token compressed group keys!
        const __nv_bfloat16 k_cur = qk_raw[static_cast<int64_t>(t) * 640 + 512 + d];
        if (qsa_stash_k && t < ENG_MAX_SPEC_M) {
            qsa_stash_k[static_cast<int64_t>(t) * 128 + d] = k_cur;
        }

        const int g0 = pos_base >> 2;
        if (!d_tree_parent) {
            // Linear sequence: if position (pos_base + t) finishes a 4-token group (pos % 4 == 3), compress it!
            const int pos = pos_base + t;
            if ((pos & 3) == 3) {
                const int g = pos >> 2;
                if (g < max_groups) {
                    const int p0 = g * 4;
                    float sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pj = p0 + j;
                        if (pj < pos_base) {
                            sum += __bfloat162float(qsa_k_tail[(pj - g0 * 4) * 128 + d]);
                        } else {
                            sum += __bfloat162float(qk_raw[static_cast<int64_t>(pj - pos_base) * 640 + 512 + d]);
                        }
                    }
                    // Exact modeling_qwen4_moe.py line 1345: k = k_layernorm(keys.float().mean(dim=2).to(k.dtype))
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
                        float ang = static_cast<float>(q4_mrope_pos(p0, d)) * inv_freq; // group-start RoPE!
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
        } else if (qsa_tree_extra_k && t < ENG_MAX_SPEC_M) {
            // Tree mode: reconstruct ancestor path for node t (depth < ENG_MAX_TREE_M) and compute its local extra groups g >= g0!
            __shared__ int32_t s_path[ENG_MAX_SPEC_M];
            const int dep = max(0, min(ENG_MAX_SPEC_M - 1, d_tree_depth[t]));
            if (d == 0) {
                int cur = t;
                for (int k = dep; k >= 0; --k) {
                    const int safe_cur = (cur >= 0 && cur < ENG_MAX_SPEC_M) ? cur : 0;
                    s_path[k] = safe_cur;
                    cur = (safe_cur > 0) ? d_tree_parent[safe_cur] : 0;
                }
            }
            __syncthreads();
            const int n_comp = (pos_base + dep + 1) >> 2;
            const int n_extra = max(0, min(ENG_QSA_TREE_EXTRA_G, n_comp - g0));
            for (int eg = 0; eg < n_extra; ++eg) {
                const int g = g0 + eg;
                const int p0 = g * 4;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pj = p0 + j;
                    if (pj < pos_base) {
                        sum += __bfloat162float(qsa_k_tail[(pj - g0 * 4) * 128 + d]);
                    } else {
                        const int node_idx = s_path[pj - pos_base];
                        sum += __bfloat162float(qk_raw[static_cast<int64_t>(node_idx) * 640 + 512 + d]);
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
                __nv_bfloat16* dst = qsa_tree_extra_k + (static_cast<int64_t>(t) * ENG_QSA_TREE_EXTRA_G + eg) * 128;
                if (d < 32) {
                    float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
                    float ang = static_cast<float>(q4_mrope_pos(p0, d)) * inv_freq;
                    float sn, cs; sincosf(ang, &sn, &cs);
                    float x0 = sr[d], x1 = sr[d + 32];
                    dst[d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
                    dst[d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
                } else if (d >= 64) {
                    dst[d] = __float2bfloat16_rn(kn);
                }
                __syncthreads();
            }
        }
    }
}

// Commit QSA tail (and finalized groups along d_commit_path in tree mode) across ALL 10 Full-Attn layers!
// Grid: (10), Block: 128. Runs in <1 us!
__global__ void q4_qsa_commit_all10_k(
    __nv_bfloat16* __restrict__ all_k_tail,       // [10, 4, 128]
    __nv_bfloat16* __restrict__ all_k_cache,      // nullable [10, max_groups, 128] (BF16 mode)
    const __nv_bfloat16* __restrict__ all_stash,  // [10, ENG_MAX_SPEC_M, 128]
    const __nv_bfloat16* const* __restrict__ all_k_nw, // [10] pointers to k_nw [128]
    const int32_t* __restrict__ d_commit_path,    // nullable [L] (nullptr = linear 0..L-1)
    int pos_base_arg, int L, int max_groups, float eps,
    bool recompute_groups,                        // true for tree commit; false if linear already wrote qsa_k_cache
    const int32_t* __restrict__ d_pos_base_ptr = nullptr, // Stage 3A: graph-safe device pos_base!
    uint4* __restrict__ all_k_q4 = nullptr,       // nullable [10, max_groups, 4] (Stage 3B NVFP4!)
    uint32_t* __restrict__ all_k_s8 = nullptr     // nullable [10, max_groups, 2] (Stage 3B NVFP4!)
) {
    const int attn_idx = blockIdx.x; // 0..9
    const int d = threadIdx.x;       // 0..127
    const int wid = d >> 5, lane = d & 31;
    if (L <= 0) return;
    const int pos_base = d_pos_base_ptr ? *d_pos_base_ptr : pos_base_arg;

    __nv_bfloat16* k_tail  = all_k_tail  + static_cast<int64_t>(attn_idx) * 4 * 128;
    __nv_bfloat16* k_cache = all_k_cache ? (all_k_cache + static_cast<int64_t>(attn_idx) * max_groups * 128) : nullptr;
    uint4*         k_q4    = all_k_q4    ? (all_k_q4    + static_cast<int64_t>(attn_idx) * max_groups * 4)   : nullptr;
    uint32_t*      k_s8    = all_k_s8    ? (all_k_s8    + static_cast<int64_t>(attn_idx) * max_groups * 2)   : nullptr;
    const __nv_bfloat16* stash = all_stash + static_cast<int64_t>(attn_idx) * ENG_MAX_SPEC_M * 128;

    const int g0 = pos_base >> 2;
    const int old_tail = pos_base & 3;
    const int new_pos = pos_base + L;
    const int g1 = new_pos >> 2;
    const int new_tail = new_pos & 3;

    // Save old tail in registers before overwriting
    __nv_bfloat16 old_t[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) old_t[j] = (j < old_tail) ? k_tail[j * 128 + d] : __float2bfloat16_rn(0.0f);

    if (recompute_groups && g1 > g0) {
        const __nv_bfloat16* k_nw = all_k_nw[attn_idx];
        __shared__ float sw[4], sr[64], sr_rot[64];
        __shared__ uint8_t s_sc8[8];
        for (int g = g0; g < g1 && g < max_groups; ++g) {
            const int p0 = g * 4;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pj = p0 + j;
                if (pj < pos_base) {
                    sum += __bfloat162float(old_t[pj - g0 * 4]);
                } else {
                    const int step = pj - pos_base;
                    const int src_t = d_commit_path ? d_commit_path[step] : step;
                    sum += __bfloat162float(stash[static_cast<int64_t>(src_t) * 128 + d]);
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
                float ang = static_cast<float>(q4_mrope_pos(p0, d)) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float x0 = sr[d], x1 = sr[d + 32];
                sr_rot[d]      = __bfloat162float(__float2bfloat16_rn(x0 * cs - x1 * sn));
                sr_rot[d + 32] = __bfloat162float(__float2bfloat16_rn(x1 * cs + x0 * sn));
            }
            __syncthreads();
            const float kval = (d < 64) ? sr_rot[d] : kn;
            if (k_cache) k_cache[static_cast<int64_t>(g) * 128 + d] = __float2bfloat16_rn(kval);
            if (k_q4 && k_s8) {
                q4_qsa_store_k_nvfp4(d, kval, k_q4 + static_cast<int64_t>(g) * 4,
                                     k_s8 + static_cast<int64_t>(g) * 2, s_sc8);
            }
            __syncthreads();
        }
    }

    // Update k_tail[0 .. new_tail-1]
    const int tail_start = g1 * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < new_tail) {
            const int pj = tail_start + j;
            __nv_bfloat16 val;
            if (pj < pos_base) {
                val = old_t[pj - g0 * 4];
            } else {
                const int step = pj - pos_base;
                const int src_t = d_commit_path ? d_commit_path[step] : step;
                val = stash[static_cast<int64_t>(src_t) * 128 + d];
            }
            k_tail[j * 128 + d] = val;
        }
    }
}

// Single-layer direct QSA tail update for prefill / M=1 AR (reads qk_raw directly, zero stash size limit!).
// Grid: (1), Block: 128.
__global__ void q4_qsa_update_tail_direct_k(
    __nv_bfloat16* __restrict__ k_tail,       // [4, 128]
    const __nv_bfloat16* __restrict__ qk_raw, // [M, 640]
    const int32_t* __restrict__ d_pos_base,
    int M
) {
    const int d = threadIdx.x; // 0..127
    const int pos_base = *d_pos_base;
    const int g0 = pos_base >> 2;
    const int old_tail = pos_base & 3;
    const int new_pos = pos_base + M;
    const int g1 = new_pos >> 2;
    const int new_tail = new_pos & 3;

    __nv_bfloat16 old_t[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) old_t[j] = (j < old_tail) ? k_tail[j * 128 + d] : __float2bfloat16_rn(0.0f);

    const int tail_start = g1 * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < new_tail) {
            const int pj = tail_start + j;
            k_tail[j * 128 + d] = (pj < pos_base)
                ? old_t[pj - g0 * 4]
                : qk_raw[static_cast<int64_t>(pj - pos_base) * 640 + 512 + d];
        }
    }
}

// Step 3B: QSA Group Scoring: score[t, g] = sum_{h=0..3} relu(dot(q[t, h], k_blk[g])) / sqrt(128).
// Grid: dim3(M, n_g_blocks), Block: 256 (8 warps, each warp scores 8 consecutive groups = 64 groups/CTA!).
__global__ void q4_qsa_score_k(
    const __nv_bfloat16* __restrict__ qsa_q,            // [M, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_k_cache,      // [max_groups, 128]
    const __nv_bfloat16* __restrict__ qsa_tree_extra_k, // nullable [ENG_MAX_SPEC_M, 6, 128]
    float* __restrict__ scores_out,                     // [M, scores_stride]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,           // nullable [M]
    int M, int scores_stride
) {
    const int t = blockIdx.x;
    const int gb = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= M) return;

    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    const int comp_groups = (pos_t + 1) >> 2;
    const int g0_base = pos_base >> 2;

    const int g_blk_start = gb * 64;
    if (g_blk_start >= comp_groups) return;

    // Load 4 elements per lane (32 lanes * 4 = 128!) for all 4 Q heads of token t
    float q0[4], q1[4], q2[4], q3[4];
    const __nv_bfloat16* qbase = qsa_q + static_cast<int64_t>(t) * 512;
    auto ld4 = [&](const __nv_bfloat16* p, float out[4]) {
        uint2 u = reinterpret_cast<const uint2*>(p)[lane];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    };
    ld4(qbase + 0 * 128, q0);
    ld4(qbase + 1 * 128, q1);
    ld4(qbase + 2 * 128, q2);
    ld4(qbase + 3 * 128, q3);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int g = g_blk_start + u * 8 + wid;
        if (g >= comp_groups || g >= scores_stride) break;
        const __nv_bfloat16* ksrc = (qsa_tree_extra_k && g >= g0_base && (g - g0_base) < ENG_QSA_TREE_EXTRA_G)
            ? (qsa_tree_extra_k + (static_cast<int64_t>(t) * ENG_QSA_TREE_EXTRA_G + (g - g0_base)) * 128)
            : (qsa_k_cache + static_cast<int64_t>(g) * 128);
        float kf[4];
        ld4(ksrc, kf);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d0 = fmaf(q0[i], kf[i], d0);
            d1 = fmaf(q1[i], kf[i], d1);
            d2 = fmaf(q2[i], kf[i], d2);
            d3 = fmaf(q3[i], kf[i], d3);
        }
        d0 = eng_warp_sum(d0);
        d1 = eng_warp_sum(d1);
        d2 = eng_warp_sum(d2);
        d3 = eng_warp_sum(d3);
        if (lane == 0) {
            float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * INV_SQRT128;
            scores_out[static_cast<int64_t>(t) * scores_stride + g] = sc;
        }
    }
}

// Step 3C: Exact Deterministic 4-Pass 8-Bit MSB Radix Top-512 Selection!
// Outputs up to 512 selected group indices in ascending order into sel_groups[t, 0..511] (and n_sel[t]).
// Grid: (M), Block: 256 (0 B spills, works for any context length up to 1M!).
__global__ void q4_qsa_radix_topk512_k(
    const float* __restrict__ scores,         // [M, scores_stride]
    int32_t* __restrict__ sel_groups,         // [M, 512]
    int32_t* __restrict__ n_sel_out,          // [M]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable [M]
    int M, int scores_stride
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= M) return;

    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    const int comp_groups = (pos_t + 1) >> 2;
    int32_t* dst = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;

    if (comp_groups <= Q4Plan::QSA_GROUP_BUDGET) {
        for (int i = tid; i < Q4Plan::QSA_GROUP_BUDGET; i += 256) {
            dst[i] = (i < comp_groups) ? i : -1;
        }
        if (tid == 0) n_sel_out[t] = comp_groups;
        return;
    }

    const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
    auto f_to_key = [](float x) -> uint32_t {
        uint32_t u = __float_as_uint(x);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_eq_rem;

    if (tid == 0) {
        s_prefix = 0u;
        s_need = Q4Plan::QSA_GROUP_BUDGET;
    }
    __syncthreads();

    // 4 passes: byte 3 (bits 24..31), byte 2 (16..23), byte 1 (8..15), byte 0 (0..7)
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t cur_pref = s_prefix;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int g = tid; g < comp_groups; g += 256) {
            uint32_t k = f_to_key(srow[g]);
            if ((k & mask_hi) == cur_pref) {
                uint32_t bucket = (k >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_need;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (rem <= c) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = cur_pref | (chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_gt_cnt = 0u;
    __syncthreads();

    // Count strictly > thresh to determine how many == thresh ties to accept (lowest group index first!)
    uint32_t local_gt = 0u;
    for (int g = tid; g < comp_groups; g += 256) {
        if (f_to_key(srow[g]) > thresh) local_gt++;
    }
    if (local_gt > 0u) atomicAdd(&s_gt_cnt, local_gt);
    __syncthreads();

    if (tid == 0) {
        s_eq_rem = (s_gt_cnt < Q4Plan::QSA_GROUP_BUDGET) ? (Q4Plan::QSA_GROUP_BUDGET - s_gt_cnt) : 0u;
        s_gt_cnt = 0u; // reuse as output write counter!
    }
    __syncthreads();

    // Parallel 8-warp ascending collection in 256-group chunks (100% deterministic ascending order + lowest-index ties, 20x faster!)
    const int wid = tid >> 5, lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    __shared__ uint16_t s_wgt[8], s_weq[8];
    for (int g0 = 0; g0 < comp_groups; g0 += 256) {
        const int g = g0 + tid;
        bool is_gt = false, is_eq = false;
        if (g < comp_groups) {
            uint32_t k = f_to_key(srow[g]);
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_wgt[wid] = static_cast<uint16_t>(__popc(m_gt));
            s_weq[wid] = static_cast<uint16_t>(__popc(m_eq));
        }
        __syncthreads();
        const uint32_t base_out = s_gt_cnt;
        const uint32_t eq_rem0  = s_eq_rem;
        uint32_t pre_gt = 0u, pre_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) { pre_gt += s_wgt[w]; pre_eq += s_weq[w]; }
        }
        const uint32_t my_eq_ord = pre_eq + static_cast<uint32_t>(__popc(m_eq & lane_mask));
        const uint32_t my_gt_ord = pre_gt + static_cast<uint32_t>(__popc(m_gt & lane_mask));
        const bool take = is_gt || (is_eq && my_eq_ord < eq_rem0);
        if (take) {
            const uint32_t eq_before = (my_eq_ord < eq_rem0) ? my_eq_ord : eq_rem0;
            const uint32_t wp = base_out + my_gt_ord + eq_before;
            if (wp < Q4Plan::QSA_GROUP_BUDGET) dst[wp] = g;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_gt = 0u, tot_eq = 0u;
            for (int w = 0; w < 8; ++w) { tot_gt += s_wgt[w]; tot_eq += s_weq[w]; }
            const uint32_t eq_used = (tot_eq < eq_rem0) ? tot_eq : eq_rem0;
            s_gt_cnt = base_out + tot_gt + eq_used;
            s_eq_rem = eq_rem0 - eq_used;
        }
        __syncthreads();
        if (s_gt_cnt >= Q4Plan::QSA_GROUP_BUDGET) break;
    }

    if (tid == 0) n_sel_out[t] = Q4Plan::QSA_GROUP_BUDGET;
}

static constexpr int Q4_QSA_RADIX64_NCTA  = 64;
static constexpr int Q4_QSA_RADIX64_HIST  = 0;
static constexpr int Q4_QSA_RADIX64_PREF  = Q4_QSA_RADIX64_NCTA * 256;
static constexpr int Q4_QSA_RADIX64_NEED  = Q4_QSA_RADIX64_PREF + 1;
static constexpr int Q4_QSA_RADIX64_CNT   = Q4_QSA_RADIX64_NEED + 1;
static constexpr int Q4_QSA_RADIX64_OFFS  = Q4_QSA_RADIX64_CNT + Q4_QSA_RADIX64_NCTA * 2;
static constexpr int Q4_QSA_RADIX64_WORDS = Q4_QSA_RADIX64_OFFS + Q4_QSA_RADIX64_NCTA * 2;

__device__ __forceinline__ uint32_t q4_qsa_radix64_key(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ int q4_qsa_radix64_cg(
    int t,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride
) {
    if (d_bmeta) {
        const int M_b = d_bmeta->M_b;
        if (M_b <= 0) return 0;
        const int b = t / M_b;
        if (b >= d_bmeta->B) return 0;
        const int t_loc = t - b * M_b;
        const int pos_t = d_bmeta->pos_base[b] + t_loc;
        return min(scores_stride, (pos_t + 1) >> 2);
    }
    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    return min(scores_stride, (pos_t + 1) >> 2);
}

__global__ void q4_qsa_score_64cta_k(
    const __nv_bfloat16* __restrict__ qsa_q,
    const __nv_bfloat16* __restrict__ qsa_k_cache,
    const __nv_bfloat16* __restrict__ qsa_tree_extra_k,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    int M, int scores_stride
) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    const int comp_groups = (pos_t + 1) >> 2;
    const int g0_base = pos_base >> 2;

    float q0[4], q1[4], q2[4], q3[4];
    const __nv_bfloat16* qbase = qsa_q + static_cast<int64_t>(t) * 512;
    auto ld4 = [&](const __nv_bfloat16* p, float out[4]) {
        uint2 u = reinterpret_cast<const uint2*>(p)[lane];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    };
    ld4(qbase + 0 * 128, q0);
    ld4(qbase + 1 * 128, q1);
    ld4(qbase + 2 * 128, q2);
    ld4(qbase + 3 * 128, q3);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    for (int gb = blockIdx.x; gb * 64 < comp_groups; gb += gridDim.x) {
        const int g_blk_start = gb * 64;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int g = g_blk_start + u * 8 + wid;
            if (g >= comp_groups || g >= scores_stride) break;
            const __nv_bfloat16* ksrc = (qsa_tree_extra_k && g >= g0_base && (g - g0_base) < ENG_QSA_TREE_EXTRA_G)
                ? (qsa_tree_extra_k + (static_cast<int64_t>(t) * ENG_QSA_TREE_EXTRA_G + (g - g0_base)) * 128)
                : (qsa_k_cache + static_cast<int64_t>(g) * 128);
            float kf[4];
            ld4(ksrc, kf);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = fmaf(q0[i], kf[i], d0);
                d1 = fmaf(q1[i], kf[i], d1);
                d2 = fmaf(q2[i], kf[i], d2);
                d3 = fmaf(q3[i], kf[i], d3);
            }
            d0 = eng_warp_sum(d0);
            d1 = eng_warp_sum(d1);
            d2 = eng_warp_sum(d2);
            d3 = eng_warp_sum(d3);
            if (lane == 0) {
                float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * INV_SQRT128;
                scores_out[static_cast<int64_t>(t) * scores_stride + g] = sc;
            }
        }
    }
}

__global__ void q4_qsa_score_batched_64cta_k(
    const __nv_bfloat16* __restrict__ qsa_q,
    const __nv_bfloat16* __restrict__ qsa_k_cache_all,
    float* __restrict__ scores_out,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_groups,
    const uint4* __restrict__ qsa_k_q4_all = nullptr,
    const uint32_t* __restrict__ qsa_k_s8_all = nullptr
) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int M_b = d_bmeta->M_b;
    const int b = t / M_b;
    if (b >= d_bmeta->B) return;
    const int t_loc = t - b * M_b;
    const int slot = d_bmeta->slot_id[b];
    const int pos_t = d_bmeta->pos_base[b] + t_loc;
    const int comp_groups = min(max_groups, (pos_t + 1) >> 2);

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

    const int blk16 = lane >> 2;
    const int s8_w  = blk16 >> 2;
    const int s8_sh = (blk16 & 3) * 8;
    const int nib_sh = (lane & 1) * 16;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    for (int gb = blockIdx.x; gb * 64 < comp_groups; gb += gridDim.x) {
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

__global__ void q4_qsa_radix64_hist_k(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride,
    int pass
) {
    const int t = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int cg = q4_qsa_radix64_cg(t, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    uint32_t* base = scratch + static_cast<int64_t>(t) * Q4_QSA_RADIX64_WORDS;
    uint32_t* hist = base + Q4_QSA_RADIX64_HIST + cta * 256;

    __shared__ uint32_t sh[256];
    __shared__ uint32_t s_pref;
    if (tid == 0) s_pref = (pass == 0) ? 0u : base[Q4_QSA_RADIX64_PREF];
    sh[tid] = 0u;
    __syncthreads();

    if (cg > Q4Plan::QSA_GROUP_BUDGET) {
        const uint32_t pref = s_pref;
        const int shift = 24 - pass * 8;
        const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const int lo = static_cast<int>((static_cast<int64_t>(cg) * cta) / Q4_QSA_RADIX64_NCTA);
        const int hi = static_cast<int>((static_cast<int64_t>(cg) * (cta + 1)) / Q4_QSA_RADIX64_NCTA);
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        for (int g = lo + tid; g < hi; g += 256) {
            const uint32_t k = q4_qsa_radix64_key(srow[g]);
            if ((k & mask_hi) == pref) atomicAdd(&sh[(k >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    hist[tid] = sh[tid];
}

__global__ void q4_qsa_radix64_prefix_k(
    uint32_t* __restrict__ scratch,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride,
    int pass
) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int cg = q4_qsa_radix64_cg(t, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    if (cg <= Q4Plan::QSA_GROUP_BUDGET) return;
    uint32_t* base = scratch + static_cast<int64_t>(t) * Q4_QSA_RADIX64_WORDS;

    __shared__ uint32_t sh[256];
    uint32_t c = 0u;
    #pragma unroll
    for (int a = 0; a < Q4_QSA_RADIX64_NCTA; ++a) c += base[Q4_QSA_RADIX64_HIST + a * 256 + tid];
    sh[tid] = c;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (pass == 0) ? static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET) : base[Q4_QSA_RADIX64_NEED];
        const uint32_t pref = (pass == 0) ? 0u : base[Q4_QSA_RADIX64_PREF];
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t cc = sh[b];
            if (rem <= cc) { chosen = static_cast<uint32_t>(b); break; }
            rem -= cc;
        }
        base[Q4_QSA_RADIX64_PREF] = pref | (chosen << (24 - pass * 8));
        base[Q4_QSA_RADIX64_NEED] = rem;
    }
}

__global__ void q4_qsa_radix64_count_k(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride
) {
    const int t = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int cg = q4_qsa_radix64_cg(t, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    uint32_t* base = scratch + static_cast<int64_t>(t) * Q4_QSA_RADIX64_WORDS;

    uint32_t gt = 0u, eq = 0u;
    if (cg > Q4Plan::QSA_GROUP_BUDGET) {
        const uint32_t thresh = base[Q4_QSA_RADIX64_PREF];
        const int lo = static_cast<int>((static_cast<int64_t>(cg) * cta) / Q4_QSA_RADIX64_NCTA);
        const int hi = static_cast<int>((static_cast<int64_t>(cg) * (cta + 1)) / Q4_QSA_RADIX64_NCTA);
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        for (int g = lo + tid; g < hi; g += 256) {
            const uint32_t k = q4_qsa_radix64_key(srow[g]);
            if (k > thresh) gt++;
            else if (k == thresh) eq++;
        }
    }
    // Block reduction (the per-thread counters must NOT race on the output words).
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gt += __shfl_down_sync(0xffffffffu, gt, off);
        eq += __shfl_down_sync(0xffffffffu, eq, off);
    }
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    if (lane == 0) { s_gt[wid] = gt; s_eq[wid] = eq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t tg = 0u, te = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tg += s_gt[w]; te += s_eq[w]; }
        base[Q4_QSA_RADIX64_CNT + cta * 2 + 0] = tg;
        base[Q4_QSA_RADIX64_CNT + cta * 2 + 1] = te;
    }
}

__global__ void q4_qsa_radix64_offset_k(
    uint32_t* __restrict__ scratch,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride
) {
    const int t = blockIdx.x;
    const int cg = q4_qsa_radix64_cg(t, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    if (cg <= Q4Plan::QSA_GROUP_BUDGET) return;
    uint32_t* base = scratch + static_cast<int64_t>(t) * Q4_QSA_RADIX64_WORDS;
    uint32_t gt_run = 0u, eq_run = 0u;
    #pragma unroll
    for (int cta = 0; cta < Q4_QSA_RADIX64_NCTA; ++cta) {
        base[Q4_QSA_RADIX64_OFFS + cta * 2 + 0] = gt_run;
        base[Q4_QSA_RADIX64_OFFS + cta * 2 + 1] = eq_run;
        gt_run += base[Q4_QSA_RADIX64_CNT + cta * 2 + 0];
        eq_run += base[Q4_QSA_RADIX64_CNT + cta * 2 + 1];
    }
    base[Q4_QSA_RADIX64_NEED] = (gt_run < static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET))
        ? (static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET) - gt_run) : 0u;
}

__global__ void q4_qsa_radix64_emit_k(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_groups,
    int32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ scratch,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    const BatchPackMeta* __restrict__ d_bmeta,
    int scores_stride
) {
    const int t = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int cg = q4_qsa_radix64_cg(t, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    int32_t* dst = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;

    if (cg <= Q4Plan::QSA_GROUP_BUDGET) {
        if (cta == 0) {
            for (int i = tid; i < Q4Plan::QSA_GROUP_BUDGET; i += 256) dst[i] = (i < cg) ? i : -1;
            if (tid == 0) n_sel_out[t] = cg;
        }
        return;
    }

    uint32_t* base = scratch + static_cast<int64_t>(t) * Q4_QSA_RADIX64_WORDS;
    const uint32_t thresh = base[Q4_QSA_RADIX64_PREF];
    const uint32_t rem = base[Q4_QSA_RADIX64_NEED];
    const uint32_t gt_before = base[Q4_QSA_RADIX64_OFFS + cta * 2 + 0];
    const uint32_t eq_before = base[Q4_QSA_RADIX64_OFFS + cta * 2 + 1];
    const int lo = static_cast<int>((static_cast<int64_t>(cg) * cta) / Q4_QSA_RADIX64_NCTA);
    const int hi = static_cast<int>((static_cast<int64_t>(cg) * (cta + 1)) / Q4_QSA_RADIX64_NCTA);
    const float* srow = scores + static_cast<int64_t>(t) * scores_stride;

    __shared__ uint32_t s_wgt[8];
    __shared__ uint32_t s_weq[8];
    __shared__ uint32_t s_gt_run;
    __shared__ uint32_t s_eq_run;
    if (tid == 0) { s_gt_run = 0u; s_eq_run = 0u; }
    __syncthreads();

    const uint32_t lane_mask = (1u << lane) - 1u;
    for (int g0 = lo; g0 < hi; g0 += 256) {
        const int g = g0 + tid;
        bool is_gt = false, is_eq = false;
        if (g < hi) {
            const uint32_t k = q4_qsa_radix64_key(srow[g]);
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        const uint32_t mgt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t meq = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_wgt[wid] = static_cast<uint32_t>(__popc(mgt));
            s_weq[wid] = static_cast<uint32_t>(__popc(meq));
        }
        __syncthreads();

        const uint32_t lgt = s_gt_run;
        const uint32_t leq = s_eq_run;
        uint32_t pre_gt = 0u, pre_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) { pre_gt += s_wgt[w]; pre_eq += s_weq[w]; }
        }
        const uint32_t my_gt = lgt + pre_gt + static_cast<uint32_t>(__popc(mgt & lane_mask));
        const uint32_t my_eq = leq + pre_eq + static_cast<uint32_t>(__popc(meq & lane_mask));
        const uint32_t eq_used = eq_before + my_eq;
        const bool take = is_gt || (is_eq && eq_used < rem);
        if (take) {
            const uint32_t wp = gt_before + my_gt + min(eq_used, rem);
            if (wp < static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET)) dst[wp] = g;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tg = 0u, te = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { tg += s_wgt[w]; te += s_weq[w]; }
            s_gt_run = lgt + tg;
            s_eq_run = leq + te;
        }
        __syncthreads();
    }

    if (cta == 0 && tid == 0) n_sel_out[t] = Q4Plan::QSA_GROUP_BUDGET;
}

inline void q4_qsa_radix64_launch(
    const float* scores,
    int32_t* sel_groups,
    int32_t* n_sel_out,
    uint32_t* scratch,
    const int32_t* d_pos_base,
    const int32_t* d_tree_depth,
    const BatchPackMeta* d_bmeta,
    int nrows,
    int scores_stride,
    cudaStream_t stream
) {
    if (nrows <= 0) return;
    const dim3 grid(Q4_QSA_RADIX64_NCTA, nrows);
    for (int pass = 0; pass < 4; ++pass) {
        q4_qsa_radix64_hist_k<<<grid, 256, 0, stream>>>(
            scores, scratch, d_pos_base, d_tree_depth, d_bmeta, scores_stride, pass);
        q4_qsa_radix64_prefix_k<<<dim3(1, nrows), 256, 0, stream>>>(
            scratch, d_pos_base, d_tree_depth, d_bmeta, scores_stride, pass);
    }
    q4_qsa_radix64_count_k<<<grid, 256, 0, stream>>>(
        scores, scratch, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    q4_qsa_radix64_offset_k<<<dim3(nrows), 1, 0, stream>>>(
        scratch, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
    q4_qsa_radix64_emit_k<<<grid, 256, 0, stream>>>(
        scores, sel_groups, n_sel_out, scratch, d_pos_base, d_tree_depth, d_bmeta, scores_stride);
}

inline void q4_qsa_radix_topk512_64cta_launch(
    const float* scores,
    int32_t* sel_groups,
    int32_t* n_sel_out,
    uint32_t* scratch,
    const int32_t* d_pos_base,
    const int32_t* d_tree_depth,
    int M,
    int scores_stride,
    cudaStream_t stream
) {
    q4_qsa_radix64_launch(scores, sel_groups, n_sel_out, scratch, d_pos_base, d_tree_depth,
                          nullptr, M, scores_stride, stream);
}

inline void q4_qsa_radix_topk512_batched_64cta_launch(
    const float* scores,
    int32_t* sel_groups,
    int32_t* n_sel_out,
    uint32_t* scratch,
    const BatchPackMeta* d_bmeta,
    int nrows,
    int scores_stride,
    cudaStream_t stream
) {
    q4_qsa_radix64_launch(scores, sel_groups, n_sel_out, scratch, nullptr, nullptr,
                          d_bmeta, nrows, scores_stride, stream);
}

// ----------------------------------------------------------------------------
// Track B public API: deterministic multi-CTA (64-way) parallel Top-512 radix.
// The whole launch sequence is CUDA-Graph capture safe (kernel launches only,
// zero cudaMalloc / cudaStreamSynchronize / host->device reads).
// ----------------------------------------------------------------------------
struct Q4QsaParRadixScratch {
    // Layout per token row: G * 256 partial histograms | prefix+need | G*2 gt/eq | G*2 offsets.
    static constexpr int kG          = Q4_QSA_RADIX64_NCTA;
    static constexpr int words_per_row = Q4_QSA_RADIX64_WORDS;
    static constexpr int u32s(int max_M) { return (max_M > 0) ? (max_M * words_per_row) : 0; }
};

inline int q4_qsa_par_scratch_u32s(int max_M) { return Q4QsaParRadixScratch::u32s(max_M); }

// Single-stream (d_pos_base + nullable d_tree_depth) 64-CTA exact Top-512.
inline void launch_q4_qsa_radix_topk512_par(
    const float* scores,
    int32_t* sel_groups,
    int32_t* n_sel_out,
    uint32_t* d_scratch,
    const int32_t* d_pos_base,
    const int32_t* d_tree_depth,
    int M,
    int scores_stride,
    cudaStream_t stream
) {
    q4_qsa_radix64_launch(scores, sel_groups, n_sel_out, d_scratch, d_pos_base, d_tree_depth,
                          nullptr, M, scores_stride, stream);
}

// Continuous-batched (BatchPackMeta) 64-CTA exact Top-512. nrows = B * M_b.
inline void launch_q4_qsa_radix_topk512_batched_par(
    const float* scores,
    int32_t* sel_groups,
    int32_t* n_sel_out,
    uint32_t* d_scratch,
    const BatchPackMeta* d_bmeta,
    int nrows,
    int scores_stride,
    cudaStream_t stream
) {
    q4_qsa_radix64_launch(scores, sel_groups, n_sel_out, d_scratch, nullptr, nullptr,
                          d_bmeta, nrows, scores_stride, stream);
}

// Optimized continuous-batched QSA scoring: q_row [4, 128] BF16 is staged once
// per CTA in shared memory (coalesced), then each warp streams 64 consecutive
// groups. Dot-product accumulation order is byte-for-byte identical to
// q4_qsa_score_batched_k (same q/k values, same fmaf tree, same warp reducer).
__global__ void q4_qsa_score_batched_preload_k(
    const __nv_bfloat16* __restrict__ qsa_q,
    const __nv_bfloat16* __restrict__ qsa_k_cache_all,
    float* __restrict__ scores_out,
    int attn_idx,
    const BatchPackMeta* __restrict__ d_bmeta,
    int max_groups,
    const uint4* __restrict__ qsa_k_q4_all = nullptr,
    const uint32_t* __restrict__ qsa_k_s8_all = nullptr
) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int M_b = d_bmeta->M_b;
    if (M_b <= 0) return;
    const int b = t / M_b;
    if (b >= d_bmeta->B) return;
    const int t_loc = t - b * M_b;
    const int slot = d_bmeta->slot_id[b];
    const int pos_t = d_bmeta->pos_base[b] + t_loc;
    const int comp_groups = min(max_groups, (pos_t + 1) >> 2);

    const int64_t s_a = static_cast<int64_t>(slot) * c_num_attn_slots + attn_idx;
    const __nv_bfloat16* qk_c = qsa_k_cache_all ? (qsa_k_cache_all + s_a * max_groups * 128) : nullptr;
    const uint4*         qk_q4 = qsa_k_q4_all   ? (qsa_k_q4_all    + s_a * max_groups * 4)   : nullptr;
    const uint32_t*      qk_s8 = qsa_k_s8_all   ? (qsa_k_s8_all    + s_a * max_groups * 2)   : nullptr;

    // Coalesced one-shot staging of this token's 4 x 128 query vector (1 KiB).
    __shared__ __align__(16) __nv_bfloat16 s_q[4][128];
    {
        const __nv_bfloat16* qbase = qsa_q + static_cast<int64_t>(t) * 512;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint32_t v = reinterpret_cast<const uint32_t*>(qbase)[i];
            reinterpret_cast<uint32_t*>(&s_q[0][0])[i] = v;
        }
    }
    __syncthreads();

    float q0[4], q1[4], q2[4], q3[4];
    auto ld4s = [&](const __nv_bfloat16* p, float out[4]) {
        uint2 u = reinterpret_cast<const uint2*>(p)[lane];
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(bb[0]), f1 = __bfloat1622float2(bb[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    };
    ld4s(&s_q[0][0], q0); ld4s(&s_q[1][0], q1);
    ld4s(&s_q[2][0], q2); ld4s(&s_q[3][0], q3);

    const bool use_q4 = (qk_q4 != nullptr && qk_s8 != nullptr);
    const int blk16 = lane >> 2;
    const int s8_w  = blk16 >> 2;
    const int s8_sh = (blk16 & 3) * 8;
    const int nib_sh = (lane & 1) * 16;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    for (int gb = blockIdx.x; gb * 64 < comp_groups; gb += gridDim.x) {
        const int g_blk_start = gb * 64;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int g = g_blk_start + u * 8 + wid;
            if (g >= comp_groups) break;
            float kf[4];
            if (use_q4) {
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
                const __nv_bfloat16* krow = qk_c + static_cast<int64_t>(g) * 128;
                uint2 uu = reinterpret_cast<const uint2*>(krow)[lane];
                const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&uu);
                float2 f0 = __bfloat1622float2(bb[0]), f1 = __bfloat1622float2(bb[1]);
                kf[0] = f0.x; kf[1] = f0.y; kf[2] = f1.x; kf[3] = f1.y;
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

// Host helper for the optimized batched scorer. `n_g_blocks` is the number of
// CTAs per token row spread over the group axis (typically 48..64).
inline void launch_q4_qsa_score_batched_preload(
    const __nv_bfloat16* qsa_q,
    const __nv_bfloat16* qsa_k_cache_all,
    float* scores_out,
    int attn_idx,
    const BatchPackMeta* d_bmeta,
    int nrows,
    int max_groups,
    const uint4* qsa_k_q4_all,
    const uint32_t* qsa_k_s8_all,
    int n_g_blocks,
    cudaStream_t stream
) {
    if (nrows <= 0 || max_groups <= 0) return;
    const int nb = (n_g_blocks > 0) ? n_g_blocks : 64;
    q4_qsa_score_batched_preload_k<<<dim3(nb, nrows), 256, 0, stream>>>(
        qsa_q, qsa_k_cache_all, scores_out, attn_idx, d_bmeta, max_groups,
        qsa_k_q4_all, qsa_k_s8_all);
}

// Step 3D: QSA Sparse Split-K Decode Attention (M <= 24, constant <= 2051 KV tokens at ANY context length!)
// Templated on <bool KV_BF16>: supports BOTH fast FP8 KV cache AND exact BF16 KV cache!
// Grid: dim3(n_splits, HKV=2, M), Block: 256 (8 warps = 8 Q heads per KV head!).
template <bool KV_BF16>
__global__ void __launch_bounds__(256, 2)
q4_attn_qsa_sparse_splitk_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const void* __restrict__ k_cache_v,           // [max_ctx, 2, 256] FP8 or BF16
    const void* __restrict__ v_cache_v,           // [max_ctx, 2, 256] FP8 or BF16
    const int32_t* __restrict__ sel_groups,       // [M, 512]
    const int32_t* __restrict__ n_sel_arr,        // [M]
    float* __restrict__ part_o,                   // [M, 16, n_splits, 256]
    float* __restrict__ part_m,                   // [M, 16, n_splits]
    float* __restrict__ part_l,                   // [M, 16, n_splits]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,     // nullable [M]
    const int32_t* __restrict__ d_tree_parent,    // nullable [M]
    int M, int n_splits, int HQ = 16, int HKV = 2
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y; // 0..HKV-1
    const int t  = blockIdx.z; // 0..M-1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7 (8 Q heads sharing KV head kh!)
    const int lane = tid & 31;
    if (t >= M) return;

    const int h = kh * 8 + wid;
    const int n_sel = n_sel_arr[t];
    const int chunk = (n_sel + n_splits - 1) / n_splits;
    const int g_start = sp * chunk;
    const int g_end   = min(n_sel, g_start + chunk);

    const int pos_base = *d_pos_base;
    const int dep = d_tree_depth ? d_tree_depth[t] : t;
    const int pos_t = pos_base + dep;
    const int comp_end_pos = ((pos_t + 1) >> 2) * 4;
    const int tail_cnt = (sp == 0) ? ((pos_t + 1) - comp_end_pos) : 0; // 0..3

    const int64_t out_idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
    if (g_start >= g_end && tail_cnt == 0) {
        if (lane == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 0] = z;
        reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 1] = z;
        return;
    }

    // Reconstruct ancestor slots in SMEM if tree mode so pos >= pos_base maps to physical KV slot!
    __shared__ int32_t s_path[ENG_MAX_SPEC_M];
    if (d_tree_parent && tid == 0) {
        int cur = t;
        for (int k = dep; k >= 0; --k) {
            s_path[k] = pos_base + cur;
            cur = (cur > 0) ? d_tree_parent[cur] : -1;
        }
    }
    __syncthreads();

    auto map_kv_slot = [&](int logical_pos) -> int {
        if (!d_tree_parent || logical_pos < pos_base) return logical_pos;
        return s_path[logical_pos - pos_base];
    };

    // Load Q[t, h, 0..255]: 8 elements per lane!
    constexpr float SCALE = 1.0f / 16.0f; // 1/sqrt(256)
    float qf[8];
    const uint4 qv = reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t) * HQ + h) * 256)[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(qb[i]);
        qf[2 * i]     = f2.x * SCALE;
        qf[2 * i + 1] = f2.y * SCALE;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Shared memory for 16 KV tokens (4 groups) at a time: 16 * 256 floats = 16 KB K + 16 KB V?
    // Even smaller: store BF16 in SMEM -> 16 * 256 * 2B = 8 KB K + 8 KB V = 16 KB total!
    __shared__ __nv_bfloat16 s_K[16][256];
    __shared__ __nv_bfloat16 s_V[16][256];

    const __nv_fp8_e4m3* kc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(k_cache_v);
    const __nv_fp8_e4m3* vc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(v_cache_v);
    const __nv_bfloat16* kc_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_cache_v);
    const __nv_bfloat16* vc_bf16 = reinterpret_cast<const __nv_bfloat16*>(v_cache_v);

    auto load_row_to_smem = [&](int sm_row, int phys_slot) {
        const int64_t off = (static_cast<int64_t>(phys_slot) * HKV + kh) * 256;
        // 16 threads per row? No, called by all 256 threads: 16 rows x 16 threads/row -> 16 elems/thread!
        const int c16 = tid & 15; // 0..15 -> 16 elements
        if constexpr (KV_BF16) {
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 1];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 1];
        } else {
            // L2-cached loads! Adjacent tokens in M=8..1024 share ~85% of Top-512 QSA groups -> huge L2 hit rate!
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

    auto process_smem_rows = [&](int n_rows) {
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
                sc_arr[r] = dot;
                m_tile = fmaxf(m_tile, dot);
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
                    o[2 * i]     = fmaf(p, v2.x, o[2 * i]);
                    o[2 * i + 1] = fmaf(p, v2.y, o[2 * i + 1]);
                }
            }
        }
        m_i = m_new;
    };

    const int32_t* sg = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    const int ld_row = tid >> 4; // 0..15

    // Loop over selected complete groups in batches of 4 groups (= 16 KV tokens)
    for (int gi = g_start; gi < g_end; gi += 4) {
        const int ng = min(4, g_end - gi);
        const int n_rows = ng * 4;
        if (ld_row < n_rows) {
            const int g_id = sg[gi + (ld_row >> 2)];
            const int phys = map_kv_slot(g_id * 4 + (ld_row & 3));
            load_row_to_smem(ld_row, phys);
        }
        __syncthreads();
        process_smem_rows(n_rows);
        __syncthreads();
    }

    // Split 0 also attends to incomplete tail [comp_end_pos .. pos_t] (0..3 tokens!)
    if (tail_cnt > 0) {
        if (ld_row < tail_cnt) {
            const int phys = map_kv_slot(comp_end_pos + ld_row);
            load_row_to_smem(ld_row, phys);
        }
        __syncthreads();
        process_smem_rows(tail_cnt);
        __syncthreads();
    }

    if (lane == 0) {
        part_m[out_idx] = m_i;
        part_l[out_idx] = l_i;
    }
    reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 0] = make_float4(o[0], o[1], o[2], o[3]);
    reinterpret_cast<float4*>(part_o + out_idx * 256)[lane * 2 + 1] = make_float4(o[4], o[5], o[6], o[7]);
}

// Step 3E: QSA Sparse Prefill Attention (M > 24, attends to each token's Top-512 groups + 0..3 tail, writes sigmoid-gated output directly!)
// Grid: dim3(M, HKV=2), Block: 256 (8 warps = 8 Q heads per KV head!).
template <bool KV_BF16>
__global__ void __launch_bounds__(256, 2)
q4_attn_qsa_sparse_prefill_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const void* __restrict__ k_cache_v,           // [max_ctx, 2, 256] FP8 or BF16
    const void* __restrict__ v_cache_v,           // [max_ctx, 2, 256] FP8 or BF16
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ sel_groups,       // [M, 512]
    const int32_t* __restrict__ n_sel_arr,        // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2,
    int hq_off = 0, int hkv_off = 0
) {
    const int t   = blockIdx.x; // 0..M-1
    const int kvg = blockIdx.y; // 0..num_kvg-1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (t >= M) return;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kh          = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;
    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + t;
    const int comp_end_pos = ((pos_t + 1) >> 2) * 4;
    const int tail_cnt = (pos_t + 1) - comp_end_pos; // 0..3
    const int n_sel = n_sel_arr[t];

    constexpr float SCALE = 1.0f / 16.0f;
    float qf[8];
    const uint4 qv = active_warp
        ? reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t) * HQ + h) * 256)[lane]
        : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(qb[i]);
        qf[2 * i]     = f2.x * SCALE;
        qf[2 * i + 1] = f2.y * SCALE;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ __nv_bfloat16 s_K[16][256];
    __shared__ __nv_bfloat16 s_V[16][256];

    const __nv_fp8_e4m3* kc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(k_cache_v);
    const __nv_fp8_e4m3* vc_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(v_cache_v);
    const __nv_bfloat16* kc_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_cache_v);
    const __nv_bfloat16* vc_bf16 = reinterpret_cast<const __nv_bfloat16*>(v_cache_v);

    const int ld_row = tid >> 4;
    const int c16 = tid & 15;

    auto load_row = [&](int sm_row, int phys_slot) {
        const int64_t off = (static_cast<int64_t>(phys_slot) * HKV + kh) * 256;
        if constexpr (KV_BF16) {
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_K[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(kc_bf16 + off)[c16 * 2 + 1];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_V[sm_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(vc_bf16 + off)[c16 * 2 + 1];
        } else {
            // L2-cached loads! Adjacent tokens in M=8..1024 share ~85% of Top-512 QSA groups -> huge L2 hit rate!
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
                sc_arr[r] = dot;
                m_tile = fmaxf(m_tile, dot);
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
                    o[2 * i]     = fmaf(p, v2.x, o[2 * i]);
                    o[2 * i + 1] = fmaf(p, v2.y, o[2 * i + 1]);
                }
            }
        }
        m_i = m_new;
    };

    const int32_t* sg = sel_groups + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    for (int gi = 0; gi < n_sel; gi += 4) {
        const int ng = min(4, n_sel - gi);
        const int n_rows = ng * 4;
        if (ld_row < n_rows) {
            const int g_id = sg[gi + (ld_row >> 2)];
            load_row(ld_row, g_id * 4 + (ld_row & 3));
        }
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

    if (!active_warp) return;
    const float inv_l = 1.0f / (l_i + 1e-12f);
    const int64_t o_off = (static_cast<int64_t>(t) * HQ + h) * 256;
    const uint4 gv = reinterpret_cast<const uint4*>(gate + o_off)[lane];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 obf;
    __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
    uint2 op8;
    __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(gb[i]);
        __nv_bfloat162 bf2 = __floats2bfloat162_rn(
            o[2 * i]     * inv_l * eng_sigmoid(gf.x),
            o[2 * i + 1] * inv_l * eng_sigmoid(gf.y));
        obf2[i] = bf2;
        if (fp8_out) {
            float2 bf = __bfloat1622float2(bf2);
            dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
            dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
        }
    }
    if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
    if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
}

// ============================================================================
// Stage 3B: Native 1,048,576 (1M) Context Ultra-Fast QSA Pipeline:
//   1. Persistent 48-CTA Blackwell TC QSA Indexer (NVFP4 72B/group OR BF16) + fused 256-bin SMEM->L2 hist!
//   2. 48-CTA 1-Read Exact Deterministic Radix Top-512 skipping u==0 ReLU zeros + Bitonic Ascending Sort!
//   3. 100% Bit-Exact Union-Deduplicated Blackwell FP16 TC Sparse Attention (Decode M<=24 & Prefill Block-8)!
// ============================================================================

static constexpr int ENG_QSA_EQ_CAP = 8192; // per-token tie-bin collection cap (with exact fallback on overflow)

__device__ __forceinline__ int q4_qsa_hist_bin(uint32_t u) {
    int b = static_cast<int>(u >> 20) - 0x380;
    return (b < 0) ? 0 : ((b > 255) ? 255 : b);
}

__global__ void q4_qsa_zero_hist_k(
    uint32_t* __restrict__ d_hist256,
    int M_batch,
    int32_t* __restrict__ d_union_len = nullptr
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t < M_batch) d_hist256[t * 256 + tid] = 0u;
    if (d_union_len && t == 0 && tid == 0) d_union_len[0] = 0;
}

// Persistent 48-CTA Blackwell TC QSA Indexer (K_NVFP4=true: 180 MiB @ 1M, 3.56x less DRAM traffic!)
// Grid: dim3(48, (M_batch + 11) / 12), Block: 128 (4 warps x 16 groups/iter = 64 groups/CTA/iter).
// Handles BOTH Decode (M_batch <= 24, t_off=0) AND Sub-Batched Prefill (M_batch <= 64, t_off=0,64,...)!
template <bool K_NVFP4, bool PathExtra = false>
__global__ void __launch_bounds__(128, 3)
q4_qsa_score_tc_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ qsa_k_q4,           // [max_groups, 4] (used when K_NVFP4)
    const uint32_t* __restrict__ qsa_k_s8,        // [max_groups, 2] (used when K_NVFP4)
    const __nv_bfloat16* __restrict__ qsa_k_bf16, // [max_groups, 128] (used when !K_NVFP4)
    float* __restrict__ scores_out,               // [M_batch, scores_stride]
    uint32_t* __restrict__ d_hist256,             // [M_batch, 256] (pre-zeroed!)
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,     // nullable [M_tot]
    int t_off, int M_batch, int scores_stride, bool has_tree_extra
) {
    const int t_start = blockIdx.y * (PathExtra ? 1 : 12);
    const int mt = min(PathExtra ? 1 : 12, M_batch - t_start);
    if (mt <= 0) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos_base = *d_pos_base;
    const int g0_base  = pos_base >> 2;

    __shared__ __half2  s_Q[48][64];     // 12,288 B XOR-swizzled [4*mt, 128] FP16
    __shared__ __half2  s_K[4][16][16];  //  4,096 B XOR-swizzled [4 warps][16 groups][2 x k16]
    __shared__ uint32_t s_hist[12][256]; // 12,288 B CTA-local non-zero score histogram!
    __shared__ int32_t  s_comp_g[12];
    __shared__ int32_t  s_g_limit;

    if (tid < 12) {
        if (tid < mt) {
            const int tg = t_off + t_start + tid;
            const int pt = pos_base + (d_tree_depth ? d_tree_depth[tg] : tg);
            s_comp_g[tid] = min(scores_stride, (pt + 1) >> 2);
        } else {
            s_comp_g[tid] = 0;
        }
    }
    if (d_hist256) {
        for (int idx = tid; idx < mt * 256; idx += 128) s_hist[idx >> 8][idx & 255] = 0u;
    }

    // Load ALL 4*mt Q vectors [4*mt, 128] BF16 -> XOR-swizzled FP16 SMEM ONCE!
    const int n_qrows = mt * 4;
    for (int idx = tid; idx < 48 * 16; idx += 128) {
        const int qr = idx >> 4; // 0..47
        const int c8 = idx & 15; // 0..15 (16 uint4s = 128 elems)
        const int kt = c8 >> 1;  // 0..7
        const int c1 = c8 & 1;   // 0..1
        const int dst_c4 = kt * 2 + (c1 ^ ((qr >> 2) & 1));
        uint4 ov = make_uint4(0, 0, 0, 0);
        if (qr < n_qrows) {
            const int tg = t_off + t_start + (qr >> 2);
            const int h  = qr & 3;
            const uint4 qv = reinterpret_cast<const uint4*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[c8];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = __float22half2_rn(__bfloat1622float2(qb[i]));
        }
        reinterpret_cast<uint4*>(s_Q[qr])[dst_c4] = ov;
    }
    __syncthreads();
    if (tid == 0) {
        int mx = 0;
        for (int i = 0; i < mt; ++i) mx = max(mx, s_comp_g[i]);
        s_g_limit = has_tree_extra ? min(g0_base, mx) : mx;
    }
    __syncthreads();
    const int g_limit = s_g_limit;
    if (g_limit <= 0) return;

    const int n_tiles = (mt + 1) >> 1; // 1..6 N-tiles of 8 Q-rows (= 2 tokens/tile!)
    const int gr   = lane >> 1; // 0..15
    const int hlf  = lane & 1;  // 0 (dims 0..63) or 1 (dims 64..127)
    const int sw   = (gr >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    const int g_stride = gridDim.x * 64;
    for (int g_base = (PathExtra ? g0_base : 0) + (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[6], c1[6], c2[6], c3[6];
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }

        const int g = g_base + gr;
        const bool g_ok = (g < g_limit);
        const int gi = PathExtra ? (t_start * ENG_QSA_TREE_EXTRA_G + g - g0_base) : g;

        if constexpr (K_NVFP4) {
            uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
            uint32_t sc4 = 0u;
            if (g_ok) {
                if constexpr (PathExtra) {
                    const uint4* pk = reinterpret_cast<const uint4*>(qsa_k_bf16 + gi*128);
                    qa = pk[hlf*2];
                    qb = pk[hlf*2+1];
                    sc4 = reinterpret_cast<const uint32_t*>(pk+4)[hlf];
                } else {
                qa  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 0);
                qb  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 1);
                sc4 = eng_ld_cs_u32(qsa_k_s8 + static_cast<int64_t>(g) * 2 + hlf);
                }
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint2 wq = (sub == 0) ? make_uint2(qa.x, qa.y)
                               : ((sub == 1) ? make_uint2(qa.z, qa.w)
                               : ((sub == 2) ? make_uint2(qb.x, qb.y) : make_uint2(qb.z, qb.w)));
                const uint8_t sc_u8 = static_cast<uint8_t>((sc4 >> (sub * 8)) & 0xFFu);
                const __half2 sc_h2 = __half2half2(__float2half_rn(eng_decode_fp8_e4m3(sc_u8)));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(wq, wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc_h2);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        } else {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
                if (g_ok) {
                    const int64_t k_off = static_cast<int64_t>(gi) * 128 + (hlf * 4 + sub) * 16;
                    v0 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 0);
                    v1 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 1);
                }
                __half2 wh[8];
                const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wh[i]     = __float22half2_rn(__bfloat1622float2(b0p[i]));
                    wh[4 + i] = __float22half2_rn(__bfloat1622float2(b1p[i]));
                }
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        }

        // Exact sum_{h=0..3} relu(dot) / sqrt(128) via 1-hop warp shuffle + store + SMEM non-zero hist!
        const int g_lo = g_base + gid;
        const int g_hi = g_base + gid + 8;
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
            if (nt >= n_tiles) break;
            const float v_lo = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
            const float v_hi = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
            const float s_lo = (v_lo + __shfl_xor_sync(0xffffffffu, v_lo, 1)) * INV_SQRT128;
            const float s_hi = (v_hi + __shfl_xor_sync(0xffffffffu, v_hi, 1)) * INV_SQRT128;
            if ((t4 & 1) == 0) {
                const int tl = nt * 2 + (t4 >> 1);
                if (tl < mt) {
                    const int cg = s_comp_g[tl];
                    const int64_t row_off = static_cast<int64_t>(t_start + tl) * scores_stride;
                    if (g_lo < cg && g_lo < g_limit) {
                        scores_out[row_off + g_lo] = s_lo;
                        if (d_hist256 && s_lo > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_lo))], 1u);
                    }
                    if (g_hi < cg && g_hi < g_limit) {
                        scores_out[row_off + g_hi] = s_hi;
                        if (d_hist256 && s_hi > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_hi))], 1u);
                    }
                }
            }
        }
    }

    if (d_hist256) {
        __syncthreads();
        for (int idx = tid; idx < mt * 256; idx += 128) {
            const uint32_t c = s_hist[idx >> 8][idx & 255];
            if (c > 0u) atomicAdd(&d_hist256[(t_start + (idx >> 8)) * 256 + (idx & 255)], c);
        }
    }
}

// Tiny epilogue for tree mode: scores <= 6 BF16 qsa_tree_extra_k groups (g >= g0_base) and updates d_hist256!
// Grid: (M), Block: 128 (4 warps = 4 Q heads). Runs in < 1 us!
__global__ void q4_qsa_score_extra_k(
    const __nv_bfloat16* __restrict__ qsa_q,            // [M, 4, 128]
    const __nv_bfloat16* __restrict__ qsa_tree_extra_k, // [M, 6, 128]
    float* __restrict__ scores_out,                     // [M, scores_stride]
    uint32_t* __restrict__ d_hist256,                   // [M, 256]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    int M, int scores_stride
) {
    const int t = blockIdx.x;
    const int wid = threadIdx.x >> 5;  // 0..3 = Q head
    const int lane = threadIdx.x & 31; // 4 elems/lane = 128!
    if (t >= M) return;

    const int pos_base = *d_pos_base;
    const int g0_base  = pos_base >> 2;
    const int pos_t    = pos_base + (d_tree_depth ? d_tree_depth[t] : t);
    const int comp_g   = min(scores_stride, (pos_t + 1) >> 2);
    const int n_extra  = max(0, min(ENG_QSA_TREE_EXTRA_G, comp_g - g0_base));
    if (n_extra <= 0) return;

    const uint2 qu = reinterpret_cast<const uint2*>(qsa_q + (static_cast<int64_t>(t) * 4 + wid) * 128)[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const float2 qf0 = __bfloat1622float2(qb[0]), qf1 = __bfloat1622float2(qb[1]);

    __shared__ float s_hd[4];
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    for (int eg = 0; eg < n_extra; ++eg) {
        const uint2 ku = reinterpret_cast<const uint2*>(qsa_tree_extra_k + (static_cast<int64_t>(t) * ENG_QSA_TREE_EXTRA_G + eg) * 128)[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
        float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
        dot = eng_warp_sum(dot);
        if (lane == 0) s_hd[wid] = fmaxf(0.0f, dot);
        __syncthreads();
        if (threadIdx.x == 0) {
            const float sc = (s_hd[0] + s_hd[1] + s_hd[2] + s_hd[3]) * INV_SQRT128;
            const int g = g0_base + eg;
            scores_out[static_cast<int64_t>(t) * scores_stride + g] = sc;
            if (d_hist256 && sc > 0.0f) atomicAdd(&d_hist256[t * 256 + q4_qsa_hist_bin(__float_as_uint(sc))], 1u);
        }
        __syncthreads();
    }
}

// V5.9-SMB: Block-8 Max-Pooled Prefill QSA Indexer (2 Block-8s = 16 tokens/CTA, 8x less score DRAM & 8x faster Radix, U=512 exact!)
// Computes exact s_blk(g) = max_{t in Block-8} sum_{h=0..3} ReLU(<q_{t,h}, k_g>) / sqrt(128) for g < g0_blk in-register!
// Grid: dim3(n_gx, POOL16 ? M_blks_batch : (M_blks_batch + 1) / 2), Block: 128.
template <bool K_NVFP4, bool POOL16 = false>
__global__ void __launch_bounds__(128, 3)
q4_qsa_score_blk8_tc_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ qsa_k_q4,           // [max_groups, 4] (used when K_NVFP4)
    const uint32_t* __restrict__ qsa_k_s8,        // [max_groups, 2] (used when K_NVFP4)
    const __nv_bfloat16* __restrict__ qsa_k_bf16, // [max_groups, 128] (used when !K_NVFP4)
    float* __restrict__ scores_out,               // [M_blks_batch, scores_stride]
    uint32_t* __restrict__ d_hist256,             // [M_blks_batch, 256] (pre-zeroed!)
    const int32_t* __restrict__ d_pos_base,
    int blk_off, int M_blks_batch, int M_tot, int scores_stride
) {
    const int b_start = POOL16 ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y * 2);
    const int nb = POOL16 ? min(1, M_blks_batch - b_start) : min(2, M_blks_batch - b_start);
    if (nb <= 0) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos_base = *d_pos_base;
    const int t0_cta   = (blk_off + b_start) * (POOL16 ? 16 : 8);
    const int mt_cta   = max(0, min(POOL16 ? 16 : (nb * 8), M_tot - t0_cta));
    if (mt_cta <= 0) return;

    const int cg0 = min(scores_stride, (pos_base + t0_cta) >> 2);
    const int cg1 = (!POOL16 && nb > 1) ? min(scores_stride, (pos_base + (blk_off + b_start + 1) * 8) >> 2) : 0;
    const int g_limit = max(cg0, cg1);

    __shared__ __half2  s_Q[64][64];    // 16,384 B XOR-swizzled [64 Q-rows, 128] FP16
    __shared__ __half2  s_K[4][16][16]; //  4,096 B XOR-swizzled [4 warps][16 groups][2 x k16]
    __shared__ uint32_t s_hist[2][256]; //  2,048 B CTA-local non-zero score histogram!

    for (int idx = tid; idx < nb * 256; idx += 128) s_hist[idx >> 8][idx & 255] = 0u;
    if (g_limit <= 0) return;

    const int n_qrows = mt_cta * 4;
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int qr = idx >> 4; // 0..63
        const int c8 = idx & 15; // 0..15
        const int kt = c8 >> 1;  // 0..7
        const int c1 = c8 & 1;   // 0..1
        const int dst_c4 = kt * 2 + (c1 ^ ((qr >> 2) & 1));
        uint4 ov = make_uint4(0, 0, 0, 0);
        if (qr < n_qrows) {
            const int tg = t0_cta + (qr >> 2);
            const int h  = qr & 3;
            const uint4 qv = reinterpret_cast<const uint4*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[c8];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = __float22half2_rn(__bfloat1622float2(qb[i]));
        }
        reinterpret_cast<uint4*>(s_Q[qr])[dst_c4] = ov;
    }
    __syncthreads();

    const int n_tiles = (mt_cta + 1) >> 1; // 1..8 N-tiles of 8 Q-rows (= 2 tokens/tile!)
    const int gr    = lane >> 1; // 0..15
    const int hlf   = lane & 1;  // 0..1
    const int sw    = (gr >> 2) & 1;
    const int ld_r  = lane & 15;
    const int ld_c  = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r  = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid   = lane >> 2; // 0..7
    const int t4    = lane & 3;  // 0..3
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    const int g_stride = gridDim.x * 64;
    for (int g_base = (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[8], c1[8], c2[8], c3[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }

        const int g = g_base + gr;
        const bool g_ok = (g < g_limit);

        if constexpr (K_NVFP4) {
            uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
            uint32_t sc4 = 0u;
            if (g_ok) {
                qa  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 0);
                qb  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 1);
                sc4 = eng_ld_cs_u32(qsa_k_s8 + static_cast<int64_t>(g) * 2 + hlf);
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint2 wq = (sub == 0) ? make_uint2(qa.x, qa.y)
                               : ((sub == 1) ? make_uint2(qa.z, qa.w)
                               : ((sub == 2) ? make_uint2(qb.x, qb.y) : make_uint2(qb.z, qb.w)));
                const uint8_t sc_u8 = static_cast<uint8_t>((sc4 >> (sub * 8)) & 0xFFu);
                const __half2 sc_h2 = __half2half2(__float2half_rn(eng_decode_fp8_e4m3(sc_u8)));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(wq, wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc_h2);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        } else {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
                if (g_ok) {
                    const int64_t k_off = static_cast<int64_t>(g) * 128 + (hlf * 4 + sub) * 16;
                    v0 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 0);
                    v1 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 1);
                }
                __half2 wh[8];
                const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wh[i]     = __float22half2_rn(__bfloat1622float2(b0p[i]));
                    wh[4 + i] = __float22half2_rn(__bfloat1622float2(b1p[i]));
                }
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        }

        const int g_lo = g_base + gid;
        const int g_hi = g_base + gid + 8;
        constexpr int NL_SPAN = POOL16 ? 8 : 4;
        auto emit_blk = [&](int b_sub, int nt_base, int cg_b) {
            if (b_sub >= nb || cg_b <= 0) return;
            float mx_lo = 0.0f, mx_hi = 0.0f;
            #pragma unroll
            for (int nl = 0; nl < NL_SPAN; ++nl) {
                const int nt = nt_base + nl;
                const float v_lo = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
                const float v_hi = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
                const float s_lo = (v_lo + __shfl_xor_sync(0xffffffffu, v_lo, 1)) * INV_SQRT128;
                const float s_hi = (v_hi + __shfl_xor_sync(0xffffffffu, v_hi, 1)) * INV_SQRT128;
                const int tl = nt * 2 + (t4 >> 1);
                if (tl < mt_cta) {
                    mx_lo = fmaxf(mx_lo, s_lo);
                    mx_hi = fmaxf(mx_hi, s_hi);
                }
            }
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
            if (t4 == 0) {
                const int64_t row_off = static_cast<int64_t>(b_start + b_sub) * scores_stride;
                if (g_lo < cg_b) {
                    scores_out[row_off + g_lo] = mx_lo;
                    if (mx_lo > 0.0f) atomicAdd(&s_hist[b_sub][q4_qsa_hist_bin(__float_as_uint(mx_lo))], 1u);
                }
                if (g_hi < cg_b) {
                    scores_out[row_off + g_hi] = mx_hi;
                    if (mx_hi > 0.0f) atomicAdd(&s_hist[b_sub][q4_qsa_hist_bin(__float_as_uint(mx_hi))], 1u);
                }
            }
        };
        emit_blk(0, 0, cg0);
        if constexpr (!POOL16) {
            emit_blk(1, 4, cg1);
        }
    }

    __syncthreads();
    for (int idx = tid; idx < nb * 256; idx += 128) {
        const uint32_t c = s_hist[idx >> 8][idx & 255];
        if (c > 0u) atomicAdd(&d_hist256[(b_start + (idx >> 8)) * 256 + (idx & 255)], c);
    }
}

// 16 groups per warp => 256 uint4 words per warp. This temporary lives
// in gdn_qkvz only on full-attention layers when it has sufficient capacity.
__global__ void __launch_bounds__(128,3)
w10_unpack_k(const uint4* __restrict__ qsa_k_q4, const uint32_t* __restrict__ qsa_k_s8,
             uint4* __restrict__ dst, const int* __restrict__ pos, int M, int stride) {
    const int wid=threadIdx.x/32, lane=threadIdx.x%32;
    const int gr=lane>>1, hlf=lane&1, sw=(gr>>2)&1;
    const int ld_r=lane&15, ld_c=((lane>>4)^((ld_r>>2)&1))*4;
    const int limit=min(stride,(*pos+M)/4);
    __shared__ __align__(16) __half2 s_K[4][16][16];
    for(int tile=blockIdx.x*4+wid; tile*16<limit; tile+=gridDim.x*4) {
        int g=tile*16+gr;
            uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
            uint32_t sc4 = 0u;
            if (g<limit) {
                qa  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 0);
                qb  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 1);
                sc4 = eng_ld_cs_u32(qsa_k_s8 + static_cast<int64_t>(g) * 2 + hlf);
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint2 wq = (sub == 0) ? make_uint2(qa.x, qa.y)
                               : ((sub == 1) ? make_uint2(qa.z, qa.w)
                               : ((sub == 2) ? make_uint2(qb.x, qb.y) : make_uint2(qb.z, qb.w)));
                const uint8_t sc_u8 = static_cast<uint8_t>((sc4 >> (sub * 8)) & 0xFFu);
                const __half2 sc_h2 = __half2half2(__float2half_rn(eng_decode_fp8_e4m3(sc_u8)));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(wq, wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc_h2);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                dst[(tile*8+2*sub)*32+lane]=make_uint4(a0,a1,a2,a3);
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_K[wid][ld_r][8+ld_c]);
                dst[(tile*8+2*sub+1)*32+lane]=make_uint4(a0,a1,a2,a3);
                __syncwarp();
            }
    }
}

// For --qsa-k-bf16, convert each committed group once per chunk.
// Same K16 operand order as q4_qsa_score_blk8_tc_k<false,true>.
// Scratch belongs to the inactive GDN projection, as in w10_unpack_k.
__global__ void __launch_bounds__(128,3)
w14_index_k(const __nv_bfloat16* __restrict__ qsa_k_bf16,
             uint4* __restrict__ dst, const int* __restrict__ pos, int M, int stride) {
    const int wid=threadIdx.x/32, lane=threadIdx.x%32;
    const int gr=lane>>1, hlf=lane&1, sw=(gr>>2)&1;
    const int ld_r=lane&15, ld_c=((lane>>4)^((ld_r>>2)&1))*4;
    const int limit=min(stride,(*pos+M)/4);
    __shared__ __align__(16) __half2 s_K[4][16][16];
    for(int tile=blockIdx.x*4+wid; tile*16<limit; tile+=gridDim.x*4) {
        int g=tile*16+gr;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
                if (g<limit) {
                    const int64_t k_off = static_cast<int64_t>(g) * 128 + (hlf * 4 + sub) * 16;
                    v0 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 0);
                    v1 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 1);
                }
                __half2 wh[8];
                const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wh[i]     = __float22half2_rn(__bfloat1622float2(b0p[i]));
                    wh[4 + i] = __float22half2_rn(__bfloat1622float2(b1p[i]));
                }
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                dst[(tile*8+2*sub)*32+lane]=make_uint4(a0,a1,a2,a3);
                eng_ldmatrix_x4(a0,a1,a2,a3,&s_K[wid][ld_r][8+ld_c]);
                dst[(tile*8+2*sub+1)*32+lane]=make_uint4(a0,a1,a2,a3);
                __syncwarp();
            }
    }
}

__global__ void __launch_bounds__(128, 3)
w10_score_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ pre,
    float* __restrict__ scores_out,               // [M_blks_batch, scores_stride]
    const int32_t* __restrict__ d_pos_base,
    int blk_off, int M_blks_batch, int M_tot, int scores_stride
) {
    constexpr bool POOL16=true;
    const int b_start = POOL16 ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y * 2);
    const int nb = POOL16 ? min(1, M_blks_batch - b_start) : min(2, M_blks_batch - b_start);
    if (nb <= 0) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos_base = *d_pos_base;
    const int t0_cta   = (blk_off + b_start) * (POOL16 ? 16 : 8);
    const int mt_cta   = max(0, min(POOL16 ? 16 : (nb * 8), M_tot - t0_cta));
    if (mt_cta <= 0) return;

    const int cg0 = min(scores_stride, (pos_base + t0_cta) >> 2);
    const int cg1 = (!POOL16 && nb > 1) ? min(scores_stride, (pos_base + (blk_off + b_start + 1) * 8) >> 2) : 0;
    const int g_limit = max(cg0, cg1);

    __shared__ __half2  s_Q[64][64];    // 16,384 B XOR-swizzled [64 Q-rows, 128] FP16

    if (g_limit <= 0) return;

    const int n_qrows = mt_cta * 4;
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int qr = idx >> 4; // 0..63
        const int c8 = idx & 15; // 0..15
        const int kt = c8 >> 1;  // 0..7
        const int c1 = c8 & 1;   // 0..1
        const int dst_c4 = kt * 2 + (c1 ^ ((qr >> 2) & 1));
        uint4 ov = make_uint4(0, 0, 0, 0);
        if (qr < n_qrows) {
            const int tg = t0_cta + (qr >> 2);
            const int h  = qr & 3;
            const uint4 qv = reinterpret_cast<const uint4*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[c8];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = __float22half2_rn(__bfloat1622float2(qb[i]));
        }
        reinterpret_cast<uint4*>(s_Q[qr])[dst_c4] = ov;
    }
    __syncthreads();

    const int xb_r  = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid   = lane >> 2; // 0..7
    const int t4    = lane & 3;  // 0..3
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    const int g_stride = gridDim.x * 64;
    for (int g_base = (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[8], c1[8], c2[8], c3[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }


        #pragma unroll
        for (int part=0;part<8;++part) {
            const uint4 a=pre[(g_base/16*8+part)*32+lane];
            const int sub=(part>>1)+(part&1)*4;
            #pragma unroll
            for (int nt=0;nt<8;++nt) {
                uint32_t b0,b1;
                eng_ldmatrix_x2(b0,b1,&s_Q[nt*8+xb_r][sub*8+xb_c0]);
                eng_mma_m16n8k16_f32_f16(c0[nt],c1[nt],c2[nt],c3[nt],a.x,a.y,a.z,a.w,b0,b1);
            }
        }
        const int g_lo = g_base + gid;
        const int g_hi = g_base + gid + 8;
        constexpr int NL_SPAN = POOL16 ? 8 : 4;
        auto emit_blk = [&](int b_sub, int nt_base, int cg_b) {
            if (b_sub >= nb || cg_b <= 0) return;
            float mx_lo = 0.0f, mx_hi = 0.0f;
            #pragma unroll
            for (int nl = 0; nl < NL_SPAN; ++nl) {
                const int nt = nt_base + nl;
                const float v_lo = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
                const float v_hi = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
                const float s_lo = (v_lo + __shfl_xor_sync(0xffffffffu, v_lo, 1)) * INV_SQRT128;
                const float s_hi = (v_hi + __shfl_xor_sync(0xffffffffu, v_hi, 1)) * INV_SQRT128;
                const int tl = nt * 2 + (t4 >> 1);
                if (tl < mt_cta) {
                    mx_lo = fmaxf(mx_lo, s_lo);
                    mx_hi = fmaxf(mx_hi, s_hi);
                }
            }
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
            if (t4 == 0) {
                const int64_t row_off = static_cast<int64_t>(b_start + b_sub) * scores_stride;
                if (g_lo < cg_b) {
                    scores_out[row_off + g_lo] = mx_lo;
                }
                if (g_hi < cg_b) {
                    scores_out[row_off + g_hi] = mx_hi;
                }
            }
        };
        emit_blk(0, 0, cg0);
        if constexpr (!POOL16) {
            emit_blk(1, 4, cg1);
        }
    }

}

__global__ void __launch_bounds__(128, 2)
w11_score_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ pre,
    float* __restrict__ scores_out,               // [M_blks_batch, scores_stride]
    const int32_t* __restrict__ d_pos_base,
    int blk_off, int M_blks_batch, int M_tot, int scores_stride
) {
    constexpr bool POOL16=true;
    const int b_start = POOL16 ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y * 2);
    const int nb = POOL16 ? min(1, M_blks_batch - b_start) : min(2, M_blks_batch - b_start);
    if (nb <= 0) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos_base = *d_pos_base;
    const int t0_cta   = (blk_off + b_start) * (POOL16 ? 16 : 8);
    const int mt_cta   = max(0, min(POOL16 ? 16 : (nb * 8), M_tot - t0_cta));
    if (mt_cta <= 0) return;

    const int cg0 = min(scores_stride, (pos_base + t0_cta) >> 2);
    const int cg1 = (!POOL16 && nb > 1) ? min(scores_stride, (pos_base + (blk_off + b_start + 1) * 8) >> 2) : 0;
    const int g_limit = max(cg0, cg1);

    __shared__ __half2  s_Q[64][64];    // 16,384 B XOR-swizzled [64 Q-rows, 128] FP16

    if (g_limit <= 0) return;

    const int n_qrows = mt_cta * 4;
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int qr = idx >> 4; // 0..63
        const int c8 = idx & 15; // 0..15
        const int kt = c8 >> 1;  // 0..7
        const int c1 = c8 & 1;   // 0..1
        const int dst_c4 = kt * 2 + (c1 ^ ((qr >> 2) & 1));
        uint4 ov = make_uint4(0, 0, 0, 0);
        if (qr < n_qrows) {
            const int tg = t0_cta + (qr >> 2);
            const int h  = qr & 3;
            const uint4 qv = reinterpret_cast<const uint4*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[c8];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = __float22half2_rn(__bfloat1622float2(qb[i]));
        }
        reinterpret_cast<uint4*>(s_Q[qr])[dst_c4] = ov;
    }
    __syncthreads();

    const int xb_r  = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid   = lane >> 2; // 0..7
    const int t4    = lane & 3;  // 0..3
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    uint2 qb[8][8];
    #pragma unroll
    for (int part=0;part<8;++part) {
        const int sub=(part>>1)+(part&1)*4;
        #pragma unroll
        for (int nt=0;nt<8;++nt)
            eng_ldmatrix_x2(qb[part][nt].x,qb[part][nt].y,&s_Q[nt*8+xb_r][sub*8+xb_c0]);
    }
    const int g_stride = gridDim.x * 64;
    for (int g_base = (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[8], c1[8], c2[8], c3[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }


        #pragma unroll
        for (int part=0;part<8;++part) {
            const uint4 a=pre[(g_base/16*8+part)*32+lane];
            #pragma unroll
            for (int nt=0;nt<8;++nt) {
                const uint32_t b0=qb[part][nt].x, b1=qb[part][nt].y;
                eng_mma_m16n8k16_f32_f16(c0[nt],c1[nt],c2[nt],c3[nt],a.x,a.y,a.z,a.w,b0,b1);
            }
        }
        const int g_lo = g_base + gid;
        const int g_hi = g_base + gid + 8;
        constexpr int NL_SPAN = POOL16 ? 8 : 4;
        auto emit_blk = [&](int b_sub, int nt_base, int cg_b) {
            if (b_sub >= nb || cg_b <= 0) return;
            float mx_lo = 0.0f, mx_hi = 0.0f;
            #pragma unroll
            for (int nl = 0; nl < NL_SPAN; ++nl) {
                const int nt = nt_base + nl;
                const float v_lo = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
                const float v_hi = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
                // Padded rows are zero and the pooled max includes zero.
                // INV_SQRT128 is positive, so apply it once to each winner.
                mx_lo = fmaxf(mx_lo, v_lo + __shfl_xor_sync(0xffffffffu,v_lo,1));
                mx_hi = fmaxf(mx_hi, v_hi + __shfl_xor_sync(0xffffffffu,v_hi,1));
            }
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
            if (t4 == 0) {
                const int64_t row_off = static_cast<int64_t>(b_start + b_sub) * scores_stride;
                if (g_lo < cg_b) {
                    scores_out[row_off + g_lo] = mx_lo * INV_SQRT128;
                }
                if (g_hi < cg_b) {
                    scores_out[row_off + g_hi] = mx_hi * INV_SQRT128;
                }
            }
        };
        emit_blk(0, 0, cg0);
        if constexpr (!POOL16) {
            emit_blk(1, 4, cg1);
        }
    }

}

// W17_PF: Native NVFP4 QSA Indexer Scorer (112 regs, 0 spills, 9216 B SMEM, 3 CTAs/SM).
// Reads qsa_k_q4/qsa_k_s8 directly with m16n8k64 NVFP4 MMA (2.3-2.5x faster than w11_score_k, deletes w10_unpack_k!).
__global__ void __launch_bounds__(128, 3)
w17_score_nvf4_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ qsa_k_q4,           // [scores_stride, 4] uint4 (64 B/group)
    const uint32_t* __restrict__ qsa_k_s8,        // [scores_stride, 2] uint32 (8 UE4M3 scales/group)
    float* __restrict__ scores_out,               // [M_blks_batch, scores_stride]
    const int32_t* __restrict__ d_pos_base,
    int blk_off, int M_blks_batch, int M_tot, int scores_stride
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 1200)
    const int b_start = static_cast<int>(blockIdx.y);
    if (b_start >= M_blks_batch) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    const int pos_base = *d_pos_base;
    const int t0_cta   = (blk_off + b_start) * 16;
    const int mt_cta   = max(0, min(16, M_tot - t0_cta));
    if (mt_cta <= 0) return;

    const int cg0 = min(scores_stride, (pos_base + t0_cta) >> 2);
    if (cg0 <= 0) return;

    __shared__ alignas(16) uint32_t s_Qq[2][64][8];   // 4,096 B
    __shared__ alignas(16) uint32_t s_Qs[2][64];      //   512 B
    __shared__ alignas(16) uint32_t s_Kq[4][2][16][8];// 4,096 B
    __shared__ alignas(16) uint32_t s_Ks[4][2][16];   //   512 B -> 9,216 B total!

    const int n_qrows = mt_cta * 4;
    for (int qr = wid; qr < 64; qr += 4) {
        float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qr < n_qrows) {
            const int tg = t0_cta + (qr >> 2);
            const int h  = qr & 3;
            const uint2 u = reinterpret_cast<const uint2*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[lane];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 a = __bfloat1622float2(b2[0]), b = __bfloat1622float2(b2[1]);
            f4 = make_float4(a.x, a.y, b.x, b.y);
        }
        float am = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const __nv_fp8_e4m3 sc(fminf(fmaxf(am * (1.0f / 6.0f), 1e-12f), 448.0f));
        const uint8_t sb = sc.__x;
        const float sf = static_cast<float>(sc);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        uint32_t r0, r1;
        asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\ncvt.u32.u8 %0, tmp;\n}"
                     : "=r"(r0) : "f"(f4.x * inv), "f"(f4.y * inv));
        asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\ncvt.u32.u8 %0, tmp;\n}"
                     : "=r"(r1) : "f"(f4.z * inv), "f"(f4.w * inv));
        const uint16_t pk = static_cast<uint16_t>((r0 & 0xFFu) | ((r1 & 0xFFu) << 8));
        const int k64 = lane >> 4;
        const int sw_c4 = ((lane >> 3) & 1) ^ ((qr >> 2) & 1);
        reinterpret_cast<uint16_t*>(&s_Qq[k64][qr][sw_c4 * 4])[lane & 7] = (qr < n_qrows) ? pk : 0u;
        const uint32_t s0 = (qr < n_qrows) ? static_cast<uint32_t>(sb) : 0u;
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 8);
        const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 8);
        if ((lane & 15) == 0) s_Qs[k64][qr] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    __syncthreads();

    const int lb_r = lane & 7, lb_h = (lane >> 3) & 1;
    uint2 qb[2][8];
    uint32_t qsb[2][8];
    #pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int mr = nt * 8 + lb_r;
            eng_ldmatrix_x2(qb[k64][nt].x, qb[k64][nt].y, &s_Qq[k64][mr][(lb_h ^ ((mr >> 2) & 1)) * 4]);
            qsb[k64][nt] = s_Qs[k64][nt * 8 + gid];
        }
    }

    const int la_r = lane & 15, la_c = ((lane >> 4) ^ ((la_r >> 2) & 1)) * 4;
    const int gr = lane >> 1, hf = lane & 1;
    const int sw_kc = (hf ^ ((gr >> 2) & 1)) * 4;
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int g_stride = gridDim.x * 64;

    int g_base = (blockIdx.x * 4 + wid) * 16;
    if (g_base >= cg0) return;

    auto ld_k = [&](int gb, uint4& q0, uint4& q1, uint32_t& ks) {
        const int g = gb + gr;
        if (g < cg0) {
            q0 = qsa_k_q4[static_cast<int64_t>(g) * 4 + hf];
            q1 = qsa_k_q4[static_cast<int64_t>(g) * 4 + 2 + hf];
            ks = qsa_k_s8[static_cast<int64_t>(g) * 2 + hf];
        } else {
            q0 = make_uint4(0, 0, 0, 0);
            q1 = make_uint4(0, 0, 0, 0);
            ks = 0u;
        }
    };
    uint4 pq0, pq1;
    uint32_t pks;
    ld_k(g_base, pq0, pq1, pks);

    #pragma unroll 1
    for (; g_base < cg0; g_base += g_stride) {
        *reinterpret_cast<uint4*>(&s_Kq[wid][0][gr][sw_kc]) = pq0;
        *reinterpret_cast<uint4*>(&s_Kq[wid][1][gr][sw_kc]) = pq1;
        s_Ks[wid][hf][gr] = pks;
        __syncwarp();

        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        eng_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_Kq[wid][0][la_r][la_c]);
        eng_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_Kq[wid][1][la_r][la_c]);
        const int ksc_off = gid + (t4 & 1) * 8;
        const uint32_t sa0 = s_Ks[wid][0][ksc_off];
        const uint32_t sa1 = s_Ks[wid][1][ksc_off];

        if (g_base + g_stride < cg0) ld_k(g_base + g_stride, pq0, pq1, pks);

        float c0[8] = {}, c1[8] = {}, c2[8] = {}, c3[8] = {};
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(c0[nt]), "+f"(c1[nt]), "+f"(c2[nt]), "+f"(c3[nt])
                : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(qb[0][nt].x), "r"(qb[0][nt].y), "r"(sa0), "r"(qsb[0][nt]));
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(c0[nt]), "+f"(c1[nt]), "+f"(c2[nt]), "+f"(c3[nt])
                : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(qb[1][nt].x), "r"(qb[1][nt].y), "r"(sa1), "r"(qsb[1][nt]));
        }
        float mx_lo = 0.0f, mx_hi = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float vl = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
            const float vh = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
            mx_lo = fmaxf(mx_lo, vl + __shfl_xor_sync(0xffffffffu, vl, 1));
            mx_hi = fmaxf(mx_hi, vh + __shfl_xor_sync(0xffffffffu, vh, 1));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
        if (t4 == 0) {
            const int64_t row_off = static_cast<int64_t>(b_start) * scores_stride;
            if (g_base + gid < cg0)     scores_out[row_off + g_base + gid]     = mx_lo * INV_SQRT128;
            if (g_base + gid + 8 < cg0) scores_out[row_off + g_base + gid + 8] = mx_hi * INV_SQRT128;
        }
    }
#endif
}


// One CTA per pooled row. Four exact MSB digits over positive FP32 scores.
// Cache up to 8192 keys in registers, so the normal path reads scores from
// global memory just once. Longer rows stream through the same digit logic.
__global__ void __launch_bounds__(256,2)
w10_select_k(const float* __restrict__ scores,int* __restrict__ groups,int* __restrict__ lengths,
             const int* __restrict__ pos,int offset,int stride) {
    int t=threadIdx.x, lane=t&31, wid=t>>5, row=offset+blockIdx.x;
    int n=min(stride,(*pos+row*16)>>2);
    int *dst=groups+size_t(row)*512;
    if(t==0) lengths[row]=min(n,512);
    if (n<=512) {
        dst[t]=(t<n?t:-1); dst[t+256]=(t+256<n?t+256:-1);
        return;
    }
    const float *src=scores+size_t(blockIdx.x)*stride;
    __shared__ unsigned hist[256],gt[256],eq[256],w[8],prefix,remain,base,skip;
    unsigned small[32];
    #pragma unroll
    for(int j=0;j<32;++j) {
        int g=t+256*j;
        small[j]=g<n?__float_as_uint(src[g]):0;
    }
    if(!t) {prefix=0;remain=512;base=0;skip=0;}
    __syncthreads();
    auto scan=[&](unsigned x) {
        unsigned y=x;
        #pragma unroll
        for(int s=1;s<=16;s*=2) {
            auto v=__shfl_up_sync(0xffffffff,y,s);
            if (lane>=s) y+=v;
        }
        if(lane==31) w[wid]=y;
        __syncthreads();
        unsigned out=y-x;
        #pragma unroll
        for(int i=0;i<8;++i) if (i<wid) out+=w[i];
        __syncthreads();
        return out;
    };
    #pragma unroll
    for (int pass=0;pass<4;++pass) {
        const int sh=24-pass*8;
        unsigned pref=prefix,need=remain,mask=pass?(0xffffffffu<<(32-8*pass)):0;
        hist[t]=0;
        __syncthreads();
        auto vote=[&](unsigned x) {
            if ((x&mask)==pref) atomicAdd(&hist[(x>>sh)&255],1u);
        };
        #pragma unroll
        for(int j=0;j<32;++j) if (t+256*j<n) vote(small[j]);
        for(int g=8192+t;g<n;g+=256) vote(__float_as_uint(src[g]));
        __syncthreads();
        unsigned count=hist[255-t],prior=scan(count);
        if (prior<need && prior+count>=need) {
            prefix=pref|((255-t)<<sh); remain=need-prior;
        }
        __syncthreads();
    }
    // Stable compaction by group ID, including the lowest-ID threshold ties.
    const unsigned threshold=prefix, budget=remain;
    for(int start=0;start<n;start+=8192) {
        #pragma unroll
        for(int j=0;j<32;++j) {
            int g=start+256*j+t;
            unsigned x=!start?small[j]:(g<n?__float_as_uint(src[g]):0);
            unsigned a=__ballot_sync(0xffffffff,g<n && x>threshold);
            unsigned b=__ballot_sync(0xffffffff,g<n && x==threshold);
            if (!lane) {gt[j*8+wid]=a;eq[j*8+wid]=b;}
        }
        __syncthreads();
        unsigned ties=eq[t],nt=__popc(ties);
        unsigned before=skip+scan(nt);
        unsigned bits=gt[t];
        int take=min(int(nt),max(0,int(budget)-int(before)));
        for(int i=0;i<take;++i) {bits|=ties&-ties;ties&=ties-1;}
        unsigned num=__popc(bits),p=base+scan(num);
        __syncthreads();
        if (t==255) {skip=before+nt;base=p+num;}
        while(bits) {
            dst[p++]=start+t*32+__ffs(bits)-1;
            bits&=bits-1;
        }
        __syncthreads();
    }
}

// W17_PF: 512-thread exact bit-identical Top-512 radix selector (caches 16,384 groups = 65K ctx in registers, 64 regs, 0 spills!)
__global__ void __launch_bounds__(512, 2)
w17_select_512_k(const float* __restrict__ scores, int* __restrict__ groups, int* __restrict__ lengths,
                 const int* __restrict__ pos, int offset, int stride) {
    int t=threadIdx.x, lane=t&31, wid=t>>5, row=offset+blockIdx.x;
    int n=min(stride,(*pos+row*16)>>2);
    int *dst=groups+size_t(row)*512;
    if(t==0) lengths[row]=min(n,512);
    if (n<=512) {
        dst[t]=(t<n?t:-1);
        return;
    }
    const float *src=scores+size_t(blockIdx.x)*stride;
    __shared__ unsigned hist[256],gt[512],eq[512],w[16],prefix,remain,base,skip;
    unsigned small[32];
    #pragma unroll
    for(int j=0;j<32;++j) {
        int g=t+512*j;
        small[j]=g<n?__float_as_uint(src[g]):0;
    }
    if(!t) {prefix=0;remain=512;base=0;skip=0;}
    __syncthreads();
    auto scan256=[&](unsigned x) {
        unsigned y=x;
        #pragma unroll
        for(int s=1;s<=16;s*=2) {
            auto v=__shfl_up_sync(0xffffffff,y,s);
            if (lane>=s) y+=v;
        }
        if(lane==31 && wid<8) w[wid]=y;
        __syncthreads();
        unsigned out=y-x;
        #pragma unroll
        for(int i=0;i<8;++i) if (i<wid) out+=w[i];
        __syncthreads();
        return out;
    };
    auto scan512=[&](unsigned x) {
        unsigned y=x;
        #pragma unroll
        for(int s=1;s<=16;s*=2) {
            auto v=__shfl_up_sync(0xffffffff,y,s);
            if (lane>=s) y+=v;
        }
        if(lane==31) w[wid]=y;
        __syncthreads();
        unsigned out=y-x;
        #pragma unroll
        for(int i=0;i<16;++i) if (i<wid) out+=w[i];
        __syncthreads();
        return out;
    };
    #pragma unroll
    for (int pass=0;pass<4;++pass) {
        const int sh=24-pass*8;
        unsigned pref=prefix,need=remain,mask=pass?(0xffffffffu<<(32-8*pass)):0;
        if (t<256) hist[t]=0;
        __syncthreads();
        auto vote=[&](unsigned x) {
            if ((x&mask)==pref) atomicAdd(&hist[(x>>sh)&255],1u);
        };
        #pragma unroll
        for(int j=0;j<32;++j) if (t+512*j<n) vote(small[j]);
        for(int g=16384+t;g<n;g+=512) vote(__float_as_uint(src[g]));
        __syncthreads();
        unsigned count=(t<256)?hist[255-t]:0u;
        unsigned prior=scan256(count);
        if (t<256 && prior<need && prior+count>=need) {
            prefix=pref|((255-t)<<sh); remain=need-prior;
        }
        __syncthreads();
    }
    const unsigned threshold=prefix, budget=remain;
    for(int start=0;start<n;start+=16384) {
        #pragma unroll
        for(int j=0;j<32;++j) {
            int g=start+512*j+t;
            unsigned x=!start?small[j]:(g<n?__float_as_uint(src[g]):0);
            unsigned a=__ballot_sync(0xffffffff,g<n && x>threshold);
            unsigned b=__ballot_sync(0xffffffff,g<n && x==threshold);
            if (!lane) {gt[j*16+wid]=a;eq[j*16+wid]=b;}
        }
        __syncthreads();
        unsigned ties=eq[t],nt=__popc(ties);
        unsigned before=skip+scan512(nt);
        unsigned bits=gt[t];
        int take=min(int(nt),max(0,int(budget)-int(before)));
        for(int i=0;i<take;++i) {bits|=ties&-ties;ties&=ties-1;}
        unsigned num=__popc(bits),p=base+scan512(num);
        __syncthreads();
        if (t==511) {skip=before+nt;base=p+num;}
        while(bits) {
            dst[p++]=start+t*32+__ffs(bits)-1;
            bits&=bits-1;
        }
        __syncthreads();
    }
}

// Idea 2: Single-kernel register-cached QSA Lightning Indexer Top-512 selector for Decode (linear & tree, TP=1..4)!
// Eliminates 4 launches/layer (zero_hist + find_b0 + collect + finalize = 40 launches/step!), global histogram atomics,
// and 2x redundant score sweeps by caching up to 8192 groups (32K context) in registers and streaming >32K..1M cleanly.
__global__ void __launch_bounds__(256, 2)
idea2_qsa_decode_select512_k(
    const float* __restrict__ scores,
    int32_t* __restrict__ groups,
    int32_t* __restrict__ lengths,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    int t_off, int stride,
    int32_t* __restrict__ d_ulen_zero = nullptr
) {
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    const int row = t_off + blockIdx.x;
    if (d_ulen_zero && blockIdx.x == 0 && t == 0) d_ulen_zero[0] = 0;
    const int pos_t = *d_pos_base + (d_tree_depth ? d_tree_depth[row] : row);
    const int n = min(stride, (pos_t + 1) >> 2);
    int32_t* dst = groups + static_cast<size_t>(row) * 512;
    if (t == 0) lengths[row] = min(n, 512);
    if (n <= 512) {
        dst[t] = (t < n ? t : -1);
        dst[t + 256] = (t + 256 < n ? t + 256 : -1);
        return;
    }
    const float* src = scores + static_cast<size_t>(blockIdx.x) * stride;
    auto to_u32 = [](float s) -> unsigned { return (s > 0.0f) ? __float_as_uint(s) : 0u; };
    __shared__ unsigned hist[256], gt[256], eq[256], w[8], prefix, remain, base, skip;
    unsigned small[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int g = t + 256 * j;
        small[j] = (g < n) ? to_u32(src[g]) : 0u;
    }
    if (!t) { prefix = 0u; remain = 512u; base = 0u; skip = 0u; }
    __syncthreads();
    auto scan = [&](unsigned x) {
        unsigned y = x;
        #pragma unroll
        for (int s = 1; s <= 16; s *= 2) {
            const unsigned v = __shfl_up_sync(0xffffffffu, y, s);
            if (lane >= s) y += v;
        }
        if (lane == 31) w[wid] = y;
        __syncthreads();
        unsigned out = y - x;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i < wid) out += w[i];
        __syncthreads();
        return out;
    };
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int sh = 24 - pass * 8;
        const unsigned pref = prefix, need = remain, mask = pass ? (0xffffffffu << (32 - 8 * pass)) : 0u;
        hist[t] = 0u;
        __syncthreads();
        auto vote = [&](unsigned x) {
            if ((x & mask) == pref) atomicAdd(&hist[(x >> sh) & 255u], 1u);
        };
        #pragma unroll
        for (int j = 0; j < 32; ++j) if (t + 256 * j < n) vote(small[j]);
        for (int g = 8192 + t; g < n; g += 256) vote(to_u32(src[g]));
        __syncthreads();
        const unsigned count = hist[255 - t], prior = scan(count);
        if (prior < need && prior + count >= need) {
            prefix = pref | (static_cast<unsigned>(255 - t) << sh);
            remain = need - prior;
        }
        __syncthreads();
    }
    const unsigned threshold = prefix, budget = remain;
    for (int start = 0; start < n; start += 8192) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int g = start + 256 * j + t;
            const unsigned x = !start ? small[j] : (g < n ? to_u32(src[g]) : 0u);
            const unsigned a = __ballot_sync(0xffffffffu, g < n && x > threshold);
            const unsigned b = __ballot_sync(0xffffffffu, g < n && x == threshold);
            if (!lane) { gt[j * 8 + wid] = a; eq[j * 8 + wid] = b; }
        }
        __syncthreads();
        unsigned ties = eq[t];
        const unsigned nt = __popc(ties);
        const unsigned before = skip + scan(nt);
        unsigned bits = gt[t];
        const int take = min(int(nt), max(0, int(budget) - int(before)));
        for (int i = 0; i < take; ++i) { bits |= ties & -ties; ties &= ties - 1; }
        const unsigned num = __popc(bits), p0 = base + scan(num);
        __syncthreads();
        if (t == 255) { skip = before + nt; base = p0 + num; }
        unsigned p = p0;
        while (bits) {
            dst[p++] = start + t * 32 + __ffs(bits) - 1;
            bits &= bits - 1;
        }
        __syncthreads();
    }
}


// Fast 0-merge adapter from Block-16 Top-512 sel_groups -> Block-16 Union16 layout (U <= 512, um = 0xFFFF, loc_mask = 0xFF)!
// Grid: (n_pf_blk16), Block: 256.
__global__ void q4_qsa_blk16_to_union16_k(
    const int32_t* __restrict__ sel_groups, // [n_pf_blk16, 512]
    const int32_t* __restrict__ n_sel_arr,  // [n_pf_blk16]
    int32_t* __restrict__ pf_ugroups,       // [n_pf_blk16, 8192]
    uint16_t* __restrict__ pf_umasks,       // [n_pf_blk16, 8192]
    int32_t* __restrict__ pf_ulen,          // [n_pf_blk16]
    uint8_t* __restrict__ pf_loc_mask,      // [M]
    int M
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int t0  = blk * 16;
    if (t0 >= M) return;
    const int n_sel = n_sel_arr[blk];
    const int32_t* src = sel_groups + static_cast<int64_t>(blk) * Q4Plan::QSA_GROUP_BUDGET;
    int32_t*  dst_g = pf_ugroups + static_cast<int64_t>(blk) * 8192;
    uint16_t* dst_m = pf_umasks  + static_cast<int64_t>(blk) * 8192;
    for (int i = tid; i < n_sel; i += 256) {
        dst_g[i] = src[i];
        dst_m[i] = 0xFFFFu;
    }
    if (tid == 0) pf_ulen[blk] = n_sel;
    if (tid < 16 && (t0 + tid) < M) pf_loc_mask[t0 + tid] = 0xFFu;
}

// Fast 0-merge adapter from Block-8 Top-512 sel_groups -> Block-8 Union layout (U <= 512, um = 0xFF, loc_mask = 0xFF)!
// Grid: (n_pf_blk), Block: 256.
__global__ void q4_qsa_blk8_to_union_k(
    const int32_t* __restrict__ sel_groups, // [n_pf_blk, 512]
    const int32_t* __restrict__ n_sel_arr,  // [n_pf_blk]
    int32_t* __restrict__ pf_ugroups,       // [n_pf_blk, 4096]
    uint8_t* __restrict__ pf_umasks,        // [n_pf_blk, 4096]
    int32_t* __restrict__ pf_ulen,          // [n_pf_blk]
    uint8_t* __restrict__ pf_loc_mask,      // [M]
    int M
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int t0  = blk * 8;
    if (t0 >= M) return;
    const int n_sel = n_sel_arr[blk];
    const int32_t* src = sel_groups + static_cast<int64_t>(blk) * Q4Plan::QSA_GROUP_BUDGET;
    int32_t* dst_g = pf_ugroups + static_cast<int64_t>(blk) * 4096;
    uint8_t* dst_m = pf_umasks  + static_cast<int64_t>(blk) * 4096;
    for (int i = tid; i < n_sel; i += 256) {
        dst_g[i] = src[i];
        dst_m[i] = 0xFFu;
    }
    if (tid == 0) pf_ulen[blk] = n_sel;
    if (tid < 8 && (t0 + tid) < M) pf_loc_mask[t0 + tid] = 0xFFu;
}

// Wave A.2: Pair two adjacent Block-8 QSA selections into Block-16 Union16 (2x KV SMEM reuse, 100% identical attended keys!)
// Grid: ((M + 15) / 16), Block: 256.
__global__ void q4_qsa_blk8x2_to_union16_k(
    const int32_t* __restrict__ sel_groups, // [n_pf_blk8, 512]
    const int32_t* __restrict__ n_sel_arr,  // [n_pf_blk8]
    const int32_t* __restrict__ d_pos_base,
    int32_t* __restrict__ pf_ugroups,       // [n_pf_blk16, 8192]
    uint16_t* __restrict__ pf_umasks,       // [n_pf_blk16, 8192]
    int32_t* __restrict__ pf_ulen,          // [n_pf_blk16]
    uint8_t* __restrict__ pf_loc_mask,      // [M]
    int M, int n_pf_blk8
) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int t0_b = blk * 16;
    if (t0_b >= M) return;

    const int b0 = blk * 2;
    const int b1 = blk * 2 + 1;
    const int n0 = (b0 < n_pf_blk8) ? min(Q4Plan::QSA_GROUP_BUDGET, max(0, n_sel_arr[b0])) : 0;
    const int n1 = (b1 < n_pf_blk8) ? min(Q4Plan::QSA_GROUP_BUDGET, max(0, n_sel_arr[b1])) : 0;
    const int g0_blk = ((*d_pos_base) + t0_b) >> 2;

    __shared__ int32_t  s_g0[Q4Plan::QSA_GROUP_BUDGET];
    __shared__ int32_t  s_g1[Q4Plan::QSA_GROUP_BUDGET];
    __shared__ uint32_t s_ulen;
    __shared__ uint32_t s_b1_loc;

    if (tid == 0) { s_ulen = 0u; s_b1_loc = 0xFCu; }
    for (int i = tid; i < n0; i += 256) s_g0[i] = sel_groups[static_cast<int64_t>(b0) * Q4Plan::QSA_GROUP_BUDGET + i];
    for (int i = tid; i < n1; i += 256) s_g1[i] = sel_groups[static_cast<int64_t>(b1) * Q4Plan::QSA_GROUP_BUDGET + i];
    __syncthreads();

    int32_t*  dst_g = pf_ugroups + static_cast<int64_t>(blk) * 8192;
    uint16_t* dst_m = pf_umasks  + static_cast<int64_t>(blk) * 8192;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < n0; base += 256) {
        const int i = base + tid;
        bool emit = false;
        int32_t g = 0;
        uint16_t msk = 0x00FFu;
        if (i < n0) {
            g = s_g0[i];
            if (g < g0_blk) {
                emit = true;
                for (int j = 0; j < n1; ++j) {
                    if (s_g1[j] == g) { msk = 0xFFFFu; break; }
                }
            }
        }
        const uint32_t bm = __ballot_sync(0xffffffffu, emit);
        const uint32_t wc = static_cast<uint32_t>(__popc(bm));
        uint32_t wb = 0u;
        if (lane == 0 && wc > 0u) wb = atomicAdd(&s_ulen, wc);
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (emit) {
            const uint32_t pos = wb + static_cast<uint32_t>(__popc(bm & lane_mask));
            dst_g[pos] = g;
            dst_m[pos] = msk;
        }
    }

    for (int base = 0; base < n1; base += 256) {
        const int i = base + tid;
        bool emit = false;
        int32_t g = 0;
        if (i < n1) {
            g = s_g1[i];
            if (g >= g0_blk) {
                const int gd = g - g0_blk;
                if (gd >= 0 && gd < 8) atomicOr(&s_b1_loc, 1u << gd);
            } else {
                bool in0 = false;
                for (int j = 0; j < n0; ++j) {
                    if (s_g0[j] == g) { in0 = true; break; }
                }
                if (!in0) emit = true;
            }
        }
        const uint32_t bm = __ballot_sync(0xffffffffu, emit);
        const uint32_t wc = static_cast<uint32_t>(__popc(bm));
        uint32_t wb = 0u;
        if (lane == 0 && wc > 0u) wb = atomicAdd(&s_ulen, wc);
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (emit) {
            const uint32_t pos = wb + static_cast<uint32_t>(__popc(bm & lane_mask));
            dst_g[pos] = g;
            dst_m[pos] = 0xFF00u;
        }
    }
    __syncthreads();

    if (tid == 0) pf_ulen[blk] = static_cast<int32_t>(s_ulen);
    if (tid < 16 && (t0_b + tid) < M) {
        pf_loc_mask[t0_b + tid] = (tid < 8) ? 0xFFu : static_cast<uint8_t>(s_b1_loc & 0xFFu);
    }
}

// 48-CTA 1-Read Exact Radix Top-512 Stage 1: Find threshold bin b0 from L2-resident d_hist256 [M_batch, 256] (< 2 us!)
// Grid: (M_batch), Block: 256.
__global__ void q4_qsa_radix_find_b0_k(
    const uint32_t* __restrict__ d_hist256,   // [M_batch, 256]
    int32_t* __restrict__ d_b0,               // [M_batch]: -2=small(<=512), -1=nz<=512, 0..255=bin
    uint32_t* __restrict__ d_cnts,            // [M_batch, 2] = {gt_cnt, eq_cnt}
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int blk_step = 1
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= M_batch) return;
    __shared__ uint32_t sh[256];
    sh[tid] = d_hist256[t * 256 + tid];
    __syncthreads();
    if (tid == 0) {
        const int pos_base = *d_pos_base;
        const int tg = t_off + t;
        const int cg = (blk_step > 1)
            ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
            : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);
        d_cnts[t * 2 + 0] = 0u;
        d_cnts[t * 2 + 1] = 0u;
        if (cg <= Q4Plan::QSA_GROUP_BUDGET) {
            d_b0[t] = -2;
            return;
        }
        uint32_t cum = 0u;
        int chosen = -1;
        for (int b = 255; b >= 0; --b) {
            cum += sh[b];
            if (cum >= Q4Plan::QSA_GROUP_BUDGET) { chosen = b; break; }
        }
        d_b0[t] = chosen;
    }
}

// 48-CTA 1-Read Exact Radix Top-512 Stage 2: Scan scores ONCE across 48 CTAs -> compact >b0 and ==b0!
// Grid: dim3(n_sp, M_batch), Block: 256.
__global__ void q4_qsa_radix_collect_k(
    const float* __restrict__ scores,         // [M_batch, scores_stride]
    const int32_t* __restrict__ d_b0,         // [M_batch]
    uint32_t* __restrict__ d_cnts,            // [M_batch, 2] = {gt_cnt, eq_cnt}
    int32_t* __restrict__ d_cand_gt,          // [M_batch, 512]
    uint64_t* __restrict__ d_cand_eq,         // [M_batch, ENG_QSA_EQ_CAP]: pack (uint64(u) << 32) | uint32(g)
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int n_sp, int blk_step = 1
) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= M_batch) return;
    const int b0 = d_b0[t];
    if (b0 == -2) return;

    const int pos_base = *d_pos_base;
    const int tg = t_off + t;
    const int cg = (blk_step > 1)
        ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
        : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);

    const int chunk = (cg + n_sp - 1) / n_sp;
    const int g0 = sp * chunk;
    const int g1 = min(cg, g0 + chunk);
    if (g0 >= g1) return;

    const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
    int32_t*  dst_gt = d_cand_gt + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    uint64_t* dst_eq = d_cand_eq + static_cast<int64_t>(t) * ENG_QSA_EQ_CAP;

    for (int g = g0 + tid; g < g1; g += 256) {
        const float sc = srow[g];
        if (sc > 0.0f) {
            const uint32_t u = __float_as_uint(sc);
            const int bin = q4_qsa_hist_bin(u);
            if (bin > b0) {
                const uint32_t pos = atomicAdd(&d_cnts[t * 2 + 0], 1u);
                if (pos < Q4Plan::QSA_GROUP_BUDGET) dst_gt[pos] = g;
            } else if (bin == b0) {
                const uint32_t pos = atomicAdd(&d_cnts[t * 2 + 1], 1u);
                if (pos < ENG_QSA_EQ_CAP) dst_eq[pos] = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(g);
            }
        }
    }
}

// 48-CTA 1-Read Exact Radix Top-512 Stage 3: Exact SMEM tie selection + 512-elem Bitonic Ascending Sort!
// Grid: (M_batch), Block: 256. 100% deterministic ascending output + lowest-index tie-breaking!
__global__ void q4_qsa_radix_finalize_k(
    const float* __restrict__ scores,         // [M_batch, scores_stride] (only touched on b0==-1 or eq overflow!)
    const int32_t* __restrict__ d_b0,         // [M_batch]
    const uint32_t* __restrict__ d_cnts,      // [M_batch, 2]
    const int32_t* __restrict__ d_cand_gt,    // [M_batch, 512]
    const uint64_t* __restrict__ d_cand_eq,   // [M_batch, ENG_QSA_EQ_CAP]
    int32_t* __restrict__ sel_groups,         // [M_tot, 512]
    int32_t* __restrict__ n_sel_out,          // [M_tot]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int blk_step = 1
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= M_batch) return;

    const int tg = t_off + t;
    const int pos_base = *d_pos_base;
    const int cg = (blk_step > 1)
        ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
        : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);
    int32_t* dst = sel_groups + static_cast<int64_t>(tg) * Q4Plan::QSA_GROUP_BUDGET;

    const int b0 = d_b0[t];
    if (b0 == -2 || cg <= Q4Plan::QSA_GROUP_BUDGET) {
        for (int i = tid; i < Q4Plan::QSA_GROUP_BUDGET; i += 256) dst[i] = (i < cg) ? i : -1;
        if (tid == 0) n_sel_out[tg] = cg;
        return;
    }

    __shared__ int32_t  s_out[512];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_wpos;

    const uint32_t gt_cnt = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), d_cnts[t * 2 + 0]);
    const uint32_t eq_cnt = d_cnts[t * 2 + 1];
    const int32_t*  c_gt = d_cand_gt + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    const uint64_t* c_eq = d_cand_eq + static_cast<int64_t>(t) * ENG_QSA_EQ_CAP;

    if (b0 == -1) {
        // <= 512 non-zero scores total: take all non-zeros + fill remainder with lowest-index zeros!
        for (int i = tid; i < static_cast<int>(gt_cnt); i += 256) s_out[i] = c_gt[i];
        if (tid == 0) s_wpos = gt_cnt;
        __syncthreads();
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        const int wid = tid >> 5, lane = tid & 31;
        const uint32_t lane_mask = (1u << lane) - 1u;
        __shared__ uint16_t s_wz[8];
        for (int g0 = 0; g0 < cg && s_wpos < Q4Plan::QSA_GROUP_BUDGET; g0 += 256) {
            const int g = g0 + tid;
            const bool is_z = (g < cg) && (srow[g] <= 0.0f);
            const uint32_t mz = __ballot_sync(0xffffffffu, is_z);
            if (lane == 0) s_wz[wid] = static_cast<uint16_t>(__popc(mz));
            __syncthreads();
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_wz[w];
            const uint32_t wp = s_wpos + pre + static_cast<uint32_t>(__popc(mz & lane_mask));
            if (is_z && wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += s_wz[w];
                s_wpos = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), s_wpos + tot);
            }
            __syncthreads();
        }
    } else if (eq_cnt <= ENG_QSA_EQ_CAP) {
        // Fast path (99.999%): all gt_cnt (<512) + exact top (512 - gt_cnt) from c_eq[0..eq_cnt-1]!
        for (int i = tid; i < static_cast<int>(gt_cnt); i += 256) s_out[i] = c_gt[i];
        const uint32_t rem0 = Q4Plan::QSA_GROUP_BUDGET - gt_cnt;
        if (rem0 > 0u) {
            if (tid == 0) { s_prefix = 0u; s_need = rem0; s_wpos = gt_cnt; }
            __syncthreads();
            // 4-pass 8-bit MSB radix over <= 8192 uint32_t u keys (positive floats!)
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
                const uint32_t cur_pref = s_prefix;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < eq_cnt; i += 256) {
                    const uint32_t u = static_cast<uint32_t>(c_eq[i] >> 32);
                    if ((u & mask_hi) == cur_pref) atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t rem = s_need;
                    uint32_t chosen = 0u;
                    for (int b = 255; b >= 0; --b) {
                        uint32_t c = s_hist[b];
                        if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                        rem -= c;
                    }
                    s_prefix = cur_pref | (chosen << shift);
                    s_need = rem;
                }
                __syncthreads();
            }
            const uint32_t u_thr = s_prefix;
            // Collect all strictly > u_thr from c_eq
            for (uint32_t i = tid; i < eq_cnt; i += 256) {
                const uint64_t kv = c_eq[i];
                if (static_cast<uint32_t>(kv >> 32) > u_thr) {
                    const uint32_t wp = atomicAdd(&s_wpos, 1u);
                    if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = static_cast<int32_t>(kv & 0xFFFFFFFFu);
                }
            }
            __syncthreads();
            // Exact lowest-index tie-break for u == u_thr (3-pass 8-bit radix ascending on g!)
            const uint32_t eq_need = (s_wpos < Q4Plan::QSA_GROUP_BUDGET) ? (Q4Plan::QSA_GROUP_BUDGET - s_wpos) : 0u;
            if (eq_need > 0u) {
                if (tid == 0) { s_prefix = 0u; s_need = eq_need; }
                __syncthreads();
                #pragma unroll
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - pass * 8;
                    const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (24 - pass * 8));
                    const uint32_t cur_pref = s_prefix;
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t i = tid; i < eq_cnt; i += 256) {
                        const uint64_t kv = c_eq[i];
                        if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                            const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                            if ((g & mask_hi) == cur_pref) atomicAdd(&s_hist[(g >> shift) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t rem = s_need;
                        uint32_t chosen = 0u;
                        for (int b = 0; b < 256; ++b) {
                            uint32_t c = s_hist[b];
                            if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                            rem -= c;
                        }
                        s_prefix = cur_pref | (chosen << shift);
                        s_need = rem;
                    }
                    __syncthreads();
                }
                const uint32_t g_thr = s_prefix;
                for (uint32_t i = tid; i < eq_cnt; i += 256) {
                    const uint64_t kv = c_eq[i];
                    if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                        const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                        if (g <= g_thr) {
                            const uint32_t wp = atomicAdd(&s_wpos, 1u);
                            if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = static_cast<int32_t>(g);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Rare overflow fallback (eq_cnt > 8192): exact 4-pass MSB radix directly on scores[t, 0..cg-1] (skipping u==0)!
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        if (tid == 0) { s_prefix = 0u; s_need = Q4Plan::QSA_GROUP_BUDGET; s_wpos = 0u; }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
            const uint32_t cur_pref = s_prefix;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int g = tid; g < cg; g += 256) {
                const float sc = srow[g];
                const uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
                if ((u & mask_hi) == cur_pref) atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t rem = s_need;
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = s_hist[b];
                    if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                    rem -= c;
                }
                s_prefix = cur_pref | (chosen << shift);
                s_need = rem;
            }
            __syncthreads();
        }
        const uint32_t u_thr = s_prefix;
        for (int g = tid; g < cg; g += 256) {
            const float sc = srow[g];
            const uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            if (u > u_thr) {
                const uint32_t wp = atomicAdd(&s_wpos, 1u);
                if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            }
        }
        __syncthreads();
        const int wid = tid >> 5, lane = tid & 31;
        const uint32_t lane_mask = (1u << lane) - 1u;
        __shared__ uint16_t s_we[8];
        for (int g0 = 0; g0 < cg && s_wpos < Q4Plan::QSA_GROUP_BUDGET; g0 += 256) {
            const int g = g0 + tid;
            bool is_e = false;
            if (g < cg) {
                const float sc = srow[g];
                is_e = (((sc > 0.0f) ? __float_as_uint(sc) : 0u) == u_thr);
            }
            const uint32_t me = __ballot_sync(0xffffffffu, is_e);
            if (lane == 0) s_we[wid] = static_cast<uint16_t>(__popc(me));
            __syncthreads();
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_we[w];
            const uint32_t wp = s_wpos + pre + static_cast<uint32_t>(__popc(me & lane_mask));
            if (is_e && wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += s_we[w];
                s_wpos = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), s_wpos + tot);
            }
            __syncthreads();
        }
    }

    // 512-element parallel Bitonic Sort into exact ascending order (< 1.5 us)!
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + p * 256;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t a = s_out[i], b = s_out[ixj];
                    if (asc ? (a > b) : (a < b)) { s_out[i] = b; s_out[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    dst[tid]       = s_out[tid];
    dst[tid + 256] = s_out[tid + 256];
    if (tid == 0) n_sel_out[tg] = Q4Plan::QSA_GROUP_BUDGET;
}

#include "w12_dec_select.cuh"

// Parallel M-CTA x 256-Thread Exact SMEM Union Deduplication for Decode (M <= 24):
// Replaces serial 1-warp merge (310 us/L -> ~4 us/L = 75x faster, -3.05 ms/step across 10 layers!).
// Grid: (M), Block: 256, Dynamic SMEM: M * 512 * sizeof(int32_t) (24 KB @ M=12, 48 KB @ M=24).
// Note: d_union_len[0] is pre-zeroed by q4_qsa_zero_hist_k!
__global__ void q4_qsa_union_merge_k(
    const int32_t* __restrict__ sel_groups,   // [M, 512] sorted ascending
    const int32_t* __restrict__ n_sel_arr,    // [M]
    const int32_t* __restrict__ d_pos_base,
    int32_t* __restrict__ d_union_groups,     // [M * 512]
    uint64_t* __restrict__ d_union_masks,     // [M * 512] (64-bit for M <= 64 Hyper-Warp!)
    int32_t* __restrict__ d_union_len,        // [1] (pre-zeroed!)
    uint32_t* __restrict__ d_local_sel_mask,  // [M]: bit k set if g0_base + k is in sel_groups[t] (up to 128 local toks!)
    int M
) {
    const int t    = blockIdx.x; // 0..M-1
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (t >= M) return;

    extern __shared__ int32_t s_sel[]; // [M * 512] int32_t (<=96 KB @ M<=48; falls back to L2-hot sel_groups for M>48 -> exact up to 1M+ ctx!)
    __shared__ int32_t  s_nsel[ENG_MAX_SPEC_M];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wloc[8];
    __shared__ uint32_t s_base;

    const bool use_smem = (M <= 48);
    if (tid < M) s_nsel[tid] = n_sel_arr[tid];
    if (use_smem) {
        const int tot_el = M * Q4Plan::QSA_GROUP_BUDGET;
        for (int idx = tid; idx < tot_el; idx += 256) {
            s_sel[idx] = sel_groups[idx];
        }
    }
    __syncthreads();

    const int32_t* all_sel = use_smem ? s_sel : sel_groups;
    const int g0_base = (*d_pos_base) >> 2;
    const int my_n    = s_nsel[t];
    const int32_t* my_row = all_sel + t * Q4Plan::QSA_GROUP_BUDGET;

    auto has_group = [&](int tt, int32_t g) -> bool {
        const int n = s_nsel[tt];
        const int32_t* row = all_sel + tt * Q4Plan::QSA_GROUP_BUDGET;
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (row[mid] < g) lo = mid + 1;
            else hi = mid;
        }
        return (lo < n && row[lo] == g);
    };

    uint32_t loc_bits = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i = p * 256 + tid;
        bool emit = false;
        int32_t g = 0;
        uint64_t msk = 0ULL;
        if (i < my_n) {
            const int32_t gu = my_row[i];
            g = gu;
            if (g >= g0_base) {
                const int diff = g - g0_base;
                if (diff < 32) loc_bits |= (1u << diff);
            } else {
                bool dup = false;
                for (int tt = 0; tt < t; ++tt) {
                    if (has_group(tt, gu)) { dup = true; break; }
                }
                if (!dup) {
                    emit = true;
                    msk = 1ULL << t;
                    for (int tt = t + 1; tt < M; ++tt) {
                        if (has_group(tt, gu)) msk |= (1ULL << tt);
                    }
                }
            }
        }
        const uint32_t bm = __ballot_sync(0xffffffffu, emit);
        if (lane == 0) s_wcnt[wid] = static_cast<uint32_t>(__popc(bm));
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wcnt[w];
            s_base = (tot > 0u) ? static_cast<uint32_t>(atomicAdd(d_union_len, static_cast<int32_t>(tot))) : 0u;
        }
        __syncthreads();
        if (emit) {
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_wcnt[w];
            const uint32_t pos = s_base + pre + static_cast<uint32_t>(__popc(bm & lane_mask));
            d_union_groups[pos] = g;
            d_union_masks[pos]  = msk;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) loc_bits |= __shfl_xor_sync(0xffffffffu, loc_bits, o);
    if (lane == 0) s_wloc[wid] = loc_bits;
    __syncthreads();
    if (tid == 0) {
        uint32_t lm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) lm |= s_wloc[w];
        d_local_sel_mask[t] = lm;
    }
}

// Stage 3B: 100% Bit-Exact Union-Deduplicated Blackwell FP16 TC QSA Sparse Decode Attention (M <= 64)!
// Reads each unique union KV group ONCE across all M tokens via cp.async.cg + mma.m16n8k16 (-0.75 ms/step!).
// Grid: dim3(n_splits=24, HKV=2, (M+15)/16) saturating all 48 SMs! Block: 256 (8 warps = 8 Q heads/KV head).

// ldmatrix.x2.trans equivalent on the two packed halves, one 8x8 per call.
template<typename Pair>
__device__ __forceinline__ uint32_t w4_pt(Pair p, int lane) {
    static_assert(sizeof(Pair)==4);
    uint32_t u;
    memcpy(&u,&p,4);
    const int src=((lane&3)<<3) | (lane>>3);
    uint32_t a=__shfl_sync(0xffffffffu,u,src);
    uint32_t b=__shfl_sync(0xffffffffu,u,src+4);
    return __byte_perm(a,b,(lane&4) ? 0x7632u : 0x5410u);
}
template <int ZT>
__global__ void __launch_bounds__(256, 1)
q4_attn_qsa_union_fp8_tc_splitk_k(
    const __nv_bfloat16* __restrict__ q,            // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,      // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,      // [max_ctx, 2, 256]
    const int32_t* __restrict__ d_union_groups,     // [U]
    const uint64_t* __restrict__ d_union_masks,     // [U]
    const int32_t* __restrict__ d_union_len,        // [1]
    const uint32_t* __restrict__ d_local_sel_mask,  // [M]
    float* __restrict__ part_o,                     // [M, 16, n_splits, 256]
    float* __restrict__ part_m,                     // [M, 16, n_splits]
    float* __restrict__ part_l,                     // [M, 16, n_splits]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,       // nullable [M]
    const uint64_t* __restrict__ d_tree_anc_mask,   // nullable [M]
    int M, int n_splits, int max_ctx, int HQ = 16, int HKV = 2,
    int hq_off = 0, int hkv_off = 0
) {
    const int sp    = blockIdx.x;
    const int kvg   = blockIdx.y; // 0..num_kvg-1
    const int m_off = blockIdx.z * (ZT * 8);
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2, t4 = lane & 3;
    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h        = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;

    const int pos_base  = *d_pos_base;
    const int g0_base   = pos_base >> 2;
    const int total_len = min(pos_base + M, max_ctx);
    const int U         = d_union_len[0];
    const int n_u_tiles = (U + 3) >> 2; // 4 groups = 16 KV tokens/tile!
    const int t_chunk   = (n_u_tiles + n_splits - 1) / n_splits;
    const int sp_t0     = sp * t_chunk;
    const int sp_t1     = min(n_u_tiles, sp_t0 + t_chunk);
    const int n_main_tiles = max(0, sp_t1 - sp_t0);

    const int loc_p0      = g0_base * 4;
    const int loc_tot     = max(0, total_len - loc_p0);
    const int n_loc_tiles = (sp == 0 && loc_tot > 0) ? ((loc_tot + 15) >> 4) : 0;
    const int n_tot_tiles = n_main_tiles + n_loc_tiles;

    if (n_tot_tiles <= 0) {
        if (active_warp) {
            const int t_end = min(M, m_off + ZT * 8);
            for (int t = m_off; t < t_end; ++t) {
                const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                po4[lane]      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;
    constexpr int REG_Q_ZT     = (ZT <= 2) ? ZT : 1;
    constexpr int REG_Q0_D     = (ZT == 3) ? 9 : 16;

    extern __shared__ uint32_t s_dyn[];
    uint2* s_Q12   = reinterpret_cast<uint2*>(s_dyn);
    uint2* s_Q0_hi = s_Q12 + 8192;

    __shared__ alignas(16) uint4    s_raw[2][16][16];  // 8,192 B
    __shared__ alignas(16) uint4    s_KV[16][32];      // 8,192 B
    __shared__ alignas(16) __half2  s_P[8][16][4];     // 2,048 B
    __shared__ alignas(16) float    s_ML[8][ZT][4][4]; // 512/1024/1536 B
    __shared__ alignas(16) uint64_t s_amask[ENG_MAX_TREE_M];
    __shared__ alignas(16) int32_t  s_dep[ENG_MAX_TREE_M];
    __shared__ alignas(16) uint32_t s_loc_sel[ENG_MAX_TREE_M];
    __shared__ alignas(16) int32_t  s_cfg[12];

    if (tid < ENG_MAX_TREE_M) {
        const uint64_t lin_mask = (tid >= 63) ? ~0ULL : ((1ULL << (tid + 1)) - 1ULL);
        s_amask[tid]   = (tid < M) ? (d_tree_anc_mask ? d_tree_anc_mask[tid] : lin_mask) : 0ULL;
        s_dep[tid]     = (tid < M) ? (d_tree_depth ? d_tree_depth[tid] : tid) : 0;
        s_loc_sel[tid] = (tid < M) ? d_local_sel_mask[tid] : 0u;
    }
    if constexpr (ZT == 3) {
        if (tid == 0) {
            s_cfg[0] = pos_base; s_cfg[1] = total_len; s_cfg[2] = U; s_cfg[3] = sp_t0;
            s_cfg[4] = n_main_tiles; s_cfg[5] = loc_p0; s_cfg[6] = n_tot_tiles; s_cfg[7] = kv_h;
            s_cfg[8] = h_start; s_cfg[9] = nh;
        }
    }
    __syncthreads();

    float o0[ZT][16], o1[ZT][16], o2[ZT][16], o3[ZT][16];
    #pragma unroll
    for (int zt = 0; zt < ZT; ++zt) {
        #pragma unroll
        for (int d = 0; d < 16; ++d) { o0[zt][d] = 0.0f; o1[zt][d] = 0.0f; o2[zt][d] = 0.0f; o3[zt][d] = 0.0f; }
    }
    if (gid == 0) {
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            s_ML[wid][zt][t4][0] = -1e30f; s_ML[wid][zt][t4][1] = 0.0f;
            s_ML[wid][zt][t4][2] = -1e30f; s_ML[wid][zt][t4][3] = 0.0f;
        }
    }

    uint32_t q_b[REG_Q_ZT][REG_Q0_D][2];
    #pragma unroll
    for (int zt = 0; zt < ZT; ++zt) {
        const int t_q = m_off + zt * 8 + gid;
        const __nv_bfloat16* qp = (active_warp && t_q < M) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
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
            if (zt < REG_Q_ZT && d < REG_Q0_D) {
                q_b[zt][d][0] = b_lo; q_b[zt][d][1] = b_hi;
            } else if constexpr (ZT == 3) {
                if (zt == 0) s_Q0_hi[((wid * (16 - REG_Q0_D) + (d - REG_Q0_D)) * 32) + lane] = make_uint2(b_lo, b_hi);
                else         s_Q12[(((wid * 2 + (zt - 1)) * 16 + d) * 32) + lane] = make_uint2(b_lo, b_hi);
            }
        }
    }

    auto issue_cp_u = [&](int slot, const __nv_fp8_e4m3* cache_ptr, int tk) {
        const int kv_s  = (ZT == 3) ? s_cfg[7] : kv_h;
        const int n_mt  = (ZT == 3) ? s_cfg[4] : n_main_tiles;
        const int U_s   = (ZT == 3) ? s_cfg[2] : U;
        const int st0_s = (ZT == 3) ? s_cfg[3] : sp_t0;
        const int lp0_s = (ZT == 3) ? s_cfg[5] : loc_p0;
        const int tl_s  = (ZT == 3) ? s_cfg[1] : total_len;
        const int r = threadIdx.x >> 4, c16 = threadIdx.x & 15;
        bool valid = false;
        int phys = 0;
        if (tk < n_mt) {
            const int ui = (st0_s + tk) * 4 + (r >> 2);
            if (ui < U_s) { valid = true; phys = d_union_groups[ui] * 4 + (r & 3); }
        } else {
            const int p = lp0_s + (tk - n_mt) * 16 + r;
            if (p < tl_s) { valid = true; phys = p; }
        }
        const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_s) * 256) : 0;
        eng_cp_async_cg_16(&s_raw[slot][r][c16], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c16, valid);
        eng_cp_async_commit();
    };

    auto unpack_raw_to_sKV = [&](int slot) {
        const int r = threadIdx.x >> 4, c16 = threadIdx.x & 15;
        const int c4_0 = (c16 * 2) ^ (r & 7);
        const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
        const uint4 raw = s_raw[slot][r][c16];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw.x, &hv[0]); eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
        s_KV[r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        eng_unpack4_fp8_h2_hw(raw.z, &hv[0]); eng_unpack4_fp8_h2_hw(raw.w, &hv[2]);
        s_KV[r][c4_1] = *reinterpret_cast<const uint4*>(&hv[0]);
    };

    issue_cp_u(0, k_cache, 0);
    issue_cp_u(1, v_cache, 0);

    const volatile int* vs_cfg = s_cfg;
    #pragma unroll 1
    for (int k = 0; k < ((ZT == 3) ? vs_cfg[6] : n_tot_tiles); ++k) {
        const int w_id = (ZT == 3) ? (threadIdx.x >> 5) : wid;
        const int ln   = (ZT == 3) ? (threadIdx.x & 31) : lane;
        const bool has_nxt = (k + 1 < ((ZT == 3) ? vs_cfg[6] : n_tot_tiles));

        eng_cp_async_wait<1>();
        __syncthreads();
        unpack_raw_to_sKV(0);
        __syncthreads();
        if (has_nxt) issue_cp_u(0, k_cache, k + 1);

        float s0[ZT], s1[ZT], s2[ZT], s3[ZT];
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

        uint32_t pb0[ZT], pb1[ZT];
        {
            const int g_id   = ln >> 2, t_4 = ln & 3;
            const int n_mt   = (ZT == 3) ? s_cfg[4] : n_main_tiles;
            const int pb_cfg = (ZT == 3) ? s_cfg[0] : pos_base;
            const int tl_cfg = (ZT == 3) ? s_cfg[1] : total_len;
            const bool is_u  = (k < n_mt);
            uint64_t m_lo = 0ULL, m_hi = 0ULL;
            int p_lo = 0, p_hi = 0;
            if (is_u) {
                const int U_s   = (ZT == 3) ? s_cfg[2] : U;
                const int st0_s = (ZT == 3) ? s_cfg[3] : sp_t0;
                const int u_lo  = (st0_s + k) * 4 + (g_id >> 2);
                const int u_hi  = (st0_s + k) * 4 + 2 + (g_id >> 2);
                m_lo = (u_lo < U_s) ? d_union_masks[u_lo] : 0ULL;
                m_hi = (u_hi < U_s) ? d_union_masks[u_hi] : 0ULL;
            } else {
                const int lp0_s = (ZT == 3) ? s_cfg[5] : loc_p0;
                p_lo = lp0_s + (k - n_mt) * 16 + g_id;
                p_hi = p_lo + 8;
            }
            auto loc_ok = [&](int q_i, int p) -> bool {
                if (q_i >= M || p >= tl_cfg) return false;
                int lpos;
                if (p < pb_cfg) {
                    lpos = p;
                } else {
                    const int j = p - pb_cfg;
                    if (((s_amask[q_i] >> j) & 1ULL) == 0ULL) return false;
                    lpos = pb_cfg + s_dep[j];
                }
                const int q_pos = pb_cfg + s_dep[q_i];
                const int q_comp_end = (q_pos + 1) & ~3;
                if (lpos >= q_comp_end) return true;
                const int gd = (lpos >> 2) - (pb_cfg >> 2);
                return (gd >= 0 && gd < 32) && (((s_loc_sel[q_i] >> gd) & 1u) != 0u);
            };
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                const int q0 = m_off + zt * 8 + t_4 * 2, q1 = q0 + 1;
                const bool ok0_lo = is_u ? (q0 < M && ((m_lo >> q0) & 1ULL) != 0ULL) : loc_ok(q0, p_lo);
                const bool ok1_lo = is_u ? (q1 < M && ((m_lo >> q1) & 1ULL) != 0ULL) : loc_ok(q1, p_lo);
                const bool ok0_hi = is_u ? (q0 < M && ((m_hi >> q0) & 1ULL) != 0ULL) : loc_ok(q0, p_hi);
                const bool ok1_hi = is_u ? (q1 < M && ((m_hi >> q1) & 1ULL) != 0ULL) : loc_ok(q1, p_hi);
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
                if constexpr (ZT == 2) {
                    pb0[zt] = w4_pt(__floats2half2_rn(p0_w,p1_w),ln);
                    pb1[zt] = w4_pt(__floats2half2_rn(p2_w,p3_w),ln);
                } else {
                s_P[w_id][g_id][t_4]     = __floats2half2_rn(p0_w, p1_w);
                s_P[w_id][g_id + 8][t_4] = __floats2half2_rn(p2_w, p3_w);
                __syncwarp();
                eng_ldmatrix_x2_trans(pb0[zt], pb1[zt], &s_P[w_id][ln & 15][0]);
                __syncwarp();
                }
            }
        }

        if (has_nxt) { eng_cp_async_wait<1>(); } else { eng_cp_async_wait<0>(); }
        __syncthreads();
        unpack_raw_to_sKV(1);
        __syncthreads();
        if (has_nxt) issue_cp_u(1, v_cache, k + 1);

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
    __syncthreads();

    {
        const int w_id  = (ZT == 3) ? (threadIdx.x >> 5) : wid;
        const int nh_ep = (ZT == 3) ? s_cfg[9] : nh;
        if (w_id < nh_ep) {
            const int ln    = (ZT == 3) ? (threadIdx.x & 31) : lane;
            const int g_id  = ln >> 2, t_4 = ln & 3;
            const int h_ep  = ((ZT == 3) ? s_cfg[8] : h_start) + w_id;
            const int sp_ep = blockIdx.x;
            float* s_out = reinterpret_cast<float*>(&s_KV[0][0]) + w_id * 256;
            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                const int t0 = m_off + zt * 8;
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

// V8: Exact BF16 KV Union-Deduplicated Blackwell TC QSA Sparse Decode Attention (M <= ENG_MAX_TREE_M = 64)!
// Reads each unique union BF16 KV group ONCE across all M tokens via cp.async.cg.16 + exact BF16 Q@K^T + 2-term Ozaki BF16 P@V!
// Single-pass GQA-across-M QSA Union BF16 TC Split-K (ZT=1: 8 rows/CTA, ZT=2: 16 rows/CTA in 1 KV pass across all 48 SMs!)
template <int ZT = 1>
__global__ void __launch_bounds__(256, (ZT == 1 ? 2 : 1))
q4_attn_qsa_union_bf16_tc_splitk_k(
    const __nv_bfloat16* __restrict__ q,            // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,      // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,      // [max_ctx, 2, 256]
    const int32_t* __restrict__ d_union_groups,     // [U]
    const uint64_t* __restrict__ d_union_masks,     // [U]
    const int32_t* __restrict__ d_union_len,        // [1]
    const uint32_t* __restrict__ d_local_sel_mask,  // [M]
    float* __restrict__ part_o,                     // [M, 16, n_splits, 256]
    float* __restrict__ part_m,                     // [M, 16, n_splits]
    float* __restrict__ part_l,                     // [M, 16, n_splits]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,       // nullable [M]
    const uint64_t* __restrict__ d_tree_anc_mask,   // nullable [M]
    int M, int n_splits, int max_ctx, int HQ = 16, int HKV = 2,
    int hq_off = 0, int hkv_off = 0
) {
    static_assert(ZT == 1 || ZT == 2, "ZT must be 1 or 2");
    extern __shared__ uint2 s_Q1_qsa[];

    const int sp    = blockIdx.x;
    const int kvg   = blockIdx.y; // 0..num_kvg-1
    const int m_off = blockIdx.z * (8 * ZT);
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2, t4 = lane & 3;
    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h        = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;

    const int pos_base  = *d_pos_base;
    const int g0_base   = pos_base >> 2;
    const int total_len = min(pos_base + M, max_ctx);
    const int U         = d_union_len[0];
    const int n_u_tiles = (U + 3) >> 2; // 4 groups = 16 KV tokens/tile!
    const int t_chunk   = (n_u_tiles + n_splits - 1) / n_splits;
    const int sp_t0     = sp * t_chunk;
    const int sp_t1     = min(n_u_tiles, sp_t0 + t_chunk);
    const int n_main_tiles = max(0, sp_t1 - sp_t0);

    const int loc_p0      = g0_base * 4;
    const int loc_tot     = max(0, total_len - loc_p0);
    const int n_loc_tiles = (sp == 0 && loc_tot > 0) ? ((loc_tot + 15) >> 4) : 0;
    const int n_tot_tiles = n_main_tiles + n_loc_tiles;

    if (n_tot_tiles <= 0) {
        if (active_warp) {
            const int t_end = min(M, m_off + 8 * ZT);
            for (int t = m_off; t < t_end; ++t) {
                const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
                po4[lane]      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;

    __shared__ alignas(16) uint4          s_KV[2][16][32];  // 16 KB XOR-swizzled BF16 ([0]=K, [1]=V)
    __shared__ alignas(16) __nv_bfloat162 s_P[2][8][16][4]; // 4 KB ([0]=P_hi, [1]=P_lo 2-term Ozaki BF16 split)
    __shared__ alignas(16) uint64_t       s_amask[ENG_MAX_TREE_M];
    __shared__ alignas(16) int32_t        s_dep[ENG_MAX_TREE_M];
    __shared__ alignas(16) uint32_t       s_loc_sel[ENG_MAX_TREE_M];

    if (tid < ENG_MAX_TREE_M) {
        const uint64_t lin_mask = (tid >= 63) ? ~0ULL : ((1ULL << (tid + 1)) - 1ULL);
        s_amask[tid]   = (tid < M) ? (d_tree_anc_mask ? d_tree_anc_mask[tid] : lin_mask) : 0ULL;
        s_dep[tid]     = (tid < M) ? (d_tree_depth ? d_tree_depth[tid] : tid) : 0;
        s_loc_sel[tid] = (tid < M) ? d_local_sel_mask[tid] : 0u;
    }
    __syncthreads();

    uint32_t q_b0[16][2];
    float o0[ZT][16], o1[ZT][16], o2[ZT][16], o3[ZT][16];
    float m_i0[ZT], l_i0[ZT], m_i1[ZT], l_i1[ZT];
    #pragma unroll
    for (int zt = 0; zt < ZT; ++zt) {
        m_i0[zt] = -1e30f; l_i0[zt] = 0.0f;
        m_i1[zt] = -1e30f; l_i1[zt] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[zt][d] = 0.0f; o1[zt][d] = 0.0f; o2[zt][d] = 0.0f; o3[zt][d] = 0.0f;
        }
    }
    {
        const int t_q0 = m_off + gid;
        const __nv_bfloat16* qp0 = (active_warp && t_q0 < M) ? (q + (static_cast<int64_t>(t_q0) * HQ + h) * 256) : nullptr;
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
            const int t_q1 = m_off + 8 + gid;
            const __nv_bfloat16* qp1 = (active_warp && t_q1 < M) ? (q + (static_cast<int64_t>(t_q1) * HQ + h) * 256) : nullptr;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint2 q1v = make_uint2(0u, 0u);
                if (qp1) {
                    q1v.x = *reinterpret_cast<const uint32_t*>(qp1 + d * 16 + t4 * 2);
                    q1v.y = *reinterpret_cast<const uint32_t*>(qp1 + d * 16 + 8 + t4 * 2);
                }
                s_Q1_qsa[((wid * 16 + d) * 32) + lane] = q1v;
            }
        }
    }

    const int n_q_sub = min(8 * ZT, max(0, M - m_off));
    const uint64_t sub_mask = ((n_q_sub >= 64) ? ~0ULL : ((1ULL << n_q_sub) - 1ULL)) << m_off;
    auto tile_has_active_q = [&](int tk) -> bool {
        if (tk >= n_tot_tiles) return false;
        if (tk >= n_main_tiles) return true;
        const int u0 = (sp_t0 + tk) * 4;
        uint64_t um = 0ULL;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (u0 + g < U) um |= d_union_masks[u0 + g];
        }
        return (um & sub_mask) != 0ULL;
    };
    auto next_active_tile = [&](int tk_from) -> int {
        if (M <= 8*ZT) return tk_from; // every emitted main group has a nonzero query mask
        int tk = tk_from;
        while (tk < n_main_tiles && !tile_has_active_q(tk)) ++tk;
        return tk;
    };

    auto issue_cp_bf16 = [&](int slot, const __nv_bfloat16* cache_ptr, int tk) {
        const int r = tid >> 4, c16 = tid & 15;
        bool valid = false;
        int phys = 0;
        if (tk < n_main_tiles) {
            const int ui = (sp_t0 + tk) * 4 + (r >> 2);
            if (ui < U) { valid = true; phys = d_union_groups[ui] * 4 + (r & 3); }
        } else {
            const int p = loc_p0 + (tk - n_main_tiles) * 16 + r;
            if (p < total_len) { valid = true; phys = p; }
        }
        const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_h) * 256) : 0;
        const uint4* src = reinterpret_cast<const uint4*>(cache_ptr + row_off);
        const int c32_0 = c16;
        const int c32_1 = c16 + 16;
        eng_cp_async_cg_16(&s_KV[slot][r][c32_0 ^ (r & 7)], src + c32_0, valid);
        eng_cp_async_cg_16(&s_KV[slot][r][c32_1 ^ (r & 7)], src + c32_1, valid);
        eng_cp_async_commit();
    };

    int k_cur = next_active_tile(0);
    if (k_cur < n_tot_tiles) {
        issue_cp_bf16(0, k_cache, k_cur);
        issue_cp_bf16(1, v_cache, k_cur);
    }

    #pragma unroll 1
    while (k_cur < n_tot_tiles) {
        const int k = k_cur;
        const int k_nxt = next_active_tile(k + 1);
        const bool has_nxt = (k_nxt < n_tot_tiles);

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
                    const uint2 q1v = s_Q1_qsa[((wid * 16 + d) * 32) + lane];
                    eng_mma_m16n8k16_f32_bf16(s0[1], s1[1], s2[1], s3[1], a0, a1, a2, a3, q1v.x, q1v.y);
                }
            }

            const bool is_u = (k < n_main_tiles);
            uint64_t m_lo = 0ULL, m_hi = 0ULL;
            int p_lo = 0, p_hi = 0;
            if (is_u) {
                const int u_lo = (sp_t0 + k) * 4 + (gid >> 2);
                const int u_hi = (sp_t0 + k) * 4 + 2 + (gid >> 2);
                m_lo = (u_lo < U) ? d_union_masks[u_lo] : 0ULL;
                m_hi = (u_hi < U) ? d_union_masks[u_hi] : 0ULL;
            } else {
                p_lo = loc_p0 + (k - n_main_tiles) * 16 + gid;
                p_hi = p_lo + 8;
            }
            auto loc_ok = [&](int q_i, int p) -> bool {
                if (q_i >= M || p >= total_len) return false;
                int lpos;
                if (p < pos_base) {
                    lpos = p;
                } else {
                    const int j = p - pos_base;
                    if (j >= 64 || ((s_amask[q_i] >> j) & 1ULL) == 0ULL) return false;
                    lpos = pos_base + s_dep[j];
                }
                const int q_pos = pos_base + s_dep[q_i];
                const int q_comp_end = (q_pos + 1) & ~3;
                if (lpos >= q_comp_end) return true;
                const int gd = (lpos >> 2) - g0_base;
                return (gd >= 0 && gd < 32) && (((s_loc_sel[q_i] >> gd) & 1u) != 0u);
            };

            #pragma unroll
            for (int zt = 0; zt < ZT; ++zt) {
                s0[zt] *= SCALE_LOG2; s1[zt] *= SCALE_LOG2; s2[zt] *= SCALE_LOG2; s3[zt] *= SCALE_LOG2;
                const int q0 = m_off + zt * 8 + t4 * 2, q1 = q0 + 1;
                const bool ok0_lo = is_u ? (q0 < M && q0 < 64 && ((m_lo >> q0) & 1ULL) != 0ULL) : loc_ok(q0, p_lo);
                const bool ok1_lo = is_u ? (q1 < M && q1 < 64 && ((m_lo >> q1) & 1ULL) != 0ULL) : loc_ok(q1, p_lo);
                const bool ok0_hi = is_u ? (q0 < M && q0 < 64 && ((m_hi >> q0) & 1ULL) != 0ULL) : loc_ok(q0, p_hi);
                const bool ok1_hi = is_u ? (q1 < M && q1 < 64 && ((m_hi >> q1) & 1ULL) != 0ULL) : loc_ok(q1, p_hi);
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
                if constexpr (ZT == 2) {
                    pb0_hi[zt] = w4_pt(p01_hi,lane);
                    pb1_hi[zt] = w4_pt(p23_hi,lane);
                    pb0_lo[zt] = w4_pt(__floats2bfloat162_rn(p0-f01_hi.x,p1-f01_hi.y),lane);
                    pb1_lo[zt] = w4_pt(__floats2bfloat162_rn(p2-f23_hi.x,p3-f23_hi.y),lane);
                } else {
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
        }

        eng_cp_async_wait<0>();
        __syncthreads();
        if (has_nxt) issue_cp_bf16(0, k_cache, k_nxt);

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
        if (has_nxt) issue_cp_bf16(1, v_cache, k_nxt);
        k_cur = k_nxt;
    }

    if (active_warp) {
        float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
        #pragma unroll
        for (int zt = 0; zt < ZT; ++zt) {
            const int t0 = m_off + zt * 8;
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

static inline void ensure_attn_qsa_bf16_mp2_attr() {
    static bool s_qsa_bf16_mp2_attr = false;
    if (!s_qsa_bf16_mp2_attr) {
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_attn_qsa_union_bf16_tc_splitk_k<2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(ENG_BF16_MP2_DYN_SMEM_BYTES)));
        s_qsa_bf16_mp2_attr = true;
    }
}

static inline void launch_attn_qsa_union_bf16_tc_splitk(
    const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
    const int32_t* d_ugroups, const uint64_t* d_umasks, const int32_t* d_ulen, const uint32_t* d_loc_sel,
    float* part_o, float* part_m, float* part_l,
    const int32_t* d_pos_base, const int32_t* t_dep, const uint64_t* t_msk,
    int M, int n_sp, int max_ctx, int HQ, int HKV, cudaStream_t stream,
    int hq_off = 0, int hkv_off = 0
) {
    if (M <= 8) {
        q4_attn_qsa_union_bf16_tc_splitk_k<1><<<dim3(n_sp, HKV, 1), 256, 0, stream>>>(
            q, kc, vc, d_ugroups, d_umasks, d_ulen, d_loc_sel,
            part_o, part_m, part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, HQ, HKV, hq_off, hkv_off);
    } else {
        ensure_attn_qsa_bf16_mp2_attr();
        q4_attn_qsa_union_bf16_tc_splitk_k<2><<<dim3(n_sp, HKV, (M + 15) / 16), 256, ENG_BF16_MP2_DYN_SMEM_BYTES, stream>>>(
            q, kc, vc, d_ugroups, d_umasks, d_ulen, d_loc_sel,
            part_o, part_m, part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, HQ, HKV, hq_off, hkv_off);
    }
}

#include "w9_qsa.cuh"
#include "w12_dec_attn.cuh"
#include "w12_dec_linear.cuh"
#include "w18_linear_attn.cuh"
#include "w13_dec_attn_pair.cuh"

// Stage 3B: Parallel 256-Thread Block-8 Prefill Union Deduplication (~3 us/blk instead of serial 1-warp!).
// Grid: ((M + 7) / 8), Block: 256 (8 warps = 1 warp per token in the 8-token block!).
__global__ void q4_qsa_union_merge_prefill_k(
    const int32_t* __restrict__ sel_groups, // [M, 512]
    const int32_t* __restrict__ n_sel_arr,  // [M]
    const int32_t* __restrict__ d_pos_base,
    int32_t* __restrict__ pf_ugroups,       // [(M+7)/8, 4096]
    uint8_t* __restrict__ pf_umasks,        // [(M+7)/8, 4096]
    int32_t* __restrict__ pf_ulen,          // [(M+7)/8]
    uint8_t* __restrict__ pf_loc_mask,      // [M]
    int M
) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 = local token inside Block-8
    const int lane = tid & 31;
    const int t0   = blk * 8;
    const int mt   = min(8, M - t0);
    if (mt <= 0) return;

    __shared__ int32_t  s_sel[8][Q4Plan::QSA_GROUP_BUDGET]; // 16 KB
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

    const int pos_base = *d_pos_base;
    const int g0_blk   = (pos_base + t0) >> 2;
    int32_t* dst_g = pf_ugroups + static_cast<int64_t>(blk) * 4096;
    uint8_t* dst_m = pf_umasks  + static_cast<int64_t>(blk) * 4096;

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
        if (lane == 0) pf_loc_mask[t0 + wid] = static_cast<uint8_t>(loc_bits & 0xFFu);
    }
    __syncthreads();
    if (tid == 0) pf_ulen[blk] = static_cast<int32_t>(s_ulen);
}

// Stage 3B + V5.9-SMB: 2-CTA/SM (16 warps/SM) Block-8 Union-Deduplicated Blackwell FP16 TC QSA Sparse Prefill Attention!
// Grid: dim3((M + 7) / 8, 2), Block: 256 (8 warps = 8 Q heads per KV head!). Fuses sigmoid gate + FP8/BF16 out!
__global__ void __launch_bounds__(256, 2)
q4_attn_qsa_prefill_union_fp8_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+7)/8, 4096]
    const uint8_t* __restrict__ pf_umasks,        // [(M+7)/8, 4096]
    const int32_t* __restrict__ pf_ulen,          // [(M+7)/8]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2,
    int hq_off = 0, int hkv_off = 0
) {
    const int blk  = blockIdx.x;
    const int kvg  = blockIdx.y; // 0..num_kvg-1
    const int t0   = blk * 8;
    const int mt   = min(8, M - t0);
    if (mt <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2, t4 = lane & 3;
    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h        = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;

    const int pos_base = *d_pos_base;
    const int pb_blk   = pos_base + t0;
    const int g0_blk   = pb_blk >> 2;
    const int loc_p0   = g0_blk * 4;
    const int loc_end  = pb_blk + mt;
    const int U        = pf_ulen[blk];
    const int n_u_tiles = (U + 3) >> 2;
    const int n_tot_tiles = n_u_tiles + 1; // local/tail range is <= 3 + 8 = 11 <= 16 rows = ALWAYS 1 tile!

    const int32_t* ug = pf_ugroups + static_cast<int64_t>(blk) * 4096;
    const uint8_t* um = pf_umasks  + static_cast<int64_t>(blk) * 4096;

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4   s_raw[2][16][16]; //  8,192 B
    __shared__ alignas(16) uint4   s_KV[16][32];     //  8,192 B
    __shared__ alignas(16) uint2   s_Qhi[8][8][32];  // 16,384 B (stages d=8..15 Q fragments -> <=128 regs, 2 CTAs/SM, 0 spills!)
    __shared__ alignas(16) __half2 s_P[8][16][4];    //  2,048 B
    __shared__ alignas(16) float   s_ML[8][4][4];    //    512 B
    __shared__ alignas(16) uint8_t s_loc[8];

    if (tid < 8) s_loc[tid] = (tid < mt) ? pf_loc_mask[t0 + tid] : 0u;
    if (gid == 0) {
        s_ML[wid][t4][0] = -1e30f; s_ML[wid][t4][1] = 0.0f;
        s_ML[wid][t4][2] = -1e30f; s_ML[wid][t4][3] = 0.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    uint32_t q_blo[8][2];
    const __nv_bfloat16* qp = (active_warp && gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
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
        if (d < 8) {
            q_blo[d][0] = b_lo; q_blo[d][1] = b_hi;
        } else {
            s_Qhi[wid][d - 8][lane] = make_uint2(b_lo, b_hi);
        }
    }

    auto issue_cp_pf = [&](int slot, const __nv_fp8_e4m3* cache_ptr, int tk) {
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
        eng_cp_async_cg_16(&s_raw[slot][r][c16], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c16, valid);
        eng_cp_async_commit();
    };

    auto unpack_pf = [&](int slot) {
        const int r = tid >> 4, c16 = tid & 15;
        const int c4_0 = (c16 * 2) ^ (r & 7);
        const int c4_1 = (c16 * 2 + 1) ^ (r & 7);
        const uint4 raw = s_raw[slot][r][c16];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw.x, &hv[0]); eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
        s_KV[r][c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        eng_unpack4_fp8_h2_hw(raw.z, &hv[0]); eng_unpack4_fp8_h2_hw(raw.w, &hv[2]);
        s_KV[r][c4_1] = *reinterpret_cast<const uint4*>(&hv[0]);
    };

    issue_cp_pf(0, k_cache, 0);
    issue_cp_pf(1, v_cache, 0);

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k = 0; k < n_tot_tiles; ++k) {
        const bool has_nxt = (k + 1 < n_tot_tiles);
        eng_cp_async_wait<1>();
        __syncthreads();
        unpack_pf(0);
        __syncthreads();
        if (has_nxt) issue_cp_pf(0, k_cache, k + 1);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_blo[d][0], q_blo[d][1]);
        }
        #pragma unroll
        for (int d = 8; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            const uint2 qh = s_Qhi[wid][d - 8][lane];
            eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, qh.x, qh.y);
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
            auto pf_loc_ok = [&](int qi, int p) -> bool {
                if (qi >= mt || p >= loc_end) return false;
                const int q_pos = pb_blk + qi;
                if (p > q_pos) return false;
                const int q_comp_end = (q_pos + 1) & ~3;
                if (p >= q_comp_end) return true;
                const int gd = (p >> 2) - g0_blk;
                return (gd >= 0 && gd < 8) && (((s_loc[qi] >> gd) & 1u) != 0u);
            };
            ok0_lo = pf_loc_ok(q0, loc_p0 + gid);
            ok1_lo = pf_loc_ok(q1, loc_p0 + gid);
            ok0_hi = pf_loc_ok(q0, loc_p0 + gid + 8);
            ok1_hi = pf_loc_ok(q1, loc_p0 + gid + 8);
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
        unpack_pf(1);
        __syncthreads();
        if (has_nxt) issue_cp_pf(1, v_cache, k + 1);

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    }
    __syncthreads();

    // Fused Sigmoid Gate + FP8/BF16 Output Epilogue (exact match to q4_attn_qsa_sparse_prefill_k!)
    if (!active_warp) return;
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0]) + wid * 256;
    for (int u = 0; u < mt; ++u) {
        const float inv_l = 1.0f / (s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + o_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

// V5.9-SMB: Parallel 512-Thread Block-16 Prefill Union Deduplication (halves scattered KV gathers vs Block-8!).
// Grid: ((M + 15) / 16), Block: 512 (16 warps = 1 warp per token in the 16-token block!).
__global__ void q4_qsa_union_merge_prefill16_k(
    const int32_t* __restrict__ sel_groups, // [M, 512]
    const int32_t* __restrict__ n_sel_arr,  // [M]
    const int32_t* __restrict__ d_pos_base,
    int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 8192]
    uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192]
    int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    uint8_t* __restrict__ pf_loc_mask,      // [M] (local range <= 3 + 16 = 19 rows <= 5 groups < 8 bits!)
    int M
) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15 = local token inside Block-16
    const int lane = tid & 31;
    const int t0   = blk * 16;
    const int mt   = min(16, M - t0);
    if (mt <= 0) return;

    __shared__ int32_t  s_sel[16][Q4Plan::QSA_GROUP_BUDGET]; // 32 KB
    __shared__ int32_t  s_nsel[16];
    __shared__ uint32_t s_ulen;

    if (tid < 16) s_nsel[tid] = (tid < mt) ? n_sel_arr[t0 + tid] : 0;
    if (tid == 0) s_ulen = 0u;
    const int tot_u4 = mt * 128;
    for (int idx = tid; idx < tot_u4; idx += 512) {
        reinterpret_cast<uint4*>(&s_sel[0][0])[idx] =
            reinterpret_cast<const uint4*>(sel_groups + static_cast<int64_t>(t0) * Q4Plan::QSA_GROUP_BUDGET)[idx];
    }
    __syncthreads();

    const int pos_base = *d_pos_base;
    const int g0_blk   = (pos_base + t0) >> 2;
    int32_t*  dst_g = pf_ugroups + static_cast<int64_t>(blk) * 8192;
    uint16_t* dst_m = pf_umasks  + static_cast<int64_t>(blk) * 8192;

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
                dst_m[pos] = static_cast<uint16_t>(msk & 0xFFFFu);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) loc_bits |= __shfl_xor_sync(0xffffffffu, loc_bits, o);
        if (lane == 0) pf_loc_mask[t0 + wid] = static_cast<uint8_t>(loc_bits & 0xFFu);
    }
    __syncthreads();
    if (tid == 0) pf_ulen[blk] = static_cast<int32_t>(s_ulen);
}

constexpr size_t ENG_U16_DYN_SMEM_BYTES = 0; // Wave A.2: Native Blackwell FP8 Q*K^T eliminates 32 KB dynamic s_Qhi!

// V5.9-SMB + Wave A.2: 512-Thread (16 warps/SM) Block-16 Union-Deduplicated Blackwell Native FP8 Q*K^T + FP16 P*V Sparse Prefill Attention!
//   - wid 0..7 = Q heads 0..7 for tokens 0..7; wid 8..15 = Q heads 0..7 for tokens 8..15 -> 2x KV reuse in SMEM!
//   - Native Blackwell FP8 m16n8k32 Q*K^T (8 MMAs instead of 16, 0 K unpack, 0 s_Qhi SMEM, 1 fewer barrier/tile) + 512-thread V unpack!
// Grid: dim3((M + 15) / 16, 2), Block: 512, Static SMEM: 30.2 KB (0 dynamic).
// SPDX-License-Identifier: Apache-2.0 (split P*V additions)
template<bool DIRECT_POOLED = false, bool FP8_PV = false, bool SPLIT_PV = false>
__global__ void __launch_bounds__(512, 1)
q4_attn_qsa_prefill_union16_fp8_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 8192]
    const uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192]
    const int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2, bool gate_strided = false,
    int hq_off = 0, int hkv_off = 0
) {
    const int blk  = blockIdx.x;
    const int kvg  = blockIdx.y; // 0..num_kvg-1
    const int t0_b = blk * 16;
    const int mt_b = min(16, M - t0_b);
    if (mt_b <= 0) return;

    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int lane  = tid & 31;
    const int q_sub = wid >> 3;    // 0 (tokens 0..7) or 1 (tokens 8..15)
    const int qh_l  = wid & 7;     // 0..7
    const int gid   = lane >> 2, t4 = lane & 3;
    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kv_h        = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (qh_l < nh);
    const int h           = h_start + qh_l;
    const int t0    = t0_b + q_sub * 8;
    const int mt    = max(0, min(8, M - t0));

    const int pos_base = *d_pos_base;
    const int pb_blk   = pos_base + t0_b;
    const int g0_blk   = pb_blk >> 2;
    const int loc_p0   = g0_blk * 4;
    const int loc_end  = pb_blk + mt_b;
    const int U        = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_loc_tiles = ((loc_end - loc_p0) + 15) >> 4; // 1 when pos_base%4==0, else 1..2
    const int n_tot_tiles = n_u_tiles + n_loc_tiles;

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * (DIRECT_POOLED ? Q4Plan::QSA_GROUP_BUDGET : 8192);
    const uint16_t* um = DIRECT_POOLED ? nullptr : (pf_umasks + static_cast<int64_t>(blk) * 8192);

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4   s_K_fp8[2][16][16]; //  8,192 B (XOR-swizzled FP8 K, 0 unpack!)
    __shared__ alignas(16) uint4   s_raw[2][16][16];   //  8,192 B (double-buffered raw V, reused in epilogue!)
    __shared__ alignas(16) uint4   s_KV[16][32];       //  8,192 B (FP16 V)
    __shared__ alignas(16) __half2 s_P[16][16][4];     //  4,096 B
    __shared__ alignas(16) float   s_ML[16][4][4];     //  1,024 B
    __shared__ alignas(16) float   s_Qsc[16][8];       //    512 B
    __shared__ alignas(16) int32_t s_ug[512];          //  2,048 B (eliminates 258 global pointer-chase stalls/CTA!)
    __shared__ alignas(16) uint16_t s_um[512];         //  1,024 B
    __shared__ alignas(16) uint8_t s_loc[16];

    if (tid < 16) s_loc[tid] = DIRECT_POOLED ? 0xFFu : ((tid < mt_b) ? pf_loc_mask[t0_b + tid] : 0u);
    if (U <= 512 && tid < U) {
        s_ug[tid] = ug[tid];
        s_um[tid] = DIRECT_POOLED ? 0xFFFFu : um[tid];
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = -1e30f; s_ML[wid][t4][1] = 0.0f;
        s_ML[wid][t4][2] = -1e30f; s_ML[wid][t4][3] = 0.0f;
    }
    // WT-23 §7.1.3: keep online-softmax running max/sum in lane registers.
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    // Per-(query, head) exact amax-scaled FP8 Q quantization into 16 registers (0 s_Qhi SMEM!)
    uint32_t q_fp8[8][2];
    const __nv_bfloat16* qp = (active_warp && gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    float q_amax = 0.0f;
    if (qp) {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 1));
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 2));
    const float q_inv_sc = (q_amax > 1e-12f) ? (256.0f / q_amax) : 0.0f;
    if (t4 == 0) {
        s_Qsc[wid][gid] = (q_amax > 1e-12f) ? ((q_amax * (1.0f / 256.0f)) * SCALE_LOG2) : 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            __nv_fp8_e4m3* plo = reinterpret_cast<__nv_fp8_e4m3*>(&b_lo);
            __nv_fp8_e4m3* phi = reinterpret_cast<__nv_fp8_e4m3*>(&b_hi);
            plo[0] = eng_f32_to_fp8_clamp(f0.x * q_inv_sc); plo[1] = eng_f32_to_fp8_clamp(f0.y * q_inv_sc);
            plo[2] = eng_f32_to_fp8_clamp(f1.x * q_inv_sc); plo[3] = eng_f32_to_fp8_clamp(f1.y * q_inv_sc);
            phi[0] = eng_f32_to_fp8_clamp(f2.x * q_inv_sc); phi[1] = eng_f32_to_fp8_clamp(f2.y * q_inv_sc);
            phi[2] = eng_f32_to_fp8_clamp(f3.x * q_inv_sc); phi[3] = eng_f32_to_fp8_clamp(f3.y * q_inv_sc);
        }
        q_fp8[kt][0] = b_lo;
        q_fp8[kt][1] = b_hi;
    }
    __syncthreads();
    const float qsc0 = s_Qsc[wid][t4 * 2 + 0];
    const float qsc1 = s_Qsc[wid][t4 * 2 + 1];

    const bool use_smem_u = (U <= 512);
    auto issue_cp_K = [&](int slot, int tk) {
        if (tid < 256) {
            const int r = tid >> 4, c16 = tid & 15;
            bool valid = false;
            int phys = 0;
            if (tk < n_u_tiles) {
                const int ui = tk * 4 + (r >> 2);
                if (ui < U) { valid = true; phys = (use_smem_u ? s_ug[ui] : ug[ui]) * 4 + (r & 3); }
            } else {
                const int p = loc_p0 + (tk - n_u_tiles) * 16 + r;
                if (p < loc_end) { valid = true; phys = p; }
            }
            const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_h) * 256) : 0;
            eng_cp_async_cg_16(&s_K_fp8[slot][r][c16 ^ (r & 7)], reinterpret_cast<const uint4*>(k_cache + row_off) + c16, valid);
        }
        eng_cp_async_commit();
    };

    auto issue_cp_V = [&](int slot, int tk) {
        if (tid < 256) {
            const int r = tid >> 4, c16 = tid & 15;
            bool valid = false;
            int phys = 0;
            if (tk < n_u_tiles) {
                const int ui = tk * 4 + (r >> 2);
                if (ui < U) { valid = true; phys = (use_smem_u ? s_ug[ui] : ug[ui]) * 4 + (r & 3); }
            } else {
                const int p = loc_p0 + (tk - n_u_tiles) * 16 + r;
                if (p < loc_end) { valid = true; phys = p; }
            }
            const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_h) * 256) : 0;
            eng_cp_async_cg_16(&s_raw[slot][r][c16], reinterpret_cast<const uint4*>(v_cache + row_off) + c16, valid);
        }
        eng_cp_async_commit();
    };

    auto unpack_V_512 = [&](int slot) {
        const int r   = tid >> 5;
        const int c32 = tid & 31;
        const uint2 raw2 = reinterpret_cast<const uint2*>(s_raw[slot][r])[c32];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw2.x, &hv[0]);
        eng_unpack4_fp8_h2_hw(raw2.y, &hv[2]);
        s_KV[r][c32 ^ (r & 7)] = *reinterpret_cast<const uint4*>(&hv[0]);
    };

    if constexpr (!FP8_PV) { issue_cp_K(0, 0); issue_cp_V(0, 0); }

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int q_sh = q_sub * 8;

    if constexpr (!FP8_PV) {
    #pragma unroll 1
    for (int k = 0; k < n_tot_tiles; ++k) {
        const int cur = k & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k + 1 < n_tot_tiles);
        eng_cp_async_wait<1>();
        __syncthreads();
        if (has_nxt) issue_cp_K(nxt, k + 1);

        if (mt > 0) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K_fp8[cur][ld_r][(kt * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, q_fp8[kt][0], q_fp8[kt][1]);
            }
            s0 *= qsc0; s2 *= qsc0;
            s1 *= qsc1; s3 *= qsc1;

            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
            if (k < n_u_tiles) {
                const int u_lo = k * 4 + (gid >> 2);
                const int u_hi = k * 4 + 2 + (gid >> 2);
                const uint32_t ml = (u_lo < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_lo] : um[u_lo]) : 0u;
                const uint32_t mh = (u_hi < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_hi] : um[u_hi]) : 0u;
                ok0_lo = (q0 < mt) && (((ml >> qb0) & 1u) != 0u);
                ok1_lo = (q1 < mt) && (((ml >> qb1) & 1u) != 0u);
                ok0_hi = (q0 < mt) && (((mh >> qb0) & 1u) != 0u);
                ok1_hi = (q1 < mt) && (((mh >> qb1) & 1u) != 0u);
            } else {
                const int loc_base = loc_p0 + (k - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    if (qi_loc >= mt || p >= loc_end) return false;
                    const int q_pos = pb_blk + qi_blk;
                    if (p > q_pos) return false;
                    const int q_comp_end = (q_pos + 1) & ~3;
                    if (p >= q_comp_end) return true;
                    const int gd = (p >> 2) - g0_blk;
                    return (gd >= 0 && gd < 8) && (((s_loc[qi_blk] >> gd) & 1u) != 0u);
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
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
            float m_i0 = rm0, l_i0 = rl0;
            float m_i1 = rm1, l_i1 = rl1;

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

            rm0 = m_i0; rl0 = l_i0; rm1 = m_i1; rl1 = l_i1;
            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o0[d] *= alpha0; o2[d] *= alpha0;
                    o1[d] *= alpha1; o3[d] *= alpha1;
                }
            }
            s_P[wid][gid][t4]     = __floats2half2_rn(p0_w, p1_w);
            s_P[wid][gid + 8][t4] = __floats2half2_rn(p2_w, p3_w);
        }
        __syncwarp();
        uint32_t pb0 = 0u, pb1 = 0u;
        if (mt > 0) {
            eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        }
        __syncwarp();

        if (has_nxt) { eng_cp_async_wait<1>(); } else { eng_cp_async_wait<0>(); }
        __syncthreads();
        unpack_V_512(cur);
        if (has_nxt) issue_cp_V(nxt, k + 1);
        __syncthreads();

        if (mt > 0) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
            }
        }
    }
    } else {
        // Native FP8 P x V (e4m3 x e4m3 m16n8k32): process 32 keys per online-softmax step.
        uint4* s_Vt8 = reinterpret_cast<uint4*>(&s_KV[0][0]); // [256 dims][2 uint4 = 32 keys]
        const int n_pairs = (n_tot_tiles + 1) >> 1;
        issue_cp_K(0, 0); issue_cp_V(0, 0);
        if (n_tot_tiles > 1) { issue_cp_K(1, 1); issue_cp_V(1, 1); }
        const int xb_r = lane & 7;
        const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
        auto fp8_pack = [](float w) -> uint8_t {
            __nv_fp8_e4m3 p = eng_f32_to_fp8_clamp(448.0f * w);
            return *reinterpret_cast<const uint8_t*>(&p);
        };
        auto qk_tile = [&](int tk, int slot, float& s0, float& s1, float& s2, float& s3,
                           bool& ok0_lo, bool& ok1_lo, bool& ok0_hi, bool& ok1_hi) {
            s0 = s1 = s2 = s3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K_fp8[slot][ld_r][(kt * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, q_fp8[kt][0], q_fp8[kt][1]);
            }
            s0 *= qsc0; s2 *= qsc0;
            s1 *= qsc1; s3 *= qsc1;
            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            if (tk < n_u_tiles) {
                const int u_lo = tk * 4 + (gid >> 2);
                const int u_hi = tk * 4 + 2 + (gid >> 2);
                const uint32_t ml = (u_lo < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_lo] : um[u_lo]) : 0u;
                const uint32_t mh = (u_hi < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_hi] : um[u_hi]) : 0u;
                ok0_lo = (q0 < mt) && (((ml >> qb0) & 1u) != 0u);
                ok1_lo = (q1 < mt) && (((ml >> qb1) & 1u) != 0u);
                ok0_hi = (q0 < mt) && (((mh >> qb0) & 1u) != 0u);
                ok1_hi = (q1 < mt) && (((mh >> qb1) & 1u) != 0u);
            } else {
                const int loc_base = loc_p0 + (tk - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    if (qi_loc >= mt || p >= loc_end) return false;
                    const int q_pos = pb_blk + qi_blk;
                    if (p > q_pos) return false;
                    const int q_comp_end = (q_pos + 1) & ~3;
                    if (p >= q_comp_end) return true;
                    const int gd = (p >> 2) - g0_blk;
                    return (gd >= 0 && gd < 8) && (((s_loc[qi_blk] >> gd) & 1u) != 0u);
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
            }
            if (!ok0_lo) s0 = -1e20f;
            if (!ok1_lo) s1 = -1e20f;
            if (!ok0_hi) s2 = -1e20f;
            if (!ok1_hi) s3 = -1e20f;
        };
        #pragma unroll 1
        for (int p = 0; p < n_pairs; ++p) {
            const int tA = 2 * p, tB = tA + 1;
            const bool hasB = (tB < n_tot_tiles);
            eng_cp_async_wait<0>();
            __syncthreads();
            if (!hasB) {
                for (int idx = tid; idx < 16 * 16; idx += 512)
                    reinterpret_cast<uint4*>(&s_raw[1][0][0])[idx] = make_uint4(0, 0, 0, 0);
                __syncthreads();
            }
            // Decisions must be CTA uniform. Group ids are physical 4-key groups.
            // Protect a whole k32 pair if any of its keys are local or in [0,16).
            bool full = false;
            if constexpr (SPLIT_PV) {
                static_assert(DIRECT_POOLED && FP8_PV, "split PV uses direct pooled FP8 KV");
                full = tB >= n_u_tiles;
                if (!full) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int i = tA * 4 + g;
                        if (i < U && (use_smem_u ? s_ug[i] : ug[i]) < 4) full = true;
                    }
                }
            }
            float gain0 = 1.f, gain1 = 1.f;
            __half2 second0, second1;
            if (mt > 0) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                bool okA0, okA1, okA2, okA3, okB0 = false, okB1 = false, okB2 = false, okB3 = false;
                qk_tile(tA, 0, a0, a1, a2, a3, okA0, okA1, okA2, okA3);
                if (hasB) qk_tile(tB, 1, b0, b1, b2, b3, okB0, okB1, okB2, okB3);
                else { b0 = b1 = b2 = b3 = -1e20f; }
                float mt0 = fmaxf(fmaxf(a0, a2), fmaxf(b0, b2));
                float mt1 = fmaxf(fmaxf(a1, a3), fmaxf(b1, b3));
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                float m_i0 = rm0, l_i0 = rl0;
                float m_i1 = rm1, l_i1 = rl1;
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
                const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref0 = (SPLIT_PV && !full) ? mt0 : m_new0;
                const float rho0 = (SPLIT_PV && !full && v0) ? eng_exp2f(ref0 - m_new0) : 1.f;
                gain0 = rho0 * (1.f / 448.f);
                const float pa0 = (v0 && okA0) ? eng_exp2f(a0 - ref0) : 0.0f;
                const float pa2 = (v0 && okA2) ? eng_exp2f(a2 - ref0) : 0.0f;
                const float pb0 = (v0 && hasB && okB0) ? eng_exp2f(b0 - ref0) : 0.0f;
                const float pb2 = (v0 && hasB && okB2) ? eng_exp2f(b2 - ref0) : 0.0f;
                float lt0 = pa0 + pa2 + pb0 + pb2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0 = l_i0 * alpha0 + lt0 * rho0; m_i0 = m_new0; }
                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
                const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref1 = (SPLIT_PV && !full) ? mt1 : m_new1;
                const float rho1 = (SPLIT_PV && !full && v1) ? eng_exp2f(ref1 - m_new1) : 1.f;
                gain1 = rho1 * (1.f / 448.f);
                const float pa1 = (v1 && okA1) ? eng_exp2f(a1 - ref1) : 0.0f;
                const float pa3 = (v1 && okA3) ? eng_exp2f(a3 - ref1) : 0.0f;
                const float pb1 = (v1 && hasB && okB1) ? eng_exp2f(b1 - ref1) : 0.0f;
                const float pb3 = (v1 && hasB && okB3) ? eng_exp2f(b3 - ref1) : 0.0f;
                float lt1 = pa1 + pa3 + pb1 + pb3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1 = l_i1 * alpha1 + lt1 * rho1; m_i1 = m_new1; }
                rm0 = m_i0; rl0 = l_i0; rm1 = m_i1; rl1 = l_i1;
                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[d] *= alpha0; o2[d] *= alpha0;
                        o1[d] *= alpha1; o3[d] *= alpha1;
                    }
                }
                if (full) {
                    s_P[wid][gid][t4] = __floats2half2_rn(pa0, pa1);
                    s_P[wid][gid + 8][t4] = __floats2half2_rn(pa2, pa3);
                    second0 = __floats2half2_rn(pb0, pb1);
                    second1 = __floats2half2_rn(pb2, pb3);
                } else {
                    uint8_t* p8w = reinterpret_cast<uint8_t*>(&s_P[wid][0][0]);
                    const int q0 = t4 * 2, q1 = q0 + 1;
                    const int kA = gid, kB = 16 + gid;
                    auto p8put = [&](int q, int key, uint8_t v) {
                        const int sw = (key >> 4) ^ ((q >> 2) & 1);
                        p8w[q * 32 + sw * 16 + (key & 15)] = v;
                    };
                    p8put(q0, kA, fp8_pack(pa0));
                    p8put(q1, kA, fp8_pack(pa1));
                    p8put(q0, kA + 8, fp8_pack(pa2));
                    p8put(q1, kA + 8, fp8_pack(pa3));
                    { // initialize all columns, including an absent second tile
                        p8put(q0, kB, fp8_pack(pb0));
                        p8put(q1, kB, fp8_pack(pb1));
                        p8put(q0, kB + 8, fp8_pack(pb2));
                        p8put(q1, kB + 8, fp8_pack(pb3));
                    }
                }
            }
            __syncwarp();
            if (full) {
                #pragma unroll 1
                for (int slot = 0; slot < (hasB ? 2 : 1); ++slot) {
                    if (slot && mt > 0) {
                        s_P[wid][gid][t4] = second0;
                        s_P[wid][gid + 8][t4] = second1;
                    }
                    unpack_V_512(slot);
                    __syncthreads();
                    if (mt > 0) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2_trans(b0, b1, &s_P[wid][lane & 15][0]);
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            uint32_t a0, a1, a2, a3;
                            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(2*d + tv_hi) ^ (tv_r & 7)]);
                            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    __syncthreads();
                }
            } else {
                {
                    const int dim = tid >> 1, half = tid & 1;
                    uint4 v;
                    uint8_t* vb = reinterpret_cast<uint8_t*>(&v);
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(&s_raw[half][kk][0]);
                        vb[kk] = row[dim];
                    }
                    s_Vt8[dim * 2 + (half ^ ((dim >> 2) & 1))] = v;
                }
                __syncthreads();
                if (mt > 0) {
                    const uint4* pbase = reinterpret_cast<const uint4*>(&s_P[wid][0][0]);
                    uint32_t pb0r, pb1r;
                    eng_ldmatrix_x2(pb0r, pb1r, &pbase[xb_r * 2 + xb_c]);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        uint32_t av0, av1, av2, av3;
                        eng_ldmatrix_x4(av0, av1, av2, av3,
                            &s_Vt8[(d * 16 + ld_r) * 2 + (ld_hi ^ ((ld_r >> 2) & 1))]);
                        if constexpr (SPLIT_PV) {
                            float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
                            eng_mma_m16n8k32_f32_e4m3(y0, y1, y2, y3, av0, av1, av2, av3, pb0r, pb1r);
                            o0[d] = fmaf(y0, gain0, o0[d]);
                            o1[d] = fmaf(y1, gain1, o1[d]);
                            o2[d] = fmaf(y2, gain0, o2[d]);
                            o3[d] = fmaf(y3, gain1, o3[d]);
                        } else {
                            eng_mma_m16n8k32_f32_e4m3(o0[d], o1[d], o2[d], o3[d],
                                                      av0, av1, av2, av3, pb0r, pb1r);
                        }
                    }
                }
            }
            const int nA = 2 * (p + 1), nB = nA + 1;
            if (nA < n_tot_tiles) issue_cp_K(0, nA);
            if (nA < n_tot_tiles) issue_cp_V(0, nA);
            if (nB < n_tot_tiles) issue_cp_K(1, nB);
            if (nB < n_tot_tiles) issue_cp_V(1, nB);
            __syncthreads();
        }
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = rm0; s_ML[wid][t4][1] = rl0;
        s_ML[wid][t4][2] = rm1; s_ML[wid][t4][3] = rl1;
    }
    __syncthreads();

    if (!active_warp || mt <= 0) return;
    float* s_out = (wid < 8)
        ? (reinterpret_cast<float*>(&s_KV[0][0])     + wid * 256)
        : (reinterpret_cast<float*>(&s_raw[0][0][0]) + (wid - 8) * 256);
    for (int u = 0; u < mt; ++u) {
        constexpr float den_scale = FP8_PV && !SPLIT_PV ? 448.0f : 1.0f;
        const float inv_l = 1.0f / (den_scale * s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const int64_t g_off = gate_strided
            ? (static_cast<int64_t>(t0 + u) * (HQ * 512 + 2 * HKV * 256) + h * 512 + 256)
            : o_off;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + g_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

// Deterministic synthetic QSA K initializer for --profile at long contexts (16K..1M)
// so Radix Top-512 & Union-TC measure realistic non-zero score distributions!
__global__ void q4_profile_fill_qsa_k(
    uint4* __restrict__ all_k_q4,
    uint32_t* __restrict__ all_k_s8,
    __nv_bfloat16* __restrict__ all_k_bf16,
    int n_groups, int max_groups
) {
    const int attn_idx = blockIdx.y; // 0..9
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    uint32_t s = static_cast<uint32_t>(g * 2654435761u) ^ static_cast<uint32_t>((attn_idx + 1) * 2246822519u);
    auto next_u32 = [&]() -> uint32_t {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    };
    if (all_k_q4 && all_k_s8) {
        uint4* dq = all_k_q4 + (static_cast<int64_t>(attn_idx) * max_groups + g) * 4;
        uint32_t* ds = all_k_s8 + (static_cast<int64_t>(attn_idx) * max_groups + g) * 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dq[i] = make_uint4(next_u32(), next_u32(), next_u32(), next_u32());
        // Valid FP8 E4M3 positive scales (~0.0625..0.25 -> bytes 0x20..0x30)
        ds[0] = 0x28282828u;
        ds[1] = 0x28282828u;
    }
    if (all_k_bf16) {
        __nv_bfloat16* db = all_k_bf16 + (static_cast<int64_t>(attn_idx) * max_groups + g) * 128;
        for (int d = 0; d < 128; ++d) {
            float v = (static_cast<float>(next_u32() & 255u) - 127.5f) * 0.008f;
            db[d] = __float2bfloat16_rn(v);
        }
    }
}

// ============================================================================
// 4. Exact BF16 KV Cache Prep / Dense Attention / Compact (--kv-dtype bf16) & BF16 Shared Expert
// ============================================================================

__global__ void q4_attn_prep_qkv_rope_bf16_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,
    int M, int HQ, int HKV, int max_ctx, float eps,
    float k_ratio = 1.0f, float v_ratio = 1.0f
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

    if (h < HQ) {
        const __nv_bfloat16* src = qkv + static_cast<int64_t>(t) * qkv_stride + h * 512;
        float qv = __bfloat162float(src[d]);
        if (gate_out) gate_out[(static_cast<int64_t>(t) * HQ + h) * 256 + d] = src[256 + d];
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
        float qn = __bfloat162float(__float2bfloat16_rn(qv * sw[0] * (1.0f + __bfloat162float(q_nw[d]))));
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
        float kn = __bfloat162float(__float2bfloat16_rn(kv * sw[0] * (1.0f + __bfloat162float(k_nw[d]))));
        __shared__ float skr[64];
        if (d < 64) skr[d] = kn;
        __syncthreads();
        if (kv_slot < max_ctx) {
            if (d < 32) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
                float ang = static_cast<float>(q4_mrope_pos(rope_pos, d)) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float x0 = skr[d], x1 = skr[d + 32];
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d]      = __float2bfloat16_rn(x0 * cs - x1 * sn);
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d + 32] = __float2bfloat16_rn(x1 * cs + x0 * sn);
            } else if (d >= 64) {
                k_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] = __float2bfloat16_rn(kn);
            }
            v_cache[(static_cast<int64_t>(kv_slot) * HKV + kh) * 256 + d] =
                (v_ratio == 1.0f) ? vsrc[d] : __float2bfloat16_rn(__bfloat162float(vsrc[d]) * v_ratio);
        }
    }
}

// Exact BF16 KV dense causal attention (for --kv-dtype bf16 short-ctx verification <= 2050 tokens, linear & tree!).
// Grid: dim3(M, HKV=2), Block: 256 (8 warps = 8 Q heads per KV head!).
__global__ void __launch_bounds__(256, 2)
q4_attn_dense_bf16_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // [M, 16, 256]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    const uint64_t* __restrict__ d_tree_anc_mask, // nullable [M]
    int M, float inv_ins_o, int HQ = 16, int HKV = 2,
    int hq_off = 0, int hkv_off = 0
) {
    const int t   = blockIdx.x;
    const int kvg = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (t >= M) return;

    const int global_kv_h = (hq_off >> 3) + kvg;
    const int kh          = global_kv_h - hkv_off;
    const int q_g0        = max(hq_off, global_kv_h * 8);
    const int q_g1        = min(hq_off + HQ, (global_kv_h + 1) * 8);
    const int h_start     = q_g0 - hq_off;
    const int nh          = q_g1 - q_g0;
    const bool active_warp = (wid < nh);
    const int h           = h_start + wid;
    const int pos_base = *d_pos_base;
    const uint64_t anc_mask = d_tree_anc_mask ? d_tree_anc_mask[t] : 0ULL;
    const int kv_len = d_tree_anc_mask ? (pos_base + M) : (pos_base + t + 1);

    constexpr float SCALE = 1.0f / 16.0f;
    float qf[8];
    const uint4 qv = active_warp
        ? reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t) * HQ + h) * 256)[lane]
        : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(qb[i]);
        qf[2 * i]     = f2.x * SCALE;
        qf[2 * i + 1] = f2.y * SCALE;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ __nv_bfloat16 s_K[16][256];
    __shared__ __nv_bfloat16 s_V[16][256];
    const int ld_row = tid >> 4;
    const int c16 = tid & 15;

    for (int p0 = 0; p0 < kv_len; p0 += 16) {
        const int n_rows = min(16, kv_len - p0);
        if (ld_row < n_rows) {
            const int64_t off = (static_cast<int64_t>(p0 + ld_row) * HKV + kh) * 256;
            reinterpret_cast<uint4*>(s_K[ld_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(k_cache + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_K[ld_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(k_cache + off)[c16 * 2 + 1];
            reinterpret_cast<uint4*>(s_V[ld_row])[c16 * 2 + 0] = reinterpret_cast<const uint4*>(v_cache + off)[c16 * 2 + 0];
            reinterpret_cast<uint4*>(s_V[ld_row])[c16 * 2 + 1] = reinterpret_cast<const uint4*>(v_cache + off)[c16 * 2 + 1];
        }
        __syncthreads();
        float sc_arr[16];
        bool ok_arr[16];
        float m_tile = -1e30f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int p = p0 + r;
            bool ok = (r < n_rows);
            if (ok && d_tree_anc_mask && p >= pos_base) {
                int j = p - pos_base;
                ok = ((anc_mask >> j) & 1ULL) != 0ULL;
            }
            ok_arr[r] = ok;
            if (ok) {
                const uint4 kv = reinterpret_cast<const uint4*>(s_K[r])[lane];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 k2 = __bfloat1622float2(kb[i]);
                    dot = fmaf(qf[2 * i], k2.x, fmaf(qf[2 * i + 1], k2.y, dot));
                }
                dot = eng_warp_sum(dot);
                sc_arr[r] = dot;
                m_tile = fmaxf(m_tile, dot);
            }
        }
        if (m_tile > -1e29f) {
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i > -1e29f) ? __expf(m_i - m_new) : 0.0f;
            l_i *= alpha;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] *= alpha;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (ok_arr[r]) {
                    const float p = __expf(sc_arr[r] - m_new);
                    l_i += p;
                    const uint4 vv = reinterpret_cast<const uint4*>(s_V[r])[lane];
                    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 v2 = __bfloat1622float2(vb[i]);
                        o[2 * i]     = fmaf(p, v2.x, o[2 * i]);
                        o[2 * i + 1] = fmaf(p, v2.y, o[2 * i + 1]);
                    }
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (!active_warp) return;
    const float inv_l = 1.0f / (l_i + 1e-12f);
    const int64_t o_off = (static_cast<int64_t>(t) * HQ + h) * 256;
    const uint4 gv = reinterpret_cast<const uint4*>(gate + o_off)[lane];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 obf;
    __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
    uint2 op8;
    __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(gb[i]);
        __nv_bfloat162 bf2 = __floats2bfloat162_rn(
            o[2 * i]     * inv_l * eng_sigmoid(gf.x),
            o[2 * i + 1] * inv_l * eng_sigmoid(gf.y));
        obf2[i] = bf2;
        if (fp8_out) {
            float2 bf = __bfloat1622float2(bf2);
            dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
            dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
        }
    }
    if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
    if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
}

__global__ void q4_attn_compact_kv_path_bf16_k(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_commit_path,
    int pos_base, int L_commit, int max_ctx, int HKV = 2
) {
    const int layer = blockIdx.x; // 0..9
    const int tid = threadIdx.x;  // 0..63 (32*HKV uint4s = 512*HKV bytes)
    if (tid >= HKV * 32) return;
    const int kv_dim = HKV * 256;
    __nv_bfloat16* kc = k_cache + static_cast<int64_t>(layer) * max_ctx * kv_dim;
    __nv_bfloat16* vc = v_cache + static_cast<int64_t>(layer) * max_ctx * kv_dim;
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

// BF16 Shared Expert SwiGLU: gu [M, 2 * inter_dim] -> act [M, inter_dim] BF16.
__global__ void q4_shared_bf16_swiglu_k(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ act,
    int M, int inter_dim = 512
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * inter_dim) return;
    int m = idx / inter_dim, i = idx - m * inter_dim;
    int64_t base = static_cast<int64_t>(m) * (2 * inter_dim);
    float g = __bfloat162float(gu[base + i]);
    float u = __bfloat162float(gu[base + inter_dim + i]);
    act[idx] = __float2bfloat16_rn(eng_silu(g) * u);
}

// BF16 Shared Expert + Routed MoE Slot Combine:
//   out[m, i] = sum_{k=0..7, topk_ids[m,k]>=0} slot_out[m, k, i] + sh_gate_sig[m] * sh_down[m, i]
// Grid: (M), Block: 256 (8 elements/thread = 2048!).
__global__ void q4_shared_bf16_scale_only_k(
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
}

__global__ void q4_shared_bf16_combine_k(
    const __nv_bfloat16* __restrict__ sh_down,       // [M, 2048]
    const float* __restrict__ sh_gate_sig,           // [M] (already sigmoid(gate)!)
    const int32_t* __restrict__ topk_ids,            // [M, 8]
    const __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048]
    __nv_bfloat16* __restrict__ out_bf16,            // [M, 2048]
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (m >= M) return;

    const float sg = sh_gate_sig[m];
    const uint4 sv = reinterpret_cast<const uint4*>(sh_down + static_cast<int64_t>(m) * 2048)[tid];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(sb[i]);
        acc[2 * i]     = f2.x * sg;
        acc[2 * i + 1] = f2.y * sg;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (topk_ids[m * 8 + k] >= 0) {
            const uint4 rv = reinterpret_cast<const uint4*>(slot_out_bf16 + (static_cast<int64_t>(m) * 8 + k) * 2048)[tid];
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f2 = __bfloat1622float2(rb[i]);
                acc[2 * i]     += f2.x;
                acc[2 * i + 1] += f2.y;
            }
        }
    }
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(m) * 2048)[tid] = ov;
}

// ============================================================================
// 5. Qwen4 5L GQA-8 DFlash2 Attention & 5-Tap Helpers (H_q=16, H_kv=2, D=128, SWA=2048)
// ============================================================================

// TreeWY Winning-Path Compaction for 5-layer Target Hidden Taps (10240 BF16/token = 1280 uint4s!)
__global__ void q4_tap_compact_path_k(
    __nv_bfloat16* __restrict__ tap_feats,
    const int32_t* __restrict__ d_commit_path,
    int L_commit
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x; // 0..1279
    if (idx >= (Q4Plan::DRAFT_FC_IN_DIM / 8)) return;
    for (int step = 1; step < L_commit; ++step) {
        int src_t = d_commit_path[step];
        if (src_t != step) {
            reinterpret_cast<uint4*>(tap_feats + static_cast<int64_t>(step) * Q4Plan::DRAFT_FC_IN_DIM)[idx] =
                reinterpret_cast<const uint4*>(tap_feats + static_cast<int64_t>(src_t) * Q4Plan::DRAFT_FC_IN_DIM)[idx];
        }
    }
}

// Blackwell sm_121a Tensor Core Flash-Decoding for 5L GQA-8 DFlash2 Drafter!
// 256 threads = 8 warps = 8 Q heads per KV head (h = kh * 8 + wid, H_q=16, H_kv=2, D=128, SWA=2048, is_causal=true)!
// Grid: dim3(n_splits, hkv=2, (bs + 7) / 8), Block: 256 (0 B spills, 9 KB SMEM -> 2 CTAs/SM!)
__global__ void __launch_bounds__(256, 2)
q4_draft_attn_fp8_splitk_gqa8_k(
    const __nv_bfloat16* __restrict__ q,       // [bs, 16, 128]
    const __nv_fp8_e4m3* __restrict__ k_ctx,   // [max_ctx, 2, 128]
    const __nv_fp8_e4m3* __restrict__ v_ctx,   // [max_ctx, 2, 128]
    const __nv_fp8_e4m3* __restrict__ k_blk,   // [bs, 2, 128]
    const __nv_fp8_e4m3* __restrict__ v_blk,   // [bs, 2, 128]
    float* __restrict__ part_o,                // [bs, 16, n_splits, 128]
    float* __restrict__ part_m,                // [bs, 16, n_splits]
    float* __restrict__ part_l,                // [bs, 16, n_splits]
    const int32_t* __restrict__ d_anchor_pos,
    int bs, int hq, int hkv, int sliding_window, int is_causal,
    int n_splits = ENG_DR_ATTN_SPLIT_K
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y; // 0..1
    const int t0 = blockIdx.z * 8;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7 -> 8 Q heads sharing KV head kh!
    const int lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h = kh * 8 + wid;
    const int anchor_pos = *d_anchor_pos;

    const int blk_ctx_lo = (sliding_window > 0) ? max(0, anchor_pos + t0 - sliding_window + 1) : 0;
    const int ctx_len = max(0, anchor_pos - blk_ctx_lo);
    const int chunk = (ctx_len + n_splits - 1) / n_splits;
    const int p_start = blk_ctx_lo + sp * chunk;
    const int p_end = min(anchor_pos, p_start + chunk);

    if (p_start >= p_end && sp != 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int t = t0 + u;
            if (t < bs) {
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[8][2];
    const int t_q = t0 + gid;
    const __nv_bfloat16* qp = (t_q < bs) ? (q + (static_cast<int64_t>(t_q) * hq + h) * 128) : nullptr;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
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

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int ctx_lo0 = (q0 < bs) ? ((sliding_window > 0) ? max(0, anchor_pos + q0 - sliding_window + 1) : 0) : (anchor_pos + 1);
    const int ctx_lo1 = (q1 < bs) ? ((sliding_window > 0) ? max(0, anchor_pos + q1 - sliding_window + 1) : 0) : (anchor_pos + 1);
    const int blk_end0 = (q0 < bs) ? (is_causal ? (q0 + 1) : bs) : 0;
    const int blk_end1 = (q1 < bs) ? (is_causal ? (q1 + 1) : bs) : 0;

    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    __shared__ alignas(16) uint4 s_KV[2][16][16]; // 8 KB XOR-swizzled: [0]=K, [1]=V (reused as 8 KB s_out!)
    __shared__ alignas(16) __half2 s_P[8][16][4]; // 1 KB (8 warps!)

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    // 256 threads cooperatively load K (threads 0..127) and V (threads 128..255) in parallel!
    const int ld_kv  = tid >> 7;        // 0 = K, 1 = V
    const int ld_tid = tid & 127;
    const int ld_row = ld_tid >> 3;     // 0..15
    const int ld_c8  = ld_tid & 7;      // 0..7 (8 uint4 = 128 FP8 bytes)
    const int sw_c4_0 = (ld_c8 * 2) ^ (ld_row & 7);
    const int sw_c4_1 = (ld_c8 * 2 + 1) ^ (ld_row & 7);

    auto run_tc_tile = [&](bool ok0_lo, bool ok1_lo, bool ok0_hi, bool ok1_hi) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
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
            for (int d = 0; d < 8; ++d) {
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
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    };

    #pragma unroll 1
    for (int p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = min(16, p_end - p_tile);
        if (ld_row < n_rows) {
            const int64_t off = (static_cast<int64_t>(p_tile + ld_row) * hkv + kh) * 128;
            const __nv_fp8_e4m3* src = (ld_kv == 0) ? (k_ctx + off) : (v_ctx + off);
            const uint4 raw = reinterpret_cast<const uint4*>(src)[ld_c8];
            __half2 hv[8];
            eng_unpack4_fp8_h2_hw(raw.x, &hv[0]);
            eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
            eng_unpack4_fp8_h2_hw(raw.z, &hv[4]);
            eng_unpack4_fp8_h2_hw(raw.w, &hv[6]);
            s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
            s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
        } else {
            s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
        run_tc_tile(
            (gid < n_rows) && (q0 < bs) && (pos_lo >= ctx_lo0),
            (gid < n_rows) && (q1 < bs) && (pos_lo >= ctx_lo1),
            (gid + 8 < n_rows) && (q0 < bs) && (pos_hi >= ctx_lo0),
            (gid + 8 < n_rows) && (q1 < bs) && (pos_hi >= ctx_lo1));
        __syncthreads();
    }

    if (sp == 0) {
        for (int j0 = 0; j0 < bs; j0 += 16) {
            const int n_rows = min(16, bs - j0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(j0 + ld_row) * hkv + kh) * 128;
                const __nv_fp8_e4m3* src = (ld_kv == 0) ? (k_blk + off) : (v_blk + off);
                const uint4 raw = reinterpret_cast<const uint4*>(src)[ld_c8];
                __half2 hv[8];
                eng_unpack4_fp8_h2_hw(raw.x, &hv[0]);
                eng_unpack4_fp8_h2_hw(raw.y, &hv[2]);
                eng_unpack4_fp8_h2_hw(raw.z, &hv[4]);
                eng_unpack4_fp8_h2_hw(raw.w, &hv[6]);
                s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
                s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int j_lo = j0 + gid, j_hi = j0 + gid + 8;
            run_tc_tile(
                (gid < n_rows) && (q0 < bs) && (j_lo < blk_end0),
                (gid < n_rows) && (q1 < bs) && (j_lo < blk_end1),
                (gid + 8 < n_rows) && (q0 < bs) && (j_hi < blk_end0),
                (gid + 8 < n_rows) && (q1 < bs) && (j_hi < blk_end1));
            __syncthreads();
        }
    }

    if (gid == 0) {
        if (q0 < bs) {
            const int64_t idx0 = (static_cast<int64_t>(q0) * hq + h) * n_splits + sp;
            part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
            part_l[idx0] = l_i0;
        }
        if (q1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(q1) * hq + h) * n_splits + sp;
            part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
            part_l[idx1] = l_i1;
        }
    }
    // Reuse s_KV (8 KB = 8 warps * 2 tokens * 128 floats) for coalesced float4 part_o stores!
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int u0 = p * 2, u1 = u0 + 1;
        if (t0 + u0 >= bs) break;
        if (t4 == p) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_out[0 * 128 + d * 16 + gid]     = o0[d];
                s_out[0 * 128 + d * 16 + gid + 8] = o2[d];
                s_out[1 * 128 + d * 16 + gid]     = o1[d];
                s_out[1 * 128 + d * 16 + gid + 8] = o3[d];
            }
        }
        __syncwarp();
        const int64_t idx0 = (static_cast<int64_t>(t0 + u0) * hq + h) * n_splits + sp;
        reinterpret_cast<float4*>(part_o + idx0 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 0 * 128)[lane];
        if (t0 + u1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + u1) * hq + h) * n_splits + sp;
            reinterpret_cast<float4*>(part_o + idx1 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 1 * 128)[lane];
        }
        __syncwarp();
    }
}

// ============================================================================
// Stage 3A: Exact BF16 SWA=2048 Circular Ring Drafter KV Cache (10 MiB Constant @ 1M!)
//   - Eliminates FP8 draft KV quantization noise (loop fix #6)
//   - Constant 10 MiB VRAM regardless of context length (64K -> 1,048,576!)
// ============================================================================

__global__ void q4_draft_prep_qkv_rope_bf16_ring_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,      // [ENG_DR_RING_CAP, hkv, 128] if store_ctx else [max_dst, hkv, 128]
    __nv_bfloat16* __restrict__ v_out,
    const int32_t* __restrict__ d_pos_base,
    int M, int hq, int hkv, int max_dst, int store_ctx,
    int branch_mb = 0, int sink_pins = 0
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const int pos_base = *d_pos_base;
    const int pos = pos_base + ((branch_mb > 0) ? (t % branch_mb) : t);
    const int qkv_stride = store_ctx ? (2 * hkv * 128) : ((hq + 2 * hkv) * 128);
    __shared__ float sw[4], sr[128];

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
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
        const int dst_p = store_ctx
            ? ((sink_pins > 0)
                ? ((pos < sink_pins) ? pos : (sink_pins + ((pos - sink_pins) % (ENG_DR_RING_CAP - sink_pins))))
                : (pos & ENG_DR_RING_MASK))
            : t;
        if (store_ctx || dst_p < max_dst) {
            if (d < 64) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
                float ang = static_cast<float>(pos) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
                float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
                float x0 = sr[d], x1 = sr[d + 64];
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
            }
            v_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vsrc[d];
        }
    }
}

// WT-9 Track A1: 5-layer fused KV-only ring store.  Grid dim3(M, 5*hkv), Block 128.
// Identical math to calling q4_draft_prep_qkv_rope_bf16_ring_k(store_ctx=1) 5x, but
// reads the single packed [M, 5*2*hkv*128] dense output and writes all 5 layer rings.
__global__ void q4_draft_prep_qkv_rope_bf16_ring_5l_k(
    const __nv_bfloat16* __restrict__ qkv,     // [M, 5*2*hkv*128] packed KV slices
    const __nv_bfloat16* __restrict__ qnw0, const __nv_bfloat16* __restrict__ qnw1,
    const __nv_bfloat16* __restrict__ qnw2, const __nv_bfloat16* __restrict__ qnw3,
    const __nv_bfloat16* __restrict__ qnw4,
    const __nv_bfloat16* __restrict__ knw0, const __nv_bfloat16* __restrict__ knw1,
    const __nv_bfloat16* __restrict__ knw2, const __nv_bfloat16* __restrict__ knw3,
    const __nv_bfloat16* __restrict__ knw4,
    __nv_bfloat16* __restrict__ k_out,         // base for this slot (layer stride = ring_cap*hkv*128)
    __nv_bfloat16* __restrict__ v_out,
    const int32_t* __restrict__ d_pos_base,
    int M, int hq, int hkv, int ring_cap, int store_ctx, int sink_pins = 0
) {
    const int t = blockIdx.x;
    const int dl = blockIdx.y / hkv;
    const int kh = blockIdx.y - dl * hkv;
    const int d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    const __nv_bfloat16* q_nw = (dl == 0) ? qnw0 : (dl == 1) ? qnw1 : (dl == 2) ? qnw2 : (dl == 3) ? qnw3 : qnw4;
    const __nv_bfloat16* k_nw = (dl == 0) ? knw0 : (dl == 1) ? knw1 : (dl == 2) ? knw2 : (dl == 3) ? knw3 : knw4;
    (void)q_nw;
    const int pos_base = *d_pos_base;
    const int pos = pos_base + t;
    const int qkv_stride = 5 * 2 * hkv * 128;
    const int layer_stride = 2 * hkv * 128;
    __shared__ float sw[4], sr[128];

    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * qkv_stride + dl * layer_stride + kh * 128;
    const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * qkv_stride + dl * layer_stride + (hkv + kh) * 128;
    __nv_bfloat16* kbase = k_out + static_cast<int64_t>(dl) * ring_cap * hkv * 128;
    __nv_bfloat16* vbase = v_out + static_cast<int64_t>(dl) * ring_cap * hkv * 128;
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
    const int dst_p = store_ctx
        ? ((sink_pins > 0)
            ? ((pos < sink_pins) ? pos : (sink_pins + ((pos - sink_pins) % (ENG_DR_RING_CAP - sink_pins))))
            : (pos & ENG_DR_RING_MASK))
        : t;
    if (store_ctx) {
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            kbase[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            kbase[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
        vbase[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vsrc[d];
    }
}

__global__ void __launch_bounds__(256, 2)
q4_draft_attn_bf16_splitk_gqa8_ring_k(
    const __nv_bfloat16* __restrict__ q,       // [bs, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx,   // [ENG_DR_RING_CAP, 2, 128] circular ring!
    const __nv_bfloat16* __restrict__ v_ctx,   // [ENG_DR_RING_CAP, 2, 128] circular ring!
    const __nv_bfloat16* __restrict__ k_blk,   // [bs, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,   // [bs, 2, 128]
    float* __restrict__ part_o,                // [bs, 16, n_splits, 128]
    float* __restrict__ part_m,                // [bs, 16, n_splits]
    float* __restrict__ part_l,                // [bs, 16, n_splits]
    const int32_t* __restrict__ d_anchor_pos,
    int bs, int hq, int hkv, int sliding_window, int is_causal,
    int n_splits = ENG_DR_ATTN_SPLIT_K, int sink_pins = 0
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y; // 0..1
    const int t0 = blockIdx.z * 8;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int h = kh * 8 + wid;
    const int anchor_pos = *d_anchor_pos;
    const int eff_win = (sliding_window > 0 && sliding_window <= ENG_DR_RING_CAP) ? sliding_window : ENG_DR_RING_CAP;
    const int sink = (sink_pins > 0) ? sink_pins : 0;
    const int W_loc = (sink > 0) ? (eff_win - sink) : eff_win;

    const int blk_ctx_lo = max(sink, anchor_pos + t0 - W_loc + 1);
    const int ctx_len = max(0, anchor_pos - blk_ctx_lo);
    const int chunk = (ctx_len + n_splits - 1) / n_splits;
    const int p_start = blk_ctx_lo + sp * chunk;
    const int p_end = min(anchor_pos, p_start + chunk);

    if (p_start >= p_end && sp != 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int t = t0 + u;
            if (t < bs) {
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[8][2];
    const int t_q = t0 + gid;
    const __nv_bfloat16* qp = (t_q < bs) ? (q + (static_cast<int64_t>(t_q) * hq + h) * 128) : nullptr;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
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

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int ctx_lo0 = (q0 < bs) ? max(sink, anchor_pos + q0 - W_loc + 1) : (anchor_pos + 1);
    const int ctx_lo1 = (q1 < bs) ? max(sink, anchor_pos + q1 - W_loc + 1) : (anchor_pos + 1);
    const int blk_end0 = (q0 < bs) ? (is_causal ? (q0 + 1) : bs) : 0;
    const int blk_end1 = (q1 < bs) ? (is_causal ? (q1 + 1) : bs) : 0;

    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    __shared__ alignas(16) uint4 s_KV[2][16][16];
    __shared__ alignas(16) __half2 s_P[8][16][4];

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    const int ld_kv  = tid >> 7;        // 0 = K, 1 = V
    const int ld_tid = tid & 127;
    const int ld_row = ld_tid >> 3;     // 0..15
    const int ld_c8  = ld_tid & 7;      // 0..7 (8 * 16 BF16 = 128 elems -> 2 uint4s each!)
    const int sw_c4_0 = (ld_c8 * 2) ^ (ld_row & 7);
    const int sw_c4_1 = (ld_c8 * 2 + 1) ^ (ld_row & 7);

    auto load_bf16_16_to_smem = [&](const __nv_bfloat16* src) {
        const uint4 r0 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 0];
        const uint4 r1 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        __half2 hv[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            hv[i]     = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
            hv[4 + i] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
        }
        s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
    };

    auto run_tc_tile = [&](bool ok0_lo, bool ok1_lo, bool ok0_hi, bool ok1_hi) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            eng_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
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
            for (int d = 0; d < 8; ++d) {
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
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    };

    if (sp == 0 && sink > 0) {
        const int pref_end = min(anchor_pos, sink);
        #pragma unroll 1
        for (int p_tile = 0; p_tile < pref_end; p_tile += 16) {
            const int n_rows = min(16, pref_end - p_tile);
            if (ld_row < n_rows) {
                const int ring_p = p_tile + ld_row; // pos < sink -> slot == pos
                const int64_t off = (static_cast<int64_t>(ring_p) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            run_tc_tile(
                (gid < n_rows) && (q0 < bs),
                (gid < n_rows) && (q1 < bs),
                (gid + 8 < n_rows) && (q0 < bs),
                (gid + 8 < n_rows) && (q1 < bs));
            __syncthreads();
        }
    }

    #pragma unroll 1
    for (int p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = min(16, p_end - p_tile);
        if (ld_row < n_rows) {
            const int ring_p = (sink > 0)
                ? (sink + ((p_tile + ld_row - sink) % (ENG_DR_RING_CAP - sink)))
                : ((p_tile + ld_row) & ENG_DR_RING_MASK);
            const int64_t off = (static_cast<int64_t>(ring_p) * hkv + kh) * 128;
            load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
        } else {
            s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
        run_tc_tile(
            (gid < n_rows) && (q0 < bs) && (pos_lo >= ctx_lo0),
            (gid < n_rows) && (q1 < bs) && (pos_lo >= ctx_lo1),
            (gid + 8 < n_rows) && (q0 < bs) && (pos_hi >= ctx_lo0),
            (gid + 8 < n_rows) && (q1 < bs) && (pos_hi >= ctx_lo1));
        __syncthreads();
    }

    if (sp == 0) {
        for (int j0 = 0; j0 < bs; j0 += 16) {
            const int n_rows = min(16, bs - j0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(j0 + ld_row) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_blk + off) : (v_blk + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int j_lo = j0 + gid, j_hi = j0 + gid + 8;
            run_tc_tile(
                (gid < n_rows) && (q0 < bs) && (j_lo < blk_end0),
                (gid < n_rows) && (q1 < bs) && (j_lo < blk_end1),
                (gid + 8 < n_rows) && (q0 < bs) && (j_hi < blk_end0),
                (gid + 8 < n_rows) && (q1 < bs) && (j_hi < blk_end1));
            __syncthreads();
        }
    }

    if (gid == 0) {
        if (q0 < bs) {
            const int64_t idx0 = (static_cast<int64_t>(q0) * hq + h) * n_splits + sp;
            part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
            part_l[idx0] = l_i0;
        }
        if (q1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(q1) * hq + h) * n_splits + sp;
            part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
            part_l[idx1] = l_i1;
        }
    }
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int u0 = p * 2, u1 = u0 + 1;
        if (t0 + u0 >= bs) break;
        if (t4 == p) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_out[0 * 128 + d * 16 + gid]     = o0[d];
                s_out[0 * 128 + d * 16 + gid + 8] = o2[d];
                s_out[1 * 128 + d * 16 + gid]     = o1[d];
                s_out[1 * 128 + d * 16 + gid + 8] = o3[d];
            }
        }
        __syncwarp();
        const int64_t idx0 = (static_cast<int64_t>(t0 + u0) * hq + h) * n_splits + sp;
        reinterpret_cast<float4*>(part_o + idx0 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 0 * 128)[lane];
        if (t0 + u1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + u1) * hq + h) * n_splits + sp;
            reinterpret_cast<float4*>(part_o + idx1 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 1 * 128)[lane];
        }
        __syncwarp();
    }
}

// Fast Full-Vocab BF16 Argmax over exact logits [M, V] FP32 -> top1_packed [M] (for --debug-dump / --lm-head-mode full_bf16)
__global__ void q4_logits_argmax_f32_k(
    const float* __restrict__ logits, // [M, V]
    unsigned long long* __restrict__ top1_packed, // [M]
    int M, int V, int vocab_off = 0
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    const float* row = logits + static_cast<int64_t>(m) * V;
    float best_v = -1e30f;
    uint32_t best_id = 0u;
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_id = static_cast<uint32_t>(i); }
    }
    uint64_t pk = pack_max_val_id(best_v, static_cast<uint32_t>(vocab_off) + best_id);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uint64_t other = __shfl_xor_sync(0xffffffffu, pk, o);
        if (other > pk) pk = other;
    }
    __shared__ uint64_t sw[8];
    if (lane == 0) sw[wid] = pk;
    __syncthreads();
    if (wid == 0) {
        uint64_t v = (lane < 8) ? sw[lane] : 0ull;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, v, o);
            if (o2 > v) v = o2;
        }
        if (lane == 0) top1_packed[m] = v;
    }
}

// ============================================================================
// Stage 3C: ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov Kernels!
//   100.0% bit-exact to model_q4_dspark.py & q4_dspark16_loader.h!
// ============================================================================

// Add BF16 tensor in-place: dst[i] = bf16(dst[i] + add[i]) (for fc(tap5) + fc_hc4(hn_buf)!)
__global__ void q4_dspark_add_bf16_k(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ add,
    int64_t n_elems
) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 >= n_elems) return;
    uint4 dv = *reinterpret_cast<const uint4*>(dst + idx);
    uint4 av = *reinterpret_cast<const uint4*>(add + idx);
    __nv_bfloat162* db = reinterpret_cast<__nv_bfloat162*>(&dv);
    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 df = __bfloat1622float2(db[i]), af = __bfloat1622float2(ab[i]);
        db[i] = __floats2bfloat162_rn(df.x + af.x, df.y + af.y);
    }
    *reinterpret_cast<uint4*>(dst + idx) = dv;
}

// WT-9 Track A1: fuse q4_dspark_add_bf16_k + rmsnorm_h2048_k + had32_prerot.
// 1 CTA/row, 256 threads. Bit-identical to the 3-kernel sequence (X_sc == nullptr).
__global__ void q4_dspark_add_rmsnorm_had32_k(
    __nv_bfloat16* __restrict__ x,             // in/out [M, 2048]
    const __nv_bfloat16* __restrict__ add,     // nullable [M, 2048]
    const __nv_bfloat16* __restrict__ norm_w,  // [2048]
    __half2* __restrict__ out_h2,              // [M, 1024]
    int M, float eps, int do_had32
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;               // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t ro = static_cast<int64_t>(row) * 2048;
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float v = __bfloat162float(x[ro + idx]);
        if (add) {
            const float a = __bfloat162float(add[ro + idx]);
            v = __bfloat162float(__float2bfloat16_rn(v + a));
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
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const float wf = __bfloat162float(norm_w[idx]);
        x[ro + idx] = __float2bfloat16_rn(xf[p] * inv * wf);
    }
    if (!do_had32) return;

    // Exact replication of had32_prerot_k2048_scaled_k with X_sc == nullptr.
    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float v = __bfloat162float(x[ro + idx]);
        hv[p] = eng_had32_warp(v, lane);
        am = fmaxf(am, fabsf(hv[p]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sw[0] = fmaxf(v * (1.0f / 512.0f), 1e-6f);
    }
    __syncthreads();
    __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = hv[p]; // X_sc == nullptr -> inv = 1.0f
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
    }
}

// Compact tap_hc4 [M, 8192] along d_commit_path[0..L_commit-1] on non-identity tree commit
__global__ void q4_tap_hc4_compact_path_k(
    __nv_bfloat16* __restrict__ tap_hc4,      // [M, 8192]
    const int32_t* __restrict__ d_commit_path,
    int L_commit
) {
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c8 >= 8192 / 8) return;
    for (int step = 1; step < L_commit; ++step) {
        const int src_t = d_commit_path[step];
        if (src_t != step) {
            reinterpret_cast<uint4*>(tap_hc4 + static_cast<int64_t>(step) * 8192)[c8] =
                reinterpret_cast<const uint4*>(tap_hc4 + static_cast<int64_t>(src_t) * 8192)[c8];
        }
    }
}

// Precompute ONCE across all K draft slots:
//   row 0..255:   d_hp[j, r]   = bf16(dot(sel_hidden_proj[r], pred_h[j]))
//   row 256..319: d_q34[j, g]  = dot(eng_q_proj[g], pred_h[j])
//   row 320..383: d_q56[j, g]  = dot(eng_q_proj_56[g], pred_h[j])
// Grid: dim3(K, has_engram ? 384 : 256), Block: 128 (16 elems/thread = 2048!).
__global__ void q4_dspark_prep_slot_projs_k(
    const __nv_bfloat16* __restrict__ pred_h,          // [K, 2048] (dr_h_norm + 2048)
    const __nv_bfloat16* __restrict__ sel_hidden_proj, // [256, 2048]
    const __nv_bfloat16* __restrict__ eng_q_proj,      // nullable [64, 2048]
    const __nv_bfloat16* __restrict__ eng_q_proj_56,   // nullable [64, 2048]
    float* __restrict__ d_hp,                          // [K, 256]
    float* __restrict__ d_q34,                         // nullable [K, 64]
    float* __restrict__ d_q56,                         // nullable [K, 64]
    int K
) {
    const int j   = blockIdx.x;
    const int row = blockIdx.y; // 0..383
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5, lane = tid & 31;
    if (j >= K) return;

    const __nv_bfloat16* w_row = nullptr;
    if (row < 256) {
        w_row = sel_hidden_proj + static_cast<int64_t>(row) * 2048;
    } else if (row < 320) {
        if (!eng_q_proj) return;
        w_row = eng_q_proj + static_cast<int64_t>(row - 256) * 2048;
    } else {
        if (!eng_q_proj_56) return;
        w_row = eng_q_proj_56 + static_cast<int64_t>(row - 320) * 2048;
    }

    const uint4* hp4 = reinterpret_cast<const uint4*>(pred_h + static_cast<int64_t>(j) * 2048);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = p * 128 + tid;
        const uint4 hv = hp4[c8];
        const uint4 wv = wp4[c8];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb[i]), wf = __bfloat1622float2(wb[i]);
            acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
        }
    }
    acc = eng_warp_sum(acc);
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        if (row < 256) {
            d_hp[j * 256 + row] = __bfloat162float(__float2bfloat16_rn(tot));
        } else if (row < 320) {
            d_q34[j * 64 + (row - 256)] = tot;
        } else {
            d_q56[j * 64 + (row - 320)] = tot;
        }
    }
}

// Exact 62-bit Dual-Gated 8-Table WideEngram-56 + Context-Modulated Markov Vector for slot j!
// Grid: (1), Block: 256 (exact selector_rank=256!). Outputs symmetric INT8 d_ei8[256] + d_esc[0]!
__device__ __forceinline__ uint64_t q4_eng_mix62(uint64_t x, uint64_t p1, uint64_t p2, uint64_t sm) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x * p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & sm;
}

__device__ __forceinline__ uint64_t q4_eng_chain62(uint64_t prev_key, uint64_t tok18, uint64_t seed, uint64_t mul) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    uint64_t x = ((prev_key ^ seed) * mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

// Shared 256-thread Device Helper: Exact 62-bit Dual-Gated 8-Table WideEngram-56 + Context-Modulated Markov Vector
// Quantizes e_r[0..255] -> symmetric INT8 out_ei8[256] + out_esc! (Uses caller-provided SMEM scratch!)
__device__ __forceinline__ void q4_dspark_compute_engram_i8_cta(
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

        if (act && rr < 64) {
            const __nv_bfloat16* kr = eng_k_proj + rr * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[rr] = sum;
        } else if (act && rr < 128) {
            const int g = rr - 64;
            const __nv_bfloat16* kr = eng_k_proj_56 + g * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
            }
            s_k56[g] = sum;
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

// Engine V5.1: 2-Pass Iterative Diffusion Denoising Prep Kernel (ZERO sync, 100% CUDA-graphable!)
// Unmasks Pass-1 predicted tokens [0..u_unmask-1] into d_dr_tok_ids[1..u_unmask] and shifts d_hist_cur!
__global__ void q4_dspark_prep_pass2_k(
    int32_t*       __restrict__ d_dr_tok_ids,  // [bs] (0=anchor, 1..u=draft[0..u-1], u+1..bs-1=mask_id)
    const int32_t* __restrict__ d_draft_toks,  // [K_depth] from Pass 1
    const int32_t* __restrict__ d_hist_init,   // [5] = {t5, t4, t3, t2, anchor}
    int32_t*       __restrict__ d_hist_cur,    // [5] shifted by u_unmask tokens for j = u_unmask!
    int32_t mask_id, int bs, int u_unmask
) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < u_unmask && (1 + i) < bs; ++i) {
        d_dr_tok_ids[1 + i] = d_draft_toks[i];
    }
    for (int i = 1 + u_unmask; i < bs; ++i) {
        d_dr_tok_ids[i] = mask_id;
    }
    int32_t h[5];
    #pragma unroll
    for (int k = 0; k < 5; ++k) h[k] = d_hist_init[k];
    for (int i = 0; i < u_unmask; ++i) {
        h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = h[4]; h[4] = d_draft_toks[i];
    }
    #pragma unroll
    for (int k = 0; k < 5; ++k) d_hist_cur[k] = h[k];
}

__global__ void q4_dspark_engram56_markov_vec_k(
    const float* __restrict__ d_hp,                // [K, 256]
    const float* __restrict__ d_q34,               // nullable [K, 64]
    const float* __restrict__ d_q56,               // nullable [K, 64]
    const __nv_bfloat16* __restrict__ sel_pred_cb, // [248320, 256]
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,    // nullable [64, 256]
    const __nv_bfloat16* __restrict__ eng_k_proj_56, // nullable [64, 256]
    float gate_scale, float gate_bias,
    float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ d_hist_init,       // [5] = {t5, t4, t3, t2, t1} (copied when j==0!)
    int32_t* __restrict__ d_hist_cur,              // [5] rolling history
    int8_t* __restrict__ d_ei8,                    // [256] quantized INT8 vector
    float* __restrict__ d_esc,                     // [1] FP32 scale
    int j
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int r = threadIdx.x; // 0..255
    if (j == 0 && r < 5) d_hist_cur[r] = d_hist_init[r];
    __syncthreads();

    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10];
    float esc = 1e-8f;
    q4_dspark_compute_engram_i8_cta(
        d_hp, d_q34, d_q56, sel_pred_cb,
        e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
        eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
        slots_34, slots_56,
        d_hist_cur[0], d_hist_cur[1], d_hist_cur[2], d_hist_cur[3], d_hist_cur[4],
        j, r, s_e34, s_e56, s_k34, s_k56, s_sw, d_ei8, esc);
    if (r == 0) d_esc[0] = esc;
}

// Fast INT8 DP4A Markov + Base Unary Logit Scoring + Exact Per-CTA Top-8 & LogSumExp (Stage 1 of 2)!
// sm_120a Wave 4A: Grid(128), Block(256) = 8 warps x 32 rows = 256 rows/CTA, peeled preload, 0-branch loop, reg top-8!
__global__ void __launch_bounds__(256, 3)
q4_dspark_dp4a_score_topk_k(
    const __nv_bfloat16* __restrict__ base_bf16,  // [K, V_sub]
    const int8_t* __restrict__ sel_succ_i8,       // [V_mk, 256]
    const float* __restrict__ sel_succ_sc,        // [V_mk]
    const int8_t* __restrict__ d_ei8,             // [256]
    const float* __restrict__ d_esc,              // [1]
    int32_t* __restrict__ d_blk_ids,              // [n_blks, 8]
    float* __restrict__ d_blk_vals,               // [n_blks, 8]
    float* __restrict__ d_blk_max,                // [n_blks]
    float* __restrict__ d_blk_sum,                // [n_blks]
    int j, int V_sub, float inv_temp = 1.0f, int V_mk = 32768, float ext_bias = -0.65f
) {
    const int blk  = blockIdx.x;  // 0..n_blks-1 (256 rows/CTA)
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const __nv_bfloat16* brow = base_bf16 + static_cast<int64_t>(j) * V_sub;
    constexpr int rows_per_blk = 256;
    const int v_blk0 = blk * rows_per_blk;
    const int v_blk1 = min(V_sub, v_blk0 + rows_per_blk);
    const int n_loc  = max(0, v_blk1 - v_blk0);

    __shared__ float s_lg[256];
    if (v_blk0 < V_mk) {
        constexpr int rpw = 32;
        const int v0 = v_blk0 + wid * rpw;
        const int v1 = min(min(v_blk1, V_mk), v0 + rpw);

        // Preload first Q4_DSPARK_PRELOAD_ROWS rows BEFORE PDL wait (overlaps with 1-CTA engram56_markov_vec!)
        const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
        const uint2 w2_pre0 = (v0 < v1)     ? s8_base[static_cast<int64_t>(v0) * 32 + lane] : make_uint2(0, 0);
        const uint2 w2_pre1 = (v0 + 1 < v1) ? s8_base[static_cast<int64_t>(v0 + 1) * 32 + lane] : make_uint2(0, 0);
#if Q4_DSPARK_PRELOAD_ROWS >= 4
        const uint2 w2_pre2 = (v0 + 2 < v1) ? s8_base[static_cast<int64_t>(v0 + 2) * 32 + lane] : make_uint2(0, 0);
        const uint2 w2_pre3 = (v0 + 3 < v1) ? s8_base[static_cast<int64_t>(v0 + 3) * 32 + lane] : make_uint2(0, 0);
#endif

        ENG_PDL_WAIT();
        const float e_sc = d_esc[0];
        const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8)[lane];
        const int e_p0 = static_cast<int>(e2.x);
        const int e_p1 = static_cast<int>(e2.y);

        auto eval_row = [&](int v, const uint2& w2) {
            int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
            acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) {
                const float raw = __bfloat162float(brow[v]) + static_cast<float>(acc) * sel_succ_sc[v] * e_sc;
                s_lg[v - v_blk0] = raw * inv_temp;
            }
        };
        if (v0 < v1)     eval_row(v0, w2_pre0);
        if (v0 + 1 < v1) eval_row(v0 + 1, w2_pre1);
#if Q4_DSPARK_PRELOAD_ROWS >= 4
        if (v0 + 2 < v1) eval_row(v0 + 2, w2_pre2);
        if (v0 + 3 < v1) eval_row(v0 + 3, w2_pre3);
        const int v_start = v0 + 4;
#else
        const int v_start = v0 + 2;
#endif
        #pragma unroll 4
        for (int v = v_start; v < v1; ++v) {
            eval_row(v, s8_base[static_cast<int64_t>(v) * 32 + lane]);
        }
        if (v_blk0 + tid >= V_mk && tid < n_loc) {
            s_lg[tid] = (__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp;
        }
        if (tid >= n_loc) s_lg[tid] = -1e30f;
    } else {
        // Extended BPE prose rows (v >= V_mk): exact frozen lm_head unary logits + calibrated out-of-Markov prior!
        ENG_PDL_WAIT();
        s_lg[tid] = (tid < n_loc) ? ((__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp) : -1e30f;
    }
    __syncthreads();

    // 1 element/thread in registers -> ZERO redundant SMEM reads!
    float my_v = s_lg[tid];
    float lmax = my_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];
    __syncthreads(); // all readers finish before sw is reused

    float lsum = (tid < n_loc) ? __expf(my_v - cmax) : 0.0f;
    lsum = eng_warp_sum(lsum);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            d_blk_max[blk] = cmax;
            d_blk_sum[blk] = s;
        }
    }

    // Separate successive writes of warp winners from prior readers.
    __shared__ uint64_t sw_pk[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
        __syncthreads();
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
        if (tid == best_loc) {
            d_blk_ids[blk * 8 + k]  = v_blk0 + best_loc;
            d_blk_vals[blk * 8 + k] = my_v;
            my_v = -1e30f;
        }
    }
    ENG_PDL_TRIGGER();
}

// Stage 2 of 2: Exact Global Top-K_cand (up to 32) + Full-32768 Log-Softmax + Target-Aligned top_k/top_p Spine Sample
//   + Direct d_draft_toks / d_q_ids / d_q_probs / d_q_lens / d_dr_top1_probs + Rolling Hist Update!
// Grid: (1), Block: 128 (< 2 us!). Conditions slot j+1 WideEngram-56 + Markov on EXACT drafted token!
// WT-9 Track A2: optional fused WideEngram-56 + Markov vector for slot (j+1) computed in the
// tail of this CTA once thread 0 has shifted d_hist_cur. Block must be 256 when enable != 0.
struct DsEngramFuseArgs {
    const float* d_hp;
    const float* d_q34;
    const float* d_q56;
    const __nv_bfloat16* sel_pred_cb;
    const __nv_bfloat16* e3_0;
    const __nv_bfloat16* e3_1;
    const __nv_bfloat16* e4_0;
    const __nv_bfloat16* e4_1;
    const __nv_bfloat16* e5_0;
    const __nv_bfloat16* e5_1;
    const __nv_bfloat16* e6_0;
    const __nv_bfloat16* e6_1;
    const __nv_bfloat16* eng_k_proj;
    const __nv_bfloat16* eng_k_proj_56;
    float gate_scale, gate_bias, gate_scale_56, gate_bias_56;
    int slots_34, slots_56;
    int8_t* d_ei8;
    float* d_esc;
    int j_next;
    int enable;
};

__global__ void q4_dspark_topk_reduce_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_blk_ids,     // [128, 8]
    const float* __restrict__ d_blk_vals,      // [128, 8]
    const float* __restrict__ d_blk_max,       // [128]
    const float* __restrict__ d_blk_sum,       // [128]
    const int32_t* __restrict__ d_sub_ids,     // [32768]
    int32_t* __restrict__ d_hist_cur,          // [5] updated in-place for slot j+1!
    int32_t* __restrict__ dr_cand_ids,         // [K_depth, K_cand]
    int32_t* __restrict__ d_ds_cand_sub_ids,   // [K_depth, K_cand] sub-vocab idx for multi-step DT-Fork!
    float* __restrict__ dr_cand_lprobs,        // [K_depth, K_cand] (exact full-32K log-probs!)
    int32_t* __restrict__ d_ds_spine_pick,     // [K_depth] picked candidate idx in 0..K_cand-1 (-1 if TAGE)
    int32_t* __restrict__ d_draft_toks,        // [K_depth]
    int32_t* __restrict__ d_q_ids,             // [K_depth, 32]
    double* __restrict__ d_q_probs,            // [K_depth, 32]
    int32_t* __restrict__ d_q_lens,            // [K_depth]
    float* __restrict__ d_dr_top1_probs,       // [K_depth]
    int j, int K_cand, float temperature, int top_k, float top_p, uint64_t fallback_seed,
    const SessionTageSlot* __restrict__ d_tage_tbl = nullptr,
    float tage_scale = 0.0f, int tage_min_l = 3,
    float* __restrict__ d_dr_conf_probs = nullptr,
    int n_blks = 128,
    float* __restrict__ d_dr_res_gain = nullptr,
    DsEngramFuseArgs eng_fuse = DsEngramFuseArgs{}
) {
    ENG_PDL_WAIT();
    const int tid  = threadIdx.x; // 0..((n_blks+31)&~31)-1 (up to 511)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = (n_blks + 31) >> 5;

    // 1. Exact global max & log_Z across all n_blks blocks (= full V_sub vocab, up to 128K!)
    const float bmax = (tid < n_blks) ? d_blk_max[tid] : -1e30f;
    const float bsum = (tid < n_blks) ? d_blk_sum[tid] : 0.0f;
    float gmax = bmax;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
    __shared__ float sw[16];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];
    __syncthreads();

    float gsum = (tid < n_blks) ? (bsum * __expf(bmax - global_max)) : 0.0f;
    gsum = eng_warp_sum(gsum);
    if (lane == 0) sw[wid] = gsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < n_warps) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sw[0] = global_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float log_Z = sw[0];

    // 2. sm_120a O(1)-Per-Thread Sorted-Head Global Top-K_cand!
    // Each CTA blk = tid already outputs d_blk_vals[tid*8 + 0..7] sorted descending.
    __shared__ uint64_t sw_pk[16];
    __shared__ int32_t s_top_sub[32];
    __shared__ int32_t s_top_id[32];
    __shared__ float   s_top_lp[32];
    int ptr = 0;
    float head_v = (tid < n_blks) ? d_blk_vals[tid * 8] : -1e30f;

    for (int k = 0; k < K_cand; ++k) {
        uint64_t pk = pack_max_val_id(head_v, static_cast<uint32_t>(tid * 8 + ptr));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        for (int w = 1; w < n_warps; ++w) {
            if (sw_pk[w] > best) best = sw_pk[w];
        }
        __syncthreads();
        const int best_idx = static_cast<int>(best & 0xFFFFFFFFull);
        const int win_blk  = best_idx >> 3;
        if (tid == win_blk && tid < n_blks) {
            s_top_sub[k] = best_idx;
            s_top_lp[k]  = head_v - log_Z;
            ++ptr;
            head_v = (ptr < 8) ? d_blk_vals[tid * 8 + ptr] : -1e30f;
        }
    }
    __syncthreads();
    // Parallel fetch of all K_cand sub_v + full_id in 1 latency instead of K_cand serial loads!
    if (tid < K_cand) {
        const int sub_v   = d_blk_ids[s_top_sub[tid]];
        const int full_id = d_sub_ids[sub_v];
        s_top_id[tid] = full_id;
        dr_cand_ids[j * K_cand + tid] = full_id;
        if (d_ds_cand_sub_ids) d_ds_cand_sub_ids[j * K_cand + tid] = sub_v;
        dr_cand_lprobs[j * K_cand + tid] = s_top_lp[tid];
    }
    __syncthreads();

    // W20 conditional proposal. The primary is the first race winner of
    // Wave 29 detail::propose, with independent counters per depth. Rolling
    // DSpark history uses this winner before computing the next q row.
    const bool race32=K_cand==32 && temperature>0.f && !d_tage_tbl &&
                      d_q_ids && d_q_probs && d_q_lens;
    int race_pick=0;
    double race_mass=0.;
    if(race32 && wid==0) {
        uint64_t key=(d_meta?d_meta->seed:fallback_seed)^0x747265652d6c6576ULL;
        uint64_t draw=d_meta?d_meta->step_idx:0ULL;
        uint4 r=philox4x32_10(key,draw,(uint64_t(lane)<<32)|uint64_t(j*4));
        double uniform=(double((uint64_t(r.x)<<20)|(r.y>>12))+.5)*0x1p-52;
        double w=fmax(0x1p-500,exp(double(s_top_lp[lane])-double(s_top_lp[0])));
        double z=w;
        #pragma unroll
        for(int d=16;d;d>>=1)z+=__shfl_xor_sync(0xffffffffu,z,d);
        double q=w/z;
        d_q_ids[j*32+lane]=s_top_id[lane];
        d_q_probs[j*32+lane]=q;
        if(!lane)d_q_lens[j]=32;
        double mine=log(-log(uniform))-log(q),best=mine;
        #pragma unroll
        for(int d=16;d;d>>=1)best=fmin(best,__shfl_xor_sync(0xffffffffu,best,d));
        race_pick=__ffs(__ballot_sync(0xffffffffu,mine==best))-1;
        race_mass=__shfl_sync(0xffffffffu,q,race_pick);
        __syncwarp();
    }

    // 3. Exact Target-Aligned (top_k + top_p) Temperature-Calibrated Sampling (or Greedy) + Rolling History!
    if (tid == 0) {
        const uint64_t seed = d_meta ? d_meta->seed : fallback_seed;
        const uint64_t sidx = d_meta ? d_meta->step_idx : 0ull;
        int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
        const int hit_l = (d_tage_tbl && tage_scale > 0.0f)
            ? tage_probe_longest(d_tage_tbl, d_hist_cur[4], d_hist_cur[3], d_hist_cur[2], d_hist_cur[1],
                                 tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam)
            : 0;

        int32_t chosen_tok = s_top_id[0];
        int pick_k = 0;
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));

        if (race32) {
            pick_k=race_pick;
            chosen_tok=s_top_id[pick_k];
            top1_p=fminf(1.f,fmaxf(1.e-4f,float(race_mass)));
        } else if (temperature > 0.0f) {
            int32_t qids[32];
            double  qprb[32];
            const int K_eff = K_cand; // NEVER truncate ql to 1 (breaks gpu_verify_ubtree_k ql0 > 1 & Sun Block!)
            float zf = 0.0f;
            float qf[32];
            for (int k = 0; k < K_eff; ++k) {
                qids[k] = s_top_id[k];
                qf[k] = __expf(s_top_lp[k]);
                zf += qf[k];
            }
            const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(K_eff));
            for (int k = 0; k < K_eff; ++k) qprb[k] = static_cast<double>(qf[k] * inv_zf);
            int ql = K_eff;

            if (hit_l >= tage_min_l && mlam > 0.0f) {
                tage_mix_into_top32(qids, qprb, ql, mlam, mt0, mw0, mt1, mw1);
            }
            if (d_q_ids && d_q_probs && d_q_lens) {
                for (int k = 0; k < ql; ++k) {
                    d_q_ids[j * 32 + k]   = qids[k];
                    d_q_probs[j * 32 + k] = qprb[k];
                }
                d_q_lens[j] = ql;
            }
            const double u = q4_rng_u01_f64(seed, sidx, Q4_RNG_DRAFT, static_cast<uint32_t>(j));
            double cum = 0.0;
            int pick_q = ql - 1;
            for (int k = 0; k < ql; ++k) {
                cum += qprb[k];
                if (u <= cum) { pick_q = k; break; }
            }
            chosen_tok = qids[pick_q];
            top1_p = fminf(1.0f, fmaxf(1e-4f, static_cast<float>(qprb[pick_q])));
            pick_k = -1;
            for (int k = 0; k < K_cand; ++k) {
                if (s_top_id[k] == chosen_tok) { pick_k = k; break; }
            }
        } else {
            if (hit_l >= tage_min_l && mlam >= 0.45f && mt0 >= 0 && mt0 < Q4Plan::VOCAB_SIZE) {
                chosen_tok = mt0;
                top1_p = fmaxf(top1_p, mlam);
                pick_k = -1;
                for (int k = 0; k < K_cand; ++k) if (s_top_id[k] == chosen_tok) { pick_k = k; break; }
            }
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[j * 32 + 0]   = chosen_tok;
                d_q_probs[j * 32 + 0] = 1.0;
                d_q_lens[j] = 1;
            }
        }

        d_draft_toks[j] = chosen_tok;
        if (d_dr_top1_probs) d_dr_top1_probs[j] = top1_p;
        if (d_dr_conf_probs) {
            // Temperature-invariant calibrated confidence (evaluates drafter top-K sharpness at T_ref = max(T, 0.85))
            float p_conf = top1_p;
            if (temperature > 0.0f && temperature < 0.85f) {
                const float alpha = temperature * (1.0f / 0.85f);
                const float lp0 = s_top_lp[0];
                float zc = 0.0f;
                for (int k = 0; k < K_cand; ++k) zc += __expf((s_top_lp[k] - lp0) * alpha);
                if (pick_k >= 0) {
                    p_conf = __expf((s_top_lp[pick_k] - lp0) * alpha) / fmaxf(zc, 1e-12f);
                }
            }
            d_dr_conf_probs[j] = fminf(1.0f, fmaxf(1e-4f, p_conf));
        }
        if (d_ds_spine_pick) d_ds_spine_pick[j] = pick_k;

        if (d_dr_res_gain) {
            // Decoupled-temperature Bayesian residual win ratio for best unused runner-up fork at position j
            const float t_base = (temperature > 0.0f) ? temperature : 1.0f;
            const float t_tgt  = (d_meta && d_meta->pad_temp > 0.0f) ? d_meta->pad_temp : 0.75f;
            const float t_eff  = fmaxf(t_tgt, 1.05f);
            const float a_eff  = t_base / t_eff;
            const float lp0_e  = s_top_lp[0];
            float z_eff = 0.0f, raw_mass = 0.0f;
            for (int k = 0; k < K_cand; ++k) {
                z_eff    += __expf((s_top_lp[k] - lp0_e) * a_eff);
                raw_mass += __expf(s_top_lp[k]);
            }
            const float mass_cap = fminf(1.0f, fmaxf(0.15f, raw_mass));
            const float inv_ze   = 1.0f / fmaxf(z_eff, 1e-12f);
            const int ql_cur     = d_q_lens ? d_q_lens[j] : 1;
            float z_ov = 0.0f;
            float p_eff_arr[32];
            float q0_arr[32];
            for (int k = 0; k < K_cand; ++k) {
                const int32_t tk = s_top_id[k];
                const float pe = (__expf((s_top_lp[k] - lp0_e) * a_eff) * inv_ze) * mass_cap;
                float q0 = 0.0f;
                if (ql_cur <= 1) {
                    q0 = (tk == chosen_tok) ? 1.0f : 0.0f;
                } else if (d_q_ids && d_q_probs) {
                    for (int m = 0; m < ql_cur; ++m) {
                        if (d_q_ids[j * 32 + m] == tk) { q0 = static_cast<float>(d_q_probs[j * 32 + m]); break; }
                    }
                }
                p_eff_arr[k] = pe;
                q0_arr[k]    = q0;
                z_ov += fminf(pe, q0);
            }
            const float z_res_f = fmaxf(1e-5f, 1.0f - z_ov);
            float best_r = 0.0f;
            for (int k = 0; k < K_cand; ++k) {
                if (s_top_id[k] == chosen_tok) continue;
                const float wr = fmaxf(0.0f, p_eff_arr[k] - q0_arr[k]);
                const float ratio = wr / z_res_f;
                if (ratio > best_r) best_r = ratio;
            }
            d_dr_res_gain[j] = fminf(0.95f, best_r);
        }

        // Shift rolling 5-token history with the EXACT drafted token for slot j+1!
        d_hist_cur[0] = d_hist_cur[1];
        d_hist_cur[1] = d_hist_cur[2];
        d_hist_cur[2] = d_hist_cur[3];
        d_hist_cur[3] = d_hist_cur[4];
        d_hist_cur[4] = chosen_tok;
    }

    // WT-9 Track A2: fused WideEngram-56 + Markov vector for slot (j+1) in this CTA.
    if (eng_fuse.enable) {
        __threadfence();  // make thread 0's d_hist_cur shift visible block-wide
        __syncthreads(); // publish d_hist_cur shift from thread 0
        __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[16];
        float esc = 1e-8f;
        q4_dspark_compute_engram_i8_cta(
            eng_fuse.d_hp, eng_fuse.d_q34, eng_fuse.d_q56, eng_fuse.sel_pred_cb,
            eng_fuse.e3_0, eng_fuse.e3_1, eng_fuse.e4_0, eng_fuse.e4_1,
            eng_fuse.e5_0, eng_fuse.e5_1, eng_fuse.e6_0, eng_fuse.e6_1,
            eng_fuse.eng_k_proj, eng_fuse.eng_k_proj_56,
            eng_fuse.gate_scale, eng_fuse.gate_bias, eng_fuse.gate_scale_56, eng_fuse.gate_bias_56,
            eng_fuse.slots_34, eng_fuse.slots_56,
            d_hist_cur[0], d_hist_cur[1], d_hist_cur[2], d_hist_cur[3], d_hist_cur[4],
            eng_fuse.j_next, tid,
            s_e34, s_e56, s_k34, s_k56, s_sw, eng_fuse.d_ei8, esc);
        if (tid == 0) eng_fuse.d_esc[0] = esc;
        __threadfence(); // publish fused engram writes before PDL trigger
    }
    ENG_PDL_TRIGGER();
}

// ============================================================================================
// Astra Turn-3 §4: Parallel Unary Top-256 Shortlist + 1-CTA Fused DP4A Markov + Engram-56!
// Cuts 15-slot serial Markov scan from 125.8 MB (30 kernel launches) -> 0.98 MB (128x smaller!).
// ============================================================================================
// Pass A: Grid(n_blks, k_cnt), Block(256). Extracts per-256-row block top-4 + block max & exp-sum in ONE parallel launch across all k_cnt slots!
__global__ void __launch_bounds__(256, 4)
q4_dspark_unary_blk_top4_k(
    const __nv_bfloat16* __restrict__ base_bf16, // [K, V_sub]
    int32_t* __restrict__ d_sl_blk_ids,          // [K, n_blks, 4]
    float*   __restrict__ d_sl_blk_vals,         // [K, n_blks, 4]
    float*   __restrict__ d_sl_blk_max,          // [K, n_blks]
    float*   __restrict__ d_sl_blk_sum,          // [K, n_blks]
    int j_start, int V_sub, int V_mk, float ext_bias, int n_blks
) {
    const int blk = blockIdx.x;
    const int s   = blockIdx.y;
    const int j   = j_start + s;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int v = blk * 256 + tid;
    float my_v = -1e30f;
    if (v < V_sub) {
        my_v = __bfloat162float(base_bf16[static_cast<int64_t>(j) * V_sub + v]) + ((v >= V_mk) ? ext_bias : 0.0f);
    }

    float lmax = my_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];
    __syncthreads();

    float lsum = (v < V_sub) ? __expf(my_v - cmax) : 0.0f;
    lsum = eng_warp_sum(lsum);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            d_sl_blk_max[s * n_blks + blk] = cmax;
            d_sl_blk_sum[s * n_blks + blk] = sm;
        }
    }

    __shared__ uint64_t sw_pk[8];
    const int out_base = (s * n_blks + blk) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint64_t pk = pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
    __syncthreads();
        if (tid == best_loc) {
            d_sl_blk_ids[out_base + k]  = (v < V_sub) ? v : 0;
            d_sl_blk_vals[out_base + k] = my_v;
            my_v = -1e30f;
        }
    }
}

// Pass B: Grid(k_cnt), Block(256). Merges n_blks x 4 unary candidates into Top-256 sub-vocab IDs + unary tail_logZ per slot!
__global__ void q4_dspark_unary_merge_top256_k(
    const int32_t* __restrict__ d_sl_blk_ids,  // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_vals, // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_max,  // [K, n_blks]
    const float*   __restrict__ d_sl_blk_sum,  // [K, n_blks]
    int32_t*       __restrict__ d_sl_sub256,   // [K, 256]
    float*         __restrict__ d_sl_uval256,  // [K, 256]
    float*         __restrict__ d_sl_tail_max, // [K]
    float*         __restrict__ d_sl_tail_sum, // [K] (unary Z_all - Z_top256 at T=1)
    int j_start, int n_blks
) {
    const int s    = blockIdx.x;
    const int j    = j_start + s;
    const int tid  = threadIdx.x; // 0..255 (handles up to 512 blks via 2 elems/thread!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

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
    __shared__ float s_top_sum;
    s_hist[tid] = 0;
    if (tid == 0) { s_bcut = 255; s_lt_cnt = 0; s_eq_cnt = 0; s_top_sum = 0.0f; }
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

    for (int idx = tid; idx < n_cand; idx += 256) {
        const float v = d_sl_blk_vals[base_off + idx];
        if (v > -1e20f) {
            const float d = u_max - v;
            const int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
            if (b < bcut) {
                const int pos = atomicAdd(&s_lt_cnt, 1);
                if (pos < 256) {
                    d_sl_sub256[j * 256 + pos]  = d_sl_blk_ids[base_off + idx];
                    d_sl_uval256[j * 256 + pos] = v;
                }
            }
        }
    }
    __syncthreads();
    const int need_eq = max(0, 256 - min(256, s_lt_cnt));
    if (need_eq > 0) {
        for (int idx = tid; idx < n_cand; idx += 256) {
            const float v = d_sl_blk_vals[base_off + idx];
            if (v > -1e20f) {
                const float d = u_max - v;
                const int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
                if (b == bcut) {
                    const int eqp = atomicAdd(&s_eq_cnt, 1);
                    if (eqp < need_eq) {
                        const int pos = min(256, s_lt_cnt) + eqp;
                        d_sl_sub256[j * 256 + pos]  = d_sl_blk_ids[base_off + idx];
                        d_sl_uval256[j * 256 + pos] = v;
                    }
                }
            }
        }
        __syncthreads();
    }
    const int n_filled = min(256, min(256, s_lt_cnt) + min(need_eq, s_eq_cnt));
    if (tid >= n_filled) {
        d_sl_sub256[j * 256 + tid]  = 0;
        d_sl_uval256[j * 256 + tid] = -1e30f;
    }
    __syncthreads();
    float t_exp = (tid < n_filled) ? __expf(d_sl_uval256[j * 256 + tid] - u_max) : 0.0f;
    t_exp = eng_warp_sum(t_exp);
    if (lane == 0) sw[wid] = t_exp;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            d_sl_tail_max[j] = u_max;
            d_sl_tail_sum[j] = fmaxf(0.0f, u_tot_sum - sm);
        }
    }
}

__global__ void w8_stable_shortlist_k(
    const int32_t* __restrict__ d_sl_blk_ids,  // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_vals, // [K, n_blks, 4]
    const float*   __restrict__ d_sl_blk_max,  // [K, n_blks]
    const float*   __restrict__ d_sl_blk_sum,  // [K, n_blks]
    int32_t*       __restrict__ d_sl_sub256,   // [K, 256]
    float*         __restrict__ d_sl_uval256,  // [K, 256]
    float*         __restrict__ d_sl_tail_max, // [K]
    float*         __restrict__ d_sl_tail_sum, // [K] (unary Z_all - Z_top256 at T=1)
    int j_start, int n_blks
) {
    const int s    = blockIdx.x;
    const int j    = j_start + s;
    const int tid  = threadIdx.x; // 0..255 (handles up to 512 blks via 2 elems/thread!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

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
    __shared__ float s_top_sum;
    s_hist[tid] = 0;
    if (tid == 0) { s_bcut = 255; s_lt_cnt = 0; s_eq_cnt = 0; s_top_sum = 0.0f; }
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
                d_sl_sub256[j * 256 + pos] = d_sl_blk_ids[src];
                d_sl_uval256[j * 256 + pos] = d_sl_blk_vals[src];
            }
        }
    }
    const int n_filled = min(256, min(256, s_lt_cnt) + min(need_eq, s_eq_cnt));
    if (tid >= n_filled) {
        d_sl_sub256[j * 256 + tid]  = 0;
        d_sl_uval256[j * 256 + tid] = -1e30f;
    }
    __syncthreads();
    float t_exp = (tid < n_filled) ? __expf(d_sl_uval256[j * 256 + tid] - u_max) : 0.0f;
    t_exp = eng_warp_sum(t_exp);
    if (lane == 0) sw[wid] = t_exp;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            d_sl_tail_max[j] = u_max;
            d_sl_tail_sum[j] = fmaxf(0.0f, u_tot_sum - sm);
        }
    }
}

// Pass C (Serial 1-CTA Fused DP4A Markov + Top-K_cand + Calibrated Confidence + Fused Next-Slot Engram-56!):
// Grid(1), Block(256): 8 warps x 32 candidates = ALL 256 shortlisted candidates scored in 1 CTA (< 3.5 us/slot)!
__global__ void q4_dspark_shortlist256_score_and_pick_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_sl_sub256,   // [K, 256]
    const float*   __restrict__ d_sl_uval256,  // [K, 256]
    const float*   __restrict__ d_sl_tail_max, // [K]
    const float*   __restrict__ d_sl_tail_sum, // [K]
    const int8_t*  __restrict__ sel_succ_i8,   // [V_mk, 256]
    const float*   __restrict__ sel_succ_sc,   // [V_mk]
    const int8_t*  __restrict__ d_ei8,         // [256]
    const float*   __restrict__ d_esc,         // [1]
    const int32_t* __restrict__ d_sub_ids,     // [V_sub]
    int32_t*       __restrict__ d_hist_cur,    // [5]
    int32_t*       __restrict__ dr_cand_ids,
    int32_t*       __restrict__ d_ds_cand_sub_ids,
    float*         __restrict__ dr_cand_lprobs,
    int32_t*       __restrict__ d_ds_spine_pick,
    int32_t*       __restrict__ d_draft_toks,
    int32_t*       __restrict__ d_q_ids,
    double*        __restrict__ d_q_probs,
    int32_t*       __restrict__ d_q_lens,
    float*         __restrict__ d_dr_top1_probs,
    int j, int K_cand, int V_mk,
    const SessionTageSlot* __restrict__ d_tage_tbl,
    float tage_scale, int tage_min_l,
    float* __restrict__ d_dr_conf_probs,
    float* __restrict__ d_dr_res_gain,
    DsEngramFuseArgs eng_fuse
) {
    ENG_PDL_WAIT();
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    __shared__ int32_t s_sub[256];
    __shared__ float   s_uval[256];
    __shared__ float   s_lg[256];
    s_sub[tid]  = d_sl_sub256[j * 256 + tid];
    s_uval[tid] = d_sl_uval256[j * 256 + tid];
    __syncthreads();

    const float e_sc = d_esc[0];
    const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8)[lane];
    const int e_p0 = static_cast<int>(e2.x);
    const int e_p1 = static_cast<int>(e2.y);
    const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);

    const int c0 = wid * 32;
    #pragma unroll 4
    for (int dc = 0; dc < 32; ++dc) {
        const int c = c0 + dc;
        const float uv = s_uval[c];
        const int sv = s_sub[c];
        if (uv > -1e20f && sv >= 0 && sv < V_mk) {
            const uint2 w2 = s8_base[static_cast<int64_t>(sv) * 32 + lane];
            int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
            acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) s_lg[c] = uv + static_cast<float>(acc) * sel_succ_sc[sv] * e_sc;
        } else {
            if (lane == 0) s_lg[c] = uv;
        }
    }
    __syncthreads();

    float my_v = s_lg[tid];
    float lmax = my_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    __shared__ float sw[16];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        mx = fmaxf(mx, d_sl_tail_max[j]);
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];

    float lsum = (my_v > -1e20f) ? __expf(my_v - global_max) : 0.0f;
    lsum = eng_warp_sum(lsum);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) {
            const float tail = d_sl_tail_sum[j] * __expf(d_sl_tail_max[j] - global_max);
            sw[0] = global_max + logf(fmaxf(sm + tail, 1e-30f));
        }
    }
    __syncthreads();
    const float log_Z = sw[0];

    __shared__ uint64_t sw_pk[8];
    __shared__ int32_t s_top_sub[32];
    __shared__ int32_t s_top_id[32];
    __shared__ float   s_top_lp[32];
    for (int k = 0; k < K_cand; ++k) {
        uint64_t pk = pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
        if (tid == best_loc) {
            s_top_sub[k] = s_sub[tid];
            s_top_lp[k]  = my_v - log_Z;
            my_v = -1e30f;
        }
        __syncthreads();
    }
    __syncthreads();
    if (tid < K_cand) {
        const int sub_v   = s_top_sub[tid];
        const int full_id = d_sub_ids[sub_v];
        s_top_id[tid] = full_id;
        dr_cand_ids[j * K_cand + tid] = full_id;
        if (d_ds_cand_sub_ids) d_ds_cand_sub_ids[j * K_cand + tid] = sub_v;
        dr_cand_lprobs[j * K_cand + tid] = s_top_lp[tid];
    }
    __syncthreads();

    if (tid == 0) {
        int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
        const int hit_l = (d_tage_tbl && tage_scale > 0.0f)
            ? tage_probe_longest(d_tage_tbl, d_hist_cur[4], d_hist_cur[3], d_hist_cur[2], d_hist_cur[1],
                                 tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam)
            : 0;
        int32_t chosen_tok = s_top_id[0];
        int pick_k = 0;
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));
        if (hit_l >= tage_min_l && mlam >= 0.45f && mt0 >= 0 && mt0 < Q4Plan::VOCAB_SIZE) {
            chosen_tok = mt0;
            top1_p = fmaxf(top1_p, mlam);
            pick_k = -1;
            for (int k = 0; k < K_cand; ++k) if (s_top_id[k] == chosen_tok) { pick_k = k; break; }
        }
        if (d_q_ids && d_q_probs && d_q_lens) {
            d_q_ids[j * 32 + 0]   = chosen_tok;
            d_q_probs[j * 32 + 0] = 1.0;
            d_q_lens[j] = 1;
        }
        d_draft_toks[j] = chosen_tok;
        if (d_dr_top1_probs) d_dr_top1_probs[j] = top1_p;
        if (d_dr_conf_probs) d_dr_conf_probs[j] = top1_p;
        if (d_ds_spine_pick) d_ds_spine_pick[j] = pick_k;

        if (d_dr_res_gain) {
            const float t_tgt  = (d_meta && d_meta->pad_temp > 0.0f) ? d_meta->pad_temp : 0.75f;
            const float a_eff  = 1.0f / fmaxf(t_tgt, 1.05f);
            const float lp0_e  = s_top_lp[0];
            float z_eff = 0.0f, raw_mass = 0.0f;
            for (int k = 0; k < K_cand; ++k) {
                z_eff    += __expf((s_top_lp[k] - lp0_e) * a_eff);
                raw_mass += __expf(s_top_lp[k]);
            }
            const float mass_cap = fminf(1.0f, fmaxf(0.15f, raw_mass));
            const float inv_ze   = 1.0f / fmaxf(z_eff, 1e-12f);
            float z_ov = 0.0f;
            float p_eff_arr[32], q0_arr[32];
            for (int k = 0; k < K_cand; ++k) {
                const int32_t tk = s_top_id[k];
                const float pe = (__expf((s_top_lp[k] - lp0_e) * a_eff) * inv_ze) * mass_cap;
                const float q0 = (tk == chosen_tok) ? 1.0f : 0.0f;
                p_eff_arr[k] = pe;
                q0_arr[k]    = q0;
                z_ov += fminf(pe, q0);
            }
            const float z_res_f = fmaxf(1e-5f, 1.0f - z_ov);
            float best_r = 0.0f;
            for (int k = 0; k < K_cand; ++k) {
                if (s_top_id[k] == chosen_tok) continue;
                const float ratio = fmaxf(0.0f, p_eff_arr[k] - q0_arr[k]) / z_res_f;
                if (ratio > best_r) best_r = ratio;
            }
            d_dr_res_gain[j] = fminf(0.95f, best_r);
        }

        d_hist_cur[0] = d_hist_cur[1];
        d_hist_cur[1] = d_hist_cur[2];
        d_hist_cur[2] = d_hist_cur[3];
        d_hist_cur[3] = d_hist_cur[4];
        d_hist_cur[4] = chosen_tok;
    }

    if (eng_fuse.enable) {
        __threadfence();
        __syncthreads();
        __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[16];
        float esc = 1e-8f;
        q4_dspark_compute_engram_i8_cta(
            eng_fuse.d_hp, eng_fuse.d_q34, eng_fuse.d_q56, eng_fuse.sel_pred_cb,
            eng_fuse.e3_0, eng_fuse.e3_1, eng_fuse.e4_0, eng_fuse.e4_1,
            eng_fuse.e5_0, eng_fuse.e5_1, eng_fuse.e6_0, eng_fuse.e6_1,
            eng_fuse.eng_k_proj, eng_fuse.eng_k_proj_56,
            eng_fuse.gate_scale, eng_fuse.gate_bias, eng_fuse.gate_scale_56, eng_fuse.gate_bias_56,
            eng_fuse.slots_34, eng_fuse.slots_56,
            d_hist_cur[0], d_hist_cur[1], d_hist_cur[2], d_hist_cur[3], d_hist_cur[4],
            eng_fuse.j_next, tid,
            s_e34, s_e56, s_k34, s_k56, s_sw, eng_fuse.d_ei8, esc);
        if (tid == 0) eng_fuse.d_esc[0] = esc;
        __threadfence();
    }
    ENG_PDL_TRIGGER();
}

// V8 Fused All-Slots Shortlist-256 + WideEngram-56 + INT8 DP4A Markov Persistent 1-CTA Kernel!
// Replaces 16 serialized <<<1, 256>>> launches + 30 system-wide __threadfence() flushes with
// ONE <<<1, 256>>> CTA keeping s_hist[5], s_ei8[256], and s_esc 100% in shared memory!
__global__ void q4_dspark_shortlist256_all_slots_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_sl_sub256,   // [K, 256]
    const float*   __restrict__ d_sl_uval256,  // [K, 256]
    const float*   __restrict__ d_sl_tail_max, // [K]
    const float*   __restrict__ d_sl_tail_sum, // [K]
    const int8_t*  __restrict__ sel_succ_i8,   // [V_mk, 256]
    const float*   __restrict__ sel_succ_sc,   // [V_mk]
    const int32_t* __restrict__ d_sub_ids,     // [V_sub]
    const int32_t* __restrict__ d_hist_init,   // [5]
    int32_t*       __restrict__ d_hist_cur,    // [5]
    int8_t*        __restrict__ d_ei8_out,     // [256]
    float*         __restrict__ d_esc_out,     // [1]
    int32_t*       __restrict__ dr_cand_ids,
    int32_t*       __restrict__ d_ds_cand_sub_ids,
    float*         __restrict__ dr_cand_lprobs,
    int32_t*       __restrict__ d_ds_spine_pick,
    int32_t*       __restrict__ d_draft_toks,
    int32_t*       __restrict__ d_q_ids,
    double*        __restrict__ d_q_probs,
    int32_t*       __restrict__ d_q_lens,
    float*         __restrict__ d_dr_top1_probs,
    int j_start, int j_end, int K_cand, int V_mk,
    const SessionTageSlot* __restrict__ d_tage_tbl,
    float tage_scale, int tage_min_l,
    float* __restrict__ d_dr_conf_probs,
    float* __restrict__ d_dr_res_gain,
    DsEngramFuseArgs eng_args
) {
    ENG_PDL_WAIT();
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    __shared__ alignas(16) int8_t s_ei8[256];
    __shared__ int32_t  s_hist[8];
    __shared__ float    s_esc_sh;
    __shared__ int32_t  s_sub[256];
    __shared__ float    s_uval[256];
    __shared__ float    s_lg[256];
    __shared__ float    sw[16];
    __shared__ uint64_t sw_pk[8];
    __shared__ int32_t  s_top_sub[32];
    __shared__ int32_t  s_top_id[32];
    __shared__ float    s_top_lp[32];
    __shared__ float    s_e34[256], s_e56[256], s_k34[64], s_k56[64];

    if (tid < 5) {
        s_hist[tid] = (j_start == 0) ? d_hist_init[tid] : d_hist_cur[tid];
    }
    __syncthreads();

    const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);

    for (int j = j_start; j < j_end; ++j) {
        float esc = 1e-8f;
        q4_dspark_compute_engram_i8_cta(
            eng_args.d_hp, eng_args.d_q34, eng_args.d_q56, eng_args.sel_pred_cb,
            eng_args.e3_0, eng_args.e3_1, eng_args.e4_0, eng_args.e4_1,
            eng_args.e5_0, eng_args.e5_1, eng_args.e6_0, eng_args.e6_1,
            eng_args.eng_k_proj, eng_args.eng_k_proj_56,
            eng_args.gate_scale, eng_args.gate_bias, eng_args.gate_scale_56, eng_args.gate_bias_56,
            eng_args.slots_34, eng_args.slots_56,
            s_hist[0], s_hist[1], s_hist[2], s_hist[3], s_hist[4],
            j, tid,
            s_e34, s_e56, s_k34, s_k56, sw, s_ei8, esc);
        if (tid == 0) s_esc_sh = esc;
        s_sub[tid]  = d_sl_sub256[j * 256 + tid];
        s_uval[tid] = d_sl_uval256[j * 256 + tid];
        __syncthreads();

        const float e_sc = s_esc_sh;
        const uint2 e2   = reinterpret_cast<const uint2*>(s_ei8)[lane];
        const int e_p0   = static_cast<int>(e2.x);
        const int e_p1   = static_cast<int>(e2.y);

        const int c0 = wid * 32;
        #pragma unroll 4
        for (int dc = 0; dc < 32; ++dc) {
            const int c = c0 + dc;
            const float uv = s_uval[c];
            const int sv = s_sub[c];
            if (uv > -1e20f && sv >= 0 && sv < V_mk) {
                const uint2 w2 = s8_base[static_cast<int64_t>(sv) * 32 + lane];
                int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
                acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0) s_lg[c] = uv + static_cast<float>(acc) * sel_succ_sc[sv] * e_sc;
            } else {
                if (lane == 0) s_lg[c] = uv;
            }
        }
        __syncthreads();

        float my_v = s_lg[tid];
        float lmax = my_v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        if (lane == 0) sw[wid] = lmax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : -1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            mx = fmaxf(mx, d_sl_tail_max[j]);
            if (lane == 0) sw[0] = mx;
        }
        __syncthreads();
        const float global_max = sw[0];

        float lsum = (my_v > -1e20f) ? __expf(my_v - global_max) : 0.0f;
        lsum = eng_warp_sum(lsum);
        if (lane == 0) sw[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float sm = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
            if (lane == 0) {
                const float tail = d_sl_tail_sum[j] * __expf(d_sl_tail_max[j] - global_max);
                sw[0] = global_max + logf(fmaxf(sm + tail, 1e-30f));
            }
        }
        __syncthreads();
        const float log_Z = sw[0];

        for (int k = 0; k < K_cand; ++k) {
            uint64_t pk = pack_max_val_id(my_v, static_cast<uint32_t>(tid));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
            if (lane == 0) sw_pk[wid] = pk;
            __syncthreads();
            uint64_t best = sw_pk[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
            const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
            if (tid == best_loc) {
                s_top_sub[k] = s_sub[tid];
                s_top_lp[k]  = my_v - log_Z;
                my_v = -1e30f;
            }
            __syncthreads();
        }
        __syncthreads();
        if (tid < K_cand) {
            const int sub_v   = s_top_sub[tid];
            const int full_id = d_sub_ids[sub_v];
            s_top_id[tid] = full_id;
            dr_cand_ids[j * K_cand + tid] = full_id;
            if (d_ds_cand_sub_ids) d_ds_cand_sub_ids[j * K_cand + tid] = sub_v;
            dr_cand_lprobs[j * K_cand + tid] = s_top_lp[tid];
        }
        __syncthreads();

        if (tid == 0) {
            int32_t mt0 = -1, mt1 = -1; double mw0 = 0.0, mw1 = 0.0; float mlam = 0.0f;
            const int hit_l = (d_tage_tbl && tage_scale > 0.0f)
                ? tage_probe_longest(d_tage_tbl, s_hist[4], s_hist[3], s_hist[2], s_hist[1],
                                     tage_scale, tage_min_l, mt0, mt1, mw0, mw1, mlam)
                : 0;
            int32_t chosen_tok = s_top_id[0];
            int pick_k = 0;
            float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));
            if (hit_l >= tage_min_l && mlam >= 0.45f && mt0 >= 0 && mt0 < Q4Plan::VOCAB_SIZE) {
                chosen_tok = mt0;
                top1_p = fmaxf(top1_p, mlam);
                pick_k = -1;
                for (int k = 0; k < K_cand; ++k) if (s_top_id[k] == chosen_tok) { pick_k = k; break; }
            }
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[j * 32 + 0]   = chosen_tok;
                d_q_probs[j * 32 + 0] = 1.0;
                d_q_lens[j] = 1;
            }
            d_draft_toks[j] = chosen_tok;
            if (d_dr_top1_probs) d_dr_top1_probs[j] = top1_p;
            if (d_dr_conf_probs) d_dr_conf_probs[j] = top1_p;
            if (d_ds_spine_pick) d_ds_spine_pick[j] = pick_k;

            if (d_dr_res_gain) {
                const float t_tgt  = (d_meta && d_meta->pad_temp > 0.0f) ? d_meta->pad_temp : 0.75f;
                const float a_eff  = 1.0f / fmaxf(t_tgt, 1.05f);
                const float lp0_e  = s_top_lp[0];
                float z_eff = 0.0f, raw_mass = 0.0f;
                for (int k = 0; k < K_cand; ++k) {
                    z_eff    += __expf((s_top_lp[k] - lp0_e) * a_eff);
                    raw_mass += __expf(s_top_lp[k]);
                }
                const float mass_cap = fminf(1.0f, fmaxf(0.15f, raw_mass));
                const float inv_ze   = 1.0f / fmaxf(z_eff, 1e-12f);
                float z_ov = 0.0f;
                float p_eff_arr[32], q0_arr[32];
                for (int k = 0; k < K_cand; ++k) {
                    const int32_t tk = s_top_id[k];
                    const float pe = (__expf((s_top_lp[k] - lp0_e) * a_eff) * inv_ze) * mass_cap;
                    const float q0 = (tk == chosen_tok) ? 1.0f : 0.0f;
                    p_eff_arr[k] = pe;
                    q0_arr[k]    = q0;
                    z_ov += fminf(pe, q0);
                }
                const float z_res_f = fmaxf(1e-5f, 1.0f - z_ov);
                float best_r = 0.0f;
                for (int k = 0; k < K_cand; ++k) {
                    if (s_top_id[k] == chosen_tok) continue;
                    const float ratio = fmaxf(0.0f, p_eff_arr[k] - q0_arr[k]) / z_res_f;
                    if (ratio > best_r) best_r = ratio;
                }
                d_dr_res_gain[j] = fminf(0.95f, best_r);
            }

            s_hist[0] = s_hist[1];
            s_hist[1] = s_hist[2];
            s_hist[2] = s_hist[3];
            s_hist[3] = s_hist[4];
            s_hist[4] = chosen_tok;
        }
        __syncthreads();
    }

    if (tid < 5) d_hist_cur[tid] = s_hist[tid];
    if (d_ei8_out) d_ei8_out[tid] = s_ei8[tid];
    if (tid == 0 && d_esc_out) d_esc_out[0] = s_esc_sh;
    ENG_PDL_TRIGGER();
}

// V8 Zero-Sync On-Device Tile-Slack Spine Pruner (Grid=1, Block=32, <1.5 us, ZERO cudaStreamSynchronize!)
// Evaluates expected committed tokens E[L(ls, M_tile)] = 1 + sum_{d<ls} S_d + top_b_slots_branch_gain(ls, M_tile - 1 - ls)
// across all candidate spine lengths ls in [2 .. min(K_depth, M_tile - 1)] and writes *d_out_spine_len = best_ls!
__global__ void q4_v8_tileslack_prune_k(
    const float* __restrict__ d_conf_probs, // [K_depth]
    const float* __restrict__ d_res_gain,   // nullable [K_depth]
    const DrHeadMeta* __restrict__ d_meta,  // nullable (reads sam_graft_len)
    int K_depth, int M_tile, float eff_scale, float eff_gamma,
    int32_t* __restrict__ d_out_spine_len
) {
    if (threadIdx.x != 0) return;
    const int kd = min(31, max(1, K_depth));
    const int mt = min(32, max(3, M_tile));
    const int l_max = min(kd, mt - 1);
    if (l_max <= 2) {
        *d_out_spine_len = max(1, l_max);
        return;
    }
    float surv_at[32];
    float q_at[32];
    float exp_lin[33];
    exp_lin[0] = 1.0f;
    exp_lin[1] = 1.0f;
    float surv = 1.0f, exp_tok = 1.0f;
    for (int d = 0; d < kd; ++d) {
        surv_at[d] = surv;
        const float p = d_conf_probs ? fminf(1.0f, fmaxf(1e-4f, d_conf_probs[d])) : 0.5f;
        const float q = fminf(1.0f, eff_scale * powf(p, eff_gamma));
        q_at[d] = q;
        surv *= q;
        exp_tok += surv;
        exp_lin[d + 2] = exp_tok;
    }
    const int graft_len = (d_meta && d_meta->sam_graft_len > 0) ? d_meta->sam_graft_len : 0;
    // No-regret spine preservation: never chop high-confidence spine tokens (q >= 0.50);
    // spend unused tile slack rows exclusively above the confident spine prefix.
    int conf_ls = 2;
    for (int d = 0; d < l_max; ++d) {
        if (q_at[d] >= 0.50f) conf_ls = d + 1;
        else break;
    }
    const int l_min = min(l_max, max(2, conf_ls));
    float best_exp = -1.0f;
    int best_ls = l_max;
    for (int ls = l_min; ls <= l_max; ++ls) {
        const int b_slots = mt - 1 - ls;
        float fgains[32];
        int n_fg = 0;
        if (b_slots > 0) {
            if (graft_len >= 2 && n_fg < 32) {
                fgains[n_fg++] = 0.24f * static_cast<float>(min(4, graft_len));
            }
            for (int d = 0; d < ls; ++d) {
                const float rg = d_res_gain ? d_res_gain[d] : 0.35f;
                const float g1 = surv_at[d] * (1.0f - q_at[d]) * rg;
                if (g1 > 0.012f && n_fg < 32) {
                    fgains[n_fg++] = g1;
                    if (d + 1 < kd && n_fg < 32) {
                        const float g2 = g1 * (0.72f * q_at[d + 1]);
                        if (g2 > 0.012f) fgains[n_fg++] = g2;
                    }
                    // Top-3 alternative fork at high-entropy early branch point
                    const float g_alt2 = surv_at[d] * (1.0f - q_at[d]) * fmaxf(0.0f, 0.45f * (1.0f - rg));
                    if (g_alt2 > 0.020f && n_fg < 32) fgains[n_fg++] = g_alt2;
                }
            }
            for (int a = 0; a < n_fg - 1; ++a) {
                for (int b = a + 1; b < n_fg; ++b) {
                    if (fgains[b] > fgains[a]) { float t = fgains[a]; fgains[a] = fgains[b]; fgains[b] = t; }
                }
            }
        }
        float delta_f = 0.0f;
        const int take = min(b_slots, n_fg);
        for (int a = 0; a < take; ++a) delta_f += fgains[a];
        const float tot = exp_lin[ls + 1] + delta_f;
        if (tot > best_exp) {
            best_exp = tot;
            best_ls = ls;
        }
    }
    *d_out_spine_len = best_ls;
}

// Lossless Stochastic-Primary MULTI-STEP WideEngram-56 + Markov DT-Fork Tree Builder for ALDRISE Q4-DSpark-16!
//   - Keeps Spine S_0 (nodes 0..spine_len, is_branch=0, full top_k/top_p q_probs ALREADY written!) 100% pure neural
//   - Attaches lossless Dual-SAM & Session-TAGE secondary branches
//   - Cooperatively scores EVERY newly created branch node u's exact WideEngram-56 + INT8 DP4A Markov transition
//     distribution over the K_cand candidates at depth s_dep[u] in < 1.5 us, enabling true 2-4 token best-first branches!
// Grid: (1), Block: 256 (exact selector_rank=256!).
__global__ void q4_dspark_dtfork_build_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ dr_cand_ids,       // [K_depth, K_cand]
    const int32_t* __restrict__ d_ds_cand_sub_ids, // [K_depth, K_cand]
    const float*   __restrict__ dr_cand_lprobs,    // [K_depth, K_cand]
    const int32_t* __restrict__ d_ds_spine_pick,   // [K_depth]
    const __nv_bfloat16* __restrict__ base_bf16,   // [K_depth, V_sub]
    const int8_t* __restrict__ sel_succ_i8,        // [V_sub, 256]
    const float*  __restrict__ sel_succ_sc,        // [V_sub]
    const float*  __restrict__ d_hp,               // [K_depth, 256]
    const float*  __restrict__ d_q34,              // nullable [K_depth, 64]
    const float*  __restrict__ d_q56,              // nullable [K_depth, 64]
    const __nv_bfloat16* __restrict__ sel_pred_cb, // [248320, 256]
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
    const int32_t* __restrict__ d_hist_init,       // [5] = {t5, t4, t3, t2, anchor}
    int K_depth, int K_cand, int V_sub, int M_budget, float inv_temp,
    int32_t*  __restrict__ d_draft_toks,           // [M - 1] (0..spine_len-1 already filled!)
    int32_t*  __restrict__ d_tree_parent,          // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_depth,           // [ENG_MAX_SPEC_M]
    uint64_t* __restrict__ d_tree_anc_mask,        // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_fork_slot,       // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_is_branch,       // [ENG_MAX_SPEC_M]
    float*    __restrict__ d_tok_reach,            // [ENG_MAX_SPEC_M]
    const float* __restrict__ d_dr_top1_probs,     // [K_depth]
    int32_t*  __restrict__ d_q_ids,                // [M - 1, 32]
    double*   __restrict__ d_q_probs,              // [M - 1, 32]
    int32_t*  __restrict__ d_q_lens,               // [M - 1]
    const SessionTageSlot* __restrict__ d_tage_tbl = nullptr,
    float tage_scale = 0.0f, int tage_min_l = 3, int V_mk = 32768,
    int spine_len_override = -1,
    const int32_t* __restrict__ d_spine_len_ptr = nullptr
) {
    const int r    = threadIdx.x; // 0..255
    const int wid  = r >> 5;
    const int lane = r & 31;
    const int M = min(ENG_MAX_TREE_M, max(2, M_budget));
    const int eff_sp_ovr = d_spine_len_ptr ? (*d_spine_len_ptr) : spine_len_override;
    const int spine_len = (eff_sp_ovr > 0) ? min(eff_sp_ovr, min(K_depth, M - 1)) : min(K_depth, M - 1);
    const int Kc = min(20, K_cand);
    const float t_base_dt = (inv_temp > 0.0f) ? (1.0f / inv_temp) : 1.0f;
    const float t_tgt_dt  = (d_meta && d_meta->pad_temp > 0.0f) ? d_meta->pad_temp : 0.75f;
    const float t_eff_dt  = fmaxf(t_tgt_dt, 1.05f);
    const float inv_t_eff = 1.0f / t_eff_dt;
    const float a_eff_dt  = t_base_dt * inv_t_eff;

    __shared__ int32_t  s_tok[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_par[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_dep[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_isbr[ENG_MAX_SPEC_M];
    __shared__ float    s_reach[ENG_MAX_SPEC_M];
    __shared__ uint32_t s_used[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_nch[ENG_MAX_SPEC_M];
    __shared__ uint64_t s_amask[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_fdep[ENG_MAX_SPEC_M];
    __shared__ int32_t  s_br_scored[ENG_MAX_SPEC_M];
    __shared__ float    s_br_lp[ENG_MAX_SPEC_M][20]; // 1.92 KB SMEM!
    __shared__ int32_t  s_n_nodes;
    __shared__ int32_t  s_score_u;
    __shared__ int32_t  s_h5[5];
    __shared__ float    s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10];
    __shared__ alignas(16) int8_t s_ei8[256];
    __shared__ float    s_lg20[20];

    // 1. Thread 0 initializes Spine S_0 + attaches lossless Dual-SAM & Session-TAGE secondary branches!
    if (r == 0) {
        const int32_t anchor = d_meta ? d_meta->bonus_tok : 0;
        s_tok[0] = anchor; s_par[0] = -1; s_dep[0] = 0; s_isbr[0] = 0;
        s_reach[0] = 1.0f; s_used[0] = 0u; s_nch[0] = 0; s_br_scored[0] = 1;

        float r_acc = 1.0f;
        for (int d = 0; d < spine_len; ++d) {
            const int nid = d + 1;
            const int par = d;
            const int pk  = d_ds_spine_pick ? d_ds_spine_pick[d] : 0;
            const float p = d_dr_top1_probs ? fminf(1.0f, fmaxf(1e-4f, d_dr_top1_probs[d])) : 0.5f;
            r_acc *= p;
            s_tok[nid]       = d_draft_toks[d];
            s_par[nid]       = par;
            s_dep[nid]       = d + 1;
            s_isbr[nid]      = 0;
            s_reach[nid]     = fmaxf(1e-4f, r_acc);
            s_used[nid]      = 0u;
            s_nch[nid]       = 0;
            s_br_scored[nid] = 1;
            if (pk >= 0 && pk < Kc) s_used[par] |= (1u << pk);
            s_nch[par]++;
        }
        int n_nodes = 1 + spine_len;

        auto add_branch_node_t0 = [&](int par, int32_t tok, int cidx, float reach_val) -> int {
            if (n_nodes >= M || par < 0 || par >= n_nodes) return -1;
            const int cdep = s_dep[par];
            if (cdep >= K_depth) return -1;
            for (int u = par + 1; u < n_nodes; ++u) {
                if (s_par[u] == par && s_tok[u] == tok) return u;
            }
            if (par != n_nodes - 1) {
                uint64_t snap_m = 1ULL;
                for (int c = 1; c < n_nodes; ++c) {
                    const int p = s_par[c];
                    if (p >= 0 && p != c - 1 && p < 64) snap_m |= (1ULL << p);
                }
                if (par >= 64 || ((snap_m & (1ULL << par)) == 0ULL && __popcll(snap_m) >= ENG_MAX_TREE_FORK_SLOTS)) return -1;
            }
            if (cidx >= 0 && cidx < Kc) s_used[par] |= (1u << cidx);
            const int nid = n_nodes++;
            s_tok[nid]       = tok;
            s_par[nid]       = par;
            s_dep[nid]       = cdep + 1;
            s_isbr[nid]      = 1;
            s_reach[nid]     = fminf(1.0f, fmaxf(1e-4f, reach_val));
            s_used[nid]      = 0u;
            s_nch[nid]       = 0;
            s_br_scored[nid] = (cdep + 1 < K_depth) ? 0 : 1;
            s_nch[par]++;
            if (d_q_ids && d_q_probs && d_q_lens) {
                d_q_ids[(nid - 1) * 32 + 0]   = tok;
                d_q_probs[(nid - 1) * 32 + 0] = 1.0;
                d_q_lens[nid - 1] = 1;
            }
            return nid;
        };

        // 2a. Lossless Dual-SAM / Slot-SAM / N-Gram Secondary Branch (NEVER mutates Spine S_0!)
        if (d_meta && d_meta->sam_graft_len >= 1 && n_nodes < M) {
            const int gl = min(d_meta->sam_graft_len, min(K_depth, 8));
            int div_d = -1;
            for (int d = 0; d < gl && d < spine_len; ++d) {
                const int32_t st = d_meta->sam_graft_toks[d];
                if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
                if (st != s_tok[d + 1]) { div_d = d; break; }
            }
            if (div_d >= 0) {
                int cur = div_d;
                float br_r = s_reach[cur] * 0.50f;
                const int max_sam_nodes = min(M - n_nodes, min(5, gl - div_d));
                for (int j = 0; j < max_sam_nodes; ++j) {
                    const int32_t st = d_meta->sam_graft_toks[div_d + j];
                    if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
                    const int dep = s_dep[cur];
                    int mk = -1;
                    for (int k = 0; k < Kc; ++k) if (dr_cand_ids[dep * K_cand + k] == st) { mk = k; break; }
                    int nxt = add_branch_node_t0(cur, st, mk, br_r);
                    if (nxt < 0) break;
                    cur = nxt;
                    br_r *= 0.75f;
                }
            }
        }

        // 2b. Lossless Session-TAGE Secondary Branch (NEVER mutates Spine S_0!)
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
                        for (int k = 0; k < Kc; ++k) if (dr_cand_ids[dep * K_cand + k] == mt0) { mk = k; break; }
                        int nxt = add_branch_node_t0(cur, mt0, mk, br_r);
                        if (nxt < 0) break;
                        t4 = t3; t3 = t2; t2 = t1; t1 = mt0;
                        cur = nxt;
                        br_r *= 0.75f;
                        int32_t nmt0 = -1, nmt1 = -1; double nmw0 = 0.0, nmw1 = 0.0; float nmlam = 0.0f;
                        int nhit = tage_probe_longest(d_tage_tbl, t1, t2, t3, t4, tage_scale, tage_min_l, nmt0, nmt1, nmw0, nmw1, nmlam);
                        if (nhit >= tage_min_l && nmt0 >= 0 && nmt0 < Q4Plan::VOCAB_SIZE && nmlam >= 0.25f) {
                            mt0 = nmt0;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        s_n_nodes = n_nodes;
    }
    __syncthreads();

    // 2c. True Multi-Step Best-First Expansion with Cooperative WideEngram-56 + INT8 DP4A Markov Scoring!
    while (s_n_nodes < M) {
        // First score any unscored branch node (so newly created forks can immediately extend into 2-4 step chains!)
        while (true) {
            if (r == 0) {
                int su = -1;
                for (int u = 1 + spine_len; u < s_n_nodes; ++u) {
                    if (s_br_scored[u] == 0 && s_dep[u] < K_depth) { su = u; break; }
                }
                s_score_u = su;
                if (su >= 0) {
                    // Reconstruct exact 5-token history {t5, t4, t3, t2, t1} ending at node su!
                    int32_t rev[5];
                    int cnt = 0;
                    int cur = su;
                    while (cnt < 5 && cur > 0) {
                        rev[cnt++] = s_tok[cur];
                        cur = s_par[cur];
                    }
                    // Fill remaining from d_hist_init[4], d_hist_init[3], ... (d_hist_init[4] == anchor!)
                    int hi = 4;
                    while (cnt < 5) {
                        rev[cnt++] = d_hist_init[max(0, hi--)];
                    }
                    for (int i = 0; i < 5; ++i) s_h5[i] = rev[4 - i];
                }
            }
            __syncthreads();
            const int su = s_score_u;
            // Everyone must snapshot the sentinel before thread 0 can reuse it.
            __syncthreads();
            if (su < 0) break;

            const int dep = s_dep[su];
            float esc = 1e-8f;
            q4_dspark_compute_engram_i8_cta(
                d_hp, d_q34, d_q56, sel_pred_cb,
                e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
                eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
                slots_34, slots_56,
                s_h5[0], s_h5[1], s_h5[2], s_h5[3], s_h5[4],
                dep, r, s_e34, s_e56, s_k34, s_k56, s_sw, s_ei8, esc);
            __syncthreads();

            const uint2 e2 = reinterpret_cast<const uint2*>(s_ei8)[lane];
            const int e_p0 = static_cast<int>(e2.x);
            const int e_p1 = static_cast<int>(e2.y);
            const __nv_bfloat16* brow = base_bf16 + static_cast<int64_t>(dep) * V_sub;
            for (int k = wid; k < Kc; k += 8) {
                const int sub_v = d_ds_cand_sub_ids[dep * K_cand + k];
                int acc = 0;
                if (sub_v >= 0 && sub_v < V_mk) {
                    const uint2 w2 = reinterpret_cast<const uint2*>(sel_succ_i8 + static_cast<int64_t>(sub_v) * 256)[lane];
                    acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
                    acc = __dp4a(static_cast<int>(w2.y), e_p1, acc);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                }
                if (lane == 0) {
                    const float mk_add = (sub_v >= 0 && sub_v < V_mk) ? (static_cast<float>(acc) * sel_succ_sc[sub_v] * esc) : 0.0f;
                    const float raw = __bfloat162float(brow[sub_v]) + mk_add;
                    s_lg20[k] = (eff_sp_ovr > 0) ? (raw * inv_t_eff) : (raw * inv_temp);
                }
            }
            __syncthreads();
            if (r == 0) {
                float mx = -1e30f;
                for (int k = 0; k < Kc; ++k) mx = fmaxf(mx, s_lg20[k]);
                float z = 0.0f;
                for (int k = 0; k < Kc; ++k) z += expf(s_lg20[k] - mx);
                const float lse = mx + logf(fmaxf(z, 1e-30f));
                for (int k = 0; k < Kc; ++k) s_br_lp[su][k] = s_lg20[k] - lse;
                s_br_scored[su] = 1;
            }
            __syncthreads();
        }

        // Thread 0 selects highest-expected-gain expansion across BOTH Spine S_0 AND all Branch nodes!
        if (r == 0) {
            int best_u = -1, best_k = -1;
            float best_val = -1.0f;
            const int nn = s_n_nodes;
            uint64_t snap_m = 1ULL;
            for (int c = 1; c < nn; ++c) {
                const int p = s_par[c];
                if (p >= 0 && p != c - 1 && p < 64) snap_m |= (1ULL << p);
            }
            const int num_forks = __popcll(snap_m);
            for (int u = 0; u < nn; ++u) {
                const int dep = s_dep[u];
                if (dep >= K_depth) continue;
                if (s_isbr[u] == 0 && dep >= spine_len && eff_sp_ovr <= 0) continue;
                if (u != nn - 1 && (u >= 64 || ((snap_m & (1ULL << u)) == 0ULL && num_forks >= ENG_MAX_TREE_FORK_SLOTS))) continue;
                const uint32_t um = s_used[u];
                const float ru = s_reach[u];
                const float* lrow = (s_isbr[u] == 0) ? (dr_cand_lprobs + dep * K_cand) : s_br_lp[u];
                // Only internal spine nodes have a designated next spine token.
                // At the tip, dep+1 is unset or belongs to a secondary branch.
                if (eff_sp_ovr > 0 && s_isbr[u] == 0 && dep < spine_len) {
                    const float lp0 = lrow[0];
                    float z_e = 0.0f, r_mass = 0.0f;
                    for (int k = 0; k < Kc; ++k) {
                        z_e    += expf((lrow[k] - lp0) * a_eff_dt);
                        r_mass += expf(lrow[k]);
                    }
                    const float m_cap = fminf(1.0f, fmaxf(0.15f, r_mass));
                    const float inv_ze = 1.0f / fmaxf(z_e, 1e-12f);
                    const int ql_u = d_q_lens ? d_q_lens[dep] : 1;
                    const int32_t sp_tok = s_tok[dep + 1];
                    for (int k = 0; k < Kc; ++k) {
                        if (um & (1u << k)) continue;
                        const int32_t ck_id = dr_cand_ids[dep * K_cand + k];
                        if (ck_id == sp_tok) continue;
                        const float pe = (expf((lrow[k] - lp0) * a_eff_dt) * inv_ze) * m_cap;
                        float q0 = 0.0f;
                        if (ql_u <= 1) {
                            q0 = (ck_id == sp_tok) ? 1.0f : 0.0f;
                        } else if (d_q_ids && d_q_probs) {
                            for (int m = 0; m < ql_u; ++m) {
                                if (d_q_ids[dep * 32 + m] == ck_id) { q0 = static_cast<float>(d_q_probs[dep * 32 + m]); break; }
                            }
                        }
                        const float val = ru * fmaxf(0.0f, pe - q0);
                        if (val > 1e-4f && val > best_val) { best_val = val; best_u = u; best_k = k; }
                    }
                } else {
                    for (int k = 0; k < Kc; ++k) {
                        if (um & (1u << k)) continue;
                        const float val = ru * expf(lrow[k]);
                        if (val > best_val) { best_val = val; best_u = u; best_k = k; }
                    }
                }
            }
            if (best_u < 0 || best_k < 0) {
                s_score_u = -2;
            } else {
                const int dep = s_dep[best_u];
                const int32_t tok = dr_cand_ids[dep * K_cand + best_k];
                bool dup = false;
                for (int v = best_u + 1; v < nn; ++v) {
                    if (s_par[v] == best_u && s_tok[v] == tok) { dup = true; break; }
                }
                s_used[best_u] |= (1u << best_k);
                if (!dup) {
                    const int nid = nn;
                    s_tok[nid]       = tok;
                    s_par[nid]       = best_u;
                    s_dep[nid]       = dep + 1;
                    s_isbr[nid]      = 1;
                    s_reach[nid]     = fminf(1.0f, fmaxf(1e-4f, best_val));
                    s_used[nid]      = 0u;
                    s_nch[nid]       = 0;
                    s_br_scored[nid] = (dep + 1 < K_depth) ? 0 : 1;
                    s_nch[best_u]++;
                    if (d_q_ids && d_q_probs && d_q_lens) {
                        d_q_ids[(nid - 1) * 32 + 0]   = tok;
                        d_q_probs[(nid - 1) * 32 + 0] = 1.0;
                        d_q_lens[nid - 1] = 1;
                    }
                    s_n_nodes = nn + 1;
                }
                s_score_u = 0;
            }
        }
        __syncthreads();
        if (s_score_u == -2) break;
        // Everyone must finish reading the sentinel before thread 0 can reuse it
        // on the next outer iteration.
        __syncthreads();
    }

    // 3. Emit Exact Topological Tree Metadata (Spine 0..spine_len ALWAYS first -> parent[t] < t!)
    if (r == 0) {
        const int n_nodes = s_n_nodes;
        uint64_t need_snap_mask = (n_nodes < M) ? 1ULL : 0ULL;
        for (int c = 1; c < n_nodes; ++c) {
            const int p = s_par[c];
            if (p >= 0 && p != c - 1 && p < 64) need_snap_mask |= (1ULL << p);
        }
        int next_fslot = 0;
        for (int t = 0; t < n_nodes; ++t) {
            const int p = s_par[t];
            const int dep = s_dep[t];
            const bool need_fslot = (t < 64) && ((need_snap_mask & (1ULL << t)) != 0ULL);
            const int fslot = (need_fslot && next_fslot < ENG_MAX_TREE_FORK_SLOTS) ? (next_fslot++) : -1;
            const uint64_t self_bit = (t < 64) ? (1ULL << t) : 0ULL;
            const uint64_t amask = (p >= 0) ? (s_amask[p] | self_bit) : 1ULL;
            s_amask[t] = amask;

            d_tree_parent[t]    = p;
            d_tree_depth[t]     = dep;
            d_tree_anc_mask[t]  = amask;
            d_tree_fork_slot[t] = fslot;
            d_tree_is_branch[t] = s_isbr[t];
            d_tok_reach[t]      = s_reach[t];
            if (t > 0) d_draft_toks[t - 1] = s_tok[t];
        }
        for (int t = n_nodes; t < M; ++t) {
            d_tree_parent[t]    = 0;
            d_tree_depth[t]     = 1;
            d_tree_anc_mask[t]  = 1ULL | ((t < 64) ? (1ULL << t) : 0ULL);
            d_tree_fork_slot[t] = -1;
            d_tree_is_branch[t] = 1;
            d_tok_reach[t]      = 0.0f;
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

// ============================================================================
// ALDRISE V8 Wave-4: On-Device B=8 WideEngram-56 + INT8 DP4A Markov Prefix
// Beam-Tree Search + Probability-Optimal Pre-Order DFS Prefix-Trie Packer!
//   - Expands B=8 discrete 5-gram histories at depths 1..6 (B=4 at 7..15) against
//     each slot's prefix-independent Unary Top-64 shortlist (`d_sl_sub256[j, 0..63]`).
//   - Selects the probability-optimal (M - 1) prefix subtree by cumulative log-prob
//     (ar64_pack_optimal_beam_tree) subject to <= ENG_MAX_TREE_FORK_SLOTS GDN snapshots.
//   - Emits in Pre-Order DFS (highest cum_logp child first -> c == p + 1 costs ZERO
//     GDN snapshot slots, primary chain sits at 0..L_0, and 0 <= parent[t] < t!).
//   - Runs in 1 CTA (256 threads) in ~25 us, 100% CUDA-Graph safe, 0 extra weights!
// ============================================================================

// Inside q4_eng. Exactly 16 rows with one anchor. Use scratch private to this engine.
struct alignas(16) W4Head {
    float cal[15][8];          // u, Markov, Engram residual, outside slope, intercept, 3 zeros
    __half proj[3][16][2048]; // anchor embedding, normalized row zero, normalized prediction
    __half key[98304][16];    // ordered by sub-vocabulary row
};
static_assert(sizeof(W4Head)==15*32+3*16*4096+98304*32);
struct alignas(16) W4Slot {
    int w[64][64];             // [DP4A group][candidate]
    float logit[64],scale[64],miss;
    int tok[64];
};
struct W4Temp {
    float q[34][16];
    W4Slot sl[31];
};
struct W4K {
    __nv_bfloat162 kt[2][256][32];  // output rows lane and lane+32
};
__global__ void w4_transpose(const __nv_bfloat16* p,const __nv_bfloat16* q,W4K* k){
    int i=blockIdx.x*256+threadIdx.x, t=i>>13, c=(i>>5)&255, l=i&31;
    const auto* x=t?q:p;
    k->kt[t][c][l]=__halves2bfloat162(x[l*256+c],x[(l+32)*256+c]);
}
// 17 x 16 CTAs, 128 threads. Row zero of dr_norm already sees verified KV.
// The current input anchor is embedded, never use its uncomputed target output.
__global__ void w4_project(const W4Head* p,const __nv_bfloat16* emb,
    const int* hist,const __nv_bfloat16* dr,W4Temp* tmp) {
    int r=blockIdx.x,k=blockIdx.y,i=threadIdx.x,l=i&31,y=i>>5;
    const auto* x=r?dr+(r-1)*2048:emb+size_t(max(0,min(hist[4],Q4Plan::VOCAB_SIZE-1)))*2048;
    const auto* w=p->proj[min(2,r)][k];
    float a=0,b=0;
    #pragma unroll
    for(int c=i;c<2048;c+=128){
        float v=__bfloat162float(x[c]);
        a=fmaf(v,__half2float(w[c]),a); b=fmaf(v,v,b);
    }
    a=eng_warp_sum(a); b=eng_warp_sum(b);
    __shared__ float sa[4],sb[4];
    if(!l){sa[y]=a;sb[y]=b;}
    __syncthreads();
    if(i==0) tmp->q[r][k]=((sa[0]+sa[1])+(sa[2]+sa[3]))*
        rsqrtf(((sb[0]+sb[1])+(sb[2]+sb[3]))/2048.f+1.e-6f);
}
// 15 x 256. Sort by (unary,sub-ID) over the actual post-merge set.
// For the first 64, gather each successor once and transpose 32x32 tiles.
__global__ void w4_slots(const W4Head* p,W4Temp* tmp,const int* sub,
    const float* uv,const float* mx,const float* mass,const int* ids,
    const int8_t* mk,const float* scale,int mode) {
    int j=blockIdx.x,t=threadIdx.x,l=t&31,y=t>>5,i=j*256+t;
    __shared__ uint64_t ord[256];
    __shared__ int row[64], tile[32][33];
    __shared__ float sw[8];
    int v=sub[i];
    float u=uv[i];
    uint64_t pk=pack_max_val_id(u,(unsigned(v)<<8)|unsigned(t));
    ord[t]=pk;
    __syncthreads();
    #pragma unroll
    for(int k=2;k<=256;k<<=1) {
        #pragma unroll
        for(int d=k>>1;d;d>>=1) {
            uint64_t other=ord[t^d];
            __syncthreads();
            bool hi=((t&k)==0)==((t&d)==0);
            if((hi && other>pk)||(!hi && other<pk)) pk=other;
            ord[t]=pk;
            __syncthreads();
        }
    }
    int src=int(pk&255u);
    int sv=sub[256*j+src];
    float du=uv[256*j+src]-mx[j];
    W4Slot& s=tmp->sl[j];
    const float* c=p->cal[min(j,14)];
    if(t<64){
        row[t]=sv;
        float z=0;
        if(mode==3) {
            #pragma unroll
            for(int r=0;r<16;r++){
                float q=tanhf(tmp->q[0][r]+tmp->q[1][r]+tmp->q[2+j][r]);
                z=fmaf(q,__half2float(p->key[sv][r]),z);
            }
            z=2.f*tanhf(z*0.125f);
        }
        s.logit[t]=(mode==1?du:c[0]*du)+z;
        s.scale[t]=scale[sv]; s.tok[t]=ids[sv];
    }
    float m=eng_warp_sum(t>=64?__expf(du):0.f);
    if(!l)sw[y]=m;
    __syncthreads();
    if(!y){
        float f=eng_warp_sum(l<8?sw[l]:0.f);
        if(!l){
            float tail=logf(fmaxf(mass[j]+f,1.e-12f));
            s.miss=mode==1?tail:fmaf(c[3],tail,c[4]);
        }
    }
    for(int a=0;a<64;a+=32) for(int b=0;b<64;b+=32){
        #pragma unroll
        for(int x=y;x<32;x+=8)
            tile[x][l]=reinterpret_cast<const int*>(mk)[64*row[a+x]+b+l];
        __syncthreads();
        #pragma unroll
        for(int x=y;x<32;x+=8) s.w[b+x][a+l]=tile[l][x];
        __syncthreads();
    }
}
__device__ __forceinline__ float w4_bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint64_t w4_max(uint64_t z){
    #pragma unroll
    for(int d=16;d;d>>=1) {
        uint64_t w=__shfl_xor_sync(0xffffffffu,z,d);
        z=w>z?w:z;
    }
    return z;
}
// One warp per parent. Warp-private scratch. All 32 lanes participate.
__device__ __forceinline__ float w4_gate(const float* vec,const W4K* kt,
        const float* q,int g,float scale,float bias,int l) {
    float2 s[4]={};
    #pragma unroll 4
    for(int i=0;i<256;i+=4){
        #pragma unroll
        for(int a=0;a<4;a++){
            float2 w=__bfloat1622float2(kt->kt[g][i+a][l]);
            float x=vec[i+a];
            s[a].x=fmaf(w.x,x,s[a].x); s[a].y=fmaf(w.y,x,s[a].y);
        }
    }
    float x=(s[0].x+s[1].x)+(s[2].x+s[3].x), y=(s[0].y+s[1].y)+(s[2].y+s[3].y);
    float a=q[l],b=q[l+32];
    float qr=rsqrtf(eng_warp_sum(a*a+b*b)/64.f+1.e-6f);
    float kr=rsqrtf(eng_warp_sum(x*x+y*y)/64.f+1.e-6f);
    return eng_sigmoid(eng_warp_sum(a*x+b*y)*qr*kr*(scale/64.f)+bias);
}
__device__ __forceinline__ float w4_i8(float* x,int* packed,int l){
    float m=0;
    #pragma unroll
    for(int i=0;i<8;i++) m=fmaxf(m,fabsf(x[i]));
    float sc=fmaxf(eng_warp_max(m)/127.f,1.e-8f);
    #pragma unroll
    for(int i=0;i<2;i++){
        unsigned u=0;
        #pragma unroll
        for(int c=0;c<4;c++){
            int b=max(-127,min(127,__float2int_rn(x[i*4+c]/sc)));
            u|=(unsigned(b)&255u)<<(8*c);
        }
        packed[2*l+i]=int(u);
    }
    return sc;
}
struct W4Pool {
    int par[160],tok[160],beam[8],hist[160][5],sel[32];
    float lp[160];
};
// The original lexicographic max of (ordered float bits, unsigned id)
// with two native 32-bit warp reductions. Only the winner ID is consumed.
template<bool FAST>
__device__ __forceinline__ unsigned astra8_tree_id(uint64_t z) {
    if constexpr(!FAST) return unsigned(w4_max(z));
    const unsigned hi=unsigned(z>>32);
    const unsigned best=__reduce_max_sync(0xffffffffu,hi);
    return __reduce_max_sync(0xffffffffu,hi==best?unsigned(z):0u);
}

// Double the number of levels included at each iteration. Root is its own
// parent. Thirty-one edges is the maximum path for a selected 32-node tree.
__device__ __forceinline__ unsigned astra8_path(int parent, unsigned path) {
    #pragma unroll
    for(int j=0;j<5;++j) {
        path|=__shfl_sync(0xffffffffu,path,parent);
        parent=__shfl_sync(0xffffffffu,parent,parent);
    }
    return path;
}

// One warp packs the entire prefix-closed tree. Selection rank determines
// sibling order, exactly as in w5draft::emit. The inverse map only lives
// through this epilogue, after all pool expansion and sorting has finished.
__device__ __forceinline__ void astra8_emit(
        W4Pool& p,int m,int *toks,int *par,int *dep,uint64_t *anc,int *snap,int *br,
        float *reach,int *qi,double *qp,int *ql) {
    constexpr unsigned all=0xffffffffu;
    const int lane=threadIdx.x&31;
    const bool active=lane<m, child=active&&lane!=0;
    const int u=active?p.sel[lane]:0;
    const int pu=child?p.par[u]:0;
    __syncwarp();
    if(active)p.par[u]=lane;
    __syncwarp();
    const int pk=p.par[pu];
    const unsigned siblings=__match_any_sync(all,child?pk:-1);
    const unsigned side=__ballot_sync(all,child&&__ffs(siblings)-1<lane);
    const unsigned forks=__reduce_or_sync(all,child&&__popc(siblings)>1?(1u<<pk):0u);
    const unsigned path=astra8_path(pk,1u<<lane);
    unsigned prior=0;
    // An ancestor precedes us. Otherwise the smaller rank at the first
    // divergence starts the earlier subtree. Ranks increase along every path.
    #pragma unroll 4
    for(int i=0;i<m;++i) {
        const unsigned other=__shfl_sync(all,path,i);
        const unsigned a=other&~path,b=path&~other;
        if(b && (a&-a)<(b&-b)) prior|=1u<<i;
    }
    const int r=__popc(prior);
    const int pr=__shfl_sync(all,r,pk);
    const unsigned chain=astra8_path(pk,1u<<(active?r:0));
    if(active) {
        par[r]=child?pr:-1;
        dep[r]=__popc(path)-1;
        anc[r]=chain;
        br[r]=(path&side)!=0;
        snap[r]=(forks&(1u<<lane))?__popc(prior&forks):-1;
        reach[r]=fmaxf(1.e-4f,__expf(p.lp[u]));
        if(child) {
            toks[r-1]=p.tok[u];
            if(qi&&qp&&ql) {
                qi[32*(r-1)]=p.tok[u];
                qp[32*(r-1)]=1.;
                ql[r-1]=1;
            }
        }
    }
}

template<bool W5,bool FAST=false>
__global__ void w4_tree(const W4Head* head,const W4K* kt,const W4Temp* tmp,
        const float* hp,const float* q34,const float* q56,
        const __nv_bfloat16* pred,
        const __nv_bfloat16* e3_0,const __nv_bfloat16* e3_1,
        const __nv_bfloat16* e4_0,const __nv_bfloat16* e4_1,
        const __nv_bfloat16* e5_0,const __nv_bfloat16* e5_1,
        const __nv_bfloat16* e6_0,const __nv_bfloat16* e6_1,
        float gs,float gb,float gs56,float gb56,int slots_34,int slots_56,
        const int* hist,int* toks,int* par,int* dep,uint64_t* anc,int* snap,int* br,
        float* reach,int* qi,double* qp,int* ql,int K_depth,int M_tree,int mode) {
    int t=threadIdx.x,l=t&31,y=t>>5;
    __shared__ W4Pool p;
    __shared__ float ev[5][2][256];
    __shared__ int packed[5][2][64];
    static_assert(ENG_MAX_TREE_FORK_SLOTS>=15);
    using W5Scratch=typename std::conditional<W5,w5draft::Index,w5draft::Empty>::type;
    __shared__ W5Scratch ix;
    __shared__ w5draft::Dfs dfs;
    int split=0,words=0;
    if constexpr(W5){
        words=hist[5];split=hist[6];
        for(int z=t;z<w5draft::Buckets*w5draft::Words;z+=256)
            ix.bit[z/w5draft::Words][z%w5draft::Words]=0u;
        for(int z=t;z<words;z+=256)ix.token[z]=hist[w5draft::Start+z];
        if(!t){ix.hit[0]=0;ix.graft[0]=1;}
        __syncthreads();
        for(int z=t+2;z<words;z+=256){
            const unsigned b=w5draft::bucket(ix.token[z-2],ix.token[z-1]);
            atomicOr(&ix.bit[b][z>>5],1u<<(z&31));
        }
        // The ordinary W4 root barrier publishes the entire index.
    }
    if(t<5)p.hist[0][t]=hist[t];
    if(!t){p.beam[0]=0;p.lp[0]=0;p.par[0]=-1;p.sel[0]=0;}
    __syncthreads();
    bool stopped=false;
    int n=1,nb=1;
    #pragma unroll 1
    for(int j=0;j<K_depth;j++) {
        // Starting at j=6 there is only one live parent. Every child
        // (including W5 extensions) has lp <= its parent's lp. If M
        // current nodes, counting the root, already meet that bound,
        // all later IDs lose even on an FP32 tie (255-id descending).
        // All CTA threads enter the vote and take the same exit.
        if constexpr(FAST) {
            if(j>=6 && nb==1) {
                const float bound=p.lp[p.beam[0]];
                const int keep=__syncthreads_count(t<n && p.lp[t]>=bound);
                if(keep>=M_tree){stopped=true;break;}
            }
        }
        const int nc=j==0?8:(j<=4?4:2);
        const int want=(j==K_depth-1)?0:(j<3?5:(j<5?3:1));
        if(y<nb){
            int u=p.beam[y];
            const int *h=p.hist[u];
            const int t1=max(0,min(Q4Plan::VOCAB_SIZE-1,h[4])),t2=h[3],t3=h[2],t4=h[1],t5=h[0];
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

        
            float mm[8],ee[8];
            #pragma unroll
            for(int i=0;i<8;i++){
                int r=l+i*32;
                ev[y][0][r]=.5f*((__bfloat162float(e3_0[h3a*256+r])+__bfloat162float(e3_1[h3b*256+r]))+
                                  (__bfloat162float(e4_0[h4a*256+r])+__bfloat162float(e4_1[h4b*256+r])));
                ev[y][1][r]=.5f*((__bfloat162float(e5_0[h5a*256+r])+__bfloat162float(e5_1[h5b*256+r]))+
                                  (__bfloat162float(e6_0[h6a*256+r])+__bfloat162float(e6_1[h6b*256+r])));
            }
            __syncwarp();
            float g=w4_gate(ev[y][0],kt,q34+j*64,0,gs,gb,l);
            float f=w4_gate(ev[y][1],kt,q56+j*64,1,gs56,gb56,l);
            #pragma unroll
            for(int i=0;i<8;i++){
                int r=l*8+i;
                mm[i]=w4_bf(__bfloat162float(pred[size_t(t1)*256+r])*hp[j*256+r]);
                ee[i]=w4_bf(mm[i]+w4_bf(g*ev[y][0][r]+f*ev[y][1][r]));
            }
            float sm=w4_i8(mm,packed[y][0],l),se=w4_i8(ee,packed[y][1],l);
            __syncwarp();
            const W4Slot& s=tmp->sl[j];
            int ma=0,mb=0,ea=0,eb=0;
            #pragma unroll 8
            for(int i=0;i<64;i++){
                int a=s.w[i][l],b=s.w[i][l+32],m=packed[y][0][i],e=packed[y][1][i];
                ma=__dp4a(a,m,ma);mb=__dp4a(b,m,mb);
                ea=__dp4a(a,e,ea);eb=__dp4a(b,e,eb);
            }
            const float* c=head->cal[min(j,14)];
            float cm=mode==1?0.f:(c[1]-c[2])*sm, ce=mode==1?se:c[2]*se;
            float va=s.logit[l]+(cm*ma+ce*ea)*s.scale[l];
            float vb=s.logit[l+32]+(cm*mb+ce*eb)*s.scale[l+32];
            float mx=fmaxf(eng_warp_max(fmaxf(va,vb)),s.miss);
            float sum=eng_warp_sum(__expf(va-mx)+__expf(vb-mx));
            float logz=mx+logf(sum+__expf(s.miss-mx));
            int hit=0,copy=-1,sam=-1;
            float extra=-1.e30f;
            if constexpr(W5){
                // One warp for each beam parent, including non-primary siblings.
                // Deterministic longest suffix, most recent occurrence on ties.
                int best=w5draft::lane_best(ix,h,split,ix.hit[u],l);
                hit=__reduce_max_sync(0xffffffffu,best);
                // W6 guarded mode. A negative graft count is an explicit sentinel.
                if(hist[7]<0 && (hit>>w5draft::Shift)<5)hit=0;
                int src=hit?ix.token[hit&w5draft::Mask]:-1;
                if(ix.graft[u] && j<hist[7])sam=hist[8+j];
                auto proposal=w5draft::choose(hit,src,sam,Q4Plan::VOCAB_SIZE);
                copy=proposal.token;
                if(copy>=0){
                    // Interpolate p with a point mass. Preserve W4's outside mass.
                    // Candidate 65 enters the same top-nc selection if absent.
                    bool a=s.tok[l]==copy,b=s.tok[l+32]==copy;
                    float odds=proposal.alpha/(1.f-proposal.alpha);
                    if(a)va=logz+__logf(__expf(va-logz)+odds);
                    if(b)vb=logz+__logf(__expf(vb-logz)+odds);
                    if(!__any_sync(0xffffffffu,a||b))extra=logz+__logf(odds);
                    logz+=__logf(1.f+odds);
                }
            }
            float parent=p.lp[u];
            for(int i=0;i<nc;i++){
                int pos=int(astra8_tree_id<FAST>(pack_max_val_id(fmaxf(va,vb),va>vb?l:l+32))&63u);
                float v=__shfl_sync(0xffffffffu,pos<32?va:vb,pos&31);
                int token=s.tok[pos];
                if constexpr(W5){
                    if(extra>v){
                        token=copy;v=extra;extra=-1.e30f;
                    }else{
                        if(l==pos)va=-1.e30f;
                        if(l+32==pos)vb=-1.e30f;
                    }
                }else{
                    if(l==pos)va=-1.e30f;
                    if(l+32==pos)vb=-1.e30f;
                }
                int child=n+y*nc+i;
                if(l==0){
                    if constexpr(W5){
                        ix.graft[child]=int(token==sam);
                        ix.hit[child]=hit && token==ix.token[hit&w5draft::Mask]?hit:0;
                    }
                    p.par[child]=u;p.tok[child]=token;
                    p.lp[child]=parent+fminf(-1.e-5f,v-logz);
                }
                if(l<5)p.hist[child][l]=l==4?token:h[l+1];
            }
        }
        __syncthreads();
        // At most 5x4 new nodes. Refill the next depth in a single warp.
        if(y==0 && want){
            float r=l<nb*nc?p.lp[n+l]:-1.e30f;
            for(int k=0;k<want;k++){
                int b=31-int(astra8_tree_id<FAST>(pack_max_val_id(r,31-l))&31u);
                if(!l)p.beam[k]=n+b;
                if(l==b)r=-1.e30f;
            }
        }
        n+=nb*nc; nb=want;
        __syncthreads();
    }
    if constexpr(W5){
        // A full draft has 105 pool nodes. Even a 16-token continuation fits.
        // Only warp zero uses n from here onward.
        if(!stopped && y==0 && M_tree>K_depth+1){
            if(l==0)n=w5draft::extend(p,ix,n,words,split,Q4Plan::VOCAB_SIZE,M_tree-1-K_depth);
            __syncwarp();
            n=__shfl_sync(0xffffffffu,n,0);
        }
    }
    // 1+8+60+12+6+18 = 105. Prefix monotonicity + parent-first ties.
    if(y==0){
        float v[5];
        #pragma unroll
        for(int i=0;i<5;i++){
            int x=i*32+l;
            v[i]=(x>0&&x<n)?p.lp[x]:-1.e30f;
        }
        for(int k=1;k<M_tree;k++){
            uint64_t win=0;
            #pragma unroll
            for(int i=0;i<5;i++){
                uint64_t w=pack_max_val_id(v[i],255-(32*i+l));
                win=w>win?w:win;
            }
            int id=255-int(astra8_tree_id<FAST>(win)&255u);
            if(!l)p.sel[k]=id;
            #pragma unroll
            for(int i=0;i<5;i++)if(32*i+l==id)v[i]=-1.e30f;
        }
        __syncwarp();
    }
    if constexpr(FAST) {
        if(y==0)astra8_emit(p,M_tree,toks,par,dep,anc,snap,br,reach,qi,qp,ql);
    } else if(t==0)w5draft::emit(p,dfs,M_tree,toks,par,dep,anc,snap,br,reach,qi,qp,ql);
}

__global__ void q4_dspark_beam8_opt_tree_build_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_sl_sub256,       // [K_depth, 256]
    const float*   __restrict__ d_sl_uval256,      // [K_depth, 256]
    const float*   __restrict__ d_sl_tail_max,     // [K_depth]
    const float*   __restrict__ d_sl_tail_sum,     // [K_depth]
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
    int32_t*  __restrict__ d_vl1_src_row = nullptr // nullable [ENG_MAX_SPEC_M] router dedup for unused slots
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    constexpr int MAX_POOL  = 192;
    constexpr int K_SL      = 32;
    constexpr int TOP_CHILD = 4;

    __shared__ float    s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[16];
    __shared__ int32_t  s_cand64_sub[64];
    __shared__ float    s_cand64_uv[64];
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

        // Zero-CTA-barrier 2-stage Warp Top-32 extraction from Top-256 buffer (2 barriers vs 64 barriers/slot!):
        // Stage A: Each of the 8 warps extracts its local Top-8 (8 x 8 = 64) purely via warp shuffles!
        const int32_t my_sub = d_sl_sub256[j * 256 + tid];
        const float   orig_uv = d_sl_uval256[j * 256 + tid];
        float cur_uv = orig_uv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint64_t pk = pack_max_val_id(cur_uv, static_cast<uint32_t>(lane));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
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
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                    if (o2 > pk) pk = o2;
                }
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
                int32_t rev[5];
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
            q4_dspark_compute_engram_i8_cta(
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
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                        if (o2 > pk) pk = o2;
                    }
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

        // Select top B_{j+1} deduplicated beams from nodes created at depth j+1 for next slot j+1!
        // Calibrated to .88 Step 6A horizon: 5 beams at depths 1..3, 3 beams at depths 4..5, 1 primary beam at 6..14!
        if (tid == 0) {
            const int d_end = s_pool_cnt;
            const int want_b = (j + 1 >= kd) ? 0 : ((j + 1 <= 3) ? 5 : ((j + 1 <= 5) ? 3 : 1));
            uint32_t used_mask[6] = {0, 0, 0, 0, 0, 0};
            int picked = 0;
            for (int b = 0; b < want_b; ++b) {
                int best_i = -1;
                float best_lp = -1e30f;
                for (int i = depth_pool_start; i < d_end; ++i) {
                    if (used_mask[i >> 5] & (1u << (i & 31))) continue;
                    if (s_pool_lp[i] > best_lp) {
                        best_lp = s_pool_lp[i];
                        best_i  = i;
                    }
                }
                if (best_i < 0) break;
                used_mask[best_i >> 5] |= (1u << (best_i & 31));
                s_beam_pidx[picked++] = best_i;
            }
            s_n_beams = picked;
        }
        __syncthreads();
    }

    // Optional Dual-SAM Graft Injection + Probability-Optimal Subtree Selection + Pre-Order DFS Emission!
    if (tid == 0) {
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

        const int pcnt = s_pool_cnt;
        uint8_t sel[MAX_POOL];
        uint8_t sel_deg[MAX_POOL];
        for (int i = 0; i < pcnt; ++i) { sel[i] = 0u; sel_deg[i] = 0u; }
        sel[0] = 1u;
        int n_sel = 1;
        int num_fork_parents = 0;
        const int max_fork_parents = ENG_MAX_TREE_FORK_SLOTS - 1; // reserve 1 slot for root padding safety

        // Greedy selection in strictly descending cum_logp order (ar64_pack_optimal_beam_tree)
        while (n_sel < mt) {
            int best_i = -1;
            float best_lp = -1e30f;
            int best_dep = 999;
            for (int i = 1; i < pcnt; ++i) {
                if (sel[i]) continue;
                const int par = s_pool_par[i];
                if (!sel[par]) continue;
                if (sel_deg[par] == 1u && num_fork_parents >= max_fork_parents) continue;
                const float lp = s_pool_lp[i];
                const int dep  = s_pool_dep[i];
                if (lp > best_lp || (lp == best_lp && dep < best_dep)) {
                    best_lp  = lp;
                    best_dep = dep;
                    best_i   = i;
                }
            }
            if (best_i < 0) break;
            if (n_sel >= 4 && best_lp < min_node_lp) break;
            const int par = s_pool_par[best_i];
            sel[best_i] = 1u;
            if (sel_deg[par] == 1u) num_fork_parents++;
            sel_deg[par]++;
            n_sel++;
        }

        // Pre-Order DFS traversal (highest cum_logp child visited FIRST -> primary chain at 0..L_0,
        // first child of every node has c == p + 1 -> 0 GDN snapshot cost, and 0 <= t_par[t] < t!)
        int16_t pool_to_tree[MAX_POOL];
        for (int i = 0; i < pcnt; ++i) pool_to_tree[i] = -1;
        int16_t t_par[32];
        int16_t t_dep[32];
        int32_t t_tok[32];
        uint8_t t_isbr[32];
        float   t_reach[32];

        int16_t stk[32];
        uint8_t stk_br[32];
        int top = 0;
        stk[top] = 0;
        stk_br[top] = 0u;
        top++;
        int n_nodes = 0;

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

            // Collect selected children of u
            int16_t ch[16];
            int n_ch = 0;
            for (int i = 1; i < pcnt && n_ch < 16; ++i) {
                if (sel[i] && s_pool_par[i] == u) ch[n_ch++] = static_cast<int16_t>(i);
            }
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

        uint64_t need_snap_mask = (n_nodes < mt) ? 1ULL : 0ULL;
        for (int c = 1; c < n_nodes; ++c) {
            const int p = t_par[c];
            if (p >= 0 && p != c - 1 && p < 64) need_snap_mask |= (1ULL << p);
        }
        uint64_t amask_arr[32];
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

__global__ void astra8_beam_k(
    const DrHeadMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_sl_sub256,       // [K_depth, 256]
    const float*   __restrict__ d_sl_uval256,      // [K_depth, 256]
    const float*   __restrict__ d_sl_tail_max,     // [K_depth]
    const float*   __restrict__ d_sl_tail_sum,     // [K_depth]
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
    int32_t*  __restrict__ d_vl1_src_row = nullptr // nullable [ENG_MAX_SPEC_M] router dedup for unused slots
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    constexpr int MAX_POOL  = 192;
    constexpr int K_SL      = 32;
    constexpr int TOP_CHILD = 4;

    __shared__ float    s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[16];
    __shared__ int32_t  s_cand64_sub[64];
    __shared__ float    s_cand64_uv[64];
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
        // depths on ties. A SAM graft can only insert through depth 4.
        if(j>=6 && nb==1) {
            const float bound=s_pool_lp[s_beam_pidx[0]];
            if(__syncthreads_count(tid<s_pool_cnt && s_pool_lp[tid]>=bound)>=mt) break;
        }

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
            q4_dspark_compute_engram_i8_cta(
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
    if (tid == 0) {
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
            for(int i=0;i<MAX_POOL/32;++i)
                best=ranks[i]>best?ranks[i]:best;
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
    if(tid==0) {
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

            // Collect selected children of u
            __shared__ int16_t ch[16];
            int n_ch = 0;
            for (int i = 1; i < pcnt && n_ch < 16; ++i) {
                if (sel[i] && s_pool_par[i] == u) ch[n_ch++] = static_cast<int16_t>(i);
            }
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


// ============================================================================
// V7 Track 4B: MacroForge deterministic idiom expansion + neural idiom gate.
// Runs entirely on-device after the DSpark head, so it is CUDA-graph safe.
// It packs front high-accuracy slots into deterministic BPE idioms and fills
// exactly K draft slots; every emitted BPE token is still target-verified.
// ============================================================================
__device__ __forceinline__ float q4_macro_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

__global__ void q4_dspark_macro_expand_k(
    const __nv_bfloat16* __restrict__ pred_h,      // [K, 2048]
    const __nv_bfloat16* __restrict__ tok_embed,   // [VOCAB, 2048] target embed_tokens
    const float* __restrict__ top1_probs,          // [K] nullable
    int K, const int32_t* __restrict__ anchor_hist,
    const uint32_t* __restrict__ m_lengths,        // [num_idioms]
    const uint32_t* __restrict__ m_tokens,         // [num_idioms, 6]
    const uint64_t* __restrict__ ctx_keys,         // [num_ctx] (prev<<18 | first)
    const uint32_t* __restrict__ ctx_idiom,        // [num_ctx]
    const float* __restrict__ ctx_prec,            // [num_ctx]
    int num_ctx,
    const float* __restrict__ w1h, const float* __restrict__ b1h,
    const float* __restrict__ w1t, const float* __restrict__ w1p,
    const float* __restrict__ w1d, const float* __restrict__ w1c,
    const float* __restrict__ w1r, const float* __restrict__ w2,
    float b2, int gh, float threshold, int max_len,
    int32_t* __restrict__ draft_toks)              // [K] in/out
{
    extern __shared__ float smem[];
    int32_t* s_old = reinterpret_cast<int32_t*>(smem);
    int32_t* s_out = s_old + ENG_MAX_SPEC_M;
    float* s_z = reinterpret_cast<float*>(s_out + ENG_MAX_SPEC_M);
    float* s_red = s_z + 2048;
    __shared__ int s_idiom;
    __shared__ float s_pdict;
    __shared__ float s_logit;
    __shared__ float s_ptok;
    __shared__ float s_pprev;
    __shared__ int s_outlen;

    const int tid = threadIdx.x;
#if Q4_MACRO_DEBUG
    if (tid == 0) printf("[macro_dbg] ENTRY K=%d num_ctx=%d gh=%d thr=%.4f max_len=%d anchor=%d\n", K, num_ctx, gh, threshold, max_len, anchor_hist ? anchor_hist[4] : -999999);
#endif
    if (tid < K && tid < ENG_MAX_SPEC_M) s_old[tid] = draft_toks[tid];
    if (tid == 0) s_outlen = 0;
    __syncthreads();

    for (int j = 0; j < K && s_outlen < K; ++j) {
        int32_t t = s_old[j];
        int32_t prev = (s_outlen > 0) ? s_out[s_outlen - 1] : anchor_hist[4];

        if (tid == 0) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(prev)) << 18) |
                           static_cast<uint32_t>(t);
            int lo = 0, hi = num_ctx - 1, found = -1;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                uint64_t v = ctx_keys[mid];
                if (v == key) { found = mid; break; }
                if (v < key) lo = mid + 1; else hi = mid - 1;
            }
            s_idiom = (found >= 0) ? static_cast<int>(ctx_idiom[found]) : -1;
            s_pdict = (found >= 0) ? ctx_prec[found] : 0.0f;
            s_ptok  = top1_probs ? top1_probs[j] : 1.0f;
            s_pprev = (j > 0 && top1_probs) ? top1_probs[j - 1] : 1.0f;
        }
        __syncthreads();

        const __nv_bfloat16* hrow = pred_h + static_cast<size_t>(j) * 2048;
        const __nv_bfloat16* terow = tok_embed + static_cast<size_t>(t) * 2048;
        const __nv_bfloat16* perow = tok_embed + static_cast<size_t>(prev) * 2048;
        const float pdict = s_pdict, ptok = s_ptok, pprev = s_pprev;
        for (int o = tid; o < gh; o += blockDim.x) {
            float acc = b1h[o] + pdict * w1d[o] + ptok * w1c[o] + pprev * w1r[o];
            const float* wh = w1h + static_cast<size_t>(o) * 2048;
            const float* wt = w1t + static_cast<size_t>(o) * 2048;
            const float* wp = w1p + static_cast<size_t>(o) * 2048;
            float sh = 0.0f, st = 0.0f, sp = 0.0f;
            for (int d = 0; d < 2048; ++d) {
                sh += __bfloat162float(hrow[d]) * wh[d];
                st += __bfloat162float(terow[d]) * wt[d];
                sp += __bfloat162float(perow[d]) * wp[d];
            }
            s_z[o] = q4_macro_gelu(acc + sh + st + sp);
        }
        __syncthreads();
        float part = 0.0f;
        for (int o = tid; o < gh; o += blockDim.x) part += s_z[o] * w2[o];
        s_red[tid] = part;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        if (tid == 0) s_logit = s_red[0] + b2;
        __syncthreads();

        if (tid == 0) {
            float prob = 1.0f / (1.0f + expf(-s_logit));
            int id = s_idiom;
#if Q4_MACRO_DEBUG
            if (j == 0) printf("[macro_dbg] t=%d prev=%d key=%llu found_id=%d pdict=%.4f logit=%.4f prob=%.4f thr=%.4f\n",
                               t, prev, (unsigned long long)((static_cast<uint64_t>(static_cast<uint32_t>(prev)) << 18) | static_cast<uint32_t>(t)),
                               id, s_pdict, s_logit, prob, threshold);
#endif
            int out = s_outlen;
            bool expand = (id >= 0 && id < (1 << 20) && prob >= threshold && s_pdict > 0.0f);
            if (expand) {
                int L = static_cast<int>(m_lengths ? m_lengths[id] : 0);
                if (L > max_len) L = max_len;
                if (L < 2) L = 0;
                int room = K - out;
                int emit = (L < room) ? L : room;
                for (int k = 0; k < emit; ++k) s_out[out + k] = static_cast<int32_t>(m_tokens[static_cast<size_t>(id) * 6 + k]);
                if (emit > 0) out += emit; else { s_out[out++] = t; }
            } else {
                s_out[out++] = t;
            }
            s_outlen = out;
        }
        __syncthreads();
    }
    if (tid == 0) {
        int n = s_outlen < K ? s_outlen : K;
        for (int j = 0; j < n; ++j) draft_toks[j] = s_out[j];
        for (int j = n; j < K; ++j) draft_toks[j] = s_old[j];
    }
}


// ============================================================================
// V7 Track 4A: learned pointer bridge scoring (h @ W_bridge @ E_target[token]^T).
// Gated off by default; used for optional greedy session pointer-copy candidates.
// ============================================================================
__global__ void q4_dspark_bridge_pointer_swap_k(
    const __nv_bfloat16* __restrict__ pred_h,      // [K, 2048]
    int K,
    const __nv_bfloat16* __restrict__ bridge_w,    // [2048, 2048]
    const __nv_bfloat16* __restrict__ bridge_norm, // [2048]
    const __nv_bfloat16* __restrict__ tok_embed,   // [VOCAB, 2048]
    const int32_t* __restrict__ ptr_ids,           // [n_ptr]
    int n_ptr, float margin,
    int32_t* __restrict__ draft_toks)
{
    extern __shared__ float sm[];
    float* p = sm;                 // [2048]
    float* s_scores = p + 2048;    // [n_ptr + 1]
    __shared__ float s_ms;
    __shared__ int s_best;

    const int tid = threadIdx.x;
    const int j = blockIdx.x;
    if (j >= K) return;
    const __nv_bfloat16* hrow = pred_h + static_cast<size_t>(j) * 2048;

    float ss = 0.0f;
    for (int d = tid; d < 2048; d += blockDim.x) {
        float v = __bfloat162float(hrow[d]);
        ss += v * v;
    }
    s_scores[0] = ss;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_scores[0] += s_scores[tid + stride];
        __syncthreads();
    }
    if (tid == 0) s_ms = 1.0f / sqrtf(s_scores[0] / 2048.0f + 1e-6f);
    __syncthreads();
    const float ms = s_ms;

    for (int d = tid; d < 2048; d += blockDim.x) {
        float acc = 0.0f;
        const __nv_bfloat16* wr = bridge_w + static_cast<size_t>(d) * 2048;
        for (int k = 0; k < 2048; ++k) {
            acc += __bfloat162float(wr[k]) * (__bfloat162float(hrow[k]) * ms * __bfloat162float(bridge_norm[k]));
        }
        p[d] = acc;
    }
    __syncthreads();

    auto score_tok = [&](int32_t id) -> float {
        const __nv_bfloat16* er = tok_embed + static_cast<size_t>(id) * 2048;
        float acc = 0.0f;
        for (int d = tid; d < 2048; d += blockDim.x) acc += p[d] * __bfloat162float(er[d]);
        __shared__ float red[256];
        red[tid] = acc;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) red[tid] += red[tid + stride];
            __syncthreads();
        }
        return red[0];
    };

    const int32_t cur = draft_toks[j];
    const float cur_s = score_tok(cur);
    float best_s = cur_s;
    int best_id = cur;
    for (int i = 0; i < n_ptr; ++i) {
        int32_t id = ptr_ids[i];
        if (id < 0) continue;
        float sc = score_tok(id);
        if (tid == 0 && sc > best_s) { best_s = sc; best_id = id; }
    }
    __syncthreads();
    if (tid == 0 && best_id != cur && best_s > cur_s + margin) draft_toks[j] = best_id;
}


// W7-CHAIN-DRAFT-v1: 2-stage closed-loop DSpark tree grafting (default off).
__global__ void q4_w7_stem_save_k(
    const int32_t* __restrict__ draft_toks, const float* __restrict__ top1,
    const float* __restrict__ conf, const float* __restrict__ gain,
    int32_t* __restrict__ stem_toks, float* __restrict__ stem_top1,
    float* __restrict__ stem_conf, float* __restrict__ stem_gain, int k1)
{
    const int i = threadIdx.x;
    if (i >= k1) return;
    stem_toks[i] = draft_toks[i];
    if (stem_top1) stem_top1[i] = top1 ? top1[i] : 1.0f;
    if (stem_conf) stem_conf[i] = conf ? conf[i] : 1.0f;
    if (stem_gain) stem_gain[i] = gain ? gain[i] : 0.0f;
}

// mode 0 = save aliased ring rows (and latch the anchor position), mode 1 = restore.
__global__ void q4_w7_ring_save_restore_k(
    __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save,
    const int32_t* __restrict__ pos_p, int32_t* __restrict__ base_io,
    int k1, int ring_cap, int sinks, int mode)
{
    const int r = blockIdx.x, hv = blockIdx.y, layer = blockIdx.z, c = threadIdx.x;
    if (r >= k1) return;
    int base;
    if (mode == 0) {
        base = pos_p[0];
        if (r == 0 && hv == 0 && layer == 0 && c == 0) base_io[0] = base;
    } else {
        base = base_io[0];
    }
    const int pos = base + r;
    const int slot = pos < sinks ? pos : sinks + (pos - sinks) % (ring_cap - sinks);
    const int64_t ro = ((static_cast<int64_t>(layer) * ring_cap + slot) * 2 + hv) * 128 + c;
    const int64_t so = ((static_cast<int64_t>(layer) * k1 + r) * 2 + hv) * 128 + c;
    if (mode == 0) { k_save[so] = k_ring[ro]; v_save[so] = v_ring[ro]; }
    else           { k_ring[ro] = k_save[so]; v_ring[ro] = v_save[so]; }
}

// Per-layer scratch: block rows 0..k1-1, not yet visible to the stem pass.
__global__ void q4_w7_stem_store_kv_k(
    const __nv_bfloat16* __restrict__ k_blk, const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ k_st, __nv_bfloat16* __restrict__ v_st,
    int k1, int layer)
{
    const int r = blockIdx.x, hv = blockIdx.y, c = threadIdx.x;
    if (r >= k1) return;
    const int64_t bo = ((static_cast<int64_t>(r) * 2) + hv) * 128 + c;
    const int64_t so = ((static_cast<int64_t>(layer) * k1 + r) * 2 + hv) * 128 + c;
    k_st[so] = k_blk[bo];
    v_st[so] = v_blk[bo];
}

// After the stem pass: publish all 5 layers' self K/V at pos..pos+k1-1.
__global__ void q4_w7_stem_append_all_k(
    const __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ v_st,
    __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ pos_p, int k1, int ring_cap, int sinks)
{
    const int r = blockIdx.x, hv = blockIdx.y, layer = blockIdx.z, c = threadIdx.x;
    if (r >= k1) return;
    const int pos = pos_p[0] + r;
    const int slot = pos < sinks ? pos : sinks + (pos - sinks) % (ring_cap - sinks);
    const int64_t ro = ((static_cast<int64_t>(layer) * ring_cap + slot) * 2 + hv) * 128 + c;
    const int64_t so = ((static_cast<int64_t>(layer) * k1 + r) * 2 + hv) * 128 + c;
    k_ring[ro] = k_st[so];
    v_ring[ro] = v_st[so];
}

__global__ void q4_w7_stage2_prep_k(
    int32_t* __restrict__ dr_tok_ids, int32_t* __restrict__ ds_hist_init,
    int32_t* __restrict__ ds_hist_cur, int32_t* __restrict__ dr_pos_base,
    const int32_t* __restrict__ stem, int mask_id, int k1, int bs2, int cur_pos)
{
    if (threadIdx.x != 0) return;
    dr_tok_ids[0] = stem[k1 - 1];
    for (int i = 1; i < bs2; ++i) dr_tok_ids[i] = mask_id;
    int32_t h[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) h[i] = ds_hist_init[i];
    for (int i = 0; i < k1; ++i) {
        h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = h[4]; h[4] = stem[i];
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) { ds_hist_init[i] = h[i]; ds_hist_cur[i] = h[i]; }
    dr_pos_base[0] = cur_pos + k1;
}

// In-place merge: [stem 0..k1-1][stage2 0..bs2-2].
__global__ void q4_w7_chain_merge_k(
    int32_t* __restrict__ toks, float* __restrict__ top1, float* __restrict__ conf,
    float* __restrict__ gain, const int32_t* __restrict__ stem_toks,
    const float* __restrict__ stem_top1, const float* __restrict__ stem_conf,
    const float* __restrict__ stem_gain, int k1, int bs2)
{
    if (threadIdx.x != 0) return;
    for (int i = bs2 - 2; i >= 0; --i) {
        toks[k1 + i] = toks[i];
        if (top1) top1[k1 + i] = top1[i];
        if (conf) conf[k1 + i] = conf[i];
        if (gain) gain[k1 + i] = gain[i];
    }
    for (int i = 0; i < k1; ++i) {
        toks[i] = stem_toks[i];
        if (top1) top1[i] = stem_top1 ? stem_top1[i] : 1.0f;
        if (conf) conf[i] = stem_conf ? stem_conf[i] : 1.0f;
        if (gain) gain[i] = stem_gain ? stem_gain[i] : 0.0f;
    }
}

// Chain + alternates at uncertain Stage-2 joints. Row 0 = anchor.
__global__ void q4_w7_chain_tree_k(
    const float* __restrict__ chain_conf,
    const int32_t* __restrict__ sl_sub256, const int32_t* __restrict__ sub_ids,
    int k1, int bs2, int M, float tau,
    int32_t* __restrict__ draft_toks, int32_t* __restrict__ tree_parent,
    int32_t* __restrict__ tree_depth, uint64_t* __restrict__ tree_anc_mask,
    int32_t* __restrict__ tree_fork_slot, int32_t* __restrict__ tree_is_branch,
    float* __restrict__ tok_reach, int32_t* __restrict__ q_ids,
    double* __restrict__ q_probs, int32_t* __restrict__ q_lens)
{
    if (blockIdx.x || threadIdx.x) return;
    const int chain_len = k1 + bs2 - 1;
    int n = 1 + chain_len;
    if (n > M) n = M;
    uint64_t amask[32]; int par[32], dep[32], isbr[32];
    for (int t = 0; t < n; ++t) {
        if (t <= chain_len) {
            par[t] = (t == 0) ? -1 : t - 1;
            dep[t] = t; isbr[t] = 0;
            amask[t] = (t == 0) ? 1ull : (amask[t - 1] | (1ull << t));
        }
    }
    int next = 1 + chain_len;
    for (int j = 0; j < bs2 - 1 && next < M; ++j) {
        const int ci = k1 + j;
        if (ci >= chain_len) break;
        if (chain_conf && chain_conf[ci] >= tau) continue;
        const int p = ci;
        int alt = -1;
        for (int r = 1; r < 8; ++r) {
            const int sid = sl_sub256[j * 256 + r];
            const int full = (sid >= 0) ? sub_ids[sid] : -1;
            if (full >= 0 && full != draft_toks[ci]) { alt = full; break; }
        }
        if (alt < 0) continue;
        draft_toks[next - 1] = alt;
        par[next] = p; dep[next] = dep[p] + 1; isbr[next] = 1;
        amask[next] = amask[p] | (1ull << next);
        ++next;
    }
    n = next;
    for (int t = 0; t < M; ++t) {
        if (t < n) {
            tree_parent[t] = par[t]; tree_depth[t] = dep[t];
            tree_anc_mask[t] = amask[t]; tree_fork_slot[t] = -1;
            tree_is_branch[t] = isbr[t]; tok_reach[t] = isbr[t] ? 0.35f : 1.0f;
        } else {
            tree_parent[t] = 0; tree_depth[t] = 1;
            tree_anc_mask[t] = 1ull | (1ull << t);
            tree_fork_slot[t] = -1; tree_is_branch[t] = 1; tok_reach[t] = 0.0f;
            if (t > 0) draft_toks[t - 1] = draft_toks[0]; // duplicate legal root edge
        }
        if (t > 0 && q_ids && q_probs && q_lens) {
            q_ids[(t - 1) * 32] = (t < n) ? draft_toks[t - 1] : -1;
            q_probs[(t - 1) * 32] = 1.0; q_lens[t - 1] = 1;
        }
    }
    int fslot = 0;
    for (int t = 1; t < M; ++t) {
        if (!tree_is_branch[t]) continue;
        const int p = tree_parent[t];
        if (p >= 0 && tree_fork_slot[p] < 0 && fslot < ENG_MAX_TREE_FORK_SLOTS)
            tree_fork_slot[p] = fslot++;
    }
}



// ==== Unified V8: Wave-8B Prefill Kernels ====

template<bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(256, 5)
q4_hc_combine_norm_winj_pf_i8_sp_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const bool cs_hout = StreamHOut && (M_total_hint > 1536);

    __shared__ float s_iw[4];
    __shared__ float sw[2][8];
    __shared__ float sw_inj[4][8];

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    const uint4 yv = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048)[tid];
    uint2 q_pf{};
    float sc_pf = 0.0f;
    if constexpr (SrcI8) {
        const int64_t off0 = static_cast<int64_t>(m) * 8192 + tid * 8;
        const uint2* q_src0 = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off0);
        q_pf  = cs_hout ? eng_ld_cs_u2(q_src0) : *q_src0;
        sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (tid >> 2)]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const int sb = b & 1;
        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float2 yf0 = __bfloat1622float2(yb[0]);
        const float2 yf1 = __bfloat1622float2(yb[1]);
        const float2 yf2 = __bfloat1622float2(yb[2]);
        const float2 yf3 = __bfloat1622float2(yb[3]);
        const float y_arr[8] = { yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y };

        float hf[8];
        if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            const uint4 hv = cs_hout ? eng_ld_cs_u4(h_src) : *h_src;
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
        }

        const float iw = s_iw[b];
        uint4 out_h1;
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
            if constexpr (SrcI8) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            if ((tid & 3) == 0) {
                h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)] = scb;
            }
            uint2 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
            uint2* qdst = reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(h_fp8) + off);
            if (cs_hout) {
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(qdst), "r"(qval.x), "r"(qval.y) : "memory");
            } else {
                *qdst = qval;
            }
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
            if (cs_hout) eng_st_cs_u4(h_dst, out_h1);
            else         *h_dst = out_h1;
        }
        if constexpr (SrcI8) {
            if (b + 1 < 4) {
                const int64_t off_n = static_cast<int64_t>(m) * 8192 + (b + 1) * 2048 + tid * 8;
                const uint2* q_srcn = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off_n);
                q_pf  = cs_hout ? eng_ld_cs_u2(q_srcn) : *q_srcn;
                sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (b + 1) * 64 + (tid >> 2)]);
            }
        }

        sq = eng_warp_sum(sq);
        if (lane == 0) sw[sb][wid] = sq;
        __syncthreads();

        float v_sq = (lane < 8) ? sw[sb][lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v_sq += __shfl_xor_sync(0xffffffffu, v_sq, o);
        const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh[i]);
            const float2 wf2 = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

        const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
        const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
        const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
        const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
        const int w_idx = b * 256 + tid;
        auto dot8 = [&](int row, float& acc) {
            const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192)[w_idx];
            const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
            float2 t;
            t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
            t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
            t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
            t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
        };
        dot8(0, a0); dot8(1, a1); dot8(2, a2); dot8(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = ((sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3])) +
                          ((sw_inj[tid][4] + sw_inj[tid][5]) + (sw_inj[tid][6] + sw_inj[tid][7]));
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

__global__ void q4_hc_pack5_u4_k(
    const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ wi,
    uint4* __restrict__ dst)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= 5120) return;
    const int plane = i >> 10;
    const int o = i & 1023;
    const __nv_bfloat16* src = (plane == 0) ? nw : (wi + (plane - 1) * 8192);
    const int src_i = (o & ~255) + 2 * (o & 127) + ((o >> 7) & 1);
    dst[i] = reinterpret_cast<const uint4*>(src)[src_i];
}

template<bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(128, 6)
q4_hc_combine_norm_winj_pf_i8_u4_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    const uint4* __restrict__ planes = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..127 (16 elements per thread = 2048 cols)
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const bool cs_hout = StreamHOut && (M_total_hint > 1536);

    __shared__ float s_iw[4];
    __shared__ float sw[2][4];
    __shared__ float sw_inj[4][4];

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    const uint4* y_row_u4 = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048);
    const uint4 yv0 = y_row_u4[2 * tid];
    const uint4 yv1 = y_row_u4[2 * tid + 1];

    uint4 q_pf{};
    float sc_pf = 0.0f;
    if constexpr (SrcI8) {
        const int64_t off0 = static_cast<int64_t>(m) * 8192 + tid * 16;
        const uint4* q_src0 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off0);
        q_pf  = cs_hout ? eng_ld_cs_u4(q_src0) : *q_src0;
        sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (tid >> 1)]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const int sb = b & 1;
        const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
        const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
        float y_arr[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb0[i]);
            y_arr[2 * i] = f.x; y_arr[2 * i + 1] = f.y;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb1[i]);
            y_arr[8 + 2 * i] = f.x; y_arr[8 + 2 * i + 1] = f.y;
        }

        float hf[16];
        if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            const uint4 hv0 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid)     : h_src[2 * tid];
            const uint4 hv1 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid + 1) : h_src[2 * tid + 1];
            const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
            const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb0[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb1[i]);
                hf[8 + 2 * i] = h2.x; hf[8 + 2 * i + 1] = h2.y;
            }
        }

        const float iw = s_iw[b];
        uint4 out_h0, out_h1;
        __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
        __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[16];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh0[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
            oh1[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
            if constexpr (SrcI8) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
            const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
            if ((tid & 3) == 0) {
                reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[tid >> 2] =
                    static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
            }
            uint4 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 16;
            uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off);
            if (cs_hout) eng_st_cs_u4(qdst, qval);
            else         *qdst = qval;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            if (cs_hout) {
                eng_st_cs_u4(h_dst + 2 * tid,     out_h0);
                eng_st_cs_u4(h_dst + 2 * tid + 1, out_h1);
            } else {
                h_dst[2 * tid]     = out_h0;
                h_dst[2 * tid + 1] = out_h1;
            }
        }
        if constexpr (SrcI8) {
            if (b + 1 < 4) {
                const int64_t off_n = static_cast<int64_t>(m) * 8192 + (b + 1) * 2048 + tid * 16;
                const uint4* q_srcn = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off_n);
                q_pf  = cs_hout ? eng_ld_cs_u4(q_srcn) : *q_srcn;
                sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (b + 1) * 64 + (tid >> 1)]);
            }
        }

        sq = eng_warp_sum(sq);
        if (lane == 0) sw[sb][wid] = sq;
        __syncthreads();

        float v_sq = (lane < 4) ? sw[sb][lane] : 0.0f;
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 2);
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 1);
        const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_norm_w + b * 2048);
        const uint4 wv0 = planes ? planes[b * 256 + tid]       : nw_u4[2 * tid];
        const uint4 wv1 = planes ? planes[b * 256 + 128 + tid] : nw_u4[2 * tid + 1];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        uint4 nop16;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh0[i]);
            const float2 wf2 = __bfloat1622float2(wb0[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh1[i]);
            const float2 wf2 = __bfloat1622float2(wb1[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[8 + 2 * i] = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[9 + 2 * i] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint4*>(next_hn_fp8 + h_off)[tid] = nop16;

        float xf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) xf[i] = static_cast<float>(fp8_arr[i]);
        const int w_idx0 = b * 256 + 2 * tid;
        auto dot16 = [&](int row, float& acc) {
            const uint4* wi_ptr = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192);
            const int pi = (row + 1) * 1024 + b * 256 + tid;
            const uint4 wi0 = planes ? planes[pi]       : wi_ptr[w_idx0];
            const uint4 wi1 = planes ? planes[pi + 128] : wi_ptr[w_idx0 + 1];
            const __nv_bfloat162* wib0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wib1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib0[i]);
                acc = fmaf(xf[2 * i], t.x, fmaf(xf[2 * i + 1], t.y, acc));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib1[i]);
                acc = fmaf(xf[8 + 2 * i], t.x, fmaf(xf[8 + 2 * i + 1], t.y, acc));
            }
        };
        dot16(0, a0); dot16(1, a1); dot16(2, a2); dot16(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

template<bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(128, 3)
w8_i8_1bar_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    const uint4* __restrict__ planes = nullptr
) {
    (void)M_total_hint; (void)next_norm_w; (void)next_w_inj;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // stream b = 0..3!
    const int lane = tid & 31;
    const int b    = wid;
    constexpr bool cs_hout = StreamHOut;

    __shared__ float sw_inj[4][4];

    // Read stream b's injection weight directly (uniform across warp b; written only AFTER final __syncthreads()!)
    const float iw = __bfloat162float(inj_io[m * 4 + b]);
    const uint4* y_row_u4 = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048);

    uint4 oh0_arr[4], oh1_arr[4];
    float sq_g[4];

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int t = g * 32 + lane; // 0..127 within stream b
        const uint4 yv0 = y_row_u4[2 * t];
        const uint4 yv1 = y_row_u4[2 * t + 1];
        const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
        const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);

        float hf[16];
        if constexpr (SrcI8) {
            const int64_t off_s = static_cast<int64_t>(m) * 8192 + b * 2048 + t * 16;
            const uint4* q_src = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off_s);
            const uint4 q_pf = cs_hout ? eng_ld_cs_u4(q_src) : *q_src;
            const float sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (t >> 1)]);
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            const uint4 hv0 = cs_hout ? eng_ld_cs_u4(h_src + 2 * t)     : h_src[2 * t];
            const uint4 hv1 = cs_hout ? eng_ld_cs_u4(h_src + 2 * t + 1) : h_src[2 * t + 1];
            const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
            const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb0[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb1[i]);
                hf[8 + 2 * i] = h2.x; hf[8 + 2 * i + 1] = h2.y;
            }
        }

        uint4 out_h0, out_h1;
        __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
        __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[16];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 yf = __bfloat1622float2(yb0[i]);
            const float p0 = __bfloat162float(__float2bfloat16_rn(yf.x * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(yf.y * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh0[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 yf = __bfloat1622float2(yb1[i]);
            const float p0 = __bfloat162float(__float2bfloat16_rn(yf.x * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(yf.y * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
            oh1[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        oh0_arr[g] = out_h0;
        oh1_arr[g] = out_h1;
        sq_g[g] = sq;

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
            const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[t >> 2] =
                    static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
            }
            uint4 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                qv[i] = static_cast<int8_t>(__float2int_rn(b2f[i] * inv));
            }
            const int64_t off_d = static_cast<int64_t>(m) * 8192 + b * 2048 + t * 16;
            uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off_d);
            if (cs_hout) eng_st_cs_u4(qdst, qval);
            else         *qdst = qval;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            if (cs_hout) {
                eng_st_cs_u4(h_dst + 2 * t,     out_h0);
                eng_st_cs_u4(h_dst + 2 * t + 1, out_h1);
            } else {
                h_dst[2 * t]     = out_h0;
                h_dst[2 * t + 1] = out_h1;
            }
        }
    }

    // Exact IEEE-754 summation tree matching w6_i8_k (xor 2 then xor 1 across the 4 sub-warps g=0..3!)
    const float v_sq = (eng_warp_sum(sq_g[0]) + eng_warp_sum(sq_g[2])) +
                       (eng_warp_sum(sq_g[1]) + eng_warp_sum(sq_g[3]));
    const float rstd = rsqrtf(v_sq * (1.0f / 2048.0f) + eps);

    const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int t = g * 32 + lane;
        const __nv_bfloat162* ob0 = reinterpret_cast<const __nv_bfloat162*>(&oh0_arr[g]);
        const __nv_bfloat162* ob1 = reinterpret_cast<const __nv_bfloat162*>(&oh1_arr[g]);
        const uint4 wv0 = planes[b * 256 + t];
        const uint4 wv1 = planes[b * 256 + 128 + t];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        uint4 nop16;
        float xf[16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 bf = __bfloat1622float2(p < 4 ? ob0[p] : ob1[p - 4]);
            const float2 wf = __bfloat1622float2(p < 4 ? wb0[p] : wb1[p - 4]);
            const auto z = __floats2bfloat162_rn(bf.x * rstd * (1.f + wf.x), bf.y * rstd * (1.f + wf.y));
            const __nv_fp8x2_e4m3 q(z);
            reinterpret_cast<uint16_t*>(&nop16)[p] = q.__x;
            const float2 pair = static_cast<float2>(q);
            xf[2 * p] = pair.x; xf[2 * p + 1] = pair.y;
        }
        reinterpret_cast<uint4*>(next_hn_fp8 + h_off)[t] = nop16;

        auto dot16 = [&](int row, float& acc) {
            const int pi = (row + 1) * 1024 + b * 256 + t;
            const uint4 wi0 = planes[pi];
            const uint4 wi1 = planes[pi + 128];
            const __nv_bfloat162* wib0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wib1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wt = __bfloat1622float2(wib0[i]);
                acc = fmaf(xf[2 * i], wt.x, fmaf(xf[2 * i + 1], wt.y, acc));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wt = __bfloat1622float2(wib1[i]);
                acc = fmaf(xf[8 + 2 * i], wt.x, fmaf(xf[8 + 2 * i + 1], wt.y, acc));
            }
        };
        dot16(0, a0); dot16(1, a1); dot16(2, a2); dot16(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}


// HC mode 5, both sides INT8. Each thread owns the same sixteen contiguous
// channels of all four streams and reuses one copy of Y. A single cross-warp
// barrier makes the four RMS sums visible. Packed BF16 updates stay live in
// registers until normalization. The FP8 HN destination is ring scratch. It
// outlives W_down and is retired by W_up, unlike the long-lived residual.
template<bool EMIT_NV4 = false>
__global__ void __launch_bounds__(128, 4)
w11_hc_i8_k(__nv_fp8_e4m3* __restrict__ h, __nv_bfloat16* __restrict__ sc,
             const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
             __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes,
             int M, float eps,
             uint8_t* __restrict__ hn_nv4_q = nullptr,
             uint8_t* __restrict__ hn_nv4_s = nullptr) {
    const int r=blockIdx.x, t=threadIdx.x, lane=t&31, warp=t>>5;
    if (r>=M) return;
    __shared__ float sums[4][4], dots[4][4];
    const auto yp=reinterpret_cast<const uint4*>(y+r*2048)+2*t;
    const uint4 yvec[2]={eng_ld_cs_u4(yp),eng_ld_cs_u4(yp+1)};
    const uint2 gi=reinterpret_cast<const uint2*>(inj)[r];
    auto hp=reinterpret_cast<uint4*>(h+r*8192)+t;
    auto sp=sc+r*256+(t>>1);
    uint4 raw[4];
    float scale[4];
    #pragma unroll
    for (int b=0;b<4;++b) {
        raw[b]=eng_ld_cs_u4(hp+b*128);
        scale[b]=__bfloat162float(sp[b*64]);
    }
    __nv_bfloat162 x[4][8];
    #pragma unroll
    for (int b=0;b<4;++b) {
        const auto q=reinterpret_cast<const int8_t*>(&raw[b]);
        const auto gate=__bfloat162bfloat162(reinterpret_cast<const __nv_bfloat16*>(&gi)[b]);
        float sq=0.f, am=0.f;
        #pragma unroll
        for (int i=0;i<8;++i) {
            const auto v=reinterpret_cast<const __nv_bfloat162*>(yvec)[i];
            const float2 p=__bfloat1622float2(__hmul2(v,gate));
            x[b][i]=__floats2bfloat162_rn(float(q[2*i])*scale[b]+p.x,
                                          float(q[2*i+1])*scale[b]+p.y);
            const float2 f=__bfloat1622float2(x[b][i]);
            sq=fmaf(f.x,f.x,fmaf(f.y,f.y,sq));
            am=fmaxf(am,fmaxf(fabsf(f.x),fabsf(f.y)));
        }
        sq=eng_warp_sum(sq);
        if (!lane) sums[b][warp]=sq;
        // Even and odd lanes both finish loading their shared scale before
        // the even lane updates it.
        __syncwarp();
        am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,1));
        const float inv=am>0.f ? (am>=127.f*1.e-30f ? 127.f/am : 1.f/1.e-30f) : 0.f;
        if (!(t&1)) sp[b*64]=__float2bfloat16_rn(am>0.f?fmaxf(am*(1.f/127.f),1.e-30f):0.f);
        uint4 packed;
        #pragma unroll
        for (int i=0;i<4;++i) {
            const float2 a=__bfloat1622float2(x[b][2*i]), d=__bfloat1622float2(x[b][2*i+1]);
            // Separate RN multiply and signed-byte round, including halfway ties.
            const auto lo=__byte_perm(__float2int_rn(a.x*inv),__float2int_rn(a.y*inv),0x0040);
            const auto hi=__byte_perm(__float2int_rn(d.x*inv),__float2int_rn(d.y*inv),0x0040);
            reinterpret_cast<unsigned*>(&packed)[i]=__byte_perm(lo,hi,0x5410);
        }
        eng_st_cs_u4(hp+b*128,packed);
    }
    __syncthreads();
    float total=sums[(lane>>2)&3][lane&3];
    total+=__shfl_xor_sync(0xffffffffu,total,2);
    total+=__shfl_xor_sync(0xffffffffu,total,1);
    const float local_inv=rsqrtf(total*(1.f/2048.f)+eps);
    float acc[4]={};
    unsigned long long hot;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    #pragma unroll
    for (int b=0;b<4;++b) {
        const float rstd=__shfl_sync(0xffffffffu,local_inv,4*b);
        uint4 packed;
        float nv4_v[16];
        float nv4_am = 0.0f;
        #pragma unroll
        for (int j=0;j<2;++j) {
            const auto src=planes+b*256+j*128+t;
            const uint4 nw=src[0];
            uint4 iw[4];
            #pragma unroll
            for (int c=0;c<4;++c) iw[c]=src[(c+1)*1024];
            #pragma unroll
            for (int i=0;i<4;++i) {
                const auto w=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw)[i]);
                const auto a=__bfloat1622float2(x[b][4*j+i]);
                const __nv_fp8x2_e4m3 pair(__floats2bfloat162_rn(
                    a.x*rstd*(1.f+w.x),a.y*rstd*(1.f+w.y)));
                reinterpret_cast<uint16_t*>(&packed)[4*j+i]=pair.__x;
                const auto f=eng_decode_fp8x2_f2(pair.__x);
                if constexpr (EMIT_NV4) {
                    const int idx16 = (4 * j + i) * 2;
                    nv4_v[idx16]     = f.x;
                    nv4_v[idx16 + 1] = f.y;
                    nv4_am = fmaxf(nv4_am, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                #pragma unroll
                for (int c=0;c<4;++c) {
                    const auto u=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw[c])[i]);
                    acc[c]=fmaf(f.x,u.x,fmaf(f.y,u.y,acc[c]));
                }
            }
        }
        auto dst=reinterpret_cast<uint4*>(hn+r*8192)+128*b+t;
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(dst),"r"(packed.x),"r"(packed.y),"r"(packed.z),"r"(packed.w),"l"(hot) : "memory");
        if constexpr (EMIT_NV4) {
            const float raw_s = fminf(fmaxf(nv4_am * (1.0f / 6.0f), 1e-12f), 448.0f);
            const __nv_fp8_e4m3 sc_nv4(raw_s);
            const uint8_t sb_nv4 = *reinterpret_cast<const uint8_t*>(&sc_nv4);
            const int g16 = 128 * b + t;
            hn_nv4_s[q4_nvfp4_sf_offset(r, g16, 512)] = sb_nv4;
            const float sf_nv4 = static_cast<float>(sc_nv4);
            const float inv_nv4 = (sf_nv4 > 0.0f) ? (1.0f / sf_nv4) : 0.0f;
            uint2 qv;
            uint8_t* qb = reinterpret_cast<uint8_t*>(&qv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t lo = q4_nvfp4_e2m1(nv4_v[2 * k] * inv_nv4);
                const uint8_t hi = q4_nvfp4_e2m1(nv4_v[2 * k + 1] * inv_nv4);
                qb[k] = static_cast<uint8_t>((hi << 4) | lo);
            }
            uint2* qdst = reinterpret_cast<uint2*>(hn_nv4_q + static_cast<size_t>(r) * 4096) + g16;
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(qdst),"r"(qv.x),"r"(qv.y),"l"(hot) : "memory");
        }
    }
    const float a0=acc[0],a1=acc[1],a2=acc[2],a3=acc[3];
    const float p01=((lane&1)?a1:a0)+__shfl_xor_sync(0xffffffffu,((lane&1)?a0:a1),1);
    const float p23=((lane&1)?a3:a2)+__shfl_xor_sync(0xffffffffu,((lane&1)?a2:a3),1);
    float v=((lane&2)?p23:p01)+__shfl_xor_sync(0xffffffffu,((lane&2)?p01:p23),2);
    v+=__shfl_xor_sync(0xffffffffu,v,4);
    v+=__shfl_xor_sync(0xffffffffu,v,8);
    v+=__shfl_xor_sync(0xffffffffu,v,16);
    if (lane<4) dots[lane][warp]=v;
    __syncthreads();
    if (t<4) {
        const auto d=dots[t];
        const float sum=(d[0]+d[1])+(d[2]+d[3]);
        inj[r*4+t]=__float2bfloat16_rn(2.f*eng_sigmoid(sum*.25f));
    }
}

// Packed INT8 combine. Four independent groups per block consume the
// same 80 KiB of BF16 weights, staged once per SM for a 768-row slab.
// Each group owns exactly the original 128 lanes, including both reduction
// trees. The streaming alternative lets the L1 cache manage those weights.
template<bool Cache>
__global__ void __launch_bounds__(Cache ? 512 : 128, Cache ? 1 : 4)
w12_hc_i8_k(__nv_fp8_e4m3* __restrict__ h, __nv_bfloat16* __restrict__ sc,
            const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
            __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes,
            int M, float eps) {
    constexpr int groups=Cache?4:1;
    const int group=threadIdx.x>>7;
    const int t=threadIdx.x&127, lane=t&31, warp=t>>5;
    extern __shared__ uint4 w12cache[];
    __shared__ float s[groups][4][4], d[groups][4][4];
    auto& sums=s[group];
    auto& dots=d[group];
    if constexpr(Cache) {
        #pragma unroll
        for (int i=0;i<10;++i)
            eng_cp_async_cg_16(w12cache+threadIdx.x+i*512,planes+threadIdx.x+i*512,true);
        eng_cp_async_commit();
        eng_cp_async_wait<0>();
        __syncthreads();
    }
    // Each row group uses its own barrier. The dot barrier also protects
    // prior reads of sums. The next sum barrier protects prior reads of dots.
    const auto sync_row=[&]() {
        if constexpr(Cache) asm volatile("bar.sync %0, 128;"::"r"(group+1):"memory");
        else __syncthreads();
    };
    // Plane vectors are reused on this SM. Keep the residual and Y reads
    // from competing for the normal-priority lines needed by W_down.
    unsigned long long cold;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    auto read_once=[&](const uint4* p) {
        uint4 v;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p),"l"(cold));
        return v;
    };
    auto read_plane=[](const uint4* p) {
        if constexpr(Cache) return *p;
        else {
            uint4 v;
            asm volatile("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
            return v;
        }
    };
    #pragma unroll 1
    for (int r=blockIdx.x*groups+group; r<M; r+=gridDim.x*groups) {
        const auto yp=reinterpret_cast<const uint4*>(y+r*2048)+2*t;
        const uint4 yvec[2]={read_once(yp),read_once(yp+1)};
        const uint2 gi=reinterpret_cast<const uint2*>(inj)[r];
        auto hp=reinterpret_cast<uint4*>(h+r*8192)+t;
        auto sp=sc+r*256+(t>>1);
        uint4 raw[4];
        float scale[4];
        #pragma unroll
        for (int b=0;b<4;++b) {
            raw[b]=read_once(hp+b*128);
            scale[b]=__bfloat162float(sp[b*64]);
        }
        __nv_bfloat162 x[4][8];
        #pragma unroll
        for (int b=0;b<4;++b) {
            const auto q=reinterpret_cast<const int8_t*>(&raw[b]);
            const auto gate=__bfloat162bfloat162(reinterpret_cast<const __nv_bfloat16*>(&gi)[b]);
            float sq=0.f, am=0.f;
            #pragma unroll
            for (int i=0;i<8;++i) {
                const auto v=reinterpret_cast<const __nv_bfloat162*>(yvec)[i];
                const float2 p=__bfloat1622float2(__hmul2(v,gate));
                x[b][i]=__floats2bfloat162_rn(float(q[2*i])*scale[b]+p.x,
                                              float(q[2*i+1])*scale[b]+p.y);
                const float2 f=__bfloat1622float2(x[b][i]);
                sq=fmaf(f.x,f.x,fmaf(f.y,f.y,sq));
                am=fmaxf(am,fmaxf(fabsf(f.x),fabsf(f.y)));
            }
            sq=eng_warp_sum(sq);
            if (!lane) sums[b][warp]=sq;
            // Even and odd lanes both finish loading their shared scale before
            // the even lane updates it.
            __syncwarp();
            am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,1));
            const float inv=am>0.f ? (am>=127.f*1.e-30f ? 127.f/am : 1.f/1.e-30f) : 0.f;
            if (!(t&1)) sp[b*64]=__float2bfloat16_rn(am>0.f?fmaxf(am*(1.f/127.f),1.e-30f):0.f);
            uint4 packed;
            #pragma unroll
            for (int i=0;i<4;++i) {
                const float2 a=__bfloat1622float2(x[b][2*i]), d=__bfloat1622float2(x[b][2*i+1]);
                // Separate RN multiply and signed-byte round, including halfway ties.
                const auto lo=__byte_perm(__float2int_rn(a.x*inv),__float2int_rn(a.y*inv),0x0040);
                const auto hi=__byte_perm(__float2int_rn(d.x*inv),__float2int_rn(d.y*inv),0x0040);
                reinterpret_cast<unsigned*>(&packed)[i]=__byte_perm(lo,hi,0x5410);
            }
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(hp+b*128),"r"(packed.x),"r"(packed.y),"r"(packed.z),"r"(packed.w),"l"(cold) : "memory");
        }
        sync_row();
        float total=sums[(lane>>2)&3][lane&3];
        total+=__shfl_xor_sync(0xffffffffu,total,2);
        total+=__shfl_xor_sync(0xffffffffu,total,1);
        const float local_inv=rsqrtf(total*(1.f/2048.f)+eps);
        float acc[4]={};
        unsigned long long hot;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
        #pragma unroll
        for (int b=0;b<4;++b) {
            const float rstd=__shfl_sync(0xffffffffu,local_inv,4*b);
            uint4 packed;
            #pragma unroll
            for (int j=0;j<2;++j) {
                const auto src=(Cache?w12cache:planes)+b*256+j*128+t;
                const uint4 nw=read_plane(src);
                uint4 iw[4];
                #pragma unroll
                for (int c=0;c<4;++c) iw[c]=read_plane(src+(c+1)*1024);
                #pragma unroll
                for (int i=0;i<4;++i) {
                    const auto w=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw)[i]);
                    const auto a=__bfloat1622float2(x[b][4*j+i]);
                    const __nv_fp8x2_e4m3 pair(__floats2bfloat162_rn(
                        a.x*rstd*(1.f+w.x),a.y*rstd*(1.f+w.y)));
                    reinterpret_cast<uint16_t*>(&packed)[4*j+i]=pair.__x;
                    const auto f=eng_decode_fp8x2_f2(pair.__x);
                    #pragma unroll
                    for (int c=0;c<4;++c) {
                        const auto u=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw[c])[i]);
                        acc[c]=fmaf(f.x,u.x,fmaf(f.y,u.y,acc[c]));
                    }
                }
            }
            auto dst=reinterpret_cast<uint4*>(hn+r*8192)+128*b+t;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(dst),"r"(packed.x),"r"(packed.y),"r"(packed.z),"r"(packed.w),"l"(hot) : "memory");
        }
        const float a0=acc[0],a1=acc[1],a2=acc[2],a3=acc[3];
        const float p01=((lane&1)?a1:a0)+__shfl_xor_sync(0xffffffffu,((lane&1)?a0:a1),1);
        const float p23=((lane&1)?a3:a2)+__shfl_xor_sync(0xffffffffu,((lane&1)?a2:a3),1);
        float v=((lane&2)?p23:p01)+__shfl_xor_sync(0xffffffffu,((lane&2)?p01:p23),2);
        v+=__shfl_xor_sync(0xffffffffu,v,4);
        v+=__shfl_xor_sync(0xffffffffu,v,8);
        v+=__shfl_xor_sync(0xffffffffu,v,16);
        if (lane<4) dots[lane][warp]=v;
        sync_row();
        if (t<4) {
            const auto d=dots[t];
            const float sum=(d[0]+d[1])+(d[2]+d[3]);
            inj[r*4+t]=__float2bfloat16_rn(2.f*eng_sigmoid(sum*.25f));
        }
    }
}

inline void w12_launch_hc(int mode, __nv_fp8_e4m3* h, __nv_bfloat16* sc,
                          const __nv_bfloat16* y, __nv_bfloat16* inj,
                          __nv_fp8_e4m3* hn, const uint4* planes,
                          int rows, float eps, cudaStream_t st) {
    if (mode==1) {
        constexpr int bytes=5120*sizeof(uint4);
        static const auto status=cudaFuncSetAttribute(w12_hc_i8_k<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        ENG_CUDA_CHECK(status);
        w12_hc_i8_k<true><<<48,512,bytes,st>>>(h,sc,y,inj,hn,planes,rows,eps);
    } else {
        w12_hc_i8_k<false><<<192,128,0,st>>>(h,sc,y,inj,hn,planes,rows,eps);
    }
}

// Four rows share a norm plane and four injection planes. Keep W6's 16-wide
// lane and FP32 accumulation order. In particular the outer reduction runs
// across streams BEFORE the warp butterfly for injection, unlike W8 1bar.
__global__ void __launch_bounds__(128, 3)
w9_hc4_k(__nv_fp8_e4m3* __restrict__ h, __nv_bfloat16* __restrict__ sc,
          const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
          __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes,
          int M, float eps) {
    const int base = blockIdx.x * 4;
    if (base + 4 > M) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ uint4 sy[4][2][128];
    __shared__ float iw[4][4], sums[2][4][4], dots[4][4][4];

    // Deinterleave Y's uint4 pairs while staging the four rows. Each
    // subsequent stream reads conflict-free parallel 16-byte vectors.
    #pragma unroll
    for (int z=0; z<4; ++z) {
        const auto yp = reinterpret_cast<const uint4*>(y + (base+z)*2048);
        #pragma unroll
        for (int i=0; i<2; ++i)
            eng_cp_async_cg_16(&sy[z][t&1][i*64 + (t>>1)], yp+i*128+t, true);
    }
    eng_cp_async_commit();
    if (t < 16) iw[t>>2][t&3] = __bfloat162float(inj[base*4 + t]);
    float acc[4][4] = {};
    eng_cp_async_wait<0>();
    __syncthreads();
    #pragma unroll 1
    for (int b=0; b<4; ++b) {
        __nv_bfloat162 x[4][8];
        #pragma unroll
        for (int z=0; z<4; ++z) {
            const int row = (base+z)*4 + b;
            auto hp = reinterpret_cast<uint4*>(h) + row*128 + t;
            const uint4 bytes = eng_ld_cs_u4(hp);
            const auto q = reinterpret_cast<const int8_t*>(&bytes);
            const float scale = __bfloat162float(sc[row*64 + (t>>1)]);
            const auto gate = __float2bfloat162_rn(iw[z][b]);
            float sq=0.f, am=0.f;
            #pragma unroll
            for (int j=0; j<2; ++j) {
                const uint4 v=sy[z][j][t];
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    const int p=j*4+i;
                    const auto prod=__bfloat1622float2(__hmul2(
                        reinterpret_cast<const __nv_bfloat162*>(&v)[i], gate));
                    x[z][p]=__floats2bfloat162_rn(float(q[2*p])*scale + prod.x,
                                                  float(q[2*p+1])*scale + prod.y);
                    const float2 f=__bfloat1622float2(x[z][p]);
                    sq=fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                    am=fmaxf(am, fmaxf(fabsf(f.x),fabsf(f.y)));
                }
            }
            sq=eng_warp_sum(sq);
            if (!lane) sums[b&1][z][warp]=sq;
            // Partner lanes read the same scale before the even lane replaces it.
            __syncwarp();
            am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,1));
            const float inv=am > 0.f ? (am >= 127.f*1.e-30f ? 127.f/am : 1.f/1.e-30f) : 0.f;
            if (!(t&1)) sc[row*64 + (t>>1)] =
                __float2bfloat16_rn(am>0.f ? fmaxf(am*(1.f/127.f),1.e-30f) : 0.f);
            // inv bounds finite values by 127 (modulo the final ulp).
            // 1.5*2^23 has unit spacing and zero low byte. Two explicit
            // RN operations preserve W6's multiply then integer rounding,
            // including half ties, without contracting to an FFMA.
            auto quant=[](float v, float inv) {
                return __float_as_uint(__fadd_rn(12582912.f, __fmul_rn(v,inv)));
            };
            uint4 packed;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const float2 a=__bfloat1622float2(x[z][2*i]);
                const float2 b=__bfloat1622float2(x[z][2*i+1]);
                const unsigned lo=__byte_perm(quant(a.x,inv),quant(a.y,inv),0x0040);
                const unsigned hi=__byte_perm(quant(b.x,inv),quant(b.y,inv),0x0040);
                reinterpret_cast<unsigned*>(&packed)[i]=__byte_perm(lo,hi,0x5410);
            }
            eng_st_cs_u4(hp,packed);
        }
        __syncthreads();

        // One four-lane XOR reduction per row, broadcast the lane-zero result.
        float total=sums[b&1][(lane>>2)&3][lane&3];
        total+=__shfl_xor_sync(0xffffffffu,total,2);
        total+=__shfl_xor_sync(0xffffffffu,total,1);
        const float local_inv=rsqrtf(total*(1.f/2048.f)+eps);
        float rstd[4];
        #pragma unroll
        for (int z=0; z<4; ++z)
            rstd[z]=__shfl_sync(0xffffffffu,local_inv,z*4);

        uint4 normed[4];
        // Stream a half-plane at a time. Re-use each expanded BF16 weight
        // in all four rows. Narrow to BF16 before the W6 E4M3 round trip.
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const int off=b*256 + j*128 + t;
            const uint4 nw=eng_ld_ca_u4(planes+off);
            uint4 weights[4];
            #pragma unroll
            for (int c=0; c<4; ++c) weights[c]=eng_ld_ca_u4(planes+(c+1)*1024+off);
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const auto w=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw)[i]);
                const int p=j*4+i;
                float2 f[4];
                #pragma unroll
                for (int z=0; z<4; ++z) {
                    const auto a=__bfloat1622float2(x[z][p]);
                    const __nv_fp8x2_e4m3 pair(__floats2bfloat162_rn(
                        a.x*rstd[z]*(1.f+w.x), a.y*rstd[z]*(1.f+w.y)));
                    reinterpret_cast<uint16_t*>(&normed[z])[p]=pair.__x;
                    f[z]=eng_decode_fp8x2_f2(pair.__x);
                }
                #pragma unroll
                for (int c=0; c<4; ++c) {
                    const auto u=__bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(&weights[c])[i]);
                    #pragma unroll
                    for (int z=0; z<4; ++z)
                        acc[z][c]=fmaf(f[z].x,u.x,fmaf(f[z].y,u.y,acc[z][c]));
                }
            }
        }
        #pragma unroll
        for (int z=0; z<4; ++z)
            reinterpret_cast<uint4*>(hn)[((base+z)*4+b)*128+t]=normed[z];
    }
    #pragma unroll
    for (int z=0; z<4; ++z) {
        const float a0=acc[z][0], a1=acc[z][1], a2=acc[z][2], a3=acc[z][3];
        const float p01=((lane&1)?a1:a0) + __shfl_xor_sync(0xffffffffu,((lane&1)?a0:a1),1);
        const float p23=((lane&1)?a3:a2) + __shfl_xor_sync(0xffffffffu,((lane&1)?a2:a3),1);
        float v=((lane&2)?p23:p01) + __shfl_xor_sync(0xffffffffu,((lane&2)?p01:p23),2);
        v+=__shfl_xor_sync(0xffffffffu,v,4);
        v+=__shfl_xor_sync(0xffffffffu,v,8);
        v+=__shfl_xor_sync(0xffffffffu,v,16);
        if (lane<4) dots[z][lane][warp]=v;
    }
    __syncthreads();
    if (t<16) {
        const auto d=dots[t>>2][t&3];
        const float sum=(d[0]+d[1])+(d[2]+d[3]);
        inj[base*4+t]=__float2bfloat16_rn(2.f*eng_sigmoid(sum*.25f));
    }
}

template<bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(128, 6)
w6_i8_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    const uint4* __restrict__ planes = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..127 (16 elements per thread = 2048 cols)
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    constexpr bool cs_hout = StreamHOut;

    __shared__ float s_iw[4];
    __shared__ float sw[2][4];
    __shared__ float sw_inj[4][4];

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    const uint4* y_row_u4 = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048);
    const uint4 yv0 = y_row_u4[2 * tid];
    const uint4 yv1 = y_row_u4[2 * tid + 1];

    uint4 q_pf{};
    float sc_pf = 0.0f;
    if constexpr (SrcI8) {
        const int64_t off0 = static_cast<int64_t>(m) * 8192 + tid * 16;
        const uint4* q_src0 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off0);
        q_pf  = cs_hout ? eng_ld_cs_u4(q_src0) : *q_src0;
        sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (tid >> 1)]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const int sb = b & 1;
        const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
        const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
        float y_arr[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb0[i]);
            y_arr[2 * i] = f.x; y_arr[2 * i + 1] = f.y;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb1[i]);
            y_arr[8 + 2 * i] = f.x; y_arr[8 + 2 * i + 1] = f.y;
        }

        float hf[16];
        if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            const uint4 hv0 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid)     : h_src[2 * tid];
            const uint4 hv1 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid + 1) : h_src[2 * tid + 1];
            const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
            const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb0[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb1[i]);
                hf[8 + 2 * i] = h2.x; hf[8 + 2 * i + 1] = h2.y;
            }
        }

        const float iw = s_iw[b];
        uint4 out_h0, out_h1;
        __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
        __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[16];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh0[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
            oh1[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
            if constexpr (SrcI8) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
            const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
            if ((tid & 3) == 0) {
                reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[tid >> 2] =
                    static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
            }
            uint4 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(qi);
            }
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 16;
            uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off);
            if (cs_hout) eng_st_cs_u4(qdst, qval);
            else         *qdst = qval;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            if (cs_hout) {
                eng_st_cs_u4(h_dst + 2 * tid,     out_h0);
                eng_st_cs_u4(h_dst + 2 * tid + 1, out_h1);
            } else {
                h_dst[2 * tid]     = out_h0;
                h_dst[2 * tid + 1] = out_h1;
            }
        }
        if constexpr (SrcI8) {
            if (b + 1 < 4) {
                const int64_t off_n = static_cast<int64_t>(m) * 8192 + (b + 1) * 2048 + tid * 16;
                const uint4* q_srcn = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off_n);
                q_pf  = cs_hout ? eng_ld_cs_u4(q_srcn) : *q_srcn;
                sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (b + 1) * 64 + (tid >> 1)]);
            }
        }

        sq = eng_warp_sum(sq);
        if (lane == 0) sw[sb][wid] = sq;
        __syncthreads();

        float v_sq = (lane < 4) ? sw[sb][lane] : 0.0f;
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 2);
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 1);
        const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_norm_w + b * 2048);
        const uint4 wv0 = planes[b * 256 + tid];
        const uint4 wv1 = planes[b * 256 + 128 + tid];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        uint4 nop16;
        float xf[16];
        #pragma unroll
        for (int p=0;p<8;p++) {
            const float2 w=__bfloat1622float2(p<4?wb0[p]:wb1[p-4]);
            const auto z=__floats2bfloat162_rn(b2f[p*2]*rstd*(1.f+w.x), b2f[p*2+1]*rstd*(1.f+w.y));
            const __nv_fp8x2_e4m3 q(z);
            reinterpret_cast<uint16_t*>(&nop16)[p]=q.__x;
            float2 pair=static_cast<float2>(q);
            xf[2*p]=pair.x; xf[2*p+1]=pair.y;
        }
        reinterpret_cast<uint4*>(next_hn_fp8 + h_off)[tid] = nop16;
        const int w_idx0 = b * 256 + 2 * tid;
        auto dot16 = [&](int row, float& acc) {
            const uint4* wi_ptr = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192);
            const int pi = (row + 1) * 1024 + b * 256 + tid;
            const uint4 wi0 = planes[pi];
            const uint4 wi1 = planes[pi + 128];
            const __nv_bfloat162* wib0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wib1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib0[i]);
                acc = fmaf(xf[2 * i], t.x, fmaf(xf[2 * i + 1], t.y, acc));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib1[i]);
                acc = fmaf(xf[8 + 2 * i], t.x, fmaf(xf[8 + 2 * i + 1], t.y, acc));
            }
        };
        dot16(0, a0); dot16(1, a1); dot16(2, a2); dot16(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

template<bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(128, 6)
w7_i8_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    const uint4* __restrict__ planes = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..127 (16 elements per thread = 2048 cols)
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    constexpr bool cs_hout = StreamHOut;

    __shared__ float s_iw[4];
    __shared__ float sw[2][4];
    __shared__ float sw_inj[4][4];

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    const uint4* y_row_u4 = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048);
    const uint4 yv0 = y_row_u4[2 * tid];
    const uint4 yv1 = y_row_u4[2 * tid + 1];

    uint4 q_pf{};
    float sc_pf = 0.0f;
    if constexpr (SrcI8) {
        const int64_t off0 = static_cast<int64_t>(m) * 8192 + tid * 16;
        const uint4* q_src0 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off0);
        q_pf  = cs_hout ? eng_ld_cs_u4(q_src0) : *q_src0;
        sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (tid >> 1)]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 2
    for (int b = 0; b < 4; ++b) {
        const int sb = b & 1;
        const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
        const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
        const auto iw2 = __float2bfloat162_rn(s_iw[b]);
        float hf[16];
        if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            const uint4 hv0 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid)     : h_src[2 * tid];
            const uint4 hv1 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid + 1) : h_src[2 * tid + 1];
            const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
            const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb0[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb1[i]);
                hf[8 + 2 * i] = h2.x; hf[8 + 2 * i + 1] = h2.y;
            }
        }


        uint4 out_h0, out_h1;
        __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
        __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[16];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 prod = __bfloat1622float2(__hmul2(yb0[i],iw2));
            const float p0=prod.x, p1=prod.y;
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh0[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 prod = __bfloat1622float2(__hmul2(yb1[i],iw2));
            const float p0=prod.x, p1=prod.y;
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
            oh1[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
            if constexpr (SrcI8) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
            const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
            if ((tid & 3) == 0) {
                reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[tid >> 2] =
                    static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
            }
            uint4 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(qi);
            }
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 16;
            uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off);
            if (cs_hout) eng_st_cs_u4(qdst, qval);
            else         *qdst = qval;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            if (cs_hout) {
                eng_st_cs_u4(h_dst + 2 * tid,     out_h0);
                eng_st_cs_u4(h_dst + 2 * tid + 1, out_h1);
            } else {
                h_dst[2 * tid]     = out_h0;
                h_dst[2 * tid + 1] = out_h1;
            }
        }
        if constexpr (SrcI8) {
            if (b + 1 < 4) {
                const int64_t off_n = static_cast<int64_t>(m) * 8192 + (b + 1) * 2048 + tid * 16;
                const uint4* q_srcn = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off_n);
                q_pf  = cs_hout ? eng_ld_cs_u4(q_srcn) : *q_srcn;
                sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (b + 1) * 64 + (tid >> 1)]);
            }
        }

        sq = eng_warp_sum(sq);
        if (lane == 0) sw[sb][wid] = sq;
        __syncthreads();

        float v_sq = (lane < 4) ? sw[sb][lane] : 0.0f;
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 2);
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 1);
        const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_norm_w + b * 2048);
        const uint4 wv0 = planes[b * 256 + tid];
        const uint4 wv1 = planes[b * 256 + 128 + tid];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        uint4 nop16;
        float xf[16];
        #pragma unroll
        for (int p=0;p<8;p++) {
            const float2 w=__bfloat1622float2(p<4?wb0[p]:wb1[p-4]);
            const auto z=__floats2bfloat162_rn(b2f[p*2]*rstd*(1.f+w.x), b2f[p*2+1]*rstd*(1.f+w.y));
            const __nv_fp8x2_e4m3 q(z);
            reinterpret_cast<uint16_t*>(&nop16)[p]=q.__x;
            float2 pair=static_cast<float2>(q);
            xf[2*p]=pair.x; xf[2*p+1]=pair.y;
        }
        reinterpret_cast<uint4*>(next_hn_fp8 + h_off)[tid] = nop16;
        const int w_idx0 = b * 256 + 2 * tid;
        auto dot16 = [&](int row, float& acc) {
            const uint4* wi_ptr = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192);
            const int pi = (row + 1) * 1024 + b * 256 + tid;
            const uint4 wi0 = planes[pi];
            const uint4 wi1 = planes[pi + 128];
            const __nv_bfloat162* wib0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wib1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib0[i]);
                acc = fmaf(xf[2 * i], t.x, fmaf(xf[2 * i + 1], t.y, acc));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib1[i]);
                acc = fmaf(xf[8 + 2 * i], t.x, fmaf(xf[8 + 2 * i + 1], t.y, acc));
            }
        };
        dot16(0, a0); dot16(1, a1); dot16(2, a2); dot16(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

__global__ void __launch_bounds__(128, 4)
astra8_comb_k(__nv_fp8_e4m3* h_fp8, __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in, __nv_bfloat16* __restrict__ inj_io,
    __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes, int M, float eps) {
    constexpr bool SrcI8 = true, DstI8 = true, cs_hout = true;
    constexpr int rows=2;
    const int base=blockIdx.x*rows;
    if (base+rows>M) return;
    const int tid=threadIdx.x, wid=tid/32, lane=tid%32;
    __shared__ float iw[rows][4], sw[2][rows][4], sw_inj[rows][4][4];
    if (tid<rows*4) iw[tid/4][tid%4]=__bfloat162float(inj_io[base*4+tid]);
    float a[rows][4]={};
    uint4 y[rows][2];
    #pragma unroll
    for(int z=0;z<rows;++z) {
        auto p = reinterpret_cast<const uint4*>(y_in + (base+z)*2048);
        y[z][0]=p[2*tid]; y[z][1]=p[2*tid+1];
    }
    __syncthreads();
    #pragma unroll 1
    for (int b=0;b<4;++b) {
        float x[rows][16];
        #pragma unroll
        for(int z=0;z<rows;++z) {
            const int m=base+z;
            const uint4 yv0=y[z][0], yv1=y[z][1];
            const uint4 q_pf=eng_ld_cs_u4(reinterpret_cast<const uint4*>(h_fp8)+m*512+b*128+tid);
            const float sc_pf=__bfloat162float(h_sc[m*256+b*64+(tid>>1)]);
            const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
            const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
            const auto iw2 = __float2bfloat162_rn(iw[z][b]);
            float hf[16];
            if constexpr (SrcI8) {
                const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
            }
            uint4 out_h0, out_h1;
            __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
            __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
            float b2f[16];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 prod = __bfloat1622float2(__hmul2(yb0[i],iw2));
                const float p0=prod.x, p1=prod.y;
                const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                oh0[i] = bv;
                const float2 nf = __bfloat1622float2(bv);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 prod = __bfloat1622float2(__hmul2(yb1[i],iw2));
                const float p0=prod.x, p1=prod.y;
                const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
                oh1[i] = bv;
                const float2 nf = __bfloat1622float2(bv);
                b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
                sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }
            if constexpr (DstI8) {
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
                if constexpr (SrcI8) __syncwarp();
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                      : __float2bfloat16(0.0f);
                const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
                const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
                const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
                if ((tid & 3) == 0) {
                    reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[tid >> 2] =
                        static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
                }
                uint4 qval{};
                int8_t* qv = reinterpret_cast<int8_t*>(&qval);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int qi = __float2int_rn(b2f[i] * inv);
                    qv[i] = static_cast<int8_t>(qi);
                }
                const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 16;
                uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off);
                if (cs_hout) eng_st_cs_u4(qdst, qval);
                else         *qdst = qval;
            }

            sq=eng_warp_sum(sq);
            if (!lane) sw[b&1][z][wid]=sq;
            #pragma unroll
            for(int i=0;i<16;++i)x[z][i]=b2f[i];
        }
        __syncthreads();
        const uint4 norm[2]={planes[b*256+tid],planes[b*256+128+tid]};
        #pragma unroll
        for(int z=0;z<rows;++z) {
            float sum=lane<4?sw[b&1][z][lane]:0.f;
            sum+=__shfl_xor_sync(0xffffffffu,sum,2);
            sum+=__shfl_xor_sync(0xffffffffu,sum,1);
            const float scale=__shfl_sync(0xffffffffu,rsqrtf(sum*(1.f/2048.f)+eps),0);
            uint4 nq;
            #pragma unroll
            for(int i=0;i<8;++i){
                const auto nw=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(norm)[i]);
                const auto v=__floats2bfloat162_rn(x[z][2*i]*scale*(1.f+nw.x), x[z][2*i+1]*scale*(1.f+nw.y));
                const __nv_fp8x2_e4m3 pair(v);
                reinterpret_cast<uint16_t*>(&nq)[i]=pair.__x;
                const auto f=eng_decode_fp8x2_f2(pair.__x);
                x[z][2*i]=f.x; x[z][2*i+1]=f.y;
            }
            reinterpret_cast<uint4*>(hn)[(base+z)*512+b*128+tid]=nq;
        }
        #pragma unroll
        for (int c=0;c<4;++c) {
            const auto p=planes + (c+1)*1024 + b*256 + tid;
            const uint4 wi[2]={p[0],p[128]};
            #pragma unroll
            for (int i=0;i<8;++i) {
                float2 w=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(wi)[i]);
                #pragma unroll
                for (int z=0;z<rows;++z)
                    a[z][c]=fmaf(x[z][2*i],w.x,fmaf(x[z][2*i+1],w.y,a[z][c]));
            }
        }
    }
    #pragma unroll
    for(int z=0;z<rows;++z){
        int m=base+z;
        float a0=a[z][0],a1=a[z][1],a2=a[z][2],a3=a[z][3];
    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[z][lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[z][tid][0] + sw_inj[z][tid][1]) + (sw_inj[z][tid][2] + sw_inj[z][tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
    }
}

template<int Src, int Dst, bool StreamHOut = true>
__global__ void __launch_bounds__(128, 6)
q4_hc_combine_norm_winj_pf_w4_k(
    uint2* __restrict__ h4,
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint,
    const uint4* __restrict__ planes = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..127 (16 elements per thread = 2048 cols)
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const bool cs_hout = StreamHOut && (M_total_hint > 1536);

    __shared__ float s_iw[4];
    __shared__ float sw[2][4];
    __shared__ float sw_inj[4][4];

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    const uint4* y_row_u4 = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048);
    const uint4 yv0 = y_row_u4[2 * tid];
    const uint4 yv1 = y_row_u4[2 * tid + 1];

    constexpr bool SrcI8 = Src == 8;
    constexpr bool DstI8 = Dst == 8;
    static_assert(Src == 4 || Dst == 4);
    const int64_t r = int64_t(m) * 512 + tid;
    uint4 q_pf{};
    float sc_pf = 0.0f;
    if constexpr (SrcI8) {
        const int64_t off0 = static_cast<int64_t>(m) * 8192 + tid * 16;
        const uint4* q_src0 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off0);
        q_pf  = cs_hout ? eng_ld_cs_u4(q_src0) : *q_src0;
        sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (tid >> 1)]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const int sb = b & 1;
        const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
        const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
        float y_arr[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb0[i]);
            y_arr[2 * i] = f.x; y_arr[2 * i + 1] = f.y;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(yb1[i]);
            y_arr[8 + 2 * i] = f.x; y_arr[8 + 2 * i + 1] = f.y;
        }

        float hf[16];
        if constexpr (Src == 4) {
            const uint2 v = h4[r + b * 128];
            const float sc = __bfloat162float(h_sc[r / 2 + b * 64]);
            #pragma unroll
            for (int j=0; j<8; ++j) {
                __nv_fp4x2_e2m1 pair;
                pair.__x = uint8_t((j < 4 ? v.x : v.y) >> (8*(j & 3)));
                const float2 p = static_cast<float2>(pair);
                hf[2*j] = p.x * sc;
                hf[2*j+1] = p.y * sc;
            }
        } else if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pf);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hf[i] = static_cast<float>(q8[i]) * sc_pf;
        } else {
            const uint4* h_src = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            const uint4 hv0 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid)     : h_src[2 * tid];
            const uint4 hv1 = cs_hout ? eng_ld_cs_u4(h_src + 2 * tid + 1) : h_src[2 * tid + 1];
            const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
            const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb0[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb1[i]);
                hf[8 + 2 * i] = h2.x; hf[8 + 2 * i + 1] = h2.y;
            }
        }

        const float iw = s_iw[b];
        uint4 out_h0, out_h1;
        __nv_bfloat162* oh0 = reinterpret_cast<__nv_bfloat162*>(&out_h0);
        __nv_bfloat162* oh1 = reinterpret_cast<__nv_bfloat162*>(&out_h1);
        float b2f[16];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh0[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[8 + 2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[8 + 2 * i] + p0, hf[8 + 2 * i + 1] + p1);
            oh1[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[8 + 2 * i] = nf.x; b2f[8 + 2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (Dst == 4) {
            float am = 0.0f;
            #pragma unroll
            for (int j=0; j<16; ++j) am = fmaxf(am, fabsf(b2f[j]));
            // The input/output scale pointer aliases even across format changes.
            if constexpr (Src != 0) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 sb4 = __float2bfloat16_rn(
                am > 0.f ? fmaxf(am * (1.f/6.f), 1e-30f) : 0.f);
            const float is = am > 0.f ? 1.f / __bfloat162float(sb4) : 0.f;
            if (!(tid & 1)) h_sc[r / 2 + b * 64] = sb4;
            uint32_t lo=0, hi=0;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                __nv_fp4x2_e2m1 x(make_float2(b2f[2*j]*is, b2f[2*j+1]*is));
                __nv_fp4x2_e2m1 y(make_float2(b2f[2*j+8]*is, b2f[2*j+9]*is));
                lo |= uint32_t(x.__x) << (8*j);
                hi |= uint32_t(y.__x) << (8*j);
            }
            h4[r + b * 128] = make_uint2(lo,hi);
        } else if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(b2f[i]));
            if constexpr (Src != 0) __syncwarp();
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&scb);
            const uint32_t sc_hi  = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(sc_u16), 2);
            if ((tid & 3) == 0) {
                reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m) * 256 + b * 64)[tid >> 2] =
                    static_cast<uint32_t>(sc_u16) | (sc_hi << 16);
            }
            uint4 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 16;
            uint4* qdst = reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(h_fp8) + off);
            if (cs_hout) eng_st_cs_u4(qdst, qval);
            else         *qdst = qval;
        } else {
            uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);
            if (cs_hout) {
                eng_st_cs_u4(h_dst + 2 * tid,     out_h0);
                eng_st_cs_u4(h_dst + 2 * tid + 1, out_h1);
            } else {
                h_dst[2 * tid]     = out_h0;
                h_dst[2 * tid + 1] = out_h1;
            }
        }
        if constexpr (SrcI8) {
            if (b + 1 < 4) {
                const int64_t off_n = static_cast<int64_t>(m) * 8192 + (b + 1) * 2048 + tid * 16;
                const uint4* q_srcn = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(h_fp8) + off_n);
                q_pf  = cs_hout ? eng_ld_cs_u4(q_srcn) : *q_srcn;
                sc_pf = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + (b + 1) * 64 + (tid >> 1)]);
            }
        }

        if (!next_norm_w || !next_hn_fp8) continue;
        sq = eng_warp_sum(sq);
        if (lane == 0) sw[sb][wid] = sq;
        __syncthreads();

        float v_sq = (lane < 4) ? sw[sb][lane] : 0.0f;
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 2);
        v_sq += __shfl_xor_sync(0xffffffffu, v_sq, 1);
        const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

        const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_norm_w + b * 2048);
        const uint4 wv0 = planes ? planes[b * 256 + tid]       : nw_u4[2 * tid];
        const uint4 wv1 = planes ? planes[b * 256 + 128 + tid] : nw_u4[2 * tid + 1];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        uint4 nop16;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh0[i]);
            const float2 wf2 = __bfloat1622float2(wb0[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh1[i]);
            const float2 wf2 = __bfloat1622float2(wb1[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[8 + 2 * i] = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[9 + 2 * i] = eng_f32_to_fp8_clamp(nf.y);
        }
        reinterpret_cast<uint4*>(next_hn_fp8 + h_off)[tid] = nop16;

        if (!next_w_inj) continue;
        float xf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) xf[i] = static_cast<float>(fp8_arr[i]);
        const int w_idx0 = b * 256 + 2 * tid;
        auto dot16 = [&](int row, float& acc) {
            const uint4* wi_ptr = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192);
            const int pi = (row + 1) * 1024 + b * 256 + tid;
            const uint4 wi0 = planes ? planes[pi]       : wi_ptr[w_idx0];
            const uint4 wi1 = planes ? planes[pi + 128] : wi_ptr[w_idx0 + 1];
            const __nv_bfloat162* wib0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wib1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib0[i]);
                acc = fmaf(xf[2 * i], t.x, fmaf(xf[2 * i + 1], t.y, acc));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(wib1[i]);
                acc = fmaf(xf[8 + 2 * i], t.x, fmaf(xf[8 + 2 * i + 1], t.y, acc));
            }
        };
        dot16(0, a0); dot16(1, a1); dot16(2, a2); dot16(3, a3);
    }

    if (!next_norm_w || !next_hn_fp8 || !next_w_inj) return;
    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = (sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3]);
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

// W17_PF: Symmetric INT6 [-31, 31] (35.5 dB SQNR) & L2-discard HC residual kernel (99 regs, 0 spills, -12.5 ms/8K).
// SRC_MODE / DST_MODE: 0 = BF16 (h_bf16), 1 = INT6 (h_lo [MP,512] uint2 + h_hi [MP,512] uint32), 2 = INT8 (h_i8 [MP,8192]).
template <int SRC_MODE, int DST_MODE, bool DISCARD_Y = false, bool Y_F16 = false>
__global__ void __launch_bounds__(128, 4)
w17_hc_i6_k(
    __nv_bfloat16* __restrict__ h_bf16,
    uint8_t* __restrict__ h_raw,       // h_pf_fp8 base (row offset applied inside via row_off!)
    __nv_bfloat16* __restrict__ h_sc,  // h_pf_sc + row_off * 256
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const uint4* __restrict__ planes,
    int M, int row_off, int MP_stride, float eps,
    float y_f16_inv = 1.0f
) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ float sw[4][4], dots[4][4];
    unsigned long long cold, hot;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"  : "=l"(hot));

    const auto* yp = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(r) * 2048) + 2 * t;
    uint4 y0, y1;
    if constexpr (DISCARD_Y) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(y0.x), "=r"(y0.y), "=r"(y0.z), "=r"(y0.w) : "l"(yp), "l"(cold));
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(y1.x), "=r"(y1.y), "=r"(y1.z), "=r"(y1.w) : "l"(yp + 1), "l"(cold));
        __syncwarp();
        if ((t & 3) == 0) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(yp) : "memory");
        }
    } else {
        y0 = yp[0];
        y1 = yp[1];
    }

    const uint2 gi = reinterpret_cast<const uint2*>(inj_io)[r];
    const int64_t rg = static_cast<int64_t>(row_off + r);
    uint2*    h_lo_base = reinterpret_cast<uint2*>(h_raw);
    uint32_t* h_hi_base = reinterpret_cast<uint32_t*>(h_raw + static_cast<size_t>(MP_stride) * 4096ull);
    auto* sp = h_sc + static_cast<int64_t>(r) * 256 + (t >> 1);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const auto gate = __bfloat162bfloat162(reinterpret_cast<const __nv_bfloat16*>(&gi)[b]);
        const float g_f16 = Y_F16 ? (__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&gi)[b]) * y_f16_inv) : 0.0f;
        __nv_bfloat162 x[8];
        float sq = 0.0f, am = 0.0f;

        if constexpr (SRC_MODE == 1) {
            uint2 lo; uint32_t hi;
            const uint2* p_lo = h_lo_base + rg * 512 + b * 128 + t;
            const uint32_t* p_hi = h_hi_base + rg * 512 + b * 128 + t;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(lo.x), "=r"(lo.y) : "l"(p_lo), "l"(cold));
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                         : "=r"(hi) : "l"(p_hi), "l"(cold));
            const float s = __bfloat162float(sp[b * 64]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w = (i < 4) ? lo.x : lo.y;
                const int sh4 = (i & 3) * 8;
                const int sh2 = i * 4;
                const int q0 = int(((w >> sh4) & 15u) | (((hi >> sh2) & 3u) << 4)) - 32;
                const int q1 = int(((w >> (sh4 + 4)) & 15u) | (((hi >> (sh2 + 2)) & 3u) << 4)) - 32;
                float2 p;
                if constexpr (Y_F16) {
                    const float2 yf = __half22float2(reinterpret_cast<const __half2*>(i < 4 ? &y0 : &y1)[i & 3]);
                    p = make_float2(yf.x * g_f16, yf.y * g_f16);
                } else {
                    const auto v = reinterpret_cast<const __nv_bfloat162*>(i < 4 ? &y0 : &y1)[i & 3];
                    p = __bfloat1622float2(__hmul2(v, gate));
                }
                x[i] = __floats2bfloat162_rn(float(q0) * s + p.x, float(q1) * s + p.y);
                const float2 f = __bfloat1622float2(x[i]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        } else if constexpr (SRC_MODE == 2) {
            uint4 raw;
            const uint4* hp = reinterpret_cast<const uint4*>(h_raw + rg * 8192) + b * 128 + t;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(hp), "l"(cold));
            const float s = __bfloat162float(sp[b * 64]);
            const auto* q = reinterpret_cast<const int8_t*>(&raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 p;
                if constexpr (Y_F16) {
                    const float2 yf = __half22float2(reinterpret_cast<const __half2*>(i < 4 ? &y0 : &y1)[i & 3]);
                    p = make_float2(yf.x * g_f16, yf.y * g_f16);
                } else {
                    const auto v = reinterpret_cast<const __nv_bfloat162*>(i < 4 ? &y0 : &y1)[i & 3];
                    p = __bfloat1622float2(__hmul2(v, gate));
                }
                x[i] = __floats2bfloat162_rn(float(q[2 * i]) * s + p.x, float(q[2 * i + 1]) * s + p.y);
                const float2 f = __bfloat1622float2(x[i]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        } else {
            const uint4* hp = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(r) * 8192 + b * 2048) + 2 * t;
            const uint4 h0 = eng_ld_cs_u4(hp), h1 = eng_ld_cs_u4(hp + 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 hf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(i < 4 ? &h0 : &h1)[i & 3]);
                float2 p;
                if constexpr (Y_F16) {
                    const float2 yf = __half22float2(reinterpret_cast<const __half2*>(i < 4 ? &y0 : &y1)[i & 3]);
                    p = make_float2(yf.x * g_f16, yf.y * g_f16);
                } else {
                    const auto v = reinterpret_cast<const __nv_bfloat162*>(i < 4 ? &y0 : &y1)[i & 3];
                    p = __bfloat1622float2(__hmul2(v, gate));
                }
                x[i] = __floats2bfloat162_rn(hf.x + p.x, hf.y + p.y);
                const float2 f = __bfloat1622float2(x[i]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }

        sq = eng_warp_sum(sq);
        if (lane == 0) sw[b][warp] = sq;
        __syncthreads();
        const float rstd = rsqrtf(((sw[b][0] + sw[b][1]) + (sw[b][2] + sw[b][3])) * (1.0f / 2048.0f) + eps);

        if constexpr (DST_MODE == 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float inv = am > 0.0f ? (am >= 31.0f * 1e-30f ? 31.0f / am : 1e30f) : 0.0f;
            if ((t & 1) == 0) sp[b * 64] = __float2bfloat16_rn(am > 0.0f ? fmaxf(am * (1.0f / 31.0f), 1e-30f) : 0.0f);
            uint32_t ol0 = 0, ol1 = 0, ohi = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f = __bfloat1622float2(x[i]);
                const uint32_t u0 = static_cast<uint32_t>(__float2int_rn(f.x * inv) + 32) & 63u;
                const uint32_t u1 = static_cast<uint32_t>(__float2int_rn(f.y * inv) + 32) & 63u;
                const uint32_t b4 = (u0 & 15u) | ((u1 & 15u) << 4);
                if (i < 4) ol0 |= (b4 << (i * 8));
                else       ol1 |= (b4 << ((i - 4) * 8));
                ohi |= (((u0 >> 4) | ((u1 >> 4) << 2)) << (i * 4));
            }
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(h_lo_base + rg * 512 + b * 128 + t), "r"(ol0), "r"(ol1), "l"(cold) : "memory");
            asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                         :: "l"(h_hi_base + rg * 512 + b * 128 + t), "r"(ohi), "l"(cold) : "memory");
        } else if constexpr (DST_MODE == 2) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float inv = am > 0.0f ? (am >= 127.0f * 1e-30f ? 127.0f / am : 1e30f) : 0.0f;
            if ((t & 1) == 0) sp[b * 64] = __float2bfloat16_rn(am > 0.0f ? fmaxf(am * (1.0f / 127.0f), 1e-30f) : 0.0f);
            uint4 pk;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(x[2 * i]), d = __bfloat1622float2(x[2 * i + 1]);
                const auto lo = __byte_perm(__float2int_rn(a.x * inv), __float2int_rn(a.y * inv), 0x0040);
                const auto hi = __byte_perm(__float2int_rn(d.x * inv), __float2int_rn(d.y * inv), 0x0040);
                reinterpret_cast<unsigned*>(&pk)[i] = __byte_perm(lo, hi, 0x5410);
            }
            uint4* hp = reinterpret_cast<uint4*>(h_raw + rg * 8192) + b * 128 + t;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(hp), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w), "l"(cold) : "memory");
        } else {
            uint4* hp = reinterpret_cast<uint4*>(h_bf16 + static_cast<int64_t>(r) * 8192 + b * 2048) + 2 * t;
            uint4 o0, o1;
            memcpy(&o0, &x[0], 16); memcpy(&o1, &x[4], 16);
            eng_st_cs_u4(hp, o0); eng_st_cs_u4(hp + 1, o1);
        }

        if (next_hn_fp8 && planes) {
            uint4 hnp;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto* src = planes + b * 256 + j * 128 + t;
                const uint4 nw = src[0];
                uint4 iw0 = src[1024], iw1 = src[2048], iw2 = src[3072], iw3 = src[4096];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto w = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&nw)[i]);
                    const auto a = __bfloat1622float2(x[4 * j + i]);
                    const __nv_fp8x2_e4m3 pair(__floats2bfloat162_rn(a.x * rstd * (1.0f + w.x), a.y * rstd * (1.0f + w.y)));
                    reinterpret_cast<uint16_t*>(&hnp)[4 * j + i] = pair.__x;
                    const auto f = eng_decode_fp8x2_f2(pair.__x);
                    const auto u0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw0)[i]);
                    const auto u1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw1)[i]);
                    const auto u2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw2)[i]);
                    const auto u3 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw3)[i]);
                    a0 = fmaf(f.x, u0.x, fmaf(f.y, u0.y, a0));
                    a1 = fmaf(f.x, u1.x, fmaf(f.y, u1.y, a1));
                    a2 = fmaf(f.x, u2.x, fmaf(f.y, u2.y, a2));
                    a3 = fmaf(f.x, u3.x, fmaf(f.y, u3.y, a3));
                }
            }
            auto* dst = reinterpret_cast<uint4*>(next_hn_fp8 + static_cast<int64_t>(r) * 8192) + 128 * b + t;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(dst), "r"(hnp.x), "r"(hnp.y), "r"(hnp.z), "r"(hnp.w), "l"(hot) : "memory");
        }
    }
    if (next_hn_fp8 && planes) {
        const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
        const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
        float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
        if (lane < 4) dots[lane][warp] = v4;
        __syncthreads();
        if (t < 4) {
            const float tot = (dots[t][0] + dots[t][1]) + (dots[t][2] + dots[t][3]);
            inj_io[static_cast<int64_t>(r) * 4 + t] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
        }
    }
}

template<int MR>
__global__ void __launch_bounds__(128, (MR == 2 ? 5 : MR == 4 ? 4 : 2))
q4_w5_hc_mr_k(
    uint2* __restrict__ h4, __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
    __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes, float eps)
{
    static_assert(MR == 2 || MR == 4 || MR == 8);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int m0 = blockIdx.x * MR;
    // Stage Y once for four streams. Transpose 16-byte halves so all 128
    // threads can read each half as bank-disjoint 128-byte groups.
    __shared__ uint4 ys[MR][256];
    __shared__ float iw[MR][4], partial[2][MR][4], sums[MR][4][4];
    if (t < MR * 4) iw[t >> 2][t & 3] = __bfloat162float(inj[m0 * 4 + t]);
    #pragma unroll
    for (int r = 0; r < MR; ++r) {
        const uint4* p = reinterpret_cast<const uint4*>(y + (m0+r)*2048);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = t + 128*j;
            eng_cp_async_cg_16(&ys[r][(i >> 1) + (i & 1)*128], p+i, true);
        }
    }
    eng_cp_async_commit();
    eng_cp_async_wait<0>();
    __syncthreads();

    float acc[MR][4] = {};
    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        // MR2 issues the next norm load before the residual FMA chain.
        const uint4* base = planes + b*256 + t;
        uint4 norm[2];
        if constexpr (MR == 2) {
            norm[0] = eng_ld_ca_u4(base);
            norm[1] = eng_ld_ca_u4(base+128);
        }
        uint4 oh[MR][2];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            const int off = (m0+r)*512 + b*128 + t;
            const uint2 v = h4[off];
            const float scale = __bfloat162float(scales[off >> 1]);
            const float inj_b = iw[r][b];
            const uint4 y16[2] = {ys[r][t], ys[r][t+128]};
            float sq = 0.f, am = 0.f;
            float2 x[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __nv_fp4x2_e2m1 e;
                e.__x = uint8_t((j < 4 ? v.x : v.y) >> (8*(j & 3)));
                const float2 a = static_cast<float2>(e);
                const auto z2 = reinterpret_cast<const __nv_bfloat162*>(&y16[j >> 2])[j & 3];
                float2 prod;
                if constexpr (MR == 2) {
                    // Both operands are BF16. Retain the round-to-BF16
                    // boundary before adding the scaled FP4 residual.
                    prod = __bfloat1622float2(__hmul2_rn(z2,__float2bfloat162_rn(inj_b)));
                } else {
                    const float2 z = __bfloat1622float2(z2);
                    prod = __bfloat1622float2(__floats2bfloat162_rn(z.x*inj_b, z.y*inj_b));
                }
                const __nv_bfloat162 h = __floats2bfloat162_rn(
                    a.x*scale + prod.x, a.y*scale + prod.y);
                reinterpret_cast<__nv_bfloat162*>(&oh[r][j >> 2])[j & 3] = h;
                x[j] = __bfloat1622float2(h);
                sq = fmaf(x[j].x, x[j].x, fmaf(x[j].y, x[j].y, sq));
                am = fmaxf(am, fmaxf(fabsf(x[j].x), fabsf(x[j].y)));
            }
            __syncwarp(); // both neighboring threads consumed their old scale
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 sc = __float2bfloat16_rn(
                am > 0.f ? fmaxf(am * (1.f/6.f), 1e-30f) : 0.f);
            const float inv = am > 0.f ? 1.f / __bfloat162float(sc) : 0.f;
            if (!(t & 1)) scales[off >> 1] = sc;
            uint32_t lo = 0, hi = 0;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                __nv_fp4x2_e2m1 l(make_float2(x[j].x*inv, x[j].y*inv));
                __nv_fp4x2_e2m1 h(make_float2(x[j+4].x*inv, x[j+4].y*inv));
                lo |= uint32_t(l.__x) << (8*j);
                hi |= uint32_t(h.__x) << (8*j);
            }
            h4[off] = make_uint2(lo,hi);
            sq = eng_warp_sum(sq);
            if (lane == 0) partial[b & 1][r][warp] = sq;
        }
        __syncthreads();
        // The four-lane XOR order and 128 thread ownership are identical to W4.
        // Ping-pong partials protect b readers from fast b+1 writers.
        float s = lane < MR*4 ? partial[b & 1][lane >> 2][lane & 3] : 0.f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        const float rr = rsqrtf(s * (1.f / 2048.f) + eps);
        if constexpr (MR != 2) {
            norm[0] = eng_ld_ca_u4(base);
            norm[1] = eng_ld_ca_u4(base+128);
        }
        uint4 packed[MR];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            const float inv = __shfl_sync(0xffffffffu, rr, r*4);
            __nv_fp8_e4m3* p = reinterpret_cast<__nv_fp8_e4m3*>(&packed[r]);
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float2 w = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(&norm[j>>2])[j&3]);
                const float2 f = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(&oh[r][j>>2])[j&3]);
                const float2 n = __bfloat1622float2(__floats2bfloat162_rn(
                    f.x*inv*(1.f+w.x), f.y*inv*(1.f+w.y)));
                if constexpr (MR == 2) {
                    // SATFINITE provides the upper bound. Keep W4's fmaxf
                    // on the lower side, including its NaN behavior.
                    reinterpret_cast<__nv_fp8x2_e4m3*>(&packed[r])[j] =
                        __nv_fp8x2_e4m3(make_float2(fmaxf(n.x,-448.f),fmaxf(n.y,-448.f)));
                } else {
                    p[2*j] = eng_f32_to_fp8_clamp(n.x);
                    p[2*j+1] = eng_f32_to_fp8_clamp(n.y);
                }
            }
            reinterpret_cast<uint4*>(hn)[(m0+r)*512+b*128+t] = packed[r];
        }

        // Each lane loads 4 x 16 weights per stream, once across MR rows.
        // The order b, half, pair, odd then even is the W4 FMA chain.
        #pragma unroll
        for (int half_idx=0; half_idx<2; ++half_idx) {
            uint4 weights[4];
            #pragma unroll
            for (int c=0; c<4; ++c)
                weights[c] = eng_ld_ca_u4(base + (c+1)*1024 + half_idx*128);
            #pragma unroll
            for (int pair=0; pair<4; ++pair) {
                float2 w[4];
                #pragma unroll
                for (int c=0; c<4; ++c)
                    w[c] = __bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(&weights[c])[pair]);
                #pragma unroll
                for (int r=0; r<MR; ++r) {
                    const auto* p = reinterpret_cast<const __nv_fp8_e4m3*>(&packed[r])
                                  + 8*half_idx + 2*pair;
                    float x0, x1;
                    if constexpr (MR == 2) {
                        const float2 f = static_cast<float2>(
                            reinterpret_cast<const __nv_fp8x2_e4m3*>(&packed[r])[4*half_idx+pair]);
                        x0=f.x; x1=f.y;
                    } else {
                        x0=static_cast<float>(p[0]); x1=static_cast<float>(p[1]);
                    }
                    #pragma unroll
                    for (int c=0; c<4; ++c)
                        acc[r][c] = fmaf(x0, w[c].x, fmaf(x1, w[c].y, acc[r][c]));
                }
            }
        }
    }
    #pragma unroll
    for (int r=0; r<MR; ++r) {
        const float a0=acc[r][0], a1=acc[r][1], a2=acc[r][2], a3=acc[r][3];
        const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
        const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
        float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
        if (lane < 4) sums[r][lane][warp] = v4;
    }
    __syncthreads();
    if (t < MR*4) {
        const float* a = sums[t >> 2][t & 3];
        const float tot = (a[0]+a[1]) + (a[2]+a[3]);
        inj[m0*4+t] = __float2bfloat16_rn(2.f * eng_sigmoid(tot*.25f));
    }
}

template<bool STREAM>
__global__ void __launch_bounds__(128, 5)
q4_w5_hcx_k(
    uint2* __restrict__ h4, __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj,
    __nv_fp8_e4m3* __restrict__ hn, const uint4* __restrict__ planes, float eps)
{
    constexpr int MR = 1;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int m0 = blockIdx.x * MR;

    __shared__ float iw[1][4], partial[2][1][4], sums[1][4][4];
    if (t<4) iw[0][t]=__bfloat162float(inj[m0*4+t]);
    const uint4* py = reinterpret_cast<const uint4*>(y + m0*2048) + 2*t;
    const uint4 y16[2] = {STREAM ? eng_ld_cs_u4(py) : py[0],
                          STREAM ? eng_ld_cs_u4(py+1) : py[1]};
    auto fetch = [&](int off) {
        uint2 v;
        if constexpr (STREAM) {
            asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                         : "=r"(v.x),"=r"(v.y) : "l"(h4+off) : "memory");
        } else v = h4[off];
        return v;
    };
    const int start = m0*512+t;
    uint2 live = fetch(start);
    __nv_bfloat16 old_scale = scales[start >> 1];
    __syncthreads();

    float acc[MR][4] = {};
    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        // Issue weights before the scale and residual FMA chain.
        const uint4* base = planes + b*256 + t;
        uint4 norm[2];
        if constexpr (MR == 1) {
            norm[0] = eng_ld_ca_u4(base);
            norm[1] = eng_ld_ca_u4(base+128);
        }
        uint4 oh[MR][2];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            const int off = (m0+r)*512 + b*128 + t;
            const uint2 v = live;
            const float scale = __bfloat162float(old_scale);
            if (b < 3) {
                live = fetch(off + 128);
                old_scale = scales[(off + 128) >> 1];
            }
            const float inj_b = iw[r][b];
            float sq = 0.f, am = 0.f;
            float2 x[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __nv_fp4x2_e2m1 e;
                e.__x = uint8_t((j < 4 ? v.x : v.y) >> (8*(j & 3)));
                const float2 a = static_cast<float2>(e);
                const auto z2 = reinterpret_cast<const __nv_bfloat162*>(&y16[j >> 2])[j & 3];
                float2 prod;
                if constexpr (MR == 1) {
                    // Both operands are BF16. Retain the round-to-BF16
                    // boundary before adding the scaled FP4 residual.
                    prod = __bfloat1622float2(__hmul2_rn(z2,__float2bfloat162_rn(inj_b)));
                } else {
                    const float2 z = __bfloat1622float2(z2);
                    prod = __bfloat1622float2(__floats2bfloat162_rn(z.x*inj_b, z.y*inj_b));
                }
                const __nv_bfloat162 h = __floats2bfloat162_rn(
                    a.x*scale + prod.x, a.y*scale + prod.y);
                reinterpret_cast<__nv_bfloat162*>(&oh[r][j >> 2])[j & 3] = h;
                x[j] = __bfloat1622float2(h);
                sq = fmaf(x[j].x, x[j].x, fmaf(x[j].y, x[j].y, sq));
                am = fmaxf(am, fmaxf(fabsf(x[j].x), fabsf(x[j].y)));
            }
            __syncwarp(); // both neighboring threads consumed their old scale
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __nv_bfloat16 sc = __float2bfloat16_rn(
                am > 0.f ? fmaxf(am * (1.f/6.f), 1e-30f) : 0.f);
            const float inv = am > 0.f ? 1.f / __bfloat162float(sc) : 0.f;
            if (!(t & 1)) scales[off >> 1] = sc;
            uint32_t lo = 0, hi = 0;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                __nv_fp4x2_e2m1 l(make_float2(x[j].x*inv, x[j].y*inv));
                __nv_fp4x2_e2m1 h(make_float2(x[j+4].x*inv, x[j+4].y*inv));
                lo |= uint32_t(l.__x) << (8*j);
                hi |= uint32_t(h.__x) << (8*j);
            }

            if constexpr (STREAM) {
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                             :: "l"(h4+off),"r"(lo),"r"(hi) : "memory");
            } else h4[off] = make_uint2(lo,hi);
            sq = eng_warp_sum(sq);
            if (lane == 0) partial[b & 1][r][warp] = sq;
        }
        __syncthreads();
        // The four-lane XOR order and 128 thread ownership are identical to W4.
        // Ping-pong partials protect b readers from fast b+1 writers.
        float s = lane < MR*4 ? partial[b & 1][lane >> 2][lane & 3] : 0.f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        const float rr = rsqrtf(s * (1.f / 2048.f) + eps);
        uint4 packed[MR];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            const float inv = __shfl_sync(0xffffffffu, rr, r*4);
            __nv_fp8_e4m3* p = reinterpret_cast<__nv_fp8_e4m3*>(&packed[r]);
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float2 w = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(&norm[j>>2])[j&3]);
                const float2 f = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(&oh[r][j>>2])[j&3]);
                const float2 n = __bfloat1622float2(__floats2bfloat162_rn(
                    f.x*inv*(1.f+w.x), f.y*inv*(1.f+w.y)));
                if constexpr (MR == 1) {
                    // SATFINITE provides the upper bound. Keep W4's fmaxf
                    // on the lower side, including its NaN behavior.
                    reinterpret_cast<__nv_fp8x2_e4m3*>(&packed[r])[j] =
                        __nv_fp8x2_e4m3(make_float2(fmaxf(n.x,-448.f),fmaxf(n.y,-448.f)));
                } else {
                    p[2*j] = eng_f32_to_fp8_clamp(n.x);
                    p[2*j+1] = eng_f32_to_fp8_clamp(n.y);
                }
            }
            reinterpret_cast<uint4*>(hn)[(m0+r)*512+b*128+t] = packed[r];
        }

        // Each lane loads 4 x 16 weights per stream, once across MR rows.
        // The order b, half, pair, odd then even is the W4 FMA chain.
        #pragma unroll
        for (int half_idx=0; half_idx<2; ++half_idx) {
            uint4 weights[4];
            #pragma unroll
            for (int c=0; c<4; ++c)
                weights[c] = eng_ld_ca_u4(base + (c+1)*1024 + half_idx*128);
            #pragma unroll
            for (int pair=0; pair<4; ++pair) {
                float2 w[4];
                #pragma unroll
                for (int c=0; c<4; ++c)
                    w[c] = __bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(&weights[c])[pair]);
                #pragma unroll
                for (int r=0; r<MR; ++r) {
                    const auto* p = reinterpret_cast<const __nv_fp8_e4m3*>(&packed[r])
                                  + 8*half_idx + 2*pair;
                    float x0, x1;
                    if constexpr (MR == 1) {
                        const float2 f = static_cast<float2>(
                            reinterpret_cast<const __nv_fp8x2_e4m3*>(&packed[r])[4*half_idx+pair]);
                        x0=f.x; x1=f.y;
                    } else {
                        x0=static_cast<float>(p[0]); x1=static_cast<float>(p[1]);
                    }
                    #pragma unroll
                    for (int c=0; c<4; ++c)
                        acc[r][c] = fmaf(x0, w[c].x, fmaf(x1, w[c].y, acc[r][c]));
                }
            }
        }
    }
    #pragma unroll
    for (int r=0; r<MR; ++r) {
        const float a0=acc[r][0], a1=acc[r][1], a2=acc[r][2], a3=acc[r][3];
        const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
        const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
        float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
        if (lane < 4) sums[r][lane][warp] = v4;
    }
    __syncthreads();
    if (t < MR*4) {
        const float* a = sums[t >> 2][t & 3];
        const float tot = (a[0]+a[1]) + (a[2]+a[3]);
        inj[m0*4+t] = __float2bfloat16_rn(2.f * eng_sigmoid(tot*.25f));
    }
}

__global__ void q4_w5_hc_pack_up_k(const __nv_fp8_e4m3* __restrict__ w,
                                    uint4* __restrict__ packed) {
    const int i = blockIdx.x * 256 + threadIdx.x; // 512 blocks, 256 threads
    const int row = (i >> 8)*16 + ((i >> 2) & 7);
    const int k = ((i >> 5) & 7)*8 + (i & 3);
    const auto* p = reinterpret_cast<const uint32_t*>(w) + row*64 + k;
    packed[i] = make_uint4(p[0], p[512], p[4], p[516]);
}

template<bool SrcI8, bool DstI8, bool StreamH = true>
__global__ void __launch_bounds__(256, 4)
q4_hc_combine_norm_winj_pf_i8_par4_k(
    __nv_bfloat16* __restrict__ h_io,
    __nv_fp8_e4m3* h_fp8,
    __nv_bfloat16* h_sc,
    const __nv_bfloat16* __restrict__ y_in,
    __nv_bfloat16* __restrict__ inj_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,
    const __nv_bfloat16* __restrict__ next_w_inj,
    int M, float eps, int M_total_hint
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid     = threadIdx.x; // 0..255
    const int wid     = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31
    const int b       = tid >> 6;    // 0..3 (stream index)
    const int sub_tid = tid & 63;    // 0..63 (thread within stream b)
    const bool cs_h   = StreamH && (M_total_hint > 1536);

    __shared__ float s_iw[4];
    __shared__ float s_sq[8];
    __shared__ float sw_inj[4][8];
    __shared__ alignas(16) uint4 s_y[256]; // 4,096 B: [2048] BF16 y_in row loaded ONCE across all 4 streams!

    if (tid < 4) s_iw[tid] = __bfloat162float(inj_io[m * 4 + tid]);
    s_y[tid] = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048)[tid];

    // Prefetch all 4 64B-coalesced h_fp8 chunks up front across all 4 streams (16x CTA MLP vs serialized b-loop!)
    uint2 q_pre[SrcI8 ? 4 : 1];
    float sc_pre[SrcI8 ? 4 : 1];
    if constexpr (SrcI8) {
        const uint2* q_base = reinterpret_cast<const uint2*>(
            reinterpret_cast<const int8_t*>(h_fp8) + static_cast<int64_t>(m) * 8192 + b * 2048);
        const __nv_bfloat16* sc_base = h_sc + static_cast<int64_t>(m) * 256 + b * 64;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 64 + sub_tid;
            q_pre[u]  = cs_h ? eng_ld_cs_u2(q_base + idx) : q_base[idx];
            sc_pre[u] = __bfloat162float(sc_base[idx >> 2]);
        }
    }
    __syncthreads();

    const float iw = s_iw[b];
    uint4 out_h[4];
    float sq = 0.0f;

    uint2* q_dst_base = reinterpret_cast<uint2*>(
        reinterpret_cast<int8_t*>(h_fp8) + static_cast<int64_t>(m) * 8192 + b * 2048);
    __nv_bfloat16* sc_dst_base = h_sc + static_cast<int64_t>(m) * 256 + b * 64;
    uint4* h_io_base = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048);

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = u * 64 + sub_tid;
        const uint4 yv = s_y[idx];
        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float2 yf0 = __bfloat1622float2(yb[0]);
        const float2 yf1 = __bfloat1622float2(yb[1]);
        const float2 yf2 = __bfloat1622float2(yb[2]);
        const float2 yf3 = __bfloat1622float2(yb[3]);
        const float y_arr[8] = { yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y };

        float hf[8];
        if constexpr (SrcI8) {
            const int8_t* q8 = reinterpret_cast<const int8_t*>(&q_pre[u]);
            const float sc = sc_pre[u];
            #pragma unroll
            for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc;
        } else {
            const uint4 hv = cs_h ? eng_ld_cs_u4(h_io_base + idx) : h_io_base[idx];
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 h2 = __bfloat1622float2(hb[i]);
                hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
            }
        }

        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h[u]);
        float b2f[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
            const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
            const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
            oh[i] = bv;
            const float2 nf = __bfloat1622float2(bv);
            b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
            sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
        }

        if constexpr (DstI8) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                  : __float2bfloat16(0.0f);
            const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
            if ((lane & 3) == 0) {
                sc_dst_base[idx >> 2] = scb;
            }
            uint2 qval{};
            int8_t* qv = reinterpret_cast<int8_t*>(&qval);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = __float2int_rn(b2f[i] * inv);
                qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            uint2* qdst = q_dst_base + idx;
            if (cs_h) {
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(qdst), "r"(qval.x), "r"(qval.y) : "memory");
            } else {
                *qdst = qval;
            }
        } else {
            if (cs_h) eng_st_cs_u4(h_io_base + idx, out_h[u]);
            else      h_io_base[idx] = out_h[u];
        }
    }

    sq = eng_warp_sum(sq);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();

    const float v_sq = s_sq[2 * b] + s_sq[2 * b + 1];
    const float rstd = rsqrtf(v_sq * (1.0f / 2048.0f) + eps);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint4* nw_base = reinterpret_cast<const uint4*>(next_norm_w + b * 2048);
    uint2* hn_base = reinterpret_cast<uint2*>(next_hn_fp8 + static_cast<int64_t>(m) * 8192 + b * 2048);
    const int w_base = b * 256;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = u * 64 + sub_tid;
        const uint4 wv = nw_base[idx];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&out_h[u]);
        uint2 nop8;
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf2 = __bfloat1622float2(oh[i]);
            const float2 wf2 = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                hf2.x * rstd * (1.0f + wf2.x),
                hf2.y * rstd * (1.0f + wf2.y));
            const float2 nf = __bfloat1622float2(b2);
            fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
            fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
        }
        hn_base[idx] = nop8;

        const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
        const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
        const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
        const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
        const int w_idx = w_base + idx;
        auto dot8 = [&](int row, float& acc) {
            const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(row) * 8192)[w_idx];
            const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
            float2 t;
            t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
            t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
            t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
            t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
        };
        dot8(0, a0); dot8(1, a1); dot8(2, a2); dot8(3, a3);
    }

    const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
    const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
    float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
    v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
    if (lane < 4) sw_inj[lane][wid] = v4;
    __syncthreads();
    if (tid < 4) {
        const float tot = ((sw_inj[tid][0] + sw_inj[tid][1]) + (sw_inj[tid][2] + sw_inj[tid][3])) +
                          ((sw_inj[tid][4] + sw_inj[tid][5]) + (sw_inj[tid][6] + sw_inj[tid][7]));
        inj_io[m * 4 + tid] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

template<int MR, bool StageYSmem, bool SrcI8, bool DstI8>
__global__ void __launch_bounds__(256, (StageYSmem && MR > 4) ? 2 : 3)
q4_hc_combine_norm_winj_pf_i8_mr_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] BF16 residual (used when !SrcI8 || !DstI8)
    __nv_fp8_e4m3* h_fp8,                           // [M, 8192] INT8 block-32 compressed residual (in-place ok)
    __nv_bfloat16* h_sc,                            // [M, 256]  BF16 block-32 scales (in-place ok)
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048] non-null
    __nv_bfloat16* __restrict__ inj_io,             // [M, 4]    in-place (read old inj, write next inj)
    const __nv_bfloat16* __restrict__ next_norm_w,  // [8192]    non-null
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // [M, 8192] non-null
    const __nv_bfloat16* __restrict__ next_w_inj,   // [4, 8192] non-null
    int M, float eps, int M_total_hint
) {
    const int m0    = blockIdx.x * MR;
    const int m_cnt = min(MR, M - m0);
    if (m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    // Inside the 1536-row L2 ring, y_in (6 MiB) and h_fp8 (12 MiB) are L2-hot across sub-steps;
    // keep normal L2-cached loads/stores by default (measured 4.4 ms faster than evict-first .cs).
    constexpr bool stream_cs = false;
    auto ld_cs_u2 = [](const uint2* p) -> uint2 {
        uint2 r;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
        return r;
    };
    auto st_cs_u2 = [](uint2* p, const uint2& v) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
    };

    __shared__ alignas(16) uint4 s_y[StageYSmem ? MR : 1][StageYSmem ? 256 : 1];
    __shared__ alignas(16) uint4 s_oh[(MR == 4 && StageYSmem) ? 3 : 1][(MR == 4 && StageYSmem) ? 256 : 1];
    __shared__ float s_iw[MR][4];
    __shared__ float sw[2][8];
    __shared__ float sw4[2][4][8];
    __shared__ float sw_inj[MR][4][8];

    for (int idx = tid; idx < MR * 4; idx += 256) {
        const int r = idx >> 2;
        const int c = idx & 3;
        s_iw[r][c] = (r < m_cnt) ? __bfloat162float(inj_io[(m0 + r) * 4 + c]) : 0.0f;
    }
    for (int idx = tid; idx < MR * 32; idx += 256) {
        reinterpret_cast<float*>(sw_inj)[idx] = 0.0f;
    }
    if constexpr (StageYSmem) {
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < m_cnt) {
                const uint4* y_ptr = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m0 + r) * 2048) + tid;
                s_y[r][tid] = stream_cs ? eng_ld_cs_u4(y_ptr) : *y_ptr;
            }
        }
    }
    __syncthreads();

    // 0-extra-register 6-shuffle 4-way butterfly reduction (replaces 4x eng_warp_sum = 20 shuffles,
    // preserves exact pairwise tree order, and keeps REG <= 78, STACK = 0 at 3 CTAs/SM!).
    auto reduce_inj4_to_smem = [&](int r_idx, float a0, float a1, float a2, float a3) {
        const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
        const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
        float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
        if (lane < 4) sw_inj[r_idx][lane][wid] += v4;
    };

    if constexpr (MR == 4 && StageYSmem) {
        if (m_cnt == 4) {
            #pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                uint4 out_h3 = make_uint4(0, 0, 0, 0);
                #pragma unroll 1
                for (int r = 0; r < 4; ++r) {
                    const int m = m0 + r;
                    const uint4 yv = s_y[r][tid];
                    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
                    const float2 yf0 = __bfloat1622float2(yb[0]);
                    const float2 yf1 = __bfloat1622float2(yb[1]);
                    const float2 yf2 = __bfloat1622float2(yb[2]);
                    const float2 yf3 = __bfloat1622float2(yb[3]);
                    const float y_arr[8] = { yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y };

                    float hf[8];
                    if constexpr (SrcI8) {
                        const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                        const uint2* qp = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off);
                        const uint2 q = stream_cs ? ld_cs_u2(qp) : *qp;
                        const float sc = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)]);
                        const int8_t* q8 = reinterpret_cast<const int8_t*>(&q);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc;
                    } else {
                        const uint4* h_ptr = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
                        const uint4 hv = stream_cs ? eng_ld_cs_u4(h_ptr) : *h_ptr;
                        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 h2 = __bfloat1622float2(hb[i]);
                            hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
                        }
                    }

                    const float iw = s_iw[r][b];
                    uint4 out_hr;
                    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_hr);
                    float b2f[8];
                    float sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                        const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                        const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                        oh[i] = bv;
                        const float2 nf = __bfloat1622float2(bv);
                        b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                        sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
                    }
                    if (r < 3) s_oh[r][tid] = out_hr;
                    else       out_h3 = out_hr;

                    if constexpr (DstI8) {
                        float am = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
                        if constexpr (SrcI8) __syncwarp();
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                        const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                              : __float2bfloat16(0.0f);
                        const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
                        if ((tid & 3) == 0) {
                            h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)] = scb;
                        }
                        uint2 qval{};
                        int8_t* qv = reinterpret_cast<int8_t*>(&qval);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int qi = __float2int_rn(b2f[i] * inv);
                            qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
                        }
                        const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                        uint2* qdst = reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(h_fp8) + off);
                        if (stream_cs) st_cs_u2(qdst, qval);
                        else           *qdst = qval;
                    } else {
                        uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
                        if (stream_cs) eng_st_cs_u4(h_dst, out_hr);
                        else           *h_dst = out_hr;
                    }

                    sq = eng_warp_sum(sq);
                    if (lane == 0) sw4[b & 1][r][wid] = sq;
                }
                __syncthreads();

                // Simultaneous quarter-warp reduction of all 4 rows' rstd after 1 barrier!
                float v_q = sw4[b & 1][lane >> 3][lane & 7];
                v_q += __shfl_xor_sync(0xffffffffu, v_q, 4);
                v_q += __shfl_xor_sync(0xffffffffu, v_q, 2);
                v_q += __shfl_xor_sync(0xffffffffu, v_q, 1);
                const float rstd_q = rsqrtf(v_q * (1.0f / 2048.0f) + eps);

                // Load norm_w & w_inj ONCE for all 4 rows AFTER barrier (keeps live regs across barrier <= 16!).
                const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
                const int w_idx = b * 256 + tid;
                const uint4 wi0 = reinterpret_cast<const uint4*>(next_w_inj + 0 * 8192)[w_idx];
                const uint4 wi1 = reinterpret_cast<const uint4*>(next_w_inj + 1 * 8192)[w_idx];
                const uint4 wi2 = reinterpret_cast<const uint4*>(next_w_inj + 2 * 8192)[w_idx];
                const uint4 wi3 = reinterpret_cast<const uint4*>(next_w_inj + 3 * 8192)[w_idx];
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);

                #pragma unroll 1
                for (int r = 0; r < 4; ++r) {
                    const float rstd = __shfl_sync(0xffffffffu, rstd_q, r * 8);
                    const int64_t h_off = static_cast<int64_t>(m0 + r) * 8192 + b * 2048;
                    const uint4 oh_u4 = (r < 3) ? s_oh[r][tid] : out_h3;
                    const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&oh_u4);
                    uint2 nop8;
                    __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 hf2 = __bfloat1622float2(oh[i]);
                        const float2 wf2 = __bfloat1622float2(wb[i]);
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                            hf2.x * rstd * (1.0f + wf2.x),
                            hf2.y * rstd * (1.0f + wf2.y));
                        const float2 nf = __bfloat1622float2(b2);
                        fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
                        fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
                    }
                    reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

                    const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
                    const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
                    const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
                    const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
                    auto dot8_raw = [&](const uint4& wi) -> float {
                        const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
                        float acc = 0.0f;
                        float2 t;
                        t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
                        t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
                        t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
                        t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
                        return acc;
                    };
                    reduce_inj4_to_smem(r, dot8_raw(wi0), dot8_raw(wi1), dot8_raw(wi2), dot8_raw(wi3));
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int r = tid >> 2;
                const int c = tid & 3;
                const float tot = ((sw_inj[r][c][0] + sw_inj[r][c][1]) + (sw_inj[r][c][2] + sw_inj[r][c][3])) +
                                  ((sw_inj[r][c][4] + sw_inj[r][c][5]) + (sw_inj[r][c][6] + sw_inj[r][c][7]));
                inj_io[(m0 + r) * 4 + c] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
            }
            return;
        }
    }

    int sw_buf = 0;
    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        // Load stream b's norm_w (16 B) and w_inj (64 B) ONCE across all MR rows!
        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const int w_idx = b * 256 + tid;
        const uint4 wi0 = reinterpret_cast<const uint4*>(next_w_inj + 0 * 8192)[w_idx];
        const uint4 wi1 = reinterpret_cast<const uint4*>(next_w_inj + 1 * 8192)[w_idx];
        const uint4 wi2 = reinterpret_cast<const uint4*>(next_w_inj + 2 * 8192)[w_idx];
        const uint4 wi3 = reinterpret_cast<const uint4*>(next_w_inj + 3 * 8192)[w_idx];

        #pragma unroll 1
        for (int r = 0; r < m_cnt; ++r) {
            const int m = m0 + r;
            uint4 yv;
            if constexpr (StageYSmem) {
                yv = s_y[r][tid];
            } else {
                const uint4* y_ptr = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m) * 2048) + tid;
                yv = *y_ptr;
            }
            const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const float2 yf0 = __bfloat1622float2(yb[0]);
            const float2 yf1 = __bfloat1622float2(yb[1]);
            const float2 yf2 = __bfloat1622float2(yb[2]);
            const float2 yf3 = __bfloat1622float2(yb[3]);
            const float y_arr[8] = { yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y };

            float hf[8];
            if constexpr (SrcI8) {
                const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                const uint2* qp = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off);
                const uint2 q = stream_cs ? ld_cs_u2(qp) : *qp;
                const float sc = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)]);
                const int8_t* q8 = reinterpret_cast<const int8_t*>(&q);
                #pragma unroll
                for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc;
            } else {
                const uint4* h_ptr = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
                const uint4 hv = stream_cs ? eng_ld_cs_u4(h_ptr) : *h_ptr;
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 h2 = __bfloat1622float2(hb[i]);
                    hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
                }
            }

            const float iw = s_iw[r][b];
            uint4 out_h1;
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_h1);
            float b2f[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                oh[i] = bv;
                const float2 nf = __bfloat1622float2(bv);
                b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
            }

            if constexpr (DstI8) {
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
                if constexpr (SrcI8) __syncwarp();
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                      : __float2bfloat16(0.0f);
                const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
                if ((tid & 3) == 0) {
                    h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)] = scb;
                }
                uint2 qval{};
                int8_t* qv = reinterpret_cast<int8_t*>(&qval);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qi = __float2int_rn(b2f[i] * inv);
                    qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
                }
                const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                uint2* qdst = reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(h_fp8) + off);
                if (stream_cs) st_cs_u2(qdst, qval);
                else           *qdst = qval;
            } else {
                uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
                if (stream_cs) eng_st_cs_u4(h_dst, out_h1);
                else           *h_dst = out_h1;
            }

            sq = eng_warp_sum(sq);
            if (lane == 0) sw[sw_buf][wid] = sq;
            __syncthreads();

            float v_sq = (lane < 8) ? sw[sw_buf][lane] : 0.0f;
            sw_buf ^= 1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v_sq += __shfl_xor_sync(0xffffffffu, v_sq, o);
            const float rstd = __shfl_sync(0xffffffffu, rsqrtf(v_sq * (1.0f / 2048.0f) + eps), 0);

            const int64_t h_off = static_cast<int64_t>(m) * 8192 + b * 2048;
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint2 nop8;
            __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 hf2 = __bfloat1622float2(oh[i]);
                const float2 wf2 = __bfloat1622float2(wb[i]);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    hf2.x * rstd * (1.0f + wf2.x),
                    hf2.y * rstd * (1.0f + wf2.y));
                const float2 nf = __bfloat1622float2(b2);
                fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
                fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
            }
            reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;

            const float x0 = static_cast<float>(fp8_arr[0]), x1 = static_cast<float>(fp8_arr[1]);
            const float x2 = static_cast<float>(fp8_arr[2]), x3 = static_cast<float>(fp8_arr[3]);
            const float x4 = static_cast<float>(fp8_arr[4]), x5 = static_cast<float>(fp8_arr[5]);
            const float x6 = static_cast<float>(fp8_arr[6]), x7 = static_cast<float>(fp8_arr[7]);
            auto dot8_raw = [&](const uint4& wi) -> float {
                const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
                float acc = 0.0f;
                float2 t;
                t = __bfloat1622float2(wib[0]); acc = fmaf(x0, t.x, fmaf(x1, t.y, acc));
                t = __bfloat1622float2(wib[1]); acc = fmaf(x2, t.x, fmaf(x3, t.y, acc));
                t = __bfloat1622float2(wib[2]); acc = fmaf(x4, t.x, fmaf(x5, t.y, acc));
                t = __bfloat1622float2(wib[3]); acc = fmaf(x6, t.x, fmaf(x7, t.y, acc));
                return acc;
            };
            reduce_inj4_to_smem(r, dot8_raw(wi0), dot8_raw(wi1), dot8_raw(wi2), dot8_raw(wi3));
        }
    }
    __syncthreads();

    for (int idx = tid; idx < m_cnt * 4; idx += 256) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const float tot = ((sw_inj[r][c][0] + sw_inj[r][c][1]) + (sw_inj[r][c][2] + sw_inj[r][c][3])) +
                          ((sw_inj[r][c][4] + sw_inj[r][c][5]) + (sw_inj[r][c][6] + sw_inj[r][c][7]));
        inj_io[(m0 + r) * 4 + c] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

template<int MR, bool SrcI8, bool DstI8, bool StreamHOut = true>
__global__ void __launch_bounds__(256, (MR <= 2 ? 4 : 3))
q4_hc_combine_norm_winj_pf_i8_mr_fast_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] BF16 residual (used when !SrcI8 || !DstI8)
    __nv_fp8_e4m3* h_fp8,                           // [M, 8192] INT8 block-32 compressed residual (in-place ok)
    __nv_bfloat16* h_sc,                            // [M, 256]  BF16 block-32 scales (in-place ok)
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048] non-null
    __nv_bfloat16* __restrict__ inj_io,             // [M, 4]    in-place (read old inj, write next inj)
    const __nv_bfloat16* __restrict__ next_norm_w,  // [8192]    non-null
    __nv_fp8_e4m3* __restrict__ next_hn_fp8,        // [M, 8192] non-null
    const __nv_bfloat16* __restrict__ next_w_inj,   // [4, 8192] non-null
    int M, float eps, int M_total_hint
) {
    static_assert(MR == 2 || MR == 4, "MR must be 2 or 4");
    const int m0    = blockIdx.x * MR;
    const int m_cnt = min(MR, M - m0);
    if (m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const bool cs_hout = StreamHOut && (M_total_hint > 1536);

    __shared__ alignas(16) uint4 s_y[MR][256];
    __shared__ float s_iw[MR][4];
    __shared__ float sw_r[2][MR][8];
    __shared__ float sw_inj[MR][4][8];

    if (tid < MR * 4) {
        const int r = tid >> 2;
        const int c = tid & 3;
        s_iw[r][c] = (r < m_cnt) ? __bfloat162float(inj_io[(m0 + r) * 4 + c]) : 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (r < m_cnt) {
            s_y[r][tid] = reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(m0 + r) * 2048)[tid];
        }
    }
    __syncthreads();

    float acc[MR][4];
    #pragma unroll
    for (int r = 0; r < MR; ++r) {
        acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f;
    }

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const int sb_idx = b & 1;
        uint4 oh_reg[MR];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < m_cnt) {
                const int m = m0 + r;
                const uint4 yv = s_y[r][tid];
                const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);
                const float2 yf0 = __bfloat1622float2(yb[0]);
                const float2 yf1 = __bfloat1622float2(yb[1]);
                const float2 yf2 = __bfloat1622float2(yb[2]);
                const float2 yf3 = __bfloat1622float2(yb[3]);
                const float y_arr[8] = { yf0.x, yf0.y, yf1.x, yf1.y, yf2.x, yf2.y, yf3.x, yf3.y };

                float hf[8];
                if constexpr (SrcI8) {
                    const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                    const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(h_fp8) + off);
                    const float sc = __bfloat162float(h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)]);
                    const int8_t* q8 = reinterpret_cast<const int8_t*>(&q);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) hf[i] = static_cast<float>(q8[i]) * sc;
                } else {
                    const uint4 hv = reinterpret_cast<const uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048)[tid];
                    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 h2 = __bfloat1622float2(hb[i]);
                        hf[2 * i] = h2.x; hf[2 * i + 1] = h2.y;
                    }
                }

                const float iw = s_iw[r][b];
                uint4 out_hr;
                __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_hr);
                float b2f[8];
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p0 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i]     * iw));
                    const float p1 = __bfloat162float(__float2bfloat16_rn(y_arr[2 * i + 1] * iw));
                    const __nv_bfloat162 bv = __floats2bfloat162_rn(hf[2 * i] + p0, hf[2 * i + 1] + p1);
                    oh[i] = bv;
                    const float2 nf = __bfloat1622float2(bv);
                    b2f[2 * i] = nf.x; b2f[2 * i + 1] = nf.y;
                    sq = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, sq));
                }
                oh_reg[r] = out_hr;

                if constexpr (DstI8) {
                    float am = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(b2f[i]));
                    if constexpr (SrcI8) __syncwarp();
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    const __nv_bfloat16 scb = (am > 0.0f) ? __float2bfloat16(fmaxf(am * (1.0f / 127.0f), 1e-30f))
                                                          : __float2bfloat16(0.0f);
                    const float inv = (am > 0.0f) ? ((am >= 127.0f * 1e-30f) ? (127.0f / am) : (1.0f / 1e-30f)) : 0.0f;
                    if ((tid & 3) == 0) {
                        h_sc[static_cast<int64_t>(m) * 256 + b * 64 + (tid >> 2)] = scb;
                    }
                    uint2 qval{};
                    int8_t* qv = reinterpret_cast<int8_t*>(&qval);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int qi = __float2int_rn(b2f[i] * inv);
                        qv[i] = static_cast<int8_t>(max(-127, min(127, qi)));
                    }
                    const int64_t off = static_cast<int64_t>(m) * 8192 + b * 2048 + tid * 8;
                    uint2* qdst = reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(h_fp8) + off);
                    if (cs_hout) {
                        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(qdst), "r"(qval.x), "r"(qval.y) : "memory");
                    } else {
                        *qdst = qval;
                    }
                } else {
                    uint4* h_dst = reinterpret_cast<uint4*>(h_io + static_cast<int64_t>(m) * 8192 + b * 2048) + tid;
                    if (cs_hout) eng_st_cs_u4(h_dst, out_hr);
                    else         *h_dst = out_hr;
                }

                sq = eng_warp_sum(sq);
                if (lane == 0) sw_r[sb_idx][r][wid] = sq;
            } else {
                oh_reg[r] = make_uint4(0, 0, 0, 0);
                if (lane == 0) sw_r[sb_idx][r][wid] = 0.0f;
            }
        }
        __syncthreads();

        const int qr = lane >> 3;
        float v_q = (qr < MR) ? sw_r[sb_idx][qr][lane & 7] : 0.0f;
        v_q += __shfl_xor_sync(0xffffffffu, v_q, 4);
        v_q += __shfl_xor_sync(0xffffffffu, v_q, 2);
        v_q += __shfl_xor_sync(0xffffffffu, v_q, 1);
        const float rstd_q = rsqrtf(v_q * (1.0f / 2048.0f) + eps);

        const uint4 wv = reinterpret_cast<const uint4*>(next_norm_w + b * 2048)[tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint2 nop8_r[MR];
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            const float rstd = __shfl_sync(0xffffffffu, rstd_q, r * 8);
            const __nv_bfloat162* oh = reinterpret_cast<const __nv_bfloat162*>(&oh_reg[r]);
            uint2 nop8;
            __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&nop8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 hf2 = __bfloat1622float2(oh[i]);
                const float2 wf2 = __bfloat1622float2(wb[i]);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    hf2.x * rstd * (1.0f + wf2.x),
                    hf2.y * rstd * (1.0f + wf2.y));
                const float2 nf = __bfloat1622float2(b2);
                fp8_arr[2 * i]     = eng_f32_to_fp8_clamp(nf.x);
                fp8_arr[2 * i + 1] = eng_f32_to_fp8_clamp(nf.y);
            }
            nop8_r[r] = nop8;
            if (r < m_cnt) {
                const int64_t h_off = static_cast<int64_t>(m0 + r) * 8192 + b * 2048;
                reinterpret_cast<uint2*>(next_hn_fp8 + h_off)[tid] = nop8;
            }
        }

        const int w_idx = b * 256 + tid;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 wi = reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(c) * 8192)[w_idx];
            const __nv_bfloat162* wib = reinterpret_cast<const __nv_bfloat162*>(&wi);
            const float2 w0 = __bfloat1622float2(wib[0]);
            const float2 w1 = __bfloat1622float2(wib[1]);
            const float2 w2 = __bfloat1622float2(wib[2]);
            const float2 w3 = __bfloat1622float2(wib[3]);
            #pragma unroll
            for (int r = 0; r < MR; ++r) {
                const __nv_fp8_e4m3* fp8_arr = reinterpret_cast<const __nv_fp8_e4m3*>(&nop8_r[r]);
                float a = acc[r][c];
                a = fmaf(static_cast<float>(fp8_arr[0]), w0.x, fmaf(static_cast<float>(fp8_arr[1]), w0.y, a));
                a = fmaf(static_cast<float>(fp8_arr[2]), w1.x, fmaf(static_cast<float>(fp8_arr[3]), w1.y, a));
                a = fmaf(static_cast<float>(fp8_arr[4]), w2.x, fmaf(static_cast<float>(fp8_arr[5]), w2.y, a));
                a = fmaf(static_cast<float>(fp8_arr[6]), w3.x, fmaf(static_cast<float>(fp8_arr[7]), w3.y, a));
                acc[r][c] = a;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < MR; ++r) {
        const float a0 = acc[r][0], a1 = acc[r][1], a2 = acc[r][2], a3 = acc[r][3];
        const float p01 = ((lane & 1) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a0 : a1), 1);
        const float p23 = ((lane & 1) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, ((lane & 1) ? a2 : a3), 1);
        float v4 = ((lane & 2) ? p23 : p01) + __shfl_xor_sync(0xffffffffu, ((lane & 2) ? p01 : p23), 2);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
        v4 += __shfl_xor_sync(0xffffffffu, v4, 16);
        if (lane < 4) sw_inj[r][lane][wid] = v4;
    }
    __syncthreads();

    if (tid < m_cnt * 4) {
        const int r = tid >> 2;
        const int c = tid & 3;
        const float tot = ((sw_inj[r][c][0] + sw_inj[r][c][1]) + (sw_inj[r][c][2] + sw_inj[r][c][3])) +
                          ((sw_inj[r][c][4] + sw_inj[r][c][5]) + (sw_inj[r][c][6] + sw_inj[r][c][7]));
        inj_io[(m0 + r) * 4 + c] = __float2bfloat16_rn(2.0f * eng_sigmoid(tot * 0.25f));
    }
}

__global__ void __launch_bounds__(256, 3)
w8_fp8_x_bf16_w_k2048_f32_tc_k(
    const __nv_fp8_e4m3* __restrict__ x_fp8, // [M, 2048]
    const __nv_bfloat16* __restrict__ w_bf16,// [N, 2048]
    float* __restrict__ out_f32,             // [M, N]
    int M, int N
) {
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const int m_cnt = min(64, M - m0);
    const int n_cnt = min(64, N - n0);
    if (m_cnt <= 0 || n_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wm   = (wid >> 2) * 32; // 0 or 32
    const int wn   = (wid & 3)  * 16; // 0, 16, 32, or 48
    const int gid  = lane >> 2, t4 = lane & 3;

    __shared__ alignas(16) uint4 s_X[64][8]; // 8,192 B: [64 rows, 64 BF16] swizzled c ^ (r & 7)
    __shared__ alignas(16) uint4 s_W[64][8]; // 8,192 B: [64 cols, 64 BF16] swizzled c ^ (r & 7)

    float acc[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ld_r = lane & 15, ld_h = lane >> 4;
    const int xb_r = lane & 7,  xb_h = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k0 = 0; k0 < 2048; k0 += 64) {
        // Unpack [64, 64] FP8 -> BF16 into s_X (256 threads x 2 steps = 512 x 8 FP8!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 256 + tid;
            const int r   = idx >> 3; // 0..63
            const int c8  = idx & 7;  // 0..7
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (r < m_cnt) {
                const uint2 q = reinterpret_cast<const uint2*>(x_fp8 + static_cast<int64_t>(m0 + r) * 2048 + k0)[c8];
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(&q);
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&bv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(q16[i], __NV_E4M3);
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    dst[i] = __floats2bfloat162_rn(f2.x, f2.y);
                }
            }
            s_X[r][c8 ^ (r & 7)] = bv;
        }
        // Load [64, 64] BF16 weights into s_W (256 threads x 2 steps = 512 uint4)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 256 + tid;
            const int r   = idx >> 3; // 0..63
            const int c8  = idx & 7;  // 0..7
            const uint4 wv = (r < n_cnt)
                ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(n0 + r) * 2048 + k0)[c8]
                : make_uint4(0, 0, 0, 0);
            s_W[r][c8 ^ (r & 7)] = wv;
        }
        __syncthreads();

        if (wn < n_cnt) {
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a0[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int xr = wm + mi * 16 + ld_r;
                    eng_ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], &s_X[xr][(kt * 2 + ld_h) ^ (xr & 7)]);
                }
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int wr = wn + ni * 8 + xb_r;
                    uint32_t b0, b1;
                    eng_ldmatrix_x2(b0, b1, &s_W[wr][(kt * 2 + xb_h) ^ (wr & 7)]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a0[mi][0]), "r"(a0[mi][1]), "r"(a0[mi][2]), "r"(a0[mi][3]), "r"(b0), "r"(b1));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn >= n_cnt) return;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n0 + wn + ni * 8 + t4 * 2;
            if (r0 < M && c0 + 1 < N) *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(r0) * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            else {
                if (r0 < M && c0 < N)     out_f32[static_cast<int64_t>(r0) * N + c0]     = acc[mi][ni][0];
                if (r0 < M && c0 + 1 < N) out_f32[static_cast<int64_t>(r0) * N + c0 + 1] = acc[mi][ni][1];
            }
            if (r1 < M && c0 + 1 < N) *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(r1) * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            else {
                if (r1 < M && c0 < N)     out_f32[static_cast<int64_t>(r1) * N + c0]     = acc[mi][ni][2];
                if (r1 < M && c0 + 1 < N) out_f32[static_cast<int64_t>(r1) * N + c0 + 1] = acc[mi][ni][3];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 3)
q4_fp8_x_bf16_w_k2048_f32_tc_k(
    const __nv_fp8_e4m3* __restrict__ x_fp8, // [M, 2048]
    const __nv_bfloat16* __restrict__ w_bf16,// [N, 2048]
    float* __restrict__ out_f32,             // [M, N]
    int M, int N
) {
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 64;
    const int m_cnt = min(64, M - m0);
    const int n_cnt = min(32, N - n0);
    if (m_cnt <= 0 || n_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int wm   = (wid >> 1) * 32; // 0 or 32
    const int wn   = (wid & 1)  * 16; // 0 or 16
    const int gid  = lane >> 2, t4 = lane & 3;

    __shared__ alignas(16) uint4 s_X[64][8]; // 8,192 B: [64 rows, 64 BF16] swizzled c ^ (r & 7)
    __shared__ alignas(16) uint4 s_W[32][8]; // 4,096 B: [32 cols, 64 BF16] swizzled c ^ (r & 7)

    float acc[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ld_r = lane & 15, ld_h = lane >> 4;
    const int xb_r = lane & 7,  xb_h = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k0 = 0; k0 < 2048; k0 += 64) {
        // Unpack [64, 64] FP8 -> BF16 into s_X (128 threads x 4 steps = 512 x 8 FP8 -> 16B BF16!)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = s * 128 + tid;
            const int r   = idx >> 3; // 0..63
            const int c8  = idx & 7;  // 0..7 (8 FP8 -> 8 BF16 = 1 uint4)
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (r < m_cnt) {
                const uint2 q = reinterpret_cast<const uint2*>(x_fp8 + static_cast<int64_t>(m0 + r) * 2048 + k0)[c8];
                const __nv_fp8_e4m3* p8 = reinterpret_cast<const __nv_fp8_e4m3*>(&q);
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&bv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst[i] = __floats2bfloat162_rn(static_cast<float>(p8[2 * i]), static_cast<float>(p8[2 * i + 1]));
                }
            }
            s_X[r][c8 ^ (r & 7)] = bv;
        }
        // Load [32, 64] BF16 weights into s_W (128 threads x 2 steps = 256 uint4)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 128 + tid;
            const int r   = idx >> 3; // 0..31
            const int c8  = idx & 7;  // 0..7
            const uint4 wv = (r < n_cnt)
                ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(n0 + r) * 2048 + k0)[c8]
                : make_uint4(0, 0, 0, 0);
            s_W[r][c8 ^ (r & 7)] = wv;
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a0[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm + mi * 16 + ld_r;
                eng_ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], &s_X[xr][(kt * 2 + ld_h) ^ (xr & 7)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int wr = wn + ni * 8 + xb_r;
                uint32_t b0, b1;
                eng_ldmatrix_x2(b0, b1, &s_W[wr][(kt * 2 + xb_h) ^ (wr & 7)]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi][0]), "r"(a0[mi][1]), "r"(a0[mi][2]), "r"(a0[mi][3]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n0 + wn + ni * 8 + t4 * 2;
            if (r0 < M && c0 + 1 < N) *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(r0) * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            else {
                if (r0 < M && c0 < N)     out_f32[static_cast<int64_t>(r0) * N + c0]     = acc[mi][ni][0];
                if (r0 < M && c0 + 1 < N) out_f32[static_cast<int64_t>(r0) * N + c0 + 1] = acc[mi][ni][1];
            }
            if (r1 < M && c0 + 1 < N) *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(r1) * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            else {
                if (r1 < M && c0 < N)     out_f32[static_cast<int64_t>(r1) * N + c0]     = acc[mi][ni][2];
                if (r1 < M && c0 + 1 < N) out_f32[static_cast<int64_t>(r1) * N + c0 + 1] = acc[mi][ni][3];
            }
        }
    }
}

__device__ __forceinline__ void q4_mma_m16n8k16_f32_bf16(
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

__global__ void __launch_bounds__(256, 2)
q4_attn_qsa_prefill_union_bf16_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+7)/8, 4096]
    const uint8_t* __restrict__ pf_umasks,        // [(M+7)/8, 4096]
    const int32_t* __restrict__ pf_ulen,          // [(M+7)/8]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2
) {
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int t0   = blk * 8;
    const int mt   = min(8, M - t0);
    if (mt <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2, t4 = lane & 3;
    const int h    = kv_h * 8 + wid;

    const int pos_base    = *d_pos_base;
    const int pb_blk      = pos_base + t0;
    const int g0_blk      = pb_blk >> 2;
    const int loc_p0      = g0_blk * 4;
    const int loc_end     = pb_blk + mt;
    const int U           = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_tot_tiles = n_u_tiles + 1;

    const int32_t* ug = pf_ugroups + static_cast<int64_t>(blk) * 4096;
    const uint8_t* um = pf_umasks  + static_cast<int64_t>(blk) * 4096;

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4          s_KV[2][16][32]; // 16,384 B (slot 0 = K, slot 1 = V, XOR-swizzled!)
    __shared__ alignas(16) uint2          s_Qhi[8][14][32]; // 28,672 B (stages d=2..15 -> frees 12 regs, STACK=0, 2 CTAs/SM!)
    __shared__ alignas(16) __nv_bfloat162 s_P[8][16][4];   //  2,048 B
    __shared__ alignas(16) float          s_ML[8][4][4];   //    512 B
    __shared__ alignas(16) uint8_t        s_loc[8];

    if (tid < 8) s_loc[tid] = (tid < mt) ? pf_loc_mask[t0 + tid] : 0u;
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    uint32_t q_blo[2][2];
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            b_lo = *reinterpret_cast<const uint32_t*>(qp + d * 16 + t4 * 2);
            b_hi = *reinterpret_cast<const uint32_t*>(qp + d * 16 + 8 + t4 * 2);
        }
        if (d < 2) {
            q_blo[d][0] = b_lo; q_blo[d][1] = b_hi;
        } else {
            s_Qhi[wid][d - 2][lane] = make_uint2(b_lo, b_hi);
        }
    }

    auto issue_cp_bf16 = [&](int slot, const __nv_bfloat16* cache_ptr, int tk) {
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int idx = hh * 256 + tid;
            const int r   = idx >> 5;
            const int c32 = idx & 31;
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
            eng_cp_async_cg_16(&s_KV[slot][r][c32 ^ (r & 7)], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c32, valid);
        }
        eng_cp_async_commit();
    };

    issue_cp_bf16(0, k_cache, 0);
    issue_cp_bf16(1, v_cache, 0);

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k = 0; k < n_tot_tiles; ++k) {
        const bool has_nxt = (k + 1 < n_tot_tiles);
        eng_cp_async_wait<1>(); // K[k] ready in s_KV[0], V[k] still in flight in s_KV[1]
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            q4_mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, q_blo[d][0], q_blo[d][1]);
        }
        #pragma unroll
        for (int d = 2; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            const uint2 qh = s_Qhi[wid][d - 2][lane];
            q4_mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, qh.x, qh.y);
        }
        s0 *= SCALE_LOG2; s1 *= SCALE_LOG2; s2 *= SCALE_LOG2; s3 *= SCALE_LOG2;

        eng_cp_async_wait<0>(); // V[k] ready in s_KV[1] & all warps done reading s_KV[0]
        __syncthreads();
        if (has_nxt) issue_cp_bf16(0, k_cache, k + 1); // K[k+1] overlaps softmax + V^T*P!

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
            auto pf_loc_ok = [&](int qi, int p) -> bool {
                if (qi >= mt || p >= loc_end) return false;
                const int q_pos = pb_blk + qi;
                if (p > q_pos) return false;
                const int q_comp_end = (q_pos + 1) & ~3;
                if (p >= q_comp_end) return true;
                const int gd = (p >> 2) - g0_blk;
                return (gd >= 0 && gd < 8) && (((s_loc[qi] >> gd) & 1u) != 0u);
            };
            ok0_lo = pf_loc_ok(q0, loc_p0 + gid);
            ok1_lo = pf_loc_ok(q1, loc_p0 + gid);
            ok0_hi = pf_loc_ok(q0, loc_p0 + gid + 8);
            ok1_hi = pf_loc_ok(q1, loc_p0 + gid + 8);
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

        const bool v0 = (mt0 > -1e19f);
        const float m_new0 = v0 ? fmaxf(rm0, mt0) : rm0;
        const float alpha0 = (v0 && rm0 > -1e19f && m_new0 > rm0) ? eng_exp2f(rm0 - m_new0) : 1.0f;
        const float p0_w = (v0 && ok0_lo) ? eng_exp2f(s0 - m_new0) : 0.0f;
        const float p2_w = (v0 && ok0_hi) ? eng_exp2f(s2 - m_new0) : 0.0f;
        float lt0 = p0_w + p2_w;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
        if (v0) { rl0 = rl0 * alpha0 + lt0; rm0 = m_new0; }

        const bool v1 = (mt1 > -1e19f);
        const float m_new1 = v1 ? fmaxf(rm1, mt1) : rm1;
        const float alpha1 = (v1 && rm1 > -1e19f && m_new1 > rm1) ? eng_exp2f(rm1 - m_new1) : 1.0f;
        const float p1_w = (v1 && ok1_lo) ? eng_exp2f(s1 - m_new1) : 0.0f;
        const float p3_w = (v1 && ok1_hi) ? eng_exp2f(s3 - m_new1) : 0.0f;
        float lt1 = p1_w + p3_w;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        if (v1) { rl1 = rl1 * alpha1 + lt1; rm1 = m_new1; }

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o0[d] *= alpha0; o2[d] *= alpha0;
                o1[d] *= alpha1; o3[d] *= alpha1;
            }
        }
        s_P[wid][gid][t4]     = __floats2bfloat162_rn(p0_w, p1_w);
        s_P[wid][gid + 8][t4] = __floats2bfloat162_rn(p2_w, p3_w);
        __syncwarp();
        uint32_t pb0, pb1;
        eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        __syncwarp();

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint32_t a0, a1, a2, a3;
            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            q4_mma_m16n8k16_f32_bf16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
        __syncthreads();
        if (has_nxt) issue_cp_bf16(1, v_cache, k + 1); // V[k+1] overlaps Q*K[k+1]^T!
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = rm0; s_ML[wid][t4][1] = rl0;
        s_ML[wid][t4][2] = rm1; s_ML[wid][t4][3] = rl1;
    }
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    for (int u = 0; u < mt; ++u) {
        const float inv_l = 1.0f / (s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + o_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

template<bool DIRECT_POOLED = false>
__global__ void __launch_bounds__(512, 1)
q4_attn_qsa_prefill_union16_bf16_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256] or strided attn_qkv
    const int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 512 or 8192]
    const uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192] (nullable when DIRECT_POOLED)
    const int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    const uint8_t* __restrict__ pf_loc_mask,      // [M] (nullable when DIRECT_POOLED)
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2, bool gate_strided = false
) {
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int t0_b = blk * 16;
    const int mt_b = min(16, M - t0_b);
    if (mt_b <= 0) return;

    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int lane  = tid & 31;
    const int q_sub = wid >> 3;    // 0 (tokens 0..7) or 1 (tokens 8..15)
    const int qh_l  = wid & 7;     // 0..7
    const int gid   = lane >> 2, t4 = lane & 3;
    const int h     = kv_h * 8 + qh_l;
    const int t0    = t0_b + q_sub * 8;
    const int mt    = max(0, min(8, M - t0));
    const int q_sh  = q_sub * 8;

    const int pos_base    = *d_pos_base;
    const int pb_blk      = pos_base + t0_b;
    const int g0_blk      = pb_blk >> 2;
    const int loc_p0      = g0_blk * 4;
    const int loc_end     = pb_blk + mt_b;
    const int U           = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_loc_tiles = ((loc_end - loc_p0) + 15) >> 4;
    const int n_tot_tiles = n_u_tiles + n_loc_tiles;

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * (DIRECT_POOLED ? Q4Plan::QSA_GROUP_BUDGET : 8192);
    const uint16_t* um = DIRECT_POOLED ? nullptr : (pf_umasks + static_cast<int64_t>(blk) * 8192);

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4          s_KV[2][16][32]; // 16,384 B static 2-slot K/V staging (<48 KiB total -> 0 dyn SMEM, full 64 KiB L1!)
    __shared__ alignas(16) uint2          s_Qhi[16][5][32];// 20,480 B (stages d=11..15 -> keeps regs <= 112 < 128, STACK=0!)
    __shared__ alignas(16) __nv_bfloat162 s_P[16][16][4];  //  4,096 B
    __shared__ alignas(16) float          s_ML[16][4][4];  //  1,024 B
    __shared__ alignas(16) int32_t        s_ug[512];       //  2,048 B
    __shared__ alignas(16) uint16_t       s_um[512];       //  1,024 B
    __shared__ alignas(16) uint8_t        s_loc[16];       //     16 B

    const bool use_smem_u = (U <= 512);
    if (tid < 16) s_loc[tid] = DIRECT_POOLED ? 0xFFu : ((tid < mt_b) ? pf_loc_mask[t0_b + tid] : 0u);
    if (use_smem_u && tid < U) {
        s_ug[tid] = ug[tid];
        if constexpr (!DIRECT_POOLED) s_um[tid] = um[tid];
    }

    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    uint32_t q_blo[11][2];
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            b_lo = *reinterpret_cast<const uint32_t*>(qp + d * 16 + t4 * 2);
            b_hi = *reinterpret_cast<const uint32_t*>(qp + d * 16 + 8 + t4 * 2);
        }
        if (d < 11) {
            q_blo[d][0] = b_lo; q_blo[d][1] = b_hi;
        } else {
            s_Qhi[wid][d - 11][lane] = make_uint2(b_lo, b_hi);
        }
    }
    __syncthreads();

    auto issue_cp_bf16_512 = [&](int slot, const __nv_bfloat16* cache_ptr, int tk) {
        const int r   = tid >> 5;  // 0..15
        const int c32 = tid & 31;  // 0..31
        bool valid = false;
        int phys = 0;
        if (tk < n_u_tiles) {
            const int ui = tk * 4 + (r >> 2);
            if (ui < U) { valid = true; phys = (use_smem_u ? s_ug[ui] : ug[ui]) * 4 + (r & 3); }
        } else {
            const int p = loc_p0 + (tk - n_u_tiles) * 16 + r;
            if (p < loc_end) { valid = true; phys = p; }
        }
        const int64_t row_off = valid ? ((static_cast<int64_t>(phys) * HKV + kv_h) * 256) : 0;
        eng_cp_async_cg_16(&s_KV[slot][r][c32 ^ (r & 7)], reinterpret_cast<const uint4*>(cache_ptr + row_off) + c32, valid);
        eng_cp_async_commit();
    };

    if (n_tot_tiles > 0) {
        issue_cp_bf16_512(0, k_cache, 0);
    }

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;

    #pragma unroll 1
    for (int k = 0; k < n_tot_tiles; ++k) {
        const bool has_nxt = (k + 1 < n_tot_tiles);
        eng_cp_async_wait<0>();
        __syncthreads();
        issue_cp_bf16_512(1, v_cache, k);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (mt > 0) {
            #pragma unroll
            for (int d = 0; d < 11; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                q4_mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, q_blo[d][0], q_blo[d][1]);
            }
            #pragma unroll
            for (int d = 11; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
                const uint2 qh = s_Qhi[wid][d - 11][lane];
                q4_mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, qh.x, qh.y);
            }
            s0 *= SCALE_LOG2; s1 *= SCALE_LOG2; s2 *= SCALE_LOG2; s3 *= SCALE_LOG2;
        }
        eng_cp_async_wait<0>();
        __syncthreads();
        if (has_nxt) {
            issue_cp_bf16_512(0, k_cache, k + 1);
        }

        if (mt > 0) {
            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            bool ok0_lo, ok1_lo, ok0_hi, ok1_hi;
            if (k < n_u_tiles) {
                const int u_lo = k * 4 + (gid >> 2);
                const int u_hi = k * 4 + 2 + (gid >> 2);
                if constexpr (DIRECT_POOLED) {
                    ok0_lo = (q0 < mt) && (u_lo < U);
                    ok1_lo = (q1 < mt) && (u_lo < U);
                    ok0_hi = (q0 < mt) && (u_hi < U);
                    ok1_hi = (q1 < mt) && (u_hi < U);
                } else {
                    const uint32_t ml = (u_lo < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_lo] : um[u_lo]) : 0u;
                    const uint32_t mh = (u_hi < U) ? static_cast<uint32_t>(use_smem_u ? s_um[u_hi] : um[u_hi]) : 0u;
                    ok0_lo = (q0 < mt) && (((ml >> qb0) & 1u) != 0u);
                    ok1_lo = (q1 < mt) && (((ml >> qb1) & 1u) != 0u);
                    ok0_hi = (q0 < mt) && (((mh >> qb0) & 1u) != 0u);
                    ok1_hi = (q1 < mt) && (((mh >> qb1) & 1u) != 0u);
                }
            } else {
                const int loc_base = loc_p0 + (k - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    if (qi_loc >= mt || p >= loc_end) return false;
                    const int q_pos = pb_blk + qi_blk;
                    if (p > q_pos) return false;
                    const int q_comp_end = (q_pos + 1) & ~3;
                    if (p >= q_comp_end) return true;
                    const int gd = (p >> 2) - g0_blk;
                    return (gd >= 0 && gd < 8) && (((s_loc[qi_blk] >> gd) & 1u) != 0u);
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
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

            const bool v0 = (mt0 > -1e19f);
            const float m_new0 = v0 ? fmaxf(rm0, mt0) : rm0;
            const float alpha0 = (v0 && rm0 > -1e19f && m_new0 > rm0) ? eng_exp2f(rm0 - m_new0) : 1.0f;
            const float p0_w = (v0 && ok0_lo) ? eng_exp2f(s0 - m_new0) : 0.0f;
            const float p2_w = (v0 && ok0_hi) ? eng_exp2f(s2 - m_new0) : 0.0f;
            float lt0 = p0_w + p2_w;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
            if (v0) { rl0 = rl0 * alpha0 + lt0; rm0 = m_new0; }

            const bool v1 = (mt1 > -1e19f);
            const float m_new1 = v1 ? fmaxf(rm1, mt1) : rm1;
            const float alpha1 = (v1 && rm1 > -1e19f && m_new1 > rm1) ? eng_exp2f(rm1 - m_new1) : 1.0f;
            const float p1_w = (v1 && ok1_lo) ? eng_exp2f(s1 - m_new1) : 0.0f;
            const float p3_w = (v1 && ok1_hi) ? eng_exp2f(s3 - m_new1) : 0.0f;
            float lt1 = p1_w + p3_w;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
            if (v1) { rl1 = rl1 * alpha1 + lt1; rm1 = m_new1; }

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o0[d] *= alpha0; o2[d] *= alpha0;
                    o1[d] *= alpha1; o3[d] *= alpha1;
                }
            }
            s_P[wid][gid][t4]     = __floats2bfloat162_rn(p0_w, p1_w);
            s_P[wid][gid + 8][t4] = __floats2bfloat162_rn(p2_w, p3_w);
            __syncwarp();
            uint32_t pb0, pb1;
            eng_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
            __syncwarp();

            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
                q4_mma_m16n8k16_f32_bf16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
            }
        }
    }
    if (gid == 0 && mt > 0) {
        s_ML[wid][t4][0] = rm0; s_ML[wid][t4][1] = rl0;
        s_ML[wid][t4][2] = rm1; s_ML[wid][t4][3] = rl1;
    }
    __syncthreads();

    if (mt <= 0) return;
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    for (int u = 0; u < mt; ++u) {
        const float inv_l = 1.0f / (s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const int64_t g_off = gate_strided
            ? (static_cast<int64_t>(t0 + u) * (HQ * 512 + 2 * HKV * 256) + h * 512 + 256)
            : o_off;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + g_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

template<bool DIRECT_POOLED = false, bool FP8_PV = false, bool SPLIT_PV = false>
__global__ void __launch_bounds__(512, 1)
w6_qsa_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 8192]
    const uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192]
    const int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2, bool gate_strided = false
) {
    static_assert(DIRECT_POOLED && FP8_PV && SPLIT_PV);
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y; // 0..HKV-1
    const int t0_b = blk * 16;
    const int mt_b = min(16, M - t0_b);
    if (mt_b <= 0) return;

    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int lane  = tid & 31;
    const int q_sub = wid >> 3;    // 0 (tokens 0..7) or 1 (tokens 8..15)
    const int qh_l  = wid & 7;     // 0..7
    const int gid   = lane >> 2, t4 = lane & 3;
    const int h     = kv_h * 8 + qh_l;
    const int t0    = t0_b + q_sub * 8;
    const int mt    = max(0, min(8, M - t0));

    const int pos_base = *d_pos_base;
    const int pb_blk   = pos_base + t0_b;
    const int g0_blk   = pb_blk >> 2;
    const int loc_p0   = g0_blk * 4;
    const int loc_end  = pb_blk + mt_b;
    const int U        = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_loc_tiles = ((loc_end - loc_p0) + 15) >> 4; // 1 when pos_base%4==0, else 1..2
    const int n_tot_tiles = n_u_tiles + n_loc_tiles;

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * (DIRECT_POOLED ? Q4Plan::QSA_GROUP_BUDGET : 8192);
    const uint16_t* um = DIRECT_POOLED ? nullptr : (pf_umasks + static_cast<int64_t>(blk) * 8192);

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4   s_K_fp8[4][16][16]; //  16,384 B (XOR-swizzled FP8 K, 0 unpack!)
    __shared__ alignas(16) uint4   s_raw[4][16][16];   //  16,384 B (double-buffered raw V, reused in epilogue!)
    __shared__ alignas(16) uint4   s_KV[16][32];       //  8,192 B (FP16 V)
    __shared__ alignas(16) __half2 s_P[16][16][4];     //  4,096 B
    __shared__ alignas(16) float   s_ML[16][4][4];     //  1,024 B
    __shared__ alignas(16) float   s_Qsc[16][8];       //    512 B
    __shared__ alignas(16) int32_t s_ug[512];          //  2,048 B (eliminates 258 global pointer-chase stalls/CTA!)
    static_assert(Q4Plan::QSA_GROUP_BUDGET <= 512);         //  1,024 B
    __shared__ alignas(16) uint8_t s_loc[16];

    if (tid < 16) s_loc[tid] = DIRECT_POOLED ? 0xFFu : ((tid < mt_b) ? pf_loc_mask[t0_b + tid] : 0u);
    if (U <= 512 && tid < U) {
        s_ug[tid] = ug[tid];

    }
    if (gid == 0) {
        s_ML[wid][t4][0] = -1e30f; s_ML[wid][t4][1] = 0.0f;
        s_ML[wid][t4][2] = -1e30f; s_ML[wid][t4][3] = 0.0f;
    }
    // WT-23 §7.1.3: keep online-softmax running max/sum in lane registers.
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    // Per-(query, head) exact amax-scaled FP8 Q quantization into 16 registers (0 s_Qhi SMEM!)
    uint32_t q_fp8[8][2];
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    float q_amax = 0.0f;
    if (qp) {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 1));
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 2));
    const float q_inv_sc = (q_amax > 1e-12f) ? (256.0f / q_amax) : 0.0f;
    if (t4 == 0) {
        s_Qsc[wid][gid] = (q_amax > 1e-12f) ? ((q_amax * (1.0f / 256.0f)) * SCALE_LOG2) : 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            __nv_fp8_e4m3* plo = reinterpret_cast<__nv_fp8_e4m3*>(&b_lo);
            __nv_fp8_e4m3* phi = reinterpret_cast<__nv_fp8_e4m3*>(&b_hi);
            plo[0] = eng_f32_to_fp8_clamp(f0.x * q_inv_sc); plo[1] = eng_f32_to_fp8_clamp(f0.y * q_inv_sc);
            plo[2] = eng_f32_to_fp8_clamp(f1.x * q_inv_sc); plo[3] = eng_f32_to_fp8_clamp(f1.y * q_inv_sc);
            phi[0] = eng_f32_to_fp8_clamp(f2.x * q_inv_sc); phi[1] = eng_f32_to_fp8_clamp(f2.y * q_inv_sc);
            phi[2] = eng_f32_to_fp8_clamp(f3.x * q_inv_sc); phi[3] = eng_f32_to_fp8_clamp(f3.y * q_inv_sc);
        }
        q_fp8[kt][0] = b_lo;
        q_fp8[kt][1] = b_hi;
    }
    __syncthreads();
    const float qsc0 = s_Qsc[wid][t4 * 2 + 0];
    const float qsc1 = s_Qsc[wid][t4 * 2 + 1];

    const bool use_smem_u = (U <= 512);
    // A full row is 16 lanes. One issuer per 16 B of K and V.
    // The same physical address selects both. Invalid groups, including
    // an absent high tile, are explicitly zero-filled for both operands.
    auto stage_pair = [&](int pair){
        const int tile = 2*pair + (tid>>8);
        const int page = 2*(pair&1) + (tid>>8);
        const int r = (tid>>4)&15, c = tid&15;
        const int idx = 4*tile + (r>>2);
        const int pos = loc_p0+16*(tile-n_u_tiles)+r;
        const bool valid = tile<n_u_tiles ? idx<U : pos<loc_end;
        const int row = valid ? (tile<n_u_tiles ? 4*s_ug[idx]+(r&3) : pos) : 0;
        const int64_t off = (int64_t(row)*HKV + kv_h)*16+c;
        eng_cp_async_cg_16(&s_K_fp8[page][r][c^(r&7)],
                          reinterpret_cast<const uint4*>(k_cache)+off,valid);
        eng_cp_async_cg_16(&s_raw[page][r][c],
                          reinterpret_cast<const uint4*>(v_cache)+off,valid);
        eng_cp_async_commit();
    };

    auto unpack_V_512 = [&](int slot) {
        const int r   = tid >> 5;
        const int c32 = tid & 31;
        const uint2 raw2 = reinterpret_cast<const uint2*>(s_raw[slot][r])[c32];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw2.x, &hv[0]);
        eng_unpack4_fp8_h2_hw(raw2.y, &hv[2]);
        s_KV[r][c32 ^ (r & 7)] = *reinterpret_cast<const uint4*>(&hv[0]);
    };

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int q_sh = q_sub * 8;

    {
        // Native FP8 P x V (e4m3 x e4m3 m16n8k32): process 32 keys per online-softmax step.
        uint4* s_Vt8 = reinterpret_cast<uint4*>(&s_KV[0][0]); // [256 dims][2 uint4 = 32 keys]
        const int n_pairs = (n_tot_tiles + 1) >> 1;
        stage_pair(0);
        const int xb_r = lane & 7;
        const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
        auto fp8_pack = [](float w) -> uint8_t {
            __nv_fp8_e4m3 p = eng_f32_to_fp8_clamp(448.0f * w);
            return *reinterpret_cast<const uint8_t*>(&p);
        };
        auto qk_tile = [&](int tk, int slot, float& s0, float& s1, float& s2, float& s3,
                           bool& ok0_lo, bool& ok1_lo, bool& ok0_hi, bool& ok1_hi) {
            s0 = s1 = s2 = s3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K_fp8[slot][ld_r][(kt * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, q_fp8[kt][0], q_fp8[kt][1]);
            }
            s0 *= qsc0; s2 *= qsc0;
            s1 *= qsc1; s3 *= qsc1;
            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            if (tk < n_u_tiles) {
                const int u_lo = tk * 4 + (gid >> 2);
                const int u_hi = tk * 4 + 2 + (gid >> 2);
                const uint32_t ml = (u_lo < U) ? 0xffffu : 0u;
                const uint32_t mh = (u_hi < U) ? 0xffffu : 0u;
                ok0_lo = (q0 < mt) && (((ml >> qb0) & 1u) != 0u);
                ok1_lo = (q1 < mt) && (((ml >> qb1) & 1u) != 0u);
                ok0_hi = (q0 < mt) && (((mh >> qb0) & 1u) != 0u);
                ok1_hi = (q1 < mt) && (((mh >> qb1) & 1u) != 0u);
            } else {
                const int loc_base = loc_p0 + (tk - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    if (qi_loc >= mt || p >= loc_end) return false;
                    const int q_pos = pb_blk + qi_blk;
                    if (p > q_pos) return false;
                    const int q_comp_end = (q_pos + 1) & ~3;
                    if (p >= q_comp_end) return true;
                    const int gd = (p >> 2) - g0_blk;
                    return (gd >= 0 && gd < 8) && (((s_loc[qi_blk] >> gd) & 1u) != 0u);
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
            }
            if (!ok0_lo) s0 = -1e20f;
            if (!ok1_lo) s1 = -1e20f;
            if (!ok0_hi) s2 = -1e20f;
            if (!ok1_hi) s3 = -1e20f;
        };
        #pragma unroll 1
        for (int p = 0; p < n_pairs; ++p) {
            const int tA = 2 * p, tB = tA + 1;
            const bool hasB = (tB < n_tot_tiles);
            eng_cp_async_wait<0>();
            __syncthreads();
            const int page = 2*(p&1);
            if (p+1 < n_pairs) stage_pair(p+1);
            // Decisions must be CTA uniform. Group ids are physical 4-key groups.
            // Protect a whole k32 pair if any of its keys are local or in [0,16).
            bool full = false;
            if constexpr (SPLIT_PV) {
                static_assert(DIRECT_POOLED && FP8_PV, "split PV uses direct pooled FP8 KV");
                full = tB >= n_u_tiles;
                if (!full) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int i = tA * 4 + g;
                        if (i < U && (use_smem_u ? s_ug[i] : ug[i]) < 4) full = true;
                    }
                }
            }
            float gain0 = 1.f, gain1 = 1.f;
            __half2 second0, second1;
            if (mt > 0) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                bool okA0, okA1, okA2, okA3, okB0 = false, okB1 = false, okB2 = false, okB3 = false;
                qk_tile(tA, page, a0, a1, a2, a3, okA0, okA1, okA2, okA3);
                if (hasB) qk_tile(tB, page+1, b0, b1, b2, b3, okB0, okB1, okB2, okB3);
                else { b0 = b1 = b2 = b3 = -1e20f; }
                float mt0 = fmaxf(fmaxf(a0, a2), fmaxf(b0, b2));
                float mt1 = fmaxf(fmaxf(a1, a3), fmaxf(b1, b3));
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                float m_i0 = rm0, l_i0 = rl0;
                float m_i1 = rm1, l_i1 = rl1;
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
                const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref0 = (SPLIT_PV && !full) ? mt0 : m_new0;
                const float rho0 = (SPLIT_PV && !full && v0) ? eng_exp2f(ref0 - m_new0) : 1.f;
                gain0 = rho0 * (1.f / 448.f);
                const float pa0 = (v0 && okA0) ? eng_exp2f(a0 - ref0) : 0.0f;
                const float pa2 = (v0 && okA2) ? eng_exp2f(a2 - ref0) : 0.0f;
                const float pb0 = (v0 && hasB && okB0) ? eng_exp2f(b0 - ref0) : 0.0f;
                const float pb2 = (v0 && hasB && okB2) ? eng_exp2f(b2 - ref0) : 0.0f;
                float lt0 = pa0 + pa2 + pb0 + pb2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0 = l_i0 * alpha0 + lt0 * rho0; m_i0 = m_new0; }
                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
                const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref1 = (SPLIT_PV && !full) ? mt1 : m_new1;
                const float rho1 = (SPLIT_PV && !full && v1) ? eng_exp2f(ref1 - m_new1) : 1.f;
                gain1 = rho1 * (1.f / 448.f);
                const float pa1 = (v1 && okA1) ? eng_exp2f(a1 - ref1) : 0.0f;
                const float pa3 = (v1 && okA3) ? eng_exp2f(a3 - ref1) : 0.0f;
                const float pb1 = (v1 && hasB && okB1) ? eng_exp2f(b1 - ref1) : 0.0f;
                const float pb3 = (v1 && hasB && okB3) ? eng_exp2f(b3 - ref1) : 0.0f;
                float lt1 = pa1 + pa3 + pb1 + pb3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1 = l_i1 * alpha1 + lt1 * rho1; m_i1 = m_new1; }
                rm0 = m_i0; rl0 = l_i0; rm1 = m_i1; rl1 = l_i1;
                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[d] *= alpha0; o2[d] *= alpha0;
                        o1[d] *= alpha1; o3[d] *= alpha1;
                    }
                }
                if (full) {
                    s_P[wid][gid][t4] = __floats2half2_rn(pa0, pa1);
                    s_P[wid][gid + 8][t4] = __floats2half2_rn(pa2, pa3);
                    second0 = __floats2half2_rn(pb0, pb1);
                    second1 = __floats2half2_rn(pb2, pb3);
                } else {
                    uint8_t* p8w = reinterpret_cast<uint8_t*>(&s_P[wid][0][0]);
                    const int q0 = t4 * 2, q1 = q0 + 1;
                    const int kA = gid, kB = 16 + gid;
                    auto p8put = [&](int q, int key, uint8_t v) {
                        const int sw = (key >> 4) ^ ((q >> 2) & 1);
                        p8w[q * 32 + sw * 16 + (key & 15)] = v;
                    };
                    p8put(q0, kA, fp8_pack(pa0));
                    p8put(q1, kA, fp8_pack(pa1));
                    p8put(q0, kA + 8, fp8_pack(pa2));
                    p8put(q1, kA + 8, fp8_pack(pa3));
                    { // initialize all columns, including an absent second tile
                        p8put(q0, kB, fp8_pack(pb0));
                        p8put(q1, kB, fp8_pack(pb1));
                        p8put(q0, kB + 8, fp8_pack(pb2));
                        p8put(q1, kB + 8, fp8_pack(pb3));
                    }
                }
            }
            __syncwarp();
            if (full) {
                #pragma unroll 1
                for (int slot = 0; slot < (hasB ? 2 : 1); ++slot) {
                    if (slot && mt > 0) {
                        s_P[wid][gid][t4] = second0;
                        s_P[wid][gid + 8][t4] = second1;
                    }
                    unpack_V_512(page+slot);
                    __syncthreads();
                    if (mt > 0) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2_trans(b0, b1, &s_P[wid][lane & 15][0]);
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            uint32_t a0, a1, a2, a3;
                            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(2*d + tv_hi) ^ (tv_r & 7)]);
                            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    __syncthreads();
                }
            } else {
                {
                    const int dim = tid >> 1, half = tid & 1;
                    uint4 v;
                    uint8_t* vb = reinterpret_cast<uint8_t*>(&v);
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(&s_raw[page+half][kk][0]);
                        vb[kk] = row[dim];
                    }
                    s_Vt8[dim * 2 + (half ^ ((dim >> 2) & 1))] = v;
                }
                __syncthreads();
                if (mt > 0) {
                    const uint4* pbase = reinterpret_cast<const uint4*>(&s_P[wid][0][0]);
                    uint32_t pb0r, pb1r;
                    eng_ldmatrix_x2(pb0r, pb1r, &pbase[xb_r * 2 + xb_c]);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        uint32_t av0, av1, av2, av3;
                        eng_ldmatrix_x4(av0, av1, av2, av3,
                            &s_Vt8[(d * 16 + ld_r) * 2 + (ld_hi ^ ((ld_r >> 2) & 1))]);
                        if constexpr (SPLIT_PV) {
                            float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
                            eng_mma_m16n8k32_f32_e4m3(y0, y1, y2, y3, av0, av1, av2, av3, pb0r, pb1r);
                            o0[d] = fmaf(y0, gain0, o0[d]);
                            o1[d] = fmaf(y1, gain1, o1[d]);
                            o2[d] = fmaf(y2, gain0, o2[d]);
                            o3[d] = fmaf(y3, gain1, o3[d]);
                        } else {
                            eng_mma_m16n8k32_f32_e4m3(o0[d], o1[d], o2[d], o3[d],
                                                      av0, av1, av2, av3, pb0r, pb1r);
                        }
                    }
                }
            }

        }
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = rm0; s_ML[wid][t4][1] = rl0;
        s_ML[wid][t4][2] = rm1; s_ML[wid][t4][3] = rl1;
    }
    __syncthreads();

    if (mt <= 0) return;
    float* s_out = (wid < 8)
        ? (reinterpret_cast<float*>(&s_KV[0][0])     + wid * 256)
        : (reinterpret_cast<float*>(&s_raw[0][0][0]) + (wid - 8) * 256);
    for (int u = 0; u < mt; ++u) {
        constexpr float den_scale = FP8_PV && !SPLIT_PV ? 448.0f : 1.0f;
        const float inv_l = 1.0f / (den_scale * s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const int64_t g_off = gate_strided
            ? (static_cast<int64_t>(t0 + u) * (HQ * 512 + 2 * HKV * 256) + h * 512 + 256)
            : o_off;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + g_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

// SPDX-License-Identifier: Apache-2.0
// Direct-pooled sparse attention. One warp holds 8 or 16 queries for one head.
// U=2 merges consecutive Block-16 lists in corresponding 8-group windows.
// Each warp sees the same K32 softmax boundaries and reduction tree as W10.
// A single global union followed by masked K32 tiles would change FP8 P scales.
__device__ __forceinline__ uint32_t w11_qsa_fp8x2(float a,float b) {
    uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(a),"f"(b));
    return bits;
}
__device__ __forceinline__ unsigned w11_hbits(__half2 h){unsigned x;memcpy(&x,&h,4);return x;}
__device__ __forceinline__ uint32_t w11_qsa_half2(float a,float b) {
    __half2 h=__floats2half2_rn(a,b);
    return w11_hbits(h);
}
// SPDX-License-Identifier: Apache-2.0
// Wave 14. One warp owns all 16 queries of a single head. A pair of
// four-head CTAs shares each pooled list through L2. Double-buffer K and V
// together and keep P in registers between Q*K^T and P*V. Retain the BF16
// reference's K16 softmax boundaries, reduction order and BF16 P rounding.
template<int H, bool GATE_FP8 = false>
__global__ void __launch_bounds__(128, 2)
w14_qsa_bf16_k(const __nv_bfloat16* __restrict__ q,
               const __nv_bfloat16* __restrict__ k_cache,
               const __nv_bfloat16* __restrict__ v_cache,
               const __nv_bfloat16* __restrict__ gate,
               const int* __restrict__ groups, const int* __restrict__ lengths,
               __nv_fp8_e4m3* __restrict__ fp8_out, __nv_bfloat16* __restrict__ bf16_out,
               const int* __restrict__ pos, int M, float inv_ins_o,
               bool strided, int first_block = 0) {
    static_assert(H == 4 && Q4Plan::QSA_GROUP_BUDGET == 512);
    constexpr int HQ = 16, HKV = 2, D = 256, QSM = 4;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, g = lane >> 2, l = lane & 3;
    const int b = first_block + (blockIdx.x >> 1), kv = blockIdx.y;
    const int h = kv * 8 + (blockIdx.x & 1) * H + w, start = 16 * b;
    if (start >= M) return;
    const int base = *pos + start, first = base & ~3;
    const int count = lengths[b], remote = (count + 3) / 4;
    const int local_n = (base & 3) + min(M - start, 16);
    const int tiles = remote + (local_n + 15) / 16;

    // Each warp brings in one four-row group. A nonnegative descriptor
    // holds a physical row and its valid length. Invalid rows are zeroed.
    __shared__ unsigned desc[520];
    __shared__ uint4 kvbuf[2][2][16][32];
    __shared__ uint4 qs[H][QSM][32];
    for (int i = t; i < tiles * 4; i += 128) {
        const int j = (i - remote * 4) * 4;
        const int n = i < count ? 4 : j < 0 ? 0 : max(0, min(4, local_n - j));
        const int row = i < count ? groups[b * 512 + i] * 4 : first + j;
        desc[i] = n ? (unsigned(row) << 3) | n : 0;
    }
    __syncthreads();
    auto stage = [&](int k) {
        unsigned x = desc[k * 4 + w];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool valid = r < int(x & 7);
            const int row = valid ? int(x >> 3) + r : 0;
            const int src = (row * HKV + kv) * 32 + lane;
            const int y = 4 * w + r, col = lane ^ (y & 7);
            eng_cp_async_cg_16(&kvbuf[k&1][0][y][col], reinterpret_cast<const uint4*>(k_cache)+src, valid);
            eng_cp_async_cg_16(&kvbuf[k&1][1][y][col], reinterpret_cast<const uint4*>(v_cache)+src, valid);
        }
        eng_cp_async_commit();
    };
    stage(0);
    uint4 qr[16-QSM];
    const auto* q0 = q + ((min(start+g, M-1)*HQ + h)*D + 2*l);
    const auto* q1 = q + ((min(start+g+8, M-1)*HQ + h)*D + 2*l);
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        const uint4 a = make_uint4(*reinterpret_cast<const unsigned*>(q0+16*d),
                                   *reinterpret_cast<const unsigned*>(q1+16*d),
                                   *reinterpret_cast<const unsigned*>(q0+16*d+8),
                                   *reinterpret_cast<const unsigned*>(q1+16*d+8));
        if (d < QSM) qs[w][d][lane] = a;
        else qr[d-QSM] = a;
    }

    constexpr float scale = (1.f/16.f)*1.4426950408889634f;
    const int kr = lane & 15, vr = (lane & 7) + 8*(lane >> 4);
    float rm[2] = {-1.e30f,-1.e30f}, rl[2] = {}, o[32][4] = {};
    #pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
        eng_cp_async_wait<0>();
        __syncthreads();
        if (k+1 < tiles) stage(k+1);
        float s[2][4] = {};
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if ((d & 3) == 0) __syncwarp();
            unsigned a, b1, c, e;
            eng_ldmatrix_x4(a, b1, c, e, &kvbuf[k&1][0][kr][(2*d+(lane>>4)) ^ (kr&7)]);
            const uint4 x = d < QSM ? qs[w][d][lane] : qr[d-QSM];
            q4_mma_m16n8k16_f32_bf16(s[0][0],s[0][1],s[0][2],s[0][3],x.x,x.y,x.z,x.w,a,c);
            q4_mma_m16n8k16_f32_bf16(s[1][0],s[1][1],s[1][2],s[1][3],x.x,x.y,x.z,x.w,b1,e);
        }
        // Remote groups are complete. Only their final K16 padding and
        // the one or two causal local tiles can have masked keys.
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = 16*k + 8*j + 2*l + (i&1);
                const int local = key - 16*remote;
                const int query = (base & 3) + g + 8*(i>>1);
                const bool valid = key < 4*count || (local >= 0 && local <= query);
                s[j][i] = valid ? s[j][i]*scale : -1.e20f;
            }
        }
        unsigned p[4];
        float alpha[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int i = 2*u;
            float m = fmaxf(fmaxf(s[0][i],s[1][i]), fmaxf(s[0][i+1],s[1][i+1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff,m,1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff,m,2));
            // Every live query sees its first valid key on tile zero.
            // A later all-masked tile leaves the running state unchanged.
            const float next = fmaxf(m,rm[u]);
            alpha[u] = rm[u] > -1.e19f && next > rm[u] ? eng_exp2f(rm[u]-next) : 1.f;
            float v[2][2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                v[j][0] = eng_exp2f(s[j][i]-next);
                v[j][1] = eng_exp2f(s[j][i+1]-next);
                const __nv_bfloat162 pair = __floats2bfloat162_rn(v[j][0],v[j][1]);
                memcpy(&p[2*j+u], &pair, sizeof(pair));
            }
            // Match the original XOR-4,8,16 tree after transposing QK.
            float sum = (v[0][0]+v[1][0]) + (v[0][1]+v[1][1]);
            sum += __shfl_xor_sync(0xffffffff,sum,1);
            sum += __shfl_xor_sync(0xffffffff,sum,2);
            rl[u] = rl[u]*alpha[u] + sum;
            rm[u] = next;
        }
        if (alpha[0] != 1.f || alpha[1] != 1.f) {
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[d][i] *= alpha[i>>1];
            }
        }
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            if ((d & 3) == 0) __syncwarp();
            unsigned a, b1, c, e;
            eng_ldmatrix_x4_trans(a,b1,c,e,&kvbuf[k&1][1][vr][(2*d+((lane>>3)&1)) ^ (vr&7)]);
            q4_mma_m16n8k16_f32_bf16(o[2*d][0],o[2*d][1],o[2*d][2],o[2*d][3],p[0],p[1],p[2],p[3],a,c);
            q4_mma_m16n8k16_f32_bf16(o[2*d+1][0],o[2*d+1][1],o[2*d+1][2],o[2*d+1][3],p[0],p[1],p[2],p[3],b1,e);
        }
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int row = start + 8*u + g;
        if (row >= M) continue;
        float inv = 1.f/(rl[u]+1.e-12f);
        int out = (row*HQ+h)*D+2*l;
        int go = strided ? row*9216+h*512+256+2*l : out;
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            float2 gg;
            if constexpr (GATE_FP8) {
                gg = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(gate)+go+8*d));
            } else {
                gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate+go+8*d));
            }
            const auto bf = __floats2bfloat162_rn(o[d][2*u]*inv*eng_sigmoid(gg.x),
                                                  o[d][2*u+1]*inv*eng_sigmoid(gg.y));
            if (bf16_out) *reinterpret_cast<__nv_bfloat162*>(bf16_out+out+8*d) = bf;
            if (fp8_out) {
                const float2 v = __bfloat1622float2(bf);
                *reinterpret_cast<uint16_t*>(fp8_out+out+8*d) = w11_qsa_fp8x2(v.x*inv_ins_o,v.y*inv_ins_o);
            }
        }
    }
}

template<int U,int H,bool HALF=false,bool PACKED=false,bool GATE_FP8=false>
__global__ void __launch_bounds__((HALF?64:32)*U*H, H*U==4?2:1)
w11_qsa_k(const __nv_bfloat16* __restrict__ q,
          const __nv_fp8_e4m3* __restrict__ kcache,
          const __nv_fp8_e4m3* __restrict__ vcache,
          const __nv_bfloat16* __restrict__ gate,
          const int* __restrict__ groups,const int* __restrict__ lengths,
          __nv_fp8_e4m3* __restrict__ fp8_out, __nv_bfloat16* __restrict__ bf16_out,
          const int* __restrict__ pos,int M,float inv_ins_o,int HQ,int HKV,bool strided,int first_block=0) {
    static_assert((U==1 || U==2) && (U*H==4 || U*H==8));
    static_assert(Q4Plan::QSA_GROUP_BUDGET==512);
    static_assert(!HALF || H*U==4);
    constexpr int NT=(HALF?64:32)*U*H;
    constexpr bool single=U==2 && H==2;
    int t=threadIdx.x, w=t>>5, lane=t&31, g=lane>>2, l=lane&3;
    // Mode 2 normally launches z=2 shards of the full grid. With z=1,
    // each pair of consecutive CTAs reads exactly the same selected KV rows.
    const bool paired = U==1 && H==4 && !HALF && gridDim.z==1;
    int b0=paired ? int(blockIdx.x>>1) : int(blockIdx.x*U), kv=blockIdx.y;
    if constexpr (U==1 && H==4 && !HALF) b0+=first_block;
    // The odd final Block-16 leaves the second set of warps inactive.
    // They still participate in staging and CTA barriers.
    if (16*b0>=M) return;
    int b=w/(HALF?2*H:H), h=kv*8+(paired ? int(blockIdx.x&1) : int(blockIdx.z))*H+(w%H);
    int start=(b0+b)*16+(HALF?8*(w/H%2):0), base=*pos;
    int count0=0,count1=0,my_count=0,my_pairs=0,np=0;
    #pragma unroll
    for(int j=0;j<U;++j) {
        int a=16*(b0+j);
        int n=a<M?lengths[b0+j]:0;
        if (j) count1=n; else count0=n;
        int npj=a<M?((n+3)/4+((base&3)+min(M-a,16)+15)/16+1)/2:0;
        np=max(np,npj);
        if(j==b) {my_count=n; my_pairs=npj;}
    }
    // 20 position bits, 3 valid-count bits, 4 ring index bits, 2 consumer bits.
    // Invalid groups must be zero-filled. Give those slots distinct sort keys.
    __shared__ unsigned map[65][U][8];
    #pragma unroll
    // Pad the last K32 pair to a whole warp for the two-list shuffle.
    for(int i=t;i<66*U*8;i+=NT) {
        int p=i/(U*8), j=i/8%U, r=i&7, rank=p*8+r;
        int a=16*(b0+j), c=j?count1:count0, off=rank-(c+3)/4*4;
        int row=((base+a)&~3)+4*off;
        int n=(off>=0 && a<M) ? max(0,min(4,base+min(a+16,M)-row)):0;
        if(a<M && rank<c) { row=4*groups[(b0+j)*512+rank]; n=4; }
        int slot=r,mask=1;
        if constexpr(U==2) {
            unsigned key=n ? unsigned(row*8+n) : (a<M && off<0?unsigned(((base+a)&~3)*8-4+off):0x1000000u+(i&15));
            int lower=0,eq=0;
            #pragma unroll
            for(int k=0;k<8;++k) {
                unsigned other=__shfl_sync(0xffffffff,key,(1-j)*8+k,16);
                lower+=other<key;
                eq|=other==key;
            }
            int duplicates=(__ballot_sync(0xffffffff,eq)>>((lane&16)+8))&255;
            int preceding=(1<<(j?r:lower))-1;
            slot=r+lower-__popc(duplicates&preceding);
            mask=eq?3:(1<<j);
        }
        if(p<65) map[p][j][r]=(n?unsigned(row):0u)|(n<<20)|(slot<<24)|(mask<<28);
    }
    __syncthreads();
    extern __shared__ uint4 w11_smem[];
    constexpr int PAGE=U*32*16;
    auto stage=[&](int p){
        #pragma unroll
        for(int i=t;i<U*512;i+=NT) {
            int j=i>>9, k=(i>>6)&7, r=(i>>4)&3, c=i&15;
            unsigned x=map[p][j][k];
            if(U==1 || j==0 || (x>>28)!=3) {
                bool valid=r<int((x>>20)&7);
                int row=valid?int(x&0xfffff)+r:0;
                int dst=((single?0:(p&1))*2*PAGE)+(((x>>24)&15)*4+r)*16+(c^((((x>>24)&1)*4)+r));
                int src=(row*HKV+kv)*16+c;
                eng_cp_async_cg_16(w11_smem+dst,reinterpret_cast<const uint4*>(kcache)+src,valid);
                eng_cp_async_cg_16(w11_smem+PAGE+dst,reinterpret_cast<const uint4*>(vcache)+src,valid);
            }
        }
        eng_cp_async_commit();
    };
    stage(0);
    constexpr int QF=HALF?2:4;
    uint32_t qr[8][QF];
    float qs[2];
    constexpr int QSL=HALF?(U==1?5:4):(single?5:U==2?7:2);
    auto shared_q=reinterpret_cast<unsigned (*)[QSL][QF][32]>(w11_smem+PAGE*(single?2:4));
    if constexpr (PACKED) {
        static_assert(U==1 && H==4 && !HALF);
        #pragma unroll
        for(int u=0;u<2;++u) {
            const int qh=(b0*16+h)*16+8*u+g;
            qs[u]=reinterpret_cast<const float*>(q)[M*1024+qh];
            const auto* ptr=reinterpret_cast<const uint32_t*>(q)+qh*64+l;
            #pragma unroll
            for(int k=0;k<16;++k) {
                const uint32_t bits=ptr[4*k];
                if (k<2*QSL) shared_q[w][k/2][(k&1)*2+u][lane]=bits;
                else qr[k/2][(k&1)*2+u]=bits;
            }
        }
    } else {
        #pragma unroll
        for(int u=0;u<QF/2;++u) {
            int row=start+8*u+g;
            auto ptr=q+((min(row,M-1)*HQ+h)*256+l*4);
            float mx=0;
            #pragma unroll
            for(int k=0;k<16;++k) {
                uint2 raw=*reinterpret_cast<const uint2*>(ptr+16*k);
                const auto val=reinterpret_cast<const __nv_bfloat162*>(&raw);
                float2 a=__bfloat1622float2(val[0]), c=__bfloat1622float2(val[1]);
                mx=fmaxf(mx,fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(c.x),fabsf(c.y))));
            }
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
            float inv=mx>1.e-12f?256.f/mx:0.f;
            qs[u]=mx>1.e-12f?(mx*(1.f/256.f))*((1.f/16.f)*1.4426950408889634f):0.f;
            #pragma unroll
            for(int k=0;k<16;++k) {
                uint2 raw=*reinterpret_cast<const uint2*>(ptr+16*k);
                const auto val=reinterpret_cast<const __nv_bfloat162*>(&raw);
                float2 a=__bfloat1622float2(val[0]), c=__bfloat1622float2(val[1]);
                uint32_t packed=w11_qsa_fp8x2(a.x*inv,a.y*inv)|(w11_qsa_fp8x2(c.x*inv,c.y*inv)<<16);
                if (k<2*QSL) shared_q[w][k/2][(k&1)*(QF/2)+u][lane]=packed;
                else qr[k/2][(k&1)*(QF/2)+u]=packed;
            }
        }
    }
    // HALF gives each warp eight queries, cuts the live FP32 result to
    // 64 registers and uses one 16x16 packed transpose for the FP8 P operand.
    __shared__ alignas(16) unsigned short p8[H*U*2][16][8];
    if constexpr(HALF) {
        qs[1]=__shfl_sync(0xffffffff,qs[0],(2*l+1)*4);
        qs[0]=__shfl_sync(0xffffffff,qs[0],2*l*4);
    }
    float rm[2]={-1e30f,-1e30f},rl[2]={},o[HALF?16:32][4]={};
    #pragma unroll 1
    for(int p=0;p<np;++p) {
        if constexpr(single) {
            if (p) {
                __syncthreads();
                stage(p);
            }
        }
        eng_cp_async_wait<0>();
        __syncthreads();
        if(!single && p+1<np) stage(p+1);
        if(p>=my_pairs) continue;
        int c=my_count;
        bool full=8*p+4>=c || (!p && c && (map[0][b][0]&0xfffff)<16);
        int page=(single?0:(p&1))*2*PAGE;
        auto offset=[&](int i) {
            int slot=i/4;
            if constexpr(U==2) slot=(map[p][b][i/4]>>24)&15;
            return page+(slot*4+i%4)*16;
        };
        if constexpr(HALF) {
            float s[2][4]={};
            #pragma unroll
            for(int j=0;j<2;++j) {
                int i=16*j+(lane&15), at=offset(i);
                #pragma unroll
                for(int k=0;k<8;++k) {
                    unsigned a0,a1,a2,a3,qa[2];
                    #pragma unroll
                    for(int d=0;d<2;++d) qa[d]=(k<QSL)?shared_q[w][k][d][lane]:qr[k][d];
                    if ((k&3)==0) __syncwarp();
                    eng_ldmatrix_x4(a0,a1,a2,a3,w11_smem+at+((k*2+lane/16)^((at>>4)&7)));
                    eng_mma_m16n8k32_f32_e4m3(s[j][0],s[j][1],s[j][2],s[j][3],
                        a0,a1,a2,a3,qa[0],qa[1]);
                }
            }
            #pragma unroll
            for(int j=0;j<2;++j) {
                #pragma unroll
                for(int k=0;k<4;++k) s[j][k]*=qs[k&1];
            }
            if(8*p+7>=c) {
                #pragma unroll
                for(int j=0;j<2;++j) {
                    #pragma unroll
                    for(int k=0;k<4;++k) {
                        int z=32*p+16*j+g+(k/2)*8;
                        int local=z-((c+3)/4)*16;
                        if(z>=4*c && (local<0 || local>(base&3)+8*(w/H%2)+2*l+(k&1))) s[j][k]=-1.e20f;
                    }
                }
            }
            float gain[2],alpha[2];
            #pragma unroll
            for(int u=0;u<2;++u) {
                float m=fmaxf(fmaxf(s[0][u],s[0][u+2]),fmaxf(s[1][u],s[1][u+2]));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,4));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,8));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,16));
                float next=fmaxf(m,rm[u]);
                float ref=full?next:m;
                float rho=full?1.f:eng_exp2f(ref-next);
                alpha[u]=(rm[u]>-1e19f && next>rm[u])?eng_exp2f(rm[u]-next):1.f;
                gain[u]=rho*(1.f/448.f);
                float sum=0.f;
                #pragma unroll
                for(int j=0;j<2;++j) {
                    #pragma unroll
                    for(int k=0;k<2;++k) {
                        float v=eng_exp2f(s[j][2*k+u]-ref);
                        sum+=v;
                        s[j][2*k+u]=v;
                    }
                }
                sum+=__shfl_xor_sync(0xffffffff,sum,4);
                sum+=__shfl_xor_sync(0xffffffff,sum,8);
                sum+=__shfl_xor_sync(0xffffffff,sum,16);
                rl[u]=rl[u]*alpha[u]+sum*rho;
                rm[u]=next;
            }
            if(alpha[0]!=1.f || alpha[1]!=1.f) {
                #pragma unroll
                for(int d=0;d<16;++d) {
                    #pragma unroll
                    for(int k=0;k<4;++k) o[d][k]*=alpha[k&1];
                }
            }
            int v0=PAGE+offset(lane);
            auto vload=[&](int d,unsigned& a,unsigned& b,unsigned& c,unsigned& e) {
                asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a),"=r"(b),"=r"(c),"=r"(e)
                    : "r"(unsigned(__cvta_generic_to_shared(w11_smem+v0+(d^((v0>>4)&7))))):"memory");
            };
            if(!full) {
                #pragma unroll
                for(int j=0;j<2;++j) {
                    p8[w][g][l+4*j]=w11_qsa_fp8x2(s[j][0]*448.f,s[j][1]*448.f);
                    p8[w][g+8][l+4*j]=w11_qsa_fp8x2(s[j][2]*448.f,s[j][3]*448.f);
                }
                __syncwarp();
                unsigned x,y;
                asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0,%1}, [%2];"
                    : "=r"(x),"=r"(y)
                    : "r"(unsigned(__cvta_generic_to_shared(p8[w][lane&15]))):"memory");
                #pragma unroll
                for(int i=0;i<16;++i) {
                    unsigned a,b,c,e;
                    if ((i&3)==0) __syncwarp();
                    vload(i,a,b,c,e);
                    float y0=0,y1=0,y2=0,y3=0;
                    eng_mma_m16n8k32_f32_e4m3(y0,y1,y2,y3,a,b,c,e,x,y);
                    o[i][0]=fmaf(y0,gain[0],o[i][0]);
                    o[i][1]=fmaf(y1,gain[1],o[i][1]);
                    o[i][2]=fmaf(y2,gain[0],o[i][2]);
                    o[i][3]=fmaf(y3,gain[1],o[i][3]);
                }
            } else {
                #pragma unroll 1
                for(int j=0;j<2;++j) {
                    auto ph=reinterpret_cast<uint32_t (*)[4]>(p8[w]);
                    ph[g][l]=j?w11_qsa_half2(s[1][0],s[1][1]):w11_qsa_half2(s[0][0],s[0][1]);
                    ph[g+8][l]=j?w11_qsa_half2(s[1][2],s[1][3]):w11_qsa_half2(s[0][2],s[0][3]);
                    __syncwarp();
                    uint32_t b0,b1;
                    eng_ldmatrix_x2_trans(b0,b1,ph[lane&15]);
                    #pragma unroll
                    for(int i=0;i<16;++i) {
                        if ((i&1)==0) __syncwarp();
                        unsigned a,b,c,e;
                        vload(i,a,b,c,e);
                        unsigned x=j?c:a, y=j?e:b;
                        __half2 hx[2],hy[2];
                        unsigned perm=(l&1)?0x7632:0x5410;
                        unsigned ax=__shfl_sync(0xffffffff,x,l>>1,4);
                        unsigned bx=__shfl_sync(0xffffffff,x,(l>>1)+2,4);
                        eng_unpack4_fp8_h2_hw(__byte_perm(ax,bx,perm),hx);
                        unsigned ay=__shfl_sync(0xffffffff,y,l>>1,4);
                        unsigned by=__shfl_sync(0xffffffff,y,(l>>1)+2,4);
                        eng_unpack4_fp8_h2_hw(__byte_perm(ay,by,perm),hy);
                        eng_mma_m16n8k16_f32_f16(o[i][0],o[i][1],o[i][2],o[i][3],
                            w11_hbits(hx[0]),w11_hbits(hy[0]),w11_hbits(hx[1]),w11_hbits(hy[1]),b0,b1);
                    }
                    __syncwarp();
                }
            }
            __syncwarp();
        } else {
            float s[4][4]={};
            #pragma unroll
            for(int j=0;j<2;++j) {
                int i=16*j+(lane&15), at=offset(i);
                #pragma unroll
                for(int k=0;k<8;++k) {
                    unsigned a0,a1,a2,a3,qa[4];
                    #pragma unroll
                    for(int d=0;d<4;++d) qa[d]=(k<QSL)?shared_q[w][k][d][lane]:qr[k][d];
                    if ((k&3)==0) __syncwarp();
                    eng_ldmatrix_x4(a0,a1,a2,a3,w11_smem+at+((k*2+lane/16)^((at>>4)&7)));
                    eng_mma_m16n8k32_f32_e4m3(s[j*2][0],s[j*2][1],s[j*2][2],s[j*2][3],
                        qa[0],qa[1],qa[2],qa[3],a0,a2);
                    eng_mma_m16n8k32_f32_e4m3(s[j*2+1][0],s[j*2+1][1],s[j*2+1][2],s[j*2+1][3],
                        qa[0],qa[1],qa[2],qa[3],a1,a3);
                }
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                #pragma unroll
                for(int k=0;k<4;++k) s[j][k]*=qs[k/2];
            }
            if(8*p+7>=c) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    #pragma unroll
                    for(int k=0;k<4;++k) {
                        int z=32*p+8*j+2*l+(k&1);
                        int local=z-((c+3)/4)*16;
                        if(z>=4*c && (local<0 || local>(base&3)+g+8*(k/2))) s[j][k]=-1.e20f;
                    }
                }
            }
            float gain[2],alpha[2];
            #pragma unroll
            for(int u=0;u<2;++u) {
                float m=-1e30f;
                #pragma unroll
                for(int j=0;j<4;++j) m=fmaxf(m,fmaxf(s[j][2*u],s[j][2*u+1]));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
                float next=fmaxf(m,rm[u]);
                float ref=full?next:m;
                float rho=full?1.f:eng_exp2f(ref-next);
                alpha[u]=(rm[u]>-1e19f && next>rm[u])?eng_exp2f(rm[u]-next):1.f;
                gain[u]=rho*(1.f/448.f);
                float a[2]={};
                #pragma unroll
                for(int j=0;j<4;++j) {
                    #pragma unroll
                    for(int k=0;k<2;++k) {
                        float v=eng_exp2f(s[j][2*u+k]-ref);
                        a[k]+=v;
                        s[j][2*u+k]=v;
                    }
                }
                float sum=a[0]+a[1];
                sum+=__shfl_xor_sync(0xffffffff,sum,1);
                sum+=__shfl_xor_sync(0xffffffff,sum,2);
                rl[u]=rl[u]*alpha[u]+sum*rho;
                rm[u]=next;
            }
            if(alpha[0]!=1.f || alpha[1]!=1.f) {
                #pragma unroll
                for(int d=0;d<32;++d) {
                    #pragma unroll
                    for(int k=0;k<4;++k) o[d][k]*=alpha[k/2];
                }
            }
            int v0=PAGE+offset(lane);
            auto vload=[&](int d,unsigned& a,unsigned& b,unsigned& c,unsigned& e) {
                asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a),"=r"(b),"=r"(c),"=r"(e)
                    : "r"(unsigned(__cvta_generic_to_shared(w11_smem+v0+(d^((v0>>4)&7))))):"memory");
            };
            if(!full) {
                uint32_t pr[4];
                #pragma unroll
                for(int j=0;j<2;++j) {
                    #pragma unroll
                    for(int u=0;u<2;++u) {
                        uint32_t a=w11_qsa_fp8x2(s[2*j][2*u]*448.f,s[2*j][2*u+1]*448.f);
                        uint32_t y=w11_qsa_fp8x2(s[2*j+1][2*u]*448.f,s[2*j+1][2*u+1]*448.f);
                        uint32_t pair=a|(y<<16);
                        uint32_t lo=__shfl_sync(0xffffffff,pair,(l&1)*2,4);
                        uint32_t hi=__shfl_sync(0xffffffff,pair,(l&1)*2+1,4);
                        pr[2*j+u]=__byte_perm(lo,hi,l<2?0x5410:0x7632);
                    }
                }
                #pragma unroll
                for(int i=0;i<16;++i) {
                    unsigned a,b,c,e;
                    if ((i&3)==0) __syncwarp();
                    vload(i,a,b,c,e);
                    #pragma unroll
                    for(int j=0;j<2;++j) {
                        int d=2*i+j;
                        float y0=0,y1=0,y2=0,y3=0;
                        eng_mma_m16n8k32_f32_e4m3(y0,y1,y2,y3,pr[0],pr[1],pr[2],pr[3],j?b:a,j?e:c);
                        o[d][0]=fmaf(y0,gain[0],o[d][0]);
                        o[d][1]=fmaf(y1,gain[0],o[d][1]);
                        o[d][2]=fmaf(y2,gain[1],o[d][2]);
                        o[d][3]=fmaf(y3,gain[1],o[d][3]);
                    }
                }
            } else {
                unsigned ph[4][2];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    ph[j][0]=w11_qsa_half2(s[j][0],s[j][1]);
                    ph[j][1]=w11_qsa_half2(s[j][2],s[j][3]);
                }
                #pragma unroll 1
                for(int j=0;j<2;++j) {
                    unsigned pa=j?ph[2][0]:ph[0][0],pb=j?ph[2][1]:ph[0][1];
                    unsigned pc=j?ph[3][0]:ph[1][0],pd=j?ph[3][1]:ph[1][1];
                    #pragma unroll
                    for(int i=0;i<16;++i) {
                        unsigned a,b,c,e;
                        if ((i&3)==0) __syncwarp();
                        vload(i,a,b,c,e);
                        #pragma unroll
                        for(int x=0;x<2;++x) {
                            int d=2*i+x;
                            unsigned z=j?(x?e:c):(x?b:a);
                            unsigned lo=__shfl_sync(0xffffffff,z,l>>1,4);
                            unsigned hi=__shfl_sync(0xffffffff,z,(l>>1)+2,4);
                            __half2 hv[2];
                            eng_unpack4_fp8_h2_hw(__byte_perm(lo,hi,(l&1)?0x7632:0x5410),hv);
                            eng_mma_m16n8k16_f32_f16(o[d][0],o[d][1],o[d][2],o[d][3],
                                pa,pb,pc,pd,
                                w11_hbits(hv[0]),w11_hbits(hv[1]));
                        }
                    }
                }
            }
        }
    }
    if constexpr(HALF) {
        __syncthreads();
        float* line=reinterpret_cast<float*>(w11_smem)+w*256;
        for(int u=0;u<8 && start+u<M;++u) {
            if(l==u/2) {
                float inv=1.f/(rl[u&1]+1.e-12f);
                #pragma unroll
                for(int i=0;i<16;++i){
                    line[16*i+g]=(u&1?o[i][1]:o[i][0])*inv;
                    line[16*i+g+8]=(u&1?o[i][3]:o[i][2])*inv;
                }
            }
            __syncwarp();
            int row=start+u;
            int out=(row*HQ+h)*256+lane*8;
            int gate_off=strided?row*(HQ*512+HKV*512)+h*512+256+8*lane:out;
            #pragma unroll
            for(int i=0;i<4;++i) {
                float2 gg;
                if constexpr (GATE_FP8) {
                    gg = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(gate)+gate_off+2*i));
                } else {
                    gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate+gate_off+2*i));
                }
                __nv_bfloat162 result=__floats2bfloat162_rn(line[lane*8+i*2]*eng_sigmoid(gg.x),
                                                            line[lane*8+i*2+1]*eng_sigmoid(gg.y));
                if(bf16_out) *reinterpret_cast<__nv_bfloat162*>(bf16_out+out+2*i)=result;
                if(fp8_out) {
                    float2 f=__bfloat1622float2(result);
                    *reinterpret_cast<uint16_t*>(fp8_out+out+2*i)=w11_qsa_fp8x2(f.x*inv_ins_o,f.y*inv_ins_o);
                }
            }
            __syncwarp();
        }
    } else {
        #pragma unroll
        for(int u=0;u<2;++u) {
            int row=start+8*u+g;
            if(row<M) {
                float inv=1.f/(rl[u]+1.e-12f);
                int out=(row*HQ+h)*256+2*l;
                int gate_off=strided?row*(HQ*512+HKV*512)+h*512+256+2*l:out;
                #pragma unroll
                for(int i=0;i<32;++i) {
                    float2 gg;
                    if constexpr (GATE_FP8) {
                        gg = eng_decode_fp8x2_f2(*reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(gate)+gate_off+8*i));
                    } else {
                        gg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate+gate_off+8*i));
                    }
                    __nv_bfloat162 result=__floats2bfloat162_rn(o[i][2*u]*inv*eng_sigmoid(gg.x),
                                                                o[i][2*u+1]*inv*eng_sigmoid(gg.y));
                    if(bf16_out) *reinterpret_cast<__nv_bfloat162*>(bf16_out+out+8*i)=result;
                    if(fp8_out) {
                        float2 f=__bfloat1622float2(result);
                        *reinterpret_cast<uint16_t*>(fp8_out+out+8*i)=w11_qsa_fp8x2(f.x*inv_ins_o,f.y*inv_ins_o);
                    }
                }
            }
        }
    }
}

template<bool DIRECT_POOLED = false, bool FP8_PV = false, bool SPLIT_PV = false>
__global__ void __launch_bounds__(256, 1)
w10_qsa_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 8192]
    const uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192]
    const int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2, bool gate_strided = false
) {
    static_assert(DIRECT_POOLED && FP8_PV && SPLIT_PV);
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y; // 0..HKV-1
    const int t0_b = blk * 16;
    const int mt_b = min(16, M - t0_b);
    if (mt_b <= 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h = kv_h * 8 + wid;
    const int pos_base = *d_pos_base;
    const int pb_blk   = pos_base + t0_b;
    const int g0_blk   = pb_blk >> 2;
    const int loc_p0   = g0_blk * 4;
    const int loc_end  = pb_blk + mt_b;
    const int U        = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_loc_tiles = ((loc_end - loc_p0) + 15) >> 4; // 1 when pos_base%4==0, else 1..2
    const int n_tot_tiles = n_u_tiles + n_loc_tiles;

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * (DIRECT_POOLED ? Q4Plan::QSA_GROUP_BUDGET : 8192);
    const uint16_t* um = DIRECT_POOLED ? nullptr : (pf_umasks + static_cast<int64_t>(blk) * 8192);

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4   s_K_fp8[4][16][16]; //  16,384 B (XOR-swizzled FP8 K, 0 unpack!)
    __shared__ alignas(16) uint4   s_raw[4][16][16];   //  16,384 B (double-buffered raw V, reused in epilogue!)
    __shared__ alignas(16) uint4   s_KV[16][32];       //  8,192 B (FP16 V)
    __shared__ alignas(16) __half2 s_P[16][16][4];     //  4,096 B
    __shared__ alignas(16) float   s_ML[16][4][4];     //  1,024 B
    __shared__ alignas(16) float   s_Qsc[16][8];       //    512 B
    __shared__ alignas(16) int32_t s_ug[512];          //  2,048 B (eliminates 258 global pointer-chase stalls/CTA!)
    static_assert(Q4Plan::QSA_GROUP_BUDGET <= 512);         //  1,024 B
    __shared__ alignas(16) int s_sink[64];
    // A pair of remote tiles must use FP16 for P x V if any selected
    // group contains sink tokens. Compute that decision just once per CTA.
    #pragma unroll
    for (int i=tid; i<512; i+=256) {
        const int group = i < U ? ug[i] : 4;
        if (i < U) s_ug[i] = group;
        const unsigned sinks = __ballot_sync(0xffffffffu, group < 4);
        if (!(lane & 7)) s_sink[i/8] = (sinks >> lane) & 255;
    }
    // One warp per head. Both halves keep independent online softmax
    // state and accumulator registers while sharing the cache requests.
    float rm0[2]={-1e30f,-1e30f}, rm1[2]={-1e30f,-1e30f}, rl0[2]={}, rl1[2]={};
    float o0[2][16]={}, o1[2][16]={}, o2[2][16]={}, o3[2][16]={};
    extern __shared__ uint32_t w10_q_sh[][8][2][32];
    #pragma unroll
    for (int j=0;j<2;++j) {
    const int t0=t0_b+8*j, mt=min(8,M-t0);
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    float q_amax = 0.0f;
    if (qp) {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 1));
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 2));
    const float q_inv_sc = (q_amax > 1e-12f) ? (256.0f / q_amax) : 0.0f;
    if (t4 == 0) {
        s_Qsc[wid+8*j][gid] = (q_amax > 1e-12f) ? ((q_amax * (1.0f / 256.0f)) * SCALE_LOG2) : 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            __nv_fp8_e4m3* plo = reinterpret_cast<__nv_fp8_e4m3*>(&b_lo);
            __nv_fp8_e4m3* phi = reinterpret_cast<__nv_fp8_e4m3*>(&b_hi);
            plo[0] = eng_f32_to_fp8_clamp(f0.x * q_inv_sc); plo[1] = eng_f32_to_fp8_clamp(f0.y * q_inv_sc);
            plo[2] = eng_f32_to_fp8_clamp(f1.x * q_inv_sc); plo[3] = eng_f32_to_fp8_clamp(f1.y * q_inv_sc);
            phi[0] = eng_f32_to_fp8_clamp(f2.x * q_inv_sc); phi[1] = eng_f32_to_fp8_clamp(f2.y * q_inv_sc);
            phi[2] = eng_f32_to_fp8_clamp(f3.x * q_inv_sc); phi[3] = eng_f32_to_fp8_clamp(f3.y * q_inv_sc);
        }
        w10_q_sh[wid+8*j][kt][0][lane] = b_lo;
        w10_q_sh[wid+8*j][kt][1][lane] = b_hi;
    }
    }
    __syncthreads();
    // A full row is 16 lanes. One issuer per 16 B of K and V.
    // The same physical address selects both. Invalid groups, including
    // an absent high tile, are explicitly zero-filled for both operands.
    auto stage_pair = [&](int pair){
        #pragma unroll
        for(int high=0;high<2;high++) {
        const int tile = 2*pair + high;
        const int page = 2*(pair&1) + high;
        const int r = (tid>>4)&15, c = tid&15;
        const int idx = 4*tile + (r>>2);
        const int pos = loc_p0+16*(tile-n_u_tiles)+r;
        const bool valid = tile<n_u_tiles ? idx<U : pos<loc_end;
        const int row = valid ? (tile<n_u_tiles ? 4*s_ug[idx]+(r&3) : pos) : 0;
        const int64_t off = (int64_t(row)*HKV + kv_h)*16+c;
        eng_cp_async_cg_16(&s_K_fp8[page][r][c^(r&7)],
                          reinterpret_cast<const uint4*>(k_cache)+off,valid);
        eng_cp_async_cg_16(&s_raw[page][r][c ^ (r&7)],
                          reinterpret_cast<const uint4*>(v_cache)+off,valid);
        }
        eng_cp_async_commit();
    };

    auto unpack_V_512 = [&](int slot) {
        #pragma unroll
        for (int r=wid; r<16; r+=8) {
        const int c32 = tid & 31;
        const uint2 raw2 = reinterpret_cast<const uint2*>(s_raw[slot][r])[c32 ^ ((r&7)*2)];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw2.x, &hv[0]);
        eng_unpack4_fp8_h2_hw(raw2.y, &hv[2]);
        s_KV[r][c32 ^ (r & 7)] = *reinterpret_cast<const uint4*>(&hv[0]);
        }
    };

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;


    {
        // Native FP8 P x V (e4m3 x e4m3 m16n8k32): process 32 keys per online-softmax step.
        const int n_pairs = (n_tot_tiles + 1) >> 1;
        stage_pair(0);
        const int xb_r = lane & 7;
        const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
        auto fp8_pack = [](float w) -> uint8_t {
            __nv_fp8_e4m3 p = eng_f32_to_fp8_clamp(448.0f * w);
            return *reinterpret_cast<const uint8_t*>(&p);
        };
        #pragma unroll 1
        for (int p = 0; p < n_pairs; ++p) {
            const int tA = 2 * p, tB = tA + 1;
            const bool hasB = (tB < n_tot_tiles);
            eng_cp_async_wait<0>();
            __syncthreads();
            const int page = 2*(p&1);
            if (p+1 < n_pairs) stage_pair(p+1);
            // Decisions must be CTA uniform. Group ids are physical 4-key groups.
            // Protect a whole k32 pair if any of its keys are local or in [0,16).
            const bool full = tB >= n_u_tiles || s_sink[p];
            float gain0[2], gain1[2];
            __half2 second0[2], second1[2];
            #pragma unroll
            for(int j=0;j<2;++j) {
                const int q_sh=8*j, mt=min(8,mt_b-q_sh);
                const float qsc0=s_Qsc[wid+8*j][2*t4], qsc1=s_Qsc[wid+8*j][2*t4+1];
        auto qk_tile = [&](int tk, int slot, float& s0, float& s1, float& s2, float& s3,
                           bool& ok0_lo, bool& ok1_lo, bool& ok0_hi, bool& ok1_hi) {
            s0 = s1 = s2 = s3 = 0.0f;
            #pragma unroll 4
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K_fp8[slot][ld_r][(kt * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, w10_q_sh[wid+8*j][kt][0][lane], w10_q_sh[wid+8*j][kt][1][lane]);
            }
            s0 *= qsc0; s2 *= qsc0;
            s1 *= qsc1; s3 *= qsc1;
            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            if (tk < n_u_tiles) {
                const int u_lo = tk * 4 + (gid >> 2);
                const int u_hi = tk * 4 + 2 + (gid >> 2);
                ok0_lo = q0 < mt && u_lo < U;
                ok1_lo = q1 < mt && u_lo < U;
                ok0_hi = q0 < mt && u_hi < U;
                ok1_hi = q1 < mt && u_hi < U;
            } else {
                const int loc_base = loc_p0 + (tk - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    return qi_loc < mt && p <= pb_blk + qi_blk;
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
            }
            if (!ok0_lo) s0 = -1e20f;
            if (!ok1_lo) s1 = -1e20f;
            if (!ok0_hi) s2 = -1e20f;
            if (!ok1_hi) s3 = -1e20f;
        };
            if (mt > 0) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                bool okA0, okA1, okA2, okA3, okB0 = false, okB1 = false, okB2 = false, okB3 = false;
                qk_tile(tA, page, a0, a1, a2, a3, okA0, okA1, okA2, okA3);
                __syncwarp();
                if (hasB) qk_tile(tB, page+1, b0, b1, b2, b3, okB0, okB1, okB2, okB3);
                else { b0 = b1 = b2 = b3 = -1e20f; }
                float mt0 = fmaxf(fmaxf(a0, a2), fmaxf(b0, b2));
                float mt1 = fmaxf(fmaxf(a1, a3), fmaxf(b1, b3));
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                float m_i0 = rm0[j], l_i0 = rl0[j];
                float m_i1 = rm1[j], l_i1 = rl1[j];
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
                const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref0 = (SPLIT_PV && !full) ? mt0 : m_new0;
                const float rho0 = (SPLIT_PV && !full && v0) ? eng_exp2f(ref0 - m_new0) : 1.f;
                gain0[j] = rho0 * (1.f / 448.f);
                const float pa0 = (v0 && okA0) ? eng_exp2f(a0 - ref0) : 0.0f;
                const float pa2 = (v0 && okA2) ? eng_exp2f(a2 - ref0) : 0.0f;
                const float pb0 = (v0 && hasB && okB0) ? eng_exp2f(b0 - ref0) : 0.0f;
                const float pb2 = (v0 && hasB && okB2) ? eng_exp2f(b2 - ref0) : 0.0f;
                float lt0 = pa0 + pa2 + pb0 + pb2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0 = l_i0 * alpha0 + lt0 * rho0; m_i0 = m_new0; }
                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
                const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref1 = (SPLIT_PV && !full) ? mt1 : m_new1;
                const float rho1 = (SPLIT_PV && !full && v1) ? eng_exp2f(ref1 - m_new1) : 1.f;
                gain1[j] = rho1 * (1.f / 448.f);
                const float pa1 = (v1 && okA1) ? eng_exp2f(a1 - ref1) : 0.0f;
                const float pa3 = (v1 && okA3) ? eng_exp2f(a3 - ref1) : 0.0f;
                const float pb1 = (v1 && hasB && okB1) ? eng_exp2f(b1 - ref1) : 0.0f;
                const float pb3 = (v1 && hasB && okB3) ? eng_exp2f(b3 - ref1) : 0.0f;
                float lt1 = pa1 + pa3 + pb1 + pb3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1 = l_i1 * alpha1 + lt1 * rho1; m_i1 = m_new1; }
                rm0[j] = m_i0; rl0[j] = l_i0; rm1[j] = m_i1; rl1[j] = l_i1;
                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[j][d] *= alpha0; o2[j][d] *= alpha0;
                        o1[j][d] *= alpha1; o3[j][d] *= alpha1;
                    }
                }
                if (full) {
                    s_P[wid+8*j][gid][t4] = __floats2half2_rn(pa0, pa1);
                    s_P[wid+8*j][gid + 8][t4] = __floats2half2_rn(pa2, pa3);
                    second0[j] = __floats2half2_rn(pb0, pb1);
                    second1[j] = __floats2half2_rn(pb2, pb3);
                } else {
                    uint8_t* p8w = reinterpret_cast<uint8_t*>(&s_P[wid+8*j][0][0]);
                    const int q0 = t4 * 2, q1 = q0 + 1;
                    const int kA = gid, kB = 16 + gid;
                    auto p8put = [&](int q, int key, uint8_t v) {
                        const int sw = (key >> 4) ^ ((q >> 2) & 1);
                        p8w[q * 32 + sw * 16 + (key & 15)] = v;
                    };
                    p8put(q0, kA, fp8_pack(pa0));
                    p8put(q1, kA, fp8_pack(pa1));
                    p8put(q0, kA + 8, fp8_pack(pa2));
                    p8put(q1, kA + 8, fp8_pack(pa3));
                    { // initialize all columns, including an absent second tile
                        p8put(q0, kB, fp8_pack(pb0));
                        p8put(q1, kB, fp8_pack(pb1));
                        p8put(q0, kB + 8, fp8_pack(pb2));
                        p8put(q1, kB + 8, fp8_pack(pb3));
                    }
                }
            }
            }
            __syncwarp();
            if (full) {
                #pragma unroll 1
                for (int slot = 0; slot < (hasB ? 2 : 1); ++slot) {
                    if (slot) {
                        #pragma unroll
                        for(int j=0;j<2;++j) if (mt_b>8*j) {
                            s_P[wid+8*j][gid][t4] = second0[j];
                            s_P[wid+8*j][gid+8][t4] = second1[j];
                        }
                    }
                    unpack_V_512(page+slot);
                    __syncthreads();
                    uint32_t b0[2],b1[2];
                    #pragma unroll
                    for (int j=0;j<2;++j) if (mt_b>8*j)
                        eng_ldmatrix_x2_trans(b0[j],b1[j], &s_P[wid+8*j][lane&15][0]);
                    #pragma unroll
                    for (int d=0;d<16;++d) {
                        uint32_t a0,a1,a2,a3;
                        if (!(d&1)) __syncwarp();
                        eng_ldmatrix_x4_trans(a0,a1,a2,a3, &s_KV[tv_r][(2*d+tv_hi)^(tv_r&7)]);
                        #pragma unroll
                        for (int j=0;j<2;++j) if (mt_b>8*j)
                            eng_mma_m16n8k16_f32_f16(o0[j][d],o1[j][d],o2[j][d],o3[j][d],a0,a1,a2,a3,b0[j],b1[j]);
                    }
                    __syncthreads();
                }
            } else {
                uint32_t pb0r[2],pb1r[2];
                #pragma unroll
                for(int j=0;j<2;++j) if (mt_b>8*j) {
                    const uint4* pbase=reinterpret_cast<const uint4*>(&s_P[wid+8*j][0][0]);
                    eng_ldmatrix_x2(pb0r[j],pb1r[j],&pbase[xb_r*2+xb_c]);
                }
                #pragma unroll
                for (int d=0;d<16;++d) {
                    uint32_t av0,av1,av2,av3;
                    if (!(d&1)) __syncwarp();
                    const auto src=&s_raw[page+ld_hi][ld_r][d^(ld_r&7)];
                    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(av0),"=r"(av1),"=r"(av2),"=r"(av3)
                        : "r"(unsigned(__cvta_generic_to_shared(src))) : "memory");
                    #pragma unroll
                    for(int j=0;j<2;++j) if (mt_b>8*j) {
                        float y0=0.f,y1=0.f,y2=0.f,y3=0.f;
                        eng_mma_m16n8k32_f32_e4m3(y0,y1,y2,y3,av0,av1,av2,av3,pb0r[j],pb1r[j]);
                        o0[j][d]=fmaf(y0,gain0[j],o0[j][d]);
                        o1[j][d]=fmaf(y1,gain1[j],o1[j][d]);
                        o2[j][d]=fmaf(y2,gain0[j],o2[j][d]);
                        o3[j][d]=fmaf(y3,gain1[j],o3[j][d]);
                    }
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<2;++j) {
    const int mt=min(8,mt_b-8*j),t0=t0_b+8*j;
    if (gid == 0) {
        s_ML[wid+8*j][t4][0] = rm0[j]; s_ML[wid+8*j][t4][1] = rl0[j];
        s_ML[wid+8*j][t4][2] = rm1[j]; s_ML[wid+8*j][t4][3] = rl1[j];
    }
    __syncwarp();

    if (mt <= 0) return;
    float* s_out = (wid < 8)
        ? (reinterpret_cast<float*>(&s_KV[0][0])     + wid * 256)
        : (reinterpret_cast<float*>(&s_raw[0][0][0]) + (wid - 8) * 256);
    for (int u = 0; u < mt; ++u) {
        constexpr float den_scale = FP8_PV && !SPLIT_PV ? 448.0f : 1.0f;
        const float inv_l = 1.0f / (den_scale * s_ML[wid+8*j][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[j][d] : o0[j][d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[j][d] : o2[j][d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const int64_t g_off = gate_strided
            ? (static_cast<int64_t>(t0 + u) * (HQ * 512 + 2 * HKV * 256) + h * 512 + 256)
            : o_off;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + g_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
    }
}

template<bool DIRECT_POOLED = false, bool FP8_PV = false, bool SPLIT_PV = false>
__global__ void __launch_bounds__(256, 1)
w7_qsa_half_k(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [max_ctx, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [max_ctx, 2, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const int32_t* __restrict__ pf_ugroups,       // [(M+15)/16, 8192]
    const uint16_t* __restrict__ pf_umasks,       // [(M+15)/16, 8192]
    const int32_t* __restrict__ pf_ulen,          // [(M+15)/16]
    const uint8_t* __restrict__ pf_loc_mask,      // [M]
    __nv_fp8_e4m3* __restrict__ fp8_out,          // nullable [M, 16, 256]
    __nv_bfloat16* __restrict__ bf16_out,         // nullable [M, 16, 256]
    const int32_t* __restrict__ d_pos_base,
    int M, float inv_ins_o, int HQ = 16, int HKV = 2, bool gate_strided = false
) {
    static_assert(DIRECT_POOLED && FP8_PV && SPLIT_PV);
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y; // 0..HKV-1
    const int t0_b = blk * 16;
    const int mt_b = min(16, M - t0_b);
    if (mt_b <= 0) return;

    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int lane  = tid & 31;
    const int q_sub = wid >> 2;    // 0 (tokens 0..7) or 1 (tokens 8..15)
    const int qh_l  = wid & 3;     // 0..7
    const int gid   = lane >> 2, t4 = lane & 3;
    const int h     = kv_h * 8 + blockIdx.z*4 + qh_l;
    const int t0    = t0_b + q_sub * 8;
    const int mt    = max(0, min(8, M - t0));

    const int pos_base = *d_pos_base;
    const int pb_blk   = pos_base + t0_b;
    const int g0_blk   = pb_blk >> 2;
    const int loc_p0   = g0_blk * 4;
    const int loc_end  = pb_blk + mt_b;
    const int U        = pf_ulen[blk];
    const int n_u_tiles   = (U + 3) >> 2;
    const int n_loc_tiles = ((loc_end - loc_p0) + 15) >> 4; // 1 when pos_base%4==0, else 1..2
    const int n_tot_tiles = n_u_tiles + n_loc_tiles;

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * (DIRECT_POOLED ? Q4Plan::QSA_GROUP_BUDGET : 8192);
    const uint16_t* um = DIRECT_POOLED ? nullptr : (pf_umasks + static_cast<int64_t>(blk) * 8192);

    constexpr float SCALE_LOG2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __shared__ alignas(16) uint4   s_K_fp8[4][16][16]; //  16,384 B (XOR-swizzled FP8 K, 0 unpack!)
    __shared__ alignas(16) uint4   s_raw[4][16][16];   //  16,384 B (double-buffered raw V, reused in epilogue!)
    __shared__ alignas(16) uint4   s_KV[16][32];       //  8,192 B (FP16 V)
    __shared__ alignas(16) __half2 s_P[8][16][4];     //  4,096 B
    __shared__ alignas(16) float   s_ML[8][4][4];     //  1,024 B
    __shared__ alignas(16) float   s_Qsc[8][8];       //    512 B
    __shared__ alignas(16) int32_t s_ug[512];          //  2,048 B (eliminates 258 global pointer-chase stalls/CTA!)
    static_assert(Q4Plan::QSA_GROUP_BUDGET <= 512);         //  1,024 B
    __shared__ alignas(16) int s_sink[64];
    // A pair of remote tiles must use FP16 for P x V if any selected
    // group contains sink tokens. Compute that decision just once per CTA.
    #pragma unroll
    for (int i=tid; i<512; i+=256) {
        const int group = i < U ? ug[i] : 4;
        if (i < U) s_ug[i] = group;
        const unsigned sinks = __ballot_sync(0xffffffffu, group < 4);
        if (!(lane & 7)) s_sink[i/8] = (sinks >> lane) & 255;
    }
    // WT-23 §7.1.3: keep online-softmax running max/sum in lane registers.
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    // Per-(query, head) exact amax-scaled FP8 Q quantization into 16 registers (0 s_Qhi SMEM!)
    uint32_t q_fp8[8][2];
    const __nv_bfloat16* qp = (gid < mt) ? (q + (static_cast<int64_t>(t0 + gid) * HQ + h) * 256) : nullptr;
    float q_amax = 0.0f;
    if (qp) {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 1));
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, 2));
    const float q_inv_sc = (q_amax > 1e-12f) ? (256.0f / q_amax) : 0.0f;
    if (t4 == 0) {
        s_Qsc[wid][gid] = (q_amax > 1e-12f) ? ((q_amax * (1.0f / 256.0f)) * SCALE_LOG2) : 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t b_lo = 0u, b_hi = 0u;
        if (qp) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(qp + kt * 32 + t4 * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(qp + kt * 32 + 16 + t4 * 4);
            const __nv_bfloat162* blo = reinterpret_cast<const __nv_bfloat162*>(&u_lo);
            const __nv_bfloat162* bhi = reinterpret_cast<const __nv_bfloat162*>(&u_hi);
            const float2 f0 = __bfloat1622float2(blo[0]), f1 = __bfloat1622float2(blo[1]);
            const float2 f2 = __bfloat1622float2(bhi[0]), f3 = __bfloat1622float2(bhi[1]);
            __nv_fp8_e4m3* plo = reinterpret_cast<__nv_fp8_e4m3*>(&b_lo);
            __nv_fp8_e4m3* phi = reinterpret_cast<__nv_fp8_e4m3*>(&b_hi);
            plo[0] = eng_f32_to_fp8_clamp(f0.x * q_inv_sc); plo[1] = eng_f32_to_fp8_clamp(f0.y * q_inv_sc);
            plo[2] = eng_f32_to_fp8_clamp(f1.x * q_inv_sc); plo[3] = eng_f32_to_fp8_clamp(f1.y * q_inv_sc);
            phi[0] = eng_f32_to_fp8_clamp(f2.x * q_inv_sc); phi[1] = eng_f32_to_fp8_clamp(f2.y * q_inv_sc);
            phi[2] = eng_f32_to_fp8_clamp(f3.x * q_inv_sc); phi[3] = eng_f32_to_fp8_clamp(f3.y * q_inv_sc);
        }
        q_fp8[kt][0] = b_lo;
        q_fp8[kt][1] = b_hi;
    }
    __syncthreads();
    const float qsc0 = s_Qsc[wid][t4 * 2 + 0];
    const float qsc1 = s_Qsc[wid][t4 * 2 + 1];

    const bool use_smem_u = (U <= 512);
    // A full row is 16 lanes. One issuer per 16 B of K and V.
    // The same physical address selects both. Invalid groups, including
    // an absent high tile, are explicitly zero-filled for both operands.
    auto stage_pair = [&](int pair){
        #pragma unroll
        for(int high=0;high<2;high++) {
        const int tile = 2*pair + high;
        const int page = 2*(pair&1) + high;
        const int r = (tid>>4)&15, c = tid&15;
        const int idx = 4*tile + (r>>2);
        const int pos = loc_p0+16*(tile-n_u_tiles)+r;
        const bool valid = tile<n_u_tiles ? idx<U : pos<loc_end;
        const int row = valid ? (tile<n_u_tiles ? 4*s_ug[idx]+(r&3) : pos) : 0;
        const int64_t off = (int64_t(row)*HKV + kv_h)*16+c;
        eng_cp_async_cg_16(&s_K_fp8[page][r][c^(r&7)],
                          reinterpret_cast<const uint4*>(k_cache)+off,valid);
        eng_cp_async_cg_16(&s_raw[page][r][c ^ (r&7)],
                          reinterpret_cast<const uint4*>(v_cache)+off,valid);
        }
        eng_cp_async_commit();
    };

    auto unpack_V_512 = [&](int slot) {
        #pragma unroll
        for (int r=wid; r<16; r+=8) {
        const int c32 = tid & 31;
        const uint2 raw2 = reinterpret_cast<const uint2*>(s_raw[slot][r])[c32 ^ ((r&7)*2)];
        __half2 hv[4];
        eng_unpack4_fp8_h2_hw(raw2.x, &hv[0]);
        eng_unpack4_fp8_h2_hw(raw2.y, &hv[2]);
        s_KV[r][c32 ^ (r & 7)] = *reinterpret_cast<const uint4*>(&hv[0]);
        }
    };

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int q_sh = q_sub * 8;

    {
        // Native FP8 P x V (e4m3 x e4m3 m16n8k32): process 32 keys per online-softmax step.
        const int n_pairs = (n_tot_tiles + 1) >> 1;
        stage_pair(0);
        const int xb_r = lane & 7;
        const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
        auto fp8_pack = [](float w) -> uint8_t {
            __nv_fp8_e4m3 p = eng_f32_to_fp8_clamp(448.0f * w);
            return *reinterpret_cast<const uint8_t*>(&p);
        };
        auto qk_tile = [&](int tk, int slot, float& s0, float& s1, float& s2, float& s3,
                           bool& ok0_lo, bool& ok1_lo, bool& ok0_hi, bool& ok1_hi) {
            s0 = s1 = s2 = s3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K_fp8[slot][ld_r][(kt * 2 + ld_hi) ^ (ld_r & 7)]);
                eng_mma_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, q_fp8[kt][0], q_fp8[kt][1]);
            }
            s0 *= qsc0; s2 *= qsc0;
            s1 *= qsc1; s3 *= qsc1;
            const int q0 = t4 * 2, q1 = q0 + 1;
            const int qb0 = q_sh + q0, qb1 = q_sh + q1;
            if (tk < n_u_tiles) {
                const int u_lo = tk * 4 + (gid >> 2);
                const int u_hi = tk * 4 + 2 + (gid >> 2);
                ok0_lo = q0 < mt && u_lo < U;
                ok1_lo = q1 < mt && u_lo < U;
                ok0_hi = q0 < mt && u_hi < U;
                ok1_hi = q1 < mt && u_hi < U;
            } else {
                const int loc_base = loc_p0 + (tk - n_u_tiles) * 16;
                auto pf_loc_ok = [&](int qi_loc, int qi_blk, int p) -> bool {
                    return qi_loc < mt && p <= pb_blk + qi_blk;
                };
                ok0_lo = pf_loc_ok(q0, qb0, loc_base + gid);
                ok1_lo = pf_loc_ok(q1, qb1, loc_base + gid);
                ok0_hi = pf_loc_ok(q0, qb0, loc_base + gid + 8);
                ok1_hi = pf_loc_ok(q1, qb1, loc_base + gid + 8);
            }
            if (!ok0_lo) s0 = -1e20f;
            if (!ok1_lo) s1 = -1e20f;
            if (!ok0_hi) s2 = -1e20f;
            if (!ok1_hi) s3 = -1e20f;
        };
        #pragma unroll 1
        for (int p = 0; p < n_pairs; ++p) {
            const int tA = 2 * p, tB = tA + 1;
            const bool hasB = (tB < n_tot_tiles);
            eng_cp_async_wait<0>();
            __syncthreads();
            const int page = 2*(p&1);
            if (p+1 < n_pairs) stage_pair(p+1);
            // Decisions must be CTA uniform. Group ids are physical 4-key groups.
            // Protect a whole k32 pair if any of its keys are local or in [0,16).
            const bool full = tB >= n_u_tiles || s_sink[p];
            float gain0 = 1.f, gain1 = 1.f;
            __half2 second0, second1;
            if (mt > 0) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                bool okA0, okA1, okA2, okA3, okB0 = false, okB1 = false, okB2 = false, okB3 = false;
                qk_tile(tA, page, a0, a1, a2, a3, okA0, okA1, okA2, okA3);
                if (hasB) qk_tile(tB, page+1, b0, b1, b2, b3, okB0, okB1, okB2, okB3);
                else { b0 = b1 = b2 = b3 = -1e20f; }
                float mt0 = fmaxf(fmaxf(a0, a2), fmaxf(b0, b2));
                float mt1 = fmaxf(fmaxf(a1, a3), fmaxf(b1, b3));
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
                }
                float m_i0 = rm0, l_i0 = rl0;
                float m_i1 = rm1, l_i1 = rl1;
                const bool v0 = (mt0 > -1e19f);
                const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
                const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? eng_exp2f(m_i0 - m_new0) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref0 = (SPLIT_PV && !full) ? mt0 : m_new0;
                const float rho0 = (SPLIT_PV && !full && v0) ? eng_exp2f(ref0 - m_new0) : 1.f;
                gain0 = rho0 * (1.f / 448.f);
                const float pa0 = (v0 && okA0) ? eng_exp2f(a0 - ref0) : 0.0f;
                const float pa2 = (v0 && okA2) ? eng_exp2f(a2 - ref0) : 0.0f;
                const float pb0 = (v0 && hasB && okB0) ? eng_exp2f(b0 - ref0) : 0.0f;
                const float pb2 = (v0 && hasB && okB2) ? eng_exp2f(b2 - ref0) : 0.0f;
                float lt0 = pa0 + pa2 + pb0 + pb2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
                if (v0) { l_i0 = l_i0 * alpha0 + lt0 * rho0; m_i0 = m_new0; }
                const bool v1 = (mt1 > -1e19f);
                const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
                const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? eng_exp2f(m_i1 - m_new1) : 1.0f;
                // For remote pairs exponentiate relative to this pair's maximum.
                // The gain undoes this and the E4M3 scale in FP32 after MMA.
                const float ref1 = (SPLIT_PV && !full) ? mt1 : m_new1;
                const float rho1 = (SPLIT_PV && !full && v1) ? eng_exp2f(ref1 - m_new1) : 1.f;
                gain1 = rho1 * (1.f / 448.f);
                const float pa1 = (v1 && okA1) ? eng_exp2f(a1 - ref1) : 0.0f;
                const float pa3 = (v1 && okA3) ? eng_exp2f(a3 - ref1) : 0.0f;
                const float pb1 = (v1 && hasB && okB1) ? eng_exp2f(b1 - ref1) : 0.0f;
                const float pb3 = (v1 && hasB && okB3) ? eng_exp2f(b3 - ref1) : 0.0f;
                float lt1 = pa1 + pa3 + pb1 + pb3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
                if (v1) { l_i1 = l_i1 * alpha1 + lt1 * rho1; m_i1 = m_new1; }
                rm0 = m_i0; rl0 = l_i0; rm1 = m_i1; rl1 = l_i1;
                if (alpha0 != 1.0f || alpha1 != 1.0f) {
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o0[d] *= alpha0; o2[d] *= alpha0;
                        o1[d] *= alpha1; o3[d] *= alpha1;
                    }
                }
                if (full) {
                    s_P[wid][gid][t4] = __floats2half2_rn(pa0, pa1);
                    s_P[wid][gid + 8][t4] = __floats2half2_rn(pa2, pa3);
                    second0 = __floats2half2_rn(pb0, pb1);
                    second1 = __floats2half2_rn(pb2, pb3);
                } else {
                    uint8_t* p8w = reinterpret_cast<uint8_t*>(&s_P[wid][0][0]);
                    const int q0 = t4 * 2, q1 = q0 + 1;
                    const int kA = gid, kB = 16 + gid;
                    auto p8put = [&](int q, int key, uint8_t v) {
                        const int sw = (key >> 4) ^ ((q >> 2) & 1);
                        p8w[q * 32 + sw * 16 + (key & 15)] = v;
                    };
                    p8put(q0, kA, fp8_pack(pa0));
                    p8put(q1, kA, fp8_pack(pa1));
                    p8put(q0, kA + 8, fp8_pack(pa2));
                    p8put(q1, kA + 8, fp8_pack(pa3));
                    { // initialize all columns, including an absent second tile
                        p8put(q0, kB, fp8_pack(pb0));
                        p8put(q1, kB, fp8_pack(pb1));
                        p8put(q0, kB + 8, fp8_pack(pb2));
                        p8put(q1, kB + 8, fp8_pack(pb3));
                    }
                }
            }
            __syncwarp();
            if (full) {
                #pragma unroll 1
                for (int slot = 0; slot < (hasB ? 2 : 1); ++slot) {
                    if (slot && mt > 0) {
                        s_P[wid][gid][t4] = second0;
                        s_P[wid][gid + 8][t4] = second1;
                    }
                    unpack_V_512(page+slot);
                    __syncthreads();
                    if (mt > 0) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2_trans(b0, b1, &s_P[wid][lane & 15][0]);
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            uint32_t a0, a1, a2, a3;
                            eng_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[tv_r][(2*d + tv_hi) ^ (tv_r & 7)]);
                            eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (mt > 0) {
                    const uint4* pbase = reinterpret_cast<const uint4*>(&s_P[wid][0][0]);
                    uint32_t pb0r, pb1r;
                    eng_ldmatrix_x2(pb0r, pb1r, &pbase[xb_r * 2 + xb_c]);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        uint32_t av0, av1, av2, av3;
                        const auto src = &s_raw[page+ld_hi][ld_r][d^(ld_r&7)];
                        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                            : "=r"(av0),"=r"(av1),"=r"(av2),"=r"(av3)
                            : "r"(unsigned(__cvta_generic_to_shared(src))) : "memory");
                        if constexpr (SPLIT_PV) {
                            float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
                            eng_mma_m16n8k32_f32_e4m3(y0, y1, y2, y3, av0, av1, av2, av3, pb0r, pb1r);
                            o0[d] = fmaf(y0, gain0, o0[d]);
                            o1[d] = fmaf(y1, gain1, o1[d]);
                            o2[d] = fmaf(y2, gain0, o2[d]);
                            o3[d] = fmaf(y3, gain1, o3[d]);
                        } else {
                            eng_mma_m16n8k32_f32_e4m3(o0[d], o1[d], o2[d], o3[d],
                                                      av0, av1, av2, av3, pb0r, pb1r);
                        }
                    }
                }
            }

        }
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = rm0; s_ML[wid][t4][1] = rl0;
        s_ML[wid][t4][2] = rm1; s_ML[wid][t4][3] = rl1;
    }
    __syncthreads();

    if (mt <= 0) return;
    float* s_out = (wid < 8)
        ? (reinterpret_cast<float*>(&s_KV[0][0])     + wid * 256)
        : (reinterpret_cast<float*>(&s_raw[0][0][0]) + (wid - 8) * 256);
    for (int u = 0; u < mt; ++u) {
        constexpr float den_scale = FP8_PV && !SPLIT_PV ? 448.0f : 1.0f;
        const float inv_l = 1.0f / (den_scale * s_ML[wid][u >> 1][(u & 1) ? 3 : 1] + 1e-12f);
        if (t4 == (u >> 1)) {
            const bool odd = (u & 1) != 0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_out[d * 16 + gid]     = (odd ? o1[d] : o0[d]) * inv_l;
                s_out[d * 16 + gid + 8] = (odd ? o3[d] : o2[d]) * inv_l;
            }
        }
        __syncwarp();
        const int64_t o_off = (static_cast<int64_t>(t0 + u) * HQ + h) * 256;
        const int64_t g_off = gate_strided
            ? (static_cast<int64_t>(t0 + u) * (HQ * 512 + 2 * HKV * 256) + h * 512 + 256)
            : o_off;
        const uint4 gv = reinterpret_cast<const uint4*>(gate + g_off)[lane];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const float4* so4 = reinterpret_cast<const float4*>(s_out);
        const float4 ov0 = so4[lane * 2 + 0], ov1 = so4[lane * 2 + 1];
        const float ov[8] = { ov0.x, ov0.y, ov0.z, ov0.w, ov1.x, ov1.y, ov1.z, ov1.w };
        uint4 obf;
        __nv_bfloat162* obf2 = reinterpret_cast<__nv_bfloat162*>(&obf);
        uint2 op8;
        __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(&op8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                ov[2 * i]     * eng_sigmoid(gf.x),
                ov[2 * i + 1] * eng_sigmoid(gf.y));
            obf2[i] = bf2;
            if (fp8_out) {
                const float2 bf = __bfloat1622float2(bf2);
                dst8[2 * i]     = eng_f32_to_fp8_clamp(bf.x * inv_ins_o);
                dst8[2 * i + 1] = eng_f32_to_fp8_clamp(bf.y * inv_ins_o);
            }
        }
        if (bf16_out) reinterpret_cast<uint4*>(bf16_out + o_off)[lane] = obf;
        if (fp8_out)  reinterpret_cast<uint2*>(fp8_out  + o_off)[lane] = op8;
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256, 3)
q4_shared_bf16_swiglu_to_nvfp4_swz_k(
    const __nv_bfloat16* __restrict__ gu, // [M, 2 * inter_dim]
    uint8_t* __restrict__ Xq,             // [Md, inter_dim / 2]
    uint8_t* __restrict__ Xs,             // swizzled [Md, pc]
    int M, int inter_dim
) {
    const int wid  = threadIdx.x >> 5;   // 0..7 (1 row per warp)
    const int lane = threadIdx.x & 31;   // 0..31
    const int r    = blockIdx.x * 8 + wid;
    if (r >= M) return;
    const int ng = inter_dim >> 4;
    const int pc = (ng + 3) & ~3;
    const __nv_bfloat16* row_g = gu + static_cast<int64_t>(r) * (2 * inter_dim);
    const __nv_bfloat16* row_u = row_g + inter_dim;

    for (int g_blk = lane; g_blk < ng; g_blk += 32) {
        const uint4* gp4 = reinterpret_cast<const uint4*>(row_g + (g_blk << 4));
        const uint4* up4 = reinterpret_cast<const uint4*>(row_u + (g_blk << 4));
        const uint4 gv0 = gp4[0], gv1 = gp4[1];
        const uint4 uv0 = up4[0], uv1 = up4[1];
        const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
        const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);
        const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&uv0);
        const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&uv1);

        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gf0 = __bfloat1622float2(gb0[k]);
            const float2 uf0 = __bfloat1622float2(ub0[k]);
            const float2 gf1 = __bfloat1622float2(gb1[k]);
            const float2 uf1 = __bfloat1622float2(ub1[k]);
            const float a0 = __bfloat162float(__float2bfloat16_rn(eng_silu(gf0.x) * uf0.x));
            const float a1 = __bfloat162float(__float2bfloat16_rn(eng_silu(gf0.y) * uf0.y));
            const float a2 = __bfloat162float(__float2bfloat16_rn(eng_silu(gf1.x) * uf1.x));
            const float a3 = __bfloat162float(__float2bfloat16_rn(eng_silu(gf1.y) * uf1.y));
            vals[2 * k]         = a0;
            vals[2 * k + 1]     = a1;
            vals[8 + 2 * k]     = a2;
            vals[8 + 2 * k + 1] = a3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        }

        const float raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        const __nv_fp8_e4m3 sc(raw);
        Xs[q4_nvfp4_sf_offset(r, g_blk, pc)] = *reinterpret_cast<const uint8_t*>(&sc);
        const float sf = static_cast<float>(sc);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

        uint2 pk_u2{};
        uint8_t* pk8 = reinterpret_cast<uint8_t*>(&pk_u2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = q4_nvfp4_e2m1(vals[2 * j] * inv);
            const uint8_t hi = q4_nvfp4_e2m1(vals[2 * j + 1] * inv);
            pk8[j] = static_cast<uint8_t>((hi << 4) | lo);
        }
        *reinterpret_cast<uint2*>(Xq + static_cast<int64_t>(r) * (inter_dim >> 1) + (g_blk << 3)) = pk_u2;
    }
}

} // namespace q4_eng
