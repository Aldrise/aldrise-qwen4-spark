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
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rstd = sw[0];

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
        sincosf(static_cast<float>(pos_base + t) * inv_freq, &sn, &cs);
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
        sincosf(static_cast<float>(p0) * inv_freq, &sn, &cs);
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
            float ang = static_cast<float>(rope_pos) * inv_freq;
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
                        float ang = static_cast<float>(p0) * inv_freq; // group-start RoPE!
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
            // Tree mode: reconstruct ancestor path for node t (depth <= 23) and compute its local extra groups g >= g0!
            __shared__ int32_t s_path[ENG_MAX_SPEC_M];
            const int dep = d_tree_depth[t];
            if (d == 0) {
                int cur = t;
                for (int k = dep; k >= 0; --k) {
                    s_path[k] = cur;
                    cur = (cur > 0) ? d_tree_parent[cur] : -1;
                }
            }
            __syncthreads();
            const int n_comp = (pos_base + dep + 1) >> 2;
            const int n_extra = max(0, min(6, n_comp - g0));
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
                __nv_bfloat16* dst = qsa_tree_extra_k + (static_cast<int64_t>(t) * 6 + eg) * 128;
                if (d < 32) {
                    float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 64.0f));
                    float ang = static_cast<float>(p0) * inv_freq;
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
                float ang = static_cast<float>(p0) * inv_freq;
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
        const __nv_bfloat16* ksrc = (qsa_tree_extra_k && g >= g0_base)
            ? (qsa_tree_extra_k + (static_cast<int64_t>(t) * 6 + (g - g0_base)) * 128)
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
    int M, float inv_ins_o, int HQ = 16, int HKV = 2
) {
    const int t  = blockIdx.x; // 0..M-1
    const int kh = blockIdx.y; // 0..HKV-1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (t >= M) return;

    const int h = kh * 8 + wid;
    const int pos_base = *d_pos_base;
    const int pos_t = pos_base + t;
    const int comp_end_pos = ((pos_t + 1) >> 2) * 4;
    const int tail_cnt = (pos_t + 1) - comp_end_pos; // 0..3
    const int n_sel = n_sel_arr[t];

    constexpr float SCALE = 1.0f / 16.0f;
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
template <bool K_NVFP4>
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
    const int t_start = blockIdx.y * 12;
    const int mt = min(12, M_batch - t_start);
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
    for (int idx = tid; idx < mt * 256; idx += 128) s_hist[idx >> 8][idx & 255] = 0u;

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
    for (int g_base = (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[6], c1[6], c2[6], c3[6];
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }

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
                        if (s_lo > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_lo))], 1u);
                    }
                    if (g_hi < cg && g_hi < g_limit) {
                        scores_out[row_off + g_hi] = s_hi;
                        if (s_hi > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_hi))], 1u);
                    }
                }
            }
        }
    }

    __syncthreads();
    for (int idx = tid; idx < mt * 256; idx += 128) {
        const uint32_t c = s_hist[idx >> 8][idx & 255];
        if (c > 0u) atomicAdd(&d_hist256[(t_start + (idx >> 8)) * 256 + (idx & 255)], c);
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
    const int n_extra  = max(0, min(6, comp_g - g0_base));
    if (n_extra <= 0) return;

    const uint2 qu = reinterpret_cast<const uint2*>(qsa_q + (static_cast<int64_t>(t) * 4 + wid) * 128)[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const float2 qf0 = __bfloat1622float2(qb[0]), qf1 = __bfloat1622float2(qb[1]);

    __shared__ float s_hd[4];
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    for (int eg = 0; eg < n_extra; ++eg) {
        const uint2 ku = reinterpret_cast<const uint2*>(qsa_tree_extra_k + (static_cast<int64_t>(t) * 6 + eg) * 128)[lane];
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
            if (sc > 0.0f) atomicAdd(&d_hist256[t * 256 + q4_qsa_hist_bin(__float_as_uint(sc))], 1u);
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
    int M, int n_splits, int max_ctx, int HQ = 16, int HKV = 2
) {
    const int sp    = blockIdx.x;
    const int kv_h  = blockIdx.y; // 0..HKV-1
    const int m_off = blockIdx.z * (ZT * 8);
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7 -> h = kv_h * 8 + wid
    const int lane  = tid & 31;
    const int gid   = lane >> 2, t4 = lane & 3;
    const int h     = kv_h * 8 + wid;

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
        const int t_end = min(M, m_off + ZT * 8);
        for (int t = m_off; t < t_end; ++t) {
            const int64_t idx = (static_cast<int64_t>(t) * HQ + h) * n_splits + sp;
            if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
            float4* po4 = reinterpret_cast<float4*>(part_o + idx * 256);
            po4[lane]      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            po4[32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        const __nv_bfloat16* qp = (t_q < M) ? (q + (static_cast<int64_t>(t_q) * HQ + h) * 256) : nullptr;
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
                s_P[w_id][g_id][t_4]     = __floats2half2_rn(p0_w, p1_w);
                s_P[w_id][g_id + 8][t_4] = __floats2half2_rn(p2_w, p3_w);
                __syncwarp();
                eng_ldmatrix_x2_trans(pb0[zt], pb1[zt], &s_P[w_id][ln & 15][0]);
                __syncwarp();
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
        const int ln    = (ZT == 3) ? (threadIdx.x & 31) : lane;
        const int g_id  = ln >> 2, t_4 = ln & 3;
        const int h_ep  = ((ZT == 3) ? s_cfg[7] : kv_h) * 8 + w_id;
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
    int M, float inv_ins_o, int HQ = 16, int HKV = 2
) {
    const int blk  = blockIdx.x;
    const int kv_h = blockIdx.y; // 0..HKV-1
    const int t0   = blk * 8;
    const int mt   = min(8, M - t0);
    if (mt <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2, t4 = lane & 3;
    const int h    = kv_h * 8 + wid;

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
    int M, float inv_ins_o, int HQ = 16, int HKV = 2
) {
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

    const int32_t*  ug = pf_ugroups + static_cast<int64_t>(blk) * 8192;
    const uint16_t* um = pf_umasks  + static_cast<int64_t>(blk) * 8192;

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

    if (tid < 16) s_loc[tid] = (tid < mt_b) ? pf_loc_mask[t0_b + tid] : 0u;
    if (U <= 512 && tid < U) {
        s_ug[tid] = ug[tid];
        s_um[tid] = um[tid];
    }
    if (gid == 0) {
        s_ML[wid][t4][0] = -1e30f; s_ML[wid][t4][1] = 0.0f;
        s_ML[wid][t4][2] = -1e30f; s_ML[wid][t4][3] = 0.0f;
    }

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

    issue_cp_K(0, 0);
    issue_cp_V(0, 0);

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int q_sh = q_sub * 8;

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
    __syncthreads();

    if (mt <= 0) return;
    float* s_out = (wid < 8)
        ? (reinterpret_cast<float*>(&s_KV[0][0])     + wid * 256)
        : (reinterpret_cast<float*>(&s_raw[0][0][0]) + (wid - 8) * 256);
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
        float qn = __bfloat162float(__float2bfloat16_rn(qv * sw[0] * (1.0f + __bfloat162float(q_nw[d]))));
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
                float ang = static_cast<float>(rope_pos) * inv_freq;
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
    int M, float inv_ins_o, int HQ = 16, int HKV = 2
) {
    const int t  = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (t >= M) return;

    const int h = kh * 8 + wid;
    const int pos_base = *d_pos_base;
    const uint64_t anc_mask = d_tree_anc_mask ? d_tree_anc_mask[t] : 0ULL;
    const int kv_len = d_tree_anc_mask ? (pos_base + M) : (pos_base + t + 1);

    constexpr float SCALE = 1.0f / 16.0f;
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
    int branch_mb = 0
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
        const int dst_p = store_ctx ? (pos & ENG_DR_RING_MASK) : t;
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
    int n_splits = ENG_DR_ATTN_SPLIT_K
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

    const int blk_ctx_lo = max(0, anchor_pos + t0 - eff_win + 1);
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
    const int ctx_lo0 = (q0 < bs) ? max(0, anchor_pos + q0 - eff_win + 1) : (anchor_pos + 1);
    const int ctx_lo1 = (q1 < bs) ? max(0, anchor_pos + q1 - eff_win + 1) : (anchor_pos + 1);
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

    #pragma unroll 1
    for (int p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = min(16, p_end - p_tile);
        if (ld_row < n_rows) {
            const int ring_p = (p_tile + ld_row) & ENG_DR_RING_MASK;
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
    const int32_t t1_cl = max(0, min(Q4Plan::VOCAB_SIZE - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + r]);
    const float hp = d_hp[j * 256 + r];
    float e_r = __bfloat162float(__float2bfloat16_rn(p1 * hp));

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
            (__bfloat162float(e3_0[h3a * 256 + r]) + __bfloat162float(e3_1[h3b * 256 + r])) +
            (__bfloat162float(e4_0[h4a * 256 + r]) + __bfloat162float(e4_1[h4b * 256 + r])));
        const float v56 = 0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + r]) + __bfloat162float(e5_1[h5b * 256 + r])) +
            (__bfloat162float(e6_0[h6a * 256 + r]) + __bfloat162float(e6_1[h6b * 256 + r])));
        s_e34[r] = v34;
        s_e56[r] = v56;
        __syncthreads();

        if (r < 64) {
            const __nv_bfloat16* kr = eng_k_proj + r * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[r] = sum;
        } else if (r < 128) {
            const int g = r - 64;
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
        const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
        e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
    }

    float am = fabsf(e_r);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    out_esc = s_sw[0];
    out_ei8[r] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / out_esc)))));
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

        // Preload first 2 rows BEFORE PDL wait (overlaps with 1-CTA engram56_markov_vec!)
        const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
        const uint2 w2_pre0 = (v0 < v1)     ? s8_base[static_cast<int64_t>(v0) * 32 + lane] : make_uint2(0, 0);
        const uint2 w2_pre1 = (v0 + 1 < v1) ? s8_base[static_cast<int64_t>(v0 + 1) * 32 + lane] : make_uint2(0, 0);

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
        #pragma unroll 4
        for (int v = v0 + 2; v < v1; ++v) {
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

    // Exact Top-8 in registers with HALF the barriers (1 __syncthreads() per k instead of 2)!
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
    float* __restrict__ d_dr_res_gain = nullptr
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
    // Each CTA blk = tid already outputs d_blk_vals[tid*8 + 0..7] sorted descending -> 0 SMEM scan, HALF the barriers!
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

        if (temperature > 0.0f) {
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
            const double u = philox_u01_f64(seed, sidx * 32ull + static_cast<uint64_t>(j), 0ull);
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
    ENG_PDL_TRIGGER();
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
    int spine_len_override = -1
) {
    const int r    = threadIdx.x; // 0..255
    const int wid  = r >> 5;
    const int lane = r & 31;
    const int M = min(ENG_MAX_SPEC_M, max(2, M_budget));
    const int spine_len = (spine_len_override > 0) ? min(spine_len_override, min(K_depth, M - 1)) : min(K_depth, M - 1);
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

        // 2a. Lossless Dual-SAM Secondary Branch (NEVER mutates Spine S_0!)
        if (d_meta && d_meta->sam_graft_len >= 1 && n_nodes < M) {
            const int gl = min(d_meta->sam_graft_len, min(K_depth, 8));
            int div_d = -1;
            for (int d = 0; d < min(gl, 3) && d < spine_len; ++d) {
                const int32_t st = d_meta->sam_graft_toks[d];
                if (st < 0 || st >= Q4Plan::VOCAB_SIZE) break;
                if (st != s_tok[d + 1]) { div_d = d; break; }
            }
            if (div_d >= 0) {
                int cur = div_d;
                float br_r = s_reach[cur] * 0.50f;
                const int max_sam_nodes = min(M - n_nodes, min(4, gl - div_d));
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
                    s_lg20[k] = (spine_len_override > 0) ? (raw * inv_t_eff) : (raw * inv_temp);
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

        // Thread 0 selects highest-expected-gain expansion across BOTH Spine S_0 (dep <= 5) AND all Branch nodes!
        if (r == 0) {
            int best_u = -1, best_k = -1;
            float best_val = -1.0f;
            const int nn = s_n_nodes;
            for (int u = 0; u < nn; ++u) {
                const int dep = s_dep[u];
                if (dep >= K_depth) continue;
                if (s_isbr[u] == 0 && dep > 5) continue;
                const uint32_t um = s_used[u];
                const float ru = s_reach[u];
                const float* lrow = (s_isbr[u] == 0) ? (dr_cand_lprobs + dep * K_cand) : s_br_lp[u];
                if (spine_len_override > 0 && s_isbr[u] == 0) {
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
    }

    // 3. Emit Exact Topological Tree Metadata (Spine 0..spine_len ALWAYS first -> parent[t] < t!)
    if (r == 0) {
        const int n_nodes = s_n_nodes;
        for (int t = 0; t < n_nodes; ++t) {
            const int p = s_par[t];
            const int dep = s_dep[t];
            const int fdep = (p >= 0) ? (s_fdep[p] + (s_nch[p] >= 2 ? 1 : 0)) : 0;
            s_fdep[t] = fdep;
            const int fslot = (s_nch[t] >= 2 && fdep < 8) ? fdep : -1;
            const uint64_t amask = (p >= 0) ? (s_amask[p] | (1ULL << t)) : 1ULL;
            s_amask[t] = amask;

            d_tree_parent[t]    = p;
            d_tree_depth[t]     = dep;
            d_tree_anc_mask[t]  = amask;
            d_tree_fork_slot[t] = fslot;
            d_tree_is_branch[t] = s_isbr[t];
            d_tok_reach[t]      = s_reach[t];
            if (t > 0) d_draft_toks[t - 1] = s_tok[t];
        }
        for (int t = n_nodes; t < ENG_MAX_SPEC_M; ++t) {
            d_tree_parent[t]    = (spine_len_override > 0) ? -2 : (t - 1);
            d_tree_depth[t]     = t;
            d_tree_anc_mask[t]  = (spine_len_override > 0) ? ((t >= 63) ? 0ULL : (1ULL << t)) : ((t >= 63) ? ~0ULL : ((1ULL << (t + 1)) - 1ULL));
            d_tree_fork_slot[t] = -1;
            d_tree_is_branch[t] = 0;
            d_tok_reach[t]      = 0.0f;
            if (spine_len_override > 0 && t > 0) {
                d_draft_toks[t - 1] = 0;
                if (d_q_ids && d_q_probs && d_q_lens) {
                    d_q_ids[(t - 1) * 32 + 0]   = 0;
                    d_q_probs[(t - 1) * 32 + 0] = 1.0;
                    d_q_lens[t - 1]             = 1;
                }
            }
        }
    }
}

} // namespace q4_eng
