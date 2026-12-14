// ALDRISE V5.8.2 — Native C++/CUDA Recurrence Bridge for Looped-Qwen4-35B-A3B (v2.2)
//
// Implements 100% exact FP32 math for `sliderforthewin/Looped-Qwen4-35B-A3B`:
//   - Zero base weight modifications (`lora_rank = 0`; T=1 is bit-for-bit identical to stock 40L)
//   - Core recurrence over L12..27 (16 layers = four 3xGDN + 1xQSA blocks) for T = 1, 2, 3+ passes
//   - 4-stream Hyper-Connection `HCPreFoldedWorkspaceEntry` at Core entry (L12, rank=128)
//   - 4-stream Hyper-Connection `HCPreFoldedCrossPassMixer` at QSA layers L15, L19, L23, L27 (rank=128)
//   - Optional `LoopCD-Hidden` extrapolation (`--loop-cd-omega`, default 0.0)
//   - Auto-detects both `ckpt_best.safetensors` (zero-centered RMSNorm weights + `cross_pass_mixers.<lid>.*`)
//     and `ckpt_best_alesha_v3.safetensors` (1.0-centered RMSNorm weights + `core_steps.<step>.mixer.*`)
//   - Pure GPU-kernel execution (zero host syncs, zero D2D memcpy nodes -> 100% CUDA-Graph & PDL safe,
//     works seamlessly across Prefill, DSpark-16 / UBTree / Dual-SAM Speculative Decode, TP=1 & TP=2!).

#pragma once

#include "q4_core_kernels.cuh"
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace q4_eng {

__global__ void q4_loop_copy_bf16_k(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n_elems
) {
    const int64_t n_u4 = n_elems >> 3; // 8 BF16 = 16B = 1 uint4
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
    }
}

// Per-(token, stream) RMSNorm + rms_per_stream(anchor) capture -> d_cat_f32 [M, 16384] = cat([ns, na])
__global__ void q4_loop_ws_prep_k(
    const __nv_bfloat16* __restrict__ anchor,   // [M, 8192]
    const __nv_bfloat16* __restrict__ s_prev,   // [M, 8192]
    const float* __restrict__ norm_s_w,         // [8192] (1.0-centered)
    const float* __restrict__ norm_a_w,         // [8192] (1.0-centered)
    float* __restrict__ d_cat_f32,              // [M, 16384]
    float* __restrict__ d_rms_a,                // [M, 4]
    int M
) {
    const int c = blockIdx.x; // 0..3
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int64_t base_in = static_cast<int64_t>(m) * 8192 + c * 2048;
    const int o0 = tid * 4;
    const int o1 = 1024 + tid * 4;

    const uint2 ua0 = reinterpret_cast<const uint2*>(anchor + base_in + o0)[0];
    const uint2 ua1 = reinterpret_cast<const uint2*>(anchor + base_in + o1)[0];
    const uint2 us0 = reinterpret_cast<const uint2*>(s_prev + base_in + o0)[0];
    const uint2 us1 = reinterpret_cast<const uint2*>(s_prev + base_in + o1)[0];

    const __nv_bfloat162* ba0 = reinterpret_cast<const __nv_bfloat162*>(&ua0);
    const __nv_bfloat162* ba1 = reinterpret_cast<const __nv_bfloat162*>(&ua1);
    const __nv_bfloat162* bs0 = reinterpret_cast<const __nv_bfloat162*>(&us0);
    const __nv_bfloat162* bs1 = reinterpret_cast<const __nv_bfloat162*>(&us1);

    const float2 af00 = __bfloat1622float2(ba0[0]), af01 = __bfloat1622float2(ba0[1]);
    const float2 af10 = __bfloat1622float2(ba1[0]), af11 = __bfloat1622float2(ba1[1]);
    const float2 sf00 = __bfloat1622float2(bs0[0]), sf01 = __bfloat1622float2(bs0[1]);
    const float2 sf10 = __bfloat1622float2(bs1[0]), sf11 = __bfloat1622float2(bs1[1]);

    float sa2 = af00.x * af00.x + af00.y * af00.y + af01.x * af01.x + af01.y * af01.y
              + af10.x * af10.x + af10.y * af10.y + af11.x * af11.x + af11.y * af11.y;
    float ss2 = sf00.x * sf00.x + sf00.y * sf00.y + sf01.x * sf01.x + sf01.y * sf01.y
              + sf10.x * sf10.x + sf10.y * sf10.y + sf11.x * sf11.x + sf11.y * sf11.y;

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sa2 += __shfl_xor_sync(0xffffffffu, sa2, mask);
        ss2 += __shfl_xor_sync(0xffffffffu, ss2, mask);
    }
    __shared__ float s_wa[8], s_ws[8];
    if (lane == 0) {
        s_wa[wid] = sa2;
        s_ws[wid] = ss2;
    }
    __syncthreads();

    float tot_a2 = s_wa[lane & 7];
    float tot_s2 = s_ws[lane & 7];
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        tot_a2 += __shfl_xor_sync(0xffffffffu, tot_a2, mask);
        tot_s2 += __shfl_xor_sync(0xffffffffu, tot_s2, mask);
    }

    const float rms_a = sqrtf(tot_a2 * (1.0f / 2048.0f) + 1e-6f);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = rsqrtf(tot_s2 * (1.0f / 2048.0f) + 1e-6f);
    if (tid == 0) {
        d_rms_a[m * 4 + c] = rms_a;
    }

    const float4 ws0 = reinterpret_cast<const float4*>(norm_s_w + c * 2048 + o0)[0];
    const float4 ws1 = reinterpret_cast<const float4*>(norm_s_w + c * 2048 + o1)[0];
    const float4 wa0 = reinterpret_cast<const float4*>(norm_a_w + c * 2048 + o0)[0];
    const float4 wa1 = reinterpret_cast<const float4*>(norm_a_w + c * 2048 + o1)[0];

    float* dst_ns = d_cat_f32 + static_cast<int64_t>(m) * 16384 + c * 2048;
    float* dst_na = d_cat_f32 + static_cast<int64_t>(m) * 16384 + 8192 + c * 2048;

    reinterpret_cast<float4*>(dst_ns + o0)[0] = make_float4(
        sf00.x * inv_rms_s * ws0.x, sf00.y * inv_rms_s * ws0.y,
        sf01.x * inv_rms_s * ws0.z, sf01.y * inv_rms_s * ws0.w);
    reinterpret_cast<float4*>(dst_ns + o1)[0] = make_float4(
        sf10.x * inv_rms_s * ws1.x, sf10.y * inv_rms_s * ws1.y,
        sf11.x * inv_rms_s * ws1.z, sf11.y * inv_rms_s * ws1.w);

    reinterpret_cast<float4*>(dst_na + o0)[0] = make_float4(
        af00.x * inv_rms_a * wa0.x, af00.y * inv_rms_a * wa0.y,
        af01.x * inv_rms_a * wa0.z, af01.y * inv_rms_a * wa0.w);
    reinterpret_cast<float4*>(dst_na + o1)[0] = make_float4(
        af10.x * inv_rms_a * wa1.x, af10.y * inv_rms_a * wa1.y,
        af11.x * inv_rms_a * wa1.z, af11.y * inv_rms_a * wa1.w);
}

// Low-rank down-projection: x_in [M, K_DIM] @ w_a [128, K_DIM]^T -> mid [M, 128] FP32
// Grid: dim3(128, (M + 7) / 8), Block: 256
template <int K_DIM>
__global__ void q4_loop_proj_down_r128_k(
    const float* __restrict__ x_in,   // [M, K_DIM]
    const float* __restrict__ w_a,    // [128, K_DIM]
    float* __restrict__ mid_out,      // [M, 128]
    int M
) {
    const int r = blockIdx.x; // 0..127
    const int m0 = blockIdx.y * 8;
    if (m0 >= M) return;
    const int mc = min(8, M - m0);
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float4* wr = reinterpret_cast<const float4*>(w_a + static_cast<int64_t>(r) * K_DIM);
    constexpr int K4 = K_DIM / 4;

    for (int k4 = tid; k4 < K4; k4 += 256) {
        const float4 wv = wr[k4];
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                const float4 xv = reinterpret_cast<const float4*>(x_in + static_cast<int64_t>(m0 + mi) * K_DIM)[k4];
                acc[mi] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[mi]))));
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            acc[mi] += __shfl_xor_sync(0xffffffffu, acc[mi], mask);
        }
    }
    __shared__ float s_sum[8][8];
    if (lane == 0) {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) s_sum[mi][wid] = acc[mi];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                float v = (lane < 8) ? s_sum[mi][lane] : 0.0f;
                #pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, mask);
                }
                if (lane == 0) {
                    mid_out[static_cast<int64_t>(m0 + mi) * 128 + r] = v;
                }
            }
        }
    }
}

// Low-rank up-projection: mid [M, 128] @ w_b [8192, 128]^T -> delta [M, 8192] FP32
// Grid: dim3(1024, (M + 15) / 16), Block: 256 (8 warps -> 8 output cols per CTA)
__global__ void q4_loop_proj_up_r128_k(
    const float* __restrict__ mid_in,  // [M, 128]
    const float* __restrict__ w_b,     // [8192, 128]
    float* __restrict__ delta_out,     // [M, 8192]
    int M
) {
    const int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    const int mc = min(16, M - m0);
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col = blockIdx.x * 8 + wid; // 0..8191

    __shared__ alignas(16) float s_mid[16][128];
    const int total_f4 = mc * 32; // mc * (128 / 4)
    for (int idx = tid; idx < total_f4; idx += 256) {
        const int mi = idx >> 5;
        const int k4 = idx & 31;
        reinterpret_cast<float4*>(s_mid[mi])[k4] =
            reinterpret_cast<const float4*>(mid_in + static_cast<int64_t>(m0 + mi) * 128)[k4];
    }
    __syncthreads();

    const float4 wv = reinterpret_cast<const float4*>(w_b + static_cast<int64_t>(col) * 128)[lane];
    for (int mi = 0; mi < mc; ++mi) {
        const float4 xv = reinterpret_cast<const float4*>(s_mid[mi])[lane];
        float dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }
        if (lane == 0) {
            delta_out[static_cast<int64_t>(m0 + mi) * 8192 + col] = dot;
        }
    }
}

// WorkspaceEntry Step 4: per-stream delta_rms_match + gated blend -> h_out [M, 8192] BF16
__global__ void q4_loop_ws_finish_k(
    const __nv_bfloat16* __restrict__ anchor,   // [M, 8192]
    const float* __restrict__ d_cat_f32,        // [M, 16384] (first 8192 = ns)
    const float* __restrict__ d_rms_a,          // [M, 4]
    const float* __restrict__ d_del_f32,        // [M, 8192]
    const float* __restrict__ gs_eff,           // [8192]
    const float* __restrict__ gm_eff,           // [8192]
    __nv_bfloat16* __restrict__ h_out,          // [M, 8192]
    int M,
    int delta_rms_match
) {
    const int c = blockIdx.x; // 0..3
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int o0 = tid * 4;
    const int o1 = 1024 + tid * 4;
    const int64_t base_8k = static_cast<int64_t>(m) * 8192 + c * 2048;

    const float4 d0 = reinterpret_cast<const float4*>(d_del_f32 + base_8k + o0)[0];
    const float4 d1 = reinterpret_cast<const float4*>(d_del_f32 + base_8k + o1)[0];

    float d_mult = 1.0f;
    const float rms_a = d_rms_a[m * 4 + c];
    if (delta_rms_match) {
        float sd2 = d0.x * d0.x + d0.y * d0.y + d0.z * d0.z + d0.w * d0.w
                  + d1.x * d1.x + d1.y * d1.y + d1.z * d1.z + d1.w * d1.w;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) sd2 += __shfl_xor_sync(0xffffffffu, sd2, mask);
        __shared__ float s_wd[8];
        if (lane == 0) s_wd[wid] = sd2;
        __syncthreads();
        float tot_d2 = s_wd[lane & 7];
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) tot_d2 += __shfl_xor_sync(0xffffffffu, tot_d2, mask);
        d_mult = rms_a * rsqrtf(tot_d2 * (1.0f / 2048.0f) + 1e-6f);
    }

    const uint2 ua0 = reinterpret_cast<const uint2*>(anchor + base_8k + o0)[0];
    const uint2 ua1 = reinterpret_cast<const uint2*>(anchor + base_8k + o1)[0];
    const __nv_bfloat162* ba0 = reinterpret_cast<const __nv_bfloat162*>(&ua0);
    const __nv_bfloat162* ba1 = reinterpret_cast<const __nv_bfloat162*>(&ua1);
    const float2 af00 = __bfloat1622float2(ba0[0]), af01 = __bfloat1622float2(ba0[1]);
    const float2 af10 = __bfloat1622float2(ba1[0]), af11 = __bfloat1622float2(ba1[1]);

    const float* ns_base = d_cat_f32 + static_cast<int64_t>(m) * 16384 + c * 2048;
    const float4 ns0 = reinterpret_cast<const float4*>(ns_base + o0)[0];
    const float4 ns1 = reinterpret_cast<const float4*>(ns_base + o1)[0];
    const float4 gs0 = reinterpret_cast<const float4*>(gs_eff + c * 2048 + o0)[0];
    const float4 gs1 = reinterpret_cast<const float4*>(gs_eff + c * 2048 + o1)[0];
    const float4 gm0 = reinterpret_cast<const float4*>(gm_eff + c * 2048 + o0)[0];
    const float4 gm1 = reinterpret_cast<const float4*>(gm_eff + c * 2048 + o1)[0];

    const float y00 = af00.x + gs0.x * (ns0.x * rms_a - af00.x) + gm0.x * (d0.x * d_mult);
    const float y01 = af00.y + gs0.y * (ns0.y * rms_a - af00.y) + gm0.y * (d0.y * d_mult);
    const float y02 = af01.x + gs0.z * (ns0.z * rms_a - af01.x) + gm0.z * (d0.z * d_mult);
    const float y03 = af01.y + gs0.w * (ns0.w * rms_a - af01.y) + gm0.w * (d0.w * d_mult);

    const float y10 = af10.x + gs1.x * (ns1.x * rms_a - af10.x) + gm1.x * (d1.x * d_mult);
    const float y11 = af10.y + gs1.y * (ns1.y * rms_a - af10.y) + gm1.y * (d1.y * d_mult);
    const float y12 = af11.x + gs1.z * (ns1.z * rms_a - af11.x) + gm1.z * (d1.z * d_mult);
    const float y13 = af11.y + gs1.w * (ns1.w * rms_a - af11.y) + gm1.w * (d1.w * d_mult);

    __nv_bfloat162 ob0[2] = { __floats2bfloat162_rn(y00, y01), __floats2bfloat162_rn(y02, y03) };
    __nv_bfloat162 ob1[2] = { __floats2bfloat162_rn(y10, y11), __floats2bfloat162_rn(y12, y13) };
    uint2 uo0, uo1;
    memcpy(&uo0, ob0, sizeof(uint2));
    memcpy(&uo1, ob1, sizeof(uint2));
    reinterpret_cast<uint2*>(h_out + base_8k + o0)[0] = uo0;
    reinterpret_cast<uint2*>(h_out + base_8k + o1)[0] = uo1;
}

// CrossPassMixer Step 1: u = GroupedStandardRMSNorm(m_prev) -> d_u_f32 [M, 8192]
__global__ void q4_loop_mixer_norm_k(
    const __nv_bfloat16* __restrict__ m_prev,   // [M, 8192]
    const float* __restrict__ norm_w,           // [8192] (1.0-centered)
    float* __restrict__ u_out,                  // [M, 8192]
    int M
) {
    const int c = blockIdx.x; // 0..3
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int64_t base_8k = static_cast<int64_t>(m) * 8192 + c * 2048;
    const int o0 = tid * 4;
    const int o1 = 1024 + tid * 4;

    const uint2 um0 = reinterpret_cast<const uint2*>(m_prev + base_8k + o0)[0];
    const uint2 um1 = reinterpret_cast<const uint2*>(m_prev + base_8k + o1)[0];
    const __nv_bfloat162* bm0 = reinterpret_cast<const __nv_bfloat162*>(&um0);
    const __nv_bfloat162* bm1 = reinterpret_cast<const __nv_bfloat162*>(&um1);
    const float2 mf00 = __bfloat1622float2(bm0[0]), mf01 = __bfloat1622float2(bm0[1]);
    const float2 mf10 = __bfloat1622float2(bm1[0]), mf11 = __bfloat1622float2(bm1[1]);

    float sm2 = mf00.x * mf00.x + mf00.y * mf00.y + mf01.x * mf01.x + mf01.y * mf01.y
              + mf10.x * mf10.x + mf10.y * mf10.y + mf11.x * mf11.x + mf11.y * mf11.y;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sm2 += __shfl_xor_sync(0xffffffffu, sm2, mask);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[wid] = sm2;
    __syncthreads();
    float tot_m2 = s_wm[lane & 7];
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) tot_m2 += __shfl_xor_sync(0xffffffffu, tot_m2, mask);
    const float inv_rms = rsqrtf(tot_m2 * (1.0f / 2048.0f) + 1e-6f);

    const float4 nw0 = reinterpret_cast<const float4*>(norm_w + c * 2048 + o0)[0];
    const float4 nw1 = reinterpret_cast<const float4*>(norm_w + c * 2048 + o1)[0];
    reinterpret_cast<float4*>(u_out + base_8k + o0)[0] = make_float4(
        mf00.x * inv_rms * nw0.x, mf00.y * inv_rms * nw0.y,
        mf01.x * inv_rms * nw0.z, mf01.y * inv_rms * nw0.w);
    reinterpret_cast<float4*>(u_out + base_8k + o1)[0] = make_float4(
        mf10.x * inv_rms * nw1.x, mf10.y * inv_rms * nw1.y,
        mf11.x * inv_rms * nw1.z, mf11.y * inv_rms * nw1.w);
}

// CrossPassMixer Step 4: h_inout = bf16(xf + dk_eff * xf + g_eff * rms_match_per_stream(delta, xf))
__global__ void q4_loop_mixer_finish_k(
    __nv_bfloat16* __restrict__ h_inout,        // [M, 8192]
    const float* __restrict__ d_del_f32,        // [M, 8192]
    const float* __restrict__ g_eff,            // [8192]
    const float* __restrict__ dk_eff,           // [8192]
    int M,
    int delta_rms_match
) {
    const int c = blockIdx.x; // 0..3
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int64_t base_8k = static_cast<int64_t>(m) * 8192 + c * 2048;
    const int o0 = tid * 4;
    const int o1 = 1024 + tid * 4;

    const uint2 ux0 = reinterpret_cast<const uint2*>(h_inout + base_8k + o0)[0];
    const uint2 ux1 = reinterpret_cast<const uint2*>(h_inout + base_8k + o1)[0];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);
    const float2 xf00 = __bfloat1622float2(bx0[0]), xf01 = __bfloat1622float2(bx0[1]);
    const float2 xf10 = __bfloat1622float2(bx1[0]), xf11 = __bfloat1622float2(bx1[1]);

    const float4 d0 = reinterpret_cast<const float4*>(d_del_f32 + base_8k + o0)[0];
    const float4 d1 = reinterpret_cast<const float4*>(d_del_f32 + base_8k + o1)[0];

    float d_mult = 1.0f;
    if (delta_rms_match) {
        float sx2 = xf00.x * xf00.x + xf00.y * xf00.y + xf01.x * xf01.x + xf01.y * xf01.y
                  + xf10.x * xf10.x + xf10.y * xf10.y + xf11.x * xf11.x + xf11.y * xf11.y;
        float sd2 = d0.x * d0.x + d0.y * d0.y + d0.z * d0.z + d0.w * d0.w
                  + d1.x * d1.x + d1.y * d1.y + d1.z * d1.z + d1.w * d1.w;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sx2 += __shfl_xor_sync(0xffffffffu, sx2, mask);
            sd2 += __shfl_xor_sync(0xffffffffu, sd2, mask);
        }
        __shared__ float s_wx[8], s_wd[8];
        if (lane == 0) {
            s_wx[wid] = sx2;
            s_wd[wid] = sd2;
        }
        __syncthreads();
        float tot_x2 = s_wx[lane & 7];
        float tot_d2 = s_wd[lane & 7];
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            tot_x2 += __shfl_xor_sync(0xffffffffu, tot_x2, mask);
            tot_d2 += __shfl_xor_sync(0xffffffffu, tot_d2, mask);
        }
        d_mult = sqrtf(tot_x2 * (1.0f / 2048.0f) + 1e-6f) * rsqrtf(tot_d2 * (1.0f / 2048.0f) + 1e-6f);
    }

    const float4 ge0  = reinterpret_cast<const float4*>(g_eff  + c * 2048 + o0)[0];
    const float4 ge1  = reinterpret_cast<const float4*>(g_eff  + c * 2048 + o1)[0];
    const float4 dke0 = reinterpret_cast<const float4*>(dk_eff + c * 2048 + o0)[0];
    const float4 dke1 = reinterpret_cast<const float4*>(dk_eff + c * 2048 + o1)[0];

    const float y00 = xf00.x + dke0.x * xf00.x + ge0.x * (d0.x * d_mult);
    const float y01 = xf00.y + dke0.y * xf00.y + ge0.y * (d0.y * d_mult);
    const float y02 = xf01.x + dke0.z * xf01.x + ge0.z * (d0.z * d_mult);
    const float y03 = xf01.y + dke0.w * xf01.y + ge0.w * (d0.w * d_mult);

    const float y10 = xf10.x + dke1.x * xf10.x + ge1.x * (d1.x * d_mult);
    const float y11 = xf10.y + dke1.y * xf10.y + ge1.y * (d1.y * d_mult);
    const float y12 = xf11.x + dke1.z * xf11.x + ge1.z * (d1.z * d_mult);
    const float y13 = xf11.y + dke1.w * xf11.y + ge1.w * (d1.w * d_mult);

    __nv_bfloat162 ob0[2] = { __floats2bfloat162_rn(y00, y01), __floats2bfloat162_rn(y02, y03) };
    __nv_bfloat162 ob1[2] = { __floats2bfloat162_rn(y10, y11), __floats2bfloat162_rn(y12, y13) };
    uint2 uo0, uo1;
    memcpy(&uo0, ob0, sizeof(uint2));
    memcpy(&uo1, ob1, sizeof(uint2));
    reinterpret_cast<uint2*>(h_inout + base_8k + o0)[0] = uo0;
    reinterpret_cast<uint2*>(h_inout + base_8k + o1)[0] = uo1;
}

// Optional LoopCD-Hidden global ratio-preserving extrapolation across [M, 8192]:
//   h_cd = mf + omega * (mf - rf), matched to global per-token RMS of mf.
__global__ void q4_loop_cd_hidden_k(
    __nv_bfloat16* __restrict__ m_prev,         // [M, 8192] in/out
    const __nv_bfloat16* __restrict__ m_ref,    // [M, 8192]
    float omega,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (32 elements = 8 x BF16x4 per thread across 8192)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int64_t base = static_cast<int64_t>(m) * 8192;
    float mf_reg[32];
    float cd_reg[32];
    float ref_sq = 0.0f, src_sq = 0.0f;

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int off = g * 1024 + tid * 4;
        const uint2 um = reinterpret_cast<const uint2*>(m_prev + base + off)[0];
        const uint2 ur = reinterpret_cast<const uint2*>(m_ref  + base + off)[0];
        const __nv_bfloat162* bm = reinterpret_cast<const __nv_bfloat162*>(&um);
        const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&ur);
        const float2 mf0 = __bfloat1622float2(bm[0]), mf1 = __bfloat1622float2(bm[1]);
        const float2 rf0 = __bfloat1622float2(br[0]), rf1 = __bfloat1622float2(br[1]);
        mf_reg[g * 4 + 0] = mf0.x; mf_reg[g * 4 + 1] = mf0.y;
        mf_reg[g * 4 + 2] = mf1.x; mf_reg[g * 4 + 3] = mf1.y;
        cd_reg[g * 4 + 0] = mf0.x + omega * (mf0.x - rf0.x);
        cd_reg[g * 4 + 1] = mf0.y + omega * (mf0.y - rf0.y);
        cd_reg[g * 4 + 2] = mf1.x + omega * (mf1.x - rf1.x);
        cd_reg[g * 4 + 3] = mf1.y + omega * (mf1.y - rf1.y);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ref_sq += mf_reg[g * 4 + j] * mf_reg[g * 4 + j];
            src_sq += cd_reg[g * 4 + j] * cd_reg[g * 4 + j];
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        ref_sq += __shfl_xor_sync(0xffffffffu, ref_sq, mask);
        src_sq += __shfl_xor_sync(0xffffffffu, src_sq, mask);
    }
    __shared__ float s_ref[8], s_src[8];
    if (lane == 0) {
        s_ref[wid] = ref_sq;
        s_src[wid] = src_sq;
    }
    __syncthreads();
    float tot_ref = s_ref[lane & 7];
    float tot_src = s_src[lane & 7];
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        tot_ref += __shfl_xor_sync(0xffffffffu, tot_ref, mask);
        tot_src += __shfl_xor_sync(0xffffffffu, tot_src, mask);
    }
    const float scale = sqrtf(tot_ref * (1.0f / 8192.0f) + 1e-6f) * rsqrtf(tot_src * (1.0f / 8192.0f) + 1e-6f);

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int off = g * 1024 + tid * 4;
        __nv_bfloat162 ob[2] = {
            __floats2bfloat162_rn(cd_reg[g * 4 + 0] * scale, cd_reg[g * 4 + 1] * scale),
            __floats2bfloat162_rn(cd_reg[g * 4 + 2] * scale, cd_reg[g * 4 + 3] * scale)
        };
        uint2 uo;
        memcpy(&uo, ob, sizeof(uint2));
        reinterpret_cast<uint2*>(m_prev + base + off)[0] = uo;
    }
}

struct LoopedQwen4Adapter {
    static constexpr int CORE_START = 12;
    static constexpr int CORE_END   = 28; // 16 layers: L12..27 (12 GDN + 4 QSA)
    static constexpr int MAX_EXTRA_PASSES = 4; // supports T up to 5
    static constexpr int NUM_MIXERS = 4;       // QSA layers 15, 19, 23, 27

    bool loaded = false;
    int num_passes = 1;
    bool delta_rms_match = true;
    float loop_cd_omega = 0.0f;
    bool loop_cd_ref_first = true; // "first" (m_0) in ckpt_best.json; false -> "prev" (m_{T-2})

    // Shared adapter weights on GPU (FP32)
    float* d_ws_norm_s_w = nullptr; // [8192]
    float* d_ws_norm_a_w = nullptr; // [8192]
    float* d_ws_entry_a  = nullptr; // [128, 16384]
    float* d_ws_entry_b  = nullptr; // [8192, 128]

    // Per-extra-pass pre-folded WorkspaceEntry gates [e = 0..num_passes-2]
    float* d_ws_gs_eff[MAX_EXTRA_PASSES] = {nullptr};
    float* d_ws_gm_eff[MAX_EXTRA_PASSES] = {nullptr};

    // 4 Cross-Pass Mixers at layers {15, 19, 23, 27} (m = 0..3)
    float* d_mx_norm_w[NUM_MIXERS] = {nullptr}; // [8192]
    float* d_mx_a[NUM_MIXERS]      = {nullptr}; // [128, 8192]
    float* d_mx_b[NUM_MIXERS]      = {nullptr}; // [8192, 128]
    float* d_mx_g_eff[MAX_EXTRA_PASSES][NUM_MIXERS]  = {{nullptr}};
    float* d_mx_dk_eff[MAX_EXTRA_PASSES][NUM_MIXERS] = {{nullptr}};

    // Scratch buffers [max_m, ...] allocated once for CUDA-Graph invariance
    __nv_bfloat16* d_anchor = nullptr; // [max_m, 8192]
    __nv_bfloat16* d_m_ref  = nullptr; // [max_m, 8192]
    __nv_bfloat16* d_m_prev = nullptr; // [max_m, 8192]
    float* d_cat_f32        = nullptr; // [max_m, 16384]
    float* d_rms_a          = nullptr; // [max_m, 4]
    float* d_mid_f32        = nullptr; // [max_m, 128]
    float* d_del_f32        = nullptr; // [max_m, 8192]

    static int mixer_idx_for_layer(int layer) {
        switch (layer) {
            case 15: return 0;
            case 19: return 1;
            case 23: return 2;
            case 27: return 3;
            default: return -1;
        }
    }

    bool has_mixer(int layer) const {
        return loaded && (num_passes > 1) && (mixer_idx_for_layer(layer) >= 0);
    }

    static bool extract_st_f32(
        const std::string& hdr, const uint8_t* payload, size_t payload_len,
        const std::string& key, size_t expected_elems, std::vector<float>& out
    ) {
        const std::string needle = "\"" + key + "\"";
        size_t pos = hdr.find(needle);
        if (pos == std::string::npos) return false;
        size_t dop = hdr.find("\"data_offsets\"", pos + needle.size());
        if (dop == std::string::npos) return false;
        size_t lb = hdr.find('[', dop);
        size_t cm = (lb != std::string::npos) ? hdr.find(',', lb) : std::string::npos;
        size_t rb = (cm != std::string::npos) ? hdr.find(']', cm) : std::string::npos;
        if (rb == std::string::npos) return false;
        const size_t s_off = static_cast<size_t>(std::strtoull(hdr.c_str() + lb + 1, nullptr, 10));
        const size_t e_off = static_cast<size_t>(std::strtoull(hdr.c_str() + cm + 1, nullptr, 10));
        if (e_off < s_off || e_off > payload_len || (e_off - s_off) != expected_elems * sizeof(float)) {
            fprintf(stderr, "[LoopedQwen4] Tensor '%s' size mismatch: got %zu B, expected %zu B\n",
                    key.c_str(), e_off - s_off, expected_elems * sizeof(float));
            return false;
        }
        out.resize(expected_elems);
        std::memcpy(out.data(), payload + s_off, expected_elems * sizeof(float));
        return true;
    }

    static void ensure_one_centered_norm(std::vector<float>& w) {
        double sum = 0.0;
        for (float v : w) sum += static_cast<double>(v);
        const double mean = sum / std::max<size_t>(1, w.size());
        if (std::fabs(mean) < 0.5) {
            for (float& v : w) v += 1.0f;
        }
    }

    template <typename T>
    static void upload_vec(T** dst, const std::vector<T>& src) {
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(dst), src.size() * sizeof(T)));
        ENG_CUDA_CHECK(cudaMemcpy(*dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    bool load(const std::string& ckpt_path, int passes, size_t max_m, float cd_omega = 0.0f, bool cd_ref_first = true) {
        num_passes = std::max(1, std::min(1 + MAX_EXTRA_PASSES, passes));
        loop_cd_omega = cd_omega;
        loop_cd_ref_first = cd_ref_first;
        if (num_passes <= 1 || ckpt_path.empty()) {
            loaded = false;
            return true;
        }

        std::ifstream ifs(ckpt_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            fprintf(stderr, "[LoopedQwen4] FATAL: failed to open %s\n", ckpt_path.c_str());
            return false;
        }
        const size_t fsize = static_cast<size_t>(ifs.tellg());
        if (fsize < 16) return false;
        ifs.seekg(0, std::ios::beg);
        uint64_t hdr_len = 0;
        ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (8 + hdr_len > fsize) return false;
        std::string hdr(hdr_len, '\0');
        ifs.read(&hdr[0], hdr_len);
        const size_t payload_len = fsize - 8 - hdr_len;
        std::vector<uint8_t> payload(payload_len);
        ifs.read(reinterpret_cast<char*>(payload.data()), payload_len);

        std::vector<float> norm_a, norm_s, entry_a, entry_b;
        std::vector<float> gs_base, gs_pass, gs_rem, gm_base, gm_pass, gm_rem;
        if (!extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.norm_a.weight", 8192, norm_a) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.norm_s.weight", 8192, norm_s) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.entry_a", 128ull * 16384ull, entry_a) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.entry_b", 8192ull * 128ull, entry_b) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_state_base", 8192, gs_base) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_state_pass", 7ull * 8192ull, gs_pass) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_state_rem",  7ull * 8192ull, gs_rem)  ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_mix_base",   8192, gm_base) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_mix_pass",   7ull * 8192ull, gm_pass) ||
            !extract_st_f32(hdr, payload.data(), payload_len, "workspace_entry.g_mix_rem",    7ull * 8192ull, gm_rem)) {
            fprintf(stderr, "[LoopedQwen4] FATAL: missing workspace_entry tensors in %s\n", ckpt_path.c_str());
            return false;
        }
        ensure_one_centered_norm(norm_a);
        ensure_one_centered_norm(norm_s);
        upload_vec(&d_ws_norm_a_w, norm_a);
        upload_vec(&d_ws_norm_s_w, norm_s);
        upload_vec(&d_ws_entry_a,  entry_a);
        upload_vec(&d_ws_entry_b,  entry_b);

        // max_trained_passes = 3 -> T_max = 3 -> max_slot = max(0, 3 - 2) = 1
        constexpr int MAX_SLOT = 1;
        for (int p = 1; p < num_passes; ++p) {
            const int e = p - 1;
            const int pi = std::max(0, std::min(p - 1, MAX_SLOT));
            const int ri = std::max(0, std::min(num_passes - 1 - p, MAX_SLOT));
            std::vector<float> gs_eff(8192), gm_eff(8192);
            for (int j = 0; j < 8192; ++j) {
                const float gsv = gs_base[j] + gs_pass[pi * 8192 + j] + gs_rem[ri * 8192 + j];
                const float gmv = gm_base[j] + gm_pass[pi * 8192 + j] + gm_rem[ri * 8192 + j];
                gs_eff[j] = std::tanh(gsv);
                gm_eff[j] = delta_rms_match ? std::tanh(gmv) : gmv;
            }
            upload_vec(&d_ws_gs_eff[e], gs_eff);
            upload_vec(&d_ws_gm_eff[e], gm_eff);
        }

        const int mix_lids[NUM_MIXERS] = {15, 19, 23, 27};
        for (int m = 0; m < NUM_MIXERS; ++m) {
            const int lid = mix_lids[m];
            const int step = lid - CORE_START;
            std::string pfx = "cross_pass_mixers." + std::to_string(lid) + ".";
            if (hdr.find("\"" + pfx + "gamma\"") == std::string::npos) {
                pfx = "core_steps." + std::to_string(step) + ".mixer.";
            }
            std::vector<float> mnw, ma, mb, gam, gamp, gamr, dk, dkp, dkr;
            if (!extract_st_f32(hdr, payload.data(), payload_len, pfx + "norm.weight", 8192, mnw) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "mix_a",       128ull * 8192ull, ma) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "mix_b",       8192ull * 128ull, mb) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "gamma",       8192, gam) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "gamma_pass",  7ull * 8192ull, gamp) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "gamma_rem",   7ull * 8192ull, gamr) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "delta_kappa", 8192, dk) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "dkappa_pass", 7ull * 8192ull, dkp) ||
                !extract_st_f32(hdr, payload.data(), payload_len, pfx + "dkappa_rem",  7ull * 8192ull, dkr)) {
                fprintf(stderr, "[LoopedQwen4] FATAL: missing mixer tensors for L%d (%s)\n", lid, pfx.c_str());
                return false;
            }
            ensure_one_centered_norm(mnw);
            upload_vec(&d_mx_norm_w[m], mnw);
            upload_vec(&d_mx_a[m],      ma);
            upload_vec(&d_mx_b[m],      mb);

            for (int p = 1; p < num_passes; ++p) {
                const int e = p - 1;
                const int pi = std::max(0, std::min(p - 1, MAX_SLOT));
                const int ri = std::max(0, std::min(num_passes - 1 - p, MAX_SLOT));
                std::vector<float> ge(8192), dke(8192);
                for (int j = 0; j < 8192; ++j) {
                    const float gv  = gam[j] + gamp[pi * 8192 + j] + gamr[ri * 8192 + j];
                    const float dkv = dk[j]  + dkp[pi * 8192 + j]  + dkr[ri * 8192 + j];
                    ge[j]  = delta_rms_match ? std::tanh(gv)  : gv;
                    dke[j] = delta_rms_match ? std::tanh(dkv) : dkv;
                }
                upload_vec(&d_mx_g_eff[e][m],  ge);
                upload_vec(&d_mx_dk_eff[e][m], dke);
            }
        }

        // Allocate fixed-address scratch buffers for M <= max_m
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_anchor),  max_m * 8192ull * sizeof(__nv_bfloat16)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_m_ref),   max_m * 8192ull * sizeof(__nv_bfloat16)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_m_prev),  max_m * 8192ull * sizeof(__nv_bfloat16)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cat_f32), max_m * 16384ull * sizeof(float)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rms_a),   max_m * 4ull * sizeof(float)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_mid_f32), max_m * 128ull * sizeof(float)));
        ENG_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_del_f32), max_m * 8192ull * sizeof(float)));

        loaded = true;
        fprintf(stderr, "[LoopedQwen4] Active: T=%d passes (effective %dL, core L%d..%d, 4 QSA mixers, cd_omega=%.3f) from %s\n",
                num_passes, 40 + 16 * (num_passes - 1), CORE_START, CORE_END - 1, loop_cd_omega, ckpt_path.c_str());
        return true;
    }

    static void copy_h_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int M, cudaStream_t stream) {
        const int64_t n_elems = static_cast<int64_t>(M) * 8192;
        const int blocks = static_cast<int>(((n_elems >> 3) + 255) / 256);
        q4_loop_copy_bf16_k<<<blocks, 256, 0, stream>>>(src, dst, n_elems);
    }

    void run_workspace_entry(int extra_pass_idx, __nv_bfloat16* h_out, int M, cudaStream_t stream) const {
        q4_loop_ws_prep_k<<<dim3(4, M), 256, 0, stream>>>(
            d_anchor, d_m_prev, d_ws_norm_s_w, d_ws_norm_a_w, d_cat_f32, d_rms_a, M);
        q4_loop_proj_down_r128_k<16384><<<dim3(128, (M + 7) / 8), 256, 0, stream>>>(
            d_cat_f32, d_ws_entry_a, d_mid_f32, M);
        q4_loop_proj_up_r128_k<<<dim3(1024, (M + 15) / 16), 256, 0, stream>>>(
            d_mid_f32, d_ws_entry_b, d_del_f32, M);
        q4_loop_ws_finish_k<<<dim3(4, M), 256, 0, stream>>>(
            d_anchor, d_cat_f32, d_rms_a, d_del_f32,
            d_ws_gs_eff[extra_pass_idx], d_ws_gm_eff[extra_pass_idx],
            h_out, M, delta_rms_match ? 1 : 0);
    }

    void run_cross_pass_mixer(int extra_pass_idx, int layer, __nv_bfloat16* h_inout, int M, cudaStream_t stream) const {
        const int m = mixer_idx_for_layer(layer);
        if (m < 0) return;
        q4_loop_mixer_norm_k<<<dim3(4, M), 256, 0, stream>>>(
            d_m_prev, d_mx_norm_w[m], d_cat_f32, M);
        q4_loop_proj_down_r128_k<8192><<<dim3(128, (M + 7) / 8), 256, 0, stream>>>(
            d_cat_f32, d_mx_a[m], d_mid_f32, M);
        q4_loop_proj_up_r128_k<<<dim3(1024, (M + 15) / 16), 256, 0, stream>>>(
            d_mid_f32, d_mx_b[m], d_del_f32, M);
        q4_loop_mixer_finish_k<<<dim3(4, M), 256, 0, stream>>>(
            h_inout, d_del_f32, d_mx_g_eff[extra_pass_idx][m], d_mx_dk_eff[extra_pass_idx][m],
            M, delta_rms_match ? 1 : 0);
    }

    void run_loop_cd_hidden(__nv_bfloat16* h_inout, int M, cudaStream_t stream) const {
        if (std::fabs(loop_cd_omega) < 1e-7f) return;
        q4_loop_cd_hidden_k<<<M, 256, 0, stream>>>(h_inout, d_m_ref, loop_cd_omega, M);
    }
};

} // namespace q4_eng
