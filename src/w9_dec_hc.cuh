
#pragma once
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace q4_eng {
struct W9Hc {
    int M, tap_idx;
    float eps;
    __nv_bfloat16 *h, *inj, *hn, *x, *tap;
    const __nv_bfloat16 *y, *nw, *wi;
    const uint4 *wd, *wu;
    const __half *rd, *ru;
    const uint32_t *lut;
    __half2 *h2, *low, *xh, *xhad;
    float *sc, *down, *dots, *low_sc, *xs, *xhad_sc;
    __nv_fp8_e4m3* xf;
    const float* sk;
    const __half* sk_rs;
    int splits;
    const __nv_bfloat16* slots;
    const int32_t* ids;
    const float *shared_y, *gate;
};

// Two logical 256-thread blocks in one physical block. A row occupies both
// halves or neither, so every physical CTA barrier has 512 participants.
__device__ __forceinline__ uint4 w9_hc_residual(
        const W9Hc& a, int m, int b, int tid, int h_off) {
    auto* h_io = a.h;
    if (!a.y) return reinterpret_cast<const uint4*>(h_io + h_off)[tid];
    const int M = a.M, y_off = m*2048, y_part_sk = a.splits;
    const auto *y_in = a.y, *inj = a.inj, *moe_slots = a.slots;
    const auto *y_part3 = a.sk, *sh_down_f32 = a.shared_y, *sh_gate_sig = a.gate;
    const auto *moe_tids = a.ids;
    const auto *y_part2_rs = a.sk_rs;
    const uint4 rs_pre = y_part2_rs ? reinterpret_cast<const uint4*>(y_part2_rs)[tid]
                                    : make_uint4(0, 0, 0, 0);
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
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 hf = __bfloat1622float2(hb[i]);
        float2 yf = __bfloat1622float2(yb[i]);
        float p0 = __bfloat162float(__float2bfloat16_rn(yf.x * iw));
        float p1 = __bfloat162float(__float2bfloat16_rn(yf.y * iw));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(hf.x + p0, hf.y + p1);
        oh[i] = b2;
    }

    reinterpret_cast<uint4*>(h_io + h_off)[tid] = out_h;
    return out_h;
}

__device__ __forceinline__ void w9_hc_norm(const W9Hc& src, float* tmp, int linear_block) {
    const int tid = threadIdx.x & 255, lane = tid & 31, wid = tid >> 5;
    const int m = linear_block >> 1, b = 2*(linear_block & 1) + (threadIdx.x >> 8);
    const int off = m*8192 + b*2048;
    const uint4 xv = w9_hc_residual(src, m, b, tid, off);
    const auto* norm_w = src.nw;
    auto* hn_bf16 = src.hn;
    auto* hn_h2 = src.h2;
    auto* hn_sc4 = src.sc;
    // HC-QTIP has no reader of the FP8 copy of HN. Optional FP8 X is
    // independently emitted by W_up.
    __nv_fp8_e4m3* const hn_fp8 = nullptr;
    const float eps = src.eps, inv_fp8_scale = 1.f;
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
    float* sw = tmp;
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
        float* sw_am = tmp + 8;
        {
            float* s_yf = tmp + 16;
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
        }
    }
}

// Four logical W6 CTAs (128 threads each) per block. Each group owns a
// 16-row tile, retaining all eight 1024-element split boundaries.
template<int MT, bool staged=false>
__device__ __forceinline__ void w9_hc_down(const W9Hc& a, float* tmp, const uint32_t* lut,
                                         const uint4* panel=nullptr) {
    const int tid = threadIdx.x & 127, lane = tid & 31, wid = tid >> 5;
    const int group = threadIdx.x >> 7;
    const int bx = (blockIdx.x & 3)*4 + group, sp = blockIdx.x >> 2;
    const int k0 = sp*32 + wid*8;
    auto partial = reinterpret_cast<float (*)[128]>(tmp + group*512);
    float acc[MT][4];
    w6_hc_gemm<1, MT, true>(staged?panel:a.wd, a.h2, lut,
        staged?int(threadIdx.x>>5)*8:bx*256+k0, k0, a.M, acc);
    #pragma unroll
    for (int t=0; t<MT; ++t) {
        if (t) __syncthreads();
        #pragma unroll
        for (int i=0; i<4; ++i)
            partial[wid][((lane&3)*2+(i&1))*16+(lane>>2)+8*(i>>1)] = acc[t][i];
        __syncthreads();
        const int m = t*8 + (tid>>4), r = bx*16 + (tid&15);
        if (m<a.M) {
            const float sum = (partial[0][tid]+partial[1][tid]) +
                              (partial[2][tid]+partial[3][tid]);
            a.down[(sp*a.M+m)*256+r] = sum*__half2float(a.rd[r])*a.sc[m*4+(sp>>1)];
        }
    }
}

// The other 16 CTAs cover 8 token residues x 8 K splits x 4 outputs.
// Scalar accumulation avoids the dynamically indexed 24-element array in W6.
__device__ __forceinline__ void w9_hc_inject(const W9Hc& a) {
    const int warp = (int(blockIdx.x)-32)*16 + (threadIdx.x>>5);
    const int sp = (warp>>2)&7, b = warp&3, lane = threadIdx.x&31;
    const int col = sp*128 + lane;
    const auto* wp = reinterpret_cast<const uint4*>(a.wi) + b*1024 + col;
    uint4 w[4];
    #pragma unroll
    for (int k=0; k<4; ++k) w[k] = eng_ld_cs_u4(wp+32*k);
    #pragma unroll 1
    for (int m=warp>>5; m<a.M; m+=8) {
        float dot = 0.f;
        #pragma unroll
        for (int k=0; k<4; ++k) {
            const uint4 v = reinterpret_cast<const uint4*>(a.hn)[m*1024+col+32*k];
            const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&w[k]);
            const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&v);
            // W6 accumulates columns 7..0 in each vector, then adds the
            // four vector results in ascending k before its XOR reduction.
            float vdot;
            #pragma unroll
            for (int i=3; i>=0; --i) {
                const float2 wi = __bfloat1622float2(wb[i]);
                const float2 xi = __bfloat1622float2(xb[i]);
                vdot = i==3 ? wi.y*xi.y : fmaf(wi.y,xi.y,vdot);
                vdot = fmaf(wi.x,xi.x,vdot);
            }
            dot += vdot;
        }
        const float sum = eng_warp_sum(dot);
        if (!lane) a.dots[(sp*a.M+m)*4+b] = sum;
    }
}

template<bool odd=false>
__device__ __forceinline__ void w9_hc_reduce(const W9Hc& src, float* tmp) {
    const int tid = threadIdx.x & 255, lane = tid & 31, wid = tid >> 5;
    // With seven rows the last half CTA still participates in all barriers.
    // Reuse a valid source for those lanes and suppress all their stores.
    const int row = blockIdx.x*2 + (threadIdx.x >> 8), M = src.M;
    const bool live = !odd || row<M;
    const int m = live ? row : 0;
    const float* part_down = src.down;
    const float* part_inj = src.wi ? src.dots : nullptr;
    auto* u_h2 = src.low;
    auto* u_sc = src.low_sc;
    auto* hc_inj = src.inj;
    const int64_t sp_stride = static_cast<int64_t>(M) * 256;
    const int64_t row_off   = static_cast<int64_t>(m) * 256 + tid;
    float s0 = part_down[0 * sp_stride + row_off] + part_down[1 * sp_stride + row_off];
    float s1 = part_down[2 * sp_stride + row_off] + part_down[3 * sp_stride + row_off];
    float s2 = part_down[4 * sp_stride + row_off] + part_down[5 * sp_stride + row_off];
    float s3 = part_down[6 * sp_stride + row_off] + part_down[7 * sp_stride + row_off];
    float v = __bfloat162float(__float2bfloat16_rn((s0 + s1) + (s2 + s3)));

    float v_div4 = __bfloat162float(__float2bfloat16_rn(v * 0.25f));
    float yf = __bfloat162float(__float2bfloat16_rn(eng_silu(v_div4)));

    float* sw = tmp;
    {
        float* s_u = tmp + 8;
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
                if (live) u_sc[m] = sc;
            }
        }
        __syncthreads();
        if (wid < 4) {
            const float inv_sc = 1.0f / sw[0];
            const float as = a * inv_sc, bs = b * inv_sc;
            const float ap = __shfl_xor_sync(0xffffffffu, as, 1);
            const float bp = __shfl_xor_sync(0xffffffffu, bs, 1);
            if (live && (lane & 1) == 0) {
                __half2* dst = u_h2 + static_cast<int64_t>(m) * 128 + wid * 32;
                dst[lane >> 1]      = __floats2half2_rn(as, ap);
                dst[16 + (lane >> 1)] = __floats2half2_rn(bs, bp);
            }
        }
    }
    if (live && part_inj && hc_inj && tid < 4) {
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

template<int M_TILES>
__device__ __forceinline__ void w9_hc_up(const W9Hc& src, float* tmp, const uint32_t* lut) {
    constexpr int MODE = 1;
    const int M = src.M, tap_idx = src.tap_idx;
    auto* hc_low_h2 = src.low;
    auto* hc_low_sc = src.low_sc;
    const auto* w_up_q = src.wu;
    const auto* w_up_rs = src.ru;
    auto *hn_bf = src.hn, *x_bf16 = src.x, *tap_feats = src.tap;
    auto *x_h2 = src.xh, *x_had_h2 = src.xhad;
    auto *x_sc = src.xs, *x_had_sc = src.xhad_sc;
    auto* x_fp8 = src.xf;


    const int blk64=blockIdx.x,tid=threadIdx.x,wid=tid>>5,lane=tid&31;
    const int n16=(wid>>2)*128+blk64*4+(wid&3);
    auto s_X = reinterpret_cast<__half2 (*)[132]>(tmp);
    float* s_out = tmp + M_TILES * 8 * 132;
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m<M?reinterpret_cast<const uint4*>(hc_low_h2+m*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4];
    w6_hc_gemm<MODE,M_TILES,false>(w_up_q,&s_X[0][0],lut,n16*8,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0;t<M_TILES;++t) {
        if (t) __syncthreads();
        #pragma unroll
        for(int i=0;i<4;++i)
            s_out[(wid>>1)*256+((lane&3)*2+(i&1))*32+16*(wid&1)+(lane>>2)+8*(i>>1)]=acc[t][i];
        __syncthreads();
        // First eight warps own one full 64-wide output row each.
        const int m_base=t*8, m_cnt=min(8,M-m_base);
        if (wid < m_cnt) {
            const int m = m_base + wid;
            const float xsc = hc_low_sc[m];
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float rs0 = __half2float(w_up_rs[sb * 2048 + ch0]);
                const float rs1 = __half2float(w_up_rs[sb * 2048 + ch1]);
                const float lg0 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 0) * 256 + wid * 32 + lane] * rs0 * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 1) * 256 + wid * 32 + lane] * rs1 * xsc));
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
    }
}

// Stage scratch in FP32 words. Combine 2*(2048+16), down 4*512,
// reduction 2*(256+8), up MT*8*132 + 8*256. Maximum 33,280 B with LUT at MT=4.
constexpr int W9_HC_TMP = 24*132 + 8*256;
constexpr int W11_HC_TMP32 = 32*132 + 8*256;
static_assert((W11_HC_TMP32+2048)*4 <= 48*1024, "HC static SMEM overflow");
template<int MT>
__global__ void __launch_bounds__(512, 1) w9_dec_hc_k(const __grid_constant__ W9Hc src) {
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) float tmp[MT==4 ? W11_HC_TMP32 : W9_HC_TMP];
    const auto grid = cooperative_groups::this_grid();
    const int block = blockIdx.x, half_block = threadIdx.x >> 8;
    w6_hc_lut<1, 512>(lut, src.lut);
    if constexpr (MT==4) {
        // 64 logical blocks. CTAs 0..15 reuse their scratch for rows 24..31.
        #pragma unroll 1
        for (int work=block; work<2*src.M; work+=48) {
            if (work>=48) __syncthreads();
            w9_hc_norm(src, tmp + half_block*2064, work);
        }
    } else if (block < 2*src.M) w9_hc_norm(src, tmp + half_block*2064, block);
    grid.sync(); // publish HN, H2 and scales before either projection
    if (block < 32) w9_hc_down<MT>(src, tmp, lut);
    else if (src.wi) w9_hc_inject(src);
    grid.sync(); // publish split partials and finish consuming old injection
    if (block < (src.M+int(MT==1))/2) w9_hc_reduce<MT==1>(src, tmp + half_block*264);
    grid.sync(); // all low rows available to every W_up block
    if (block < 32) w9_hc_up<MT>(src, tmp, lut);
}

template<int M_TILES,bool staged=false>
__device__ __forceinline__ void w12_hc_up(const W9Hc& src, float* tmp, const uint32_t* lut,
                                          const uint4* panel=nullptr) {
    constexpr int MODE = 1;
    const int M = src.M, tap_idx = src.tap_idx;
    auto* hc_low_h2 = src.low;
    auto* hc_low_sc = src.low_sc;
    const auto* w_up_q = src.wu;
    const auto* w_up_rs = src.ru;
    auto *hn_bf = src.hn, *x_bf16 = src.x, *tap_feats = src.tap;
    auto *x_h2 = src.xh, *x_had_h2 = src.xhad;
    auto *x_sc = src.xs, *x_had_sc = src.xhad_sc;
    auto* x_fp8 = src.xf;


    const int blk64=blockIdx.x,tid=threadIdx.x,wid=tid>>5,lane=tid&31;
    const int n16=(wid>>2)*128+blk64*4+(wid&3);
    auto s_X = reinterpret_cast<__half2 (*)[132]>(tmp);
    float* s_out = tmp + M_TILES * 8 * 132;
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m<M?reinterpret_cast<const uint4*>(hc_low_h2+m*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4];
    w6_hc_gemm<MODE,M_TILES,false>(staged?panel:w_up_q,&s_X[0][0],lut,(staged?wid:n16)*8,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0; t<M_TILES; t+=2) {
        if (t) __syncthreads();
        #pragma unroll
        for (int row=0;row<2;++row) if (t+row<M_TILES) {
            #pragma unroll
            for(int i=0;i<4;++i)
                s_out[row*2048+(wid>>1)*256+((lane&3)*2+(i&1))*32+16*(wid&1)+(lane>>2)+8*(i>>1)]=acc[t+row][i];
        }
        __syncthreads();
        const int m=t*8+wid;
        if (m<M) {
            const float* const row_out = s_out+(wid>>3)*2048+(wid&7)*32;
            const float xsc = hc_low_sc[m];
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float rs0 = __half2float(w_up_rs[sb * 2048 + ch0]);
                const float rs1 = __half2float(w_up_rs[sb * 2048 + ch1]);
                const float lg0 = __bfloat162float(__float2bfloat16_rn(row_out[(sb * 2 + 0) * 256 + lane] * rs0 * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(row_out[(sb * 2 + 1) * 256 + lane] * rs1 * xsc));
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
    }
}

template<int MT>
__global__ void __launch_bounds__(512, 1) w12_dec_hc_k(const __grid_constant__ W9Hc src) {
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) float tmp[MT*8*132 + 4096];
    const auto grid = cooperative_groups::this_grid();
    const int block = blockIdx.x, half_block = threadIdx.x >> 8;
    if (block>=32 && MT<=3) {
        for(int line=(block-32)*512+threadIdx.x;line<49152;line+=16*512)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(src.wd+line*2));
    }
    w6_hc_lut<1, 512>(lut, src.lut);
    if constexpr (MT==4) {
        // 64 logical blocks. CTAs 0..15 reuse their scratch for rows 24..31.
        #pragma unroll 1
        for (int work=block; work<2*src.M; work+=48) {
            if (work>=48) __syncthreads();
            w9_hc_norm(src, tmp + half_block*2064, work);
        }
    } else if (block < 2*src.M) w9_hc_norm(src, tmp + half_block*2064, block);
    grid.sync(); // publish HN, H2 and scales before either projection
    if (block < 32) w9_hc_down<MT>(src, tmp, lut);
    else if (src.wi) w9_hc_inject(src);
    grid.sync(); // publish split partials and finish consuming old injection
    if (block>=16) {
        #pragma unroll
        for(int n=0;n<3;++n) {
            const int line=((block-16)*3+n)*512+threadIdx.x;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(src.wu+line*2));
        }
    }
    if (block < src.M/2) w9_hc_reduce(src, tmp + half_block*264);
    grid.sync(); // all low rows available to every W_up block
    if (block < 32) w12_hc_up<MT>(src, tmp, lut);
}

// Overlap loading complete 6-bit W6 panels with independent work. The
// cooperative grid stays at one 512-thread CTA per SM. Each of the 16
// warps stages 8 K32 fragments containing 3 planes of 32 words each.
template<bool Down>
__device__ __forceinline__ void w18_hc_copy(uint4* panel,const uint4* weight) {
    const int b=blockIdx.x, t=threadIdx.x, w=t>>5;
    const int first=Down ? ((b&3)*4+(w>>2))*32+(b>>2)*4+(w&3) :
                           (w>>2)*128+b*4+(w&3);
    #pragma unroll
    for(int i=0;i<6;++i) {
        const int off=i*32+(t&31);
        eng_cp_async_cg_16(panel+w*192+off,weight+first*192+off,true);
    }
    eng_cp_async_commit();
}

template<int MT>
__global__ void __launch_bounds__(512,1) w18_hc_k(const __grid_constant__ W9Hc a) {
    extern __shared__ uint4 panel[];
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) float tmp[MT*8*132+4096];
    const int b=blockIdx.x, half=threadIdx.x>>8;
    const auto grid=cooperative_groups::this_grid();
    if(b<32) w18_hc_copy<true>(panel,a.wd);
    w6_hc_lut<1,512>(lut,a.lut);
    if(b<2*a.M) w9_hc_norm(a,tmp+half*2064,b);
    if(b<32) eng_cp_async_wait<0>();
    grid.sync();
    if(b<32) {
        w9_hc_down<MT,true>(a,tmp,lut,panel);
        __syncthreads();
        w18_hc_copy<false>(panel,a.wu);
    } else if(a.wi) w9_hc_inject(a);
    grid.sync();
    if(b<(a.M+1)/2) w9_hc_reduce<true>(a,tmp+half*264);
    if(b<32) eng_cp_async_wait<0>();
    grid.sync();
    if(b<32) w12_hc_up<MT,true>(a,tmp,lut,panel);
}

constexpr int W18_HC_PANEL=49152;
inline void w18_hc_init() {
    for(auto fn:{w18_hc_k<1>,w18_hc_k<2>}) {
        ENG_CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,W18_HC_PANEL));
        int active=0;
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,512,W18_HC_PANEL));
        if(!active) throw std::runtime_error("W18 HC cannot reside");
    }
}

inline bool w9_hc_width(int m) {
    if (m!=32) return m==8 || m==12 || m==16 || m==24;
    static const bool enabled=[] {
        const char* v=std::getenv("Q4_W11_HC32");
        return v && v[0]=='1' && !v[1];
    }();
    return enabled;
}

// Call exactly once during engine initialization, outside stream capture.
inline bool w9_hc_resident() {
    int device=0, coop=0, sm=0;
    ENG_CUDA_CHECK(cudaGetDevice(&device));
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device));
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    if (!coop) return false;
    for (auto fn : {w9_dec_hc_k<1>, w9_dec_hc_k<2>, w9_dec_hc_k<3>, w9_dec_hc_k<4>}) {
        if (fn==w9_dec_hc_k<4> && !w9_hc_width(32)) continue;
        cudaFuncAttributes f{};
        int active=0;
        ENG_CUDA_CHECK(cudaFuncGetAttributes(&f,fn));
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,512,0));
        std::fprintf(stderr, "[W9 HC] regs=%d shared=%zu local=%zu CTAs/SM=%d SMs=%d\n",
                     f.numRegs, f.sharedSizeBytes, f.localSizeBytes, active, sm);
        if (active*sm < 48 || f.sharedSizeBytes > 99*1024 || f.localSizeBytes) return false;
    }
    return true;
}

inline void w9_hc_launch(cudaStream_t stream, const W9Hc& src, bool paired=false, bool staged=false) {
    if (!w9_hc_width(src.M) && src.M!=7 && src.M!=10 && src.M!=14 && src.M!=20) throw std::logic_error("unsupported W9 HC width");
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(48);
    cfg.blockDim = dim3(512);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto fn = src.M<=8 ? w9_dec_hc_k<1> : src.M<=16 ? w9_dec_hc_k<2> :
              src.M<=24 ? w9_dec_hc_k<3> : w9_dec_hc_k<4>;
    if (paired && src.M>=12)
        fn=src.M<=16 ? w12_dec_hc_k<2> : src.M<=24 ? w12_dec_hc_k<3> : w12_dec_hc_k<4>;
    if(staged && src.M<=16) {
        cfg.dynamicSmemBytes=W18_HC_PANEL;
        fn=src.M<=8?w18_hc_k<1>:w18_hc_k<2>;
    }
    ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg,fn,src));
}
} // namespace q4_eng

namespace q4_eng {
inline void w12_hc_slabs(cudaStream_t st,const W9Hc& a) {
    if(a.M<64 || a.M>160 || a.M%32) throw std::invalid_argument("invalid HC slab count");
    w12_hc_down32_k<1,4><<<dim3(a.wi?17:16,8,a.M/32),128,0,st>>>(
        a.h2,a.sc,a.hn,a.wd,a.rd,a.lut,a.wi,a.down,a.wi?a.dots:nullptr,a.M);
    q4_hc_down_silu_reduce_k<<<a.M,256,0,st>>>(
        a.down,a.wi?a.dots:nullptr,a.low,a.low_sc,a.wi?a.inj:nullptr,a.M,true);
    w12_hc_up32_k<1,4><<<dim3(32,a.M/32),512,0,st>>>(
        a.low,a.low_sc,a.wu,a.ru,a.lut,a.hn,a.x,a.xh,a.xs,a.xhad,a.xhad_sc,a.tap,a.tap_idx,a.M,a.xf);
}
}
