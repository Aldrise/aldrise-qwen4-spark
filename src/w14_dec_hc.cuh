// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w9_dec_hc.cuh"

namespace q4_eng {
// Eight adjacent BF16-rounded values per lane, four 64-wide transforms
// per warp. Preserve q4_had64_warp's butterfly distances 32,1,2,4,8,16.
__device__ __forceinline__ void w14_hc_had64(float (&x)[8], __half2* out, float* scale) {
    const int tid=threadIdx.x, lane=tid&31, wid=tid>>5;
    #pragma unroll
    for(int i=0;i<8;++i) {
        float p=__shfl_xor_sync(0xffffffffu,x[i],4);
        x[i]=(lane&4) ? p-x[i] : x[i]+p;
    }
    #pragma unroll
    for(int step=1;step<8;step*=2) {
        #pragma unroll
        for(int i=0;i<8;++i) if(!(i&step)) {
            float a=x[i], b=x[i+step];
            x[i]=a+b; x[i+step]=a-b;
        }
    }
    #pragma unroll
    for(int step=1;step<=2;step*=2) {
        #pragma unroll
        for(int i=0;i<8;++i) {
            float p=__shfl_xor_sync(0xffffffffu,x[i],step);
            x[i]=(lane&step) ? p-x[i] : x[i]+p;
        }
    }
    float mag=0.f;
    #pragma unroll
    for(int i=0;i<8;++i) {
        x[i]*=0.125f;
        mag=fmaxf(mag,fabsf(x[i]));
    }
    #pragma unroll
    for(int i=16;i;i>>=1) mag=fmaxf(mag,__shfl_xor_sync(0xffffffffu,mag,i));
    __shared__ float sw[8];
    if (!lane) sw[wid]=mag;
    __syncthreads();
    float mx=lane<8 ? sw[lane] : 0.f;
    #pragma unroll
    for(int i=4;i;i>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,i));
    const float sc=fmaxf(__shfl_sync(0xffffffffu,mx,0)*(1.f/512.f),1.e-6f);
    if(!tid) *scale=sc;
    const float inv=1.f/sc;
    uint4 v;
    #pragma unroll
    for(int i=0;i<4;++i)
        reinterpret_cast<__half2*>(&v)[i]=__floats2half2_rn(x[i*2]*inv,x[i*2+1]*inv);
    reinterpret_cast<uint4*>(out)[tid]=v;
}
__global__ void w14_hc_norm_k(
    __nv_bfloat16* __restrict__ h_io,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ inj,          // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w,  // nullable [8192] (1 + w)
    __nv_bfloat16* __restrict__ next_hn_bf16,       // nullable [M, 8192]
    __nv_fp8_e4m3* __restrict__ unused_fp8,        // nullable [M, 8192]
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
    constexpr __nv_fp8_e4m3* next_hn_fp8 = nullptr;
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
        w14_hc_had64(nf_arr, next_hn_h2 + h_off/2, next_hn_sc4 + m*4+b);
    }
}

template<int MT>
__device__ __forceinline__ void w14_hc_tree_down(const W9Hc& a, float* tmp, const uint32_t* lut) {
    const int tid = threadIdx.x & 127, lane = tid & 31, wid = tid >> 5;
    const int group = threadIdx.x >> 7;
    const int bx = (blockIdx.x & 3)*4 + group, sp = blockIdx.x >> 2;
    const int k0 = sp*32 + wid*8;
    auto partial = reinterpret_cast<float (*)[128]>(tmp + group*512);
    float acc[MT][4];
    w6_hc_gemm<1, MT, true>(a.wd, a.h2, lut, bx*256+k0, k0, a.M, acc);
    #pragma unroll
    for (int t=0; t<MT; ++t) {
        if (t) __syncthreads();
        #pragma unroll
        for (int i=0; i<4; ++i)
            partial[wid][(((lane&3)*2+(i&1))*16+(lane>>2)+8*(i>>1))^((lane&3)*8)] = acc[t][i];
        __syncthreads();
        const int m = t*8 + (tid>>4), r = bx*16 + (tid&15);
        if (m<a.M) {
            const int index=tid^((tid>>5)*8);
            const float sum = (partial[0][index]+partial[1][index]) +
                              (partial[2][index]+partial[3][index]);
            a.down[(sp*a.M+m)*256+r] = sum*__half2float(a.rd[r])*a.sc[m*4+(sp>>1)];
        }
    }
}

__device__ __forceinline__ void w14_hc_winj(const W9Hc& a, int m0) {
    const int warp = (blockIdx.y*4)+(threadIdx.x>>5);
    const int sp = (warp>>2)&7, b = warp&3, lane = threadIdx.x&31;
    const int col = sp*128 + lane;
    const auto* wp = reinterpret_cast<const uint4*>(a.wi) + b*1024 + col;
    uint4 w[4];
    #pragma unroll
    for (int k=0; k<4; ++k) w[k] = eng_ld_cs_u4(wp+32*k);
    #pragma unroll 1
    for (int m=m0; m<m0+4; ++m) {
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

template<int M_TILES>
__device__ __forceinline__ void w14_hc_up(const W9Hc& src, float* tmp, const uint32_t* lut, int start=0) {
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
    float* s_out = tmp;
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m+start<M?reinterpret_cast<const uint4*>(hc_low_h2+(m+start)*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4];
    w6_hc_gemm<MODE,M_TILES,false>(w_up_q,&s_X[0][0],lut,n16*8,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0; t<M_TILES; t+=2) {
        __syncthreads(); // reuse the activation tile after every warp finishes MMA
        #pragma unroll
        for (int row=0;row<2;++row) if (t+row<M_TILES) {
            #pragma unroll
            for(int i=0;i<4;++i)
                s_out[row*2048+(wid>>1)*256+((lane&3)*2+(i&1))*32+((16*(wid&1)+(lane>>2)+8*(i>>1))^((lane&3)*8))]=acc[t+row][i];
        }
        __syncthreads();
        const int m=start+t*8+wid;
        if (m<M) {
            const float* const row_out = s_out+(wid>>3)*2048+(wid&7)*32;
            const int read_lane=lane^(((wid&7)>>1)*8);
            const float xsc = hc_low_sc[m];
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float rs0 = __half2float(w_up_rs[sb * 2048 + ch0]);
                const float rs1 = __half2float(w_up_rs[sb * 2048 + ch1]);
                const float lg0 = __bfloat162float(__float2bfloat16_rn(row_out[(sb * 2 + 0) * 256 + read_lane] * rs0 * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(row_out[(sb * 2 + 1) * 256 + read_lane] * rs1 * xsc));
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
__global__ void __launch_bounds__(512, 1) w14_hc_fused_k(const __grid_constant__ W9Hc src) {
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) float tmp[32*132];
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
    if (block < 32) w14_hc_tree_down<MT>(src, tmp, lut);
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
    if (block < 32) w14_hc_up<MT>(src, tmp, lut);
}



// Each CTA handles one 32x32 output tile and one 1024-element K split.
// Each warp consumes 256 K in the original MMA order. W6 keys are 11
// significant bits stored at 12-bit intervals. Two n16 panels share B.
// All activations were already Hadamard-rotated by combine/norm or SiLU.
__global__ void __launch_bounds__(128,2)
w14_hc_down_k(const __grid_constant__ W9Hc a) {
    const int bx=blockIdx.x, sp=blockIdx.y, m0=blockIdx.z*32;
    if (bx>=8) {
        w14_hc_winj(a,m0+(bx-8)*4);
        return;
    }
    constexpr int P=3;
    __shared__ alignas(16) uint32_t lut[2048];
    __shared__ alignas(16) __half2 x[4][P][32][16];
    __shared__ alignas(16) uint4 code[4][P][2][24];
    const int tid=threadIdx.x,wid=tid>>5,lane=tid&31,r=lane>>2,c=lane&3;
    const int k0=sp*32+wid*8;
    auto issue=[&](int i) {
        const int k=k0+i, s=i%P;
        #pragma unroll
        for (int h=0;h<2;++h) {
            if (lane<24) eng_cp_async_cg_16(code[wid][s][h]+lane,
                a.wd+((bx*2+h)*256+k)*24+lane,true);
        }
        #pragma unroll
        for (int t=0;t<4;++t) {
            auto* src=reinterpret_cast<const uint4*>(a.h2+(m0+t*8+r)*4096+k*16);
            auto* dst=reinterpret_cast<uint4*>(x[wid][s][t*8+r]);
            eng_cp_async_cg_16(dst+(c^(r>>2)),src+c,true);
        }
        eng_cp_async_commit();
    };
    w6_hc_lut<1,128>(lut,a.lut);
    __syncthreads();
    issue(0); issue(1);
    float acc[2][4][4]={};
    #pragma unroll 1
    for (int i=0;i<8;++i) {
        if (i<6) {issue(i+2); eng_cp_async_wait<2>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int s=i%P;
        uint32_t b[4][4];
        const int row=lane&7, col=((lane>>3)^(row>>2))*4;
        #pragma unroll
        for (int t=0;t<4;++t)
            eng_ldmatrix_x4(b[t][0],b[t][1],b[t][2],b[t][3],&x[wid][s][8*t+row][col]);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const auto* p=reinterpret_cast<const uint32_t*>(code[wid][s][h])+lane;
            uint32_t j=p[0], k=p[32], l=p[64];
            uint32_t w[8]={lut[j&2047], lut[(j>>12)&2047], lut[__funnelshift_r(j,k,24)&2047],
                lut[(k>>4)&2047], lut[(k>>16)&2047], lut[__funnelshift_r(k,l,28)&2047],
                lut[(l>>8)&2047], lut[l>>20]};
            #pragma unroll
            for (int half=0;half<2;++half) {
                #pragma unroll
                for (int t=0;t<4;++t) {
                    auto& v=acc[h][t];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],
                        w[4*half],w[4*half+1],w[4*half+2],w[4*half+3],
                        b[t][half*2],b[t][half*2+1]);
                }
            }
        }
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    float* partial=reinterpret_cast<float*>(x);
    const int n=bx*32+lane;
    const float scale=__half2float(a.rd[n]);
    #pragma unroll
    for (int t=0;t<4;++t) {
        #pragma unroll
        for (int h=0;h<2;++h) {
            #pragma unroll
            for(int j=0;j<4;++j)
                partial[wid*256+(2*c+(j&1))*32+((16*h+8*(j>>1)+r)^(8*c))]=acc[h][t][j];
        }
        __syncthreads();
        #pragma unroll
        for (int m=wid;m<8;m+=4) {
            const float* p=partial+m*32+(lane^((m>>1)*8));
            const float sum=(p[0]+p[256])+(p[512]+p[768]);
            const int pos=m0+t*8+m;
            a.down[(sp*a.M+pos)*256+n]=sum*scale*a.sc[pos*4+(sp>>1)];
        }
        if (t<3) __syncthreads();
    }
}

template<int MT>
__global__ void __launch_bounds__(512,1)
w14_hc_up_k(const __grid_constant__ W9Hc a) {
    __shared__ alignas(16) uint32_t lut[2048];
    __shared__ alignas(16) float tmp[MT*8*132];
    w6_hc_lut<1,512>(lut,a.lut);
    w14_hc_up<MT>(a,tmp,lut,blockIdx.y*MT*8);
}

inline void w14_hc_tree(cudaStream_t st,const W9Hc& a) {
    if(a.M!=16 && a.M!=24 && a.M!=32) throw std::invalid_argument("invalid HC tree width");
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeCooperative;
    attr.val.cooperative=1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(48);
    cfg.blockDim=dim3(512);
    cfg.stream=st;
    cfg.attrs=&attr;
    cfg.numAttrs=1;
    auto fn=a.M==16 ? w14_hc_fused_k<2> : a.M==24 ? w14_hc_fused_k<3> : w14_hc_fused_k<4>;
    ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg,fn,a));
}

inline void w14_hc_slabs(cudaStream_t st,const W9Hc& a,int flags) {
    if (a.M<64 || a.M>160 || a.M%32) throw std::invalid_argument("invalid HC slab count");
    if(flags&1) w14_hc_down_k<<<dim3(a.wi?16:8,8,a.M/32),128,0,st>>>(a);
    else w12_hc_down32_k<1,4><<<dim3(a.wi?17:16,8,a.M/32),128,0,st>>>(
        a.h2,a.sc,a.hn,a.wd,a.rd,a.lut,a.wi,a.down,a.wi?a.dots:nullptr,a.M);
    q4_hc_down_silu_reduce_k<<<a.M,256,0,st>>>(
        a.down,a.wi?a.dots:nullptr,a.low,a.low_sc,a.wi?a.inj:nullptr,a.M,true);
    if((flags&10)==10) w14_hc_up_k<8><<<dim3(32,(a.M+63)/64),512,0,st>>>(a);
    else if(flags&2) w14_hc_up_k<4><<<dim3(32,a.M/32),512,0,st>>>(a);
    else w12_hc_up32_k<1,4><<<dim3(32,a.M/32),512,0,st>>>(
        a.low,a.low_sc,a.wu,a.ru,a.lut,a.hn,a.x,a.xh,a.xs,a.xhad,a.xhad_sc,a.tap,a.tap_idx,a.M,a.xf);
}
} // namespace q4_eng
