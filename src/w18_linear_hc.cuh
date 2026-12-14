// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w9_dec_hc.cuh"
namespace q4_eng {

// W6 K7 code layout. One CTA covers two neighboring 16-output tiles of
// one 1024-wide split. Share each K32 panel among the two warp groups,
// then reuse the entire double buffer to reduce four ordered partials.
__global__ void __launch_bounds__(256,2)
w18_linear_down_k(const __grid_constant__ W9Hc a) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int sp=blockIdx.y, first=32*blockIdx.z, bx=blockIdx.x;
    const int group=warp>>2, kw=warp&3;
    if(bx>=8) {
        // Four output weights, eight rows per CTA. Preserve W6's four
        // sequential 8-element dots and its descending XOR reduction.
        const int b=warp&3, row=first+8*(bx-8)+4*(warp>>2);
        const int col=sp*128+lane;
        const auto* wp=reinterpret_cast<const uint4*>(a.wi)+b*1024+col;
        const auto* hp=reinterpret_cast<const uint4*>(a.hn)+row*1024+col;
        float acc[4]={};
        #pragma unroll
        for(int k=0;k<4;++k) {
            const uint4 w=wp[k*32];
            const auto* wb=reinterpret_cast<const __nv_bfloat162*>(&w);
            #pragma unroll
            for(int m=0;m<4;++m) {
                const uint4 h=hp[m*1024+k*32];
                const auto* hb=reinterpret_cast<const __nv_bfloat162*>(&h);
                float d=0.f;
                #pragma unroll
                for(int j=3;j>=0;--j) {
                    const float2 f=__bfloat1622float2(wb[j]),v=__bfloat1622float2(hb[j]);
                    d=j==3?f.y*v.y:fmaf(f.y,v.y,d);
                    d=fmaf(f.x,v.x,d);
                }
                acc[m]+=d;
            }
        }
        #pragma unroll
        for(int m=0;m<4;++m) {
            float sum=eng_warp_sum(acc[m]);
            if(!lane) a.dots[((sp*a.M+row+m)*4)+b]=sum;
        }
        return;
    }
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) uint4 scratch[2][4][32][4];
    auto issue=[&](int pair) {
        const auto* x=reinterpret_cast<const uint4*>(a.h2)+first*1024+sp*128+4*pair;
        const int slice=tid>>7, m=(tid>>2)&31, col=tid&3;
        #pragma unroll
        for(int j=0;j<4;j+=2)
            eng_cp_async_cg_16(&scratch[pair&1][slice+j][m][col^((m>>2)&1)],
                               x+(slice+j)*32+1024*m+col,true);
        eng_cp_async_commit();
    };
    issue(0);
    w6_hc_lut<1,256>(lut,a.lut);
    const int n=2*bx+group;
    const uint32_t* weight=reinterpret_cast<const uint32_t*>(a.wd)+(n*256+sp*32+kw*8)*96+lane;
    float acc[4][4]={};
    #pragma unroll 1
    for(int pair=0;pair<8;++pair) {
        if(pair<7) { issue(pair+1); eng_cp_async_wait<1>(); }
        else eng_cp_async_wait<0>();
        const uint32_t x=weight[96*pair],y=weight[96*pair+32],z=weight[96*pair+64];
        __syncthreads();
        const uint32_t w[8]={
            lut[x&2047u],lut[(x>>12)&2047u],
            lut[__funnelshift_r(x,y,24)&2047u],lut[(y>>4)&2047u],lut[(y>>16)&2047u],
            lut[__funnelshift_r(y,z,28)&2047u],lut[(z>>8)&2047u],lut[z>>20]
        };
        const int r=lane&7, col=((lane>>3)&1)^(r>>2);
        #pragma unroll
        for(int m=0;m<4;++m) {
            auto& d=acc[m];
            #pragma unroll
            for(int j=0;j<2;++j) {
                uint32_t p,q;
                eng_ldmatrix_x2(p,q,&scratch[pair&1][kw][8*m+r][2*j+col]);
                eng_mma_m16n8k16_f32_f16(d[0],d[1],d[2],d[3],w[4*j],w[4*j+1],w[4*j+2],w[4*j+3],p,q);
            }
        }
        __syncthreads();
    }
    float* partial=reinterpret_cast<float*>(scratch)+group*2048;
    #pragma unroll
    for(int t=0;t<4;++t) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int p=((lane&3)*2+(i&1))*16+(lane>>2)+8*(i>>1);
            partial[kw*512+t*128+p]=acc[t][i];
        }
    }
    __syncthreads();
    const int local=tid&127, ch=n*16+(local&15);
    const float scale=__half2float(a.rd[ch]);
    #pragma unroll
    for(int t=0;t<4;++t) {
        const float* v=partial+t*128+local;
        const int m=first+8*t+(local>>4);
        const float sum=(v[0]+v[512])+(v[1024]+v[1536]);
        a.down[(sp*a.M+m)*256+ch]=sum*scale*a.sc[m*4+(sp>>1)];
    }
}

// All sixteen warps produce epilogues concurrently. W12 already performs
// the ordered four-stream sum, sigmoid rounding, Had-64 and tap emission.
__global__ void __launch_bounds__(512,1)
w18_linear_up_k(const __grid_constant__ W9Hc a) {
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) float tmp[32*132+4096];
    const int t=blockIdx.y*32;
    W9Hc b{};
    b.M=32; b.tap_idx=a.tap_idx;
    b.low=a.low+t*128; b.low_sc=a.low_sc+t;
    b.wu=a.wu; b.ru=a.ru;
    b.hn=a.hn+t*8192; b.x=a.x+t*2048;
    if(a.tap) b.tap=a.tap+t*Q4Plan::DRAFT_FC_IN_DIM;
    if(a.xh) b.xh=a.xh+t*1024;
    if(a.xhad) b.xhad=a.xhad+t*1024;
    if(a.xs) b.xs=a.xs+t;
    if(a.xhad_sc) b.xhad_sc=a.xhad_sc+t;
    if(a.xf) b.xf=a.xf+t*2048;
    w6_hc_lut<1,512>(lut,a.lut);
    w12_hc_up<4>(b,tmp,lut);
}

inline void w18_hc_slabs(cudaStream_t st,const W9Hc& a,int mode) {
    if(a.M<64 || a.M>160 || a.M%32) throw std::invalid_argument("invalid wide HC count");
    if(mode&1)
        w18_linear_down_k<<<dim3(a.wi?12:8,8,a.M/32),256,0,st>>>(a);
    else
        w12_hc_down32_k<1,4><<<dim3(a.wi?17:16,8,a.M/32),128,0,st>>>(
            a.h2,a.sc,a.hn,a.wd,a.rd,a.lut,a.wi,a.down,a.wi?a.dots:nullptr,a.M);
    q4_hc_down_silu_reduce_k<<<a.M,256,0,st>>>(
        a.down,a.wi?a.dots:nullptr,a.low,a.low_sc,a.wi?a.inj:nullptr,a.M,true);
    if(mode&2)
        w18_linear_up_k<<<dim3(32,a.M/32),512,0,st>>>(a);
    else
        w12_hc_up32_k<1,4><<<dim3(32,a.M/32),512,0,st>>>(
            a.low,a.low_sc,a.wu,a.ru,a.lut,a.hn,a.x,a.xh,a.xs,a.xhad,a.xhad_sc,a.tap,a.tap_idx,a.M,a.xf);
}
}
