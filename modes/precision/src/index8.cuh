// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace q4_eng {
// OSAQ10 (static width) or indexed v2 slabs. Every CTA owns one expert and iterates over that
// expert's groups of up to eight rows, preserving Wave 30 MMA ordering.
template<bool Down, int Tag=8>
__global__ void __launch_bounds__(128,8) grouped12(
    const __half2* __restrict__ x, const float* __restrict__ scale,
    const uint4* __restrict__ W, const __half* __restrict__ rs,
    const uint32_t* __restrict__ table, const int* __restrict__ active,
    const int* __restrict__ offsets,const int* __restrict__ nactive,
    const int* __restrict__ counts,const int* __restrict__ toks,
    const int* __restrict__ slots,const float* __restrict__ wt,void* __restrict__ out) {
    const int tid=threadIdx.x, w=tid>>5, lane=tid&31;
    const int job=blockIdx.y;
    if(job>=*nactive) return;
    const int e=active[job], off=offsets[job], cnt=counts[e];
    const int b=blockIdx.x;
    const int col=128*b+32*w+lane;
    __shared__ alignas(16) uint32_t lut[512];
    __shared__ uint4 stage[4][28];
    __shared__ float acc[4][256];
    w4_lut<128>(lut,table);
    __syncthreads();
    per_expert_qtip::dispatch<Tag>(W,e,Down ? 4096 : 8192,[&](auto tag,const uint4* q){
        constexpr int bits=decltype(tag)::value;
        const int blk=Down ? ((b*4+w)*32) : (b*128+w*32);
        q+=blk*2*bits;
        for(int start=0;start<cnt;start+=8) {
            const int n=min(8,cnt-start), base=off+start, c=lane>>2;
            const __half2* a=nullptr;
            if(c<n) a=Down ? x+(base+c)*256 : x+1024*toks[base+c]+256*w;
            prefix_tile30<bits>(q,a,lut,stage[w],acc[w]);
            if constexpr (Down) {
                __syncwarp();
                float r=__half2float(rs[e*2048+col]);
                for(int t=0;t<n;t++) {
                    int p=base+t;
                    float f=fmaxf(scale[p]*(1.0f/256.0f),1e-6f);
                    float v=acc[w][32*t+lane]*wt[p]*r*f;
                    static_cast<__nv_bfloat16*>(out)[(8*toks[p]+slots[p])*2048+col]=__float2bfloat16_rn(v);
                }
                __syncwarp();
            } else {
                __syncthreads();
                const int row=tid>>4, k=tid&15;
                if(row<n) {
                    auto sum=[&](int j){return acc[0][j]+acc[1][j]+acc[2][j]+acc[3][j];};
                    int p=base+row, ix=32*(e*32+b)+k;
                    float f=scale[toks[p]];
                    float g=sum(row*32+k)*__half2float(rs[ix])*f;
                    float u=sum(row*32+k+16)*__half2float(rs[ix+16])*f;
                    static_cast<float*>(out)[p*512+b*16+k]=eng_silu(g)*u;
                }
                if(start+8<cnt) __syncthreads();
            }
        }
    });
}
}
