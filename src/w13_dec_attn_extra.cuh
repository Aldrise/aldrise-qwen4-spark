// SPDX-License-Identifier: Apache-2.0
#pragma once

// Merge each 16-split row in exactly the reference order. Warp lanes
// own channels [lane, lane+32] of one 64-channel block, so the rounded
// gate feeds Hadamard directly, without a shared-memory transpose.
__global__ void __launch_bounds__(128,3) w13_attn_merge_k(
    const float* __restrict__ po, const float* __restrict__ pm,
    const float* __restrict__ pl, const __nv_bfloat16* __restrict__ gate,
    __half2* __restrict__ out, const uint32_t* __restrict__ keep) {
    constexpr int S=W9_QSA_SPLITS;
    const int t=blockIdx.x, head=t*16+blockIdx.y;
    const int tid=threadIdx.x, lane=tid&31, w=tid>>5;
    const int channel=w*64+lane, i=head*S;
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    if(keep && !((*keep>>t)&1u)) {
        out[head*128+tid]=__floats2half2_rn(0.f,0.f);
        return;
    }
    float x[S],y[S];
    #pragma unroll
    for(int sp=0;sp<S;sp++){
        x[sp]=po[(i+sp)*256+channel];
        y[sp]=po[(i+sp)*256+channel+32];
    }
    __shared__ float weights[S],inverse;
    if(!w) {
        const float m=lane<S ? pm[i+lane] : -1.e30f;
        const float d=lane<S ? pl[i+lane] : 0.f;
        float mx=d>0.f ? m : -1.e30f;
        #pragma unroll
        for(int j=16;j;j>>=1) mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,j));
        const float scale=d>0.f ? expf(m-mx) : 0.f;
        if(lane<S) weights[lane]=scale;
        float sum=d*scale;
        #pragma unroll
        for(int j=16;j;j>>=1) sum+=__shfl_xor_sync(~0u,sum,j);
        if(!lane) inverse=1.f/(sum+1.e-12f);
    }
    const int g=head*256+channel;
    const float ga=eng_sigmoid(__bfloat162float(gate[g]));
    const float gb=eng_sigmoid(__bfloat162float(gate[g+32]));
    __syncthreads();
    float a=0.f,b=0.f;
    #pragma unroll
    for(int sp=0;sp<S;sp++) {
        const float p=weights[sp];
        if(p!=0.f) { a=fmaf(x[sp],p,a); b=fmaf(y[sp],p,b); }
    }
    a=__bfloat162float(__float2bfloat16_rn(a*inverse*ga));
    b=__bfloat162float(__float2bfloat16_rn(b*inverse*gb));
    qtip_had64_warp(a,b,lane);
    a=fminf(fmaxf(a,-65000.f),65000.f);
    b=fminf(fmaxf(b,-65000.f),65000.f);
    float ap=__shfl_xor_sync(~0u,a,1),bp=__shfl_xor_sync(~0u,b,1);
    if((lane&1)==0) {
        const int idx=head*128+w*32+(lane>>1);
        out[idx]=__floats2half2_rn(a,ap);
        out[idx+16]=__floats2half2_rn(b,bp);
    }
}
// SIMD over two GQA heads, preserve the scalar reference's lane and FMA order.
template<bool Full>
__device__ __forceinline__ void w13_pair_tile(
    const uint4 (&tile)[2][16][32],int count,bool tail,int lane,
    const float (&q)[2][8],float (&o)[2][8],float (&mx)[2],float (&denom)[2]) {
    float s[2][16];
    #pragma unroll
    for(int r=0;r<16;++r) {
        const uint4 k=tile[0][r][lane];
        const auto* b=reinterpret_cast<const __nv_bfloat162*>(&k);
        float dot[2]={};
        #pragma unroll
        for(int i=0;i<4;++i) {
            const float2 x=__bfloat1622float2(b[i]);
            #pragma unroll
            for(int h=0;h<2;h++)
                dot[h]=fmaf(q[h][2*i],x.x,fmaf(q[h][2*i+1],x.y,dot[h]));
        }
        s[0][r]=dot[0]; s[1][r]=dot[1];
    }
    float prob[2],before[2],alpha[2];
    #pragma unroll
    for(int h=0;h<2;h++) {
        w12_linear_fold<16>(s[h],lane);
        w12_linear_fold<8>(s[h],lane);
        w12_linear_fold<4>(s[h],lane);
        w12_linear_fold<2>(s[h],lane);
        const float score=s[h][0]+__shfl_xor_sync(~0u,s[h][0],1);
        const bool valid=Full || (lane>>1)<count;
        float high=valid?score:-1.e30f;
        #pragma unroll
        for(int off=16;off>=2;off>>=1)
            high=fmaxf(high,__shfl_xor_sync(~0u,high,off));
        const float next=fmaxf(mx[h],high);
        alpha[h]=mx[h]>-1.e29f?__expf(mx[h]-next):0.f;
        before[h]=denom[h]; denom[h]=__fmul_rn(denom[h],alpha[h]);
        #pragma unroll
        for(int i=0;i<8;++i) o[h][i]*=alpha[h];
        prob[h]=valid?__expf(score-next):0.f;
        mx[h]=next;
    }
    #pragma unroll
    for(int r=0;r<16;++r) if(Full || r<count) {
        const uint4 v=tile[1][r][lane];
        const auto* b=reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for(int h=0;h<2;h++) {
            const float p=__shfl_sync(~0u,prob[h],2*r);
            denom[h]=(tail && r==0)?fmaf(before[h],alpha[h],p):denom[h]+p;
            #pragma unroll
            for(int i=0;i<4;++i) {
                const float2 x=__bfloat1622float2(b[i]);
                o[h][2*i]=fmaf(p,x.x,o[h][2*i]);
                o[h][2*i+1]=fmaf(p,x.y,o[h][2*i+1]);
            }
        }
    }
}

template<bool Dense>
__global__ void __launch_bounds__(128,3) w13_attn_pair_k(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc, const __nv_bfloat16* __restrict__ gate,
    const int* __restrict__ groups, const int* __restrict__ counts,
    __nv_fp8_e4m3* __restrict__ fp8_out, __nv_bfloat16* __restrict__ bf16_out,
    const int* __restrict__ base) {
    const int t=blockIdx.x, kh=blockIdx.y, w=threadIdx.x>>5, lane=threadIdx.x&31;
    const int end=*base+t+1, tail=Dense?end&15:end&3;
    const int n=Dense?end>>2:counts[t];
    const int complete=Dense?end>>4:(n+3)>>2, tiles=complete+int(tail!=0);
    __shared__ uint4 stages[2][2][16][32];
    auto issue=[&](int i) {
        const int slot=i&1;
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int r=w+4*j, gi=i*4+j;
            const bool valid=i<complete?gi<n:r<tail;
            const int pos=!valid?0:(Dense?16*i+r:(i<complete?groups[t*512+gi]*4+w:(end&~3)+r));
            const int off=(pos*2+kh)*32+lane;
            eng_cp_async_cg_16(&stages[slot][0][r][lane],reinterpret_cast<const uint4*>(kc)+off,valid);
            eng_cp_async_cg_16(&stages[slot][1][r][lane],reinterpret_cast<const uint4*>(vc)+off,valid);
        }
        eng_cp_async_commit();
    };
    if(tiles) issue(0);
    float qf[2][8],o[2][8]={},mx[2]={-1.e30f,-1.e30f},denom[2]={};
    #pragma unroll
    for(int h=0;h<2;h++) {
        const int head=t*16+kh*8+w*2+h;
        const uint4 qv=reinterpret_cast<const uint4*>(q)[head*32+lane];
        const auto* qb=reinterpret_cast<const __nv_bfloat162*>(&qv);
        #pragma unroll
        for(int i=0;i<4;++i) {
            float2 f=__bfloat1622float2(qb[i]);
            qf[h][2*i]=f.x*0.0625f;
            qf[h][2*i+1]=f.y*0.0625f;
        }
    }
    #pragma unroll 1
    for(int i=0;i<tiles;++i) {
        eng_cp_async_wait<0>(); __syncthreads();
        if(i+1<tiles) issue(i+1);
        if(i<(n>>2))
            w13_pair_tile<true>(stages[i&1],16,false,lane,qf,o,mx,denom);
        else
            w13_pair_tile<false>(stages[i&1],i<complete?4*(n&3):tail,!Dense && i==complete,lane,qf,o,mx,denom);
    }
    #pragma unroll
    for(int h=0;h<2;h++) {
        const int head=t*16+kh*8+w*2+h;
        const float inv=1.f/(denom[h]+1.e-12f);
        const uint4 gv=reinterpret_cast<const uint4*>(gate)[head*32+lane];
        const auto* gb=reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 out;
        auto* ob=reinterpret_cast<__nv_bfloat162*>(&out);
        uint2 out8;
        auto* op=reinterpret_cast<__nv_fp8_e4m3*>(&out8);
        #pragma unroll
        for(int i=0;i<4;++i) {
            const float2 gf=__bfloat1622float2(gb[i]);
            const auto b=__floats2bfloat162_rn(o[h][2*i]*inv*eng_sigmoid(gf.x),o[h][2*i+1]*inv*eng_sigmoid(gf.y));
            ob[i]=b;
            if(fp8_out) {
                const float2 x=__bfloat1622float2(b);
                op[2*i]=eng_f32_to_fp8_clamp(x.x);
                op[2*i+1]=eng_f32_to_fp8_clamp(x.y);
            }
        }
        if(bf16_out) reinterpret_cast<uint4*>(bf16_out)[head*32+lane]=out;
        if(fp8_out) reinterpret_cast<uint2*>(fp8_out)[head*32+lane]=out8;
    }
}
