// SPDX-License-Identifier: Apache-2.0
// Linear BF16 QSA with the scalar prefill kernel's exact order. One warp
// per Q head, eight heads in a CTA, 16 keys per online softmax update.
// The 256 lanes stream two full 512-byte rows per warp per K or V stage.
#pragma once

// Perform the same pairwise XOR sums as eng_warp_sum (16,8,4,2,1).
// After each stage a lane keeps only the scores whose destination has
// its bit set the same way. The last stage leaves two copies per key.
template<int N>
__device__ __forceinline__ void w12_linear_fold(float (&s)[16], int lane) {
    const bool upper=(lane & N)!=0;
    #pragma unroll
    for(int i=0;i<N/2;++i) {
        const float a=s[i], b=s[i+N/2];
        const float remote=__shfl_xor_sync(~0u,upper?a:b,N);
        s[i]=(upper?b:a)+remote;
    }
}

template<bool Full>
__device__ __forceinline__ void w12_linear_tile(
    const uint4 (&tile)[2][16][32], int count, bool tail, int lane,
    const float (&q)[8], float (&o)[8], float& mx, float& denom) {
    float s[16];
    #pragma unroll
    for(int r=0;r<16;++r) {
        const uint4 k=tile[0][r][lane];
        const auto* b=reinterpret_cast<const __nv_bfloat162*>(&k);
        float dot=0.f;
        #pragma unroll
        for(int i=0;i<4;++i) {
            float2 x=__bfloat1622float2(b[i]);
            dot=fmaf(q[2*i],x.x,fmaf(q[2*i+1],x.y,dot));
        }
        s[r]=dot;
    }
    w12_linear_fold<16>(s,lane);
    w12_linear_fold<8>(s,lane);
    w12_linear_fold<4>(s,lane);
    w12_linear_fold<2>(s,lane);
    const float score=s[0]+__shfl_xor_sync(~0u,s[0],1);
    const bool valid=Full || (lane>>1)<count;
    float high=valid?score:-1.e30f;
    #pragma unroll
    for(int off=16;off>=2;off>>=1)
        high=fmaxf(high,__shfl_xor_sync(~0u,high,off));
    const float next=fmaxf(mx,high);
    const float alpha=mx>-1.e29f?__expf(mx-next):0.f;
    // The scalar sm_121a loop rounds its denominator rescale before
    // adding the first probability. Its separate 1..3-key tail contracts
    // those two operations. Preserve both paths under --use_fast_math.
    const float before=denom;
    denom=__fmul_rn(denom,alpha);
    #pragma unroll
    for(int i=0;i<8;++i) o[i]*=alpha;
    const float prob=valid?__expf(score-next):0.f;
    // Broadcast each p once in original key order. Preserve the 16
    // sequential increments and 16 sequential FMAs per output channel.
    #pragma unroll
    for(int r=0;r<16;++r) {
        if(Full || r<count) {
            const float p=__shfl_sync(~0u,prob,2*r);
            denom=(tail && r==0)?fmaf(before,alpha,p):denom+p;
            const uint4 v=tile[1][r][lane];
            const auto* b=reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for(int i=0;i<4;++i) {
                const float2 x=__bfloat1622float2(b[i]);
                o[2*i]=fmaf(p,x.x,o[2*i]);
                o[2*i+1]=fmaf(p,x.y,o[2*i+1]);
            }
        }
    }
    mx=next;
}

__global__ void __launch_bounds__(256,2) w12_linear_qsa_k(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc, const __nv_bfloat16* __restrict__ gate,
    const int* __restrict__ groups, const int* __restrict__ counts,
    __nv_fp8_e4m3* __restrict__ fp8_out, __nv_bfloat16* __restrict__ bf16_out,
    const int* __restrict__ base) {
    const int t=blockIdx.x, kh=blockIdx.y, w=threadIdx.x>>5, lane=threadIdx.x&31;
    const int head=t*16+kh*8+w;
    const int n=counts[t], end=*base+t+1, tail=end&3;
    const int complete=(n+3)>>2, tiles=complete+int(tail!=0);
    const int* sel=groups+t*512;
    __shared__ uint4 stages[2][2][16][32];
    auto issue=[&](int i) {
        const int slot=i&1;
        #pragma unroll
        for(int j=0;j<2;++j) {
            const int r=w+8*j, gi=i*4+(r>>2);
            const bool valid=i<complete?gi<n:r<tail;
            const int pos=!valid?0:(i<complete?sel[gi]*4+(r&3):(end&~3)+r);
            const int off=(pos*2+kh)*32+lane;
            eng_cp_async_cg_16(&stages[slot][0][r][lane],reinterpret_cast<const uint4*>(kc)+off,valid);
            eng_cp_async_cg_16(&stages[slot][1][r][lane],reinterpret_cast<const uint4*>(vc)+off,valid);
        }
        eng_cp_async_commit();
    };
    if(tiles) issue(0);
    float qf[8],o[8]={},mx=-1.e30f,denom=0.f;
    const uint4 qv=reinterpret_cast<const uint4*>(q)[head*32+lane];
    const auto* qb=reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for(int i=0;i<4;++i) {
        float2 f=__bfloat1622float2(qb[i]);
        qf[2*i]=f.x*0.0625f;
        qf[2*i+1]=f.y*0.0625f;
    }
    #pragma unroll 1
    for(int i=0;i<tiles;++i) {
        eng_cp_async_wait<0>();
        // Also protects the just-consumed slot before reusing it.
        __syncthreads();
        if(i+1<tiles) issue(i+1);
        if(i<(n>>2))
            w12_linear_tile<true>(stages[i&1],16,false,lane,qf,o,mx,denom);
        else
            w12_linear_tile<false>(stages[i&1],i<complete?4*(n&3):tail,i==complete,lane,qf,o,mx,denom);
    }
    const float inv=1.f/(denom+1.e-12f);
    const uint4 gv=reinterpret_cast<const uint4*>(gate)[head*32+lane];
    const auto* gb=reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 out;
    auto* ob=reinterpret_cast<__nv_bfloat162*>(&out);
    uint2 out8;
    auto* op=reinterpret_cast<__nv_fp8_e4m3*>(&out8);
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float2 gf=__bfloat1622float2(gb[i]);
        const auto b=__floats2bfloat162_rn(o[2*i]*inv*eng_sigmoid(gf.x),o[2*i+1]*inv*eng_sigmoid(gf.y));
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
