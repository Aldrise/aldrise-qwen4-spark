// SPDX-License-Identifier: Apache-2.0
// Linear verify only. A tile never owns committed rows from the current proposal.
#pragma once
#include "q4_core_kernels.cuh"
namespace q4_eng {
struct W13Conv {
    const __nv_bfloat16 *raw, *w;
    __nv_bfloat16 *state, *out, *stash;
    const PendingGdnCommit *pending;
    const int32_t *path;
    int layer;
};

// The first tile owns the three committed rows. All other tiles read their
// left halo from the raw projection, so no inter-CTA synchronization is needed.
__global__ void __launch_bounds__(128, 4) w13_conv_linear_k(W13Conv a, int M) {
    constexpr int T=8, D=8192/4, R=12288/4;
    const int c=blockIdx.x*128+threadIdx.x, t0=blockIdx.y*T;
    const auto* w=reinterpret_cast<const uint2*>(a.w)+c;
    const auto* x=reinterpret_cast<const uint2*>(a.raw)+c;
    auto* y=reinterpret_cast<uint2*>(a.out)+c;
    auto* cs=reinterpret_cast<uint2*>(a.state)+c;
    int p=a.pending?a.pending->parity:0;
    auto hist=[&](int parity){
        return reinterpret_cast<uint2*>(a.stash)+c+
            (parity*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M*D;
    };
    float w0[4],w1[4],w2[4],w3[4],s0[4],s1[4],s2[4];
    eng_u2_to_f4(w[0],w0); eng_u2_to_f4(w[D],w1);
    eng_u2_to_f4(w[2*D],w2); eng_u2_to_f4(w[3*D],w3);
    if(t0==0) {
        int n=a.pending?a.pending->L:0;
        auto get=[&](int i) {
            int idx=n+i-3;
            if(idx<0) return cs[(n+i)*D];
            return hist(p^1)[(a.pending->use_path?a.path[idx]:idx)*D];
        };
        uint2 f0=get(0),f1=get(1),f2=get(2);
        if(n) {cs[0]=f0; cs[D]=f1; cs[2*D]=f2;}
        eng_u2_to_f4(f0,s0); eng_u2_to_f4(f1,s1); eng_u2_to_f4(f2,s2);
    } else {
        eng_u2_to_f4(x[(t0-3)*R],s0);
        eng_u2_to_f4(x[(t0-2)*R],s1);
        eng_u2_to_f4(x[(t0-1)*R],s2);
    }
    auto* stash=hist(p);
    #pragma unroll
    for(int i=0;i<T;i++) {
        const int t=t0+i;
        if(t>=M) break;
        uint2 u=x[t*R];
        stash[t*D]=u;
        float f[4],o[4];
        eng_u2_to_f4(u,f);
        #pragma unroll
        for(int j=0;j<4;j++) {
            o[j]=eng_silu(w0[j]*s0[j]+w1[j]*s1[j]+w2[j]*s2[j]+w3[j]*f[j]);
            s0[j]=s1[j]; s1[j]=s2[j]; s2[j]=f[j];
        }
        y[t*D]=eng_f4_to_u2(o);
    }
}

struct W13Rec {
    const __nv_bfloat16 *qkv,*bias;
    const float *ba,*neg;
    float *state, *sk,*sv,*sd;
    __nv_bfloat16 *out;
    float *sq;
    const PendingGdnCommit *pending;
    const int32_t *path;
    int layer;
};

template<int G>
__device__ __forceinline__ float w13_sum(const float4 (&h)[32/G],const float4 (&k)[32/G]) {
    float s[32/G];
    #pragma unroll
    for(int i=0;i<32/G;i++) {
        s[i]=h[i].x*k[i].x+h[i].y*k[i].y+h[i].z*k[i].z+h[i].w*k[i].w;
    }
    // Preserve eng_warp_sum's butterfly, including the 16, 8, ... order.
    #pragma unroll
    for(int off=16/G;off;off/=2) {
        #pragma unroll
        for(int j=0;j<off;j++) s[j]+=s[j+off];
    }
    float r=s[0];
    #pragma unroll
    for(int off=G/2;off;off/=2) r+=__shfl_xor_sync(~0u,r,off);
    return r;
}

template<int G, int T>
__global__ void __launch_bounds__(16*G, 3) w13_ssm_linear_k(W13Rec a, int M) {
    const int tid=threadIdx.x, wi=tid>>5, lane=tid&31;
    const int v=tid/G, g=tid%G, hv=blockIdx.y, h=hv>>1, v0=blockIdx.x*16;
    const int L=a.pending?a.pending->L:0, p=a.pending?a.pending->parity:0;
    constexpr int F=32/G;
    const int cur=(p*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M;
    const int prev=((p^1)*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M;
    auto* state=reinterpret_cast<float4*>(a.state)+((hv*128+v0+v)*32)+g;
    float4 reg[F];
    #pragma unroll
    for(int i=0;i<F;i++) reg[i]=state[i*G];
    if(L) {
        #pragma unroll 2
        for(int j=0;j<L;j++) {
            int t=prev+(a.pending->use_path?a.path[j]:j);
            const float dc=a.sd[t*32+hv], vt=a.sv[t*4096+hv*128+v0+v];
            #pragma unroll
            for(int i=0;i<F;i++) {
                float4 k=reinterpret_cast<const float4*>(a.sk)[(t*16+h)*32+g+i*G];
                float4& x=reg[i];
                x.x=fmaf(vt,k.x,x.x*dc); x.y=fmaf(vt,k.y,x.y*dc);
                x.z=fmaf(vt,k.z,x.z*dc); x.w=fmaf(vt,k.w,x.w*dc);
            }
        }
        #pragma unroll
        for(int i=0;i<F;i++) state[i*G]=reg[i];
    }
    __shared__ float4 qs[T][32],ks[T][32];
    __shared__ float vs[T][16],ds[T],bs[T],os[T][16];
    for(int start=0;start<M;start+=T) {
        const int n=min(M-start,T);
        for(int j=wi;j<n;j+=16*G/32) {
            const int t=start+j;
            const auto* src=a.qkv+t*8192;
            float q[4],k[4];
            eng_u2_to_f4(reinterpret_cast<const uint2*>(src)[h*32+lane],q);
            eng_u2_to_f4(reinterpret_cast<const uint2*>(src)[(16+h)*32+lane],k);
            float iq=rsqrtf(eng_warp_sum(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3])+1e-6f)*(1.f/sqrtf(128.f));
            float ik=rsqrtf(eng_warp_sum(k[0]*k[0]+k[1]*k[1]+k[2]*k[2]+k[3]*k[3])+1e-6f);
            qs[j][lane]=make_float4(q[0]*iq,q[1]*iq,q[2]*iq,q[3]*iq);
            float4 kk=make_float4(k[0]*ik,k[1]*ik,k[2]*ik,k[3]*ik);
            ks[j][lane]=kk;
            if(!v0 && !(hv&1)) reinterpret_cast<float4*>(a.sk)[((cur+t)*16+h)*32+lane]=kk;
            if(lane<16) vs[j][lane]=__bfloat162float(src[4096+hv*128+v0+lane]);
            if(!lane) {
                float x=a.ba[t*64+32+hv]+__bfloat162float(a.bias[hv]);
                float dc=expf(a.neg[hv]*(x<=20.f?log1pf(expf(x)):x));
                ds[j]=dc; bs[j]=1.f/(1.f+expf(-a.ba[t*64+hv]));
                if(!v0) a.sd[(cur+t)*32+hv]=dc;
            }
        }
        __syncthreads();
        #pragma unroll 2
        for(int j=0;j<n;j++) {
            const int t=start+j;
            float4 k[F],q[F];
            #pragma unroll
            for(int i=0;i<F;i++) {
                k[i]=ks[j][g+i*G]; q[i]=qs[j][g+i*G];
                float4& x=reg[i];
                x.x*=ds[j]; x.y*=ds[j]; x.z*=ds[j]; x.w*=ds[j];
            }
            float vt=(vs[j][v]-w13_sum<G>(reg,k))*bs[j];
            #pragma unroll
            for(int i=0;i<F;i++) {
                float4& x=reg[i];
                x.x=fmaf(vt,k[i].x,x.x); x.y=fmaf(vt,k[i].y,x.y);
                x.z=fmaf(vt,k[i].z,x.z); x.w=fmaf(vt,k[i].w,x.w);
            }
            auto o=__float2bfloat16_rn(w13_sum<G>(reg,q));
            if(!g) {
                const int e=t*4096+hv*128+v0+v;
                a.out[e]=o; a.sv[cur*4096+e]=vt;
                float of=__bfloat162float(o); os[j][v]=of*of;
            }
        }
        __syncthreads();
        if(tid<n) {
            const float* o=os[tid];
            a.sq[((start+tid)*32+hv)*8+blockIdx.x]=
                ((o[0]+o[1])+(o[2]+o[3])+(o[4]+o[5])+(o[6]+o[7]))+
                ((o[8]+o[9])+(o[10]+o[11])+(o[12]+o[13])+(o[14]+o[15]));
        }
        if(start+T<M) __syncthreads();
    }
}
}
