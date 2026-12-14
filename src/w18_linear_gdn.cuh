// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w13_dec_gdn.cuh"
namespace q4_eng {
// One warp covers 128 features, exactly one Q or K head. Normalize
// once here and share the result among 16 SSM blocks. FP32 Q fits
// into the former BF16 Q+K interval. K goes into the rollback stash.
// V, convolution history and state keep their original layouts.
// The first tile owns the three committed rows. All other tiles read their
// left halo from the raw projection, so no inter-CTA synchronization is needed.
__global__ void __launch_bounds__(128, 4) w18_linear_conv_norm_k(W13Conv a, int M, float* sk) {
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
        const uint2 bf=eng_f4_to_u2(o);
        if(c>=1024) y[t*D]=bf;
        else {
            // W13 rounded convolution to BF16 before the FP32 normalizer.
            float z[4];
            eng_u2_to_f4(bf,z);
            float inv=rsqrtf(eng_warp_sum(z[0]*z[0]+z[1]*z[1]+z[2]*z[2]+z[3]*z[3])+1.e-6f);
            if(c<512) inv*=1.f/sqrtf(128.f);
            const float4 v=make_float4(z[0]*inv,z[1]*inv,z[2]*inv,z[3]*inv);
            if(c<512) reinterpret_cast<float4*>(a.out)[t*1024+c]=v;
            else {
                int cur=(p*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M;
                reinterpret_cast<float4*>(sk)[(cur+t)*512+c-512]=v;
            }
        }
    }
}

template<int G, int T>
__global__ void __launch_bounds__(16*G, T==4 ? 6 : 3) w18_linear_ssm_k(
    W13Rec a, int M, float* checkpoint=nullptr) {
    const int tid=threadIdx.x, wi=tid>>5, lane=tid&31;
    const int v=tid/G, g=tid%G, hv=blockIdx.y, h=hv>>1, v0=blockIdx.x*16;
    const int L=a.pending?a.pending->L:0, p=a.pending?a.pending->parity:0;
    constexpr int F=32/G;
    const int cur=(p*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M;
    const int prev=((p^1)*c_num_gdn_slots+a.layer)*ENG_MAX_SPEC_M;
    const int offset=(hv*128+v0+v)*32+g;
    auto* state=reinterpret_cast<float4*>(a.state)+offset;
    auto* saved=checkpoint?reinterpret_cast<float4*>(checkpoint)+offset:nullptr;
    // pad carries the last linear width only after a verified full accept.
    // Read it from the device on every replay. This thread owns these
    // columns in both buffers and can replace the checkpoint after use.
    const bool reuse=saved && a.pending && L==M && !a.pending->use_path && a.pending->pad==M;
    const float4* initial=reuse?saved:state;
    float4 reg[F];
    #pragma unroll
    for(int i=0;i<F;i++) reg[i]=initial[i*G];
    static_assert(G==8 && (T==4 || T==8));
    __shared__ float4 qbuf[2][T][32],kbuf[2][T][32];
    __shared__ alignas(16) float vs[2][T][16],ds[2][T],bs[2][T],os[2][T][16];
    // Both phases retain the exact step order. While computing one
    // short panel, all four warps fetch the next contiguous FP32 K.
    if(L && !reuse) {
        const bool path=a.pending->use_path;
        auto replay=[&](int ix,int offset) {
            #pragma unroll
            for(int j=wi;j<T;j+=4) {
                const int r=offset+j;
                if(r<L) {
                    const int t=prev+(path?a.path[r]:r);
                    eng_cp_async_cg_16(&kbuf[ix][j][lane],
                        reinterpret_cast<const float4*>(a.sk)+(t*16+h)*32+lane,true);
                    if(lane<4) eng_cp_async_cg_16(&vs[ix][j][4*lane],
                        a.sv+t*4096+hv*128+v0+4*lane,true);
                    if(!lane) ds[ix][j]=a.sd[t*32+hv];
                }
            }
            eng_cp_async_commit();
        };
        replay(0,0);
        #pragma unroll 1
        for(int start=0,ix=0;start<L;start+=T,ix^=1) {
            eng_cp_async_wait<0>();
            __syncthreads();
            if(start+T<L) replay(ix^1,start+T);
            const int n=min(T,L-start);
            #pragma unroll 2
            for(int j=0;j<n;j++) {
                const float dc=ds[ix][j], vt=vs[ix][j][v];
                #pragma unroll
                for(int i=0;i<F;i++) {
                    const float4 k=kbuf[ix][j][g+i*G];
                    float4& x=reg[i];
                    x.x=fmaf(vt,k.x,x.x*dc); x.y=fmaf(vt,k.y,x.y*dc);
                    x.z=fmaf(vt,k.z,x.z*dc); x.w=fmaf(vt,k.w,x.w*dc);
                }
            }
        }
        __syncthreads();  // prior replay has consumed both buffers
    }
    if(L) {
        #pragma unroll
        for(int i=0;i<F;i++) state[i*G]=reg[i];
    }
    auto issue=[&](int ix,int offset) {
        #pragma unroll
        for(int j=wi;j<T;j+=4) {
            const int t=offset+j;
            if(t<M) {
                const auto* src=a.qkv+t*8192;
                eng_cp_async_cg_16(&qbuf[ix][j][lane],
                    reinterpret_cast<const float4*>(src)+h*32+lane,true);
                eng_cp_async_cg_16(&kbuf[ix][j][lane],
                    reinterpret_cast<const float4*>(a.sk)+((cur+t)*16+h)*32+lane,true);
                if(lane<16) vs[ix][j][lane]=__bfloat162float(src[4096+hv*128+v0+lane]);
                if(!lane) {
                    float x=a.ba[t*64+32+hv]+__bfloat162float(a.bias[hv]);
                    float dc=expf(a.neg[hv]*(x<=20.f?log1pf(expf(x)):x));
                    ds[ix][j]=dc; bs[ix][j]=1.f/(1.f+expf(-a.ba[t*64+hv]));
                    if(!v0) a.sd[(cur+t)*32+hv]=dc;
                }
            }
        }
        eng_cp_async_commit();
    };
    auto square=[&](int ix,int start,int count) {
        if(tid<count) {
            const float* o=os[ix][tid];
            a.sq[((start+tid)*32+hv)*8+blockIdx.x]=
                ((o[0]+o[1])+(o[2]+o[3])+(o[4]+o[5])+(o[6]+o[7]))+
                ((o[8]+o[9])+(o[10]+o[11])+(o[12]+o[13])+(o[14]+o[15]));
        }
    };
    issue(0,0);
    #pragma unroll 1
    for(int start=0,ix=0;start<M;start+=T,ix^=1) {
        eng_cp_async_wait<0>();
        __syncthreads();
        if(start+T<M) issue(ix^1,start+T);
        if(start) square(ix^1,start-T,T);
        const int n=min(M-start,T);
        #pragma unroll 2
        for(int j=0;j<n;j++) {
            const int t=start+j;
            float4 k[F],q[F];
            #pragma unroll
            for(int i=0;i<F;i++) {
                k[i]=kbuf[ix][j][g+i*G]; q[i]=qbuf[ix][j][g+i*G];
                float4& x=reg[i];
                x.x*=ds[ix][j]; x.y*=ds[ix][j]; x.z*=ds[ix][j]; x.w*=ds[ix][j];
            }
            float vt=(vs[ix][j][v]-w13_sum<G>(reg,k))*bs[ix][j];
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
                float of=__bfloat162float(o); os[ix][j][v]=of*of;
            }
        }
    }
    __syncthreads();
    const int end=(M-1)/T;
    square(end&1,end*T,M-end*T);
    if(saved) {
        #pragma unroll
        for(int i=0;i<F;i++) saved[i*G]=reg[i];
    }
}
} // namespace q4_eng
