// SPDX-License-Identifier: Apache-2.0
#pragma once
// Include after q4_core_kernels.cuh. TP=1, FP32, with lazy state commit.
// Each warp owns two 128-column SSM rows throughout a DFS traversal.
// Successors consume the scalar recurrence in precisely the same K order.
// At a fork, preserve all FP32 bits. Each lane reads its own snapshot.
namespace q4_eng {
__global__ void prefix_gdn29(
    const __nv_bfloat16* qkv, const float* ba_f32, const float* neg_A,
    const __nv_bfloat16* dt_bias, float* state,
    __nv_bfloat16* out, float* sum_sq, float* sk, float* svt, float* sd,
    int layer, float4* fork_state, const int* parent, const int* slot, int M, const PendingGdnCommit* prev, const int* path) {
    constexpr int HK=16, HV=32, K=128;
    const int i_v=blockIdx.x, i_hv=blockIdx.y, i_h=i_hv>>1;
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, v_base=i_v*16;
    const int v=i_hv*K+v_base+wid*2, ix=v*32+lane;
    const float nA=neg_A[i_hv], bias=__bfloat162float(dt_bias[i_hv]);
    const float scale=1.0f/sqrtf(128.0f);
    const int parity=prev ? prev->parity : 0;
    const int base=(parity*c_num_gdn_slots+layer)*ENG_MAX_SPEC_M;
    float4 h0=reinterpret_cast<const float4*>(state)[ix];
    float4 h1=reinterpret_cast<const float4*>(state)[ix+32];
    // Consume the last committed path from the opposite parity. Speculative
    // siblings must not touch global recurrent state.
    if(prev && prev->L) {
        const int src=((parity^1)*c_num_gdn_slots+layer)*ENG_MAX_SPEC_M;
        for(int j=0;j<prev->L;++j) {
            const int t=src+(prev->use_path?path[j]:j);
            const float dc=sd[t*HV+i_hv];
            const float4 k=reinterpret_cast<const float4*>(sk)[(t*HK+i_h)*32+lane];
            auto apply=[&](float4& h,int col) {
                const float vt=svt[t*4096+v+col];
                h.x=fmaf(vt,k.x,h.x*dc); h.y=fmaf(vt,k.y,h.y*dc);
                h.z=fmaf(vt,k.z,h.z*dc); h.w=fmaf(vt,k.w,h.w*dc);
            };
            apply(h0,0); apply(h1,1);
        }
        reinterpret_cast<float4*>(state)[ix]=h0;
        reinterpret_cast<float4*>(state)[ix+32]=h1;
    }
    float4 a0{},a1{},b0{},b1{};
    __shared__ float4 sq[8][32],sk4[8][32];
    __shared__ float sv[8][16],decay[8],betas[8],sum[8][8];
    __shared__ int restore[8],save[8];
    for(int start=0; start<M; start+=8){
        const int t=start+wid, n=min(8,M-start);
        if(t<M){
            const auto* pq=qkv+t*8192;
            const uint2 qb=reinterpret_cast<const uint2*>(pq+i_h*K)[lane];
            const uint2 kb=reinterpret_cast<const uint2*>(pq+(HK+i_h)*K)[lane];
            const auto* q2=reinterpret_cast<const __nv_bfloat162*>(&qb);
            const auto* k2=reinterpret_cast<const __nv_bfloat162*>(&kb);
            const float2 qf0=__bfloat1622float2(q2[0]),qf1=__bfloat1622float2(q2[1]);
            const float2 kf0=__bfloat1622float2(k2[0]),kf1=__bfloat1622float2(k2[1]);
            const float qsq=eng_warp_sum(qf0.x*qf0.x+qf0.y*qf0.y+qf1.x*qf1.x+qf1.y*qf1.y);
            const float ksq=eng_warp_sum(kf0.x*kf0.x+kf0.y*kf0.y+kf1.x*kf1.x+kf1.y*kf1.y);
            const float iq=rsqrtf(qsq+1e-6f)*scale,ik=rsqrtf(ksq+1e-6f);
            sq[wid][lane]=make_float4(qf0.x*iq,qf0.y*iq,qf1.x*iq,qf1.y*iq);
            float4 key=make_float4(kf0.x*ik,kf0.y*ik,kf1.x*ik,kf1.y*ik);
            sk4[wid][lane]=key;
            if(!i_v && !(i_hv&1)) reinterpret_cast<float4*>(sk)[((base+t)*HK+i_h)*32+lane]=key;
            if(lane<16) sv[wid][lane]=__bfloat162float(pq[4096+i_hv*K+v_base+lane]);
            if(!lane) {
                const float x=ba_f32[t*64+HV+i_hv]+bias;
                const float dc=expf(nA*(x<=20.0f?log1pf(expf(x)):x));
                decay[wid]=dc;
                betas[wid]=1.0f/(1.0f+expf(-ba_f32[t*64+i_hv]));
                if(!i_v) sd[(base+t)*HV+i_hv]=dc;
                const int p=parent?parent[t]:t-1;
                restore[wid]=p>=0 && p!=t-1 ? slot[p] : -1;
                save[wid]=slot?slot[t]:-1;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for(int j=0;j<n;j++){
            const int p=restore[j], f=save[j];
            if(p==0){h0=a0;h1=a1;}
            else if(p==1){h0=b0;h1=b1;}
            else if(p>=2){h0=fork_state[p*131072+ix];h1=fork_state[p*131072+ix+32];}
            const float4 k=sk4[j][lane], q=sq[j][lane];
            const float dec=decay[j], beta=betas[j];
            auto update=[&](float4& h,int r,__nv_bfloat16& ob) {
                h.x*=dec;h.y*=dec;h.z*=dec;h.w*=dec;
                const float hk=eng_warp_sum(h.x*k.x+h.y*k.y+h.z*k.z+h.w*k.w);
                const float vt=(sv[j][2*wid+r]-hk)*beta;
                h.x=fmaf(vt,k.x,h.x); h.y=fmaf(vt,k.y,h.y);
                h.z=fmaf(vt,k.z,h.z); h.w=fmaf(vt,k.w,h.w);
                ob=__float2bfloat16_rn(eng_warp_sum(h.x*q.x+h.y*q.y+h.z*q.z+h.w*q.w));
                return vt;
            };
            __nv_bfloat16 u,w;
            const float u0=update(h0,0,u),u1=update(h1,1,w);
            if(!lane) {
                *reinterpret_cast<float2*>(svt+(base+start+j)*4096+v)=make_float2(u0,u1);
                *reinterpret_cast<__nv_bfloat162*>(out+(start+j)*4096+v)={u,w};
                const float x=__bfloat162float(u),y=__bfloat162float(w);
                sum[j][wid]=fmaf(y,y,x*x);
            }
            if(f==0){a0=h0;a1=h1;}
            else if(f==1){b0=h0;b1=h1;}
            else if(f>=2){fork_state[f*131072+ix]=h0;fork_state[f*131072+ix+32]=h1;}
        }
        __syncthreads();
        if(tid<n) {
            const float* z=sum[tid];
            sum_sq[((start+tid)*HV+i_hv)*8+i_v]=(z[0]+z[1]+z[2]+z[3])+(z[4]+z[5]+z[6]+z[7]);
        }
        __syncthreads();
    }
}
}

// Repack branch-private completed groups in their own scratch. All lanes
// finish reading the BF16 copy before reusing the first 72 of 256 bytes.
namespace q4_eng {
__global__ void prefix_pack30(__nv_bfloat16* extra, const int* base, const int* depth) {
    const int t=blockIdx.y, eg=blockIdx.x, d=threadIdx.x;
    if (eg>=((*base+depth[t]+1)>>2)-(*base>>2)) return;
    auto* p=extra+(t*ENG_QSA_TREE_EXTRA_G+eg)*128;
    const float k=__bfloat162float(p[d]);
    __shared__ uint8_t scales[8];
    __syncthreads();
    q4_qsa_store_k_nvfp4(d,k,reinterpret_cast<uint4*>(p),
                        reinterpret_cast<uint32_t*>(p+32),scales);
}
}
