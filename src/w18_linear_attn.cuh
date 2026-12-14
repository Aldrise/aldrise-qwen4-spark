// SPDX-License-Identifier: Apache-2.0
// Included inside q4_eng. One warp covers all 8 Q heads of a single row.
// Reuse the BF16 KV tile across four neighboring queries. Per-row QSA
// masks and the incomplete causal group stay independent of sibling rows.
// Fixed absolute key tiles prevent a future row from changing an earlier
// row's reduction order. Beyond the bitmap range gather only the selected
// groups of a single row, retaining the same CUDA Graph at every depth.
#pragma once

__global__ void __launch_bounds__(128, 2) w18_linear_attn_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    const int32_t* __restrict__ groups, const int32_t* __restrict__ counts,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl,
    const int32_t* __restrict__ base, int M) {
    constexpr unsigned FULL=0xffffffffu;
    const int pb=*base, tid=threadIdx.x, lane=tid&31, w=tid>>5;
    const int kh=blockIdx.y, sp=blockIdx.z, splits=gridDim.z;
    const int row=lane>>2, pair=lane&3;
    const bool gather=groups && pb+M>8192;
    const int t0=gather?int(blockIdx.x):int(blockIdx.x)*4;
    if(t0>=M) return;
    const int t=t0+w, live=gather?1:min(4,M-t0);
    const bool active=w<live;
    const int end=pb+t+1, n=gather?counts[t0]:0;
    const int limit=gather?4*n+((pb+t0+1)&3):pb+t0+live;
    __shared__ uint4 stages[2][2][16][32];
    __shared__ unsigned selected[4][64];
    if(groups && !gather) {
        selected[w][lane]=selected[w][lane+32]=0;
        __syncwarp();
        if(active) {
            for(int i=lane;i<counts[t];i+=32) {
                const int g=groups[t*512+i];
                atomicOr(&selected[w][g>>5],1u<<(g&31));
            }
        }
        __syncwarp();
    }
    auto issue=[&](int id,int start) {
        const int r=tid>>3, j=start+r;
        const bool ok=j<limit;
        int phys=ok?j:0;
        if(gather && ok) phys=j<4*n?4*groups[t0*512+(j>>2)]+(r&3)
                                    :((pb+t0+1)&~3)+(r&3);
        const int off=(phys*2+kh)*32;
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int col=(tid&7)+8*i;
            eng_cp_async_cg_16(&stages[id][0][r][col^(r&7)],reinterpret_cast<const uint4*>(kc)+off+col,ok);
            eng_cp_async_cg_16(&stages[id][1][r][col^(r&7)],reinterpret_cast<const uint4*>(vc)+off+col,ok);
        }
        eng_cp_async_commit();
    };
    const int start=sp*16, stride=splits*16;
    if(start<limit) issue(0,start);
    uint2 qb[16];
    float4 out[16]={};
    float mx[2]={-1.e30f,-1.e30f},den[2]={};
    if(active) {
        const auto *qp=reinterpret_cast<const uint32_t*>(q)+(t*16+kh*8+row)*128;
        #pragma unroll
        for(int d=0;d<16;++d) qb[d]=make_uint2(qp[8*d+pair],qp[8*d+pair+4]);
    }
    int id=0;
    #pragma unroll 1
    for(int start_k=start;start_k<limit;start_k+=stride,id^=1) {
        eng_cp_async_wait<0>();
        __syncthreads(); // this tile ready and previous tile consumed
        if(start_k+stride<limit) issue(id^1,start_k+stride);
        if(!active) continue;
        auto valid=[&](int key) {
            if(gather) return key<limit;
            return key<end && (!groups || key>=(end&~3) ||
                   (selected[w][key>>7] & (1u<<((key>>2)&31))));
        };
        const bool lo=valid(start_k+row), hi=valid(start_k+row+8);
        if(!__any_sync(FULL,lo||hi)) continue;
        float4 a={};
        #pragma unroll
        for(int d=0;d<16;++d) {
            uint4 k;
            const int r=lane&15;
            eng_ldmatrix_x4(k.x,k.y,k.z,k.w,&stages[id][0][r][(d*2+(lane>>4))^(r&7)]);
            eng_mma_m16n8k16_f32_bf16(a.x,a.y,a.z,a.w,k.x,k.y,k.z,k.w,qb[d].x,qb[d].y);
        }
        const float scores[4]={a.x,a.y,a.z,a.w};
        float p[4],alpha[2];
        #pragma unroll
        for(int j=0;j<2;++j) {
            const float x=lo?scores[j]*0.0625f:-1.e30f;
            const float y=hi?scores[j+2]*0.0625f:-1.e30f;
            float high=fmaxf(x,y);
            #pragma unroll
            for(int s=4;s<=16;s*=2) high=fmaxf(high,__shfl_xor_sync(FULL,high,s));
            high=fmaxf(high,mx[j]);
            alpha[j]=__expf(mx[j]-high);
            p[j]=lo?__expf(x-high):0.f;
            p[j+2]=hi?__expf(y-high):0.f;
            float sum=p[j]+p[j+2];
            #pragma unroll
            for(int s=4;s<=16;s*=2) sum+=__shfl_xor_sync(FULL,sum,s);
            den[j]=fmaf(den[j],alpha[j],sum);
            mx[j]=high;
        }
        // Split probabilities before P*V, using the same BF16 expansion
        // as the small-row W9 path. Combine tile numerators in FP32.
        uint32_t pt[3][2];
        #pragma unroll
        for(int j=0;j<2;++j) {
            float x=p[2*j],y=p[2*j+1];
            #pragma unroll
            for(int u=0;u<3;++u) {
                const auto b=__floats2bfloat162_rn(x,y);
                pt[u][j]=w4_pt(b,lane);
                const auto f=__bfloat1622float2(b);
                x-=f.x; y-=f.y;
            }
        }
        #pragma unroll
        for(int d=0;d<16;++d) {
            uint4 v;
            const int r=(lane&7)+(lane>>4)*8;
            eng_ldmatrix_x4_trans(v.x,v.y,v.z,v.w,&stages[id][1][r][(d*2+((lane>>3)&1))^(r&7)]);
            float4 y={};
            #pragma unroll
            for(int u=2;u>=0;--u)
                eng_mma_m16n8k16_f32_bf16(y.x,y.y,y.z,y.w,v.x,v.y,v.z,v.w,pt[u][0],pt[u][1]);
            out[d].x=fmaf(out[d].x,alpha[0],y.x);
            out[d].y=fmaf(out[d].y,alpha[1],y.y);
            out[d].z=fmaf(out[d].z,alpha[0],y.z);
            out[d].w=fmaf(out[d].w,alpha[1],y.w);
        }
    }
    if(active) {
        const int ml=(t*16+kh*8+2*pair)*splits+sp;
        if(!row) {
            pm[ml]=mx[0]; pm[ml+splits]=mx[1];
            pl[ml]=den[0]; pl[ml+splits]=den[1];
        }
        #pragma unroll
        for(int d=0;d<16;++d) {
            const int off=ml*256+d*16+row;
            po[off]=out[d].x; po[off+splits*256]=out[d].y;
            po[off+8]=out[d].z; po[off+splits*256+8]=out[d].w;
        }
    }
}
