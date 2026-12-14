// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdio>
#include <cstdlib>
namespace w32 {
// Fixed for the process lifetime, including graph capture and replay.
inline int mode() {
    static const int value=[](){
        const char* p=std::getenv("Q4_TOP12_EQ4");
        if (!p) return 0;
        if (*p<'0' || *p>'2' || p[1]) {
            std::fprintf(stderr,"Q4_TOP12_EQ4 expects 0 (stock), 1 (planes) or 2 (packed).\n");
            std::abort();
        }
        return int(*p-'0');
    }();
    return value;
}
// Immutable per process. Changing theta changes the speculative target.
inline float verify_theta() {
    static const float theta=[](){
        const char* p=std::getenv("Q4_RC20_THETA");
        if (!p) return 0.f;
        char* end=nullptr;
        const float value=std::strtof(p,&end);
        if (end==p || *end || !(value>=0.f && value<=1.f)) {
            std::fprintf(stderr,"Q4_RC20_THETA expects 0 (always Top-12) or a threshold in (0,1].\n");
            std::abort();
        }
        return value;
    }();
    return theta;
}
constexpr unsigned ALL = 0xffffffffu;

// Launch one CTA of max(8,M) warps. One warp ranks each row of the
// physical [M,272] tensor. No expert appears twice in one finite row,
// so the complete inverted index fits in 256 shared uint32 masks.
template<bool Dynamic=false>
__global__ void __launch_bounds__(1024) route12(
    const float* __restrict__ router, int* __restrict__ ids, float* __restrict__ wts,
    float* __restrict__ gate, int* __restrict__ active, int* __restrict__ offsets,
    int* __restrict__ nactive, int* __restrict__ counts, int* __restrict__ toks,
    int* __restrict__ slots, float* __restrict__ weights, int M,
    const int* __restrict__ src_row=nullptr, float theta=0.f,
    int* __restrict__ nassign=nullptr, int* __restrict__ trace=nullptr) {
    const int tid=threadIdx.x, m=tid>>5, lane=tid&31;
    __shared__ unsigned mask[256];
    __shared__ int scan[8], base[256];
    if (tid<256) mask[tid]=0;
    int chosen=0;
    float prob=0.f;
    int keff=12;
    __syncthreads();
    if (m<M) {
        // W17 prunes the proposed tree before routing the retained rows.
        // Its logits are still in pre-cut order. S1 and S2 use compact rows.
        const float* r=router+(src_row ? src_row[m] : m)*272;
        if (!lane) gate[m]=1.f/(1.f+expf(-r[256]));
        float x[8];
        #pragma unroll
        for (int i=0;i<8;i++) x[i]=r[lane+32*i];
        // Wave 34 mass gate uses the full 256-way denominator. The
        // shared gate at offset 256 is independent of routed probabilities.
        float all_mass=0.f;
        if constexpr (Dynamic) {
            float mx=-CUDART_INF_F;
            #pragma unroll
            for (int i=0;i<8;++i) mx=fmaxf(mx,x[i]);
            #pragma unroll
            for (int off=16;off;off>>=1) mx=fmaxf(mx,__shfl_xor_sync(ALL,mx,off));
            #pragma unroll
            for (int i=0;i<8;++i) all_mass+=expf(x[i]-mx);
            #pragma unroll
            for (int off=16;off;off>>=1) all_mass+=__shfl_xor_sync(ALL,all_mass,off);
        }
        float vmax=0.f, s8=0.f;
        #pragma unroll 1
        for (int k=0;k<12;k++) {
            float v=-CUDART_INF_F;
            int id=256;
            #pragma unroll
            for(int i=0;i<8;i++) if(x[i]>v){v=x[i];id=lane+32*i;}
            // Monotone unsigned key. Resolve exact ties by expert number,
            // including ties between lanes and between +/-0.
            unsigned bits=__float_as_uint(v==0.f ? 0.f : v);
            unsigned key=bits^((bits>>31)?ALL:0x80000000u);
            unsigned best=__reduce_max_sync(ALL,key);
            int winner=__reduce_min_sync(ALL,(key==best)?id:256);
            if (winner>=256) asm volatile("trap;");
            v=__uint_as_float(best^((best>>31)?0x80000000u:ALL));
            if (!k) vmax=v;
            float p=expf(v-vmax);
            if (k<8) s8+=p;
            if (k==lane){ chosen=winner; prob=p; }
            if constexpr (Dynamic) {
                // Every lane sees the same mass and exits together.
                if (k==7 && s8/all_mass>=theta) { keff=8; break; }
            }
            #pragma unroll
            for(int i=0;i<8;i++) if(lane+32*i==winner) x[i]=-CUDART_INF_F;
        }
        if (lane<keff) {
            atomicOr(mask+chosen,1u<<m);
            prob/=s8;
            ids[12*m+lane]=chosen; wts[12*m+lane]=prob;
        } else if (lane<12) {
            ids[12*m+lane]=-1; wts[12*m+lane]=0.f;
        }
    }
    __syncthreads();
    // Scan three integer fields jointly, 10 bits per field. Low field
    // counts slots (<=384), middle counts active experts (<=256), high
    // counts buckets requiring multiple MMA tiles (<=42). No carry.
    int cnt=0, packed=0;
    if(tid<256) {
        cnt=__popc(mask[tid]);
        counts[tid]=cnt;
        packed=cnt+((cnt!=0)<<10)+((cnt>8)<<20);
        #pragma unroll
        for(int i=1;i<32;i*=2) {
            int p=__shfl_up_sync(ALL,packed,i);
            if(lane>=i) packed+=p;
        }
        if(lane==31) scan[m]=packed;
    }
    __syncthreads();
    if(!m) {
        int p=lane<8 ? scan[lane] : 0;
        #pragma unroll
        for(int i=1;i<8;i*=2) {
            int b=__shfl_up_sync(ALL,p,i);
            if(lane>=i) p+=b;
        }
        if(lane<8) scan[lane]=p;
        if(lane==7) {
            const int active_count=(p>>10)&1023;
            *nactive=active_count;
            if constexpr (Dynamic) {
                const int live=p&1023;
                *nassign=live;
                // Existing optional Q4_VERIFY_TRACE, one word per layer.
                if (trace) *trace=active_count | (M<<10) | (((12*M-live)/4)<<16);
            }
        }
    }
    __syncthreads();
    if(tid<256 && cnt) {
        packed+=m ? scan[m-1] : 0;
        int off=(packed&1023)-cnt;
        int heavy=packed>>20;
        int pos=cnt>8 ? heavy-1 : (scan[7]>>20)+((packed>>10)&1023)-heavy-1;
        active[pos]=tid;
        offsets[pos]=off;
        base[tid]=off;
    }
    __syncthreads();
    if(m<M && lane<keff) {
        const int i=base[chosen]+__popc(mask[chosen]&((1u<<m)-1));
        toks[i]=m;
        // Stock grouped S2 addresses token*8+slot. Encode the additional
        // four-column stride here so the destination is [M,12,2048].
        slots[i]=4*m+lane;
        weights[i]=prob;
    }
}


// RC19 keeps RC18's FP32 rank order on the compact Wave 32 slot layout.
// Folding 0..3 with 8..11 in BF16 would introduce an extra rounding point.
__global__ void combine12(
        const float* __restrict__ shared_y, const float* __restrict__ gate,
        const __nv_bfloat16* __restrict__ slots, __nv_bfloat16* __restrict__ y,
        const int* __restrict__ dynamic_ids=nullptr) {
    const int m=blockIdx.y, h=blockIdx.x*256+threadIdx.x;
    float acc=__fmul_rn(shared_y[m*2048+h],gate[m]);
    #pragma unroll
    for (int k=0;k<8;++k)
        acc=__fadd_rn(acc,__bfloat162float(slots[(m*12+k)*2048+h]));
    // The first missing rank is exactly eight. Never read discarded slots.
    if (!dynamic_ids || dynamic_ids[12*m+8]>=0) {
        #pragma unroll
        for (int k=8;k<12;++k)
            acc=__fadd_rn(acc,__bfloat162float(slots[(m*12+k)*2048+h]));
    }
    y[m*2048+h]=__float2bfloat16_rn(acc);
}
} // namespace w32
