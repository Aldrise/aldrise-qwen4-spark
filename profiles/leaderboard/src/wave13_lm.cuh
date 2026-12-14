// Single-vector screen for the split, greedy prefill epilogue only.
// W9 radius and quantization helpers are copied verbatim by wave13_lm.py.
#pragma once
#include "w13_radius.cuh"
namespace w13_lm {
using namespace w13_pf_lm;
using q4_lm_cert::f32_to_ord_u32;
using q4_lm_cert::ord_u32_to_f32;
using q4_lm_cert::cert_pack_max_val_id;
constexpr int CAP=16384;
struct Result { int keep; int certified; packed winner; };
struct Work {
    Result r;
    Workspace tmp;
    packed proxy;
    uint32_t reach;
    float norm;
    float lower;
    int ids[CAP];
    float2 bounds[CAP];
};
// Inputs are BF16. The reference is a 2048-term FP32 GEMV, not the W9
// warp reduction. Enclose either order, including a rounding allowance
// for both reductions. gamma_2048(2^-23) + gamma_69(2^-23) < 2^-11.
// The guard term also dominates FTZ effects over the W9 checked range.
__device__ inline float dot_err(float2 wr,float h) {
    return __fmaf_ru(__fadd_ru(wr.x,wr.y),__fmul_ru(h,0x1p-11f),0x1p-42f);
}
__device__ inline int dot16(uint2 a,const int* x) {
    int v = __dp4a(int(unpack(a.x)),x[0],0);
    v=__dp4a(int(unpack(a.x>>16)),x[1],v);
    v=__dp4a(int(unpack(a.y)),x[2],v);
    return __dp4a(int(unpack(a.y>>16)),x[3],v);
}
// One lane per vocabulary row. Contiguous loads in the loader's [tile,g,lane] layout.
__global__ void __launch_bounds__(128)
w13_lm_screen_k(Work* a,const uint4* q,const uint16_t* scales16,float ws2,
                const float2* radius,float* upper) {
    const int t=threadIdx.x,r=blockIdx.x*128+t;
    __shared__ int sx[128][4];
    __shared__ float gs[128];
    *reinterpret_cast<int4*>(sx[t])=*reinterpret_cast<int4*>(a->tmp.xq[t][0]);
    gs[t]=a->tmp.xs[t][0];
    __syncthreads();
    float acc=0;
    #pragma unroll 4
    for(int g=0;g<64;g++){
        int off=(r>>5)*2048+g*32+(r&31);
        uint4 pack=q[off];
        float2 s=scales(scales16[off]);
        int lo=dot16(make_uint2(pack.x,pack.y),sx[2*g]);
        int hi=dot16(make_uint2(pack.z,pack.w),sx[2*g+1]);
        acc=__fmaf_rn(float(lo)*s.x,gs[2*g],acc);
        acc=__fmaf_rn(float(hi)*s.y,gs[2*g+1],acc);
    }
    float z=__fmul_rn(acc,ws2);
    float2 wr=radius[r],hx=a->tmp.hx[0];
    // Cauchy-Schwarz on both approximation errors. Signed DP4A and
    // scale*partial are exact. 129 FP32 roundings cost < 2^-15.
    float e=__fmaf_ru(wr.x,hx.x,__fmaf_ru(wr.y,hx.y,dot_err(wr,hx.x)));
    e=__fmaf_ru(wr.y,__fmul_ru(0x1p-15f,__fadd_ru(hx.x,hx.y)),e);
    upper[r]=isfinite(e)&&isfinite(z)?__fadd_ru(z,e):CUDART_INF_F;
    unsigned u=f32_to_ord_u32(isfinite(z)?z:0.f);
    unsigned m=__reduce_max_sync(~0u,u);
    unsigned k=__reduce_max_sync(~0u,m==u?unsigned(r):0u);
    if(!(t&31)) atomicMax(&a->proxy,(packed(m)<<32)|k);
}
__device__ inline float dot(const bf* x,const bf* w,int r) {
    float z=0;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int j=32*i+(threadIdx.x&31);
        uint4 xv=reinterpret_cast<const uint4*>(x)[j];
        uint4 wv=reinterpret_cast<const uint4*>(w+r*2048)[j];
        #pragma unroll
        for(int k=0;k<4;k++) {
            auto u=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&xv)[k]);
            auto v=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&wv)[k]);
            z=__fmaf_rn(u.x,v.x,__fmaf_rn(u.y,v.y,z));
        }
    }
    #pragma unroll
    for(int j=16;j;j>>=1) z+=__shfl_xor_sync(~0u,z,j);
    return z;
}
__global__ void w13_lm_seed_k(Work* a,const bf* x,const bf* w,const float2* wr) {
    int r=int(uint32_t(a->proxy));
    float z=dot(x,w,r);
    float d=dot_err(wr[r],a->tmp.hx[0].x);
    if(!threadIdx.x) {
        a->lower=isfinite(z)&&isfinite(d)?__fsub_rd(z,d):-CUDART_INF_F;
        a->r.winner=0;
    }
}
__global__ void w13_lm_keep_k(Work* a,const float* upper) {
    int r=blockIdx.x*128+threadIdx.x;
    bool keep=upper[r]>=a->lower || r==int(uint32_t(a->proxy));
    unsigned b=__ballot_sync(~0u,keep);
    if(!b) return;
    int i=0,lane=threadIdx.x&31;
    if(!lane) i=atomicAdd(&a->r.keep,__popc(b));
    i=__shfl_sync(~0u,i,0)+__popc(b&((1u<<lane)-1));
    if(keep && i<CAP) a->ids[i]=r;
}
__global__ void w13_lm_dot_k(Work* a,const bf* x,const bf* w,const float2* wr) {
    if(a->r.keep>CAP) return;
    for(int i=blockIdx.x*4+(threadIdx.x>>5);i<a->r.keep;i+=gridDim.x*4) {
        int r=a->ids[i];
        float z=dot(x,w,r);
        float d=dot_err(wr[r],a->tmp.hx[0].x);
        if(!(threadIdx.x&31)){
            bool ok=isfinite(d)&&isfinite(z);
            a->bounds[i]=ok?make_float2(__fsub_rd(z,d),__fadd_ru(z,d)):
                             make_float2(-CUDART_INF_F,CUDART_INF_F);
            atomicMax(&a->r.winner,packed(cert_pack_max_val_id(ok?z:0.f,r)));
        }
    }
}
// Strict separation also covers the reference's per-thread tie handling.
// Overlapping intervals, invalid values and overflow go through the unchanged Lt path.
__global__ void w13_lm_finish_k(Work* a,packed* best) {
    __shared__ float low,other[8];
    int t=threadIdx.x;
    int n=a->r.keep;
    if(n<1||n>CAP){ if(!t)a->r.certified=0; return; }
    int id=int(uint32_t(a->r.winner));
    float most=-CUDART_INF_F;
    for(int i=t;i<n;i+=256) {
        float2 b=a->bounds[i];
        if(id==a->ids[i]) low=b.x;
        else most=fmaxf(most,b.y);
    }
    #pragma unroll
    for(int j=16;j;j>>=1) most=fmaxf(most,__shfl_xor_sync(~0u,most,j));
    if(!(t&31)) other[t>>5]=most;
    __syncthreads();
    if(!t) {
        for(int j=0;j<8;j++) most=fmaxf(most,other[j]);
        a->r.certified=isfinite(low)&&low>most&&low>-1e30f;
        if(a->r.certified) *best=a->r.winner;
    }
}
inline void screen(Work* a,const bf* x,const bf* w,const uint4* q,const uint16_t* s,
                   float ws2,const float2* wr,float* upper,packed* best,int v,cudaStream_t st) {
    w9_lm_quant_k<<<1,128,0,st>>>(x,&a->tmp,&a->proxy,&a->reach,&a->r.keep,&a->norm);
    w13_lm_screen_k<<<v/128,128,0,st>>>(a,q,s,ws2,wr,upper);
    w13_lm_seed_k<<<1,32,0,st>>>(a,x,w,wr);
    w13_lm_keep_k<<<v/128,128,0,st>>>(a,upper);
    w13_lm_dot_k<<<128,128,0,st>>>(a,x,w,wr);
    w13_lm_finish_k<<<1,256,0,st>>>(a,best);
}
} // namespace w13_lm
