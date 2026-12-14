// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 32. Derived from the Wave 28 persistent dual-pool proposer.
// Native v20 block 24 only. Launch seed<<<1,256>>> before the cooperative
// 96 x 256 grid on the same stream. Check occupancy >= 2 and 48 usable SMs.
// alias Inputs.root and Inputs.prior to pure->tok+1 and pure->lp+1.
// Pass the W9 shortlist scores in Inputs.base in exactly Inputs.sub order.
// Depth d is zero-based internally. No verifier, target draws or commit here.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace spancast_poe {
namespace cg=cooperative_groups;
using u32=unsigned;
using BF=__nv_bfloat16;
constexpr int D=512,F=2048,U=128,B=4,T=23,NT=256,NW=NT/32;
constexpr int ZT=2*D*2*F/1024, RT=2*D*(F+D)/1024, UT=F*D/1024;
constexpr int blocks=96,profileWords=64+blocks;
constexpr float EPS=1.e-6f;
struct alignas(32) Tile { u32 q[3][32]; half scales[16]; };
static_assert(sizeof(Tile)==416);
constexpr int weightBytes=sizeof(Tile)*(ZT+RT+UT);
struct Schedule {
    float lambda[15],gamma[23],tau;
};
// Bind these 39 floats once per module before the first seed launch.
// Both seed experts share the frozen anchor logits (no v28 transition
// exists before the seed). lambda[0] is therefore fixed by convention.
static __device__ __constant__ Schedule schedule;
struct Inputs {
    const BF* z;                  // T x F, pre-head v20
    const int* root;              // B full target IDs
    const float* prior;           // B root scores
    const int* hist;              // 5 target IDs through anchor
    const int* sub;               // T x U shared draft-index shortlist
    const float* ctx;             // T x (256+64+64) v20 hidden, q34 and q56
    const float* base;            // T x U unary logits, same ranks as sub
};
struct Frozen {
    const BF* embedding;          // target IDs, F channels
    const BF* lm;                 // v20 restored NVFP4 BF16 values, 98304 x F
    const int* vocab;             // draft -> target
    const int8_t* succ;
    const float* scale;
    const BF* pred;
    const BF* e[8];               // v20 3/4 and 5/6-gram tables
    const BF* k[2];
    float gate[4];
};
// The frozen unary head supplies its native 32-entry shortlist, full
// complement and context-only projections, in addition to K64 for v28.
struct alignas(16) BaseSlot {
    int sub[32];
    float score[32], mx, tail;
};
struct BaseInputs {
    const BaseSlot* slots;          // T W9 slots, stable tie order, with tail
    const float *hp, *q34, *q56;    // T rows, widths 256, 64, 64
    const __nv_bfloat162* proj;     // [128 pairs][128 outputs] transposed k[0:2]
};
// Layout identical to W16Pool consumed by the existing Wide L2 ranker.
// Use only [0,n) of each array. Entry zero is the committed anchor.
struct BasePool {
    int n,root,hist[5],par[192],tok[192],dep[192];
    float lp[192];
};
static_assert(sizeof(BaseSlot)==272 && sizeof(BasePool)==3100);
struct Outputs {
    int parent[T][B];
    int col[T][B];                // shortlist index, root uses input order
    int token[T][B];              // target ID
    float score[T][B];            // cumulative log p
};
enum Phase { CTX,GATHER, REC, STATE, RESIDUAL, EMB, KEY, MARK, READ, PHASES };
struct alignas(16) Scratch {
    int flag[PHASES][32], base_ready[6], path[128][5];
    unsigned long long selected[T];
    int ids[T][U];
    alignas(16) half z[24][F*2];              // concatenated H32(RMS(Z)) + H32(RMS(Zprev))
    float scale[T], context[24][2*D];
    alignas(16) half cand[2][U][F], ht[2][B][D];
    float rec[B][2*D], h[2][B][D];
    alignas(16) half up[B][D];
    alignas(16) float y[B][F], yscale[B];
    int hist[2][B][5];
    alignas(16) float emb[B][2][256], key[B][2][64];
    alignas(16) int8_t m[B][256];
    float ms[B], mark[B][U], unary[B][U];
};
struct Shared {
    float split[NW][128];
    float part[NW];
    alignas(8) float scores[B*B];
    int ids[B*B];
};
__device__ __forceinline__ float sum32(float v) {
    #pragma unroll
    for(int h=16;h;h>>=1) v+=__shfl_xor_sync(~0u,v,h);
    return v;
}
__device__ __forceinline__ float had(float v) {
    #pragma unroll
    for(int h=1;h<32;h*=2) {
        float w=__shfl_xor_sync(~0u,v,h);
        v=w+((threadIdx.x&h)?-v:v);
    }
    return v*0.17677669529663688f;
}
__device__ __forceinline__ float invnorm(float squares,int n,float* partial) {
    squares=sum32(squares);
    if((threadIdx.x&31)==0) partial[threadIdx.x/32]=squares;
    __syncthreads();
    float total=0;
    #pragma unroll
    for(int i=0;i<NW;i++) total+=partial[i];
    return rsqrtf(total*(1.f/n)+EPS);
}
__device__ __forceinline__ int packed(int i) {
    return (i&~63)|((i&6)<<3)|((i&56)>>2)|(i&1);
}
// Each Q3 lane contains 16 pairs of adjacent coefficients. A word holds
// five pairs with even codes in the low half and odd codes in the high half.
// The top bit in each half carries one of the last pair's three bit planes.
__device__ __forceinline__ u32 decode(u32 word,half2 scale) {
    u32 bits=((word<<1)&0x000e000eu)|0x64016401u;
    half2 t=__hsub2(*reinterpret_cast<half2*>(&bits),__float2half2_rn(1032.0f));
    half2 r=__hmul2(t,scale);
    return *reinterpret_cast<u32*>(&r);
}
template<int J>
__device__ __forceinline__ u32 fragment(u32 a,u32 b,u32 c,half2 scale) {
    u32 code;
    if constexpr (J<5) code=a>>(3*J);
    else if constexpr (J<10) code=b>>(3*(J-5));
    else if constexpr (J<15) code=c>>(3*(J-10));
    else code=((a>>15)&0x10001u)|((b>>14)&0x20002u)|((c>>13)&0x40004u);
    return decode(code,scale);
}
template<int J>
__device__ __forceinline__ void mma(float4& v,u32 a,u32 b,u32 c,half2 s0,half2 s1,
                                    const uint4 x) {
    u32 f0=fragment<4*J+0>(a,b,c,s0),f1=fragment<4*J+1>(a,b,c,s1);
    u32 f2=fragment<4*J+2>(a,b,c,s0),f3=fragment<4*J+3>(a,b,c,s1);
    u32 h0=(J&1)?x.z:x.x,h1=(J&1)?x.w:x.y;
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
      : "r"(f0),"r"(f1),"r"(f2),"r"(f3),"r"(h0),"r"(h1));
}
__device__ __forceinline__ float max32(float x) {
    // Map finite floats to monotone signed integers for one warp REDUX.
    int i=__float_as_int(x);
    int v=__reduce_max_sync(~0u,i^((i>>31)&0x7fffffff));
    return __int_as_float(v^((v>>31)&0x7fffffff));
}
template<int K,int M,int C>
__device__ __forceinline__ void dot16(int tile, float* y, const half* x, const Tile* w,
                                      Shared& s,const BF* residual=nullptr) {
    static_assert(K%(NW*64)==0 && M%16==0 && (C==4||C==8));
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int row=lane/4, col=2*(lane%4);
    float4 acc=make_float4(0,0,0,0);
    #pragma unroll 1
    for(int i=warp;i<K/64;i+=NW) {
        const Tile* t=&w[tile*(K/64)+i];
        u32 a=t->q[0][lane], b=t->q[1][lane], c=t->q[2][lane];
        half2 s0=__half2half2(t->scales[row]);
        half2 s1=__half2half2(t->scales[row+8]);
        const uint4* z=reinterpret_cast<const uint4*>(x+(row%C)*K+i*64+col*8);
        mma<0>(acc,a,b,c,s0,s1,z[0]); mma<1>(acc,a,b,c,s0,s1,z[0]);
        mma<2>(acc,a,b,c,s0,s1,z[1]); mma<3>(acc,a,b,c,s0,s1,z[1]);
    }
    if(col<C) {
        s.split[warp][(col+0)*16+row]=acc.x;
        s.split[warp][(col+1)*16+row]=acc.y;
        s.split[warp][(col+0)*16+row+8]=acc.z;
        s.split[warp][(col+1)*16+row+8]=acc.w;
    }
    __syncthreads();
    if(threadIdx.x<16*C) {
        float v=0;
        #pragma unroll
        for(int j=0;j<NW;j++) v+=s.split[j][threadIdx.x];
        int o=tile*16+threadIdx.x%16;
        if(residual) v+=float(residual[o]);
        y[threadIdx.x/16*M+o]=v;
    }
}
__device__ __forceinline__ float sigmoid(float x) { return __fdividef(1.f,1.f+__expf(-x)); }
__device__ __forceinline__ float bf(float x) { return float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void start(const Inputs& a,Scratch* t,Outputs* o,Shared& s,int depth) {
    int d=blockIdx.x, i=threadIdx.x;
    if(d<T) {
        const BF* z=a.z+min(d,depth-1)*F;
        float ss=0;
        #pragma unroll
        for(int j=i;j<F;j+=NT) { float x=float(z[j]); ss+=x*x; }
        float inv=invnorm(ss,F,s.part);
        if(i==0) t->scale[d]=1.f/inv;
        #pragma unroll
        for(int j=i;j<F;j+=NT) {
            half x=__float2half(had(float(z[j])*inv));
            t->z[d][packed(j)]=x;
            t->z[(d+1)%T][packed(j)+F]=x;
            if(!d) t->z[T][j]=t->z[T][j+F]=__float2half(0.f);
        }
    }
    if(d<B) {
        if(i==0) {
            o->token[0][d]=a.root[d]; o->score[0][d]=a.prior[d];
            o->parent[0][d]=0; o->col[0][d]=d;
        }
        if(i<5) t->hist[0][d][i]=i==4?a.root[d]:a.hist[i+1];
        for(int j=i;j<D;j+=NT) { t->h[0][d][j]=0.f; t->ht[0][d][j]=__float2half(0.f); }
    }
}
// Overlap candidate-base embedding transformation with the preceding readout.
// Two rotating shortlists let one block stage the next embeddings while
// other blocks still read the previous ones. The packed order makes every
// eight-pair operand contiguous, without changing any H32 or MMA reduction.
__device__ __forceinline__ void gather(const Frozen& f,Scratch* t, Shared& s,int r,int tok,const BF* data=nullptr,int batch=0) {
    const BF* e=data?data:f.embedding+tok*F;
    float ss=0.f;
    #pragma unroll
    for(int i=threadIdx.x;i<F;i+=NT) { float x=float(e[i]); ss+=x*x; }
    float inv=invnorm(ss,F,s.part);
    #pragma unroll
    for(int i=threadIdx.x;i<F;i+=NT) t->cand[batch][r][packed(i)]=__float2half(had(inv*float(e[i])));
}

// Each projection CTA decodes a private 16 x 64 fragment per warp once.
// Reuse these Q3 coefficients in registers for every recurrent level.
struct Resident { u32 x[16]; };
template<int J=0>
__device__ __forceinline__ void fill(Resident& dst,u32 a,u32 b,u32 c,half2 s0,half2 s1) {
    dst.x[J]=fragment<J>(a,b,c,(J&1)?s1:s0);
    if constexpr (J<15) fill<J+1>(dst,a,b,c,s0,s1);
}
__device__ __forceinline__ void pin(Resident& dst,const Tile* g) {
    const int l=threadIdx.x%32,row=l/4;
    fill(dst,g->q[0][l],g->q[1][l],g->q[2][l],__half2half2(g->scales[row]),__half2half2(g->scales[row+8]));
}
__device__ __forceinline__ void cached_mma(float4& v,const Resident& t,const half* x) {
    uint4 x0=*reinterpret_cast<const uint4*>(x);
    uint4 x1=*reinterpret_cast<const uint4*>(x+8);
    #pragma unroll
    for(int j=0;j<4;j++){
        uint4 r=j<2?x0:x1;
        u32 a=(j&1)?r.z:r.x,b=(j&1)?r.w:r.y;
        asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
          : "r"(t.x[4*j]),"r"(t.x[4*j+1]),"r"(t.x[4*j+2]),"r"(t.x[4*j+3]),"r"(a),"r"(b));
    }
}
__device__ __forceinline__ void rec_cached(const Resident* w,Scratch* t,unsigned long long mask,
                                       Shared& s,int d,int tile) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int row=lane/4, col=2*(lane%4);
    const int beam=int(mask>>(9*(row%4)));
    const int id=beam&127,p=(beam>>7)&3;
    float4 acc=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<5;j++) {
        int i=warp+NW*j;
        const half* z=(j==4?t->ht[(d-1)&1][p]+warp*64:t->cand[(d-1)&1][id]+i*64)+col*8;
        cached_mma(acc,w[j],z);
    }
    if(col<B) {
        s.split[warp][(col+0)*16+row]=acc.x;
        s.split[warp][(col+1)*16+row]=acc.y;
        s.split[warp][(col+0)*16+row+8]=acc.z;
        s.split[warp][(col+1)*16+row+8]=acc.w;
    }
    __syncthreads();
    if(threadIdx.x<16*B) {
        float v=0;
        #pragma unroll
        for(int j=0;j<NW;j++) v+=s.split[j][threadIdx.x];
        t->rec[threadIdx.x/16][tile*16+threadIdx.x%16]=v;
    }
}
// Two residual tiles with identical K, sharing the MMA B operands.
__device__ __forceinline__ void up_cached(int tile,Scratch* t,const Resident* w,
                                        Shared& s,const BF* residual) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int row=lane/4, col=2*(lane%4);
    const half* z=t->up[row%B]+warp*64+col*8;
    #pragma unroll
    for(int j=0;j<2;j++) {
        float4 acc=make_float4(0,0,0,0);
        cached_mma(acc,w[j],z);
        if(col<B) {
            s.split[warp][j*64+(col+0)*16+row]=acc.x;
            s.split[warp][j*64+(col+1)*16+row]=acc.y;
            s.split[warp][j*64+(col+0)*16+row+8]=acc.z;
            s.split[warp][j*64+(col+1)*16+row+8]=acc.w;
        }
    }
    __syncthreads();
    if(threadIdx.x<128) {
        float v=0;
        #pragma unroll
        for(int j=0;j<NW;j++) v+=s.split[j][threadIdx.x];
        int o=tile*16+threadIdx.x%16+(threadIdx.x/64)*1024;
        t->y[threadIdx.x/16%4][o]=v+float(residual[o]);
    }
}
__device__ __forceinline__ void update(Scratch* t,const Outputs* o,Shared& s,int b,int d) {
    int p=d>1?int((t->selected[d-1]>>(b*9+7))&3):0;
    float h[D/NT],ss=0;
    #pragma unroll
    for(int j=0;j<D/NT;j++) {
        int i=j*NT+threadIdx.x;
        float u=t->rec[b][i]+t->context[d][i];
        float g=t->rec[b][D+i]+t->context[d][D+i];
        float old=t->h[(d-1)&1][p][i];
        float x=old+sigmoid(g)*(tanhf(u)-old);
        // The 2048-wide normalized rows are not 512-wide GRU states.
        // Nudge the latter with the already computed frozen Wz projection
        // of the current/previous hidden pair only on an unbroken match.
        bool matched=d==1 ? o->token[0][b]+1==t->flag[CTX][1] : ((t->selected[d-1]>>(36+b))&1ull);
        if(matched && d<=15) x+=0.10f*(tanhf(t->context[d][i])-x);
        t->h[d&1][b][i]=x;
        h[j]=x; ss+=x*x;
    }
    float inv=invnorm(ss,D,s.part);
    #pragma unroll
    for(int j=0;j<D/NT;j++) {
        t->up[b][packed(j*NT+threadIdx.x)]=__float2half(had(inv*h[j]));
        t->ht[d&1][b][packed(j*NT+threadIdx.x)]=__float2half(had(h[j]));
    }
}
// Same dual wide Engram-56 keys as v20. One warp per table, slots=524288.
using u64=uint64_t;
static constexpr u64 MASK=0x3FFFFFFFFFFFFFFFULL;
__device__ __forceinline__ u64 chain(u64 p,u64 tok,u64 seed,u64 mul) {
    u64 x=((p^seed)*mul)&MASK;
    return x^(x>>29)^tok;
}
static __device__ __constant__ u64 hash_params[8][3]={
    {0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL},
    {0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL},
    {0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL},
    {0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL},
    {0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL},
    {0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL},
    {0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL},
    {0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL},
};
__device__ __forceinline__ void engram(const Frozen& f,Scratch* t,Shared& s,int b,int d) {
    int w=threadIdx.x/32, l=threadIdx.x%32;
    int p[5];
    if(d==1) {
        #pragma unroll
        for(int r=0;r<5;r++) p[r]=t->hist[0][b][r];
    } else {
        u64 bits=*reinterpret_cast<u64*>(s.scores)>>(9*b);
        #pragma unroll
        for(int r=0;r<4;r++) p[r]=t->hist[(d-2)&1][(bits>>7)&3][r+1];
        p[4]=t->ids[d-1][bits&127];
        if(threadIdx.x==0) {
            #pragma unroll
            for(int r=0;r<5;r++) t->hist[(d-1)&1][b][r]=p[r];
        }
    }
    u64 x=(u64(p[3])<<18)|p[4];
    if(w>=2) x|=u64(p[2])<<36;
    if(w>=4) x=chain(x,p[1],0x243F6A8885A308D3ULL,0x13198A2E03707345ULL);
    if(w>=6) x=chain(x,p[0],0x2B7E151628AED2A7ULL,0x3C6EF372FE94F82BULL);
    auto h=hash_params[w];
    x=((x^h[0])*h[1])&MASK;
    x=((x^(x>>29))*h[2])&MASK;
    int slot=(x^(x>>25))&524287;
    auto z=reinterpret_cast<BF (*)[256]>(s.split);
    reinterpret_cast<uint4*>(z[w])[l]=reinterpret_cast<const uint4*>(f.e[w]+slot*256)[l];
    __syncthreads();
    int i=threadIdx.x;
    #pragma unroll
    for(int j=0;j<2;j++) {
        int k=4*j;
        t->emb[b][j][i]=.5f*((float(z[k][i])+float(z[k+1][i]))
                              +(float(z[k+2][i])+float(z[k+3][i])));
    }
}
// Row per warp, four beams in registers.
__device__ __forceinline__ void keys(const Frozen& f,Scratch* t,int tile) {
    int r=tile*NW+threadIdx.x/32,l=threadIdx.x%32;
    int j=r/64, k=r%64;
    uint4 w=reinterpret_cast<const uint4*>(f.k[j]+k*256)[l];
    #pragma unroll
    for(int b=0;b<B;b++) {
        float a=0;
        #pragma unroll
        for(int u=0;u<2;u++) {
            float4 row=reinterpret_cast<float4*>(t->emb[b][j])[l*2+u];
            #pragma unroll
            for(int c=0;c<4;c++) a+=float(reinterpret_cast<BF*>(&w)[4*u+c])*reinterpret_cast<float*>(&row)[c];
        }
        a=sum32(a);
        if(!l) t->key[b][j][k]=a;
    }
}
__device__ __forceinline__ void markov(const Inputs& a,const Frozen& f,Scratch* t,Shared& s,int b,int d) {
    int i=threadIdx.x,w=i/32,l=i%32;
    int id=t->hist[(d-1)&1][b][4];
    float pred=bf(float(f.pred[id*256+i])*a.ctx[d*384+i]);
    if(w<2) {
        auto* q=a.ctx+d*384+256+w*64;
        auto* k=t->key[b][w];
        float q0=q[l],q1=q[l+32],k0=k[l],k1=k[l+32];
        float qi=rsqrtf(sum32(q0*q0+q1*q1)*(1.f/64)+EPS);
        float ki=rsqrtf(sum32(k0*k0+k1*k1)*(1.f/64)+EPS);
        float dot=sum32(q0*qi*(k0*ki)+q1*qi*(k1*ki))*(1.f/64);
        if(!l) s.scores[w]=sigmoid(f.gate[2*w]*dot+f.gate[2*w+1]);
    }
    __syncthreads();
    float x=bf(pred+bf(s.scores[0]*t->emb[b][0][i]+s.scores[1]*t->emb[b][1][i]));
    float mx=max32(fabsf(x));
    if(!l) s.part[w]=mx;
    __syncthreads();
    float total=0;
    #pragma unroll
    for(int j=0;j<NW;j++) total=fmaxf(total,s.part[j]);
    float sc=fmaxf(total*(1.f/127.f),1.e-8f);
    if(!i) t->ms[b]=sc;
    t->m[b][i]=int8_t(max(-127,min(127,__float2int_rn(x/sc))));
}
__device__ __forceinline__ void scores(const Inputs& a,const Frozen& f,Scratch* t,int tile,int d,int2 v,float scale) {
    int r=tile*NW+threadIdx.x/32,l=threadIdx.x%32;
    #pragma unroll
    for(int b=0;b<B;b++) {
        int2 x=reinterpret_cast<const int2*>(t->m[b])[l];
        int p=__dp4a(x.y,v.y,__dp4a(x.x,v.x,0));
        p=__reduce_add_sync(~0u,p);
        if(!l) t->mark[b][r]=float(p)*scale*t->ms[b];
    }
}
// Apply a common per-beam RMS scale to dot products in select(). Keep the
// product in FP32. Each CTA reads two distinct rows, shared across four beams.
__device__ __forceinline__ void head(const Inputs& a,const Frozen& f,Scratch* t,
                                      Shared& s,int tile,int d,const BF* fetched) {
    int i=threadIdx.x,warp=i/32,l=i%32;
    int r=tile*2+i/128,col=i%128;
    int id=a.sub[d*U+r];
    const BF* w=fetched?fetched:(f.lm+id*F);
    float acc[B]={};
    #pragma unroll 1
    for(int k=0;k<2;k++) {
        int ix=k*1024+col*8;
        #pragma unroll
        for(int h=0;h<2;h++) {
            uint2 row=*reinterpret_cast<const uint2*>(w+ix+4*h);
            #pragma unroll
            for(int b=0;b<B;b++) {
                float4 x=*reinterpret_cast<const float4*>(t->y[b]+ix+4*h);
                #pragma unroll
                for(int c=0;c<4;c++)
                    acc[b]+=float(reinterpret_cast<BF*>(&row)[c])*reinterpret_cast<float*>(&x)[c];
            }
        }
    }
    #pragma unroll
    for(int b=0;b<B;b++) {
        acc[b]=sum32(acc[b]);
        if(!l) s.split[b][warp]=acc[b];
    }
    __syncthreads();
    if(col<B) {
        float* p=s.split[col]+(i/128)*4;
        t->unary[col][r]=(p[0]+p[1])+(p[2]+p[3]);
    }
}
__device__ __forceinline__ void rms_out(Scratch* t,Shared& s,int b,int d) {
    float ss=0;
    #pragma unroll
    for(int i=threadIdx.x;i<F;i+=NT) { float x=t->y[b][i]; ss+=x*x; }
    float inv=invnorm(ss,F,s.part);
    if(!threadIdx.x) t->yscale[b]=inv*t->scale[d];
}
// Each warp reduces one parent, retaining K-major tie order. All log p are
// non-positive. The magnitude has monotone unsigned float bits. Positive
// infinity excludes masked ranks, including lanes 16..31 of K=48's tail.
struct Pick { float cost; int id; };
template<int group,int step>
__device__ __forceinline__ Pick exchange(Pick x,int lane) {
    Pick y{__shfl_xor_sync(~0u,x.cost,step),__shfl_xor_sync(~0u,x.id,step)};
    bool smaller=y.cost<x.cost || (y.cost==x.cost && y.id<x.id);
    bool ascending=bool(lane&group)==bool(lane&step);
    return smaller==ascending?y:x;
}
// Sort all 16 offers. Subtracting the prior in FP32 can collapse
// distinct costs into an exact tie, requiring a fresh rank tie break.
__device__ __forceinline__ Pick bitonic(Pick x,int l) {
    x=exchange<2,1>(x,l);
    x=exchange<4,2>(x,l); x=exchange<4,1>(x,l);
    x=exchange<8,4>(x,l); x=exchange<8,2>(x,l); x=exchange<8,1>(x,l);
    x=exchange<16,8>(x,l); x=exchange<16,4>(x,l);
    x=exchange<16,2>(x,l); x=exchange<16,1>(x,l);
    return x;
}
__device__ __forceinline__ void poll(const int* word,int count) {
    int n;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(n) : "l"(word) : "memory");
    }while(n<count);
}
template<int J>
__device__ __forceinline__ void select(const Inputs& a,const Frozen& f,Scratch* t,Outputs* o,
                                   Shared& s,int d,float* trace,int K,float alpha,float tau) {
    int l=threadIdx.x%32,b=threadIdx.x/32;
    // Warp 4 covers the next candidate bank concurrently with scoring.
    // The CTA barrier before the merge joins every acquire for publication.
    if(b==4 && !l) poll(&t->flag[GATHER][d],32);
    if(b==5 && !l && d<15) poll(&t->flag[CTX][d+1],1);
    if(b<B) {
        float x[J],mx=-CUDART_INF_F;
        float prior=d==1?a.prior[b]:s.split[0][b];
        float unary[J];
        #pragma unroll
        for(int j=0;j<J;++j) unary[j]=a.base[d*U+l+j*32];
        if(!l) poll(&t->flag[READ][d],32+16+4);
        __syncwarp();
        #pragma unroll
        for(int j=0;j<J;j++) {
            int r=l+32*j;
            float mk=r<K?t->mark[b][r]:0.f;
            // Per-expert log partitions cancel in the final conditional
            // softmax. Factor the shared Markov residual out of v28 once.
            float rec=t->yscale[b]*t->unary[b][r];
            float base=unary[j];
            float mix=d<15?schedule.lambda[d]:0.f;
            float z=(fmaf(mix,base-rec,rec)+schedule.gamma[d]*mk)/schedule.tau;
            x[j]=r<K?z:-CUDART_INF_F;
            mx=fmaxf(mx,x[j]);
#ifdef POE_TRACE
            if(trace) {
                int k=((d*B+b)*64+r)*4;
                trace[k]=rec; trace[k+1]=base; trace[k+2]=mk;
                trace[k+3]=float(t->ids[d][r]);
            }
#endif
        }
        mx=max32(mx);
        float dx=0;
        #pragma unroll
        for(int j=0;j<J;j++) dx+=__expf(x[j]-mx);
        float px=__logf(sum32(dx));
        #pragma unroll
        for(int j=0;j<J;j++) x[j]=fabsf(x[j]-mx-px);
        bool gated=false;
        #pragma unroll
        for(int j=0;j<B;j++) {
            float low=x[0]; int id=l;
            #pragma unroll
            for(int u=1;u<J;u++) {
                if(x[u]<low) { low=x[u]; id=l+u*32; }
            }
            auto cost=__uint_as_float(__reduce_min_sync(~0u,__float_as_uint(low)));
            int r=__reduce_min_sync(~0u,low==cost?id:INT_MAX);
            if(j==0) gated=__expf(-cost)>=tau;
            if(!l) {
                s.scores[b*B+j]=j&&gated?CUDART_INF_F:cost-prior;
                s.ids[b*B+j]=b*U+r;
            }
            #pragma unroll
            for(int u=0;u<J;u++) if(l+u*32==r) x[u]=CUDART_INF_F;
        }
    }
    __syncthreads();
    if(!b) {
        Pick x=bitonic({s.scores[l%16],s.ids[l%16]},l);
        // Each winner is parent * 128 + rank. Four distinct winners cannot
        // pack to zero, so a single release publishes the whole next frontier.
        int p=x.id/U, r=x.id%U;
        int nextToken=t->ids[d][r];
        int a0=__shfl_sync(~0u,x.id,0),a1=__shfl_sync(~0u,x.id,1),
            a2=__shfl_sync(~0u,x.id,2),a3=__shfl_sync(~0u,x.id,3);
        bool prefix=d==1 ? o->token[0][p]+1==t->flag[CTX][1] : ((t->selected[d-1]>>(36+p))&1ull);
        unsigned matches=__ballot_sync(~0u,l<4 && d<15 && prefix && t->flag[CTX][d+1]==nextToken+1);
        if(!l) {
            u64 packed=a0|(a1<<9)|(a2<<18)|(u64(a3)<<27)|(u64(matches)<<36);
            asm volatile("st.release.gpu.global.u64 [%0],%1;"::"l"(&t->selected[d]),"l"(packed):"memory");
        }

        if(l<B) {
            int tok=nextToken;
            o->parent[d][l]=p; o->col[d][l]=r;
            o->token[d][l]=tok; o->score[d][l]=-x.cost; s.split[0][l]=-x.cost;

        }

    }
}
// All workgroups are resident together. A counter per stage and depth gives
// monotone progress without reusing a flag or resetting it in flight.
// CTA barriers extend the release to all writers and the acquire to all readers.
__device__ __forceinline__ void ready(int* word) {
    __syncthreads();
    if(!threadIdx.x) {
        asm volatile("{.reg .u32 val; atom.release.gpu.global.add.u32 val,[%0],1;}" :: "l"(word) : "memory");
    }
}
__device__ __forceinline__ void await_count(const int* word,int count) {
    if(!threadIdx.x) {
        int n;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(n) : "l"(word) : "memory");
        }while(n<count);
    }
    __syncthreads();
}
// The v20 component of an inline probability mixture cannot be reused
// past the first diverging parent. Independently condition the pure
// successors on their own history. CTAs 94..95 are idle after projection
// in the single-pool kernel, so no additional cooperative blocks are needed.
__device__ __forceinline__ int best32(float value,int id) {
    unsigned bits=__float_as_uint(value);
    unsigned key=bits&0x80000000u ? ~bits : (bits^0x80000000u);
    unsigned best=__reduce_max_sync(~0u,key);
    return __reduce_max_sync(~0u,key==best?id:0);
}
template<bool Root,bool Greedy=false>
__device__ __forceinline__ void backbone(const Inputs& a,const Frozen& f,BaseInputs v,
                                        Scratch* t,BasePool* o,Shared& s,int lane,float* trace,int depth=T) {
    const int i=threadIdx.x,w=i/32,l=i%32;
    if(Root && !lane) {
        if(i<5) o->hist[i]=a.hist[i];
        if(!i) {
            o->par[0]=-1; o->tok[0]=o->root=a.hist[4];
            o->lp[0]=0.f; o->dep[0]=0;
        }
    }
    int off=Root?1:9, prev=Root?0:1, cnt=Root?1:8;
    for(int j=Root||Greedy?0:1;j<(Root?1:Greedy?min(15,depth):depth);j++) {
        // Native W9 frontier sizes. Keep all early offers, three beams
        // through levels 5 and 6, then both leaves of the best expansion.
        const int live=Greedy?1:!j?1:(j<=3?5:(j<=5?3:1));
        const int children=!j?8:(j<=4?4:2);
        if(j>1 && lane>=live) return;
        if(!Greedy && j>1 && j<=6) await_count(&t->base_ready[j-1],j<=4?5:3);
        else if(j) __syncthreads();
        for(int rank=lane;rank<live;rank+=2) {
            if(rank>=2) __syncthreads();
            // A prefetch per warp covers four native shortlist successors.
            int2 sv[4];
            #pragma unroll
            for(int k=0;k<4;k++)
                sv[k]=reinterpret_cast<const int2*>(f.succ+v.slots[j].sub[8*k+w]*256)[l];
            if constexpr(Greedy) {
                if(!j && i<5) s.ids[i+1]=a.hist[i];
                if(!i) {s.ids[0]=0; s.scores[0]=0.f;}
            } else if(!w) {
                float q=l<cnt?(j?o->lp[prev+l]:0.f):-CUDART_INF_F;
                int pos=0;
                for(int h=0;h<=rank;h++) {
                    pos=31-best32(q,31-l);
                    if(l==pos) q=-CUDART_INF_F;
                }
                int parent=prev+pos;
                if(!l) {
                    s.ids[0]=parent;
                    s.scores[0]=j?o->lp[parent]:0.f;
                }
                if(l<5) s.ids[1+l]=j?t->path[parent][l]:a.hist[l];
            }
            __syncthreads();
            int parent=s.ids[0],tok=s.ids[5];
            float prior=s.scores[0];
            u64 x=(u64(s.ids[4])<<18)|tok;
            if(w>=2) x|=u64(s.ids[3])<<36;
            if(w>=4) x=chain(x,s.ids[2],0x243F6A8885A308D3ULL,0x13198A2E03707345ULL);
            if(w>=6) x=chain(x,s.ids[1],0x2B7E151628AED2A7ULL,0x3C6EF372FE94F82BULL);
            auto h=hash_params[w];
            x=((x^h[0])*h[1])&MASK;
            x=((x^(x>>29))*h[2])&MASK;
            int slot=(x^(x>>25))&524287;
            float pred=bf(float(f.pred[tok*256+i])*v.hp[j*256+i]);
            auto z=reinterpret_cast<BF (*)[256]>(s.split);
            reinterpret_cast<uint4*>(z[w])[l]=reinterpret_cast<const uint4*>(f.e[w]+slot*256)[l];
            __syncthreads();
            float e[2];
            #pragma unroll
            for(int k=0;k<2;k++) {
                int a0=4*k;
                e[k]=.5f*((float(z[a0][i])+float(z[a0+1][i]))+
                          (float(z[a0+2][i])+float(z[a0+3][i])));
            }
            __syncthreads();
            auto pairs=reinterpret_cast<float2 (*)[128]>(s.split);
            float* packed_e=reinterpret_cast<float*>(s.split);
            packed_e[i]=e[0]; packed_e[i+256]=e[1];
            __syncthreads();
            if(i<128) {
                float sum=0.f;
                #pragma unroll 16
                for(int k=0;k<128;k++) {
                    float2 p=__bfloat1622float2(v.proj[k*128+i]);
                    float2 q=pairs[i/64][k];
                    sum=fmaf(p.x,q.x,fmaf(p.y,q.y,sum));
                }
                s.split[4][i]=sum;
            }
            __syncthreads();
            if(w<2) {
                auto q=(w?v.q56:v.q34)+j*64;
                auto k=s.split[4]+64*w;
                float q0=q[l],q1=q[l+32],k0=k[l],k1=k[l+32];
                float qi=rsqrtf(sum32(q0*q0+q1*q1)*(1.f/64)+EPS);
                float ki=rsqrtf(sum32(k0*k0+k1*k1)*(1.f/64)+EPS);
                float dot=sum32((q0*qi)*(k0*ki)+(q1*qi)*(k1*ki))*(1.f/64);
                if(!l) s.part[w]=sigmoid(dot*f.gate[2*w]+f.gate[2*w+1]);
            }
            __syncthreads();
            float em=bf(pred+bf(s.part[0]*e[0]+s.part[1]*e[1]));
            float am=max32(fabsf(em));
            if(!l) s.split[5][w]=am;
            __syncthreads();
            float mx=0;
            #pragma unroll
            for(int k=0;k<8;k++) mx=fmaxf(mx,s.split[5][k]);
            float scale=fmaxf(mx*(1.f/127.f),1.e-8f);
            reinterpret_cast<int8_t*>(s.split[6])[i]=int8_t(max(-127,min(127,__float2int_rn(
                                                        em*__fdividef(1.f,scale)))));
            __syncthreads();
            int2 ex=reinterpret_cast<const int2*>(s.split[6])[l];
            #pragma unroll
            for(int k=0;k<4;k++) {
                int idx=k*8+w;
                int acc=__dp4a(ex.y,sv[k].y,__dp4a(ex.x,sv[k].x,0));
                acc=__reduce_add_sync(~0u,acc);
                if(!l) {
                    float mk=float(acc)*f.scale[v.slots[j].sub[idx]]*scale;
                    float uv=v.slots[j].score[idx];
                    s.split[7][idx]=Root ? (uv+schedule.gamma[0]*mk)/schedule.tau : uv+mk;
#ifdef POE_TRACE
                    if(Root && trace) {
                        trace[idx*4]=trace[idx*4+1]=uv;
                        trace[idx*4+2]=mk;
                        trace[idx*4+3]=float(f.vocab[v.slots[j].sub[idx]]);
                    }
#endif
                }
            }
            __syncthreads();
            if constexpr(Greedy) {
                // Use the original 32-candidate v20 scorer, uncalibrated,
                // with its own exact greedy history even if the beam prunes it.
                if(!w) {
                    int col=best32(s.split[7][l],l);
                    if(!l) {
                        int y=f.vocab[v.slots[j].sub[col]];
                        for(int h=1;h<5;h++)s.ids[h]=s.ids[h+1];
                        s.ids[5]=y;
                        asm volatile("st.release.gpu.global.u32 [%0],%1;"::"l"(&t->flag[CTX][j+1]),"r"(y+1):"memory");
                    }
                }
            } else if(!w) {
                float val=s.split[7][l];
                float hi=Root?max32(val):fmaxf(max32(val),v.slots[j].mx);
                float sm=sum32(__expf(val-hi))+(Root?0.f:v.slots[j].tail*__expf(v.slots[j].mx-hi));
                float logz=hi+__logf(fmaxf(sm,1e-30f));
                for(int k=0;k<children;k++) {
                    int col=best32(val,l);
                    float raw=__shfl_sync(~0u,val,col);
                    if(l==col)val=-CUDART_INF_F;
                    if(l==k) {
                        int id=off+children*rank+k;
                        int y=f.vocab[v.slots[j].sub[col]];
                        o->par[id]=parent; o->tok[id]=y; o->dep[id]=j+1;
                        o->lp[id]=prior+fminf(-1e-5f,raw-logz);
                        #pragma unroll
                        for(int h=0;h<4;h++) t->path[id][h]=s.ids[2+h];
                        t->path[id][4]=y;
                    }
                }
            }
            if(!Root && !Greedy && j<=5) ready(&t->base_ready[j]);
        }
        prev=off; cnt=children*live; off+=cnt;
    }
    if(!Greedy && !lane && !i) o->n=off;
}
// One common Top-32 partition for all eight roots and their four-seed prefix.
__global__ __launch_bounds__(NT,2)
void seed(Inputs a,Frozen f,BaseInputs v,Scratch* t,BasePool* o,float* trace) {
    __shared__ __align__(16) Shared s;
    backbone<true>(a,f,v,t,o,s,0,trace);
}
__global__ __launch_bounds__(NT,2)
void propose(const Tile* w,Inputs a,Frozen f,Scratch* t,Outputs* o,float* trace,
             unsigned long long* ticks,int K,float alpha,float tau,int depth,BaseInputs v,BasePool* pure) {
    if(gridDim.x!=blocks || blockDim.x!=NT || depth<10 || depth>T ||
       K!=64 || alpha!=0.f) return;
    auto grid=cg::this_grid();
    __shared__ __align__(16) Shared s;
    int i=blockIdx.x;
    if(ticks&&!i&&!threadIdx.x) ticks[0]=clock64();
    start(a,t,o,s,depth);
    for(int k=i*NT+threadIdx.x;k<depth*U;k+=gridDim.x*NT)
        if(k%U<K) t->ids[k/U][k%U]=f.vocab[a.sub[k]];
    if(i>=B && i<2*B) { __syncthreads(); gather(f,t,s,i-B,a.root[i-B]); }
    if(i==0 && threadIdx.x<6) t->base_ready[threadIdx.x]=0;
    if(i==0 && threadIdx.x<T) t->selected[threadIdx.x]=0;
    if(i<PHASES && threadIdx.x<32) t->flag[i][threadIdx.x]=0;
    grid.sync();
    for(int k=i;k<192;k+=gridDim.x) {
        int d=(k/64)*8;
        dot16<2*F,2*D,8>(k%64,t->context[d],t->z[d],w,s);
        if(k+gridDim.x<192) __syncthreads();
    }
    // Only update() consumes this one-time projection. Other CTAs can
    // decode their resident fragments before the final context tile arrives.
    ready(&t->flag[CTX][0]);
    // Block IDs 0..12 run selection, recurrence staging, Engram and gates.
    // Remaining CTAs specialize in projections, keys/scores and readout.
    constexpr int nr=64,nk=16;
    if(ticks && !threadIdx.x){
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        ticks[64+i]=sm;
    }
    if(ticks&&!i&&!threadIdx.x) ticks[1]=clock64();
    auto stamp=[&](int d,int j) { if(ticks&&!threadIdx.x) ticks[1+(d-1)*2+j]=clock64(); };
    if(i==0) {
        for(int d=1;d<depth;d++) {

            stamp(d,1);
            select<2>(a,f,t,o,s,d,trace,64,0.f,tau);
            stamp(d,2);
            __syncthreads();
        }
    }else if(i<=4) {
        for(int d=1;d<depth;d++) {
            if(d==1) { await_count(&t->flag[CTX][0],96); await_count(&t->flag[CTX][1],1); }
            await_count(&t->flag[REC][d],nr);
            update(t,o,s,i-1,d);
            ready(&t->flag[STATE][d]);
            await_count(&t->flag[RESIDUAL][d],nr);
            rms_out(t,s,i-1,d);
            ready(&t->flag[READ][d]);
        }
    }else if(i<=8) {
        for(int d=1;d<depth;d++) {
            if(d>1) {
                if(!threadIdx.x) {
                    u64 x;
                    do {
                        asm volatile("ld.acquire.gpu.global.u64 %0,[%1];":"=l"(x):"l"(&t->selected[d-1]):"memory");
                    }while(!x);
                    *reinterpret_cast<u64*>(s.scores)=x;
                }
                __syncthreads();
            }
            engram(f,t,s,i-5,d);
            ready(&t->flag[EMB][d]);
        }
    }else if(i<=12) {
        for(int d=1;d<depth;d++) {
            await_count(&t->flag[KEY][d],nk);
            markov(a,f,t,s,i-9,d);
            ready(&t->flag[MARK][d]);
        }
    }else if(i<13+nr) {
        const int k=i-13,warp=threadIdx.x/32;
        // Eight warps keep the original split-K order. Per lane the
        // recurrence retains 77 half2s in registers and three in shared
        // memory. Two 16-half2 residual fragments stay in shared memory.
        // All seven tiles decode once, outside the depth loop.
        Resident rec[5];
        __shared__ u32 upbuf[2][16][NT];
        __shared__ __align__(16) BF fetch[2][F];
        __shared__ volatile u32 rc[3][NT];
        #pragma unroll
        for(int j=0;j<5;j++) pin(rec[j],w+ZT+k*40+warp+NW*j);
        #pragma unroll
        for(int j=0;j<2;j++){
            Resident up;
            pin(up,w+ZT+RT+(k+64*j)*NW+warp);
            #pragma unroll
            for(int h=0;h<16;h++) upbuf[j][h][threadIdx.x]=up.x[h];
        }
        #pragma unroll
        for(int j=0;j<3;j++) rc[j][threadIdx.x]=rec[4].x[j];
        for(int d=1;d<depth;d++) {
            #pragma unroll
            for(int j=0;j<2;j++){
                int r=k<32?k*2+j:k-32+32*j;
                if(r<K){
                    const BF* src=k<32?f.lm+a.sub[d*U+r]*F:f.embedding+t->ids[d][r]*F;
                    u32 sm=__cvta_generic_to_shared(fetch[j]+8*threadIdx.x);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sm),"l"(src+8*threadIdx.x):"memory");
                }
            }
            asm volatile("cp.async.commit_group;":::"memory");
            // Initial frontier is 0,1,2,3, each with parent 0.
            u64 pack=(1ull<<9)|(2ull<<18)|(3ull<<27);
            if(d>1) {
                if(threadIdx.x==0){
                    do {
                        asm volatile("ld.acquire.gpu.global.u64 %0,[%1];":"=l"(pack):"l"(&t->selected[d-1]):"memory");
                    }while(!pack);
                    *reinterpret_cast<u64*>(s.scores)=pack;
                }
                __syncthreads();
                pack=*reinterpret_cast<u64*>(s.scores);
            }
            #pragma unroll
            for(int j=0;j<3;j++) rec[4].x[j]=rc[j][threadIdx.x];
            rec_cached(rec,t,pack,s,d,k);
            ready(&t->flag[REC][d]);
            asm volatile("cp.async.wait_group 0;":::"memory");
            __syncthreads();
            // Half the projection CTAs fill the next embedding bank.
            // Interleave those reads with the four state updates. The
            // other half perform the readout after all residuals arrive.
            if(k>=32 && d+1<depth){
                gather(f,t,s,k-32,t->ids[d][k-32],fetch[0],d&1);
            }
            await_count(&t->flag[STATE][d],4);
            Resident up[2];
            #pragma unroll
            for(int j=0;j<2;j++){
                #pragma unroll
                for(int h=0;h<16;h++) up[j].x[h]=upbuf[j][h][threadIdx.x];
            }
            up_cached(k,t,up,s,a.z+d*F);
            ready(&t->flag[RESIDUAL][d]);

            if(k<32) {
                await_count(&t->flag[RESIDUAL][d],nr);
                head(a,f,t,s,k,d,fetch[threadIdx.x/128]);
            } else if(d+1<depth) {
                for(int j=k;j<K;j+=32) {
                    gather(f,t,s,j,t->ids[d][j],j<64?fetch[j/32]:nullptr,d&1);
                    if(j+32<K) __syncthreads();
                }
            }
            ready(&t->flag[k<32?READ:GATHER][d]);
        }
    }else if(i<13+nr+nk) {
        for(int d=1;d<depth;d++) {
            int k=i-13-nr;
            int r=k*NW+threadIdx.x/32,l=threadIdx.x%32;
            int2 v; float scale;
            if(r<K) {
                int id=a.sub[d*U+r];
                v=reinterpret_cast<const int2*>(f.succ+id*256)[l];
                scale=f.scale[id];
            }
            await_count(&t->flag[EMB][d],4);
            keys(f,t,k);

            ready(&t->flag[KEY][d]);
            await_count(&t->flag[MARK][d],4);
            if(r<K) scores(a,f,t,k,d,v,scale);
            ready(&t->flag[READ][d]);
        }
    }else if(i==13+nr+nk) {
        backbone<false,true>(a,f,v,t,pure,s,0,trace,depth);
    }else {
        backbone<false>(a,f,v,t,pure,s,i-(14+nr+nk),trace,depth);
        
    }
}
} // namespace spancast_poe
// Project 23 x 2048 BF16 rows onto 384 BF16 filters. 72 CTAs cover
// 16 filters x 8 positions each. The last padded row is never emitted.
// Warp split-K reduction order is fixed for each position.
namespace spancast_poe {
__global__ __launch_bounds__(256,2)
void project(const BF* z,const BF* hp,const BF* q34,const BF* q56,
             float* ctx,float* ht,float* q3,float* q5,
             const int* input,const float* uv,int* sub,float* base) {
    int t=threadIdx.x,w=t>>5,l=t&31;
    const int depth=int(gridDim.x)-72;
    __shared__ float part[8][128];
    if(blockIdx.x>=72) {
        int j=blockIdx.x-72;
        float x=uv[j*256+t];
        float* vals=reinterpret_cast<float*>(part);
        vals[t]=x;
        __syncthreads();
        int rank=0;
        #pragma unroll 16
        for(int k=0;k<256;k++)rank+=vals[k]>x || (vals[k]==x && k<t);
        if(rank<64){sub[j*U+rank]=input[j*256+t];base[j*U+rank]=x;}
        return;
    }
    int row=(blockIdx.x%24)*16,col=blockIdx.x/24*8;
    const BF* weights=row<256 ? hp+row*F : row<320 ? q34+(row-256)*F : q56+(row-320)*F;
    int g=l>>2,u=(l&3)*2;
    auto load=[](const BF* x){return *reinterpret_cast<const unsigned*>(x);};
    float a=0.f,b=0.f,c=0.f,d=0.f;
    #pragma unroll 4
    for(int k=16*w;k<F;k+=16*8){
        auto r=weights+g*F+k+u, x=z+min(depth-1,col+g)*F+k+u;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          :"+f"(a),"+f"(b),"+f"(c),"+f"(d)
          :"r"(load(r)),"r"(load(r+8*F)),"r"(load(r+8)),"r"(load(r+8*F+8)),
           "r"(load(x)),"r"(load(x+8)));
    }
    part[w][l*4+0]=a;part[w][l*4+1]=b;part[w][l*4+2]=c;part[w][l*4+3]=d;
    __syncthreads();
    if(t<128) {
        int j=col+(t/4%4)*2+(t&1), h=row+t/16+(t&2)*4;
        float acc=0.f;
        #pragma unroll
        for(int i=0;i<8;i++) acc+=part[i][t];
        if(j<depth) {
            if(h<256){acc=bf(acc);ht[j*256+h]=acc;}
            else if(h<320)q3[j*64+h-256]=acc;
            else q5[j*64+h-320]=acc;
            ctx[j*384+h]=acc;
        }
    }
}
}
