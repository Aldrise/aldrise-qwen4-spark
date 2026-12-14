// SPDX-License-Identifier: Apache-2.0
// Exact TP1 greedy experiment. Compile without --use_fast_math. Only the
// reference BF16 dot/reduction uses the engine's explicit FTZ arithmetic.
#include "w17_cs.h"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <dlfcn.h>
namespace w17cs {
constexpr int words=C/32;
static_assert(C%256==0 && H%256==0);
struct Query { float u[R]; float un,rn,guard; };
struct Table {
    float ut[R][D];
    int hot[H],cold[C];
    signed char q[C][R];
    half meta[C][4]; // s, rho, eps, ||w||
};
static_assert(sizeof(Table)==17037440-128);
struct Work {
    Query query[Max];
    unsigned keep[Max][words];
};
struct Hot; struct HotTemp;
struct State { Table *t; Work *a; const BF *w; Hot* hot=nullptr; HotTemp* tmp=nullptr; };
static void load_hot(State*,const char*,const unsigned char*);
static void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// Bind the certificate to the actual resident BF16 tensor, not its pathname.
void Head::init(const char* path,const BF* w) {
    unsigned char hdr[128];
    std::ifstream file(path,std::ios::binary);
    std::vector<unsigned char> payload(sizeof(Table));
    const int dims[]={1,V,D,H,C,R};
    if(!file.read((char*)hdr,sizeof(hdr)) || memcmp(hdr,"W17CS064",8) ||
       memcmp(hdr+8,dims,sizeof(dims)) || !file.read((char*)payload.data(),payload.size()) ||
       file.peek()!=EOF) throw std::runtime_error("W17 CS bad table header/length");
    auto h=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
    using Digest=unsigned char*(*)(const unsigned char*,size_t,unsigned char*);
    auto hash=h?reinterpret_cast<Digest>(dlsym(h,"SHA256")):nullptr;
    if(!hash) throw std::runtime_error("W17 CS SHA256 unavailable");
    auto verify=[&](const unsigned char* data,size_t size,int off) {
        unsigned char digest[32];
        if(!hash(data,size,digest) || memcmp(digest,hdr+off,32))
            throw std::runtime_error("W17 CS weight/table digest mismatch");
    };
    verify(payload.data(),payload.size(),96);
    verify(payload.data()+R*D*4,4*H,64);
    std::vector<unsigned char> seen(V);
    for(int i=0;i<V;++i){
        int id; memcpy(&id,payload.data()+4*(R*D+i),4);
        if(unsigned(id)>=V || seen[id]++) throw std::runtime_error("W17 CS partition error");
    }
    {
        std::vector<unsigned char> bf(size_t(V)*D*2);
        check(cudaMemcpy(bf.data(),w,bf.size(),cudaMemcpyDeviceToHost));
        verify(bf.data(),bf.size(),32);
    }
    dlclose(h);
    p=new State{nullptr,nullptr,w};
    check(cudaMalloc(&p->t,sizeof(Table)));
    check(cudaMalloc(&p->a,sizeof(Work)));
    check(cudaMemcpy(p->t,payload.data(),sizeof(Table),cudaMemcpyHostToDevice));
    const char* extra=getenv("Q4_W17_HOT");
    if(extra && *extra) load_hot(p,extra,hdr);
    fprintf(stderr,"[W17_CS_INIT] rank=%d hot=%d cold=%d bytes=%zu scratch=%zu resident_sha256=pass\n",
            R,H,C,sizeof(Table),sizeof(Work));
}
void Head::destroy(){
    if(p) { if(p->hot){ cudaFree(p->tmp); cudaFree(p->hot); } cudaFree(p->a); cudaFree(p->t); delete p; p=nullptr; }
}

__device__ __forceinline__ Pack pack(float v,int id){
    unsigned b=__float_as_uint(v);
    return (Pack(b&0x80000000u?~b:(b|0x80000000u))<<32)|unsigned(id);
}
__device__ __forceinline__ float score(Pack x){
    unsigned b=x>>32;
    return __uint_as_float(b&0x80000000u?b&0x7fffffffu:~b);
}
__global__ void w17_cs_stamp(Stats* s,int i,int m){
    Pack t;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));
    if(!i){ s->m=m; s->refined=0; s->start=t; }
    else if(i==1) s->hot=t;
    else if(i==2) s->proj=t;
    else if(i==3) s->screen=t;
    else s->end=t;
}
__device__ __forceinline__ double sumwarp(double v){
    #pragma unroll
    for(int j=16;j;j>>=1) v+=__shfl_xor_sync(~0u,v,j);
    return v;
}
__device__ __forceinline__ double blocksum(double v,double* t){
    int i=threadIdx.x;
    v=sumwarp(v);
    if(!(i%32)) t[i/32]=v;
    __syncthreads();
    return i<32?sumwarp(i<8?t[i]:0.):0.;
}
#include "w17_hot.cuh"
__global__ void w17_cs_project(const BF* x,const Table* t,Work* a){
    __shared__ double tmp[8];
    int r=blockIdx.x,m=blockIdx.y;
    double v=0;
    #pragma unroll
    for(int j=threadIdx.x;j<D;j+=256)
        v+=double(t->ut[r][j])*double(float(x[m*D+j]));
    v=blocksum(v,tmp);
    if(!threadIdx.x) a->query[m].u[r]=__double2float_rn(v);
}
// Explicit h - Uu prevents cancellation in ||h||^2-||u||^2. For the stored
// near-isometry (Gram defect < 1e-5) and finite model data, FP64 projection
// followed by one FP32 cast has ||U^T h-u|| <= 2e-7 ||h|| + 1e-42.
// Guard also includes gamma_69 < 4.12e-6 for the 64-FMA, 5-add oracle,
// with 1e-30 absolute slack for FTZ. Non-model ranges disable screening.
__global__ void w17_cs_norm(const BF* x,const Table* t,Work* a){
    __shared__ double tmp[3][8];
    int m=blockIdx.x,i=threadIdx.x;
    auto& q=a->query[m];
    double h2=0,r2=0,u2=0;
    if(i<R) u2=double(q.u[i])*q.u[i];
    #pragma unroll 1
    for(int j=i;j<D;j+=256){
        double h=double(float(x[m*D+j])),v=h;
        #pragma unroll 8
        for(int k=0;k<R;++k) v-=double(t->ut[k][j])*q.u[k];
        h2+=h*h; r2+=v*v;
    }
    h2=blocksum(h2,tmp[0]); r2=blocksum(r2,tmp[1]); u2=blocksum(u2,tmp[2]);
    if(!i){
        double hn=sqrt(h2);
        q.un=__double2float_ru(sqrt(u2)*(1.+1.e-10));
        q.rn=__double2float_ru(sqrt(r2)+hn*1.e-10+1.e-42);
        q.guard=hn<=1.e24?__double2float_ru(hn*1.e-5):CUDART_INF_F;
    }
}
// A warp evaluates 32 cold bounds per query, writing a bit per survivor.
// No shortlist capacity, dropping on equality, or score-dependent exits.
// INT8 x FP32 FMAs, scaling and all remaining additions round upwards.
template<int N>
__global__ void w17_cs_bound(const Table* t,Work* a,const Pack* hot,int m,Stats* stats){
    int i=blockIdx.x*128+threadIdx.x,m0=blockIdx.y*N;
    auto w=reinterpret_cast<const int4*>(t->q[i]);
    float z[N]={};
    #pragma unroll 1
    for(int tile=0;tile<4;tile++){
        int4 bytes=w[tile];
        #pragma unroll
        for(int j=0;j<N;j++) {
            auto& u=a->query[min(m-1,m0+j)];
            #pragma unroll
            for(int k=0;k<16;k++)
                z[j]=__fmaf_ru(float(reinterpret_cast<const signed char*>(&bytes)[k]),u.u[16*tile+k],z[j]);
        }
    }
    auto v=t->meta[i];
    float s=float(v[0]),rho=float(v[1]),eps=float(v[2]),wn=float(v[3]);
    int total=0;
    #pragma unroll
    for(int j=0;j<N;j++) if(m0+j<m){
        int b=m0+j;
        auto& u=a->query[b];
        float ub=__fmul_ru(s,z[j]);
        ub=__fmaf_ru(eps,u.un,ub);
        ub=__fmaf_ru(rho,u.rn,ub);
        ub=__fmaf_ru(wn,u.guard,ub);
        ub=__fadd_ru(ub,1.e-30f);
        unsigned mask=__ballot_sync(~0u,!(ub<score(hot[b])));
        if(!(threadIdx.x&31)) {
            a->keep[b][i/32]=mask;
            total+=__popc(mask);
        }
    }
    if(stats && !(threadIdx.x&31)) atomicAdd(&stats->refined,total);
}
__device__ __forceinline__ float dot8(float acc,uint4 w,uint4 x){
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned a=reinterpret_cast<unsigned*>(&w)[j],b=reinterpret_cast<unsigned*>(&x)[j];
        float hi=__uint_as_float(a&0xffff0000u),hx=__uint_as_float(b&0xffff0000u);
        float lo=__uint_as_float(a<<16),lx=__uint_as_float(b<<16);
        asm("fma.rn.ftz.f32 %0,%1,%2,%0;":"+f"(acc):"f"(hi),"f"(hx));
        asm("fma.rn.ftz.f32 %0,%1,%2,%0;":"+f"(acc):"f"(lo),"f"(lx));
    }
    return acc;
}
// Each warp visits one weight row and shares it across N query rows.
// Skip pruned lanes before scoring and skip the whole weight read if the
// tile is empty. Use the exact same pair order and reduction as Wave 16.
template<int N,bool Cold,bool Masked=Cold>
__global__ void w17_cs_exact(const BF* x,const BF* w,const Table* t,const Work* a,
                             Pack* out,int m){
    // Schedule query tiles for a given group of weight rows together.
    // At M=160 the conventional query-major grid sweeps W twenty times.
    int lane=threadIdx.x&31, m0=blockIdx.x*N;
    Pack best[N]={};
    const int n=Cold?C:H;
    for(int i=blockIdx.y*4+threadIdx.x/32;i<n;i+=gridDim.y*4){
        unsigned active=0;
        #pragma unroll
        for(int j=0;j<N;j++) if(m0+j<m && (!Masked || ((a->keep[m0+j][i>>5]>>(i&31))&1)))
            active|=1u<<j;
        if(!active) continue;
        int id=Cold?t->cold[i]:t->hot[i];
        auto row=reinterpret_cast<const uint4*>(w+id*D);
        float z[N]={};
        #pragma unroll 2
        for(int k=0;k<8;k++){
            uint4 v=row[32*k+lane];
            #pragma unroll
            for(int j=0;j<N;j++) if(active&(1u<<j)){
                auto r=reinterpret_cast<const uint4*>(x+(m0+j)*D);
                z[j]=dot8(z[j],v,r[32*k+lane]);
            }
        }
        #pragma unroll
        for(int j=0;j<N;j++) if(active&(1u<<j)){
            float v=z[j];
            #pragma unroll
            for(int k=16;k;k>>=1) {
                float r=__shfl_xor_sync(~0u,v,k);
                asm("add.rn.ftz.f32 %0,%0,%1;":"+f"(v):"f"(r));
            }
            Pack b=pack(v,id);
            if(b>best[j]) best[j]=b;
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++) if(!lane && m0+j<m && best[j]) atomicMax(out+m0+j,best[j]);
}
void Head::run(const BF* x,Pack* out,int m,cudaStream_t stream,Stats* stats) {
    if(m<1 || m>Max || !p) throw std::invalid_argument("W17 CS shape");
    auto stamp=[&](int i){ if(stats) w17_cs_stamp<<<1,1,0,stream>>>(stats,i,m); };
    stamp(0);
    check(cudaMemsetAsync(out,0,m*sizeof(Pack),stream));
    constexpr int N=8;
    dim3 grid((m+N-1)/N,768);
    if(p->hot){
        w17_cs_hot_proj<<<dim3(33,m),256,0,stream>>>(x,p->hot,p->tmp);
        w17_cs_hot_est<N><<<dim3(grid.x,H/4),128,0,stream>>>(x,p->hot,p->tmp,m);
        w17_cs_hot_filter<<<dim3(H/256,m),256,0,stream>>>(p->tmp,p->a,stats!=nullptr);
        w17_cs_exact<N,false,true><<<grid,128,0,stream>>>(x,p->w,p->t,p->a,out,m);
    } else w17_cs_exact<N,false><<<grid,128,0,stream>>>(x,p->w,p->t,p->a,out,m);
    stamp(1);
    w17_cs_project<<<dim3(R,m),256,0,stream>>>(x,p->t,p->a);
    w17_cs_norm<<<m,256,0,stream>>>(x,p->t,p->a);
    stamp(2);
    w17_cs_bound<4><<<dim3(C/128,(m+3)/4),128,0,stream>>>(p->t,p->a,out,m,stats);
    stamp(3);
    w17_cs_exact<N,true><<<grid,128,0,stream>>>(x,p->w,p->t,p->a,out,m);
    stamp(4);
    check(cudaGetLastError());
}
}
