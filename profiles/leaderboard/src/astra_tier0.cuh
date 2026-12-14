// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "astra_policy.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cfloat>
#include <fstream>
namespace astra {
static __global__ void count_kept(const int32_t* ids,int m,int* result) {
    int slots=0;
    for(int i=threadIdx.x;i<m*8;i+=blockDim.x) slots+=(ids[i]>=0);
    for(int d=16;d;d>>=1) slots+=__shfl_down_sync(0xffffffff,slots,d);
    if(!(threadIdx.x&31)) atomicAdd(result,slots);
    if(!threadIdx.x) result[1]+=m;
}
}
namespace astra::t0 {
constexpr int H=2048, E=32, B=8192, I=H+4*E, F=256, R=128, D=8, G=512;
constexpr int MAX_M=24;
struct Head { char magic[8]; uint32_t n, vocab; };
static_assert(sizeof(Head)==16);
constexpr size_t floats16=B*E+I*F+F*D*R;
constexpr size_t payload(int n) {return 2*floats16+size_t(n)*(R/2+6);}
struct Best {
    float a,b;
    int idx;
    __device__ void push(float v,int i) {
        if (v>a || (v==a && i<idx)) { b=a; a=v; idx=i; }
        else b=fmaxf(v,b);
    }
};
struct Scratch {
    __nv_bfloat16 rows[MAX_M*H], prev[H];
    float trunk[F], query[D*R], margin[D];
    Best partial[D*G*8];
};
__device__ inline float sum32(float x) {
    #pragma unroll
    for(int i=16;i;i>>=1) x+=__shfl_down_sync(0xffffffff,x,i);
    return x;
}
static __global__ void keep(Scratch* s,int last,const int32_t* path) {
    int row=path?path[last]:last;
    for(int i=threadIdx.x;i<H;i+=blockDim.x) s->prev[i]=s->rows[row*H+i];
}
// Normalize the final HC output (the same row that predicted the bonus).
// Last token embedding is the bonus. The first prediction is AFTER it.
static __global__ void project(Scratch* s,const __half* weights,int4 hist) {
    int j=blockIdx.x, t=threadIdx.x;
    float dot=0,norm=0,context=0;
    const __half *w=weights+B*E+j*I;
    for(int h=t;h<H;h+=128) {
        float x=__bfloat162float(s->prev[h]);
        dot=fmaf(x,__half2float(w[h]),dot);
        norm=fmaf(x,x,norm);
    }
    int id=t<32?hist.x:t<64?hist.y:t<96?hist.z:hist.w;
    context=__half2float(weights[(id&(B-1))*E+(t&31)])*__half2float(w[H+t]);
    dot=sum32(dot); norm=sum32(norm); context=sum32(context);
    __shared__ float3 p[4];
    if(!(t&31)) p[t/32]=make_float3(dot,norm,context);
    __syncthreads();
    if(!t) {
        float3 a=p[0];
        for(int k=1;k<4;++k) { a.x+=p[k].x; a.y+=p[k].y; a.z+=p[k].z; }
        s->trunk[j]=fmaxf(0.f,a.x*rsqrtf(a.y/H+1.e-6f)+a.z);
    }
}
static __global__ void expand(Scratch *s,const __half *w) {
    int j=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    float y=0;
    #pragma unroll
    for(int i=lane;i<F;i+=32) y=fmaf(s->trunk[i],__half2float(w[j*F+i]),y);
    y=sum32(y);
    if(!lane) s->query[j]=y;
}
// One coalesced 64-byte row per warp reused across all 8 predictions.
// No vocabulary-sized logits buffer. Each warp returns its two best scores.
static __global__ void score(Scratch *s,const uint16_t *packed,const __half *scale,int n) {
    __shared__ float q[D*R];
    const int t=threadIdx.x,l=t&31,w=blockIdx.x*8+(t>>5);
    for(int j=t;j<D*R;j+=256) q[j]=s->query[j];
    __syncthreads();
    Best best[D];
    #pragma unroll
    for(int j=0;j<D;++j) best[j]={-FLT_MAX,-FLT_MAX,0};
    for(int i=w;i<n;i+=G*8) {
        unsigned code=packed[i*32+l];
        float sc=__half2float(scale[i]);
        float a[4];
        #pragma unroll
        for(int h=0;h<4;++h) a[h]=float(int((code>>(4*h))&15)-8);
        #pragma unroll
        for(int j=0;j<D;++j) {
            float v=0;
            #pragma unroll
            for(int h=0;h<4;++h) v=fmaf(a[h],q[j*R+4*l+h],v);
            v=sum32(v);
            if(!l) best[j].push(v*sc,i);
        }
    }
    if(!l) {
        #pragma unroll
        for(int j=0;j<D;++j) s->partial[j*G*8+w]=best[j];
    }
}
__device__ inline void merge(Best& x,Best y) {
    x.push(y.a,y.idx); x.b=fmaxf(x.b,y.b);
}
static __global__ void top(Scratch* s,const int32_t* ids,int32_t* draft) {
    __shared__ Best winners[256];
    int t=threadIdx.x,j=blockIdx.x;
    Best a={-FLT_MAX,-FLT_MAX,0};
    for(int k=t;k<G*8;k+=256) merge(a,s->partial[j*G*8+k]);
    winners[t]=a;
    __syncthreads();
    for(int stride=128;stride;stride>>=1) {
        if(t<stride) merge(winners[t],winners[t+stride]);
        __syncthreads();
    }
    if(!t) {
        draft[j]=ids[winners[0].idx];
        s->margin[j]=winners[0].a-winners[0].b;
    }
}
inline void checked(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string("Tier0 CUDA: ")+cudaGetErrorString(e));
}
struct Tier {
    Scratch *s=nullptr;
    unsigned char* data=nullptr;
    float* margins=nullptr;
    size_t bytes=0,window=0;
    float threshold=1;
    int n=0,prev_pos=-1,prev_slot=-1,min_acc=4;
    // Keep separate requests distinct even when they reuse a slot, position and history.
    uint32_t trace_segment=0;
    void reset_sequence() {
        prev_pos=-1;
        if(dump) ++trace_segment;
    }
    bool trace=false;
    FILE* dump=nullptr;
    void open(int vocab) {
        const char* path=std::getenv("Q4_T0_MODEL");
        const char* collect=std::getenv("Q4_T0_DUMP");
        if (!path && !collect) return;
        checked(cudaMalloc(&s,sizeof(Scratch)));
        if(collect) {
            dump=std::fopen(collect,"wbx");
            if(!dump) throw std::runtime_error("Q4_T0_DUMP needs a NEW writable path");
        }
        if(!path) return;
        Head h{};
        std::ifstream in(path,std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(&h),sizeof h) || std::memcmp(h.magic,"AT0B8V01",8) ||
            h.n<2 || h.n>131072 || h.n%2 || h.vocab!=uint32_t(vocab))
            throw std::runtime_error("Tier0 bad header, dimensions or target vocabulary");
        bytes=payload(n=int(h.n));
        if(bytes+sizeof(Scratch)>16u*1024*1024) throw std::runtime_error("Tier0 exceeds 16 MiB");
        std::vector<unsigned char> buf(bytes);
        if(!in.read(reinterpret_cast<char*>(buf.data()),bytes)||in.peek()!=EOF)
            throw std::runtime_error("Tier0 bad length");
        std::vector<bool> seen(vocab,false);
        for(int i=0;i<n;++i) {
            uint32_t id;
            std::memcpy(&id,buf.data()+bytes-4*n+4*i,4);
            if(id>=h.vocab || seen[id]) throw std::runtime_error("Tier0 invalid token map");
            seen[id]=true;
        }
        for(size_t i=0;i<floats16+size_t(n);++i) {
            size_t off=2*i+(i<floats16?0:n*(R/2));
            uint16_t v; std::memcpy(&v,buf.data()+off,2);
            if((v&0x7c00)==0x7c00 || (i>=floats16 && (!v || (v>>15))))
                throw std::runtime_error("Tier0 bad FP16 parameter");
        }
        checked(cudaMalloc(&data,bytes));
        checked(cudaMemcpy(data,buf.data(),bytes,cudaMemcpyHostToDevice));
        checked(cudaMallocHost(&margins,D*sizeof(float)));
        threshold=float(astra::option("Q4_T0_MARGIN",1,0,1e6));
        min_acc=int(astra::option("Q4_T0_MIN_ACC",4,0,24));
        trace=astra::option("Q4_T0_TRACE",0,0,1)>0;
        int dev; cudaDeviceProp prop{};
        checked(cudaGetDevice(&dev)); checked(cudaGetDeviceProperties(&prop,dev));
        size_t requested=size_t(astra::option("Q4_T0_L2_MIB",16,0,16)*1048576);
        window=std::min({requested,bytes,size_t(prop.persistingL2CacheMaxSize),size_t(prop.accessPolicyMaxWindowSize)});
        std::fprintf(stderr,"[Tier0] payload=%zu scratch=%zu requested_window=%zu\n",bytes,sizeof(Scratch),window);
    }
    bool raised=false;
    size_t old_limit=0;
    void before_prefill() {
        if (!raised) return;
        checked(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,old_limit));
        raised=false;
    }
    void close() {
        before_prefill();
        if(dump) std::fclose(dump);
        if(data) cudaFree(data);
        if(margins) cudaFreeHost(margins);
        if(s) cudaFree(s);
        *this=Tier{};
    }
    void save(const __nv_bfloat16* x,int m,cudaStream_t st) {
        if(s && m<=MAX_M) checked(cudaMemcpyAsync(s->rows,x,m*H*2,cudaMemcpyDeviceToDevice,st));
    }
    template<class History>
    void commit(int m,int pos,int slot,int acc,const int32_t* path,const History& hist,
                const int32_t* vout,bool greedy,cudaStream_t st) {
        prev_pos=-1;
        if(!s || !greedy || m>MAX_M || acc<0 || acc>=m) return;
        if(data && acc>=min_acc) {
            keep<<<1,256,0,st>>>(s,acc,path);
            checked(cudaPeekAtLastError());
            prev_pos=pos+acc+1; prev_slot=slot;
        }
        if(!dump || hist.size()<4) return;
        // Offline only. Emit a record for every COMMITTED teacher position.
        int32_t tail[4]; std::copy(hist.end()-4,hist.end(),tail);
        for(int j=0;j<=acc;++j) {
            keep<<<1,256,0,st>>>(s,j,path);
            int32_t row[6]={int32_t(trace_segment),pos+j,tail[1],tail[2],tail[3],j<acc?vout[3+j]:vout[1]};
            uint16_t raw[H];
            checked(cudaMemcpyAsync(raw,s->prev,sizeof raw,cudaMemcpyDeviceToHost,st));
            checked(cudaStreamSynchronize(st));
            if(std::fwrite(row,sizeof row,1,dump)!=1 || std::fwrite(raw,sizeof raw,1,dump)!=1)
                throw std::runtime_error("Tier0 dump write");
            std::copy(row+2,row+6,tail);
        }
    }
    void run(int4 hist,int32_t* out,cudaStream_t st) {
        cudaStreamAttrValue old{};
        if(window) {
            size_t limit=0;
            checked(cudaDeviceGetLimit(&limit,cudaLimitPersistingL2CacheSize));
            if(limit<window) {
                old_limit=limit;
                checked(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,window));
                raised=true;
            }
            checked(cudaStreamGetAttribute(st,cudaStreamAttributeAccessPolicyWindow,&old));
            cudaStreamAttrValue a{};
            auto& w=a.accessPolicyWindow;
            w.base_ptr=data; w.num_bytes=window; w.hitRatio=1;
            w.hitProp=cudaAccessPropertyPersisting; w.missProp=cudaAccessPropertyNormal;
            checked(cudaStreamSetAttribute(st,cudaStreamAttributeAccessPolicyWindow,&a));
        }
        auto fp=reinterpret_cast<const __half*>(data);
        auto pack=reinterpret_cast<const uint16_t*>(fp+floats16);
        auto sc=reinterpret_cast<const __half*>(pack+n*32);
        auto ids=reinterpret_cast<const int32_t*>(sc+n);
        project<<<F,128,0,st>>>(s,fp,hist);
        expand<<<D*R/8,256,0,st>>>(s,fp+B*E+I*F);
        score<<<G,256,0,st>>>(s,pack,sc,n);
        top<<<D,256,0,st>>>(s,ids,out);
        checked(cudaPeekAtLastError());
        if(window) checked(cudaStreamSetAttribute(st,cudaStreamAttributeAccessPolicyWindow,&old));
        checked(cudaMemcpyAsync(margins,s->margin,D*sizeof(float),cudaMemcpyDeviceToHost,st));
        checked(cudaStreamSynchronize(st));
    }
    template<class History>
    bool propose(const History& h,int pos,int slot,uint64_t step,int32_t *out,cudaStream_t st) {
        if(!data || step<=1 || pos!=prev_pos || slot!=prev_slot || h.size()<4) return false;
        auto p=h.end()-4;
        run(make_int4(p[0],p[1],p[2],p[3]),out,st);
        bool ok=true;
        for(int i=0;i<4;++i) ok &= std::isfinite(margins[i]) && margins[i]>=threshold;
        if(trace) std::fprintf(stderr,"[Tier0] pos=%d margin0=%g use=%d\n",pos,margins[0],int(ok));
        return ok;
    }
};
} // namespace astra::t0
