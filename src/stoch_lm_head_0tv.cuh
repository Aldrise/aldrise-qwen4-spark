// ALDRISE Wave 29. CUDA C++17, sm_120a / sm_121a.
// BF16 inputs X[m,2048], weight[248320,2048] row-major, 16-byte alignment.
// Allocate one Work per stream. All output buffers are device memory. No
// implicit synchronizations. project uses the Wave 28 scalar reduction.
// project_tc uses ordered K16 MMA for every width including M1. Do not
// interchange these arithmetic contracts within a generation.
// k=1..64,p=1 for top-k or k=0,0<p<=.99 for full-vocabulary nucleus.
// Support lens[i]<=0 is invalid, discard the row. When 0<lens[i]<=K,
// ids/vals/probs are sorted descending logit, ties by lower ID. Above K,
// bind dense[i] with n=V, ids=null, and lens[i] is the support count.
// sums[i] is the unnormalized mass relative to the maximum (all V for
// nucleus, selected K for top-k). probs and dense sum to one up to roundoff.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>

namespace aldrise_lm {
constexpr int V=248320,D=2048,K=256;
constexpr int Blocks=V/256, Cap=1024;
struct alignas(16) Work {
    float z[32][V];
    uint4 xpose[4][D];
    int ids[32][K];
    float vals[32][K];
    double probs[32][K];
    int lens[32];
    double sums[32];
    double dense[32][V];
    int tmp[32][V];
    float maxima[32][Blocks];
    double partial[32][Blocks];
    float pivot[32],peak[32];
    int count[32],bad[32],picked[32][Cap];
};
namespace detail {
using BF=__nv_bfloat16;
constexpr unsigned full=0xffffffffu;
// Compare as normalized IEEE binary32, then invert ID for descending order.
__device__ __forceinline__ unsigned key(float x) {
    unsigned b=x==0 ? 0 : __float_as_uint(x);
    return b & 0x80000000u ? ~b : b^0x80000000u;
}
__device__ __forceinline__ float unkey(unsigned k) {
    return __uint_as_float(k&0x80000000u?k^0x80000000u:~k);
}
__device__ __forceinline__ float vmax(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1) x=fmaxf(x,__shfl_xor_sync(full,x,d));
    return x;
}
__device__ __forceinline__ double vsum(double x) {
    #pragma unroll
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(full,x,d);
    return x;
}
// Pack eight activation rows together once. This changes memory layout,
// never the W28 eight-lane reduction or order of the 256 FMAs per lane.
static __global__ void pack(Work* w,const BF* x,int m) {
    int i=blockIdx.x*256+threadIdx.x,g=blockIdx.y;
    uint4 a;
    BF* p=reinterpret_cast<BF*>(&a);
    #pragma unroll
    for(int j=0;j<8;++j) p[j]=x[min(8*g+j,m-1)*D+i];
    w->xpose[g][i]=a;
}
template<int R> static __global__ void scalar_dot(Work* w,const BF* __restrict__ weight,int m) {
    int l=threadIdx.x&7,v=blockIdx.x*32+(threadIdx.x>>3),row=blockIdx.y*R;
    float acc[R]={};
    #pragma unroll 4
    for(int i=l;i<D;i+=8) {
        float a=float(weight[v*D+i]);
        #pragma unroll
        for(int j=0;j<R;j+=8) {
            uint4 vec=w->xpose[(row+j)/8][i];
            const BF* p=reinterpret_cast<const BF*>(&vec);
            #pragma unroll
            for(int y=0;y<8;++y) acc[j+y]=__fmaf_rn(a,float(p[y]),acc[j+y]);
        }
    }
    #pragma unroll
    for(int j=0;j<R;++j) {
        float a=acc[j];
        #pragma unroll
        for(int d=4;d;d>>=1) a=__fadd_rn(a,__shfl_xor_sync(full,a,d));
        if(!l && row+j<m) w->z[row+j][v]=a;
    }
}
// Each block summarizes 256 scores. The merge is online log-sum-exp in
// (max, scaled sum) form. A missing logit is -infinity, never NaN.
template<bool Nucleus> static __global__ void summarize(Work* w,double t) {
    int b=blockIdx.x,r=blockIdx.y,l=threadIdx.x;
    __shared__ float maxima[8];
    __shared__ double sums[8];
    float z=w->z[r][b*256+l];
    if(z!= -CUDART_INF_F && !isfinite(z)) atomicExch(&w->bad[r],1);
    float h=vmax(z);
    if(!(l%32)) maxima[l/32]=h;
    __syncthreads();
    h=vmax(maxima[l%8]);
    if(!l) w->maxima[r][b]=h;
    if(Nucleus) {
        double p=z== -CUDART_INF_F?0.:exp((double(z)-double(h))/t);
        p=vsum(p);
        if(!(l%32)) sums[l/32]=p;
        __syncthreads();
        if(l<32) {
            p=vsum(l<8?sums[l]:0.);
            if(!l) w->partial[r][b]=p;
        }
    }
}
// A row's k-th tile maximum lower-bounds its k-th score. Retain ties at
// this threshold. Overflow is handled by full stable radix sort below.
template<bool Nucleus> static __global__ void threshold(Work* w,int k,double t) {
    int r=blockIdx.x,l=threadIdx.x;
    __shared__ double sums[8];
    __shared__ float mx[8];
    __shared__ int counts[8];
    unsigned a[4];
    float z[4],peak=-CUDART_INF_F;
    #pragma unroll
    for(int j=0;j<4;++j) {
        int i=l+256*j;
        z[j]=i<Blocks?w->maxima[r][i]:-CUDART_INF_F;
        peak=fmaxf(peak,z[j]); a[j]=key(z[j]);
    }
    peak=vmax(peak);
    if(!(l&31)) mx[l>>5]=peak;
    __syncthreads();
    peak=vmax(mx[l%8]);
    if(Nucleus) {
        double p=0;
        #pragma unroll
        for(int j=0;j<4;++j) {
            int i=l+256*j;
            if(i<Blocks && isfinite(z[j]))
                p+=w->partial[r][i]*exp((double(z[j])-double(peak))/t);
        }
        p=vsum(p);
        if(!(l%32)) sums[l/32]=p;
        __syncthreads();
        if(l<32) {
            p=vsum(l<8?sums[l]:0.);
            if(!l) w->sums[r]=p;
        }
    }
    unsigned cut=0,mask=0;
    // Start with 64 tile maxima for nucleus. If the complete crossing
    // prefix is not present, emit returns zero and requests a full sort.
    int need=Nucleus?64:k;
    #pragma unroll 1
    for(unsigned bit=0x80000000u;bit;bit>>=1) {
        mask|=bit;
        int ct=0;
        #pragma unroll
        for(int j=0;j<4;++j) ct+=((a[j]&mask)==(cut|bit));
        ct=__reduce_add_sync(full,ct);
        if(!(l%32)) counts[l/32]=ct;
        __syncthreads();
        ct=__reduce_add_sync(full,l%32<8?counts[l%8]:0);
        if(need<=ct) cut|=bit; else need-=ct;
        __syncthreads();
    }
    if(!l) {
        w->pivot[r]=unkey(cut); w->peak[r]=peak;
        w->count[r]=0; w->lens[r]=-1;
        if(!isfinite(peak)) w->bad[r]=1;
    }
}
static __global__ void collect(Work* w) {
    int r=blockIdx.y,b=blockIdx.x,l=threadIdx.x;
    float threshold=w->pivot[r];
    if(w->maxima[r][b]<threshold) return;
    int i=256*b+l;
    float z=w->z[r][i];
    if(z>=threshold && isfinite(z)) {
        int j=atomicAdd(&w->count[r],1);
        if(j<Cap) w->picked[r][j]=i;
    }
}
// Sort the bounded candidate set. Atomic arrival order has no effect.
template<int N> __device__ __forceinline__ void sort(Work* w,int r,int n,int* ids) {
    int l=threadIdx.x;
    __shared__ unsigned long long a[N];
    for(int i=l;i<N;i+=256) {
        int v=i<n?ids[i]:-1;
        a[i]=v<0?0ull:(static_cast<unsigned long long>(key(w->z[r][v]))<<32)|~unsigned(v);
    }
    __syncthreads();
    #pragma unroll 1
    for(int width=2;width<=N;width<<=1) {
        #pragma unroll 1
        for(int d=width/2;d;d>>=1) {
            for(int j=l;j<N/2;j+=256) {
                int i=2*j-(j&(d-1));
                auto x=a[i],y=a[i+d];
                if((x<y)!=bool(i&width)) { a[i]=y; a[i+d]=x; }
            }
            __syncthreads();
        }
    }
    if(l<n) ids[l]=int(~unsigned(a[l]));
    __syncthreads();
}
template<bool Nucleus> __device__ __forceinline__ int emit(Work* w,int r,int n,const int* ids,int k,double t,double p) {
    __shared__ double weights[K],sum;
    __shared__ int take;
    int l=threadIdx.x;
    int v=l<n?ids[l]:0;
    float z=w->z[r][v];
    weights[l]=l<n?exp((double(z)-double(w->peak[r]))/t):0.;
    __syncthreads();
    if(!l) {
        double acc=0;
        int limit=Nucleus?n:k;
        double target=Nucleus?w->sums[r]*p:0;
        int i=0;
        do { acc+=weights[i++]; }
        while(i<limit && (!Nucleus || acc<target));
        take=Nucleus&&acc<target?0:i;
        sum=acc;
        if(!Nucleus) w->sums[r]=acc;
        w->lens[r]=take;
    }
    __syncthreads();
    if(l<take) {
        w->ids[r][l]=v; w->vals[r][l]=z;
        w->probs[r][l]=weights[l]/sum;
    }
    return take;
}
template<bool Nucleus> static __global__ void finish(Work* w,int k,double t,double p) {
    int r=blockIdx.x,n=w->count[r];
    if(w->bad[r] || n<(Nucleus?1:k)) return;
    if(n>Cap) { if(!threadIdx.x) w->lens[r]=0; return; }
    int *a=w->picked[r];
    if(n<=256) sort<256>(w,r,n,a);
    else sort<Cap>(w,r,n,a);
    emit<Nucleus>(w,r,min(K,n),a,k,t,p);
}
// Device-side escape for broad nuclei, heavy ties, clustered winners, or
// extreme coarse thresholds. Eight stable 4-bit passes, IDs initially ordered.
// The inactive dense buffer is scratch until sorting finishes.
template<bool Nucleus> static __global__ void overflow(Work* w,int k,double t,double p) {
    int r=blockIdx.x,l=threadIdx.x,lane=l%32,warp=l/32;
    __shared__ int active;
    if(!l) active=w->lens[r]==0;
    __syncthreads();
    if(!active) return;
    int* a=w->tmp[r];
    int* b=reinterpret_cast<int*>(w->dense[r]);
    __shared__ int cnt[16],base[16],warps[8][16];
    for(int i=l;i<V;i+=256) a[i]=i;
    __syncthreads();
    #pragma unroll 1
    for(int sh=0;sh<32;sh+=4) {
        if(l<16) cnt[l]=0;
        __syncthreads();
        for(int i=l;i<V;i+=256) {
            int d=(~key(w->z[r][a[i]])>>sh)&15;
            atomicAdd(&cnt[d],1);
        }
        __syncthreads();
        if(l<16) {
            int z=0;
            for(int i=0;i<l;++i) z+=cnt[i];
            base[l]=z;
        }
        __syncthreads();
        for(int i=l;i<V;i+=256) {
            int v=a[i],d=(~key(w->z[r][v])>>sh)&15;
            unsigned group=__match_any_sync(full,d);
            if(lane<16) warps[warp][lane]=0;
            __syncwarp();
            int rank=__popc(group&((1u<<lane)-1));
            if(!rank) warps[warp][d]=__popc(group);
            __syncthreads();
            if(l<16) {
                int lo=base[l];
                #pragma unroll
                for(int j=0;j<8;++j) {
                    int sz=warps[j][l];
                    warps[j][l]=lo; lo+=sz;
                }
                base[l]=lo;
            }
            __syncthreads();
            b[warps[warp][d]+rank]=v;
            __syncthreads();
        }
        int* tmp=a; a=b; b=tmp;
    }
    if(emit<Nucleus>(w,r,K,a,k,t,p)) return;
    __shared__ double prefix[8],acc;
    __shared__ int stop;
    if(!l) { acc=0.; stop=V; }
    __syncthreads();
    double target=w->sums[r]*p;
    for(int i=l;i<V;i+=256) {
        double f=exp((double(w->z[r][a[i]])-double(w->peak[r]))/t);
        #pragma unroll
        for(int d=1;d<32;d<<=1) {
            double b=__shfl_up_sync(full,f,d);
            if(lane>=d) f+=b;
        }
        if(lane==31) prefix[warp]=f;
        __syncthreads();
        if(!l) {
            double before=acc;
            #pragma unroll
            for(int j=0;j<8;++j) {
                double z=prefix[j]; prefix[j]=before; before+=z;
            }
            acc=before;
        }
        __syncthreads();
        f+=prefix[warp];
        if(i>=K && f>=target) atomicMin(&stop,i);
        __syncthreads();
        if(stop!=V) {
            if(i==stop) acc=f;
            __syncthreads();
            break;
        }
    }
    if(stop==V) return;
    for(int i=l;i<V;i+=256) {
        int v=a[i];
        w->dense[r][v]=i<=stop?exp((double(w->z[r][v])-double(w->peak[r]))/t)/acc:0.;
    }
    if(!l) w->lens[r]=stop+1;
}
template<bool Nucleus> inline cudaError_t select(Work* w,int m,int k,double t,double p,cudaStream_t s) {
    threshold<Nucleus><<<m,256,0,s>>>(w,k,t);
    collect<<<dim3(Blocks,m),256,0,s>>>(w);
    finish<Nucleus><<<m,256,0,s>>>(w,k,t,p);
    overflow<Nucleus><<<m,256,0,s>>>(w,k,t,p);
    return cudaGetLastError();
}
template<bool Nucleus> inline cudaError_t dispatch(Work* w,int m,int k,double t,double p,cudaStream_t s) {
    cudaError_t err=cudaMemsetAsync(w->bad,0,m*sizeof(int),s);
    if(err!=cudaSuccess) return err;
    summarize<Nucleus><<<dim3(Blocks,m),256,0,s>>>(w,t);
    return select<Nucleus>(w,m,k,t,p,s);
}
inline bool valid(Work* w,int m,int k,double t,double p) {
    return w && m>=1 && m<=32 && t>0 && std::isfinite(t)
        && ((k>=1 && k<=64 && p==1.) || (k==0 && p>0 && p<=.99));
}
} // namespace detail
inline cudaError_t filter(Work* w,int m,int k,double t,double p,cudaStream_t s=0) {
    if(!detail::valid(w,m,k,t,p)) return cudaErrorInvalidValue;
    return k?detail::dispatch<false>(w,m,k,t,p,s):detail::dispatch<true>(w,m,k,t,p,s);
}
inline cudaError_t project(Work* w,const __nv_bfloat16* x,const __nv_bfloat16* weight,
                            int m,int k,double t,double p,cudaStream_t s=0) {
    if(!detail::valid(w,m,k,t,p) || !x || !weight) return cudaErrorInvalidValue;
    detail::pack<<<dim3(D/256,m>16?4:(m>8?2:1)),256,0,s>>>(w,x,m);
    if(m<=8) detail::scalar_dot<8><<<dim3(V/32,1),256,0,s>>>(w,weight,m);
    else if(m<=16) detail::scalar_dot<16><<<dim3(V/32,(m+15)/16),256,0,s>>>(w,weight,m);
    else detail::scalar_dot<32><<<V/32,256,0,s>>>(w,weight,m);
    return filter(w,m,k,t,p,s);
}
// Each CTA streams 256 consecutive vocabulary rows through two shared
// stages, once. A stage holds K=32; each warp owns 32 vocabulary rows.
// The XOR permutation permits a contiguous global copy and conflict-free
// 8x8 ldmatrix accesses. The epilogue writes exact MMA scores and the
// maximum + scaled FP64 sum before relinquishing this tile.
namespace detail {
__device__ __forceinline__ void load16(void* dst,const void* src) {
    unsigned a=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a),"l"(src):"memory");
}
template<int M> __device__ __forceinline__ void copy_tile(uint4* dst,const BF* x,
                                                           const BF* weight,int m,int k) {
    int l=threadIdx.x;
    #pragma unroll
    for(int j=0;j<4;++j) {
        int i=256*j+l,r=i>>2;
        load16(dst+(i^((r>>1)&3)),weight+r*D+k+(i%4)*8);
    }
    if(l<M*4) {
        int r=l>>2;
        load16(dst+1024+(l^((r>>1)&3)),x+min(m-1,r)*D+k+(l%4)*8);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ uint4 fragment(const uint4* p,int half) {
    int l=threadIdx.x%32,r=l%16,col=(2*half+l/16)^((r>>1)&3);
    unsigned addr=__cvta_generic_to_shared(p+r*4+col);
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(addr):"memory");
    return a;
}
__device__ __forceinline__ void outer(float4& c,uint4 a,unsigned b0,unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 :"+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
                 :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
template<int M> __device__ __forceinline__ void compute(float4 (&c)[2][M/8],const uint4* p) {
    int warp=threadIdx.x/32;
    #pragma unroll
    for(int h=0;h<2;++h) {
        uint4 a=fragment(p+128*warp,h),b=fragment(p+128*warp+64,h);
        #pragma unroll
        for(int j=0;j<M/16;++j) {
            uint4 x=fragment(p+1024+64*j,h);
            outer(c[0][2*j],a,x.x,x.z); outer(c[0][2*j+1],a,x.y,x.w);
            outer(c[1][2*j],b,x.x,x.z); outer(c[1][2*j+1],b,x.y,x.w);
        }
    }
}
template<int M> static __global__ void proj_tc(Work* w,const BF* x,const BF* weight,int m,double t,bool nucleus) {
    constexpr int N=(256+M)*4;
    __shared__ uint4 data[2*N];
    int block=blockIdx.x,l=threadIdx.x,lane=l%32,warp=l/32;
    weight+=block*256*D;
    float4 c[2][M/8]={};
    copy_tile<M>(data,x,weight,m,0);
    #pragma unroll 2
    for(int k=0;k<D;k+=32) {
        int current=(k/32)&1;
        if(k+32<D) copy_tile<M>(data+N*(1-current),x,weight,m,k+32);
        else asm volatile("cp.async.commit_group;":::"memory");
        asm volatile("cp.async.wait_group 1;":::"memory");
        __syncthreads();
        compute<M>(c,data+N*current);
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    float* out=reinterpret_cast<float*>(data);
    #pragma unroll
    for(int i=0;i<2;++i) {
        #pragma unroll
        for(int j=0;j<M/8;++j) {
            int v=warp*32+16*i+lane/4,r=j*8+2*(lane%4);
            float4 a=c[i][j];
            out[256*r+(v^((r%8)*4))]=a.x;
            out[256*(r+1)+(v^(((r+1)%8)*4))]=a.y;
            out[256*r+((v+8)^((r%8)*4))]=a.z;
            out[256*(r+1)+((v+8)^(((r+1)%8)*4))]=a.w;
        }
    }
    __syncthreads();
    for(int r=warp;r<m;r+=8) {
        float a[8],peak=-CUDART_INF_F;
        #pragma unroll
        for(int j=0;j<8;++j) {
            float z=out[r*256+j*32+(lane^((r%8)*4))];
            a[j]=z;
            if(!isfinite(z)) atomicExch(&w->bad[r],1);
            w->z[r][block*256+j*32+lane]=z;
            peak=fmaxf(peak,z);
        }
        peak=vmax(peak);
        if(!lane) w->maxima[r][block]=peak;
        if(nucleus) {
            double sum=0;
            #pragma unroll
            for(int j=0;j<8;++j) sum+=exp((double(a[j])-double(peak))/t);
            sum=vsum(sum);
            if(!lane) w->partial[r][block]=sum;
        }
    }
}
} // namespace detail
inline cudaError_t project_tc(Work* w,const __nv_bfloat16* x,const __nv_bfloat16* weight,
                               int m,int k,double t,double p,cudaStream_t s=0) {
    if(!detail::valid(w,m,k,t,p) || !x || !weight) return cudaErrorInvalidValue;
    cudaError_t err=cudaMemsetAsync(w->bad,0,m*sizeof(int),s);
    if(err!=cudaSuccess) return err;
    if(m<=16) detail::proj_tc<16><<<Blocks,256,0,s>>>(w,x,weight,m,t,k==0);
    else detail::proj_tc<32><<<Blocks,256,0,s>>>(w,x,weight,m,t,k==0);
    return k?detail::select<false>(w,m,k,t,p,s):detail::select<true>(w,m,k,t,p,s);
}
} // namespace aldrise_lm
#if __has_include("stoch_lm_cert.cuh")
#include "stoch_lm_cert.cuh"
#endif
