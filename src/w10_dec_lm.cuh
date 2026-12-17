#pragma once
#include "wave9_lm.cuh"
#include <cstdlib>

// The Q4LMPCA1 sidecar fits the *NVFP4 quantization residual*. Only its
// basis B is reused here. Project the actual loaded BF16 W once, including
// the error of its stored BF16 projection and the defect of B's Gram matrix.
namespace w10_lm {
using w9_lm::bf;
using w9_lm::packed;
using w9_lm::K;
using w9_lm::MAX_M;
constexpr int R = 128;
constexpr int PROXY_THRESHOLD = 65536; // 256 MiB of scalar BF16 row reads
struct Workspace {
    unsigned gram_bits;
    int bypassed, width;
    int raw[MAX_M + 1];  // index 0 sums all positions
    float y[R][MAX_M];
    float4 metrics[MAX_M];
};

__device__ __forceinline__ float sum128(float z, float* tmp, bool up = true) {
    const int i = threadIdx.x;
    #pragma unroll
    for (int off=16;off;off>>=1) {
        const float b = __shfl_xor_sync(~0u,z,off);
        z = up ? __fadd_ru(z,b) : __fadd_rd(z,b);
    }
    if (!(i&31)) tmp[i>>5] = z;
    __syncthreads();
    z = i < 4 ? tmp[i] : 0.f;
    #pragma unroll
    for (int off=2;off;off>>=1) {
        const float b = __shfl_xor_sync(~0u,z,off);
        z = up ? __fadd_ru(z,b) : __fadd_rd(z,b);
    }
    return z; // lane zero of warp zero has the result
}

// One column per thread, 128 per CTA. Dot interval with explicit rounding.
// For |B|<=1, |W|<=2^10 and |x|<=2^16, the 2^-48 slack per component
// dominates all K flushed FP32 subnormals, including BF16 input FTZ.
template<bool GRAM>
__device__ __forceinline__ float2 interval(const bf* a, const bf* B) {
    float lo[4]={}, hi[4]={};
    bool ok = true;
    #pragma unroll 2
    for (int k = 0; k<K; k+=4) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float u = __bfloat162float(a[(k+j)*(GRAM ? R : 1)]);
            const float b = __bfloat162float(B[(k+j)*R+threadIdx.x]);
            if constexpr (GRAM) ok &= fabsf(b) <= 1.f;
            lo[j] = __fmaf_rd(u,b,lo[j]);
            hi[j] = __fmaf_ru(u,b,hi[j]);
        }
    }
    #pragma unroll
    for (int j=1;j<4;++j) {
        lo[0] = __fadd_rd(lo[0],lo[j]);
        hi[0] = __fadd_ru(hi[0],hi[j]);
    }
    return ok ? make_float2(__fsub_rd(lo[0],0x1p-48f),__fadd_ru(hi[0],0x1p-48f))
              : make_float2(-CUDART_INF_F,CUDART_INF_F);
}
__device__ __forceinline__ float deviation(float2 z, float c) {
    return fmaxf(__fsub_ru(c,z.x),__fsub_ru(z.y,c));
}

// Symmetric Gram defect has spectral norm <= its maximum absolute row sum.
__global__ void w10_lm_gram_k(const bf* B, Workspace* p) {
    __shared__ float tmp[4];
    const auto z = interval<true>(B+blockIdx.x,B);
    const float g = sum128(deviation(z,float(blockIdx.x==threadIdx.x)),tmp);
    if (!threadIdx.x) atomicMax(&p->gram_bits,__float_as_uint(g >= 0.f ? g : CUDART_INF_F));
}

// For any a, coefficient c and error e >= ||B^T a - c||, g >= ||B^T B-I||,
// ||a-Bc||^2 <= ||a||^2 - ||c||^2 + 2 e ||c|| + g ||c||^2.
// This also covers non-orthogonal BF16 columns. No negative term uses an
// upper norm. Use a different reduction buffer per call to avoid WAR races.
template<bool WEIGHT>
__global__ void w10_lm_project_k(const bf* a, const bf* B, bf* coeff,
                                 float4* wr, Workspace* p) {
    const int row = blockIdx.x, j = threadIdx.x;
    a += row*K;
    float an = 0.f;
    #pragma unroll
    for (int k=j;k<K;k+=R) {
        const float v = __bfloat162float(a[k]);
        an = fabsf(v) <= (WEIGHT ? 0x1p10f : 0x1p16f) ? w9_lm::sq(v,an) : CUDART_INF_F;
    }
    const float2 z = interval<false>(a,B);
    float c = .5f * (z.x + z.y);
    if constexpr (WEIGHT) {
        bf v = __float2bfloat16_rn(c);
        coeff[((row>>5)*R+j)*32+(row&31)] = v;
        c = __bfloat162float(v);
    } else {
        p->y[j][row] = c;
        if (!j) p->raw[row+1] = 0;
        if (!j && !row) { p->raw[0] = p->bypassed = 0; p->width=gridDim.x; }
    }
    __shared__ float buf[4][4];
    const float aa = sum128(an,buf[0]);
    const float cc = sum128(w9_lm::sq(c,0.f),buf[1]);
    const float cl = sum128(__fmul_rd(c,c),buf[2],false);
    const float ee = sum128(w9_lm::sq(deviation(z,c),0.f),buf[3]);
    if (!j) {
        const float g = __uint_as_float(p->gram_bits);
        const float cn = __fsqrt_ru(cc), en = __fsqrt_ru(ee);
        const float rs = __fmaf_ru(g,cc,__fmaf_ru(2.f*en,cn,__fsub_ru(aa,cl)));
        float rn = __fsqrt_ru(__fadd_ru(fmaxf(0.f,rs),0x1p-80f));
        if (!(g <= 1.f && isfinite(aa) && isfinite(cc) && isfinite(ee))) rn = CUDART_INF_F;
        if constexpr (WEIGHT)
            wr[row] = make_float4(rn,__fmaf_ru(g,cn,en),cn,__fsqrt_ru(aa));
        else
            p->metrics[row] = make_float4(rn,cn,en,0x1p-16f*__fsqrt_ru(aa));
    }
}

// 32 anchors for every position. Include every draft ID and pad with
// generic vocabulary rows. Anchor quality changes work, never correctness.
__global__ void w10_lm_seed_k(const bf* x, const bf* w, const int* ids,
                              packed* best, int M, int V, int off) {
    const int m=blockIdx.y, lane=threadIdx.x&31;
    const int i=blockIdx.x*4+(threadIdx.x>>5);
    int row = ids && i<M ? ids[i]-off : i;
    if (unsigned(row)>=unsigned(V)) row = i;
    const uint4* xp = reinterpret_cast<const uint4*>(x+m*K);
    const uint4* wp = reinterpret_cast<const uint4*>(w+row*K);
    float acc = 0.f;
    #pragma unroll
    for (int k=0;k<8;++k) {
        const uint4 xv=xp[k*32+lane], wv=wp[k*32+lane];
        const auto xb=reinterpret_cast<const __nv_bfloat162*>(&xv);
        const auto wb=reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j=0;j<4;++j) {
            const auto a=__bfloat1622float2(xb[j]), b=__bfloat1622float2(wb[j]);
            acc=fmaf(a.x,b.x,fmaf(a.y,b.y,acc));
        }
    }
    #pragma unroll
    for (int k=16;k;k>>=1) acc+=__shfl_xor_sync(~0u,acc,k);
    if (!lane) atomicMax(best+m,packed(q4_lm_cert::cert_pack_max_val_id(acc,off+row)));
}

// With c ~ B^T w, y ~ B^T x, r=w-Bc, s=x-By,
// w.x = c.y + c.(B^T x-y) + (B^T r).y + r.s.
// ||B^T r|| <= e_w + g ||c||. All four terms are bounded upward.
// The final warp dot has 64 lane FMAs and 5 additions, gamma_69 < 2^-16.
// 2^-42 is absolute slack for FTZ in the dot and final bound. Any
// unrepresentable or invalid interval must retain the row, as must ties.
template<int N>
__global__ void w10_lm_screen_k(const bf* coeff, const float4* wr,
                                Workspace* p, uint16_t* upper,
                                const packed* best, int M, int V, bool gate) {
    const int row = blockIdx.x*128+threadIdx.x;
    const float4 a = wr[row];
    if (gate) {
        // This is a lower bound on the *upper screening bound*, never on
        // the exact logit. All norm fields are nonnegative. For every row
        // in this warp, c.y >= -max(||c||) ||y||, and the remaining
        // positive terms include at least min(||r||) ||s||. Use the
        // stored outward radii in this comparison and allow for FTZ.
        const unsigned lane = threadIdx.x & 31;
        const float min_r = __uint_as_float(__reduce_min_sync(~0u,__float_as_uint(a.x)));
        const float max_c = __uint_as_float(__reduce_max_sync(~0u,__float_as_uint(a.z)));
        bool keep_all = true;
        if (lane < M) {
            const float4 b = p->metrics[lane];
            const float floor = __fmaf_rd(-max_c,b.y,__fmul_rd(min_r,b.x));
            const float seed = q4_lm_cert::ord_u32_to_f32(unsigned(best[lane]>>32));
            keep_all = isfinite(floor) && __fsub_rd(floor,0x1p-40f) > seed;
        }
        if (__all_sync(~0u,keep_all)) {
            // Fail open. This keeps the same initial mask. If the
            // independent proxy later improves the seed, 0xffff can
            // only increase the amount of exact refinement.
            #pragma unroll
            for (int m=0;m<N;++m) if (m<M) upper[m*V+row]=0xffffu;
            if (lane < M) atomicAdd(p->raw+1+lane,32);
            if (!lane) {
                atomicAdd(p->raw,32*M);
                atomicAdd(&p->bypassed,32);
            }
            return;
        }
    }
    float sum[N]={};
    #pragma unroll 4
    for (int j=0;j<R;++j) {
        const float c = __bfloat162float(coeff[((row>>5)*R+j)*32+(row&31)]);
        #pragma unroll
        for (int m=0;m<N;++m) {
            // Projection storage is always 24-wide. Do not read padded entries.
            const float y = m<M ? p->y[j][m] : 0.f;
            sum[m] = __fmaf_ru(c,y,sum[m]);
        }
    }
    int n=0;
    #pragma unroll
    for (int m=0;m<N;++m) if (m<M) {
        const float4 b=p->metrics[m];
        const float d=__fmaf_ru(a.x,b.x,__fmaf_ru(a.y,b.y,
                      __fmaf_ru(a.z,b.z,__fmaf_ru(a.w,b.w,0x1p-42f))));
        const float ub=__fadd_ru(sum[m],d);
        const uint16_t key=isfinite(ub) ? uint16_t(q4_lm_cert::f32_to_ord_u32(ub)>>16)
                                        : uint16_t(0xffffu);
        upper[m*V+row]=key;
        const int cnt=__popc(__ballot_sync(~0u,key>=uint16_t(best[m]>>48)));
        n+=cnt;
        if (!(row&31) && cnt) atomicAdd(p->raw+1+m,cnt);
    }
    if (!(row&31) && n) atomicAdd(p->raw,n);
}

inline void prepare(const bf* w, const bf* B, bf* coeff, float4* wr,
                    Workspace* p, int V, cudaStream_t stream) {
    w10_lm_gram_k<<<R,R,0,stream>>>(B,p);
    w10_lm_project_k<true><<<V,R,0,stream>>>(w,B,coeff,wr,p);
}

// Fixed graph topology. The auxiliary NVFP4 screen exits before weight
// loads on a sparse step. Both certificates include independent roundoff
// margins. Taking min on their monotone keys is safe. A proxy may nominate
// a better seed, but only the re-evaluated exact seed is used for pruning.
inline bool gate_enabled() {
    const char* value=std::getenv("Q4_W10_LM_GATE");
    return value && std::atoi(value)==1;
}

inline void launch(const bf* x, const bf* w, const bf* B, const bf* coeff,
                   const float4* wr, Workspace* p, bool force_bf16,
                   const uint4* q, const uint16_t* s, float ws2, const __half2* qr,
                   w9_lm::Workspace* tmp, uint16_t* upper, uint2* pairs, int* count,
                   uint32_t* reach, float* hn, packed* best, const int* ids,
                   const int* parent, bool path_only, int M, int V, int off, cudaStream_t stream,
                   bool gate = gate_enabled(), cudaEvent_t* marks = nullptr) {
    auto mark = [&](int i){ if(marks) cudaEventRecord(marks[i],stream); };
    mark(0);
    w9_lm::w9_lm_quant_k<<<M,128,0,stream>>>(x,tmp,best,reach,count,hn);
    mark(1);
    w10_lm_project_k<false><<<M,R,0,stream>>>(x,B,nullptr,nullptr,p);
    mark(2);
    w10_lm_seed_k<<<dim3(8,M),128,0,stream>>>(x,w,ids,best,M,V,off);
    mark(3);
    const int grid=V/128;
    if (M<=8) w10_lm_screen_k<8><<<grid,128,0,stream>>>(coeff,wr,p,upper,best,M,V,gate);
    else if (M<=16) w10_lm_screen_k<16><<<grid,128,0,stream>>>(coeff,wr,p,upper,best,M,V,gate);
    else w10_lm_screen_k<24><<<grid,128,0,stream>>>(coeff,wr,p,upper,best,M,V,gate);
    mark(4);
    if (!force_bf16) {
        if (M<=8)
            w9_lm::w9_lm_screen_k<1><<<grid,128,0,stream>>>(tmp,q,s,ws2,qr,upper,best,M,V,off,p->raw,PROXY_THRESHOLD);
        else if (M<=16)
            w9_lm::w9_lm_screen_k<2><<<grid,128,0,stream>>>(tmp,q,s,ws2,qr,upper,best,M,V,off,p->raw,PROXY_THRESHOLD);
        else
            w9_lm::w9_lm_screen_k<3><<<grid,128,0,stream>>>(tmp,q,s,ws2,qr,upper,best,M,V,off,p->raw,PROXY_THRESHOLD);
        q4_lm_cert::q4_lm_cert_eval_proxy_top1_bf16_k<<<M,32,0,stream>>>(x,w,best,M,V,off);
    }
    mark(5);
    if (path_only && ids && M>1)
        q4_lm_cert::q4_lm_cert_eval_edges_and_reach_k<<<1,256,0,stream>>>(
            x,w,ids,parent,best,hn,reach,count,nullptr,M,V,off,0.f);
    w9_lm::w9_lm_compact_k<<<dim3((V+255)/256,M),256,0,stream>>>(upper,best,reach,count,pairs,V,off);
    mark(6);
    w9_lm::w9_lm_refine_k<<<dim3(48,M),128,0,stream>>>(x,w,pairs,count,best,V,off);
    mark(7);
}
} // namespace w10_lm
