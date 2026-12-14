#pragma once
#include "wave9_lm.cuh"

// Greedy, TP1, linear verification only. FP8 ranks 32 seeds, never an
// elimination rule. Use the same BF16 dot and tie order as the scalar audit.
namespace w19_lm {
using w9_lm::bf;
using w9_lm::packed;
using fp8 = __nv_fp8_e4m3;
constexpr int K = w9_lm::K;

// Outward L2 bounds from the *resident* BF16 and FP8 weights, once per load.
// Each warp covers one vocabulary row. Invalid inputs force exact refinement.
__global__ void w19_lm_weight_norm_k(const bf* w, const fp8* p, float s, float2* norm) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    float2 r = {};
    bool ok = s >= 0x1p-40f && s <= 1.f;
    #pragma unroll 2
    for (int i=lane; i<K; i+=32) {
        const float a = __bfloat162float(w[row*K+i]), b = static_cast<float>(p[row*K+i]);
        ok &= fabsf(a) <= 0x1p10f && isfinite(b);
        r.x = w9_lm::sq(w9_lm::err(a,b,s),r.x);
        r.y = w9_lm::sq(__fmul_ru(fabsf(b),s),r.y);
    }
    r = w9_lm::sum_warp(r);
    ok = __all_sync(~0u,ok);
    if (!lane) norm[row] = ok ? make_float2(__fsqrt_ru(r.x),__fsqrt_ru(r.y))
                              : make_float2(CUDART_INF_F,CUDART_INF_F);
}

// Pack the activations, measure the actual error (including any saturation)
// and zero the Lt tail. Reuse the wide W9 workspace for the coefficients.
__global__ void w19_lm_pack_k(const bf* x, fp8* px, w9_lm::Workspace* tmp,
                             int* count, uint32_t* reach, packed* best, int M) {
    const int m = blockIdx.x, t = threadIdx.x;
    float2 r = {};
    bool ok = true;
    #pragma unroll
    for (int i=t; i<K; i+=256) {
        const float a = m<M ? __bfloat162float(x[m*K+i]) : 0.f;
        const fp8 q = q4_eng::eng_f32_to_fp8_clamp(a);
        px[m*K+i] = q;
        ok &= fabsf(a) <= 0x1p16f;
        r.x = w9_lm::sq(a,r.x);
        r.y = w9_lm::sq(w9_lm::err(a,static_cast<float>(q),1.f),r.y);
    }
    if (m>=M) return;
    if (!ok) r.x = CUDART_INF_F;
    __shared__ float2 sums[8];
    r = w9_lm::sum_warp(r);
    if (!(t&31)) sums[t>>5] = r;
    __syncthreads();
    if (t<32) {
        r = w9_lm::sum_warp(t<8 ? sums[t] : make_float2(0.f,0.f));
        if (!t) {
            // H=||x||, E=||x-px||, P=||p||, R=||w-p||. The real-dot
            // error is <= RH+PE. Charge 2^-16*(P+R)H for the canonical
            // warp dot and 2^-9*P*(H+E) for FP32 accumulation + scaling
            // (FAST_ACCUM off, K=2048). BF16 store slack is applied to
            // the rounded output separately in the guard below.
            const float h = __fsqrt_ru(r.x), e = __fsqrt_ru(r.y);
            tmp->hx[m] = make_float2(__fmaf_ru(0x1p-16f,h,h),
                __fmaf_ru(0x1p-9f,__fadd_ru(h,e),__fmaf_ru(0x1p-16f,h,e)));
            count[m]=0;
            reach[m]=0;
            best[m]=0;
        }
    }
}

// A truncated shortlist alone cannot certify argmax. Inspect every token,
// including omitted seeds. Equality survives for exact tie breaking. Each
// row can produce at most V/32 masks, even for an all-tie input.
__global__ void w19_lm_guard_k(const bf* __restrict__ logits, const float2* __restrict__ norm,
                              const w9_lm::Workspace* __restrict__ tmp,
                              const packed* __restrict__ best, int* count, uint2* pairs,
                              int M, int V) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    // TP1 V is divisible by 256. Reuse a weight norm across four positions.
    if (row>=V) return;
    const float2 wr = norm[row];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int m = blockIdx.y*4+j;
        if (m>=M) break;
        const float z = __bfloat162float(logits[m*V+row]);
        const float2 hx = tmp->hx[m];
        const float pad = __fmaf_ru(0x1p-7f,fabsf(z),0x1p-48f);
        const float d = __fmaf_ru(wr.x,hx.x,__fmaf_ru(wr.y,hx.y,pad));
        const packed winner = best[m];
        const bool keep = row != int(uint32_t(winner)) &&
            (!isfinite(z) || !isfinite(d) || __fadd_ru(z,d) >= q4_lm_cert::ord_u32_to_f32(uint32_t(winner>>32)));
        const unsigned mask = __ballot_sync(~0u,keep);
        if (mask && !lane) {
            const int i = atomicAdd(count+m,1);
            pairs[m*(V/32)+i] = make_uint2(row,mask);
        }
    }
}

inline void launch(q4_eng::DynLtFp8& lt, const bf* x, const bf* w, const fp8* pw, float scale,
                   const float2* norm, fp8* px, bf* logits, w9_lm::Workspace* tmp, int* ids,
                   float* vals, packed* best, uint2* pairs, int* count, uint32_t* reach,
                   int M, int V, cudaStream_t stream, w9_lm::W12Audit* audit) {
    constexpr int R=32;
    const int padded=(M+15)&~15;
    w19_lm_pack_k<<<padded,256,0,stream>>>(x,px,tmp,count,reach,best,M);
    lt.run(pw,px,logits,padded,V,K,scale,stream);
    q4_eng::q4_lm_bf16_extract_top_cands_k<<<M,512,0,stream>>>(logits,vals,ids,V,R,0);
    q4_eng::lm_head_bf16_refine_cands_k<<<dim3(R,M),32,0,stream>>>(x,w,ids,vals,best,0,R,V);
    w19_lm_guard_k<<<dim3((V+255)/256,(M+3)/4),256,0,stream>>>(
        logits,norm,tmp,best,count,pairs,M,V);
    w9_lm::w9_lm_refine_k<<<dim3(48,M),128,0,stream>>>(x,w,pairs,count,best,V,0);
    if (audit) w9_lm::w12_audit(audit,x,w,best,reach,M,V,0,stream);
}
} // namespace w19_lm
