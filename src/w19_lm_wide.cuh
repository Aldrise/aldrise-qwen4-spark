#pragma once
#include "wave9_lm.cuh"

// Greedy, TP=1..4, linear verification only. FP8 ranks 32 seeds, never an
// elimination rule. 16-segment (16 x 128-dim) outward-rounded Cauchy-Schwarz guard.
namespace w19_lm {
using w9_lm::bf;
using w9_lm::packed;
using fp8 = __nv_fp8_e4m3;
constexpr int K = w9_lm::K;
constexpr int SEGS = w9_lm::SEGS;

// Outward 16-segment L2 bounds in SoA coalesced __half2 layout: norm[sg * V + row]
// (15.89 MiB total on TP=1 -> fits inside 24 MiB L2 cache with 100% unit-stride coalesced loads!).
__global__ void w19_lm_weight_norm_k(const bf* w, const fp8* p, float s, __half2* norm, int V) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (row >= V) return;
    float2 seg_r[SEGS];
    bool ok = s >= 0x1p-40f && s <= 1.f;
    #pragma unroll
    for (int sg = 0; sg < SEGS; ++sg) {
        float2 r = {};
        const size_t base = static_cast<size_t>(row) * K + sg * 128;
        #pragma unroll
        for (int i = lane; i < 128; i += 32) {
            const float a = __bfloat162float(w[base + i]), b = static_cast<float>(p[base + i]);
            ok &= fabsf(a) <= 0x1p10f && isfinite(b);
            r.x = w9_lm::sq(w9_lm::err(a, b, s), r.x);
            r.y = w9_lm::sq(__fmul_ru(fabsf(b), s), r.y);
        }
        seg_r[sg] = w9_lm::sum_warp(r);
    }
    ok = __all_sync(~0u, ok);
    if (!lane) {
        #pragma unroll
        for (int sg = 0; sg < SEGS; ++sg) {
            norm[static_cast<size_t>(sg) * V + row] =
                w9_lm::pack_ru_h2(__fsqrt_ru(seg_r[sg].x), __fsqrt_ru(seg_r[sg].y), ok);
        }
    }
}

// Pack the activations, measure the actual 16-segment error (including any saturation)
// and zero the Lt tail. Reuse the wide W9 workspace for the 16-segment coefficients.
__global__ void w19_lm_pack_k(const bf* x, fp8* px, w9_lm::Workspace* tmp,
                             int* count, uint32_t* reach, packed* best, int M) {
    const int m = blockIdx.x, t = threadIdx.x;
    const int sg = t >> 4, sub = t & 15; // 16 segments x 16 threads = 256 threads
    float2 r = {};
    bool ok = true;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = sg * 128 + j * 16 + sub;
        const float a = m < M ? __bfloat162float(x[m * K + i]) : 0.f;
        const fp8 q = q4_eng::eng_f32_to_fp8_clamp(a);
        px[m * K + i] = q;
        ok &= fabsf(a) <= 0x1p16f;
        r.x = w9_lm::sq(a, r.x);
        r.y = w9_lm::sq(w9_lm::err(a, static_cast<float>(q), 1.f), r.y);
    }
    if (m >= M) return;
    const bool all_ok = __syncthreads_and(ok);
    if (!all_ok) r.x = CUDART_INF_F;
    float2 sr = r;
    #pragma unroll
    for (int d = 8; d; d >>= 1) {
        sr.x = __fadd_ru(sr.x, __shfl_xor_sync(~0u, sr.x, d));
        sr.y = __fadd_ru(sr.y, __shfl_xor_sync(~0u, sr.y, d));
    }
    if (!sub) {
        const float h = all_ok ? __fsqrt_ru(sr.x) : CUDART_INF_F;
        const float e = __fsqrt_ru(sr.y);
        tmp->hx16[m][sg] = make_float2(__fmaf_ru(0x1p-16f, h, h),
            __fmaf_ru(0x1p-9f, __fadd_ru(h, e), __fmaf_ru(0x1p-16f, h, e)));
    }
    if (!t) {
        count[m] = 0;
        reach[m] = 0;
        best[m] = 0;
    }
}

// A truncated shortlist alone cannot certify argmax. Inspect every token,
// amortizing the 100% coalesced SoA L2-resident 16-segment weight norms across 16 positions/CTA!
__global__ void w19_lm_guard_k(const bf* __restrict__ logits, const __half2* __restrict__ norm,
                              const w9_lm::Workspace* __restrict__ tmp,
                              const packed* __restrict__ best, int* count, uint2* pairs,
                              int M, int V, int V_off) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const bool valid = (row < V);
    __shared__ float2 s_hx[16][SEGS];
    for (int idx = threadIdx.x; idx < 16 * SEGS; idx += 256) {
        const int j = idx >> 4, sg = idx & 15;
        const int m = blockIdx.y * 16 + j;
        s_hx[j][sg] = (m < M) ? tmp->hx16[m][sg] : make_float2(0.f, 0.f);
    }
    __syncthreads();
    float2 wr16[SEGS];
    if (valid) {
        #pragma unroll
        for (int sg = 0; sg < SEGS; ++sg)
            wr16[sg] = __half22float2(norm[static_cast<size_t>(sg) * V + row]);
    }
    #pragma unroll 1
    for (int j = 0; j < 16; ++j) {
        const int m = blockIdx.y * 16 + j;
        if (m >= M) break;
        bool keep = false;
        if (valid) {
            const float z = __bfloat162float(logits[static_cast<size_t>(m) * V + row]);
            float d = __fmaf_ru(0x1p-7f, fabsf(z), 0x1p-48f);
            #pragma unroll
            for (int sg = 0; sg < SEGS; ++sg) {
                const float2 hx = s_hx[j][sg];
                d = __fmaf_ru(wr16[sg].x, hx.x, __fmaf_ru(wr16[sg].y, hx.y, d));
            }
            const packed winner = best[m];
            keep = (row + V_off) != int(uint32_t(winner)) &&
                (!isfinite(z) || !isfinite(d) || __fadd_ru(z, d) >= q4_lm_cert::ord_u32_to_f32(uint32_t(winner >> 32)));
        }
        const unsigned mask = __ballot_sync(~0u, keep);
        if (mask && !lane) {
            const int i = atomicAdd(count + m, 1);
            pairs[m * (V / 32) + i] = make_uint2(row, mask);
        }
    }
}

template <typename SyncFn>
inline void launch(q4_eng::DynLtFp8& lt, const bf* x, const bf* w, const fp8* pw, float scale,
                   const __half2* norm, fp8* px, bf* logits, w9_lm::Workspace* tmp, int* ids,
                   float* vals, packed* best, uint2* pairs, int* count, uint32_t* reach,
                   int M, int V, int V_off, cudaStream_t stream, w9_lm::W12Audit* audit,
                   SyncFn&& sync_best_tp) {
    constexpr int R=32;
    const int padded=(M+15)&~15;
    w19_lm_pack_k<<<padded,256,0,stream>>>(x,px,tmp,count,reach,best,M);
    lt.run(pw,px,logits,padded,V,K,scale,stream);
    q4_eng::q4_lm_bf16_extract_top_cands_k<<<M,512,0,stream>>>(logits,vals,ids,V,R,V_off);
    q4_eng::lm_head_bf16_refine_cands_k<<<dim3(R,M),32,0,stream>>>(x,w,ids,vals,best,V_off,R,V);
    sync_best_tp();
    w19_lm_guard_k<<<dim3((V+255)/256,(M+15)/16),256,0,stream>>>(
        logits,norm,tmp,best,count,pairs,M,V,V_off);
    w9_lm::w9_lm_refine_k<<<dim3(48,M),128,0,stream>>>(x,w,pairs,count,best,V,V_off);
    if (audit) w9_lm::w12_audit(audit,x,w,best,reach,M,V,V_off,stream);
}
} // namespace w19_lm
