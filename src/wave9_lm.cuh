#pragma once
#include "q4_lm_cert_pca32_format.h"
#include <math_constants.h>

// Strict greedy decode. Reuse the NVFP4 codes, never trust a proxy winner,
// sidecar precision, or a configurable safety multiplier for elimination.
namespace w9_lm {
using bf = __nv_bfloat16;
using packed = unsigned long long;
constexpr int K = 2048, GROUPS = K / 16, SEGS = 16, MAX_M = 32, WIDE_M = 160;
struct Workspace {
    int xq[GROUPS][WIDE_M][4];
    float xs[GROUPS][WIDE_M];
    float2 hx[WIDE_M];
    float2 hx16[WIDE_M][SEGS];
};

// Four little-endian E2M1 nibbles -> four signed bytes holding 2*value.
// Magnitudes {0,1,2,3,4,6,8,12}. The sign bit is never a prmt selector.
__device__ __forceinline__ unsigned unpack(unsigned n) {
    const unsigned idx = n & 0x7777u;
    const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, idx);
    const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, idx);
    const unsigned mask = __byte_perm(0, ~0u, (n >> 1) & 0x4444u);
    return (neg & mask) | (pos & ~mask);
}

__device__ __forceinline__ float2 scales(uint16_t pair) {
    __half2 s0, s1;
    q4_lm_cert::cert_decode_fp8x2_h2(pair, s0, s1);
    return make_float2(__low2float(s0) * 0.5f, __low2float(s1) * 0.5f);
}

// Outward norms. The 2^-96 floor per component dominates FTZ losses
// (including squared norms), also for builds with --use_fast_math.
__device__ __forceinline__ float err(float a, float q, float scale) {
    return fmaxf(fabsf(__fmaf_rd(-q, scale, a)), fabsf(__fmaf_ru(-q, scale, a)));
}
__device__ __forceinline__ float sq(float a, float prev) {
    return __fadd_ru(prev, fmaxf(__fmul_ru(a, a), 0x1p-96f));
}
__device__ __forceinline__ float2 sum_warp(float2 a) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        a.x = __fadd_ru(a.x, __shfl_xor_sync(~0u, a.x, i));
        a.y = __fadd_ru(a.y, __shfl_xor_sync(~0u, a.y, i));
    }
    return a;
}

// One-time check against the actual in-memory BF16 weights.
// SoA coalesced __half2 layout: wr[s * V + row] = outward-rounded FP16 (||w_s - proxy_s||, ||proxy_s||)
// (15.89 MiB total on TP=1 -> 100% L2-resident & 100% unit-stride coalesced!).
__device__ __forceinline__ __half2 pack_ru_h2(float x, float y, bool ok) {
    const __half hx = ok ? __float2half_ru(x) : __float2half_ru(CUDART_INF_F);
    const __half hy = ok ? __float2half_ru(y) : __float2half_ru(CUDART_INF_F);
    return __halves2half2(hx, hy);
}

__global__ void w9_lm_radius_k(const bf* w, const uint4* q, const uint16_t* s,
                               float ws2, __half2* wr, int V) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= V) return;
    float2 seg_sum[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
    bool valid = ws2 >= 0x1p-40f && ws2 <= 1.f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const int off = ((row >> 5) * 64 + g) * 32 + (row & 31);
        const float2 sp = scales(s[off]);
        const uint4 words = q[off];
        valid &= isfinite(sp.x) && isfinite(sp.y);
        float2 sum = make_float2(0.f, 0.f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = reinterpret_cast<const unsigned*>(&words)[j >> 1];
            const unsigned bytes = unpack(word >> (16 * (j & 1)));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = __bfloat162float(w[static_cast<size_t>(row) * K + 32 * g + 4 * j + i]);
                const int qi = int(int8_t(bytes >> (8 * i)));
                const float b = float(qi) * (j < 4 ? sp.x : sp.y);  // exact
                valid &= fabsf(a) <= 0x1p10f;
                sum.x = sq(err(a, b, ws2), sum.x);
                sum.y = sq(__fmul_ru(fabsf(b), ws2), sum.y);
            }
        }
        #pragma unroll
        for (int d = 2; d; d >>= 1) {
            sum.x = __fadd_ru(sum.x, __shfl_xor_sync(~0u, sum.x, d));
            sum.y = __fadd_ru(sum.y, __shfl_xor_sync(~0u, sum.y, d));
        }
        seg_sum[it] = sum;
    }
    const bool ok = __all_sync(~0u, valid);
    if ((lane & 3) == 0) {
        const int s0 = lane >> 2;
        wr[static_cast<size_t>(s0) * V + row]     = pack_ru_h2(__fsqrt_ru(seg_sum[0].x), __fsqrt_ru(seg_sum[0].y), ok);
        wr[static_cast<size_t>(8 + s0) * V + row] = pack_ru_h2(__fsqrt_ru(seg_sum[1].x), __fsqrt_ru(seg_sum[1].y), ok);
    }
}

// Per-16 symmetric activation bytes + 16-segment (16 x 128-dim) outward-rounded
// Cauchy-Schwarz coefficients (r_coeff_s, p_coeff_s).
__global__ void w9_lm_quant_k(const bf* x, Workspace* tmp, packed* best,
                              uint32_t* reach, int* count, float* hn) {
    const int m = blockIdx.x, g = threadIdx.x;
    const bf* src = x + m * K + g * 16;
    float amax = 0.f;
    bool valid = true;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float a = __bfloat162float(src[i]);
        amax = fmaxf(amax, fabsf(a));
        valid &= fabsf(a) <= 0x1p16f;
    }
    const float scale = valid ? fmaxf(amax * (1.f / 127.f), 0x1p-20f) : 1.f;
    tmp->xs[g][m] = scale;
    float2 sum = make_float2(0.f, 0.f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned bytes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = valid ? __bfloat162float(src[4 * j + i]) : 0.f;
            const int qi = max(-127, min(127, __float2int_rn(a / scale)));
            bytes |= unsigned(uint8_t(qi)) << (8 * i);
            sum.x = sq(a, sum.x);
            sum.y = sq(err(a, float(qi), scale), sum.y);
        }
        tmp->xq[g][m][j] = int(bytes);
    }
    const bool all_ok = __syncthreads_and(valid);
    if (!all_ok) sum.x = CUDART_INF_F;
    float2 seg = sum;
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        seg.x = __fadd_ru(seg.x, __shfl_xor_sync(~0u, seg.x, d));
        seg.y = __fadd_ru(seg.y, __shfl_xor_sync(~0u, seg.y, d));
    }
    if ((g & 7) == 0) {
        const float hs = all_ok ? __fsqrt_ru(seg.x) : CUDART_INF_F;
        const float es = __fsqrt_ru(seg.y);
        const float r_coeff = __fmaf_ru(0x1p-16f, hs, hs);
        const float p_coeff = __fmaf_ru(0x1p-16f, __fadd_ru(2.f * hs, es), es);
        tmp->hx16[m][g >> 3] = make_float2(r_coeff, p_coeff);
    }
    __shared__ float2 partial[4];
    sum = sum_warp(sum);
    if (!(g & 31)) partial[g >> 5] = sum;
    __syncthreads();
    if (g < 32) {
        sum = sum_warp(g < 4 ? partial[g] : make_float2(0.f, 0.f));
        if (!g) {
            const float norm = __fsqrt_ru(sum.x);
            tmp->hx[m] = make_float2(norm, __fsqrt_ru(sum.y));
            hn[m] = isfinite(norm) ? norm : 0.f;
            best[m] = 0;
            reach[m] = 0;
            count[m] = 0;
        }
    }
}

// 16-segment (16 x 128-dim) outward-rounded Cauchy-Schwarz upper bound:
// |w.h - proxy.xq| <= sum_{s=0..15} (R_s * r_coeff_s + P_s * p_coeff_s) + 2^-48.
__device__ __forceinline__ uint16_t upper16_seg16(float z, const float2* __restrict__ wr16,
                                                  const float2* __restrict__ hx16) {
    if (!isfinite(z)) return 0xffffu;
    float d = 0x1p-48f;
    #pragma unroll
    for (int s = 0; s < SEGS; ++s) {
        const float2 wv = wr16[s];
        const float2 hv = hx16[s];
        d = __fmaf_ru(wv.x, hv.x, __fmaf_ru(wv.y, hv.y, d));
    }
    const float ub = __fadd_ru(z, d);
    return isfinite(ub) ? uint16_t(q4_lm_cert::f32_to_ord_u32(ub) >> 16) : 0xffffu;
}

// PTX m16n8k16 signed integer layout. Every 16-term sum fits 15 bits
// plus sign (16*127*12=24384). E4M3 scale*dot fits 19 significant bits.
__device__ __forceinline__ int4 dot16(unsigned a, unsigned b, int x) {
    int4 d = make_int4(0, 0, 0, 0);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a), "r"(b), "r"(x));
    return d;
}

template<int NT>
__global__ void __launch_bounds__(128)
w9_lm_screen_k(const Workspace* __restrict__ tmp, const uint4* __restrict__ q, const uint16_t* __restrict__ s, float ws2,
               const __half2* __restrict__ radius, uint16_t* __restrict__ upper, packed* __restrict__ best, int M, int V, int off,
               const int* __restrict__ raw = nullptr, int threshold = 0) {
    if (raw && *raw <= threshold) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = blockIdx.x * 4 + warp;
    const int r = lane >> 2, c = lane & 3, row = tile * 32 + lane;
    float accum[NT][4][2] = {};
    #pragma unroll 1
    for (int gp = 0; gp < 64; ++gp) {
        const int base = (tile * 64 + gp) * 32;
        // Four contiguous lanes load one complete weight row for this gp.
        unsigned raw[4];
        float2 sc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[j] = reinterpret_cast<const unsigned*>(q + base)[lane + 32 * j];
            sc[j] = scales(s[base + r + j * 8]);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            unsigned a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = __shfl_sync(~0u, raw[j], 2*p + (c>>1), 4);
                a[j] = unpack(v >> (16 * (c & 1)));
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int g = 2 * gp + p;
                const int x = 8*t + r < M ? tmp->xq[g][8*t + r][c] : 0;
                const float s0 = 8*t + 2*c < M ? tmp->xs[g][8*t + 2*c] : 0.f;
                const float s1 = 8*t + 2*c+1 < M ? tmp->xs[g][8*t + 2*c+1] : 0.f;
                #pragma unroll
                for (int k = 0; k < 4; k += 2) {
                    const int4 d = dot16(a[k], a[k+1], x);
                    const float w0 = p ? sc[k].y : sc[k].x;
                    const float w1 = p ? sc[k+1].y : sc[k+1].x;
                    accum[t][k][0]   = __fmaf_rn(d.x*w0, s0, accum[t][k][0]);
                    accum[t][k][1]   = __fmaf_rn(d.y*w0, s1, accum[t][k][1]);
                    accum[t][k+1][0] = __fmaf_rn(d.z*w1, s0, accum[t][k+1][0]);
                    accum[t][k+1][1] = __fmaf_rn(d.w*w1, s1, accum[t][k+1][1]);
                }
            }
        }
    }
    __shared__ float logits[4][8][33];
    __shared__ packed local[4][NT*8];
    __shared__ float2 s_hx16[NT*8][SEGS];
    for (int idx = tid; idx < M * SEGS; idx += 128)
        s_hx16[idx >> 4][idx & 15] = tmp->hx16[idx >> 4][idx & 15];
    __syncthreads();
    float2 wr16[SEGS];
    #pragma unroll
    for (int sg = 0; sg < SEGS; ++sg) wr16[sg] = __half22float2(radius[static_cast<size_t>(sg) * V + row]);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            logits[warp][2*c][r+8*j]   = __fmul_rn(accum[t][j][0], ws2);
            logits[warp][2*c+1][r+8*j] = __fmul_rn(accum[t][j][1], ws2);
        }
        __syncwarp();
        #pragma unroll 1
        for (int i = 0; i < 8 && 8*t+i < M; ++i) {
            const int m = 8*t+i;
            const float z = logits[warp][i][lane];
            const uint16_t key = upper16_seg16(z, wr16, s_hx16[m]);
            if (!raw || key < upper[m*V + row]) upper[m*V + row] = key;
            // Two integer warp reductions select the packed max, matching
            // the 64-bit total order without a five-hop 64-bit butterfly.
            const unsigned score = q4_lm_cert::f32_to_ord_u32(isfinite(z) ? z : 0.f);
            const unsigned vmax = __reduce_max_sync(~0u, score);
            const unsigned id = __reduce_max_sync(~0u, score == vmax ? unsigned(off + row) : 0u);
            if (!lane) local[warp][m] = (packed(vmax) << 32) | id;
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid < M) {
        packed pk = local[0][tid];
        #pragma unroll
        for (int i = 1; i < 4; ++i) if (local[i][tid] > pk) pk = local[i][tid];
        atomicMax(best + tid, pk);
    }
}

// At most ceil(V/32) pairs per position even if all scores tie. Equality
// must survive: wt42 breaks exact ties by the larger global token id.
__global__ void w9_lm_compact_k(const uint16_t* upper, const packed* best,
                                const uint32_t* reach, int* count, uint2* pairs,
                                int V, int off) {
    const int m = blockIdx.y, row = blockIdx.x * 256 + threadIdx.x;
    const packed seed = best[m];
    // wt42 uses the ordered FLT_MAX key as its unreachable sentinel. A
    // real FLT_MAX seed must still admit equal-score higher token IDs.
    if (reach[m] == 0xff7fffffu && uint32_t(seed >> 32) != 0xff7fffffu) return;
    const bool keep = row < V && row + off != int(uint32_t(seed))
                   && upper[m*V + row] >= uint16_t(seed >> 48);
    const unsigned mask = __ballot_sync(~0u, keep);
    if (mask && !(row & 31)) {
        const int i = atomicAdd(count + m, 1);
        pairs[m * (V / 32) + i] = make_uint2(row, mask);
    }
}

// Exact Pass 2. Skip idle warps before loading x. Arithmetic and packed
// tie order match q4_lm_cert_bf16_refine_or_full_k, including y before x.
__global__ void w9_lm_refine_k(const bf* __restrict__ x, const bf* __restrict__ w,
                               const uint2* __restrict__ pairs, const int* __restrict__ count,
                               packed* __restrict__ best, int V, int off) {
    const int m = blockIdx.y, lane = threadIdx.x & 31;
    const int warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp >= count[m]) return;
    const uint4* xp = reinterpret_cast<const uint4*>(x + m*K);
    uint4 hidden[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) hidden[k] = xp[32*k + lane];
    packed pk = 0;
    for (int i = warp; i < count[m]; i += gridDim.x * 4) {
        const uint2 group = pairs[m * (V / 32) + i];
        for (unsigned mask = group.y; mask; mask &= mask - 1) {
            const int row = group.x + __ffs(mask) - 1;
            const uint4* wp = reinterpret_cast<const uint4*>(w + row*K);
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint4 xv = hidden[k], wv = wp[32*k + lane];
                const auto xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const auto wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 a = __bfloat1622float2(xb[j]), b = __bfloat1622float2(wb[j]);
                    acc = fmaf(a.x, b.x, fmaf(a.y, b.y, acc));
                }
            }
            #pragma unroll
            for (int k = 16; k; k >>= 1) acc += __shfl_xor_sync(~0u, acc, k);
            const packed exact = q4_lm_cert::cert_pack_max_val_id(acc, off + row);
            if (exact > pk) pk = exact;
        }
    }
    if (!lane) atomicMax(best + m, pk);
}

#include "w12_dec_lm.cuh"

// Requires V divisible by 128, 1<=M<=160, TP=1. Caller provides M*V/32
// uint2 pairs and M*V uint16 keys in existing engine scratch.
inline void launch(const bf* x, const bf* w, const uint4* q, const uint16_t* s,
                   float ws2, const __half2* wr, Workspace* tmp, uint16_t* upper,
                   uint2* pairs, int* count, uint32_t* reach, float* hn, packed* best,
                   const int* ids, const int* parent, int M, int V, int off,
                   cudaStream_t stream, W12Audit* audit = nullptr) {
    w9_lm_quant_k<<<M, 128, 0, stream>>>(x, tmp, best, reach, count, hn);
    const int grid = V / 128;
    if (M <= 8)
        w9_lm_screen_k<1><<<grid,128,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= 16)
        w9_lm_screen_k<2><<<grid,128,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= 24)
        w9_lm_screen_k<3><<<grid,128,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= MAX_M)
        w9_lm_screen_k<4><<<grid,128,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= 64)
        w12_lm_screen_k<2><<<V/32,64,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= 96)
        w12_lm_screen_k<3><<<V/32,96,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else if (M <= 128)
        w12_lm_screen_k<4><<<V/32,128,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    else
        w12_lm_screen_k<5><<<V/32,160,0,stream>>>(tmp,q,s,ws2,wr,upper,best,M,V,off);
    q4_lm_cert::q4_lm_cert_eval_proxy_top1_bf16_k<<<M,32,0,stream>>>(x,w,best,M,V,off);
    if (ids && M > 64)
        q4_lm_cert::w12_lm_edges_k<<<1,256,0,stream>>>(
            x,w,ids,parent,best,hn,reach,count,nullptr,M,V,off,0.f);
    else if (ids && M > 1)
        q4_lm_cert::q4_lm_cert_eval_edges_and_reach_k<<<1,256,0,stream>>>(
            x,w,ids,parent,best,hn,reach,count,nullptr,M,V,off,0.f);
    w9_lm_compact_k<<<dim3((V+255)/256,M),256,0,stream>>>(upper,best,reach,count,pairs,V,off);
    w9_lm_refine_k<<<dim3(48,M),128,0,stream>>>(x,w,pairs,count,best,V,off);
    if (audit) w12_audit(audit,x,w,best,reach,M,V,off,stream);
}
} // namespace w9_lm
