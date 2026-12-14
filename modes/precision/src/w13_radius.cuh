#pragma once
#include "q4_lm_cert_pca32_format.h"
#include <math_constants.h>

// Strict greedy decode. Reuse the NVFP4 codes, never trust a proxy winner,
// sidecar precision, or a configurable safety multiplier for elimination.
namespace w13_pf_lm {
using bf = __nv_bfloat16;
using packed = unsigned long long;
constexpr int K = 2048, GROUPS = K / 16, MAX_M = 24;
struct Workspace {
    int xq[GROUPS][MAX_M][4];
    float xs[GROUPS][MAX_M];
    float2 hx[MAX_M];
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

// One-time check against the actual in-memory BF16 weights. No assumption
// about the quantizer, PCA orthogonality, or a partially hashed sidecar.
// wr[row] = (||w - proxy||, ||proxy||), rounded outward.
__global__ void w9_lm_radius_k(const bf* w, const uint4* q, const uint16_t* s,
                               float ws2, float2* wr) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    float2 sum = make_float2(0.f, 0.f);
    bool valid = ws2 >= 0x1p-40f && ws2 <= 1.f;
    #pragma unroll 1
    for (int g = lane; g < 64; g += 32) {
        const int off = ((row >> 5) * 64 + g) * 32 + (row & 31);
        const float2 sp = scales(s[off]);
        const uint4 words = q[off];
        valid &= isfinite(sp.x) && isfinite(sp.y);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = reinterpret_cast<const unsigned*>(&words)[j >> 1];
            const unsigned bytes = unpack(word >> (16 * (j & 1)));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = __bfloat162float(w[row * K + 32 * g + 4 * j + i]);
                const int qi = int(int8_t(bytes >> (8 * i)));
                const float b = float(qi) * (j < 4 ? sp.x : sp.y);  // exact
                valid &= fabsf(a) <= 0x1p10f;
                sum.x = sq(err(a, b, ws2), sum.x);
                sum.y = sq(__fmul_ru(fabsf(b), ws2), sum.y);
            }
        }
    }
    sum = sum_warp(sum);
    const bool ok = __all_sync(~0u, valid);
    if (!lane) wr[row] = make_float2(ok ? __fsqrt_ru(sum.x) : CUDART_INF_F,
                                     __fsqrt_ru(sum.y));
}

// Per-16 symmetric activation bytes. The measured error of the reconstructed
// vector is part of the proof, so quantizer ties need no special convention.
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
    if (!valid) sum.x = CUDART_INF_F;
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

} // namespace w13_pf_lm
