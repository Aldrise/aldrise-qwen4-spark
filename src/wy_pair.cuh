// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace astra_wy {
// Each float4 is two adjacent columns on rows i and i+8.
// Ranges qb=[0,4), gid=[0,8), pair=[0,32). A tile has 1024 float4.
template<bool Packed, bool Gram>
__host__ __device__ constexpr int offset(int qb, int gid, int pair) {
    if constexpr (Packed) return (8*qb + gid)*32 + pair;
    const int lane = 4*gid + (pair & 3);
    if constexpr (Gram) return (qb*8 + (pair >> 2))*32 + lane;
    return ((pair >> 2) & 1)*512 + (qb*4 + (pair >> 3))*32 + lane;
}

__device__ __forceinline__ void element(
        int i, int j, int L, float qi, float kk, float beta, float scale,
        const float* gamma, const float* g0, const float* inv_g0, bool fast_mul,
        float& m, float& a) {
    m = 0.0f;
    a = 0.0f;
    if (i >= L || j > i) return;
    float g;
    if (fast_mul) {
        g = g0[i] * inv_g0[j];
    } else {
        const float dg = gamma[i] - gamma[j];
        g = (dg > -104.0f) ? expf(dg) : 0.0f;
    }
    m = qi * scale * g;
    if (j < i) a = beta * g * kk;
}

__device__ __forceinline__ void row(
        int i, int lane, int L, float q0, float q1, float k0, float k1,
        float scale, const float* gamma, const float* beta,
        const float* g0, const float* inv_g0, bool fast_mul,
        float (*tr)[68], __half2* mh, float* ms) {
    const int j = lane * 2;
    float m0, m1, a0, a1;
    const float b = beta[i];
    element(i,j,  L,q0,k0,b,scale,gamma,g0,inv_g0,fast_mul,m0,a0);
    element(i,j+1,L,q1,k1,b,scale,gamma,g0,inv_g0,fast_mul,m1,a1);
    tr[i][j] = a0;
    tr[i][j+1] = a1;
    float am = fmaxf(fabsf(m0),fabsf(m1));
    #pragma unroll
    for (int s=16; s; s>>=1) am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,s));
    const float sc = fmaxf(am,1e-30f);
    const float inv = (am > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane==0) ms[i] = (am > 0.0f) ? sc : 0.0f;
    mh[32*i + lane] = __floats2half2_rn(m0*inv,m1*inv);
}

// Requires 128 threads. CTA barriers before and after are owned by the caller.
// s_B1.k must have retired. gamma/beta are defined for all 64 positions.
template<bool Packed>
__device__ __forceinline__ void form(const float4* q, const float4* k, int L,
        float scale, const float* gamma, const float* beta, float (*tr)[68],
        __half2* mh, float* ms,
        const float* g0 = nullptr, const float* inv_g0 = nullptr, bool fast_mul = false) {
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int r=threadIdx.x >> 5; r<32; r+=4) {
        const int qb = r >> 3, gid = r & 7, i = qb*16+gid;
        const float4 a = q[offset<Packed,false>(qb,gid,lane)];
        const float4 b = k[offset<Packed,true>(qb,gid,lane)];
        row(i,  lane,L,a.x,a.y,b.x,b.y,scale,gamma,beta,g0,inv_g0,fast_mul,tr,mh,ms);
        row(i+8,lane,L,a.z,a.w,b.z,b.w,scale,gamma,beta,g0,inv_g0,fast_mul,tr,mh,ms);
    }
}
} // namespace astra_wy
