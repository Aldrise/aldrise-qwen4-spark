// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace q4_eng {
namespace cluster_pf {
struct Gate {
    const __nv_bfloat16 *qkvz, *weight;
    uint8_t *packed, *scale;
    int stride, z_offset;
    float ratio, eps;
    bool silu;
};

// Caller finished consuming Vt and issued a CTA barrier at the end of 2C.
// Reuse Vt for 32 BF16-rounded values (as floats) plus rstd in column 32.
// Match the original 16-lane sum and the later 8-way butterfly separately.
template<int Half>
__device__ __forceinline__ void save_half(const float (&out)[64][17],
                                         float (&row)[64][33], float2* sq, int live) {
    const int lane = threadIdx.x & 31;
    const int d = lane & 15;
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const int t = 16 * (threadIdx.x >> 5) + j + (lane >> 4);
        const float x = t < live ? __bfloat162float(__float2bfloat16_rn(out[t][d])) : 0.f;
        row[t][16 * Half + d] = x;
        float s = x * x;
        #pragma unroll
        for (int i = 8; i > 0; i >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, i, 16);
        if (!d) {
            if constexpr (Half == 0) sq[t].x = s;
            else sq[t].y = s;
        }
    }
    __syncwarp();
}

// Exactly four x-neighbours per head. No remote writes or grid-wide waiting.
__device__ __forceinline__ void emit(float (&row)[64][33], float2* sq,
                                    int base, int live, int hv, Gate gate) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    const auto group = cooperative_groups::this_cluster();
    group.sync();
    const int tid = threadIdx.x;
    if (tid < live) {
        const float2 a = group.map_shared_rank(sq, 0)[tid];
        const float2 b = group.map_shared_rank(sq, 1)[tid];
        const float2 c = group.map_shared_rank(sq, 2)[tid];
        const float2 d = group.map_shared_rank(sq, 3)[tid];
        const float ss = ((a.x + c.x) + (b.x + d.x)) + ((a.y + c.y) + (b.y + d.y));
        row[tid][32] = rsqrtf(ss * (1.f / 128.f) + gate.eps);
    }
    // All remote readers finish before storage can be reused or a CTA exits.
    group.sync();
    const int x = (tid & 7) * 4;
    const int v = blockIdx.x * 32 + x;
    const int col = blockIdx.y * 128 + v;
    const uint2 w = *reinterpret_cast<const uint2*>(gate.weight + v);
    const auto* weight = reinterpret_cast<const __nv_bfloat16*>(&w);
    #pragma unroll 1
    for (int t = tid >> 3; t < 64; t += 16) {
        // All 32 lanes must participate in both XOR reductions for ragged tails.
        const int tok = base + t;
        const float r = t < live ? row[t][32] : 0.f;
        uint2 z = make_uint2(0, 0);
        if (t < live)
            z = *reinterpret_cast<const uint2*>(gate.qkvz + int64_t(tok) * gate.stride
                                               + gate.z_offset + col);
        const auto* zval = reinterpret_cast<const __nv_bfloat16*>(&z);
        float fv[4];
        float am = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float u = __bfloat162float(zval[k]) * gate.ratio;
            const float a = eng_sigmoid(u);
            const float y = row[t][x+k] * r * __bfloat162float(weight[k]) * (gate.silu ? u*a : a);
            // Keep both stock rounding points without writing the FP8 buffer.
            fv[k] = static_cast<float>(eng_f32_to_fp8_clamp(__bfloat162float(__float2bfloat16_rn(y))));
            am = fmaxf(am, fabsf(fv[k]));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        if (t < live) {
            const __nv_fp8_e4m3 s(fminf(448.f, fmaxf(1.e-12f, am * (1.f / 6.f))));
            const float sf = static_cast<float>(s);
            const float inv = sf > 0.f ? 1.f / sf : 0.f;
            if (!(x & 15))
                gate.scale[q4_nvfp4_sf_offset(tok, col / 16, hv * 8)] =
                    *reinterpret_cast<const uint8_t*>(&s);
            uint16_t p = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                p |= uint16_t(q4_nvfp4_e2m1(fv[k] * inv)) << (4 * k);
            *reinterpret_cast<uint16_t*>(gate.packed + int64_t(tok) * hv * 64 + col / 2) = p;
        }
    }
    __syncthreads();  // dH aliases row
#else
    __trap();
#endif
}

inline cudaLaunchConfig_t config(int heads, cudaStream_t stream, cudaLaunchAttribute& attr) {
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 4;
    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(4, heads);
    cfg.blockDim = dim3(128);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cfg;
}
} // namespace cluster_pf
} // namespace q4_eng
