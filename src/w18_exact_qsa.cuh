#pragma once

#include "q4_arch_kernels.cuh"

namespace q4_eng {

// Match q4_qsa_score_tc_k for a group's first appearance on each tree path.
// The key in qsa_tree_extra_k has gone through mean, norm and RoPE, but still
// needs the cache's rounding before the top-512 selection. Each CTA owns one
// (tree row, group) and keeps that tentative cache entry private.
template <bool K_NVFP4>
__global__ void __launch_bounds__(128)
w18_qsa_extra_tc_k(
    const __nv_bfloat16* __restrict__ qsa_q,
    const __nv_bfloat16* __restrict__ qsa_tree_extra_k,
    float* __restrict__ scores_out, uint32_t* __restrict__ hist,
    const int32_t* __restrict__ pos_base,
    const int32_t* __restrict__ tree_depth, int scores_stride
) {
    const int row = blockIdx.x, eg = blockIdx.y;
    const int base = *pos_base;
    const int g = (base >> 2) + eg;
    const int depth = tree_depth ? tree_depth[row] : row;
    if (g >= scores_stride || g >= ((base + depth + 1) >> 2)) return;

    const int d = threadIdx.x;
    const auto* raw = qsa_tree_extra_k + (row * ENG_QSA_TREE_EXTRA_G + eg) * 128;
    __shared__ __half2 key[64];
    if constexpr (K_NVFP4) {
        __shared__ uint4 packed[4];
        __shared__ uint32_t scales[2];
        __shared__ uint8_t scale_bytes[8];
        q4_qsa_store_k_nvfp4(d, __bfloat162float(raw[d]), packed, scales, scale_bytes);
        // The packer's CTA barrier publishes all nibbles and scale_bytes.
        if (d < 8) {
            const auto scale = __half2half2(__float2half_rn(eng_decode_fp8_e4m3(scale_bytes[d])));
            __half2 values[8];
            eng_unpack16_fp4_h2_hw(reinterpret_cast<const uint2*>(packed)[d], values);
            #pragma unroll
            for (int i = 0; i < 8; ++i) key[d * 8 + i] = __hmul2(values[i], scale);
        }
    } else if (d < 64) {
        key[d] = __float22half2_rn(__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(raw)[d]));
    }
    __syncthreads();
    if (d >= 32) return;

    // Replicate the key over 16 A rows and the four Q heads over eight B
    // columns. K16 tile order must match the cache scorer, 0,4,1,5,2,6,3,7.
    const int head = (d >> 2) & 3;
    const auto* q = reinterpret_cast<const __nv_bfloat162*>(qsa_q + (row * 4 + head) * 128);
    float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int pair = (i + 4 * half) * 8 + (d & 3);
            const __half2 h0 = __float22half2_rn(__bfloat1622float2(q[pair]));
            const __half2 h1 = __float22half2_rn(__bfloat1622float2(q[pair + 4]));
            uint32_t a0, a1, b0, b1;
            memcpy(&a0, &key[pair], 4);
            memcpy(&a1, &key[pair + 4], 4);
            memcpy(&b0, &h0, 4);
            memcpy(&b1, &h1, 4);
            eng_mma_m16n8k16_f32_f16(x, y, z, w, a0, a0, a1, a1, b0, b1);
        }
    }
    const float v = fmaxf(0.f, x) + fmaxf(0.f, y);
    const float score = (v + __shfl_xor_sync(0xffffffffu, v, 1)) * 0.08838834764831845f;
    if (d == 0) {
        scores_out[static_cast<int64_t>(row) * scores_stride + g] = score;
        if (hist && score > 0.f) atomicAdd(hist + row * 256 + q4_qsa_hist_bin(__float_as_uint(score)), 1u);
    }
}

inline void w18_launch_qsa_extra(
    const __nv_bfloat16* qsa_q, const __nv_bfloat16* qsa_tree_extra_k,
    float* scores_out, uint32_t* hist,
    const int32_t* pos_base, const int32_t* tree_depth,
    int rows, int scores_stride, bool qsa_k_bf16, cudaStream_t stream
) {
    // At most three tokens precede the tree in the first incomplete group.
    int groups = (rows + 3) >> 2;
    if (groups > ENG_QSA_TREE_EXTRA_G) groups = ENG_QSA_TREE_EXTRA_G;
    const dim3 grid(rows, groups);
    if (qsa_k_bf16)
        w18_qsa_extra_tc_k<false><<<grid, 128, 0, stream>>>(
            qsa_q, qsa_tree_extra_k, scores_out, hist, pos_base, tree_depth, scores_stride);
    else
        w18_qsa_extra_tc_k<true><<<grid, 128, 0, stream>>>(
            qsa_q, qsa_tree_extra_k, scores_out, hist, pos_base, tree_depth, scores_stride);
}

} // namespace q4_eng
