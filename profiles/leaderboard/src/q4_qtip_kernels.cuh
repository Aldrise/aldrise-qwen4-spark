#pragma once
#include "per_expert_qtip.cuh"
// Qwen4-35B-A3B QTIP L=16 HYB-2048 + Had-64 Blackwell TC Kernels (Dense + MoE W13/W2 + Shared)
// Cleanly extracted for ALDRISE Engine Q4 (TP=1, sm_121a, 0 B spills).

namespace q4_eng {
// WT-10 cache-policy experiment toggles (numerically identical; cache hints only).
// Default OFF: the cold-DRAM ring microbench likes ld.global.ca for small decode tiles, but on the
// real 40-layer decode the ~17 MB/step expert set no longer fits L2, so keeping W2 resident regresses
// stage 2 (+8-9% in-engine) by evicting activations/LUTs.  Left as opt-in for further experiments.
#ifndef WT10_S1_L2C
#define WT10_S1_L2C 0
#endif
#ifndef WT10_S2_L2C
#define WT10_S2_L2C 0
#endif


// Phase 14B: Overflow-Proof Exact Sylvester Had-64 Pre-Rotation for QTIP W13 & Dense QTIP (K=2048 -> 1 CTA/token!)
__global__ void had64_prerot_k2048_scaled_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had64_h2,
    float* __restrict__ X_sc,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps!)
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;

    // Index/pointer setup above is predecessor-independent -> wait right before first X read.
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int blk64 = wid * 4 + q;
        float a = __bfloat162float(row[blk64 * 64 + lane]);
        float b = __bfloat162float(row[blk64 * 64 + 32 + lane]);
        float t0 = a + b, t1 = a - b;
        a = t0;
        b = t1;
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            float oa = __shfl_xor_sync(0xffffffffu, a, s);
            a = (lane & s) ? (oa - a) : (a + oa);
            float ob = __shfl_xor_sync(0xffffffffu, b, s);
            b = (lane & s) ? (ob - b) : (b + ob);
        }
        a *= 0.125f;
        b *= 0.125f;
        hv[2 * q]     = a;
        hv[2 * q + 1] = b;
        am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had64_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float vs = hv[p] * inv;
        float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

static inline void launch_had64_prerot(
    const __nv_bfloat16* X, __half2* X_had64_h2, float* X_sc, int M, cudaStream_t stream
) {
    had64_prerot_k2048_scaled_k<<<M, 256, 0, stream>>>(X, X_had64_h2, X_sc, M);
}


// Single-pass Had-64 pre-rotation of QTIP Stage-1 inter [rows, 512] using the EXACT stage-2 row scale
// (inter_amax written by Stage 1) -> bit-identical to the in-kernel Stage-2 Had-64 path, but computed
// once per slot instead of once per (slot, active expert) CTA.
__global__ void q4_moe_inter_had64_prerot_sc_k(
    const float* __restrict__ inter_in,   // [rows, inter_dim] FP32
    __half2* __restrict__ inter_had_h2,   // [rows, inter_dim / 2] __half2
    const float* __restrict__ row_amax,   // [rows] Stage-1 abs-max
    int N_rows,
    int inter_dim = 512
) {
    const int row = blockIdx.x;
    if (row >= N_rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_w = inter_dim >> 6;
    const float sc = fmaxf(__ldg(row_amax + row) * (1.0f / 256.0f), 1e-6f);
    const float inv = 1.0f / sc;
    float a = 0.0f, b = 0.0f;
    if (wid < n_w) {
        const float* pin = inter_in + static_cast<int64_t>(row) * inter_dim + wid * 64;
        a = __ldg(pin + lane);
        b = __ldg(pin + 32 + lane);
    }
    qtip_had64_warp(a, b, lane);
    a *= inv;
    b *= inv;
    const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
    const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
    if (wid < n_w && (lane & 1) == 0) {
        __half2* dst = inter_had_h2 + static_cast<int64_t>(row) * (inter_dim >> 1) + wid * 32;
        dst[lane >> 1] = __floats2half2_rn(a, ap);
        dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
    }
}

// Had-64 pre-rotation for K=4096 (TP=1) or K=2048 (TP=2) (unscaled __half2, for BF16-KV dense attn -> QTIP attn_o)
__global__ void had64_prerot_k4096_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had64_h2,
    int M,
    int K = 4096
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps -> 8 Had-64 blocks/iter)
    const int wid = tid >> 5, lane = tid & 31;
    const int q_cnt = K >> 9; // 8 (K=4096) or 4 (K=2048)
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * K;
    __half2* dst = X_had64_h2 + static_cast<int64_t>(m) * (K >> 1);
    for (int q = 0; q < q_cnt; ++q) {
        const int blk64 = wid * q_cnt + q;
        float a = __bfloat162float(row[blk64 * 64 + lane]);
        float b = __bfloat162float(row[blk64 * 64 + 32 + lane]);
        qtip_had64_warp(a, b, lane);
        a = fminf(fmaxf(a, -65000.0f), 65000.0f);
        b = fminf(fmaxf(b, -65000.0f), 65000.0f);
        float ap = __shfl_xor_sync(0xffffffffu, a, 1);
        float bp = __shfl_xor_sync(0xffffffffu, b, 1);
        if ((lane & 1) == 0) {
            dst[blk64 * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
            dst[blk64 * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
        }
    }
}

// ============================================================================
// Phase 14B: Zero-Loss QTIP L=16, V=2, HYB-2048 (1-KB SMEM LUT) + Had-64
// Blackwell sm_121a Tensor Core (mma.m16n8k16) MoE Stage 1 & Stage 2 Kernels!
//   - Zero-repack TP-sliceable, pure per-row FP16 scaling (r16: 0 tile scales!)
//   - Single-read M_TILE in {8, 16, 24} for decode (M <= 24) + arbitrary M <= 512 prefill via M_TILE=16!
//   - Full PDL support (cudaGridDependencySynchronize + cudaTriggerProgrammaticLaunchCompletion)
//   - Strictly 0 warnings, 0 bytes PTX register spills!
// ============================================================================
__device__ __forceinline__ uint32_t qtip_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ uint32_t qtip_decode_hyb2048_u32(
    uint32_t win, const uint32_t* __restrict__ sLUT_u32
) {
    uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT_u32[(h >> 23) & 0xFFu];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

__device__ __forceinline__ uint32_t qtip_decode_hyb2048_u32_lut4(
    uint32_t win, const uint32_t* __restrict__ sLUT4_u32, int bank_q
) {
    uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT4_u32[(((h >> 23) & 0xFFu) << 2) + bank_q];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

template <int BITS_X2>
__device__ __forceinline__ void qtip_store_row16_sW_lut4(
    const uint32_t* __restrict__ tile_u32,  // [4 * BITS_X2] uint32s in SMEM
    int r,                                   // 0..15 row inside 16x16 tile
    const uint32_t* __restrict__ sLUT4_u32, // [256 * 4] 4x bank-interleaved LUT (4 KB -> 0 cross-quad bank conflicts!)
    int bank_q,                              // lane & 3
    __half2* __restrict__ sW_row,           // &s_W[wid][lane][0]
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        return qtip_decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ void qtip_store_row16_sW(
    const uint32_t* __restrict__ tile_u32,  // [4 * BITS_X2] uint32s in SMEM
    int r,                                   // 0..15 row inside 16x16 tile
    const uint32_t* __restrict__ sLUT_u32,  // [256] packed __half2 in SMEM (1 KB)
    __half2* __restrict__ sW_row,           // &s_W[wid][lane][0]
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        return qtip_decode_hyb2048_u32(win, sLUT_u32);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ float qtip_dot_row16_f32(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT_u32,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    // Phase 14C B1: Dual FP32 fmaf accumulation (0.000 ms overhead, eliminates FP16 accum rounding/overflow on cnt==1!)
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        uint32_t u = qtip_decode_hyb2048_u32(win, sLUT_u32);
        __half2 w;
        memcpy(&w, &u, 4);
        float2 wf = __half22float2(w);
        float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// Each lookup materializes one signed half2 in the original bit order.
__device__ __forceinline__ uint32_t w4_lookup(uint32_t win, const uint32_t* lut) {
    const uint32_t h = qtip_hash16(win);
    return lut[(h >> 22) & 511u] ^ (h & 0x80008000u);
}
template<int N>
__device__ __forceinline__ void w4_lut(uint32_t* dst, const uint32_t* src) {
    #pragma unroll
    for (int i=0;i<256/N;i++) {
        int j=int(threadIdx.x)+i*N;
        uint32_t v=src[j];
        reinterpret_cast<uint2*>(dst)[j]=make_uint2(v,__byte_perm(v,v,0x1032u));
    }
}
// Replace ldmatrix.x4 on a decoded 16x16 tile. Same MMA A operand order.
template<int B>
__device__ __forceinline__ void w4_frag(uint32_t& a0, uint32_t& a1,
                                       uint32_t& a2, uint32_t& a3,
                                       const uint32_t* t, const uint32_t* lut,
                                       int lane) {
    static_assert(B>=5 && B<=7);
    const int bit = (8*(lane>>2)+(lane&3)+1)*B-16;
    const int idx=(bit+32)/32-1, sh=bit&31;
    auto pair = [&](int k, uint32_t& x, uint32_t& y) {
        const uint32_t u = k<0 ? 0u : t[k];
        const uint32_t v = t[k+1];
        const uint32_t z = k+2<4*B ? t[k+2] : 0u;
        const uint32_t lo=__funnelshift_r(u,v,sh);
        const uint32_t hi=__funnelshift_r(v,z,sh);
        x=w4_lookup(lo,lut);
        y=w4_lookup(__funnelshift_r(lo,hi,4*B),lut);
    };
    pair(idx,a0,a2);
    pair(idx+2*B,a1,a3);
}
template <int BITS_X2>
__device__ __forceinline__ float w4_dot(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT_u32,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    // Phase 14C B1: Dual FP32 fmaf accumulation (0.000 ms overhead, eliminates FP16 accum rounding/overflow on cnt==1!)
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        uint32_t u = w4_lookup(win, sLUT_u32);
        __half2 w;
        memcpy(&w, &u, 4);
        float2 wf = __half22float2(w);
        float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}


// Phase 14D Tier-2: High-Efficiency Blackwell sm_121a Tensor Core QTIP Dense GEMM (L=16, HYB-2048 1-KB LUT, Had-64, Pure r16!)
// Supports BITS_X2 in {4,5,6,7}, single-read M <= 24 (fast warp-dot at M==1), chunked M_TILE=16 prefill (M > 24),
// BURST_K=2 software-pipelined 1-LDG weight prefetch + 4-lane coalesced 64B/row X loads, and strided column-slice output!
template <int BITS_X2, int M_TILE>
__global__ void __launch_bounds__(128, (M_TILE >= 48 ? 2 : (M_TILE >= 32 ? 4 : (M_TILE == 24 ? 6 : 8))))
dense_qtip_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, K/2] pre-rotated Had-64 __half2
    const float* __restrict__ X_sc,           // [M] per-token safe scale (nullable -> 1.0f)
    const uint4* __restrict__ W_q,            // [N/32, K/16, 2 * BITS_X2] uint4
    const __half* __restrict__ W_rs,          // [N] __half pure per-row FP16 scale
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    __nv_bfloat16* __restrict__ Y,            // [M, out_stride] BF16
    int M, int N, int K,
    int out_stride, int out_col_off
) {
    const int n_blk = blockIdx.x;
    const int m0 = blockIdx.y * M_TILE;
    if (n_blk * 32 >= N || m0 >= M) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int nc = min(M_TILE, M - m0);
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 2;                     // 2 k16-steps (K=32) -> 16/20/24/28 uint4s <= 32 (single LDG.128!)
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 16, 20, 24, 28 uint4s per warp burst (exact 64B multiples!)
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s per 16x16 tile

    const int k16_tot  = K >> 4;
    const int n_bursts = K >> 5;
    const int k_h2     = K >> 1;
    const int64_t q_base  = static_cast<int64_t>(n_blk) * k16_tot * U4_PAIR;
    const int64_t rs_base = static_cast<int64_t>(n_blk) * 32;

    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ alignas(16) __half2 s_W[4][32][8];              // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ alignas(16) __half2 s_X[4][M_TILE][16];         // 2.0..16.0 KB XOR-swizzled (4-lane 64B coalesced!)
    __shared__ alignas(16) uint4 s_B[4][BURST_U4];             // 1.0 / 1.25 / 1.5 / 1.75 KB single-LDG burst staging

    // Safe static-weight PDL preload (HYB-2048 LUT + burst-0 W_q) BEFORE ENG_PDL_WAIT()!
    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);
    else {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (kwid < n_bursts && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(kwid * BURST_K) * U4_PAIR + lane);
    }
    __syncthreads();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;               // 0 = rows 0..15, 1 = rows 16..31
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    // Fast single-token warp-dot path (nc == 1 -> software-pipelined 1-LDG, zero s_W writes!)
    if (nc == 1) {
        const __half2* px = X_had_h2 + static_cast<int64_t>(m0) * k_h2;
        float acc = 0.0f;
        #pragma unroll 1
        for (int burst = kwid; burst < n_bursts; burst += 4) {
            const int k0 = burst * BURST_K;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            const int next_b = burst + 4;
            if (next_b < n_bursts && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
            }
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();
            const __half2* sx_burst = &s_X[kwid][0][0];
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const int row = n_blk * 32 + lane;
            if (row < N) {
                const float rs = __half2float(W_rs[rs_base + lane]);
                const float xsc = X_sc ? X_sc[m0] : 1.0f;
                float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                             s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * xsc;
                Y[static_cast<int64_t>(m0) * out_stride + out_col_off + row] = __float2bfloat16_rn(val);
            }
        }
        __syncthreads();
        ENG_PDL_TRIGGER();
        return;
    }

    // Tensor Core path (mma.m16n8k16, single-read M <= 24, chunked M_TILE=16 for M > 24!)
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { acc0[g][r] = 0.0f; acc1[g][r] = 0.0f; }
    }

    #pragma unroll 1
    for (int burst = kwid; burst < n_bursts; burst += 4) {
        const int k0 = burst * BURST_K;
        if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
        const int next_b = burst + 4;
        if (next_b < n_bursts && lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
        }
        // Coalesced 4-lane (64-byte = k32) X load once per burst across all NG x 8 tokens!
        {
            const int m = lane >> 2, c4 = lane & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int mg = g * 8 + m;
                uint4 xv = (mg < nc)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + mg) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
            }
        }
        __syncwarp();

        // lk = 0 (first k16 half, s_X cols 0..7)
        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane);
        __syncwarp();
        uint32_t a0, a1, a2, a3;
        uint32_t b0_a[NG], b1_a[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[kwid][g * 8 + xb_r][xb_c0]);
        }
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        }
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        }
        __syncwarp();

        // lk = 1 (second k16 half, s_X cols 8..15 -> ZERO extra X load!)
        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane);
        __syncwarp();
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[kwid][g * 8 + xb_r][8 + xb_c0]);
        }
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        }
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        }
        __syncwarp();
    }

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = (s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r]) +
                            (s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r]);
                const float rs  = __half2float(W_rs[rs_base + r]);
                const float xsc = X_sc ? X_sc[m0 + m_off + ml] : 1.0f;
                Y[static_cast<int64_t>(m0 + m_off + ml) * out_stride + out_col_off + row] = __float2bfloat16_rn(tot * rs * xsc);
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (nc > g * 8) {
            if (g > 0) __syncthreads();
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// V5.6 sm_121a 100% Bit-Exact Contiguous-Load Split-K=2 (128 CTAs x 64t) & Split-K=4 (256 CTAs x 32t, ZERO __syncthreads()!)
//   - N_TILE=32 -> 100% contiguous BURST_U4 (24..28 uint4 = 384-448B) DRAM loads (ZERO strided cache-line waste!)
//   - Exact same 4-warp burst assignment (sp=0..3 == w0..w3) + exact ((w0+w1)+(w2+w3))*W_rs in q4_hc_combine_norm_k -> 512/512 BIT-EXACT!
template <int BITS_X2, int M_TILE>
__global__ void __launch_bounds__(64, (M_TILE == 32 ? 8 : 12))
dense_qtip_tc_sk2_n32_part_k(
    const __half2* __restrict__ X_had_h2,     // [M, K/2]
    const uint4* __restrict__ W_q,            // [N/32, K/16, 2 * BITS_X2] uint4
    const uint32_t* __restrict__ d_lut256,    // [256]
    float* __restrict__ part2_f32,            // [2, M, N] unscaled FP32 partials (sp0=w0+w1, sp1=w2+w3)
    int M, int N, int K
) {
    const int n_blk = blockIdx.x;
    const int sp    = blockIdx.y; // 0 = warps(0,1), 1 = warps(2,3)
    if (n_blk * 32 >= N) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int tid = threadIdx.x; // 0..63
    const int wid = tid >> 5;    // 0..1
    const int lane = tid & 31;
    const int kwid_orig = sp * 2 + wid;

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;

    const int k16_tot  = K >> 4;
    const int n_bursts = K >> 5;
    const int k_h2     = K >> 1;
    const int64_t q_base  = static_cast<int64_t>(n_blk) * k16_tot * U4_PAIR;
    const int64_t sp_base = static_cast<int64_t>(sp) * M * N;

    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ alignas(16) __half2 s_W[2][32][8];       // 2.0 KB (reused as float s_red[2][8][32] = 2.0 KB!)
    __shared__ alignas(16) __half2 s_X[2][M_TILE][16];  // 1.0..3.0 KB
    __shared__ alignas(16) uint4 s_B[2][BURST_U4];      // 0.75..0.875 KB

    if constexpr (W4A) w4_lut<64>(sLUT,d_lut256);
    else {
    sLUT[tid]       = d_lut256[tid];
    sLUT[tid + 64]  = d_lut256[tid + 64];
    sLUT[tid + 128] = d_lut256[tid + 128];
    sLUT[tid + 192] = d_lut256[tid + 192];
    }
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (kwid_orig < n_bursts && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(kwid_orig * BURST_K) * U4_PAIR + lane);
    }
    __syncthreads();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4], acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { acc0[g][r] = 0.0f; acc1[g][r] = 0.0f; }
    }

    #pragma unroll 1
    for (int burst = kwid_orig; burst < n_bursts; burst += 4) {
        const int k0 = burst * BURST_K;
        if (lane < BURST_U4) s_B[wid][lane] = pref_q;
        const int next_b = burst + 4;
        if (next_b < n_bursts && lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
        }
        {
            const int m = lane >> 2, c4 = lane & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int mg = g * 8 + m;
                uint4 xv = (mg < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(mg) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[wid][mg])[dst_c4] = xv;
            }
        }
        __syncwarp();

        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_lane);
        __syncwarp();
        uint32_t a0, a1, a2, a3;
        uint32_t b0_a[NG], b1_a[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[wid][g * 8 + xb_r][xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        __syncwarp();

        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_lane);
        __syncwarp();
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[wid][g * 8 + xb_r][8 + xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        __syncwarp();
    }

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + wid * 256;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 64) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                part2_f32[sp_base + static_cast<int64_t>(m_off + ml) * N + row] =
                    s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r];
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (M > g * 8) {
            if (g > 0) __syncthreads();
            flush_8(g * 8, min(8, M - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// 256-CTA 1-Warp/CTA Split-K=4 N_TILE=32 QTIP Dense GEMM (ZERO __syncthreads(), 2.9 KB SMEM, 100% 512/512 BIT-EXACT!)
template <int BITS_X2, int M_TILE>
__global__ void __launch_bounds__(32, (M_TILE == 32 ? 16 : 20))
dense_qtip_tc_sk4_n32_part_k(
    const __half2* __restrict__ X_had_h2,     // [M, K/2]
    const uint4* __restrict__ W_q,            // [N/32, K/16, 2 * BITS_X2] uint4
    const uint32_t* __restrict__ d_lut256,    // [256]
    float* __restrict__ part4_f32,            // [4, M, N] unscaled FP32 partials (sp=0..3 == w0..w3)
    int M, int N, int K
) {
    const int n_blk = blockIdx.x;
    const int sp    = blockIdx.y; // 0, 1, 2, 3
    if (n_blk * 32 >= N) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int lane = threadIdx.x; // 0..31 (single warp!)

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;

    const int k16_tot  = K >> 4;
    const int n_bursts = K >> 5;
    const int k_h2     = K >> 1;
    const int64_t q_base  = static_cast<int64_t>(n_blk) * k16_tot * U4_PAIR;
    const int64_t sp_base = static_cast<int64_t>(sp) * M * N;

    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ alignas(16) __half2 s_W[32][8];      // 1.0 KB (reused as float s_out[8][32] = 1.0 KB!)
    __shared__ alignas(16) __half2 s_X[M_TILE][16]; // 0.5..1.5 KB
    __shared__ alignas(16) uint4 s_B[BURST_U4];     // 0.375..0.44 KB

    if constexpr (W4A) w4_lut<32>(sLUT,d_lut256);
    else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) sLUT[i * 32 + lane] = d_lut256[i * 32 + lane];
    }
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (sp < n_bursts && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(sp * BURST_K) * U4_PAIR + lane);
    }
    __syncwarp();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[0]);
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4], acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { acc0[g][r] = 0.0f; acc1[g][r] = 0.0f; }
    }

    #pragma unroll 1
    for (int burst = sp; burst < n_bursts; burst += 4) {
        const int k0 = burst * BURST_K;
        if (lane < BURST_U4) s_B[lane] = pref_q;
        const int next_b = burst + 4;
        if (next_b < n_bursts && lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
        }
        {
            const int m = lane >> 2, c4 = lane & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int mg = g * 8 + m;
                uint4 xv = (mg < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(mg) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[mg])[dst_c4] = xv;
            }
        }
        __syncwarp();

        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_W[lane][0], sw_lane);
        __syncwarp();
        uint32_t a0, a1, a2, a3;
        uint32_t b0_a[NG], b1_a[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[g * 8 + xb_r][xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        __syncwarp();

        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[lane][0], sw_lane);
        __syncwarp();
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_ldmatrix_x2(b0_a[g], b1_a[g], &s_X[g * 8 + xb_r][8 + xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[16 + ld_r][ld_c]);
        #pragma unroll
        for (int g = 0; g < NG; ++g) eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0_a[g], b1_a[g]);
        __syncwarp();
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int row = n_blk * 32 + lane;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (row < N) {
            for (int ml = 0; ml < m_cnt; ++ml) {
                part4_f32[sp_base + static_cast<int64_t>(m_off + ml) * N + row] = s_out[ml * 32 + lane];
            }
        }
        __syncwarp();
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (M > g * 8) {
            flush_8(g * 8, min(8, M - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    ENG_PDL_TRIGGER();
}

// Phase 14D Tier-2: Split-K=3 Tensor Core QTIP Dense GEMM -> FP32 Partials [3, M, N] (192 CTAs = exact 4x48 SMs on GB10!)
// BURST_K=2 software-pipelined 1-LDG weight prefetch + 4-lane coalesced 64B/row X loads!
template <int BITS_X2, int M_TILE>
__global__ void __launch_bounds__(128, (M_TILE == 32 ? 5 : (M_TILE == 24 ? 6 : 8)))
dense_qtip_tc_sk3_part_k(
    const __half2* __restrict__ X_had_h2,     // [M, K/2]
    const float* __restrict__ X_sc,           // [M] (nullable -> 1.0f)
    const uint4* __restrict__ W_q,            // [N/32, K/16, 2 * BITS_X2] uint4
    const __half* __restrict__ W_rs,          // [N] __half
    const uint32_t* __restrict__ d_lut256,    // [256] HYB-2048 LUT (1 KB)
    float* __restrict__ part3_f32,            // [3, M, N] FP32 partials
    int M, int N, int K
) {
    const int n_blk = blockIdx.x;
    const int sp = blockIdx.y; // 0, 1, 2
    if (n_blk * 32 >= N) {
        ENG_PDL_TRIGGER();
        return;
    }
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;

    const int k16_tot  = K >> 4;
    const int n_bursts = K >> 5;
    const int b_beg    = (sp * n_bursts) / 3;
    const int b_end    = ((sp + 1) * n_bursts) / 3;
    const int k_h2     = K >> 1;
    const int64_t q_base  = static_cast<int64_t>(n_blk) * k16_tot * U4_PAIR;
    const int64_t rs_base = static_cast<int64_t>(n_blk) * 32;
    const int64_t sp_base = static_cast<int64_t>(sp) * M * N;

    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ __half2 s_W[4][32][8];
    __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];

    // Safe static-weight PDL preload (HYB-2048 LUT + burst-0 W_q) BEFORE ENG_PDL_WAIT()!
    const int first_b = b_beg + kwid;
    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);
    else {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (first_b < b_end && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(first_b * BURST_K) * U4_PAIR + lane);
    }
    __syncthreads();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    if (M == 1) {
        const __half2* px = X_had_h2;
        float acc = 0.0f;
        #pragma unroll 1
        for (int burst = first_b; burst < b_end; burst += 4) {
            const int k0 = burst * BURST_K;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            const int next_b = burst + 4;
            if (next_b < b_end && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
            }
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();
            const __half2* sx_burst = &s_X[kwid][0][0];
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const int row = n_blk * 32 + lane;
            if (row < N) {
                const float rs = __half2float(W_rs[rs_base + lane]);
                const float xsc = X_sc ? X_sc[0] : 1.0f;
                part3_f32[sp_base + row] = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                                            s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * xsc;
            }
        }
        __syncthreads();
        ENG_PDL_TRIGGER();
        return;
    }

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    #pragma unroll 1
    for (int burst = first_b; burst < b_end; burst += 4) {
        const int k0 = burst * BURST_K;
        if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
        const int next_b = burst + 4;
        if (next_b < b_end && lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(W_q + q_base + static_cast<int64_t>(next_b * BURST_K) * U4_PAIR + lane);
        }
        {
            const int m = lane >> 2, c4 = lane & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * k_h2 + k0 * 8)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
            if constexpr (M_TILE >= 16) {
                const int m2 = 8 + m;
                uint4 xv2 = (m2 < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
            }
            if constexpr (M_TILE >= 24) {
                const int m3 = 16 + m;
                uint4 xv3 = (m3 < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m3) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
            }
            if constexpr (M_TILE >= 32) {
                const int m4 = 24 + m;
                uint4 xv4 = (m4 < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m4) * k_h2 + k0 * 8)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
            }
        }
        __syncwarp();

        // lk = 0
        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane);
        __syncwarp();
        uint32_t a0, a1, a2, a3, b0, b1;
        uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
        eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
        if constexpr (M_TILE >= 16) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
        if constexpr (M_TILE >= 24) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
        if constexpr (M_TILE >= 32) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILE >= 16) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
        if constexpr (M_TILE >= 24) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        if constexpr (M_TILE >= 32) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILE >= 16) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
        if constexpr (M_TILE >= 24) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        if constexpr (M_TILE >= 32) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        __syncwarp();

        // lk = 1
        if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane);
        __syncwarp();
        eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
        if constexpr (M_TILE >= 16) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][8 + xb_c0]);
        if constexpr (M_TILE >= 24) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
        if constexpr (M_TILE >= 32) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][8 + xb_c0]);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILE >= 16) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
        if constexpr (M_TILE >= 24) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
        if constexpr (M_TILE >= 32) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
        if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
        else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
        eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
        if constexpr (M_TILE >= 16) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
        if constexpr (M_TILE >= 24) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
        if constexpr (M_TILE >= 32) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        __syncwarp();
    }

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = (s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r]) +
                            (s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r]);
                const float rs  = __half2float(W_rs[rs_base + r]);
                const float xsc = X_sc ? X_sc[m_off + ml] : 1.0f;
                part3_f32[sp_base + static_cast<int64_t>(m_off + ml) * N + row] = tot * rs * xsc;
            }
        }
    };
    flush_8(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILE >= 16) {
        if (M > 8) {
            __syncthreads();
            flush_8(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILE >= 24) {
        if (M > 16) {
            __syncthreads();
            flush_8(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
    if constexpr (M_TILE >= 32) {
        if (M > 24) {
            __syncthreads();
            flush_8(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

static inline void launch_dense_qtip_bf16(
    const __half2* X_had_h2, const float* X_sc,
    const uint4* W_q, const __half* W_rs, const uint32_t* d_lut256,
    __nv_bfloat16* Y, int M, int N, int K, int bits_x2, cudaStream_t stream,
    int out_stride = 0, int out_col_off = 0, float* part3_f32 = nullptr, float* part_sk_f32 = nullptr, int sk_ways = 0
) {
    const int gx = (N + 31) / 32;
    const int eff_stride = (out_stride > 0) ? out_stride : N;
    auto disp = [&](auto kb_tag) {
        constexpr int KB = decltype(kb_tag)::value;
        if (part_sk_f32 && sk_ways == 4 && M >= 2 && M <= 32 && out_col_off == 0 && X_sc == nullptr) {
            dim3 g4(gx, 4);
            if (M <= 8)       eng_launch_pdl(g4, 32, 0, stream, dense_qtip_tc_sk4_n32_part_k<KB, 8>,  X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else if (M <= 16) eng_launch_pdl(g4, 32, 0, stream, dense_qtip_tc_sk4_n32_part_k<KB, 16>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else if (M <= 24) eng_launch_pdl(g4, 32, 0, stream, dense_qtip_tc_sk4_n32_part_k<KB, 24>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else              eng_launch_pdl(g4, 32, 0, stream, dense_qtip_tc_sk4_n32_part_k<KB, 32>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            return;
        }
        if (part_sk_f32 && sk_ways == 2 && M >= 2 && M <= 32 && out_col_off == 0 && X_sc == nullptr) {
            dim3 g2(gx, 2);
            if (M <= 8)       eng_launch_pdl(g2, 64, 0, stream, dense_qtip_tc_sk2_n32_part_k<KB, 8>,  X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else if (M <= 16) eng_launch_pdl(g2, 64, 0, stream, dense_qtip_tc_sk2_n32_part_k<KB, 16>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else if (M <= 24) eng_launch_pdl(g2, 64, 0, stream, dense_qtip_tc_sk2_n32_part_k<KB, 24>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            else              eng_launch_pdl(g2, 64, 0, stream, dense_qtip_tc_sk2_n32_part_k<KB, 32>, X_had_h2, W_q, d_lut256, part_sk_f32, M, N, K);
            return;
        }
        if (part3_f32 && M >= 1 && M <= 32 && out_col_off == 0) {
            dim3 g3(gx, 3);
            if (M <= 8)       eng_launch_pdl(g3, 128, 0, stream, dense_qtip_tc_sk3_part_k<KB, 8>,  X_had_h2, X_sc, W_q, W_rs, d_lut256, part3_f32, M, N, K);
            else if (M <= 16) eng_launch_pdl(g3, 128, 0, stream, dense_qtip_tc_sk3_part_k<KB, 16>, X_had_h2, X_sc, W_q, W_rs, d_lut256, part3_f32, M, N, K);
            else if (M <= 24) eng_launch_pdl(g3, 128, 0, stream, dense_qtip_tc_sk3_part_k<KB, 24>, X_had_h2, X_sc, W_q, W_rs, d_lut256, part3_f32, M, N, K);
            else              eng_launch_pdl(g3, 128, 0, stream, dense_qtip_tc_sk3_part_k<KB, 32>, X_had_h2, X_sc, W_q, W_rs, d_lut256, part3_f32, M, N, K);
            return;
        }
        if (M <= 8) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 8>,  X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 16) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 16>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 24) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 24>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 32) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 32>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 48) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 48>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 64) {
            eng_launch_pdl(dim3(gx, 1), 128, 0, stream, dense_qtip_tc_k<KB, 64>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else if (M <= 256) {
            eng_launch_pdl(dim3(gx, (M + 63) / 64), 128, 0, stream, dense_qtip_tc_k<KB, 64>, X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        } else {
            dense_qtip_tc_k<KB, 64><<<dim3(gx, (M + 63) / 64), 128, 0, stream>>>(X_had_h2, X_sc, W_q, W_rs, d_lut256, Y, M, N, K, eff_stride, out_col_off);
        }
    };
    switch (bits_x2) {
        case 4: disp(EngIntTag<4>{}); break;
        case 5: disp(EngIntTag<5>{}); break;
        case 6: disp(EngIntTag<6>{}); break;
        case 7: disp(EngIntTag<7>{}); break;
    }
}

// Phase 14E-1 + Increment E4: BURST_K=2 Software-Pipelined 1-LDG Prefetch + Optional BF16 inter_out (-252 MB DRAM!)
// Up to eight assignments fit one MMA n-tile. B is directly assembled
// from pre-rotated FP16 pairs. Each lane owns token lane/4, K pair
// lane%4 and lane%4+4. Inactive columns read no data and are +0.
// The two m-tiles and all 32 ordered k16 products match grouped QTIP.
template<int B>
__device__ __forceinline__ void prefix_tile30(const uint4* weight,
        const __half2* row, const uint32_t* lut, uint4* stage, float* dst) {
    const int lane=threadIdx.x&31, r=lane>>2, c=lane&3;
    const uint32_t* packed=reinterpret_cast<const uint32_t*>(stage);
    constexpr int U=4*B;
    uint4 w={};
    if (lane<U) w=eng_ld_cs_u4(weight+lane);
    float g[4]={},u[4]={};
    #pragma unroll 1
    for(int b=0;b<16;++b) {
        uint32_t x[4]={};
        if(row) {
            const auto* src=reinterpret_cast<const uint32_t*>(row)+b*16+c;
            #pragma unroll
            for(int j=0;j<4;++j) x[j]=src[j*4];
        }
        if(lane<U) stage[lane]=w;
        if(b<15 && lane<U) w=eng_ld_cs_u4(weight+(b+1)*U+lane);
        __syncwarp();
        #pragma unroll
        for(int j=0;j<2;++j) {
            uint32_t a0,a1,a2,a3;
            w4_frag<B>(a0,a1,a2,a3,packed+(2*j)*U,lut,lane);
            eng_mma_m16n8k16_f32_f16(g[0],g[1],g[2],g[3],a0,a1,a2,a3,x[2*j],x[2*j+1]);
            w4_frag<B>(a0,a1,a2,a3,packed+(2*j+1)*U,lut,lane);
            eng_mma_m16n8k16_f32_f16(u[0],u[1],u[2],u[3],a0,a1,a2,a3,x[2*j],x[2*j+1]);
        }
        __syncwarp();
    }
    #pragma unroll
    for(int j=0;j<4;++j) {
        const int i=(2*c+(j&1))*32+r+(j>>1)*8;
        dst[i]=g[j];
        dst[i+16]=u[j];
    }
}

template <int W22_TAG, int M_TILE, bool OUT_BF16 = false>
__global__ void __launch_bounds__(128, (M_TILE >= 48 ? 2 : (M_TILE >= 32 ? 4 : (W22_TAG == 8 ? 5 : (M_TILE == 24 ? 6 : 8)))))
moe_qtip_stage1_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [256, n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [256, n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    int I_r, int n_blks, int use_pdl,
    float* __restrict__ inter_amax = nullptr,
    const uint8_t* __restrict__ exp_hero_mask = nullptr, int w6_group = 0
) {
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && W22_TAG >= 5 && W22_TAG <= 8);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    if constexpr (!W4A) {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] == 0) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
        #endif
        return;
    }
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;
    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);

    constexpr int BURST_K = 2;                     // 2 k16-steps (K=32) -> 16/20/24/28 uint4s <= 32 (single LDG.128!)
    constexpr int N_BURSTS_W = 16;                 // 32 k16-steps/warp / BURST_K = 16 contiguous bursts/warp (bit-exact K-order!)


    __shared__ int s_toks[M_TILE];                     // Per-chunk tokens -> supports arbitrary prefill M <= 512!
    alignas(16) __shared__ __half2 s_W[4][32][8];      // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16]; // 2.0 / 4.0 / 6.0 KB XOR-swizzled (4-lane 64B, 0 bank conflicts!)
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];                 // 1.0 / 1.25 / 1.5 / 1.75 KB single-LDG burst staging

    per_expert_qtip::dispatch<W22_TAG>(W13_q, e, n_blks*256, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 16, 20, 24, 28 uint4s per warp burst (exact 64B multiples!)
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s per 16x16 tile
    w22_q += ((n_blk) * 128 + kwid * 32) * U4_PAIR;
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;  // 0 = gate (rows 0..15), 1 = up (rows 16..31)
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    // Fast single-token warp-dot path (cnt == 1 -> BURST_K=2 software-pipelined 1-LDG, zero s_W writes!)
    if constexpr (W4A && M_TILE<=32 && !OUT_BF16) {
        if ((w6_group & 4) && cnt<=8 && !inter_amax) {
            const int m=lane>>2;
            const int token=m<cnt ? eng_ld_cg_i32(exp_toks+off_base+m) : -1;
            float* red=reinterpret_cast<float*>(s_W);
            prefix_tile30<BITS_X2>(w22_q,token<0 ? nullptr : X_had_h2+token*1024+kwid*256,
                sLUT,s_B[kwid],red+kwid*256);
            __syncthreads();
            const int c=tid>>4, col=tid&15;
            if(c<cnt) {
                const int t=eng_ld_cg_i32(exp_toks+off_base+c);
                const int rs=(e*n_blks+n_blk)*32+col;
                auto sum=[&](int k){return (red[k]+red[256+k]+red[512+k]+red[768+k]);};
                const float g=sum(c*32+col)*__half2float(W13_rs[rs])*X_sc[t];
                const float u=sum(c*32+col+16)*__half2float(W13_rs[rs+16])*X_sc[t];
                inter_out[(off_base+c)*I_r+n_blk*16+col]=eng_silu(g)*u;
            }
            if(use_pdl) __syncthreads();
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if(use_pdl) cudaTriggerProgrammaticLaunchCompletion();
            #endif
            return;
        }
    }
    if (cnt == 1 && !(w6_group & 1)) {
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024;
        float acc = 0.0f;
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(w22_q + lane);
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            const int next_b = burst + 1;
            if (next_b < N_BURSTS_W && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(w22_q + next_b * BURST_U4 + lane);
            }
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();

            const __half2* sx_burst = &s_X[kwid][0][0];
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
            const float rs = __half2float(W13_rs[rs_base + lane]);
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                         s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * X_sc[tok];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (eng_silu(val) * partner) : 0.0f;
            if (lane < 16) {
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = y;
                }
            }
            if (inter_amax) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) eng_atomic_max_pos_f32(&inter_amax[off_base], am);
            }
        }
        if (use_pdl) __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    // Tensor Core path (mma.m16n8k16, single-read M_TILE = 8, 16, or 24!)
    const __half2* X_had_w = X_had_h2 + kwid * 256;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        // WT-10: 8-token decode W13 tiles (M_TILE==8, M<=8) prefer L2-cache over evict-first streaming.
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1) || (WT10_S1_L2C && M_TILE <= 8);
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) {
            pref_q = keep_l2 ? eng_ld_ca_u4(w22_q + lane) : eng_ld_cs_u4(w22_q + lane);
        }
        if (tid < nc) s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int x_off = burst * 16;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            const int next_b = burst + 1;
            if (next_b < N_BURSTS_W && lane < BURST_U4) {
                pref_q = keep_l2 ? eng_ld_ca_u4(w22_q + next_b * BURST_U4 + lane)
                                 : eng_ld_cs_u4(w22_q + next_b * BURST_U4 + lane);
            }
            // Coalesced 4-lane (64-byte = k32) zero-bank-conflict X load once per burst (M_TILE up to 64!)
            {
                const int m = lane >> 2, c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * 1024 + x_off)[c4]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            // lk = 0 (first k16 half)
            if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (lane >> 4) * WORDS_TILE, lane & 15, sLUT, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, b0, b1;
                if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
                else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
                else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();

            // lk = 1 (second k16 half -> ZERO extra X load!)
            if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + (lane >> 4)) * WORDS_TILE, lane & 15, sLUT, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, b0, b1;
                if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
                else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
                else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        // Epilogue: split-K reduce + per-row FP16 scale + fused SwiGLU + optional inter_amax!
        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            int c = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (c < m_cnt) {
                const float rs_g = __half2float(W13_rs[rs_base + col]);
                const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                const float sc_t = X_sc[s_toks[m_off + c]];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = eng_silu(g) * u;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
            }
            if (inter_amax) {
                float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < m_cnt && col == 0) eng_atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
            }
        };

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
    });
}


// Phase 14E-1: BURST_K=2 Cross-kt Software-Pipelined 1-LDG Prefetch MoE QTIP Stage 2 (W2)! (0-spill 6 CTA/SM on sm_121a!)
template <int W22_TAG, int G_DOWN, int M_TILE, bool RS_PRE = false>
__global__ void __launch_bounds__(128, (M_TILE >= 48 ? 2 : (M_TILE >= 32 ? 4 : (W22_TAG == 8 ? 4 : 6))))
moe_qtip_stage2_tc_k(
    const float* __restrict__ inter_in,       // [M * 8, I_r] float32 (unrotated SwiGLU outputs!)
    const uint4* __restrict__ W2_q,           // [256, 64, G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,         // [256, 2048] __half
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16,
    int I_r, int use_pdl,
    const float* __restrict__ inter_amax = nullptr,
    const __half2* __restrict__ inter_had_h2 = nullptr,
    const uint8_t* __restrict__ exp_hero_mask = nullptr, int w6_group = 0
) {
    // Safe static-weight + router-metadata PDL preload BEFORE cudaGridDependencySynchronize()!
    // Stage 1 ONLY writes inter_in & inter_amax; num_active/active_exps/exp_counts/exp_toks/W2_q/W2_rs/d_lut256 are invariant across Stage 1!
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] == 0) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
        #endif
        return;
    }
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float rs_pre = RS_PRE ? __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]) : 0.0f;

    constexpr int BURST_K = 2;                         // 2 k16-steps (K=32) -> 16/20/24/28 uint4s <= 32 (single LDG.128!)
    constexpr int N_HAD64 = G_DOWN / 4;                // 8 (TP1), 4 (TP2)
    constexpr int HAD64_PER_KTILE = ((N_HAD64 % 2) == 0) ? 2 : 1;
    constexpr int N_KTILES = N_HAD64 / HAD64_PER_KTILE;
    constexpr int N_BURSTS_KT = HAD64_PER_KTILE * 2;   // 4 bursts per kt (2 per Had-64 block)
    constexpr int N_BURSTS_TOT = G_DOWN / BURST_K;     // 16 (TP1), 8 (TP2)
    constexpr int K_TILE_E = HAD64_PER_KTILE * 64;     // 128
    constexpr int K_TILE_H2 = K_TILE_E / 2 + 4;        // 68 (__half2, stride == 4 mod 32 -> 0 bank conflicts, 16B aligned!)


    constexpr bool W4A = (M_TILE >= 8 && M_TILE <= 32 && W22_TAG >= 5 && W22_TAG <= 8);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2]; // 2.18 / 4.35 / 6.53 KB
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];      // 4.0 KB XOR-swizzled, reused as float s_out[4][8][32]!
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];                 // 1.0 / 1.25 / 1.5 / 1.75 KB single-LDG burst staging (-1.75 KB!)

    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);
    else {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }

    per_expert_qtip::dispatch<W22_TAG>(W2_q, e, G_DOWN*128, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    w22_q += h_blk * G_DOWN * U4_PAIR;
    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

    // Fast single-token warp-dot path (cnt == 1 -> cross-kt BURST_K=2 software-pipelined 1-LDG!)
    if constexpr (W4A && G_DOWN==32 && M_TILE<=32) {
        if ((w6_group & 4) && cnt<=8 && inter_amax && inter_had_h2) {
            if(tid<cnt) {
                s_toks[tid]=eng_ld_cg_i32(exp_toks+off_base+tid);
                s_slots[tid]=eng_ld_cg_i32(exp_slots+off_base+tid);
                s_wts[tid]=eng_ld_cg_f32(exp_wts+off_base+tid);
            }
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if(use_pdl) cudaGridDependencySynchronize();
            #endif
            if(tid<cnt) s_Isc[tid]=fmaxf(eng_ld_cg_f32(inter_amax+off_base+tid)*(1.0f/256.0f),1e-6f);
            __syncthreads();
            const int m=lane>>2;
            float* out=reinterpret_cast<float*>(s_W[wid]);
            prefix_tile30<BITS_X2>(w22_q,m<cnt ? inter_had_h2+(off_base+m)*256 : nullptr,
                sLUT,s_B[wid],out);
            __syncwarp();
            const float rs=__half2float(W2_rs[e*2048+h]);
            for(int c=0;c<cnt;++c) {
                float val=out[c*32+lane]*s_wts[c]*rs*s_Isc[c];
                slot_out_bf16[(s_toks[c]*8+s_slots[c])*2048+h]=__float2bfloat16_rn(val);
            }
            if(use_pdl) __syncthreads();
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if(use_pdl) cudaTriggerProgrammaticLaunchCompletion();
            #endif
            return;
        }
    }
    if (cnt == 1 && !(w6_group & 2)) {
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) pref_q = eng_ld_cs_u4(w22_q + lane);
        __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaGridDependencySynchronize();
        #endif
        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
        // Overflow-proof scaling: worst-case Had-64 <= 8 * 256 = 2048 -> 8 * 3.8 * 2048 < 65504!
        float sc;
        if (inter_amax) {
            sc = fmaxf(eng_ld_cg_f32(inter_amax + off_base) * (1.0f / 256.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_r; i += 128) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[wid] = am;
            __syncthreads();
            if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 256.0f), 1e-6f);
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (inter_had_h2) {
                if (tid < (K_TILE_E >> 3)) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        inter_had_h2 + static_cast<int64_t>(off_base) * (I_r >> 1) + kt * (K_TILE_E >> 1));
                    reinterpret_cast<uint4*>(s_I[0])[tid] = src[tid];
                }
            } else if (wid < HAD64_PER_KTILE) {
                const int hb = kt * HAD64_PER_KTILE + wid;
                float a = eng_ld_cg_f32(pin + hb * 64 + lane);
                float b = eng_ld_cg_f32(pin + hb * 64 + 32 + lane);
                qtip_had64_warp(a, b, lane);
                a *= inv; b *= inv;
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[0][wid * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[0][wid * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                    pref_q = eng_ld_cs_u4(w22_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                __syncwarp();
                const int k16_0 = b_loc * 2;
                if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_I[0][k16_0 * 8]);
                else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_I[0][k16_0 * 8]);
                if constexpr (W4A) acc += w4_dot<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_I[0][(k16_0 + 1) * 8]);
                else acc += qtip_dot_row16_f32<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_I[0][(k16_0 + 1) * 8]);
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const int slt = eng_ld_cg_i32(exp_slots + off_base);
        float row_sc;
        if constexpr (RS_PRE) row_sc = rs_pre;
        else row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        const float wt = eng_ld_cg_f32(exp_wts + off_base) * row_sc * sc;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        if (use_pdl) __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    __syncthreads();

    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        // WT-10: decode-sized W2 tiles (M_TILE<=24) are ~0.45 MB/expert and read once per step;
        // L2-cache (ld.global.ca) beats evict-first streaming (ld.global.cs) on GB10 by 10-35% in the
        // cold-DRAM ring, while large prefill tiles keep the original streaming policy.
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1) || (WT10_S2_L2C && M_TILE <= 24);
        // Issue b_abs=0 weight burst + router metadata BEFORE PDL wait -> overlaps W2 DRAM fetch with Stage 1 tail!
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) pref_q = keep_l2 ? eng_ld_ca_u4(w22_q + lane) : eng_ld_cs_u4(w22_q + lane);

        if (tid < nc) {
            s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl && c0 == c0_start) cudaGridDependencySynchronize();
        #endif
        if (inter_amax) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc) ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (inter_had_h2) {
                for (int c = wid; c < nc; c += 4) {
                    if (lane < 16) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            inter_had_h2 + static_cast<int64_t>(off_base + c0 + c) * (I_r >> 1) + kt * (K_TILE_E >> 1));
                        reinterpret_cast<uint4*>(s_I[c])[lane] = src[lane];
                    }
                }
            } else {
                for (int c = wid; c < nc; c += 4) {
                    const float inv = 1.0f / s_Isc[c];
                    const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                    #pragma unroll 1
                    for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                        float a = eng_ld_cg_f32(pin + hb * 64 + lane);
                        float b = eng_ld_cg_f32(pin + hb * 64 + 32 + lane);
                        qtip_had64_warp(a, b, lane);
                        a *= inv; b *= inv;
                        float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                        float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                        if ((lane & 1) == 0) {
                            s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                            s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                        }
                    }
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                    pref_q = keep_l2 ? eng_ld_ca_u4(w22_q + static_cast<int64_t>(next_b) * BURST_U4 + lane)
                                     : eng_ld_cs_u4(w22_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                __syncwarp();

                // lk = 0 (first k16 half)
                if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(0)*WORDS_TILE,sLUT,lane);
                    else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(1)*WORDS_TILE,sLUT,lane);
                    else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                // lk = 1 (second k16 half)
                if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2)*WORDS_TILE,sLUT,lane);
                    else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(3)*WORDS_TILE,sLUT,lane);
                    else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        // Epilogue: write out with per-row FP16 scale folded into routing weight!
        float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            float row_sc;
            if constexpr (RS_PRE) row_sc = rs_pre;
            else row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
    });
}

// ============================================================================

// B=7 always has sh >= 4. Moving 28 bits is one word forward
// minus four bits. The next tile may be unmapped. Clamp z locally:
// only index 26 needs this, with sh <=20, and the high word then
// cannot contribute to the low 16 hash bits.
__device__ __forceinline__ void w5_frag7(
        uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
        const uint32_t* tile, const uint32_t* lut,int lane) {
    const int bit=56*(lane>>2)+7*(lane&3)-9;
    const int sh=bit&31;
    auto pair=[&](int k,uint32_t &x,uint32_t &y) {
        const uint32_t u=k<0 ? 0u : tile[k];
        const uint32_t v=tile[k+1], z=tile[min(k+2,27)];
        x=w4_lookup(__funnelshift_r(u,v,sh),lut);
        y=w4_lookup(__funnelshift_r(v,z,sh-4),lut);
    };
    pair(bit>>5,a0,a2);
    pair((bit>>5)+14,a1,a3);
}

template <int BITS_X2, int M_TILE, bool OUT_BF16 = false>
__global__ void __launch_bounds__(128, (M_TILE == 24 ? 4 : 5))
w5_k7_s1_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [256, n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [256, n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    int I_r, int n_blks, int use_pdl,
    float* __restrict__ inter_amax = nullptr,
    const uint8_t* __restrict__ exp_hero_mask = nullptr, int w6_group = 0
) {
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    static_assert(BITS_X2 == 7 && M_TILE <= 24);
    constexpr bool W4A = true;
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    if constexpr (!W4A) {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] == 0) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
        #endif
        return;
    }
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;
    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 2;                     // 2 k16-steps (K=32) -> 16/20/24/28 uint4s <= 32 (single LDG.128!)
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 16, 20, 24, 28 uint4s per warp burst (exact 64B multiples!)
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s per 16x16 tile
    constexpr int N_BURSTS_W = 16;                 // 32 k16-steps/warp / BURST_K = 16 contiguous bursts/warp (bit-exact K-order!)

    W13_q += ((static_cast<int64_t>(e) * n_blks + n_blk) * 128 + kwid * 32) * U4_PAIR;

    __shared__ int s_toks[M_TILE];                     // Per-chunk tokens -> supports arbitrary prefill M <= 512!
    alignas(16) __shared__ float s_red[4][32];          // W7: cnt==1 cross-warp reduce only (512 B)
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16]; // 2.0 / 4.0 / 6.0 KB XOR-swizzled (4-lane 64B, 0 bank conflicts!)
    alignas(16) __shared__ uint4 s_B[4][2][56];        // W7: 2 stages x 56 uint4 = 896 B/warp/stage, 7 x 128 B waves

    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;  // 0 = gate (rows 0..15), 1 = up (rows 16..31)

    // Fast single-token warp-dot path (cnt == 1 -> BURST_K=2 software-pipelined 1-LDG, zero s_W writes!)
    if (cnt == 1 && !(w6_group & 1)) {
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024;
        float acc = 0.0f;
        uint4* w7_sB0 = &s_B[kwid][0][0];
        uint4* w7_sB1 = &s_B[kwid][1][0];
        auto w7_issue = [&](uint4* dst, const uint4* src) {
            eng_cp_async_cg_16(dst + lane, src + lane, true);
            if (lane < 24) eng_cp_async_cg_16(dst + 32 + lane, src + 32 + lane, true);
        };
        w7_issue(w7_sB0, W13_q);
        eng_cp_async_commit();

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            const int next_b = burst + 1;
            const int w7_pair = burst >> 1;
            const int w7_cur = w7_pair & 1;
            uint4* w7_buf = w7_cur ? w7_sB1 : w7_sB0;
            if ((burst & 1) == 0) {
                if (w7_pair + 1 < (N_BURSTS_W >> 1)) {
                    uint4* w7_nxt = w7_cur ? w7_sB0 : w7_sB1;
                    w7_issue(w7_nxt, W13_q + static_cast<int64_t>(w7_pair + 1) * 2 * BURST_U4);
                    eng_cp_async_commit();
                    eng_cp_async_wait<1>();
                } else {
                    eng_cp_async_wait<0>();
                }
                __syncwarp();
            }
            const uint32_t* mb = reinterpret_cast<const uint32_t*>(w7_buf + (burst & 1) * BURST_U4);
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();

            const __half2* sx_burst = &s_X[kwid][0][0];
            if constexpr (W4A) acc += w4_dot<BITS_X2>(mb + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            else acc += qtip_dot_row16_f32<BITS_X2>(mb + tile_half * WORDS_TILE, r_in_tile, sLUT, sx_burst);
            if constexpr (W4A) acc += w4_dot<BITS_X2>(mb + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            else acc += qtip_dot_row16_f32<BITS_X2>(mb + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + 8);
            __syncwarp();
        }
        s_red[kwid][lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
            const float rs = __half2float(W13_rs[rs_base + lane]);
            float val = (s_red[0][lane] + s_red[1][lane] +
                         s_red[2][lane] + s_red[3][lane]) * rs * X_sc[tok];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (eng_silu(val) * partner) : 0.0f;
            if (lane < 16) {
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = y;
                }
            }
            if (inter_amax) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) eng_atomic_max_pos_f32(&inter_amax[off_base], am);
            }
        }
        if (use_pdl) __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    // Tensor Core path (mma.m16n8k16, single-read M_TILE = 8, 16, or 24!)
    const __half2* X_had_w = X_had_h2 + kwid * 256;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        // WT-10: 8-token decode W13 tiles (M_TILE==8, M<=8) prefer L2-cache over evict-first streaming.
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1) || (WT10_S1_L2C && M_TILE <= 8);
        uint4* w7_sB0 = &s_B[kwid][0][0];
        uint4* w7_sB1 = &s_B[kwid][1][0];
        auto w7_issue = [&](uint4* dst, const uint4* src) {
            eng_cp_async_cg_16(dst + lane, src + lane, true);
            if (lane < 24) eng_cp_async_cg_16(dst + 32 + lane, src + 32 + lane, true);
        };
        w7_issue(w7_sB0, W13_q);
        eng_cp_async_commit();
        if (tid < nc) s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        const int cm = lane >> 2, c4 = lane & 3;
        const int dst_c4 = c4 ^ (cm >> 1);
        int tx[NG];
        uint4 pref_x[NG];
        #pragma unroll
        for(int g=0; g<NG; ++g) {
            const int mg=g*8+cm;
            tx[g] = mg<nc ? s_toks[mg] : 0;
            pref_x[g] = mg<nc ? reinterpret_cast<const uint4*>(X_had_w + tx[g]*1024)[c4]
                              : make_uint4(0,0,0,0);
        }
        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int next_b = burst + 1;
            const int w7_pair = burst >> 1;
            const int w7_cur = w7_pair & 1;
            uint4* w7_buf = w7_cur ? w7_sB1 : w7_sB0;
            if ((burst & 1) == 0) {
                if (w7_pair + 1 < (N_BURSTS_W >> 1)) {
                    uint4* w7_nxt = w7_cur ? w7_sB0 : w7_sB1;
                    w7_issue(w7_nxt, W13_q + static_cast<int64_t>(w7_pair + 1) * 2 * BURST_U4);
                    eng_cp_async_commit();
                    eng_cp_async_wait<1>();
                } else {
                    eng_cp_async_wait<0>();
                }
                __syncwarp();
            }
            const uint32_t* mb = reinterpret_cast<const uint32_t*>(w7_buf + (burst & 1) * BURST_U4);
            #pragma unroll
            for(int g=0; g<NG; ++g) {
                const int mg=g*8+cm;
                if(g==0 || nc>g*8) {
                    reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4]=pref_x[g];
                    if(next_b<N_BURSTS_W && mg<nc)
                        pref_x[g]=reinterpret_cast<const uint4*>(X_had_w + tx[g]*1024 + next_b*16)[c4];
                }
            }
            __syncwarp();

            // lk = 0 (first k16 half)
            
            {
                uint32_t a0, a1, a2, a3, b0, b1;
                w5_frag7(a0,a1,a2,a3,mb+(0)*WORDS_TILE,sLUT,lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                w5_frag7(a0,a1,a2,a3,mb+(1)*WORDS_TILE,sLUT,lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            

            // lk = 1 (second k16 half -> ZERO extra X load!)
            
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, b0, b1;
                w5_frag7(a0,a1,a2,a3,mb+(2)*WORDS_TILE,sLUT,lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                w5_frag7(a0,a1,a2,a3,mb+(3)*WORDS_TILE,sLUT,lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        // Epilogue: split-K reduce + per-row FP16 scale + fused SwiGLU + optional inter_amax!
        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_B[0][0][0]); // 4096 bytes fit for all tiles
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            int c = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (c < m_cnt) {
                const float rs_g = __half2float(W13_rs[rs_base + col]);
                const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                const float sc_t = X_sc[s_toks[m_off + c]];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = eng_silu(g) * u;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
                }
            }
            if (inter_amax) {
                float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < m_cnt && col == 0) eng_atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
            }
        };

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
}
template <int BITS_X2, int G_DOWN, int M_TILE, bool RS_PRE = false>
__global__ void __launch_bounds__(128, 5)
w5_k7_s2_k(
    const float* __restrict__ inter_in,       // [M * 8, I_r] float32 (unrotated SwiGLU outputs!)
    const uint4* __restrict__ W2_q,           // [256, 64, G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,         // [256, 2048] __half
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16,
    int I_r, int use_pdl,
    const float* __restrict__ inter_amax = nullptr,
    const __half2* __restrict__ inter_had_h2 = nullptr,
    const uint8_t* __restrict__ exp_hero_mask = nullptr, int w6_group = 0
) {
    // Safe static-weight + router-metadata PDL preload BEFORE cudaGridDependencySynchronize()!
    // Stage 1 ONLY writes inter_in & inter_amax; num_active/active_exps/exp_counts/exp_toks/W2_q/W2_rs/d_lut256 are invariant across Stage 1!
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] == 0) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) {
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
        #endif
        return;
    }
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;
    const float rs_pre = RS_PRE ? __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]) : 0.0f;

    constexpr int U4_PAIR = 2 * BITS_X2;               // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 2;                         // 2 k16-steps (K=32) -> 16/20/24/28 uint4s <= 32 (single LDG.128!)
    constexpr int BURST_U4 = BURST_K * U4_PAIR;        // 16, 20, 24, 28 uint4s (exact 64B DRAM sector multiples!)
    constexpr int WORDS_TILE = 4 * BITS_X2;            // 16, 20, 24, 28 uint32s
    constexpr int N_HAD64 = G_DOWN / 4;                // 8 (TP1), 4 (TP2)
    constexpr int HAD64_PER_KTILE = ((N_HAD64 % 2) == 0) ? 2 : 1;
    constexpr int N_KTILES = N_HAD64 / HAD64_PER_KTILE;
    constexpr int N_BURSTS_KT = HAD64_PER_KTILE * 2;   // 4 bursts per kt (2 per Had-64 block)
    constexpr int N_BURSTS_TOT = G_DOWN / BURST_K;     // 16 (TP1), 8 (TP2)
    constexpr int K_TILE_E = HAD64_PER_KTILE * 64;     // 128
    constexpr int K_TILE_H2 = K_TILE_E / 2 + 4;        // 68 (__half2, stride == 4 mod 32 -> 0 bank conflicts, 16B aligned!)

    W2_q += (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * U4_PAIR;

    static_assert(BITS_X2 == 7 && M_TILE <= 24);
    constexpr bool W4A = true;
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2]; // 2.18 / 4.35 / 6.53 KB
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ uint4 s_B[4][2][56];        // W7: s_W removed; 2 stages x 56 uint4 = 896 B/warp/stage

    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);
    else {
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;

    // Fast single-token warp-dot path (cnt == 1 -> cross-kt BURST_K=2 software-pipelined 1-LDG!)
    if (cnt == 1 && !(w6_group & 2)) {
        uint4* w7_sB0 = &s_B[wid][0][0];
        uint4* w7_sB1 = &s_B[wid][1][0];
        auto w7_issue = [&](uint4* dst, const uint4* src) {
            eng_cp_async_cg_16(dst + lane, src + lane, true);
            if (lane < 24) eng_cp_async_cg_16(dst + 32 + lane, src + 32 + lane, true);
        };
        w7_issue(w7_sB0, W2_q);
        eng_cp_async_commit();
        __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaGridDependencySynchronize();
        #endif
        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
        // Overflow-proof scaling: worst-case Had-64 <= 8 * 256 = 2048 -> 8 * 3.8 * 2048 < 65504!
        float sc;
        if (inter_amax) {
            sc = fmaxf(eng_ld_cg_f32(inter_amax + off_base) * (1.0f / 256.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_r; i += 128) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[wid] = am;
            __syncthreads();
            if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 256.0f), 1e-6f);
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (inter_had_h2) {
                if (tid < (K_TILE_E >> 3)) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        inter_had_h2 + static_cast<int64_t>(off_base) * (I_r >> 1) + kt * (K_TILE_E >> 1));
                    reinterpret_cast<uint4*>(s_I[0])[tid] = src[tid];
                }
            } else if (wid < HAD64_PER_KTILE) {
                const int hb = kt * HAD64_PER_KTILE + wid;
                float a = eng_ld_cg_f32(pin + hb * 64 + lane);
                float b = eng_ld_cg_f32(pin + hb * 64 + 32 + lane);
                qtip_had64_warp(a, b, lane);
                a *= inv; b *= inv;
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[0][wid * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[0][wid * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                const int w7_burst = kt * N_BURSTS_KT + b_loc;
                const int w7_pair = w7_burst >> 1;
                const int w7_cur = w7_pair & 1;
                uint4* w7_buf = w7_cur ? w7_sB1 : w7_sB0;
                if ((w7_burst & 1) == 0) {
                    if (w7_pair + 1 < (N_BURSTS_TOT >> 1)) {
                        uint4* w7_nxt = w7_cur ? w7_sB0 : w7_sB1;
                        w7_issue(w7_nxt, W2_q + static_cast<int64_t>(w7_pair + 1) * 2 * BURST_U4);
                        eng_cp_async_commit();
                        eng_cp_async_wait<1>();
                    } else {
                        eng_cp_async_wait<0>();
                    }
                    __syncwarp();
                }
                const uint32_t* mb = reinterpret_cast<const uint32_t*>(w7_buf + (w7_burst & 1) * BURST_U4);
                __syncwarp();
                const int k16_0 = b_loc * 2;
                if constexpr (W4A) acc += w4_dot<BITS_X2>(mb + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_I[0][k16_0 * 8]);
                else acc += qtip_dot_row16_f32<BITS_X2>(mb + tile_half * WORDS_TILE, r_in_tile, sLUT, &s_I[0][k16_0 * 8]);
                if constexpr (W4A) acc += w4_dot<BITS_X2>(mb + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_I[0][(k16_0 + 1) * 8]);
                else acc += qtip_dot_row16_f32<BITS_X2>(mb + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_I[0][(k16_0 + 1) * 8]);
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const int slt = eng_ld_cg_i32(exp_slots + off_base);
        float row_sc;
        if constexpr (RS_PRE) row_sc = rs_pre;
        else row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        const float wt = eng_ld_cg_f32(exp_wts + off_base) * row_sc * sc;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        if (use_pdl) __syncthreads();
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
        #endif
        return;
    }

    __syncthreads();

    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        // WT-10: decode-sized W2 tiles (M_TILE<=24) are ~0.45 MB/expert and read once per step;
        // L2-cache (ld.global.ca) beats evict-first streaming (ld.global.cs) on GB10 by 10-35% in the
        // cold-DRAM ring, while large prefill tiles keep the original streaming policy.
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1) || (WT10_S2_L2C && M_TILE <= 24);
        // Issue b_abs=0 weight burst + router metadata BEFORE PDL wait -> overlaps W2 DRAM fetch with Stage 1 tail!
        uint4* w7_sB0 = &s_B[wid][0][0];
        uint4* w7_sB1 = &s_B[wid][1][0];
        auto w7_issue = [&](uint4* dst, const uint4* src) {
            eng_cp_async_cg_16(dst + lane, src + lane, true);
            if (lane < 24) eng_cp_async_cg_16(dst + 32 + lane, src + 32 + lane, true);
        };
        w7_issue(w7_sB0, W2_q);
        eng_cp_async_commit();

        if (tid < nc) {
            s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_pdl && c0 == c0_start) cudaGridDependencySynchronize();
        #endif
        if (inter_amax) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc) ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(eng_ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (inter_had_h2) {
                for (int c = wid; c < nc; c += 4) {
                    if (lane < 16) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            inter_had_h2 + static_cast<int64_t>(off_base + c0 + c) * (I_r >> 1) + kt * (K_TILE_E >> 1));
                        reinterpret_cast<uint4*>(s_I[c])[lane] = src[lane];
                    }
                }
            } else {
                for (int c = wid; c < nc; c += 4) {
                    const float inv = 1.0f / s_Isc[c];
                    const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                    #pragma unroll 1
                    for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                        float a = eng_ld_cg_f32(pin + hb * 64 + lane);
                        float b = eng_ld_cg_f32(pin + hb * 64 + 32 + lane);
                        qtip_had64_warp(a, b, lane);
                        a *= inv; b *= inv;
                        float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                        float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                        if ((lane & 1) == 0) {
                            s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                            s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                        }
                    }
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                const int w7_burst = kt * N_BURSTS_KT + b_loc;
                const int w7_pair = w7_burst >> 1;
                const int w7_cur = w7_pair & 1;
                uint4* w7_buf = w7_cur ? w7_sB1 : w7_sB0;
                if ((w7_burst & 1) == 0) {
                    if (w7_pair + 1 < (N_BURSTS_TOT >> 1)) {
                        uint4* w7_nxt = w7_cur ? w7_sB0 : w7_sB1;
                        w7_issue(w7_nxt, W2_q + static_cast<int64_t>(w7_pair + 1) * 2 * BURST_U4);
                        eng_cp_async_commit();
                        eng_cp_async_wait<1>();
                    } else {
                        eng_cp_async_wait<0>();
                    }
                    __syncwarp();
                }
                const uint32_t* mb = reinterpret_cast<const uint32_t*>(w7_buf + (w7_burst & 1) * BURST_U4);
                __syncwarp();

                // lk = 0 (first k16 half)
                
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    w5_frag7(a0,a1,a2,a3,mb+(0)*WORDS_TILE,sLUT,lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    w5_frag7(a0,a1,a2,a3,mb+(1)*WORDS_TILE,sLUT,lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                

                // lk = 1 (second k16 half)
                
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    w5_frag7(a0,a1,a2,a3,mb+(2)*WORDS_TILE,sLUT,lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    w5_frag7(a0,a1,a2,a3,mb+(3)*WORDS_TILE,sLUT,lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        // Epilogue: write out with per-row FP16 scale folded into routing weight!
        __syncthreads(); // W7: all warps are done with s_B before it becomes the epilogue scratch
        float* s_out = reinterpret_cast<float*>(&s_B[0][0][0]) + wid * 256;
        const int gid = lane >> 2, t4 = lane & 3;
        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            float row_sc;
            if constexpr (RS_PRE) row_sc = rs_pre;
            else row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
}
// W7-DEC-STEP-v1
// V5.8.7-SMB Flattened 4-Warp-N-Split M_TILE=64 QTIP Prefill Engine (M >= 128)
//   - Zero-waste flattened {aidx, c0} tile worklist eliminates Zipf hot-expert tail waves!
//   - 4 warps split N (128 gate+up cols/CTA) and cooperatively load 1 shared s_X[64][68]
//     (4x fewer global X gathers, 2x fewer HYB-2048 LUT decodes, 0 cross-warp reductions!)
// ============================================================================
#ifndef Q4_MOE_PF_TILE_DEFINED
#define Q4_MOE_PF_TILE_DEFINED
struct MoePfTile {
    int32_t aidx;
    int32_t c0;
};
#endif

template <int M_TILE = 64>
__global__ void moe_build_pf_tiles_k(
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_counts,
    MoePfTile* __restrict__ out_tiles,
    int max_tiles
) {
    const int tid = threadIdx.x; // 0..255
    const int na = *num_active;
    int nt = 0;
    if (tid < na) {
        const int e = active_exps[tid];
        const int cnt = exp_counts[e];
        nt = (cnt + M_TILE - 1) / M_TILE;
    }
    __shared__ int s_off[257];
    s_off[tid] = nt;
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int i = 0; i < 256; ++i) {
            int v = s_off[i];
            s_off[i] = sum;
            sum += v;
        }
        s_off[256] = sum;
    }
    __syncthreads();
    const int base = s_off[tid];
    for (int t = 0; t < nt; ++t) {
        if (base + t < max_tiles) {
            out_tiles[base + t] = MoePfTile{tid, t * M_TILE};
        }
    }
    const int tot = s_off[256];
    for (int idx = tot + tid; idx < max_tiles; idx += 256) {
        out_tiles[idx] = MoePfTile{-1, 0};
    }
}

template <int W22_TAG, bool OUT_BF16 = true>
__global__ void __launch_bounds__(128, 3)
moe_qtip_stage1_pf64_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [256, n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [256, n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT
    const MoePfTile* __restrict__ pf_tiles,   // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    int I_r, int n_blks,
    __half2* __restrict__ inter_had_out = nullptr // V5.9-SMB: Fused In-SMEM Had-64 -> writes moe_inter_had_h2 directly!
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = 32;     // 32 * 64 = 2048 (cp.async double-buffered K=64 tiles!)
    constexpr int N_BURSTS_KT = 2;   // 2 * 32 = 64
    constexpr int N_BURSTS_TOT = 64; // 64 * 32 = 2048
    constexpr int K_TILE_H2 = 36;    // 32 __half2 + 4 pad -> 0 bank conflicts (18.4 KB double-buffered <= 30.5 KB total -> 3 CTAs/SM!)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool valid_n = (n_blk < n_blks);
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_X[2][M_TILE][K_TILE_H2];
    __shared__ float s_Xsc[M_TILE];
    __shared__ int   s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    for (int idx = tid; idx < 256; idx += 128) {
        const uint32_t lv = d_lut256[idx];
        reinterpret_cast<uint4*>(sLUT4)[idx] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < M_TILE) {
        const int tok = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c0 + tid) : 0;
        s_toks[tid] = tok;
        s_Xsc[tid]  = (tid < nc) ? X_sc[tok] : 0.0f;
    }

    per_expert_qtip::dispatch<W22_TAG>(W13_q, e, n_blks*256, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + ((valid_n ? n_blk : 0)) * 128 * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (valid_n && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(w_ptr + lane);
    }
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3; // 0..15
    const int u_col = tid & 7;  // 0..7 (8 uint4s = 32 __half2 = 64 elems!)
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_X = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c = s * 16 + r_grp;
            if (c < pad_c) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    X_had_h2 + static_cast<int64_t>(s_toks[c]) * 1024 + kt_idx * 32);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_X(cur_s ^ 1, kt + 1);
        }

        if (valid_n) {
            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                    pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                __syncwarp();

                auto run_sub16 = [&](int w_off, int i_col) {
                    qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    if (nc == M_TILE) {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    } else {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            if (g == 0 || nc > g * 8) {
                                eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                                eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                                eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                            }
                        }
                    }
                    __syncwarp();
                };

                run_sub16(0, b_loc * 16 + i_half_off);
                run_sub16(2, b_loc * 16 + i_half_off + 8);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    float (*s_h64)[65] = reinterpret_cast<float (*)[65]>(&s_X[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int col = lane & 15, sub = lane >> 4;
    const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + (valid_n ? n_blk : 0)) * 32;
    const float rs_g = valid_n ? __half2float(W13_rs[rs_base + col])      : 0.0f;
    const float rs_u = valid_n ? __half2float(W13_rs[rs_base + 16 + col]) : 0.0f;
    const int half_ir = I_r >> 1;

    if (inter_had_out != nullptr) {
        __syncthreads();
        auto flush_8_had64 = [&](int m_off, int m_cnt,
                                 float r0_0, float r0_1, float r0_2, float r0_3,
                                 float r1_0, float r1_1, float r1_2, float r1_3) {
            if (valid_n) {
                __syncwarp();
                s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
                s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
                s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
                s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
                __syncwarp();
                for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                    const int c = c_base + sub;
                    if (c < m_cnt) {
                        const float sc_t = s_Xsc[m_off + c];
                        const float gv = s_out[c * 32 + col]      * rs_g * sc_t;
                        const float uv = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                        s_h64[c][wid * 16 + col] = eng_silu(gv) * uv;
                    }
                }
            } else {
                for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                    const int c = c_base + sub;
                    if (c < m_cnt) s_h64[c][wid * 16 + col] = 0.0f;
                }
            }
            __syncthreads();
            for (int c = wid; c < m_cnt; c += 4) {
                float a = s_h64[c][lane];
                float b = s_h64[c][32 + lane];
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65500.0f), 65500.0f);
                b = fminf(fmaxf(b, -65500.0f), 65500.0f);
                const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    __half2* dst = inter_had_out + static_cast<int64_t>(off_base + c0 + m_off + c) * half_ir + static_cast<int64_t>(blockIdx.x) * 32;
                    dst[lane >> 1]      = __floats2half2_rn(a, ap);
                    dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8_had64(g * 8, min(8, nc - g * 8),
                              acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                              acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        return;
    }

    if (!valid_n) return;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        for (int c_base = 0; c_base < m_cnt; c_base += 2) {
            const int c = c_base + sub;
            if (c < m_cnt) {
                const float sc_t = s_Xsc[m_off + c];
                const float g = s_out[c * 32 + col]      * rs_g * sc_t;
                const float u = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                const float y = eng_silu(g) * u;
                const int64_t dst_idx = static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[dst_idx] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[dst_idx] = y;
                }
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}


template <int W22_TAG, int G_DOWN, bool DIRECT_ATOMIC_Y = false>
__global__ void __launch_bounds__(128, 3)
moe_qtip_stage2_pf64_tc_k(
    const __half2* __restrict__ inter_had_h2, // [M * 8, I_r / 2] pre-rotated Had-64
    const float* __restrict__ inter_amax,     // [M * 8]
    const uint4* __restrict__ W2_q,           // [256, 64, G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,         // [256, 2048] __half
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,     // slot_out_bf16 [M*8, 2048] OR y_buf [M, 2048] when DIRECT_ATOMIC_Y!
    int I_r
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = G_DOWN / 4;         // 8 (TP1: 8 * 64 = 512), 4 (TP2)
    constexpr int N_BURSTS_KT = 2;               // 2 bursts of K=32 = 64 K
    constexpr int N_BURSTS_TOT = G_DOWN / 2;     // 16 (TP1), 8 (TP2)
    constexpr int K_TILE_H2 = 36;                // 32 __half2 + 4 pad (18.4 KB double-buffered <= 31 KB total -> 3 CTAs/SM!)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const int h = h_blk * 32 + lane;
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[2][M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int   s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    for (int idx = tid; idx < 256; idx += 128) {
        const uint32_t lv = d_lut256[idx];
        reinterpret_cast<uint4*>(sLUT4)[idx] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < M_TILE) {
        if (tid < nc) {
            s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
            s_Isc[tid]   = inter_amax ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
        } else {
            s_toks[tid] = 0; s_slots[tid] = 0; s_wts[tid] = 0.0f; s_Isc[tid] = 1.0f;
        }
    }

    per_expert_qtip::dispatch<W22_TAG>(W2_q, e, G_DOWN*128, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + (h_blk) * G_DOWN * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (lane < BURST_U4) pref_q = eng_ld_cs_u4(w_ptr + lane);
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3; // 0..15
    const int u_col = tid & 7;  // 0..7
    const int half_ir = I_r >> 1;
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_I = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c = s * 16 + r_grp;
            if (c < pad_c) {
                const int safe_row = off_base + c0 + ((c < nc) ? c : 0);
                const uint4* src = reinterpret_cast<const uint4*>(
                    inter_had_h2 + static_cast<int64_t>(safe_row) * half_ir + kt_idx * 32);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_I(cur_s ^ 1, kt + 1);
        }

        const int b_base = kt * N_BURSTS_KT;
        #pragma unroll 1
        for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
            if (lane < BURST_U4) s_B[wid][lane] = pref_q;
            const int next_b = b_base + b_loc + 1;
            if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
            }
            __syncwarp();

            auto run_sub16 = [&](int w_off, int i_col) {
                qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                if (nc == M_TILE) {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            };

            run_sub16(0, b_loc * 16 + i_half_off);
            run_sub16(2, b_loc * 16 + i_half_off + 8);
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int pair_col = (lane & 15) << 1;
    const int c_sub = lane >> 4;
    const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
    const float2 rs_f2 = __half22float2(*reinterpret_cast<const __half2*>(
        W2_rs + static_cast<int64_t>(e) * 2048 + h_blk * 32 + pair_col));
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if constexpr (DIRECT_ATOMIC_Y) {
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + c_sub;
                if (c < m_cnt) {
                    const int tok = s_toks[m_off + c];
                    const float ws = s_wts[m_off + c] * s_Isc[m_off + c];
                    const float2 o2 = *reinterpret_cast<const float2*>(&s_out[c * 32 + pair_col]);
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                  out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                              __floats2bfloat162_rn(o2.x * (ws * rs_f2.x), o2.y * (ws * rs_f2.y)));
                }
            }
        } else {
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}


// ============================================================================
// V5.9-SMB Wave-6: Unified 4-Warp N-Split M_TILE=128 QTIP HYB-2048 Blackwell TC MoE Kernels!
//   - Keeps gridDim.x = 8 (S1) & 16 (S2) IDENTICAL to PF64 (zero extra X_had_h2 / inter_had_h2 gathers!)
//   - Cuts W13_q & W2_q DRAM reads + HYB-2048 LUT bit-unpack ALU by ~1.65x-2.0x vs PF64!
//   - K_TILE = 32 cp.async double-buffered s_X[2][128][20] (20.0 KB -> 31.5 KB total SMEM, 2 CTAs/SM, STACK:0!)
//   - Fused in-SMEM Had-64 epilogue in S1 + All-32-Lane Dual-Token atomicAdd(__nv_bfloat162*) in S2!
// ============================================================================
template <int W22_TAG, bool OUT_BF16 = true>
__global__ void __launch_bounds__(128, 2)
moe_qtip_stage1_pf128_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [256, n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [256, n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT
    const MoePfTile* __restrict__ pf_tiles,   // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,
    int I_r, int n_blks,
    __half2* __restrict__ inter_had_out = nullptr
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 128;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = 64;     // 64 * 32 = 2048 (cp.async double-buffered K=32 tiles!)
    constexpr int K_TILE_H2 = 20;    // 16 __half2 + 4 pad -> 0 bank conflicts (20.0 KB double-buffered!)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool valid_n = (n_blk < n_blks);
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_X[2][M_TILE][K_TILE_H2];
    __shared__ float s_Xsc[M_TILE];
    __shared__ int   s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    for (int idx = tid; idx < 256; idx += 128) {
        const uint32_t lv = d_lut256[idx];
        reinterpret_cast<uint4*>(sLUT4)[idx] = make_uint4(lv, lv, lv, lv);
    }
    {
        const int tok = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c0 + tid) : 0;
        s_toks[tid] = tok;
        s_Xsc[tid]  = (tid < nc) ? X_sc[tok] : 0.0f;
    }

    per_expert_qtip::dispatch<W22_TAG>(W13_q, e, n_blks*256, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + ((valid_n ? n_blk : 0)) * 128 * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (valid_n && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(w_ptr + lane);
    }
    __syncthreads();

    constexpr int NG = M_TILE / 8; // 16 * 8 = 128 tokens!
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 2; // 0..31 (32 rows per cp.async step!)
    const int u_col = tid & 3;  // 0..3  (4 uint4s = 16 __half2 = 32 elems!)
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_X = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    X_had_h2 + static_cast<int64_t>(s_toks[c]) * 1024 + kt_idx * 16);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_X(cur_s ^ 1, kt + 1);
        }

        if (valid_n) {
            if (lane < BURST_U4) s_B[wid][lane] = pref_q;
            if (kt + 1 < N_KTILES && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(kt + 1) * BURST_U4 + lane);
            }
            __syncwarp();

            auto run_sub16 = [&](int w_off, int i_col) {
                qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                if (nc == M_TILE) {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            };

            run_sub16(0, i_half_off);
            run_sub16(2, 8 + i_half_off);
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    float (*s_h64)[65] = reinterpret_cast<float (*)[65]>(&s_X[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int col = lane & 15, sub = lane >> 4;
    const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + (valid_n ? n_blk : 0)) * 32;
    const float rs_g = valid_n ? __half2float(W13_rs[rs_base + col])      : 0.0f;
    const float rs_u = valid_n ? __half2float(W13_rs[rs_base + 16 + col]) : 0.0f;
    const int half_ir = I_r >> 1;

    if (inter_had_out != nullptr) {
        __syncthreads();
        auto flush_8_had64 = [&](int m_off, int m_cnt,
                                 float r0_0, float r0_1, float r0_2, float r0_3,
                                 float r1_0, float r1_1, float r1_2, float r1_3) {
            if (valid_n) {
                __syncwarp();
                s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
                s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
                s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
                s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
                __syncwarp();
                for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                    const int c = c_base + sub;
                    if (c < m_cnt) {
                        const float sc_t = s_Xsc[m_off + c];
                        const float gv = s_out[c * 32 + col]      * rs_g * sc_t;
                        const float uv = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                        s_h64[c][wid * 16 + col] = eng_silu(gv) * uv;
                    }
                }
            } else {
                for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                    const int c = c_base + sub;
                    if (c < m_cnt) s_h64[c][wid * 16 + col] = 0.0f;
                }
            }
            __syncthreads();
            for (int c = wid; c < m_cnt; c += 4) {
                float a = s_h64[c][lane];
                float b = s_h64[c][32 + lane];
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65500.0f), 65500.0f);
                b = fminf(fmaxf(b, -65500.0f), 65500.0f);
                const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    __half2* dst = inter_had_out + static_cast<int64_t>(off_base + c0 + m_off + c) * half_ir + static_cast<int64_t>(blockIdx.x) * 32;
                    dst[lane >> 1]        = __floats2half2_rn(a, ap);
                    dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8_had64(g * 8, min(8, nc - g * 8),
                              acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                              acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        return;
    }

    if (!valid_n) return;
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        for (int c_base = 0; c_base < m_cnt; c_base += 2) {
            const int c = c_base + sub;
            if (c < m_cnt) {
                const float sc_t = s_Xsc[m_off + c];
                const float gv = s_out[c * 32 + col]      * rs_g * sc_t;
                const float uv = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                const float y  = eng_silu(gv) * uv;
                const int64_t dst_idx = static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__half*>(inter_out)[dst_idx] = __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
                } else {
                    inter_out[dst_idx] = y;
                }
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}


template <int W22_TAG, int G_DOWN, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(128, 2)
moe_qtip_stage2_pf128_tc_k(
    const __half2* __restrict__ inter_had_h2, // [M * 8, I_r / 2] pre-rotated Had-64
    const float* __restrict__ inter_amax,     // [M * 8] (nullable -> 1.0f when fused_had64_s1!)
    const uint4* __restrict__ W2_q,           // [256, 64, G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,         // [256, 2048] __half
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 128;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = G_DOWN / 2;         // 16 (TP1: 16 * 32 = 512), 8 (TP2)
    constexpr int K_TILE_H2 = 20;                // 16 __half2 + 4 pad (20.0 KB double-buffered!)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const int h = h_blk * 32 + lane;
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[2][M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int   s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    for (int idx = tid; idx < 256; idx += 128) {
        const uint32_t lv = d_lut256[idx];
        reinterpret_cast<uint4*>(sLUT4)[idx] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < nc) {
        s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
        s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
        s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        s_Isc[tid]   = inter_amax ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
    } else {
        s_toks[tid] = 0; s_slots[tid] = 0; s_wts[tid] = 0.0f; s_Isc[tid] = 1.0f;
    }

    per_expert_qtip::dispatch<W22_TAG>(W2_q, e, G_DOWN*128, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + (h_blk) * G_DOWN * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (lane < BURST_U4) pref_q = eng_ld_cs_u4(w_ptr + lane);
    __syncthreads();

    constexpr int NG = M_TILE / 8; // 16 * 8 = 128 tokens!
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 2; // 0..31
    const int u_col = tid & 3;  // 0..3
    const int half_ir = I_r >> 1;
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_I = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const int safe_row = off_base + c0 + ((c < nc) ? c : 0);
                const uint4* src = reinterpret_cast<const uint4*>(
                    inter_had_h2 + static_cast<int64_t>(safe_row) * half_ir + kt_idx * 16);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_I(cur_s ^ 1, kt + 1);
        }

        if (lane < BURST_U4) s_B[wid][lane] = pref_q;
        if (kt + 1 < N_KTILES && lane < BURST_U4) {
            pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(kt + 1) * BURST_U4 + lane);
        }
        __syncwarp();

        auto run_sub16 = [&](int w_off, int i_col) {
            qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
            __syncwarp();
            uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
            if (nc == M_TILE) {
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                    eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        };

        run_sub16(0, i_half_off);
        run_sub16(2, 8 + i_half_off);
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int pair_col = (lane & 15) << 1;
    const int c_sub = lane >> 4;
    const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
    const float2 rs_f2 = __half22float2(*reinterpret_cast<const __half2*>(
        W2_rs + static_cast<int64_t>(e) * 2048 + h_blk * 32 + pair_col));
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if constexpr (DIRECT_ATOMIC_Y) {
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + c_sub;
                if (c < m_cnt) {
                    const int tok = s_toks[m_off + c];
                    const float ws = s_wts[m_off + c] * s_Isc[m_off + c];
                    const float2 o2 = *reinterpret_cast<const float2*>(&s_out[c * 32 + pair_col]);
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                  out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                              __floats2bfloat162_rn(o2.x * (ws * rs_f2.x), o2.y * (ws * rs_f2.y)));
                }
            }
        } else {
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}

// ============================================================================
// V5.9-SMB Wave-6B: 8-Warp (Block=256) N-Split M_TILE=64 K_TILE=64 QTIP Prefill Kernels!
//   - gridDim.x = 4 (S1) & 8 (S2) -> CUTS ALL 64.4 GB of scattered X_had_h2 & inter_had_h2 gathers IN HALF!
//   - Full 128-byte LPDDR5X cache-line K_TILE=64 cp.async loads (only 2 cp.async instructions/thread!)
//   - 34.0 KB SMEM -> 2 CTAs/SM = 512 threads = 16 active warps/SM (+33% higher warp occupancy than 4-warp PF64!)
// ============================================================================
template <int W22_TAG>
__global__ void __launch_bounds__(256, W22_TAG == 8 ? 1 : 2)
moe_qtip_stage1_pf64_8w_tc_k(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q,
    const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    __half2* __restrict__ inter_had_out,
    int I_r, int n_blks
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = 32;     // 32 * 64 = 2048
    constexpr int N_BURSTS_KT = 2;   // 2 * 32 = 64
    constexpr int N_BURSTS_TOT = 64; // 64 * 32 = 2048
    constexpr int K_TILE_H2 = 36;    // 32 __half2 + 4 pad (18.4 KB double-buffered!)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const bool valid_n = (n_blk < n_blks);
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_X[2][M_TILE][K_TILE_H2];
    __shared__ float s_Xsc[M_TILE];
    __shared__ int   s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[8][32][8];
    __shared__ uint4 s_B[8][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    {
        const uint32_t lv = d_lut256[tid];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < M_TILE) {
        const int tok = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c0 + tid) : 0;
        s_toks[tid] = tok;
        s_Xsc[tid]  = (tid < nc) ? X_sc[tok] : 0.0f;
    }

    per_expert_qtip::dispatch<W22_TAG>(W13_q, e, n_blks*256, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + ((valid_n ? n_blk : 0)) * 128 * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (valid_n && lane < BURST_U4) {
        pref_q = eng_ld_cs_u4(w_ptr + lane);
    }
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3; // 0..31 (32 rows per cp.async step across 256 threads!)
    const int u_col = tid & 7;  // 0..7  (8 uint4s = 128-byte full cache line!)
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_X = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    X_had_h2 + static_cast<int64_t>(s_toks[c]) * 1024 + kt_idx * 32);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_X(cur_s ^ 1, kt + 1);
        }

        if (valid_n) {
            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                    pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                __syncwarp();

                auto run_sub16 = [&](int w_off, int i_col) {
                    qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    if (nc == M_TILE) {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    } else {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            if (g == 0 || nc > g * 8) {
                                eng_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                                eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                                eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                            }
                        }
                    }
                    __syncwarp();
                };

                run_sub16(0, b_loc * 16 + i_half_off);
                run_sub16(2, b_loc * 16 + i_half_off + 8);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    float (*s_h64)[2][65] = reinterpret_cast<float (*)[2][65]>(&s_X[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int col = lane & 15, sub = lane >> 4;
    const int hb_loc = wid >> 2; // 0..1 (2 Had-64 blocks per CTA!)
    const int w_loc  = wid & 3;  // 0..3
    const int hb_glb = static_cast<int>(blockIdx.x) * 2 + hb_loc;
    const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + (valid_n ? n_blk : 0)) * 32;
    const float rs_g = valid_n ? __half2float(W13_rs[rs_base + col])      : 0.0f;
    const float rs_u = valid_n ? __half2float(W13_rs[rs_base + 16 + col]) : 0.0f;
    const int half_ir = I_r >> 1;

    __syncthreads();
    auto flush_8_had64 = [&](int m_off, int m_cnt,
                             float r0_0, float r0_1, float r0_2, float r0_3,
                             float r1_0, float r1_1, float r1_2, float r1_3) {
        if (valid_n) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + sub;
                if (c < m_cnt) {
                    const float sc_t = s_Xsc[m_off + c];
                    const float gv = s_out[c * 32 + col]      * rs_g * sc_t;
                    const float uv = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                    s_h64[c][hb_loc][w_loc * 16 + col] = eng_silu(gv) * uv;
                }
            }
        } else {
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + sub;
                if (c < m_cnt) s_h64[c][hb_loc][w_loc * 16 + col] = 0.0f;
            }
        }
        __syncthreads();
        if (hb_glb * 64 < I_r) {
            for (int c = w_loc; c < m_cnt; c += 4) {
                float a = s_h64[c][hb_loc][lane];
                float b = s_h64[c][hb_loc][32 + lane];
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65500.0f), 65500.0f);
                b = fminf(fmaxf(b, -65500.0f), 65500.0f);
                const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    __half2* dst = inter_had_out + static_cast<int64_t>(off_base + c0 + m_off + c) * half_ir + hb_glb * 32;
                    dst[lane >> 1]        = __floats2half2_rn(a, ap);
                    dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
        }
        __syncthreads();
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8_had64(g * 8, min(8, nc - g * 8),
                          acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                          acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}

template <int W22_TAG, int G_DOWN, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
moe_qtip_stage2_pf64_8w_tc_k(
    const __half2* __restrict__ inter_had_h2,
    const float* __restrict__ inter_amax,
    const uint4* __restrict__ W2_q,
    const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int BURST_K = 2;
    constexpr int N_KTILES = G_DOWN / 4;         // 8 (TP1), 4 (TP2)
    constexpr int N_BURSTS_KT = 2;
    constexpr int N_BURSTS_TOT = G_DOWN / 2;
    constexpr int K_TILE_H2 = 36;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int h = h_blk * 32 + lane;
    const int e = eng_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[2][M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int   s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[8][32][8];
    __shared__ uint4 s_B[8][4 * (W22_TAG == 8 ? 7 : W22_TAG)];

    {
        const uint32_t lv = d_lut256[tid];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < M_TILE) {
        if (tid < nc) {
            s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
            s_Isc[tid]   = inter_amax ? fmaxf(eng_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
        } else {
            s_toks[tid] = 0; s_slots[tid] = 0; s_wts[tid] = 0.0f; s_Isc[tid] = 1.0f;
        }
    }

    per_expert_qtip::dispatch<W22_TAG>(W2_q, e, G_DOWN*128, [&](auto w22_tag, const uint4* w22_q) {
    constexpr int BITS_X2 = decltype(w22_tag)::value;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const uint4* w_ptr = w22_q + (h_blk) * G_DOWN * U4_PAIR;
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (lane < BURST_U4) pref_q = eng_ld_cs_u4(w_ptr + lane);
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3; // 0..31
    const int u_col = tid & 7;  // 0..7
    const int half_ir = I_r >> 1;
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_I = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const int safe_row = off_base + c0 + ((c < nc) ? c : 0);
                const uint4* src = reinterpret_cast<const uint4*>(
                    inter_had_h2 + static_cast<int64_t>(safe_row) * half_ir + kt_idx * 32);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_I(cur_s ^ 1, kt + 1);
        }

        const int b_base = kt * N_BURSTS_KT;
        #pragma unroll 1
        for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
            if (lane < BURST_U4) s_B[wid][lane] = pref_q;
            const int next_b = b_base + b_loc + 1;
            if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                pref_q = eng_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
            }
            __syncwarp();

            auto run_sub16 = [&](int w_off, int i_col) {
                qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (w_off + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                eng_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                if (nc == M_TILE) {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                        eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            eng_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                            eng_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            eng_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            };

            run_sub16(0, b_loc * 16 + i_half_off);
            run_sub16(2, b_loc * 16 + i_half_off + 8);
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    const int pair_col = (lane & 15) << 1;
    const int c_sub = lane >> 4;
    const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
    const float2 rs_f2 = __half22float2(*reinterpret_cast<const __half2*>(
        W2_rs + static_cast<int64_t>(e) * 2048 + h_blk * 32 + pair_col));
    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if constexpr (DIRECT_ATOMIC_Y) {
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + c_sub;
                if (c < m_cnt) {
                    const int tok = s_toks[m_off + c];
                    const float ws = s_wts[m_off + c] * s_Isc[m_off + c];
                    const float2 o2 = *reinterpret_cast<const float2*>(&s_out[c * 32 + pair_col]);
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                  out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                              __floats2bfloat162_rn(o2.x * (ws * rs_f2.x), o2.y * (ws * rs_f2.y)));
                }
            }
        } else {
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        }
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
    });
}

// Phase 14D-5: QTIP HYB-2048 Shared Expert Stage 1 (Reuses x_had_h2 directly -> ZERO prescale_bf16_to_h2!)
// Handles M=1 fast warp-dot, M=2..24 single-read TC, and arbitrary prefill M<=512 (chunked M_TILE)!
template <int BITS_X2, int M_TILE>
__global__ void __launch_bounds__(128, (M_TILE == 24 ? 6 : 10))
shared_qtip_stage1_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    float* __restrict__ sh_inter,             // [M, I_r] float32 SwiGLU output
    float* __restrict__ sh_blk_amax,          // [M, 32] per-block max abs (nullable for prefill!)
    int M, int I_r
) {
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 4;                     // 4 k16-steps (K=64 = 1 Had-64 block)
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 32, 40, 48, 56 uint4s per warp burst
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s per 16x16 tile

    const int64_t q_base = static_cast<int64_t>(n_blk) * 128 * U4_PAIR;
    const int64_t rs_base = static_cast<int64_t>(n_blk) * 32;

    __shared__ uint32_t sLUT[256];                 // 1.0 KB HYB-2048 LUT
    __shared__ __half2 s_W[4][32][8];              // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ __half2 s_X[4][M_TILE][8];          // 1.0 / 2.0 / 3.0 KB XOR-swizzled
    __shared__ uint4 s_B[4][BURST_U4];             // 2.0 / 2.5 / 3.0 / 3.5 KB coalesced burst staging

    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    if (M == 1) {
        const __half2* px = X_had_h2;
        float acc = 0.0f;
        #pragma unroll 1
        for (int burst = 0; burst < 8; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            const uint4* qptr = W13_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            reinterpret_cast<__half2*>(&s_X[kwid][0][0])[lane] = px[k0 * 8 + lane];
            __syncwarp();
            const __half2* sx_burst = &s_X[kwid][0][0];
            #pragma unroll 1
            for (int lk = 0; lk < BURST_K; ++lk) {
                acc += qtip_dot_row16_f32<BITS_X2>(
                    my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + lk * 8
                );
            }
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const float rs = __half2float(W13_rs[rs_base + lane]);
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                         s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * X_sc[0];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (eng_silu(val) * partner) : 0.0f;
            if (lane < 16) sh_inter[n_blk * 16 + lane] = y;
            if (sh_blk_amax) {
                float am = (lane < 16) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) sh_blk_amax[n_blk] = am;
            }
        }
        return;
    }

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    for (int m0 = 0; m0 < M; m0 += M_TILE) {
        const int nc = min(M_TILE, M - m0);
        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

        #pragma unroll 1
        for (int burst = 0; burst < 8; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            const uint4* qptr = W13_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();

            #pragma unroll 1
            for (int lk = 0; lk < BURST_K; ++lk) {
                const int k_abs = k0 + lk;
                if constexpr (M_TILE == 8) {
                    if (lane < 16) {
                        int m = lane >> 1, c2 = lane & 1;
                        int dst_c2 = c2 ^ ((m >> 2) & 1);
                        uint4 xv = (m < nc)
                            ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m) * 1024 + k_abs * 8)[c2]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                    }
                } else {
                    int m = lane >> 1, c2 = lane & 1;
                    int dst_c2 = c2 ^ ((m >> 2) & 1);
                    uint4 xv = (m < nc)
                        ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m) * 1024 + k_abs * 8)[c2]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                    if constexpr (M_TILE == 24) {
                        if (nc > 16 && lane < 16) {
                            int m2 = 16 + (lane >> 1);
                            int dst2 = c2 ^ ((m2 >> 2) & 1);
                            uint4 xv2 = (m2 < nc)
                                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m2) * 1024 + k_abs * 8)[c2]
                                : make_uint4(0, 0, 0, 0);
                            reinterpret_cast<uint4*>(s_X[kwid][m2])[dst2] = xv2;
                        }
                    }
                }
                qtip_store_row16_sW<BITS_X2>(
                    my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane
                );
                __syncwarp();

                uint32_t a0, a1, a2, a3, b0, b1;
                uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u;
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
            }
            __syncwarp();
        }

        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            int c = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (c < m_cnt) {
                const float rs_g = __half2float(W13_rs[rs_base + col]);
                const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                const float sc_t = X_sc[m0 + m_off + c];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = eng_silu(g) * u;
                sh_inter[static_cast<int64_t>(m0 + m_off + c) * I_r + n_blk * 16 + col] = y;
            }
            if (sh_blk_amax) {
                float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < m_cnt && col == 0) sh_blk_amax[(m0 + m_off + c) * 32 + n_blk] = am;
            }
        };

        flush_8(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) {
            if (nc > 8) flush_8(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
        if constexpr (M_TILE >= 24) {
            if (nc > 16) flush_8(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
        if (m0 + M_TILE < M) __syncthreads();
    }
}

// RC18 uses both rank planes directly. Only ranks 0..3 of the second
// plane are populated. Accumulate the gated shared term, then ranks 0..11,
// each in FP32. No intermediate BF16 pair folds or cross-token writes.
__device__ __forceinline__ __nv_bfloat16 rc18_sum12(
        float acc, const __nv_bfloat16* slot, int M) {
    #pragma unroll
    for (int r=0;r<8;++r) acc=__fadd_rn(acc,__bfloat162float(slot[r*2048]));
    slot += M*8*2048;
    #pragma unroll
    for (int r=0;r<4;++r) acc=__fadd_rn(acc,__bfloat162float(slot[r*2048]));
    return __float2bfloat16_rn(acc);
}

template<typename T>
__global__ void rc18_combine12_k(
        const T* __restrict__ shared_y, const float* __restrict__ gate,
        const __nv_bfloat16* __restrict__ slots, __nv_bfloat16* __restrict__ y, int M) {
    const int m=blockIdx.y, h=blockIdx.x*256+threadIdx.x;
    const float acc=__fmul_rn(float(shared_y[m*2048+h]),gate[m]);
    y[m*2048+h]=rc18_sum12(acc,slots+m*8*2048+h,M);
}

// Phase 14D-5: QTIP HYB-2048 Shared Expert Stage 2 + Fused 8-Slot MoE Combine (64 CTAs x 4-Warp Split-K!)
// 100% coalesced Had-64 on sh_inter + 4-warp zero-barrier K-split -> single-read M<=24 & chunked prefill M<=512!
template <int BITS_X2, int G_DOWN, int M_TILE>
__global__ void __launch_bounds__(128, (M_TILE == 8 ? 6 : (M_TILE == 16 ? 5 : 4)))
shared_qtip_down_combine_tc_k(
    const float* __restrict__ sh_inter,        // [M, I_r] float32 SwiGLU outputs
    const float* __restrict__ sh_blk_amax,     // [M, 32] per-block max abs (nullable for prefill!)
    const uint4* __restrict__ W2_q,            // [64(h_blk), G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,          // [2048] __half
    const uint32_t* __restrict__ d_lut256,     // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const float* __restrict__ sh_gate_sig,     // [M]
    const int32_t* __restrict__ topk_ids,      // [M, 8]
    const __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048]
    __nv_bfloat16* __restrict__ out_bf16,      // [M, 2048]
    int M, int I_r, bool ordered12 = false
) {
    const int h_blk = blockIdx.x; // 0..63 (64 * 32 = 2048)
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;
    const int n_blks = I_r >> 4;

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 4;                     // 4 k16-steps = 1 Had-64 block!
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 32, 40, 48, 56 uint4s
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s
    constexpr int N_HAD64 = G_DOWN / 4;            // 8 (TP1), 4 (TP2), 2 (TP4)
    constexpr int HAD64_PER_KTILE = (N_HAD64 < 4) ? N_HAD64 : 4;
    constexpr int N_KTILES = N_HAD64 / HAD64_PER_KTILE; // 2 (TP1), 1 (TP2), 1 (TP4)
    constexpr int K_TILE_E = HAD64_PER_KTILE * 64;      // 256 (TP1/TP2), 128 (TP4)
    constexpr int K_TILE_H2 = K_TILE_E / 2 + 4;         // 132 (TP1/TP2), 68 (TP4) (stride == 4 mod 32 -> 0 bank conflicts!)

    W2_q += static_cast<int64_t>(h_blk) * G_DOWN * U4_PAIR;

    __shared__ uint32_t sLUT[256];                 // 1.0 KB
    __shared__ __half2 s_I[M_TILE][K_TILE_H2];     // 4.22 / 8.45 / 12.67 KB
    __shared__ float s_Isc[M_TILE];
    __shared__ __half2 s_W[4][32][8];              // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ uint4 s_B[4][BURST_U4];             // 2.0 / 2.5 / 3.0 / 3.5 KB

    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const float row_sc = __half2float(W2_rs[h]);

    if (!ordered12 && M == 1) {
        __syncthreads();
        float sc;
        if (sh_blk_amax) {
            float am = (lane < n_blks) ? sh_blk_amax[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            sc = fmaxf(am * (1.0f / 256.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_r; i += 128) am = fmaxf(am, fabsf(sh_inter[i]));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[kwid] = am;
            __syncthreads();
            if (tid == 0) s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 256.0f), 1e-6f);
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;
        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (kwid < HAD64_PER_KTILE) {
                const int hb = kt * HAD64_PER_KTILE + kwid;
                float a = sh_inter[hb * 64 + lane];
                float b = sh_inter[hb * 64 + 32 + lane];
                qtip_had64_warp(a, b, lane);
                a *= inv; b *= inv;
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[0][kwid * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[0][kwid * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
                const int k0 = hb * 4;
                const uint4* qptr = W2_q + k0 * U4_PAIR;
                s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
                }
                __syncwarp();
                #pragma unroll 1
                for (int lk = 0; lk < 4; ++lk) {
                    acc += qtip_dot_row16_f32<BITS_X2>(
                        my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_I[0][(kwid * 4 + lk) * 8]
                    );
                }
                __syncwarp();
            }
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float sh_val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                            s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * row_sc * sc * sh_gate_sig[0];
            const __nv_bfloat16* sp = slot_out_bf16 + h;
            float s0 = (topk_ids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
            float s1 = (topk_ids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
            float s2 = (topk_ids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
            float s3 = (topk_ids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
            float s4 = (topk_ids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
            float s5 = (topk_ids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
            float s6 = (topk_ids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
            float s7 = (topk_ids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
            float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            out_bf16[h] = __float2bfloat16_rn(rtot + sh_val);
        }
        return;
    }

    __syncthreads();

    for (int m0 = 0; m0 < M; m0 += M_TILE) {
        const int nc = min(M_TILE, M - m0);
        for (int c = kwid; c < nc; c += 4) {
            float am = 0.0f;
            if (sh_blk_amax) {
                am = (lane < n_blks) ? sh_blk_amax[(m0 + c) * 32 + lane] : 0.0f;
            } else {
                const float* pin = sh_inter + static_cast<int64_t>(m0 + c) * I_r;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(pin[i]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
        }
        if (nc < M_TILE) {
            for (int c = nc + kwid; c < M_TILE; c += 4) {
                for (int i = lane; i < (K_TILE_E / 2); i += 32) s_I[c][i] = __floats2half2_rn(0.0f, 0.0f);
                if (lane == 0) s_Isc[c] = 1.0f;
            }
        }
        __syncthreads();

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            for (int c = kwid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = sh_inter + static_cast<int64_t>(m0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = pin[hb * 64 + lane];
                    float b = pin[hb * 64 + 32 + lane];
                    qtip_had64_warp(a, b, lane);
                    a *= inv; b *= inv;
                    float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            if (kwid < HAD64_PER_KTILE) {
                const int k0 = (kt * HAD64_PER_KTILE + kwid) * 4;
                const uint4* qptr = W2_q + k0 * U4_PAIR;
                s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
                }
                __syncwarp();

                #pragma unroll 1
                for (int lk = 0; lk < 4; ++lk) {
                    const int sw_l = (lane >> 2) & 1;
                    qtip_store_row16_sW<BITS_X2>(
                        my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_l
                    );
                    __syncwarp();

                    const int i_col = (kwid * 4 + lk) * 8 + ((lane >> 3) & 1) * 4;
                    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u;
                    eng_ldmatrix_x2(b0, b1, &s_I[lane & 7][i_col]);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_I[8 + (lane & 7)][i_col]);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + (lane & 7)][i_col]);
                    }
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                }
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;
        auto flush_comb = [&](int m_off, int m_cnt,
                              float r0_0, float r0_1, float r0_2, float r0_3,
                              float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m0 + m_off + ml;
                float sh_val = (s_red[0 * 256 + ml * 32 + lane] + s_red[1 * 256 + ml * 32 + lane] +
                                s_red[2 * 256 + ml * 32 + lane] + s_red[3 * 256 + ml * 32 + lane]) *
                               row_sc * s_Isc[m_off + ml] * sh_gate_sig[m];
                const int32_t* tids = topk_ids + m * 8;
                const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(m) * 8 * 2048 + h;
                if (ordered12) {
                    out_bf16[m*2048+h]=rc18_sum12(sh_val,sp,M);
                    continue;
                }
                float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
                float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
                float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
                float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
                float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
                float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
                float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
                float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
                float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                out_bf16[static_cast<int64_t>(m) * 2048 + h] = __float2bfloat16_rn(rtot + sh_val);
            }
        };
        flush_comb(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) {
            if (nc > 8) flush_comb(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
        if constexpr (M_TILE >= 24) {
            if (nc > 16) flush_comb(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
        if (m0 + M_TILE < M) __syncthreads();
    }
}

// ============================================================================
// Wave 12 full M16 tiles. grid.y must equal M/16.
template<int BITS_X2>
__global__ void __launch_bounds__(128, 4)
w12_shared_s1_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,           // [M] per-token scale
    const uint4* __restrict__ W13_q,          // [n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,        // [n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,    // [256] canonical HYB-2048 __half2 LUT (1 KB)
    float* __restrict__ sh_inter,             // [M, I_r] float32 SwiGLU output
    float* __restrict__ sh_blk_amax,          // [M, 32] per-block max abs (nullable for prefill!)
    int M, int I_r
) {
    constexpr int M_TILE=16;
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 4;                     // 4 k16-steps (K=64 = 1 Had-64 block)
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 32, 40, 48, 56 uint4s per warp burst
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s per 16x16 tile

    const int64_t q_base = static_cast<int64_t>(n_blk) * 128 * U4_PAIR;
    const int64_t rs_base = static_cast<int64_t>(n_blk) * 32;

    __shared__ uint32_t sLUT[256];                 // 1.0 KB HYB-2048 LUT
    __shared__ __half2 s_W[4][32][8];              // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ __half2 s_X[4][M_TILE][8];          // 1.0 / 2.0 / 3.0 KB XOR-swizzled
    __shared__ uint4 s_B[4][BURST_U4];             // 2.0 / 2.5 / 3.0 / 3.5 KB coalesced burst staging

    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    {
        const int m0 = blockIdx.y * M_TILE;
        constexpr int nc = M_TILE;
        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

        #pragma unroll 1
        for (int burst = 0; burst < 8; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            const uint4* qptr = W13_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();

            #pragma unroll 1
            for (int lk = 0; lk < BURST_K; ++lk) {
                const int k_abs = k0 + lk;
                if constexpr (M_TILE == 8) {
                    if (lane < 16) {
                        int m = lane >> 1, c2 = lane & 1;
                        int dst_c2 = c2 ^ ((m >> 2) & 1);
                        uint4 xv = (m < nc)
                            ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m) * 1024 + k_abs * 8)[c2]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                    }
                } else {
                    int m = lane >> 1, c2 = lane & 1;
                    int dst_c2 = c2 ^ ((m >> 2) & 1);
                    uint4 xv = (m < nc)
                        ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m) * 1024 + k_abs * 8)[c2]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                    if constexpr (M_TILE == 24) {
                        if (nc > 16 && lane < 16) {
                            int m2 = 16 + (lane >> 1);
                            int dst2 = c2 ^ ((m2 >> 2) & 1);
                            uint4 xv2 = (m2 < nc)
                                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m0 + m2) * 1024 + k_abs * 8)[c2]
                                : make_uint4(0, 0, 0, 0);
                            reinterpret_cast<uint4*>(s_X[kwid][m2])[dst2] = xv2;
                        }
                    }
                }
                qtip_store_row16_sW<BITS_X2>(
                    my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane
                );
                __syncwarp();

                uint32_t a0, a1, a2, a3, b0, b1;
                uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u;
                eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILE >= 16) {
                    if (nc > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                }
                if constexpr (M_TILE >= 24) {
                    if (nc > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                __syncwarp();
            }
            __syncwarp();
        }

        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            int c = tid >> 4, col = tid & 15;
            float y = 0.0f;
            if (c < m_cnt) {
                const float rs_g = __half2float(W13_rs[rs_base + col]);
                const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                const float sc_t = X_sc[m0 + m_off + c];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = eng_silu(g) * u;
                sh_inter[static_cast<int64_t>(m0 + m_off + c) * I_r + n_blk * 16 + col] = y;
            }
            if (sh_blk_amax) {
                float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < m_cnt && col == 0) sh_blk_amax[(m0 + m_off + c) * 32 + n_blk] = am;
            }
        };

        flush_8(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) {
            if (nc > 8) flush_8(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
        if constexpr (M_TILE >= 24) {
            if (nc > 16) flush_8(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

// Wave 12 full M16 tiles. grid.y must equal M/16.
template<int BITS_X2>
__global__ void __launch_bounds__(128, 4)
w12_shared_s2_k(
    const float* __restrict__ sh_inter,        // [M, I_r] float32 SwiGLU outputs
    const float* __restrict__ sh_blk_amax,     // [M, 32] per-block max abs (nullable for prefill!)
    const uint4* __restrict__ W2_q,            // [64(h_blk), G_DOWN, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,          // [2048] __half
    const uint32_t* __restrict__ d_lut256,     // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const float* __restrict__ sh_gate_sig,     // [M]
    const int32_t* __restrict__ topk_ids,      // [M, 8]
    const __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048]
    __nv_bfloat16* __restrict__ out_bf16,      // [M, 2048]
    int M, int I_r, bool ordered12 = false
) {
    constexpr int M_TILE=16;
    constexpr int G_DOWN=32;
    const int h_blk = blockIdx.x; // 0..63 (64 * 32 = 2048)
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;
    const int n_blks = I_r >> 4;

    constexpr int U4_PAIR = 2 * BITS_X2;           // 8, 10, 12, 14 uint4s per k16-step
    constexpr int BURST_K = 4;                     // 4 k16-steps = 1 Had-64 block!
    constexpr int BURST_U4 = BURST_K * U4_PAIR;    // 32, 40, 48, 56 uint4s
    constexpr int WORDS_TILE = 4 * BITS_X2;        // 16, 20, 24, 28 uint32s
    constexpr int N_HAD64 = G_DOWN / 4;            // 8 (TP1), 4 (TP2), 2 (TP4)
    constexpr int HAD64_PER_KTILE = (N_HAD64 < 4) ? N_HAD64 : 4;
    constexpr int N_KTILES = N_HAD64 / HAD64_PER_KTILE; // 2 (TP1), 1 (TP2), 1 (TP4)
    constexpr int K_TILE_E = HAD64_PER_KTILE * 64;      // 256 (TP1/TP2), 128 (TP4)
    constexpr int K_TILE_H2 = K_TILE_E / 2 + 4;         // 132 (TP1/TP2), 68 (TP4) (stride == 4 mod 32 -> 0 bank conflicts!)

    W2_q += static_cast<int64_t>(h_blk) * G_DOWN * U4_PAIR;

    __shared__ uint32_t sLUT[256];                 // 1.0 KB
    __shared__ __half2 s_I[M_TILE][K_TILE_H2];     // 4.22 / 8.45 / 12.67 KB
    __shared__ float s_Isc[M_TILE];
    __shared__ __half2 s_W[4][32][8];              // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    __shared__ uint4 s_B[4][BURST_U4];             // 2.0 / 2.5 / 3.0 / 3.5 KB

    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);
    const float row_sc = __half2float(W2_rs[h]);

    __syncthreads();

    {
        const int m0 = blockIdx.y * M_TILE;
        constexpr int nc = M_TILE;
        for (int c = kwid; c < nc; c += 4) {
            float am = 0.0f;
            if (sh_blk_amax) {
                am = (lane < n_blks) ? sh_blk_amax[(m0 + c) * 32 + lane] : 0.0f;
            } else {
                const float* pin = sh_inter + static_cast<int64_t>(m0 + c) * I_r;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(pin[i]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
        }
        if (nc < M_TILE) {
            for (int c = nc + kwid; c < M_TILE; c += 4) {
                for (int i = lane; i < (K_TILE_E / 2); i += 32) s_I[c][i] = __floats2half2_rn(0.0f, 0.0f);
                if (lane == 0) s_Isc[c] = 1.0f;
            }
        }
        __syncthreads();

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            for (int c = kwid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = sh_inter + static_cast<int64_t>(m0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = pin[hb * 64 + lane];
                    float b = pin[hb * 64 + 32 + lane];
                    qtip_had64_warp(a, b, lane);
                    a *= inv; b *= inv;
                    float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            if (kwid < HAD64_PER_KTILE) {
                const int k0 = (kt * HAD64_PER_KTILE + kwid) * 4;
                const uint4* qptr = W2_q + k0 * U4_PAIR;
                s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
                }
                __syncwarp();

                #pragma unroll 1
                for (int lk = 0; lk < 4; ++lk) {
                    const int sw_l = (lane >> 2) & 1;
                    qtip_store_row16_sW<BITS_X2>(
                        my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_l
                    );
                    __syncwarp();

                    const int i_col = (kwid * 4 + lk) * 8 + ((lane >> 3) & 1) * 4;
                    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u;
                    eng_ldmatrix_x2(b0, b1, &s_I[lane & 7][i_col]);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_I[8 + (lane & 7)][i_col]);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + (lane & 7)][i_col]);
                    }
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                    eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILE >= 16) {
                        if (nc > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    }
                    if constexpr (M_TILE >= 24) {
                        if (nc > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    __syncwarp();
                }
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2, t4 = lane & 3;
        float* my_r = s_red + kwid * 256;
        auto flush_comb = [&](int m_off, int m_cnt,
                              float r0_0, float r0_1, float r0_2, float r0_3,
                              float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m0 + m_off + ml;
                float sh_val = (s_red[0 * 256 + ml * 32 + lane] + s_red[1 * 256 + ml * 32 + lane] +
                                s_red[2 * 256 + ml * 32 + lane] + s_red[3 * 256 + ml * 32 + lane]) *
                               row_sc * s_Isc[m_off + ml] * sh_gate_sig[m];
                const int32_t* tids = topk_ids + m * 8;
                const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(m) * 8 * 2048 + h;
                if (ordered12) {
                    out_bf16[m*2048+h]=rc18_sum12(sh_val,sp,M);
                    continue;
                }
                float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
                float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
                float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
                float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
                float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
                float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
                float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
                float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
                float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                out_bf16[static_cast<int64_t>(m) * 2048 + h] = __float2bfloat16_rn(rtot + sh_val);
            }
        };
        flush_comb(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) {
            if (nc > 8) flush_comb(8, min(8, nc - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
        if constexpr (M_TILE >= 24) {
            if (nc > 16) flush_comb(16, nc - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

// Stage 3A: QTIP Shared Expert Split-K=4 + Single-Pass Had-64 + Pre-Rotated Stage 2!
//   1. shared_qtip_stage1_splitk_tc_k: dim3(32, 4) = 128 CTAs (saturates all 48 SMs vs 32 CTAs!)
//   2. shared_qtip_s1_reduce_swiglu_had64_k: M CTAs x 256 thr -> reduces Split-K=4, SwiGLU,
//      AND runs qtip_had64_warp ONCE into sh_had_h2 [M, 256] + sh_had_sc [M] (vs 64x redundant!)
//   3. shared_qtip_down_combine_prerot_tc_k: 64 CTAs reading sh_had_h2 directly (half SMEM -> 2x occupancy!)
// ============================================================================

template <int BITS_X2, int M_TILE, int SPLIT_K = 4, bool ForceMMA = false>
__global__ void __launch_bounds__(128, (M_TILE >= 32 ? 4 : (M_TILE == 24 ? 6 : 10)))
shared_qtip_stage1_splitk_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024]
    const uint4* __restrict__ W13_q,          // [32, 128, 2 * BITS_X2] uint4
    const uint32_t* __restrict__ d_lut256,    // [256]
    float* __restrict__ sh_s1_part,           // [SPLIT_K, M, 1024] (32 n_blks x 32 rows)
    int M
) {
    const int n_blk = blockIdx.x; // 0..31
    const int sp    = blockIdx.y; // 0..SPLIT_K-1 (4)
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 4;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int K_STEPS_PER_SP = 128 / SPLIT_K; // 32 k16-steps/sp -> 8 k16-steps/warp = 2 bursts/warp!
    constexpr int BURSTS_PER_WARP = K_STEPS_PER_SP / (4 * BURST_K); // 2

    const int64_t q_base = static_cast<int64_t>(n_blk) * 128 * U4_PAIR;

    __shared__ uint32_t sLUT[256];
    __shared__ __half2 s_W[4][32][8];
    __shared__ __half2 s_X[4][M_TILE][8];
    __shared__ uint4 s_B[4][BURST_U4];

    // Safe static-weight PDL preload (HYB-2048 LUT + burst-0 W13_q) BEFORE ENG_PDL_WAIT()!
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    const int k_sp_base = sp * K_STEPS_PER_SP + kwid * (BURSTS_PER_WARP * BURST_K);
    {
        const uint4* qptr0 = W13_q + q_base + static_cast<int64_t>(k_sp_base) * U4_PAIR;
        s_B[kwid][lane] = eng_ld_cs_u4(qptr0 + lane);
        if constexpr (BURST_U4 > 32) {
            if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr0 + 32 + lane);
        }
    }
    __syncthreads();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    if (!ForceMMA && M == 1) {
        const __half2* px = X_had_h2;
        float acc = 0.0f;
        #pragma unroll 1
        for (int burst = 0; burst < BURSTS_PER_WARP; ++burst) {
            const int k0 = k_sp_base + burst * BURST_K;
            if (burst > 0) {
                const uint4* qptr = W13_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
                s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
                }
            }
            reinterpret_cast<__half2*>(&s_X[kwid][0][0])[lane] = px[k0 * 8 + lane];
            __syncwarp();
            const __half2* sx_burst = &s_X[kwid][0][0];
            #pragma unroll 1
            for (int lk = 0; lk < BURST_K; ++lk) {
                acc += qtip_dot_row16_f32<BITS_X2>(
                    my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + lk * 8
                );
            }
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane]) +
                        (s_red[2 * 32 + lane] + s_red[3 * 32 + lane]);
            sh_s1_part[(static_cast<int64_t>(sp) * 32 + n_blk) * 32 + lane] = val;
        }
        __syncthreads();
        ENG_PDL_TRIGGER();
        return;
    }

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    #pragma unroll 1
    for (int burst = 0; burst < BURSTS_PER_WARP; ++burst) {
        const int k0 = k_sp_base + burst * BURST_K;
        if (burst > 0) {
            const uint4* qptr = W13_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();
        }

        #pragma unroll 1
        for (int lk = 0; lk < BURST_K; ++lk) {
            const int k_abs = k0 + lk;
            if constexpr (M_TILE == 8) {
                if (lane < 16) {
                    int m = lane >> 1, c2 = lane & 1;
                    int dst_c2 = c2 ^ ((m >> 2) & 1);
                    uint4 xv = (m < M)
                        ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + k_abs * 8)[c2]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                }
            } else {
                int m = lane >> 1, c2 = lane & 1;
                int dst_c2 = c2 ^ ((m >> 2) & 1);
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + k_abs * 8)[c2]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                if constexpr (M_TILE >= 24) {
                    if (M > 16 && (M_TILE == 32 || lane < 16)) {
                        int m2 = 16 + (lane >> 1);
                        int dst2 = c2 ^ ((m2 >> 2) & 1);
                        uint4 xv2 = (m2 < M)
                            ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * 1024 + k_abs * 8)[c2]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m2])[dst2] = xv2;
                    }
                }
            }
            qtip_store_row16_sW<BITS_X2>(
                my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane
            );
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            }
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            }
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            }
            // Each K16 iteration overwrites this warp's s_X and s_W.
            // Finish every lane's ldmatrix before the next iteration stores.
            __syncwarp();
        }
    }

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    float* dst_sp = sh_s1_part + static_cast<int64_t>(sp) * M * 1024;

    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int c = idx >> 5, col = idx & 31;
            float tot = (s_red[0 * 256 + c * 32 + col] + s_red[1 * 256 + c * 32 + col]) +
                        (s_red[2 * 256 + c * 32 + col] + s_red[3 * 256 + c * 32 + col]);
            dst_sp[(static_cast<int64_t>(m_off + c) * 32 + n_blk) * 32 + col] = tot;
        }
    };
    flush_8(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILE >= 16) {
        if (M > 8) flush_8(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILE >= 24) {
        if (M > 16) flush_8(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILE >= 32) {
        if (M > 24) flush_8(24, M - 24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// Single-Pass Reduction + SwiGLU + Had-64 for Shared Expert (I_r = 512 = 8 warps x 64 channels!)
// Grid: (M), Block: 256 -> computes qtip_had64_warp ONCE per token instead of 64x redundantly!
__global__ void shared_qtip_s1_reduce_swiglu_had64_k(
    const float* __restrict__ sh_s1_part,     // [4, M, 1024]
    const __half* __restrict__ W13_rs,        // [n_blks, 32] __half
    const float* __restrict__ X_sc,           // [M]
    __half2* __restrict__ sh_had_h2,          // [M, 256] pre-rotated Had-64 scaled __half2 (row stride 256!)
    float* __restrict__ sh_had_sc,            // [M]
    int M,
    int I_r = 512
) {
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (up to 8 warps = 8 Had-64 blocks = 512 channels!)
    const int wid = tid >> 5, lane = tid & 31;
    const int n_w = I_r >> 6;
    if (m >= M) return;

    const float xsc = X_sc ? X_sc[m] : 1.0f;
    const int64_t sp_stride = static_cast<int64_t>(M) * 1024;
    const int64_t m_off     = static_cast<int64_t>(m) * 1024;

    auto eval_ch = [&](int ch) -> float {
        const int nb  = ch >> 4;   // 0..31
        const int col = ch & 15;   // 0..15
        const int64_t g_off = m_off + nb * 32 + col;
        const int64_t u_off = g_off + 16;
        float g = ((sh_s1_part[0 * sp_stride + g_off] + sh_s1_part[1 * sp_stride + g_off]) +
                   (sh_s1_part[2 * sp_stride + g_off] + sh_s1_part[3 * sp_stride + g_off])) *
                  __half2float(W13_rs[nb * 32 + col]) * xsc;
        float u = ((sh_s1_part[0 * sp_stride + u_off] + sh_s1_part[1 * sp_stride + u_off]) +
                   (sh_s1_part[2 * sp_stride + u_off] + sh_s1_part[3 * sp_stride + u_off])) *
                  __half2float(W13_rs[nb * 32 + 16 + col]) * xsc;
        return eng_silu(g) * u;
    };

    float a = 0.0f, b = 0.0f;
    if (wid < n_w) {
        a = eval_ch(wid * 64 + lane);
        b = eval_ch(wid * 64 + 32 + lane);
        qtip_had64_warp(a, b, lane);
    }

    float am = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            float sc = fmaxf(mx * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            sh_had_sc[m] = sc;
        }
    }
    __syncthreads();
    if (wid >= n_w) return;

    const float inv = 1.0f / sw[0];
    a *= inv; b *= inv;
    float ap = __shfl_xor_sync(0xffffffffu, a, 1);
    float bp = __shfl_xor_sync(0xffffffffu, b, 1);
    if ((lane & 1) == 0) {
        __half2* dst = sh_had_h2 + static_cast<int64_t>(m) * 256 + wid * 32;
        dst[lane >> 1]      = __floats2half2_rn(a, ap);
        dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
    }
}

// Pre-Rotated Shared Expert Stage 2 + 8-Slot MoE Combine (64 CTAs x 4-Warp Split-K, ZERO Had-64, 2x Occupancy!)
template <int BITS_X2, int G_DOWN, int M_TILE, bool ForceMMA = false>
__global__ void __launch_bounds__(128, (M_TILE >= 32 ? 4 : (M_TILE == 24 ? 6 : 10)))
shared_qtip_down_combine_prerot_tc_k(
    const __half2* __restrict__ sh_had_h2,     // [M, 256] pre-rotated Had-64 scaled __half2
    const float* __restrict__ sh_had_sc,       // [M]
    const uint4* __restrict__ W2_q,            // [64(h_blk), G_DOWN=32, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,          // [2048] __half
    const uint32_t* __restrict__ d_lut256,     // [256]
    const float* __restrict__ sh_gate_sig,     // [M]
    const int32_t* __restrict__ topk_ids,      // [M, 8]
    const __nv_bfloat16* __restrict__ slot_out_bf16, // [M, 8, 2048]
    __nv_bfloat16* __restrict__ out_bf16,      // [M, 2048]
    int M,
    float* __restrict__ sh_down_out = nullptr  // optional [M, 2048] FP32 async shared-only out (before sh_gate_sig!)
) {
    const int h_blk = blockIdx.x; // 0..63
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;
    const int h = h_blk * 32 + lane;

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 4;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_BURSTS_WARP = G_DOWN / (4 * BURST_K); // 32 / 16 = 2 bursts/warp!

    W2_q += static_cast<int64_t>(h_blk) * G_DOWN * U4_PAIR;

    __shared__ uint32_t sLUT[256];
    __shared__ __half2 s_W[4][32][8];
    __shared__ __half2 s_X[4][M_TILE][8];
    __shared__ uint4 s_B[4][BURST_U4];

    // Safe static-weight PDL preload (HYB-2048 LUT + W2_rs + burst-0 W2_q) BEFORE ENG_PDL_WAIT()!
    sLUT[tid] = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    const float row_sc = __half2float(W2_rs[h]);
    {
        const int k0_pre = (kwid * N_BURSTS_WARP) * BURST_K;
        const uint4* qptr0 = W2_q + static_cast<int64_t>(k0_pre) * U4_PAIR;
        s_B[kwid][lane] = eng_ld_cs_u4(qptr0 + lane);
        if constexpr (BURST_U4 > 32) {
            if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr0 + 32 + lane);
        }
    }
    __syncthreads();
    ENG_PDL_WAIT();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    if (!ForceMMA && M == 1) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_WARP; ++burst) {
            const int k0 = (kwid * N_BURSTS_WARP + burst) * BURST_K;
            if (burst > 0) {
                const uint4* qptr = W2_q + static_cast<int64_t>(k0) * U4_PAIR;
                s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
                }
            }
            reinterpret_cast<__half2*>(&s_X[kwid][0][0])[lane] = sh_had_h2[k0 * 8 + lane];
            __syncwarp();
            const __half2* sx_burst = &s_X[kwid][0][0];
            #pragma unroll 1
            for (int lk = 0; lk < BURST_K; ++lk) {
                acc += qtip_dot_row16_f32<BITS_X2>(
                    my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, sx_burst + lk * 8
                );
            }
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float sh_raw = ((s_red[0 * 32 + lane] + s_red[1 * 32 + lane]) +
                            (s_red[2 * 32 + lane] + s_red[3 * 32 + lane])) * row_sc * sh_had_sc[0];
            if (sh_down_out) {
                sh_down_out[h] = sh_raw;
            } else {
                float sh_val = sh_raw * sh_gate_sig[0];
                const __nv_bfloat16* sp = slot_out_bf16 + h;
                float s0 = (topk_ids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
                float s1 = (topk_ids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
                float s2 = (topk_ids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
                float s3 = (topk_ids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
                float s4 = (topk_ids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
                float s5 = (topk_ids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
                float s6 = (topk_ids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
                float s7 = (topk_ids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
                float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                out_bf16[h] = __float2bfloat16_rn(rtot + sh_val);
            }
        }
        __syncthreads();
        ENG_PDL_TRIGGER();
        return;
    }

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7, xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    #pragma unroll 1
    for (int burst = 0; burst < N_BURSTS_WARP; ++burst) {
        const int k0 = (kwid * N_BURSTS_WARP + burst) * BURST_K;
        if (burst > 0) {
            const uint4* qptr = W2_q + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[kwid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[kwid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();
        }

        #pragma unroll 1
        for (int lk = 0; lk < BURST_K; ++lk) {
            const int k_abs = k0 + lk;
            if constexpr (M_TILE == 8) {
                if (lane < 16) {
                    int m = lane >> 1, c2 = lane & 1;
                    int dst_c2 = c2 ^ ((m >> 2) & 1);
                    uint4 xv = (m < M)
                        ? reinterpret_cast<const uint4*>(sh_had_h2 + static_cast<int64_t>(m) * 256 + k_abs * 8)[c2]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                }
            } else {
                int m = lane >> 1, c2 = lane & 1;
                int dst_c2 = c2 ^ ((m >> 2) & 1);
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(sh_had_h2 + static_cast<int64_t>(m) * 256 + k_abs * 8)[c2]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c2] = xv;
                if constexpr (M_TILE >= 24) {
                    if (M > 16 && (M_TILE == 32 || lane < 16)) {
                        int m2 = 16 + (lane >> 1);
                        int dst2 = c2 ^ ((m2 >> 2) & 1);
                        uint4 xv2 = (m2 < M)
                            ? reinterpret_cast<const uint4*>(sh_had_h2 + static_cast<int64_t>(m2) * 256 + k_abs * 8)[c2]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][m2])[dst2] = xv2;
                    }
                }
            }
            qtip_store_row16_sW<BITS_X2>(
                my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[kwid][lane][0], sw_lane
            );
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][xb_c0]);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_ldmatrix_x2(b0_3, b1_3, &s_X[kwid][24 + xb_r][xb_c0]);
            }
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            }
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) {
                if (M > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            }
            if constexpr (M_TILE >= 24) {
                if (M > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
            if constexpr (M_TILE >= 32) {
                if (M > 24) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            }
            // Each K16 iteration overwrites this warp's s_X and s_W.
            // Finish every lane's ldmatrix before the next iteration stores.
            __syncwarp();
        }
    }

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;
    auto flush_comb = [&](int m_off, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int ml = kwid; ml < m_cnt; ml += 4) {
            const int m = m_off + ml;
            float sh_raw = ((s_red[0 * 256 + ml * 32 + lane] + s_red[1 * 256 + ml * 32 + lane]) +
                            (s_red[2 * 256 + ml * 32 + lane] + s_red[3 * 256 + ml * 32 + lane])) *
                           row_sc * sh_had_sc[m];
            if (sh_down_out) {
                sh_down_out[static_cast<int64_t>(m) * 2048 + h] = sh_raw;
            } else {
                float sh_val = sh_raw * sh_gate_sig[m];
                const int32_t* tids = topk_ids + m * 8;
                const __nv_bfloat16* sp = slot_out_bf16 + static_cast<int64_t>(m) * 8 * 2048 + h;
                float s0 = (tids[0] >= 0) ? __bfloat162float(sp[0 * 2048]) : 0.0f;
                float s1 = (tids[1] >= 0) ? __bfloat162float(sp[1 * 2048]) : 0.0f;
                float s2 = (tids[2] >= 0) ? __bfloat162float(sp[2 * 2048]) : 0.0f;
                float s3 = (tids[3] >= 0) ? __bfloat162float(sp[3 * 2048]) : 0.0f;
                float s4 = (tids[4] >= 0) ? __bfloat162float(sp[4 * 2048]) : 0.0f;
                float s5 = (tids[5] >= 0) ? __bfloat162float(sp[5 * 2048]) : 0.0f;
                float s6 = (tids[6] >= 0) ? __bfloat162float(sp[6 * 2048]) : 0.0f;
                float s7 = (tids[7] >= 0) ? __bfloat162float(sp[7 * 2048]) : 0.0f;
                float rtot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                out_bf16[static_cast<int64_t>(m) * 2048 + h] = __float2bfloat16_rn(rtot + sh_val);
            }
        }
    };
    flush_comb(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILE >= 16) {
        if (M > 8) flush_comb(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILE >= 24) {
        if (M > 16) flush_comb(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILE >= 32) {
        if (M > 24) flush_comb(24, M - 24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
}

// ============================================================================
// Stage 3C: QTIP L=16 HYB-2048 + Had-64 Hyper-Connection Mega-Fusion A & B!
//   - Drops HC weight traffic -35% vs NVFP4 (122.81 MiB total) at +2.60 dB higher SQNR (29.95 dB)!
//   - Zero extra kernels: Fusion C already puts Had-64 rotated hn_h2/hn_sc4, and
//     q4_hc_down_silu_reduce_k(had64_u=true) puts Had-64 rotated hc_low_h2/hc_low_sc!
// ============================================================================

// QTIP HC Mega-Fusion A: Split-K=8 W_down [256, 8192] QTIP HYB-2048 TC + Split-K=8 W_inj [4, 8192] BF16!
// Grid: dim3(has_combine ? 9 : 8, 8), Block: 128 (4 warps).
template <int BITS_X2, int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 4 ? 2 : (M_TILES == 3 ? 3 : 4)))
q4_hc_down_inj_splitk_qtip_k(
    const __half2* __restrict__ hn_h2,        // [M, 4096] Had-64 pre-rotated, per-stream scaled!
    const float* __restrict__ hn_sc4,         // [M, 4] per-stream scale
    const __nv_bfloat16* __restrict__ hn_bf,  // [M, 8192] BF16 (for W_inj slice!)
    const uint4* __restrict__ w_down_q,       // [8, 512, 2*BITS_X2] uint4
    const __half* __restrict__ w_down_rs,     // [256] __half
    const uint32_t* __restrict__ d_lut256,    // [256] HYB-2048 LUT
    const __nv_bfloat16* __restrict__ w_inj,  // nullable [4, 8192] BF16
    float* __restrict__ part_down,            // [8, M, 256] FP32
    float* __restrict__ part_inj,             // nullable [8, M, 4] FP32
    int M
) {
    const int bx   = blockIdx.x; // 0..7 = W_down n_blk, 8 = W_inj
    const int sp   = blockIdx.y; // 0..7 -> K-slice of 1024 elems (= 64 k16 tiles, inside stream sp>>1!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    constexpr int M_CAP = M_TILES * 8;

    if (bx == 8) {
        if (!w_inj || !part_inj) {
            ENG_PDL_TRIGGER();
            return;
        }
        const int b = wid; // 0..3
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + static_cast<int64_t>(b) * 8192);
        const int c8_base = sp * 128 + lane;
        uint4 wv_pre[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) wv_pre[k] = eng_ld_cs_u4(w_row + c8_base + k * 32);
        ENG_PDL_WAIT();
        ENG_PDL_TRIGGER();
        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            const int c8 = c8_base + k * 32;
            const uint4 wv = wv_pre[k];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            for (int m = 0; m < M; ++m) {
                const uint4 xv = reinterpret_cast<const uint4*>(hn_bf + static_cast<int64_t>(m) * 8192)[c8];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 xf0 = __bfloat1622float2(xb[0]), xf1 = __bfloat1622float2(xb[1]);
                const float2 xf2 = __bfloat1622float2(xb[2]), xf3 = __bfloat1622float2(xb[3]);
                acc[m] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                          fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                          fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                          fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
            }
        }
        for (int m = 0; m < M; ++m) {
            float ws = eng_warp_sum(acc[m]);
            if (lane == 0) part_inj[(static_cast<int64_t>(sp) * M + m) * 4 + b] = ws;
        }
        return;
    }

    const int n_blk = bx;
    const int b_st  = sp >> 1; // 0..3 -> uniform per-stream scale hn_sc4[m * 4 + b_st]!
    constexpr int U4_PAIR    = 2 * BITS_X2;
    constexpr int BURST_K    = 4;
    constexpr int BURST_U4   = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const int64_t q_base = static_cast<int64_t>(n_blk) * 512 * U4_PAIR;

    constexpr bool W4A = (M_TILES >= 1 && M_TILES <= 4 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ __half2  s_W[4][32][8];       // 4.0 KB (reused as float s_red[4][8][32]!)
    __shared__ __half2  s_X[4][M_CAP][8];    // 1.0 / 2.0 / 3.0 KB
    __shared__ uint4    s_B[4][BURST_U4];    // 2.0..3.5 KB

    // Safe static-weight PDL preload (HYB-2048 LUT + burst-0 w_down_q) BEFORE ENG_PDL_WAIT()!
    if constexpr (W4A) w4_lut<128>(sLUT,d_lut256);
    else {
    sLUT[tid]       = d_lut256[tid];
    sLUT[tid + 128] = d_lut256[tid + 128];
    }
    {
        const int k0_pre = sp * 64 + wid * 16;
        const uint4* qptr0 = w_down_q + q_base + static_cast<int64_t>(k0_pre) * U4_PAIR;
        s_B[wid][lane] = eng_ld_cs_u4(qptr0 + lane);
        if constexpr (BURST_U4 > 32) {
            if (lane < BURST_U4 - 32) s_B[wid][32 + lane] = eng_ld_cs_u4(qptr0 + 32 + lane);
        }
    }
    __syncthreads();
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_lane   = (lane >> 2) & 1;
    const int ld_r      = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r      = lane & 7,  xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

    #pragma unroll 1
    for (int burst = 0; burst < 4; ++burst) {
        const int k0 = sp * 64 + wid * 16 + burst * BURST_K;
        if (burst > 0) {
            const uint4* qptr = w_down_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[wid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[wid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();
        }

        #pragma unroll 1
        for (int lk = 0; lk < BURST_K; ++lk) {
            const int k_abs = k0 + lk;
            if constexpr (M_TILES == 1) {
                if (lane < 16) {
                    const int m = lane >> 1, c2 = lane & 1;
                    const int dst_c2 = c2 ^ ((m >> 2) & 1);
                    uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m) * 4096 + k_abs * 8)[c2] : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[wid][m])[dst_c2] = xv;
                }
            } else {
                const int m = lane >> 1, c2 = lane & 1;
                const int dst_c2 = c2 ^ ((m >> 2) & 1);
                uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m) * 4096 + k_abs * 8)[c2] : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[wid][m])[dst_c2] = xv;
                if constexpr (M_TILES >= 3) {
                    if (M > 16 && (M_TILES >= 4 || lane < 16)) {
                        const int m2 = 16 + (lane >> 1);
                        const int dst2 = c2 ^ ((m2 >> 2) & 1);
                        uint4 xv2 = (m2 < M) ? reinterpret_cast<const uint4*>(hn_h2 + static_cast<int64_t>(m2) * 4096 + k_abs * 8)[c2] : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[wid][m2])[dst2] = xv2;
                    }
                }
            }
            if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_lane);
            __syncwarp();

            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_X[wid][xb_r][xb_c0]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[wid][8 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[wid][16 + xb_r][xb_c0]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[wid][24 + xb_r][xb_c0]);
            if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2 * lk + 0)*WORDS_TILE,sLUT,lane);
            else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2 * lk + 1)*WORDS_TILE,sLUT,lane);
            else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            // The next inner iteration writes warp-private shared rows
            // that other lanes just read through ldmatrix. The last
            // iteration also protects the next burst's s_B writes.
            __syncwarp();
        }
    }

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + wid * 256;
    float* dst_sp = part_down + static_cast<int64_t>(sp) * M * 256;
    auto flush_tile = [&](int m_base, int m_cnt, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            const int ml = idx >> 5, r = idx & 31;
            const int m = m_base + ml;
            const float tot = (s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r]) +
                              (s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r]);
            const float rs  = __half2float(w_down_rs[n_blk * 32 + r]);
            dst_sp[static_cast<int64_t>(m) * 256 + n_blk * 32 + r] = tot * rs * hn_sc4[m * 4 + b_st];
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

// QTIP HC Mega-Fusion B: Fused W_up [8192, 256] QTIP HYB-2048 TC + sigmoid(mix)*hn + 4-stream mean
//   + x_buf + optional tap_feats + optional x_h2/x_sc + optional in-register Had-64 -> x_had_h2/x_had_sc!
// Grid: (32), Block: 256 (8 warps = 4 streams x 2 halves of 32 rows).
template <int BITS_X2, int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 4 ? 1 : (M_TILES == 3 ? 2 : 3)))
q4_hc_up_sigmoid_mean_had64_qtip_k(
    const __half2* __restrict__ hc_low_h2,        // [M, 128] Had-64 rotated, scaled!
    const float* __restrict__ hc_low_sc,          // [M]
    const uint4* __restrict__ w_up_q,             // [256, 16, 2*BITS_X2] uint4
    const __half* __restrict__ w_up_rs,           // [8192] __half
    const uint32_t* __restrict__ d_lut256,        // [256] HYB-2048 LUT
    const __nv_bfloat16* __restrict__ hn_bf,      // [M, 8192]
    __nv_bfloat16* __restrict__ x_bf16,           // [M, 2048]
    __half2* __restrict__ x_h2,                   // nullable [M, 1024]
    float* __restrict__ x_sc,                     // nullable [M]
    __half2* __restrict__ x_had_h2,               // nullable [M, 1024]
    float* __restrict__ x_had_sc,                 // nullable [M]
    __nv_bfloat16* __restrict__ tap_feats,        // nullable [M, 10240]
    int tap_idx,
    int M,
    __nv_fp8_e4m3* __restrict__ x_fp8 = nullptr   // nullable [M, 2048] unit-scale FP8 for --dense-mode fp8
) {
    const int blk64 = blockIdx.x; // 0..31
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7 -> stream b_st = wid>>1, half = wid&1
    const int lane  = tid & 31;
    const int b_st  = wid >> 1;
    const int half  = wid & 1;
    const int n_blk = b_st * 64 + blk64 * 2 + half; // 0..255

    constexpr int M_CAP      = M_TILES * 8;
    constexpr int U4_PAIR    = 2 * BITS_X2;
    constexpr int BURST_K    = 4;
    constexpr int BURST_U4   = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    const int64_t q_base = static_cast<int64_t>(n_blk) * 16 * U4_PAIR;

    constexpr bool W4A = (M_TILES >= 1 && M_TILES <= 4 && BITS_X2 >= 5 && BITS_X2 <= 7);
    __shared__ alignas(16) uint32_t sLUT[W4A ? 512 : 256];
    __shared__ __half2  s_X[M_CAP][132];     // 2.1 / 4.2 / 6.3 KB (holds ENTIRE K=256 hc_low_h2!)
    __shared__ __half2  s_W[8][32][8];       // 8.0 KB (reused as float s_out[8][8][32]!)
    __shared__ uint4    s_B[8][BURST_U4];    // 4.0..7.0 KB

    // Safe static-weight PDL preload (HYB-2048 LUT + burst-0 w_up_q) BEFORE ENG_PDL_WAIT()!
    if constexpr (W4A) w4_lut<256>(sLUT,d_lut256);
    else {
    sLUT[tid] = d_lut256[tid];
    }
    {
        const uint4* qptr0 = w_up_q + q_base;
        s_B[wid][lane] = eng_ld_cs_u4(qptr0 + lane);
        if constexpr (BURST_U4 > 32) {
            if (lane < BURST_U4 - 32) s_B[wid][32 + lane] = eng_ld_cs_u4(qptr0 + 32 + lane);
        }
    }
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    for (int idx = tid; idx < M_CAP * 32; idx += 256) {
        const int m = idx >> 5, c4 = idx & 31;
        uint4 xv = (m < M) ? reinterpret_cast<const uint4*>(hc_low_h2 + static_cast<int64_t>(m) * 128)[c4] : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
    }
    __syncthreads();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_lane   = (lane >> 2) & 1;
    const int ld_r      = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r      = lane & 7,  xb_c = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

    #pragma unroll 1
    for (int burst = 0; burst < 4; ++burst) {
        const int k0 = burst * BURST_K;
        if (burst > 0) {
            const uint4* qptr = w_up_q + q_base + static_cast<int64_t>(k0) * U4_PAIR;
            s_B[wid][lane] = eng_ld_cs_u4(qptr + lane);
            if constexpr (BURST_U4 > 32) {
                if (lane < BURST_U4 - 32) s_B[wid][32 + lane] = eng_ld_cs_u4(qptr + 32 + lane);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int lk = 0; lk < BURST_K; ++lk) {
            const int xoff = (k0 + lk) * 8;
            if constexpr (!W4A) qtip_store_row16_sW<BITS_X2>(my_sB + (lk * 2 + tile_half) * WORDS_TILE, r_in_tile, sLUT, &s_W[wid][lane][0], sw_lane);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 2) eng_ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 3) eng_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 4) eng_ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c]);
            if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2 * lk + 0)*WORDS_TILE,sLUT,lane);
            else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            if constexpr (W4A) w4_frag<BITS_X2>(a0,a1,a2,a3,my_sB+(2 * lk + 1)*WORDS_TILE,sLUT,lane);
            else eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            // The next inner iteration writes warp-private shared rows
            // that other lanes just read through ldmatrix. The last
            // iteration also protects the next burst's s_B writes.
            __syncwarp();
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]);
    float* my_o  = s_out + wid * 256;
    const int gid = lane >> 2, t4 = lane & 3;
    const int ch0 = blk64 * 64 + lane;
    const int ch1 = ch0 + 32;

    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_o[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_o[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_o[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_o[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_o[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();

        if (wid < m_cnt) {
            const int m = m_base + wid;
            const float xsc = hc_low_sc[m];
            const int64_t hn_m = static_cast<int64_t>(m) * 8192;
            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float rs0 = __half2float(w_up_rs[sb * 2048 + ch0]);
                const float rs1 = __half2float(w_up_rs[sb * 2048 + ch1]);
                const float lg0 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 0) * 256 + wid * 32 + lane] * rs0 * xsc));
                const float lg1 = __bfloat162float(__float2bfloat16_rn(s_out[(sb * 2 + 1) * 256 + wid * 32 + lane] * rs1 * xsc));
                const float sg0 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg0)));
                const float sg1 = __bfloat162float(__float2bfloat16_rn(eng_sigmoid(lg1)));
                const float h0  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch0]);
                const float h1  = __bfloat162float(hn_bf[hn_m + sb * 2048 + ch1]);
                sum_a += __bfloat162float(__float2bfloat16_rn(sg0 * h0));
                sum_b += __bfloat162float(__float2bfloat16_rn(sg1 * h1));
            }
            const __nv_bfloat16 bf_a = __float2bfloat16_rn(sum_a * 0.25f);
            const __nv_bfloat16 bf_b = __float2bfloat16_rn(sum_b * 0.25f);
            const int64_t x_m = static_cast<int64_t>(m) * 2048;
            x_bf16[x_m + ch0] = bf_a;
            x_bf16[x_m + ch1] = bf_b;
            if (tap_feats && tap_idx >= 0) {
                const int64_t t_off = static_cast<int64_t>(m) * Q4Plan::DRAFT_FC_IN_DIM + tap_idx * 2048;
                tap_feats[t_off + ch0] = bf_a;
                tap_feats[t_off + ch1] = bf_b;
            }
            float a = __bfloat162float(bf_a);
            float b = __bfloat162float(bf_b);
            if (x_fp8) {
                x_fp8[x_m + ch0] = eng_f32_to_fp8_clamp(a);
                x_fp8[x_m + ch1] = eng_f32_to_fp8_clamp(b);
            }
            if (x_h2) {
                float ac = fminf(fmaxf(a, -65000.0f), 65000.0f);
                float bc = fminf(fmaxf(b, -65000.0f), 65000.0f);
                float ap = __shfl_xor_sync(0xffffffffu, ac, 1);
                float bp = __shfl_xor_sync(0xffffffffu, bc, 1);
                if ((lane & 1) == 0) {
                    const int64_t dst_m = static_cast<int64_t>(m) * 1024 + blk64 * 32;
                    x_h2[dst_m + (lane >> 1)]      = __floats2half2_rn(ac, ap);
                    x_h2[dst_m + 16 + (lane >> 1)] = __floats2half2_rn(bc, bp);
                }
                if (blk64 == 0 && lane == 0 && x_sc) x_sc[m] = 1.0f;
            }
            if (x_had_h2) {
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65000.0f), 65000.0f);
                b = fminf(fmaxf(b, -65000.0f), 65000.0f);
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    const int64_t dst_m = static_cast<int64_t>(m) * 1024 + blk64 * 32;
                    x_had_h2[dst_m + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    x_had_h2[dst_m + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
                if (blk64 == 0 && lane == 0 && x_had_sc) x_had_sc[m] = 1.0f;
            }
        }
    };
    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
}

#include "w6_hc.cuh"
#include "w8c_hc.cuh"
} // namespace q4_eng
