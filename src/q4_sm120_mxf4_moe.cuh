#pragma once
// Native Blackwell sm_120a Hardware NVFP4 Block-Scale Tensor Core MoE (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64)
// Zero FP4->FP16 weight unpack, zero FP32 moe_inter L2 traffic (fused SwiGLU -> NVFP4 Stage 1 epilogue),
// 4x K per MMA -> saturates >1,600 GB/s GDDR7 read-only bandwidth even under 300 W Max-Q TDP!

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace q4_eng {

template <int S4_STRIDE>
__device__ __forceinline__ uint4 mxf4_load_s4_u4(const uint32_t* row_ptr, int c) {
    if constexpr ((S4_STRIDE & 3) == 0) {
        return reinterpret_cast<const uint4*>(row_ptr)[c];
    } else if constexpr (S4_STRIDE == 2) {
        const uint2 u = *reinterpret_cast<const uint2*>(row_ptr);
        return make_uint4(u.x, u.y, 0u, 0u);
    } else {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (S4_STRIDE >= 1) v.x = row_ptr[0];
        if constexpr (S4_STRIDE >= 2) v.y = row_ptr[1];
        if constexpr (S4_STRIDE >= 3) v.z = row_ptr[2];
        return v;
    }
}

__device__ __forceinline__ uint8_t sm120_cvt_f32x2_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 tmp;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\t"
        "cvt.u32.u8 %0, tmp;\n\t"
        "}" : "=r"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out);
#else
    (void)a; (void)b; return 0;
#endif
}

// SQUAD-33: fused MXF4 emission helper (shared by q4_hc_wup_pf64 and check_hc_mxf4).
// Converts 4 BF16 channels owned by this lane (float f0x..f1y) into the exact
// q4_quant_bf16_to_mxf4_k byte layout with a unit per-token scale.
__device__ __forceinline__ void eng_emit_mxf4_128ch(
    float f0x, float f0y, float f1x, float f1y,
    int lane, int blk128, int row,
    uint32_t* __restrict__ mxf4_q, uint32_t* __restrict__ mxf4_s,
    float* __restrict__ mxf4_sc, float tok_scale = 1.0f
) {
    const float inv_tok = 1.0f / tok_scale;
    f0x *= inv_tok; f0y *= inv_tok; f1x *= inv_tok; f1y *= inv_tok;
    float amx = fmaxf(fmaxf(fabsf(f0x), fabsf(f0y)), fmaxf(fabsf(f1x), fabsf(f1y)));
    amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, 1));
    amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, 2));
    const float raw_sc = fminf(fmaxf(amx * (1.0f / 6.0f), 0.0f), 448.0f);
    const __nv_fp8_e4m3 sc_fp8(raw_sc);
    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
    const float sc_f = static_cast<float>(sc_fp8);
    const float inv_b = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint32_t p01 = sm120_cvt_f32x2_e2m1x2(f0x * inv_b, f0y * inv_b);
    const uint32_t p23 = sm120_cvt_f32x2_e2m1x2(f1x * inv_b, f1y * inv_b);
    const uint32_t pk16 = p01 | (p23 << 8);
    const uint32_t pk_hi = __shfl_xor_sync(0xffffffffu, pk16, 1);
    const int ch4 = blk128 * 128 + lane * 4;
    if ((lane & 1) == 0) {
        mxf4_q[static_cast<int64_t>(row) * 256 + (ch4 >> 3)] = pk16 | (pk_hi << 16);
    }
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), (lane & 16) + 4);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), (lane & 16) + 8);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), (lane & 16) + 12);
    if ((lane & 15) == 0) {
        mxf4_s[static_cast<int64_t>(row) * 32 + (ch4 >> 6)] =
            static_cast<uint32_t>(sc_u8) | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (blk128 == 0 && lane == 0) mxf4_sc[row] = tok_scale;
}

__device__ __forceinline__ void sm120_mma_mxf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

// Dynamic 2-level NVFP4 activation quantizer: X_bf16 [M, 2048] -> X_q4 [M, 256] u32 + X_s4 [M, 32] u32 + X_sc [M] f32
// Grid: (M), Block: 256 (8 warps, 8 elems/thread = 2048; 2 adjacent threads = 16-elem NVFP4 block!)
__global__ void q4_quant_bf16_to_mxf4_k(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2048]
    uint32_t* __restrict__ x_q4,              // [M, 256] packed 8x e2m1 per u32
    uint32_t* __restrict__ x_s4,              // [M, 32]  packed 4x ue4m3 per K=64
    float* __restrict__ x_tok_sc,             // [M]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;

    const uint4 xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(m) * 2048)[tid];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 p = __bfloat1622float2(xb[i]);
        f[2 * i] = p.x; f[2 * i + 1] = p.y;
        am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    float wam = am;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wam = fmaxf(wam, __shfl_xor_sync(0xffffffffu, wam, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = wam;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            float sc = fmaxf(mx * (1.0f / 1536.0f), 1e-6f);
            sw[0] = sc;
            x_tok_sc[m] = sc;
        }
    }
    __syncthreads();

    const float inv_tok = 1.0f / sw[0];
    float am8 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i] *= inv_tok;
        am8 = fmaxf(am8, fabsf(f[i]));
    }
    // 16-elem block max across adjacent threads (tid, tid ^ 1)
    const float bmax16 = fmaxf(am8, __shfl_xor_sync(0xffffffffu, am8, 1));
    const float raw_sc = fminf(fmaxf(bmax16 * (1.0f / 6.0f), 0.0f), 448.0f);
    __nv_fp8_e4m3 sc_fp8(raw_sc);
    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
    const float sc_f = static_cast<float>(sc_fp8);
    const float inv_b = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

    uint32_t b0 = sm120_cvt_f32x2_e2m1x2(f[0] * inv_b, f[1] * inv_b);
    uint32_t b1 = sm120_cvt_f32x2_e2m1x2(f[2] * inv_b, f[3] * inv_b);
    uint32_t b2 = sm120_cvt_f32x2_e2m1x2(f[4] * inv_b, f[5] * inv_b);
    uint32_t b3 = sm120_cvt_f32x2_e2m1x2(f[6] * inv_b, f[7] * inv_b);
    x_q4[static_cast<int64_t>(m) * 256 + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    // Pack 4 adjacent 16-elem block scales (tid & 7 == 0, 2, 4, 6 -> K=64 block)
    uint32_t s0 = sc_u8;
    uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
    uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 4);
    uint32_t s3 = __shfl_xor_sync(0xffffffffu, s0, 6);
    if ((tid & 7) == 0) {
        x_s4[static_cast<int64_t>(m) * 32 + (tid >> 3)] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Native sm_120a mxf4nvf4 MoE Stage 1 + Fused SwiGLU -> Direct NVFP4 Stage-2 Activation Packing!
// Grid: dim3(max_e, 32), Block: 128 (4 warps Split-K=4 along K=2048 -> 8 K64-steps/warp!)
// Handles up to M_CAP=32 tokens per chunk (dynamic NT=1/2/4 -> 1 single W13 read for cnt <= 32!)
static constexpr float SM120_INTER_S2 = 2.0f;

template <int MAX_NT, int N_BLKS = 32>
__global__ void __launch_bounds__(128, (MAX_NT <= 2 ? 6 : 4))
moe_nvfp4_stage1_mxf4_k(
    const uint32_t* __restrict__ X_q4,      // [M, 256]
    const uint32_t* __restrict__ X_s4,      // [M, 32]
    const float* __restrict__ X_tok_sc,     // [M]
    const uint4* __restrict__ W13_q,        // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,     // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,      // [256, 2]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,        // [M * 8, N_BLKS * 2] packed FP4 per expert-token
    uint32_t* __restrict__ inter_s4,        // [M * 8, N_BLKS / 4] packed ue4m3 bytes per expert-token
    int n_blks
) {
    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 64 * 32;
    const float ws2_g = W13_ws2[e * 2 + 0];
    const float ws2_u = W13_ws2[e * 2 + 1];

    constexpr int M_CAP = MAX_NT * 8;
    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_CAP];
    __shared__ uint32_t s_W[4][32][8];      // 4 KB (reused as float s_red[4][8][32]!)
    __shared__ uint32_t s_Ws[4][32];        // 512 B
    __shared__ uint32_t s_X[4][M_CAP][8];   // 2 KB (NT=2) or 4 KB (NT=4)
    __shared__ uint32_t s_Xs[4][M_CAP];     // 256 B or 512 B

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    float* my_r  = s_red + wid * 256;

    const int n_chunks = (cnt + M_CAP - 1) / M_CAP;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int c_base = ch * M_CAP;
        const int nc = min(M_CAP, cnt - c_base);
        if (tid < nc) s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c_base + tid);
        __syncthreads();

        auto flush_tile = [&](int c0_off, int nc_tile, const float g4[4], const float u4[4]) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = g4[0]; my_r[(t4 * 2 + 1) * 32 + gid]      = g4[1];
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = g4[2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = g4[3];
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = u4[0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = u4[1];
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = u4[2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = u4[3];
            __syncthreads();
            const int c = tid >> 4;    // 0..7
            const int col = tid & 15;  // 0..15 (16 contiguous SwiGLU outputs = 1 NVFP4 block!)
            float y = 0.0f;
            if (c < nc_tile) {
                const float sc_t = X_tok_sc[s_toks[c0_off + c]];
                const float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                                 s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * ws2_g * sc_t;
                const float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                 s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * ws2_u * sc_t;
                y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
            }
            float bmax = fabsf(y);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
            const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
            __nv_fp8_e4m3 sc_fp8(raw_sc);
            const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
            const float sc_f = static_cast<float>(sc_fp8);
            const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
            const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
            const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
            const uint32_t p0 = b2;
            const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
            const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
            const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
            if (c < nc_tile) {
                const int64_t row = static_cast<int64_t>(off_base + c_base + c0_off + c);
                if (col == 0 || col == 8) {
                    inter_q4[row * Q4_STRIDE + n_blk * 2 + (col >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
                if (col == 0) {
                    reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + n_blk] = sc_u8;
                }
            }
        };

        auto run_nt = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int M_T = NT * 8;
            float g_acc[NT][4], u_acc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                g_acc[t][0]=g_acc[t][1]=g_acc[t][2]=g_acc[t][3]=0.0f;
                u_acc[t][0]=u_acc[t][1]=u_acc[t][2]=u_acc[t][3]=0.0f;
            }
            #pragma unroll 1
            for (int k64 = wid; k64 < 32; k64 += 4) {
                const int64_t off0 = w_base + (k64 * 2) * 32 + lane;
                const uint4 wq0 = eng_ld_cs_u4(W13_q + off0);
                const uint4 wq1 = eng_ld_cs_u4(W13_q + off0 + 32);
                const uint16_t sp0 = eng_ld_cs_u16(W13_s + off0);
                const uint16_t sp1 = eng_ld_cs_u16(W13_s + off0 + 32);
                s_W[wid][lane][0] = wq0.x; s_W[wid][lane][1] = wq0.y; s_W[wid][lane][2] = wq0.z; s_W[wid][lane][3] = wq0.w;
                s_W[wid][lane][4] = wq1.x; s_W[wid][lane][5] = wq1.y; s_W[wid][lane][6] = wq1.z; s_W[wid][lane][7] = wq1.w;
                s_Ws[wid][lane] = (static_cast<uint32_t>(sp1) << 16) | static_cast<uint32_t>(sp0);

                #pragma unroll
                for (int m0 = 0; m0 < M_T; m0 += 4) {
                    const int ml = m0 + (lane >> 3);
                    const int c = lane & 7;
                    if (ml < nc) {
                        const int tok = s_toks[ml];
                        s_X[wid][ml][c] = X_q4[static_cast<int64_t>(tok) * 256 + k64 * 8 + c];
                        if (c == 0) s_Xs[wid][ml] = X_s4[static_cast<int64_t>(tok) * 32 + k64];
                    } else {
                        s_X[wid][ml][c] = 0u;
                        if (c == 0) s_Xs[wid][ml] = 0u;
                    }
                }
                __syncwarp();

                const uint32_t ga0 = s_W[wid][gid][t4],     ga1 = s_W[wid][gid + 8][t4];
                const uint32_t ga2 = s_W[wid][gid][4 + t4], ga3 = s_W[wid][gid + 8][4 + t4];
                const uint32_t gsa = (t4 == 0) ? s_Ws[wid][gid] : ((t4 == 1) ? s_Ws[wid][gid + 8] : 0u);
                const uint32_t ua0 = s_W[wid][16 + gid][t4],     ua1 = s_W[wid][24 + gid][t4];
                const uint32_t ua2 = s_W[wid][16 + gid][4 + t4], ua3 = s_W[wid][24 + gid][4 + t4];
                const uint32_t usa = (t4 == 0) ? s_Ws[wid][16 + gid] : ((t4 == 1) ? s_Ws[wid][24 + gid] : 0u);

                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint32_t b0 = s_X[wid][t * 8 + gid][t4];
                    const uint32_t b1 = s_X[wid][t * 8 + gid][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_Xs[wid][t * 8 + gid] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t * 8 < nc) flush_tile(t * 8, min(8, nc - t * 8), g_acc[t], u_acc[t]);
            }
        };

        if constexpr (MAX_NT == 1) {
            run_nt(EngIntTag<1>{});
        } else if constexpr (MAX_NT == 2) {
            if (nc <= 8) run_nt(EngIntTag<1>{});
            else         run_nt(EngIntTag<2>{});
        } else {
            if (nc <= 8)       run_nt(EngIntTag<1>{});
            else if (nc <= 16) run_nt(EngIntTag<2>{});
            else               run_nt(EngIntTag<4>{});
        }
        if (ch + 1 < n_chunks) __syncthreads();
    }
}

#ifndef Q4_MOE_PF_TILE_DEFINED
#define Q4_MOE_PF_TILE_DEFINED
struct MoePfTile {
    int32_t aidx;
    int32_t c0;
};
#endif

// ============================================================================
// Wave A3: Flattened 8-Warp M_TILE=256 Disaggregated NVFP4 (mxf4nvf4 479-TFLOPS) Prefill MoE!
//   - Eliminates Split-K=4 & M_CAP=32 weight re-reads: streams 15.8 GiB NVFP4 MoE weights ~1.01x!
//   - X_q4/s4 (4.5 MiB @ M=4096) & inter_q4/s4 (9.0 MiB @ M=4096) stay 100% L2-resident!
//   - Stage 2 accumulates weighted BF16x2 directly into L2-pinned y_buf (0 GB moe_slot_out traffic)!
//   - Block: 256 (2 N-warps x 4 M-warps, 64 tokens/warp = 64 FP32 accumulators, 2 CTAs/SM, STACK:0)!
// ============================================================================
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage1_pf256_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int n_sub = wid >> 2;    // 0..1 (2 n_blks per CTA)
    const int m_sub = wid & 3;     // 0..3 (4 M-warps x 64 tokens = 256 tokens/CTA!)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(256, cnt - c_base);
    if (nc <= 0) return;

    const int n_blk = blockIdx.x * 2 + n_sub;
    const bool valid_nb = (n_blk < n_blks);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;
    const float ws2_g = W13_ws2[e * 2 + 0];
    const float ws2_u = W13_ws2[e * 2 + 1];

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[256];       // 1,024 B
    __shared__ uint32_t s_W[2][32][8];     // 2,048 B
    __shared__ uint16_t s_Ws_h[2][32][2];  //   256 B
    __shared__ uint32_t s_X[256][9];       // 9,216 B ([0..7]=X_q4, [8]=X_s4, odd stride=0 bank conflicts; reused as warp float[256] epilogue!)

    if (tid < nc) {
        s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c_base + tid);
    }
    __syncthreads();

    const int m_off = m_sub * 64;
    const int nc_w  = max(0, min(64, nc - m_off));

    float g_acc[8][4], u_acc[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        if (m_sub < 2 && valid_nb) {
            const int64_t off = w_base + (k64 * 2 + m_sub) * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W13_q + off);
            const uint16_t sp = eng_ld_cs_u16(W13_s + off);
            const int c4 = m_sub * 4;
            s_W[n_sub][lane][c4 + 0] = wq.x;
            s_W[n_sub][lane][c4 + 1] = wq.y;
            s_W[n_sub][lane][c4 + 2] = wq.z;
            s_W[n_sub][lane][c4 + 3] = wq.w;
            s_Ws_h[n_sub][lane][m_sub] = sp;
        }

        for (int m0 = wid * 4; m0 < nc; m0 += 32) {
            const int ml = m0 + (lane >> 3);
            const int c  = lane & 7;
            if (ml < nc) {
                const int tok = s_toks[ml];
                s_X[ml][c] = X_q4[static_cast<int64_t>(tok) * 256 + k64 * 8 + c];
                if (c == 0) s_X[ml][8] = X_s4[static_cast<int64_t>(tok) * 32 + k64];
            }
        }
        __syncthreads();

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[n_sub][gid][t4],      ga1 = s_W[n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[n_sub][gid][4 + t4],  ga3 = s_W[n_sub][gid + 8][4 + t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[n_sub][16 + gid][t4],     ua1 = s_W[n_sub][24 + gid][t4];
            const uint32_t ua2 = s_W[n_sub][16 + gid][4 + t4], ua3 = s_W[n_sub][24 + gid][4 + t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_nb || nc_w <= 0) return;

    float* my_r = reinterpret_cast<float*>(&s_X[wid * 32][0]); // 288 floats available per warp (>= 256)
    const int c_sub = lane >> 4; // 0..1 (2 tokens processed in parallel across 32 lanes)
    const int col   = lane & 15; // 0..15 (exact 16-elem NVFP4 block!)

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_r[(t4 * 2 + 0) * 32 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 32 + gid]      = g_acc[t][1];
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = g_acc[t][3];
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = u_acc[t][1];
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = u_acc[t][3];
            __syncwarp();

            for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
                const int c = c_base2 + c_sub;
                float y = 0.0f;
                if (c < nc_tile) {
                    const int ci = m_off + t * 8 + c;
                    const float sc_t = X_tok_sc[s_toks[ci]];
                    const float g = my_r[c * 32 + col] * ws2_g * sc_t;
                    const float u = my_r[c * 32 + 16 + col] * ws2_u * sc_t;
                    y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                }
                float bmax = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                __nv_fp8_e4m3 sc_fp8(raw_sc);
                const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                const float sc_f = static_cast<float>(sc_fp8);
                const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                const uint32_t p0 = b2;
                const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                if (c < nc_tile) {
                    const int64_t row = static_cast<int64_t>(off_base + c_base + m_off + t * 8 + c);
                    if (col == 0 || col == 8) {
                        inter_q4[row * Q4_STRIDE + n_blk * 2 + (col >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    }
                    if (col == 0) {
                        reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + n_blk] = sc_u8;
                    }
                }
            }
        }
    }
}

// Grid: dim3(32, num_tile_slots), Block: 256 (2 N-warps = 64 output cols/CTA x 4 M-warps = 256 tokens/CTA!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_pf256_mxf4_k(
    const uint32_t* __restrict__ inter_q4,      // [M * 8, N_BLKS * 2]
    const uint32_t* __restrict__ inter_s4,      // [M * 8, N_BLKS / 4]
    const uint4* __restrict__ W2_q4,            // [256, 64, N_BLKS / 2, 32] uint4
    const uint16_t* __restrict__ W2_s4,         // [256, 64, N_BLKS / 2, 32] uint16_t
    const float* __restrict__ W2_ws2,           // [256]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16        // y_buf [M, 2048] if DIRECT_ATOMIC_Y else moe_slot_out [M*8, 2048]
) {
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int n_sub = wid >> 2;    // 0..1 (2 h_blks = 64 output cols/CTA)
    const int m_sub = wid & 3;     // 0..3 (4 M-warps x 64 tokens = 256 tokens/CTA)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(256, cnt - c_base);
    if (nc <= 0) return;

    const int h_blk = blockIdx.x * 2 + n_sub; // 0..63
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[256];       // 1,024 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : 256];
    __shared__ float    s_wts[256];        // 1,024 B
    __shared__ uint32_t s_W[2][32][8];     // 2,048 B
    __shared__ uint16_t s_Ws_h[2][32][2];  //   256 B
    __shared__ uint32_t s_I[256][9];       // 9,216 B ([0..7]=inter_q4, [8]=inter_s4; reused as warp float[256] epilogue!)

    if (tid < nc) {
        const int o = off_base + c_base + tid;
        s_toks[tid] = eng_ld_cg_i32(exp_toks + o);
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[tid] = eng_ld_cg_i32(exp_slots + o);
        }
        s_wts[tid] = eng_ld_cg_f32(exp_wts + o) * ws2;
    }
    __syncthreads();

    const int m_off = m_sub * 64;
    const int nc_w  = max(0, min(64, nc - m_off));

    float c0[8][4], c1[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        if (m_sub < 2) {
            const int64_t off = w_base + (k64 * 2 + m_sub) * 32 + lane;
            const uint4 wq = eng_ld_cs_u4(W2_q4 + off);
            const uint16_t sp = eng_ld_cs_u16(W2_s4 + off);
            const int c4 = m_sub * 4;
            s_W[n_sub][lane][c4 + 0] = wq.x;
            s_W[n_sub][lane][c4 + 1] = wq.y;
            s_W[n_sub][lane][c4 + 2] = wq.z;
            s_W[n_sub][lane][c4 + 3] = wq.w;
            s_Ws_h[n_sub][lane][m_sub] = sp;
        }

        for (int m0 = wid * 4; m0 < nc; m0 += 32) {
            const int ml = m0 + (lane >> 3);
            const int c  = lane & 7;
            if (ml < nc) {
                const int64_t row = static_cast<int64_t>(off_base + c_base + ml);
                s_I[ml][c] = inter_q4[row * Q4_STRIDE + k64 * 8 + c];
                if (c == 0) s_I[ml][8] = inter_s4[row * S4_STRIDE + k64];
            }
        }
        __syncthreads();

        if (nc_w > 0) {
            const uint32_t a0 = s_W[n_sub][gid][t4],      a1 = s_W[n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[n_sub][gid][4 + t4],  a3 = s_W[n_sub][gid + 8][4 + t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[n_sub][16 + gid][t4],     ba1 = s_W[n_sub][24 + gid][t4];
            const uint32_t ba2 = s_W[n_sub][16 + gid][4 + t4], ba3 = s_W[n_sub][24 + gid][4 + t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
        __syncthreads();
    }

    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[wid * 32][0]);
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4; // 0..1
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 32 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 32 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 32 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 32 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 32 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 32 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 32 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// ============================================================================
// Wave A3-v2: Double-Buffered cp.async.16 + ld.cs Register-Prefetched PF128_MXF4!
//   - Block: 256 (4 N-warps x 2 M-warps = 128 tokens x 64/128 cols per CTA -> gridDim.x = 8 in S1, 16 in S2!)
//   - Cuts L2 activation gathers & y_buf atomic contention IN HALF vs PF256_MXF4!
//   - Double-buffers BOTH s_X[2][128][12] (48B row = 16B-aligned + 0 bank conflicts!) & s_W[2][4][32][8]
//     -> ONLY 1 __syncthreads() per k64 step, 100% overlapping LPDDR5X W13/W2 + L2 X/I behind 16 mxf4nvf4 MMAs!
// ============================================================================
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage1_pf128_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;    // 0..3 (4 n_blks per CTA -> gridDim.y = 4 or 8!)
    const int m_sub = wid & 1;     // 0..1 (2 M-warps x 64 tokens = 128 tokens/CTA!)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(128, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + 128 < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = (n_blk < n_blks);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[128];                  //   512 B
    __shared__ uint32_t s_W[2][4][32][8];             // 8,192 B
    __shared__ uint16_t s_Ws_h[2][4][32][2];          // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][128][12];  // 12,288 B (48B row = 16B-aligned + 0 bank conflicts!)
    alignas(16) __shared__ uint4    s_xs[128][8];     // 16,384 B: full X_s4 [token, K64] stage (one coalesced pass!)

    if (tid < 128) {
        s_toks[tid] = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + tid) : 0;
    }
    __syncthreads();

    // Stage the whole X_s4 row set ONCE: consecutive threads read consecutive
    // 16B chunks of each 128B token row (100% sector utilization) instead of
    // 32 separate strided u32 reloads per token in the K loop.
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        s_xs[t][c] = v;
    }
    __syncthreads();

    const int m_off = m_sub * 64;
    const int nc_w  = max(0, min(64, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        const int cp_tok  = tid >> 1;
        const int cp_half = tid & 1;
        const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
        eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_xs[tid][0])[0] : 0u;
    uint4    pf_wq = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[8][4], u_acc[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < 128) s_X[cur_s][tid][8] = pf_xs;
        if (valid_nb) {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_xs[tid][0])[nxt_k] : 0u;
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid][4 + t4],  ga3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][16 + gid][t4],     ua1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ua3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < 128) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        float* my_r = reinterpret_cast<float*>(&s_X[0][0][0]) + wid * 288; // [8][36] = 9,216 B <= 12,288 B, 0 bank conflicts!
        const int c_sub = lane >> 4;
        const int col   = lane & 15;

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t * 8 < nc_w) {
                const int nc_tile = min(8, nc_w - t * 8);
                __syncwarp();
                my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
                my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
                __syncwarp();

                for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
                    const int c  = c_base2 + c_sub;
                    const int ci = m_off + t * 8 + c;
                    float y = 0.0f;
                    if (c < nc_tile) {
                        const float sc_t = s_tsc[ci];
                        const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                        const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                        y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                    }
                    float bmax = fabsf(y);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                    const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                    __nv_fp8_e4m3 sc_fp8(raw_sc);
                    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                    const float sc_f = static_cast<float>(sc_fp8);
                    const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                    const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                    const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                    const uint32_t p0 = b2;
                    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                    const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                    const uint32_t pq_lo = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    const uint32_t pq_hi = __shfl_down_sync(0xffffffffu, pq_lo, 8);
                    if (c < nc_tile && col == 0) {
                        const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
                        *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + n_blk * 2) = make_uint2(pq_lo, pq_hi);
                        s_sc_out[ci * 4 + n_sub] = sc_u8;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        } else {
            for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
                reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
            }
        }
    }
}

// Grid: dim3(16, num_tile_slots), Block: 256 (4 N-warps = 128 output cols/CTA x 2 M-warps = 128 tokens/CTA!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_pf128_mxf4_k(
    const uint32_t* __restrict__ inter_q4,      // [M * 8, N_BLKS * 2]
    const uint32_t* __restrict__ inter_s4,      // [M * 8, N_BLKS / 4]
    const uint4* __restrict__ W2_q4,            // [256, 64, N_BLKS / 2, 32] uint4
    const uint16_t* __restrict__ W2_s4,         // [256, 64, N_BLKS / 2, 32] uint16_t
    const float* __restrict__ W2_ws2,           // [256]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4; // 1 uint4 (N_BLKS=16) / 2 uint4 (N_BLKS=32) per token row

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;    // 0..3 (4 h_blks = 128 output cols/CTA -> gridDim.y = 16!)
    const int m_sub = wid & 1;     // 0..1 (2 M-warps x 64 tokens = 128 tokens/CTA)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(128, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + 128 < cnt);
    const int h_blk = blockIdx.y * 4 + n_sub; // 0..63
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[128];                  //   512 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : 128];
    __shared__ float    s_wts[128];                   //   512 B
    __shared__ uint32_t s_W[2][4][32][8];             // 8,192 B
    __shared__ uint16_t s_Ws_h[2][4][32][2];          // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][128][12];  // 12,288 B
    alignas(16) __shared__ uint4    s_is[128][S4_U4]; // 2,048 / 4,096 B: whole inter_s4 rows staged coalesced

    if (tid < nc) {
        const int o = off_base + c_base + tid;
        s_toks[tid] = eng_ld_cg_i32(exp_toks + o);
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[tid] = eng_ld_cg_i32(exp_slots + o);
        }
        s_wts[tid] = eng_ld_cg_f32(exp_wts + o) * ws2;
    }
    // inter_s4 rows [off_base+c_base .. +128) are fully contiguous -> copy as uint4 once
    // instead of re-reading one strided u32 per token on every K64 step.
    #pragma unroll
    for (int idx = tid; idx < 128 * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        s_is[t][c] = v;
    }
    __syncthreads();

    const int m_off   = m_sub * 64;
    const int nc_w    = max(0, min(64, nc - m_off));
    const int cp_ml   = tid >> 1; // 0..127
    const int cp_half = tid & 1;  // 0..1
    const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);

    auto issue_cp_I = [&](int slot, int k_idx) {
        const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
        eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_is[tid][0])[0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[8][4], c1[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < 128) s_I[cur_s][tid][8] = pf_is;
        {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_is[tid][0])[nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid][4 + t4],  a3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][16 + gid][t4],     ba1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ba3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288; // [8][36] = 9,216 B <= 12,288 B, 0 bank conflicts & 8B float2 aligned!
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// ============================================================================
// SQUAD-28: PF160 (160 tokens/CTA = 2 M-warps x 80 tokens = 10 m16n8k64 tiles/warp)
//   - kills the mu=128.0 ceil(cnt/128) cliff at M=4096 (mean assignments/expert = 128):
//     >55% of experts sit in [129..160] and no longer spawn a second nearly-empty CTA.
//   - Stage 1 SMEM: 45,696 B -> 2 CTAs/SM with carveout=100 and 80 FP32 acc regs/thread.
// ============================================================================
template <int N_BLKS = 32, bool W12 = false>
__global__ void __launch_bounds__(256, W12 ? 1 : 2)
moe_nvfp4_stage1_pf160_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 160;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = (n_blk < n_blks);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][12]; // 15,360 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 21,120 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs = (tid < nc) ? s_xs[tid][0] : 0u;
    uint4    pf_wq = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_X[cur_s][tid][8] = pf_xs;
        if (valid_nb) {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? s_xs[tid][nxt_k] : 0u;
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid + 32][t4], ga3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][gid + 16][t4], ua1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][gid + 48][t4], ua3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (blockIdx.y * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}

// W6 full 128-token CTA, activation padding supplied by issue_cp.
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
w6_pf128_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][12]; // 15,360 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 21,120 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs = (tid < nc) ? s_xs[tid][0] : 0u;
    uint4    pf_wq = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_X[cur_s][tid][8] = pf_xs;
        if (valid_nb) {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? s_xs[tid][nxt_k] : 0u;
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid + 32][t4], ga3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][gid + 16][t4], ua1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][gid + 48][t4], ua3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = s_X[cur_s][ml][t4];
                    const uint32_t b1 = s_X[cur_s][ml][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (blockIdx.y * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}

template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
w7cp2_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[2][4][2][32];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][8]; // 15,360 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 21,120 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Each lane stages one X and one W vector. Four lanes per warp
    // load the two adjacent scale half-planes for the 64-element K tile.
    constexpr int S = 2;
    const int cp_tok = tid >> 1, cp_half = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(X_q4 + int64_t(s_toks[cp_tok])*256) + cp_half;
    const int64_t wb = w_base + m_sub*32;
    auto issue = [&](int slot, int kk) {
        if (kk<32) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half^((cp_tok>>2)&1)],src+2*kk,cp_tok<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W13_q+wb+kk*64+lane,true);
            if (lane < 4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],W13_s+wb+kk*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid + 32][t4], ga3 = s_W[cur_s][n_sub][gid + 40][t4];
            const int lane_sc = gid + (t4&1)*8;
            const auto *ws = s_Ws_h[cur_s][n_sub];
            const uint32_t gsa = ws[0][lane_sc] | (uint32_t(ws[1][lane_sc])<<16);
            const uint32_t ua0 = s_W[cur_s][n_sub][gid + 16][t4], ua1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][gid + 48][t4], ua3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t usa = ws[0][16+lane_sc] | (uint32_t(ws[1][16+lane_sc])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0,b1;
                    eng_ldmatrix_x2(b0,b1,&s_X[cur_s][m_off+t*8+(lane&7)][4*(((lane>>3)^(lane>>2))&1)]);
                    const uint32_t sb = s_xs[ml][k64];
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (blockIdx.y * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}

template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
w7cp3_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   640 B
    alignas(16) __shared__ uint32_t s_W[3][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[3][4][2][32];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[3][M_TILE][8]; // 15,360 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 21,120 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Each lane stages one X and one W vector. Four lanes per warp
    // load the two adjacent scale half-planes for the 64-element K tile.
    constexpr int S = 3;
    const int cp_tok = tid >> 1, cp_half = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(X_q4 + int64_t(s_toks[cp_tok])*256) + cp_half;
    const int64_t wb = w_base + m_sub*32;
    auto issue = [&](int slot, int kk) {
        if (kk<32) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half^((cp_tok>>2)&1)],src+2*kk,cp_tok<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W13_q+wb+kk*64+lane,true);
            if (lane < 4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],W13_s+wb+kk*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid + 32][t4], ga3 = s_W[cur_s][n_sub][gid + 40][t4];
            const int lane_sc = gid + (t4&1)*8;
            const auto *ws = s_Ws_h[cur_s][n_sub];
            const uint32_t gsa = ws[0][lane_sc] | (uint32_t(ws[1][lane_sc])<<16);
            const uint32_t ua0 = s_W[cur_s][n_sub][gid + 16][t4], ua1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][gid + 48][t4], ua3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t usa = ws[0][16+lane_sc] | (uint32_t(ws[1][16+lane_sc])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0,b1;
                    eng_ldmatrix_x2(b0,b1,&s_X[cur_s][m_off+t*8+(lane&7)][4*(((lane>>3)^(lane>>2))&1)]);
                    const uint32_t sb = s_xs[ml][k64];
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (blockIdx.y * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
w7_pf128_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    const int w7_col = blockIdx.z * gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = w7_col * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][12]; // 15,360 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 21,120 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs = (tid < nc) ? s_xs[tid][0] : 0u;
    uint4    pf_wq = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_X[cur_s][tid][8] = pf_xs;
        if (valid_nb) {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? s_xs[tid][nxt_k] : 0u;
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid + 32][t4], ga3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][gid + 16][t4], ua1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][gid + 48][t4], ua3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = s_X[cur_s][ml][t4];
                    const uint32_t b1 = s_X[cur_s][ml][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(w7_col) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + w7_col * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + w7_col] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(w7_col) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (w7_col * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + w7_col * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}

// Grid: dim3(n_pf192_slots, 16), Block: 256 (4 N-warps x 2 M-warps = 192 tokens/CTA!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_pf192_mxf4_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 192;
    constexpr int M_WARP = 96;
    constexpr int N_TILES = M_WARP / 8; // 12
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? s_is[tid][0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_I[cur_s][tid][8] = pf_is;
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? s_is[tid][nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// Grid: dim3(n_pf160_slots, 16), Block: 256 (4 N-warps x 2 M-warps = 160 tokens/CTA!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true, bool W12 = false>
__global__ void __launch_bounds__(256, W12 ? 1 : 2)
moe_nvfp4_stage2_pf160_mxf4_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 160;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? s_is[tid][0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_I[cur_s][tid][8] = pf_is;
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? s_is[tid][nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// W6 full 128-token CTA, activation padding supplied by issue_cp.
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
w6_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + (cp_ml < nc ? cp_ml : 0));
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? s_is[tid][0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_I[cur_s][tid][8] = pf_is;
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? s_is[tid][nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = s_I[cur_s][ml][t4];
                    const uint32_t b1 = s_I[cur_s][ml][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
w7cp2_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;


    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[2][4][2][32];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][144][8];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Each lane stages one X and one W vector. Four lanes per warp
    // load the two adjacent scale half-planes for the 64-element K tile.
    constexpr int S = 2;
    const int cp_tok = tid >> 1, cp_half = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + int64_t(off_base+c_base+(cp_tok<nc?cp_tok:0))*Q4_STRIDE) + cp_half;
    const int64_t wb = w_base + m_sub*32;
    auto issue = [&](int slot, int kk) {
        if (kk<K64_STEPS) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_tok])[cp_half^((cp_tok>>2)&1)],src+2*kk,cp_tok<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W2_q4+wb+kk*64+lane,true);
            if (lane < 4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],W2_s4+wb+kk*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const int lane_sc = gid + (t4&1)*8;
            const auto *ws = s_Ws_h[cur_s][n_sub];
            const uint32_t sa0 = ws[0][lane_sc] | (uint32_t(ws[1][lane_sc])<<16);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = ws[0][16+lane_sc] | (uint32_t(ws[1][16+lane_sc])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0,b1;
                    eng_ldmatrix_x2(b0,b1,&s_I[cur_s][m_off+t*8+(lane&7)][4*(((lane>>3)^(lane>>2))&1)]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    if (nc_w <= 0) return;

    // S=2 reserves 144 rows per page, allowing 288 float values
    // per warp for the existing padded output transpose.
    static_assert(sizeof(s_I)>=8*288*sizeof(float));
    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
w7cp3_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;


    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[3][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[3][4][2][32];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[3][128][8];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Each lane stages one X and one W vector. Four lanes per warp
    // load the two adjacent scale half-planes for the 64-element K tile.
    constexpr int S = 3;
    const int cp_tok = tid >> 1, cp_half = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + int64_t(off_base+c_base+(cp_tok<nc?cp_tok:0))*Q4_STRIDE) + cp_half;
    const int64_t wb = w_base + m_sub*32;
    auto issue = [&](int slot, int kk) {
        if (kk<K64_STEPS) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_tok])[cp_half^((cp_tok>>2)&1)],src+2*kk,cp_tok<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W2_q4+wb+kk*64+lane,true);
            if (lane < 4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],W2_s4+wb+kk*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const int lane_sc = gid + (t4&1)*8;
            const auto *ws = s_Ws_h[cur_s][n_sub];
            const uint32_t sa0 = ws[0][lane_sc] | (uint32_t(ws[1][lane_sc])<<16);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = ws[0][16+lane_sc] | (uint32_t(ws[1][16+lane_sc])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0,b1;
                    eng_ldmatrix_x2(b0,b1,&s_I[cur_s][m_off+t*8+(lane&7)][4*(((lane>>3)^(lane>>2))&1)]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    if (nc_w <= 0) return;

    // S=2 reserves 144 rows per page, allowing 288 float values
    // per warp for the existing padded output transpose.
    static_assert(sizeof(s_I)>=8*288*sizeof(float));
    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
w7cp4_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;


    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[4][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[4][4][2][32];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[4][128][8];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Each lane stages one X and one W vector. Four lanes per warp
    // load the two adjacent scale half-planes for the 64-element K tile.
    constexpr int S = 4;
    const int cp_tok = tid >> 1, cp_half = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + int64_t(off_base+c_base+(cp_tok<nc?cp_tok:0))*Q4_STRIDE) + cp_half;
    const int64_t wb = w_base + m_sub*32;
    auto issue = [&](int slot, int kk) {
        if (kk<K64_STEPS) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_tok])[cp_half^((cp_tok>>2)&1)],src+2*kk,cp_tok<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W2_q4+wb+kk*64+lane,true);
            if (lane < 4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],W2_s4+wb+kk*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const int lane_sc = gid + (t4&1)*8;
            const auto *ws = s_Ws_h[cur_s][n_sub];
            const uint32_t sa0 = ws[0][lane_sc] | (uint32_t(ws[1][lane_sc])<<16);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = ws[0][16+lane_sc] | (uint32_t(ws[1][16+lane_sc])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0,b1;
                    eng_ldmatrix_x2(b0,b1,&s_I[cur_s][m_off+t*8+(lane&7)][4*(((lane>>3)^(lane>>2))&1)]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    if (nc_w <= 0) return;

    // S=2 reserves 144 rows per page, allowing 288 float values
    // per warp for the existing padded output transpose.
    static_assert(sizeof(s_I)>=8*288*sizeof(float));
    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

inline int w8_prefill_kmin(const char* value) {
    const int k = value ? atoi(value) : 5;
    return k < 4 ? 4 : (k > 8 ? 8 : k);
}

template <int N_BLKS, bool DIRECT_ATOMIC_Y=true, bool USE_L2_HINT=false>
__global__ void __launch_bounds__(256, 2)
w8_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const int w7_col = blockIdx.z * gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = w7_col * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + (cp_ml < nc ? cp_ml : 0));
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? s_is[tid][0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_I[cur_s][tid][8] = pf_is;
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? s_is[tid][nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = s_I[cur_s][ml][t4];
                    const uint32_t b1 = s_I[cur_s][ml][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;
    static_assert(N_BLKS == 32 && DIRECT_ATOMIC_Y);
    // Stripe the destination over grid.z. Keep its read-modify-write lines
    // resident while expert tiles stream through the same channel group.
    unsigned long long hot = 0ull;
    if constexpr (USE_L2_HINT) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    }
    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t*8 < nc_w) {
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            // Eight adjacent channels per lane. Four contiguous lanes cover
            // one 64-byte row. Atomicity and rounding remain per BF16 element.
            const int ci = m_off + t*8 + gid;
            if (ci < nc) {
                const int col = t4 * 8;
                const float wt = s_wts[ci];
                auto* out = out_bf16 + int64_t(s_toks[ci])*2048 + h_blk*32 + col;
                unsigned v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = *reinterpret_cast<const float2*>(my_o + gid*36 + col + j*2);
                    const auto pair = __floats2bfloat162_rn(f.x*wt, f.y*wt);
                    v[j] = *reinterpret_cast<const unsigned*>(&pair);
                }
                if constexpr (USE_L2_HINT) {
                    asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;"
                                 :: "l"(out), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "l"(hot) : "memory");
                } else {
                    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                                 :: "l"(out), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
                }
            }
        }
    }
}

template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 1)
w9_pf128_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int /*n_blks*/
) {
    static_assert(N_BLKS == 32);
    constexpr int n_blks = N_BLKS;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   512 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];   // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(4) __shared__ uint16_t s_Ws_h[2][4][32][2];            // 1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][8]; // 8,192 B
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 16,896 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half ^ ((cp_tok >> 2) & 1)], src + cp_half, cp_tok < nc);
        }
        const int wr = m_sub*32 + lane;
        eng_cp_async_cg_16(&s_W[slot][n_sub][wr][0], W13_q + w_base + k_idx*64 + wr, true);
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (valid_nb) {
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            // Each group of eight lanes supplies addresses for one 8x8 fragment.
            // Pair gate/up (S1) or both 16-column output halves (S2).
            const int wr = (lane & 15) + 2*(lane & 16);
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            eng_ldmatrix_x4(ga0, ga1, ga2, ga3, &s_W[cur_s][n_sub][wr][0]);
            eng_ldmatrix_x4(ua0, ua1, ua2, ua3, &s_W[cur_s][n_sub][wr+16][0]);
            const int sc_row = gid + 8*(t4 & 1);
            const auto* ws = reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][0][0]);
            const uint32_t gsa = ws[sc_row], usa = ws[16+sc_row];

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0, b1;
                    const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                    eng_ldmatrix_x2(b0, b1, &s_X[cur_s][m_off+t*8+(lane&7)][4*half]);
                    const uint32_t sb = s_xs[ml][k64];
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    }
}

template <int N_BLKS = 32, bool STRIPS=false>
__global__ void __launch_bounds__(256, 2)
w10_pf128_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int /*n_blks*/, int pitch=0
) {
    static_assert(N_BLKS == 32);
    constexpr int n_blks = N_BLKS;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    const int col = blockIdx.z*gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = col * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int w_base = (e * n_blks + n_blk) * (64 * 32);

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                        //    512 B
    alignas(16) __shared__ uint32_t s_W[2][2][4][64][4];       // 16,384 B (K128 2-stage)
    alignas(16) __shared__ uint16_t s_Ws_h[2][2][4][2][32];    //  2,048 B (16B-aligned cp.async!)
    alignas(16) __shared__ uint32_t s_X[2][2][M_TILE][8];      // 16,384 B
    alignas(16) __shared__ uint32_t s_xs[2][M_TILE][2];        //  2,048 B (8B cp.async per tok!)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // W13 is 288 MiB per layer. Hint streaming for those lines, leaving
    // the gathered 9 MiB of X and scales at normal priority for M=8192.
    auto issue_k128 = [&](int slot, int k128) {
        const int cp_tok  = tid >> 1;
        const int cp_half = tid & 1;
        const int wr = m_sub * 32 + lane;
        const int xrow = s_toks[cp_tok];
        unsigned long long cold = 0;
        if (!cache_w_l2) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int k_idx = k128 * 2 + sub;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + xrow * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][sub][cp_tok])[cp_half ^ ((cp_tok >> 2) & 1)], src + cp_half, cp_tok < nc);
            const unsigned dst = unsigned(__cvta_generic_to_shared(&s_W[slot][sub][n_sub][wr][0]));
            if (cache_w_l2) {
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                             :: "r"(dst), "l"(W13_q + w_base + k_idx * 64 + wr) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                             :: "r"(dst), "l"(W13_q + w_base + k_idx * 64 + wr), "r"(16), "l"(cold) : "memory");
            }
            if (lane < 4) {
                eng_cp_async_cg_16(&s_Ws_h[slot][sub][n_sub][m_sub][lane * 8],
                                   W13_s + w_base + (k_idx * 2 + m_sub) * 32 + lane * 8, true);
            }
        }
        if (tid < M_TILE) {
            const unsigned dxs = unsigned(__cvta_generic_to_shared(&s_xs[slot][tid][0]));
            const void* sxs = X_s4 + s_toks[tid] * 32 + k128 * 2;
            asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;"
                         :: "r"(dxs), "l"(sxs), "r"(tid < nc ? 8 : 0) : "memory");
        }
        eng_cp_async_commit();
    };

    issue_k128(0, 0);

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k128 = 0; k128 < 16; ++k128) {
        const int cur_s = k128 & 1;
        eng_cp_async_wait<0>();
        __syncthreads();

        if (k128 + 1 < 16) {
            issue_k128(cur_s ^ 1, k128 + 1);
        }

        if (valid_nb && nc_w > 0) {
            const int wr = (lane & 15) + 2*(lane & 16);
            const int sc_row = gid + 8*(t4 & 1);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                eng_ldmatrix_x4(ga0, ga1, ga2, ga3, &s_W[cur_s][sub][n_sub][wr][0]);
                eng_ldmatrix_x4(ua0, ua1, ua2, ua3, &s_W[cur_s][sub][n_sub][wr+16][0]);
                const auto* ws = s_Ws_h[cur_s][sub][n_sub];
                const uint32_t gsa = ws[0][sc_row] | (uint32_t(ws[1][sc_row]) << 16);
                const uint32_t usa = ws[0][sc_row+16] | (uint32_t(ws[1][sc_row+16]) << 16);

                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) {
                    if (t < 4 || nc_w > 32) {
                        const int ml = m_off + t * 8 + gid;
                        uint32_t b0, b1;
                        const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                        eng_ldmatrix_x2(b0, b1, &s_X[cur_s][sub][m_off+t*8+(lane&7)][4*half]);
                        const uint32_t sb = s_xs[cur_s][ml][sub];
                        sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                        sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                    }
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_X[0][0][0][0]); // 16,384 B >= 4,096 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            // For a fixed K64 column, adjacent route slots now occupy
            // adjacent 32-byte sectors. The total capacity is still M*8*256 bytes.
            const int64_t off = STRIPS ? (row + int64_t(pitch)*col)*8 : row*Q4_STRIDE + col*8;
            reinterpret_cast<uint4*>(inter_q4 + off)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + col] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    }
}

template <int N_BLKS, bool DIRECT_ATOMIC_Y=true>
__global__ void __launch_bounds__(256, 2)
w9_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const int w7_col = blockIdx.z * gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = w7_col * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   512 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   512 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    alignas(4) __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][8];  // 8,192 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + (cp_ml < nc ? cp_ml : 0));
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half ^ ((cp_ml >> 2) & 1)], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            // Each group of eight lanes supplies addresses for one 8x8 fragment.
            // Pair gate/up (S1) or both 16-column output halves (S2).
            const int wr = (lane & 15) + 2*(lane & 16);
            uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur_s][n_sub][wr][0]);
            eng_ldmatrix_x4(ba0, ba1, ba2, ba3, &s_W[cur_s][n_sub][wr+16][0]);
            const int sc_row = gid + 8*(t4 & 1);
            const auto* ws = reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][0][0]);
            const uint32_t sa0 = ws[sc_row], sa1 = ws[16+sc_row];

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0, b1;
                    const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                    eng_ldmatrix_x2(b0, b1, &s_I[cur_s][m_off+t*8+(lane&7)][4*half]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;
    static_assert(N_BLKS == 32 && DIRECT_ATOMIC_Y);
    // A lane owns one channel for two adjacent tokens in each of four
    // 8x8 fragments. Scale in FP32 before transpose, then store rounded BF16
    // pairs directly. Alternate 512 B banks to need only one sync per step.
    static_assert(sizeof(s_I) == 8*2*32*sizeof(uint4));
    auto* warp_scratch = reinterpret_cast<uint4*>(&s_I[0][0][0]) + wid*64;
    const int mat = lane >> 3;
    const int put = 8*mat + ((lane & 7) ^ (2*mat));
    const int get = 8*t4 + (gid ^ (2*t4));
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t*8 < nc_w) {
            const int base = m_off + t*8;
            const float w0 = s_wts[base + 2*t4];
            const float w1 = s_wts[base + 2*t4 + 1];
            auto pair = [&](float a, float b) {
                const auto v = __floats2bfloat162_rn(a*w0, b*w1);
                return *reinterpret_cast<const uint32_t*>(&v);
            };
            auto* slot = warp_scratch + (t & 1)*32;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(slot + put));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                :: "r"(dst), "r"(pair(c0[t][0], c0[t][1])), "r"(pair(c0[t][2], c0[t][3])),
                   "r"(pair(c1[t][0], c1[t][1])), "r"(pair(c1[t][2], c1[t][3])) : "memory");
            __syncwarp();
            const int ci = base + gid;
            if (ci < nc) {
                const uint4 v = slot[get];
                auto* out = out_bf16 + int64_t(s_toks[ci])*2048 + h_blk*32 + t4*8;
                asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                             :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
        }
    }
}

// hist[s][e] is the global *exclusive* expert offset for token shard s,
// where a W7 shard has 128 tokens. The ordering within a shard can vary.
// Each block schedules one contiguous set of shards, leaving S1 untouched.
// int4 = expert, global start, valid count, reserved. Invalid slots use count 0.
__global__ void w10_s2_plan_k(const int* __restrict__ hist, const int* __restrict__ counts,
                              int4* __restrict__ plan, int rows, int slots) {
    const int e = threadIdx.x;
    const int start = blockIdx.x*rows;
    const int lo = hist[(start/128)*256+e];
    const int hi = (blockIdx.x+1 < gridDim.x) ? hist[((start+rows)/128)*256+e] : hist[e]+counts[e];
    const int n = hi-lo;
    const int tiles = (n+127)/128;
    const int lane = e&31, warp = e>>5;
    __shared__ int totals[8];
    int x = tiles;
    #pragma unroll
    for (int d=1; d<32; d*=2) {
        const int v = __shfl_up_sync(0xffffffff, x, d);
        if (lane>=d) x+=v;
    }
    if (lane==31) totals[warp]=x;
    __syncthreads();
    int u = lane<8 ? totals[lane] : 0;
    #pragma unroll
    for (int d=1; d<8; d*=2) {
        const int v = __shfl_up_sync(0xffffffff, u, d);
        if (lane>=d) u+=v;
    }
    const int first = x-tiles+__shfl_sync(0xffffffff, u, (warp+31)&31);
    const int live = __shfl_sync(0xffffffff, u, 7);
    auto* dst = plan + blockIdx.x*slots;
    for (int i=0; i<tiles; ++i) {
        dst[first+i]=make_int4(e,lo+128*i,min(n-128*i,128),0);
    }
    for (int i=live+e; i<slots; i+=256) dst[i]=make_int4(0,0,0,0);
}

template <bool KEEP_Y, bool STRIPS=false>
__global__ void __launch_bounds__(256, 2)
w10_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const int4* __restrict__ plan,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16, int pitch=0
) {
    constexpr int N_BLKS = 32, S = 3;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const int g = gridDim.x;
    const int z = blockIdx.z;
    const int win = (z*g)>>4;
    const int col = (z*g+blockIdx.x)&15;
    // Reverse alternating stripes so boundary tiles can reuse activations.
    const int idx = (z&1) ? gridDim.y-1-blockIdx.y : blockIdx.y;
    const int4 tile = plan[win*gridDim.y + idx];
    const int e = tile.x, off_base = tile.y, nc = tile.z;
    if (!nc) return;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int h_blk = col * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   512 B
    __shared__ float    s_wts[M_TILE];                   //   512 B
    alignas(16) __shared__ uint32_t s_W[S][4][64][4];    // S x 4 KiB (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[S][4][2][32]; // S x 512 B
    alignas(16) __shared__ uint32_t s_I[S][M_TILE][8]; // S x 4 KiB
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Pipeline all three input arrays. One 16-byte move per lane for
    // each operand and four more per warp for W2 scales. The scale words
    // for the two 32-wide halves are packed separately in the sidecar.
    const int mi = tid >> 1, half_i = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + int64_t(off_base+(mi<nc?mi:0))*(STRIPS ? 8 : Q4_STRIDE)) + half_i;
    const int64_t wb = w_base+m_sub*32;
    auto issue = [&](int slot, int k) {
        if (k<K64_STEPS) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][mi])[half_i^((mi>>2)&1)],
                                src+2*k*(STRIPS ? pitch : 1), mi<nc);
            eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W2_q4+wb+k*64+lane,true);
            if (lane<4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],
                                           W2_s4+wb+k*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);
    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (nc_w > 0) {
            // Each group of eight lanes supplies addresses for one 8x8 fragment.
            // Pair gate/up (S1) or both 16-column output halves (S2).
            const int wr = (lane & 15) + 2*(lane & 16);
            uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur_s][n_sub][wr][0]);
            eng_ldmatrix_x4(ba0, ba1, ba2, ba3, &s_W[cur_s][n_sub][wr+16][0]);
            const int sc_row = gid + 8*(t4 & 1);
            const auto* ws = s_Ws_h[cur_s][n_sub];
            const uint32_t sa0 = ws[0][sc_row] | (uint32_t(ws[1][sc_row])<<16);
            const uint32_t sa1 = ws[0][sc_row+16] | (uint32_t(ws[1][sc_row+16])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0, b1;
                    const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                    eng_ldmatrix_x2(b0, b1, &s_I[cur_s][m_off+t*8+(lane&7)][4*half]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    if (nc_w <= 0) return;
    unsigned long long hot = 0;
    if constexpr (KEEP_Y)
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    // A lane owns one channel for two adjacent tokens in each of four
    // 8x8 fragments. Scale in FP32 before transpose, then store rounded BF16
    // pairs directly. Alternate 512 B banks to need only one sync per step.
    static_assert(sizeof(s_I) >= 8*2*32*sizeof(uint4));
    auto* warp_scratch = reinterpret_cast<uint4*>(&s_I[0][0][0]) + wid*64;
    const int mat = lane >> 3;
    const int put = 8*mat + ((lane & 7) ^ (2*mat));
    const int get = 8*t4 + (gid ^ (2*t4));
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t*8 < nc_w) {
            const int base = m_off + t*8;
            const float w0 = s_wts[base + 2*t4];
            const float w1 = s_wts[base + 2*t4 + 1];
            auto pair = [&](float a, float b) {
                const auto v = __floats2bfloat162_rn(a*w0, b*w1);
                return *reinterpret_cast<const uint32_t*>(&v);
            };
            auto* slot = warp_scratch + (t & 1)*32;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(slot + put));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                :: "r"(dst), "r"(pair(c0[t][0], c0[t][1])), "r"(pair(c0[t][2], c0[t][3])),
                   "r"(pair(c1[t][0], c1[t][1])), "r"(pair(c1[t][2], c1[t][3])) : "memory");
            __syncwarp();
            const int ci = base + gid;
            if (ci < nc) {
                const uint4 v = slot[get];
                auto* out = out_bf16 + int64_t(s_toks[ci])*2048 + h_blk*32 + t4*8;
                if constexpr (KEEP_Y) {
                    asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;"
                                 :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hot) : "memory");
                } else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                             :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
        }
    }
}

// Reuse the disaggregated prefill scratch after w7_buckets. The first
// 256*ceil(M/128) int32s hold the W7 histogram. A plan uses at most
// (rows/16 + 256) int4s per window, even with all 256 experts active.
inline void w10_s2_launch(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const float* weights, __nv_bfloat16* out, int M, int group, int mode, cudaStream_t stream) {
    const int rows = (mode>=2048 && mode<M) ? mode : M;
    const int windows = (M+rows-1)/rows;
    const int slots = rows/16+256;
    int4* plan = reinterpret_cast<int4*>(hist+((M+127)/128)*256);
    w10_s2_plan_k<<<windows,256,0,stream>>>(hist,counts,plan,rows,slots);
    const dim3 grid(group,slots,windows*(16/group));
    if (mode==2) {
        w10_pf128_s2_k<false><<<grid,256,0,stream>>>(iq,is,wq,ws,wt,plan,tok,weights,out);
    } else {
        w10_pf128_s2_k<true><<<grid,256,0,stream>>>(iq,is,wq,ws,wt,plan,tok,weights,out);
    }
}

template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
w11_pf128_s1_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int /*n_blks*/
) {
    static_assert(N_BLKS == 32);
    constexpr int n_blks = N_BLKS;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    const int col = blockIdx.z*gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    constexpr int S=3;
    const int n_blk = col * 4 + n_sub;
    const bool valid_nb = true; // TP1: 8 groups of four blocks
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                 //   512 B
    alignas(16) __shared__ uint32_t s_W[S][4][64][4]; // (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[S][4][2][32];
    alignas(16) __shared__ uint32_t s_X[S][M_TILE][8];
    alignas(16) __shared__ uint32_t s_xs[M_TILE][33];   // 16,896 B (MOE-1 coprime stride eliminates 32-way bank conflicts)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 256) {
        const int t = idx >> 3, c = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[c];
        uint32_t* p_xs = s_xs[t] + 4 * c;
        p_xs[0] = v.x; p_xs[1] = v.y; p_xs[2] = v.z; p_xs[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // W13 is 288 MiB per layer. Hint streaming for those lines, leaving
    // the gathered 9 MiB of X and scales at normal priority for M=8192.
    unsigned long long cold;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half ^ ((cp_tok >> 2) & 1)], src + cp_half, cp_tok < nc);
        }
        const int wr = m_sub*32 + lane;
        const unsigned dst = unsigned(__cvta_generic_to_shared(&s_W[slot][n_sub][wr][0]));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                     :: "r"(dst), "l"(W13_q + w_base + k_idx*64 + wr), "r"(16), "l"(cold) : "memory");
        if (lane<4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],
            W13_s + w_base + k_idx*64 + m_sub*32 + lane*8,true);
    };
    issue_cp_X(0,0);
    eng_cp_async_commit();
    issue_cp_X(1,1);
    eng_cp_async_commit();

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        if (k64+S-1<32) issue_cp_X((k64+S-1)%S,k64+S-1);
        eng_cp_async_commit();
        if (valid_nb && nc_w > 0) {
            // Each group of eight lanes supplies addresses for one 8x8 fragment.
            // Pair gate/up (S1) or both 16-column output halves (S2).
            const int wr = (lane & 15) + 2*(lane & 16);
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            eng_ldmatrix_x4(ga0, ga1, ga2, ga3, &s_W[cur_s][n_sub][wr][0]);
            eng_ldmatrix_x4(ua0, ua1, ua2, ua3, &s_W[cur_s][n_sub][wr+16][0]);
            const int sc_row = gid + 8*(t4 & 1);
            const auto* ws = s_Ws_h[cur_s][n_sub];
            const uint32_t gsa = ws[0][sc_row] | (uint32_t(ws[1][sc_row])<<16);
            const uint32_t usa = ws[0][sc_row+16] | (uint32_t(ws[1][sc_row+16])<<16);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0, b1;
                    const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                    eng_ldmatrix_x2(b0, b1, &s_X[cur_s][m_off+t*8+(lane&7)][4*half]);
                    const uint32_t sb = s_xs[ml][k64];
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_xs[0][0]); // 20,480 B >= 5,120 B (coalesces sparse S1 stores!)
    if (tid < nc)  s_tsc[tid] = X_tok_sc[s_toks[tid]];
    if (tid < M_TILE) reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        // gid = lane/4, t4 = lane%4. Each lane owns columns gid and gid+8.
        #pragma unroll
        for (int t=0; t<N_TILES; ++t) {
            if (8*t < nc_w) { // warp uniform
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    const int ci = m_off + t*8 + 2*t4 + p;
                    const float sc = ci<nc ? s_tsc[ci] : 0.f;
                    const float gl = g_acc[t][p] * ws2_g * sc;
                    const float gh = g_acc[t][p+2] * ws2_g * sc;
                    const float ul = u_acc[t][p] * ws2_u * sc;
                    const float uh = u_acc[t][p+2] * ws2_u * sc;
                    const float yl = (eng_silu(gl) * ul) * (1.f / SM120_INTER_S2);
                    const float yh = (eng_silu(gh) * uh) * (1.f / SM120_INTER_S2);
                    float am = fmaxf(fabsf(yl),fabsf(yh));
                    #pragma unroll
                    for (int o=16; o>=4; o>>=1)
                        am = fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
                    __nv_fp8_e4m3 s8(fminf(fmaxf(am*(1.f/6.f),0.f),448.f));
                    const float sf = static_cast<float>(s8);
                    const uint32_t pair = sm120_cvt_f32x2_e2m1x2(
                        sf>0.f ? yl/sf : 0.f, sf>0.f ? yh/sf : 0.f);
                    uint32_t z = (pair & 15u) | ((pair & 240u)<<12);
                    z |= __shfl_xor_sync(0xffffffffu,z,4)<<4;
                    z |= __shfl_xor_sync(0xffffffffu,z,8)<<8;
                    const uint32_t h = __shfl_xor_sync(0xffffffffu,z,16);
                    if (gid==0 && ci<nc) {
                        s_q4_out[ci*4+n_sub] = make_uint2(
                            __byte_perm(z,h,0x5410),__byte_perm(z,h,0x7632));
                        s_sc_out[ci*4+n_sub] = s8.__x;
                    }
                }
            }
        }
    }
    __syncthreads();
    {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + col * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + col] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    }
}

template <bool QUEUE, bool STRIPS=false, int GROUP=4, bool COLD=false, bool PER_SLOT=false, bool TILED=false, bool PAIR_SUM=false, bool F16_OUT=false>
__global__ void __launch_bounds__(256, 2)
w11_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const int4* __restrict__ plan,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int* __restrict__ counter, int slots, int pitch=0,
    const int32_t* __restrict__ exp_slots=nullptr, int first=0, int lg=0,
    float f16_scale=1.0f
) {
    constexpr int N_BLKS = 32, S = 4;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    constexpr bool KEEP_Y=true;
    __shared__ int next;
    int job = blockIdx.x;
    do {
    // Retain the same alternating traversal for each output stripe.
    static_assert(GROUP==2 || GROUP==4 || GROUP==8);
    int col, idx;
    if constexpr (TILED) {
        static_assert(!QUEUE && PER_SLOT && STRIPS);
        // One launch per contiguous range of 2^lg output tiles. Alternate
        // expert traversal to reuse the most recent S1 input rows in L2.
        col = first + (job & ((1<<lg)-1));
        const int y = job >> lg;
        idx = ((first>>lg)&1) ? slots-1-y : y;
    } else {
        const int stripe = (job/GROUP)/slots;
        col = stripe*GROUP + job%GROUP;
        const int y = job/GROUP-stripe*slots;
        idx = (stripe&1) ? slots-1-y : y;
    }
    const int4 tile = plan[idx];
    const int e = tile.x, off_base = tile.y, nc = tile.z;
    if constexpr (QUEUE) {
        if (threadIdx.x==0) next=atomicAdd(counter,1)+gridDim.x;
    }
    if (nc) {
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int h_blk = col * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2 * (F16_OUT ? f16_scale : 1.0f);

    __shared__ int32_t  s_toks[M_TILE];                  //   512 B
    __shared__ float    s_wts[M_TILE];                   //   512 B
    alignas(16) __shared__ uint32_t s_W[S][4][64][4];    // S x 4 KiB (MOE-2 zero-bank-conflict fragment stride)
    alignas(16) __shared__ uint16_t s_Ws_h[S][4][2][32]; // S x 512 B
    alignas(16) __shared__ uint32_t s_I[S][M_TILE][8]; // S x 4 KiB
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    // Pipeline all three input arrays. One 16-byte move per lane for
    // each operand and four more per warp for W2 scales. The scale words
    // for the two 32-wide halves are packed separately in the sidecar.
    const int mi = tid >> 1, half_i = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + int64_t(off_base+(mi<nc?mi:0))*(STRIPS ? 8 : Q4_STRIDE)) + half_i;
    const int64_t wb = w_base+m_sub*32;
    unsigned long long cold = 0;
    if constexpr (COLD)
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    auto issue = [&](int slot, int k) {
        if (k<K64_STEPS) {
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][mi])[half_i^((mi>>2)&1)],
                                src+2*k*(STRIPS ? pitch : 1), mi<nc);
            if constexpr (COLD) {
                const unsigned dst = unsigned(__cvta_generic_to_shared(&s_W[slot][n_sub][m_sub*32+lane][0]));
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                    :: "r"(dst), "l"(W2_q4+wb+k*64+lane), "r"(16), "l"(cold) : "memory");
            } else eng_cp_async_cg_16(&s_W[slot][n_sub][m_sub*32+lane][0],W2_q4+wb+k*64+lane,true);
            if (lane<4) eng_cp_async_cg_16(&s_Ws_h[slot][n_sub][m_sub][lane*8],
                                           W2_s4+wb+k*64+lane*8,true);
        }
        eng_cp_async_commit();
    };
    #pragma unroll
    for (int i=0; i<S-1; ++i) issue(i,i);
    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + t;
        int row = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        // The W7 scatter is free to permute rows inside an expert bucket.
        // Recover the original (token, rank) before writing BF16 rows.
        if constexpr (PER_SLOT) {
            if (t < nc) row = 8*row + eng_ld_cg_i32(exp_slots + o);
            // 8*M offsets for the expanded plane become 4*M here.
            if constexpr (PAIR_SUM) row >>= 1;
        }
        s_toks[t] = row;
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }


    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 % S;
        eng_cp_async_wait<S-2>();
        __syncthreads();
        issue((k64+S-1)%S,k64+S-1);
        if (nc_w > 0) {
            // Each group of eight lanes supplies addresses for one 8x8 fragment.
            // Pair gate/up (S1) or both 16-column output halves (S2).
            const int wr = (lane & 15) + 2*(lane & 16);
            uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur_s][n_sub][wr][0]);
            eng_ldmatrix_x4(ba0, ba1, ba2, ba3, &s_W[cur_s][n_sub][wr+16][0]);
            const int sc_row = gid + 8*(t4 & 1);
            const auto* ws = s_Ws_h[cur_s][n_sub];
            const uint32_t sa0 = ws[0][sc_row] | (uint32_t(ws[1][sc_row])<<16);
            const uint32_t sa1 = ws[0][sc_row+16] | (uint32_t(ws[1][sc_row+16])<<16);
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    uint32_t b0, b1;
                    const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                    eng_ldmatrix_x2(b0, b1, &s_I[cur_s][m_off+t*8+(lane&7)][4*half]);
                    const uint32_t sb = s_is[ml][k64];
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    // Inactive warps still reach the queue barrier.
    unsigned long long hot = 0;
    if constexpr (KEEP_Y)
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    // A lane owns one channel for two adjacent tokens in each of four
    // 8x8 fragments. Scale in FP32 before transpose, then store rounded BF16
    // pairs directly. Alternate 512 B banks to need only one sync per step.
    static_assert(sizeof(s_I) >= 8*2*32*sizeof(uint4));
    auto* warp_scratch = reinterpret_cast<uint4*>(&s_I[0][0][0]) + wid*64;
    const int mat = lane >> 3;
    const int put = 8*mat + ((lane & 7) ^ (2*mat));
    const int get = 8*t4 + (gid ^ (2*t4));
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t*8 < nc_w) {
            const int base = m_off + t*8;
            const float w0 = s_wts[base + 2*t4];
            const float w1 = s_wts[base + 2*t4 + 1];
            auto pair = [&](float a, float b) {
                if constexpr (F16_OUT) {
                    const auto v = __floats2half2_rn(a*w0, b*w1);
                    return *reinterpret_cast<const uint32_t*>(&v);
                } else {
                    const auto v = __floats2bfloat162_rn(a*w0, b*w1);
                    return *reinterpret_cast<const uint32_t*>(&v);
                }
            };
            auto* slot = warp_scratch + (t & 1)*32;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(slot + put));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                :: "r"(dst), "r"(pair(c0[t][0], c0[t][1])), "r"(pair(c0[t][2], c0[t][3])),
                   "r"(pair(c1[t][0], c1[t][1])), "r"(pair(c1[t][2], c1[t][3])) : "memory");
            __syncwarp();
            const int ci = base + gid;
            if (ci < nc) {
                const uint4 v = slot[get];
                auto* out = out_bf16 + int64_t(s_toks[ci])*2048 + h_blk*32 + t4*8;
                if constexpr (TILED) {
                    auto* dst = out_bf16 + (int64_t(s_toks[ci])<<(7+lg))
                              + h_blk*32 - first*128 + t4*8;
                    if constexpr (PAIR_SUM) {
                        asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;"
                            :: "l"(dst),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(hot) : "memory");
                    } else {
                        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                            :: "l"(dst),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(hot) : "memory");
                    }
                } else if constexpr (PER_SLOT) {
                    *reinterpret_cast<uint4*>(out) = v;
                } else if constexpr (F16_OUT) {
                    asm volatile("red.global.L2::cache_hint.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4}, %5;"
                                 :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hot) : "memory");
                } else if constexpr (KEEP_Y) {
                    asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;"
                                 :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hot) : "memory");
                } else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                             :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
        }
    }
    }
    if constexpr (QUEUE) {
        __syncthreads();
        job=next;
        __syncthreads();
    } else break;
    } while (job<16*slots);
}


// At most two routes update each zero-initialized BF16 cell. The first
// addition to +0 preserves any finite BF16 contribution exactly, and the
// second is commutative. Missing routes leave a zero contribution. Fold
// adjacent rank pairs in a fixed order in FP32, including the shared term.
// Each thread clears the same vectors it consumed before reusing the tile.
template<int PLANES>
__global__ void rc17_add_pairs_k(uint4* __restrict__ pairs,
        uint4* __restrict__ y, int first, int M, int lg, bool last) {
    const int t = blockIdx.x*256 + threadIdx.x;
    const int m = t >> (4+lg);
    if (m >= M) return;
    const int width = 16<<lg;
    const int col = t & (width-1);
    auto* out = y + m*256 + first*16 + col;
    uint4 sum[PLANES*4];
    #pragma unroll
    for (int i=0; i<PLANES*4; ++i)
        sum[i] = pairs[((m+(i/4)*M)*4 + i%4)*width + col];
    if (first+(1<<lg)<16) {
        unsigned long long hot;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
        #pragma unroll
        for (int i=0; i<PLANES*4; ++i) {
            auto* dst = pairs + ((m+(i/4)*M)*4 + i%4)*width + col;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%2,%2,%2,%2}, %1;"
                :: "l"(dst),"l"(hot),"r"(0u) : "memory");
        }
    }
    if (last && m!=M-1) return;
    const uint4 seed = *out;
    uint4 result;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&seed)[j]);
        #pragma unroll
        for (int i=0; i<PLANES*4; ++i) {
            const auto b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&sum[i])[j]);
            a.x += b.x;
            a.y += b.y;
        }
        reinterpret_cast<__nv_bfloat162*>(&result)[j] = __floats2bfloat162_rn(a.x,a.y);
    }
    *out = result;
}

inline void rc17_s2_pairs(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const int* rank, const float* weights, __nv_bfloat16* buf, int M,
        __nv_bfloat16* y, int width, cudaStream_t stream, bool expanded=false, bool last=false) {
    const int rows = expanded ? 2*M : M;
    const int slots = rows/16+256;
    int4* plan = reinterpret_cast<int4*>(hist+((rows+127)/128)*256);
    const int lg = width==128 ? 0 : width==256 ? 1 : width==512 ? 2 : width==1024 ? 3 : 4;
    ENG_CUDA_CHECK(cudaMemsetAsync(buf,0,size_t(rows)*4*width*sizeof(*buf),stream));
    w10_s2_plan_k<<<1,256,0,stream>>>(hist,counts,plan,rows,slots);
    auto* sums = reinterpret_cast<uint4*>(buf);
    auto* out = reinterpret_cast<uint4*>(y);
    for (int first=0; first<16; first+=1<<lg) {
        w11_pf128_s2_k<false,true,4,true,true,true,true><<<(slots<<lg),256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,buf,nullptr,slots,8*rows,rank,first,lg);
        const int n = ((M<<lg)+15)/16;
        if (expanded)
            rc17_add_pairs_k<2><<<n,256,0,stream>>>(sums,out,first,M,lg,last);
        else
            rc17_add_pairs_k<1><<<n,256,0,stream>>>(sums,out,first,M,lg,last);
    }
}

// Ordered reduction starts with the already gated shared term in y_buf.
// Each lane accumulates eight adjacent channels in FP32, always in router
// rank order. Never read a slot for a skipped expert, including padded
// second waves. Only the live row is touched on a compacted last layer.
__device__ __forceinline__ void rc17_sum_ranks(const int* __restrict__ ids,
        const __nv_bfloat16* __restrict__ slots, uint4* __restrict__ out, int m, int col, int width) {
    const uint4 seed = *out;
    float2 acc[4];
    #pragma unroll
    for (int j=0; j<4; ++j)
        acc[j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&seed)[j]);
    #pragma unroll
    for (int k=0; k<8; ++k) {
        const int row = m*8+k;
        if (ids[row] >= 0) {
            const uint4 v = reinterpret_cast<const uint4*>(slots)[row*width+col];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[j]);
                acc[j].x += x.x;
                acc[j].y += x.y;
            }
        }
    }
    uint4 result;
    #pragma unroll
    for (int j=0; j<4; ++j)
        reinterpret_cast<__nv_bfloat162*>(&result)[j] = __floats2bfloat162_rn(acc[j].x,acc[j].y);
    *out = result;
}

__global__ void rc17_add_slots_k(const int* __restrict__ ids,
        const __nv_bfloat16* __restrict__ slots, __nv_bfloat16* __restrict__ y, int first) {
    const int m = first + blockIdx.x;
    const int col = threadIdx.x;
    rc17_sum_ranks(ids,slots,reinterpret_cast<uint4*>(y)+m*256+col,m,col,256);
}

__global__ void rc17_add_stripe_k(const int* __restrict__ ids,
        const __nv_bfloat16* __restrict__ slots, __nv_bfloat16* __restrict__ y, int first, int M, int lg) {
    const int t = blockIdx.x*256 + threadIdx.x;
    const int m = t >> (4+lg);
    if (m >= M) return;
    const int width = 16<<lg;
    const int col = t & (width-1);
    rc17_sum_ranks(ids,slots,reinterpret_cast<uint4*>(y)+m*256+first*16+col,m,col,width);
}

inline void rc17_s2_slots(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const int* rank, const float* weights, __nv_bfloat16* out, int M, bool strips, cudaStream_t stream) {
    const int slots = M/16+256;
    int4* plan = reinterpret_cast<int4*>(hist+((M+127)/128)*256);
    w10_s2_plan_k<<<1,256,0,stream>>>(hist,counts,plan,M,slots);
    if (strips)
        w11_pf128_s2_k<false,true,4,false,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M,rank);
    else
        w11_pf128_s2_k<false,false,4,false,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,0,rank);
}


// W7 assignments remain (token, rank), including a partial final shard.
// Only S2 and its ordered reduction are striped. Every S1 activation is
// computed once. The same scratch addresses are reused in stream order.
inline void rc17_s2_striped(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const int* rank, const float* weights, __nv_bfloat16* out, int M,
        const int* ids, __nv_bfloat16* y, int width, cudaStream_t stream, bool expanded=false) {
    const int rows = expanded ? 2*M : M;
    const int slots = rows/16+256;
    int4* plan = reinterpret_cast<int4*>(hist+((rows+127)/128)*256);
    w10_s2_plan_k<<<1,256,0,stream>>>(hist,counts,plan,rows,slots);
    const int lg = width==128 ? 0 : width==256 ? 1 : width==512 ? 2 : 3;
    for (int first=0; first<16; first+=1<<lg) {
        w11_pf128_s2_k<false,true,4,true,true,true><<<(slots<<lg),256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*rows,rank,first,lg);
        rc17_add_stripe_k<<<((M<<lg)+15)/16,256,0,stream>>>(ids,out,y,first,M,lg);
        if (expanded)
            rc17_add_stripe_k<<<((M<<lg)+15)/16,256,0,stream>>>(
                ids+M*8,out+size_t(M)*8*width,y,first,M,lg);
    }
}

inline void w11_s2_launch(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const float* weights, __nv_bfloat16* out, int M, bool queue, cudaStream_t stream) {
    const int slots = M/16+256;
    int4* plan = reinterpret_cast<int4*>(hist+((M+127)/128)*256);
    // For M>=2048 the W7 prefix, slots*4 and counter fit within 8*M ints.
    int* cursor = reinterpret_cast<int*>(plan+slots);
    w10_s2_plan_k<<<1,256,0,stream>>>(hist,counts,plan,M,slots);
    if (queue) {
        ENG_CUDA_CHECK(cudaMemsetAsync(cursor,0,sizeof(int),stream));
        w11_pf128_s2_k<true><<<96,256,0,stream>>>(iq,is,wq,ws,wt,plan,tok,weights,out,cursor,slots);
    } else {
        w11_pf128_s2_k<false><<<slots*16,256,0,stream>>>(iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots);
    }
}

// Same W7 exclusive expert offsets, W10 work list and BF16 atomic addresses.
// Only the Q4 intermediate uses a different physical layout. E4M3 scale
// words remain row-major. Both pipelines process a single token window.
inline void w12_s2_launch(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const float* weights, __nv_bfloat16* out, int M, bool four, cudaStream_t stream, int stripe=0,
        float f16_scale=0.0f) {
    const int slots=M/16+256;
    int4* plan=reinterpret_cast<int4*>(hist+((M+127)/128)*256);
    w10_s2_plan_k<<<1,256,0,stream>>>(hist,counts,plan,M,slots);
    if (f16_scale > 0.0f && four && stripe==4)
        w11_pf128_s2_k<false,true,4,true,false,false,false,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M,nullptr,0,0,f16_scale);
    else if (f16_scale > 0.0f && four)
        w11_pf128_s2_k<false,true,4,false,false,false,false,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M,nullptr,0,0,f16_scale);
    else if (four && stripe==2)
        w11_pf128_s2_k<false,true,2,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M);
    else if (four && stripe==4)
        w11_pf128_s2_k<false,true,4,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M);
    else if (four && stripe==8)
        w11_pf128_s2_k<false,true,8,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M);
    else if (four)
        w11_pf128_s2_k<false,true><<<slots*16,256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,nullptr,slots,8*M);
    else
        w10_pf128_s2_k<true,true><<<dim3(4,slots,4),256,0,stream>>>(
            iq,is,wq,ws,wt,plan,tok,weights,out,8*M);
}




template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true, bool PAIRS = false>
__global__ void __launch_bounds__(256, 2)
w7_pf128_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const int w7_col = blockIdx.z * gridDim.x + blockIdx.x;
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;
    const int m_sub = wid & 1;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = w7_col * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //   640 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //   640 B
    alignas(16) __shared__ uint32_t s_W[2][4][64][4];    // 8,192 B (MOE-2 zero-bank-conflict fragment stride)
    __shared__ uint16_t s_Ws_h[2][4][32][2];             // 1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 15,360 B
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1]; // MOE-1 coprime stride

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        uint32_t* p_is = s_is[t] + 4 * c;
        p_is[0] = v.x; p_is[1] = v.y; p_is[2] = v.z; p_is[3] = v.w;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + (cp_ml < nc ? cp_ml : 0));
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? s_is[tid][0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < M_TILE) s_I[cur_s][tid][8] = pf_is;
        {
            *reinterpret_cast<uint4*>(&s_W[cur_s][n_sub][m_sub * 32 + lane][0]) = pf_wq;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? s_is[tid][nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid + 32][t4], a3 = s_W[cur_s][n_sub][gid + 40][t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][gid + 16][t4], ba1 = s_W[cur_s][n_sub][gid + 24][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][gid + 48][t4], ba3 = s_W[cur_s][n_sub][gid + 56][t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t < 4 || nc_w > 32) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = s_I[cur_s][ml][t4];
                    const uint32_t b1 = s_I[cur_s][ml][4 + t4];
                    const uint32_t sb = (t4 == 0) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    if constexpr (PAIRS) {
        static_assert(DIRECT_ATOMIC_Y);
        const int odd = gid & 1;
        #pragma unroll
        for(int t=0;t<N_TILES;t++) {
            if(t*8 >= nc_w) break;
            const int ci=m_off+t*8+2*t4+odd;
            const bool valid=ci<nc;
            const int tok=valid ? s_toks[ci] : 0;
            const float wt=valid ? s_wts[ci] : 0.f;
            #pragma unroll
            for(int j=0;j<4;j++) {
                const float a=(j<2 ? c0[t][2*(j&1)]   : c1[t][2*(j&1)]);
                const float b=(j<2 ? c0[t][2*(j&1)+1] : c1[t][2*(j&1)+1]);
                const float x=__shfl_xor_sync(0xffffffffu,odd ? a : b,4);
                const float lo=odd ? x : a, hi=odd ? b : x;
                if(valid) atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                    out_bf16+int64_t(tok)*2048+h_blk*32+8*j+(gid&6)),
                    __floats2bfloat162_rn(lo*wt,hi*wt));
            }
        }
        return;
    }
    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// ============================================================================
// V8 PF320 & PF640 Double-Buffered cp.async MXF4 MoE Kernels (8K & 16K Macrochunk):
//   - PF320: 2 N-warps x 4 M-warps = 320 tokens/CTA, M_WARP=80 (N_TILES=10 -> 0 spill!),
//     36.6/37.9 KiB static SMEM -> 2 CTAs/SM (16 warps/SM). Cuts 18.12 GB MoE weight
//     DRAM reads across 32K from 8x -> ~4.4x at M=8192.
//   - PF640: 1 N-warp x 8 M-warps = 640 tokens/CTA, M_WARP=80 (N_TILES=10 -> 0 spill!),
//     66.3/68.9 KiB dynamic SMEM -> 1 CTA/SM (8 warps/SM). Cuts 18.12 GB MoE weight
//     DRAM reads across 32K from 8x -> ~2.25x at M=16384!
// ============================================================================
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage1_pf320_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, N_BLKS, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, N_BLKS, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_tile_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    constexpr int M_TILE = 320;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 2; // 0..1 (2 N-groups)
    const int m_sub = wid & 3;  // 0..3 (4 M-warps)
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 2 + n_sub;
    const bool valid_nb = (n_blk < n_blks);
    const bool load_w   = valid_nb && (m_sub < 2);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                  //  1,280 B
    __shared__ uint32_t s_W[2][2][32][8];                //  4,096 B
    __shared__ uint16_t s_Ws_h[2][2][32][2];             //    512 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][12];  // 30,720 B (Total = 36,608 B -> 2 CTAs/SM!)

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs0 = (tid < nc)       ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32]       : 0u;
    uint32_t pf_xs1 = (tid + 256 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 256]) * 32] : 0u;
    uint4    pf_wq  = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws  = 0;
    if (load_w) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_X[cur_s][tid][8] = pf_xs0;
        if (tid + 256 < M_TILE) s_X[cur_s][tid + 256][8] = pf_xs1;
        if (load_w) {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs0 = (tid < nc)       ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + nxt_k]       : 0u;
            pf_xs1 = (tid + 256 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 256]) * 32 + nxt_k] : 0u;
            if (load_w) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid][4 + t4],  ga3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][16 + gid][t4],     ua1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ua3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);    // 2,048 B >= 1,280 B
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);  // 2,048 B >=   640 B
    for (int t = tid; t < nc; t += 256) s_tsc[t] = X_tok_sc[s_toks[t]];
    for (int t = tid; t < M_TILE; t += 256) reinterpret_cast<uint16_t*>(s_sc_out)[t] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        float* my_r = reinterpret_cast<float*>(&s_X[0][0][0]) + wid * 288;
        const int c_sub = lane >> 4;
        const int col   = lane & 15;

        #pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
            if (t * 8 < nc_w) {
                const int nc_tile = min(8, nc_w - t * 8);
                __syncwarp();
                my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
                my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
                __syncwarp();

                for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
                    const int c  = c_base2 + c_sub;
                    const int ci = m_off + t * 8 + c;
                    float y = 0.0f;
                    if (c < nc_tile) {
                        const float sc_t = s_tsc[ci];
                        const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                        const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                        y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                    }
                    float bmax = fabsf(y);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                    const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                    __nv_fp8_e4m3 sc_fp8(raw_sc);
                    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                    const float sc_f = static_cast<float>(sc_fp8);
                    const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                    const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                    const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                    const uint32_t p0 = b2;
                    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                    const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                    const uint32_t pq_lo = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    const uint32_t pq_hi = __shfl_down_sync(0xffffffffu, pq_lo, 8);
                    if (c < nc_tile && col == 0) {
                        const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
                        *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + n_blk * 2) = make_uint2(pq_lo, pq_hi);
                        s_sc_out[ci * 2 + n_sub] = sc_u8;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int t = tid; t < nc; t += 256) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + t);
        if (static_cast<int>(blockIdx.y) * 2 + 2 <= n_blks) {
            reinterpret_cast<uint16_t*>(inter_s4)[row * (N_BLKS / 2) + blockIdx.y] =
                reinterpret_cast<const uint16_t*>(s_sc_out)[t];
        } else {
            for (int ns = 0; ns < 2 && (static_cast<int>(blockIdx.y) * 2 + ns) < n_blks; ++ns) {
                reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 2 + ns] = s_sc_out[t * 2 + ns];
            }
        }
    }
}

// Grid: dim3(n_pf320_slots, 32), Block: 256 (2 N-warps x 4 M-warps = 320 tokens/CTA, L2 strip-outer!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_pf320_mxf4_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 320;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 2; // 0..1
    const int m_sub = wid & 3;  // 0..3
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y * 2 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;
    const bool load_w = (m_sub < 2);

    __shared__ int32_t  s_toks[M_TILE];                  //  1,280 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //  1,280 B
    __shared__ uint32_t s_W[2][2][32][8];                //  4,096 B
    __shared__ uint16_t s_Ws_h[2][2][32][2];             //    512 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 30,720 B (Total = 37,892 B -> 2 CTAs/SM!)

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    uint32_t pf_is0 = (tid < nc)       ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE]       : 0u;
    uint32_t pf_is1 = (tid + 256 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 256) * S4_STRIDE] : 0u;
    uint4    pf_wq  = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws  = 0;
    if (load_w) {
        const int64_t off0_w2 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
        pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);
    }

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_I[cur_s][tid][8] = pf_is0;
        if (tid + 256 < M_TILE) s_I[cur_s][tid + 256][8] = pf_is1;
        if (load_w) {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is0 = (tid < nc)       ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + nxt_k]       : 0u;
            pf_is1 = (tid + 256 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 256) * S4_STRIDE + nxt_k] : 0u;
            if (load_w) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
                pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
            }
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid][4 + t4],  a3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][16 + gid][t4],     ba1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ba3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

static constexpr size_t Q4_PF640_S1_DYN_SMEM = 66304;
static constexpr size_t Q4_PF640_S2_DYN_SMEM = 68864;

// ============================================================================
// V8 PF256_4N: 4 N-warps x 2 M-warps = 256 tokens/CTA (ZERO extra activation gather!)
//   - Preserves PF160's exact 4-N-warp geometry (gridDim.y = 8 S1 / 16 S2) while
//     expanding M_TILE 160 -> 256 (M_WARP=128, N_TILES=16, 1 CTA/SM = 255 regs budget -> 0 spill!).
//   - Stage 1 SMEM: 34,816 B; Stage 2 SMEM: 35,844 B.
// ============================================================================
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 1)
moe_nvfp4_stage1_pf256_4n_mxf4_k(
    const uint32_t* __restrict__ X_q4,
    const uint32_t* __restrict__ X_s4,
    const float* __restrict__ X_tok_sc,
    const uint4* __restrict__ W13_q,
    const uint16_t* __restrict__ W13_s,
    const float* __restrict__ W13_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,
    uint32_t* __restrict__ inter_s4,
    int n_blks
) {
    constexpr int M_TILE = 256;
    constexpr int M_WARP = 128;
    constexpr int N_TILES = M_WARP / 8; // 16
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1; // 0..3 (4 N-groups!)
    const int m_sub = wid & 1;  // 0..1 (2 M-warps!)
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y * 4 + n_sub;
    const bool valid_nb = (n_blk < n_blks);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[M_TILE];                  //  1,024 B
    __shared__ uint32_t s_W[2][4][32][8];                //  8,192 B
    __shared__ uint16_t s_Ws_h[2][4][32][2];             //  1,024 B
    alignas(16) __shared__ uint32_t s_X[2][M_TILE][12];  // 24,576 B
    alignas(16) __shared__ uint4    s_xs[M_TILE][2];     //  8,192 B (Total = 43,008 B <= 49,152 B static SMEM!)

    s_toks[tid] = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + tid) : 0;
    __syncthreads();

    auto stage_xs_8 = [&](int k_base8) {
        const int u4_off = k_base8 >> 2;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int t = idx >> 1, c = idx & 1;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < nc) v = reinterpret_cast<const uint4*>(X_s4 + static_cast<int64_t>(s_toks[t]) * 32)[u4_off + c];
            s_xs[t][c] = v;
        }
    };
    stage_xs_8(0);
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_xs[tid][0])[0] : 0u;
    uint4    pf_wq = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws = 0;
    if (valid_nb) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_X[cur_s][tid][8] = pf_xs;
        if (valid_nb) {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        if (((k64 + 1) & 7) == 0 && (k64 + 1) < 32) {
            __syncthreads();
            stage_xs_8(k64 + 1);
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_xs[tid][0])[nxt_k & 7] : 0u;
            if (valid_nb) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][n_sub][gid][t4],      ga1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][n_sub][gid][4 + t4],  ga3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][n_sub][16 + gid][t4],     ua1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ua2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ua3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();

    float*   s_tsc    = reinterpret_cast<float*>(&s_W[0][0][0][0]);    // 4,096 B >= 1,024 B
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[1][0][0][0]);  // 4,096 B >= 1,024 B
    uint2*   s_q4_out = reinterpret_cast<uint2*>(&s_X[1][0][0]);       // 12,288 B >= 8,192 B (coalesces sparse S1 stores!)
    if (tid < nc) s_tsc[tid] = X_tok_sc[s_toks[tid]];
    reinterpret_cast<uint32_t*>(s_sc_out)[tid] = 0u;
    __syncthreads();

    if (valid_nb && nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        float* my_r = reinterpret_cast<float*>(&s_X[0][0][0]) + wid * 288;
        const int c_sub = lane >> 4;
        const int col   = lane & 15;

        #pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
            if (t * 8 < nc_w) {
                const int nc_tile = min(8, nc_w - t * 8);
                __syncwarp();
                my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
                my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
                __syncwarp();

                for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
                    const int c  = c_base2 + c_sub;
                    const int ci = m_off + t * 8 + c;
                    float y = 0.0f;
                    if (c < nc_tile) {
                        const float sc_t = s_tsc[ci];
                        const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                        const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                        y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                    }
                    float bmax = fabsf(y);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                    const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                    __nv_fp8_e4m3 sc_fp8(raw_sc);
                    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                    const float sc_f = static_cast<float>(sc_fp8);
                    const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                    const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                    const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                    const uint32_t p0 = b2;
                    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                    const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                    const uint32_t pq_lo = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    const uint32_t pq_hi = __shfl_down_sync(0xffffffffu, pq_lo, 8);
                    if (c < nc_tile && col == 0) {
                        s_q4_out[ci * 4 + n_sub] = make_uint2(pq_lo, pq_hi);
                        s_sc_out[ci * 4 + n_sub] = sc_u8;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(blockIdx.y) * 4 + 4 <= n_blks) {
        const uint4* s_q4_u4 = reinterpret_cast<const uint4*>(s_q4_out);
        for (int idx = tid; idx < nc * 2; idx += 256) {
            const int ci = idx >> 1, half = idx & 1;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
            reinterpret_cast<uint4*>(inter_q4 + row * Q4_STRIDE + blockIdx.y * 8)[half] = s_q4_u4[idx];
        }
        if (tid < nc) {
            const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
            inter_s4[row * (N_BLKS / 4) + blockIdx.y] = reinterpret_cast<const uint32_t*>(s_sc_out)[tid];
        }
    } else if (tid < nc) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + tid);
        for (int ns = 0; ns < 4 && (static_cast<int>(blockIdx.y) * 4 + ns) < n_blks; ++ns) {
            *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + (blockIdx.y * 4 + ns) * 2) = s_q4_out[tid * 4 + ns];
            reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + blockIdx.y * 4 + ns] = s_sc_out[tid * 4 + ns];
        }
    }
}

// Grid: dim3(n_pf256_slots, 16), Block: 256 (4 N-warps x 2 M-warps = 256 tokens/CTA, L2 strip-outer!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 1)
moe_nvfp4_stage2_pf256_4n_mxf4_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 256;
    constexpr int M_WARP = 128;
    constexpr int N_TILES = M_WARP / 8; // 16
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_sub = wid >> 1; // 0..3
    const int m_sub = wid & 1;  // 0..1
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y * 4 + n_sub;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[M_TILE];                  //  1,024 B
    __shared__ int32_t  s_slots[DIRECT_ATOMIC_Y ? 1 : M_TILE];
    __shared__ float    s_wts[M_TILE];                   //  1,024 B
    __shared__ uint32_t s_W[2][4][32][8];                //  8,192 B
    __shared__ uint16_t s_Ws_h[2][4][32][2];             //  1,024 B
    alignas(16) __shared__ uint32_t s_I[2][M_TILE][12];  // 24,576 B
    alignas(16) __shared__ uint4    s_is[M_TILE][S4_U4]; //  4,096 / 8,192 B (Total = 44,036 B <= 49,152 B static SMEM!)

    const int o = off_base + c_base + tid;
    s_toks[tid] = (tid < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
    if constexpr (!DIRECT_ATOMIC_Y) {
        s_slots[tid] = (tid < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
    }
    s_wts[tid] = (tid < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    // Astra §6.4: pre-stage contiguous inter_s4 rows via 16B uint4 vector loads instead of 32-sector strided u32 loads!
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) v = mxf4_load_s4_u4<S4_STRIDE>(inter_s4 + static_cast<int64_t>(off_base + c_base + t) * S4_STRIDE, c);
        s_is[t][c] = v;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    const int64_t off0_w2 = w_base + m_sub * 32 + lane;
    uint32_t pf_is = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_is[tid][0])[0] : 0u;
    uint4    pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
    uint16_t pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_I[cur_s][tid][8] = pf_is;
        {
            const int c4 = m_sub * 4;
            s_W[cur_s][n_sub][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][n_sub][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][n_sub][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][n_sub][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][n_sub][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? reinterpret_cast<const uint32_t*>(&s_is[tid][0])[nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
            pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
            pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][n_sub][gid][t4],      a1 = s_W[cur_s][n_sub][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][n_sub][gid][4 + t4],  a3 = s_W[cur_s][n_sub][gid + 8][4 + t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][n_sub][16 + gid][t4],     ba1 = s_W[cur_s][n_sub][24 + gid][t4];
            const uint32_t ba2 = s_W[cur_s][n_sub][16 + gid][4 + t4], ba3 = s_W[cur_s][n_sub][24 + gid][4 + t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][n_sub][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 1)
moe_nvfp4_stage1_pf640_mxf4_k(
    const uint32_t* __restrict__ X_q4,
    const uint32_t* __restrict__ X_s4,
    const float* __restrict__ X_tok_sc,
    const uint4* __restrict__ W13_q,
    const uint16_t* __restrict__ W13_s,
    const float* __restrict__ W13_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,
    uint32_t* __restrict__ inter_s4,
    int n_blks
) {
    constexpr int M_TILE = 640;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int m_sub = wid; // 0..7 (1 N-group x 8 M-warps!)
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int n_blk = blockIdx.y;
    const bool valid_nb = (n_blk < n_blks);
    const bool load_w   = valid_nb && (m_sub < 2);
    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + (valid_nb ? n_blk : 0)) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    extern __shared__ uint4 smem_pf640_u4[];
    uint8_t* smem_pf640 = reinterpret_cast<uint8_t*>(smem_pf640_u4);
    uint32_t (*s_X)[M_TILE][12] = reinterpret_cast<uint32_t (*)[M_TILE][12]>(smem_pf640);        // 61,440 B
    uint32_t (*s_W)[32][8]      = reinterpret_cast<uint32_t (*)[32][8]>(smem_pf640 + 61440);     //  2,048 B
    int32_t* s_toks             = reinterpret_cast<int32_t*>(smem_pf640 + 63488);                //  2,560 B
    uint16_t (*s_Ws_h)[32][2]   = reinterpret_cast<uint16_t (*)[32][2]>(smem_pf640 + 66048);     //    256 B

    for (int t = tid; t < M_TILE; t += 256) {
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + t) : 0;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_X = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_tok  = idx >> 1;
            const int cp_half = idx & 1;
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs0 = (tid < nc)       ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32]       : 0u;
    uint32_t pf_xs1 = (tid + 256 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 256]) * 32] : 0u;
    uint32_t pf_xs2 = (tid + 512 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 512]) * 32] : 0u;
    uint4    pf_wq  = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws  = 0;
    if (load_w) {
        const int64_t off0 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off0) : eng_ld_cs_u4(W13_q + off0);
        pf_ws = cache_w_l2 ? W13_s[off0] : eng_ld_cs_u16(W13_s + off0);
    }

    float g_acc[N_TILES][4], u_acc[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_X[cur_s][tid][8]       = pf_xs0;
        s_X[cur_s][tid + 256][8] = pf_xs1;
        if (tid + 512 < M_TILE) s_X[cur_s][tid + 512][8] = pf_xs2;
        if (load_w) {
            const int c4 = m_sub * 4;
            s_W[cur_s][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs0 = (tid < nc)       ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + nxt_k]       : 0u;
            pf_xs1 = (tid + 256 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 256]) * 32 + nxt_k] : 0u;
            pf_xs2 = (tid + 512 < nc) ? X_s4[static_cast<int64_t>(s_toks[tid + 512]) * 32 + nxt_k] : 0u;
            if (load_w) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W13_q + off_n) : eng_ld_cs_u4(W13_q + off_n);
                pf_ws = cache_w_l2 ? W13_s[off_n] : eng_ld_cs_u16(W13_s + off_n);
            }
        }

        if (valid_nb && nc_w > 0) {
            const uint32_t ga0 = s_W[cur_s][gid][t4],      ga1 = s_W[cur_s][gid + 8][t4];
            const uint32_t ga2 = s_W[cur_s][gid][4 + t4],  ga3 = s_W[cur_s][gid + 8][4 + t4];
            const uint32_t gsa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][gid + 8][0]) : 0u);
            const uint32_t ua0 = s_W[cur_s][16 + gid][t4],     ua1 = s_W[cur_s][24 + gid][t4];
            const uint32_t ua2 = s_W[cur_s][16 + gid][4 + t4], ua3 = s_W[cur_s][24 + gid][4 + t4];
            const uint32_t usa = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_X[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_X[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_X[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                    sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                }
            }
        }
    }
    __syncthreads();
    if (!valid_nb) return;

    float*   s_tsc    = reinterpret_cast<float*>(&s_X[1][0][0]);       // 30,720 B >= 2,560 B (disjoint from s_X[0] my_r!)
    uint8_t* s_sc_out = reinterpret_cast<uint8_t*>(&s_W[0][0][0]);     //  2,048 B >=   640 B
    for (int t = tid; t < nc; t += 256) s_tsc[t] = X_tok_sc[s_toks[t]];
    for (int t = tid; t < M_TILE; t += 256) s_sc_out[t] = 0u;
    __syncthreads();

    if (nc_w > 0) {
        const float ws2_g = W13_ws2[e * 2 + 0];
        const float ws2_u = W13_ws2[e * 2 + 1];
        float* my_r = reinterpret_cast<float*>(&s_X[0][0][0]) + wid * 288;
        const int c_sub = lane >> 4;
        const int col   = lane & 15;

        #pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
            if (t * 8 < nc_w) {
                const int nc_tile = min(8, nc_w - t * 8);
                __syncwarp();
                my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
                my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
                my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
                __syncwarp();

                for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
                    const int c  = c_base2 + c_sub;
                    const int ci = m_off + t * 8 + c;
                    float y = 0.0f;
                    if (c < nc_tile) {
                        const float sc_t = s_tsc[ci];
                        const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                        const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                        y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                    }
                    float bmax = fabsf(y);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                    const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                    __nv_fp8_e4m3 sc_fp8(raw_sc);
                    const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                    const float sc_f = static_cast<float>(sc_fp8);
                    const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                    const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                    const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                    const uint32_t p0 = b2;
                    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                    const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                    const uint32_t pq_lo = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    const uint32_t pq_hi = __shfl_down_sync(0xffffffffu, pq_lo, 8);
                    if (c < nc_tile && col == 0) {
                        const int64_t row = static_cast<int64_t>(off_base + c_base + ci);
                        *reinterpret_cast<uint2*>(inter_q4 + row * Q4_STRIDE + n_blk * 2) = make_uint2(pq_lo, pq_hi);
                        s_sc_out[ci] = sc_u8;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int t = tid; t < nc; t += 256) {
        const int64_t row = static_cast<int64_t>(off_base + c_base + t);
        reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + n_blk] = s_sc_out[t];
    }
}

// Grid: dim3(n_pf640_slots, 64), Block: 256 (1 N-warp x 8 M-warps = 640 tokens/CTA, L2 strip-outer!)
template <int N_BLKS = 32, bool DIRECT_ATOMIC_Y = true>
__global__ void __launch_bounds__(256, 1)
moe_nvfp4_stage2_pf640_mxf4_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int M_TILE = 640;
    constexpr int M_WARP = 80;
    constexpr int N_TILES = M_WARP / 8; // 10
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const MoePfTile tile = pf_tiles[blockIdx.x];
    if (tile.aidx < 0) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int m_sub = wid; // 0..7
    const int gid   = lane >> 2;
    const int t4    = lane & 3;

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(M_TILE, cnt - c_base);
    if (nc <= 0) return;

    const bool cache_w_l2 = (c_base + M_TILE < cnt);
    const int h_blk = blockIdx.y;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;
    const bool load_w = (m_sub < 2);

    static_assert(DIRECT_ATOMIC_Y, "PF640 stage2 dynamic SMEM layout requires DIRECT_ATOMIC_Y=true");
    extern __shared__ uint4 smem_pf640_u4[];
    uint8_t* smem_pf640 = reinterpret_cast<uint8_t*>(smem_pf640_u4);
    uint32_t (*s_I)[M_TILE][12] = reinterpret_cast<uint32_t (*)[M_TILE][12]>(smem_pf640);        // 61,440 B
    uint32_t (*s_W)[32][8]      = reinterpret_cast<uint32_t (*)[32][8]>(smem_pf640 + 61440);     //  2,048 B
    int32_t* s_toks             = reinterpret_cast<int32_t*>(smem_pf640 + 63488);                //  2,560 B
    float*   s_wts              = reinterpret_cast<float*>(smem_pf640 + 66048);                  //  2,560 B
    uint16_t (*s_Ws_h)[32][2]   = reinterpret_cast<uint16_t (*)[32][2]>(smem_pf640 + 68608);     //    256 B
    int32_t* s_slots            = reinterpret_cast<int32_t*>(smem_pf640 + 68864);

    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + c_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        if constexpr (!DIRECT_ATOMIC_Y) {
            s_slots[t] = (t < nc) ? eng_ld_cg_i32(exp_slots + o) : 0;
        }
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    __syncthreads();

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));

    auto issue_cp_I = [&](int slot, int k_idx) {
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 2; idx += 256) {
            const int cp_ml   = idx >> 1;
            const int cp_half = idx & 1;
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    uint32_t pf_is0 = (tid < nc)       ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE]       : 0u;
    uint32_t pf_is1 = (tid + 256 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 256) * S4_STRIDE] : 0u;
    uint32_t pf_is2 = (tid + 512 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 512) * S4_STRIDE] : 0u;
    uint4    pf_wq  = make_uint4(0, 0, 0, 0);
    uint16_t pf_ws  = 0;
    if (load_w) {
        const int64_t off0_w2 = w_base + m_sub * 32 + lane;
        pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off0_w2) : eng_ld_cs_u4(W2_q4 + off0_w2);
        pf_ws = cache_w_l2 ? W2_s4[off0_w2] : eng_ld_cs_u16(W2_s4 + off0_w2);
    }

    float c0[N_TILES][4], c1[N_TILES][4];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        s_I[cur_s][tid][8]       = pf_is0;
        s_I[cur_s][tid + 256][8] = pf_is1;
        if (tid + 512 < M_TILE) s_I[cur_s][tid + 512][8] = pf_is2;
        if (load_w) {
            const int c4 = m_sub * 4;
            s_W[cur_s][lane][c4 + 0] = pf_wq.x;
            s_W[cur_s][lane][c4 + 1] = pf_wq.y;
            s_W[cur_s][lane][c4 + 2] = pf_wq.z;
            s_W[cur_s][lane][c4 + 3] = pf_wq.w;
            s_Ws_h[cur_s][lane][m_sub] = pf_ws;
        }
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is0 = (tid < nc)       ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + nxt_k]       : 0u;
            pf_is1 = (tid + 256 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 256) * S4_STRIDE + nxt_k] : 0u;
            pf_is2 = (tid + 512 < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid + 512) * S4_STRIDE + nxt_k] : 0u;
            if (load_w) {
                const int64_t off_n = w_base + (nxt_k * 2 + m_sub) * 32 + lane;
                pf_wq = cache_w_l2 ? eng_ld_ca_u4(W2_q4 + off_n) : eng_ld_cs_u4(W2_q4 + off_n);
                pf_ws = cache_w_l2 ? W2_s4[off_n] : eng_ld_cs_u16(W2_s4 + off_n);
            }
        }

        if (nc_w > 0) {
            const uint32_t a0 = s_W[cur_s][gid][t4],      a1 = s_W[cur_s][gid + 8][t4];
            const uint32_t a2 = s_W[cur_s][gid][4 + t4],  a3 = s_W[cur_s][gid + 8][4 + t4];
            const uint32_t sa0 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][gid + 8][0]) : 0u);
            const uint32_t ba0 = s_W[cur_s][16 + gid][t4],     ba1 = s_W[cur_s][24 + gid][t4];
            const uint32_t ba2 = s_W[cur_s][16 + gid][4 + t4], ba3 = s_W[cur_s][24 + gid][4 + t4];
            const uint32_t sa1 = (t4 == 0)
                ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][16 + gid][0])
                : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[cur_s][24 + gid][0]) : 0u);

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                if (t == 0 || t * 8 < nc_w) {
                    const int ml = m_off + t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[cur_s][ml][t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[cur_s][ml][4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_I[cur_s][ml][8] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
        }
    }
    __syncthreads();
    if (nc_w <= 0) return;

    float* my_o = reinterpret_cast<float*>(&s_I[0][0][0]) + wid * 288;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;
    const int h        = h_blk * 32 + lane;

    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int nc_tile = min(8, nc_w - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            if constexpr (DIRECT_ATOMIC_Y) {
                for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                    const int c = c_b + c_sub;
                    if (c < nc_tile) {
                        const int ci   = m_off + t * 8 + c;
                        const int tok  = s_toks[ci];
                        const float wt = s_wts[ci];
                        const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                      out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                  __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                    }
                }
            } else {
                for (int c = 0; c < nc_tile; ++c) {
                    const int ci = m_off + t * 8 + c;
                    out_bf16[(static_cast<int64_t>(s_toks[ci]) * 8 + s_slots[ci]) * 2048 + h] =
                        __float2bfloat16_rn(my_o[c * 36 + lane] * s_wts[ci]);
                }
            }
        }
    }
}

// Native sm_120a mxf4nvf4 MoE Stage 2: reads packed inter_q4 + inter_s4 directly -> BF16 slot_out!
// Grid: dim3(max_e, 16), Block: 128 (4 warps x 32 rows = 128 cols/CTA -> 16*128=2048!)
template <int MAX_NT, int N_BLKS = 32>
__global__ void __launch_bounds__(128, (MAX_NT <= 2 ? 6 : 4))
moe_nvfp4_stage2_mxf4_k(
    const uint32_t* __restrict__ inter_q4,  // [M * 8, N_BLKS * 2]
    const uint32_t* __restrict__ inter_s4,  // [M * 8, N_BLKS / 4]
    const uint4* __restrict__ W2_q4,        // [256, 64, N_BLKS / 2, 32] uint4
    const uint16_t* __restrict__ W2_s4,     // [256, 64, N_BLKS / 2, 32] uint16_t
    const float* __restrict__ W2_ws2,       // [256]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ slot_out_bf16
) {
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const int aidx = blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h_blk = blockIdx.y * 4 + wid;
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    constexpr int M_CAP = MAX_NT * 8;
    __shared__ int32_t  s_toks[M_CAP], s_slots[M_CAP];
    __shared__ float    s_wts[M_CAP];
    __shared__ uint32_t s_I[M_CAP][Q4_STRIDE];
    __shared__ uint32_t s_Is[M_CAP][S4_STRIDE];
    __shared__ uint32_t s_W[4][32][8];  // 4 KB (reused as float s_out[4][8][32]!)
    __shared__ uint32_t s_Ws[4][32];    // 512 B

    float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]);
    float* my_o  = s_out + wid * 256;

    const int n_chunks = (cnt + M_CAP - 1) / M_CAP;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int c_base = ch * M_CAP;
        const int nc = min(M_CAP, cnt - c_base);
        if (tid < nc) {
            const int o = off_base + c_base + tid;
            s_toks[tid]  = eng_ld_cg_i32(exp_toks + o);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + o);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts + o) * ws2;
        }
        // Cooperatively load inter_q4 & inter_s4 for all nc tokens ONCE for all 4 warps!
        for (int idx = tid; idx < nc * Q4_STRIDE; idx += 128) {
            const int ml = idx / Q4_STRIDE, c = idx % Q4_STRIDE;
            const int64_t row = static_cast<int64_t>(off_base + c_base + ml);
            s_I[ml][c] = inter_q4[row * Q4_STRIDE + c];
            if (c < S4_STRIDE) s_Is[ml][c] = inter_s4[row * S4_STRIDE + c];
        }
        __syncthreads();

        auto flush_out = [&](int c0_off, int nc_tile, const float r0[4], const float r1[4]) {
            __syncwarp();
            my_o[(t4 * 2 + 0) * 32 + gid]      = r0[0]; my_o[(t4 * 2 + 1) * 32 + gid]      = r0[1];
            my_o[(t4 * 2 + 0) * 32 + gid + 8]  = r0[2]; my_o[(t4 * 2 + 1) * 32 + gid + 8]  = r0[3];
            my_o[(t4 * 2 + 0) * 32 + 16 + gid] = r1[0]; my_o[(t4 * 2 + 1) * 32 + 16 + gid] = r1[1];
            my_o[(t4 * 2 + 0) * 32 + 24 + gid] = r1[2]; my_o[(t4 * 2 + 1) * 32 + 24 + gid] = r1[3];
            __syncwarp();
            const int h = h_blk * 32 + lane;
            for (int c = 0; c < nc_tile; ++c) {
                const int ci = c0_off + c;
                const int tok = s_toks[ci];
                const int slt = s_slots[ci];
                const float wt = s_wts[ci];
                slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(my_o[c * 32 + lane] * wt);
            }
        };

        auto run_nt = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            float c0[NT][4], c1[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                c0[t][0]=c0[t][1]=c0[t][2]=c0[t][3]=0.0f;
                c1[t][0]=c1[t][1]=c1[t][2]=c1[t][3]=0.0f;
            }
            #pragma unroll 1
            for (int k64 = 0; k64 < K64_STEPS; ++k64) {
                const int64_t off0 = w_base + (k64 * 2) * 32 + lane;
                const uint4 wq0 = eng_ld_cs_u4(W2_q4 + off0);
                const uint4 wq1 = eng_ld_cs_u4(W2_q4 + off0 + 32);
                const uint16_t sp0 = eng_ld_cs_u16(W2_s4 + off0);
                const uint16_t sp1 = eng_ld_cs_u16(W2_s4 + off0 + 32);
                s_W[wid][lane][0] = wq0.x; s_W[wid][lane][1] = wq0.y; s_W[wid][lane][2] = wq0.z; s_W[wid][lane][3] = wq0.w;
                s_W[wid][lane][4] = wq1.x; s_W[wid][lane][5] = wq1.y; s_W[wid][lane][6] = wq1.z; s_W[wid][lane][7] = wq1.w;
                s_Ws[wid][lane] = (static_cast<uint32_t>(sp1) << 16) | static_cast<uint32_t>(sp0);
                __syncwarp();

                const uint32_t a0 = s_W[wid][gid][t4],     a1 = s_W[wid][gid + 8][t4];
                const uint32_t a2 = s_W[wid][gid][4 + t4], a3 = s_W[wid][gid + 8][4 + t4];
                const uint32_t sa0 = (t4 == 0) ? s_Ws[wid][gid] : ((t4 == 1) ? s_Ws[wid][gid + 8] : 0u);
                const uint32_t ba0 = s_W[wid][16 + gid][t4],     ba1 = s_W[wid][24 + gid][t4];
                const uint32_t ba2 = s_W[wid][16 + gid][4 + t4], ba3 = s_W[wid][24 + gid][4 + t4];
                const uint32_t sa1 = (t4 == 0) ? s_Ws[wid][16 + gid] : ((t4 == 1) ? s_Ws[wid][24 + gid] : 0u);

                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int ml = t * 8 + gid;
                    const uint32_t b0 = (ml < nc) ? s_I[ml][k64 * 8 + t4] : 0u;
                    const uint32_t b1 = (ml < nc) ? s_I[ml][k64 * 8 + 4 + t4] : 0u;
                    const uint32_t sb = (t4 == 0 && ml < nc) ? s_Is[ml][k64] : 0u;
                    sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                    sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t * 8 < nc) flush_out(t * 8, min(8, nc - t * 8), c0[t], c1[t]);
            }
        };

        if constexpr (MAX_NT == 1) {
            run_nt(EngIntTag<1>{});
        } else if constexpr (MAX_NT == 2) {
            if (nc <= 8) run_nt(EngIntTag<1>{});
            else         run_nt(EngIntTag<2>{});
        } else {
            if (nc <= 8)       run_nt(EngIntTag<1>{});
            else if (nc <= 16) run_nt(EngIntTag<2>{});
            else               run_nt(EngIntTag<4>{});
        }
        if (ch + 1 < n_chunks) __syncthreads();
    }
}

// ============================================================================
// Wave A.2: SMEM-Persistent-Weight Double-Buffered cp.async.16 MXF4 MoE Prefill!
//   - Loads the ENTIRE 36 KiB expert weight slice (W13_q/s or W2_q4/s4) into SMEM ONCE per CTA!
//   - Loops over ALL cnt tokens routed to expert e (c_base = 0, 64, 128, ...), eliminating
//     ALL partial-tile weight re-reads and reading expert weights strictly 1.00x per chunk!
//   - 43.3–46.6 KiB static SMEM -> 2 CTAs/SM guaranteed, ~64–80 regs/thread, STACK:0!
// ============================================================================

// Grid: dim3(N_BLKS, 256), Block: 128 (4 M-warps x 16 tokens = 64 tokens/pass, 1 n_blk = 16 gate + 16 up cols/CTA!)
template <int N_BLKS = 32>
__global__ void __launch_bounds__(128, 2)
moe_nvfp4_stage1_persist_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, n_blks, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    const int aidx  = blockIdx.y;
    const int n_blk = blockIdx.x;
    if (n_blk >= n_blks || aidx >= eng_ld_cg_i32(num_active)) return;

    const int e   = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    if (cnt <= 0) return;
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (4 M-warps x 16 tokens = 64 tokens/pass)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ uint32_t s_W[32][32][8];              // 32,768 B (entire W13 slice for (e, n_blk)!)
    __shared__ uint16_t s_Ws_h[32][32][2];           //  4,096 B
    __shared__ int32_t  s_toks[64];                  //    256 B
    alignas(16) __shared__ union {
        uint32_t X[2][64][12];                       //  6,144 B (double-buffered 48B 0-bank-conflict rows)
        float    ep[4][288];                         //  4,608 B ([4][8][36] 0-bank-conflict epilogue)
    } s_buf;                                         // Total SMEM = 43,264 B <= 48 KiB -> 2 CTAs/SM!

    const int64_t w_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 64 * 32;
    #pragma unroll 4
    for (int i = tid; i < 2048; i += 128) {
        const int k64 = i >> 6;
        const int sub = (i >> 5) & 1;
        const int l   = i & 31;
        const uint4 wq    = eng_ld_cs_u4(W13_q + w_base + i);
        const uint16_t ws = eng_ld_cs_u16(W13_s + w_base + i);
        const int c4 = sub * 4;
        s_W[k64][l][c4 + 0] = wq.x;
        s_W[k64][l][c4 + 1] = wq.y;
        s_W[k64][l][c4 + 2] = wq.z;
        s_W[k64][l][c4 + 3] = wq.w;
        s_Ws_h[k64][l][sub] = ws;
    }
    __syncthreads();

    const float ws2_g = W13_ws2[e * 2 + 0];
    const float ws2_u = W13_ws2[e * 2 + 1];
    const int m_off   = wid * 16;
    const int c_sub   = lane >> 4;
    const int col     = lane & 15;

    for (int c_base = 0; c_base < cnt; c_base += 64) {
        const int nc   = min(64, cnt - c_base);
        const int nc_w = max(0, min(16, nc - m_off));
        if (tid < 64) {
            s_toks[tid] = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_base + c_base + tid) : 0;
        }
        __syncthreads();

        auto issue_cp_X = [&](int slot, int k_idx) {
            const int cp_tok  = tid >> 1; // 0..63
            const int cp_half = tid & 1;  // 0..1
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_buf.X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
            eng_cp_async_commit();
        };

        issue_cp_X(0, 0);
        uint32_t pf_xs = (tid < nc) ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + 0] : 0u;

        float g_acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float u_acc[2][4] = {{0,0,0,0}, {0,0,0,0}};

        #pragma unroll 1
        for (int k64 = 0; k64 < 32; ++k64) {
            const int cur_s = k64 & 1;
            eng_cp_async_wait<0>();
            if (tid < 64) s_buf.X[cur_s][tid][8] = pf_xs;
            __syncthreads();

            if (k64 + 1 < 32) {
                const int nxt_k = k64 + 1;
                issue_cp_X(cur_s ^ 1, nxt_k);
                pf_xs = (tid < nc) ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + nxt_k] : 0u;
            }

            if (nc_w > 0) {
                const uint32_t ga0 = s_W[k64][gid][t4],      ga1 = s_W[k64][gid + 8][t4];
                const uint32_t ga2 = s_W[k64][gid][4 + t4],  ga3 = s_W[k64][gid + 8][4 + t4];
                const uint32_t gsa = (t4 == 0)
                    ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[k64][gid][0])
                    : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[k64][gid + 8][0]) : 0u);
                const uint32_t ua0 = s_W[k64][16 + gid][t4],     ua1 = s_W[k64][24 + gid][t4];
                const uint32_t ua2 = s_W[k64][16 + gid][4 + t4], ua3 = s_W[k64][24 + gid][4 + t4];
                const uint32_t usa = (t4 == 0)
                    ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[k64][16 + gid][0])
                    : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[k64][24 + gid][0]) : 0u);

                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    if (t == 0 || t * 8 < nc_w) {
                        const int ml = m_off + t * 8 + gid;
                        const uint32_t b0 = (ml < nc) ? s_buf.X[cur_s][ml][t4] : 0u;
                        const uint32_t b1 = (ml < nc) ? s_buf.X[cur_s][ml][4 + t4] : 0u;
                        const uint32_t sb = (t4 == 0 && ml < nc) ? s_buf.X[cur_s][ml][8] : 0u;
                        sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                        sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
                    }
                }
            }
        }
        __syncthreads();

        if (nc_w > 0) {
            float* my_r = s_buf.ep[wid];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t * 8 < nc_w) {
                    const int nc_tile = min(8, nc_w - t * 8);
                    __syncwarp();
                    my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
                    my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
                    my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
                    my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
                    __syncwarp();

                    for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                        const int c = c_b + c_sub;
                        float y = 0.0f;
                        if (c < nc_tile) {
                            const int ci = m_off + t * 8 + c;
                            const float sc_t = X_tok_sc[s_toks[ci]];
                            const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                            const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                            y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                        }
                        float bmax = fabsf(y);
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                        const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                        __nv_fp8_e4m3 sc_fp8(raw_sc);
                        const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                        const float sc_f = static_cast<float>(sc_fp8);
                        const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                        const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                        const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                        const uint32_t p0 = b2;
                        const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                        const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                        const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                        if (c < nc_tile) {
                            const int64_t row = static_cast<int64_t>(off_base + c_base + m_off + t * 8 + c);
                            if (col == 0 || col == 8) {
                                inter_q4[row * Q4_STRIDE + n_blk * 2 + (col >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                            }
                            if (col == 0) {
                                reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + n_blk] = sc_u8;
                            }
                        }
                    }
                }
            }
        }
        if (c_base + 64 < cnt) __syncthreads();
    }
}

// Grid: dim3(16, 256), Block: 256 (4 N-warps = 128 cols/CTA x 2 M-warps = 64 tokens/pass, entire 36 KiB W2 SMEM-persistent!)
template <int N_BLKS = 32, bool STRIP_OUTER = false>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_persist_mxf4_k(
    const uint32_t* __restrict__ inter_q4,      // [M * 8, N_BLKS * 2]
    const uint32_t* __restrict__ inter_s4,      // [M * 8, N_BLKS / 4]
    const uint4* __restrict__ W2_q4,            // [256, 64, N_BLKS / 2, 32] uint4
    const uint16_t* __restrict__ W2_s4,         // [256, 64, N_BLKS / 2, 32] uint16_t
    const float* __restrict__ W2_ws2,           // [256]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16        // [M, 2048] y_buf
) {
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const int aidx      = STRIP_OUTER ? blockIdx.x : blockIdx.y;
    const int strip_idx = STRIP_OUTER ? blockIdx.y : blockIdx.x;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e   = eng_ld_cg_i32(active_exps + aidx);
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    if (cnt <= 0) return;
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int n_sub = wid >> 1;    // 0..3 (4 h_blks = 128 output cols/CTA)
    const int m_sub = wid & 1;     // 0..1 (2 M-warps x 32 tokens = 64 tokens/pass)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3
    const int h_blk = strip_idx * 4 + n_sub;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ uint32_t s_W[4][K64_STEPS][32][8];    // 32,768 B @ N_BLKS=32
    __shared__ uint16_t s_Ws_h[4][K64_STEPS][32][2]; //  4,096 B @ N_BLKS=32
    __shared__ int32_t  s_toks[64];                  //    256 B
    __shared__ float    s_wts[64];                   //    256 B
    alignas(16) __shared__ union {
        uint32_t I[2][64][12];                       //  6,144 B
        float    ep[8][288];                         //  9,216 B ([8][8][36] 0-bank-conflict epilogue)
    } s_buf;                                         // Total SMEM = 46,592 B <= 48 KiB -> 2 CTAs/SM!

    constexpr int TOT_W_ELEMS = 4 * K64_STEPS * 2 * 32;
    #pragma unroll 4
    for (int i = tid; i < TOT_W_ELEMS; i += 256) {
        const int l   = i & 31;
        const int sub = (i >> 5) & 1;
        const int rem = i >> 6;
        const int k64 = rem % K64_STEPS;
        const int ns  = rem / K64_STEPS;
        const int hb  = strip_idx * 4 + ns;
        const int64_t goff = (static_cast<int64_t>(e) * 64 + hb) * (W2_PAIRS * 32) + (k64 * 2 + sub) * 32 + l;
        const uint4 wq    = eng_ld_cs_u4(W2_q4 + goff);
        const uint16_t ws = eng_ld_cs_u16(W2_s4 + goff);
        const int c4 = sub * 4;
        s_W[ns][k64][l][c4 + 0] = wq.x;
        s_W[ns][k64][l][c4 + 1] = wq.y;
        s_W[ns][k64][l][c4 + 2] = wq.z;
        s_W[ns][k64][l][c4 + 3] = wq.w;
        s_Ws_h[ns][k64][l][sub] = ws;
    }
    __syncthreads();

    const int m_off    = m_sub * 32;
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;

    for (int c_base = 0; c_base < cnt; c_base += 64) {
        const int nc   = min(64, cnt - c_base);
        const int nc_w = max(0, min(32, nc - m_off));
        if (tid < nc) {
            const int o = off_base + c_base + tid;
            s_toks[tid] = eng_ld_cg_i32(exp_toks + o);
            s_wts[tid]  = eng_ld_cg_f32(exp_wts + o) * ws2;
        }
        __syncthreads();

        auto issue_cp_I = [&](int slot, int k_idx) {
            if (tid < 128) {
                const int cp_ml   = tid >> 1; // 0..63
                const int cp_half = tid & 1;  // 0..1
                const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
                const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
                eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_buf.I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
            }
            eng_cp_async_commit();
        };

        issue_cp_I(0, 0);
        uint32_t pf_is = (tid < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + 0] : 0u;

        float c0[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float c1[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        #pragma unroll 1
        for (int k64 = 0; k64 < K64_STEPS; ++k64) {
            const int cur_s = k64 & 1;
            eng_cp_async_wait<0>();
            if (tid < 64) s_buf.I[cur_s][tid][8] = pf_is;
            __syncthreads();

            if (k64 + 1 < K64_STEPS) {
                const int nxt_k = k64 + 1;
                issue_cp_I(cur_s ^ 1, nxt_k);
                pf_is = (tid < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + nxt_k] : 0u;
            }

            if (nc_w > 0) {
                const uint32_t a0 = s_W[n_sub][k64][gid][t4],      a1 = s_W[n_sub][k64][gid + 8][t4];
                const uint32_t a2 = s_W[n_sub][k64][gid][4 + t4],  a3 = s_W[n_sub][k64][gid + 8][4 + t4];
                const uint32_t sa0 = (t4 == 0)
                    ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][k64][gid][0])
                    : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][k64][gid + 8][0]) : 0u);
                const uint32_t ba0 = s_W[n_sub][k64][16 + gid][t4],     ba1 = s_W[n_sub][k64][24 + gid][t4];
                const uint32_t ba2 = s_W[n_sub][k64][16 + gid][4 + t4], ba3 = s_W[n_sub][k64][24 + gid][4 + t4];
                const uint32_t sa1 = (t4 == 0)
                    ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][k64][16 + gid][0])
                    : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws_h[n_sub][k64][24 + gid][0]) : 0u);

                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t == 0 || t * 8 < nc_w) {
                        const int ml = m_off + t * 8 + gid;
                        const uint32_t b0 = (ml < nc) ? s_buf.I[cur_s][ml][t4] : 0u;
                        const uint32_t b1 = (ml < nc) ? s_buf.I[cur_s][ml][4 + t4] : 0u;
                        const uint32_t sb = (t4 == 0 && ml < nc) ? s_buf.I[cur_s][ml][8] : 0u;
                        sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                        sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                    }
                }
            }
        }
        __syncthreads();

        if (nc_w > 0) {
            float* my_o = s_buf.ep[wid];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t * 8 < nc_w) {
                    const int nc_tile = min(8, nc_w - t * 8);
                    __syncwarp();
                    my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
                    my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
                    my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
                    my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
                    __syncwarp();

                    for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                        const int c = c_b + c_sub;
                        if (c < nc_tile) {
                            const int ci   = m_off + t * 8 + c;
                            const int tok  = s_toks[ci];
                            const float wt = s_wts[ci];
                            const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                            atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                          out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                                      __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                        }
                    }
                }
            }
        }
        if (c_base + 64 < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave A.2: 8-N-Warp x 1-M-Warp PF64_8N Double-Buffered cp.async.16 MXF4 MoE!
//   - 8 N-warps share ONE 64-token cp.async.16 s_X / s_I tile (2x s_X reuse vs PF128_MXF4!)
//   - Cuts M=4096 tail-tile padding from 1.50x (PF128) -> 1.22x (-18.5% weight reads & MMAs!)
//   - Only 18.7 KiB static SMEM, <= 116 regs/thread, STACK:0, 2 CTAs/SM (512 threads/SM)!
// ============================================================================

// Grid: dim3((N_BLKS + 7) / 8, num_pf64_slots), Block: 256 (8 N-warps x 64 tokens/CTA!)
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage1_pf64_8n_mxf4_k(
    const uint32_t* __restrict__ X_q4,          // [M, 256]
    const uint32_t* __restrict__ X_s4,          // [M, 32]
    const float* __restrict__ X_tok_sc,         // [M]
    const uint4* __restrict__ W13_q,            // [256, n_blks, 64, 32] uint4
    const uint16_t* __restrict__ W13_s,         // [256, n_blks, 64, 32] uint16_t
    const float* __restrict__ W13_ws2,          // [256, 2]
    const MoePfTile* __restrict__ pf_tiles,     // [num_pf64_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint32_t* __restrict__ inter_q4,            // [M * 8, N_BLKS * 2]
    uint32_t* __restrict__ inter_s4,            // [M * 8, N_BLKS / 4]
    int n_blks
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (8 N-warps!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e_init   = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e_init);
    const int off_init = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(64, cnt - c_base);
    if (nc <= 0) return;

    const int n_blk_init = blockIdx.x * 8 + wid;
    if (n_blk_init >= n_blks) return;
    const int64_t w_base = (static_cast<int64_t>(e_init) * N_BLKS + n_blk_init) * 64 * 32;

    constexpr int Q4_STRIDE = N_BLKS * 2;
    __shared__ int32_t  s_toks[64];              //   256 B
    __shared__ int32_t  s_meta[2];               //     8 B ({e, off_base + c_base} -> frees 5 live regs -> STACK:0!)
    __shared__ uint32_t s_W[8][32][8];           // 8,192 B (warp-private!)
    __shared__ uint32_t s_Ws[8][32];             // 1,024 B (warp-private!)
    alignas(16) __shared__ union {
        uint32_t X[2][64][12];                   // 6,144 B
        float    ep[8][288];                     // 9,216 B ([8][8][36] 0-bank-conflict!)
    } s_buf;                                     // Total = 18,704 B!

    if (tid < 64) {
        s_toks[tid] = (tid < nc) ? eng_ld_cg_i32(exp_toks + off_init + c_base + tid) : 0;
    }
    if (tid == 0) {
        s_meta[0] = e_init;
        s_meta[1] = off_init + c_base;
    }
    __syncthreads();

    auto issue_cp_X = [&](int slot, int k_idx) {
        if (tid < 128) {
            const int cp_tok  = tid >> 1; // 0..63
            const int cp_half = tid & 1;  // 0..1
            const uint4* src = reinterpret_cast<const uint4*>(X_q4 + static_cast<int64_t>(s_toks[cp_tok]) * 256 + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_buf.X[slot][cp_tok])[cp_half], src + cp_half, cp_tok < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_X(0, 0);
    uint32_t pf_xs  = (tid < nc) ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + 0] : 0u;
    uint4    pf_wq0 = eng_ld_cs_u4(W13_q + w_base + lane);
    uint4    pf_wq1 = eng_ld_cs_u4(W13_q + w_base + 32 + lane);
    uint32_t pf_wsp = (static_cast<uint32_t>(eng_ld_cs_u16(W13_s + w_base + 32 + lane)) << 16)
                    | static_cast<uint32_t>(eng_ld_cs_u16(W13_s + w_base + lane));

    float g_acc[8][4], u_acc[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
        u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < 32; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < 64) s_buf.X[cur_s][tid][8] = pf_xs;
        s_W[wid][lane][0] = pf_wq0.x; s_W[wid][lane][1] = pf_wq0.y; s_W[wid][lane][2] = pf_wq0.z; s_W[wid][lane][3] = pf_wq0.w;
        s_W[wid][lane][4] = pf_wq1.x; s_W[wid][lane][5] = pf_wq1.y; s_W[wid][lane][6] = pf_wq1.z; s_W[wid][lane][7] = pf_wq1.w;
        s_Ws[wid][lane]   = pf_wsp;
        __syncthreads();

        if (k64 + 1 < 32) {
            const int nxt_k = k64 + 1;
            issue_cp_X(cur_s ^ 1, nxt_k);
            pf_xs = (tid < nc) ? X_s4[static_cast<int64_t>(s_toks[tid]) * 32 + nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2) * 32 + lane;
            pf_wq0 = eng_ld_cs_u4(W13_q + off_n);
            pf_wq1 = eng_ld_cs_u4(W13_q + off_n + 32);
            pf_wsp = (static_cast<uint32_t>(eng_ld_cs_u16(W13_s + off_n + 32)) << 16)
                   | static_cast<uint32_t>(eng_ld_cs_u16(W13_s + off_n));
        }

        const uint32_t ga0 = s_W[wid][gid][t4],      ga1 = s_W[wid][gid + 8][t4];
        const uint32_t ga2 = s_W[wid][gid][4 + t4],  ga3 = s_W[wid][gid + 8][4 + t4];
        const uint32_t gsa = (t4 == 0) ? s_Ws[wid][gid] : ((t4 == 1) ? s_Ws[wid][gid + 8] : 0u);
        const uint32_t ua0 = s_W[wid][16 + gid][t4],     ua1 = s_W[wid][24 + gid][t4];
        const uint32_t ua2 = s_W[wid][16 + gid][4 + t4], ua3 = s_W[wid][24 + gid][4 + t4];
        const uint32_t usa = (t4 == 0) ? s_Ws[wid][16 + gid] : ((t4 == 1) ? s_Ws[wid][24 + gid] : 0u);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t == 0 || t * 8 < nc) {
                const int ml = t * 8 + gid;
                const uint32_t b0 = (ml < nc) ? s_buf.X[cur_s][ml][t4] : 0u;
                const uint32_t b1 = (ml < nc) ? s_buf.X[cur_s][ml][4 + t4] : 0u;
                const uint32_t sb = (t4 == 0 && ml < nc) ? s_buf.X[cur_s][ml][8] : 0u;
                sm120_mma_mxf4_m16n8k64(g_acc[t][0], g_acc[t][1], g_acc[t][2], g_acc[t][3], ga0, ga1, ga2, ga3, b0, b1, gsa, sb);
                sm120_mma_mxf4_m16n8k64(u_acc[t][0], u_acc[t][1], u_acc[t][2], u_acc[t][3], ua0, ua1, ua2, ua3, b0, b1, usa, sb);
            }
        }
    }
    __syncthreads();

    const int e        = s_meta[0];
    const int row_base = s_meta[1];
    const int n_blk    = blockIdx.x * 8 + wid;
    const float ws2_g  = W13_ws2[e * 2 + 0];
    const float ws2_u  = W13_ws2[e * 2 + 1];
    float* my_r = s_buf.ep[wid];
    const int c_sub = lane >> 4;
    const int col   = lane & 15;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t * 8 < nc) {
            const int nc_tile = min(8, nc - t * 8);
            __syncwarp();
            my_r[(t4 * 2 + 0) * 36 + gid]      = g_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + gid]      = g_acc[t][1];
            my_r[(t4 * 2 + 0) * 36 + gid + 8]  = g_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + gid + 8]  = g_acc[t][3];
            my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[t][0]; my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[t][1];
            my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[t][2]; my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[t][3];
            __syncwarp();

            for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                const int c = c_b + c_sub;
                float y = 0.0f;
                if (c < nc_tile) {
                    const int ci = t * 8 + c;
                    const float sc_t = X_tok_sc[s_toks[ci]];
                    const float g = my_r[c * 36 + col] * ws2_g * sc_t;
                    const float u = my_r[c * 36 + 16 + col] * ws2_u * sc_t;
                    y = (eng_silu(g) * u) * (1.0f / SM120_INTER_S2);
                }
                float bmax = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
                const float raw_sc = fminf(fmaxf(bmax * (1.0f / 6.0f), 0.0f), 448.0f);
                __nv_fp8_e4m3 sc_fp8(raw_sc);
                const uint8_t sc_u8 = *reinterpret_cast<const uint8_t*>(&sc_fp8);
                const float sc_f = static_cast<float>(sc_fp8);
                const float yq = (sc_f > 0.0f) ? (y / sc_f) : 0.0f;
                const float yq_hi = __shfl_xor_sync(0xffffffffu, yq, 1);
                const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(yq, yq_hi);
                const uint32_t p0 = b2;
                const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b2, 2);
                const uint32_t p2 = __shfl_xor_sync(0xffffffffu, b2, 4);
                const uint32_t p3 = __shfl_xor_sync(0xffffffffu, b2, 6);
                if (c < nc_tile) {
                    const int64_t row = static_cast<int64_t>(row_base + t * 8 + c);
                    if (col == 0 || col == 8) {
                        inter_q4[row * Q4_STRIDE + n_blk * 2 + (col >> 3)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    }
                    if (col == 0) {
                        reinterpret_cast<uint8_t*>(inter_s4)[row * N_BLKS + n_blk] = sc_u8;
                    }
                }
            }
        }
    }
}

// Grid: dim3(8, num_pf64_slots), Block: 256 (8 N-warps = 256 output cols/CTA x 64 tokens/CTA!)
template <int N_BLKS = 32>
__global__ void __launch_bounds__(256, 2)
moe_nvfp4_stage2_pf64_8n_mxf4_k(
    const uint32_t* __restrict__ inter_q4,      // [M * 8, N_BLKS * 2]
    const uint32_t* __restrict__ inter_s4,      // [M * 8, N_BLKS / 4]
    const uint4* __restrict__ W2_q4,            // [256, 64, N_BLKS / 2, 32] uint4
    const uint16_t* __restrict__ W2_s4,         // [256, 64, N_BLKS / 2, 32] uint16_t
    const float* __restrict__ W2_ws2,           // [256]
    const MoePfTile* __restrict__ pf_tiles,     // [num_pf64_slots]
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16        // [M, 2048] y_buf
) {
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;

    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (8 N-warps = 256 cols/CTA!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    const int aidx     = tile.aidx;
    const int c_base   = tile.c0;
    const int e        = eng_ld_cg_i32(active_exps + aidx);
    const int cnt      = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int nc       = min(64, cnt - c_base);
    if (nc <= 0) return;

    const int h_blk = blockIdx.x * 8 + wid; // 0..63
    const int64_t w_base = (static_cast<int64_t>(e) * 64 + h_blk) * W2_PAIRS * 32;
    const float ws2 = W2_ws2[e] * SM120_INTER_S2;

    __shared__ int32_t  s_toks[64];              //   256 B
    __shared__ float    s_wts[64];               //   256 B
    __shared__ uint32_t s_W[8][32][8];           // 8,192 B (warp-private!)
    __shared__ uint32_t s_Ws[8][32];             // 1,024 B (warp-private!)
    alignas(16) __shared__ union {
        uint32_t I[2][64][12];                   // 6,144 B
        float    ep[8][288];                     // 9,216 B ([8][8][36] 0-bank-conflict!)
    } s_buf;                                     // Total = 18,944 B!

    if (tid < nc) {
        const int o = off_base + c_base + tid;
        s_toks[tid] = eng_ld_cg_i32(exp_toks + o);
        s_wts[tid]  = eng_ld_cg_f32(exp_wts + o) * ws2;
    }
    __syncthreads();

    auto issue_cp_I = [&](int slot, int k_idx) {
        if (tid < 128) {
            const int cp_ml   = tid >> 1; // 0..63
            const int cp_half = tid & 1;  // 0..1
            const int64_t cp_row = static_cast<int64_t>(off_base + c_base + cp_ml);
            const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + cp_row * Q4_STRIDE + k_idx * 8);
            eng_cp_async_cg_16(&reinterpret_cast<uint4*>(s_buf.I[slot][cp_ml])[cp_half], src + cp_half, cp_ml < nc);
        }
        eng_cp_async_commit();
    };

    issue_cp_I(0, 0);
    uint32_t pf_is  = (tid < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + 0] : 0u;
    uint4    pf_wq0 = eng_ld_cs_u4(W2_q4 + w_base + lane);
    uint4    pf_wq1 = eng_ld_cs_u4(W2_q4 + w_base + 32 + lane);
    uint32_t pf_wsp = (static_cast<uint32_t>(eng_ld_cs_u16(W2_s4 + w_base + 32 + lane)) << 16)
                    | static_cast<uint32_t>(eng_ld_cs_u16(W2_s4 + w_base + lane));

    float c0[8][4], c1[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.0f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k64 = 0; k64 < K64_STEPS; ++k64) {
        const int cur_s = k64 & 1;
        eng_cp_async_wait<0>();
        if (tid < 64) s_buf.I[cur_s][tid][8] = pf_is;
        s_W[wid][lane][0] = pf_wq0.x; s_W[wid][lane][1] = pf_wq0.y; s_W[wid][lane][2] = pf_wq0.z; s_W[wid][lane][3] = pf_wq0.w;
        s_W[wid][lane][4] = pf_wq1.x; s_W[wid][lane][5] = pf_wq1.y; s_W[wid][lane][6] = pf_wq1.z; s_W[wid][lane][7] = pf_wq1.w;
        s_Ws[wid][lane]   = pf_wsp;
        __syncthreads();

        if (k64 + 1 < K64_STEPS) {
            const int nxt_k = k64 + 1;
            issue_cp_I(cur_s ^ 1, nxt_k);
            pf_is = (tid < nc) ? inter_s4[static_cast<int64_t>(off_base + c_base + tid) * S4_STRIDE + nxt_k] : 0u;
            const int64_t off_n = w_base + (nxt_k * 2) * 32 + lane;
            pf_wq0 = eng_ld_cs_u4(W2_q4 + off_n);
            pf_wq1 = eng_ld_cs_u4(W2_q4 + off_n + 32);
            pf_wsp = (static_cast<uint32_t>(eng_ld_cs_u16(W2_s4 + off_n + 32)) << 16)
                   | static_cast<uint32_t>(eng_ld_cs_u16(W2_s4 + off_n));
        }

        const uint32_t a0 = s_W[wid][gid][t4],      a1 = s_W[wid][gid + 8][t4];
        const uint32_t a2 = s_W[wid][gid][4 + t4],  a3 = s_W[wid][gid + 8][4 + t4];
        const uint32_t sa0 = (t4 == 0) ? s_Ws[wid][gid] : ((t4 == 1) ? s_Ws[wid][gid + 8] : 0u);
        const uint32_t ba0 = s_W[wid][16 + gid][t4],     ba1 = s_W[wid][24 + gid][t4];
        const uint32_t ba2 = s_W[wid][16 + gid][4 + t4], ba3 = s_W[wid][24 + gid][4 + t4];
        const uint32_t sa1 = (t4 == 0) ? s_Ws[wid][16 + gid] : ((t4 == 1) ? s_Ws[wid][24 + gid] : 0u);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t == 0 || t * 8 < nc) {
                const int ml = t * 8 + gid;
                const uint32_t b0 = (ml < nc) ? s_buf.I[cur_s][ml][t4] : 0u;
                const uint32_t b1 = (ml < nc) ? s_buf.I[cur_s][ml][4 + t4] : 0u;
                const uint32_t sb = (t4 == 0 && ml < nc) ? s_buf.I[cur_s][ml][8] : 0u;
                sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
            }
        }
    }
    __syncthreads();

    float* my_o = s_buf.ep[wid];
    const int pair_col = (lane & 15) << 1;
    const int c_sub    = lane >> 4;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t * 8 < nc) {
            const int nc_tile = min(8, nc - t * 8);
            __syncwarp();
            my_o[(t4 * 2 + 0) * 36 + gid]      = c0[t][0]; my_o[(t4 * 2 + 1) * 36 + gid]      = c0[t][1];
            my_o[(t4 * 2 + 0) * 36 + gid + 8]  = c0[t][2]; my_o[(t4 * 2 + 1) * 36 + gid + 8]  = c0[t][3];
            my_o[(t4 * 2 + 0) * 36 + 16 + gid] = c1[t][0]; my_o[(t4 * 2 + 1) * 36 + 16 + gid] = c1[t][1];
            my_o[(t4 * 2 + 0) * 36 + 24 + gid] = c1[t][2]; my_o[(t4 * 2 + 1) * 36 + 24 + gid] = c1[t][3];
            __syncwarp();

            for (int c_b = 0; c_b < nc_tile; c_b += 2) {
                const int c = c_b + c_sub;
                if (c < nc_tile) {
                    const int ci   = t * 8 + c;
                    const int tok  = s_toks[ci];
                    const float wt = s_wts[ci];
                    const float2 o2 = *reinterpret_cast<const float2*>(&my_o[c * 36 + pair_col]);
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(
                                  out_bf16 + static_cast<int64_t>(tok) * 2048 + h_blk * 32 + pair_col),
                              __floats2bfloat162_rn(o2.x * wt, o2.y * wt));
                }
            }
        }
    }
}

} // namespace q4_eng
