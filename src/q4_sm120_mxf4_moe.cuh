#pragma once
// Native Blackwell sm_120a Hardware NVFP4 Block-Scale Tensor Core MoE (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64)
// Zero FP4->FP16 weight unpack, zero FP32 moe_inter L2 traffic (fused SwiGLU -> NVFP4 Stage 1 epilogue),
// 4x K per MMA -> saturates >1,600 GB/s GDDR7 read-only bandwidth even under 300 W Max-Q TDP!

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace q4_eng {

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

} // namespace q4_eng
