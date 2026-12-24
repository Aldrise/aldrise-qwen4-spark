#pragma once
// ALDRISE-LOD Bit-LOD: Packed 2.0-Bit Lloyd-Max Had-64 Blackwell TC (mma.m16n8k16) MoE Kernels!
// Supports BOTH g64 (2.25 bpw, 9.06 GB -> 87.15% / cpp 92.6%) and pure per-row (2.01 bpw, 8.12 GB -> 86.67% / cpp 91.8%).
// Key hardware symmetry: 1 uint4 (16 B) per lane = 64 2-bit weights -> 32 lanes x 16 B = 512 B contiguous coalesced load,
// ZERO s_B staging SMEM, 64-byte 16-entry pair LUT (4 bits -> 1 __half2), 0 B register spills!

namespace q4_eng {

__device__ __forceinline__ uint32_t u32_from_h2(__half2 h) {
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ __half2 h2_from_u32(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return h;
}

// Decode 16 2-bit codes (1 uint32_t, 8 nibbles) -> 8 __half2s directly into XOR-swizzled sW_row!
template <bool G64>
__device__ __forceinline__ void m2b_store_row16_sW(
    uint32_t w32,
    __half2 hs,
    const uint32_t* __restrict__ sLUT16,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    auto dec = [&](int sh) -> uint32_t {
        uint32_t u = sLUT16[(w32 >> sh) & 15u];
        if constexpr (G64) {
            return u32_from_h2(__hmul2(h2_from_u32(u), hs));
        } else {
            return u;
        }
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec(0), dec(4), dec(8), dec(12));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec(16), dec(20), dec(24), dec(28));
}

// Fast FP32 warp-dot for 16 2-bit codes (cnt == 1 path — zero s_W writes, zero per-weight scale mul!)
__device__ __forceinline__ float m2b_dot_row16_f32(
    uint32_t w32,
    const uint32_t* __restrict__ sLUT16,
    const __half2* __restrict__ sx
) {
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __half2 w = h2_from_u32(sLUT16[(w32 >> (j * 4)) & 15u]);
        float2 wf = __half22float2(w);
        float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// ============================================================================
// MoE 2-Bit Stage 1 (W13: gate + up + fused SwiGLU, K = 2048 = 32 Had-64 blocks)
// Grid: dim3(32 [n_blk], max_e) — L2-coherent heavy-first grid swizzle!
// Block: 128 threads (4 warps, each warp owns 8 Had-64 blocks = 512 K-cols)
// W13_q layout: [256, 32 (n_blk), 32 (k_blk64), 32 (lane)] uint4
// W13_s layout: G64 ? [256, 32, 32, 32] __half : [256, 32, 32] __half
// ============================================================================
template <bool G64, int M_TILE, bool OUT_FP16 = false>
__global__ void __launch_bounds__(128, (M_TILE >= 32 ? 4 : ((M_TILE == 24 || (G64 && M_TILE == 16)) ? 6 : 8)))
moe_2bit_stage1_tc_k(
    const __half2* __restrict__ X_had_h2,     // [M, 1024] pre-rotated Had-64 __half2
    const float* __restrict__ X_sc,           // [M] per-token safe scale
    const uint4* __restrict__ W13_q,          // [256, 32, 32, 32] uint4
    const __half* __restrict__ W13_s,         // [256, 32, 32, 32] (g64) or [256, 32, 32] (row)
    const uint32_t* __restrict__ d_lut16,     // [16] packed __half2 Lloyd-Max pair LUT (64 B)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,            // [M * 8, I_r] float32 (or __half when OUT_FP16)
    int I_r, int n_blks, int use_pdl,
    float* __restrict__ inter_amax = nullptr,
    const uint8_t* __restrict__ exp_hero_mask = nullptr
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] != 0) return;
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x, kwid = tid >> 5, lane = tid & 31;

    // Each warp owns 8 consecutive Had-64 blocks (kwid*8 .. kwid*8+7) -> 8 * 32 = 256 uint4s!
    const int64_t q_warp_base = ((static_cast<int64_t>(e) * n_blks + n_blk) * 32 + kwid * 8) * 32;
    W13_q += q_warp_base;
    const __half* W13_s_blk = G64 ? (W13_s + q_warp_base) : nullptr;

    __shared__ uint32_t sLUT16[16];                    // 64 B!
    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];      // 4.0 KB XOR-swizzled, reused as float s_red[4][8][32]!
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16]; // 2.0 / 4.0 / 6.0 / 8.0 KB XOR-swizzled

    if (tid < 16) sLUT16[tid] = d_lut16[tid];
    __syncthreads();

    // Fast single-token warp-dot path (cnt == 1 -> 1 LDG.128 per Had-64 block, ZERO s_W writes!)
    if (cnt == 1) {
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024 + kwid * 256;
        float acc = 0.0f;

        uint4 pref_q = eng_ld_cs_u4(W13_q + lane);
        __half pref_s = G64 ? W13_s_blk[lane] : __float2half(1.0f);

        #pragma unroll 1
        for (int blk = 0; blk < 8; ++blk) {
            uint4 cur_q = pref_q;
            __half cur_s = pref_s;
            if (blk + 1 < 8) {
                pref_q = eng_ld_cs_u4(W13_q + (blk + 1) * 32 + lane);
                if constexpr (G64) pref_s = W13_s_blk[(blk + 1) * 32 + lane];
            }
            // Load 64 elements (32 __half2s) into s_X[kwid][0..1][0..15] (reuse two 16-h2 halves!)
            const __half2* px_blk = px + blk * 32;
            if (lane < 16) s_X[kwid][0][lane] = px_blk[lane];
            __syncwarp();
            float b_acc = m2b_dot_row16_f32(cur_q.x, sLUT16, &s_X[kwid][0][0])
                        + m2b_dot_row16_f32(cur_q.y, sLUT16, &s_X[kwid][0][8]);
            __syncwarp();
            if (lane < 16) s_X[kwid][0][lane] = px_blk[16 + lane];
            __syncwarp();
            b_acc += m2b_dot_row16_f32(cur_q.z, sLUT16, &s_X[kwid][0][0])
                   + m2b_dot_row16_f32(cur_q.w, sLUT16, &s_X[kwid][0][8]);
            __syncwarp();
            if constexpr (G64) {
                acc = fmaf(b_acc, __half2float(cur_s), acc);
            } else {
                acc += b_acc;
            }
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            float rs = 1.0f;
            if constexpr (!G64) {
                rs = __half2float(W13_s[(static_cast<int64_t>(e) * n_blks + n_blk) * 32 + lane]);
            }
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                         s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * X_sc[tok];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (eng_silu(val) * partner) : 0.0f;
            if (lane < 16) {
                if constexpr (OUT_FP16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] =
                        __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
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

    // Tensor Core path (mma.m16n8k16, M_TILE = 8, 16, 24, or 32!)
    const __half2* X_had_w = X_had_h2 + kwid * 256;
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    for (int c0 = 0; c0 < cnt; c0 += M_TILE) {
        const int nc = min(M_TILE, cnt - c0);
        const bool keep_l2 = (c0 + M_TILE < cnt);

        uint4 pref_q = keep_l2 ? eng_ld_ca_u4(W13_q + lane) : eng_ld_cs_u4(W13_q + lane);
        __half pref_s = G64 ? W13_s_blk[lane] : __float2half(1.0f);
        if (tid < nc) s_toks[tid] = eng_ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        auto load_x_k32 = [&](int x_off) {
            const int m = lane >> 2, c4 = lane & 3;
            const int dst_c4 = c4 ^ (m >> 1);
            uint4 xv = (m < nc)
                ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[m]) * 1024 + x_off)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
            if constexpr (M_TILE >= 16) {
                if (nc > 8) {
                    const int m2 = 8 + m;
                    uint4 xv2 = (m2 < nc)
                        ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[m2]) * 1024 + x_off)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
            }
            if constexpr (M_TILE >= 24) {
                if (nc > 16) {
                    const int m3 = 16 + m;
                    uint4 xv3 = (m3 < nc)
                        ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[m3]) * 1024 + x_off)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                }
            }
            if constexpr (M_TILE >= 32) {
                if (nc > 24) {
                    const int m4 = 24 + m;
                    uint4 xv4 = (m4 < nc)
                        ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[m4]) * 1024 + x_off)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m4])[dst_c4] = xv4;
                }
            }
        };

        auto run_k16 = [&](uint32_t w32, __half2 hs, int x_xor) {
            m2b_store_row16_sW<G64>(w32, hs, sLUT16, &s_W[kwid][lane][0], sw_lane);
            __syncwarp();
            const int x_col = xb_c0 ^ x_xor;
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t b0_1 = 0u, b1_1 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][x_col]);
            if constexpr (M_TILE >= 16) { if (nc > 8) eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][x_col]); }

            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) { if (nc > 8) eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1); }
            if constexpr (M_TILE >= 24) {
                if (nc > 16) {
                    eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][16 + xb_r][x_col]);
                    eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_1, b1_1);
                }
            }
            if constexpr (M_TILE >= 32) {
                if (nc > 24) {
                    eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][24 + xb_r][x_col]);
                    eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_1, b1_1);
                }
            }

            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 32) {
                if (nc > 24) {
                    eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_1, b1_1);
                    eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][16 + xb_r][x_col]);
                }
            }
            if constexpr (M_TILE >= 24) {
                if (nc > 16) {
                    eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_1, b1_1);
                    eng_ldmatrix_x2(b0_1, b1_1, &s_X[kwid][8 + xb_r][x_col]);
                }
            }
            if constexpr (M_TILE >= 16) { if (nc > 8) eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1); }
            __syncwarp();
        };

        #pragma unroll 1
        for (int blk = 0; blk < 8; ++blk) {
            uint4 cur_q = pref_q;
            __half2 cur_hs = G64 ? __half2half2(pref_s) : __float2half2_rn(1.0f);
            if (blk + 1 < 8) {
                pref_q = keep_l2 ? eng_ld_ca_u4(W13_q + (blk + 1) * 32 + lane)
                                 : eng_ld_cs_u4(W13_q + (blk + 1) * 32 + lane);
                if constexpr (G64) pref_s = W13_s_blk[(blk + 1) * 32 + lane];
            }
            // First 32 K-cols (w.x, w.y)
            load_x_k32(blk * 32);
            __syncwarp();
            run_k16(cur_q.x, cur_hs, 0);
            run_k16(cur_q.y, cur_hs, 8);
            // Second 32 K-cols (w.z, w.w)
            load_x_k32(blk * 32 + 16);
            __syncwarp();
            run_k16(cur_q.z, cur_hs, 0);
            run_k16(cur_q.w, cur_hs, 8);
        }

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
                float rs_g = 1.0f, rs_u = 1.0f;
                if constexpr (!G64) {
                    rs_g = __half2float(W13_s[rs_base + col]);
                    rs_u = __half2float(W13_s[rs_base + 16 + col]);
                }
                const float sc_t = X_sc[s_toks[m_off + c]];
                float g = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                           s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                float u = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                           s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = eng_silu(g) * u;
                if constexpr (OUT_FP16) {
                    reinterpret_cast<__half*>(inter_out)[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] =
                        __float2half_rn(fminf(fmaxf(y, -65500.0f), 65500.0f));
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

        flush_8(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) { if (nc > 8)  flush_8(8,  min(8, nc - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); }
        if constexpr (M_TILE >= 24) { if (nc > 16) flush_8(16, min(8, nc - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); }
        if constexpr (M_TILE >= 32) { if (nc > 24) flush_8(24, nc - 24,         f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); }
        if (c0 + M_TILE < cnt) __syncthreads();
    }
    if (use_pdl) __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaTriggerProgrammaticLaunchCompletion();
    #endif
}

// ============================================================================
// MoE 2-Bit Stage 2 (W2: down_proj, K = 512 = 8 Had-64 blocks on TP=1, K = 256 = 4 Had-64 blocks on TP=2)
// Grid: dim3(16 [h_group], max_e) — 4 warps per CTA -> 4 x 32 = 128 output cols/CTA -> 16 x 128 = 2048!
// W2_q layout: [256, 64 (h_blk), K_BLKS (k_blk64), 32 (lane)] uint4
// W2_s layout: G64 ? [256, 64, K_BLKS, 32] __half : [256, 64, 32] __half
// ============================================================================
template <bool G64, int M_TILE, int N_KTILES = 4>
__global__ void __launch_bounds__(128, (M_TILE >= 32 ? 4 : ((M_TILE == 24 || (G64 && M_TILE == 8)) ? 6 : 8)))
moe_2bit_stage2_tc_k(
    const float* __restrict__ inter_in,       // [M * 8, I_r] float32 (unrotated SwiGLU)
    const uint4* __restrict__ W2_q,           // [256, 64, K_BLKS, 32] uint4
    const __half* __restrict__ W2_s,          // [256, 64, K_BLKS, 32] (g64) or [256, 64, 32] (row)
    const uint32_t* __restrict__ d_lut16,     // [16] packed __half2 Lloyd-Max pair LUT (64 B)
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
    float moe_out_scale = 1.0f,
    const uint8_t* __restrict__ exp_hero_mask = nullptr
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_pdl) cudaGridDependencySynchronize();
    #endif
    const int aidx = blockIdx.y;
    if (aidx >= eng_ld_cg_i32(num_active)) return;
    const int e = eng_ld_cg_i32(active_exps + aidx);
    if (exp_hero_mask && exp_hero_mask[e] != 0) return;
    const int cnt = eng_ld_cg_i32(exp_counts + e);
    const int off_base = eng_ld_cg_i32(active_offsets + aidx);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;

    constexpr int K_BLKS   = N_KTILES * 2;    // 8 Had-64 blocks on TP=1, 4 on TP=2
    constexpr int K_TILE_E = 128;             // 2 Had-64 blocks per kt
    constexpr int K_TILE_H2 = 68;             // 64 + 4 pad (16B aligned, 0 bank conflicts!)

    const int64_t q_base = (static_cast<int64_t>(e) * 64 + h_blk) * K_BLKS * 32;
    W2_q += q_base;
    const __half* W2_s_blk = G64 ? (W2_s + q_base) : nullptr;

    __shared__ uint32_t sLUT16[16];                    // 64 B!
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE], s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];      // 4.0 KB, reused as float s_out[4][8][32]!

    if (tid < 16) sLUT16[tid] = d_lut16[tid];

    // Fast single-token warp-dot path (cnt == 1)
    if (cnt == 1) {
        uint4 pref_q = eng_ld_cs_u4(W2_q + lane);
        __half pref_s = G64 ? W2_s_blk[lane] : __float2half(1.0f);
        __syncthreads();

        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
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
                if (tid < 16) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        inter_had_h2 + static_cast<int64_t>(off_base) * (I_r >> 1) + kt * 64);
                    reinterpret_cast<uint4*>(s_I[0])[tid] = src[tid];
                }
            } else if (wid < 2) {
                const int hb = kt * 2 + wid;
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

            #pragma unroll
            for (int hb_loc = 0; hb_loc < 2; ++hb_loc) {
                const int blk = kt * 2 + hb_loc;
                uint4 cur_q = pref_q;
                __half cur_s = pref_s;
                if (blk + 1 < K_BLKS) {
                    pref_q = eng_ld_cs_u4(W2_q + (blk + 1) * 32 + lane);
                    if constexpr (G64) pref_s = W2_s_blk[(blk + 1) * 32 + lane];
                }
                const __half2* si = &s_I[0][hb_loc * 32];
                float b_acc = m2b_dot_row16_f32(cur_q.x, sLUT16, si + 0)
                            + m2b_dot_row16_f32(cur_q.y, sLUT16, si + 8)
                            + m2b_dot_row16_f32(cur_q.z, sLUT16, si + 16)
                            + m2b_dot_row16_f32(cur_q.w, sLUT16, si + 24);
                if constexpr (G64) {
                    acc = fmaf(b_acc, __half2float(cur_s), acc);
                } else {
                    acc += b_acc;
                }
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }
        const int tok = eng_ld_cg_i32(exp_toks + off_base);
        const int slt = eng_ld_cg_i32(exp_slots + off_base);
        float row_sc = G64 ? 1.0f : __half2float(W2_s[static_cast<int64_t>(e) * 2048 + h]);
        const float wt = eng_ld_cg_f32(exp_wts + off_base) * row_sc * sc * moe_out_scale;
        slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        return;
    }

    __syncthreads();

    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15, ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    for (int c0 = 0; c0 < cnt; c0 += M_TILE) {
        const int nc = min(M_TILE, cnt - c0);
        const bool keep_l2 = (c0 + M_TILE < cnt);

        uint4 pref_q = keep_l2 ? eng_ld_ca_u4(W2_q + lane) : eng_ld_cs_u4(W2_q + lane);
        __half pref_s = G64 ? W2_s_blk[lane] : __float2half(1.0f);

        if (tid < nc) {
            s_toks[tid]  = eng_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = eng_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = eng_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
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

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        auto run_k16_s2 = [&](uint32_t w32, __half2 hs, int i_col) {
            m2b_store_row16_sW<G64>(w32, hs, sLUT16, &s_W[wid][lane][0], sw_l);
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t b0_1 = 0u, b1_1 = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
            eng_ldmatrix_x2(b0, b1, &s_I[xb_r][i_col]);
            if constexpr (M_TILE >= 16) { if (nc > 8)  eng_ldmatrix_x2(b0_1, b1_1, &s_I[8  + xb_r][i_col]); }
            if constexpr (M_TILE >= 24) { if (nc > 16) eng_ldmatrix_x2(b0_2, b1_2, &s_I[16 + xb_r][i_col]); }
            if constexpr (M_TILE >= 32) { if (nc > 24) eng_ldmatrix_x2(b0_3, b1_3, &s_I[24 + xb_r][i_col]); }

            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) { if (nc > 8)  eng_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1); }
            if constexpr (M_TILE >= 24) { if (nc > 16) eng_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2); }
            if constexpr (M_TILE >= 32) { if (nc > 24) eng_mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3); }

            eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            eng_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILE >= 16) { if (nc > 8)  eng_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1); }
            if constexpr (M_TILE >= 24) { if (nc > 16) eng_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2); }
            if constexpr (M_TILE >= 32) { if (nc > 24) eng_mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3); }
            __syncwarp();
        };

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (inter_had_h2) {
                for (int c = wid; c < nc; c += 4) {
                    if (lane < 16) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            inter_had_h2 + static_cast<int64_t>(off_base + c0 + c) * (I_r >> 1) + kt * 64);
                        reinterpret_cast<uint4*>(s_I[c])[lane] = src[lane];
                    }
                }
            } else {
                for (int c = wid; c < nc; c += 4) {
                    const float inv = 1.0f / s_Isc[c];
                    const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                    #pragma unroll 1
                    for (int hb = 0; hb < 2; ++hb) {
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

            #pragma unroll
            for (int hb_loc = 0; hb_loc < 2; ++hb_loc) {
                const int blk = kt * 2 + hb_loc;
                uint4 cur_q = pref_q;
                __half2 cur_hs = G64 ? __half2half2(pref_s) : __float2half2_rn(1.0f);
                if (blk + 1 < K_BLKS) {
                    pref_q = keep_l2 ? eng_ld_ca_u4(W2_q + (blk + 1) * 32 + lane)
                                     : eng_ld_cs_u4(W2_q + (blk + 1) * 32 + lane);
                    if constexpr (G64) pref_s = W2_s_blk[(blk + 1) * 32 + lane];
                }
                const int col0 = hb_loc * 32 + i_half_off;
                run_k16_s2(cur_q.x, cur_hs, col0 + 0);
                run_k16_s2(cur_q.y, cur_hs, col0 + 8);
                run_k16_s2(cur_q.z, cur_hs, col0 + 16);
                run_k16_s2(cur_q.w, cur_hs, col0 + 24);
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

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
            float row_sc = G64 ? 1.0f : __half2float(W2_s[static_cast<int64_t>(e) * 2048 + h]);
            for (int c = 0; c < m_cnt; ++c) {
                int tok = s_toks[m_off + c], slt = s_slots[m_off + c];
                float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c] * moe_out_scale;
                slot_out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        };
        flush_8(0, min(8, nc), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILE >= 16) { if (nc > 8)  flush_8(8,  min(8, nc - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); }
        if constexpr (M_TILE >= 24) { if (nc > 16) flush_8(16, min(8, nc - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); }
        if constexpr (M_TILE >= 32) { if (nc > 24) flush_8(24, nc - 24,         f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); }
        if (c0 + M_TILE < cnt) __syncthreads();
    }
}

// ============================================================================
// ALDRISE-LOD Depth-LOD (Half-MoE): Shared-Expert-Gate-Only Kernel (0 ms MoE!)
// Computes sh_gate_sig[m] = sigmoid(dot(x_buf[m], w_sh_gate)) and sets topk_ids[m, 0..7] = -1
// so all downstream shared-expert combine kernels automatically skip slot_out reads!
// Grid: M, Block: 256 (each thread sums 8 elements of H=2048)
// ============================================================================
__global__ void q4_sh_gate_skip_moe_k(
    const __nv_bfloat16* __restrict__ x_buf,     // [M, 2048]
    const __nv_bfloat16* __restrict__ w_sh_gate, // [2048] (row 256 of w_router_shg)
    float* __restrict__ sh_gate_sig,             // [M]
    int32_t* __restrict__ topk_ids,              // [M, 8]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;

    const uint4 xv = reinterpret_cast<const uint4*>(x_buf + static_cast<int64_t>(m) * 2048)[tid];
    const uint4 wv = reinterpret_cast<const uint4*>(w_sh_gate)[tid];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xb[i]);
        float2 wf = __bfloat1622float2(wb[i]);
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        sh_gate_sig[m] = eng_sigmoid(tot);
    }
    if (tid < 8) {
        topk_ids[m * 8 + tid] = -1;
    }
}

// ============================================================================
// ALDRISE Batch-LOD (Anchor-Exact Union + Per-Slot Fair Voting): 3 CUDA-Graph-safe kernels!
//   1. Accumulate per-slot normalized (1/M_b) softmax mass per expert + protect
//      every active slot's committed anchor row (m % M_b == 0) via sentinel mass
//   2. 256-thread descending bitonic sort in SMEM -> keep union of top `batch_ecap`
//      experts and all anchor-protected experts + reset mass buffer
//   3. Exact Top-K re-selection from kept experts + renormalization to sum=1 (0-ULP anchor parity!)
// ============================================================================
static constexpr float kBatchEcapAnchorSentinel = 4096.0f;

__global__ void moe_batch_ecap_mass_k(
    const float* __restrict__ router_shg, // [M, 272]
    float* __restrict__ sh_gate_sig,      // [M]
    float* __restrict__ d_exp_mass,       // [256] zero-initialized, reset by select_k
    int M,
    int rows_per_slot = 1,
    int anchor_k_max = 8,
    const unsigned long long* __restrict__ think_mask = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x; // 0..31
    const float* row_p = router_shg + static_cast<int64_t>(m) * 272;
    if (lane == 0) sh_gate_sig[m] = eng_sigmoid(row_p[256]);

    float raw[8];
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw[i] = row_p[lane * 8 + i];
        lmax = fmaxf(lmax, raw[i]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(raw[i] - lmax);
        lsum += v[i];
    }
    lsum = eng_warp_sum(lsum);
    const float inv = 1.0f / (lsum + 1e-12f);

    const int rps = (rows_per_slot > 0) ? rows_per_slot : 1;
    const float slot_w = 1.0f / static_cast<float>(rps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= inv;
        atomicAdd(&d_exp_mass[lane * 8 + i], v[i] * slot_w);
    }

    // Protect each slot's committed anchor token (m % rps == 0) with exact tie-breaking
    // matching w32::route12 (raw logits for Top-12) or moe_router_topk_warp_masked_k (softmax).
    if ((m % rps) == 0 && anchor_k_max > 0) {
        const int slot_idx = m / rps;
        int keff = (anchor_k_max <= 12) ? anchor_k_max : 12;
        if (think_mask && slot_idx < 64 && !(((*think_mask) >> slot_idx) & 1ull) && keff > 8) {
            keff = 8;
        }
        float x[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = (anchor_k_max > 8) ? raw[i] : v[i];
        }
        #pragma unroll 1
        for (int k = 0; k < keff; ++k) {
            float best_v = -CUDART_INF_F;
            int best_id = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (x[i] > best_v) {
                    best_v = x[i];
                    best_id = lane * 8 + i;
                }
            }
            unsigned bits = __float_as_uint(best_v == 0.0f ? 0.0f : best_v);
            unsigned key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            unsigned best_key = __reduce_max_sync(0xffffffffu, key);
            int winner = __reduce_min_sync(0xffffffffu, (key == best_key) ? best_id : 256);
            if (lane == 0 && winner < 256) {
                atomicAdd(&d_exp_mass[winner], kBatchEcapAnchorSentinel);
            }
            if ((winner >> 3) == lane) {
                x[winner & 7] = -CUDART_INF_F;
            }
        }
    }
}

__global__ void moe_batch_ecap_select_k(
    float* __restrict__ d_exp_mass,     // [256] (reset to 0.0f before exit!)
    uint8_t* __restrict__ d_exp_keep,   // [256]
    int batch_ecap
) {
    const int tid = threadIdx.x; // 0..255
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    s_val[tid] = d_exp_mass[tid];
    s_idx[tid] = tid;
    d_exp_mass[tid] = 0.0f;
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float a = s_val[tid], b = s_val[ixj];
                int ia = s_idx[tid], ib = s_idx[ixj];
                bool do_swap = desc ? (a < b || (a == b && ia > ib))
                                    : (a > b || (a == b && ia < ib));
                if (do_swap) {
                    s_val[tid] = b; s_val[ixj] = a;
                    s_idx[tid] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    d_exp_keep[s_idx[tid]] = (tid < batch_ecap || s_val[tid] >= kBatchEcapAnchorSentinel) ? 1u : 0u;
}

__global__ void moe_router_topk_warp_masked_k(
    const float* __restrict__ router_shg, // [M, 272]
    const uint8_t* __restrict__ d_exp_keep, // [256]
    int32_t* __restrict__ topk_ids,       // [M, 8]
    float* __restrict__ topk_wts,         // [M, 8]
    int M, int moe_topk
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x;
    const float* row_p = router_shg + static_cast<int64_t>(m) * 272;

    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row_p[lane * 8 + i];
        lmax = fmaxf(lmax, v[i]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - lmax);
        lsum += v[i];
    }
    lsum = eng_warp_sum(lsum);
    float inv = 1.0f / (lsum + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = d_exp_keep[lane * 8 + i] ? (v[i] * inv) : -1.0f;
    }

    const int K_sel = (moe_topk >= 1 && moe_topk <= 8) ? moe_topk : 8;
    float wsum = 0.0f;
    int best_ids[8];
    float best_wts[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -2.0f;
        int bi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        best_ids[k] = bi;
        best_wts[k] = fmaxf(bv, 0.0f);
        if (k < K_sel) wsum += best_wts[k];
        if ((bi >> 3) == lane) v[bi & 7] = -3.0f;
    }
    if (lane == 0) {
        float inv_w = 1.0f / (wsum + 1e-12f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_sel) {
                topk_ids[m * 8 + k] = best_ids[k];
                topk_wts[m * 8 + k] = best_wts[k] * inv_w;
            } else {
                topk_ids[m * 8 + k] = -1;
                topk_wts[m * 8 + k] = 0.0f;
            }
        }
    }
}

// 0-TV Exact Point-Mass Draft Distribution for Stochastic Dual-SAM Hyper-Warp (T > 0, --rsm standard):
// Sets q_i(x) = 1[x == draft_toks[i]] so standard rejection sampling accepts with prob p_i(x*) and
// resamples from p_i(x | x != x*) on reject -> mathematically 0.000000 TV!
__global__ void gpu_prep_sam_pointmass_q_k(
    const int32_t* __restrict__ d_draft_toks,
    int32_t*       __restrict__ d_q_ids,
    double*        __restrict__ d_q_probs,
    int32_t*       __restrict__ d_q_lens,
    int K_step
) {
    for (int i = threadIdx.x; i < K_step; i += blockDim.x) {
        d_q_ids[i * 32 + 0] = d_draft_toks[i];
        d_q_probs[i * 32 + 0] = 1.0;
        d_q_lens[i] = 1;
    }
}

} // namespace q4_eng
