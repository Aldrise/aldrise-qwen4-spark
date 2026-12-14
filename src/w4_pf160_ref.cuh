namespace q4_eng {
template<int N_BLKS>
__global__ void __launch_bounds__(256,2)
w4_reference_k(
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
}
