// SPDX-License-Identifier: Apache-2.0
#pragma once
// Four warps own 64-channel stripes of one 8-head GQA row. Each warp
// stages its own K and V stripes. Only the reduction of QK crosses warps.
// Ping-pong the partial vectors, leaving one CTA barrier per 16-key tile.
// Sparse rows retain the W9 split order and tree-specific physical path.
// Dense is a separate experiment on linear blocks above the tree limit.
template<bool Dense>
__global__ void __launch_bounds__(128, 3) w13_attn_panel_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    const int32_t* __restrict__ groups, const int32_t* __restrict__ counts,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl,
    const int32_t* __restrict__ base, const int32_t* __restrict__ depth,
    const uint64_t* __restrict__ ancestors, int max_ctx,
    const uint32_t* __restrict__ keep=nullptr) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int S = W9_QSA_SPLITS;
    const int t = blockIdx.x, sp = blockIdx.y, kh = blockIdx.z;
    if(keep && !((*keep>>t)&1u)) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int row = lane >> 2, pair = lane & 3, h = 8 * kh;
    const int pb = *base, dep = depth ? depth[t] : t;
    const int end = pb + dep + 1, complete = end & ~3;
    const int tail = sp == 0 ? (end & 3) : 0;
    const int n = Dense ? (end>>2) : counts[t], chunk = (n + S - 1) / S;
    const int start = sp * chunk, length = max(0, min(chunk, n - start));
    const int nt = (length + 3) >> 2, tiles = nt + (tail != 0);
    __shared__ uint4 kv[2][4][16][8];
    __shared__ float4 partial[2][4][32];
    __shared__ int path[ENG_MAX_TREE_M];
    if (ancestors) {
        if (tid <= t && ((ancestors[t] >> tid) & 1ull))
            path[depth[tid]] = pb + tid;
        __syncthreads();
    }
    const int r=lane>>3, col=lane&7;
    auto issue=[&](int tile) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int g=tile*4+j, tr=j*4+r;
            int p=-1;
            if(tile<nt) {
                if(g<length) p=4*(Dense ? start+g : groups[t*512+start+g])+r;
            } else if(tr<tail) p=complete+tr;
            if(ancestors && p>=pb) p=path[p-pb];
            const bool ok=p>=0 && p<max_ctx;
            const int off=((ok?p:0)*2+kh)*32+w*8+col;
            eng_cp_async_cg_16(&kv[0][w][tr][col^(tr&7)],reinterpret_cast<const uint4*>(kc)+off,ok);
            eng_cp_async_cg_16(&kv[1][w][tr][col^(tr&7)],reinterpret_cast<const uint4*>(vc)+off,ok);
        }
        eng_cp_async_commit();
    };
    if(tiles) issue(0);
    uint2 qb[4];
    const auto* qp = reinterpret_cast<const uint32_t*>(q + (t * 16 + h + row) * 256 + w * 64);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        qb[i] = make_uint2(qp[i * 8 + pair], qp[i * 8 + pair + 4]);
    float m[2]={-1.e30f,-1.e30f},l[2]={};
    float4 out[4]={};
    #pragma unroll 1
    for(int tile=0;tile<tiles;++tile) {
        const int valid=tile<nt ? min(16,4*(length-tile*4)) : tail;
        eng_cp_async_wait<0>();
        __syncwarp();
        float4 a={};
        uint4 v[4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int kr=lane&15, vr=(lane&7)+(lane>>4)*8;
            const int ck=2*i+(lane>>4), cv=2*i+((lane>>3)&1);
            uint4 b;
            eng_ldmatrix_x4(b.x,b.y,b.z,b.w,&kv[0][w][kr][ck^(kr&7)]);
            eng_ldmatrix_x4_trans(v[i].x,v[i].y,v[i].z,v[i].w,&kv[1][w][vr][cv^(vr&7)]);
            eng_mma_m16n8k16_f32_bf16(a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w,qb[i].x,qb[i].y);
        }
        auto& scratch=partial[tile&1];
        scratch[w][lane]=a;
        __syncwarp();
        if(tile+1<tiles) issue(tile+1);
        __syncthreads();
        const float4 a0=scratch[0][lane], a1=scratch[1][lane];
        const float4 a2=scratch[2][lane], a3=scratch[3][lane];
        const float score[4]={
            ((a0.x+a1.x)+(a2.x+a3.x))*0.0625f,
            ((a0.y+a1.y)+(a2.y+a3.y))*0.0625f,
            ((a0.z+a1.z)+(a2.z+a3.z))*0.0625f,
            ((a0.w+a1.w)+(a2.w+a3.w))*0.0625f
        };
        float p[4], alpha[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float mx = fmaxf(row < valid ? score[j] : -1.e30f,
                             row + 8 < valid ? score[j+2] : -1.e30f);
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, off));
            mx = fmaxf(mx, m[j]);
            alpha[j] = tile ? __expf(m[j] - mx) : 0.f;
            p[j]   = row < valid     ? __expf(score[j] - mx)   : 0.f;
            p[j+2] = row + 8 < valid ? __expf(score[j+2] - mx) : 0.f;
            float sum = p[j] + p[j+2];
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                sum += __shfl_xor_sync(FULL, sum, off);
            l[j] = fmaf(l[j], alpha[j], sum);
            m[j] = mx;
        }

        // Keep the running numerator out of the MMA accumulator. Expand P
        // into three BF16 terms and combine the tile with one FP32 FMA.
        uint32_t pt[3][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = p[j*2], y = p[j*2+1];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const auto b = __floats2bfloat162_rn(x,y);
                pt[u][j] = w4_pt(b, lane);
                const float2 f = __bfloat1622float2(b);
                x -= f.x;
                y -= f.y;
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 y = {};
            #pragma unroll
            for (int u = 2; u >= 0; --u)
                eng_mma_m16n8k16_f32_bf16(y.x,y.y,y.z,y.w,v[i].x,v[i].y,v[i].z,v[i].w,pt[u][0],pt[u][1]);
            out[i].x = fmaf(out[i].x, alpha[0], y.x);
            out[i].y = fmaf(out[i].y, alpha[1], y.y);
            out[i].z = fmaf(out[i].z, alpha[0], y.z);
            out[i].w = fmaf(out[i].w, alpha[1], y.w);
        }
    }
    const int ml = (t * 16 + h + 2 * pair) * S + sp;
    if (w == 0 && row == 0) {
        pm[ml] = m[0]; pm[ml+S] = m[1];
        pl[ml] = l[0]; pl[ml+S] = l[1];
    }
    float* dst = po + ml * 256 + w * 64 + row;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i*16]             = out[i].x;
        dst[i*16 + S*256]     = out[i].y;
        dst[i*16 + 8]         = out[i].z;
        dst[i*16 + S*256 + 8] = out[i].w;
    }
}

// The long selector still consumes a nonzero histogram. For <= 2048
// complete groups W12 directly scans the score array; set b0 to -1
// for these rows and elide the unused histogram and candidate list.
// Use a batch-wide conservative bound independent of the captured shape.
__device__ __forceinline__ bool w13_attn_short(int base,int first,int rows) {
    return ((base+first+rows)>>2)<=2048;
}

template <bool K_NVFP4>
__global__ void __launch_bounds__(128, 3)
w13_attn_score_k(
    const __nv_bfloat16* __restrict__ qsa_q,      // [M_tot, 4, 128]
    const uint4* __restrict__ qsa_k_q4,           // [max_groups, 4] (used when K_NVFP4)
    const uint32_t* __restrict__ qsa_k_s8,        // [max_groups, 2] (used when K_NVFP4)
    const __nv_bfloat16* __restrict__ qsa_k_bf16, // [max_groups, 128] (used when !K_NVFP4)
    float* __restrict__ scores_out,               // [M_batch, scores_stride]
    uint32_t* __restrict__ d_hist256,             // [M_batch, 256] (pre-zeroed!)
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth,     // nullable [M_tot]
    int t_off, int M_batch, int scores_stride, bool has_tree_extra
) {
    const int t_start = blockIdx.y * 12;
    const int mt = min(12, M_batch - t_start);
    if (mt <= 0) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos_base = *d_pos_base;
    const int g0_base  = pos_base >> 2;
    const bool skip=w13_attn_short(pos_base,t_off,M_batch);
    if (int(blockIdx.x)*64>=((pos_base+t_off+M_batch)>>2)) return;

    __shared__ __half2  s_Q[48][64];     // 12,288 B XOR-swizzled [4*mt, 128] FP16
    __shared__ __half2  s_K[4][16][16];  //  4,096 B XOR-swizzled [4 warps][16 groups][2 x k16]
    __shared__ uint32_t s_hist[12][256]; // 12,288 B CTA-local non-zero score histogram!
    __shared__ int32_t  s_comp_g[12];
    __shared__ int32_t  s_g_limit;

    if (tid < 12) {
        if (tid < mt) {
            const int tg = t_off + t_start + tid;
            const int pt = pos_base + (d_tree_depth ? d_tree_depth[tg] : tg);
            s_comp_g[tid] = min(scores_stride, (pt + 1) >> 2);
        } else {
            s_comp_g[tid] = 0;
        }
    }
    if(!skip) for (int idx = tid; idx < mt * 256; idx += 128) s_hist[idx >> 8][idx & 255] = 0u;

    // Load ALL 4*mt Q vectors [4*mt, 128] BF16 -> XOR-swizzled FP16 SMEM ONCE!
    const int n_qrows = mt * 4;
    for (int idx = tid; idx < 48 * 16; idx += 128) {
        const int qr = idx >> 4; // 0..47
        const int c8 = idx & 15; // 0..15 (16 uint4s = 128 elems)
        const int kt = c8 >> 1;  // 0..7
        const int c1 = c8 & 1;   // 0..1
        const int dst_c4 = kt * 2 + (c1 ^ ((qr >> 2) & 1));
        uint4 ov = make_uint4(0, 0, 0, 0);
        if (qr < n_qrows) {
            const int tg = t_off + t_start + (qr >> 2);
            const int h  = qr & 3;
            const uint4 qv = reinterpret_cast<const uint4*>(qsa_q + (static_cast<int64_t>(tg) * 4 + h) * 128)[c8];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = __float22half2_rn(__bfloat1622float2(qb[i]));
        }
        reinterpret_cast<uint4*>(s_Q[qr])[dst_c4] = ov;
    }
    __syncthreads();
    if (tid == 0) {
        int mx = 0;
        for (int i = 0; i < mt; ++i) mx = max(mx, s_comp_g[i]);
        s_g_limit = has_tree_extra ? min(g0_base, mx) : mx;
    }
    __syncthreads();
    const int g_limit = s_g_limit;
    if (g_limit <= 0) return;

    const int n_tiles = (mt + 1) >> 1; // 1..6 N-tiles of 8 Q-rows (= 2 tokens/tile!)
    const int gr   = lane >> 1; // 0..15
    const int hlf  = lane & 1;  // 0 (dims 0..63) or 1 (dims 64..127)
    const int sw   = (gr >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    const int g_stride = gridDim.x * 64;
    for (int g_base = (blockIdx.x * 4 + wid) * 16; g_base < g_limit; g_base += g_stride) {
        float c0[6], c1[6], c2[6], c3[6];
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }

        const int g = g_base + gr;
        const bool g_ok = (g < g_limit);

        if constexpr (K_NVFP4) {
            uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
            uint32_t sc4 = 0u;
            if (g_ok) {
                qa  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 0);
                qb  = eng_ld_cs_u4(qsa_k_q4 + static_cast<int64_t>(g) * 4 + hlf * 2 + 1);
                sc4 = eng_ld_cs_u32(qsa_k_s8 + static_cast<int64_t>(g) * 2 + hlf);
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint2 wq = (sub == 0) ? make_uint2(qa.x, qa.y)
                               : ((sub == 1) ? make_uint2(qa.z, qa.w)
                               : ((sub == 2) ? make_uint2(qb.x, qb.y) : make_uint2(qb.z, qb.w)));
                const uint8_t sc_u8 = static_cast<uint8_t>((sc4 >> (sub * 8)) & 0xFFu);
                const __half2 sc_h2 = __half2half2(__float2half_rn(eng_decode_fp8_e4m3(sc_u8)));
                __half2 wh[8];
                eng_unpack16_fp4_h2_hw(wq, wh);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc_h2);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        } else {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
                if (g_ok) {
                    const int64_t k_off = static_cast<int64_t>(g) * 128 + (hlf * 4 + sub) * 16;
                    v0 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 0);
                    v1 = eng_ld_cs_u4(reinterpret_cast<const uint4*>(qsa_k_bf16 + k_off) + 1);
                }
                __half2 wh[8];
                const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wh[i]     = __float22half2_rn(__bfloat1622float2(b0p[i]));
                    wh[4 + i] = __float22half2_rn(__bfloat1622float2(b1p[i]));
                }
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + sw * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                reinterpret_cast<uint4*>(&s_K[wid][gr][hlf * 8 + (sw ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                __syncwarp();

                uint32_t a0, a1, a2, a3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][sub * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_K[wid][ld_r][8 + ld_c]);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    if (nt < n_tiles) {
                        uint32_t b0, b1;
                        eng_ldmatrix_x2(b0, b1, &s_Q[nt * 8 + xb_r][(4 + sub) * 8 + xb_c0]);
                        eng_mma_m16n8k16_f32_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncwarp();
            }
        }

        // Exact sum_{h=0..3} relu(dot) / sqrt(128) via 1-hop warp shuffle + store + SMEM non-zero hist!
        const int g_lo = g_base + gid;
        const int g_hi = g_base + gid + 8;
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
            if (nt >= n_tiles) break;
            const float v_lo = fmaxf(0.0f, c0[nt]) + fmaxf(0.0f, c1[nt]);
            const float v_hi = fmaxf(0.0f, c2[nt]) + fmaxf(0.0f, c3[nt]);
            const float s_lo = (v_lo + __shfl_xor_sync(0xffffffffu, v_lo, 1)) * INV_SQRT128;
            const float s_hi = (v_hi + __shfl_xor_sync(0xffffffffu, v_hi, 1)) * INV_SQRT128;
            if ((t4 & 1) == 0) {
                const int tl = nt * 2 + (t4 >> 1);
                if (tl < mt) {
                    const int cg = s_comp_g[tl];
                    const int64_t row_off = static_cast<int64_t>(t_start + tl) * scores_stride;
                    if (g_lo < cg && g_lo < g_limit) {
                        scores_out[row_off + g_lo] = s_lo;
                        if (!skip && s_lo > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_lo))], 1u);
                    }
                    if (g_hi < cg && g_hi < g_limit) {
                        scores_out[row_off + g_hi] = s_hi;
                        if (!skip && s_hi > 0.0f) atomicAdd(&s_hist[tl][q4_qsa_hist_bin(__float_as_uint(s_hi))], 1u);
                    }
                }
            }
        }
    }

    if(skip) return;
    __syncthreads();
    for (int idx = tid; idx < mt * 256; idx += 128) {
        const uint32_t c = s_hist[idx >> 8][idx & 255];
        if (c > 0u) atomicAdd(&d_hist256[(t_start + (idx >> 8)) * 256 + (idx & 255)], c);
    }
}

__global__ void w13_attn_find_k(
    const uint32_t* __restrict__ d_hist256,   // [M_batch, 256]
    int32_t* __restrict__ d_b0,               // [M_batch]: -2=small(<=512), -1=nz<=512, 0..255=bin
    uint32_t* __restrict__ d_cnts,            // [M_batch, 2] = {gt_cnt, eq_cnt}
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int blk_step = 1
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= M_batch) return;
    if (w13_attn_short(*d_pos_base,t_off,M_batch)) {
        if(!tid) d_b0[t]=-1;
        return;
    }
    __shared__ uint32_t sh[256];
    sh[tid] = d_hist256[t * 256 + tid];
    __syncthreads();
    if (tid == 0) {
        const int pos_base = *d_pos_base;
        const int tg = t_off + t;
        const int cg = (blk_step > 1)
            ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
            : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);
        d_cnts[t * 2 + 0] = 0u;
        d_cnts[t * 2 + 1] = 0u;
        if (cg <= Q4Plan::QSA_GROUP_BUDGET) {
            d_b0[t] = -2;
            return;
        }
        uint32_t cum = 0u;
        int chosen = -1;
        for (int b = 255; b >= 0; --b) {
            cum += sh[b];
            if (cum >= Q4Plan::QSA_GROUP_BUDGET) { chosen = b; break; }
        }
        d_b0[t] = chosen;
    }
}

__global__ void w13_attn_collect_k(
    const float* __restrict__ scores,         // [M_batch, scores_stride]
    const int32_t* __restrict__ d_b0,         // [M_batch]
    uint32_t* __restrict__ d_cnts,            // [M_batch, 2] = {gt_cnt, eq_cnt}
    int32_t* __restrict__ d_cand_gt,          // [M_batch, 512]
    uint64_t* __restrict__ d_cand_eq,         // [M_batch, ENG_QSA_EQ_CAP]: pack (uint64(u) << 32) | uint32(g)
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int n_sp, int blk_step = 1
) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= M_batch) return;
    if (w13_attn_short(*d_pos_base,t_off,M_batch)) {
        
        return;
    }
    const int b0 = d_b0[t];
    if (b0 == -2) return;

    const int pos_base = *d_pos_base;
    const int tg = t_off + t;
    const int cg = (blk_step > 1)
        ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
        : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);

    const int chunk = (cg + n_sp - 1) / n_sp;
    const int g0 = sp * chunk;
    const int g1 = min(cg, g0 + chunk);
    if (g0 >= g1) return;

    const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
    int32_t*  dst_gt = d_cand_gt + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    uint64_t* dst_eq = d_cand_eq + static_cast<int64_t>(t) * ENG_QSA_EQ_CAP;

    for (int g = g0 + tid; g < g1; g += 256) {
        const float sc = srow[g];
        if (sc > 0.0f) {
            const uint32_t u = __float_as_uint(sc);
            const int bin = q4_qsa_hist_bin(u);
            if (bin > b0) {
                const uint32_t pos = atomicAdd(&d_cnts[t * 2 + 0], 1u);
                if (pos < Q4Plan::QSA_GROUP_BUDGET) dst_gt[pos] = g;
            } else if (bin == b0) {
                const uint32_t pos = atomicAdd(&d_cnts[t * 2 + 1], 1u);
                if (pos < ENG_QSA_EQ_CAP) dst_eq[pos] = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(g);
            }
        }
    }
}

#include "w13_dec_attn_extra.cuh"
