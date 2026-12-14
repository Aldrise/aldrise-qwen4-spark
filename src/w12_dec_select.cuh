// SPDX-License-Identifier: Apache-2.0
// Top-512 for one row of at most 2048 groups. Ceiling checked in the
// calling kernel, including tree depth. Selection happens before any
// candidate pooling. Keep ascending group order and break ties by index.
__device__ __forceinline__ void w12_select_2k(
    const float* row, int n, int* groups) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    __shared__ unsigned hist[256], counts[8], offsets[64], prefix, need;
    constexpr unsigned full=0xffffffffu;
    unsigned values[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int g=i*256+tid;
        values[i]=g<n?__float_as_uint(fmaxf(0.f,row[g])):0u;
    }
    if(!tid) { prefix=0; need=512; }
    __syncthreads();
    // Four descending radix steps. Parallel prefix across 8 warps avoids
    // the serial per-byte bin search in the long-context implementation.
    #pragma unroll
    for(int pass=0;pass<4;++pass) {
        constexpr unsigned all=~0u;
        const int shift=24-8*pass;
        const unsigned mask=pass ? all<<(shift+8) : 0u;
        const unsigned key=prefix, rank=need;
        hist[tid]=0;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;++i) {
            const unsigned x=values[i];
            if(i*256+tid<n && (x&mask)==key)
                atomicAdd(&hist[255u-((x>>shift)&255u)],1u);
        }
        __syncthreads();
        const unsigned hits=hist[tid];
        unsigned c=hits;
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            const unsigned prev=__shfl_up_sync(full,c,d);
            if(lane>=d) c+=prev;
        }
        if(lane==31) counts[warp]=c;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<7;++j) if(warp>j) c+=counts[j];
        if(c>=rank && c-hits<rank) {
            prefix=key|((255u-tid)<<shift);
            need=rank-(c-hits);
        }
        __syncthreads();
    }
    // Count strictly larger and tied keys in packed 16-bit fields.
    const unsigned key=prefix, ties=need;
    unsigned prior[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        const bool valid=i*256+tid<n;
        unsigned gt=__ballot_sync(full,valid && values[i]>key);
        unsigned eq=__ballot_sync(full,valid && values[i]==key);
        unsigned low=(1u<<lane)-1u;
        prior[i]=__popc(gt&low)+(__popc(eq&low)<<16);
        if(!lane) offsets[8*i+warp]=__popc(gt)+(__popc(eq)<<16);
    }
    __syncthreads();
    if(!warp) {
        unsigned a=offsets[2*lane], b=offsets[2*lane+1], c=a+b;
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            const unsigned prev=__shfl_up_sync(full,c,d);
            if(lane>=d) c+=prev;
        }
        offsets[2*lane]=c-a-b;
        offsets[2*lane+1]=c-b;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;++i) {
        const unsigned idx=prior[i]+offsets[8*i+warp];
        if(i*256+tid<n && (values[i]>key || (values[i]==key && (idx>>16)<ties)))
            groups[(idx&65535u)+min(idx>>16,ties)]=i*256+tid;
    }
}

__global__ void w12_finalize_k(
    const float* __restrict__ scores,         // [M_batch, scores_stride] (only touched on b0==-1 or eq overflow!)
    const int32_t* __restrict__ d_b0,         // [M_batch]
    const uint32_t* __restrict__ d_cnts,      // [M_batch, 2]
    const int32_t* __restrict__ d_cand_gt,    // [M_batch, 512]
    const uint64_t* __restrict__ d_cand_eq,   // [M_batch, ENG_QSA_EQ_CAP]
    int32_t* __restrict__ sel_groups,         // [M_tot, 512]
    int32_t* __restrict__ n_sel_out,          // [M_tot]
    const int32_t* __restrict__ d_pos_base,
    const int32_t* __restrict__ d_tree_depth, // nullable
    int t_off, int M_batch, int scores_stride, int blk_step = 1
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= M_batch) return;

    const int tg = t_off + t;
    const int pos_base = *d_pos_base;
    const int cg = (blk_step > 1)
        ? min(scores_stride, (pos_base + tg * blk_step) >> 2)
        : min(scores_stride, (pos_base + (d_tree_depth ? d_tree_depth[tg] : tg) + 1) >> 2);
    int32_t* dst = sel_groups + static_cast<int64_t>(tg) * Q4Plan::QSA_GROUP_BUDGET;

    const int b0 = d_b0[t];
    if (b0 == -2 || cg <= Q4Plan::QSA_GROUP_BUDGET) {
        for (int i = tid; i < Q4Plan::QSA_GROUP_BUDGET; i += 256) dst[i] = (i < cg) ? i : -1;
        if (tid == 0) n_sel_out[tg] = cg;
        return;
    }

    if(cg<=2048) {
        w12_select_2k(scores+static_cast<int64_t>(t)*scores_stride,cg,dst);
        if(tid==0) n_sel_out[tg]=Q4Plan::QSA_GROUP_BUDGET;
        return;
    }

    __shared__ int32_t  s_out[512];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_wpos;

    const uint32_t gt_cnt = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), d_cnts[t * 2 + 0]);
    const uint32_t eq_cnt = d_cnts[t * 2 + 1];
    const int32_t*  c_gt = d_cand_gt + static_cast<int64_t>(t) * Q4Plan::QSA_GROUP_BUDGET;
    const uint64_t* c_eq = d_cand_eq + static_cast<int64_t>(t) * ENG_QSA_EQ_CAP;

    if (b0 == -1) {
        // <= 512 non-zero scores total: take all non-zeros + fill remainder with lowest-index zeros!
        for (int i = tid; i < static_cast<int>(gt_cnt); i += 256) s_out[i] = c_gt[i];
        if (tid == 0) s_wpos = gt_cnt;
        __syncthreads();
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        const int wid = tid >> 5, lane = tid & 31;
        const uint32_t lane_mask = (1u << lane) - 1u;
        __shared__ uint16_t s_wz[8];
        for (int g0 = 0; g0 < cg && s_wpos < Q4Plan::QSA_GROUP_BUDGET; g0 += 256) {
            const int g = g0 + tid;
            const bool is_z = (g < cg) && (srow[g] <= 0.0f);
            const uint32_t mz = __ballot_sync(0xffffffffu, is_z);
            if (lane == 0) s_wz[wid] = static_cast<uint16_t>(__popc(mz));
            __syncthreads();
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_wz[w];
            const uint32_t wp = s_wpos + pre + static_cast<uint32_t>(__popc(mz & lane_mask));
            if (is_z && wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += s_wz[w];
                s_wpos = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), s_wpos + tot);
            }
            __syncthreads();
        }
    } else if (eq_cnt <= ENG_QSA_EQ_CAP) {
        // Fast path (99.999%): all gt_cnt (<512) + exact top (512 - gt_cnt) from c_eq[0..eq_cnt-1]!
        for (int i = tid; i < static_cast<int>(gt_cnt); i += 256) s_out[i] = c_gt[i];
        const uint32_t rem0 = Q4Plan::QSA_GROUP_BUDGET - gt_cnt;
        if (rem0 > 0u) {
            if (tid == 0) { s_prefix = 0u; s_need = rem0; s_wpos = gt_cnt; }
            __syncthreads();
            // 4-pass 8-bit MSB radix over <= 8192 uint32_t u keys (positive floats!)
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
                const uint32_t cur_pref = s_prefix;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < eq_cnt; i += 256) {
                    const uint32_t u = static_cast<uint32_t>(c_eq[i] >> 32);
                    if ((u & mask_hi) == cur_pref) atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t rem = s_need;
                    uint32_t chosen = 0u;
                    for (int b = 255; b >= 0; --b) {
                        uint32_t c = s_hist[b];
                        if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                        rem -= c;
                    }
                    s_prefix = cur_pref | (chosen << shift);
                    s_need = rem;
                }
                __syncthreads();
            }
            const uint32_t u_thr = s_prefix;
            // Collect all strictly > u_thr from c_eq
            for (uint32_t i = tid; i < eq_cnt; i += 256) {
                const uint64_t kv = c_eq[i];
                if (static_cast<uint32_t>(kv >> 32) > u_thr) {
                    const uint32_t wp = atomicAdd(&s_wpos, 1u);
                    if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = static_cast<int32_t>(kv & 0xFFFFFFFFu);
                }
            }
            __syncthreads();
            // Exact lowest-index tie-break for u == u_thr (3-pass 8-bit radix ascending on g!)
            const uint32_t eq_need = (s_wpos < Q4Plan::QSA_GROUP_BUDGET) ? (Q4Plan::QSA_GROUP_BUDGET - s_wpos) : 0u;
            if (eq_need > 0u) {
                if (tid == 0) { s_prefix = 0u; s_need = eq_need; }
                __syncthreads();
                #pragma unroll
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - pass * 8;
                    const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (24 - pass * 8));
                    const uint32_t cur_pref = s_prefix;
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t i = tid; i < eq_cnt; i += 256) {
                        const uint64_t kv = c_eq[i];
                        if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                            const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                            if ((g & mask_hi) == cur_pref) atomicAdd(&s_hist[(g >> shift) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t rem = s_need;
                        uint32_t chosen = 0u;
                        for (int b = 0; b < 256; ++b) {
                            uint32_t c = s_hist[b];
                            if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                            rem -= c;
                        }
                        s_prefix = cur_pref | (chosen << shift);
                        s_need = rem;
                    }
                    __syncthreads();
                }
                const uint32_t g_thr = s_prefix;
                for (uint32_t i = tid; i < eq_cnt; i += 256) {
                    const uint64_t kv = c_eq[i];
                    if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                        const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                        if (g <= g_thr) {
                            const uint32_t wp = atomicAdd(&s_wpos, 1u);
                            if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = static_cast<int32_t>(g);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Rare overflow fallback (eq_cnt > 8192): exact 4-pass MSB radix directly on scores[t, 0..cg-1] (skipping u==0)!
        const float* srow = scores + static_cast<int64_t>(t) * scores_stride;
        if (tid == 0) { s_prefix = 0u; s_need = Q4Plan::QSA_GROUP_BUDGET; s_wpos = 0u; }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
            const uint32_t cur_pref = s_prefix;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int g = tid; g < cg; g += 256) {
                const float sc = srow[g];
                const uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
                if ((u & mask_hi) == cur_pref) atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t rem = s_need;
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = s_hist[b];
                    if (rem <= c) { chosen = static_cast<uint32_t>(b); break; }
                    rem -= c;
                }
                s_prefix = cur_pref | (chosen << shift);
                s_need = rem;
            }
            __syncthreads();
        }
        const uint32_t u_thr = s_prefix;
        for (int g = tid; g < cg; g += 256) {
            const float sc = srow[g];
            const uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            if (u > u_thr) {
                const uint32_t wp = atomicAdd(&s_wpos, 1u);
                if (wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            }
        }
        __syncthreads();
        const int wid = tid >> 5, lane = tid & 31;
        const uint32_t lane_mask = (1u << lane) - 1u;
        __shared__ uint16_t s_we[8];
        for (int g0 = 0; g0 < cg && s_wpos < Q4Plan::QSA_GROUP_BUDGET; g0 += 256) {
            const int g = g0 + tid;
            bool is_e = false;
            if (g < cg) {
                const float sc = srow[g];
                is_e = (((sc > 0.0f) ? __float_as_uint(sc) : 0u) == u_thr);
            }
            const uint32_t me = __ballot_sync(0xffffffffu, is_e);
            if (lane == 0) s_we[wid] = static_cast<uint16_t>(__popc(me));
            __syncthreads();
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_we[w];
            const uint32_t wp = s_wpos + pre + static_cast<uint32_t>(__popc(me & lane_mask));
            if (is_e && wp < Q4Plan::QSA_GROUP_BUDGET) s_out[wp] = g;
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += s_we[w];
                s_wpos = min(static_cast<uint32_t>(Q4Plan::QSA_GROUP_BUDGET), s_wpos + tot);
            }
            __syncthreads();
        }
    }

    // 512-element parallel Bitonic Sort into exact ascending order (< 1.5 us)!
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + p * 256;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t a = s_out[i], b = s_out[ixj];
                    if (asc ? (a > b) : (a < b)) { s_out[i] = b; s_out[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    dst[tid]       = s_out[tid];
    dst[tid + 256] = s_out[tid + 256];
    if (tid == 0) n_sel_out[tg] = Q4Plan::QSA_GROUP_BUDGET;
}
