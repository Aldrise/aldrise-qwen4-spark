#pragma once
// Included inside namespace w9_lm, after W9's int8 dot and bound routines.
// Each block owns one disjoint set of 32 vocabulary IDs. Warps share those
// weight tiles and each evaluates 32 consecutive positions. The inner sum
// order, scales, upper keys and tie policy are identical to the W9 screen.
struct alignas(16) W12Stage {
    uint4 q[8][32];
    uint16_t s[8][32];
};

__device__ __forceinline__ void w12_load16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(unsigned(__cvta_generic_to_shared(to))), "l"(from) : "memory");
}

template<int WARPS>
__device__ __forceinline__ void w12_load_group(W12Stage& dst, const uint4* q, const uint16_t* s) {
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 32 * WARPS)
        w12_load16(&dst.q[i >> 5][i & 31], q+i);
    if (threadIdx.x < 32)
        w12_load16(&dst.s[threadIdx.x >> 2][(threadIdx.x & 3)*8], s + threadIdx.x*8);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
w12_lm_screen_k(const Workspace* __restrict__ tmp, const uint4* __restrict__ q,
                const uint16_t* __restrict__ s, float ws2, const __half2* __restrict__ radius,
                uint16_t* __restrict__ upper, packed* best, int M, int V, int off) {
    __shared__ W12Stage tile[2];
    __shared__ float logits[WARPS][8][33];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    const int row = blockIdx.x * 32 + lane, base = blockIdx.x * 64 * 32;
    const int first = warp * 32;
    float accum[4][4][2] = {};
    w12_load_group<WARPS>(tile[0],q+base,s+base);
    #pragma unroll 1
    for (int chunk = 0; chunk < 8; ++chunk) {
        if (chunk < 7) {
            const int start = base + (chunk + 1)*256;
            w12_load_group<WARPS>(tile[(chunk+1)&1],q+start,s+start);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const auto& t0 = tile[chunk&1];
        #pragma unroll 1
        for (int pair = 0; pair < 8; ++pair) {
            unsigned raw[4];
            float2 sc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                raw[j] = reinterpret_cast<const unsigned*>(t0.q[pair])[lane + 32*j];
                sc[j] = scales(t0.s[pair][r + j*8]);
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = 16*chunk + 2*pair + p;
                unsigned a[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned v = __shfl_sync(~0u, raw[j], 2*p + (c>>1), 4);
                    a[j] = unpack(v >> (16*(c&1)));
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int m = first+8*t;
                    // Clamp the final partial tile to a real row. These
                    // duplicate lanes never publish an out-of-range value.
                    const int x = tmp->xq[g][min(m+r,M-1)][c];
                    const float s0 = tmp->xs[g][min(m+2*c,M-1)];
                    const float s1 = tmp->xs[g][min(m+2*c+1,M-1)];
                    #pragma unroll
                    for (int k = 0; k < 4; k += 2) {
                        const int4 d = dot16(a[k],a[k+1],x);
                        const float w0 = p ? sc[k].y : sc[k].x;
                        const float w1 = p ? sc[k+1].y : sc[k+1].x;
                        accum[t][k][0]   = __fmaf_rn(d.x*w0,s0,accum[t][k][0]);
                        accum[t][k][1]   = __fmaf_rn(d.y*w0,s1,accum[t][k][1]);
                        accum[t][k+1][0] = __fmaf_rn(d.z*w1,s0,accum[t][k+1][0]);
                        accum[t][k+1][1] = __fmaf_rn(d.w*w1,s1,accum[t][k+1][1]);
                    }
                }
            }
        }
        __syncthreads(); // consumers done before reusing this stage
    }
    float2 wr16[SEGS];
    #pragma unroll
    for (int sg = 0; sg < SEGS; ++sg) wr16[sg] = __half22float2(radius[static_cast<size_t>(sg) * V + row]);
    // Reuse tile[0] SMEM (after cp.async consumers finished) for s_hx16!
    float2 (*s_hx16)[SEGS] = reinterpret_cast<float2 (*)[SEGS]>(&tile[0]);
    for (int idx = threadIdx.x; idx < M * SEGS; idx += WARPS * 32)
        s_hx16[idx >> 4][idx & 15] = tmp->hx16[idx >> 4][idx & 15];
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            logits[warp][2*c][r+8*j]   = __fmul_rn(accum[t][j][0], ws2);
            logits[warp][2*c+1][r+8*j] = __fmul_rn(accum[t][j][1], ws2);
        }
        __syncwarp();
        #pragma unroll 1
        for (int i = 0; i < 8 && first+8*t+i < M; ++i) {
            const int m = first+8*t+i;
            const float z = logits[warp][i][lane];
            upper[m*V+row] = upper16_seg16(z, wr16, s_hx16[m]);
            const unsigned score = q4_lm_cert::f32_to_ord_u32(isfinite(z) ? z : 0.f);
            const unsigned vmax = __reduce_max_sync(~0u, score);
            const unsigned id = __reduce_max_sync(~0u, score == vmax ? unsigned(off + row) : 0u);
            if (!lane) atomicMax(best + m, (packed(vmax) << 32) | id);
        }
        __syncwarp();
    }
}

// Optional diagnostic. Force the engine's canonical exhaustive dot on the
// same hidden tensor. Never correct the fast result with these answers.
struct W12Audit {
    packed oracle[WIDE_M];
    int force[WIDE_M];
    unsigned calls[WIDE_M+1], checked[WIDE_M+1], skipped[WIDE_M+1], misses[WIDE_M+1];
};
__global__ void w12_lm_compare_k(W12Audit* a, const packed* best, const uint32_t* reach, int M) {
    const int m = threadIdx.x;
    if (!m) ++a->calls[M];
    if (m >= M) return;
    if (reach[m] == 0xff7fffffu && uint32_t(best[m] >> 32) != 0xff7fffffu)
        atomicAdd(a->skipped+M,1u);
    else {
        atomicAdd(a->checked+M,1u);
        if (a->oracle[m] != best[m]) atomicAdd(a->misses+M,1u);
    }
}
inline void w12_audit(W12Audit* a, const bf* x, const bf* w, const packed* best,
                      const uint32_t* reach, int M, int V, int off, cudaStream_t stream) {
    cudaMemsetAsync(a->oracle,0,sizeof(packed)*M,stream);
    cudaMemsetAsync(a->force,0xff,sizeof(int)*M,stream);
    q4_lm_cert::q4_lm_cert_bf16_refine_or_full_k<<<dim3(48,M),128,0,stream>>>(
        x,w,nullptr,a->force,nullptr,a->oracle,V,off,1,1);
    w12_lm_compare_k<<<1,192,0,stream>>>(a,best,reach,M);
}

} // namespace w9_lm
namespace q4_lm_cert {
__global__ void w12_lm_edges_k(
    const __nv_bfloat16* __restrict__ X,              // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16,        // [V_loc, 2048]
    const int32_t* __restrict__ d_tok_ids,            // [M] proposed tokens (0=anchor, 1..M-1=draft/tree nodes)
    const int32_t* __restrict__ d_tree_parent,        // [M] parent index (nullptr => linear parent u-1)
    unsigned long long* __restrict__ Top1Packed_u64,  // [M] exact BF16 incumbent (in/out)
    const float* __restrict__ H_norm_f32,             // [M] outward-nudged ||h_m||_2
    uint32_t* __restrict__ BestLowerOrd_u32,          // [M] in/out ordered float lower bound
    int32_t* __restrict__ CertCount_i32,              // [M] zeroed on unreachable rows
    int32_t* __restrict__ CertOverflow_i32,           // [M] zeroed on unreachable rows
    int M, int V_loc, int V_off,
    float rel_incumbent_slack = 1e-4f
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    __shared__ unsigned long long s_edge_pk[160];
    __shared__ int32_t s_par[160];
    __shared__ uint8_t s_reach[160];

    for (int u = threadIdx.x; u < 160; u += blockDim.x) {
        s_edge_pk[u] = 0ULL;
        s_par[u] = -1;
        s_reach[u] = 0u;
    }
    __syncthreads();

    const int M_cap = min(M,160);
    for (int u = 1 + wid; u < M_cap; u += n_warps) {
        const int p = (d_tree_parent != nullptr) ? d_tree_parent[u] : (u - 1);
        if (lane == 0) s_par[u] = p;
        const int32_t gid = (d_tok_ids != nullptr) ? d_tok_ids[u] : -1;
        const int local_row = gid - V_off;
        if (p >= 0 && p < M_cap && gid >= 0 && local_row >= 0 && local_row < V_loc) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(p) * 2048);
            const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<size_t>(local_row) * 2048);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 xv = x4[i * 32 + lane];
                uint4 wv = w4[i * 32 + lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                const unsigned long long pk = static_cast<unsigned long long>(cert_pack_max_val_id(acc, static_cast<uint32_t>(gid)));
                s_edge_pk[u] = pk;
                atomicMax(&Top1Packed_u64[p], pk);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        s_reach[0] = 1u;
        for (int pass = 0; pass < M_cap; ++pass) {
            bool changed = false;
            for (int u = 1; u < M_cap; ++u) {
                if (s_reach[u]) continue;
                const int p = s_par[u];
                if (p >= 0 && p < M_cap && s_reach[p]) {
                    // Edge (p -> u) can ONLY survive if no already-evaluated exact BF16 row at p strictly beats s_edge_pk[u]!
                    if (s_edge_pk[u] > 0ULL && Top1Packed_u64[p] <= s_edge_pk[u]) {
                        s_reach[u] = 1u;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }
    __syncthreads();

    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        const bool is_reach = (m >= 160) ? true : (s_reach[m] != 0u);
        if (!is_reach) {
            BestLowerOrd_u32[m] = 0xFF7FFFFFu; // +FLT_MAX ordered uint32 (fast-math safe, never NaN!)
            if (CertCount_i32) CertCount_i32[m] = 0;
            if (CertOverflow_i32) CertOverflow_i32[m] = 0;
        } else {
            const uint32_t inc_ord = static_cast<uint32_t>(Top1Packed_u64[m] >> 32);
            if (inc_ord != 0u) {
                const float inc_val = ord_u32_to_f32(inc_ord);
                const float tight_lb = inc_val - rel_incumbent_slack * H_norm_f32[m];
                atomicMax(&BestLowerOrd_u32[m], f32_to_ord_u32(tight_lb));
            }
        }
    }
}
}
namespace w9_lm {
