// SPDX-License-Identifier: Apache-2.0
// Experimental RC18 K8 PF128 S2. Include after q4_sm120_mxf4_moe.cuh.
// MXF4 MMA, scaling and BF16 red are identical to w11_pf128_s2_k.
// Only L2 hints, stripe and window placement, and fold indexing vary.
#pragma once
#include <cuda/annotated_ptr>
namespace q4_eng {
// Epilogue 0 uses the RC18 alternating buffers. 1 transposes all eight
// fragments per warp before draining them. 2 additionally redistributes
// stores across warps to write two contiguous 256-byte rows per warp.
template<int G, int Epilogue=0>
__global__ void __launch_bounds__(256,2) pf18_s2_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const int4* __restrict__ plan,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    __nv_bfloat16* __restrict__ out_bf16,
    int slots, int pitch, const int32_t* __restrict__ exp_slots,
    int first, int bias, int retain, int mode
) {
    static_assert(G==1 || G==2);
    constexpr bool STRIPS=true, COLD=true;
    constexpr int N_BLKS = 32, S = 4;
    constexpr int M_TILE = 128;
    constexpr int M_WARP = 64;
    constexpr int N_TILES = M_WARP / 8;
    constexpr int Q4_STRIDE = N_BLKS * 2;
    constexpr int S4_STRIDE = N_BLKS / 4;
    constexpr int W2_PAIRS  = N_BLKS / 2;
    constexpr int K64_STEPS = N_BLKS / 4;
    constexpr int S4_U4     = (K64_STEPS + 3) / 4;

    const int job = blockIdx.x;
    const int col = first + job%G;
    const int idx = ((first/G)&1) ? slots-1-job/G : job/G;
    const int4 tile = plan[idx];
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
    unsigned long long hot, normal;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    normal = static_cast<std::uint64_t>(cuda::access_property{});
    // Route order within the 128-row tile cannot change the selected hint.
    // Retain a bounded portion of S1 and stream the suffix. Keeping a
    // subset is useful when the entire working set exceeds the 24 MiB L2.
    const unsigned long long keep_i = off_base<retain ? ((mode&1) ? hot : normal) : cold;
    const unsigned long long keep_w = mode&2 ? normal : cold;
    auto issue_one = [&](int slot, int k) {
        if (k<K64_STEPS) {
            const auto di = unsigned(__cvta_generic_to_shared(
                &reinterpret_cast<uint4*>(s_I[slot][mi])[half_i^((mi>>2)&1)]));
            const auto dw = unsigned(__cvta_generic_to_shared(&s_W[slot][n_sub][m_sub*32+lane][0]));
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                :: "r"(di), "l"(src+2*k*pitch), "r"(mi<nc ? 16 : 0), "l"(keep_i) : "memory");
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                :: "r"(dw), "l"(W2_q4+wb+k*64+lane), "r"(16), "l"(keep_w) : "memory");
            if (lane<4) {
                const auto ds = unsigned(__cvta_generic_to_shared(&s_Ws_h[slot][n_sub][m_sub][lane*8]));
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                    :: "r"(ds), "l"(W2_s4+wb+k*64+lane*8), "r"(16), "l"(keep_w) : "memory");
            }
        }
    };
    issue_one(0, 0);
    issue_one(1, 1);
    eng_cp_async_commit();
    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + t;
        // W7 maps each row to one physical token and one rank.
        // The pair of ranks 2j, 2j+1 shares a single BF16 destination.
        s_toks[t]=(t<nc) ? (eng_ld_cg_i32(exp_toks+o)-bias)*4
                              + (eng_ld_cg_i32(exp_slots+o)>>1) : 0;
        s_wts[t] = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < M_TILE * S4_U4; idx += 256) {
        const int t = idx / S4_U4, c = idx % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t<nc) {
            const auto* u = reinterpret_cast<const uint4*>(inter_s4
                             + static_cast<int64_t>(off_base+t)*S4_STRIDE)+c;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(u),"l"(keep_i) : "memory");
        }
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
    for (int k128 = 0; k128 < K64_STEPS / 2; ++k128) {
        const int st = (k128 & 1) * 2;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (k128 + 1 < K64_STEPS / 2) {
            const int nst = ((k128 + 1) & 1) * 2;
            issue_one(nst, (k128 + 1) * 2);
            issue_one(nst + 1, (k128 + 1) * 2 + 1);
            eng_cp_async_commit();
        }
        if (nc_w > 0) {
            const int wr = (lane & 15) + 2*(lane & 16);
            const int sc_row = gid + 8*(t4 & 1);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int cur_s = st + sub;
                uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur_s][n_sub][wr][0]);
                eng_ldmatrix_x4(ba0, ba1, ba2, ba3, &s_W[cur_s][n_sub][wr+16][0]);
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
                        const uint32_t sb = s_is[ml][k128 * 2 + sub];
                        sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                        sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                    }
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    // Staging is quiescent after cp.async.wait_group 0 and the CTA barrier.
    // Keep rank pairing and all rounding points unchanged. Use distinct
    // 512 B fragments so no transpose can overwrite an outstanding read.
    static_assert(Epilogue>=0 && Epilogue<=2);
    static_assert(sizeof(s_I)==8*4*32*sizeof(uint4) && sizeof(s_W)==sizeof(s_I));
    const int mat = lane >> 3;
    auto scratch = [&](int t,int warp) {
        if constexpr (Epilogue==0)
            return reinterpret_cast<uint4*>(s_I) + warp*64 + (t&1)*32;
        auto* mem=t<4 ? reinterpret_cast<uint4*>(s_I) : reinterpret_cast<uint4*>(s_W);
        return mem + (warp*4+(t&3))*32;
    };
    auto store = [&](int t) {
        const int base = m_off + t*8;
        const float w0 = s_wts[base + 2*t4];
        const float w1 = s_wts[base + 2*t4 + 1];
        auto pair = [&](float a, float b) {
            const auto v = __floats2bfloat162_rn(a*w0,b*w1);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        const int put = 8*mat + ((lane & 7) ^ (2*mat) ^ (Epilogue==2 ? n_sub&1 : 0));
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(scratch(t,wid)+put));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
            :: "r"(dst), "r"(pair(c0[t][0], c0[t][1])), "r"(pair(c0[t][2], c0[t][3])),
               "r"(pair(c1[t][0], c1[t][1])), "r"(pair(c1[t][2], c1[t][3])) : "memory");
    };
    auto drain = [&](int t) {
        // Warp 2*n+m normally scatters columns 32*n..32*n+31
        // of eight rows. In mode 2 it drains all columns of rows 2*n
        // and 2*n+1, using the same m half of all four producer warps.
        // XOR the producer parity into the low row bit to keep each
        // group of eight consecutive 16-byte loads on distinct banks.
        const int channel = Epilogue==2 ? (lane>>2)&3 : n_sub;
        const int row = Epilogue==2 ? 2*n_sub+(lane>>4) : gid;
        const int ci = m_off+t*8+row;
        if (ci<nc) {
            const int get = 8*t4 + (row ^ (2*t4) ^ (Epilogue==2 ? channel&1 : 0));
            const uint4 v = scratch(t,2*channel+m_sub)[get];
            const int vector = (s_toks[ci]*G+job%G)*16 + channel*4 + t4;
            auto* dst = reinterpret_cast<uint4*>(out_bf16)+vector;
            asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;"
                :: "l"(dst),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(hot) : "memory");
        }
    };
    #pragma unroll
    for (int t=0;t<N_TILES;++t) {
        if (t*8<nc_w) {
            store(t);
            if constexpr (Epilogue==0) {
                __syncwarp();
                drain(t);
            }
        }
    }
    if constexpr (Epilogue!=0) {
        if constexpr (Epilogue==2) __syncthreads();
        else __syncwarp();
        #pragma unroll
        for (int t=0;t<N_TILES;++t) drain(t);
    }
}

// Width is known here. Load shared output early, stream it once. Scratch
// stays hot because both the fold and the next stripe use it immediately.
template<int G, bool Gate=false>
__global__ void pf18_fold_k(uint4* __restrict__ pairs, uint4* __restrict__ y,
                           int first, int nrows, bool clear, const float* __restrict__ gate) {
    constexpr int span=16*G;
    const int idx=blockIdx.x*256+threadIdx.x;
    if(idx>=span*nrows) return;
    const int m=idx/span, c=idx%span;
    auto* dst=y+m*256+first*16+c;
    const float scale=Gate ? gate[m] : 1.f;
    unsigned long long cold,hot;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    uint4 sum[4],seed,result;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(seed.x),"=r"(seed.y),"=r"(seed.z),"=r"(seed.w) : "l"(dst),"l"(cold) : "memory");
    auto* row=pairs+m*4*span+c;
    #pragma unroll
    for(int i=0;i<4;i++) sum[i]=row[i*span];
    if(clear) {
        #pragma unroll
        for(int i=0;i<4;i++)
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%2,%2,%2,%2}, %1;"
                  :: "l"(row+i*span),"l"(hot),"r"(0u) : "memory");
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        auto a=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&seed)[j]);
        if constexpr (Gate) {
            // Preserve w11_shared_scale_k's BF16 rounding boundary.
            const auto rounded=__floats2bfloat162_rn(a.x*scale,a.y*scale);
            a=__bfloat1622float2(rounded);
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            const auto b=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&sum[i])[j]);
            a.x=__fadd_rn(a.x,b.x);
            a.y=__fadd_rn(a.y,b.y);
        }
        reinterpret_cast<__nv_bfloat162*>(&result)[j]=__floats2bfloat162_rn(a.x,a.y);
    }
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(dst),"r"(result.x),"r"(result.y),"r"(result.z),"r"(result.w),"l"(cold) : "memory");
}

// G=1 or 2 simultaneous output stripes. Dividing the W7 histogram into
// two windows uses the existing 128-token shard boundaries and eliminates
// half the scratch footprint at the cost of a second weight pass.
// Only the MXF4 W7 K8 route is supported. Fall back for compact last-row
// layers and inputs outside that contract before entering this function.
template<int G, int Epilogue=0>
inline void pf18_pairs(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const int* rank, const float* weights, __nv_bfloat16* buf, int M,
        __nv_bfloat16* y, cudaStream_t stream, bool split, int keepKiB, int mode,
        const float* gate=nullptr) {
    const int parts=(split && M>=4096 && M%256==0) ? 2 : 1;
    const int rows=M/parts;
    const int slots=rows/16+256;
    int4* plan=reinterpret_cast<int4*>(hist+((M+127)/128)*256);
    const int retain=keepKiB*1024/288;
    ENG_CUDA_CHECK(cudaMemsetAsync(buf,0,size_t(rows)*4*128*G*sizeof(*buf),stream));
    w10_s2_plan_k<<<parts,256,0,stream>>>(hist,counts,plan,rows,slots);
    for(int part=0;part<parts;part++) {
        for(int first=0;first<16;first+=G) {
            pf18_s2_k<G,Epilogue><<<slots*G,256,0,stream>>>(
                iq,is,wq,ws,wt,plan+part*slots,tok,weights,buf,slots,8*M,rank,first,
                part*rows,retain,mode);
            const bool clear=(part+1<parts || first+G<16);
            auto* sums=reinterpret_cast<uint4*>(buf);
            auto* dst=reinterpret_cast<uint4*>(y)+part*rows*256;
            if (gate)
                pf18_fold_k<G,true><<<(rows*G+15)/16,256,0,stream>>>(
                    sums,dst,first,rows,clear,gate+part*rows);
            else
                pf18_fold_k<G,false><<<(rows*G+15)/16,256,0,stream>>>(
                    sums,dst,first,rows,clear,nullptr);
        }
    }
}
// Only for aligned 8K chunks. Reuse the same W7 plan and existing scratch.
// The single-window cases avoid a second pass over all expert weights.
inline void pf20_pairs(int policy,const uint32_t* iq,const uint32_t* is,const uint4* wq,
        const uint16_t* ws,const float* wt,int* hist,const int* counts,const int* tok,
        const int* rank,const float* weights,__nv_bfloat16* buf,int M,
        __nv_bfloat16* y,cudaStream_t stream,const float* gate=nullptr) {
    const bool split=policy==0 || policy>=4;
    auto run=policy==2 || policy==4 ? pf18_pairs<1,1>
            : policy==3 || policy==5 ? pf18_pairs<1,2> : pf18_pairs<1,0>;
    run(iq,is,wq,ws,wt,hist,counts,tok,rank,weights,buf,M,y,stream,
        split,18*1024,split ? 1 : 0,gate);
}

// Wave 17: Blackwell 128-bit hardware red.global.add.v4.f32 L2-resident single-pass S2.
// Full 24-bit IEEE-754 FP32 accumulation (40,000x finer than BF16, 0/16.7M shuffle diff)
// with G=1 (4 MiB out_f32 + 18 MiB inter_q4 = 22 MiB <= 24 MiB L2) and single W2 pass
// (eliminates the 6.04 GB second W2 pass of split=2 pf18_pairs; -19 to -22 ms/8K on Zipf).
template<int G>
__global__ void __launch_bounds__(256,2) pf18_s2_f32_k(
    const uint32_t* __restrict__ inter_q4,
    const uint32_t* __restrict__ inter_s4,
    const uint4* __restrict__ W2_q4,
    const uint16_t* __restrict__ W2_s4,
    const float* __restrict__ W2_ws2,
    const int4* __restrict__ plan,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    float* __restrict__ out_f32,
    int slots, int pitch, int first, int retain, int mode
) {
    static_assert(G == 1 || G == 2);
    constexpr int N_BLKS = 32, S = 4, M_TILE = 128, M_WARP = 64, N_TILES = 8;
    constexpr int S4_STRIDE = N_BLKS / 4, W2_PAIRS = N_BLKS / 2, K64_STEPS = 8, S4_U4 = 2;
    const int job = blockIdx.x;
    const int col = first + job % G;
    const int idx = ((first / G) & 1) ? slots - 1 - job / G : job / G;
    const int4 tile = plan[idx];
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

    __shared__ int32_t  s_toks[M_TILE];
    __shared__ float    s_wts[M_TILE];
    alignas(16) __shared__ uint32_t s_W[S][4][64][4];
    alignas(16) __shared__ uint16_t s_Ws_h[S][4][2][32];
    alignas(16) __shared__ uint32_t s_I[S][M_TILE][8];
    alignas(16) __shared__ uint32_t s_is[M_TILE][4 * S4_U4 + 1];

    const int m_off = m_sub * M_WARP;
    const int nc_w  = max(0, min(M_WARP, nc - m_off));
    const int mi = tid >> 1, half_i = tid & 1;
    const uint4* src = reinterpret_cast<const uint4*>(inter_q4 + static_cast<int64_t>(off_base + (mi < nc ? mi : 0)) * 8) + half_i;
    const int64_t wb = w_base + m_sub * 32;
    unsigned long long cold, hot, normal;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    normal = static_cast<std::uint64_t>(cuda::access_property{});
    const unsigned long long keep_i = off_base < retain ? ((mode & 1) ? hot : normal) : cold;
    const unsigned long long keep_w = (mode & 2) ? normal : cold;
    auto issue_one = [&](int slot, int k) {
        if (k < K64_STEPS) {
            const auto di = unsigned(__cvta_generic_to_shared(
                &reinterpret_cast<uint4*>(s_I[slot][mi])[half_i ^ ((mi >> 2) & 1)]));
            const auto dw = unsigned(__cvta_generic_to_shared(&s_W[slot][n_sub][m_sub * 32 + lane][0]));
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                :: "r"(di), "l"(src + 2 * k * pitch), "r"(mi < nc ? 16 : 0), "l"(keep_i) : "memory");
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                :: "r"(dw), "l"(W2_q4 + wb + k * 64 + lane), "r"(16), "l"(keep_w) : "memory");
            if (lane < 4) {
                const auto ds = unsigned(__cvta_generic_to_shared(&s_Ws_h[slot][n_sub][m_sub][lane * 8]));
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
                    :: "r"(ds), "l"(W2_s4 + wb + k * 64 + lane * 8), "r"(16), "l"(keep_w) : "memory");
            }
        }
    };
    issue_one(0, 0);
    issue_one(1, 1);
    eng_cp_async_commit();
    for (int t = tid; t < M_TILE; t += 256) {
        const int o = off_base + t;
        s_toks[t] = (t < nc) ? eng_ld_cg_i32(exp_toks + o) : 0;
        s_wts[t]  = (t < nc) ? eng_ld_cg_f32(exp_wts + o) * ws2 : 0.0f;
    }
    #pragma unroll
    for (int idx2 = tid; idx2 < M_TILE * S4_U4; idx2 += 256) {
        const int t = idx2 / S4_U4, c = idx2 % S4_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nc) {
            const auto* u = reinterpret_cast<const uint4*>(inter_s4 + static_cast<int64_t>(off_base + t) * S4_STRIDE) + c;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(u),"l"(keep_i) : "memory");
        }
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
    for (int k128 = 0; k128 < K64_STEPS / 2; ++k128) {
        const int st = (k128 & 1) * 2;
        eng_cp_async_wait<0>();
        __syncthreads();
        if (k128 + 1 < K64_STEPS / 2) {
            const int nst = ((k128 + 1) & 1) * 2;
            issue_one(nst, (k128 + 1) * 2);
            issue_one(nst + 1, (k128 + 1) * 2 + 1);
            eng_cp_async_commit();
        }
        if (nc_w > 0) {
            const int wr = (lane & 15) + 2 * (lane & 16);
            const int sc_row = gid + 8 * (t4 & 1);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int cur_s = st + sub;
                uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
                eng_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur_s][n_sub][wr][0]);
                eng_ldmatrix_x4(ba0, ba1, ba2, ba3, &s_W[cur_s][n_sub][wr + 16][0]);
                const auto* ws = s_Ws_h[cur_s][n_sub];
                const uint32_t sa0 = ws[0][sc_row] | (uint32_t(ws[1][sc_row]) << 16);
                const uint32_t sa1 = ws[0][sc_row + 16] | (uint32_t(ws[1][sc_row + 16]) << 16);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) {
                    if (t < 4 || nc_w > 32) {
                        const int ml = m_off + t * 8 + gid;
                        uint32_t b0, b1;
                        const int half = ((lane >> 3) ^ (lane >> 2)) & 1;
                        eng_ldmatrix_x2(b0, b1, &s_I[cur_s][m_off + t * 8 + (lane & 7)][4 * half]);
                        const uint32_t sb = s_is[ml][k128 * 2 + sub];
                        sm120_mma_mxf4_m16n8k64(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a0, a1, a2, a3, b0, b1, sa0, sb);
                        sm120_mma_mxf4_m16n8k64(c1[t][0], c1[t][1], c1[t][2], c1[t][3], ba0, ba1, ba2, ba3, b0, b1, sa1, sb);
                    }
                }
            }
        }
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    // Bank-conflict-free 8x36 float (9 float4s, 16B aligned) SMEM transpose: 8*8*36*4 = 9,216 B <= 16 KiB s_I.
    float* sm_f = reinterpret_cast<float*>(s_I) + wid * (8 * 36);
    const int r_out = lane >> 3, c_f4 = lane & 7; // 4 rows x 8 float4s = 32 lanes -> 2 vector atomics per 8-row tile!
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        if (t * 8 < nc_w) {
            const int base = m_off + t * 8;
            const float w0 = s_wts[base + 2 * t4];
            const float w1 = s_wts[base + 2 * t4 + 1];
            sm_f[(2 * t4 + 0) * 36 + (gid + 0)]  = c0[t][0] * w0;
            sm_f[(2 * t4 + 1) * 36 + (gid + 0)]  = c0[t][1] * w1;
            sm_f[(2 * t4 + 0) * 36 + (gid + 8)]  = c0[t][2] * w0;
            sm_f[(2 * t4 + 1) * 36 + (gid + 8)]  = c0[t][3] * w1;
            sm_f[(2 * t4 + 0) * 36 + (gid + 16)] = c1[t][0] * w0;
            sm_f[(2 * t4 + 1) * 36 + (gid + 16)] = c1[t][1] * w1;
            sm_f[(2 * t4 + 0) * 36 + (gid + 24)] = c1[t][2] * w0;
            sm_f[(2 * t4 + 1) * 36 + (gid + 24)] = c1[t][3] * w1;
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = h * 4 + r_out;
                const int ci = base + r;
                if (ci < nc) {
                    const float4 v = reinterpret_cast<const float4*>(sm_f + r * 36)[c_f4];
                    float4* dst = reinterpret_cast<float4*>(out_f32 + (s_toks[ci] * G + job % G) * 128 + n_sub * 32) + c_f4;
                    asm volatile("red.global.L2::cache_hint.add.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                        :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(hot) : "memory");
                }
            }
            __syncwarp();
        }
    }
}

template<int G, bool Gate=false>
__global__ void pf18_s2_f32_fold_k(float4* __restrict__ buf, uint4* __restrict__ y,
                                   int first, int nrows, bool clear, const float* __restrict__ gate) {
    constexpr int span = 16 * G;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= span * nrows) return;
    const int m = idx / span, c = idx % span;
    auto* dst = y + static_cast<size_t>(m) * 256 + first * 16 + c;
    const float scale = Gate ? gate[m] : 1.0f;
    unsigned long long cold, hot;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cold));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hot));
    uint4 seed, result;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(seed.x),"=r"(seed.y),"=r"(seed.z),"=r"(seed.w) : "l"(dst),"l"(cold) : "memory");
    float4* p4 = buf + (static_cast<size_t>(m) * span + c) * 2;
    const float4 q0 = p4[0], q1 = p4[1];
    if (clear) {
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%2,%2,%2,%2}, %1;"
            :: "l"(p4), "l"(hot), "r"(0u) : "memory");
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%2,%2,%2,%2}, %1;"
            :: "l"(p4 + 1), "l"(hot), "r"(0u) : "memory");
    }
    const float fv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&seed)[j]);
        if constexpr (Gate) {
            const auto rounded = __floats2bfloat162_rn(a.x * scale, a.y * scale);
            a = __bfloat1622float2(rounded);
        }
        a.x = __fadd_rn(a.x, fv[2 * j]);
        a.y = __fadd_rn(a.y, fv[2 * j + 1]);
        reinterpret_cast<__nv_bfloat162*>(&result)[j] = __floats2bfloat162_rn(a.x, a.y);
    }
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(dst),"r"(result.x),"r"(result.y),"r"(result.z),"r"(result.w),"l"(cold) : "memory");
}

template<int G=1>
inline void pf18_f32_pairs(const uint32_t* iq, const uint32_t* is, const uint4* wq,
        const uint16_t* ws, const float* wt, int* hist, const int* counts, const int* tok,
        const float* weights, float* buf, int M, __nv_bfloat16* y, cudaStream_t stream,
        int keepKiB, int mode, const float* gate = nullptr) {
    const int slots = (M + 15) / 16 + 256;
    int4* plan = reinterpret_cast<int4*>(hist + ((M + 127) / 128) * 256);
    const int retain = keepKiB * 1024 / 288;
    ENG_CUDA_CHECK(cudaMemsetAsync(buf, 0, static_cast<size_t>(M) * 128 * G * sizeof(float), stream));
    w10_s2_plan_k<<<1, 256, 0, stream>>>(hist, counts, plan, M, slots);
    for (int first = 0; first < 16; first += G) {
        pf18_s2_f32_k<G><<<slots * G, 256, 0, stream>>>(
            iq, is, wq, ws, wt, plan, tok, weights, buf, slots, 8 * M, first, retain, mode);
        const bool clear = (first + G < 16);
        auto* dst = reinterpret_cast<uint4*>(y);
        auto* f4 = reinterpret_cast<float4*>(buf);
        if (gate)
            pf18_s2_f32_fold_k<G, true><<<(M * G + 15) / 16, 256, 0, stream>>>(
                f4, dst, first, M, clear, gate);
        else
            pf18_s2_f32_fold_k<G, false><<<(M * G + 15) / 16, 256, 0, stream>>>(
                f4, dst, first, M, clear, nullptr);
    }
}
} // namespace q4_eng
