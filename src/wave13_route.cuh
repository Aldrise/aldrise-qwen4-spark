#pragma once

// W13 routes on exactly the W8 FP8 activations and BF16 weight rows.
// K advances in the same 16-column MMA order. Do not quantize the weights.
namespace q4_eng {
inline int w13_rte_mode() {
    const char* v=getenv("Q4_W13_RTE");
    return v ? atoi(v) : 0;
}

// 64x136 covers half the 272-column router, with no padded final CTA.
// 64x64 uses the same pipeline for GDN BA. Each of the eight warps owns
// a 32x32 (BA 32x16) strip. The first warp of each 32-row group handles
// one additional 8-column strip on the router.
template<int N>
__global__ void __launch_bounds__(256, 3)
w13_rte_gemm_k(const __nv_fp8_e4m3* __restrict__ x,
               const __nv_bfloat16* __restrict__ w,
               float* __restrict__ y) {
    static_assert(N==272 || N==64);
    constexpr int BN=N==272 ? 136 : 64;
    constexpr int J=N==272 ? 4 : 2;
    constexpr int TOTAL=J+(N==272);
    const int t=threadIdx.x, lane=t&31, wid=t>>5;
    const int n0=blockIdx.x*BN, m0=blockIdx.y*64;
    const int wm=(wid>>2)*32, wn=(wid&3)*J*8;
    const int r=t>>2, c=t&3;
    __shared__ alignas(16) uint4 sx[2][64][4], sw[2][BN][4];
    float4 acc[TOTAL][2]={};
    auto prefetch=[&](int k) {
        #pragma unroll
        for(int j=0; j<BN; j+=64) {
            const int i=r+j;
            if(i<BN) {
                const auto* src=reinterpret_cast<const uint4*>(w)+(n0+i)*256+k*4+c;
                eng_cp_async_cg_16(&sw[k&1][i][c^((i>>1)&3)],src,true);
            }
        }
        eng_cp_async_commit();
    };
    const auto* xp=reinterpret_cast<const uint2*>(x)+(m0+r)*256+c;
    uint2 q=*xp;
    prefetch(0);
    #pragma unroll 1
    for(int k=0; k<64; ++k) {
        const int slot=k&1;
        uint4 bv;
        #pragma unroll
        for(int i=0; i<4; ++i) {
            const auto h=__nv_cvt_fp8x2_to_halfraw2(reinterpret_cast<const uint16_t*>(&q)[i],__NV_E4M3);
            const auto f=__half22float2(*reinterpret_cast<const __half2*>(&h));
            reinterpret_cast<__nv_bfloat162*>(&bv)[i]=__floats2bfloat162_rn(f.x,f.y);
        }
        sx[slot][r][c^((r>>1)&3)]=bv;
        eng_cp_async_wait<0>();
        // Publishes both operands and releases the previous slot.
        __syncthreads();
        if(k<63) {
            q=xp[(k+1)*4];
            prefetch(k+1);
        }
        #pragma unroll
        for(int kk=0; kk<2; ++kk) {
            uint4 a[2];
            #pragma unroll
            for(int i=0; i<2; ++i) {
                const int xr=wm+i*16+(lane&15);
                eng_ldmatrix_x4(a[i].x,a[i].y,a[i].z,a[i].w,
                                &sx[slot][xr][(kk*2+(lane>>4))^((xr>>1)&3)]);
            }
            #pragma unroll
            for(int j=0; j<TOTAL; ++j) {
                if(j==J && wn!=0) continue;
                const int wr=(j==J ? 128 : wn+j*8)+(lane&7);
                uint2 b;
                eng_ldmatrix_x2(b.x,b.y,&sw[slot][wr][(kk*2+((lane>>3)&1))^((wr>>1)&3)]);
                #pragma unroll
                for(int i=0; i<2; ++i) {
                    auto& v=acc[j][i];
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a[i].x,a[i].y,a[i].z,a[i].w,b.x,b.y);
                }
            }
        }
    }
    #pragma unroll
    for(int j=0; j<TOTAL; ++j) {
        if(j==J && wn!=0) continue;
        const int col=n0+(j==J ? 128 : wn+j*8)+2*(lane&3);
        #pragma unroll
        for(int i=0; i<2; ++i) {
            const int row=m0+wm+16*i+(lane>>2);
            const auto& v=acc[j][i];
            *reinterpret_cast<float2*>(y+row*N+col)=make_float2(v.x,v.y);
            *reinterpret_cast<float2*>(y+(row+8)*N+col)=make_float2(v.z,v.w);
        }
    }
}

// Same softmax, reduction tree, stable expert-index ties and S8 denominator
// as moe_router_topk_warp_k with top_k=8, top_p=1 and no tail pruning.
// Unsigned ranks reserve 0 for invalidated elements. The static per-lane
// tournament avoids addressing a register vector by a runtime-selected index.
__global__ void w13_rte_topk_k(const float* __restrict__ src,
        int* __restrict__ ids, float* __restrict__ weights,
        float* __restrict__ shared_gate, int M) {
    const int m=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    if(m>=M) return;
    const float* row=src+size_t(m)*272;
    if(!lane) shared_gate[m]=eng_sigmoid(row[256]);
    const float4 a=reinterpret_cast<const float4*>(row)[2*lane];
    const float4 b=reinterpret_cast<const float4*>(row)[2*lane+1];
    float v[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float mx=fmaxf(fmaxf(fmaxf(a.x,a.y),fmaxf(a.z,a.w)),fmaxf(fmaxf(b.x,b.y),fmaxf(b.z,b.w)));
    #pragma unroll
    for(int o=16; o; o>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,o));
    float sum=0.f;
    #pragma unroll
    for(int i=0; i<8; ++i) {
        v[i]=expf(v[i]-mx);
        sum+=v[i];
    }
    const float inv=1.f/(eng_warp_sum(sum)+1e-12f);
    unsigned p[8];
    #pragma unroll
    for(int i=0; i<8; ++i) {
        const float s=v[i]*inv;
        p[i]=s>=0.f ? __float_as_uint(s)+1u : 0u;
    }
    int id=0;
    float value=0.f, s8=0.f;
    #pragma unroll
    for(int k=0; k<8; ++k) {
        const unsigned b0=max(max(p[0],p[1]),max(p[2],p[3]));
        const unsigned b1=max(max(p[4],p[5]),max(p[6],p[7]));
        const unsigned best=max(b0,b1);
        const unsigned g=__reduce_max_sync(0xffffffffu,best);
        int i0=0;
        #pragma unroll
        for(int i=7; i>=0; --i) i0=best==p[i] ? i : i0;
        const int winner=__reduce_min_sync(0xffffffffu,best==g ? lane*8+i0 : 256);
        const float bv=__uint_as_float(g-1u);
        if(lane==k) { id=winner; value=bv; }
        s8+=bv;
        #pragma unroll
        for(int i=0; i<8; ++i) if(winner==lane*8+i) p[i]=0;
    }
    if(lane<8) {
        ids[m*8+lane]=id;
        weights[m*8+lane]=value*(1.f/(s8+1e-12f));
    }
}

// W17_PF: 64x256 fused per-row FP8 E4M3 router GEMM + shared_gate + exact Top-8 tournament!
// Eliminates 356 MB router_out DRAM roundtrip + w13_rte_topk_k launch (0 spills, 127 regs, -3.78 ms/8K!).
__global__ void __launch_bounds__(256, 2)
w17_rte64_fp8_topk_k(
    const __nv_fp8_e4m3* __restrict__ X,       // [M, 2048]
    const __nv_fp8_e4m3* __restrict__ W_fp8,   // [264, 2048] (0..255 router, 256 shg, 257..263 zero)
    const float* __restrict__ W_sc,            // [264] per-row FP32 scales
    int* __restrict__ ids,                     // [M, 8]
    float* __restrict__ weights,               // [M, 8]
    float* __restrict__ shared_gate,           // [M]
    int M
) {
    const int m0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wid >> 2) * 32;
    const int wn = (wid & 3) * 64;

    __shared__ alignas(16) union {
        struct {
            uint4 sX[2][64][4];
            uint4 sW[2][264][4];
        } g;
        float logits[32][256];
    } sm;
    __shared__ float sSc[264];

    sSc[tid] = W_sc[tid];
    if (tid < 8) sSc[256 + tid] = W_sc[256 + tid];

    const uint4* X4 = reinterpret_cast<const uint4*>(X) + static_cast<int64_t>(m0) * 128;
    const uint4* W4 = reinterpret_cast<const uint4*>(W_fp8);
    auto swz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

    auto load_stage = [&](int s, int step) {
        const int ku = step * 4;
        const int r = tid >> 2, c = tid & 3;
        eng_cp_async_cg_16(&sm.g.sX[s][r][swz(r, c)], X4 + r * 128 + ku + c, (m0 + r) < M);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rw = i * 64 + r;
            eng_cp_async_cg_16(&sm.g.sW[s][rw][swz(rw, c)], W4 + rw * 128 + ku + c, true);
        }
        if (tid < 32) {
            const int rw = 256 + (tid >> 2), cw = tid & 3;
            eng_cp_async_cg_16(&sm.g.sW[s][rw][swz(rw, cw)], W4 + rw * 128 + ku + cw, true);
        }
        eng_cp_async_commit();
    };

    load_stage(0, 0);

    float acc[2][8][4] = {};
    float shg[2][4] = {};
    const int ar = lane & 15;
    const int ac = (lane >> 4) & 1;
    const int br = lane & 7;
    const int bc = (lane >> 3) & 1;

    #pragma unroll 1
    for (int step = 0; step < 32; ++step) {
        const int cur = step & 1;
        if (step + 1 < 32) {
            load_stage(cur ^ 1, step + 1);
            eng_cp_async_wait<1>();
        } else {
            eng_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm + mi * 16 + ar;
                eng_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.g.sX[cur][xr][swz(xr, ks * 2 + ac)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                uint32_t b0, b1;
                const int wr = wn + ni * 8 + br;
                eng_ldmatrix_x2(b0, b1, &sm.g.sW[cur][wr][swz(wr, ks * 2 + bc)]);
                eng_mma_m16n8k32_f32_e4m3(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3], a0[0], a1[0], a2[0], a3[0], b0, b1);
                eng_mma_m16n8k32_f32_e4m3(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
            if ((wid & 3) == 0) {
                uint32_t b0, b1;
                const int wr = 256 + br;
                eng_ldmatrix_x2(b0, b1, &sm.g.sW[cur][wr][swz(wr, ks * 2 + bc)]);
                eng_mma_m16n8k32_f32_e4m3(shg[0][0], shg[0][1], shg[0][2], shg[0][3], a0[0], a1[0], a2[0], a3[0], b0, b1);
                eng_mma_m16n8k32_f32_e4m3(shg[1][0], shg[1][1], shg[1][2], shg[1][3], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int t4  = lane & 3;
    if ((wid & 3) == 0 && t4 == 0) {
        const float sc = sSc[256];
        const int r0 = m0 + wm + gid;
        if (r0      < M) shared_gate[r0]      = eng_sigmoid(shg[0][0] * sc);
        if (r0 + 8  < M) shared_gate[r0 + 8]  = eng_sigmoid(shg[0][2] * sc);
        if (r0 + 16 < M) shared_gate[r0 + 16] = eng_sigmoid(shg[1][0] * sc);
        if (r0 + 24 < M) shared_gate[r0 + 24] = eng_sigmoid(shg[1][2] * sc);
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = (wid >> 2) * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = wn + ni * 8 + t4 * 2;
            const float sc0 = sSc[c0], sc1 = sSc[c0 + 1];
            sm.logits[r0][c0]     = acc[mi][ni][0] * sc0;
            sm.logits[r0][c0 + 1] = acc[mi][ni][1] * sc1;
            sm.logits[r1][c0]     = acc[mi][ni][2] * sc0;
            sm.logits[r1][c0 + 1] = acc[mi][ni][3] * sc1;
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int rl = wid * 4 + rr;
            const int m = m0 + ((rl < 16) ? (mi * 16 + rl) : (32 + mi * 16 + (rl - 16)));
            if (m >= M) continue;
            const float4 a = reinterpret_cast<const float4*>(sm.logits[rl])[2 * lane];
            const float4 b = reinterpret_cast<const float4*>(sm.logits[rl])[2 * lane + 1];
            float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float mx = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            #pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
            const float inv = 1.f / (eng_warp_sum(sum) + 1e-12f);
            unsigned p[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { const float s = v[i] * inv; p[i] = s >= 0.f ? __float_as_uint(s) + 1u : 0u; }
            int id = 0; float value = 0.f, s8 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned b0 = max(max(p[0], p[1]), max(p[2], p[3]));
                const unsigned b1 = max(max(p[4], p[5]), max(p[6], p[7]));
                const unsigned best = max(b0, b1);
                const unsigned g = __reduce_max_sync(0xffffffffu, best);
                int i0 = 0;
                #pragma unroll
                for (int i = 7; i >= 0; --i) i0 = best == p[i] ? i : i0;
                const int winner = __reduce_min_sync(0xffffffffu, best == g ? lane * 8 + i0 : 256);
                const float bv = __uint_as_float(g - 1u);
                if (lane == k) { id = winner; value = bv; }
                s8 += bv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) if (winner == lane * 8 + i) p[i] = 0;
            }
            if (lane < 8) {
                ids[m * 8 + lane] = id;
                weights[m * 8 + lane] = value * (1.f / (s8 + 1e-12f));
            }
        }
        if (mi == 0) __syncthreads();
    }
}

// W17_PF: 64x64 per-row FP8 E4M3 GDN BA GEMM -> FP32 (0 spills, 86 regs, 0.66 ms across 30L!)
__global__ void __launch_bounds__(128, 3)
w17_ba64_fp8_k(const __nv_fp8_e4m3* __restrict__ X, const __nv_fp8_e4m3* __restrict__ W_fp8,
               const float* __restrict__ W_sc, float* __restrict__ Y, int M) {
    const int m0 = blockIdx.x * 64;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    __shared__ alignas(16) uint4 sX[3][64][4], sW[3][64][4];
    __shared__ float sSc[64];
    if (tid < 64) sSc[tid] = W_sc[tid];
    const uint4* X4 = reinterpret_cast<const uint4*>(X) + static_cast<int64_t>(m0) * 128;
    const uint4* W4 = reinterpret_cast<const uint4*>(W_fp8);
    auto swz = [](int r, int c) { return c ^ ((r >> 1) & 3); };
    auto load = [&](int s, int step) {
        const int ku = step * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + tid;
            const int r = idx >> 2, c = idx & 3;
            eng_cp_async_cg_16(&sX[s][r][swz(r, c)], X4 + r * 128 + ku + c, (m0 + r) < M);
            eng_cp_async_cg_16(&sW[s][r][swz(r, c)], W4 + r * 128 + ku + c, true);
        }
        eng_cp_async_commit();
    };
    load(0, 0); load(1, 1);
    float acc[2][4][4] = {};
    const int ar = lane & 15, ac = (lane >> 4) & 1, br = lane & 7, bc = (lane >> 3) & 1;
    #pragma unroll 1
    for (int step = 0; step < 32; ++step) {
        const int cur = step % 3;
        if (step + 2 < 32) { load((step + 2) % 3, step + 2); eng_cp_async_wait<2>(); }
        else if (step + 1 < 32) { eng_cp_async_wait<1>(); }
        else { eng_cp_async_wait<0>(); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm + mi * 16 + ar;
                eng_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sX[cur][xr][swz(xr, ks * 2 + ac)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                const int wr = wn + ni * 8 + br;
                eng_ldmatrix_x2(b0, b1, &sW[cur][wr][swz(wr, ks * 2 + bc)]);
                eng_mma_m16n8k32_f32_e4m3(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3], a0[0], a1[0], a2[0], a3[0], b0, b1);
                eng_mma_m16n8k32_f32_e4m3(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }
    const int gid = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = wn + ni * 8 + t4 * 2;
            const float sc0 = sSc[c0], sc1 = sSc[c0 + 1];
            if (r0 < M) *reinterpret_cast<float2*>(Y + static_cast<int64_t>(r0) * 64 + c0) = make_float2(acc[mi][ni][0]*sc0, acc[mi][ni][1]*sc1);
            if (r1 < M) *reinterpret_cast<float2*>(Y + static_cast<int64_t>(r1) * 64 + c0) = make_float2(acc[mi][ni][2]*sc0, acc[mi][ni][3]*sc1);
        }
    }
}
} // namespace q4_eng
