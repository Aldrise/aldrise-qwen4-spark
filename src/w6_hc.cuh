// Sixteen rows per warp. Identical K iteration order, split boundaries and
// reduction topology to the original HC. No rounding during weight loading.
template<int MODE,int THREADS>
__device__ __forceinline__ void w6_hc_lut(uint32_t* dst, const uint32_t* src) {
    if constexpr(MODE==1) {
        #pragma unroll
        for (int j=int(threadIdx.x);j<512;j+=THREADS) {
            uint32_t v=src[j>>1];
            if (j&1) v=__byte_perm(v,v,0x1032);
            dst[j]=v;
            dst[j+512]=v^0x80000000u;
            dst[j+1024]=v^0x8000u;
            dst[j+1536]=v^0x80008000u;
        }
    }
}

template<int MODE,int MT,bool DOWN>
__device__ __forceinline__ void w6_hc_gemm(
    const uint4* W,const __half2* X,const uint32_t* lut,
    int start,int k0,int M,float (&acc)[MT][4]) {
    const int lane=threadIdx.x&31;
    constexpr int planes=MODE==1?3:8;
    const uint32_t* p=reinterpret_cast<const uint32_t*>(W)+start*planes*32+lane;
    #pragma unroll
    for (int i=0;i<MT;++i) {
        #pragma unroll
        for(int j=0;j<4;++j) acc[i][j]=0.f;
    }
    #pragma unroll 4
    for (int pair=0;pair<8;++pair) {
        uint32_t a[8];
        if constexpr(MODE==1) {
            const uint32_t x=p[pair*96],y=p[pair*96+32],z=p[pair*96+64];
            a[0]=lut[x&2047u];
            a[1]=lut[(x>>12)&2047u];
            a[2]=lut[__funnelshift_r(x,y,24)&2047u];
            a[3]=lut[(y>>4)&2047u];
            a[4]=lut[(y>>16)&2047u];
            a[5]=lut[__funnelshift_r(y,z,28)&2047u];
            a[6]=lut[(z>>8)&2047u];
            a[7]=lut[z>>20];
        } else {
            #pragma unroll
            for (int j=0;j<8;++j) a[j]=p[pair*256+j*32];
        }
        #pragma unroll
        for (int m=0;m<MT;++m) {
            uint32_t b[4];
            if constexpr(DOWN) {
                const int row=m*8+lane/4;
                const uint32_t* x=reinterpret_cast<const uint32_t*>(X)+row*4096+(k0+pair)*16+lane%4;
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=row<M?x[j*4]:0u;
            } else {
                const __half2* sx=X+(m*8+(lane&7))*132+pair*16+((lane>>3)&1)*4;
                eng_ldmatrix_x2(b[0],b[1],sx);
                eng_ldmatrix_x2(b[2],b[3],sx+8);
            }
            #pragma unroll
            for(int j=0;j<2;++j)
                eng_mma_m16n8k16_f32_f16(acc[m][0],acc[m][1],acc[m][2],acc[m][3],
                    a[j*4],a[j*4+1],a[j*4+2],a[j*4+3],b[j*2],b[j*2+1]);
        }
    }
}

template <int MODE,int M_TILES>
__global__ void __launch_bounds__(128)
w6_hc_down_k(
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
    const int bx   = blockIdx.x; // 0..15 = W_down n_blk, 16 = W_inj
    const int sp   = blockIdx.y; // 0..7 -> K-slice of 1024 elems (= 64 k16 tiles, inside stream sp>>1!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    constexpr int M_CAP = M_TILES * 8;

    if (bx == 16) {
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


    __shared__ uint32_t lut[MODE==1?2048:1];
    __shared__ float partial[4][128];
    w6_hc_lut<MODE,128>(lut,d_lut256);
    __syncthreads();
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    float acc[M_TILES][4];
    const int k0=sp*32+wid*8;
    w6_hc_gemm<MODE,M_TILES,true>(w_down_q,hn_h2,lut,bx*256+k0,k0,M,acc);
    #pragma unroll
    for(int t=0;t<M_TILES;++t) {
        if (t) __syncthreads();
        #pragma unroll
        for(int i=0;i<4;++i)
            partial[wid][((lane&3)*2+(i&1))*16+(lane>>2)+8*(i>>1)]=acc[t][i];
        __syncthreads();
        const int m=t*8+(tid>>4), r=bx*16+(tid&15);
        if (m<M) {
            const float sum=(partial[0][tid]+partial[1][tid])+(partial[2][tid]+partial[3][tid]);
            part_down[(sp*M+m)*256+r]=sum*__half2float(w_down_rs[r])*hn_sc4[m*4+(sp>>1)];
        }
    }
}

template <int MODE,int M_TILES>
__global__ void __launch_bounds__(512)
w6_hc_up_k(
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

    const int blk64=blockIdx.x,tid=threadIdx.x,wid=tid>>5,lane=tid&31;
    const int n16=(wid>>2)*128+blk64*4+(wid&3);
    __shared__ uint32_t lut[MODE==1?2048:1];
    __shared__ __half2 s_X[M_TILES*8][132];
    __shared__ float s_out[8*256];
    w6_hc_lut<MODE,512>(lut,d_lut256);
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m<M?reinterpret_cast<const uint4*>(hc_low_h2+m*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4];
    w6_hc_gemm<MODE,M_TILES,false>(w_up_q,&s_X[0][0],lut,n16*8,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0;t<M_TILES;++t) {
        if (t) __syncthreads();
        #pragma unroll
        for(int i=0;i<4;++i)
            s_out[(wid>>1)*256+((lane&3)*2+(i&1))*32+16*(wid&1)+(lane>>2)+8*(i>>1)]=acc[t][i];
        __syncthreads();
        // First eight warps own one full 64-wide output row each.
        const int m_base=t*8, m_cnt=min(8,M-m_base);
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
    }
}

// Independent slabs. Keep the split-major layout for one unmodified reduce.
template <int MODE,int M_TILES>
__global__ void __launch_bounds__(128)
w12_hc_down32_k(
    const __half2* __restrict__ hn_h2,        // [M, 4096] Had-64 pre-rotated, per-stream scaled!
    const float* __restrict__ hn_sc4,         // [M, 4] per-stream scale
    const __nv_bfloat16* __restrict__ hn_bf,  // [M, 8192] BF16 (for W_inj slice!)
    const uint4* __restrict__ w_down_q,       // [8, 512, 2*BITS_X2] uint4
    const __half* __restrict__ w_down_rs,     // [256] __half
    const uint32_t* __restrict__ d_lut256,    // [256] HYB-2048 LUT
    const __nv_bfloat16* __restrict__ w_inj,  // nullable [4, 8192] BF16
    float* __restrict__ part_down,            // [8, M, 256] FP32
    float* __restrict__ part_inj,             // nullable [8, M, 4] FP32
    int rows
) {
    constexpr int M=32;
    const int start=32*blockIdx.z;
    hn_h2+=4096*start;
    hn_sc4+=4*start;
    hn_bf+=8192*start;
    part_down+=256*start;
    if(part_inj) part_inj+=4*start;
    const int bx   = blockIdx.x; // 0..15 = W_down n_blk, 16 = W_inj
    const int sp   = blockIdx.y; // 0..7 -> K-slice of 1024 elems (= 64 k16 tiles, inside stream sp>>1!)
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    constexpr int M_CAP = M_TILES * 8;

    if (bx == 16) {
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
            if (lane == 0) part_inj[(static_cast<int64_t>(sp) * rows + m) * 4 + b] = ws;
        }
        return;
    }


    __shared__ uint32_t lut[MODE==1?2048:1];
    __shared__ float partial[4][128];
    w6_hc_lut<MODE,128>(lut,d_lut256);
    __syncthreads();
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    float acc[M_TILES][4];
    const int k0=sp*32+wid*8;
    w6_hc_gemm<MODE,M_TILES,true>(w_down_q,hn_h2,lut,bx*256+k0,k0,M,acc);
    #pragma unroll
    for(int t=0;t<M_TILES;++t) {
        if (t) __syncthreads();
        #pragma unroll
        for(int i=0;i<4;++i)
            partial[wid][((lane&3)*2+(i&1))*16+(lane>>2)+8*(i>>1)]=acc[t][i];
        __syncthreads();
        const int m=t*8+(tid>>4), r=bx*16+(tid&15);
        if (m<M) {
            const float sum=(partial[0][tid]+partial[1][tid])+(partial[2][tid]+partial[3][tid]);
            part_down[(sp*rows+m)*256+r]=sum*__half2float(w_down_rs[r])*hn_sc4[m*4+(sp>>1)];
        }
    }
}

template <int MODE,int M_TILES>
__global__ void __launch_bounds__(512)
w12_hc_up32_k(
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
    int rows,
    __nv_fp8_e4m3* __restrict__ x_fp8 = nullptr   // nullable [M, 2048] unit-scale FP8 for --dense-mode fp8
) {

    constexpr int M=32;
    const int start=blockIdx.y*32;
    hc_low_h2+=start*128;
    hc_low_sc+=start;
    hn_bf+=start*8192;
    x_bf16+=start*2048;
    if(x_h2) x_h2+=start*1024;
    if(x_sc) x_sc+=start;
    if(x_had_h2) x_had_h2+=start*1024;
    if(x_had_sc) x_had_sc+=start;
    if(tap_feats) tap_feats+=start*Q4Plan::DRAFT_FC_IN_DIM;
    if(x_fp8) x_fp8+=start*2048;
    const int blk64=blockIdx.x,tid=threadIdx.x,wid=tid>>5,lane=tid&31;
    const int n16=(wid>>2)*128+blk64*4+(wid&3);
    __shared__ uint32_t lut[MODE==1?2048:1];
    __shared__ __half2 s_X[M_TILES*8][132];
    __shared__ float s_out[8*256];
    w6_hc_lut<MODE,512>(lut,d_lut256);
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m<M?reinterpret_cast<const uint4*>(hc_low_h2+m*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4];
    w6_hc_gemm<MODE,M_TILES,false>(w_up_q,&s_X[0][0],lut,n16*8,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0;t<M_TILES;++t) {
        if (t) __syncthreads();
        #pragma unroll
        for(int i=0;i<4;++i)
            s_out[(wid>>1)*256+((lane&3)*2+(i&1))*32+16*(wid&1)+(lane>>2)+8*(i>>1)]=acc[t][i];
        __syncthreads();
        // First eight warps own one full 64-wide output row each.
        const int m_base=t*8, m_cnt=min(8,M-m_base);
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
    }
}
