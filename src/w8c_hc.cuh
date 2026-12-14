
// Every warp owns eight K32 groups of 16 rows in the W6 12-bit-pair layout.
__device__ __forceinline__ void w8c_hc_preload(
        const uint4* W, int start, uint32_t (&pack)[8][3]) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(W) + start*96 + (threadIdx.x&31);
    #pragma unroll
    for (int k=0; k<8; ++k) {
        #pragma unroll
        for (int j=0; j<3; ++j) pack[k][j] = p[k*96+j*32];
    }
}

template<int MT, bool DOWN>
__device__ __forceinline__ void w8c_hc_gemm(
        const uint32_t (&pack)[8][3], const __half2* X, const uint32_t* lut,
        int k0, int M, float (&acc)[MT][4]) {
    const int lane=threadIdx.x&31;
    #pragma unroll
    for (int pair=0; pair<8; ++pair) {
        const uint32_t x=pack[pair][0], y=pack[pair][1], z=pack[pair][2];
        const uint32_t a0=lut[x&2047u], a1=lut[(x>>12)&2047u];
        const uint32_t a2=lut[__funnelshift_r(x,y,24)&2047u], a3=lut[(y>>4)&2047u];
        const uint32_t a4=lut[(y>>16)&2047u], a5=lut[__funnelshift_r(y,z,28)&2047u];
        const uint32_t a6=lut[(z>>8)&2047u], a7=lut[z>>20];
        #pragma unroll
        for (int m=0; m<MT; ++m) {
            uint32_t b[4];
            if constexpr (DOWN) {
                const int row=m*8+lane/4;
                #pragma unroll
                for (int j=0; j<4; ++j)
                    b[j]=row<M ? reinterpret_cast<const uint32_t*>(X)[row*4096+(k0+pair)*16+lane%4+j*4] : 0u;
            } else {
                const __half2* sx=X+(m*8+(lane&7))*132+pair*16+(lane>>3)*4;
                eng_ldmatrix_x4(b[0],b[1],b[2],b[3],sx);
            }
            auto& v=acc[m];
            eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b[0],b[1]);
            eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a4,a5,a6,a7,b[2],b[3]);
        }
    }
}

template<int MT>
__global__ void __launch_bounds__(128)
w8c_hc_down_k(
    const __half2* __restrict__ hn_h2, const float* __restrict__ hn_sc4,
    const __nv_bfloat16* __restrict__ hn_bf, const uint4* __restrict__ w_down_q,
    const __half* __restrict__ w_down_rs, const uint32_t* __restrict__ d_lut256,
    const __nv_bfloat16* __restrict__ w_inj, float* __restrict__ part_down,
    float* __restrict__ part_inj, int M
) {
    const int bx=blockIdx.x, sp=blockIdx.y, tid=threadIdx.x, wid=tid>>5, lane=tid&31;
    if (bx>=16) {
        // Four tokens per CTA, four warps per injection. No dynamically
        // indexed array of M accumulators. Retain the original FMA sequence.
        const int m0=(bx-16)*4;
        uint4 wp[4];
        #pragma unroll
        for (int k=0;k<4;++k)
            wp[k]=eng_ld_cs_u4(reinterpret_cast<const uint4*>(w_inj)+wid*1024+sp*128+k*32+lane);
        ENG_PDL_WAIT();
        ENG_PDL_TRIGGER();
        #pragma unroll 2
        for (int j=0;j<4;++j) {
            const int m=m0+j;
            if (m>=M) break;
            float acc=0.f;
            #pragma unroll
            for (int k=0;k<4;++k) {
                const uint4 xv=reinterpret_cast<const uint4*>(hn_bf)[m*1024+sp*128+k*32+lane];
                const __nv_bfloat162* w=reinterpret_cast<const __nv_bfloat162*>(&wp[k]);
                const __nv_bfloat162* h=reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 w0=__bfloat1622float2(w[0]),w1=__bfloat1622float2(w[1]);
                const float2 w2=__bfloat1622float2(w[2]),w3=__bfloat1622float2(w[3]);
                const float2 h0=__bfloat1622float2(h[0]),h1=__bfloat1622float2(h[1]);
                const float2 h2=__bfloat1622float2(h[2]),h3=__bfloat1622float2(h[3]);
                acc+=fmaf(w0.x,h0.x,fmaf(w0.y,h0.y,fmaf(w1.x,h1.x,fmaf(w1.y,h1.y,
                     fmaf(w2.x,h2.x,fmaf(w2.y,h2.y,fmaf(w3.x,h3.x,w3.y*h3.y)))))));
            }
            const float sum=eng_warp_sum(acc);
            if (lane==0) part_inj[(sp*M+m)*4+wid]=sum;
        }
        return;
    }
    __shared__ uint32_t lut[2048];
    __shared__ float partial[4][MT][128];
    const int k0=sp*32+wid*8;
    uint32_t pack[8][3];
    w8c_hc_preload(w_down_q,bx*256+k0,pack);
    w6_hc_lut<1,128>(lut,d_lut256);
    __syncthreads();
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    float acc[MT][4]={};
    w8c_hc_gemm<MT,true>(pack,hn_h2,lut,k0,M,acc);
    // MMA writes four token pairs. XOR the pair into the bank index.
    #pragma unroll
    for (int t=0;t<MT;++t) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int m=(lane&3)*2+(i&1);
            const int r=(lane>>2)+8*(i>>1);
            partial[wid][t][(m*16+r)^((m>>1)*8)]=acc[t][i];
        }
    }
    __syncthreads();
    const int idx=tid^((tid>>5)*8), r=bx*16+(tid&15);
    #pragma unroll
    for (int t=0;t<MT;++t) {
        const int m=t*8+(tid>>4);
        if (m<M) {
            const float sum=(partial[0][t][idx]+partial[1][t][idx])+
                            (partial[2][t][idx]+partial[3][t][idx]);
            part_down[(sp*M+m)*256+r]=sum*__half2float(w_down_rs[r])*hn_sc4[m*4+(sp>>1)];
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(512)
w8c_hc_up_k(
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
    __shared__ uint32_t lut[2048];
    __shared__ alignas(16) __half2 s_X[M_TILES*8][132];
    __shared__ float s_out[4][M_TILES*8][64];
    uint32_t pack[8][3];
    w8c_hc_preload(w_up_q,n16*8,pack);
    w6_hc_lut<1,512>(lut,d_lut256);
    ENG_PDL_WAIT();
    ENG_PDL_TRIGGER();
    for (int idx=tid;idx<M_TILES*8*32;idx+=512) {
        const int m=idx>>5,c=idx&31;
        reinterpret_cast<uint4*>(s_X[m])[c]=m<M?reinterpret_cast<const uint4*>(hc_low_h2+m*128)[c]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    float acc[M_TILES][4]={};
    w8c_hc_gemm<M_TILES,false>(pack,&s_X[0][0],lut,0,M,acc);
    const int ch0=blk64*64+lane,ch1=ch0+32;
    #pragma unroll
    for (int t=0;t<M_TILES;++t) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int m=t*8+(lane&3)*2+(i&1);
            const int c=16*(wid&3)+(lane>>2)+8*(i>>1);
            s_out[wid>>2][m][c^(((m>>1)&3)*8)]=acc[t][i];
        }
    }
    __syncthreads();
    // All sixteen warps can now consume independent token rows.
    #pragma unroll 1
    for (int m=wid;m<M;m+=16) {
        const int col=lane^(((m>>1)&3)*8);
        const float xsc = hc_low_sc[m];
        const int64_t hn_m = static_cast<int64_t>(m) * 8192;
        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float rs0 = __half2float(w_up_rs[sb * 2048 + ch0]);
            const float rs1 = __half2float(w_up_rs[sb * 2048 + ch1]);
            const float lg0 = __bfloat162float(__float2bfloat16_rn(s_out[sb][m][0+col] * rs0 * xsc));
            const float lg1 = __bfloat162float(__float2bfloat16_rn(s_out[sb][m][32+col] * rs1 * xsc));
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
