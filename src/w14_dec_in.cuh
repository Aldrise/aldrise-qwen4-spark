#pragma once
namespace q4_eng {
template<int MT>
__global__ void __launch_bounds__(128, 1)
w14_gdn_in_k(
    const __half2* __restrict__ xh, const float* __restrict__ xs,
    const uint4* __restrict__ wq, const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wba,
    float* __restrict__ ba, int M, int N, W10Conv conv) {
    static_assert(MT == 16 || MT == 24 || MT == 32);
    constexpr int P=4, NN=1, G=MT/8, NG=G, K=2048, I=16;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[NN][4][P][28];
    __shared__ alignas(16) uint4 act[4][P][MT][4];
    const int group=(threadIdx.x&31)>>2, sub=threadIdx.x&3, hN=0, m0=0;
    const uint4* w=wq;
    __shared__ W10GdnBF raw[(MT+3)*32];
    auto* history=raw+3*32;
    auto* red = reinterpret_cast<float*>(act);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n = int(blockIdx.x) - 64;
    if (n < 0) {
        w8c_ba_column<MT>(x, wba, ba, M, red);
        ENG_PDL_TRIGGER();
        return;
    }
    auto issue=[&](int i) {
        const int b=wid+i*4, s=i%P;
        if(lane<28) eng_cp_async_cg_16(code[hN][wid][s]+lane,w+((K/32)*n+b)*28+lane,true);
        #pragma unroll
        for(int g=0;g<G;g+=NN) {
            int row=8*(g+hN)+group;
            auto* dest=act[wid][s][row]+(sub^(group>>2));
            auto* src=reinterpret_cast<const uint4*>(xh+((m0+row)<M?m0+row:0)*(K/2)+b*16)+sub;
            eng_cp_async_cg_16(dest,src,m0+row<M);
        }
        eng_cp_async_commit();
    };
    static_assert(G%NN==0);
    w4_lut<128*NN>(table,lut);
    __syncthreads();
    ENG_PDL_WAIT();
    #pragma unroll
    for(int i=0;i<P-1;++i) issue(i);
    float acc[2][G][4]={};
    #pragma unroll 1
    for(int i=0;i<I;++i) {
        if(i<I-P+1) {issue(i+P-1); eng_cp_async_wait<P-1>();}
        else eng_cp_async_wait<0>();
        if constexpr(NN==1) __syncwarp(); else __syncthreads();
        const int s=i%P;
        auto* bits=reinterpret_cast<const uint32_t*>(code[hN][wid][s]);
        #pragma unroll
        for(int j=0;j<2;++j) {
            uint32_t b0[G],b1[G];
            const int r=lane&7,c=(((lane>>3)&1)^(r>>2));
            #pragma unroll
            for(int g=0;g<G;++g)
                eng_ldmatrix_x2(b0[g],b1[g],&act[wid][s][8*g+r][2*j+c]);
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t a0,a1,a2,a3;
                w4_frag<7>(a0,a1,a2,a3,bits+(2*j+h)*28,table,lane);
                #pragma unroll
                for(int g=0;g<G;++g) {
                    auto& v=acc[h][g];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0[g],b1[g]);
                }
            }
        }
        if constexpr(NN==1) __syncwarp(); else __syncthreads();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        // XOR each pair of rows into a separate bank group on warp stores.
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                int row = 2*sub + (a & 1);
                int col = (16*j + 8*(a>>1) + group) ^ (8*sub);
                red[wid*256 + row*32 + col] = acc[j][g][a];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int row = wid + 4*j, m = 8*g + row;
            if (m < M) {
                const float* p = red + row*32 + (lane ^ ((row>>1)*8));
                float sum = (p[0] + p[256]) + (p[512] + p[768]);
                int col = n*32 + lane;
                auto v=__float2bfloat16_rn(sum * __half2float(rs[col]) * xs[m]);
                if (n<256) history[m*32+lane]=v;
                else y[m*N+col]=v;
            }
        }
        if (g+1 < NG) __syncthreads();
    }
    if (n<256) w10_gdn_conv(conv,n,M,history);
    ENG_PDL_TRIGGER();
}

static inline void w14_launch_gdn_in(
    const __half2* xh, const float* xs, const uint4* wq, const __half* rs,
    const uint32_t* lut, __nv_bfloat16* y, const __nv_bfloat16* x,
    const __nv_bfloat16* wba, float* ba, int M, int N, W10Conv conv, cudaStream_t stream) {
    auto kernel = M <= 16 ? w14_gdn_in_k<16> : M <= 24 ? w14_gdn_in_k<24> : w14_gdn_in_k<32>;
    eng_launch_pdl(dim3(64 + N/32), 128, 0, stream, kernel,
                   xh, xs, wq, rs, lut, y, x, wba, ba, M, N, conv);
}



}
