#pragma once
#include "w14_dec_panel.cuh"

namespace q4_eng {
// One or two 16-token panels per CTA. A K32 slice contains two adjacent
// m16n8k16 fragments per output half. The short second panel at M=17..24
// needs just one MMA-N group. Preserve the existing 4-way FP32 addition
// tree even at a partial width. Split output sends two unscaled sums to HC.
enum class W16Projection { Input, Conv, Split };
template<int MT, W16Projection Op>
__global__ void __launch_bounds__(Op==W16Projection::Split ? 64 : 128, 2)
w16_k7_panel_k(const __half2* __restrict__ xh, const float* __restrict__ xs,
               const uint4* __restrict__ wq, const __half* __restrict__ rs,
               const uint32_t* __restrict__ lut, __nv_bfloat16* __restrict__ y,
               int M, int N, float* __restrict__ parts,
               const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wba,
               float* __restrict__ ba, W10Conv conv) {
    constexpr bool Fused=Op==W16Projection::Conv, Split=Op==W16Projection::Split;
    constexpr int K=Split?4096:2048, W=Split?2:4, G=MT/8, I=K/128;
    static_assert(MT==16 || MT==24 || MT==32);
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[W][2][28];
    __shared__ alignas(16) uint4 act[W][2][MT][4];
    __shared__ __nv_bfloat16 raw[Fused ? (MT+3)*32 : 1];
    const int t=threadIdx.x, w=t>>5, lane=t&31, g=lane>>2, sub=lane&3;
    const int n=int(blockIdx.x)-(Fused ? 64 : 0), split=blockIdx.y;
    auto* red=reinterpret_cast<float*>(act);
    if constexpr (Fused) {
        if (n<0) {
            w8c_ba_column<MT>(x,wba,ba,M,red);
            ENG_PDL_TRIGGER();
            return;
        }
    }
    const int k0=w+(Split ? 2*split : 0);
    auto issue=[&](int i) {
        int b=k0+i*4,s=i&1;
        if(lane<28) eng_cp_async_cg_16(code[w][s]+lane,wq+(n*(K/32)+b)*28+lane,true);
        #pragma unroll
        for(int j=0;j<G;j++) {
            int m=j*8+g;
            // Zero-fill in the copy instruction. Never form an out of bounds
            // source pointer at M=7/10/12/14 or on the last partial panel.
            auto src=reinterpret_cast<const uint4*>(xh)+(m<M?m:0)*(K/8)+4*b+sub;
            auto dst=__cvta_generic_to_shared(&act[w][s][m][sub^(g>>2)]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                  :: "r"(uint32_t(dst)), "l"(src), "r"(m<M ? 16 : 0) : "memory");
        }
        eng_cp_async_commit();
    };
    w4_lut<32*W>(table,lut);
    ENG_PDL_WAIT();
    issue(0);
    __syncthreads();
    float sum[2][G][4]={};
    #pragma unroll 1
    for(int i=0;i<I;i++) {
        if(i+1<I) {issue(i+1); eng_cp_async_wait<1>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int r=lane&7, c=((lane>>3)&1)^(r>>2);
        auto bits=reinterpret_cast<const uint32_t*>(code[w][i&1]);
        #pragma unroll
        for(int k=0;k<2;k++) {
            uint32_t b0[G],b1[G];
            #pragma unroll
            for(int j=0;j<G;j++)
                eng_ldmatrix_x2(b0[j],b1[j],&act[w][i&1][8*j+r][2*k+c]);
            #pragma unroll
            for(int h=0;h<2;h++) {
                uint32_t a0,a1,a2,a3;
                w4_frag<7>(a0,a1,a2,a3,bits+(2*k+h)*28,table,lane);
                #pragma unroll
                for(int j=0;j<G;j++) {
                    auto& v=sum[h][j];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0[j],b1[j]);
                }
            }
        }
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    // The drained double buffer holds all FP32 partials exactly. A single
    // CTA barrier now transposes both panels before the final K reduction.
    static_assert(sizeof(act)==W*MT*32*sizeof(float));
    #pragma unroll
    for(int j=0;j<G;j++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            #pragma unroll
            for(int a=0;a<4;a++) {
                int row=8*j+2*sub+(a&1);
                int col=(16*h+8*(a>>1)+g)^(8*sub);
                red[(w*MT+row)*32+col]=sum[h][j][a];
            }
        }
    }
    __syncthreads();
    int col=n*32+lane;
    constexpr int stride=MT*32;
    #pragma unroll 2
    for(int m=w;m<MT;m+=W) if(m<M) {
        const float* p=red+m*32+(lane^(((m>>1)&3)*8));
        float lo=p[0]+p[stride];
        if constexpr(Split) {
            parts[(split*M+m)*N+col]=lo;
        } else {
            float v=lo+(p[2*stride]+p[3*stride]);
            auto value=__float2bfloat16_rn(v*__half2float(rs[col])*xs[m]);
            if (Fused && n<256) raw[(m+3)*32+lane]=value;
            else y[m*N+col]=value;
        }
    }
    if constexpr(Fused) if(n<256) w10_gdn_conv(conv,n,M,raw+3*32);
    ENG_PDL_TRIGGER();
}

template<W16Projection Op>
inline void w16_k7_launch(const __half2* xh, const float* xs, const uint4* wq,
                          const __half* rs, const uint32_t* lut, __nv_bfloat16* y,
                          int m, int n, cudaStream_t st, float* parts=nullptr,
                          const __nv_bfloat16* x=nullptr,const __nv_bfloat16* wba=nullptr,
                          float* ba=nullptr,W10Conv conv={}) {
    auto f=m<=16 ? w16_k7_panel_k<16,Op> : m<=24 ? w16_k7_panel_k<24,Op> : w16_k7_panel_k<32,Op>;
    constexpr bool split=Op==W16Projection::Split;
    eng_launch_pdl(dim3(n/32+(Op==W16Projection::Conv?64:0),split?2:1),split?64:128,
                   0,st,f,xh,xs,wq,rs,lut,y,m,n,parts,x,wba,ba,conv);
}

inline void w16_k7_dense(const __half2* xh, const float* xs, const uint4* wq,
                         const __half* rs, const uint32_t* lut, __nv_bfloat16* y,
                         int m,int n,int k,float* parts,cudaStream_t st) {
    if(parts) {
        w16_k7_launch<W16Projection::Split>(xh,nullptr,wq,nullptr,lut,nullptr,m,n,st,parts);
    } else if(m<=32 && k==2048) {
        w16_k7_launch<W16Projection::Input>(xh,xs,wq,rs,lut,y,m,n,st);
    } else {
        // Native unsplit output and long linear panels, including 2 x 80 for M160.
        auto f=m<=16 ? w14_panel_k<16,4,1> : m<=24 ? w14_panel_k<24,4,1> :
               m<=32 ? w14_panel_k<32,4,1> : m==96 ? w14_panel_k<48,3,1> :
               m==160 ? w14_panel_k<80,2,1> : w14_panel_k<64,2,1>;
        eng_launch_pdl(dim3(n/32,m<=64?1:2),128,0,st,f,xh,xs,wq,rs,lut,y,m,n,k);
    }
}
} // namespace q4_eng
