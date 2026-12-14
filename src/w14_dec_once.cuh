#pragma once
#include "w14_dec_dense.cuh"
namespace q4_eng {
// One compressed 16x16 tile per warp at every step. Do all M rows
// before advancing. Registers hold only four accumulators per 8 rows.
template<int MT, int P, int Prec=0, bool SK2=false>
__global__ void __launch_bounds__(SK2?64:128,2)
w14_once_k(const __half2* __restrict__ xh,const float* __restrict__ xs,
    const uint4* __restrict__ w,const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut,__nv_bfloat16* __restrict__ y,int M,int N,int K,
    float* __restrict__ partial) {
    static_assert(!SK2 && Prec==2);
    constexpr int G=MT/8, W=4;
    (void)partial;
    static_assert(MT%8==0 && MT>=16 && P>=2 && P<=5);
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[W][P][7];
    __shared__ alignas(16) uint4 act[W][P][MT][2];
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, group=lane>>2, sub=lane&3;
    const int n=blockIdx.x, m0=blockIdx.y*MT, split=blockIdx.z, I=K/64;
    const int kbase=(wid+W*split)*2;
    auto issue=[&](int i) {
        int b=kbase+(i>>1)*8+(i&1), s=i%P;
        if(lane<7) eng_cp_async_cg_16(code[wid][s]+lane,w+((K/16)*(n>>1)+b)*14+(n&1)*7+lane,true);
        #pragma unroll
        for(int g=0;g<(MT+15)/16;g++) {
            int r=g*16+(lane>>1), row=m0+r;
            if(r<MT) {
                const uint4* src=reinterpret_cast<const uint4*>(xh)+(row<M?row:0)*(K/8)+b*2+(lane&1);
                eng_cp_async_cg_16(&act[wid][s][r][(lane&1)^((r>>2)&1)],src,row<M);
            }
        }
        eng_cp_async_commit();
    };
    w4_lut<32*W>(table,lut);
    __syncthreads();
    ENG_PDL_WAIT();
    #pragma unroll
    for(int i=0;i<P-1;i++) issue(i);
    float sums[1][G][4]={};
    #pragma unroll 1
    for(int i=0;i<I;i++) {
        if(i+P-1<I) {issue(i+P-1); eng_cp_async_wait<P-1>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int s=i%P;
        auto* bits=reinterpret_cast<const uint32_t*>(code[wid][s]);
        uint32_t a[1][4],lo[1][4];
        #pragma unroll
        for(int j=0;j<1;++j) {
            w4_frag<7>(a[j][0],a[j][1],a[j][2],a[j][3],bits+j*28,table,lane);
            #pragma unroll
            for(int l=0;l<4;l++) lo[j][l]=w14_split<Prec>(a[j][l]);
        }
        #pragma unroll
        for(int g=0;g<G;++g) {
            uint32_t b,c;
            eng_ldmatrix_x2(b,c,&act[wid][s][8*g+(lane&7)][((lane>>3)^(lane>>2))&1]);
            uint32_t bl=w14_split<Prec>(b),cl=w14_split<Prec>(c);
            #pragma unroll
            for(int j=0;j<1;++j) {
                auto& v=sums[j][g];
                auto& h=a[j];
                auto& l=lo[j];
                if constexpr(Prec==0)
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],h[0],h[1],h[2],h[3],b,c);
                else {
                    eng_mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],h[0],h[1],h[2],h[3],b,c);
                    if constexpr(Prec==2) {
                        eng_mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],l[0],l[1],l[2],l[3],b,c);
                        eng_mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],h[0],h[1],h[2],h[3],bl,cl);
                    }
                }
            }
        }
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    auto* red=reinterpret_cast<float*>(act);
    constexpr int R=MT>=64 ? 4 : 2;
    static_assert(sizeof(act)>=R*4*128*4);
    const int col=n*16+(lane&15);
    #pragma unroll
    for(int q=0;q<G;q+=R) {
        #pragma unroll
        for(int t=0;t<R;t++) if(q+t<G) {
            #pragma unroll
            for(int r=0;r<4;r++) {
                const int addr=(2*sub+(r&1))*16+8*(r>>1)+group;
                red[(t*4+wid)*128+(addr^(8*sub))]=sums[0][q+t][r];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<R;t++) if(q+t<G) {
            int m=8*(q+t)+2*wid+(lane>>4);
            if(m<M) {
                const float* v=red+t*512+wid*32+(lane^(wid*8));
                float sum=(v[0]+v[128])+(v[256]+v[384]);
                y[m*N+col]=__float2bfloat16_rn(sum*__half2float(rs[col])*(xs?xs[m]:1.f));
            }
        }
        if(q+R<G) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}
inline void w14_once(int mode,const __half2* x,const float* xs,const uint4* w,
                     const __half* rs,const uint32_t* lut,__nv_bfloat16* y,int m,int n,int k,
                     float* parts,cudaStream_t st) {
    auto f=m==160 ? w14_once_k<160,2,2> : m==128 ? w14_once_k<128,2,2> :
           m==96 ? w14_once_k<96,3,2> : m==64 ? w14_once_k<64,4,2> :
           m==32 ? w14_once_k<32,4,2> : m==24 ? w14_once_k<24,4,2> : w14_once_k<16,4,2>;
    eng_launch_pdl(dim3(n/16),128,0,st,f,x,xs,w,rs,lut,y,m,n,k,parts);
}
}
