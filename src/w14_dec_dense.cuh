#pragma once
#include "q4_qtip_kernels.cuh"
namespace q4_eng {
// K7 W[MMA-M=16,K=16] x H64(X)[K=16,MMA-N=8]. The TP1 split order
// is two adjacent k16 tiles per warp, interleaved across four warps.
// The entire 160-row activation panel fits a warp-private two-stage
// ring when each stage streams one K16, instead of one K32.
__device__ __forceinline__ uint32_t w14_bpair(float2 f) {
    __nv_bfloat162 p=__floats2bfloat162_rn(f.x,f.y);
    uint32_t r; memcpy(&r,&p,4); return r;
}
template<int Prec>
__device__ __forceinline__ uint32_t w14_split(uint32_t& a) {
    if constexpr(Prec==0) return 0;
    __half2 h; memcpy(&h,&a,4);
    float2 f=__half22float2(h);
    a=w14_bpair(f);
    if constexpr(Prec==1) return 0;
    __nv_bfloat162 hi; memcpy(&hi,&a,4);
    float2 g=__bfloat1622float2(hi);
    return w14_bpair(make_float2(f.x-g.x,f.y-g.y));
}
// Prec 0 = native FP16, 1 = BF16, 2 = BF16 with two residual products.
// SK2 stores the same unscaled FP32 halves consumed by the fused HC.
template<int MT, int P, int Prec=0, bool SK2=false>
__global__ void __launch_bounds__(SK2?64:128,2)
w14_dense_k(const __half2* __restrict__ xh,const float* __restrict__ xs,
    const uint4* __restrict__ w,const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut,__nv_bfloat16* __restrict__ y,int M,int N,int K,
    float* __restrict__ partial) {
    constexpr int G=MT/8, W=SK2?2:4;
    static_assert(MT%8==0 && MT>=16 && P>=2 && P<=5);
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[W][P][14];
    __shared__ alignas(16) uint4 act[W][P][MT][2];
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, group=lane>>2, sub=lane&3;
    const int n=blockIdx.x, m0=blockIdx.y*MT, split=blockIdx.z, I=K/64;
    const int kbase=(wid+W*split)*2;
    auto issue=[&](int i) {
        int b=kbase+(i>>1)*8+(i&1), s=i%P;
        if(lane<14) eng_cp_async_cg_16(code[wid][s]+lane,w+((K/16)*n+b)*14+lane,true);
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
    float sums[2][G][4]={};
    #pragma unroll 1
    for(int i=0;i<I;i++) {
        if(i+P-1<I) {issue(i+P-1); eng_cp_async_wait<P-1>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int s=i%P;
        auto* bits=reinterpret_cast<const uint32_t*>(code[wid][s]);
        uint32_t a[2][4],lo[2][4];
        #pragma unroll
        for(int j=0;j<2;++j) {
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
            for(int j=0;j<2;++j) {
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
    const int col=n*32+lane;
    constexpr int R=MT>=64 ? 4 : (MT>=32 ? 2 : 1);
    static_assert(sizeof(act)>=R*W*256*sizeof(float));
    #pragma unroll
    for(int q=0;q<G;q+=R) {
        #pragma unroll
        for(int t=0;t<R;t++) if(q+t<G) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                #pragma unroll
                for(int r=0;r<4;r++) {
                    int dst=(16*h+8*(r>>1)+group)^(8*sub);
                    red[(t*W+wid)*256+(2*sub+(r&1))*32+dst]=sums[h][q+t][r];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for(int row=wid;row<8*R;row+=W) {
            int m=m0+q*8+row;
            if(m<M && q*8+row<MT) {
                const float* v=red+(row/8)*W*256+(row&7)*32+(lane^((row>>1&3)*8));
                if constexpr(SK2) partial[(split*M+m)*N+col]=v[0]+v[256];
                else {
                    float val=(v[0]+v[256])+(v[512]+v[768]);
                    y[m*N+col]=__float2bfloat16_rn(val*__half2float(rs[col])*(xs?xs[m]:1.f));
                }
            }
        }
        if(q+R<G) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}
} // q4_eng
