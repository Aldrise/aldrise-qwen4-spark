#pragma once
#include "q4_qtip_kernels.cuh"
namespace q4_eng {
// K32 ring: two N32 channels per activation tile. Each group of four
// K-split warps performs the original reduction independently.
template<int MT,int P,int NN>
__global__ void __launch_bounds__(128*NN,1)
w14_panel_k(const __half2* __restrict__ xh,const float* __restrict__ xs,
    const uint4* __restrict__ w,const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut,__nv_bfloat16* __restrict__ y,int M,int N,int K) {
    constexpr int G=MT/8;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[NN][4][P][28];
    __shared__ alignas(16) uint4 act[4][P][MT][4];
    const int tid=threadIdx.x, wid=(tid>>5)&3, lane=tid&31, group=lane>>2, sub=lane&3;
    const int hN=tid>>7, n=blockIdx.x*NN+hN, m0=blockIdx.y*MT, I=K/128;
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
    float sums[2][G][4]={};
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
                    auto& v=sums[h][g];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0[g],b1[g]);
                }
            }
        }
        if constexpr(NN==1) __syncwarp(); else __syncthreads();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    constexpr int R=MT>=64 && NN==1 ? 4 : 2;
    static_assert(sizeof(act)>=NN*R*4096);
    auto* red=reinterpret_cast<float*>(act)+hN*R*1024;
    const int col=n*32+lane;
    #pragma unroll
    for(int q=0;q<G;q+=R) {
        #pragma unroll
        for(int t=0;t<R;t++) if(q+t<G) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                #pragma unroll
                for(int r=0;r<4;r++) {
                    int dst=(16*h+8*(r>>1)+group)^(8*sub);
                    red[(t*4+wid)*256+(2*sub+(r&1))*32+dst]=sums[h][q+t][r];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for(int row=wid;row<8*R;row+=4) {
            int m=m0+q*8+row;
            if(m<M && q*8+row<MT) {
                const float* v=red+(row/8)*1024+(row&7)*32+(lane^((row>>1&3)*8));
                float val=(v[0]+v[256])+(v[512]+v[768]);
                y[m*N+col]=__float2bfloat16_rn(val*__half2float(rs[col])*(xs?xs[m]:1.f));
            }
        }
        if(q+R<G) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}
}
