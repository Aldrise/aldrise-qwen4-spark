#pragma once
#include "q4_qtip_kernels.cuh"
namespace q4_eng {
// Packed K7 QTIP, same 4-way K32 assignment and FP32 addition order as
// dense_qtip_tc_k<7,64>. Each warp owns its own cp.async ring.
template<int MTile,int P,int K,int N=(K==2048?12288:2048)>
__global__ void __launch_bounds__(128,2)
w13_gdn_dense_k(const __half2* __restrict__ xh,const float* __restrict__ xs,
    const uint4* __restrict__ w,const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut,__nv_bfloat16* __restrict__ y,int M) {
    constexpr int G=MTile/8, I=K/128;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[4][P][28];
    __shared__ alignas(16) __half2 act[4][P][MTile][16];
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, group=lane>>2, sub=lane&3;
    const int n=blockIdx.x, m0=blockIdx.y*MTile;
    const int nc=min(M-m0,MTile);
    auto issue=[&](int i) {
        const int b=wid+i*4, s=i%P;
        if(lane<28) eng_cp_async_cg_16(code[wid][s]+lane,w+((K/32)*n+b)*28+lane,true);
        #pragma unroll
        for(int g=0;g<G;++g) {
            int row=8*g+group;
            auto* dest=reinterpret_cast<uint4*>(act[wid][s][row])+(sub^(group>>2));
            auto* source=reinterpret_cast<const uint4*>(xh+(m0+(row<nc?row:0))*(K/2)+b*16)+sub;
            eng_cp_async_cg_16(dest,source,row<nc);
        }
        eng_cp_async_commit();
    };
    w4_lut<128>(table,lut);
    __syncthreads();
    ENG_PDL_WAIT();
    #pragma unroll
    for(int i=0;i<P-1;++i) issue(i);
    float sums[2][G][4]={};
    #pragma unroll 1
    for(int i=0;i<I;++i) {
        if(i<I-P+1) {issue(i+P-1); eng_cp_async_wait<P-1>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int s=i%P;
        auto* bits=reinterpret_cast<const uint32_t*>(code[wid][s]);
        #pragma unroll
        for(int j=0;j<2;++j) {
            uint32_t b0[G],b1[G];
            const int r=lane&7,c=(((lane>>3)&1)^(r>>2))*4;
            #pragma unroll
            for(int g=0;g<G;++g)
                eng_ldmatrix_x2(b0[g],b1[g],&act[wid][s][8*g+r][8*j+c]);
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
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    auto* red=reinterpret_cast<float*>(act);
    const int col=n*32+lane;
    const float scale=__half2float(rs[col]);
    #pragma unroll
    for(int g=0;g<G;++g) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            #pragma unroll
            for(int r=0;r<4;++r) {
                int dst=(16*h+8*(r>>1)+group)^(8*sub);
                red[wid*256+(2*sub+(r&1))*32+dst]=sums[h][g][r];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int row=wid;row<8;row+=4) {
            int m=m0+g*8+row;
            if(m<M) {
                const float* a=red+row*32+(lane^((row>>1)*8));
                float value=(a[0]+a[256])+(a[512]+a[768]);
                float xsc=K==2048?xs[m]:1.f;
                y[m*N+col]=__float2bfloat16_rn(value*scale*xsc);
            }
        }
        if(g+1<G) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}
}
