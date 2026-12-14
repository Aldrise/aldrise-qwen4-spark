#pragma once
#include "q4_qtip_kernels.cuh"
namespace q4_eng {
// Full 32-row linear panels, 32 output channels per CTA. The narrow verifier
// and wide verifier use different k-splits and reductions. Preserve each one.
// op=0 wide gate/up, op=1 M32 split gate/up, op=2 down and optional combine.
template<int B, int OP>
__global__ void __launch_bounds__(128, 2)
w15_shared_panel_k(const __half2* __restrict__ x, const float* __restrict__ xs,
    const uint4* __restrict__ weight, const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut, float* __restrict__ dst,
    float* __restrict__ amax, const float* __restrict__ gate,
    const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ slots,
    __nv_bfloat16* __restrict__ y, int M) {
    static_assert(B>=5 && B<=7 && OP>=0 && OP<=2);
    constexpr int K=OP==2 ? 512 : 2048;
    constexpr int NS=OP==0 ? 16 : 4; // K32 steps per warp
    constexpr int U=4*B;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[4][2][U];
    __shared__ alignas(16) uint4 act[4][2][32][4];
    int t=threadIdx.x, w=t>>5, lane=t&31, g=lane>>2, sub=lane&3;
    int nb=blockIdx.x, z=blockIdx.y, m0=(OP==1 ? 0 : z*32);
    auto issue=[&](int i) {
        int s=i&1;
        // W12 down traversed 4 consecutive k16 tiles at a time, then
        // skipped the other three warps' tiles. M32 uses contiguous splits.
        int b=OP==0 ? w*16+i : OP==1 ? (4*z+w)*4+i :
                 M==32 ? 4*w+i : 8*(i>>1)+2*w+(i&1);
        if(lane<U) eng_cp_async_cg_16(code[w][s]+lane,weight+((K/32)*nb+b)*U+lane,true);
        #pragma unroll
        for(int j=0;j<4;j++) {
            int row=8*j+g;
            auto* src=reinterpret_cast<const uint4*>(x+(m0+row)*(K/2)+b*16)+sub;
            eng_cp_async_cg_16(act[w][s][row]+(sub^(g>>2)),src,true);
        }
        eng_cp_async_commit();
    };
    w4_lut<128>(table,lut);
    issue(0);
    __syncthreads();
    float sums[2][4][4]={};
    #pragma unroll 1
    for(int i=0;i<NS;i++) {
        if(i+1<NS){issue(i+1); eng_cp_async_wait<1>();}
        else eng_cp_async_wait<0>();
        __syncwarp();
        auto* bits=reinterpret_cast<const uint32_t*>(code[w][i&1]);
        #pragma unroll
        for(int j=0;j<2;j++) {
            uint32_t b0[4],b1[4];
            int r=lane&7,c=(((lane>>3)&1)^(r>>2));
            #pragma unroll
            for(int q=0;q<4;++q)
                eng_ldmatrix_x2(b0[q],b1[q],&act[w][i&1][8*q+r][2*j+c]);
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t a0,a1,a2,a3;
                w4_frag<B>(a0,a1,a2,a3,bits+(2*j+h)*U,table,lane);
                #pragma unroll
                for(int q=0;q<4;++q) {
                    auto& v=sums[h][q];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0[q],b1[q]);
                }
            }
        }
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    // The drained activation ring fits all 4*32*32 FP32 partials.
    auto* red=reinterpret_cast<float*>(act);
    #pragma unroll
    for(int q=0;q<4;q++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            #pragma unroll
            for(int r=0;r<4;r++) {
                int col=(16*h+8*(r>>1)+g)^(8*sub);
                red[(8*q+2*sub+(r&1))*32+col+1024*w]=sums[h][q][r];
            }
        }
    }
    __syncthreads();
    auto reduce=[&](int row,int col){
        const float* p=red+row*32+(col^((row>>1&3)*8));
        if (OP==1 || (OP==2 && M==32)) return (p[0]+p[1024])+(p[2048]+p[3072]);
        return p[0]+p[1024]+p[2048]+p[3072];
    };
    if constexpr (OP==0) {
        int col=t&15;
        float rg=__half2float(rs[nb*32+col]),ru=__half2float(rs[nb*32+16+col]);
        #pragma unroll
        for(int row=t>>4;row<32;row+=8){
            int m=m0+row;
            float a=reduce(row,col)*rg*xs[m],b=reduce(row,16+col)*ru*xs[m];
            float val=eng_silu(a)*b;
            dst[m*512+nb*16+col]=val;
            float am=fabsf(val);
            #pragma unroll
            for(int d=8;d>0;d>>=1) am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,d));
            if(col==0) amax[m*32+nb]=am;
        }
    } else if constexpr (OP==1) {
        #pragma unroll
        for(int row=w;row<32;row+=4)
            dst[(z*32+row)*1024+nb*32+lane]=reduce(row,lane);
    } else {
        int h=nb*32+lane;
        float scale=__half2float(rs[h]);
        #pragma unroll 2
        for(int row=w;row<32;row+=4) {
            int m=m0+row;
            float raw=reduce(row,lane)*scale*xs[m];
            if(dst) {
                dst[m*2048+h]=raw;
            } else {
                float v[8];
                #pragma unroll
                for(int j=0;j<8;j++)
                    v[j]=ids[m*8+j]>=0 ? __bfloat162float(slots[(m*8+j)*2048+h]) : 0.f;
                float total=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
                // Separate gate rounding matches the W12 epilogue even under --use_fast_math.
                y[m*2048+h]=__float2bfloat16_rn(total+__fmul_rn(raw,gate[m]));
            }
        }
    }
}

// Compute W12's pre-Hadamard amax / 256 once per row. M32 instead uses the
// existing split partial reducer with post-Hadamard amax / 512.
__global__ void w15_shared_rotate_k(const float* __restrict__ inter,
    const float* __restrict__ blk_amax, __half2* __restrict__ x, float* __restrict__ xs) {
    int m=blockIdx.x, w=threadIdx.x>>5, lane=threadIdx.x&31;
    float am=blk_amax[m*32+lane];
    #pragma unroll
    for(int d=16;d>0;d>>=1) am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,d));
    float sc=fmaxf(am*(1.f/256.f),1e-6f), inv=1.f/sc;
    if(threadIdx.x==0) xs[m]=sc;
    const float* v=inter+m*512+w*64+lane;
    float a=v[0],b=v[32];
    qtip_had64_warp(a,b,lane);
    a*=inv; b*=inv;
    float ap=__shfl_xor_sync(0xffffffffu,a,1),bp=__shfl_xor_sync(0xffffffffu,b,1);
    if((lane&1)==0){
        auto* out=x+m*256+w*32+(lane>>1);
        out[0]=__floats2half2_rn(a,ap); out[16]=__floats2half2_rn(b,bp);
    }
}

static inline void w15_shared_s1(int bits, int M, cudaStream_t st,
    const __half2* x, const float* xs, const uint4* q, const __half* rs, const uint32_t* lut,
    float* inter, float* amax, float* part, __half2* had, float* sc) {
    if(M==32){
        auto fn=bits==5 ? w15_shared_panel_k<5,1> : bits==6 ? w15_shared_panel_k<6,1> : w15_shared_panel_k<7,1>;
        fn<<<dim3(32,4),128,0,st>>>(x,xs,q,rs,lut,part,nullptr,nullptr,nullptr,nullptr,nullptr,M);
        shared_qtip_s1_reduce_swiglu_had64_k<<<M,256,0,st>>>(part,rs,xs,had,sc,M,512);
    } else {
        auto fn=bits==5 ? w15_shared_panel_k<5,0> : bits==6 ? w15_shared_panel_k<6,0> : w15_shared_panel_k<7,0>;
        fn<<<dim3(32,M/32),128,0,st>>>(x,xs,q,rs,lut,inter,amax,nullptr,nullptr,nullptr,nullptr,M);
        w15_shared_rotate_k<<<M,256,0,st>>>(inter,amax,had,sc);
    }
}
static inline void w15_shared_s2(int bits, int M, cudaStream_t st,
    const __half2* x, const float* xs, const uint4* q, const __half* rs, const uint32_t* lut,
    const float* gate, const int32_t* ids, const __nv_bfloat16* slots, __nv_bfloat16* y, float* raw) {
    auto fn=bits==5 ? w15_shared_panel_k<5,2> : bits==6 ? w15_shared_panel_k<6,2> : w15_shared_panel_k<7,2>;
    fn<<<dim3(64,M/32),128,0,st>>>(x,xs,q,rs,lut,raw,nullptr,gate,ids,slots,y,M);
}
}
