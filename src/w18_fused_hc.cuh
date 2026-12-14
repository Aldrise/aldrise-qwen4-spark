// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w9_dec_hc.cuh"

namespace q4_eng {
// Small FP8 decode only. Keep the native HC scales and BF16 rounding
// boundaries. A row's RMS and following Hadamard scale never see siblings.
struct W18FusedHC {
    W9Hc a;
    const __nv_fp8_e4m3 *wd, *wu;
    __nv_fp8_e4m3 *hn8, *low8;
    float sd, su;
};

// One warp owns a 16 x 128 panel. The same swizzle serves both projections.
template<bool UP>
__device__ __forceinline__ void w18hc_stage(uint4 (*w)[4][16][2], const __nv_fp8_e4m3* src) {
    const int t=threadIdx.x, b=blockIdx.x, warp=t>>5, r=(t>>3)&3, c=t&7;
    const int row=UP ? (warp&3)*2048+b*16 : (b&7)*32+(warp>>2)*16;
    const int col=UP ? warp>>2 : (b>>3)*4+(warp&3);
    constexpr int stride=UP ? 16 : 512;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const int n=4*i+r;
        eng_cp_async_cg_16(&w[warp][c>>1][n][(c&1)^(i&1)],
            reinterpret_cast<const uint4*>(src)+(row+n)*stride+col*8+c,true);
    }
    eng_cp_async_commit();
}

__device__ __forceinline__ void w18hc_norm(const W18FusedHC& f, float* sw) {
    const auto& a=f.a;
    const int m=blockIdx.x>>2, b=blockIdx.x&3, t=threadIdx.x, l=t&31;
    const int base=m*8192+b*2048;
    const uint4 w=reinterpret_cast<const uint4*>(a.nw+b*2048)[t];
    const uint4 x=w9_hc_residual(a,m,b,t,base);
    float sq=0.f;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float2 v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&x)[i]);
        sq=fmaf(v.x,v.x,fmaf(v.y,v.y,sq));
    }
    sq=eng_warp_sum(sq);
    if(!l) sw[t>>5]=sq;
    __syncthreads();
    float v=l<8 ? sw[l] : 0.f;
    #pragma unroll
    for(int i=4;i;i>>=1) v+=__shfl_xor_sync(0xffffffffu,v,i);
    const float inv=rsqrtf(__shfl_sync(0xffffffffu,v,0)*(1.f/2048.f)+a.eps);
    uint4 bf;
    uint2 fp;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float2 h=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&x)[i]);
        const float2 nw=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&w)[i]);
        const auto val=__floats2bfloat162_rn(h.x*inv*(1.f+nw.x),h.y*inv*(1.f+nw.y));
        reinterpret_cast<__nv_bfloat162*>(&bf)[i]=val;
        // W17 normalized activations use the unit E4M3 scale. The learned
        // projection factors sd/su are applied after the MMA reductions.
        const float2 p=__bfloat1622float2(val);
        reinterpret_cast<__nv_fp8_e4m3*>(&fp)[2*i]=eng_f32_to_fp8_clamp(p.x);
        reinterpret_cast<__nv_fp8_e4m3*>(&fp)[2*i+1]=eng_f32_to_fp8_clamp(p.y);
    }
    reinterpret_cast<uint4*>(a.hn+base)[t]=bf;
    reinterpret_cast<uint2*>(f.hn8+base)[t]=fp;
}

__device__ __forceinline__ void w18hc_inject(const W9Hc& a) {
    const int warp=blockIdx.x*8+(threadIdx.x>>5), l=threadIdx.x&31;
    const int s=(warp>>2)&15, o=warp&3;
    for(int m=warp>>6;m<a.M;m+=16) {
        float acc=0;
        #pragma unroll
        for(int i=0;i<2;++i) {
            int col=s*64+i*32+l;
            uint4 w=reinterpret_cast<const uint4*>(a.wi)[o*1024+col];
            uint4 x=reinterpret_cast<const uint4*>(a.hn)[m*1024+col];
            float dot=0;
            #pragma unroll
            for(int j=7;j>=0;--j)
                dot=fmaf(__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&w)[j]),
                         __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&x)[j]),dot);
            acc+=dot;
        }
        acc=eng_warp_sum(acc);
        if(!l) a.dots[(s*a.M+m)*4+o]=acc;
    }
}

__device__ __forceinline__ float w18hc_sum16(const float* p,int stride) {
    float v[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float* x=p+4*i*stride;
        v[i]=(x[0]+x[stride])+(x[2*stride]+x[3*stride]);
    }
    return (v[0]+v[1])+(v[2]+v[3]);
}

__device__ __forceinline__ void w18hc_reduce(const W18FusedHC& f) {
    const auto& a=f.a;
    // Share reduction work across four CTAs per row. Exactly 16 splits.
    const int ix=blockIdx.x*64+threadIdx.x;
    if(threadIdx.x<64 && ix<a.M*256) {
        const float z=__bfloat162float(__float2bfloat16_rn(w18hc_sum16(a.down+ix,a.M*256)));
        const float u=__bfloat162float(__float2bfloat16_rn(z*0.25f));
        f.low8[ix]=eng_f32_to_fp8_clamp(__bfloat162float(__float2bfloat16_rn(eng_silu(u))));
    } else if(a.wi && threadIdx.x==64 && blockIdx.x<a.M*4) {
        const int j=blockIdx.x;
        const float z=__bfloat162float(__float2bfloat16_rn(w18hc_sum16(a.dots+j,a.M*4)));
        a.inj[j]=__float2bfloat16_rn(2.f*eng_sigmoid(z*0.25f));
    }
}

template<int MT>
struct W18HcTile {
    union {
        uint4 w[8][4][16][2];
        float red[8][8][16];
    };
    union {
        uint4 x[4][4][8*MT][2];
        uint4 low[8*MT][16];
        float sw[8];
    };
};

template<bool UP,int MT>
__device__ __forceinline__ void w18hc_project(const W18FusedHC& f,W18HcTile<MT>& sh) {
    const auto& a=f.a;
    const int b=blockIdx.x, t=threadIdx.x, l=t&31, warp=t>>5;
    const int sp=b>>3, kw=warp&3;
    if constexpr (!UP) {
        #pragma unroll
        for(int i=0;i<MT;++i) {
            const int m=i*8+(t>>5), j=t&7;
            const auto* p=reinterpret_cast<const uint4*>(f.hn8)+(m<a.M?m:0)*512+sp*32+l;
            eng_cp_async_cg_16(&sh.x[l>>3][j>>1][m][(j&1)^((m>>2)&1)],p,m<a.M);
        }
    } else {
        #pragma unroll
        for(int i=0;i<(MT+1)/2;++i) {
            const int m=16*i+(t>>4), j=t&15;
            if(m<8*MT) {
                const auto* p=reinterpret_cast<const uint4*>(f.low8)+(m<a.M?m:0)*16+j;
                eng_cp_async_cg_16(&sh.low[m][j^(m&7)],p,m<a.M);
            }
        }
    }
    eng_cp_async_commit();
    eng_cp_async_wait<0>();
    __syncthreads();

    float r[MT][4]={};
    #pragma unroll
    for(int s=0;s<4;++s) {
        uint32_t a0,a1,a2,a3;
        eng_ldmatrix_x4(a0,a1,a2,a3,&sh.w[warp][s][l&15][(l>>4)^((l>>2)&1)]);
        #pragma unroll
        for(int i=0;i<MT;++i) {
            uint32_t b0,b1;
            const int m=i*8+(l&7), h=(l>>3)&1;
            if constexpr (UP) eng_ldmatrix_x2(b0,b1,&sh.low[m][((warp>>2)*8+s*2+h)^(l&7)]);
            else eng_ldmatrix_x2(b0,b1,&sh.x[kw][s][m][h^((l>>2)&1)]);
            eng_mma_m16n8k32_f32_e4m3(r[i][0],r[i][1],r[i][2],r[i][3],a0,a1,a2,a3,b0,b1);
        }
    }
    #pragma unroll
    for(int i=0;i<MT;++i) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;++j) sh.red[warp][2*(l&3)+(j&1)][(l>>2)+8*(j>>1)]=r[i][j];
        __syncthreads();
        if constexpr (!UP) {
            const int row=kw+4*(l>>4), m=i*8+row, col=l&15, g=warp&4;
            if(m<a.M) {
                const float v=(sh.red[g][row][col]+sh.red[g+1][row][col])+
                              (sh.red[g+2][row][col]+sh.red[g+3][row][col]);
                a.down[(sp*a.M+m)*256+(b&7)*32+(g<<2)+col]=v*f.sd;
            }
        } else {
            const int m=i*8+warp, col=b*16+l;
            if(l<16 && m<a.M) {
                float sum=0;
                #pragma unroll
                for(int j=0;j<4;++j) {
                    const float raw=sh.red[j][warp][l]+sh.red[j+4][warp][l];
                    const float v=__bfloat162float(__float2bfloat16_rn(raw*f.su));
                    const float sg=__bfloat162float(__float2bfloat16_rn(eng_sigmoid(v)));
                    const float h=__bfloat162float(a.hn[m*8192+j*2048+col]);
                    sum+=__bfloat162float(__float2bfloat16_rn(sg*h));
                }
                const auto out=__float2bfloat16_rn(sum*0.25f);
                a.x[m*2048+col]=out;
                if(a.xf) a.xf[m*2048+col]=eng_f32_to_fp8_clamp(__bfloat162float(out));
                if(a.tap) a.tap[m*Q4Plan::DRAFT_FC_IN_DIM+a.tap_idx*2048+col]=out;
            }
        }
    }
}

// 128 resident CTAs, three per SM on GB10. W_down overlaps the residual
// and RMSNorm, W_up overlaps injection and SiLU. Grid barriers preserve
// the producer-consumer dependencies of the original separate launches.
template<int MT>
__global__ void __launch_bounds__(256,3) w18_fused_hc_k(const __grid_constant__ W18FusedHC f) {
    __shared__ W18HcTile<MT> sh;
    const auto grid=cooperative_groups::this_grid();
    w18hc_stage<false>(sh.w,f.wd);
    if(blockIdx.x<4*f.a.M) w18hc_norm(f,sh.sw);
    grid.sync();
    w18hc_project<false>(f,sh);
    __syncthreads();
    w18hc_stage<true>(sh.w,f.wu);
    if(f.a.wi) w18hc_inject(f.a);
    grid.sync();
    w18hc_reduce(f);
    grid.sync();
    w18hc_project<true>(f,sh);
}

inline void w18hc_init_fp8() {
    int dev=0, sm=0, coop=0;
    ENG_CUDA_CHECK(cudaGetDevice(&dev));
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev));
    ENG_CUDA_CHECK(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,dev));
    for(auto fn:{w18_fused_hc_k<1>,w18_fused_hc_k<2>,w18_fused_hc_k<3>,w18_fused_hc_k<4>}) {
        int n=0;
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fn,256,0));
        if(!coop || sm*n<128) throw std::runtime_error("Wave 18 FP8 HC cannot reside");
    }
}
inline void w18hc_launch_fp8(cudaStream_t stream,const W18FusedHC& f) {
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeCooperative;
    attr.val.cooperative=1;
    cudaLaunchConfig_t cfg{};
    cfg.stream=stream; cfg.gridDim=dim3(128); cfg.blockDim=dim3(256);
    cfg.numAttrs=1; cfg.attrs=&attr;
    auto fn=f.a.M<=8 ? w18_fused_hc_k<1> : f.a.M<=16 ? w18_fused_hc_k<2> :
            f.a.M<=24 ? w18_fused_hc_k<3> : w18_fused_hc_k<4>;
    ENG_CUDA_CHECK(cudaLaunchKernelEx(&cfg,fn,f));
    if(f.a.xh)
        prescale_bf16_to_h2_k<<<f.a.M,256,0,stream>>>(f.a.x,f.a.xh,f.a.xs,f.a.M,2048);
    if(f.a.xhad)
        eng_launch_pdl(dim3(f.a.M),256,0,stream,had64_prerot_k2048_scaled_k,
                       f.a.x,f.a.xhad,f.a.xhad_sc,f.a.M);
}
} // namespace q4_eng
