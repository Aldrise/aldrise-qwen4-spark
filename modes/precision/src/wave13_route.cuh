#pragma once

// W13 routes on exactly the W8 FP8 activations and BF16 weight rows.
// K advances in the same 16-column MMA order. Do not quantize the weights.
namespace q4_eng {
inline int w13_rte_mode() {
    const char* v=getenv("Q4_W13_RTE");
    return v ? atoi(v) : 0;
}

// 64x136 covers half the 272-column router, with no padded final CTA.
// 64x64 uses the same pipeline for GDN BA. Each of the eight warps owns
// a 32x32 (BA 32x16) strip. The first warp of each 32-row group handles
// one additional 8-column strip on the router.
template<int N>
__global__ void __launch_bounds__(256, 3)
w13_rte_gemm_k(const __nv_fp8_e4m3* __restrict__ x,
               const __nv_bfloat16* __restrict__ w,
               float* __restrict__ y) {
    static_assert(N==272 || N==64);
    constexpr int BN=N==272 ? 136 : 64;
    constexpr int J=N==272 ? 4 : 2;
    constexpr int TOTAL=J+(N==272);
    const int t=threadIdx.x, lane=t&31, wid=t>>5;
    const int n0=blockIdx.x*BN, m0=blockIdx.y*64;
    const int wm=(wid>>2)*32, wn=(wid&3)*J*8;
    const int r=t>>2, c=t&3;
    __shared__ alignas(16) uint4 sx[2][64][4], sw[2][BN][4];
    float4 acc[TOTAL][2]={};
    auto prefetch=[&](int k) {
        #pragma unroll
        for(int j=0; j<BN; j+=64) {
            const int i=r+j;
            if(i<BN) {
                const auto* src=reinterpret_cast<const uint4*>(w)+(n0+i)*256+k*4+c;
                eng_cp_async_cg_16(&sw[k&1][i][c^((i>>1)&3)],src,true);
            }
        }
        eng_cp_async_commit();
    };
    const auto* xp=reinterpret_cast<const uint2*>(x)+(m0+r)*256+c;
    uint2 q=*xp;
    prefetch(0);
    #pragma unroll 1
    for(int k=0; k<64; ++k) {
        const int slot=k&1;
        uint4 bv;
        #pragma unroll
        for(int i=0; i<4; ++i) {
            const auto h=__nv_cvt_fp8x2_to_halfraw2(reinterpret_cast<const uint16_t*>(&q)[i],__NV_E4M3);
            const auto f=__half22float2(*reinterpret_cast<const __half2*>(&h));
            reinterpret_cast<__nv_bfloat162*>(&bv)[i]=__floats2bfloat162_rn(f.x,f.y);
        }
        sx[slot][r][c^((r>>1)&3)]=bv;
        eng_cp_async_wait<0>();
        // Publishes both operands and releases the previous slot.
        __syncthreads();
        if(k<63) {
            q=xp[(k+1)*4];
            prefetch(k+1);
        }
        #pragma unroll
        for(int kk=0; kk<2; ++kk) {
            uint4 a[2];
            #pragma unroll
            for(int i=0; i<2; ++i) {
                const int xr=wm+i*16+(lane&15);
                eng_ldmatrix_x4(a[i].x,a[i].y,a[i].z,a[i].w,
                                &sx[slot][xr][(kk*2+(lane>>4))^((xr>>1)&3)]);
            }
            #pragma unroll
            for(int j=0; j<TOTAL; ++j) {
                if(j==J && wn!=0) continue;
                const int wr=(j==J ? 128 : wn+j*8)+(lane&7);
                uint2 b;
                eng_ldmatrix_x2(b.x,b.y,&sw[slot][wr][(kk*2+((lane>>3)&1))^((wr>>1)&3)]);
                #pragma unroll
                for(int i=0; i<2; ++i) {
                    auto& v=acc[j][i];
                    eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a[i].x,a[i].y,a[i].z,a[i].w,b.x,b.y);
                }
            }
        }
    }
    #pragma unroll
    for(int j=0; j<TOTAL; ++j) {
        if(j==J && wn!=0) continue;
        const int col=n0+(j==J ? 128 : wn+j*8)+2*(lane&3);
        #pragma unroll
        for(int i=0; i<2; ++i) {
            const int row=m0+wm+16*i+(lane>>2);
            const auto& v=acc[j][i];
            *reinterpret_cast<float2*>(y+row*N+col)=make_float2(v.x,v.y);
            *reinterpret_cast<float2*>(y+(row+8)*N+col)=make_float2(v.z,v.w);
        }
    }
}

// Same softmax, reduction tree, stable expert-index ties and S8 denominator
// as moe_router_topk_warp_k with top_k=8, top_p=1 and no tail pruning.
// Unsigned ranks reserve 0 for invalidated elements. The static per-lane
// tournament avoids addressing a register vector by a runtime-selected index.
__global__ void w13_rte_topk_k(const float* __restrict__ src,
        int* __restrict__ ids, float* __restrict__ weights,
        float* __restrict__ shared_gate, int M) {
    const int m=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    if(m>=M) return;
    const float* row=src+size_t(m)*272;
    if(!lane) shared_gate[m]=eng_sigmoid(row[256]);
    const float4 a=reinterpret_cast<const float4*>(row)[2*lane];
    const float4 b=reinterpret_cast<const float4*>(row)[2*lane+1];
    float v[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float mx=fmaxf(fmaxf(fmaxf(a.x,a.y),fmaxf(a.z,a.w)),fmaxf(fmaxf(b.x,b.y),fmaxf(b.z,b.w)));
    #pragma unroll
    for(int o=16; o; o>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,o));
    float sum=0.f;
    #pragma unroll
    for(int i=0; i<8; ++i) {
        v[i]=expf(v[i]-mx);
        sum+=v[i];
    }
    const float inv=1.f/(eng_warp_sum(sum)+1e-12f);
    unsigned p[8];
    #pragma unroll
    for(int i=0; i<8; ++i) {
        const float s=v[i]*inv;
        p[i]=s>=0.f ? __float_as_uint(s)+1u : 0u;
    }
    int id=0;
    float value=0.f, s8=0.f;
    #pragma unroll
    for(int k=0; k<8; ++k) {
        const unsigned b0=max(max(p[0],p[1]),max(p[2],p[3]));
        const unsigned b1=max(max(p[4],p[5]),max(p[6],p[7]));
        const unsigned best=max(b0,b1);
        const unsigned g=__reduce_max_sync(0xffffffffu,best);
        int i0=0;
        #pragma unroll
        for(int i=7; i>=0; --i) i0=best==p[i] ? i : i0;
        const int winner=__reduce_min_sync(0xffffffffu,best==g ? lane*8+i0 : 256);
        const float bv=__uint_as_float(g-1u);
        if(lane==k) { id=winner; value=bv; }
        s8+=bv;
        #pragma unroll
        for(int i=0; i<8; ++i) if(winner==lane*8+i) p[i]=0;
    }
    if(lane<8) {
        ids[m*8+lane]=id;
        weights[m*8+lane]=value*(1.f/(s8+1e-12f));
    }
}
} // namespace q4_eng
