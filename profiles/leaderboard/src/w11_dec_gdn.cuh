#pragma once
#include "w10_dec_gdn.cuh"
namespace q4_eng {
// M=25..32. Preserve the W8 32-row TreeWY contractions, lazy replay
// and ordered ancestor solve. The W10 24-row layout cannot fit two
// packed 32-row tiles alongside H and the Gram matrices on sm_121a.
// Replay H once per value head, stream K then Q through a common tile.
constexpr int W11_GDN_DYNAMIC=(128+32)*128*4;
__global__ void __launch_bounds__(512,1) w11_gdn_tree32_k(W10Tree a, int M) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* H=reinterpret_cast<__half2*>(storage);
    auto* K=H+128*128;
    auto* sk4=reinterpret_cast<float4*>(K);
    __shared__ float sc[128], beta[32], ell[32], ex[32], self[32];
    __shared__ float kk[32][32], kq[32][32];
    __shared__ int parent[32];
    __shared__ uint32_t mask[32];
    __shared__ unsigned char ids[32][32], count[32];

    const int t=threadIdx.x, lane=t&31, warp=t>>5, h=blockIdx.x, k=h>>1;
    const int par=a.pending ? a.pending->parity : 0;
    const int len=a.pending ? a.pending->L : 0;
    const bool use_path=a.pending && a.pending->use_path;
    const int64_t prev=(a.layer+(1-par)*c_num_gdn_slots)*ENG_MAX_SPEC_M;
    const int64_t cur=(a.layer+par*c_num_gdn_slots)*ENG_MAX_SPEC_M;
    const float scale_q=1.0f/sqrtf(128.0f);
    ENG_PDL_WAIT();
    // Preserve replay order and FP32 state. Only accepted ancestors
    // from the opposite parity are visible to the prologue.
    #pragma unroll 1
    for(int i=0;i<8;++i) {
        int d=warp*8+i;
        auto* row=reinterpret_cast<float4*>(a.state+(h*128+d)*128)+lane;
        float4 f=eng_ld_cs_f4(row);
        for(int s=0;s<len;++s) {
            int64_t tok=prev+(use_path?a.path[s]:s);
            float4 x=reinterpret_cast<const float4*>(a.sk+(tok*16+k)*128)[lane];
            float v=a.sv[(tok*32+h)*128+d], decay=a.sd[tok*32+h];
            f.x=fmaf(v,x.x,f.x*decay);
            f.y=fmaf(v,x.y,f.y*decay);
            f.z=fmaf(v,x.z,f.z*decay);
            f.w=fmaf(v,x.w,f.w*decay);
        }
        if(len) eng_st_cs_f4(row,f);
        float mx=fmaxf(fmaxf(fabsf(f.x),fabsf(f.y)),fmaxf(fabsf(f.z),fabsf(f.w)));
        float r=fmaxf(eng_warp_max(mx),1e-30f);
        if(!lane) sc[d]=r;
        const float inv=1.0f/r;
        w10_gdn_pack(H,d,lane,make_float4(f.x*inv,f.y*inv,f.z*inv,f.w*inv));
    }
    for(int u=warp;u<M;u+=16) {
        auto x=w10_gdn_unit(a.conv+u*8192+2048+k*128,lane);
        sk4[u*32+lane]=x;
        if(!(h&1)) reinterpret_cast<float4*>(a.sk+((cur+u)*16+k)*128)[lane]=x;
    }
    int u=t;
    if(u<M) {
        parent[u]=a.parent ? a.parent[u] : u-1;
        float x=a.ba[u*64+32+h]+__bfloat162float(a.bias[h]);
        float g=a.neg_A[h]*((x<=20.0f)?log1pf(expf(x)):x);
        beta[u]=1.0f/(1.0f+expf(-a.ba[u*64+h]));
        ell[u]=g;
        a.sd[(cur+u)*32+h]=expf(g);
    }
    __syncthreads();
    if(t==0) {
        for(int u=0;u<M;++u) {
            int p=parent[u];
            if(p>=0 && p<u) {
                ell[u]=ell[p]+ell[u];
                mask[u]=mask[p]|(1u<<u);
            } else mask[u]=1u<<u;
            ex[u]=expf(ell[u]);
        }
    }
    float4 raw_q[2]={};
    #pragma unroll
    for(int i=0;i<2;++i) {
        int u=warp+16*i;
        if(u<M) raw_q[i]=w10_gdn_unit(a.conv+u*8192+k*128,lane);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<2;++i) {
        int u=warp+16*i;
        if(u>=M) continue;
        float4 key=sk4[u*32+lane], q=raw_q[i];
        q=make_float4(q.x*scale_q,q.y*scale_q,q.z*scale_q,q.w*scale_q);
        int j=0;
        for(unsigned pm=mask[u];pm;pm&=pm-1) {
            int v=__ffs(int(pm))-1;
            float4 x=sk4[v*32+lane];
            float ak=fmaf(x.x,key.x,fmaf(x.y,key.y,fmaf(x.z,key.z,x.w*key.w)));
            float aq=fmaf(x.x,q.x,fmaf(x.y,q.y,fmaf(x.z,q.z,x.w*q.w)));
            ak=eng_warp_sum(ak); aq=eng_warp_sum(aq);
            if(!lane) {
                if(v==u) {
                    self[u]=aq;
                    count[u]=j;
                } else {
                    float decay=expf(ell[u]-ell[v]);
                    kk[u][j]=decay*ak;
                    kq[u][j]=decay*aq;
                    ids[u][j]=v;
                    ++j;
                }
            }
        }
    }
    // Reuse the FP32 key scratch, first for packed K and then packed Q.
    // The barrier precedes each overwrite, including the switch to ab.
    // Keep both normalized query vectors in registers until the second pass.
    const int v0=(warp/2)*16;
    const int n0=(warp%2)*8;
    const int ar=lane&15, ac=((lane>>4)^((ar>>2)&1))*4;
    const int br=lane&7;
    float ab_frag[2][2][4];
    #pragma unroll
    for(int pass=0;pass<2;++pass) {
        __syncthreads();
        #pragma unroll
        for(int i=0;i<2;++i) {
            int u=warp+16*i;
            if(u>=M) continue;
            float4 vec=pass ? raw_q[i] : sk4[u*32+lane];
            // Packed and unpacked lane addresses differ within each row.
            __syncwarp();
            w10_gdn_pack(K,u,lane,vec);
        }
        __syncthreads();
        float hi[2][4]={}, lo[2][4]={};
        #pragma unroll 2
        for(int kt=0;kt<8;++kt) {
            const auto* pa=H+(v0+ar)*128+kt*8+ac;
            uint32_t x0,x1,x2,x3,y0,y1,y2,y3;
            eng_ldmatrix_x4(x0,x1,x2,x3,pa);
            eng_ldmatrix_x4(y0,y1,y2,y3,pa+64);
            #pragma unroll
            for(int j=0;j<2;++j) {
                int c=n0+j*16+br;
                int row=c<M ? c : 0;
                const int bc=(((lane>>3)&1)^((row>>2)&1))*4;
                auto* pb=K+row*128+kt*8+bc;
                uint32_t b0,b1,b2,b3;
                eng_ldmatrix_x2(b0,b1,pb);
                eng_ldmatrix_x2(b2,b3,pb+64);
                auto& z=hi[j]; auto& l=lo[j];
                eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],x0,x1,x2,x3,b0,b1);
                eng_mma_m16n8k16_f32_f16(l[0],l[1],l[2],l[3],y0,y1,y2,y3,b0,b1);
                eng_mma_m16n8k16_f32_f16(l[0],l[1],l[2],l[3],x0,x1,x2,x3,b2,b3);
            }
        }
        #pragma unroll
        for(int j=0;j<2;++j) {
            #pragma unroll
            for(int r=0;r<4;++r)
                ab_frag[pass][j][r]=fmaf(1.0f/2048.0f,lo[j][r],hi[j][r]);
        }
    }
    __syncthreads();
    float* ab=reinterpret_cast<float*>(storage);  // [64,128]
    float* vt=ab+64*128;                         // [32,128]
    float* out=vt+32*128;                        // [32,128]
    float* sq=out+32*128;                        // [32,8]
    #pragma unroll
    for(int j=0;j<2;++j) {
        #pragma unroll
        for(int r=0;r<4;++r) {
            int col=n0+j*16+2*(lane&3)+(r&1);
            int v=v0+(lane>>2)+8*(r>>1);
            if(col<M) {
                ab[col*128+v]=ab_frag[0][j][r];
                ab[(M+col)*128+v]=ab_frag[1][j][r];
            }
        }
    }
    __syncthreads();
    if(t<128) {
        float rs=sc[t];
        #pragma unroll 1
        for(int u=0;u<M;++u) {
            float e=ex[u], b=beta[u];
            float A=ab[u*128+t]*rs, B=ab[(M+u)*128+t]*rs*scale_q;
            float v=__bfloat162float(a.conv[u*8192+4096+h*128+t]);
            float ak=0, aq=0;
            #pragma unroll 4
            for(int j=0;j<int(count[u]);++j) {
                float val=vt[ids[u][j]*128+t];
                ak=fmaf(kk[u][j],val,ak);
                aq=fmaf(kq[u][j],val,aq);
            }
            float val=(v-fmaf(e,A,ak))*b;
            vt[u*128+t]=val;
            a.sv[((cur+u)*32+h)*128+t]=val;
            float y=__bfloat162float(__float2bfloat16_rn(fmaf(e,B,fmaf(self[u],val,aq))));
            out[u*128+t]=y;
            float sum=y*y;
            #pragma unroll
            for(int d=8;d;d>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,d,16);
            if(!(lane&15)) sq[u*8+t/16]=sum;
        }
    }
    __syncthreads();
    ENG_PDL_TRIGGER();
    for(int u=warp/2;u<M;u+=8) {
        float sum=0;
        #pragma unroll
        for(int d=0;d<8;++d) sum+=sq[u*8+d];
        float r=rsqrtf(sum*(1.0f/128.0f)+Q4Plan::RMS_NORM_EPS);
        float y[2];
        #pragma unroll
        for(int i=0;i<2;++i) {
            int v=(warp&1)*64+i*32+lane;
            float z=__bfloat162float(a.z[u*12288+8192+h*128+v]);
            float w=__bfloat162float(a.norm[v]);
            auto ob=__float2bfloat16_rn(out[u*128+v]*r*w*eng_sigmoid(z));
            if(a.bf16) a.bf16[(u*32+h)*128+v]=ob;
            y[i]=__bfloat162float(ob);
        }
        if(!a.had) continue;
        qtip_had64_warp(y[0],y[1],lane);
        #pragma unroll
        for(int i=0;i<2;++i) {
            float f=fminf(fmaxf(y[i],-65000.0f),65000.0f);
            float g=__shfl_xor_sync(0xffffffffu,f,1);
            if(!(lane&1)) a.had[(u*32+h)*64+(warp&1)*32+i*16+lane/2]=__floats2half2_rn(f,g);
        }
    }
}
static inline void w11_gdn_tree32(W10Tree a,int M,cudaStream_t stream) {
    static const auto configured=cudaFuncSetAttribute(w11_gdn_tree32_k,
        cudaFuncAttributeMaxDynamicSharedMemorySize,W11_GDN_DYNAMIC);
    ENG_CUDA_CHECK(configured);
    eng_launch_pdl(dim3(32),512,W11_GDN_DYNAMIC,stream,w11_gdn_tree32_k,a,M);
}
} // namespace q4_eng
