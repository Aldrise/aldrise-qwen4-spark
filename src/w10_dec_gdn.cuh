#pragma once
// Wave 10, TP=1 K7 decode. Include after w8c_gdn.cuh.
namespace q4_eng {
using W10GdnBF = __nv_bfloat16;
struct W10Conv {
    const W10GdnBF* w;
    W10GdnBF *state, *stash, *conv;
    const PendingGdnCommit* pending;
    const int32_t *path, *parent;
    int layer;
};

// One QKVZ tile owns all positions of 32 channels. Reading the accepted
// suffix and updating history are done by the same lane on each channel.
// Use shared BF16 for the three history rows and the current tree. Never
// follow a sibling even for a branch straddling the committed prefix.
__device__ __forceinline__ void w10_gdn_conv(
    W10Conv c, int n, int M, W10GdnBF* history) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int col=n*32+lane;
    const int p=c.pending ? c.pending->parity : 0;
    const int len=c.pending ? c.pending->L : 0;
    const bool path=c.pending && c.pending->use_path;
    const int64_t pitch=ENG_MAX_SPEC_M*8192ll;
    const auto* old=c.stash + (c.layer + (1-p)*c_num_gdn_slots)*pitch + col;
    auto* dest=c.stash + (c.layer + p*c_num_gdn_slots)*pitch + col;
    if (warp==0) {
        W10GdnBF h[3];
        #pragma unroll
        for(int i=0;i<3;++i) {
            const int u=len-3+i;
            h[i] = u<0 ? c.state[(u+3)*8192+col] : old[(path?c.path[u]:u)*8192];
        }
        #pragma unroll
        for(int i=0;i<3;++i) {
            history[(i-3)*32+lane]=h[i];
            if(len) c.state[i*8192+col]=h[i];
        }
    }
    __syncthreads();
    const float w0=__bfloat162float(c.w[col]), w1=__bfloat162float(c.w[8192+col]);
    const float w2=__bfloat162float(c.w[16384+col]), w3=__bfloat162float(c.w[24576+col]);
    #pragma unroll 2
    for(int t=warp;t<M;t+=4) {
        const int p1=c.parent ? c.parent[t] : t-1;
        const int p2=(c.parent && p1>=0) ? c.parent[p1] : p1-1;
        const int p3=(c.parent && p2>=0) ? c.parent[p2] : p2-1;
        const auto raw=history[t*32+lane];
        dest[t*8192]=raw;
        const float f0=__bfloat162float(history[p3*32+lane]);
        const float f1=__bfloat162float(history[p2*32+lane]);
        const float f2=__bfloat162float(history[p1*32+lane]);
        const float y=w0*f0+w1*f1+w2*f2+w3*__bfloat162float(raw);
        c.conv[t*8192+col]=__float2bfloat16_rn(eng_silu(y));
    }
}

// Grid = 64 BA columns followed by N/32 QKVZ tiles. The single-stream
// launch removes both cross-stream dependencies. The QTIP path uses K=2048,
// reuses X shared memory for the split-K epilogue, and uses the same
// warp order as dense_qtip_tc_k<7,MT>. No repacked weights are needed.
template<int MT>
__global__ void __launch_bounds__(128, MT == 32 ? 3 : 5)
w10_gdn_in_k(
    const __half2* __restrict__ xh, const float* __restrict__ xs,
    const uint4* __restrict__ wq, const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wba,
    float* __restrict__ ba, int M, int N, W10Conv conv) {
    static_assert(MT == 16 || MT == 24 || MT == 32);
    constexpr int NG = MT/8;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 weights[4][28];
    __shared__ alignas(16) __half2 tile[4][MT][16];
    __shared__ W10GdnBF raw[(MT+3)*32];
    auto* history=raw+3*32;
    auto* red = reinterpret_cast<float*>(tile);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n = int(blockIdx.x) - 64;
    if (n < 0) {
        w8c_ba_column<MT>(x, wba, ba, M, red);
        ENG_PDL_TRIGGER();
        return;
    }
    w4_lut<128>(table, lut);
    const uint4* wp = wq + (64*n + wid)*28 + lane;
    uint4 pref = lane < 28 ? eng_ld_cs_u4(wp) : make_uint4(0,0,0,0);
    __syncthreads();
    ENG_PDL_WAIT();
    float acc[2][NG][4] = {};
    const int group = lane >> 2, sub = lane & 3;
    const auto* bits = reinterpret_cast<const uint32_t*>(weights[wid]);
    #pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        if (lane < 28) {
            weights[wid][lane] = pref;
            if (i < 15) pref = eng_ld_cs_u4(wp + (i+1)*4*28);
        }
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int m = 8*g + group;
            uint4 value = m < M ?
                reinterpret_cast<const uint4*>(xh + m*1024 + (4*i+wid)*16)[sub] :
                make_uint4(0,0,0,0);
            reinterpret_cast<uint4*>(tile[wid][m])[sub ^ (group >> 2)] = value;
        }
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t b0[NG], b1[NG];
            const int r = lane & 7, c = (((lane >> 3) & 1) ^ (r >> 2))*4;
            #pragma unroll
            for (int g = 0; g < NG; ++g)
                eng_ldmatrix_x2(b0[g], b1[g], &tile[wid][8*g+r][8*k+c]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t a0, a1, a2, a3;
                w4_frag<7>(a0,a1,a2,a3,bits + (2*k+j)*28,table,lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    auto& z = acc[j][g];
                    eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],a0,a1,a2,a3,b0[g],b1[g]);
                }
            }
        }
        __syncwarp();
    }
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

static inline void w10_launch_gdn_in(
    const __half2* xh, const float* xs, const uint4* wq, const __half* rs,
    const uint32_t* lut, __nv_bfloat16* y, const __nv_bfloat16* x,
    const __nv_bfloat16* wba, float* ba, int M, int N, W10Conv conv, cudaStream_t stream) {
    auto kernel = M <= 16 ? w10_gdn_in_k<16> : M <= 24 ? w10_gdn_in_k<24> : w10_gdn_in_k<32>;
    eng_launch_pdl(dim3(64 + N/32), 128, 0, stream, kernel,
                   xh, xs, wq, rs, lut, y, x, wba, ba, M, N, conv);
}


struct W10Tree {
    const W10GdnBF *conv, *z, *norm, *bias;
    const float *ba, *neg_A;
    float *state, *sk, *sv, *sd;
    __half2* had;
    const PendingGdnCommit* pending;
    const int32_t *path, *parent;
    int layer;
    W10GdnBF* bf16=nullptr;
};

__device__ __forceinline__ float4 w10_gdn_unit(const W10GdnBF* p, int lane) {
    const uint2 x=reinterpret_cast<const uint2*>(p)[lane];
    const auto* b=reinterpret_cast<const __nv_bfloat162*>(&x);
    float2 u=__bfloat1622float2(b[0]), v=__bfloat1622float2(b[1]);
    const float norm=eng_warp_sum(u.x*u.x+u.y*u.y+v.x*v.x+v.y*v.y);
    const float r=rsqrtf(norm+1e-6f);
    return make_float4(u.x*r,u.y*r,v.x*r,v.y*r);
}

// Separate 128x128 and (2M)x128 swizzled hi and lo tiles.
__device__ __forceinline__ void w10_gdn_pack(
    __half2* tile, int row, int lane, float4 a) {
    const int col=(lane*2)^((row&4)?4:0);
    auto* p=tile+row*128+col;
    eng_pack_ozaki_h2(a.x,a.y,p[0],p[64]);
    eng_pack_ozaki_h2(a.z,a.w,p[1],p[65]);
}

// Hi and lo are interleaved per row, so each occupies the same bank map.
// Each CTA owns one V head. Warps 0..15 replay H, 16..23 normalize keys.
// All 24 warps then form one Gram row each. A single block barrier can
// publish every position of this head to the solve and gated RMSNorm.
constexpr int W10_GDN_DYNAMIC=(128+2*24)*128*4;
__global__ void __launch_bounds__(768,1) w10_gdn_tree_k(W10Tree a, int M) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* H=reinterpret_cast<__half2*>(storage);
    auto* K=H+128*128;
    auto* Q=K+24*128;
    auto* sk4=reinterpret_cast<float4*>(K);
    __shared__ float sc[128], beta[24], ell[24], ex[24], self[24];
    __shared__ float kk[24][24], kq[24][24];
    __shared__ int parent[24];
    __shared__ uint32_t mask[24];
    __shared__ unsigned char ids[24][24], count[24];

    const int t=threadIdx.x, lane=t&31, warp=t>>5, h=blockIdx.x, k=h>>1;
    const int par=a.pending ? a.pending->parity : 0;
    const int len=a.pending ? a.pending->L : 0;
    const bool use_path=a.pending && a.pending->use_path;
    const int64_t prev=(a.layer+(1-par)*c_num_gdn_slots)*ENG_MAX_SPEC_M;
    const int64_t cur=(a.layer+par*c_num_gdn_slots)*ENG_MAX_SPEC_M;
    const float scale_q=1.0f/sqrtf(128.0f);
    ENG_PDL_WAIT();
    if(warp<16) {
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
    } else {
        for(int u=warp-16;u<M;u+=8) {
            auto x=w10_gdn_unit(a.conv+u*8192+2048+k*128,lane);
            sk4[u*32+lane]=x;
            if(!(h&1)) reinterpret_cast<float4*>(a.sk+((cur+u)*16+k)*128)[lane]=x;
        }
        int u=t-512;
        if(u<M) {
            parent[u]=a.parent ? a.parent[u] : u-1;
            float x=a.ba[u*64+32+h]+__bfloat162float(a.bias[h]);
            float g=a.neg_A[h]*((x<=20.0f)?log1pf(expf(x)):x);
            beta[u]=1.0f/(1.0f+expf(-a.ba[u*64+h]));
            ell[u]=g;
            a.sd[(cur+u)*32+h]=expf(g);
        }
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
    float4 q=make_float4(0,0,0,0), key=q;
    if(warp<M) {
        key=sk4[warp*32+lane];
        q=w10_gdn_unit(a.conv+warp*8192+k*128,lane);
        w10_gdn_pack(Q,warp,lane,q);
    }
    __syncthreads();
    if(warp<M) {
        const int u=warp;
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
    __syncthreads(); // last FP32 read of K before in-place packing
    if(warp<M) w10_gdn_pack(K,warp,lane,key);
    __syncthreads();

    // Three warps per 16-row H tile. Interleave the eight K16
    // contractions in exactly the same order as the wt42 solve.
    const int v0=(warp/3)*16;
    const int n0=(warp%3)*8;
    float hi[2][4]={}, lo[2][4]={};
    const int ar=lane&15, ac=((lane>>4)^((ar>>2)&1))*4;
    const int br=lane&7;
    // wt42's <=8 path combines two separately rounded K64 halves.
    float first[4]={};
    // A Q/K tile boundary need not be a multiple of eight.
    #pragma unroll 2
    for(int kt=0;kt<8;++kt) {
        const auto* pa=H+(v0+ar)*128+kt*8+ac;
        uint32_t x0,x1,x2,x3,y0,y1,y2,y3;
        eng_ldmatrix_x4(x0,x1,x2,x3,pa);
        eng_ldmatrix_x4(y0,y1,y2,y3,pa+64);
        #pragma unroll
        for(int j=0;j<2;++j) {
            int c=n0+j*24+br;
            if(n0+j*24<2*M) {
                // Pad incomplete groups from row 0, never read uninitialized rows.
                int row=c>=2*M ? 0 : (c>=M ? c-M : c);
                const int bc=(((lane>>3)&1)^((row>>2)&1))*4;
                auto* pb=(c>=M ? Q : K)+row*128+kt*8+bc;
                uint32_t b0,b1,b2,b3;
                eng_ldmatrix_x2(b0,b1,pb);
                eng_ldmatrix_x2(b2,b3,pb+64);
                auto& z=hi[j]; auto& l=lo[j];
                eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],x0,x1,x2,x3,b0,b1);
                eng_mma_m16n8k16_f32_f16(l[0],l[1],l[2],l[3],y0,y1,y2,y3,b0,b1);
                eng_mma_m16n8k16_f32_f16(l[0],l[1],l[2],l[3],x0,x1,x2,x3,b2,b3);
                if(j==0 && M<=8 && kt==3) {
                    #pragma unroll
                    for(int d=0;d<4;++d) {
                        first[d]=fmaf(1.0f/2048.0f,l[d],z[d]);
                        z[d]=l[d]=0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();
    float* ab=reinterpret_cast<float*>(storage);      // [48,128]
    float* vt=ab+48*128;                             // [24,128]
    float* out=vt+24*128;                            // [24,128]
    float* sq=out+24*128;                            // [24,8]
    #pragma unroll
    for(int j=0;j<2;++j) {
        #pragma unroll
        for(int r=0;r<4;++r) {
            int col=n0+j*24+2*(lane&3)+(r&1);
            int v=v0+(lane>>2)+8*(r>>1);
            if(col<2*M) {
                float val=fmaf(1.0f/2048.0f,lo[j][r],hi[j][r]);
                ab[col*128+v]=(M<=8) ? first[r]+val : val;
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
    for(int u=warp/2;u<M;u+=12) {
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
static inline void w10_gdn_tree(W10Tree a,int M,cudaStream_t stream) {
    static const auto configured=cudaFuncSetAttribute(w10_gdn_tree_k,
        cudaFuncAttributeMaxDynamicSharedMemorySize,W10_GDN_DYNAMIC);
    ENG_CUDA_CHECK(configured);
    eng_launch_pdl(dim3(32),768,W10_GDN_DYNAMIC,stream,w10_gdn_tree_k,a,M);
}
} // namespace q4_eng
