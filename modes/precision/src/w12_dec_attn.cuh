// SPDX-License-Identifier: Apache-2.0
// Included in q4_eng after the BF16 split-K, w4_pt and W9 declarations.
// GB10 target has D=256, H=16, KV=2. Preserve the original split order,
// including each per-row QSA selection and the logical (W6) dense suffix.
#pragma once

// One CTA per 16 nodes, KV head and split. Eight warps hold 128 queries.
// A second launch appends at most one 16-key logical tile to each affected
// split. Save maxima in log2 in that split until the suffix is complete.
template<bool Tail>
__global__ void __launch_bounds__(Tail ? 128 : 256,1) w12_dense_k(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc, float* __restrict__ po,
    float* __restrict__ pm, float* __restrict__ pl, const int* __restrict__ base,
    const uint64_t* __restrict__ mask, int M) {
    constexpr int S=24, Z=Tail?1:2;
    const int kh=blockIdx.y, tid=threadIdx.x, w=tid>>5, lane=tid&31;
    const int row=lane>>2, pair=lane&3, pb=*base;
    const int first=pb>>4, end=(pb+M+15)>>4;
    const int b=Tail ? first+blockIdx.x : int(blockIdx.x);
    if(Tail && b>=end) return;
    const int sp=Tail ? b%S : b;
    const bool pending=!Tail && (sp+S-first%S)%S < end-first;
    const int t=Tail ? blockIdx.z : blockIdx.z*16+w;
    const uint64_t anc=Tail ? mask[t] : 0;
    const int limit=Tail ? pb+__popcll(anc) : first*16;
    __shared__ uint4 kv[2][16][32];
    __shared__ int path[32];
    if(Tail) {
        if(tid<M && (anc>>tid&1))
            path[__popcll(anc&((1ull<<tid)-1))]=pb+tid;
        __syncthreads();
    }
    auto issue=[&](int slot, const __nv_bfloat16* cache, int start) {
        #pragma unroll
        for(int i=0;i<(Tail?4:2);++i) {
            const int k=tid+i*(Tail?128:256), r=k>>5, c=k&31;
            const int p=start+r;
            const int phys=p>=limit?0:(Tail && p>=pb?path[p-pb]:p);
            const auto* src=reinterpret_cast<const uint4*>(cache)+((phys*2+kh)*32+c);
            eng_cp_async_cg_16(&kv[slot][r][c^(r&7)],src,p<limit);
        }
        eng_cp_async_commit();
    };
    const int start=16*b;
    if(start<limit) { issue(0,kc,start); issue(1,vc,start); }
    // Hold the back half of the second query in the thread's own
    // shared scratch to keep the 128 FP32 accumulator registers live.
    __shared__ uint2 back[8][8][32];
    uint2 qb[Z][16];
    float4 out[Z][16];
    float mx[Z][2],sum[Z][2];
    const bool active=!Tail || w==0;
    if(active) {
        #pragma unroll
        for(int z=0;z<Z;++z) {
            const int token=t+8*z;
            const int h=(token*16+kh*8)*S+sp;
            const auto* qp=reinterpret_cast<const uint32_t*>(q)+((token<M?token:0)*16+kh*8+row)*128;
            #pragma unroll
            for(int j=0;j<2;++j) {
                mx[z][j]=Tail?pm[h+(pair*2+j)*S]:-1.e30f;
                sum[z][j]=Tail?pl[h+(pair*2+j)*S]:0.f;
            }
            #pragma unroll
            for(int d=0;d<16;++d) {
                uint2 qpair=make_uint2(qp[d*8+pair],qp[d*8+4+pair]);
                if(z && d>=8) back[w][d-8][lane]=qpair;
                else qb[z][d]=qpair;
                const int offset=(h+pair*2*S)*256+d*16+row;
                out[z][d]=Tail?make_float4(po[offset],po[offset+S*256],po[offset+8],po[offset+S*256+8]):float4{};
            }
        }
    }
    #pragma unroll 1
    for(int tile=start;tile<limit;tile+=16*S) {
        const int next=tile+16*S;
        eng_cp_async_wait<1>();
        __syncthreads();
        uint32_t pp[Z][2][2];
        if(active) {
            float4 score[Z]={};
            #pragma unroll
            for(int d=0;d<16;++d) {
                uint4 a;
                const int r=lane&15;
                eng_ldmatrix_x4(a.x,a.y,a.z,a.w,&kv[0][r][(2*d+(lane>>4))^(r&7)]);
                #pragma unroll
                for(int z=0;z<Z;++z) {
                    auto& s=score[z];
                    const uint2 b=(z && d>=8)?back[w][d-8][lane]:qb[z][d];
                    eng_mma_m16n8k16_f32_bf16(s.x,s.y,s.z,s.w,a.x,a.y,a.z,a.w,b.x,b.y);
                }
            }
            #pragma unroll
            for(int z=0;z<Z;++z) {
                const float sc[4]={score[z].x,score[z].y,score[z].z,score[z].w};
                float p[4],alpha[2];
                #pragma unroll
                for(int j=0;j<2;++j) {
                    constexpr float factor=1.4426950408889634f/16.f;
                    float x=sc[j]*factor,y=sc[j+2]*factor;
                    if(Tail && tile+row>=limit) x=-1.e20f;
                    if(Tail && tile+row+8>=limit) y=-1.e20f;
                    float high=fmaxf(x,y);
                    #pragma unroll
                    for(int i=4;i<=16;i*=2) high=fmaxf(high,__shfl_xor_sync(~0u,high,i));
                    high=fmaxf(high,mx[z][j]);
                    alpha[j]=mx[z][j]>-1.e19f?exp2f(mx[z][j]-high):1.f;
                    p[j]=exp2f(x-high); p[j+2]=exp2f(y-high);
                    float subtotal=p[j]+p[j+2];
                    #pragma unroll
                    for(int i=4;i<=16;i*=2) subtotal+=__shfl_xor_sync(~0u,subtotal,i);
                    sum[z][j]=fmaf(sum[z][j],alpha[j],subtotal);
                    mx[z][j]=high;
                }
                #pragma unroll
                for(int i=0;i<2;++i) {
                    const auto hi=__floats2bfloat162_rn(p[2*i],p[2*i+1]);
                    float2 f=__bfloat1622float2(hi);
                    pp[z][0][i]=w4_pt(hi,lane);
                    pp[z][1][i]=w4_pt(__floats2bfloat162_rn(p[2*i]-f.x,p[2*i+1]-f.y),lane);
                }
                #pragma unroll
                for(int d=0;d<16;++d) {
                    auto& v=out[z][d];
                    v.x*=alpha[0]; v.y*=alpha[1]; v.z*=alpha[0]; v.w*=alpha[1];
                }
            }
        }
        eng_cp_async_wait<0>();
        __syncthreads();
        if(next<limit) issue(0,kc,next);
        if(active) {
            #pragma unroll
            for(int d=0;d<16;++d) {
                uint4 a;
                const int r=(lane&7)+(lane>>4)*8;
                eng_ldmatrix_x4_trans(a.x,a.y,a.z,a.w,&kv[1][r][(2*d+((lane>>3)&1))^(r&7)]);
                #pragma unroll
                for(int z=0;z<Z;++z) {
                    auto& v=out[z][d];
                    #pragma unroll
                    for(int u=0;u<2;++u)
                        eng_mma_m16n8k16_f32_bf16(v.x,v.y,v.z,v.w,a.x,a.y,a.z,a.w,pp[z][u][0],pp[z][u][1]);
                }
            }
        }
        __syncthreads();
        if(next<limit) issue(1,vc,next);
    }
    if(active) {
        if(Tail) __syncwarp();
        #pragma unroll
        for(int z=0;z<Z;++z) {
            const int token=t+8*z;
            if(token<M) {
                const int h=(token*16+kh*8+pair*2)*S+sp;
                if(!row) {
                    #pragma unroll
                    for(int j=0;j<2;++j) {
                        pm[h+j*S]=mx[z][j]>-1.e19f?mx[z][j]*(pending?1.f:0.6931471805599453f):-1.e30f;
                        pl[h+j*S]=sum[z][j];
                    }
                }
                #pragma unroll
                for(int d=0;d<16;++d) {
                    const int off=h*256+16*d+row;
                    const auto v=out[z][d];
                    po[off]=v.x; po[off+S*256]=v.y;
                    po[off+8]=v.z; po[off+S*256+8]=v.w;
                }
            }
        }
    }
}

inline void w12_dense(const __nv_bfloat16* q, const __nv_bfloat16* kc,
    const __nv_bfloat16* vc, float* po, float* pm, float* pl,
    const int* base, const uint64_t* mask, int M, cudaStream_t stream) {
    w12_dense_k<false><<<dim3(24,2,(M+15)/16),256,0,stream>>>(q,kc,vc,po,pm,pl,base,mask,M);
    w12_dense_k<true><<<dim3((M+30)/16,2,M),128,0,stream>>>(q,kc,vc,po,pm,pl,base,mask,M);
}

__global__ void __launch_bounds__(256, 2) w12_qsa_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    const int32_t* __restrict__ groups, const int32_t* __restrict__ counts,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl,
    const int32_t* __restrict__ base, const int32_t* __restrict__ depth,
    const uint64_t* __restrict__ ancestors, int max_ctx) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int S = W9_QSA_SPLITS;
    const int half_id = threadIdx.x >> 7;
    const int t = 2 * blockIdx.x + half_id, sp = blockIdx.y, kh = blockIdx.z;
    const int tid = threadIdx.x & 127, w = tid >> 5, lane = tid & 31;
    const int row = lane >> 2, pair = lane & 3, h = 8 * kh;
    const int pb = *base, dep = depth ? depth[t] : t;
    const int end = pb + dep + 1, complete = end & ~3;
    const int tail = sp == 0 ? (end & 3) : 0;
    const int n = counts[t], chunk = (n + S - 1) / S;
    const int start = sp * chunk, length = max(0, min(chunk, n - start));
    const int nt = (length + 3) >> 2;
    const int partner = t ^ 1;
    const int pn = counts[partner], pc = (pn + S - 1) / S;
    const int plen = max(0,min(pc,pn-sp*pc));
    const int pnt = (plen + 3) >> 2;
    const int pend = pb + depth[partner] + 1;
    const int tiles = max(nt + (tail!=0), pnt + (sp==0 && (pend&3)!=0));
    const int* selected = groups + t * 512;

    // Two query rows may select different groups. Reuse every committed
    // group common to both four-group tiles by aliasing the second row's
    // ldmatrix addresses. Each split retains its original order and path.
    __shared__ uint4 storage[2][2][16][32];
    __shared__ float4 sums[2][4][32];
    __shared__ int paths[2][32];
    auto& path = paths[half_id];
    auto& kv = storage[half_id];
    auto& partial = sums[half_id];
    if(tid <= t && ((ancestors[t] >> tid)&1ull))
        path[depth[tid]] = pb+tid;
    __syncthreads();
    const int r=tid>>3, col=tid&7;
    auto location = [&](int tile,int pos) {
        const int gi=tile*4+(pos>>2);
        int p=-1, source=half_id*16+pos;
        if(tile<nt && gi<length) {
            const int g=selected[start+gi];
            p=4*g+(pos&3);
            if(half_id && g*4+4<=pb) {
                const int *other=groups+partner*512+sp*pc;
                #pragma unroll
                for(int j=0;j<4;++j)
                    if(tile*4+j<plen && other[tile*4+j]==g)
                        source=4*j+(pos&3);
            }
        } else if(tile==nt && pos<tail) p=complete+pos;
        return make_int2(p>=pb?path[p-pb]:p, source);
    };
    auto stage=[&](int tile) {
        // 16 entries per warp, then broadcast to loader and matrix lanes.
        const int2 v=location(tile,lane&15);
        const int pos=__shfl_sync(FULL,v.x,r);
        const int source=__shfl_sync(FULL,v.y,r);
        const int vr=(lane&7)+8*(lane>>4);
        return make_int4(pos,source,v.y,__shfl_sync(FULL,v.y,vr));
    };
    auto issue = [&](int slot, const __nv_bfloat16* cache, int4 loc) {
        const int p=loc.x;
        const bool ok = p >= 0 && p < max_ctx;
        const uint4* src = reinterpret_cast<const uint4*>(cache) +
                           ((ok ? p : 0) * 2 + kh) * 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = i * 8 + col;
            if ((loc.y>>4)==half_id) eng_cp_async_cg_16(&kv[slot][r][c ^ (r & 7)], src + c, ok);
        }
        eng_cp_async_commit();
    };

    int4 loc=stage(0);
    if (tiles) {
        issue(0, kc, loc);
        issue(1, vc, loc);
    }
    uint2 qb[4];
    const auto* qp = reinterpret_cast<const uint32_t*>(q + (t * 16 + h + row) * 256 + w * 64);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        qb[i] = make_uint2(qp[i * 8 + pair], qp[i * 8 + pair + 4]);

    float m[2] = {-1.e30f, -1.e30f}, l[2] = {};
    float4 out[4] = {};
    #pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const bool next = tile + 1 < tiles;
        const int4 next_p = next ? stage(tile+1) : int4{};
        const int valid = tile < nt ? min(16,4*(length-tile*4)) : (tile==nt?tail:0);
        eng_cp_async_wait<1>();
        __syncthreads();
        float4 a = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kr = loc.z & 15, c = w * 8 + 2 * i + (lane >> 4);
            uint32_t b0, b1, b2, b3;
            eng_ldmatrix_x4(b0,b1,b2,b3, &storage[loc.z>>4][0][kr][c ^ (kr & 7)]);
            eng_mma_m16n8k16_f32_bf16(a.x,a.y,a.z,a.w,b0,b1,b2,b3,qb[i].x,qb[i].y);
        }
        partial[w][lane] = a;
        eng_cp_async_wait<0>();
        __syncthreads();  // K consumed, V and all four score fragments ready
        if (next) issue(0, kc, next_p);
        const float4 a0 = partial[0][lane], a1 = partial[1][lane];
        const float4 a2 = partial[2][lane], a3 = partial[3][lane];
        const float score[4] = {
            ((a0.x+a1.x)+(a2.x+a3.x)) * 0.0625f,
            ((a0.y+a1.y)+(a2.y+a3.y)) * 0.0625f,
            ((a0.z+a1.z)+(a2.z+a3.z)) * 0.0625f,
            ((a0.w+a1.w)+(a2.w+a3.w)) * 0.0625f
        };
        uint4 v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vr = loc.w & 15;
            const int c = w * 8 + 2 * i + ((lane >> 3) & 1);
            eng_ldmatrix_x4_trans(v[i].x,v[i].y,v[i].z,v[i].w, &storage[loc.w>>4][1][vr][c ^ (vr & 7)]);
        }
        __syncthreads();  // V and partial scratch can now be recycled
        if (next) issue(1, vc, next_p);
        loc=next_p;

        float p[4], alpha[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float mx = fmaxf(row < valid ? score[j] : -1.e30f,
                             row + 8 < valid ? score[j+2] : -1.e30f);
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, off));
            mx = fmaxf(mx, m[j]);
            alpha[j] = tile ? __expf(m[j] - mx) : 0.f;
            p[j]   = row < valid     ? __expf(score[j] - mx)   : 0.f;
            p[j+2] = row + 8 < valid ? __expf(score[j+2] - mx) : 0.f;
            float sum = p[j] + p[j+2];
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                sum += __shfl_xor_sync(FULL, sum, off);
            l[j] = fmaf(l[j], alpha[j], sum);
            m[j] = mx;
        }

        // Keep the running numerator out of the MMA accumulator. Expand P
        // into three BF16 terms and combine the tile with one FP32 FMA.
        uint32_t pt[3][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = p[j*2], y = p[j*2+1];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const auto b = __floats2bfloat162_rn(x,y);
                pt[u][j] = w4_pt(b, lane);
                const float2 f = __bfloat1622float2(b);
                x -= f.x;
                y -= f.y;
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 y = {};
            #pragma unroll
            for (int u = 2; u >= 0; --u)
                eng_mma_m16n8k16_f32_bf16(y.x,y.y,y.z,y.w,v[i].x,v[i].y,v[i].z,v[i].w,pt[u][0],pt[u][1]);
            out[i].x = fmaf(out[i].x, alpha[0], y.x);
            out[i].y = fmaf(out[i].y, alpha[1], y.y);
            out[i].z = fmaf(out[i].z, alpha[0], y.z);
            out[i].w = fmaf(out[i].w, alpha[1], y.w);
        }
    }
    const int ml = (t * 16 + h + 2 * pair) * S + sp;
    if (w == 0 && row == 0) {
        pm[ml] = m[0]; pm[ml+S] = m[1];
        pl[ml] = l[0]; pl[ml+S] = l[1];
    }
    float* dst = po + ml * 256 + w * 64 + row;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i*16]             = out[i].x;
        dst[i*16 + S*256]     = out[i].y;
        dst[i*16 + 8]         = out[i].z;
        dst[i*16 + S*256 + 8] = out[i].w;
    }
}
