// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace q4_eng {

// TP1 linear verify, exact Top-8. One CTA owns all 512 FP32 SwiGLU
// outputs of a routed slot. Replace the 32 S1 atomic-max updates and
// 16 independent S2 Hadamards with one reduction and one Hadamard.
// Preserve the *linear* order: add/subtract the two halves before the
// warp shuffles. The small-tree pre-rotation uses the opposite order.
template<bool TREE_ORDER = false, bool PACK = false>
__global__ void __launch_bounds__(256,4) w18_moe_had_k(
    const float* __restrict__ in, __half2* __restrict__ out, float* __restrict__ amax) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = row * 512 + warp * 64;
    float a = in[base + lane], b = in[base + 32 + lane];
    float m = fmaxf(fabsf(a),fabsf(b));
    #pragma unroll
    for (int k = 16; k; k >>= 1)
        m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,k));
    __shared__ float peak[8];
    if (!lane) peak[warp] = m;
    __syncthreads();
    // Broadcast the same max and reciprocal within each warp. Do not
    // overwrite peak[] as another warp may still be reading.
    m = peak[lane & 7];
    #pragma unroll
    for (int k = 4; k; k >>= 1)
        m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,k));
    if (!threadIdx.x) amax[row] = m;
    const float inv = 1.f / fmaxf(m * (1.f / 256.f),1e-6f);
    if constexpr (TREE_ORDER) {
        #pragma unroll
        for (int k=1; k<32; k<<=1) {
            const float x=__shfl_xor_sync(0xffffffffu,a,k);
            const float y=__shfl_xor_sync(0xffffffffu,b,k);
            a = (lane & k) ? x-a : a+x;
            b = (lane & k) ? y-b : b+y;
        }
        const float sum=(a+b)*.125f, diff=(a-b)*.125f;
        a=sum;
        b=diff;
    } else qtip_had64_warp(a,b,lane);
    a *= inv;
    b *= inv;
    const float ap = __shfl_xor_sync(0xffffffffu,a,1);
    const float bp = __shfl_xor_sync(0xffffffffu,b,1);
    if (!(lane & 1)) {
        const int col=lane/2;
        const int pos=base/2 + (PACK ? (col&3)*4 + (col>>2) : col);
        out[pos] = __floats2half2_rn(a,ap);
        out[pos+16] = __floats2half2_rn(b,bp);
    }
}

// TP1 pre-packed W2. Tile width equals the original arithmetic path.
// Each warp computes 32 output channels. For each routed row and K32
// stripe, lane 4*r+c gets the consecutive MMA B words 0,4,8,12 + c in
// one vector. No activation shared staging, ldmatrix, or K-loop CTA
// barriers. The 4 KB scratch switches from packed W2 to scatter data.
template<int Tag, int G>
__global__ void __launch_bounds__(128, G >= 3 ? 4 : (Tag == 8 ? 5 : 6)) w18_moe_s2_k(
    const __half2* __restrict__ input, const float* __restrict__ amax,
    const uint4* __restrict__ weights, const __half* __restrict__ scales,
    const uint32_t* __restrict__ lut256, const int* __restrict__ exps,
    const int* __restrict__ offsets, const int* __restrict__ active,
    const int* __restrict__ counts, const int* __restrict__ tokens,
    const int* __restrict__ slots, const float* __restrict__ probs,
    __nv_bfloat16* __restrict__ y, bool partition=false) {
    static_assert(Tag >= 5 && Tag <= 8);
    static_assert(G >= 1 && G <= 4);
    constexpr int M = G * 8;
    const int group = blockIdx.y;
    if (group >= *active) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int h = blockIdx.x * 4 + warp;
    const int e = exps[group], off = offsets[group], cnt = counts[e];
    if (partition && ((G==1)!=(cnt<=8))) return;
    const float rs = __half2float(scales[e * 2048 + h * 32 + lane]);
    __shared__ alignas(16) uint32_t lut[512];
    __shared__ uint4 buf[4][64];
    __shared__ int dst[M];
    __shared__ float wt[M], sc[M];
    w4_lut<128>(lut,lut256);
    uint4* work = buf[warp];
    // Descriptor offset applies to packed weights only. Keep the original
    // expert ID for scales, top-8 assignment records and the output scatter.
    per_expert_qtip::dispatch<Tag>(weights, e, 4096, [&](auto width, const uint4* expert) {
    constexpr int B = decltype(width)::value, V = 4*B;
    const uint4* w = expert + h * (16 * V);
    for (int i = 0; i < cnt; i += M) {
        const int n = min(M,cnt-i), b = off+i;
        const bool reuse = i+M < cnt;
        uint4 pref{};
        if (lane < V)
            pref = reuse ? eng_ld_ca_u4(w+lane) : eng_ld_cs_u4(w+lane);
        if (tid < n) {
            dst[tid] = (tokens[b+tid]*8 + slots[b+tid])*2048;
            wt[tid] = probs[b+tid];
            sc[tid] = fmaxf(amax[b+tid]*(1.f/256.f),1e-6f);
        }
        __syncthreads();
        float acc[2][G][4]{};
        // Incomplete eight-row tiles duplicate a valid B row only in
        // padding columns. No output from those columns is scattered.
        const uint4* x = reinterpret_cast<const uint4*>(input) + b*64 + c;
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            if (lane < V) work[lane] = pref;
            if (j != 15 && lane < V) {
                const uint4* p = w + (j+1)*V + lane;
                pref = reuse ? eng_ld_ca_u4(p) : eng_ld_cs_u4(p);
            }
            uint4 a[G];
            #pragma unroll
            for (int g = 0; g < G; ++g)
                if (!g || n > g*8)
                    a[g] = x[min(n-1,g*8+r)*64 + j*4];
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    uint32_t a0,a1,a2,a3;
                    w4_frag<B>(a0,a1,a2,a3,reinterpret_cast<const uint32_t*>(work)
                               + (k*2+side)*V,lut,lane);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) if (!g || n > g*8) {
                        float* z = acc[side][g];
                        eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],
                            a0,a1,a2,a3,k ? a[g].z : a[g].x,k ? a[g].w : a[g].y);
                    }
                }
            }
            __syncwarp();
        }
        float* transpose = reinterpret_cast<float*>(work);
        #pragma unroll
        for (int g = 0; g < G; ++g) if (!g || n > g*8) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int loc = c*64 + r + side*16;
                transpose[loc]      = acc[side][g][0];
                transpose[loc + 32] = acc[side][g][1];
                transpose[loc +  8] = acc[side][g][2];
                transpose[loc + 40] = acc[side][g][3];
            }
            __syncwarp();
            for (int t = 0; t < min(8,n-g*8); ++t) {
                const int idx = g*8+t;
                const float value = transpose[t*32+lane] * wt[idx] * rs * sc[idx];
                y[dst[idx] + h*32 + lane] = __float2bfloat16_rn(value);
            }
            __syncwarp();
        }
        if (i+M < cnt) __syncthreads();
    }
    });
}

// The W2 scratch is idle before the S1 epilogue. Pack HC outputs in
// K32 MMA-B order there and gather one dispatch record per active
// expert in the same launch. The original input stays untouched for
// the asynchronous shared expert. The metadata takes <= 8*M*16 bytes
// after M*4096 bytes of activations, well within MP*8192 scratch.
__global__ void w18_moe_routes_k(const __half2* __restrict__ x,
        __half2* __restrict__ packed, int4* __restrict__ meta, int max_e,
        const int* __restrict__ active, const int* __restrict__ exps,
        const int* __restrict__ offsets, const int* __restrict__ counts) {
    const int idx = blockIdx.x*256 + threadIdx.x;
    const int tr = (idx&~15) + ((idx&3)<<2) + ((idx>>2)&3);
    packed[tr] = x[idx];
    if (idx < max_e) {
        int4 entry{};
        if (idx < *active) {
            const int e = exps[idx];
            entry = make_int4(e,offsets[idx],counts[e],0);
        }
        meta[idx] = entry;
    }
}

// Original four-way K split, complete MMA even for singleton experts.
// The exact grouped FP32 epilogue remains ordered across all four warps.
template<int Tag, int G>
__global__ void __launch_bounds__(128, G >= 3 ? 4 : (Tag == 8 ? 5 : 6)) w18_moe_s1_k(
        const __half2* __restrict__ input, const float* __restrict__ xscale,
        const uint4* __restrict__ weights, const __half* __restrict__ scales,
        const uint32_t* __restrict__ lut256, const int4* __restrict__ meta,
        const int* __restrict__ tokens, float* __restrict__ y, bool partition=false) {
    static_assert(Tag >= 5 && Tag <= 8);
    static_assert(G >= 1 && G <= 4);
    constexpr int M=8*G;
    const int4 task=meta[blockIdx.y];
    const int off=task.y, cnt=task.z;
    if (!cnt || (partition && ((G==1)!=(cnt<=8)))) return;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int r=lane>>2, c=lane&3, col=tid&15, row=tid>>4;
    const int panel=task.x*32 + blockIdx.x;
    const float rs0=__half2float(scales[32*panel+col]);
    const float rs1=__half2float(scales[32*panel+col+16]);
    __shared__ alignas(16) uint32_t lut[512];
    __shared__ uint4 buf[4][64];
    __shared__ int tok[M];
    w4_lut<128>(lut,lut256);
    uint4* work=buf[warp];
    // Descriptor offset applies to packed weights only. Keep the original
    // expert ID for scales, top-8 assignment records and the output scatter.
    per_expert_qtip::dispatch<Tag>(weights, task.x, 8192, [&](auto width, const uint4* expert) {
    constexpr int B = decltype(width)::value, V = 4*B;
    const uint4* w = expert + (blockIdx.x*4 + warp) * (16 * V);
    for (int i=0;i<cnt;i+=M) {
        const int n=min(M,cnt-i), b=off+i;
        const bool reuse=i+M<cnt;
        uint4 pref{};
        if (lane<V) pref=reuse ? eng_ld_ca_u4(w+lane) : eng_ld_cs_u4(w+lane);
        if (tid<n) tok[tid]=tokens[b+tid];
        __syncthreads();
        const uint4* x=reinterpret_cast<const uint4*>(input)+warp*64+c;
        int base[G];
        #pragma unroll
        for (int g=0;g<G;++g) base[g]=tok[min(n-1,g*8+r)]*256;
        float acc[2][G][4]{};
        #pragma unroll 1
        for (int j=0;j<16;++j) {
            if (lane<V) work[lane]=pref;
            if (j!=15 && lane<V) {
                const uint4* p=w+(j+1)*V+lane;
                pref=reuse ? eng_ld_ca_u4(p) : eng_ld_cs_u4(p);
            }
            uint4 a[G];
            #pragma unroll
            for (int g=0;g<G;++g) if (!g || n>g*8) a[g]=x[base[g]+j*4];
            __syncwarp();
            #pragma unroll
            for (int k=0;k<2;++k) {
                #pragma unroll
                for (int side=0;side<2;++side) {
                    uint32_t a0,a1,a2,a3;
                    w4_frag<B>(a0,a1,a2,a3,reinterpret_cast<const uint32_t*>(work)
                               +(k*2+side)*V,lut,lane);
                    #pragma unroll
                    for (int g=0;g<G;++g) if (!g || n>g*8) {
                        float* z=acc[side][g];
                        eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],
                            a0,a1,a2,a3,k ? a[g].z : a[g].x,k ? a[g].w : a[g].y);
                    }
                }
            }
            __syncwarp();
        }
        float* red=reinterpret_cast<float*>(buf);
        #pragma unroll
        for (int g=0;g<G;++g) if (!g || n>g*8) {
            if (g) __syncthreads();
            #pragma unroll
            for (int side=0;side<2;++side) {
                const int loc=warp*256+c*64+r+side*16;
                red[loc]    =acc[side][g][0];
                red[loc+32] =acc[side][g][1];
                red[loc+ 8] =acc[side][g][2];
                red[loc+40] =acc[side][g][3];
            }
            __syncthreads();
            const int idx=g*8+row;
            if (idx<n) {
                const int p=row*32+col, q=p+16;
                const float sc=xscale[tok[idx]];
                const float gate=(red[p]+red[p+256]+red[p+512]+red[p+768])*rs0*sc;
                const float up=(red[q]+red[q+256]+red[q+512]+red[q+768])*rs1*sc;
                y[(b+idx)*512 + blockIdx.x*16 + col]=eng_silu(gate)*up;
            }
        }
        if (i+M<cnt) __syncthreads();
    }
    });
}

// Linear shared expert. Use exactly the W12 down projection's four
// split-K partitions and scalar combine order. Warp w owns the two
// 64-wide stripes w and w+4, each in ascending k16 order. The one-time
// Hadamard runs on the shared stream, after W12 S1 and before the join.
template<int B>
__global__ void __launch_bounds__(128,6) w18_shared_s2_k(
        const __half2* __restrict__ input, const float* __restrict__ amax,
        const uint4* __restrict__ weights, const __half* __restrict__ scales,
        const uint32_t* __restrict__ lut256, const float* __restrict__ gate,
        const int* __restrict__ ids, const __nv_bfloat16* __restrict__ slots,
        __nv_bfloat16* __restrict__ y) {
    static_assert(B==6 || B==7);
    constexpr int V=4*B;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, c=lane&3, r=lane>>2;
    const int m0=blockIdx.y*16, h=blockIdx.x*32+lane;
    const float rs=__half2float(scales[h]);
    const uint4* w=weights + blockIdx.x*16*V;
    const uint4* x=reinterpret_cast<const uint4*>(input)+(m0+r)*64+c;
    __shared__ alignas(16) uint32_t lut[512];
    __shared__ uint4 buf[4][64];
    w4_lut<128>(lut,lut256);
    uint4* work=buf[warp];
    __syncthreads();
    float acc[2][2][4]{};
    #pragma unroll 1
    for (int j=0;j<4;++j) {
        const int stripe=(j>>1)*8 + warp*2 + (j&1);
        if (lane<V) work[lane]=eng_ld_ca_u4(w+stripe*V+lane);
        const uint4 a[2]={x[stripe*4],x[8*64+stripe*4]};
        __syncwarp();
        #pragma unroll
        for (int k=0;k<2;++k) {
            #pragma unroll
            for (int side=0;side<2;++side) {
                uint32_t a0,a1,a2,a3;
                w4_frag<B>(a0,a1,a2,a3,reinterpret_cast<const uint32_t*>(work)
                           +(k*2+side)*V,lut,lane);
                #pragma unroll
                for (int g=0;g<2;++g) {
                    float* z=acc[side][g];
                    eng_mma_m16n8k16_f32_f16(z[0],z[1],z[2],z[3],
                        a0,a1,a2,a3,k ? a[g].z : a[g].x,k ? a[g].w : a[g].y);
                }
            }
        }
        __syncwarp();
    }
    float* red=reinterpret_cast<float*>(buf);
    #pragma unroll
    for (int g=0;g<2;++g) {
        if (g) __syncthreads();
        #pragma unroll
        for (int side=0;side<2;++side) {
            const int loc=warp*256+c*64+r+side*16;
            red[loc]    =acc[side][g][0];
            red[loc+32] =acc[side][g][1];
            red[loc+ 8] =acc[side][g][2];
            red[loc+40] =acc[side][g][3];
        }
        __syncthreads();
        #pragma unroll
        for (int row=warp;row<8;row+=4) {
            const int m=m0+8*g+row, p=row*32+lane;
            const float scale=fmaxf(amax[m]*(1.f/256.f),1e-6f);
            const float shared=(red[p]+red[p+256]+red[p+512]+red[p+768])*rs*scale*gate[m];
            float z[8];
            #pragma unroll
            for (int i=0;i<8;++i) {
                const int n=m*8+i;
                z[i]=ids[n]>=0 ? __bfloat162float(slots[n*2048+h]) : 0.f;
            }
            const float sum=((z[0]+z[1])+(z[2]+z[3]))+((z[4]+z[5])+(z[6]+z[7]));
            y[m*2048+h]=__float2bfloat16_rn(sum+shared);
        }
    }
}

} // namespace q4_eng
