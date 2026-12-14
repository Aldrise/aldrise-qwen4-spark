#pragma once
// Include after q4_qtip_kernels.cuh.
namespace q4_eng {

// Wave 8 E's keep-out setting selects output formats, not layer IDs. This
// separate precision experiment uses the resident QKVZ and OUT copies only
// for GDN blocks in the first and last two transformer layers.
inline bool w8c_ko_fp8(bool enabled, int layer, bool direct, DenseMode mode,
                        int tp_size, const TargetLayerWeights& ly) {
    return enabled && !direct && tp_size == 1 && mode == DenseMode::FP8 &&
           !ly.is_full_attn && (layer < 2 || layer >= Q4Plan::NUM_LAYERS - 2) &&
           ly.gdn_w_qkvz_fp8 && ly.gdn_w_out_fp8 && ly.has_gdn_qkvz_qtip();
}

// One 128-thread CTA handles one BA column. Each warp evaluates two
// of the original eight warp reductions, preserving every BF16 FMA and
// the final FP32 addition tree of bf16_gemm_k2048_smalln_splitk2_k.
template<int MT>
__device__ __forceinline__ void w8c_ba_column(
    const __nv_bfloat16* x, const __nv_bfloat16* w, float* y,
    int M, float* sums) {
    const int tid = threadIdx.x, wid = tid / 32, lane = tid % 32;
    const int n = blockIdx.x;
    const uint4* ww = reinterpret_cast<const uint4*>(w) + n*256;
    uint4 v[2] = {ww[tid], ww[tid + 128]};
    ENG_PDL_WAIT();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&v[h]);
        const float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        const float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        #pragma unroll 2
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(x)[m*256 + h*128 + tid];
            const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 a = __bfloat1622float2(xb[0]), b = __bfloat1622float2(xb[1]);
            const float2 c = __bfloat1622float2(xb[2]), d = __bfloat1622float2(xb[3]);
            float s = fmaf(a.x, w0.x, fmaf(a.y, w0.y,
                      fmaf(b.x, w1.x, fmaf(b.y, w1.y,
                      fmaf(c.x, w2.x, fmaf(c.y, w2.y,
                      fmaf(d.x, w3.x, d.y * w3.y)))))));
            const float f = eng_warp_sum(s);
            if (!lane) sums[(4*h + wid)*MT + m] = f;
        }
    }
    __syncthreads();
    if (tid < M) {
        const float* p = sums + tid;
        float a = (p[0*MT] + p[1*MT]) + (p[2*MT] + p[3*MT]);
        float b = (p[4*MT] + p[5*MT]) + (p[6*MT] + p[7*MT]);
        y[tid*64 + n] = a + b;
    }
}

// Grid = 64 BA columns followed by N/32 QKVZ tiles. The single-stream
// launch removes both cross-stream dependencies. The QTIP path uses K=2048,
// reuses X shared memory for the split-K epilogue, and uses the same
// warp order as dense_qtip_tc_k<7,MT>. No repacked weights are needed.
template<int MT>
__global__ void __launch_bounds__(128, 5)
w8c_gdn_in_k(
    const __half2* __restrict__ xh, const float* __restrict__ xs,
    const uint4* __restrict__ wq, const __half* __restrict__ rs,
    const uint32_t* __restrict__ lut, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wba,
    float* __restrict__ ba, int M, int N) {
    static_assert(MT == 16 || MT == 24);
    constexpr int NG = MT/8;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 weights[4][28];
    __shared__ alignas(16) __half2 tile[4][MT][16];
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
                y[m*N + col] = __float2bfloat16_rn(sum * __half2float(rs[col]) * xs[m]);
            }
        }
        if (g+1 < NG) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}

static inline void w8c_launch_gdn_in(
    const __half2* xh, const float* xs, const uint4* wq, const __half* rs,
    const uint32_t* lut, __nv_bfloat16* y, const __nv_bfloat16* x,
    const __nv_bfloat16* wba, float* ba, int M, int N, cudaStream_t stream) {
    auto kernel = M <= 16 ? w8c_gdn_in_k<16> : w8c_gdn_in_k<24>;
    eng_launch_pdl(dim3(64 + N/32), 128, 0, stream, kernel,
                   xh, xs, wq, rs, lut, y, x, wba, ba, M, N);
}
} // namespace q4_eng
