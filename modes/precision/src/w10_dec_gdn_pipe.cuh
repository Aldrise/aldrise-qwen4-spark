#pragma once
#include "q4_v58_fp8_kernels.cuh"
namespace q4_eng {
template <int M_TILES>
__global__ void __launch_bounds__(128, 3)
w10_gdn_w8_k(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, 4096]
    const int8_t* __restrict__ W_i8,          // [N, 4096]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 128] (1 BF16 scale per 32 weights)
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N]
    int M, int N
) {
    const int n_blk16 = blockIdx.x;
    const int tid     = threadIdx.x;
    const int kwid    = tid >> 5;
    const int lane    = tid & 31;

    constexpr int K = 4096;
    constexpr int K_U2 = K >> 3;      // 512 uint2s (8 int8s each) per row
    constexpr int K_U4 = K >> 3;      // 512 uint4s (8 bf16s each) per X row
    constexpr int KB_PER_W = 16;      // 64 64-elem steps / 4 warps = 16 steps/warp
    const int kb_s = kwid * KB_PER_W;
    const int kb_e = kb_s + KB_PER_W;

    const int lr4   = lane >> 3;
    const int lc8   = lane & 7;
    const int sub_s = lc8 >> 1;
    const int wc    = lc8 & 1;
    const int g_sub = lc8 >> 2;       // 0 for cols 0..31, 1 for cols 32..63
    const int row_base = n_blk16 * 16;
    const uint2* W_base = reinterpret_cast<const uint2*>(W_i8 + static_cast<int64_t>(row_base) * K);
    const __nv_bfloat16* S_base = W_sc + static_cast<int64_t>(row_base) * 128;

    uint2 q0 = W_base[static_cast<int64_t>(0  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q1 = W_base[static_cast<int64_t>(4  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q2 = W_base[static_cast<int64_t>(8  + lr4) * K_U2 + kb_s * 8 + lc8];
    uint2 q3 = W_base[static_cast<int64_t>(12 + lr4) * K_U2 + kb_s * 8 + lc8];
    float sc0 = __bfloat162float(S_base[(0  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc1 = __bfloat162float(S_base[(4  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc2 = __bfloat162float(S_base[(8  + lr4) * 128 + kb_s * 2 + g_sub]);
    float sc3 = __bfloat162float(S_base[(12 + lr4) * 128 + kb_s * 2 + g_sub]);

    constexpr int M_CAP = M_TILES * 8;
    __shared__ alignas(16) union {
        uint4 W[4][4][16][2];
        float red[4][8][16];
    } s_u;
    __shared__ alignas(16) uint4 s_X[2][4][4][M_CAP][2];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) & 1) ^ ((ld_r >> 2) & 1);
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) ^ ((xb_r >> 2) & 1);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_bf16);

    ENG_PDL_WAIT();
    // Stage X[kb+1] before unpacking W[kb]. Each warp uses a private
    // ping-pong pair. Zero-fill padded rows without a global access.
    auto issue=[&](int kb) {
        #pragma unroll
        for(int g=0;g<M_TILES*2;++g) {
            int m=g*4+lr4;
            auto* dest=&s_X[kb&1][kwid][sub_s][m][wc^(g&1)];
            eng_cp_async_cg_16(dest,X_u4+(m<M?m:0)*K_U4+kb*8+lc8,m<M);
        }
        eng_cp_async_commit();
    };
    issue(kb_s);

    #pragma unroll 1
    for (int kb = kb_s; kb < kb_e; ++kb) {
        if(kb+1<kb_e) issue(kb+1);
        s_u.W[kwid][sub_s][0  + lr4][wc]     = q4_dequant_w8_u2_to_bf16_u4(q0, sc0);
        s_u.W[kwid][sub_s][4  + lr4][wc ^ 1] = q4_dequant_w8_u2_to_bf16_u4(q1, sc1);
        s_u.W[kwid][sub_s][8  + lr4][wc]     = q4_dequant_w8_u2_to_bf16_u4(q2, sc2);
        s_u.W[kwid][sub_s][12 + lr4][wc ^ 1] = q4_dequant_w8_u2_to_bf16_u4(q3, sc3);

        if (kb + 1 < kb_e) {
            const int off1 = (kb + 1) * 8 + lc8;
            const int goff1 = (kb + 1) * 2 + g_sub;
            q0 = W_base[static_cast<int64_t>(0  + lr4) * K_U2 + off1];
            q1 = W_base[static_cast<int64_t>(4  + lr4) * K_U2 + off1];
            q2 = W_base[static_cast<int64_t>(8  + lr4) * K_U2 + off1];
            q3 = W_base[static_cast<int64_t>(12 + lr4) * K_U2 + off1];
            sc0 = __bfloat162float(S_base[(0  + lr4) * 128 + goff1]);
            sc1 = __bfloat162float(S_base[(4  + lr4) * 128 + goff1]);
            sc2 = __bfloat162float(S_base[(8  + lr4) * 128 + goff1]);
            sc3 = __bfloat162float(S_base[(12 + lr4) * 128 + goff1]);
        }
        if(kb+1<kb_e) eng_cp_async_wait<1>();
        else eng_cp_async_wait<0>();
        __syncwarp();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3, b0, b1;
            eng_ldmatrix_x4(a0, a1, a2, a3, &s_u.W[kwid][s][ld_r][ld_c]);
            eng_ldmatrix_x2(b0, b1, &s_X[kb&1][kwid][s][xb_r][xb_c]);
            eng_mma_m16n8k16_f32_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) {
                eng_ldmatrix_x2(b0, b1, &s_X[kb&1][kwid][s][8 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 3) {
                eng_ldmatrix_x2(b0, b1, &s_X[kb&1][kwid][s][16 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (M_TILES >= 4) {
                eng_ldmatrix_x2(b0, b1, &s_X[kb&1][kwid][s][24 + xb_r][xb_c]);
                eng_mma_m16n8k16_f32_bf16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }
    ENG_PDL_TRIGGER();

    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_tile = [&](int m_base, int m_cnt, float r0, float r1, float r2, float r3) {
        __syncthreads();
        float* my_r = &s_u.red[kwid][0][0];
        my_r[(t4 * 2 + 0) * 16 + gid]     = r0; my_r[(t4 * 2 + 1) * 16 + gid]     = r1;
        my_r[(t4 * 2 + 0) * 16 + gid + 8] = r2; my_r[(t4 * 2 + 1) * 16 + gid + 8] = r3;
        __syncthreads();
        if (lane < 16 && (row_base + lane) < N) {
            for (int ml = kwid; ml < m_cnt; ml += 4) {
                const int m = m_base + ml;
                const float tot = (s_u.red[0][ml][lane] + s_u.red[1][ml][lane]) +
                                  (s_u.red[2][ml][lane] + s_u.red[3][ml][lane]);
                Y_bf16[static_cast<int64_t>(m) * N + row_base + lane] = __float2bfloat16_rn(tot);
            }
        }
    };
    flush_tile(0, min(8, M), c0, c1, c2, c3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_tile(8, min(8, M - 8), d0, d1, d2, d3);
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) flush_tile(16, min(8, M - 16), e0, e1, e2, e3);
    }
    if constexpr (M_TILES >= 4) {
        if (M > 24) flush_tile(24, min(8, M - 24), f0, f1, f2, f3);
    }
}


static inline void w10_w8_launch(const __nv_bfloat16* x,const int8_t* w,
    const __nv_bfloat16* scale,__nv_bfloat16* y,int M,cudaStream_t st) {
    auto f=M<=8?w10_gdn_w8_k<1>:(M<=16?w10_gdn_w8_k<2>:M<=24?w10_gdn_w8_k<3>:w10_gdn_w8_k<4>);
    eng_launch_pdl(dim3(128),128,0,st,f,x,w,scale,y,M,2048);
}
} // namespace q4_eng
