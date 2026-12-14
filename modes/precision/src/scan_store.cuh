#pragma once
#include <cuda_bf16.h>
#include <cstdint>

// Candidate for section 2D of gdn_wy64_state_scan_v32_tc_k ONLY.
// The caller must guarantee exclusive ownership of the same 16 consecutive
// Out rows from production through consumption by each warp. See README.md.
namespace spk12 {
template<int Half, int Pitch>
__device__ __forceinline__ void store_scan_half(
    const float (&out)[64][Pitch], __nv_bfloat16* gdn_out, float* gdn_sum_sq,
    int tok_base, int live, int hv, int head, int v32) {
    static_assert(Half==0 || Half==1,"Half must be 0 or 1");
    static_assert(Pitch>=16,"Need 16 output columns");
    const int warp=int(threadIdx.x)>>5;
    const int lane=int(threadIdx.x)&31;
    const int d2=(lane&7)*2;
    const int t0=16*warp+(lane>>3);
    __syncwarp();
    if (gdn_sum_sq == nullptr) {
        #pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const int t = t0 + j;
            if (t < live) {
                const std::int64_t row = (std::int64_t(tok_base) + t) * hv + head;
                *reinterpret_cast<__nv_bfloat162*>(gdn_out + row * 128 + v32 * 32 + Half * 16 + d2) =
                    __floats2bfloat162_rn(out[t][d2], out[t][d2 + 1]);
            }
        }
        if constexpr (Half == 0) __syncwarp();
        else __syncthreads();
        return;
    }
    #pragma unroll
    for(int j=0;j<16;j+=4) {
        const int t=t0+j;
        const std::int64_t row=(std::int64_t(tok_base)+t)*hv+head;
        float sq_e=0.f, sq_o=0.f;
        if(t<live) {
            const __nv_bfloat162 bf2=__floats2bfloat162_rn(out[t][d2],out[t][d2+1]);
            *reinterpret_cast<__nv_bfloat162*>(gdn_out+row*128+v32*32+Half*16+d2)=bf2;
            const float2 f2=__bfloat1622float2(bf2);
            sq_e=f2.x*f2.x;
            sq_o=f2.y*f2.y;
        }
        // Reduce even & odd channels separately via offsets 4,2,1 then sum, preserving
        // exact IEEE-754 association of the original 16-lane XOR 8,4,2,1 tree!
        #pragma unroll
        for(int o=4;o>0;o>>=1) {
            sq_e+=__shfl_xor_sync(0xffffffffu,sq_e,o,8);
            sq_o+=__shfl_xor_sync(0xffffffffu,sq_o,o,8);
        }
        if(d2==0 && t<live) gdn_sum_sq[row*8+v32*2+Half]=sq_e+sq_o;
    }
    if constexpr (Half==0) __syncwarp(); // same warp reuses its Out rows
    else __syncthreads(); // all readers finish before s_VO.dH aliases Out
}
} // namespace spk12
