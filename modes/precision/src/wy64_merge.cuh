#pragma once
// Experimental, standalone, C++17 / CUDA. No engine dependencies.
// Only the four 16x16 diagonal inverses are supplied. See README.md for integration.
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#define SPK12_HD __host__ __device__ __forceinline__
#else
#define SPK12_HD inline
#endif

namespace spk12 {
#if defined(__CUDACC__)
__device__ __forceinline__ unsigned tfbits(float a) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}
#endif

// Finite, normal inputs for the CPU test. TF32 operand rounding only.
// This does not emulate Tensor Core internal accumulation or subnormal behavior.
inline float tfhost(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x1000u) & 0xffffe000u;
    std::memcpy(&f, &u, 4);
    return f;
}

// One warp owns a 16x8 rectangle. A is row-major, supply columns of B
// from row-major storage via the register mapping defined by PTX m16n8k8.
template<int K, bool Negative, int SA, int SB, int SC>
SPK12_HD void tile(float (*a)[SA], int ar, int ac,
                   float (*b)[SB], int br, int bc,
                   float (*c)[SC], int cr, int cc) {
#ifdef __CUDA_ARCH__
    const int lane = int(threadIdx.x) & 31;
    const int g = lane >> 2, h = lane & 3;
    float x=0, y=0, z=0, w=0;
    #pragma unroll
    for (int k=0; k<K; k+=8) {
        unsigned a0=tfbits(a[ar+g][ac+k+h]);
        unsigned a1=tfbits(a[ar+g+8][ac+k+h]);
        unsigned a2=tfbits(a[ar+g][ac+k+h+4]);
        unsigned a3=tfbits(a[ar+g+8][ac+k+h+4]);
        unsigned b0=tfbits(b[br+k+h][bc+g]);
        unsigned b1=tfbits(b[br+k+h+4][bc+g]);
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(x), "+f"(y), "+f"(z), "+f"(w)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    }
    c[cr+g][cc+2*h]     = Negative ? -x : x;
    c[cr+g][cc+2*h+1]   = Negative ? -y : y;
    c[cr+g+8][cc+2*h]   = Negative ? -z : z;
    c[cr+g+8][cc+2*h+1] = Negative ? -w : w;
#else
    for(int i=0;i<16;++i) for(int j=0;j<8;++j) {
        float sum=0;
        for(int k=0;k<K;++k)
            sum=std::fma(tfhost(a[ar+i][ac+k]),tfhost(b[br+k][bc+j]),sum);
        c[cr+i][cc+j]=Negative ? -sum : sum;
    }
#endif
}

// CUDA contract: 128x1x1 CTA. All threads enter, following a CTA barrier.
// t is in shared memory. Its four diagonal blocks are UNWEIGHTED
// inverses of unit lower triangles. Off-diagonal blocks contain the original
// strict lower entries. All unused upper entries are zero. r is separate shared
// scratch (4,608 bytes). The result is UNWEIGHTED. Multiply column j by beta[j]
// exactly once on the way to the existing T row amax and packing code.
template<int TRP>
SPK12_HD void merge_unweighted(float (&t)[64][TRP], float (&r)[32][36]) {
#ifdef __CUDA_ARCH__
    const int first=int(threadIdx.x)>>5, last=first+1;
#else
    const int first=0, last=4;
#endif
    for(int warp=first;warp<last;++warp) {
        const int p=(warp>>1)*32, j=(warp&1)*8;
        tile<16,true>(t,p+16,p, t,p,p+j, r,p/2,j);
    }
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
    for(int warp=first;warp<last;++warp) {
        const int p=(warp>>1)*32, j=(warp&1)*8;
        tile<16,false>(t,p+16,p+16, r,p/2,j, t,p+16,p+j);
    }
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
    for(int warp=first;warp<last;++warp) {
        const int j=warp*8;
        tile<32,true>(t,32,0, t,0,j, r,0,j);
        tile<32,true>(t,48,0, t,0,j, r,16,j);
    }
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
    for(int warp=first;warp<last;++warp) {
        const int j=warp*8;
        tile<32,false>(t,32,32, r,0,j, t,32,j);
        tile<32,false>(t,48,32, r,0,j, t,48,j);
    }
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
}
} // namespace spk12
#undef SPK12_HD
