// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include "q4_moe_layout.h"
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace qbr2 {
constexpr int H = 2048, I = 512, E = 256, R = 16;
constexpr unsigned ALL = 0xffffffffu;
constexpr size_t bytes(int n, int k) {
    return size_t(n) * k / 4 + 4 * n + 2 * k + 4 * R;
}
constexpr size_t STRIDE = bytes(2*I,H) + bytes(H,I);
static_assert(STRIDE == 803968 && STRIDE * 80 < size_t(21) * 3 * I * H,
              "expected less than 2.1 bits per routed weight");

// wave < 0 emits both eight-column planes in one pass. The first plane
// is also the validity mask used by the stock shared-expert combine.
// Rank tie-breaks are by ascending expert ID.
template<int TopK>
__global__ void route(const float* router, int* ids, float* weights, float* gate, int wave,
                      const int* src_row = nullptr, bool last_only = false) {
    static_assert(TopK == 8 || TopK == 12 || TopK == 16);
    int m = blockIdx.x, lane = threadIdx.x;
    const int columns = wave < 0 ? ((TopK+7)/8)*8 : 8;
    const int dst = ((lane/8)*gridDim.x + m)*8 + lane%8;
    if (last_only && m+1 < gridDim.x) {
        if (lane == 0) gate[m] = 0.f;
        if (lane < columns) { ids[dst] = -1; weights[dst] = 0.f; }
        return;
    }
    router += (src_row ? src_row[m] : m)*272;
    if (lane == 0) gate[m] = 1.f/(1.f+expf(-router[256]));
    float x[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = router[lane+32*j];
    float sum8 = 0.f, maxval = 0.f, mine = 0.f;
    int chosen = 0;
    for (int rank = 0; rank < TopK; ++rank) {
        float v = -CUDART_INF_F;
        int idx = E;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (x[j] > v) { v = x[j]; idx = lane+32*j; }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float alt = __shfl_xor_sync(ALL, v, d);
            int k = __shfl_xor_sync(ALL, idx, d);
            if (alt > v || (alt == v && k < idx)) { v = alt; idx = k; }
        }
        // Even a failed/non-finite router must never index expert E.
        // Keep the non-finite probability observable in the output.
        if (idx == E) idx = 0;
        if (rank == 0) maxval = v;
        float p = expf(v-maxval);
        if (rank < 8) sum8 += p;
        if (rank == lane + (wave < 0 ? 0 : 8*wave)) { mine = p; chosen = idx; }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (idx == lane+32*j) x[j] = -CUDART_INF_F;
    }
    if (lane < columns) {
        // Top-12 pads the second plane with four invalid entries. The
        // bucket builders skip these, so no dummy expert is evaluated.
        const bool valid = lane + (wave<0 ? 0 : wave*8) < TopK;
        ids[dst] = valid ? chosen : -1;
        weights[dst] = valid ? mine/sum8 : 0.f;  // Eq. 4 as defined by q4_core_kernels
    }
}

// moe_build_buckets_dyn_k treats each plane as a separate set of M rows.
// S1 needs the physical activation row. Both S2 paths address tok*8+slt,
// so transfer the plane offset from tok to slt without changing the address.
// The active expert list and offsets stay valid after this permutation.
__global__ void remap_buckets(int rows, int* toks, int* slots, float* amax, int entries = -1) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < (entries < 0 ? rows*16 : entries)) {
        remap(rows,toks[i],slots[i]);
        // In MXF4 prefill this storage holds W7 expert offsets instead.
        if (amax) amax[i] = 0.f;
    }
}

// Preserve the eight-slot shared-expert ABI. Pair ranks 0..K-9 with
// ranks 8..K-1. Do not read unwritten slots in the K=12 layout.
__global__ void fold_expanded(__nv_bfloat16* slots, int rows, int k) {
    const int slot = blockIdx.x/8, part = blockIdx.x%8;
    if (slot%8 >= k-8) return;
    const size_t i = size_t(slot)*2048 + part*256 + threadIdx.x;
    slots[i] = __float2bfloat16_rn(float(slots[i]) + float(slots[i+size_t(rows)*8*2048]));
}

__global__ void fold(__nv_bfloat16* slots, const __nv_bfloat16* first) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    slots[i] = __float2bfloat16_rn(__bfloat162float(slots[i]) + __bfloat162float(first[i]));
}

template<int N, int K>
struct View {
    const uint32_t* code;
    const __half* scale;
    const uint16_t *left, *right;
    const float* coeff;

    __device__ explicit View(const uint8_t* base) {
        code = reinterpret_cast<const uint32_t*>(base);
        scale = reinterpret_cast<const __half*>(code + N*K/16);
        left = reinterpret_cast<const uint16_t*>(scale + N);
        right = left + N;
        coeff = reinterpret_cast<const float*>(right + K);
    }
};

__device__ __forceinline__ float reduce(float sum) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(ALL, sum, i);
    return sum;
}

template<int K, class T>
__global__ void had(const T* x, float* y) {
    int lane = threadIdx.x & 31;
    int off = blockIdx.y*K + (blockIdx.x*4 + (threadIdx.x >> 5))*64 + lane;
    float a = float(x[off]), b = float(x[off+32]);
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        float u = __shfl_xor_sync(ALL,a,d);
        float v = __shfl_xor_sync(ALL,b,d);
        a = (lane & d) ? u-a : a+u;
        b = (lane & d) ? v-b : b+v;
    }
    y[off] = (a+b)*0.125f;
    y[off+32] = (a-b)*0.125f;
}

// One contraction per routed slot and rank. Compute V^T x once per slot,
// then apply the packed row signs U while reducing the trellis dot.
template<int N, int K, bool First>
__global__ void contract(const uint8_t* layer, const int* ids, const float* x, float* vx) {
    int s = blockIdx.y, lane = threadIdx.x & 31;
    int rank = blockIdx.x*4 + (threadIdx.x >> 5);
    View<N,K> w(layer + STRIDE*ids[s]);
    x += (First ? s/8 : s) * K;
    float z = 0.f;
    #pragma unroll 4
    for (int j = lane; j < K; j += 32)
        z += ((w.right[j] >> rank) & 1) ? x[j] : -x[j];
    z = reduce(z);
    if (!lane) vx[s*R+rank] = z*w.coeff[rank];
}

struct Pair {
    float a, b;
};

// Adjacent token rows frequently select the same expert at different ranks.
// Reuse the decoded symbol immediately, without storing a dequantized matrix.
template<bool Dual, int N, int K>
__device__ __forceinline__ Pair dot(const View<N,K>& w, int row,
                                   const float* x, const float* vx,
                                   const float* x2, const float* vx2) {
    static_assert(K % 512 == 0);
    int lane = threadIdx.x & 31;
    float a = 0, b = 0;
    #pragma unroll 1
    for (int j = lane; j < K/16; j += 32) {
        uint32_t q = w.code[row*(K/16)+j];
        float prev = -.15625f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float mag = (q & 2) ? 1.53125f : .46875f;
            float val = ((q & 1) ? mag : -mag) + prev;
            const int off = (j/32)*512 + i*32 + lane;
            a = fmaf(val, x[off], a);
            if constexpr (Dual) b = fmaf(val, x2[off], b);
            prev = (q & 1) ? .15625f : -.15625f;
            q >>= 2;
        }
    }
    const float scale = __half2float(w.scale[row]);
    a *= scale;
    if constexpr (Dual) b *= scale;
    if (lane < R) {
        bool pos = (w.left[row] >> lane) & 1;
        a += pos ? vx[lane] : -vx[lane];
        if constexpr (Dual) b += pos ? vx2[lane] : -vx2[lane];
    }
    return {reduce(a), Dual ? reduce(b) : 0.f};
}

template<bool Dual, int Hidden, int Inter, bool First>
__device__ __forceinline__ void calculate(const uint8_t* layer, int id, const float* weights,
                             const float* x, const float* vx, float* mid, __nv_bfloat16* slots,
                             int s, int t) {
    constexpr int N = First ? 2*Inter : Hidden, K = First ? Hidden : Inter;
    int r = blockIdx.x*4 + (threadIdx.x >> 5);
    View<N,K> w(layer + STRIDE*id);
    auto x1 = x + (First ? s/8 : s)*K;
    auto x2 = x + (First ? t/8 : t)*K;
    Pair z = dot<Dual>(w,r,x1,vx+s*R,x2,vx+t*R);
    if constexpr (First) {
        Pair u = dot<Dual>(w,r+Inter,x1,vx+s*R,x2,vx+t*R);
        if ((threadIdx.x & 31) == 0) {
            mid[s*Inter+r] = z.a*u.a/(1.f+expf(-z.a));
            if constexpr (Dual) mid[t*Inter+r] = z.b*u.b/(1.f+expf(-z.b));
        }
    } else if ((threadIdx.x & 31) == 0) {
        slots[s*Hidden+r] = __float2bfloat16_rn(z.a*weights[s]);
        if constexpr (Dual) slots[t*Hidden+r] = __float2bfloat16_rn(z.b*weights[t]);
    }
}

template<int Hidden, int Inter, bool First>
__global__ void project(const uint8_t* layer, const int* ids, const float* weights,
                        const float* x, const float* vx, float* mid, __nv_bfloat16* slots) {
    const int s = blockIdx.y, lane = threadIdx.x & 31;
    const int sibling = (s & ~7) ^ 8;
    const int id = ids[s];
    if (sibling < gridDim.y) {
        // Only pair unique IDs. Also safe for synthetic fixtures with duplicates.
        const unsigned matches = __ballot_sync(ALL, lane < 16 && ids[(s & ~15) + lane] == id);
        const unsigned lo = matches & 255u, hi = matches >> 8;
        if (__popc(lo) == 1 && __popc(hi) == 1) {
            if (!(s & 8))
                calculate<true,Hidden,Inter,First>(layer,id,weights,x,vx,mid,slots,s,sibling+__ffs(hi)-1);
            return;
        }
    }
    calculate<false,Hidden,Inter,First>(layer,id,weights,x,vx,mid,slots,s,0);
}

struct Workspace {
    std::string file;
    bool top16 = false, force_waves = false;
    uint8_t* data = nullptr;
    float *rot = nullptr, *vx = nullptr;
    __nv_bfloat16* saved = nullptr;

    bool enabled() const { return top16 || !file.empty(); }
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace() {
        if (saved) cudaFree(saved);
        if (vx) cudaFree(vx);
        if (rot) cudaFree(rot);
        if (data) cudaFree(data);
    }
    // No allocation, synchronization, or file I/O during graph capture.
    bool init(int layers, int max_rows) {
        if (top16 && cudaMalloc(&saved, size_t(max_rows)*8*H*sizeof(*saved)) != cudaSuccess)
            return false;
        if (file.empty()) return true;
        const size_t total = size_t(layers)*E*STRIDE;
        std::ifstream f(file, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streamoff(32+total)) return false;
        f.seekg(0);
        uint32_t head[8]{};
        if (!f.read(reinterpret_cast<char*>(head),32) ||
            std::memcmp(head, "Q4QBR2\0", 8) || head[2] != 1 || head[3] != uint32_t(layers)
            || head[4] != E || head[5] != H || head[6] != I || head[7] != R) return false;
        if (cudaMalloc(&data,total) != cudaSuccess ||
            cudaMalloc(&rot,size_t(max_rows)*8*I*sizeof(float)) != cudaSuccess ||
            cudaMalloc(&vx,size_t(max_rows)*8*R*sizeof(float)) != cudaSuccess) return false;
        std::vector<char> buf(STRIDE*16);
        for (size_t i = 0; i < total; i += buf.size()) {
            if (!f.read(buf.data(),buf.size()) ||
                cudaMemcpy(data+i,buf.data(),buf.size(),cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
        }
        return true;
    }
    void run(int layer, int m, const __nv_bfloat16* x, int* ids, float* w,
             float* mid, __nv_bfloat16* slots, cudaStream_t stream) const {
        auto p = data + size_t(layer)*E*STRIDE;
        had<H><<<dim3(H/256,m),128,0,stream>>>(x,rot);
        contract<2*I,H,true><<<dim3(R/4,m*8),128,0,stream>>>(p,ids,rot,vx);
        project<H,I,true><<<dim3(I/4,m*8),128,0,stream>>>(p,ids,w,rot,vx,mid,slots);
        p += bytes(2*I,H);
        had<I><<<dim3(I/256,m*8),128,0,stream>>>(mid,rot);
        contract<H,I,false><<<dim3(R/4,m*8),128,0,stream>>>(p,ids,rot,vx);
        project<H,I,false><<<dim3(H/4,m*8),128,0,stream>>>(p,ids,w,rot,vx,mid,slots);
    }
};
} // namespace qbr2
