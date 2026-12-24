// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w81_full_sampling.h"
#include "stoch_tree_verify_0tv.cuh"
#include <cstdint>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>

namespace w81_full {
constexpr int Vocab=248320;
constexpr int Tiles=(Vocab+Tile-1)/Tile;
struct Row {
    float logits[Vocab], sorted[Vocab];
    int ids[Vocab], order[Vocab];
    double cdf[Vocab], sums[Tiles];
    int invalid;
};

static __global__ void prepare(Row* w,const float* logits,float penalty,const uint8_t* seen,float rep_penalty=1.0f) {
    const int i=blockIdx.x*Tile+threadIdx.x;
    if(i>=Vocab) return;
    float z=logits[i];
    if(seen && seen[i]) {
        if(rep_penalty!=1.0f && rep_penalty>0.0f) {
            z=(z>0.0f) ? (z/rep_penalty) : (z*rep_penalty);
        }
        if(penalty!=0.0f) z=__fsub_rn(z,penalty);
    }
    if(!isfinite(z)) atomicExch(&w->invalid,1);
    w->logits[i]=z;
    w->ids[i]=i;
}

// The worklist follows the sorted scores. Masking the unused tail before
// the FP64 prefix sum restricts top-p normalization to the requested top-k.
static __global__ void weights(Row* w,int n,double temp) {
    __shared__ double s[Tile];
    const int l=threadIdx.x,i=blockIdx.x*Tile+l;
    s[l]=i<n ? exp((double(w->sorted[i])-double(w->sorted[0]))/temp) : 0.;
    __syncthreads();
    if(!l) w->sums[blockIdx.x]=scan_tile(s,Tile);
    __syncthreads();
    if(i<n) w->cdf[i]=s[l];
}

static __global__ void finish(Row* w,int n,double p,uint64_t seed,uint64_t draw,int* token) {
    __shared__ double s[Tiles];
    for(int i=threadIdx.x;i<(n+Tile-1)/Tile;i+=Tile) s[i]=w->sums[i];
    __syncthreads();
    if(threadIdx.x) return;
    const double u=aldrise_stoch::detail::uniform(seed,draw,0,2,0);
    const int rank=pick(s,w->cdf,n,p,u);
    *token=(!w->invalid && unsigned(rank)<unsigned(n)) ? w->order[rank] : -1;
}

// This workspace is shared across serial calls on the engine stream, outside
// graph capture. Only requests using the fallback allocate it.
struct Sampler {
    Row* row=nullptr;
    void* workspace=nullptr;
    size_t bytes=0;
    cudaError_t sort(cudaStream_t stream) {
        // CUB's stable descending sort preserves ascending ID for score ties.
        size_t size=bytes;
        const auto result=cub::DeviceRadixSort::SortPairsDescending(workspace,size,row->logits,
            row->sorted,row->ids,row->order,Vocab,0,32,stream);
        if(!workspace) bytes=size;
        return result;
    }
    cudaError_t reserve(cudaStream_t stream) {
        if(workspace) return cudaSuccess;
        if(!row) {
            auto err=cudaMalloc(&row,sizeof(Row));
            if(err!=cudaSuccess) return err;
        }
        auto err=sort(stream); // null workspace queries temporary storage
        if(err!=cudaSuccess) return err;
        return cudaMalloc(&workspace,bytes);
    }
    void release() {
        if(workspace) cudaFree(workspace);
        if(row) cudaFree(row);
        row=nullptr; workspace=nullptr; bytes=0;
    }
};
} // namespace w81_full
