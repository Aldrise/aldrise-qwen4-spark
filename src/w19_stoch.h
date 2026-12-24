// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace w19st {
using BF = __nv_bfloat16;
struct State;
// Single in-flight TP1 request. The bank and buffers live across requests.
struct Head {
    void save_rows(const BF* x, int m, int request, int base, cudaStream_t stream);
    State* state=nullptr;
    int k=0;
    void init(const BF* weights,const uint4* q,const uint16_t* scales,float ws,
              const BF* u,const BF* c,bool audit,cudaStream_t stream);
    void begin(int top_k,cudaStream_t stream);
    void project(const BF* x,int m,cudaStream_t stream);
    void pack_top32(uint64_t* out,int m,cudaStream_t stream);
    void propose16(const int* ids,const double* probs,const int* lens,int* drafts,
                   int* parent,int* depth,uint64_t* mask,int* fork_slot,int* branch,float* reach,
                   uint64_t seed,uint64_t draw,cudaStream_t stream);
    void sample_full(const float* logits,int top_k,double t,double p,float penalty,
                     const uint8_t* seen,uint64_t seed,uint64_t draw,int* token,cudaStream_t stream,
                     float rep_penalty=1.0f);
    void sample(double t,double p,uint64_t seed,uint64_t draw,int* token,cudaStream_t stream);
    void verify(int m,const int* drafts,const int* parent,double t,double p,
                const uint64_t* seed,const uint64_t* draw,int* packet,int* path,cudaStream_t stream,bool leviathan=false);
    void report(cudaStream_t stream);
    void destroy();
};
} // w19st
