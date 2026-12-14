// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "q4_weight_loader.h"
#define W14_TREE_ONLY
#include "w14_hybrid_sam_tree.cuh"
#undef W14_TREE_ONLY

namespace w17span {
// The W16 host-only adapter uses these legacy constants when replaying
// a Wave 17 pool. The live dual-pool path has its own Wave 28 ABI.
constexpr int Depth=22, Count=5+4*Depth;
constexpr float Tau=.90f;
struct Roots {
    int token[4];
    float prior[4];
    int length[2], match[2], literal[2][16];
};
struct TreeOutput {
    int *draft,*parent,*depth;
    uint64_t *anc;
    int *snap,*branch;
    float *reach;
    int *ids;
    double *probs;
    int *lens;
};
struct State;
struct Live {
    State* state=nullptr;
    Roots* roots=nullptr;
    float* side=nullptr;
    int *rank=nullptr,*primary=nullptr; // protected DFS prefix, including the anchor
    void init(const char* path);
    void history(const int* committed, int n, cudaStream_t);
    void bind(const q4_eng::DrafterModelWeights&,const __nv_bfloat16* embedding,cudaStream_t);
    void launch(const q4_eng::DrafterModelWeights&, const __nv_bfloat16* z, const int* hist,
                const int* sub,const float* base,const float* hp,const float* q34,const float* q56,
                const void* slots,int m,int depth,TreeOutput,cudaStream_t,bool profile);
    void observe(bool profile);
    void reset();
    void report(long long expected) const;
    void destroy();
};
} // namespace w17span
