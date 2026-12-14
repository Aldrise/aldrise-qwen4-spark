// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace w17cs {
using BF=__nv_bfloat16;
using Pack=unsigned long long;
constexpr int V=248320,H=32768,C=V-H,D=2048,R=64,Max=192;
struct Stats { Pack start,hot,proj,screen,end; unsigned m,refined; };
struct State;
struct Head {
    State* p=nullptr;
    void init(const char* path,const BF* w);
    void run(const BF* x,Pack* out,int m,cudaStream_t stream,Stats* stats);
    void destroy();
};
}
