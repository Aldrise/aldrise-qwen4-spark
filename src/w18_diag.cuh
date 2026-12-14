// SPDX-License-Identifier: Apache-2.0
#pragma once
// Diagnostic only. One warp per row, ordered, position-dependent fingerprint.
// Compare only stages writing the same physical representation on both paths.
__global__ void w18_fingerprint_k(const void* ptr,int words,int layer,int stage,
                                  const int* pos,int m,int tree,int stride) {
    unsigned h=2166136261u;
    for(int j=threadIdx.x;j<words;j+=32)
        h=(h^reinterpret_cast<const unsigned*>(ptr)[j+stride*blockIdx.x])*16777619u;
    for(int i=16;i;i/=2) h=(h*16777619u)^__shfl_down_sync(0xffffffffu,h,i);
    if(!threadIdx.x) printf("[W18_HASH] pos=%d tree=%d m=%d layer=%d stage=%d hash=%08x row=%d\n",*pos,tree,m,layer,stage,h,blockIdx.x);
}
