#pragma once
#include "wave9_lm.cuh"
#include "w11_dec_probe.cuh"

namespace w11 {
using bf = __nv_bfloat16;
using packed = unsigned long long;

// Only the row-independent final head is allowed to change width. Keep the
// full hidden tensor and original indices live for commit and DSpark taps.
struct Head {
    bf x[12][2048];
    packed winners[12];
    int ids[12], parent[12], orig[12];
};

__global__ void w11_lm_gather_k(Head* h, const bf* x, const int* ids,
                               const int* parent, const uint32_t* keep) {
    const unsigned row=blockIdx.x;
    const unsigned mask=*keep;
    if (!(mask & (1u<<row))) return;
    const int j=__popc(mask & ((1u<<row)-1u)), t=threadIdx.x;
    reinterpret_cast<uint4*>(h->x[j])[t]=reinterpret_cast<const uint4*>(x+2048*row)[t];
    if (t==0) {
        const int p=parent[row];
        h->orig[j]=row;
        h->ids[j]=ids[row];
        h->parent[j]=row ? __popc(mask & ((1u<<p)-1u)) : -1;
    }
}

__global__ void w11_lm_scatter_k(const Head* h, packed* best, int k) {
    const int i=threadIdx.x;
    if (i<k) best[h->orig[i]]=h->winners[i];
}

// Optional diagnostic. Capture distinct routed outputs for every layer of
// a complete, uncommitted reference forward. The compare kernel is in the
// masked forward. Report mismatch counts in 16-byte words, never a tolerance.
struct Audit {
    bf slots[40][32][8][2048];
    bf x[32][2048];
    int before[40], after[40];
    unsigned diffs[41];
};
__global__ void w11_compare_k(const uint4* a,const uint4* b,const uint32_t* keep,
                             unsigned* diff,int width) {
    const int m=blockIdx.x;
    if (!(*keep & (1u<<m))) return;
    unsigned changed=0;
    for (int j=threadIdx.x;j<width;j+=blockDim.x) {
        uint4 x=a[m*width+j],y=b[m*width+j];
        changed+=((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w))!=0;
    }
    if (changed) atomicAdd(diff,changed);
}
} // namespace w11
