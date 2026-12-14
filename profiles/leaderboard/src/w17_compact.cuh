// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w17_probe.cuh"

namespace w17 {
using bf = __nv_bfloat16;
struct Rows {
    Decision keep;
    int ids[32], depth[32], fork[32], branch[32];
    uint64_t ancestors[32];
};

// A DFS subsequence has src[j] >= j. Only one thread owns each column,
// including all its reads and writes, so ascending in-place moves are safe.
// Copy complete rows of the *actual* Top-8 IDs, weights and shared gate.
__global__ void w17_compact_k(Rows* out, int n, const int* original_ids,
        bf* h, bf* x, bf* inj, __half2* had, float* sc, float* gate,
        int* ids, float* weights) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto& d=out->keep;
    if(i<1536) {
        const int col=i<1024?i:i%256;
        const int width=i<1024?1024:256;
        uint4* p=i<1024?reinterpret_cast<uint4*>(h):
                 i<1280?reinterpret_cast<uint4*>(x):reinterpret_cast<uint4*>(had);
        #pragma unroll 1
        for(int j=1;j<n;++j) {
            int src=d.prev[j];
            if(src!=j) p[width*j+col]=p[width*src+col];
        }
        return;
    }
    const int t=i-1536;
    if(t<8) {
        for(int j=1;j<n;++j) {
            int src=d.prev[j];
            ids[j*8+t]=ids[src*8+t];
            weights[j*8+t]=weights[src*8+t];
        }
    }
    if(t==0) {
        for(int j=1;j<n;++j) {
            const int src=d.prev[j];
            reinterpret_cast<uint2*>(inj)[j]=reinterpret_cast<uint2*>(inj)[src];
            sc[j]=sc[src]; gate[j]=gate[src];
        }
        int slots=0;
        for(int j=0;j<n;++j) {
            int p=d.parent[j],children=0;
            for(int r=j+1;r<n;++r) children+=d.parent[r]==j;
            out->ids[j]=original_ids[d.row[j]];
            out->depth[j]=j?out->depth[p]+1:0;
            out->ancestors[j]=(1ull<<j)|(j?out->ancestors[p]:0ull);
            out->branch[j]=j && (out->branch[p] || p!=j-1);
            out->fork[j]=children>=2?slots++:-1;
        }
    }
}

// At cut 13 the first five GDN and first attention layers still have
// original-width stashes. Six further GDN and two attention layers have
// K1-width stashes. Collapse both directly to K2. Preserve the opposite
// parity and the prefix before *pos. Later layers and all five draft taps
// write in final DFS order, as do the verifier and lazy commit path.
struct Stash {
    bf *conv, *ple, *index;
    void *key, *val;
    float *k, *vt, *decay;
    int *tokens;
    const int* pos;
    const q4_eng::PendingGdnCommit* pending;
    int max_ctx;
    int kv_columns=64; // uint4 per TP1 token, FP8 uses 32 and BF16 uses 64
};

__device__ __forceinline__ void move_column(uint4* p,int width,int col,
                                             const int* map,int n) {
    #pragma unroll 1
    for(int j=1;j<n;++j) {
        const int src=map[j];
        if(src!=j) p[j*width+col]=p[src*width+col];
    }
}

__global__ void w17_stash_k(Stash s,const Decision* d,int n) {
    constexpr int stride=q4_eng::ENG_MAX_SPEC_M;
    const int t=threadIdx.x, l=blockIdx.y, i=blockIdx.x*128+t;
    if(l<11) {
        const int base=(l+30*s.pending->parity)*stride;
        const int* map=l<5?d->row:d->prev;
        if(i<1024) move_column(reinterpret_cast<uint4*>(s.conv)+base*1024,1024,i,map,n);
        else if(i<1536) move_column(reinterpret_cast<uint4*>(s.k)+base*512,512,i-1024,map,n);
        else if(i<2560) move_column(reinterpret_cast<uint4*>(s.vt)+base*1024,1024,i-1536,map,n);
        else if(i<2568) move_column(reinterpret_cast<uint4*>(s.decay)+base*8,8,i-2560,map,n);
    } else if(l==11) {
        if(i<1024) move_column(reinterpret_cast<uint4*>(s.ple),1024,i,d->row,n);
        if(i==0) for(int j=1;j<n;++j) s.tokens[j]=s.tokens[d->row[j]];
    } else if(i<144) {
        const int a=l-12;
        const int* map=a==0?d->row:d->prev;
        if(i<128) {
            if(i%64>=s.kv_columns) return;
            const int64_t base=(int64_t(a)*s.max_ctx+*s.pos)*s.kv_columns;
            move_column(reinterpret_cast<uint4*>(i<64?s.key:s.val)+base,s.kv_columns,i%64,map,n);
        } else move_column(reinterpret_cast<uint4*>(s.index)+a*stride*16,16,i-128,map,n);
    }
}

struct Counts {
    unsigned long long sum[40], all[40];
    int steps, total;
};

// One warp checks each live row has exactly eight distinct, valid IDs.
// Cross-check the bucket count against an independent bitmap on audit runs.
// The stream serializes successive updates. No per-layer host synchronization.
__global__ void w17_count_k(Counts* stat,const int* count,const int* ids,
        int layer,int m,int expected,bool measured,bool audit) {
    const int t=threadIdx.x;
    const int u=*count;
    if(audit && measured) {
        unsigned bits[8]={};
        int valid=0;
        if(t<m) {
            #pragma unroll
            for(int i=0;i<8;++i) {
                unsigned id=ids[t*8+i];
                #pragma unroll
                for(int b=0;b<8;++b) bits[b]|=(id>>5)==unsigned(b)?1u<<(id&31):0u;
            }
            #pragma unroll
            for(int b=0;b<8;++b) valid+=__popc(bits[b]);
        }
        int seen=0;
        #pragma unroll
        for(int b=0;b<8;++b) seen+=__popc(__reduce_or_sync(0xffffffffu,bits[b]));
        const int full=__popc(__ballot_sync(0xffffffffu,valid==8));
        if(full!=expected || seen!=u || (valid!=0 && valid!=8)) asm volatile("trap;");
    }
    if(!t) {
        stat->all[layer]+=u;
        if(!layer) ++stat->total;
        if(measured) {
            stat->sum[layer]+=u;
            if(!layer) ++stat->steps;
        }
    }
}
} // namespace w17
