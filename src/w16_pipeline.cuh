// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include "w17_cs.h"
#include <cuda_runtime.h>
namespace q4_eng {
// The next anchor is the verified bonus. Only the IPC B=1 greedy path may
// consume this scratch, and only on an uninterrupted step of the same request.
__global__ void w16_prepare_k(const int* base, int committed, const int* vout,
                              int mask, int* dr_pos, int* ids) {
    if (!threadIdx.x) {
        *dr_pos=*base+committed;
        // A phase change can shorten the accepted prefix on the host.
        // Then the new anchor is the first uncommitted verified token.
        ids[0]=(committed<=vout[0]) ? vout[2+committed] : vout[1];
    } else if (threadIdx.x<24) ids[threadIdx.x]=mask;
}

namespace w16p {
using ns=unsigned long long;
enum Point { Post, Compact, State, Store, Ready, Before, Inputs, Body, BodyEnd,
             Head, Unary, Shortlist, Beam, Tree, Wide, Target, LM, Forward, Verify,
             Trace, Output, Markov, Count };
// Optional W18 per-layer end stamps. Aux runs concurrently with the main
// stream. Keep the original LM/target boundaries and the existing readback.
enum Stage { Ple, Hcin, Probe, InProj, Rec, OutProj, Hcmid, PreCut, Cut, Route,
             S1, S2, Shared, Hcout, AuxBegin, AuxEnd, Experts, Tiles, Bits, NStage };
struct Times { ns t[Count]; ns layer[40][NStage]; w17cs::Stats cs; ns ctx_begin; };
__global__ void w18_mark_k(ns* out) {
    ns now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *out=now;
}
__global__ void w18_route_k(ns* data,const int* active,const int* exps,const int* counts,
                           int k13,int k2,int m,int tile) {
    int n=*active, nt=0;
    for(int i=threadIdx.x;i<n;i+=32) nt+=(counts[exps[i]]+tile-1)/tile;
    int tiles=__reduce_add_sync(0xffffffffu,nt);
    if(!threadIdx.x) {
        data[Experts]=n; data[Tiles]=tiles; data[Bits]=100*m+10*k13+k2;
        ns now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        data[Route]=now;
    }
}
__global__ void w16_stamp_k(Times* data, int index) {
    ns now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    data->t[index]=now;
}
inline ns now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// A record is consumed only after the existing verifier readback wait.
// Post..Ready describe the previous iteration. Terminal commit is read at
// slot close, so no full-step synchronization is added by profiling.
struct Sample {
    ns begin=0, sam=0, sam_end=0, submit=0, submitted=0, wait=0, synced=0, finish=0;
    int graph=0;
    void print(const Times& data,int base,int m,bool tree,bool early,int slot,int accepted) const {
        if (data.cs.m) {
            const auto& a=data.cs;
            fprintf(stderr,"[W17_CS] base=%d m=%u graph=%d hot=%llu project=%llu screen=%llu refine=%llu survivors=%u\n",
                base,a.m,graph,a.hot-a.start,a.proj-a.hot,a.screen-a.proj,a.end-a.screen,a.refined);
        }
        if(data.layer[0][Hcout]) {
            fprintf(stderr,"[W18_LAYERS]");
            for(const auto& l:data.layer) for(ns x:l) fprintf(stderr," %llu",x);
            fprintf(stderr,"\n");
        }
        fprintf(stderr,"[W16_STEP] base=%d m=%d tree=%d early=%d slot=%d acc=%d graph=%d ctx_begin=%llu "
                "host=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu gpu=",
                base,m,int(tree),int(early),slot,accepted,graph,data.ctx_begin,
                begin,sam,sam_end,submit,submitted,wait,synced,finish);
        for(int i=0;i<Count;++i) fprintf(stderr,"%s%llu",i?",":"",data.t[i]);
        fprintf(stderr,"\n");
    }
};
} // namespace w16p
} // namespace q4_eng
