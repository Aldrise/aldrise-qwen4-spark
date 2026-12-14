// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide, order 2. Score only the final neural tree produced by the active
// drafter. The prefill prompt and generated IDs are never shared across requests.
#include "w14_hybrid_sam_tree.cuh"
#include <chrono>
#include <new>

namespace w16tree {
using Beam=w14_api::Wide::Beam;
constexpr int cap=32;
struct Packet {
    int32_t tok[cap], par[cap], depth[cap], snap[cap], branch[cap];
    // Immutable proposal features in original DFS order through both cuts.
    // rank[i] is the full Wide reach rank, breaking ties by builder index.
    int32_t rank[cap];
    float side[cap][8];
    uint64_t anc[cap];
    float reach[cap];
    int n;
};
struct Exchange {
    alignas(64) Beam beam;
    alignas(64) Packet out;
};

// The neural kernels expose rounded cumulative reach in DFS order. Accept
// both neural implementations and deduplicate padded leaves in the builder.
__global__ void w16_read_tree_k(Exchange* ex, int m, const int* tokens,
                                 const int* parent, const float* reach) {
    const int i=threadIdx.x;
    if (i>=m) return;
    auto& beam=ex->beam;
    beam.par[i]=parent[i];
    beam.tok[i]=tokens[i];
    beam.lp[i]=i ? logf(fmaxf(1.e-30f,fminf(1.f,reach[i]))) : 0.f;
}

__global__ void w16_install_tree_k(const Exchange* ex,
        int* draft, int* parent, int* depth, uint64_t* anc, int* snap, int* branch,
        float* reach, int* tokens) {
    const int i=threadIdx.x;
    const auto& tree=ex->out;
    if (i>=tree.n) return;
    parent[i]=tree.par[i]; depth[i]=tree.depth[i]; anc[i]=tree.anc[i];
    snap[i]=tree.snap[i]; branch[i]=tree.branch[i]; reach[i]=tree.reach[i];
    tokens[i]=tree.tok[i];
    if (i) draft[i-1]=tree.tok[i];
}

struct Session {
    using Clock=std::chrono::steady_clock;
    Exchange *host=nullptr,*device=nullptr;
    size_t history_start=0;
    cudaEvent_t ready=nullptr;
    w14_api::Wide model;
    int width=0;
    long long calls=0, candidates=0, copies=0, with_copy=0, moves=0;
    double append_us=0, score_us=0;
    void init() {
        void* p=nullptr;
        ENG_CUDA_CHECK(cudaHostAlloc(&p,sizeof(Exchange),cudaHostAllocMapped));
        host=new (p) Exchange{};
        ENG_CUDA_CHECK(cudaHostGetDevicePointer(&device,host,0));
        ENG_CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    void destroy() {
        if (ready) cudaEventDestroy(ready);
        ready=nullptr;
        if (host) cudaFreeHost(host);
        host=device=nullptr;
    }
    void reset() {
        model=w14_api::Wide{};
        calls=candidates=copies=with_copy=moves=0;
        append_us=score_us=0.;
        history_start=0;
    }
    Packet propose() {
        auto& b=host->beam;
        const auto& h=model.history.h;
        if (width<2 || width>cap || h.empty() || b.tok[0]!=h.back())
            throw std::logic_error("invalid Wide beam or stale anchor");
        b.n=width;
        b.root=0;
        b.par[0]=-1;
        b.dep[0]=0;
        for (int j=1;j<width;++j) {
            const int p=b.par[j];
            if (unsigned(p)>=unsigned(j)) throw std::logic_error("invalid neural parent");
            b.dep[j]=b.dep[p]+1;
            b.lp[j]=std::min(b.lp[j],b.lp[p]);
            // W9 pads empty leaves with -1. Never pass that to embedding lookup.
            if (unsigned(b.tok[j])>=q4_eng::Q4Plan::VOCAB_SIZE) {
                b.tok[j]=h[h.size()-1-(size_t(j)%h.size())];
                b.lp[j]=-70.f;
            }
        }
        auto& builder=model.builder;
        builder.pool(model.history,b,2);
        // After duplicate removal a padded beam can be underfull. Append
        // very-low-priority continuations from the committed history only.
        while (builder.v.size()<size_t(width))
            builder.add(int(builder.v.size())-1,h.back());
        builder.rank(model.weights);
        auto tree=builder.select(width);
        candidates+=builder.v.size();
        // Remap every row-addressed field in the same DFS.
        int first[cap],next[cap],slots=0;
        std::fill_n(first,cap,-1);
        for (int i=width-1;i>0;--i) {
            int p=tree.par[i];
            if (p<0 || p>=i) throw std::logic_error("invalid Wave 16 parent");
            int* link=first+p;
            next[i]=*link;
            *link=i;
        }
        Packet out{};
        int source[cap], order[cap];
        bool literal=false;
        auto visit=[&](auto&& self,int old,int p,int v)->void {
            int i=out.n++;
            if (unsigned(tree.tok[old])>=unsigned(q4_eng::Q4Plan::VOCAB_SIZE) ||
                !(tree.reach[old]>0.f && tree.reach[old]<=(i?out.reach[p]:1.f)))
                throw std::logic_error("invalid Wave 16 tree");
            moves+=old!=i;
            out.par[i]=p; out.tok[i]=tree.tok[old]; out.reach[i]=tree.reach[old];
            order[i]=i;
            source[i]=v;
            if (i) {
                const auto& x=model.builder.v[v];
                const auto& a=model.builder.v[x.par];
                // Same eight inputs as the Wave 16 MIX2 fitting adapter.
                const float z[8]={x.neural, x.neural ? x.lp-a.lp : 0.f, a.entropy, a.top,
                    x.L/8.f, std::log1p(float(x.age))/5.f, std::log1p(x.votes), x.offset/8.f};
                std::copy_n(z,8,out.side[i]);
            }
            out.depth[i]=i ? out.depth[p]+1 : 0;
            out.anc[i]=(i ? out.anc[p] : 0ull) | (1ull<<i);
            out.branch[i]=i && (out.branch[p] || p!=i-1);
            out.snap[i]=first[old]>=0 && next[first[old]]>=0 ? slots++ : -1;
            for (int c=first[old];c>=0;c=next[c]) {
                int j=0;
                {
                    const auto& a=model.builder.v;
                    j=a[v].first;
                    while (j>=0 && a[j].tok!=tree.tok[c]) j=a[j].next;
                    if (j<0) throw std::logic_error("missing Wave 16 edge");
                    copies+=!a[j].neural;
                    literal|=!a[j].neural;
                }
                self(self,c,i,j);
            }
        };
        visit(visit,0,-1,0);
        if (out.n!=width || slots>q4_eng::ENG_MAX_TREE_FORK_SLOTS)
            throw std::logic_error("Wave 16 fork overflow");
        std::sort(order,order+width,[&](int i,int j) {
            return out.reach[i]!=out.reach[j] ? out.reach[i]>out.reach[j] : source[i]<source[j];
        });
        for (int j=0;j<width;++j) out.rank[order[j]]=j;
        ++calls;
        with_copy+=literal;
        return out;
    }
    void enqueue(cudaStream_t stream,const std::vector<int>& committed,int m,
                 int* draft,int* parent,int* depth,uint64_t* anc,int* snap,int* branch,
                 float* reach,int* tokens) {
        const auto t=Clock::now();
        w16_read_tree_k<<<1,32,0,stream>>>(device,m,tokens,parent,reach);
        ENG_CUDA_CHECK(cudaEventRecord(ready,stream));
        width=m;
        // Bound work on million-token histories. The regular online Dual-SAM
        // still handles long copies from the full prompt. New requests reset
        // the entire index, even when the slot resumes after a packed step.
        if (committed.size()>history_start+16384 ||
            committed.size()<history_start+model.history.h.size()) {
            model=w14_api::Wide{};
            history_start=committed.size()-std::min<size_t>(8192,committed.size());
        }
        for (size_t i=history_start+model.history.h.size();i<committed.size();++i)
            model.append(committed[i]);
        append_us+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        ENG_CUDA_CHECK(cudaEventSynchronize(ready));
        const auto start=Clock::now();
        host->out=propose();
        score_us+=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        w16_install_tree_k<<<1,32,0,stream>>>(device,draft,parent,depth,anc,snap,branch,reach,tokens);
    }
    void report() const {
        if(calls) std::fprintf(stderr,"[W16_WIDE] order=2 calls=%lld candidates=%lld copy_only=%lld "
                     "with_copy=%lld moved=%lld append_us=%.4f score_us=%.4f\n",
                     calls,candidates,copies,with_copy,moves,append_us/calls,score_us/calls);
    }
};
} // namespace w16tree
