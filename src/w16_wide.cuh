// SPDX-License-Identifier: Apache-2.0
#pragma once
// The original W14 header embeds w14_wide.cuh and the 40 trained coefficients.
// Use W11's identical Mix12 kernels with a separately validated LongCode hash.
#define W14_TREE_ONLY
#include "w14_hybrid_sam_tree.cuh"
#undef W14_TREE_ONLY
#include "w17_span.h"
#include <chrono>
#include <exception>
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
    bool wide;
    alignas(64) Beam beam;
    alignas(64) Packet out;
};

// The stream orders the mapped input, callback and mapped output. A failed
// callback leaves the valid original PCTree in place. Rethrow before commit.
__global__ void w16_install_tree_k(const Exchange* ex,
        int* draft, int* parent, int* depth, uint64_t* anc, int* snap, int* branch,
        float* reach, int* ids, double* probs, int* lens) {
    const int i=threadIdx.x;
    const auto& tree=ex->out;
    if (i>=tree.n) return;
    parent[i]=tree.par[i]; depth[i]=tree.depth[i]; anc[i]=tree.anc[i];
    snap[i]=tree.snap[i]; branch[i]=tree.branch[i]; reach[i]=tree.reach[i];
    if (i) {
        draft[i-1]=tree.tok[i];
        if (ids && probs && lens) {
            ids[(i-1)*32]=tree.tok[i]; probs[(i-1)*32]=1.; lens[i-1]=1;
        }
    }
}

struct Session {
    using Clock=std::chrono::steady_clock;
    Exchange *host=nullptr,*device=nullptr;
    bool sorted=false;
    bool recurrent=false;
    cudaEvent_t ready=nullptr;
    w14_api::Wide model;
    std::exception_ptr error;
    int width=0;
    long long calls=0, candidates=0, copies=0, with_copy=0, moves=0;
    double append_us=0, score_us=0;
    void init(bool wide, bool sort) {
        if (!wide && !sort) return;
        sorted=sort;
        void* p=nullptr;
        ENG_CUDA_CHECK(cudaHostAlloc(&p,sizeof(Exchange),cudaHostAllocMapped));
        host=new (p) Exchange{};
        ENG_CUDA_CHECK(cudaHostGetDevicePointer(&device,host,0));
        host->wide=wide;
        if (const char* opt=std::getenv("Q4_W16_INLINE"); opt && std::atoi(opt)==1)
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
        error=nullptr;
    }
    void check() const {
        if (error) std::rethrow_exception(error);
    }
    Packet propose() {
        const auto& b=host->beam;
        const auto& h=model.history.h;
        if (width<2 || width>cap || b.n!=(recurrent?w17span::Count:width) || b.root || b.par[0]!=-1 ||
            b.lp[0]!=0.f || b.dep[0] || h.empty() || b.tok[0]!=h.back())
            throw std::logic_error("invalid Wave 16 beam");
        for (int i=0;i<5;++i)
            if (b.hist[i]!=h[std::max(0,int(h.size())-5+i)])
                throw std::logic_error("stale Wave 16 beam history");
        w14_api::Wide::Tree tree;
        if (host->wide) {
            if (recurrent) {
                // Wave 25's D22 policy defers low-probability siblings, with
                // their descendants, before Wide L2 ranks the merged pool.
                // Read conditional probabilities before rank() changes them.
                auto& builder=model.builder;
                builder.pool(model.history,b,2);
                auto& v=builder.v;
                std::vector<unsigned char> defer(v.size());
                for (int j=1;j<int(v.size());++j) {
                    auto& x=v[j];
                    auto& p=v[x.par];
                    defer[j]=defer[x.par] || (p.top>=w17span::Tau && (!x.neural || x.q<p.top));
                }
                builder.rank(w14_api::Wide::weights);
                tree=builder.select(width,w17span::Depth,defer.data());
            } else tree=model.propose(b,width,2);
            candidates+=model.builder.v.size();
        } else {
            tree.par.assign(b.par,b.par+width);
            tree.tok.assign(b.tok,b.tok+width);
            for (int i=0;i<width;i++) tree.reach.push_back(std::exp(b.lp[i]));
            candidates+=width;
        }
        // Select first, then optionally reorder siblings by token ID only.
        // Remap every piece of row-addressed metadata in the same DFS.
        int first[cap],next[cap],slots=0;
        std::fill_n(first,cap,-1);
        for (int i=width-1;i>0;--i) {
            int p=tree.par[i];
            if (p<0 || p>=i) throw std::logic_error("invalid Wave 16 parent");
            int* link=first+p;
            while (sorted && *link>=0 && tree.tok[*link]<tree.tok[i]) link=next+*link;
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
            source[i]=host->wide ? v : old;
            if (host->wide && i) {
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
                if (host->wide) {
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
    static void CUDART_CB score(void* ptr) noexcept {
        auto& s=*static_cast<Session*>(ptr);
        const auto t=Clock::now();
        try { s.host->out=s.propose(); }
        catch (...) { s.host->out.n=0; s.error=std::current_exception(); }
        s.score_us+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    }
    void enqueue(cudaStream_t stream,const std::vector<int>& committed,int m,
                 int* draft,int* parent,int* depth,uint64_t* anc,int* snap,int* branch,
                 float* reach,int* ids,double* probs,int* lens) {
        const auto t=Clock::now();
        // The callback path allows early submission of the target graph. On
        // GB10 it can leave the GPU idle for hundreds of microseconds. A
        // narrower wait for only the completed beam lets the pinned IPC
        // thread rank it immediately without waiting on a callback worker.
        if (ready) ENG_CUDA_CHECK(cudaEventRecord(ready,stream));
        width=m;
        // Catch up even after a long bypass. Never append speculative IDs.
        if (host->wide) {
            for (size_t i=model.history.h.size();i<committed.size();++i) model.append(committed[i]);
        } else {
            model.history.h.assign(committed.end()-std::min<size_t>(5,committed.size()),committed.end());
        }
        append_us+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        if (ready) {
            ENG_CUDA_CHECK(cudaEventSynchronize(ready));
            score(this);
            check();
        } else {
            ENG_CUDA_CHECK(cudaLaunchHostFunc(stream,score,this));
        }
        w16_install_tree_k<<<1,32,0,stream>>>(device,draft,parent,depth,anc,snap,branch,reach,ids,probs,lens);
    }
    void report() const {
        std::fprintf(stderr,"[W16_WIDE] wide=%d sort=%d calls=%lld candidates=%lld copy_only=%lld "
                     "with_copy=%lld moved=%lld inline=%d append_us=%.4f score_us=%.4f\n",int(host->wide),int(sorted),
                     calls,candidates,copies,with_copy,moves,int(ready!=nullptr),calls?append_us/calls:0.,calls?score_us/calls:0.);
    }
};
} // namespace w16tree
