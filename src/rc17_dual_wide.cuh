// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rc16_spancast.cuh"
#include "rc18_selector.cuh"
#include "w16_wide.cuh"
#include "w28/wide_fast.hpp"

namespace rc17dual {
// The two pools are independent below the shared W9 roots. Merge and rank
// the full offers before either physical cut. No candidate bypasses target
// verification. The single-stream execution path owns one staging buffer.
struct Session : w16tree::Session {
    w16wide::SAM sam;
    spancast_dual::FrontierRanker ranker;
    size_t begin=0;
    long long dual_calls=0, pure_selected=0, recurrent_selected=0, shared_selected=0;
    void reset() {
        w16tree::Session::reset();
        sam=w16wide::SAM{};
        begin=0;
        dual_calls=pure_selected=recurrent_selected=shared_selected=0;
    }

    w16tree::Packet rank(const rc16span::Pools& data,int m) {
        const auto& b=data.pure;
        const auto& r=data.out;
        if(b.n!=121 || b.root!=sam.h.back() || b.tok[0]!=b.root || b.par[0]!=-1)
            throw std::logic_error("invalid dual-pool W9 anchor");
        for(int j=0;j<4;++j)
            if(b.tok[j+1]!=r.token[0][j])
                throw std::logic_error("dual-pool root mismatch");
        // Both native and recurrent parent indices are consumed by the
        // host ranker. Check them before dereferencing the returned data.
        for(int j=1;j<b.n;++j) {
            int p=b.par[j];
            if(unsigned(p)>=unsigned(j) || b.dep[j]!=b.dep[p]+1 ||
               unsigned(b.tok[j])>=q4_eng::Q4Plan::VOCAB_SIZE || !std::isfinite(b.lp[j]))
                throw std::logic_error("invalid native W9 offer");
        }
        for(int d=1;d<23;++d) for(int j=0;j<4;++j)
            if(unsigned(r.parent[d][j])>=4 || unsigned(r.token[d][j])>=q4_eng::Q4Plan::VOCAB_SIZE ||
               !std::isfinite(r.score[d][j]))
                throw std::logic_error("invalid recurrent offer");

        // The original 40 Wide L2 coefficients are already frozen in W14.
        w16wide::Features weights{};
        std::copy_n(model.weights.begin(),40,weights.begin());
        spancast_dual::Ranked tree{};
        ranker.propose(sam,b,r,weights,tree,0,m);
        candidates+=ranker.b.v.size();
        int first[w16tree::cap],next[w16tree::cap],slots=0;
        std::fill_n(first,w16tree::cap,-1);
        for(int j=m-1;j>0;--j) {
            int p=tree.par[j];
            if(unsigned(p)>=unsigned(j)) throw std::logic_error("invalid ranked parent");
            next[j]=first[p];
            first[p]=j;
        }
        w16tree::Packet out{};
        bool literal=false;
        auto emit=[&](auto&& self,int j,int p)->void {
            int i=out.n++;
            if(unsigned(tree.tok[j])>=q4_eng::Q4Plan::VOCAB_SIZE ||
               !(tree.reach[j]>0.f && tree.reach[j]<=(i?out.reach[p]:1.f)))
                throw std::logic_error("invalid ranked edge");
            moves+=i!=j;
            out.par[i]=p; out.tok[i]=tree.tok[j]; out.rank[i]=j;
            out.reach[i]=tree.reach[j];
            std::copy_n(tree.side[j],8,out.side[i]);
            out.depth[i]=i?out.depth[p]+1:0;
            out.anc[i]=(i?out.anc[p]:0ull)|(1ull<<i);
            out.branch[i]=i && (out.branch[p] || p!=i-1);
            out.snap[i]=(first[j]>=0 && next[first[j]]>=0)?slots++:-1;
            for(int c=first[j];c>=0;c=next[c]) self(self,c,i);
        };
        emit(emit,0,-1);
        if(out.n!=m || slots>q4_eng::ENG_MAX_TREE_FORK_SLOTS)
            throw std::logic_error("incomplete or oversized dual tree");
        // Count selected edges by pool of origin, excluding shared roots.
        for(size_t i=1;i<ranker.b.v.size();++i) if(ranker.aux[i].index>=0) {
            const auto& x=ranker.b.v[i];
            if(!x.neural) {++copies;literal=true;}
            else if(x.d>1) {
                pure_selected+=x.lanes==1;
                recurrent_selected+=x.lanes==2;
                shared_selected+=x.lanes==3;
            }
        }
        with_copy+=literal;
        ++dual_calls;
        ++calls;
        return out;
    }
    void enqueue(cudaStream_t st,const std::vector<int>& committed,int m,
                 int* draft,int* parent,int* depth,uint64_t* anc,int* snap,int* branch,
                 float* reach,int* tokens,rc16span::Runtime& span) {
        if(!span.packet)
            return w16tree::Session::enqueue(st,committed,m,draft,parent,depth,anc,snap,branch,reach,tokens);
        if(committed.empty() || (m!=16 && m!=24))
            throw std::logic_error("invalid dual-pool history or width");
        if(span.direct) {
            // Only committed, request-local tokens contribute a literal offer.
            // Pass it by value. Both neural pools and the complete tree stay on device.
            if(committed.size()>begin+16384 || committed.size()<begin+sam.h.size()) {
                sam=w16wide::SAM{};
                begin=committed.size()-std::min<size_t>(8192,committed.size());
            }
            for(size_t i=begin+sam.h.size();i<committed.size();++i) sam.append(committed[i]);
            rc18gpu::Roots root{};
            sam.query(sam.tail(),3,[&](int b,int match,int order){
                if(order) return;
                root.match[0]=match;
                root.length[0]=std::min(16,int(sam.h.size())-b);
                std::copy_n(sam.h.data()+b,root.length[0],root.literal[0]);
            });
            rc18gpu::TreeOutput out{draft,parent,depth,anc,snap,branch,reach,tokens};
            rc18gpu::w18_pctree_k<<<1,256,0,st>>>(span.packet,m,m>=24 ? m/2 : 0,out,root);
            ++calls;
            return;
        }
        const auto start=Clock::now();
        // Stream-order the transfer after graph replay, then invalidate the
        // packet so that a skipped proposal cannot reuse a previous beam.
        ENG_CUDA_CHECK(cudaMemcpyAsync(span.host,&span.packet->out,sizeof(rc16span::Pools),
                                      cudaMemcpyDeviceToHost,st));
        ENG_CUDA_CHECK(cudaMemsetAsync(&span.packet->pure.n,0,sizeof(int),st));
        ENG_CUDA_CHECK(cudaEventRecord(ready,st));
        if(committed.size()>begin+16384 || committed.size()<begin+sam.h.size()) {
            sam=w16wide::SAM{};
            begin=committed.size()-std::min<size_t>(8192,committed.size());
        }
        for(size_t i=begin+sam.h.size();i<committed.size();++i) sam.append(committed[i]);
        append_us+=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        ENG_CUDA_CHECK(cudaEventSynchronize(ready));
        if(span.host->pure.n==0)
            return w16tree::Session::enqueue(st,committed,m,draft,parent,depth,anc,snap,branch,reach,tokens);
        const auto score=Clock::now();
        host->out=rank(*span.host,m);
        score_us+=std::chrono::duration<double,std::micro>(Clock::now()-score).count();
        w16tree::w16_install_tree_k<<<1,32,0,st>>>(device,draft,parent,depth,anc,snap,branch,reach,tokens);
    }
    void report() const {
        if(calls && !dual_calls) std::fprintf(stderr,"[RC18 GPU selector] enqueues=%lld\n",calls);
        else w16tree::Session::report();
        if(dual_calls) std::fprintf(stderr,
            "[RC17 dual] calls=%lld selected_below_root v20_only=%lld v28_only=%lld both=%lld\n",
            dual_calls,pure_selected,recurrent_selected,shared_selected);
    }
};
} // namespace rc17dual
