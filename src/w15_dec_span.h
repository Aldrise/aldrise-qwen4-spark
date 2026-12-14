// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include "w6_sam.h"

namespace w15 {
// One instance per greedy request. No learned table or persistent state.
// A width includes the root. Accepted proposals exclude the target bonus.
struct Tier {
    int attempts=0, hits=0, accepted=0, intra=0, partial=0, cools=0;
    int bad=0, resume=0, blocked=0, cost_skips=0, replay=0;
    double expected=0.;
    void update(int step, int acc, bool self, bool short_span, bool graphed) {
        ++attempts;
        accepted+=acc;
        intra+=self;
        partial+=short_span;
        replay+=graphed;
        hits+=acc>=6;
        expected=.75*expected+.25*(acc+1);
        bad=acc>=6 ? 0 : bad+1;
        if(bad==2) {
            bad=0;
            // Decay only the proposal prior. Skip 8-32 complete subsequent
            // verify steps before probing this width again.
            resume=step+1+(8<<std::min(cools,2));
            ++cools;
        }
    }
};
struct Span {
    const int mode;
    Tier tier[3]{};
    double tree_al=5.;
    int match_hist[3]{}, ambiguous=0, shallow=0;
    int chosen=-1;
    bool partial=false, intra=false;
    explicit Span(int m):mode(m) {
        if(m!=14 && m!=0 && m!=2 && m!=3) throw std::invalid_argument("bad span plan");
        tier[0].expected=9.;
        tier[1].expected=16.;
        tier[2].expected=64.;
    }
    void offer(int step,int generated,int root,int tree_m,int limit,int match,
               int n,const int32_t* tok,int eos,int divergence,bool self,w6sam::Proposal& out) {
        if(mode==14 || match<5) return;
        ++match_hist[std::min(2,(match-5)/2)]; // 5-6, 7-8, 9+
        if(!mode || (mode==2 && match<7)) return;
        if(match<7 && generated<256) { ++shallow; return; }
        int usable=0;
        while(usable<n && tok[usable]>=0 && tok[usable]<248000 && tok[usable]!=eos) ++usable;
        if(divergence>0 || usable<n || root<0 || root>=248000 || root==eos) {
            ++ambiguous;
            return;
        }
        // A partial literal from the newest occurrence may reach the
        // current anchor. Continue periodically only across that boundary.
        // Never read an unreturned match byte or cross a control token.
        int j=match>=9 && usable>=96 && limit>=160 ? 2 :
              match>=7 && usable>=16 && limit>=64 ? 1 :
              mode==3 && generated>=256 && usable>=12 && limit>=32 ? 0 : -1;
        if(j<0) return;
        auto& t=tier[j];
        if(step<t.resume) { ++t.blocked; return; }
        if(j==0) {
            // Compare predicted committed IDs/ms. Costs are fixed GB10
            // priors so the decision does not depend on timers or auditing.
            const double tree_ms=tree_m<=16 ? 20. : tree_m<=24 ? 23. : 27.;
            if(std::min<double>(usable+1,t.expected)*tree_ms<=24.*tree_al) {
                ++t.cost_skips;
                t.expected+=.08*(9.-t.expected); // allow later exploration
                return;
            }
        }
        const int width=j==0?32:j==1?64:160;
        out.width=width;
        out.source=1;
        out.score=1;
        out.ml[1]=match;
        out.run[1]=usable;
        for(int k=0;k<width-1;++k) {
            const int r=k%(usable+1);
            out.tokens[k]=r==usable?root:tok[r];
        }
        chosen=j;
        partial=usable<width-1;
        intra=self;
    }
    void finish(int step,int m,int acc,bool bypass,bool tree,int graph_path) {
        if(tree) tree_al=.9375*tree_al+.0625*(acc+1);
        if(mode!=14 && (bypass!=(chosen>=0) || (bypass && (tree || m!=(chosen==0?32:chosen==1?64:160)))))
            throw std::logic_error("unexpected span dispatch");
        if(chosen>=0) tier[chosen].update(step,acc,intra,partial,graph_path==3);
        chosen=-1;
    }
    void report() const {
        std::fprintf(stderr,"[W15 span] mode=%d l56=%d l78=%d l9=%d ambiguous=%d shallow=%d",
            mode,match_hist[0],match_hist[1],match_hist[2],ambiguous,shallow);
        int w=32;
        for(auto& t:tier) {
            std::fprintf(stderr," calls%d=%d hits%d=%d acc%d=%d intra%d=%d partial%d=%d cools%d=%d blocked%d=%d cost%d=%d replay%d=%d",
                w,t.attempts,w,t.hits,w,t.accepted,w,t.intra,w,t.partial,w,t.cools,w,t.blocked,w,t.cost_skips,w,t.replay);
            w=w==32?64:160;
        }
        std::fprintf(stderr,"\n");
    }
};
}
