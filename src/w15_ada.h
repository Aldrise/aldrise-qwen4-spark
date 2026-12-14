// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace w15 {
// One instance per request. Learn only from the current request's greedy verifier.
// No token identity contributes to a score: IDs merely reconstruct verified edges.
struct Ada {
    static constexpr int widths[4] = {8,12,16,24};
    int prune_cap[4] = {8,12,16,24};

    // Discounted ridge regression in log context (one fit per verify shape).
    // The initial estimates are the GB10 staircase. Winsorize slow first captures.
    struct Cost {
        double prior, n=0, sx=0, sxx=0, sy=0, sxy=0;
        double predict(double x) const {
            const double a=n+4, b=sxx+2, c=sy+4*prior;
            const double slope=std::max(0., (a*sxy-sx*c)/(a*b-sx*sx));
            return std::max(prior*.5,(c-slope*sx)/a+slope*x);
        }
        void update(double x, double ms) {
            if (!(ms>0) || !std::isfinite(ms)) return;
            const double t=predict(x), y=std::clamp(ms,.5*t,1.5*t);
            n=.99*n+1; sx=.99*sx+x; sxx=.99*sxx+x*x;
            sy=.99*sy+y; sxy=.99*sxy+x*y;
        }
    } costs[4] = {{13.5},{14.6},{17.8},{19.2}};

    // A regularized estimate of conditional P(edge matches | parent accepted).
    // Smooth separately by confidence. Renormalize over all proposed siblings,
    // leaving room for an unproposed target token. Never renormalize after trim.
    struct Calibration {
        double hits=0, total=0;
        double predict(double p) const { return (hits+16*p)/(total+16); }
        void update(bool hit) { hits=.995*hits+int(hit); total=.995*total+1; }
    } bins[16];

    double expected[4]{}, latency[4]{};
    int32_t par[24]{}, tok[24]{};
    int bin[24]{}, count=0, pick=-1;
    unsigned kept=0, proxy=0;
    double x=0;
    bool trace=[](){
        const char* flag=std::getenv("Q4_W6_TRACE");
        return flag && std::atoi(flag)>0;
    }();

    // Return an ancestor-closed mask in ORIGINAL row space. Ties favor
    // earlier rows, preserving the input's topological order after compaction.
    int choose(const float* reach, const int32_t* parent, const int32_t* draft,
               int n, int ctx, int remaining, unsigned& keep) {
        if (n<8 || n>24 || parent[0]!=-1)
            throw std::logic_error("AdaSpark expects 8..24 topological rows");
        count=n;
        x=std::log2(1.+std::max(0,ctx)/4096.);
        double mass[24]{1.}, edge[24]{}, denom[24]{}, surv[24]{1.};
        par[0]=-1;
        for (int i=1; i<n; ++i) {
            int p=par[i]=parent[i];
            if (p<0 || p>=i) throw std::logic_error("AdaSpark invalid parent");
            tok[i]=draft[i-1];
            if (tok[i]<0 || !std::isfinite(reach[i])) continue;
            mass[i]=std::clamp(double(reach[i]),0.,mass[p]);
            if (!mass[i]) continue;
            const double q=mass[i]/mass[p];
            bin[i]=std::min(15,int(q*16));
            edge[i]=bins[bin[i]].predict(q);
            denom[p]+=edge[i];
        }
        for (int i=1; i<n; ++i) {
            const int p=par[i];
            surv[i]=surv[p]*edge[i]/std::max(1.,denom[p]);
        }

        // Every prefix is a valid verify tree. A multiplicative path score
        // is nonincreasing along edges, so stable descending order suffices.
        unsigned prefix[25]{0,1};
        double sum[25]{0,1}; // one target bonus plus accepted draft edges
        for (int m=2; m<=n; ++m) {
            int best=0;
            for (int i=1; i<n; ++i)
                if (!(prefix[m-1]&(1u<<i)) && (!best || mass[i]>mass[best])) best=i;
            prefix[m]=prefix[m-1] | (1u<<best);
            sum[m]=sum[m-1]+surv[best];
        }
        double best_rate=-1;
        pick=-1;
        for (int k=0; k<4; ++k) {
            const int m=widths[k];
            latency[k]=costs[k].predict(x);
            expected[k]=0;
            if (m>n || m>std::max(8,remaining)) continue;
            // Approximate later layer pruning by retaining the highest-reach
            // rows up to the active cap. No target features enter the forecast.
            const int cap=std::clamp(prune_cap[k],1,m);
            expected[k]=std::min(sum[cap],double(std::max(1,remaining)));
            const double rate=expected[k]/latency[k];
            if (rate>best_rate) {
                pick=k;
                best_rate=rate;
                kept=prefix[m];
                proxy=prefix[cap];
            }
        }
        keep=kept;
        if (trace) std::fprintf(stderr,
            "[W15_ADA] ctx=%d rem=%d n=%d m=%d keep=%06x eal=%.5f,%.5f,%.5f,%.5f ms=%.5f,%.5f,%.5f,%.5f\n",
            ctx,remaining,n,widths[pick],keep,expected[0],expected[1],expected[2],expected[3],
            latency[0],latency[1],latency[2],latency[3]);
        return widths[pick];
    }

    // Learn at visited decision points only. Off-path descendants, pruned
    // alternatives and unselected nodes are censored, not failed predictions.
    void learn(int nacc, const int32_t* accepted, double ms, unsigned visible) {
        if (pick<0) return;
        costs[pick].update(x,ms);
        int node=0;
        for (int d=0; d<=nacc; ++d) {
            int next=-1;
            for (int i=node+1; i<count; ++i)
                if ((kept&(1u<<i)) && par[i]==node && tok[i]>=0) {
                    const bool hit=d<nacc && tok[i]==accepted[d];
                    if (hit) next=i;
                    if (hit || (visible&(1u<<i))) bins[bin[i]].update(hit);
                }
            if (next<0) break;
            node=next;
        }
        if (trace) std::fprintf(stderr,"[W15_OBS] m=%d acc=%d ms=%.5f visible=%06x\n",
                                widths[pick],nacc,ms,visible);
        pick=-1;
    }
    void observe(int nacc, const int32_t* accepted, double ms) {
        learn(nacc,accepted,ms,proxy);
    }
    void observe_visible(int nacc, const int32_t* accepted, double ms, unsigned compact) {
        unsigned visible=0;
        for (int i=0; i<count; ++i) if (kept&(1u<<i)) {
            if (compact&1u) visible |= 1u<<i;
            compact>>=1;
        }
        learn(nacc,accepted,ms,visible);
    }
};
} // namespace w15
