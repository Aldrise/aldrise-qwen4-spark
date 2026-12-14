// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

namespace astra {
inline double option(const char* name, double init, double lo, double hi) {
    const char* p = std::getenv(name);
    if (!p) return init;
    char* end = nullptr;
    double x = std::strtod(p, &end);
    if (end == p || *end || !std::isfinite(x) || x < lo || x > hi)
        throw std::invalid_argument(std::string("invalid ") + name);
    return x;
}

// Each value becomes a by-value kernel parameter at capture. Profiles are immutable.
template<int N> struct Tau {
    std::array<float,N> table;
    explicit Tau(const char* path, float fallback, bool has_env_min_w = false) {
        (void)has_env_min_w;
        table.fill(fallback);
        if (!path) return;
        std::ifstream in(path);
        for (auto& v:table)
            if (!(in >> v) || !std::isfinite(v) || v < 0 || v > 1)
                throw std::runtime_error("Q4_PF_MOE_TAU_FILE needs one finite [0,1] value per layer");
        std::string extra;
        if (in >> extra) throw std::runtime_error("Q4_PF_MOE_TAU_FILE has extra layers");
    }
};
// Only the eager prompt-logprob IPC call can see this temporary profile.
// Never feed a transient table to an ordinary captured prefill.
template<int N> struct Calibration {
    inline static thread_local const Tau<N>* active=nullptr;
    const Tau<N>* old;
    Tau<N> profile;
    explicit Calibration(const char* path) : old(active), profile(path,0,true) {
        active=path ? &profile : nullptr;
    }
    ~Calibration() { active=old; }
};
template<int N> inline float layer_tau(int l) {
    if(Calibration<N>::active) return Calibration<N>::active->table.at(l);
    static const int s_dyn = []() { const char* e = std::getenv("Q4_DYN_ENV"); return e ? std::atoi(e) : 0; }();
    if (s_dyn > 0) {
        const char* ew = std::getenv("Q4_PF_MOE_MIN_W");
        const bool has_ew = (ew && *ew);
        const float fb = has_ew ? std::stof(ew) : 0.0f;
        Tau<N> td(std::getenv("Q4_PF_MOE_TAU_FILE"), fb, has_ew);
        return td.table.at(l);
    }
    static const Tau<N> t(std::getenv("Q4_PF_MOE_TAU_FILE"),
        []() {
            const char* e = std::getenv("Q4_PF_MOE_MIN_W");
            return (e && *e) ? std::stof(e) : 0.0f;
        }(),
        []() {
            const char* e = std::getenv("Q4_PF_MOE_MIN_W");
            return (e && *e);
        }());
    return t.table.at(l);
}

// Price the UNION of experts. These defaults are a prior from the handoff.
// Rows of an optional curve file are: M, mean unique experts/layer, measured
// linear-equivalent step milliseconds (including draft). Whitespace separated.
struct Budget {
    int limit = 0;
    double cap_mib = 1e9, expert_mib = 0, tree_ms = .25;
    std::array<double,33> u{}, ms{};
    bool trace = false;
    explicit Budget(int layers, int max_m=0) : limit(max_m) {
        (void)layers;
        expert_mib = 1350.0 / 1024.0; // 1350 KiB per routed expert per layer (uniform K7 W13 + K7 W2)
        for(int m=8;m<=32;++m) {
            u[m] = 58 + 2.5*(m-12);
            ms[m] = 16 + (u[m]-58)*3.4/30;
        }
    }
    static Budget read(int layers) {
        Budget b(layers, int(option("Q4_VERIFY_BUDGET_M",0,0,32)));
        if (!b.limit) return b;
        if (b.limit < 8) throw std::invalid_argument("Q4_VERIFY_BUDGET_M must be 0 or 8..32");
        b.cap_mib=option("Q4_VERIFY_MIB",1e9,0,1e9);
        b.expert_mib=option("Q4_VERIFY_EXPERT_KIB",1024*b.expert_mib,1,1e5)/1024;
        b.tree_ms=option("Q4_VERIFY_TREE_MS",.25,0,100);
        b.trace=option("Q4_VERIFY_TRACE",0,0,1)>0;
        if(const char* path=std::getenv("Q4_VERIFY_CURVE")) {
            std::ifstream f(path);
            for(int i=8;i<=b.limit;++i) {
                int m;
                if(!(f>>m>>b.u[i]>>b.ms[i]) || m!=i || !(b.u[i]>0 && b.u[i]<=std::min(i*16,256))
                   || (i>8 && b.u[i]<b.u[i-1]) || !(b.ms[i]>0 && b.ms[i]<1000))
                    throw std::runtime_error("bad Q4_VERIFY_CURVE");
            }
        }
        return b;
    }
    struct Pick { int m=0, spine=0; double rate=0, mib=0, al=0; };
    // Slot 0 is the anchor. q[d] is conditional survival of draft token d.
    // No D2H work here. A fork may recover the first miss at d and one child.
    Pick choose(int layers, int n, int bound, int min_m, const double* q,
                const float* recovery, double tree_margin=1) const {
        Pick best;
        int hi=std::min({limit,bound,32});
        n=std::min({n,hi-1,31});
        if (hi<8 || n<4 || min_m>n+1) return best;
        double pre[33]={1}, expected[33]={1};
        for(int i=0;i<n;++i) {
            if (!(q[i]>=0 && q[i]<=1)) return {};
            pre[i+1]=pre[i]*q[i];
            expected[i+1]=expected[i]+pre[i+1];
        }
        const int lo=std::max(8,min_m);
        // If even the minimum trunk exceeds the budget the engine falls back
        // to the minimum viable trunk. The byte estimate is a soft constraint.
        auto consider=[&](int m, int spine, double al) {
            double bytes=u[m]*layers*expert_mib;
            if(bytes>cap_mib && (m!=lo || spine)) return;
            double rate=al/(ms[m]+(spine ? tree_ms:0));
            if(rate>best.rate*((spine && !best.spine)?std::max(1.,tree_margin):1.))
                best={m,spine,rate,bytes,al};
        };
        for(int k=lo-1;k<=n;++k) consider(k+1,0,expected[k]);
        if (recovery) for(int k=3;k<=n && k+2<=hi;++k) {
            double gain[64]={};
            int count=0;
            for(int d=0;d<k;++d) {
                double r=recovery[d];
                if (!(r>0 && r<=1)) continue;
                double g=pre[d]*(1-q[d])*r;
                if (count < 64) gain[count++]=g;
                if (d+1<n && count < 64) gain[count++]=g*.72*q[d+1];
            }
            std::sort(gain,gain+count,[](double a,double b){return a>b;});
            double al=expected[k];
            for(int m=k+2;m<=hi && m-k-2<count;++m) {
                al+=gain[m-k-2];
                if(m>=lo && (m==8 || m==12 || m==16 || m==20 || m==24 || m==28 || m==32 || m==hi))
                    consider(m,k,std::min(al,double(n+1)));
            }
        }
        if(trace) std::fprintf(stderr,"[verify_budget] M=%d spine=%d ALhat=%.3f MiBhat=%.1f tok/ms=%.3f\n",
                              best.m,best.spine,best.al,best.mib,best.rate);
        return best;
    }
};
} // namespace astra
