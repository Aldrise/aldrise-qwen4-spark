
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace w8c {
inline int env(const char* name, int fallback=0) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}
inline bool enabled() {
    static const bool on = env("Q4_W8_ADAPT_M") == 1;
    return on;
}

inline bool rows(int m) { return m==12 || m==16 || m==24; }
struct Flags {
    bool down,up,combine,gdn,ko;
    static Flags from_mask(int m) {
        return {bool(m&1),bool(m&2),bool(m&4),bool(m&16),bool(m&32)};
    }
};
inline Flags& flags() {
    static Flags v={env("Q4_W8_DOWN",env("Q4_W8_HC"))==1,
                    env("Q4_W8_UP",env("Q4_W8_HC"))==1,
                    env("Q4_W8_COMBINE")==1,
                    env("Q4_W8_GDN")==1,env("Q4_W8_KO_FP8")==1};
    return v;
}

// The beam already assigns each node exp(path log-probability), including
// the root. Summing this mass estimates accepted length including the bonus.
// Keep the highest-mass nodes, breaking equal probabilities in DFS order.
// A child's mass is bounded by its parent's, so this preserves all ancestors.
struct Choice { int m; unsigned keep; float mass; };
inline Choice choose(const float* reach, int n) {
    if (n < 12 || n > 32) return {n, 0, 0};
    float mass = 0;
    int order[32];
    for (int i=0; i<n; ++i) {
        if (!(reach[i]>=0 && reach[i]<=1) || (!i && reach[i]!=1)) return {n, 0, 0};
        mass += reach[i];
        order[i] = i;
    }
    const int m = (mass <= 3.5f || n < 16) ? 12 : ((mass < 6.f || n < 24) ? 16 : 24);
    if (m==n) return {m, 0, mass};
    std::partial_sort(order, order+m, order+n, [reach](int a,int b) {
        return reach[a]!=reach[b] ? reach[a]>reach[b] : a<b;
    });
    unsigned keep = 0;
    for (int t=0; t<m; ++t) keep |= 1u<<order[t];
    return {m,keep,mass};
}

#ifdef __CUDACC__
// Greedy only. Leave q_* alone since greedy verification never reads it.
// Rebuild DFS metadata in one warp, with all input reads before any writes.
// If a nonmonotone score ever selects an orphan, use the closed DFS prefix.
__global__ void w8c_prune_k(int n, unsigned keep, int* toks, int* par, int* dep,
                           uint64_t* anc, int* snap, int* branch, float* reach) {
    constexpr unsigned all=0xffffffffu;
    const int i=threadIdx.x;
    const unsigned bit=1u<<i;
    const int p=i<n ? par[i] : -1;
    const int tok=i && i<n ? toks[i-1] : -1;
    const float r=i<n ? reach[i] : 0.f;
    const unsigned path=i<n ? unsigned(anc[i]) : 0;
    if (__any_sync(all, (keep&bit) && (path&~keep))) keep=(1u<<__popc(keep))-1;
    const bool selected=(keep&bit)!=0;
    const int out=__popc(keep&(bit-1u));
    const int parent=__shfl_sync(all,out,p<0 ? 0 : p);
    const unsigned sib=__match_any_sync(all,selected ? p : -2);
    const unsigned forks=__reduce_or_sync(all,selected && p>=0 && __popc(sib)>1 ? (1u<<p) : 0u);
    const unsigned side=__ballot_sync(all,selected && (sib&(bit-1u)));
    unsigned mask=0;
    for (unsigned a=path&keep; a; a&=a-1)
        mask |= 1u<<__popc(keep&((a&-a)-1u));
    __syncwarp();
    if (selected) {
        if (i) toks[out-1]=tok;
        par[out]=i ? parent : -1;
        dep[out]=__popc(mask)-1;
        anc[out]=mask;
        snap[out]=(forks&bit) ? __popc(forks&(bit-1u)) : -1;
        branch[out]=bool(path&side);
        reach[out]=r;
    }
}
#endif
} // namespace w8c
