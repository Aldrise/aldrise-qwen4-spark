// SPDX-License-Identifier: Apache-2.0
// Wave 13, committed-history Wide L2 proposal handoff for greedy verification.
#pragma once
#define W14_TREE_ONLY
#include "w14_hybrid_sam_tree.cuh"
#undef W14_TREE_ONLY
#include "w13_mix48.cuh"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace w13tree {
using Beam = w14_api::Wide::Beam;
static_assert(sizeof(Beam)==3100);
constexpr int CAP = 48;

// The W9 search is captured once, but exports this launch's pool, before any
// W12 graft or truncation. Each thread owns a complete node.
__device__ __forceinline__ void export_beam(Beam* dst, int n, const int* hist,
        const int16_t* par, const int* tok, const int16_t* dep, const float* lp) {
    const int i=threadIdx.x;
    if (!i) { dst->n=n; dst->root=0; }
    if (i<5) dst->hist[i]=hist[i];
    if (i<n) {
        dst->par[i]=par[i]; dst->tok[i]=tok[i];
        dst->dep[i]=dep[i]; dst->lp[i]=lp[i];
    }
}

struct Packet {
    int tok[CAP], par[CAP], depth[CAP], snap[CAP], branch[CAP];
    uint64_t anc[CAP];
    float reach[CAP];
};
static_assert(sizeof(Packet) <= 2048);

// By-value parameter copied by the launch API. No stale pointers to a host
// vector, asynchronous pageable H2D copies, or policy-dependent graph keys.
__global__ void w13_install_tree_k(const Packet tree, int n,
        int* draft, int* parent, int* depth, uint64_t* anc, int* snap, int* branch,
        float* reach, int* ids, double* probs, int* lens) {
    const int i=threadIdx.x;
    if (i>=n) return;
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
    w14_api::Wide wide;
    long long calls=0, neural=0, candidates=0, copy_only=0, with_copy=0;
    double cpu_us=0.;
    Packet propose(const std::vector<int>& committed, const Beam& beam,
                   int m, int max_forks, int vocab) {
        const auto t0=std::chrono::steady_clock::now();
        if (m<2 || m>CAP || committed.empty() || committed.size()<wide.history.h.size() ||
            beam.root || beam.par[0]!=-1 || beam.lp[0]!=0.f || beam.dep[0]!=0)
            throw std::logic_error("Wide L2 invalid request or root");
        for (int i=0;i<5;++i)
            if (beam.hist[i]!=committed[std::max(0,int(committed.size())-5+i)])
                throw std::logic_error("Wide L2 stale beam history");
        // A bypass or an ordinary greedy tail can advance the prefix by any
        // number of IDs. Catch up exactly once before the next query.
        for (size_t i=wide.history.h.size();i<committed.size();++i) wide.append(committed[i]);
        const auto tree=wide.propose(beam,m,2);
        Packet out{};
        int map[CAP]={}, slots=0;
        bool literal=false;
        for (int i=0;i<m;++i) {
            const int p=tree.par[i];
            if ((i ? (p<0 || p>=i) : p!=-1) || unsigned(tree.tok[i])>=unsigned(vocab) ||
                !(tree.reach[i]>0.f && tree.reach[i]<=(i?tree.reach[p]:1.f)))
                throw std::logic_error("Wide L2 invalid DFS");
            out.tok[i]=tree.tok[i]; out.par[i]=p; out.reach[i]=tree.reach[i];
            out.depth[i]=i ? out.depth[p]+1 : 0;
            out.anc[i]=(i ? out.anc[p] : 0ull) | (1ull<<i);
            out.branch[i]=i && (out.branch[p] || p!=i-1);
            out.snap[i]=-1;
            if (!i) continue;
            if (p!=i-1) out.snap[p]=0;
            const auto& v=wide.builder.v;
            int j=v[map[p]].first;
            while (j>=0 && v[j].tok!=tree.tok[i]) j=v[j].next;
            if (j<0) throw std::logic_error("Wide L2 missing edge");
            map[i]=j;
            copy_only+=!v[j].neural;
            literal|=!v[j].neural;
        }
        for (int i=0;i<m;++i) if (out.snap[i]==0) out.snap[i]=slots++;
        if (slots>max_forks) throw std::logic_error("Wide L2 fork scratch exhausted");
        ++calls; neural+=beam.n; candidates+=wide.builder.v.size(); with_copy+=literal;
        cpu_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
        return out;
    }
    void report() const {
        std::fprintf(stderr,"[W13 Wide] calls=%lld neural=%lld candidates=%lld copy_only=%lld "
                     "with_copy=%lld host_us=%.3f\n",calls,neural,candidates,copy_only,
                     with_copy,calls ? cpu_us/calls : 0.);
    }
};
} // namespace w13tree
