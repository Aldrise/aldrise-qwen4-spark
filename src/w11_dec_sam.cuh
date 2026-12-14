// SPDX-License-Identifier: Apache-2.0
// Proposal policy only. No logits, accept decisions or target state enter this file.
#pragma once
#include "q4_core_kernels.cuh"
#include "w6_sam.h"
#include "template_sam.h"

namespace w11sam {
using q4_eng::DrHeadMeta;
using q4_eng::DualSamQueryResult;
constexpr int MAX_M=160, PATH=16;
static_assert(MAX_M<=q4_eng::ENG_MAX_SPEC_M);
static_assert(sizeof(w6sam::Proposal::tokens)>=sizeof(int32_t)*(MAX_M-1));
enum { BEAMS, DUAL_NODES, SLOT_NODES, BOTH_SELECTED, SHORT_NODES, N_COUNTERS };

struct Policy {
    int bypass_min=8, min_m=16, graft_min=3, max_m=MAX_M;
    bool eager_dual=false; // phase mode, online Dual-SAM only, minimum match 9
    bool live_only=false;
    // A match is measured in the matcher's own units. Width includes the anchor.
    int width(int match, int limit, int n, bool confirmed) const {
        if (match < std::max(8,bypass_min)) return 0;
        limit=std::min(limit,max_m);
        if (!eager_dual && !confirmed && match < 16) limit=std::min(32,limit);
        for (int m:{160,128,96,64,48,32,24,16})
            if (m<=limit && m>=min_m && m<=n+1) return m;
        return 0;
    }
};

struct Step {
    int32_t path[2][PATH]{};
    int length[2]{}, ml[2]{};
    bool queried=false, intra=false;
    int slot_source=-1;

    // Only committed tokens precede this anchor. Reject invalid or control IDs
    // and stop at a known literal divergence before considering a full bypass.
    void offer(int channel, const int32_t* tokens, int n, int match, int limit,
               int disagreement, int eos, bool permit, const Policy& policy,
               const w6sam::State& state, w6sam::Proposal& best) {
        int count=0;
        while (count<std::min(n,MAX_M-1) && tokens[count]>=0 && tokens[count]<248000 &&
               tokens[count]!=eos) ++count;
        const int src=channel+1;
        best.ml[src]=match;
        best.run[src]=count;
        if (!count || match<(channel ? 4 : std::max(3,policy.graft_min))) return;
        ml[channel]=match;
        // Slot retains the W11 policy. A short literal is a branch only.
        const int depth=channel ? (match<6 ? 4 : match<8 ? 8 : PATH)
                                : (match<8 ? 12 : PATH);
        length[channel]=std::min(count,depth);
        std::copy_n(tokens,length[channel],path[channel]);
        if (!permit || state.cooldown[src]) return;
        const bool confirmed=state.prev==src && state.streak>0;
        if (disagreement>0) count=std::min(count,disagreement-1);
        const int m=policy.width(match,limit,count,confirmed);
        if (!m) return;
        const int score=std::min(32,match)*4 + m/4 + int(confirmed)*12 + int(channel==0)*3;
        if (score<=best.score) return;
        best.score=score;
        best.width=m;
        best.source=src;
        std::copy_n(tokens,m-1,best.tokens);
    }

    template<typename Engine>
    void query(Engine& eng, const std::vector<int32_t>& history, int prompt, int limit,
               int eos, const w6sam::State& state, w6sam::Proposal& best) {
        queried=true;
        const auto& policy=eng.w11_sam_policy;
        const int floor=std::max(3,policy.graft_min);
        const int cap=std::min({limit,MAX_M,policy.max_m,eng.sam_bypass_m});
        const int k=std::min(std::max(cap,PATH+1),limit)-1;
        if (k<1) return;
        int32_t tmp[MAX_M];
        DualSamQueryResult d{};
        const int match=eng.sam_query_upd(0,history.data(),int(history.size()),floor,
            q4_eng::ENG_MAX_SPEC_M,k,-std::max(prompt,2),tmp,nullptr,&d);
        if (match>=floor) {
            intra=(d.source==1);
            // Online self-repetition often diverges after a shared prefix.
            // Optionally reserve wide replays for literal copies of the input.
            const int dual_cap=eng.w20_prompt_wide && d.source!=0 ? std::min(cap,24) : cap;
            offer(0,tmp,std::min(k,d.avail_len),match,dual_cap,
                eng.sam_divergence ? eng.sam_divergence(0) : 0,eos,
                true,policy,state,best);
        }
        if (!eng.enable_template_sam || history.size()>=24576) return;
        TemplateSamHit hit{};
        const int n=eng.template_sam_query(0,history.data(),int(history.size()),prompt,
            k,eng.template_sam_min_ctx,tmp,&hit);
        slot_source=n>0?hit.source:-1;
        const int slot_cap=eng.template_sam_bypass_m>0 ? std::min(cap,eng.template_sam_bypass_m) : cap;
        if(n>0 && policy.live_only && hit.source!=1)
            throw std::logic_error("non-live Template-SAM hit with vocabulary-only index");
        offer(1,tmp,std::min(k,n),hit.match_len,slot_cap,0,eos,
            n>=eng.template_sam_bypass_run && (hit.unique || hit.count>=2 || hit.match_len>=12),
            eng.w11_sam_policy,state,best);
        // A validated live continuation may have only 5..7 context
        // tokens. Preserve the whole short proposal for the GPU selector.
        if(hit.source==1 && n>=8 && ml[1]) {
            int j=0;
            while(j<std::min(n,PATH) && unsigned(tmp[j])<248000 && tmp[j]!=eos) ++j;
            length[1]=j;
            std::copy_n(tmp,j,path[1]);
        }
    }
    void pack(DrHeadMeta& hm) const {
        hm.sam_n_br=int(length[0]>0)+int(length[1]>0);
        hm.sam_graft_len=length[0];
        hm.sam_slot_len=length[1];
        std::copy_n(path[0],length[0],hm.sam_graft_toks);
        std::copy_n(path[1],length[1],hm.sam_slot_toks);
        hm.sam_br_lens[0]=ml[0];
        hm.sam_br_lens[1]=ml[1];
    }
};

struct Stats {
    int active=0, queries=0, dual=0, slot=0, both=0;
    int by[2]{}, widths[MAX_M+1]{}, accepted=0;
    int short_count=0, intra_count=0;
    int captures=0, launches=0;
    void record(const Step& step, bool w6_active, int src, int m, int n) {
        active+=int(w6_active);
        if (!step.queried) return;
        ++queries;
        if (src) { ++by[src-1]; ++widths[m]; accepted+=n; return; }
        dual+=int(step.length[0]>0);
        short_count+=int(step.length[0]>0 && step.ml[0]<8);
        intra_count+=int(step.length[0]>0 && step.intra);
        slot+=int(step.length[1]>0);
        both+=int(step.length[0]>0 && step.length[1]>0);
    }
    void report(const int* d, const Policy& policy) const {
        std::fprintf(stderr,"[W11_SAM] active=%d queries=%d dual=%d slot=%d both=%d "
            "bypass_dual=%d bypass_slot=%d bypass_acc=%d m16=%d m24=%d m32=%d m48=%d m64=%d "
            "captures=%d launches=%d beams=%d dual_nodes=%d slot_nodes=%d both_selected=%d "
            "m96=%d m128=%d m160=%d short=%d intra=%d graft_min=%d bypass_min=%d max_m=%d short_nodes=%d\n",
            active,queries,dual,slot,both,by[0],by[1],accepted,widths[16],widths[24],widths[32],
            widths[48],widths[64],captures,launches,d[BEAMS],d[DUAL_NODES],d[SLOT_NODES],d[BOTH_SELECTED],
            widths[96],widths[128],widths[160],short_count,intra_count,policy.graft_min,
            policy.bypass_min,policy.max_m,d[SHORT_NODES]);
    }
};

// The W9 beam owns the entire candidate trie in shared memory. Warp zero
// merges paths by (parent,token) before the existing global rank and DFS.
// Max over strictly decreasing cumulative log reaches preserves ancestry.
// Ranks and decay match the one-pass .88 graft policy, with Dual winning ties.
__device__ __forceinline__ void graft(const DrHeadMeta& hm, int depth, int capacity,
        int& count, int16_t* par, int16_t* dep, int32_t* tok, float* lp, int* ends) {
    constexpr unsigned all=0xffffffffu;
    const int lane=threadIdx.x & 31;
    int n=count;
    if (!lane) ends[0]=n;
    __syncwarp();
    #pragma unroll 1
    for (int ch=0;ch<2;++ch) {
        int len=ch ? hm.sam_slot_len : hm.sam_graft_len;
        len=min(len,min(PATH,depth));
        const int ml=hm.sam_br_lens[ch];
        const bool secondary=ch ? (hm.sam_graft_len>0 && hm.sam_br_lens[0]>=ml)
                               : (hm.sam_slot_len>0 && hm.sam_br_lens[1]>ml);
        const float decay=ml<6 ? .42f : ml<8 ? .26f : .16f;
        int parent=0;
        for (int j=0;j<len;++j) {
            const int token=ch ? hm.sam_slot_toks[j] : hm.sam_graft_toks[j];
            if (token<0 || token>=248000) break;
            int found=-1;
            for (int base=parent+1;base<n;base+=32) {
                const int idx=base+lane;
                unsigned mask=__ballot_sync(all,idx<n && par[idx]==parent && tok[idx]==token);
                if (mask) { found=base+__ffs(mask)-1; break; }
            }
            const float score=-.22f-(secondary ? .65f : 0.f)-(j+1)*decay;
            if (found<0) {
                if (n==capacity) break;
                found=n++;
                if (!lane) {
                    par[found]=parent;
                    dep[found]=j+1;
                    tok[found]=token;
                    lp[found]=score;
                }
            } else if (!lane) lp[found]=fmaxf(lp[found],score);
            __syncwarp();
            parent=found;
        }
        if (!lane) ends[ch+1]=n;
    }
    if (!lane) count=n;
}
} // namespace w11sam
