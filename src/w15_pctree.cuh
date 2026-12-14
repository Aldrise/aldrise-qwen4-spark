// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w9_draft.cuh"
#include "w16_wide.cuh"
#include "w17_span.h"
namespace q4_eng {

// Compare log mass within a warp. The first lane wins exact ties.
__device__ __forceinline__ int w15_argmax(float x) {
    // All inputs are nonpositive log probabilities.
    const unsigned key=__float_as_uint(fabsf(x));
    const unsigned best=__reduce_min_sync(0xffffffffu,key);
    return __ffs(__ballot_sync(0xffffffffu,key==best))-1;
}

// W9 supplies a depth-wise unary shortlist, tail partition and projected
// queries. Expand one concrete prefix at a time. The frontier has one live
// maximum per expanded parent, plus all its unchosen children in shared memory.
// One CTA of 256 threads. Up to 32 tree rows from at most 23 v20
// prediction slots. Nodes at the depth limit are leaves; their siblings
// are still available for best-first expansion.
__global__ void w15_pctree_k(
    const DrHeadMeta* __restrict__ d_meta,
    const W9DraftSlot* __restrict__ slots,
    const int32_t* __restrict__ d_sub_ids,         // [V_sub]
    const int8_t*  __restrict__ sel_succ_i8,       // [V_mk, 256]
    const float*   __restrict__ sel_succ_sc,       // [V_mk]
    const float*   __restrict__ d_hp,              // [K_depth, 256]
    const float*   __restrict__ d_q34,             // [K_depth, 64] nullable
    const float*   __restrict__ d_q56,             // [K_depth, 64] nullable
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ d_hist_init,       // [5] (d_hist_init[4] == anchor!)
    int K_depth, int M, int V_mk,
    int32_t*  __restrict__ d_draft_toks,           // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_parent,          // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_depth,           // [ENG_MAX_SPEC_M]
    uint64_t* __restrict__ d_tree_anc_mask,        // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_fork_slot,       // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_tree_is_branch,       // [ENG_MAX_SPEC_M]
    float*    __restrict__ d_tok_reach,            // [ENG_MAX_SPEC_M]
    int32_t*  __restrict__ d_q_ids,                // nullable [ENG_MAX_SPEC_M, 32]
    double*   __restrict__ d_q_probs,              // nullable [ENG_MAX_SPEC_M, 32]
    int32_t*  __restrict__ d_q_lens,               // nullable [ENG_MAX_SPEC_M]
    int* __restrict__ w11_counts = nullptr,
    unsigned long long* elapsed_ns = nullptr,
    w16tree::Exchange* exchange = nullptr,
    unsigned long long* markov_ns = nullptr,
    w17span::Roots* span = nullptr
) {
    constexpr unsigned all = 0xffffffffu;
    constexpr float neg = -1.e30f;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    if (M < 2 || M > 32 || K_depth < min(23,M-1)) return;
    // With dual-pool Spancast this CTA supplies only a single W9 root
    // expansion. Both SAM lanes are captured with the same committed anchor.
    if (span && tid<32) {
        const int ch=tid/16, j=tid%16;
        const int n=d_meta ? min(16,ch ? d_meta->sam_slot_len : d_meta->sam_graft_len) : 0;
        if (!j) {
            span->length[ch]=n;
            span->match[ch]=n ? d_meta->sam_br_lens[ch] : 0;
        }
        if (j<n) span->literal[ch][j]=ch ? d_meta->sam_slot_toks[j] : d_meta->sam_graft_toks[j];
    }
    const int kd=min(23,M-1);
    extern __shared__ unsigned w15_proj[];
    if (e3_0 && eng_k_proj && d_q34) {
        #pragma unroll 2
        for (int i=tid; i<2*64*128; i+=256) {
            const int row=i/128;
            auto src=reinterpret_cast<const unsigned*>(row>=64 ? eng_k_proj_56 : eng_k_proj);
            w15_proj[(i%128)*129+row]=src[i%(64*128)];
        }
    }
    __shared__ float e34[256], e56[256], k34[64], k56[64], sw[16], logits[32];
    __shared__ __align__(16) int8_t ei8[256];
    __shared__ float edge[32][33], lp[32];
    __shared__ int child[32][33], parent[32], history[32][5], depth[32];
    __shared__ unsigned path[32];
    __shared__ bool literal[32];
    // Move indirect token and scale gathers off the serial expansion path.
    __shared__ int sub[23][32], full[23][32];
    __shared__ float scales[23][32], scores[23][32], mx0[23], tail0[23];
    for (int i=tid;i<(span ? 32 : kd*32);i+=256) {
        const int j=i>>5, c=i&31, sv=slots[j].sub[c];
        sub[j][c]=sv;
        full[j][c]=sv<0 ? -1 : (d_sub_ids ? d_sub_ids[sv] : sv);
        scales[j][c]=unsigned(sv)<unsigned(V_mk) ? sel_succ_sc[sv] : 0.f;
        scores[j][c]=slots[j].score[c];
    }
    if (tid<(span ? 1 : kd)) { mx0[tid]=slots[tid].mx; tail0[tid]=slots[tid].tail; }
    if (tid<5) history[0][tid]=d_hist_init[tid];
    if (!tid) {
        parent[0]=-1; depth[0]=0; path[0]=1; lp[0]=0.f; literal[0]=true;
        if (w11_counts) ++w11_counts[w11sam::BEAMS];
    }
    __syncthreads();
    // Wide must see neural edge scores before any literal mixture.
    const int sam_n=d_meta && !(exchange && exchange->wide) ? min(w11sam::PATH, d_meta->sam_graft_len) : 0;
    const int match=sam_n>0 ? d_meta->sam_br_lens[0] : 0;
    unsigned long long score_time=0;
    float top=neg;
    int arg=0;
    #pragma unroll 1
    for (int u=0; u<M-1; ++u) {
        unsigned long long t0=0;
        if (markov_ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        // The same parent depth is visible to every warp after the
        // preceding CTA barrier. No slot beyond kd-1 may be indexed.
        const int j=depth[u];
        if (j<kd) {
            // Read the 32 successor rows concurrently with the gated history
            // projection. Four rows per warp, eight signed bytes per lane.
            uint2 w[4];
            float scale[4], unary[4];
            #pragma unroll
            for (int k=0;k<4;++k) {
                int c=wid+8*k, sv=sub[j][c];
                unary[k]=scores[j][c];
                bool trained=unsigned(sv)<unsigned(V_mk) && unary[k]>-1.e20f;
                w[k]=trained ? reinterpret_cast<const uint2*>(sel_succ_i8)[sv*32+lane] : make_uint2(0,0);
                scale[k]=scales[j][c];
            }
            float esc=1.e-8f;
            w9_draft_engram<true>(w15_proj,d_hp,d_q34,d_q56,sel_pred_cb,
                e3_0,e3_1,e4_0,e4_1,e5_0,e5_1,e6_0,e6_1,
                eng_k_proj,eng_k_proj_56,gate_scale,gate_bias,gate_scale_56,gate_bias_56,
                slots_34,slots_56,history[u][0],history[u][1],history[u][2],
                history[u][3],history[u][4],j,tid,e34,e56,k34,k56,sw,ei8,esc);
            __syncthreads();
            uint2 v=reinterpret_cast<const uint2*>(ei8)[lane];
            #pragma unroll
            for (int k=0;k<4;++k) {
                int a=__dp4a(int(w[k].x),int(v.x),0);
                a=__dp4a(int(w[k].y),int(v.y),a);
                a=__reduce_add_sync(all,a);
                if (!lane) logits[wid+8*k]=unary[k]+float(a)*scale[k]*esc;
            }
            __syncthreads();
            if (!wid) {
                if (markov_ns) {
                    unsigned long long t1;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
                    score_time+=t1-t0;
                }
                const int tok=full[j][lane];
                const float z=logits[lane];
                const float mx=fmaxf(eng_warp_max(z),mx0[j]);
                const float mass=eng_warp_sum(__expf(z-mx))+tail0[j]*__expf(mx0[j]-mx);
                const float logp=fminf(0.f,z-mx-logf(fmaxf(mass,1.e-30f)));
                if (span) {
                    // The cooperative kernel also supplies its own full v20
                    // pool. Only the recurrent lane needs these four seeds.
                    float key=logp;
                    #pragma unroll 1
                    for (int r=0;r<4;++r) {
                        int best=w15_argmax(key);
                        if (lane==best) {
                            span->token[r]=tok;
                            span->prior[r]=logp;
                            key=neg;
                        }
                    }
                    if (!lane && markov_ns) *markov_ns=score_time;
                    return;
                }

                // A literal continuation is a point mass mixed with the neural
                // proposal only along its exact prefix. Merge coincident edges.
                const int next=literal[u] && j<sam_n ? d_meta->sam_graft_toks[j] : -1;
                const bool has=unsigned(next)<248000u;
                const float mix=has ? (j ? .72f : (match<6 ? .25f : match<8 ? .40f : .58f)) : 0.f;
                const bool hit=has && next==tok;
                const bool extra=has && !__any_sync(all,hit);
                const float cond=hit ? logf(mix+(1.f-mix)*__expf(logp)) : logp+logf(1.f-mix);
                const float score=tok>=0 && z>-1.e20f ? lp[u]+fminf(0.f,cond) : neg;
                const float other=extra ? lp[u]+logf(mix) : neg;
                edge[u][lane]=score; child[u][lane]=tok;
                if (!lane) { edge[u][32]=other; child[u][32]=next; }
                __syncwarp();
                int c=w15_argmax(score);
                float high=__shfl_sync(all,score,c);
                if (lane==u) {
                    top=fmaxf(high,other);
                    arg=other>high ? 32 : c;
                }
            }
        }
        // Other warps exit with warp zero. No second beam search.
        if (span) return;
        if (!wid) {
            // A leaf at depth kd never entered the frontier. Its lane
            // retains the initial negative sentinel.
            const int p=w15_argmax(top);
            const int ix=__shfl_sync(all,arg,p);
            const float win=__shfl_sync(all,top,p);
            const int id=child[p][ix];
            const int d=depth[p]+1;
            if (lane<5) history[u+1][lane]=lane==4 ? id : history[p][lane+1];
            if (!lane) {
                parent[u+1]=p;
                depth[u+1]=d;
                path[u+1]=path[p] | (1u<<(u+1));
                lp[u+1]=win;
                literal[u+1]=literal[p] && d<=sam_n && id==d_meta->sam_graft_toks[d-1];
                if (literal[u+1] && w11_counts) {
                    ++w11_counts[w11sam::DUAL_NODES];
                    if (match<8) ++w11_counts[w11sam::SHORT_NODES];
                }
                edge[p][ix]=neg;
            }
            __syncwarp();
            // Only the winning parent can have lost its cached maximum.
            const float left=edge[p][lane], alt=edge[p][32];
            const int c=w15_argmax(left);
            const float high=__shfl_sync(all,left,c);
            if (lane==p) {
                top=fmaxf(high,alt);
                arg=alt>high ? 32 : c;
            }
        }
        __syncthreads();
    }
    if (!tid && markov_ns) *markov_ns=score_time;
    // Convert best-first numbering to preorder. The first divergent child
    // orders unrelated paths. Ancestors always precede their descendants.
    // This keeps the primary prefix contiguous and only forks need snapshots.
    static_assert(ENG_MAX_TREE_FORK_SLOTS>=15);
    if (!wid) {
        const bool live=lane<M;
        const int p=live ? parent[lane] : -2;
        const unsigned a=live ? path[lane] : 0u;
        int row=0;
        for (int i=0;i<M;++i) {
            unsigned b=__shfl_sync(all,a,i);
            unsigned diff=a^b;
            row+=((a&b)==b && diff) || ((a&b)!=a && (b&(diff&-diff)));
        }
        const int pr=__shfl_sync(all,row,max(0,p));
        const unsigned sib=__match_any_sync(all,p);
        const unsigned side=__ballot_sync(all,live && (sib&((1u<<lane)-1u)));
        const unsigned forks=__reduce_or_sync(all,p>=0 && __popc(sib)>1 ? (1u<<pr) : 0u);
        unsigned mask=0;
        for (int i=0;i<M;++i) {
            int r=__shfl_sync(all,row,i);
            if (a&(1u<<i)) mask|=1u<<r;
        }
        if (live) {
            if (exchange) {
                // The mapped buffer is read by a stream-ordered host function.
                auto& b=exchange->beam;
                if (!lane) { b.n=M; b.root=0; }
                if (lane<5) b.hist[lane]=history[0][lane];
                b.par[row]=p<0 ? -1 : pr;
                b.tok[row]=history[lane][4];
                b.dep[row]=depth[lane];
                b.lp[row]=lp[lane];
            }
            d_tree_parent[row]=p<0 ? -1 : pr;
            d_tree_depth[row]=depth[lane];
            d_tree_anc_mask[row]=mask;
            d_tree_fork_slot[row]=(forks&(1u<<row)) ? __popc(forks&((1u<<row)-1u)) : -1;
            d_tree_is_branch[row]=int(bool(a&side));
            d_tok_reach[row]=__expf(lp[lane]);
            if (row) {
                const int id=history[lane][4];
                d_draft_toks[row-1]=id;
                if (d_q_ids && d_q_probs && d_q_lens) {
                    d_q_ids[(row-1)*32]=id;
                    d_q_probs[(row-1)*32]=1.;
                    d_q_lens[row-1]=1;
                }
            }
        }
        __syncwarp();
        if (!lane && elapsed_ns) {
            unsigned long long end;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
            *elapsed_ns=end-start;
        }
    }
}
} // namespace q4_eng
