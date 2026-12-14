// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w9_draft.cuh"
#include "w16_pipeline.cuh"

namespace q4_eng {
// TP1 DSpark. The 256 candidates for each slot depend only on the masked
// backbone and the committed prefix. Recompute all 256 Markov terms after
// each sampled predecessor. The retained 32, not the whole vocabulary, are
// the support of q. No filtering or pruning is allowed after the race.
// Launch one 256-thread block with W9_DRAFT_SMEM bytes of dynamic storage.
__global__ void __launch_bounds__(256,1) w20_shortlist_k(
    const DrHeadMeta* __restrict__ meta,
    const int* __restrict__ candidates,const float* __restrict__ unary,
    const int* __restrict__ sub_ids,const int8_t* __restrict__ succ,
    const float* __restrict__ scales,const int* __restrict__ init,
    int* __restrict__ history,int* __restrict__ drafts,int* __restrict__ ids,
    double* __restrict__ probs,int* __restrict__ lens,float* __restrict__ selected,
    float* __restrict__ confidence,int depth,int vocab,int trained,DsEngramFuseArgs e) {
    constexpr unsigned all=0xffffffffu;
    int t=threadIdx.x,w=t>>5,l=t&31;
    extern __shared__ unsigned projection[];
    __shared__ float e34[256],e56[256],k34[64],k56[64],sw[16];
    __shared__ __align__(16) int8_t ei8[256];
    __shared__ int hist[5],sub[256];
    __shared__ float base[256],scale[256],score[256];
    __shared__ uint64_t rank0[256],rank1[128];
    if(t<5)hist[t]=init[t];
    // W9 transpose. 128 pairs x 129 columns with the last column unused.
    #pragma unroll 2
    for(int i=t;i<128*128;i+=256) {
        int row=i>>7,pair=i&127;
        auto p=row<64?e.eng_k_proj:e.eng_k_proj_56;
        projection[pair*129+row]=reinterpret_cast<const unsigned*>(p)[i&8191];
    }
    const uint64_t key=meta->seed^0x747265652d6c6576ULL,draw=meta->step_idx;
    const double temp=double(meta->temperature);
    __syncthreads();

    #pragma unroll 1
    for(int j=0;j<depth;++j) {
        const int sv=candidates[256*j+t];
        float uv=unary[256*j+t];
        bool valid=unsigned(sv)<unsigned(vocab) && isfinite(uv) && uv>-1.e20f;
        sub[t]=valid?sv:-1;
        base[t]=valid?uv:-1.e30f;
        scale[t]=valid && sv<trained?scales[sv]:0.f;
        float esc=1.e-8f;
        w9_draft_engram<true>(projection,e.d_hp,e.d_q34,e.d_q56,e.sel_pred_cb,
            e.e3_0,e.e3_1,e.e4_0,e.e4_1,e.e5_0,e.e5_1,e.e6_0,e.e6_1,
            e.eng_k_proj,e.eng_k_proj_56,e.gate_scale,e.gate_bias,e.gate_scale_56,
            e.gate_bias_56,e.slots_34,e.slots_56,hist[0],hist[1],hist[2],hist[3],hist[4],
            j,t,e34,e56,k34,k56,sw,ei8,esc);
        __syncthreads();
        uint2 v=reinterpret_cast<const uint2*>(ei8)[l];
        // All lanes of a warp visit the same candidate. Each lane reads
        // eight signed bytes and reduces two exact INT8 dot products.
        #pragma unroll 8
        for(int g=0;g<32;++g) {
            int c=32*w+g,s=sub[c];
            uint2 a=unsigned(s)<unsigned(trained)
                ?reinterpret_cast<const uint2*>(succ)[32*s+l]:make_uint2(0,0);
            int acc=__dp4a(int(a.x),int(v.x),0);
            acc=__dp4a(int(a.y),int(v.y),acc);
            acc=__reduce_add_sync(all,acc);
            if(!l)score[c]=base[c]+float(acc)*scale[c]*esc;
        }
        __syncthreads();

        // Eight independently sorted pages. Three pairwise merge rounds
        // keep exactly 32 candidates each. Ping-pong prevents WAR hazards.
        const float z=score[t];
        rank0[t]=eng_warp_bitonic_desc32(
            pack_max_val_id(isfinite(z)?z:-1.e30f,unsigned(t)),l);
        __syncthreads();
        if(w<4)rank1[t]=eng_warp_merge_top32_desc(rank0[2*w*32+l],rank0[2*w*32+32+l],l);
        __syncthreads();
        if(w<2)rank0[t]=eng_warp_merge_top32_desc(rank1[2*w*32+l],rank1[2*w*32+32+l],l);
        __syncthreads();
        if(w==0) {
            uint64_t best=eng_warp_merge_top32_desc(rank0[l],rank0[32+l],l);
            int s=sub[unsigned(best)];
            int id=unsigned(s)<unsigned(vocab)?sub_ids[s]:-1;
            float logit=unpack_packed_val(best);
            // Select a valid independent proposal *before* the draw even
            // if an upstream shortlist is incomplete or contains aliases.
            bool usable=unsigned(id)<unsigned(Q4Plan::VOCAB_SIZE) && logit>-1.e20f;
            unsigned equal=__match_any_sync(all,id);
            if(!__all_sync(all,usable && __popc(equal)==1)) { id=l; logit=0.f; }
            double peak=double(__shfl_sync(all,logit,0));
            double mass=fmax(0x1p-500,exp((double(logit)-peak)/temp)),sum=mass;
            #pragma unroll
            for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(all,sum,d);
            double q=mass/sum;
            ids[j*32+l]=id;
            probs[j*32+l]=q;
            // Match detail::key for the spine, so the next engram is
            // conditioned on the very same token that T-Lev will propose.
            uint4 r=philox4x32_10(key,draw,(uint64_t(l)<<32)|uint64_t(4*j));
            double u=(double((uint64_t(r.x)<<20)|(r.y>>12))+.5)*0x1p-52;
            double mine=log(-log(u))-log(q),winner=mine;
            #pragma unroll
            for(int d=16;d;d>>=1)winner=fmin(winner,__shfl_xor_sync(all,winner,d));
            int index=__ffs(__ballot_sync(all,mine==winner))-1;
            int tok=__shfl_sync(all,id,index);
            double prob=__shfl_sync(all,q,index);
            if(!l) {
                lens[j]=32;
                drafts[j]=tok;
                selected[j]=float(prob);
                if(confidence)confidence[j]=float(prob);
                hist[0]=hist[1]; hist[1]=hist[2]; hist[2]=hist[3];
                hist[3]=hist[4]; hist[4]=tok;
            }
        }
        __syncthreads();
    }
    if(t<5)history[t]=hist[t];
}

// The caller selects the no-graft, no-TAGE, single-pass stochastic route.
// Use only with 1..23 slots, a complete WideEngram-56 checkpoint, and
// vocabulary 98304. Set the dynamic shared-memory limit at model init.
template<class Engine>
inline void w20_shortlist(Engine& e,const __nv_bfloat16* pred,int depth,float bias) {
    auto& d=e.drafter;
    const int vocab=d.draft_vocab_size,trained=d.markov_vocab_size;
    const int blocks=vocab/256;
    cudaStream_t stream=e.stream;
    ENG_CUDA_CHECK(cudaEventRecord(e.ev_moe_fork,stream));
    ENG_CUDA_CHECK(cudaStreamWaitEvent(e.aux_stream,e.ev_moe_fork,0));
    q4_dspark_prep_slot_projs_k<<<dim3(depth,384),128,0,e.aux_stream>>>(
        pred,d.sel_hidden_proj,d.eng_q_proj,d.eng_q_proj_56,e.d_ds_hp,e.d_ds_q34,e.d_ds_q56,depth);
    ENG_CUDA_CHECK(cudaEventRecord(e.ev_moe_join,e.aux_stream));
    prescale_bf16_to_h2_k<<<depth,256,0,stream>>>(pred,e.dr_conv_h2,e.dr_conv_sc,depth,2048);
    if(depth>16) w9_draft_unary_k<3><<<blocks,256,0,stream>>>(
        e.dr_conv_h2,e.dr_conv_sc,d.lm32k_q,d.lm32k_s,e.d_ds_sl_blk_ids,e.d_ds_sl_blk_vals,
        e.d_ds_sl_blk_max,e.d_ds_sl_blk_sum,depth,vocab,2048,d.lm32k_ws2,trained,bias);
    else w9_draft_unary_k<2><<<blocks,256,0,stream>>>(
        e.dr_conv_h2,e.dr_conv_sc,d.lm32k_q,d.lm32k_s,e.d_ds_sl_blk_ids,e.d_ds_sl_blk_vals,
        e.d_ds_sl_blk_max,e.d_ds_sl_blk_sum,depth,vocab,2048,d.lm32k_ws2,trained,bias);
    e.w16_stamp(w16p::Unary);
    w8_stable_shortlist_k<<<depth,256,0,stream>>>(
        e.d_ds_sl_blk_ids,e.d_ds_sl_blk_vals,e.d_ds_sl_blk_max,e.d_ds_sl_blk_sum,
        e.d_ds_sl_sub256,e.d_ds_sl_uval256,e.d_ds_sl_tail_max,e.d_ds_sl_tail_sum,0,blocks);
    ENG_CUDA_CHECK(cudaStreamWaitEvent(stream,e.ev_moe_join,0));
    e.w16_stamp(w16p::Shortlist);
    DsEngramFuseArgs a{};
    a.d_hp=e.d_ds_hp; a.d_q34=e.d_ds_q34; a.d_q56=e.d_ds_q56; a.sel_pred_cb=d.sel_pred_cb;
    a.e3_0=d.eng_tables[0]; a.e3_1=d.eng_tables[1]; a.e4_0=d.eng_tables[2]; a.e4_1=d.eng_tables[3];
    a.e5_0=d.eng_tables[4]; a.e5_1=d.eng_tables[5]; a.e6_0=d.eng_tables[6]; a.e6_1=d.eng_tables[7];
    a.eng_k_proj=d.eng_k_proj; a.eng_k_proj_56=d.eng_k_proj_56;
    a.gate_scale=d.eng_gate_scale; a.gate_bias=d.eng_gate_bias;
    a.gate_scale_56=d.eng_gate_scale_56; a.gate_bias_56=d.eng_gate_bias_56;
    a.slots_34=d.engram_slots_34; a.slots_56=d.engram_slots_56;
    e.w16_stamp(w16p::Beam);
    w20_shortlist_k<<<1,256,W9_DRAFT_SMEM,stream>>>(
        e.d_hm,e.d_ds_sl_sub256,e.d_ds_sl_uval256,d.d_sub_ids,d.sel_succ_i8,d.sel_succ_sc,
        e.d_ds_hist_init,e.d_ds_hist_cur,e.d_draft_toks,e.d_q_ids,e.d_q_probs,e.d_q_lens,
        e.d_dr_top1_probs,e.d_dr_conf_probs,depth,vocab,trained,a);
    e.w16_stamp(w16p::Tree);
}
} // namespace q4_eng
