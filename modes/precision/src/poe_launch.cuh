// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "poe_selector.cuh"
namespace spancast_poe {
// One translation unit. Call configure_once before graph capture per device.
// Read poe.f32 and wide.f32 into the two host objects without conversion.
// A caller using a partition must verify at least 48 SMs on its own stream.
inline cudaError_t configure_once(const Schedule& cfg,const float (&coeff)[40]) {
    static_assert(sizeof(Schedule)==39*sizeof(float));
    if(!(cfg.tau>0.f && cfg.tau<=2.f))return cudaErrorInvalidValue;
    int occ=0;
    auto err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,propose,NT,0);
    if(err!=cudaSuccess)return err;
    if(occ<2)return cudaErrorCooperativeLaunchTooLarge;
    err=cudaMemcpyToSymbol(schedule,&cfg,sizeof(cfg));
    if(err!=cudaSuccess)return err;
    return cudaMemcpyToSymbol(wide,coeff,sizeof(coeff));
}
// All mutable fields are request-private device buffers. Reuse the Wave 31
// allocations. val may point at the dead blocked unary scratch after W9.
struct Step {
    const BF *norm,*hidden_proj,*q34_proj,*q56_proj;
    const int *ids;
    const float *uv;
    const BaseSlot *slots;
    const __nv_bfloat162 *transpose;
    const int *hist5,*committed,*position;
    float *hp,*q34,*q56,*ctx,*val;
    int *sub;
    Scratch *tmp;
    BasePool *pure;
    Outputs *rec;
    Tree *tree;
};
// norm begins at forecast 1. committed[*position] must already be the
// anchor. The verifier is responsible for sampling, acceptance and commit.
inline cudaError_t launch(Step p,Frozen f,const Tile* w,cudaStream_t st) {
    project<<<95,256,0,st>>>(p.norm,p.hidden_proj,p.q34_proj,p.q56_proj,
        p.ctx,p.hp,p.q34,p.q56,p.ids,p.uv,p.sub,p.val);
    Inputs input{p.norm,p.pure->tok+1,p.pure->lp+1,p.hist5,p.sub,p.ctx,p.val};
    BaseInputs v{p.slots,p.hp,p.q34,p.q56,p.transpose};
    float* trace=nullptr;
    unsigned long long* ticks=nullptr;
    seed<<<1,256,0,st>>>(input,f,v,p.tmp,p.pure,trace);
    int K=64,depth=T;
    float alpha=0.f,tau=1.f;
    void* args[]={&w,&input,&f,&p.tmp,&p.rec,&trace,&ticks,&K,&alpha,&tau,&depth,&v,&p.pure};
    auto code=cudaLaunchCooperativeKernel((void*)propose,dim3(blocks),dim3(NT),args,0,st);
    if(code!=cudaSuccess)return code;
    if(p.tree) {
        int* hits=&p.tmp->path[0][0];
        recall<<<Neural,128,0,st>>>(p.pure,p.rec,p.committed,p.position,hits);
        rank_tree<<<1,512,0,st>>>(p.pure,p.rec,p.committed,p.position,hits,p.tree);
    }
    return cudaPeekAtLastError();
}
} // namespace spancast_poe
