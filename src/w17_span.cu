// SPDX-License-Identifier: Apache-2.0
// Compile this translation unit with Wave 32 arithmetic and ptxas settings.
// The target verifier and all its weights remain outside this proposal path.
#include "w17_span.h"
#include "poe_launch.cuh"
#include "w20_fit.cuh"
#include <cstring>
#include <cstdlib>
#include <array>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
namespace w17span {
using namespace spancast_poe;
static_assert(blocks==96 && NT==256 && U==128 && T==23 && B==4);
static_assert(weightBytes==3194880 && sizeof(BaseSlot)==272 && sizeof(Outputs)==1472);
static constexpr int V=98304;
static constexpr int Shortlist=64;


static void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(std::string("W17 Spancast: ")+cudaGetErrorString(code));
}
struct History {
    int position;
    int ids[4096];
};
struct Buffers {
    History history;
    Tree tree;
    float hp[T][256],q34[T][64],q56[T][64];
    Roots root;
    float side[32][8];
    int rank[32],primary;
    BasePool pure;
    int sub[T][U];
    float base[T][U],ctx[T][384];
    Scratch scratch;
    Outputs out;
    unsigned long long ticks[profileWords],start;
};
struct Profile {
    unsigned long long ns,select;
    int spine,live_slot,slot_nodes;
    unsigned sm[blocks];
};
struct State {
    Tile* w=nullptr;
    Buffers* buf=nullptr;
    Profile *host=nullptr,*device=nullptr;
    History* pinned=nullptr;
    std::map<const int*,Frozen> frozen;
    std::map<const int*,__nv_bfloat162*> transposed;
    std::map<const uint4*,BF*> restored;
    unsigned long long calls=0,samples=0,ns=0,selection=0,slots=0,nodes=0;
};

// Undo the loader's [row/32][K/32][lane] layout once per distinct draft
// head. Each byte of the little-endian scale pair covers 16 E2M1 values.
__device__ __constant__ float w17_span_mag[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
__global__ void w17_span_restore_k(const uint4* q,const uint16_t* scale,float ws2,BF* out) {
    int row=blockIdx.x,k=threadIdx.x;
    int src=(row/32*64+k/4)*32+row%32;
    unsigned packed=reinterpret_cast<const unsigned*>(q)[4*src+(k%4)];
    __nv_fp8_e4m3 sf;
    sf.__x=uint8_t(scale[src]>>((k&2)*4));
    float sc=float(sf)*ws2;
    #pragma unroll
    for(int j=0;j<8;j++) {
        unsigned nibble=(packed>>(4*j))&15;
        float mag=w17_span_mag[nibble&7];
        out[row*F+8*k+j]=__float2bfloat16_rn((nibble&8?-mag:mag)*sc);
    }
}

__global__ void w17_span_stamp_k(Buffers* p) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    p->start=now;
}

__global__ void w18_span_transpose_k(const BF* a,const BF* b,__nv_bfloat162* out) {
    int i=threadIdx.x, j=blockIdx.x;
    auto src=reinterpret_cast<const __nv_bfloat162*>(i<64?a:b);
    out[j*128+i]=src[(i%64)*128+j];
}

#include "w20_dfs.cuh"

// One active sequence. Caller has consumed the preceding verify result by
// this point. Refresh the bounded window outside any captured draft graph.
void Live::history(const int* committed,int n,cudaStream_t stream) {
    if(n<=0)throw std::invalid_argument("PoE needs an anchor");
    const int k=std::min(n,4096);
    auto hist=state->pinned;
    hist->position=k-1;
    std::memcpy(hist->ids,committed+n-k,sizeof(int)*k);
    check(cudaMemcpyAsync(&state->buf->history,hist,sizeof(int)*(k+1),cudaMemcpyHostToDevice,stream));
}

void Live::init(const char* path) {
    int device=0,occ=0;
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop,device));
    check(cudaFuncGetAttributes(&attr,propose));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,propose,NT,0));
    fprintf(stderr,"[W18_DUAL_INIT] K=%d depth=%d alpha=%.2f tau=%.2f SMs=%d cooperative=%d "
            "blocks=%d threads=%d occ=%d registers=%d smem=%zu local=%zu bytes=%d\n",
            Shortlist,T,0.,1.,prop.multiProcessorCount,prop.cooperativeLaunch,
            blocks,NT,occ,attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,weightBytes);
    if (prop.major!=12 || prop.minor!=1 || prop.multiProcessorCount!=48 ||
        !prop.cooperativeLaunch || occ<2)
        throw std::runtime_error("Spancast requires cooperative 96 x 256 launch on 48-SM GB10");
    std::ifstream in(path,std::ios::binary);
    std::vector<char> weight(weightBytes);
    if(!in.read(weight.data(),weightBytes) || in.peek()!=EOF)
        throw std::runtime_error("Invalid Spancast tc3 weight file");
    state=new State{};
    check(configure_once(fit,wide_fit));
    fprintf(stderr,"[W20_POE] tau=%.8f lambda2=%.8f gamma1=%.8f history=4096 rank=wide\n",
            fit.tau,fit.lambda[1],fit.gamma[0]);
    check(cudaHostAlloc(&state->pinned,sizeof(History),cudaHostAllocDefault));
    check(cudaMalloc(&state->w,weightBytes));
    check(cudaMemcpy(state->w,weight.data(),weightBytes,cudaMemcpyHostToDevice));
    check(cudaMalloc(&state->buf,sizeof(Buffers)));
    check(cudaMemset(&state->buf->history,0,sizeof(History)));
    check(cudaHostAlloc(&state->host,sizeof(Profile),cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&state->device,state->host,0));
    roots=&state->buf->root;
    side=&state->buf->side[0][0]; rank=state->buf->rank; primary=&state->buf->primary;
}

void Live::bind(const q4_eng::DrafterModelWeights& w,const BF* embedding,cudaStream_t stream) {
    if(!w.loaded || !w.is_dspark16 || !w.weights_3bit || !w.has_engram56 ||
       w.block_size!=24 || w.engram_slots_34!=524288 || w.engram_slots_56!=524288 ||
       w.selector_rank!=256 || w.engram_gate_dim!=64 || w.draft_vocab_size!=V ||
       w.markov_vocab_size!=V || !w.d_sub_ids || !w.sel_succ_i8 || !w.sel_succ_sc ||
       !w.sel_hidden_proj || !w.eng_q_proj || !w.eng_q_proj_56 ||
       !w.sel_pred_cb || !w.eng_k_proj || !w.eng_k_proj_56 || !w.lm32k_q || !w.lm32k_s || !embedding)
        throw std::runtime_error("Incompatible Spancast specialist");
    for(auto e:w.eng_tables) if(!e) throw std::runtime_error("Missing v20 Engram");
    std::vector<int> ids(V);
    check(cudaMemcpy(ids.data(),w.d_sub_ids,V*sizeof(int),cudaMemcpyDeviceToHost));
    std::vector<unsigned char> seen(q4_eng::Q4Plan::VOCAB_SIZE);
    for(int tok:ids) if(unsigned(tok)>=seen.size() || seen[tok]++)
        throw std::runtime_error("Invalid v20 vocabulary");
    BF*& lm=state->restored[w.lm32k_q];
    if(!lm) {
        check(cudaMalloc(&lm,size_t(V)*F*sizeof(BF)));
        w17_span_restore_k<<<V,256,0,stream>>>(w.lm32k_q,w.lm32k_s,w.lm32k_ws2,lm);
        check(cudaGetLastError());
    }
    Frozen f{embedding,lm,w.d_sub_ids,w.sel_succ_i8,w.sel_succ_sc,w.sel_pred_cb};
    for(int i=0;i<8;++i) f.e[i]=w.eng_tables[i];
    f.k[0]=w.eng_k_proj; f.k[1]=w.eng_k_proj_56;
    f.gate[0]=w.eng_gate_scale; f.gate[1]=w.eng_gate_bias;
    f.gate[2]=w.eng_gate_scale_56; f.gate[3]=w.eng_gate_bias_56;
    state->frozen[w.d_sub_ids]=f;
    auto& tr=state->transposed[w.d_sub_ids];
    if(!tr) check(cudaMalloc(&tr,128*128*sizeof(*tr)));
    w18_span_transpose_k<<<128,128,0,stream>>>(f.k[0],f.k[1],tr);
    check(cudaGetLastError());
    fprintf(stderr,"[W18_DUAL_BIND] specialist=%s distinct_heads=%zu\n",
            w.dspark_src_dir.c_str(),state->restored.size());
}

void Live::launch(const q4_eng::DrafterModelWeights& w,const BF* z,const int* hist,
                  const int* sub,const float* base,const float* hp,const float* q34,const float* q56,
                  const void* slots,int m,int depth,TreeOutput dst,cudaStream_t stream,bool profile) {
    auto p=state->buf;
    auto f=state->frozen.at(w.d_sub_ids);
    if(profile) w17_span_stamp_k<<<1,1,0,stream>>>(p);
    project<<<72+depth,256,0,stream>>>(z,w.sel_hidden_proj,w.eng_q_proj,w.eng_q_proj_56,
            p->ctx[0],p->hp[0],p->q34[0],p->q56[0],sub,base,p->sub[0],p->base[0]);
    auto wt=state->w;
    Inputs a{z,p->pure.tok+1,p->pure.lp+1,hist,p->sub[0],p->ctx[0],p->base[0]};
    Scratch* tmp=&p->scratch;
    Outputs* out=&p->out;
    float* trace=nullptr;
    unsigned long long* ticks=profile?p->ticks:nullptr;
    int k=Shortlist;
    float alpha=0.f,tau=1.f;
    BaseInputs v{static_cast<const BaseSlot*>(slots),p->hp[0],p->q34[0],p->q56[0],state->transposed.at(w.d_sub_ids)};
    BasePool* pure=&p->pure;
    void* args[]={&wt,&a,&f,&tmp,&out,&trace,&ticks,&k,&alpha,&tau,&depth,&v,&pure};
    seed<<<1,256,0,stream>>>(a,f,v,tmp,pure,trace);
    check(cudaLaunchCooperativeKernel((void*)propose,dim3(blocks),dim3(NT),args,0,stream));
    int* hits=&tmp->path[0][0];
    recall<<<Neural,128,0,stream>>>(pure,out,p->history.ids,&p->history.position,hits,depth);
    rank_tree<<<1,512,0,stream>>>(pure,out,p->history.ids,&p->history.position,hits,&p->tree,depth);
    w20_dfs_k<<<1,128,0,stream>>>(p,m,dst,profile?state->device:nullptr);
    check(cudaGetLastError());
}
void Live::observe(bool profile) {
    ++state->calls;
    if(!profile) return;
    const auto& p=*state->host;
    std::map<unsigned,int> counts;
    for(unsigned sm:p.sm) ++counts[sm];
    if(counts.size()!=48) throw std::runtime_error("Spancast physical SM count mismatch");
    for(auto c:counts) if(c.second!=2) throw std::runtime_error("Spancast CTA residency mismatch");
    ++state->samples;
    state->ns+=p.ns;
    state->selection+=p.select;
    state->slots+=p.live_slot;
    state->nodes+=p.slot_nodes;
    fprintf(stderr,"[W18_DUAL_STEP] call=%llu ns=%llu select_ns=%llu physical_sms=%zu ctas_per_sm=2 "
            "spine=%d live=%d slot_nodes=%d\n",state->calls,p.ns,p.select,counts.size(),
            p.spine,p.live_slot,p.slot_nodes);
}
void Live::report(long long expected) const {
    if(!state) return;
    if(state->calls!=static_cast<unsigned long long>(expected))
        throw std::runtime_error("Spancast and tree call counts differ");
    double denom=1000.*std::max(1ull,state->samples);
    fprintf(stderr,"[W18_DUAL] calls=%llu profiled=%llu mean_us=%.4f select_us=%.4f live=%llu slot_nodes=%llu\n",
            state->calls,state->samples,state->ns/denom,state->selection/denom,state->slots,state->nodes);
}
void Live::reset() { if(state) state->calls=state->samples=state->ns=state->selection=state->slots=state->nodes=0; }
void Live::destroy() {
    if(!state) return;
    for(auto item:state->restored) cudaFree(item.second);
    for(auto item:state->transposed) cudaFree(item.second);
    cudaFree(state->buf); cudaFree(state->w); cudaFreeHost(state->host); cudaFreeHost(state->pinned);
    delete state; state=nullptr; roots=nullptr; side=nullptr; rank=primary=nullptr;
}
} // namespace w17span
