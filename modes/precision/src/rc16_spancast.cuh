#pragma once
#include "spancast_v28_dualpool_gb10.cuh"
#include "poe_launch.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include "q4_weight_loader.h"
#include <cuda_fp8.h>
#include <fstream>
#include <stdexcept>
#include <vector>

// One request at a time, same stream as the W9 head and tree writer.
// The root distribution is taken directly from the original W9 beam.
namespace rc16span {
using namespace spancast_dual;
struct Pools {
    Outputs out;
    BasePool pure;
};
struct Packet {
    int root[8];
    float prior[8];
    int sub[T*U];
    float ctx[T*384], base[T*U];
    Outputs out;
    BasePool pure;
    int rank[32];
    float side[32][8];
};
static_assert(offsetof(Packet,pure)-offsetof(Packet,out)==sizeof(Outputs) &&
              sizeof(Pools)==sizeof(Outputs)+sizeof(BasePool));

// The dual W9 backbone reads pairs across all 128 output channels.
// Preserve exact BF16 values, transpose once per resident specialist.
__global__ void transpose_keys(__nv_bfloat162* dst,const BF* k34,const BF* k56) {
    int row=blockIdx.x,pair=threadIdx.x;
    const BF* src=row<64?k34:k56;
    dst[pair*128+row]=reinterpret_cast<const __nv_bfloat162*>(src)[(row%64)*128+pair];
}

// Inverse of quantize_bf16_to_warp32_nvfp4_u4 for the frozen *draft* head.
// Retain the BF16 restoration across graph replays.
__global__ void restore(BF* lm,const uint4* q,const uint16_t* s,float global) {
    int r=blockIdx.x, gp=threadIdx.x;
    int j=((r/32)*64+gp)*32+r%32;
    uint4 bits=q[j];
    const float mag[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    #pragma unroll
    for(int b=0;b<2;b++) {
        __nv_fp8_e4m3 sc;
        sc.__x=static_cast<unsigned char>(s[j]>>(8*b));
        float scale=float(sc)*global;
        #pragma unroll
        for (int i=0;i<16;i++) {
            int nib=(reinterpret_cast<unsigned*>(&bits)[2*b+i/8]>>(4*(i%8)))&15;
            lm[r*F+gp*32+16*b+i]=__float2bfloat16_rn((nib&8?-scale:scale)*mag[nib&7]);
        }
    }
}

// W8's 256 retained unary IDs are unordered. Sort by score with a fixed ID
// tie break, then pack the best 64 and the two Engram queries for v28.
__global__ void pack(Packet* a,const int* sub,const float* raw,
                     const float* hp,const float* q34,const float* q56) {
    int j=blockIdx.x,l=threadIdx.x;
    a->ctx[j*384+l]=float(__float2bfloat16_rn(hp[j*256+l]));
    if (l<64) {
        a->ctx[j*384+256+l]=q34[64*j+l];
        a->ctx[j*384+320+l]=q56[64*j+l];
    }
    __shared__ int idx[256];
    __shared__ float score[256];
    int id=sub[j*256+l];
    float v=raw[j*256+l];
    #pragma unroll
    for (int n=2;n<=256;n*=2) {
        #pragma unroll
        for (int h=n/2;h;h/=2) {
            idx[l]=id; score[l]=v;
            __syncthreads();
            int other=idx[l^h];
            float y=score[l^h];
            bool higher=y>v || (y==v && other<id);
            if (higher==((bool(l&n))==(bool(l&h)))) { id=other; v=y; }
            __syncthreads();
        }
    }
    if(l<64) { a->sub[j*U+l]=id; a->base[j*U+l]=v; }
}

namespace poe=spancast_poe;
struct PoeHistory {
    int pos;
    int tokens[4096];
};
struct PoeWork {
    PoeHistory history;
    poe::Scratch scratch;
    poe::BasePool pure;
    poe::Outputs recurrent;
    poe::Tree tree;
};

// Reorder only the first m ranked offers into DFS order for the GDN fork
// stack. Sibling order follows the original rank. Anchor and ancestors
// are included in each mask. No proposal scores enter token acceptance.
__global__ void install_poe(const poe::Tree* tree, Packet* pkt, int m,
    int* draft, int* parent, int* depth, uint64_t* ancestors, int* snap,
    int* branch, float* reach) {
    constexpr unsigned all=0xffffffffu;
    int i=threadIdx.x;
    bool valid=i<m;
    unsigned path=valid ? tree->ancestors[i] : 0;
    int pred=valid ? tree->par[i] : -2;
    int row=0;
    for(int j=0;j<m;++j) {
        unsigned b=__shfl_sync(all,path,j),diff=path^b;
        row+=((path&b)==b && diff) || ((path&b)!=path && (b&(diff&-diff)));
    }
    int prow=__shfl_sync(all,row,max(0,pred));
    unsigned siblings=__match_any_sync(all,pred);
    unsigned side=__ballot_sync(all,valid && (siblings&((1u<<i)-1u)));
    unsigned forks=__reduce_or_sync(all,pred>=0 && __popc(siblings)>1 ? 1u<<prow : 0u);
    unsigned mask=0;
    for(int j=0;j<m;++j) {
        int r=__shfl_sync(all,row,j);
        if(path&(1u<<j)) mask|=1u<<r;
    }
    if(valid) {
        parent[row]=i ? prow : -1;
        depth[row]=tree->dep[i];
        ancestors[row]=mask;
        snap[row]=(forks&(1u<<row)) ? __popc(forks&((1u<<row)-1u)) : -1;
        branch[row]=int(bool(path&side));
        reach[row]=tree->reach[i];
        pkt->rank[row]=i;
        for(int j=0;j<8;++j) pkt->side[row][j]=tree->side[i][j];
        if(i) draft[row-1]=tree->tok[i];
    }
}

struct Runtime {
    // The proposer still produces D23. Only its parent-closed prefix enters
    // the verifier. A zero setting preserves the phase-dependent RC19 policy.
    int tree_width=0;
    int width(int cap,bool code) const {
        return tree_width ? tree_width : (work && !code ? 16 : cap);
    }
    PoeHistory* hist=nullptr;
    PoeWork* work=nullptr;
    // Only the single-stream greedy path owns this workspace. The next
    // upload follows the prior verifier sync. Never retain a request's
    // history as retrieval data for any other request.
    void stage(const std::vector<int>& committed,cudaStream_t st) {
        if(committed.empty()) throw std::logic_error("missing PoE anchor");
        const size_t n=std::min<size_t>(4096,committed.size());
        hist->pos=int(n)-1;
        std::copy_n(committed.end()-n,n,hist->tokens);
        ENG_CUDA_CHECK(cudaMemcpyAsync(&work->history,hist,sizeof(int)*(1+n),
                                       cudaMemcpyHostToDevice,st));
    }
    void configure_poe(const char* schedule_path) {
        auto read=[](const char* path,void* dest,size_t bytes) {
            if(!path || !*path) throw std::invalid_argument("missing PoE coefficients");
            std::ifstream f(path,std::ios::binary|std::ios::ate);
            if(!f || f.tellg()!=std::streamoff(bytes) ||
               !f.seekg(0).read(static_cast<char*>(dest),bytes))
                throw std::runtime_error(std::string("invalid PoE file ")+path);
        };
        poe::Schedule cfg{};
        float coeff[40]{};
        read(schedule_path,&cfg,sizeof(cfg));
        read(std::getenv("Q4_RC19_WIDE"),coeff,sizeof(coeff));
        ENG_CUDA_CHECK(poe::configure_once(cfg,coeff));
        ENG_CUDA_CHECK(cudaMalloc(&work,sizeof(PoeWork)));
        ENG_CUDA_CHECK(cudaMemset(work,0,sizeof(PoeWork)));
        ENG_CUDA_CHECK(cudaMallocHost(&hist,sizeof(PoeHistory)));
        if (const char* mode=std::getenv("Q4_RC20_TREE")) {
            const std::string value(mode);
            if(value=="20") tree_width=20;
            else if(value=="24") tree_width=24;
            else if(value!="0") throw std::invalid_argument("Q4_RC20_TREE must be 0, 20 or 24");
        }
        fprintf(stderr,"[RC19 PoE] D23 K64 tau=%.9g greedy %s\n",cfg.tau,
            tree_width==20 ? "all phases 20->10" : tree_width==24 ? "all phases 24->14->10" :
            "code 24->14->10, prose 16->12->8");
    }
    Tile* tiles=nullptr;
    Packet* packet=nullptr;
    Pools* host=nullptr;
    Scratch* scratch=nullptr;
    std::vector<__nv_bfloat162*> keys;
    std::vector<BF*> heads;
    int depth=23;
    bool direct=false;
    void init(const char* path,int n,int d) {
        if(d!=T) throw std::invalid_argument("Dual-pool Spancast requires Q4_SPANCAST_DEPTH=23");
        depth=d;
        direct=std::getenv("Q4_RC18_GPU_DUAL") && atoi(std::getenv("Q4_RC18_GPU_DUAL"))==1;
        const char* poe_path=std::getenv("Q4_RC19_POE");
        if(poe_path && !direct) throw std::invalid_argument("PoE requires Q4_RC18_GPU_DUAL=1");
        if(direct && !poe_path) fprintf(stderr,"[RC18 Spancast] Wave 18 GPU selector, D23, device rank and side features\n");
        int dev,occ;
        cudaDeviceProp prop{};
        ENG_CUDA_CHECK(cudaGetDevice(&dev));
        ENG_CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));
        ENG_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,propose,NT,0));
        if(!prop.cooperativeLaunch || prop.multiProcessorCount!=48 || occ<2)
            throw std::runtime_error("v28 requires 48 SMs, cooperative launch and >=2 active CTAs/SM");
        if(poe_path) configure_poe(poe_path);
        std::ifstream file(path,std::ios::binary | std::ios::ate);
        std::vector<char> blob(weightBytes);
        if(!file || file.tellg()!=weightBytes || !file.seekg(0).read(blob.data(),blob.size()))
            throw std::runtime_error("Cannot read Q4_SPANCAST_V28 TC3 weights");
        ENG_CUDA_CHECK(cudaMalloc(&tiles,weightBytes));
        ENG_CUDA_CHECK(cudaMemcpy(tiles,blob.data(),weightBytes,cudaMemcpyHostToDevice));
        ENG_CUDA_CHECK(cudaMalloc(&packet,sizeof(Packet)));
        ENG_CUDA_CHECK(cudaMemset(packet,0,sizeof(Packet)));
        ENG_CUDA_CHECK(cudaMallocHost(&host,sizeof(Pools)));
        ENG_CUDA_CHECK(cudaMalloc(&scratch,sizeof(Scratch)));
        keys.assign(n,nullptr);
        heads.assign(n,nullptr);
        fprintf(stderr,"[RC17 Spancast dual pool] v20+v28 K64 D%d SMs=%d occupancy=%d scratch=%zu TC3=%s\n",
                depth,prop.multiProcessorCount,occ,sizeof(Scratch),path);
    }
    void bind(int slot,const q4_eng::DrafterModelWeights& w,cudaStream_t st) {
        if(w.block_size!=24 || w.draft_vocab_size!=98304 || w.markov_vocab_size!=98304 ||
           !w.has_engram56 || w.engram_slots_34!=524288 || w.engram_slots_56!=524288 ||
           w.selector_rank!=256 || w.engram_gate_dim!=64 || !w.lm32k_q || !w.lm32k_s ||
           !w.eng_k_proj || !w.eng_k_proj_56)
            throw std::invalid_argument("Spancast requires native v20 98K Engram-56 weights");
        ENG_CUDA_CHECK(cudaMalloc(&heads.at(slot),98304ull*F*sizeof(BF)));
        ENG_CUDA_CHECK(cudaMalloc(&keys.at(slot),128*128*sizeof(__nv_bfloat162)));
        transpose_keys<<<128,128,0,st>>>(keys[slot],w.eng_k_proj,w.eng_k_proj_56);
        restore<<<98304,64,0,st>>>(heads[slot],w.lm32k_q,w.lm32k_s,w.lm32k_ws2);
        ENG_CUDA_CHECK(cudaGetLastError());
    }
    template<class Slot>
    void launch(int slot,const q4_eng::DrafterModelWeights& w,const BF* emb,const BF* z,
                const int* hist,const int* sub,const float* raw,const float* hp,
                const float* q34,const float* q56,const Slot* slots,cudaStream_t st) {
        static_assert(sizeof(Slot)==sizeof(BaseSlot) && alignof(Slot)==alignof(BaseSlot) &&
                      offsetof(Slot,sub)==offsetof(BaseSlot,sub) &&
                      offsetof(Slot,score)==offsetof(BaseSlot,score) &&
                      offsetof(Slot,mx)==offsetof(BaseSlot,mx) &&
                      offsetof(Slot,tail)==offsetof(BaseSlot,tail));
        pack<<<T,256,0,st>>>(packet,sub,raw,hp,q34,q56);
        Inputs a{z,packet->root,packet->prior,hist,packet->sub,packet->ctx,packet->base};
        Frozen f{emb,heads.at(slot),w.d_sub_ids,w.sel_succ_i8,w.sel_succ_sc,w.sel_pred_cb};
        for(int i=0;i<8;i++) f.e[i]=w.eng_tables[i];
        f.k[0]=w.eng_k_proj; f.k[1]=w.eng_k_proj_56;
        f.gate[0]=w.eng_gate_scale; f.gate[1]=w.eng_gate_bias;
        f.gate[2]=w.eng_gate_scale_56; f.gate[3]=w.eng_gate_bias_56;
        int k=64;
        float alpha=0.f,tau=1.f;
        BaseInputs v{reinterpret_cast<const BaseSlot*>(slots),hp,q34,q56,keys.at(slot)};
        BasePool* pure=&packet->pure;
        Outputs* out=&packet->out;
        float* trace=nullptr;
        unsigned long long* ticks=nullptr;
        void* args[]={&tiles,&a,&f,&scratch,&out,&trace,&ticks,&k,&alpha,&tau,&depth,&v,&pure};
        ENG_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)propose,dim3(blocks),dim3(NT),args,0,st));
    }
    template<class Slot>
    void launch_poe(int slot,const q4_eng::DrafterModelWeights& w,const BF* emb,const BF* z,
                const int* hist5,const int* sub,const float* raw,float* hp,
                float* q34,float* q56,const Slot* slots,cudaStream_t st) {
        static_assert(poe::weightBytes==weightBytes && poe::U==U && poe::T==T);
        static_assert(sizeof(Slot)==sizeof(poe::BaseSlot) && alignof(Slot)==alignof(poe::BaseSlot) &&
                      offsetof(Slot,sub)==offsetof(poe::BaseSlot,sub) &&
                      offsetof(Slot,score)==offsetof(poe::BaseSlot,score) &&
                      offsetof(Slot,mx)==offsetof(poe::BaseSlot,mx) &&
                      offsetof(Slot,tail)==offsetof(poe::BaseSlot,tail));
        poe::Frozen f{emb,heads.at(slot),w.d_sub_ids,w.sel_succ_i8,w.sel_succ_sc,w.sel_pred_cb};
        for(int i=0;i<8;++i) f.e[i]=w.eng_tables[i];
        f.k[0]=w.eng_k_proj; f.k[1]=w.eng_k_proj_56;
        f.gate[0]=w.eng_gate_scale; f.gate[1]=w.eng_gate_bias;
        f.gate[2]=w.eng_gate_scale_56; f.gate[3]=w.eng_gate_bias_56;
        poe::Step p{z,w.sel_hidden_proj,w.eng_q_proj,w.eng_q_proj_56,sub,raw,
            reinterpret_cast<const poe::BaseSlot*>(slots),keys.at(slot),hist5,
            work->history.tokens,&work->history.pos,hp,q34,q56,packet->ctx,packet->base,
            packet->sub,&work->scratch,&work->pure,&work->recurrent,&work->tree};
        ENG_CUDA_CHECK(poe::launch(p,f,reinterpret_cast<const poe::Tile*>(tiles),st));
    }
    void close() {
        if(hist) cudaFreeHost(hist);
        if(work) cudaFree(work);
        if(tiles) cudaFree(tiles);
        if(packet) cudaFree(packet);
        if(host) cudaFreeHost(host);
        for(auto k:keys) if(k) cudaFree(k);
        if(scratch) cudaFree(scratch);
        for(auto h:heads) if(h) cudaFree(h);
    }
};
} // namespace rc16span
