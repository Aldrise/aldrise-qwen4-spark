// SPDX-License-Identifier: Apache-2.0
// Build this translation unit with IEEE defaults. The two proof stages and
// the scalar BF16 reference have an explicit FP32 round-to-nearest contract.
#include "w19_stoch.h"
#include "stoch_lm_cert.cuh"
#include "stoch_tree_verify_0tv.cuh"
#include "w81_full_sampling.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
namespace w19st {
using aldrise_cert::Bank;
using aldrise_lm::Work;
using aldrise_lm::D;
using aldrise_lm::V;
constexpr int Max=192, K=64;

struct Stats {
    unsigned rows, oracle, id_errors, score_errors, probability_errors, invalid_rows;
    unsigned calls, trees, linear, leviathan;
    unsigned long long union_ids, refined;
};
struct Batch {
    int ids[Max][K];
    float logits[Max][K];
    double prob[Max][K];
    int count[Max];
    // Kept separate from the target output and engine scratch. Never overwrite
    // a proposal row between its exponential race and rejection sampling.
    int qid[12][32];
    double qw[12][32];
    aldrise_stoch::Node64 proposal[16];
    uint64_t seed, draw;
    Stats stats;
};
struct State {
    w81_full::Sampler full;
    Bank* bank=nullptr;
    Work *work=nullptr,*oracle=nullptr;
    aldrise_cert::Scratch* scratch=nullptr;
    Batch* rows=nullptr;
    const BF* w=nullptr;
};
static void check(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string("W19 stochastic CUDA ")+cudaGetErrorString(e));
}
template<class T> static void allocate(T*& ptr) { check(cudaMalloc(&ptr,sizeof(T))); }

// Wave 29 cert/bank.py. Repack the resident NVFP4 representation, then
// reconstruct both residuals against the actual, unmodified BF16 matrix.
// Never accept a precomputed bank from a different set of model weights.
static __global__ void init_luts(Bank* b,float ws,int* bad) {
    int t=threadIdx.x;
    if(!t) b->factor=5.f*ws;
    const int e=t/8,m=t%8;
    float scale=t==127?0.f:ldexpf(float((e?8:0)+m),(e?e:1)-10);
    #pragma unroll
    for(int n=0;n<16;n++) {
        int j=n&7;
        float val=j<=4?.5f*j:j==5?3.f:j==6?4.f:6.f;
        int x=min(127,__float2int_rn(scale*val/5.f));
        reinterpret_cast<signed char*>(b->lut[t])[n]=(n&8)?-x:x;
        if(t<=18) reinterpret_cast<signed char*>(b->lut2[t])[n]=(n&8)?-t*j:t*j;
    }
    double norm=0;
    for(int i=t;i<D*32;i+=128){double z=float(b->U[i/32][i%32]); norm+=z*z;}
    __shared__ double a[128];
    a[t]=norm;
    __syncthreads();
    if(!t){
        norm=0;
        for(int i=0;i<128;i++)norm+=a[i];
        if(!(norm<36. && ws>0.f && isfinite(ws))) atomicExch(bad,1);
    }
}
__device__ __forceinline__ double warp_sum(double a) {
    #pragma unroll
    for(int d=16;d;d>>=1) a+=__shfl_xor_sync(0xffffffffu,a,d);
    return a;
}
// One CTA owns one vocabulary row. Each thread carries four consecutive
// coordinates from each half of a 32-coordinate group. Reduction runs in
// FP64 and the two stored radii add Wave 29's arithmetic guard.
static __global__ void build_bank(Bank* b,const BF* w,const uint4* q,const uint16_t* s,int* bad) {
    int v=blockIdx.x,t=threadIdx.x,g=t>>2,j=t&3,l=t%32;
    int at=((v>>5)*64+g)*32+(v&31);
    uint16_t sc=s[at];
    if((sc&255)>126 || (sc>>8)>126) {atomicExch(bad,1); sc=0;}
    unsigned a=reinterpret_cast<const unsigned*>(q+at)[j>>1]>>((j&1)*16);
    unsigned z=reinterpret_cast<const unsigned*>(q+at)[2+(j>>1)]>>((j&1)*16);
    unsigned nib=(a&65535u)|(z<<16);
    b->code[v/8][g][(v%8)*4+j]=nib;
    if(!j)b->scale[v/8][g][v%8]=sc;
    __shared__ double C[32],sum[5][8];
    __shared__ float peak[8],alpha;
    if(t<32) C[t]=float(b->C[v][t]);
    __syncthreads();
    double r[8],w2=0,q2=0,norm=0;
    double high=0;
    #pragma unroll
    for(int i=0;i<8;++i) {
        int d=g*32+j*4+(i%4)+(i/4)*16;
        double y=float(w[v*D+d]);
        int s1=(sc>>(8*(i/4)))&255;
        int u=reinterpret_cast<const signed char*>(b->lut[s1])[(nib>>(4*i))&15];
        double pred=double(b->factor)*u;
        double pca=0;
        #pragma unroll 4
        for(int p=0;p<32;p++)pca+=C[p]*double(float(b->U[d][p]));
        double err=y-pred-pca;
        r[i]=err;
        high=fmax(high,fabs(err));
        norm+=err*err;
        w2+=y*y; q2+=pred*pred;
    }
    int gp=__float_as_int(float(high));
    gp=max(gp,__shfl_xor_sync(0xffffffffu,gp,1));
    gp=max(gp,__shfl_xor_sync(0xffffffffu,gp,2));
    int mx=__reduce_max_sync(0xffffffffu,gp);
    if(!l) peak[t>>5]=__int_as_float(mx);
    __syncthreads();
    if(!t) {
        float top=0;
        for(int p=0;p<8;p++)top=fmaxf(top,peak[p]);
        int e=ilogbf(fmaxf(0x1p-30f,top/126.f));
        float x=ldexpf(1.f,e);
        alpha=x*126.f<top?2.f*x:x;
        b->alpha[v]=alpha;
    }
    __syncthreads();
    int scale=min(18,max(1,__double2int_rn(double(__int_as_float(gp))/(7.*alpha))));
    if(!j)b->scale2[v][g]=scale;
    unsigned code=0;
    double r2=0,b2=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        int x=min(7,max(-7,__double2int_rn(r[i]/(double(alpha)*scale))));
        code|=unsigned(abs(x)+(x<0?8:0))<<(4*i);
        double second=double(alpha)*(x*scale);
        double err=r[i]-second;
        r2+=err*err;
        b2+=second*second;
    }
    b->code2[v][g][j]=code;
    norm=warp_sum(norm); r2=warp_sum(r2); w2=warp_sum(w2); q2=warp_sum(q2); b2=warp_sum(b2);
    if(!l) {
        sum[0][t>>5]=norm; sum[1][t>>5]=r2; sum[2][t>>5]=w2;
        sum[3][t>>5]=q2; sum[4][t>>5]=b2;
    }
    __syncthreads();
    if(!t) {
        double c2=0;
        for(int p=0;p<32;p++)c2+=C[p]*C[p];
        for(int i=0;i<5;i++)for(int p=1;p<8;p++)sum[i][0]+=sum[i][p];
        if(!(sum[2][0]<4. && sum[3][0]<4. && sum[4][0]<1. && c2<.04*.04 &&
             sum[0][0]<.7*.7 && isfinite(sum[1][0])))atomicExch(bad,1);
        b->radius[v]=nextafterf(float(sqrt(sum[0][0])+.00005),CUDART_INF_F);
        b->radius2[v]=nextafterf(float(sqrt(sum[1][0])+.00005),CUDART_INF_F);
    }
}

void Head::init(const BF* weights,const uint4* q,const uint16_t* scales,float ws,
                const BF* u,const BF* c,bool audit,cudaStream_t stream) {
    if(state || !weights || !q || !scales || !u || !c) throw std::invalid_argument("W19 needs BF16, NVFP4 and PCA32 LM tensors");
    state=new State;
    auto& a=*state;
    a.w=weights;
    allocate(a.bank); allocate(a.work); allocate(a.scratch); allocate(a.rows);
    if(audit) allocate(a.oracle);
    check(cudaMemcpyAsync(a.bank->U,u,sizeof(a.bank->U),cudaMemcpyDeviceToDevice,stream));
    check(cudaMemcpyAsync(a.bank->C,c,sizeof(a.bank->C),cudaMemcpyDeviceToDevice,stream));
    check(cudaMemsetAsync(a.work->bad,0,sizeof(int),stream));
    init_luts<<<1,128,0,stream>>>(a.bank,ws,a.work->bad);
    build_bank<<<V,256,0,stream>>>(a.bank,weights,q,scales,a.work->bad);
    check(cudaGetLastError());
    int bad=0;
    check(cudaMemcpyAsync(&bad,a.work->bad,sizeof(int),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    if(bad) throw std::runtime_error("W19 invalid scale or norm outside Wave 29 screening limits");
    if(const char* name=std::getenv("Q4_W19_BANK");name && *name){
        // Write-only receipt. The resident bank always comes from this load.
        std::vector<unsigned char> data(sizeof(Bank));
        check(cudaMemcpy(data.data(),a.bank,data.size(),cudaMemcpyDeviceToHost));
        auto file=std::fopen(name,"wbx");
        if(!file) throw std::runtime_error("W19 could not create a new bank receipt");
        size_t n=std::fwrite(data.data(),1,data.size(),file);
        if(std::fclose(file) || n!=data.size())throw std::runtime_error("W19 incomplete bank receipt");
    }
    fprintf(stderr,"[W19_BANK] built=resident_bf16 rows=%d bytes=%zu ws8=%.10g audit=%d\n",V,sizeof(Bank),5.f*ws,int(audit));
}
void Head::begin(int top_k,cudaStream_t stream) {
    k=top_k;
    if(k) check(cudaMemsetAsync(&state->rows->stats,0,sizeof(Stats),stream));
}
void Head::destroy() {
    if(!state)return;
    state->full.release();
    cudaFree(state->bank); cudaFree(state->work);
    if(state->oracle)cudaFree(state->oracle);
    cudaFree(state->scratch); cudaFree(state->rows);
    delete state; state=nullptr; k=0;
}

// Reuse the certified <=32-row projector for every tile, including long
// SAM chains. The complete sorted top-k survives until the verification
// step supplies the effective temperature and nucleus threshold.
static __global__ void retain(Batch* y,const Work* w,const Work* oracle,
                             const aldrise_cert::Scratch* scratch,int base,int k) {
    int r=blockIdx.x,t=threadIdx.x,i=base+r;
    bool ok=w->lens[r]==k && (!oracle || oracle->lens[r]==k);
    if(t<k && ok) {
        y->ids[i][t]=w->ids[r][t]; y->logits[i][t]=w->vals[r][t];
        if(oracle) {
            if(oracle->ids[r][t]!=w->ids[r][t])atomicAdd(&y->stats.id_errors,1u);
            if(__float_as_uint(oracle->vals[r][t])!=__float_as_uint(w->vals[r][t]))atomicAdd(&y->stats.score_errors,1u);
            if(oracle->probs[r][t]!=w->probs[r][t])atomicAdd(&y->stats.probability_errors,1u);
        }
    }
    if(!t) {
        y->count[i]=ok?k:-1;
        if(!ok) atomicAdd(&y->stats.invalid_rows,1u);
        if(!r) {
            atomicAdd(&y->stats.rows,gridDim.x);
            if(oracle)atomicAdd(&y->stats.oracle,gridDim.x);
            if(!base)atomicAdd(&y->stats.calls,1u);
            y->stats.union_ids+=scratch->width; y->stats.refined+=scratch->count;
        }
    }
}

void Head::project(const BF* x,int m,cudaStream_t stream) {
    if(!state || m<1 || m>Max || k<1 || k>K) throw std::invalid_argument("invalid W19 LM shape");
    auto& a=*state;
    for(int i=0;i<m;i+=32) {
        int n=std::min(32,m-i);
        check(aldrise_cert::project(a.work,a.scratch,a.bank,x+i*D,a.w,n,k,1.,stream));
        if(a.oracle)check(aldrise_lm::project(a.oracle,x+i*D,a.w,n,k,1.,1.,stream));
        retain<<<n,K,0,stream>>>(a.rows,a.work,a.oracle,a.scratch,i,k);
    }
    check(cudaGetLastError());
}

// TP1 gpu_build_dist_top96_k reads exactly 32 packed entries, in order.
// Use distinct dummy IDs with -infinity beyond k. They are never sampled.
static __global__ void pack32(const Batch* y,uint64_t* out,int k) {
    int r=blockIdx.x,j=threadIdx.x;
    bool present=j<k && y->count[r]==k;
    unsigned bits=__float_as_uint(present?y->logits[r][j]:-CUDART_INF_F);
    unsigned ord=(bits&0x80000000u)?~bits:(bits^0x80000000u);
    out[r*32+j]=(uint64_t(ord)<<32)|(present?unsigned(y->ids[r][j]):unsigned(V+j));
}
void Head::pack_top32(uint64_t* out,int m,cudaStream_t stream) {
    if(!state || !out || m<1 || m>Max || k<1 || k>32)
        throw std::invalid_argument("invalid W20 packed LM shape");
    pack32<<<m,32,0,stream>>>(state->rows,out,k);
    check(cudaGetLastError());
}

// Each q depends on earlier primary draws only. Replay the very same
// Philox races used by the causal DSpark chain. The primary slots are 1..12. Slots 14,15 fork from 0, slot
// 13 forks from 1. Only nodes 0..11 have children. Do not compact or rank.
constexpr uint64_t TreeDomain=0x747265652d6c6576ULL;
static __global__ void proposal16(Batch* y,const int* ids,const double* probs,const int* lens,
        int* drafts,int* parent,int* depth,uint64_t* anc,int* fork_slot,int* branch,float* reach,
        uint64_t seed,uint64_t draw) {
    using namespace aldrise_stoch;
    const int i=threadIdx.x,u=i>>5,l=i&31;
    if(!i) { y->seed=seed; y->draw=draw; ++y->stats.leviathan; }
    if(i<16) {
        int p=i<=12?i-1:(i==13?1:0);
        parent[i]=p;
        depth[i]=i<=12?i:p+1;
        anc[i]=((1ULL<<(p+1))-1)|(1ULL<<i);
        fork_slot[i]=i<2?i:-1;
        branch[i]=i>12;
        reach[i]=1.f;
        int n=i<12?lens[i]:0;
        Row64 q=i<12?Row64{y->qid[i],y->qw[i],n>=1 && n<=32?n:-1}:Row64{};
        y->proposal[i]={Row64{},q,p,0,1};
    }
    if(l<lens[u]) {
        y->qid[u][l]=ids[i];
        // Keep distinct sibling slots available under extreme temperature
        // when a shortlist weight underflows in the FP32 drafter.
        double w=probs[i];
        y->qw[u][l]=w==0.?0x1p-500:w;
    }
    __syncthreads();
    detail::propose(y->proposal,16,u,V,seed^TreeDomain,draw);
    __syncthreads();
    if(i>0 && i<16) {
        int t=y->proposal[i].token;
        if(unsigned(t)>=unsigned(V) || (i<=12 && drafts[i-1]!=t))atomicAdd(&y->stats.invalid_rows,1u);
        // An invalid draft must never be used to address the embedding.
        drafts[i-1]=unsigned(t)<unsigned(V)?t:0;
    }
}
void Head::propose16(const int* ids,const double* probs,const int* lens,int* drafts,
        int* parent,int* depth,uint64_t* mask,int* fork_slot,int* branch,float* reach,
        uint64_t seed,uint64_t draw,cudaStream_t stream) {
    if(!state || !ids || !probs || !lens || !drafts || !parent || !depth || !mask ||
       !fork_slot || !branch || !reach || !k)
        throw std::invalid_argument("invalid W20 tree proposal");
    proposal16<<<1,12*32,0,stream>>>(state->rows,ids,probs,lens,drafts,parent,depth,mask,
                                    fork_slot,branch,reach,seed,draw);
    check(cudaGetLastError());
}

// Top-p is applied *after* exact Top-k and retains the crossing token.
// Both walks normalize the FP64 masses when sampling.
static __global__ void nucleus(Batch* y,int k,double t,double p) {
    int i=blockIdx.x,j=threadIdx.x;
    if(y->count[i]!=k)return;
    __shared__ double x[K];
    double w=j<k ? exp((double(y->logits[i][j])-double(y->logits[i][0]))/t) : 0.;
    x[j]=w;
    y->prob[i][j]=w;
    __syncthreads();
    if(!j && p>0. && p<1.) {
        double sum=0;
        for(int a=0;a<k;++a)sum+=x[a];
        int n=0; double acc=0;
        do{acc+=x[n++];}while(n<k && acc<p*sum);
        y->count[i]=n;
    }
}

// Fixed proposal slots keep positional draws. Random slots have immutable
// nonzero q and disjoint per-parent proposal, acceptance and residual draws.
template<int N,bool Lev=false>
static __global__ void walk(Batch* y,int m,const int* drafts,const int* parent,
                           uint64_t seed,uint64_t draw,const uint64_t* seed_dev,const uint64_t* draw_dev,
                           int* packet,int* path) {
    using namespace aldrise_stoch;
    __shared__ Node64 nodes[N];
    __shared__ Result<N> result;
    int l=threadIdx.x;
    const Stats& s=y->stats;
    if(s.invalid_rows || s.id_errors || s.score_errors || s.probability_errors) {
        if(!l)packet[0]=-int(BAD_P);
        return;
    }
    if constexpr(Lev) {
        bool ok=*seed_dev==y->seed && *draw_dev==y->draw;
        if(l<m)ok &= parent[l]==y->proposal[l].parent &&
            (!l || drafts[l-1]==y->proposal[l].token);
        if(!__all_sync(0xffffffffu,ok)) {
            if(!l)packet[0]=-int(BAD_Q);
            return;
        }
    }
    for(int i=l;i<m;i+=32){
        Row64 p{y->ids[i],y->prob[i],y->count[i]};
        nodes[i]={p,Lev?y->proposal[i].q:Row64{},i && parent?parent[i]:i-1,i?drafts[i-1]:0,1};
    }
    __syncwarp();
    __shared__ double tail[32];
    uint64_t key=(seed_dev?*seed_dev:seed)^(Lev?TreeDomain:0ULL);
    int status=detail::walk<N,double,!Lev>(nodes,m,V,key,draw_dev?*draw_dev:draw,m,&result,tail,32);
    __syncwarp();
    if(l)return;
    if(status || result.count<1 || result.commit[result.count-1]!=-1) {
        packet[0]=-(status?status:int(BAD_TREE)); return;
    }
    if(!drafts) { packet[0]=result.token[0]; return; }
    if(parent)++y->stats.trees; else ++y->stats.linear;
    int accepted=result.count-1;
    packet[0]=accepted; packet[1]=result.token[accepted]; packet[2]=0;
    if(parent)path[0]=0;
    for(int j=0;j<accepted;j++) {
        packet[j+3]=result.token[j];
        if(parent) {
            path[j+1]=result.commit[j];
            if(path[j+1]!=j+1)packet[2]=1;
        }
    }
}
// The full BF16 projection is already available on the TP1 fallback paths.
// Read only the committed prefix's next-token row. No proposal is accepted.
void Head::sample_full(const float* logits,int top_k,double t,double p,float penalty,
                       const uint8_t* seen,uint64_t seed,uint64_t draw,int* token,cudaStream_t stream,
                       float rep_penalty) {
    static_assert(V==w81_full::Vocab);
    const bool has_rep = (rep_penalty!=1.0f && rep_penalty>0.0f);
    if(!state || k || !logits || !token || !std::isfinite(t) || !std::isfinite(p) ||
       !std::isfinite(penalty) || !std::isfinite(rep_penalty) || ((penalty!=0.f || has_rep) && !seen))
        throw std::invalid_argument("invalid dense TP1 sampler input");
    auto& sampler=state->full;
    check(sampler.reserve(stream));
    auto* row=sampler.row;
    check(cudaMemsetAsync(&row->invalid,0,sizeof(int),stream));
    w81_full::prepare<<<w81_full::Tiles,w81_full::Tile,0,stream>>>(row,logits,penalty,seen,rep_penalty);
    check(sampler.sort(stream));
    const int n=t>0. ? w81_full::support(V,top_k) : 1;
    constexpr int tile=w81_full::Tile;
    w81_full::weights<<<(n+tile-1)/tile,tile,0,stream>>>(row,n,t>0. ? t : 1.);
    w81_full::finish<<<1,tile,0,stream>>>(row,n,p,seed,draw,token);
    check(cudaGetLastError());
}
void Head::sample(double t,double p,uint64_t seed,uint64_t draw,int* token,cudaStream_t stream) {
    if(!(t>0.) || !std::isfinite(t))throw std::invalid_argument("invalid W19 sampling temperature");
    nucleus<<<1,K,0,stream>>>(state->rows,k,t,p);
    walk<1><<<1,32,0,stream>>>(state->rows,1,nullptr,nullptr,seed,draw,nullptr,nullptr,token,nullptr);
    check(cudaGetLastError());
}
void Head::verify(int m,const int* drafts,const int* parent,double t,double p,
                  const uint64_t* seed,const uint64_t* draw,int* packet,int* path,cudaStream_t stream,bool leviathan) {
    if(m<1 || m>Max || !drafts || !seed || !draw || !(t>0.) || !std::isfinite(t))
        throw std::invalid_argument("invalid W19 verification argument");
    nucleus<<<m,K,0,stream>>>(state->rows,k,t,p);
    if(leviathan) {
        if(m!=16 || !parent || !path)throw std::invalid_argument("W20 T-Lev requires uncut M16");
        walk<16,true><<<1,32,0,stream>>>(state->rows,m,drafts,parent,0,0,seed,draw,packet,path);
    } else if(m<=32) walk<32><<<1,32,0,stream>>>(state->rows,m,drafts,parent,0,0,seed,draw,packet,path);
    else walk<Max><<<1,32,0,stream>>>(state->rows,m,drafts,parent,0,0,seed,draw,packet,path);
    check(cudaGetLastError());
}
void Head::report(cudaStream_t stream) {
    Stats s{};
    check(cudaMemcpyAsync(&s,&state->rows->stats,sizeof(s),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    fprintf(stderr,"[W19_STOCH] k=%d calls=%u trees=%u linear=%u rows=%u oracle=%u id_errors=%u score_errors=%u probability_errors=%u invalid=%u union_ids=%llu refined=%llu tlev=%u\n",
        k,s.calls,s.trees,s.linear,s.rows,s.oracle,s.id_errors,s.score_errors,s.probability_errors,s.invalid_rows,s.union_ids,s.refined,s.leviathan);
    if(!s.rows || s.invalid_rows || s.id_errors || s.score_errors || s.probability_errors ||
       (state->oracle && s.rows!=s.oracle))throw std::runtime_error("W19 failed stochastic audit");
}
// Optional trace for a separate exhaustive BF16 pass. Read the retained
// ordered ids and unscaled logits, never intervening in the proposal law.
void Head::save_rows(const BF* x,int m,int request,int base,cudaStream_t stream) {
    static FILE* out=std::fopen("stoch.rows","wbx");
    if(!out || m<1 || m>Max || !state || k<1 || k>K)throw std::runtime_error("invalid stochastic trace");
    static Batch host;
    static BF hidden[Max*D];
    check(cudaMemcpyAsync(&host,state->rows,offsetof(Batch,prob),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(hidden,x,m*D*sizeof(BF),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    for(int r=0;r<m;++r) {
        int hdr[]={request,base+r,k};
        if(fwrite(hdr,4,3,out)!=3 || fwrite(host.ids[r],4,k,out)!=size_t(k) ||
           fwrite(host.logits[r],4,k,out)!=size_t(k) || fwrite(hidden+r*D,2,D,out)!=D)
            throw std::runtime_error("incomplete stochastic trace");
    }
    if(fflush(out))throw std::runtime_error("stochastic trace write failed");
}
} // w19st
