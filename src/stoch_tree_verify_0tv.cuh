// ALDRISE Wave 29. Exact-distribution tree sampling conditional on supplied masses.
// CUDA C++17, blockDim=(32*k,1,1), 1D grid. No curand state or device allocation.
// In every batch item provide M nodes, root 0, parent < child. Children need not
// be contiguous. Array index order is the immutable proposal order. Use a unique
// (seed,first_draw+b) per request/iteration. Do not reuse a random tree across
// draws. When using a cut, retain all proposals in the array, marking keep=0.
// Freeze the ordered sibling slots before their random draws. Never select,
// sort or filter a random sibling list by sampled token and reuse its old q.
// Reaching a parent must not reveal any of its outgoing proposal randomness.
// Fix keep masks in advance, or derive cuts causally without descendant draws.
// For arbitrary postselection independent of verification coins use q.n=0 at
// every affected parent (treat its realized children as fixed point masses).
// Each p must be the true target conditional for that exact path. Preserve
// unmodified q rows from proposal through verification. FP64 sampling and
// midpoint uniforms are finite-precision realizations of the exact law.
// Truncate returned ids AND commits at the first stop token before publication.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
namespace aldrise_stoch {
constexpr unsigned mask = 0xffffffffu;
template<class Mass> struct BasicRow {
    // Finite nonnegative masses, already filtered at true T/k/p. No renorm
    // required. Null ids means dense [0,n). Sparse n>256 requires ids ascending.
    const int *ids;
    const Mass *w;
    int n;
};
template<class Mass> struct BasicNode {
    BasicRow<Mass> p, q;  // q.n==0: fixed child list. Otherwise draw ALL slots from q.
    int parent, token, keep;  // keep only affects continuation, never the law.
};
using Row=BasicRow<float>;
using Node=BasicNode<float>;
using Row64=BasicRow<double>;
using Node64=BasicNode<double>;

// Device adapter for engine d_{p,q}_{ids,probs,lens}. Keep the original buffers
// alive. Call at(index) with the target compact row or parent draft row. Use
// Row64{} for an intentionally deterministic parent, never an invalid row.
template<class Mass> struct Buffer {
    const int* ids; const Mass* probs; const int* lens;
    int rows, stride;
    __device__ __forceinline__ BasicRow<Mass> at(int i) const {
        if(!ids || !probs || !lens || i<0 || i>=rows || stride<=0) return {nullptr,nullptr,-1};
        int n=lens[i];
        if(n<=0 || n>stride) return {nullptr,nullptr,-1};
        int64_t offset=int64_t(i)*stride;
        return {ids+offset,probs+offset,n};
    }
};
enum Status { OK, BAD_SIZE, BAD_TREE, BAD_P, BAD_Q, BAD_SCRATCH, NUMERICAL };
// Zero-copy binding to aldrise_lm::Work. No narrowing of the FP64 masses.
// Sparse score order (including 97..256) is valid. Dense tails stay in
// vocabulary order, including zeros. A positive support count must reflect
// the full crossing prefix, never a clipped count. Hold the Work alive until
// the walk completes. For stochastic siblings on dense targets reserve V-32
// doubles even when the actual crossing prefix is much shorter.
template<class Work> __device__ __forceinline__ Row64 head_row(
    const Work* w, int row, int survivors) {
    constexpr int rows=sizeof(w->ids)/sizeof(w->ids[0]);
    constexpr int k=sizeof(w->ids[0])/sizeof(w->ids[0][0]);
    constexpr int v=sizeof(w->dense[0])/sizeof(w->dense[0][0]);
    static_assert(rows==32 && k==256 && v==248320, "unexpected LM head layout");
    if(!w || survivors<1 || survivors>rows || row<0 || row>=survivors)
        return {nullptr,nullptr,-1};
    int n=w->lens[row];
    if(n<1 || n>v) return {nullptr,nullptr,-1};
    return n<=k ? Row64{w->ids[row],w->probs[row],n}
                : Row64{nullptr,w->dense[row],v};
}
// One request, one compacted target batch. Map retained nodes to their
// physical survivor rows. Parent, token, keep and proposal masses must
// already be set. Check *error (zero it first) before publishing results.
// A dropped node ignores map and has no target. With map=nullptr node i
// is row i. For additional requests launch on disjoint buffers.
template<class Work> static __global__ void attach_head(
    Node64* nodes, int M, const Work* w, int survivors, const int* map, int* error) {
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=M) return;
    if(!nodes[i].keep) {
        nodes[i].p=Row64{};
        return;
    }
    Row64 p=head_row(w,map?map[i]:i,survivors);
    nodes[i].p=p;
    if(p.n<=0 && error) atomicExch(error,int(BAD_P));
}
template<int MaxM=48> struct Result {
    int status, count;
    int token[MaxM], commit[MaxM]; // commit=-1 means final, unverified token.
};
namespace detail {
__device__ __forceinline__ int lane() { return int(threadIdx.x)&31; }
__device__ __forceinline__ double total(double s) {
    #pragma unroll
    for(int d=16;d;d>>=1) s+=__shfl_xor_sync(mask,s,d);
    return s;
}
// Counter layout: [draw_lo,draw_hi,node*4+phase,index], 10 Philox rounds.
// Phase 0 proposal, 1 acceptance, 2 token. The midpoint is strictly in (0,1).
__device__ __forceinline__ double uniform(uint64_t seed,uint64_t draw,int node,
                                         unsigned phase,unsigned index) {
    unsigned a=unsigned(draw), b=unsigned(draw>>32), c=unsigned(node)*4+phase, d=index;
    unsigned k=unsigned(seed), l=unsigned(seed>>32);
    #pragma unroll
    for(int i=0;i<10;++i) {
        unsigned x=__umulhi(0xcd9e8d57u,c)^b^k, y=0xcd9e8d57u*c;
        unsigned z=__umulhi(0xd2511f53u,a)^d^l, w=0xd2511f53u*a;
        a=x; b=y; c=z; d=w;
        k+=0x9e3779b9u; l+=0xbb67ae85u;
    }
    return (double((uint64_t(a)<<20)|(b>>12))+0.5)*0x1p-52;
}
template<class Mass> __device__ __forceinline__ int id(BasicRow<Mass> r,int i) { return r.ids?r.ids[i]:i; }
template<class Mass> __device__ __forceinline__ double get(BasicRow<Mass> r,int t) {
    if(!r.ids) return unsigned(t)<unsigned(r.n)?double(r.w[t]):0.;
    if(r.n<=256) {
        for(int i=0;i<r.n;++i) if(r.ids[i]==t) return r.w[i];
    } else {
        int l=0,h=r.n;
        while(l<h) { int i=(l+h)>>1; if(r.ids[i]<t) l=i+1; else h=i; }
        if(l<r.n && r.ids[l]==t) return r.w[l];
    }
    return 0.;
}
template<class Mass> __device__ __forceinline__ bool valid(BasicRow<Mass> r,int V,int need=1) {
    if(!r.w || r.n<need || r.n>V) return false;
    bool ok=true; int positive=0;
    for(int i=lane();i<r.n;i+=32) {
        int t=id(r,i);
        ok &= unsigned(t)<unsigned(V) && isfinite(r.w[i]) && r.w[i]>=0;
        positive+=r.w[i]>0;
        if(r.ids) {
            if(r.n>256) { if(i) ok &= r.ids[i-1]<t; }
            else for(int j=0;j<i;++j) ok &= r.ids[j]!=t;
        }
    }
    int count=__reduce_add_sync(mask,positive);
    return __all_sync(mask,ok) && count>=need;
}
template<class Mass> __device__ __forceinline__ bool offered(const BasicNode<Mass>* a,int u,int j,int token) {
    for(int i=u+1;i<j;++i) if(a[i].parent==u && a[i].token==token) return true;
    return false;
}
// Rank one exponential race, equivalently descending log(q)+Gumbel.
// Log race times avoid overflow for tiny positive binary64 weights.
// Cache one key per lane. Long rows regenerate the same tail keys by counter.
template<class Mass> __device__ __forceinline__ double key(BasicRow<Mass> q,int i,uint64_t seed,uint64_t draw,int u) {
    return i<q.n && q.w[i]>0 ? log(-log(uniform(seed,draw,u,0,i)))-log(double(q.w[i]))
                              : __longlong_as_double(0x7ff0000000000000ll);
}
template<class Mass> __device__ __forceinline__ void propose(BasicNode<Mass>* a,int m,int u,int V,uint64_t seed,uint64_t draw) {
    BasicRow<Mass> q=a[u].q;
    if(q.n==0) return;
    int n=0;
    for(int j=u+1;j<m;++j) n+=a[j].parent==u;
    if(!n) return;
    bool good=valid(q,V,n);
    int l=lane();
    double first=good?key(q,l,seed,draw,u):0.;
    for(int j=u+1;j<m;++j) if(a[j].parent==u) {
        int token=-1;
        if(good) {
            double best=first; int pos=l;
            for(int i=l+32;i<q.n;i+=32) {
                double v=key(q,i,seed,draw,u);
                if(v<best && !offered(a,u,j,id(q,i))) { best=v; pos=i; }
            }
            #pragma unroll
            for(int d=16;d;d>>=1) best=fmin(best,__shfl_xor_sync(mask,best,d));
            double mine=pos==l?first:key(q,pos,seed,draw,u);
            unsigned winners=__ballot_sync(mask,mine==best);
            int k=__shfl_sync(mask,pos,__ffs(winners)-1);
            token=id(q,k);
            if(l==k) first=__longlong_as_double(0x7ff0000000000000ll);
        }
        if(!l) a[j].token=token; // invalid row fails closed in verify
        __syncwarp();
    }
}
template<class Mass> __device__ __forceinline__ double mass(BasicRow<Mass> p,int i,double first,const double* tail) {
    return i<32?first:(tail?tail[i-32]:double(p.w[i]));
}
template<class Mass> __device__ __forceinline__ int sample(BasicRow<Mass> p,double first,const double* tail,double sum,double r) {
    int l=lane();
    double acc=sum;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        double v=__shfl_up_sync(mask,acc,d);
        if(l>=d) acc+=v;
    }
    double t=r*__shfl_sync(mask,acc,31);
    unsigned in=__ballot_sync(mask,sum>0 && t<acc);
    unsigned nz=__ballot_sync(mask,sum>0);
    int win=in?__ffs(in)-1:31-__clz(nz);
    double prev=__shfl_sync(mask,acc,win>0?win-1:0);
    int token=-1;
    if(l==win) {
        if(win) t-=prev;
        for(int i=l;i<p.n;i+=32) {
            double v=mass(p,i,first,tail);
            if(v>0) { token=id(p,i); if(t<v) break; t-=v; }
        }
    }
    return __shfl_sync(mask,token,win);
}
// W19 fixed point proposals can couple to direct AR using a draw per
// committed position. Generic stochastic sibling rejection keeps its own
// per-step counter layout and must never opt into positional counters.
template<int MaxM,class Mass,bool ByPosition=false> __device__ __forceinline__ int walk(const BasicNode<Mass>* a,int m,int V,
    uint64_t seed,uint64_t draw,int limit,Result<MaxM>* out,double* scratch,int tail_n) {
    int l=lane();
    if(m<1 || m>MaxM || V<1 || limit<1) return BAD_SIZE;
    bool ok=a[0].parent==-1 && a[0].keep;
    for(int i=l+1;i<m;i+=32) {
        int u=a[i].parent;
        if(u<0 || u>=i || unsigned(a[i].token)>=unsigned(V)) ok=false;
        else {
            if(a[i].keep && !a[u].keep) ok=false;
            ok &= !offered(a,u,i,a[i].token);
        }
    }
    if(!__all_sync(mask,ok)) return BAD_TREE;
    int u=0;
    for(int depth=0;depth<m;++depth) {
        BasicRow<Mass> p=a[u].p,q=a[u].q;
        if(!valid(p,V)) return BAD_P;
        int n=0;
        for(int j=u+1;j<m;++j) n+=a[j].parent==u;
        bool sto=n && q.n!=0;
        if(ByPosition && sto)return BAD_Q;
        if(sto && !valid(q,V,n)) return BAD_Q;
        double *tail=sto && p.n>32 ? scratch : nullptr;
        if(sto && p.n>32 && (!tail || tail_n<p.n-32)) return BAD_SCRATCH;
        double v=l<p.n ? p.w[l] : 0., ps=v;
        for(int i=l+32;i<p.n;i+=32) {
            double w=p.w[i]; ps+=w;
            if(tail) tail[i-32]=w;
        }
        int child=-1,token=-1;
        if(sto) {
            double qmatch=l<p.n?get(q,id(p,l)):0.;
            double qw=l<q.n?q.w[l]:0.;
            for(int j=u+1;j<m;++j) if(a[j].parent==u) {
                int t=a[j].token;
                double qs=qw, qx=l<q.n && id(q,l)==t?qw:0.;
                for(int i=l+32;i<q.n;i+=32) {
                    int x=id(q,i);
                    if(!offered(a,u,j,x)) qs+=q.w[i];
                    if(x==t) qx=q.w[i];
                }
                double px=l<p.n && id(p,l)==t?v:0.;
                for(int i=l+32;i<p.n;i+=32) if(id(p,i)==t) px=tail[i-32];
                qs=total(qs); qx=total(qx); px=total(px);
                double z=total(ps);
                if(!(qx>0 && qs>0)) return BAD_Q;
                if(!(z>0) || !isfinite(z) || !isfinite(qs)) return NUMERICAL;
                if(uniform(seed,draw,u,1,j)*(qx/qs) < px/z) {
                    child=j; token=t; break;
                }
                // P'=(P-Zp*q/Zq)+ on the old scale. Previous rejected ids
                // have zero target mass, so subtracting their old q is inert.
                if(l<q.n && id(q,l)==t) qw=0.;
                v=l<p.n && id(p,l)!=t ? fmax(0.,v-z*(qmatch/qs)) : 0.;
                ps=v;
                for(int i=l+32;i<p.n;i+=32) {
                    int x=id(p,i);
                    double w=x!=t?fmax(0.,tail[i-32]-z*(get(q,x)/qs)):0.;
                    tail[i-32]=w; ps+=w;
                }
            }
        }
        if(child<0) {
            double z=total(ps);
            if(!(z>0) || !isfinite(z)) return NUMERICAL;
            token=sample(p,v,tail,ps,ByPosition?uniform(seed,draw+depth,0,2,0):uniform(seed,draw,u,2,0));
            // Collapsed point-mass recursion, including leaves.
            if(!sto) for(int j=u+1;j<m;++j)
                if(a[j].parent==u && a[j].token==token) { child=j; break; }
        }
        if(token<0) return NUMERICAL;
        if(child>=0 && !a[child].keep) child=-1;
        if(!l) { out->token[depth]=token; out->commit[depth]=child; out->count=depth+1; }
        if(child<0 || depth+1>=limit) return OK;
        u=child;
    }
    return BAD_TREE;
}
} // detail

// Launch ceil(batch*(end-begin)/(blockDim.x/32)) blocks. Set [begin,end)=[0,M)
// or launch by ready levels. Invalid q sets negative child tokens. Check status
// before using proposed ids for embedding, or validate q before launch.
// An optional error flag per request must be zeroed once before proposal.
template<class Mass> static __global__ void propose(BasicNode<Mass>* nodes,int batch,int M,int V,uint64_t seed,
    uint64_t first_draw,int begin,int end,int* error=nullptr) {
    int w=int(blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5));
    if(begin<0 || end>M || end<=begin || w>=batch*(end-begin)) return;
    int b=w/(end-begin),u=begin+w%(end-begin);
    BasicNode<Mass>* a=nodes+int64_t(b)*M;
    detail::propose(a,M,u,V,seed,first_draw+b);
    if(error && !detail::lane()) {
        for(int j=u+1;j<M;++j) if(a[j].parent==u && unsigned(a[j].token)>=unsigned(V))
            atomicExch(error+b,int(BAD_Q));
    }
}
// Launch ceil(batch/(blockDim.x/32)) blocks. Use a nonaliased FP64 scratch
// vector of tail_stride >= max(0, max stochastic target support - 32) per
// batch item. For point-mass trees or p.n<=32 no scratch is used. On non-OK
// discard the entire result. limit is the maximum remaining output count.
template<int MaxM=48,class Mass> static __global__ void verify(const BasicNode<Mass>* nodes,int batch,int M,int V,
    uint64_t seed,uint64_t first_draw,int limit,Result<MaxM>* out,
    double* scratch=nullptr,int tail_stride=0) {
    int b=int(blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5));
    if(b>=batch) return;
    int code=detail::walk(nodes+int64_t(b)*M,M,V,seed,first_draw+b,limit,out+b,
                         scratch?scratch+int64_t(b)*tail_stride:nullptr,tail_stride);
    if(!detail::lane()) { out[b].status=code; if(code) out[b].count=0; }
}
} // namespace aldrise_stoch
