// SPDX-License-Identifier: Apache-2.0
// Request-local lookups for every W4 beam parent. No persistent cache or external data.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>

#ifdef __CUDACC__
#define W5_INLINE __host__ __device__ __forceinline__
#else
#define W5_INLINE inline
#endif
namespace w5draft {
// Keep the five-token DSpark ABI. Following it are the valid count, prompt
// boundary, graft length and eight graft ids, then two disjoint source windows.
constexpr int Window=2048, Buckets=32, Words=Window/32, Start=16, Capacity=Start+Window;
constexpr int Shift=12, Mask=(1<<Shift)-1;
static_assert(Window<Mask && Words==64 && Start==8+8);

// Caller writes the first five words and packs the rest only on eligible steps.
// No index or token survives a request. Prompt and output can't form fictitious
// n-grams across the gap when either window is truncated.
inline int pack(int32_t *out,const int32_t *ids,int n,int prompt,
                const int32_t *graft,int gl) {
    prompt=std::max(0,std::min(n,prompt));
    const int recent=std::min(n-prompt,Window-std::min(prompt,512));
    const int pre=std::min(prompt,Window-recent);
    out[5]=pre+recent; out[6]=pre; out[7]=std::min(8,std::max(0,gl));
    for(int i=0;i<8;++i)out[8+i]=i<out[7]?graft[i]:-1;
    if(pre)std::memcpy(out+Start,ids+prompt-pre,pre*sizeof(*ids));
    if(recent)std::memcpy(out+Start+pre,ids+n-recent,recent*sizeof(*ids));
    return Start+out[5];
}
W5_INLINE unsigned bucket(int a,int b) {
    return ((unsigned(a)*0x9e3779b9u)^(unsigned(b)*0x85ebca6bu))>>27;
}
struct Index {
    int token[Window];
    unsigned bit[Buckets][Words];  // all occurrences, including hash collisions
    int hit[160];                  // length and source offset of an accepted copy
    int graft[160];                // full prefix still matches the live SAM graft
};
struct Empty {};
struct Dfs {
    int stack[32],map[32],depth[32],side[32];
    uint64_t mask[32];
};
W5_INLINE bool valid(int token,int vocab) {
    return token>=0 && token<vocab;
}
// At position pos, the candidate is token[pos] after token[pos-2:pos].
// pos is in bounds by construction. A match can grow beyond five tokens when a
// parent's candidate was actually traversed. No history reads past this step.
W5_INLINE int rank(const int *a,const int *h,int pos,int split,int last) {
    const int begin=pos<split?0:split;
    if(pos-begin<2||a[pos-1]!=h[4]||a[pos-2]!=h[3])return 0;
    int len=2;
    if(pos-begin>=3 && a[pos-3]==h[2]){
        len=3;
        if(pos-begin>=4 && a[pos-4]==h[1]){
            len=4;
            if(pos-begin>=5 && a[pos-5]==h[0])len=5;
        }
    }
    if(last && (last&Mask)+1==pos && len>=5 && (last>>Shift)>=5)
        len=(last>>Shift)+1;
    return (len<<Shift)|pos;
}
W5_INLINE int lane_best(const Index &idx,const int *h,int split,int last,int lane) {
    int best=0;
    unsigned b=bucket(h[3],h[4]);
    for(int word=lane;word<Words;word+=32){
        unsigned bits=idx.bit[b][word];
        while(bits){
#ifdef __CUDA_ARCH__
            int pos=word*32+__ffs(int(bits))-1;
#else
            int pos=word*32+__builtin_ctz(bits);
#endif
            int v=rank(idx.token,h,pos,split,last);
            best=v>best?v:best;
            bits&=bits-1;
        }
    }
    return best;
}
struct Copy { int token; float alpha; };
// A bounded proposal prior. The target never consumes these probabilities.
// A matching graft can carry a token absent from the specialist vocabulary.
W5_INLINE Copy choose(int hit,int tok,int sam,int vocab) {
    int len=hit>>Shift;
    bool have=valid(sam,vocab);
    if(!valid(tok,vocab)||len<2)return {have?sam:-1,have?.19f:0.f};
    if(have && sam!=tok && len<4)return {sam,.19f};
    float a=len==2?.034f:len==3?.095f:len==4?.19f:len==5?.32f:
            len<8?.46f:len<11?.60f:.74f;
    if(have && sam==tok)a+=.15f*(1.f-a);
    return {tok,a};
}

// After a long contiguous match, allow the best final parent to continue past
// the K=15 neural horizon. K<=15 yields n<=105 before this block. Upper bound
// n+min(31-K, 16)<=121. Descendants still compete for the same M target rows.
template <class Pool>
W5_INLINE int extend(Pool &p,const Index &idx,int n,int count,int split,int vocab,int limit) {
    const int u=p.lp[n-1]>p.lp[n-2]?n-1:n-2;
    const int hit=idx.hit[u], pos=hit&Mask;
    if((hit>>Shift)<7)return n;
    int stop=pos<split?split:count;
    int parent=u;
    for(int k=1;k<=16 && k<=limit && pos+k<stop && n<160;++k){
        int tok=idx.token[pos+k];
        if(!valid(tok,vocab))break;
        p.tok[n]=tok; p.par[n]=parent;
        p.lp[n]=p.lp[parent]-.16f;
        parent=n++;
    }
    return n;
}

// p.sel is prefix-closed, root-first and sorted by path probability as in W4.
// DFS ensures one snapshot per branching parent. At M<=32 at most 15 are needed.
template <class Pool>
W5_INLINE void emit(const Pool &p,Dfs &s,int m,int *toks,int *par,int *dep,
        uint64_t *anc,int *snap,int *br,float *reach,int *qi,double *qp,int *ql) {
    int top=1,fs=0;
    s.stack[0]=s.side[0]=s.depth[0]=0;s.mask[0]=1;
    for(int r=0;r<m;++r){
        int k=s.stack[--top],u=p.sel[k];
        s.map[k]=r;
        int pk=0;
        if(k)while(p.sel[pk]!=p.par[u])++pk;
        if(k){s.depth[k]=s.depth[pk]+1;s.mask[k]=s.mask[pk]|(1ull<<r);}
        int count=0;
        for(int c=m-1;c>k;--c)if(p.par[p.sel[c]]==u){
            s.stack[top++]=c;s.side[c]=1;++count;
        }
        if(count)s.side[s.stack[top-1]]=s.side[k];
        par[r]=k?s.map[pk]:-1;dep[r]=s.depth[k];anc[r]=s.mask[k];br[r]=s.side[k];
        snap[r]=count>1?fs++:-1;
#ifdef __CUDA_ARCH__
        reach[r]=fmaxf(1.e-4f,__expf(p.lp[u]));
#else
        reach[r]=std::max(1.e-4f,std::exp(p.lp[u]));
#endif
        if(k){
            toks[r-1]=p.tok[u];
            if(qi&&qp&&ql){qi[32*(r-1)]=p.tok[u];qp[32*(r-1)]=1.;ql[r-1]=1;}
        }
    }
}
} // namespace w5draft
#undef W5_INLINE
