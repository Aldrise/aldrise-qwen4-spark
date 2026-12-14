// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "spancast_poe_gb10.cuh"
namespace spancast_poe {
// 1 request, sorted prefix-closed widths 2..32, anchor included.
// h[0..*pos] is the committed target history, including the anchor.
// Three kernels in stream order after seed: propose, recall and rank_tree.
// hits fits in the dead path[] workspace. All arrays stay on device.
struct Tree { int tok[32],par[32],dep[32]; unsigned ancestors[32];
    // Keep the ranker's own cumulative costs and features for the two
    // downstream cuts. These are proposal features, never target logits.
    float cost[32],side[32][8];
 };
static __device__ __constant__ float wide[40]; // frozen Wave 16 Wide-L2
constexpr int Pure=121, Neural=213, Spans=12, Offers=Neural+Spans*T;
constexpr int Leaders=Neural+3;
static_assert(Offers<=512 && sizeof(int)*Leaders<=sizeof(Scratch::path));
__device__ __forceinline__ int begin_at(int d) {
    return d<=1 ? 1 : d<=5 ? 9+(d-2)*20 : d==6 ? 81 : 87+(d-7)*2;
}
__device__ __forceinline__ int pid(const BasePool& p,const Outputs& r,int i) {
    if(i<Pure) return i?p.par[i]:0;
    int j=(i-Pure)/B;
    return j?Pure+(j-1)*B+r.parent[j][(i-Pure)%B]:0;
}
__device__ __forceinline__ int token(const BasePool& p,const Outputs& r,int i) {
    return i<Pure?p.tok[i]:r.token[(i-Pure)/B][(i-Pure)%B];
}
// Keep the fixed pool strides. Do not read a slot beyond the live prefix
// even after a longer graph used the same allocations.
__device__ __forceinline__ bool proposed(int i,int depth) {
    return i<Pure ? i<begin_at(depth+1) : i<Pure+depth*B;
}
// One recent longest suffix per neural prefix and up to four at the anchor.
// Only the past 4096 IDs are considered. 16 tokens suffice for Wide's length cap.
__global__ __launch_bounds__(128)
void recall(const BasePool* a,const Outputs* b,const int* h,const int* pos,int* hits,int depth=T) {
    int i=blockIdx.x,t=threadIdx.x,n=*pos+1;
    if(!proposed(i,depth)) { if(!t) hits[i]=0; return; }
    float lp=i<Pure?a->lp[i]:b->score[(i-Pure)/B][(i-Pure)%B];
    int d=i<Pure?a->dep[i]:(i-Pure)/B+1;
    if(d==T || lp< -7.f || d+n<2 || n<3 || (i>=Pure && d==1)){
        if(!t) hits[i]=0;
        if(!i && t<3) hits[Neural+t]=0;
        return;
    }
    __shared__ int suffix[16],partial[4];
    if(t<16) {
        int j=i;
        for(int k=0;k<t&&j;++k)j=pid(*a,*b,j);
        suffix[t]=t<d?token(*a,*b,j):h[max(0,n-1-(t-d))];
    }
    __syncthreads();
    int first=max(0,n-4096),best=0;
    for(int j=n-2-t;j>first;j-=128) {
        if(h[j]!=suffix[0] || h[j-1]!=suffix[1]) continue;
        int l=2;
        while(l<16 && l<n+d && j-l>=first && h[j-l]==suffix[l])++l;
        best=max(best,(l<<13)+(8192-(n-j-1)));
    }
    for(int k=0;k<(i?1:4);++k) {
        int x=__reduce_max_sync(~0u,best);
        if(!(t&31))partial[t/32]=x;
        __syncthreads();
        x=max(max(partial[0],partial[1]),max(partial[2],partial[3]));
        if(!t) hits[k?Neural+k-1:i]=x;
        if(best==x) best=0;
        __syncthreads();
    }
}
struct Span {int p,d,L,age,rank;float w;};
struct Nodes {
    int tok[512],par[512],dep[512],canon[512],children[512],index[512];
    float lp[512],delta[512],rec[512],mass[512],sum[512];
    float entropy[Neural],top[Neural],priority[Leaders];
    Span span[Spans];
};
__device__ __forceinline__ bool equal_path(const Nodes& x,int i,int j){
    while(i!=j && x.tok[i]==x.tok[j]) {i=x.par[i]; j=x.par[j];}
    return i==j;
}
__device__ __forceinline__ float entropy(float q) {return -q*__logf(fmaxf(q,1.e-30f));}
__device__ __forceinline__ float rank_conditional(int d,float lp,float q,float top,float ent,
                float p_lp,bool a,bool pa,int count,const Span& v,float votes,float pv) {
    float r=d*.125f,z=__logf(1.f+votes),l=v.L*.125f;
    float o=count?(d-v.d)*.125f:0.f,t=__logf(1.f+v.age)*.2f;
    float u=a?fmaxf(-12.f,lp):0.f, m=a?__logf(fmaxf(1.e-4f,1-q)):0.f;
    float y=wide[0]+wide[1]*a;
    if(count)y+=wide[2]+a*wide[3];
    y+=u*wide[4]+m*wide[5]+ent*wide[6]+top*wide[7];
    y+=r*wide[8]+fminf(1.f,r)*wide[9]+(d==1)*wide[10];
    if(count) {
        y+=u*wide[11]+m*wide[12]+ent*wide[13]+top*wide[14];
        y+=l*wide[15]+t*wide[16]+z*wide[17]+o*wide[18]+(v.rank*.25f)*wide[19];
        if(pv>0)y+=fminf(1.f,votes/pv)*wide[20];
        y+=(d==v.d+1)*wide[21]+(d>=v.d+2)*wide[22]+(d>=v.d+5)*wide[23];
        if(a)y+=l*wide[24]+t*wide[25]+z*wide[26]+o*wide[27];
        y+=(count>1)*wide[28]+__logf(1.f+count)*wide[30];
        y+=(v.d==0)*wide[31]+(v.L>=8)*wide[32]+(v.L>=12)*wide[33];
        y+=r*t*wide[34]+r*l*wide[35];
    }
    y+=(pa&&!a)*wide[29]+fminf(0.f,fmaxf(-10.f,p_lp))*wide[36]+(!a)*top*wide[37];
    y+=(o>.125f&&!pa)*wide[38]+(pa&&!a&&top==0.f)*wide[39];
    return sigmoid(fminf(20.f,fmaxf(-30.f,y)));
}
__global__ __launch_bounds__(512)
void rank_tree(const BasePool* a,const Outputs* b,const int* h,const int* pos,
               const int* hits,Tree* out,int depth=T) {
    __shared__ Nodes s;
    int i=threadIdx.x,n=*pos+1;
    int p=0,d=0,tok=-1;
    float raw=0;
    if(proposed(i,depth)) {
        p=pid(*a,*b,i);tok=token(*a,*b,i);
        d=i<Pure?a->dep[i]:(i-Pure)/B+1;
        raw=i<Pure?a->lp[i]:b->score[(i-Pure)/B][(i-Pure)%B];
    }
    s.tok[i]=tok;s.dep[i]=d;s.par[i]=p;s.lp[i]=raw;
    s.rec[i]=s.delta[i]=s.mass[i]=0;s.children[i]=0;s.index[i]=-1;
    if(i<Spans)s.span[i]=Span{};
    __syncthreads();
    int id=i;
    if(i>=Pure && i<Neural && d){
        for(int j=begin_at(d);j<begin_at(d+1);++j)
            if(equal_path(s,i,j)){id=j;break;}
    }
    s.canon[i]=id;
    int hit=i<Leaders?hits[i]:0;
    int order=hit>>13,age=8192-(hit&8191);
    float w=__expf(.19f*(order-2))*__powf(1.f+age/48.f,-.38f);
    float priority=hit && id==i?w*__expf(.6f*raw):-1.f;
    if(i<Leaders) s.priority[i]=priority;
    __syncthreads();
    if(i<Leaders && priority>0.f) {
        int k=0;
        #pragma unroll 4
        for(int j=0;j<Leaders;j++)k+=s.priority[j]>priority||(s.priority[j]==priority&&j<i);
        if(k<Spans)s.span[k]={i<Neural?i:0,d,order,age,i<Neural?0:i-Neural+1,w};
    }
    if(i && i<Neural && d){
        atomicOr(&s.children[s.canon[p]],i<Pure?1:2);
        float q=__expf(fminf(0.f,raw-s.lp[p]));
        if(i>=Pure)s.rec[id]=q;
        else s.delta[i]=q;
    }
    __syncthreads();
    // Each retrieved path occupies 23 indices keyed by its absolute depth.
    if(i>=Neural && i<Offers){
        auto v=s.span[(i-Neural)/T];
        int u=1+(i-Neural)%T,off=u-v.d;
        if(u<=depth && off>0 && off<=v.age && (!v.d||v.L>=6||off<=14)){
            p=(off==1?v.p:i-1);
            tok=h[n-v.age+off-1];d=u;
            s.tok[i]=tok;s.par[i]=p;s.dep[i]=d;
        }
    }
    __syncthreads();
    if(i>=Neural && d) {
        for(int j=begin_at(d);j<begin_at(d+1);j++)if(equal_path(s,i,j)){id=j;break;}
        if(id==i)for(int j=Pure+(d-1)*B;j<Pure+d*B;j++)if(equal_path(s,i,j)){id=j;break;}
        if(id==i)for(int j=Neural+d-1;j<i;j+=T)if(equal_path(s,i,j)){id=j;break;}
        s.canon[i]=id;
    }
    __syncthreads();
    bool active=d && id==i,neural=i<Neural;
    p=s.canon[p];
    float q=0.f,delta=0.f;
    if(active && neural) {
        q=d==1?s.delta[i]:(s.delta[i]+s.rec[i])*(s.children[p]==3?.5f:1.f);
        delta=__logf(fmaxf(q,1.e-30f));
    }
    s.par[i]=p;s.delta[i]=delta;
    float votes=0.f;int count=0;Span vote{};
    if(active){
        #pragma unroll
        for(int j=0;j<Spans;j++)if(s.canon[Neural+j*T+d-1]==i && s.dep[Neural+j*T+d-1]==d) {
            Span v=s.span[j];
            votes+=v.w;++count;
            if(v.w>vote.w)vote=v;
        }
    }
    s.sum[i]=votes;
    __syncthreads();
    float lp=0.f;
    if(active && neural)for(int j=i;j;j=s.par[j])lp+=s.delta[j];
    s.lp[i]=lp;
    if(neural){
        float top=0.f,mass=0.f,ent=0.f;
        if(s.children[i]){
            for(int j=begin_at(d+1);j<begin_at(d+2);j++)if(s.par[j]==i){
                float x=__expf(s.delta[j]);top=fmaxf(top,x);mass+=x;ent+=entropy(x);
            }
            for(int j=Pure+d*B;j<Pure+(d+1)*B;j++)if(s.canon[j]==j&&s.par[j]==i){
                float x=__expf(s.delta[j]);top=fmaxf(top,x);mass+=x;ent+=entropy(x);
            }
        }
        s.top[i]=top;s.entropy[i]=ent+entropy(fmaxf(0.f,1-mass));
    }
    __syncthreads();
    float prob=0.f;
    if(active)prob=rank_conditional(d,delta,q,p<Neural?s.top[p]:0.f,p<Neural?s.entropy[p]:0.f,
                       s.lp[p],neural,p<Neural,count,vote,votes,s.sum[p]);
    s.mass[i]=prob;
    __syncthreads();
    float cost=CUDART_INF_F;
    if(active){
        float total=0;
        if(p<Neural){
            for(int j=begin_at(d);j<begin_at(d+1);j++)if(s.par[j]==p)total+=s.mass[j];
            for(int j=Pure+(d-1)*B;j<Pure+d*B;j++)if(s.par[j]==p)total+=s.mass[j];
        }
        #pragma unroll
        for(int j=0;j<Spans;j++)if(s.par[Neural+j*T+d-1]==p)total+=s.mass[Neural+j*T+d-1];
        cost=fmaxf(.00001f,__logf(fmaxf(1.f,total))-__logf(prob));
    }
    s.sum[i]=cost;
    __syncthreads();
    if(active)for(int j=p;j;j=s.par[j])cost+=s.sum[j];
    if(!i)cost=0;
    s.lp[i]=cost;
    __syncthreads();
    // Each equal-cost tie goes to the earlier row. The strictly positive
    // edge cost also ensures every ancestor precedes its descendants.
    // Sort only buckets intersecting the returned prefix. Integer counts
    // and a full FP32 comparison within each bucket make the order exact.
    // The linked lists can be populated in any order.
    __shared__ int count_bin[512],head[512],next[512],offset[16];
    count_bin[i]=0;head[i]=-1;
    __syncthreads();
    int bucket=min(511,__float2int_rd(fminf(63.99f,cost)*8));
    if(active||!i){
        atomicAdd(count_bin+bucket,1);
        next[i]=atomicExch(head+bucket,i);
    }
    __syncthreads();
    int v=count_bin[i],l=i&31;
    #pragma unroll
    for(int j=1;j<32;j*=2) {
        int other=__shfl_up_sync(~0u,v,j);
        if(l>=j)v+=other;
    }
    if(l==31)offset[i/32]=v;
    __syncthreads();
    int total=0;
    #pragma unroll
    for(int j=0;j<16;j++)total+=(j<i/32)?offset[j]:0;
    count_bin[i]=total+v-count_bin[i];
    __syncthreads();
    int rank=count_bin[bucket];
    if(active||!i) {
        if(rank<32)for(int j=head[bucket];j>=0;j=next[j])
            rank+=s.lp[j]<cost || (s.lp[j]==cost && j<i);
        s.index[i]=rank;
    }
    __syncthreads();
    if((active||!i)&&rank<32){
        unsigned mask=1u;
        for(int j=i;j;j=s.par[j])mask|=1u<<s.index[j];
        out->tok[rank]=tok;out->par[rank]=i?s.index[p]:-1;
        out->dep[rank]=d;out->ancestors[rank]=mask;
        out->cost[rank]=cost;
        float* f=out->side[rank];
        f[0]=float(neural);f[1]=delta;
        f[2]=p<Neural?s.entropy[p]:0.f;f[3]=p<Neural?s.top[p]:0.f;
        f[4]=vote.L*.125f;f[5]=__logf(1.f+vote.age)*.2f;
        f[6]=__logf(1.f+votes);f[7]=count?(d-vote.d)*.125f:0.f;
    }
}
} // namespace spancast_poe
