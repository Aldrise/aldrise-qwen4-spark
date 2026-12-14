#pragma once
// Host adapter for spancast_dual::{BasePool,Outputs}. Include w16_wide.cuh
// from astra_wave16/v24. Use each request's committed SAM through its anchor.
#include "w16_wide.cuh"
#include <cassert>
#include <algorithm>
#include <numeric>
#include <vector>
namespace spancast_dual {
struct Ranked {
    int tok[48],par[48];
    float reach[48],side[48][8];
};
static_assert(sizeof(Ranked)==2112);

// A cap of zero passes the whole native W9 pool. Compact lanes preserve
// all eight shared roots, the highest cumulative native scores at each
// deeper level and their entire parent chains, in native insertion order.
template<class Base>
inline int admit_pure(w16wide::Beam& b,const Base& src,int cap) {
    assert(cap==0||cap==2||cap==3);
    assert(src.n==121 && src.par[0]==-1 && src.dep[0]==0);
    int choices[24][3]{},count[24]{};
    bool keep[192]{};
    for(int i=0;i<src.n;i++) {
        int d=src.dep[i];
        if(!cap||d<=1) {keep[i]=true;continue;}
        assert(d<=23);
        int* row=choices[d];
        int j=count[d];
        while(j && src.lp[row[j-1]]<src.lp[i]) {
            if(j<cap) row[j]=row[j-1];
            --j;
        }
        if(j<cap) row[j]=i;
        count[d]=std::min(count[d]+1,cap);
    }
    if(cap) {
        for(int d=2;d<=23;d++)
            for(int k=0;k<count[d];k++) keep[choices[d][k]]=true;
        for(int i=src.n-1;i>0;i--) if(keep[i]) keep[src.par[i]]=true;
    }
    int map[192];
    b.n=0;b.root=src.root;
    std::copy_n(src.hist,5,b.hist);
    for(int i=0;i<src.n;i++) if(keep[i]){
        int j=map[i]=b.n++;
        b.tok[j]=src.tok[i];b.lp[j]=src.lp[i];b.dep[j]=src.dep[i];
        b.par[j]=i?map[src.par[i]]:-1;
    }
    return b.n;
}
inline void merge(w16wide::Builder& base,const w16wide::Builder& rec) {
    using Builder=w16wide::Builder;
    int map[192]={};
    for(int j=1;j<int(rec.v.size());j++) {
        const auto& edge=rec.v[j];
        int p=map[edge.par],i=map[j]=base.add(p,edge.tok);
        auto& x=base.v[i];
        assert(!(x.lanes&2));
        base.v[p].children|=2;
        x.neural=1;
        x.lanes|=2;
        x.delta[1]=edge.delta[0];
    }
    for(auto &x:base.v) x.top=x.mass=x.entropy=0;
    for(size_t j=1;j<base.v.size();j++) {
        auto& x=base.v[j];
        auto& parent=base.v[x.par];
        if(x.d==1) {
            assert(x.lanes==3);
            x.lp=x.raw_lp[0];
        } else if(parent.children==3) {
            float mix=0;
            if(x.lanes&1) mix+=.5f*std::exp(x.delta[0]);
            if(x.lanes&2) mix+=.5f*std::exp(x.delta[1]);
            x.lp=parent.lp+std::log(std::max(1.e-30f,mix));
        } else {
            assert(parent.children==x.lanes);
            x.lp=parent.lp+x.delta[x.lanes==2];
        }
        x.q=std::exp(x.lp-parent.lp);
        x.reach=x.lp;
        parent.top=std::max(parent.top,x.q);
        parent.mass+=x.q;
        parent.entropy+=Builder::ent(x.q);
    }
    for(auto& x:base.v) x.entropy+=Builder::ent(std::max(0.f,1.f-x.mass));
}
// Wide-L2 weights are the frozen 40 coefficients followed by 16 zeros.
// Pass the D23 outputs directly once both buffers have reached the host.
// Returned rank order is prefix-closed. Any width up through 48 can be read.
struct HostRanker {
    w16wide::Builder base,rec;
    std::vector<int> order,indices;
    template<class Base,class Rec>
    int propose(const w16wide::SAM& sam,const Base& a,const Rec& r,
                const w16wide::Features& w,Ranked& out,int cap=0) {
        w16wide::Record b{};
        b.anchor=a.root;
        int used=admit_pure(b.p[0],a,cap);
        base.neural(sam,b,0);
        auto& p=b.p[0];
        p.n=5+23*4;
        for(int j=0;j<4;j++) {
            assert(r.token[0][j]==p.tok[1+j] && r.score[0][j]==p.lp[1+j]);
        }
        for(int d=1;d<23;d++)for(int j=0;j<4;j++) {
            int i=d*4+j+5;
            p.par[i]=(d==1?1:d*4+1)+r.parent[d][j];
            p.dep[i]=d+1;
            p.tok[i]=r.token[d][j];
            p.lp[i]=r.score[d][j];
        }
        rec.neural(sam,b,0);
        merge(base,rec);
        base.wide(sam,b,2);
        base.rank(w);
        order.clear();
        for(int i=0;i<int(base.v.size());i++) if(base.v[i].d<=23) order.push_back(i);
        assert(order.size()>=48);
        std::partial_sort(order.begin(),order.begin()+48,order.end(),[&](int i,int j){
            return base.v[i].reach!=base.v[j].reach?base.v[i].reach>base.v[j].reach:i<j;});
        indices.assign(base.v.size(),-2);
        for(int i=0;i<48;i++) {
            int id=order[i]; indices[id]=i;
            const auto& x=base.v[id];
            out.par[i]=i?indices[x.par]:-1;
            out.tok[i]=x.tok;out.reach[i]=x.reach;
            assert(out.par[i]<i && (!i || out.par[i]>=0));
            if(i) {
                const auto& parent=base.v[x.par];
                const float side[8]={x.neural,x.neural?x.lp-parent.lp:0.f,parent.entropy,parent.top,
                    x.L/8.f,std::log1p(float(x.age))/5.f,std::log1p(x.votes),x.offset/8.f};
                std::copy_n(side,8,out.side[i]);
            } else std::fill_n(out.side[i],8,0.f);
        }
        return used;
    }
};
} // namespace spancast_dual
