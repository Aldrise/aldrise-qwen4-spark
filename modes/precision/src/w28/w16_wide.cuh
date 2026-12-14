#pragma once
// C++17 host proposal builder usable in CUDA translation units.
// Pass committed tokens to append(), including the anchor exactly once.
// build() only reads the index. No implicit acceptance or KV commit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>
namespace w16wide {
constexpr int F=56, R=8, C=16;
using Features=std::array<float,F>;
struct Beam {
    int n,root,hist[5],par[192],tok[192],dep[192];
    float lp[192]; // cumulative, root = 0
};
// ABI compatible with w12_capture.DT. The final array is not needed to propose.
// top1 and top2 carry target token IDs, margin carries p2 and fork is one-based.
struct Record {
    int P,start,slot,anchor;
    Beam p[2];
    int final[23],top1[23],top2[23];
    float margin[23];
    int fork;
};
static_assert(sizeof(Record)==6588);
struct SAM {
    struct State {
        int len=0, link=-1, num=0;
        std::array<int,R+1> ends{};
        std::unordered_map<int,int> next;
        int get(int c) const {
            auto it=next.find(c);return it==next.end()?-1:it->second;
        }
        void add(int i) { ends[num++%(R+1)]=i; }
        int recent(int j) const {return ends[(num-1-j)%(R+1)];}
    };
    std::vector<State> a{1};
    std::vector<int> h;
    int last=0;
    void append(int c){
        int n=a.size(),p=last;
        h.push_back(c);a.emplace_back();a[n].len=a[p].len+1;
        while(p>=0&&a[p].get(c)<0){a[p].next[c]=n;p=a[p].link;}
        if(p<0)a[n].link=0;
        else {
            int q=a[p].get(c);
            if(a[q].len==a[p].len+1)a[n].link=q;
            else {
                int r=a.size(); State copy=a[q];copy.len=a[p].len+1;
                a.emplace_back(std::move(copy));
                while(p>=0&&a[p].get(c)==q){a[p].next[c]=r;p=a[p].link;}
                a[n].link=a[q].link=r;
            }
        }
        last=n;
        // Clones inherit the old endpos class. Maintain only its R+1 latest ends.
        for(int v=n;v>0;v=a[v].link)a[v].add(int(h.size())-1);
    }
    struct Cursor{int v,l;};
    Cursor tail()const{return {last,int(h.size())};}
    Cursor advance(Cursor x,int id)const{
        while(x.v && a[x.v].get(id)<0){x.v=a[x.v].link;x.l=a[x.v].len;}
        int u=a[x.v].get(id);
        return u<0?Cursor{0,0}:Cursor{u,x.l+1};
    }
    // At most R distinct past endpoints. Prefer longer orders, then recency.
    // Nested lengths in a single state have the same set of continuations.
    template<class Fn> void query(Cursor x,int lo,Fn visit)const{
        int used[R],r=0;
        while(x.v && x.l>=lo && r<R){
            const State& s=a[x.v];
            int next=s.link;
            if(a[next].len<C){
                for(int j=0;j<std::min(s.num,R+1)&&r<R;j++){
                    int b=s.recent(j)+1;
                    if(b>=int(h.size())||std::find(used,used+r,b)!=used+r)continue;
                    used[r]=b;visit(b,std::min(C,x.l),r);++r;
                }
            }
            x={next,a[next].len};
        }
    }
};
struct Node {
    int par=-1,tok=-1,d=0,first=-1,next=-1;
    float lp=0,neural=0,entropy=0,top=0,mass=0;
    int count=0,L=0,age=0,offset=0,rank=0;
    float votes=0,src=0,q=0,reach=0;
    float raw_lp[2]={},delta[2]={};
    int lanes=0,children=0,stem=0;
};
struct Tree {
    std::vector<int> par,tok;
    std::vector<float> reach;
};
struct Builder {
    std::vector<Node> v;
    int add(int parent,int id){
        for(int j=v[parent].first;j>=0;j=v[j].next)if(v[j].tok==id)return j;
        Node u;u.tok=id;u.par=parent;u.d=1+v[parent].d;u.next=v[parent].first;
        int n=v.size();v[parent].first=n;v.push_back(u);return n;
    }
    static float ent(float x){return x>0?-x*std::log(x):0;}
    int k=0; float p2=0;
    // mode 0: v20. mode 1: primary v23 only. mode 2: both v23 pools.
    // Branch B candidates are admitted only along its exact stem or below it.
    void neural(const SAM& sam,const Record& r,int mode){
        if(sam.h.empty() || sam.h.back()!=r.anchor || mode<0 || mode>2)
            throw std::invalid_argument("bad anchor or mode");
        k=mode?r.fork:0;
        if(mode && (k<1 || k>6 || r.top1[k-1]==r.top2[k-1]))
            throw std::invalid_argument("bad split");
        p2=mode?r.margin[k-1]:0;
        if(!std::isfinite(p2)||p2<0||p2>1)throw std::invalid_argument("bad probability");
        v.clear(); v.reserve(1024); v.emplace_back();
        v[0].tok=r.anchor; v[0].neural=v[0].reach=1; v[0].stem=k?3:0;
        for(int lane=0;lane<(mode==2?2:1);++lane){
            const auto& b=r.p[lane];
            if(b.n<2||b.n>192||b.tok[0]!=r.anchor||b.dep[0]||b.lp[0]||b.par[0]!=-1)
                throw std::invalid_argument("bad root");
            const int bit=1<<lane;
            int map[192]={};
            for(int i=1;i<b.n;++i){
                int parent=b.par[i],d=b.dep[i];
                if(parent<0||parent>=i||d!=b.dep[parent]+1||d>31||
                    !std::isfinite(b.lp[i])||b.lp[i]>b.lp[parent]+1.e-5f||
                    b.tok[i]<0||b.tok[i]>=248320)
                    throw std::invalid_argument("invalid beam");
                int p=map[parent];
                if(p<0 || (lane && d<=k && b.tok[i]!=(d==k?r.top2[d-1]:r.top1[d-1]))){
                    map[i]=-1; continue;
                }
                int j=map[i]=add(p,b.tok[i]);
                auto& x=v[j];
                if((x.lanes&bit)&&x.raw_lp[lane]>=b.lp[i])continue;
                x.neural=1; x.lanes|=bit; v[p].children|=bit;
                x.raw_lp[lane]=b.lp[i];
                x.delta[lane]=std::min(0.f,b.lp[i]-b.lp[parent]);
            }
        }
        for(int j=1;j<int(v.size());++j){
            auto& x=v[j]; auto& t=v[x.par];
            const int l=(x.lanes&1)?0:1;
            if(mode==2&&x.d>k&&t.children==3){
                // Missing children receive zero probability in that lane.
                // Allocation favours the branch with the appropriate conditioning.
                float a=(x.lanes&1)?.15f*std::exp(x.delta[0]):0;
                float b=(x.lanes&2)?.85f*std::exp(x.delta[1]):0;
                x.lp=t.lp+std::log(std::max(a+b,1.e-30f));
            }else{
                // Preserve unblended cumulative log probabilities exactly.
                x.lp=(t.lp==t.raw_lp[l])?std::min(t.lp,x.raw_lp[l]):t.lp+x.delta[l];
            }
            x.q=std::exp(x.lp-t.lp);
            x.reach=x.lp;  // Ranked by cumulative log probability in neural-only mode.
            t.top=std::max(t.top,x.q);t.mass+=x.q;t.entropy+=ent(x.q);
        }
        for(auto& t:v)t.entropy+=ent(std::max(0.f,1.f-t.mass));
    }
    void wide(const SAM& sam,const Record& r,int lo=2){
        if(lo<2||lo>16)throw std::invalid_argument("invalid order");
        // Also query from high-probability proposed prefixes without inserting them.
        int nn=v.size();for(int pivot=0;pivot<nn;pivot++){
            int dep=v[pivot].d;
            if(dep>31||v[pivot].lp< -7.f)continue;
            int stack[31],u=pivot;
            for(int i=dep-1;i>=0;--i){stack[i]=v[u].tok;u=v[u].par;}
            auto cur=sam.tail();
            for(int i=0;i<dep;i++)cur=sam.advance(cur,stack[i]);
            sam.query(cur,lo,[&](int start,int order,int r){
                if(dep&&r>=4)return;
                if((dep>4&&r>=2)||(v[pivot].lp< -3.f&&r>0))return;
                int p=pivot,age=int(sam.h.size())-start;
                float w=std::exp(.19f*(order-2)) / std::pow(1.f+age/48.f,.38f);
                for(int k=0;k<std::min(age,(order>=6||!dep)?47-dep:std::min(14,47-dep));k++){
                    p=add(p,sam.h[start+k]);auto& x=v[p];
                    ++x.count;x.votes+=w;
                    if(w>x.src){x.src=w;x.L=order;x.age=age;x.offset=k+1;x.rank=r;}
                }
            });
        }
        if(k) for(size_t j=1;j<v.size();++j){
            auto& x=v[j]; int mask=v[x.par].stem;
            if(x.d<=k){
                if(x.tok!=r.top1[x.d-1])mask&=~1;
                if(x.tok!=(x.d==k?r.top2[x.d-1]:r.top1[x.d-1]))mask&=~2;
            }
            x.stem=mask;
        }
    }
    Features features(int j)const{
        auto& x=v[j];auto& p=v[x.par];
        float a=x.neural,s=float(x.count>0),d=x.d/8.f;
        float l=x.L/8.f,t=std::log1p(x.age)/5.f,z=std::log1p(x.votes),o=x.offset/8.f;
        float q=a?std::max(-12.f,x.lp-p.lp):0.f;
        float m=a?std::log(std::max(1.e-4f,1-x.q)):0;
        float share=p.votes>0?std::min(1.f,x.votes/p.votes):0;
        float before=float(x.d<=k && x.stem!=0),at=float(x.d==k && x.stem==2);
        float pa=float(x.d>k && x.stem==1),pb=float(x.d>k && x.stem==2);
        float b=float(x.d>k && (x.lanes&2));
        return {1.f,a,s,a*s,q,m,p.entropy,p.top,d,std::min(d,1.f),float(x.d==1),
                s*q,s*m,s*p.entropy,s*p.top,l,t,z,o,x.rank/4.f,share,
                float(x.offset==1),float(x.offset>=2),float(x.offset>=5),l*a,
                t*a,z*a,o*a,float(x.count>1),float(p.neural&&!a),
                std::log1p(float(x.count)), float(x.offset>0&&x.offset==x.d),
                float(x.L>=8),float(x.L>=12),d*t,d*l,
                std::min(0.f,std::max(-10.f,p.lp)),(1-a)*p.top,
                float(x.offset>1&&!p.neural),float(p.neural&&!a&&p.top==0),
                before,at,before*q,at*q,before*p2,at*p2,
                pa,pb,pa*q,pb*q,b,b*std::max(x.delta[1],-12.f),
                float(x.d>k && x.lanes==3),float(x.d>k && x.stem==0)*a,
                float(x.d==k+1&&x.stem!=0),a*k/6.f};
    }
    void rank(const Features& w){
        for(auto& x:v)x.mass=0;
        for(int j=1;j<int(v.size());j++){
            auto f=features(j);
            float logit=0;for(int i=0;i<F;i++)logit+=f[i]*w[i];
            auto& x=v[j];x.q=1/(1+std::exp(-std::clamp(logit,-30.f,20.f)));
            v[x.par].mass+=x.q;
        }
        v[0].reach=1;
        for(size_t i=1;i<v.size();i++){
            auto& x=v[i];auto& p=v[x.par];
            x.reach=std::max(1.e-30f,p.reach*(x.q/std::max(1.f,p.mass)));
        }
    }
    Tree select(int width,bool raw=false)const{
        if(width<2||width>int(v.size()))throw std::invalid_argument("tree budget");
        std::vector<int> order(v.size());for(size_t i=0;i<v.size();i++)order[i]=i;
        std::partial_sort(order.begin(),order.begin()+width,order.end(),[&](int i,int j){
            return v[i].reach!=v[j].reach?v[i].reach>v[j].reach:i<j;});
        std::vector<char> keep(v.size());
        for(int i=0;i<width;i++)keep[order[i]]=1;
        Tree out;
        auto dfs=[&](auto&& self,int i,int parent)->void{
            int n=out.tok.size();
            out.tok.push_back(v[i].tok);out.par.push_back(parent);out.reach.push_back(raw?std::exp(v[i].lp):v[i].reach);
            for(int k=v[i].first;k>=0;k=v[k].next)if(keep[k])self(self,k,n);
        };
        dfs(dfs,0,-1);
        if(out.tok.size()!=size_t(width))throw std::logic_error("incomplete prefix closure");
        return out;
    }
    Tree build(const SAM& sam,const Record& r,const Features* w,int width=32,int mode=0){
        neural(sam,r,mode);
        if(w){wide(sam,r);rank(*w);}
        return select(width,!w);
    }
};
} // namespace w16wide

