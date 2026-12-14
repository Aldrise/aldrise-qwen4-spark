#pragma once
// W14 standalone proposal builders with fitted coefficients.
// Append prompt IDs, the first prefill winner, then only verified IDs.
// Reinitialize the session on every new request. No acceptance logic.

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
namespace w14 {
constexpr int F=30, R=8, C=16;
using Features=std::array<float,F>;
struct Beam {
    int n,root,hist[5],par[192],tok[192],dep[192];
    float lp[192]; // cumulative, root = 0
};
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
    void pool(const SAM& sam,const Beam& b,int lo){
        if(b.n<2||b.n>192||sam.h.empty()||b.tok[0]!=sam.h.back()||lo<2||lo>16)
            throw std::invalid_argument("bad beam, order or anchor");
        v.clear();v.reserve(896);v.emplace_back();v[0].tok=b.tok[0];v[0].neural=1;
        int map[192]={},best[5]={};
        for(int i=1;i<b.n;i++){
            if(b.par[i]<0||b.par[i]>=i||!std::isfinite(b.lp[i])||b.lp[i]>b.lp[b.par[i]]+1.e-5f)
                throw std::invalid_argument("bad parent or log probability");
            int p=map[b.par[i]],j=map[i]=add(p,b.tok[i]);
            Node& x=v[j];if(x.neural)continue;
            x.neural=1;x.lp=b.lp[i];x.q=std::exp(x.lp-v[p].lp);
            Node& t=v[p];t.top=std::max(t.top,x.q);t.mass+=x.q;t.entropy+=ent(x.q);
            if(x.d<=4&&(!best[x.d]||x.lp>v[best[x.d]].lp))best[x.d]=j;
        }
        for(auto& t:v)t.entropy+=ent(std::max(0.f,1.f-t.mass));
        // Also query from high-probability proposed prefixes without inserting them.
        for(int dep=0;dep<=4;dep++){
            int pivot=best[dep];if(dep&&(!pivot||v[pivot].lp< -2.8f))continue;
            int stack[4],u=pivot;
            for(int i=dep-1;i>=0;--i){stack[i]=v[u].tok;u=v[u].par;}
            auto cur=sam.tail();
            for(int i=0;i<dep;i++)cur=sam.advance(cur,stack[i]);
            sam.query(cur,lo,[&](int start,int order,int r){
                if(dep&&r>=3)return;
                int p=pivot,age=int(sam.h.size())-start;
                float w=std::exp(.19f*(order-2)) / std::pow(1.f+age/48.f,.38f);
                for(int k=0;k<std::min(age,dep?12:32);k++){
                    p=add(p,sam.h[start+k]);auto& x=v[p];
                    ++x.count;x.votes+=w;
                    if(w>x.src){x.src=w;x.L=order;x.age=age;x.offset=k+1;x.rank=r;}
                }
            });
        }
    }
    Features features(int j)const{
        auto& x=v[j];auto& p=v[x.par];
        float a=x.neural,s=float(x.count>0),d=x.d/8.f;
        float l=x.L/8.f,t=std::log1p(x.age)/5.f,z=std::log1p(x.votes),o=x.offset/8.f;
        float q=a?std::max(-12.f,x.lp-p.lp):0.f;
        float m=a?std::log(std::max(1.e-4f,1-x.q)):0;
        float share=p.votes>0?std::min(1.f,x.votes/p.votes):0;
        return {1.f,a,s,a*s,q,m,p.entropy,p.top,d,std::min(d,1.f),float(x.d==1),
                s*q,s*m,s*p.entropy,s*p.top,l,t,z,o,x.rank/4.f,share,
                float(x.offset==1),float(x.offset>=2),float(x.offset>=5),l*a,
                t*a,z*a,o*a,float(x.count>1),float(p.neural&&!a)};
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
    Tree select(int width)const{
        if(width<2||width>int(v.size()))throw std::invalid_argument("tree budget");
        std::vector<int> order(v.size());for(size_t i=0;i<v.size();i++)order[i]=i;
        std::partial_sort(order.begin(),order.begin()+width,order.end(),[&](int i,int j){
            return v[i].reach!=v[j].reach?v[i].reach>v[j].reach:i<j;});
        std::vector<char> keep(v.size());
        for(int i=0;i<width;i++)keep[order[i]]=1;
        Tree out;
        auto dfs=[&](auto&& self,int i,int parent)->void{
            int n=out.tok.size();
            out.tok.push_back(v[i].tok);out.par.push_back(parent);out.reach.push_back(v[i].reach);
            for(int k=v[i].first;k>=0;k=v[k].next)if(keep[k])self(self,k,n);
        };
        dfs(dfs,0,-1);
        if(out.tok.size()!=size_t(width))throw std::logic_error("incomplete prefix closure");
        return out;
    }
    Tree build(const SAM& sam,const Beam& b,const Features& w,int lo=3,int width=32){
        pool(sam,b,lo);rank(w);return select(width);
    }
};
} // namespace w14

namespace w14_api {
struct Hybrid {
    using Beam=w14::Beam;
    using Tree=w14::Tree;
    w14::SAM history;
    w14::Builder builder;
    static constexpr w14::Features weights={-0x1.7c01240000000p+0f, 0x1.2751ca0000000p+1f, -0x1.2eea2a0000000p+0f, 0x1.4ddd480000000p+1f, 0x1.d967820000000p-1f, -0x1.3dd5940000000p-1f, -0x1.1c01d40000000p-1f, -0x1.71c1fa0000000p-2f, -0x1.33edaa0000000p-3f, -0x1.f21bde0000000p-4f, 0x1.077a840000000p-2f, -0x1.c087fe0000000p-2f, -0x1.41a8880000000p-2f, 0x1.dc69aa0000000p-4f, -0x1.16eaca0000000p+1f, -0x1.061df20000000p+0f, 0x1.8cb4460000000p+0f, 0x1.159eca0000000p+0f, 0x1.7031980000000p-1f, -0x1.6056e20000000p+0f, 0x1.8eb67a0000000p+0f, -0x1.f42ece0000000p-1f, -0x1.a6961c0000000p-3f, 0x1.0a08ca0000000p-1f, 0x1.f9b9b60000000p-1f, -0x1.16c7640000000p+0f, -0x1.0e96020000000p+0f, -0x1.363d5a0000000p+0f, -0x1.535f000000000p-2f, -0x1.2e98440000000p-1f};
    void append(int id) { history.append(id); }
    Tree propose(const Beam& beam,int width=32,int min_match=3) {
        return builder.build(history,beam,weights,min_match,width);
    }
};
}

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
namespace w14wide {
constexpr int F=40, R=8, C=16;
using Features=std::array<float,F>;
struct Beam {
    int n,root,hist[5],par[192],tok[192],dep[192];
    float lp[192]; // cumulative, root = 0
};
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
    void pool(const SAM& sam,const Beam& b,int lo){
        if(b.n<2||b.n>192||sam.h.empty()||b.tok[0]!=sam.h.back()||lo<2||lo>16)
            throw std::invalid_argument("bad beam, order or anchor");
        v.clear();v.reserve(896);v.emplace_back();v[0].tok=b.tok[0];v[0].neural=1;
        int map[192]={};
        for(int i=1;i<b.n;i++){
            if(b.par[i]<0||b.par[i]>=i||!std::isfinite(b.lp[i])||b.lp[i]>b.lp[b.par[i]]+1.e-5f)
                throw std::invalid_argument("bad parent or log probability");
            int p=map[b.par[i]],j=map[i]=add(p,b.tok[i]);
            Node& x=v[j];if(x.neural)continue;
            x.neural=1;x.lp=b.lp[i];x.q=std::exp(x.lp-v[p].lp);
            Node& t=v[p];t.top=std::max(t.top,x.q);t.mass+=x.q;t.entropy+=ent(x.q);

        }
        for(auto& t:v)t.entropy+=ent(std::max(0.f,1.f-t.mass));
        // Also query from high-probability proposed prefixes without inserting them.
        int nn=v.size();for(int pivot=0;pivot<nn;pivot++){
            int dep=v[pivot].d;
            if(dep>23||v[pivot].lp< -7.f)continue;
            int stack[23],u=pivot;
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
    }
    Features features(int j)const{
        auto& x=v[j];auto& p=v[x.par];
        float a=x.neural,s=float(x.count>0),d=x.d/8.f;
        float l=x.L/8.f,t=std::log1p(x.age)/5.f,z=std::log1p(x.votes),o=x.offset/8.f;
        float q=a?std::max(-12.f,x.lp-p.lp):0.f;
        float m=a?std::log(std::max(1.e-4f,1-x.q)):0;
        float share=p.votes>0?std::min(1.f,x.votes/p.votes):0;
        return {1.f,a,s,a*s,q,m,p.entropy,p.top,d,std::min(d,1.f),float(x.d==1),
                s*q,s*m,s*p.entropy,s*p.top,l,t,z,o,x.rank/4.f,share,
                float(x.offset==1),float(x.offset>=2),float(x.offset>=5),l*a,
                t*a,z*a,o*a,float(x.count>1),float(p.neural&&!a),
                std::log1p(float(x.count)), float(x.offset>0&&x.offset==x.d),
                float(x.L>=8),float(x.L>=12),d*t,d*l,
                std::min(0.f,std::max(-10.f,p.lp)),(1-a)*p.top,
                float(x.offset>1&&!p.neural),float(p.neural&&!a&&p.top==0)};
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
    Tree select(int width,int depth=0,const unsigned char* defer=nullptr)const{
        if(width<2||width>int(v.size()))throw std::invalid_argument("tree budget");
        std::vector<int> order;
        order.reserve(v.size());
        for(size_t i=0;i<v.size();i++)if(!depth || v[i].d<=depth)order.push_back(i);
        if(order.size()<size_t(width))throw std::logic_error("undersized proposal pool");
        std::partial_sort(order.begin(),order.begin()+width,order.end(),[&](int i,int j){
            if(defer && defer[i]!=defer[j])return defer[i]<defer[j];
            return v[i].reach!=v[j].reach?v[i].reach>v[j].reach:i<j;});
        std::vector<char> keep(v.size());
        for(int i=0;i<width;i++)keep[order[i]]=1;
        Tree out;
        auto dfs=[&](auto&& self,int i,int parent)->void{
            int n=out.tok.size();
            out.tok.push_back(v[i].tok);out.par.push_back(parent);out.reach.push_back(v[i].reach);
            for(int k=v[i].first;k>=0;k=v[k].next)if(keep[k])self(self,k,n);
        };
        dfs(dfs,0,-1);
        if(out.tok.size()!=size_t(width))throw std::logic_error("incomplete prefix closure");
        return out;
    }
    Tree build(const SAM& sam,const Beam& b,const Features& w,int lo=3,int width=32){
        pool(sam,b,lo);rank(w);return select(width);
    }
};
} // namespace w14wide

namespace w14_api {
struct Wide {
    using Beam=w14wide::Beam;
    using Tree=w14wide::Tree;
    w14wide::SAM history;
    w14wide::Builder builder;
    static constexpr w14wide::Features weights={-0x1.9728440000000p-2f, 0x1.fe165a0000000p-1f, -0x1.8213700000000p-1f, 0x1.47970c0000000p-1f, 0x1.ccc7a20000000p-1f, -0x1.477ac20000000p-1f, -0x1.a934720000000p-2f, -0x1.11ef520000000p-2f, -0x1.bee9140000000p-2f, 0x1.412b220000000p-4f, 0x1.4613be0000000p-3f, -0x1.65893a0000000p-2f, -0x1.30de0a0000000p-3f, 0x1.1cabb40000000p-1f, -0x1.5df5420000000p-2f, -0x1.db1c240000000p-1f, 0x1.4bebc40000000p-4f, 0x1.7c400c0000000p-1f, 0x1.991e340000000p-2f, -0x1.2f14c20000000p+1f, 0x1.7562f60000000p+0f, -0x1.ad59e00000000p-2f, -0x1.56cd020000000p-2f, 0x1.2ef7f40000000p-3f, 0x1.99d1100000000p-1f, -0x1.5bd36c0000000p-2f, -0x1.b9e24c0000000p-1f, 0x1.69cada0000000p+0f, -0x1.3daa920000000p-1f, -0x1.5c70540000000p+0f, 0x1.0b3de40000000p-1f, 0x1.1a13ae0000000p-1f, 0x1.396f5a0000000p-3f, 0x1.d0e7220000000p-3f, 0x1.8826660000000p-1f, -0x1.4f9c4e0000000p-2f, 0x1.ff8e5e0000000p-8f, -0x1.c694500000000p+0f, -0x1.0c9d560000000p-5f, 0x1.6c00920000000p+0f};
    void append(int id) { history.append(id); }
    Tree propose(const Beam& beam,int width=32,int min_match=2) {
        return builder.build(history,beam,weights,min_match,width);
    }
};
}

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
namespace w14deep {
constexpr int F=40, R=8, C=16;
using Features=std::array<float,F>;
struct Beam {
    int n,root,hist[5],par[192],tok[192],dep[192];
    float lp[192]; // cumulative, root = 0
};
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
    void pool(const SAM& sam,const Beam& b,int lo){
        if(b.n<2||b.n>192||sam.h.empty()||b.tok[0]!=sam.h.back()||lo<2||lo>16)
            throw std::invalid_argument("bad beam, order or anchor");
        v.clear();v.reserve(896);v.emplace_back();v[0].tok=b.tok[0];v[0].neural=1;
        int map[192]={},best[24]={};
        for(int i=1;i<b.n;i++){
            if(b.par[i]<0||b.par[i]>=i||!std::isfinite(b.lp[i])||b.lp[i]>b.lp[b.par[i]]+1.e-5f)
                throw std::invalid_argument("bad parent or log probability");
            int p=map[b.par[i]],j=map[i]=add(p,b.tok[i]);
            Node& x=v[j];if(x.neural)continue;
            x.neural=1;x.lp=b.lp[i];x.q=std::exp(x.lp-v[p].lp);
            Node& t=v[p];t.top=std::max(t.top,x.q);t.mass+=x.q;t.entropy+=ent(x.q);
            if(x.d<=23&&(!best[x.d]||x.lp>v[best[x.d]].lp))best[x.d]=j;
        }
        for(auto& t:v)t.entropy+=ent(std::max(0.f,1.f-t.mass));
        // Also query from high-probability proposed prefixes without inserting them.
        for(int dep=0;dep<=23;dep++){
            int pivot=best[dep];if(dep&&(!pivot||v[pivot].lp< -5.5f))continue;
            int stack[23],u=pivot;
            for(int i=dep-1;i>=0;--i){stack[i]=v[u].tok;u=v[u].par;}
            auto cur=sam.tail();
            for(int i=0;i<dep;i++)cur=sam.advance(cur,stack[i]);
            sam.query(cur,lo,[&](int start,int order,int r){
                if(dep&&r>=3)return;
                if(dep>4&&(order<4||r>0))return;
                int p=pivot,age=int(sam.h.size())-start;
                float w=std::exp(.19f*(order-2)) / std::pow(1.f+age/48.f,.38f);
                for(int k=0;k<std::min(age,47-dep);k++){
                    p=add(p,sam.h[start+k]);auto& x=v[p];
                    ++x.count;x.votes+=w;
                    if(w>x.src){x.src=w;x.L=order;x.age=age;x.offset=k+1;x.rank=r;}
                }
            });
        }
    }
    Features features(int j)const{
        auto& x=v[j];auto& p=v[x.par];
        float a=x.neural,s=float(x.count>0),d=x.d/8.f;
        float l=x.L/8.f,t=std::log1p(x.age)/5.f,z=std::log1p(x.votes),o=x.offset/8.f;
        float q=a?std::max(-12.f,x.lp-p.lp):0.f;
        float m=a?std::log(std::max(1.e-4f,1-x.q)):0;
        float share=p.votes>0?std::min(1.f,x.votes/p.votes):0;
        return {1.f,a,s,a*s,q,m,p.entropy,p.top,d,std::min(d,1.f),float(x.d==1),
                s*q,s*m,s*p.entropy,s*p.top,l,t,z,o,x.rank/4.f,share,
                float(x.offset==1),float(x.offset>=2),float(x.offset>=5),l*a,
                t*a,z*a,o*a,float(x.count>1),float(p.neural&&!a),
                std::log1p(float(x.count)), float(x.offset>0&&x.offset==x.d),
                float(x.L>=8),float(x.L>=12),d*t,d*l,
                std::min(0.f,std::max(-10.f,p.lp)),(1-a)*p.top,
                float(x.offset>1&&!p.neural),float(p.neural&&!a&&p.top==0)};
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
    Tree select(int width)const{
        if(width<2||width>int(v.size()))throw std::invalid_argument("tree budget");
        std::vector<int> order(v.size());for(size_t i=0;i<v.size();i++)order[i]=i;
        std::partial_sort(order.begin(),order.begin()+width,order.end(),[&](int i,int j){
            return v[i].reach!=v[j].reach?v[i].reach>v[j].reach:i<j;});
        std::vector<char> keep(v.size());
        for(int i=0;i<width;i++)keep[order[i]]=1;
        Tree out;
        auto dfs=[&](auto&& self,int i,int parent)->void{
            int n=out.tok.size();
            out.tok.push_back(v[i].tok);out.par.push_back(parent);out.reach.push_back(v[i].reach);
            for(int k=v[i].first;k>=0;k=v[k].next)if(keep[k])self(self,k,n);
        };
        dfs(dfs,0,-1);
        if(out.tok.size()!=size_t(width))throw std::logic_error("incomplete prefix closure");
        return out;
    }
    Tree build(const SAM& sam,const Beam& b,const Features& w,int lo=3,int width=32){
        pool(sam,b,lo);rank(w);return select(width);
    }
};
} // namespace w14deep

namespace w14_api {
struct Deep {
    using Beam=w14deep::Beam;
    using Tree=w14deep::Tree;
    w14deep::SAM history;
    w14deep::Builder builder;
    static constexpr w14deep::Features weights={-0x1.baf90c0000000p-2f, 0x1.02d22c0000000p+0f, -0x1.4526ec0000000p-1f, 0x1.9df9f20000000p-1f, 0x1.cdbbc00000000p-1f, -0x1.45ca0a0000000p-1f, -0x1.b56b8c0000000p-2f, -0x1.0f757c0000000p-2f, -0x1.dc1d2e0000000p-2f, 0x1.e37bca0000000p-3f, 0x1.7f43020000000p-3f, -0x1.654a100000000p-2f, -0x1.3d93360000000p-3f, 0x1.fb30e20000000p-2f, -0x1.b64b580000000p-2f, -0x1.b9ff760000000p-3f, -0x1.9751bc0000000p-4f, 0x1.2f909e0000000p-1f, 0x1.b6b2000000000p-6f, -0x1.cbf6800000000p+0f, 0x1.925fe00000000p+0f, -0x1.b1add20000000p-2f, -0x1.b1400a0000000p-3f, 0x1.8bbf720000000p-4f, 0x1.cb87940000000p-2f, -0x1.8baa780000000p-3f, -0x1.6981a00000000p-1f, -0x1.f63a6a0000000p-2f, -0x1.6e77460000000p-1f, -0x1.531c640000000p+0f, 0x1.2a583a0000000p-2f, 0x1.181cea0000000p-1f, 0x1.2a09180000000p-4f, -0x1.334a1a0000000p-4f, 0x1.c6cb340000000p-1f, -0x1.d57dd80000000p-3f, 0x1.2478280000000p-6f, -0x1.c66d1e0000000p+0f, -0x1.e740a60000000p-4f, 0x1.219ffe0000000p+0f};
    void append(int id) { history.append(id); }
    Tree propose(const Beam& beam,int width=32,int min_match=2) {
        return builder.build(history,beam,weights,min_match,width);
    }
};
}
#if defined(__CUDACC__) && !defined(W14_TREE_ONLY)
#include "w14_mix12.cuh"
#endif
