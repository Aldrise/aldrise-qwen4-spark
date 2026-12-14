#pragma once
#include "wide_dual.hpp"
namespace spancast_dual {
// Exact best-first evaluation of Wide L2. Only ancestor retrieval pivots
// can contribute to a node, and its siblings alone determine its local
// normalization. Process those pivots in original insertion order. Keep
// the creation order of unseen suffix nodes as a stable tie-break.
struct FrontierRanker {
    struct Aux { int first=-1,tail=-1,tie,index=-1; w16wide::SAM::Cursor cur{}; };
    struct Vote { int start,L,age,rank,t,stop,key,next; float weight; };
    struct Pick { float reach; int tie,id; bool operator<(const Pick& y)const {
        return reach!=y.reach?reach<y.reach:tie>y.tie;
    }};
    w16wide::Builder b;
    std::vector<Aux> aux;
    std::vector<Vote> votes;
    std::vector<Pick> queue;
    // Cache prefix-independent age factors by age. Growing requests
    // pay for one extra value at each newly observed length.
    struct Age { float div,log,side; };
    std::vector<Age> ages;
    float factors[17]{},counts[97]{};
    FrontierRanker() {
        for(int j=2;j<=16;j++)factors[j]=std::exp(.19f*(j-2));
        for(int j=1;j<=96;j++)counts[j]=std::log1p(float(j));
        b.v.reserve(512);aux.reserve(512);votes.reserve(512);queue.reserve(512);
    }
    void step(const w16wide::SAM& sam,int id,Vote src) {
        int j=b.add(id,sam.h[src.start+src.t]);
        if(j==int(aux.size())) aux.push_back(Aux{-1,-1,src.key+src.t});
        auto& node=b.v[j];
        ++node.count;node.votes+=src.weight;
        if(src.weight>node.src) {
            node.src=src.weight;node.L=src.L;node.age=src.age;
            node.rank=src.rank;node.offset=src.t+1;
        }
        if(++src.t<src.stop) {
            auto& a=aux[j];src.next=-1;
            if(a.tail<0)a.first=votes.size();
            else votes[a.tail].next=votes.size();
            a.tail=votes.size();votes.push_back(src);
        }
    }
    void expand(const w16wide::SAM& sam,int id,int depth,const w16wide::Features& w) {
        auto& a=aux[id]; auto& cur=b.v[id];
        int d=cur.d;
        if(d>=depth)return;
        const float lp=cur.lp;
        // Retrieval is admitted only from neural nodes existing before
        // the archive expansion. Descendants cannot exceed their parent.
        const bool query=cur.neural && lp>=-7.f;
        if(query) a.cur=id?sam.advance(aux[cur.par].cur,cur.tok):sam.tail();
        auto pivot=a.cur;
        for(int j=a.first;j>=0;j=votes[j].next) step(sam,id,votes[j]);
        if(query) sam.query(pivot,2,[&](int start,int order,int r) {
            if((d&&r>=4)||(d>4&&r>=2)||(lp< -3.f&&r>0))return;
            int age=int(sam.h.size())-start;
            float weight=factors[order]/ages[age].div;
            int length=std::min(age,order>=6||!d?depth-d:std::min(14,depth-d));
            step(sam,id,{start,order,age,r,0,length,512+id*512+r*64,-1,weight});
        });
        // Children are linked newest-first, but FP32 sums must follow
        // original insertion order, including pure-only descendants.
        int children[96],n=0;
        auto& p=b.v[id];
        for(int j=p.first;j>=0;j=b.v[j].next) {
            assert(n<96);children[n++]=j;
        }
        for(int h=n-1;h>=0;--h) {
            auto& x=b.v[children[h]];
            if(!x.neural)continue;
            if(x.d==1) x.lp=x.raw_lp[0];
            else if(p.children==3) {
                float mix=0;
                if(x.lanes&1)mix+=.5f*std::exp(x.delta[0]);
                if(x.lanes&2)mix+=.5f*std::exp(x.delta[1]);
                x.lp=p.lp+std::log(std::max(1.e-30f,mix));
            } else x.lp=p.lp+x.delta[x.lanes==2];
            x.q=std::exp(x.lp-p.lp);
            p.top=std::max(p.top,x.q);p.mass+=x.q;
            p.entropy+=w16wide::Builder::ent(x.q);
        }
        p.entropy+=w16wide::Builder::ent(std::max(0.f,1.f-p.mass));
        p.mass=0;
        for(int h=n-1;h>=0;--h) {
            int j=children[h];auto& x=b.v[j];
            // Same operation order as the frozen 40-term predictor.
            // Omit known zero features and avoid constructing a temporary.
            float a=x.neural, d=x.d/8.f;
            float q=a?std::max(-12.f,x.lp-p.lp):0.f;
            float m=a?std::log(std::max(1.e-4f,1-x.q)):0.f;
            float logit=w[0]+a*w[1];
            if(x.count) { logit+=w[2]; logit+=a*w[3]; }
            logit+=q*w[4];logit+=m*w[5];
            logit+=p.entropy*w[6];logit+=p.top*w[7];
            logit+=d*w[8];logit+=std::min(d,1.f)*w[9];logit+=(x.d==1)*w[10];
            if(x.count) {
                float len=x.L/8.f,t=ages[x.age].log,z=std::log1p(x.votes),o=x.offset/8.f;
                logit+=q*w[11];logit+=m*w[12];logit+=p.entropy*w[13];logit+=p.top*w[14];
                logit+=len*w[15];logit+=t*w[16];logit+=z*w[17];logit+=o*w[18];
                logit+=(x.rank/4.f)*w[19];
                if(p.votes>0)logit+=std::min(1.f,x.votes/p.votes)*w[20];
                logit+=(x.offset==1)*w[21];logit+=(x.offset>=2)*w[22];logit+=(x.offset>=5)*w[23];
                if(a) {logit+=len*w[24];logit+=t*w[25];logit+=z*w[26];logit+=o*w[27];}
                logit+=(x.count>1)*w[28];logit+=(p.neural&&!a)*w[29];
                assert(x.count<=96);logit+=counts[x.count]*w[30];
                logit+=(x.offset==x.d)*w[31];logit+=(x.L>=8)*w[32];logit+=(x.L>=12)*w[33];
                logit+=(d*t)*w[34];logit+=(d*len)*w[35];
            }
            logit+=std::min(0.f,std::max(-10.f,p.lp))*w[36];
            logit+=(1-a)*p.top*w[37];logit+=(x.offset>1&&!p.neural)*w[38];
            logit+=(p.neural&&!a&&p.top==0)*w[39];
            x.q=1/(1+std::exp(-std::clamp(logit,-30.f,20.f)));
            p.mass+=x.q;
        }
        for(int h=n-1;h>=0;--h) {
            int j=children[h];auto& x=b.v[j];
            x.reach=std::max(1.e-30f,p.reach*(x.q/std::max(1.f,p.mass)));
            queue.push_back({x.reach,aux[j].tie,j});
            std::push_heap(queue.begin(),queue.end());
        }
    }
    // Only the first min(width-1,23) recurrent levels are read.
    // W9 inputs are the complete native pool. Preserve its ancestral
    // closure before trimming. w[40:56] must be zero, as in W27.
    template<class Base,class Rec>
    int propose(const w16wide::SAM& sam,const Base& a,const Rec& r,
                const w16wide::Features& w,Ranked& out,int cap=0,int width=48) {
        assert(width>=2 && width<=48 && !sam.h.empty() && sam.h.back()==a.root);
        int depth=std::min(width-1,23);
        w16wide::Beam q;
        int used=cap?admit_pure(q,a,cap):a.n;
        while(ages.size()<=sam.h.size()) {
            float j=float(ages.size());
            ages.push_back({std::pow(1.f+j/48.f,.38f),float(std::log1p(int(j))/5.f),std::log1p(j)/5.f});
        }
        aux.clear();votes.clear();b.v.clear();queue.clear();
        b.v.emplace_back();
        b.v[0].tok=a.root;b.v[0].reach=1;b.v[0].neural=1;
        auto init=[&](const auto& q) {
        for(int i=1;i<used&&q.dep[i]<=depth;i++) {
            auto& x=b.v.emplace_back();
            x.par=q.par[i]; x.tok=q.tok[i]; x.d=q.dep[i];
            x.next=b.v[x.par].first; b.v[x.par].first=i;
            x.neural=1;
            x.raw_lp[0]=q.lp[i];
            x.delta[0]=std::min(0.f,q.lp[i]-q.lp[q.par[i]]);
            x.lanes=x.d==1?3:1;
            b.v[q.par[i]].children|=1;
        }
        };
        if(cap)init(q);else init(a);
        b.v[0].children=3;
        int map[23][4];
        for(int j=0;j<4;j++)map[0][j]=j+1;
        for(int d=1;d<depth;d++) for(int j=0;j<4;j++) {
            int h=r.parent[d][j];
            int p=map[d-1][h];
            int i=map[d][j]=b.add(p,r.token[d][j]);
            auto& x=b.v[i];
            x.neural=1;x.lanes|=2;b.v[p].children|=2;
            x.delta[1]=std::min(0.f,r.score[d][j]-r.score[d-1][h]);
        }
        for(int j=0;j<int(b.v.size());j++)aux.push_back(Aux{-1,-1,j});
        queue.push_back({1,0,0});
        for(int i=0;i<width;i++) {
            assert(!queue.empty());
            std::pop_heap(queue.begin(),queue.end());
            int id=queue.back().id;queue.pop_back();
            auto& x=b.v[id];aux[id].index=i;
            out.tok[i]=x.tok;out.par[i]=i?aux[x.par].index:-1;out.reach[i]=x.reach;
            if(!i)std::fill_n(out.side[i],8,0.f);
            else {
                auto& p=b.v[x.par];
                const float side[8]={x.neural,x.neural?x.lp-p.lp:0.f,p.entropy,p.top,x.L/8.f,
                    ages[x.age].side,std::log1p(x.votes),x.offset/8.f};
                std::copy_n(side,8,out.side[i]);
            }
            if(i+1<width)expand(sam,id,depth,w);
        }
        return used;
    }
};
} // namespace spancast_dual
