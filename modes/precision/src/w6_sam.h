// SPDX-License-Identifier: Apache-2.0
// Host-side proposal policy. No accepted token or distribution is constructed here.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace w6sam {
inline int option(const char *name) {
    const char *s=std::getenv(name);
    return s && (std::strcmp(s,"1")==0 || std::strcmp(s,"2")==0) ? s[0]-'0' : 0;
}
inline int probe_sam=-1, probe_group=-1;
inline int mode() { static const int m=option("Q4_W6_SAM"); return probe_sam<0?m:probe_sam; }
inline int trace() { static const int t=option("Q4_W6_TRACE"); return t; }
inline bool think() { static const int t=option("Q4_SAM_IN_THINK"); return t==1; }
struct State {
    int prev=0, streak=0, cooldown[3]={};
    void tick() { for(int& x:cooldown) if(x>0)--x; }
    void update(int source, int k, int accepted) {
        if(source && accepted==k)
            streak=prev==source ? std::min(streak+1,3) : 1;
        else streak=0;
        if(source && accepted<3)cooldown[source]=accepted==0 ? 9 : 5;
        prev=source;
    }
};
inline int bucket(int cap,int run) {
    for(int m:{48,32,24,16,12,8}) if(m<=cap && m<=run+1)return m;
    return 0;
}
struct Proposal {
    int ml[3]={},run[3]={},source=0,width=0,score=0;
    int32_t tokens[159]={};
    // s=1 literal intra-generation, s=2 live Slot-SAM. Only non-control
    // tokens before the first stop are eligible, with the anchor in row 0.
    void offer(const State& state,int mode,int s,const int32_t *a,int length,
               int available,int cap,int disagreement,bool unique) {
        if(s<1 || s>2 || !a)return;
        int n=0;
        while(n<std::min(47,available) && a[n]>=0 && a[n]<248000)++n;
        ml[s]=length;run[s]=n;
        if(mode==0 || n<7 || state.cooldown[s]>0)return;
        const bool confirmed=state.prev==s && state.streak>0;
        const int floor=(s==1?4:5)+((mode==2 || confirmed)?0:1);
        if(length<floor || (s==2 && !unique && length<8 && mode==1))return;
        if(disagreement>0)n=std::min(n,disagreement-1);
        const int budget=confirmed?48:(length>=9?24:(length>=6?16:8));
        const int m=bucket(std::min(cap,budget),n);
        if(!m)return;
        const int rank=4*std::min(length,20)+m/4+int(confirmed)*12+(s==1?3:0);
        if(rank<=score)return;
        score=rank;source=s;width=m;std::copy_n(a,m-1,tokens);
    }
};
inline uint64_t fingerprint(const void *data,int size) {
    const uint8_t *p=static_cast<const uint8_t*>(data);
    uint64_t h=14695981039346656037ull;
    for(int i=0;i<size;++i)h=(h^p[i])*1099511628211ull;
    return h;
}
} // namespace w6sam
