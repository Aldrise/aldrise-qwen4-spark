// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside w17span. The ranker's M-prefix is ancestor closed.
// Map it to DFS layout for GDN and preserve original priorities for cuts.
__global__ void w20_dfs_k(Buffers* p,int m,TreeOutput out,Profile* prof) {
    int i=threadIdx.x;
    unsigned long long begin;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
    if(prof && i<blocks) prof->sm[i]=unsigned(p->ticks[64+i]);
    if(i>=32)return;
    auto& t=p->tree;
    bool valid=i<m;
    unsigned path=valid?t.ancestors[i]:0;
    int pred=valid?t.par[i]:-2;
    int row=0;
    for(int j=0;j<m;j++) {
        unsigned b=__shfl_sync(~0u,path,j);
        unsigned diff=path^b;
        row+=((path&b)==b && diff) || ((path&b)!=path && (b&(diff&-diff)));
    }
    int prow=__shfl_sync(~0u,row,max(0,pred));
    unsigned siblings=__match_any_sync(~0u,pred);
    unsigned side=__ballot_sync(~0u,valid && (siblings&((1u<<i)-1u)));
    unsigned forks=__reduce_or_sync(~0u,pred>=0 && __popc(siblings)>1 ? 1u<<prow : 0u);
    unsigned mask=0;
    for(int j=0;j<m;j++) {
        int r2=__shfl_sync(~0u,row,j);
        if(path&(1u<<j)) mask|=1u<<r2;
    }
    const int primary=min(17,__popc(__ballot_sync(~0u,valid && !(path&side))));
    if(valid) {
        out.parent[row]=i?prow:-1;
        out.depth[row]=t.dep[i];
        out.anc[row]=mask;
        out.snap[row]=(forks&(1u<<row)) ? __popc(forks&((1u<<row)-1u)) : -1;
        out.branch[row]=int(bool(path&side));
        out.reach[row]=__expf(-fminf(68.f,t.cost[i]));
        p->rank[row]=i;
        for(int j=0;j<8;j++)p->side[row][j]=t.side[i][j];
        if(i) {
            out.draft[row-1]=t.tok[i];
            if(out.ids && out.probs && out.lens) {
                out.ids[(row-1)*32]=t.tok[i];
                out.probs[(row-1)*32]=1.;
                out.lens[row-1]=1;
            }
        } else p->primary=primary;
    }
    if(!i && prof) {
        unsigned long long end;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
        prof->ns=begin-p->start;
        prof->select=end-begin;
        prof->spine=primary-1;
        prof->live_slot=prof->slot_nodes=0;
    }
}
