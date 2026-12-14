// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included by w17_span.cu inside w17span. Each source is itself a tree.
// The fixed pure offsets follow backbone() in Wave 28. 121 + 92 + 2*16
// offers fit in one CTA. Duplicate prefixes share one row, never two
// independent chances at acceptance.
constexpr int Pure=121, Rec=Pure+T*B, End=Rec+32;

__device__ __forceinline__ int pure_begin(int d) {
    return d<=1 ? 1 : d<=5 ? 9+(d-2)*20 : d==6 ? 81 : 87+(d-7)*2;
}

__global__ void w18_pctree_k(Buffers* p, int m, int requested, TreeOutput out, Profile* prof) {
    const int i=threadIdx.x;
    __shared__ int parent[256], token[256], depth[256], canon[256], index[256];
    __shared__ int children[256], source[256], seq[32];
    __shared__ float raw[256], rec[256], delta[256], cost[256];
    const auto& a=p->pure;
    const auto& r=p->out;
    const auto& root=p->root;
    unsigned long long begin;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
    if(prof && i<blocks) prof->sm[i]=unsigned(p->ticks[64+i]);
    int par=0, tok=-1, d=0;
    float lp=0;
    if(i<Pure) {
        par=i ? a.par[i] : 0;
        tok=a.tok[i]; d=a.dep[i]; lp=a.lp[i];
    } else if(i<Rec) {
        const int j=(i-Pure)/B, b=(i-Pure)%B;
        par=j ? Pure+(j-1)*B+r.parent[j][b] : 0;
        tok=r.token[j][b]; d=j+1; lp=r.score[j][b];
    } else if(i<End) {
        const int ch=(i-Rec)/16, j=(i-Rec)%16;
        if(j<root.length[ch]) {
            par=j ? i-1 : 0;
            tok=root.literal[ch][j]; d=j+1;
        }
    }
    parent[i]=par; token[i]=tok; depth[i]=d; raw[i]=lp;
    children[i]=source[i]=0; rec[i]=0.f; index[i]=-1;
    __syncthreads();
    // Compare exact token paths. There are at most 20 v20 and four v28
    // offers at the same depth. No hash collision or order dependence.
    int id=i;
    if(d && i>=Pure) {
        for(int pool=0;pool<3 && id==i;++pool) {
            int lo=pool==0 ? pure_begin(d) : pool==1 ? Pure+4*(d-1) : Rec+d-1;
            int hi=pool==0 ? pure_begin(d+1) : pool==1 ? lo+4 : lo+1;
            if(i<(pool==0 ? Pure : pool==1 ? Rec : Rec+16)) break;
            for(int j=lo;j<hi;++j) {
                if(tok!=token[j]) continue;
                int u=par,v=parent[j];
                while(u!=v && token[u]==token[v]) { u=parent[u]; v=parent[v]; }
                if(u==v) { id=j; break; }
            }
        }
    }
    canon[i]=id;
    __syncthreads();
    if(d) {
        int src=i<Pure ? 1 : i<Rec ? 2 : i<Rec+16 ? 4 : 8;
        atomicOr(&children[canon[par]],src);
        atomicOr(&source[id],src);
        if(src==2) rec[id]=__expf(lp-raw[par]);
    }
    __syncthreads();
    // Mix conditionals only while both neural histories remain available.
    // Both log priors include shortlist tail mass. At depth one the top
    // four recurrent seeds need not be a subset of the pure top eight.
    // Average the two subdistributions at the common parent, retaining
    // each pool's missing tail. Coincident seeds have one canonical row.
    // Literal mass is injected only where the committed path continues.
    const int pr=canon[par];
    float q=0.f;
    if(d && id==i) {
        int c=children[pr], s=source[i];
        float v=i<Pure ? __expf(lp-raw[par]) : 0.f;
        q=(v+rec[i])*((c&3)==3 ? .5f : 1.f);
        float l=c&4 ? (root.match[0]>=8 ? .32f : root.match[0]>=6 ? .18f : .08f) : 0.f;
        float t=c&8 ? (root.length[1]>=8 ? .34f : .10f) : 0.f;
        q=(1.f-l-t)*q+(s&4 ? l : 0.f)+(s&8 ? t : 0.f);
        if(!(c&3)) q=(s&8) ? .80f : (c&8) ? .18f : .80f;
    }
    delta[i]=d ? fmaxf(.0005f,-__logf(fmaxf(1.e-12f,q))) : 0.f;
    parent[i]=pr;
    __syncthreads();
    float sum=0;
    if(id==i && d) {
        for(int j=i;j;j=parent[j]) sum+=delta[j];
    } else if(i) sum=CUDART_INF_F;
    cost[i]=sum;
    __syncthreads();

    if(i>=32) return;
    // One warp chooses the highest-mass complete spine at depth N. A live
    // rebinding of 8..16 tokens takes the first branch in code phase. Other
    // candidates fill the remaining capacity by global cumulative log mass.
    const bool live_slot=m>=24 && root.length[1]>=8;
    const int forced=live_slot ? root.length[1] : requested;
    if(!i) {
        int last=0;
        if(live_slot) last=canon[Rec+16+forced-1];
        else if(forced) {
            last=pure_begin(forced);
            for(int j=last+1;j<pure_begin(forced+1);++j) if(cost[j]<cost[last]) last=j;
            for(int j=Pure+4*(forced-1);j<Pure+4*forced;++j) if(cost[j]<cost[last]) last=j;
        }
        for(int j=forced;j>=0;--j) {
            index[last]=j; seq[j]=last;
            last=parent[last];
        }
        p->primary=forced+1;
        if(prof) {
            prof->ns=begin-p->start;
            prof->spine=forced; prof->live_slot=live_slot;
        }
    }
    __syncwarp();
    float keys[8];
    #pragma unroll
    for(int k=0;k<8;k++) keys[k]=index[i+32*k]>=0 ? CUDART_INF_F : cost[i+32*k];
    for(int j=forced+1;j<m;++j) {
        int winner=i; float x=keys[0];
        #pragma unroll
        for(int k=1;k<8;k++) {
            if(keys[k]<x) { x=keys[k]; winner=i+k*32; }
        }
        unsigned best=__reduce_min_sync(~0u,__float_as_uint(x));
        winner=__reduce_min_sync(~0u,__float_as_uint(x)==best ? winner : 256);
        if(!i) { seq[j]=winner; index[winner]=j; }
        #pragma unroll
        for(int k=0;k<8;k++) if(i+32*k==winner) keys[k]=CUDART_INF_F;
    }
    __syncwarp();
    const bool valid=i<m;
    int key=valid ? seq[i] : 0;
    int pred=valid ? (i ? index[parent[key]] : -1) : -2;
    // DFS preorder by earliest differing child. Parallel pointer doubling
    // calculates ancestor masks without serializing the selected chain.
    unsigned path=valid ? 1u<<i : 0;
    int up=max(0,pred);
    #pragma unroll
    for(int k=0;k<5;++k) {
        path|=__shfl_sync(~0u,path,up);
        up=__shfl_sync(~0u,up,up);
    }
    int row=0;
    float cond=i && valid ? __expf(-delta[key]) : 0.f;
    float top=0,mass=0,ent=0;
    for(int j=0;j<m;j++) {
        unsigned b=__shfl_sync(~0u,path,j);
        unsigned diff=path^b;
        row+=((path&b)==b && diff) || ((path&b)!=path && (b&(diff&-diff)));
        int p2=__shfl_sync(~0u,pred,j);
        float q2=__shfl_sync(~0u,cond,j);
        if(p2==pred) {
            mass+=q2; top=fmaxf(top,q2);
            ent-=q2*__logf(fmaxf(1.e-12f,q2));
        }
    }
    mass=fmaxf(1.e-12f,1.f-mass);
    ent-=mass*__logf(mass);
    int prow=__shfl_sync(~0u,row,max(0,pred));
    unsigned siblings=__match_any_sync(~0u,pred);
    unsigned side=__ballot_sync(~0u,valid && (siblings&((1u<<i)-1u)));
    unsigned forks=__reduce_or_sync(~0u,pred>=0 && __popc(siblings)>1 ? 1u<<prow : 0u);
    unsigned mask=0;
    for(int j=0;j<m;j++) {
        int r2=__shfl_sync(~0u,row,j);
        if(path&(1u<<j)) mask|=1u<<r2;
    }
    int src=source[key];
    int literal=__popc(src&12);
    int ml=max(src&4 ? root.match[0] : 0, src&8 ? root.match[1] : 0);
    unsigned slot_rows=__ballot_sync(~0u,valid && (src&8));
    if(valid) {
        out.parent[row]=i ? prow : -1;
        out.depth[row]=depth[key];
        out.anc[row]=mask;
        out.snap[row]=(forks&(1u<<row)) ? __popc(forks&((1u<<row)-1u)) : -1;
        out.branch[row]=int(bool(path&side));
        out.reach[row]=__expf(-fminf(68.f,cost[key]));
        // Preserve a true permutation for the probe's summation/tie order.
        p->rank[row]=i;
        auto f=p->side[row];
        f[0]=float(bool(src&3)); f[1]=(src&3) ? -delta[key] : 0.f;
        f[2]=ent; f[3]=top; f[4]=ml*.125f; f[5]=0.f;
        f[6]=__logf(float(1+literal)); f[7]=literal ? (depth[key]-1)*.125f : 0.f;
        if(i) {
            out.draft[row-1]=token[key];
            if(out.ids && out.probs && out.lens) {
                out.ids[(row-1)*32]=token[key]; out.probs[(row-1)*32]=1.; out.lens[row-1]=1;
            }
        }
    }
    __syncwarp();
    if(!i && prof) {
        unsigned long long end;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
        prof->select=end-begin; prof->slot_nodes=__popc(slot_rows);
    }
}
