// Split the long single-CTA bucket scatter across contiguous shards.
// Scratch is at most ceil(8M/1024)*256 integers. Disaggregated prefill
// does not use the decode Hadamard amax array, which has 8M entries.
#pragma once
namespace q4_eng {
__global__ void w7_hist_k(const int* ids,int* hist,int n) {
    __shared__ int count[256];
    const int t=threadIdx.x;
    count[t]=0;
    __syncthreads();
    #pragma unroll
    for (int j=0;j<4;++j) {
        const int i=blockIdx.x*1024+t+256*j;
        const int e=i<n ? ids[i] : -1;
        if (unsigned(e)<256u) atomicAdd(&count[e],1);
    }
    __syncthreads();
    hist[blockIdx.x*256+t]=count[t];
}

// Columns give the prefix for each expert in a shard. Then scan the
// column totals and compact the active expert IDs in ascending order.
__global__ void w7_offsets_k(int* hist,int nshard,int* ids,int* off,int* nactive,int* counts) {
    const int t=threadIdx.x,l=t&31,w=t>>5;
    int cnt=0;
    #pragma unroll 4
    for(int s=0;s<nshard;++s) {
        int& x=hist[s*256+t];
        const int v=x;
        x=cnt;
        cnt+=v;
    }
    counts[t]=cnt;
    __shared__ int wc[8],wa[8];
    int a=cnt,b=cnt>0;
    #pragma unroll
    for (int i=1;i<32;i*=2) {
        int x=__shfl_up_sync(0xffffffff,a,i),y=__shfl_up_sync(0xffffffff,b,i);
        if(l>=i) {a+=x;b+=y;}
    }
    if(l==31) {wc[w]=a;wa[w]=b;}
    __syncthreads();
    int x=l<8 ? wc[l] : 0,y=l<8 ? wa[l] : 0;
    #pragma unroll
    for (int i=1;i<8;i*=2) {
        int p=__shfl_up_sync(0xffffffff,x,i),q=__shfl_up_sync(0xffffffff,y,i);
        if(l>=i) {x+=p;y+=q;}
    }
    a+=__shfl_sync(0xffffffff,x,(w+31)&31);
    b+=__shfl_sync(0xffffffff,y,(w+31)&31);
    if (t==255) *nactive=b;
    if(cnt) { ids[b-1]=t;off[b-1]=a-cnt; }
    for(int s=0;s<nshard;++s) hist[s*256+t]+=a-cnt;
}

__global__ void w7_scatter_k(const int* ids,const float* wts,const int* hist,int* tok,int* slot,float* weight,int n) {
    __shared__ int next[256];
    const int t=threadIdx.x;
    next[t]=hist[blockIdx.x*256+t];
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;++j) {
        const int i=blockIdx.x*1024+t+256*j;
        const int e=i<n ? ids[i] : -1;
        if(unsigned(e)<256u) {
            const int dst=atomicAdd(&next[e],1);
            tok[dst]=i>>3;
            slot[dst]=i&7;
            weight[dst]=wts[i];
        }
    }
}
inline void w7_buckets(const int* ids,const float* wts,int* active,int* off,int* na,
    int* counts,int* tok,int* slot,float* weight,int M,int* hist,cudaStream_t stream) {
    const int n=M*8,shards=(n+1023)/1024;
    w7_hist_k<<<shards,256,0,stream>>>(ids,hist,n);
    w7_offsets_k<<<1,256,0,stream>>>(hist,shards,active,off,na,counts);
    w7_scatter_k<<<shards,256,0,stream>>>(ids,wts,hist,tok,slot,weight,n);
}
}
