#pragma once
// Two ancestor-closed cuts on the same tree. No token decisions, commits or LM work.
// Wave 16 MIX2 projection and edge MLP. Both stages read the same original
// DFS tree. Hidden states and routers are compacted in DFS subsequence order.
// Mutating a candidate's private routing bitmap never modifies the actual routes.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <memory>

namespace w17 {
struct Decision {
    uint32_t mask;   // bit j = original DFS row j survives
    int row[32];     // compact -> original DFS index
    int parent[32];  // compact -> compact parent (-1 at anchor)
    int prev[32];    // compact -> input slot of this cut
};

// Entries in original DFS order. Ancestors precede descendants.
// rank is the original Wide permutation, used for summation and ties.
struct Tree {
    const int32_t* parent;
    const float* reach;
    const float* side; // eight Wave 16 features per original row
    int m;
    const int32_t* rank;
    const int* primary=nullptr; // contiguous DFS prefix including anchor
};
struct Weights {
    uint32_t projection[96][1024];   // two FP16 values per word
    float gain[96], bias[96];
    uint32_t out[76][128];           // FP16 [76,64,4]
    float out_bias[64], final_w[64], final_bias;
};
static_assert(sizeof(Weights)==433412,"Wave 16 layout");
struct Tmp {
    uint32_t input[32][1024];
    float projected[32][96];
    float prob[32]; // conditional probability on each active non-root edge
};
__device__ __forceinline__ float probe_sum(float a) {
    #pragma unroll
    for (int j=16; j; j>>=1) a += __shfl_xor_sync(0xffffffffu,a,j);
    return a;
}

// Match F.normalize(x.float()) * sqrt(2048), rounded once to BF16 as in training.
// Send FP16 pairs to the tensor cores. The normalized magnitude is <= sqrt(2048).
__global__ void w17_norm_k(const __nv_bfloat16* x, Tmp* tmp) {
    const int t=threadIdx.x, r=blockIdx.x;
    const auto* src=reinterpret_cast<const __nv_bfloat162*>(x)+r*1024+t;
    float2 v[4];
    float sq=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        v[j]=__bfloat1622float2(src[j*256]);
        sq+=v[j].x*v[j].x+v[j].y*v[j].y;
    }
    __shared__ float parts[8];
    sq=probe_sum(sq);
    if (!(t&31)) parts[t>>5]=sq;
    __syncthreads();
    const float total=probe_sum((t&31)<8?parts[t&31]:0.f);
    const float scale=rsqrtf(fmaxf(1.e-24f,total)*(1.f/2048.f));
    #pragma unroll
    for (int j=0;j<4;++j) {
        const float2 b=__bfloat1622float2(__floats2bfloat162_rn(v[j].x*scale,v[j].y*scale));
        const unsigned lo=__half_as_ushort(__float2half_rn(b.x));
        const unsigned hi=__half_as_ushort(__float2half_rn(b.y));
        tmp->input[r][j*256+t]=lo|(hi<<16);
    }
}

// Each CTA projects eight states onto 16 features. Split K over eight warps
// and merge once. This is proposal arithmetic, independent of target kernels.
__global__ void w17_project_k(const Weights* w, Tmp* tmp, int m, const Decision* input) {
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int c=blockIdx.x*16+(lane>>2), r=blockIdx.y*8;
    const int row=min(r+(lane>>2),m-1);
    float a=0,b=0,d=0,e=0;
    #pragma unroll 4
    for (int j=0; j<16; ++j) {
        const int i=warp*128+j*8+(lane&3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(a),"+f"(b),"+f"(d),"+f"(e)
            : "r"(w->projection[c][i]),"r"(w->projection[c+8][i]),
              "r"(w->projection[c][i+4]),"r"(w->projection[c+8][i+4]),
              "r"(tmp->input[row][i]),"r"(tmp->input[row][i+4]));
    }
    __shared__ float sums[8][128];
    const int pos=(lane&3)*32+(lane>>2);
    sums[warp][pos]=a;
    sums[warp][pos+16]=b;
    sums[warp][pos+8]=d;
    sums[warp][pos+24]=e;
    __syncthreads();
    if (t<128 && r+(t>>4)<m) {
        float v=0;
        #pragma unroll
        for (int j=0;j<8;++j) v+=sums[j][t];
        const int slot=r+(t>>4);
        tmp->projected[input?input->row[slot]:slot][blockIdx.x*16+(t&15)]=v;
    }
}

__device__ __forceinline__ void probe_layer_norm(
        const Weights* w, const float* src, float (&v)[3], int lane) {
    float sum=0;
    #pragma unroll
    for (int i=0;i<3;++i) {
        v[i]=src[i*32+lane];
        sum+=v[i];
    }
    const float mean=probe_sum(sum)*(1.f/96);
    float var=0;
    #pragma unroll
    for (int i=0;i<3;++i) {
        v[i]-=mean;
        var+=v[i]*v[i];
    }
    const float inv=rsqrtf(probe_sum(var)*(1.f/96)+1.e-5f);
    #pragma unroll
    for (int i=0;i<3;++i) {
        const int j=i*32+lane;
        v[i]=(v[i]*inv)*w->gain[j]+w->bias[j];
    }
}

__global__ void w17_edges_k(const Weights* w, Tmp* tmp,
                                  Tree tree, const Decision* input) {
    const int m=tree.m;
    const auto parent=tree.parent;
    const auto reach=tree.reach;
    const int slot=blockIdx.x+1;
    const int v=input?input->row[slot]:slot, p=parent[v];
    const int t=threadIdx.x, warp=t>>5, lane=t&31;
    if (p<0 || p>=v || !(reach[v]>0.f)) {
        if (!t) tmp->prob[v]=0.f;
        return;
    }
    __shared__ float feat[304], sums[8];
    __shared__ int pred[32];
    if(t<m) pred[t]=parent[t];
    if(t<8) feat[8+t]=tree.side[v*8+t];
    __syncthreads();
    if (warp==0) {
        const float rp=fmaxf(1.e-30f,reach[p]);
        const float q=reach[v]/rp;
        // Each lane processes one original candidate. All logits in one
        // sibling set use the same parent mass and no training-time data.
        const bool sib=lane>0 && lane<m && pred[lane]==p && reach[lane]>0.f;
        float top=sib?reach[lane]/rp:0.f;
        const int rank=__popc(__ballot_sync(0xffffffffu,top>q));
        const int count=__popc(__ballot_sync(0xffffffffu,sib));
        #pragma unroll
        for (int i=16;i;i>>=1) top=fmaxf(top,__shfl_xor_sync(0xffffffffu,top,i));
        if (!lane) {
            int depth=1;
            for (int u=p; u>0 && u<v && depth<m; u=pred[u]) ++depth;
            const float qc=fminf(1.f-1.e-4f,fmaxf(1.e-4f,q));
            feat[0]=logf(qc);
            feat[1]=logf(1.f-qc);
            feat[2]=logf(rp);
            feat[3]=logf(fmaxf(1.e-30f,top));
            feat[4]=depth*.25f;
            feat[5]=float(rank);
            feat[6]=float(rank==0);
            feat[7]=count*.25f;
        }
    } else if (warp==1) {
        float left[3],right[3];
        probe_layer_norm(w,tmp->projected[p],left,lane);
        probe_layer_norm(w,tmp->projected[v],right,lane);
        #pragma unroll
        for (int i=0;i<3;++i) {
            const int j=i*32+lane;
            feat[16+j]=left[i];
            feat[112+j]=right[i];
            feat[208+j]=left[i]*right[i];
        }
    }
    __syncthreads();
    // One group of four threads per hidden unit, eight units per warp.
    float z=0;
    #pragma unroll 4
    for (int i=0;i<76;++i) {
        const auto h=__ushort_as_half(uint16_t(w->out[i][t>>1]>>((t&1)*16)));
        z=fmaf(feat[i*4+(t&3)],__half2float(h),z);
    }
    z+=__shfl_xor_sync(0xffffffffu,z,2);
    z+=__shfl_xor_sync(0xffffffffu,z,1);
    z+=w->out_bias[t>>2];
    const float y=z/(1.f+expf(-z))*w->final_w[t>>2];
    const float partial=probe_sum((t&3)?0.f:y);
    if (!lane) sums[warp]=partial;
    __syncthreads();
    if (!warp) {
        const float result=probe_sum(lane<8?sums[lane]:0.f);
        if (!lane) {
            const float logit=result+w->final_bias+feat[0]-feat[1];
            tmp->prob[v]=1.f/(1.f+expf(-logit));
        }
    }
}

// One lane per original DFS row. Wave 16 assigns one integer log cost per
// edge. Add beta * new_experts to each path cost in the same 2^-20 nat units.
// Even a 31-edge path at the probability floor with eight cold experts and
// beta=1 fits int32. Only children of rows already selected can enter the set.
__global__ void w17_select_k(const Tmp* tmp, Tree tree, const Decision* prior,
                             int k, const int32_t* top8, float beta, int core,
                             Decision* result, uint32_t* original_mask) {
    constexpr unsigned full=0xffffffffu;
    const int v=threadIdx.x;
    const unsigned bit=1u<<v;
    const unsigned live=prior?prior->mask:(full>>(32-tree.m));
    const int prev=__popc(live&(bit-1u));
    const bool active=(live&bit)!=0;
    const int p=active && v?tree.parent[v]:-1;
    const int rank=v<tree.m?tree.rank[v]:v;
    const float q=active && v?fminf(1.f,fmaxf(0.f,tmp->prob[v])):0.f;
    __shared__ int par[32];
    __shared__ float mass[32];
    par[rank]=p;
    mass[rank]=q;
    __syncwarp();
    float sum=0.f;
    #pragma unroll
    for(int j=1;j<32;++j) sum+=par[j]==p?mass[j]:0.f;
    int cost=active && v?max(1,__float2int_rn(-1048576.f*logf(fmaxf(1.e-10f,q/fmaxf(1.f,sum))))):0;
    int pred=max(0,p);
    #pragma unroll
    for(int j=0;j<5;++j) {
        cost+=__shfl_sync(full,cost,pred);
        pred=__shfl_sync(full,pred,pred);
    }

    // The 256-bit register bitmap is Top8[v] minus all experts admitted so
    // far. Broadcasting just the winner's remaining bits suffices to update it.
    unsigned residual[8]={};
    #pragma unroll
    for(int i=0;i<8;++i) {
        const unsigned id=active?unsigned(top8[prev*8+i]):256u;
        #pragma unroll
        for(int b=0;b<8;++b)
            residual[b]|=(id>>5)==unsigned(b)?(1u<<(id&31)):0u;
    }
    const unsigned reach=active?__float_as_uint(tree.reach[v]):0u;
    unsigned mask=1u;
    // GPU PCTree emits its designated spine first, even if a fork
    // has more mass. Keep those exact ancestors through both cuts.
    const int pinned=tree.primary && tree.m>=24 ? min(*tree.primary,core) : 0;
    int winner=0;
    for(int n=1;n<k;++n) {
        int cold=0;
        #pragma unroll
        for(int b=0;b<8;++b) {
            residual[b]&=~__shfl_sync(full,residual[b],winner);
            cold+=__popc(residual[b]);
        }
        const bool eligible=active && !(mask&bit) && (mask&(1u<<max(0,p)));
        // Keep the requested Wide greedy prefix until it reaches a leaf.
        // Reach is positive, hence its unsigned bits are monotone.
        if(n<pinned) {
            winner=n;
            mask|=1u<<n;
            continue;
        }
        if(!pinned && n<core) {
            const bool child=eligible && p==winner;
            const unsigned best=__reduce_max_sync(full,child?reach:0u);
            if(best) {
                winner=__reduce_min_sync(full,child && reach==best?rank*32+v:1024)&31;
                mask|=1u<<winner;
                continue;
            }
            core=n;
        }
        const int total=eligible?cost+__float2int_rn(beta*1048576.f*cold):0x7fffffff;
        const int best=__reduce_min_sync(full,total);
        winner=__reduce_min_sync(full,total==best?rank*32+v:1024)&31;
        mask|=1u<<winner;
    }
    if(v==0) {
        result->mask=mask;
        if(original_mask) *original_mask=mask;
    }
    if(mask&bit) {
        const int slot=__popc(mask&(bit-1u));
        result->row[slot]=v;
        result->prev[slot]=prev;
        result->parent[slot]=v?__popc(mask&((1u<<p)-1u)):-1;
    }
}

inline void checked(cudaError_t err) {
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

struct Cascade {
    Weights *first=nullptr,*second=nullptr;
    Tmp* tmp=nullptr;
    Cascade()=default;
    Cascade(const Cascade&)=delete;
    Cascade& operator=(const Cascade&)=delete;

    void destroy() {
        if(tmp) cudaFree(tmp);
        if(first) cudaFree(first);
        if(second) cudaFree(second);
        tmp=nullptr;
        first=second=nullptr;
    }

    static void upload(const char* path, unsigned cut, Weights** dst) {
        if(!path) throw std::invalid_argument("missing cascade weights");
        FILE* f=std::fopen(path,"rb");
        if(!f) throw std::runtime_error(std::string("failed to open ")+path);
        uint32_t hdr[4];
        std::unique_ptr<Weights> buffer(new Weights);
        Weights& host=*buffer;
        bool ok=std::fread(hdr,sizeof(hdr),1,f)==1 &&
                std::fread(&host,sizeof(host),1,f)==1 &&
                std::fgetc(f)==EOF && !std::ferror(f);
        std::fclose(f);
        if(!ok || hdr[0]!=0x3258494du || hdr[1]!=cut || hdr[2]!=sizeof(host) ||
           hdr[3]!=(cut==5 ? 0xb257f42cu : 0xce88bf3bu))
            throw std::runtime_error("incorrect MIX2 format or layer");
        auto raw=reinterpret_cast<const unsigned char*>(&host);
        uint32_t hash=2166136261u;
        for(size_t i=0;i<sizeof(host);++i) hash=(hash^raw[i])*16777619u;
        if(hash!=hdr[3]) throw std::runtime_error("MIX2 checksum mismatch");
        checked(cudaMalloc(dst,sizeof(host)));
        checked(cudaMemcpy(*dst,&host,sizeof(host),cudaMemcpyHostToDevice));
    }

    // Load once per concurrent stream, outside CUDA graph capture.
    void load(const char* path5, const char* path13) {
        if(first || second || tmp) throw std::logic_error("cascade already initialized");
        try {
            upload(path5,5,&first);
            upload(path13,13,&second);
            checked(cudaMalloc(&tmp,sizeof(Tmp)));
        } catch(...) {
            destroy();
            throw;
        }
    }

    // Score the layer's attention HC input before it is overwritten.
    // The caller keeps the original tree alive through both cuts.
    void score(const __nv_bfloat16* x, Tree tree, const Decision* prior,
               int rows, cudaStream_t stream, bool layer13=false) const {
        if(!tmp || !x || !tree.parent || !tree.reach || !tree.side || !tree.rank ||
           (!prior && rows!=tree.m) || tree.m>32 || rows<2 || rows>tree.m)
            throw std::invalid_argument("invalid cascade inputs");
        const Weights* w=(layer13 || prior)?second:first;
        w17_norm_k<<<rows,256,0,stream>>>(x,tmp);
        w17_project_k<<<dim3(6,(rows+7)/8),256,0,stream>>>(w,tmp,rows,prior);
        w17_edges_k<<<rows-1,256,0,stream>>>(w,tmp,tree,prior);
    }

    // Select only after the layer's actual full Top-8 router has run.
    void select(Tree tree, const Decision* prior, int rows, int keep,
                const int32_t* top8_ids, float beta, int core, Decision* result,
                cudaStream_t stream, uint32_t* original_mask=nullptr) const {
        if(!top8_ids || !result || prior==result || core<1 || core>keep ||
           keep>rows || !(beta>=0.f && beta<=1.f))
            throw std::invalid_argument("invalid cascade selection");
        w17_select_k<<<1,32,0,stream>>>(tmp,tree,prior,keep,top8_ids,beta,
                                        core,result,original_mask);
    }
};
} // namespace w17
