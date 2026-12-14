#pragma once

// Mix12/16 trained edge model. The only externally visible result is a bitset
// in original tree order. All temporary storage is private to this verifier.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace w14 {
struct ProbeWeights {
    uint32_t projection[96][1024];  // FP16 pairs, [96,2048]
    float gain[96], bias[96];
    uint32_t out[74][256 / 2];     // FP16, [74,64,4]
    float out_bias[64], final_w[64], final_bias;
};
static_assert(sizeof(ProbeWeights) == 432388, "Mix sidecar layout");

struct ProbeTmp {
    uint32_t input[48][1024];
    float projected[48][96];
    float prob[48];
};

__device__ __forceinline__ float probe_sum(float a) {
    #pragma unroll
    for (int j=16; j; j>>=1) a += __shfl_xor_sync(0xffffffffu,a,j);
    return a;
}

// Match F.normalize(x.float()) * sqrt(2048), rounded once to BF16 as in training.
// Send FP16 pairs to the tensor cores. The normalized magnitude is <= sqrt(2048).
__global__ void w14_probe_norm_k(const __nv_bfloat16* x, ProbeTmp* tmp) {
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
__global__ void w14_probe_project_k(const ProbeWeights* w, ProbeTmp* tmp, int m) {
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
        tmp->projected[r+(t>>4)][blockIdx.x*16+(t&15)]=v;
    }
}

__device__ __forceinline__ void probe_layer_norm(
        const ProbeWeights* w, const float* src, float (&v)[3], int lane) {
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

__global__ void w14_probe_edges_k(const ProbeWeights* w, ProbeTmp* tmp,
                                  const int32_t* parent, const float* reach, int m) {
    const int v=blockIdx.x+1, p=parent[v];
    const int t=threadIdx.x, warp=t>>5, lane=t&31;
    if (p<0 || p>=v || !(reach[v]>0.f)) {
        if (!t) tmp->prob[v]=0.f;
        return;
    }
    __shared__ float feat[296], sums[8];
    if (warp==0) {
        const float rp=fmaxf(1.e-30f,reach[p]);
        const float q=reach[v]/rp;
        const bool sib=lane>0 && lane<m && parent[lane]==p && reach[lane]>0.f;
        float top=sib?reach[lane]/rp:0.f;
        int rank=__popc(__ballot_sync(0xffffffffu,top>q));
        int count=__popc(__ballot_sync(0xffffffffu,sib));
        if (m>32) {
            const int j=lane+32;
            const bool hi=j<m && parent[j]==p && reach[j]>0.f;
            const float z=hi?reach[j]/rp:0.f;
            rank+=__popc(__ballot_sync(~0u,z>q));
            count+=__popc(__ballot_sync(~0u,hi));
            top=fmaxf(top,z);
        }
        #pragma unroll
        for (int i=16;i;i>>=1) top=fmaxf(top,__shfl_xor_sync(0xffffffffu,top,i));
        if (!lane) {
            int depth=1;
            for (int u=p; u>0 && u<v && depth<m; u=parent[u]) ++depth;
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
            feat[8+j]=left[i];
            feat[104+j]=right[i];
            feat[200+j]=left[i]*right[i];
        }
    }
    __syncthreads();
    // One group of four threads per hidden unit, eight units per warp.
    float z=0;
    #pragma unroll 4
    for (int i=0;i<74;++i) {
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

// Normalize sibling mass, then use pointer doubling to accumulate -log P.
// Grow only from the retained frontier, even at ties and FP underflow. A bad
// score may change acceptance length but cannot break predecessor closure.
__global__ void w14_probe_select_k(const ProbeTmp* tmp, const int32_t* parent,
                                   int m, int keep, uint32_t* mask) {
    const int v=threadIdx.x;
    const int p=v && v<m?parent[v]:-1;
    const bool valid=p>=0 && p<v;
    const float prob=valid?fminf(1.f,fmaxf(0.f,tmp->prob[v])):0.f;
    float mass=0;
    #pragma unroll 4
    for (int j=1;j<32;++j) {
        const float other=__shfl_sync(0xffffffffu,prob,j);
        if (__shfl_sync(0xffffffffu,p,j)==p) mass+=other;
    }
    float cost=v==0?0.f:(prob>0.f?-logf(fmaxf(1.e-10f,prob/fmaxf(1.f,mass))):1.e8f);
    int up=valid?p:0;
    #pragma unroll
    for (int i=0;i<5;++i) {
        cost+=__shfl_sync(0xffffffffu,cost,up);
        up=__shfl_sync(0xffffffffu,up,up);
    }
    unsigned kept=1u;
    const unsigned bit=1u<<v, pred=1u<<(valid?p:0);
    for (int i=1;i<keep;++i) {
        const bool active=valid && (kept&pred) && !(kept&bit);
        const unsigned key=active?__float_as_uint(fabsf(cost)):0xffffffffu;
        const unsigned best=__reduce_min_sync(0xffffffffu,key);
        const unsigned ties=__ballot_sync(0xffffffffu,active && key==best);
        kept|=ties & (0u-ties);  // earlier DFS index wins
    }
    if (!v) *mask=kept;
}


// Two striped halves of the DFS vector. Compute the same sibling normalization
// and pointer-doubling path cost as the one-warp 32-row classifier, then use
// the earlier DFS index to break ties across halves. Both mask words are valid.
__global__ void w13_probe_select48_k(const ProbeTmp* tmp,const int* parent,
                                      int m,int keep,unsigned* out) {
    const int lane=threadIdx.x;
    int up[2];
    float cost[2];
    unsigned long long pred[2],bit[2];
    #pragma unroll
    for (int q=0;q<2;++q) {
        const int v=lane+q*32, p=v && v<m ? parent[v] : -1;
        const bool valid=p>=0 && p<v;
        const float prob=valid ? fminf(1.f,fmaxf(0.f,tmp->prob[v])) : 0.f;
        float mass=0;
        #pragma unroll 1
        for (int i=1;i<m;i++) if (parent[i]==p)
            mass+=fminf(1.f,fmaxf(0.f,tmp->prob[i]));
        cost[q]=!v ? 0.f : (prob>0.f ? -logf(fmaxf(1.e-10f,prob/fmaxf(1.f,mass))) : 1.e8f);
        up[q]=valid ? p : 0;
        bit[q]=1ull<<v;
        pred[q]=valid ? 1ull<<p : 0ull;
    }
    #pragma unroll 1
    for (int iter=0;iter<6;++iter) {
        int a[2];
        float b[2];
        #pragma unroll
        for (int q=0;q<2;++q) {
            const int u=up[q], r=u&31;
            const float c0=__shfl_sync(~0u,cost[0],r), c1=__shfl_sync(~0u,cost[1],r);
            const int p0=__shfl_sync(~0u,up[0],r), p1=__shfl_sync(~0u,up[1],r);
            b[q]=u<32 ? c0 : c1;
            a[q]=u<32 ? p0 : p1;
        }
        #pragma unroll
        for (int q=0;q<2;++q) { up[q]=a[q]; cost[q]+=b[q]; }
    }
    unsigned long long mask=1;
    for (int i=1;i<keep;i++) {
        unsigned key[2];
        #pragma unroll
        for (int q=0;q<2;q++) {
            const bool active=(mask&pred[q]) && !(mask&bit[q]);
            key[q]=active ? __float_as_uint(fabsf(cost[q])) : ~0u;
        }
        const unsigned best=__reduce_min_sync(~0u,min(key[0],key[1]));
        const unsigned a=__ballot_sync(~0u,key[0]==best);
        const unsigned b=__ballot_sync(~0u,key[1]==best);
        const unsigned long long ties=(uint64_t(b)<<32)|a;
        mask|=ties & (0ull-ties);
    }
    if (!lane) { out[0]=unsigned(mask); out[1]=unsigned(mask>>32); }
}

struct Probe {
    ProbeWeights* weights=nullptr;
    ProbeTmp* tmp=nullptr;

    void destroy() {
        if (tmp) cudaFree(tmp);
        if (weights) cudaFree(weights);
        tmp=nullptr;
        weights=nullptr;
    }

    void load(const char* path, int cut) {
        if (!path || !*path || (cut!=12) || weights || tmp)
            throw std::runtime_error("W14 Mix requires a single matching layer 12 or 16 sidecar");
        FILE* f=std::fopen(path,"rb");
        if (!f) throw std::runtime_error(std::string("cannot open W14 Mix sidecar ")+path);
        uint32_t header[4]{};
        ProbeWeights host;
        const bool ok=std::fread(header,sizeof(header),1,f)==1 &&
                      std::fread(&host,sizeof(host),1,f)==1 &&
                      std::fgetc(f)==EOF && !std::ferror(f);
        std::fclose(f);
        if (!ok || header[0]!=0x3158494du || header[1]!=unsigned(cut) ||
            header[2]!=sizeof(host) || header[3]!=(cut==12?0x7c208163u:0xc1736e5eu))
            throw std::runtime_error("unexpected W14 Mix file or layer");
        const auto* raw=reinterpret_cast<const unsigned char*>(&host);
        uint32_t hash=2166136261u;
        for (size_t i=0;i<sizeof(host);++i) hash=(hash^raw[i])*16777619u;
        if (hash!=header[3]) throw std::runtime_error("corrupt W14 Mix weights");
        cudaError_t e=cudaMalloc(&weights,sizeof(*weights));
        if (e==cudaSuccess) e=cudaMalloc(&tmp,sizeof(*tmp));
        if (e==cudaSuccess) e=cudaMemcpy(weights,&host,sizeof(host),cudaMemcpyHostToDevice);
        if (e!=cudaSuccess) {
            destroy();
            throw std::runtime_error(std::string("W14 Mix upload failed: ")+cudaGetErrorString(e));
        }
    }

    void run(const __nv_bfloat16* x, const int32_t* parent, const float* reach,
             int m, int keep, uint32_t* mask, cudaStream_t stream) const {
        if (!weights || !tmp || !x || !parent || !reach || !mask ||
            m<2 || m>48 || keep<1 || keep>m)
            throw std::runtime_error("invalid W14 Mix arguments");
        w14_probe_norm_k<<<m,256,0,stream>>>(x,tmp);
        w14_probe_project_k<<<dim3(6,(m+7)/8),256,0,stream>>>(weights,tmp,m);
        w14_probe_edges_k<<<m-1,256,0,stream>>>(weights,tmp,parent,reach,m);
        if (m>32) w13_probe_select48_k<<<1,32,0,stream>>>(tmp,parent,m,keep,mask);
        else w14_probe_select_k<<<1,32,0,stream>>>(tmp,parent,m,keep,mask);
    }
};
} // namespace w14
