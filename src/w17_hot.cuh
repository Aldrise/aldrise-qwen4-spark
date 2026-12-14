// SPDX-License-Identifier: Apache-2.0
// Optional weight-only E2M1 hot screen. Only included by w17_cs.cu.
// A fixed shortlist can lose a close winner. Instead, bound the proxy,
// then take the exhaustive canonical BF16 maximum over all overlaps.
struct Hot {
    unsigned q[H][D/8];
    half scales[H][D/16];
    float ut[32][D];
    half coeff[H][32];
    half meta[H][4];  // rho, ||w||, ||quantized w||, ||PCA coefficients||
};
struct HotTemp {
    float u[Max][32],hn[Max],upper[Max][H];
    unsigned lower[Max],candidates;
};
static_assert(sizeof(Hot)==44564480);
static void load_hot(State* p,const char* path,const unsigned char* cold_header){
    unsigned char hdr[128];
    std::ifstream f(path,std::ios::binary);
    std::vector<unsigned char> b(sizeof(Hot));
    int dims[]={1,V,D,H,C,32};
    if(!f.read((char*)hdr,sizeof(hdr)) || memcmp(hdr,"W17HOT32",8) ||
       memcmp(hdr+8,dims,sizeof(dims)) || memcmp(hdr+32,cold_header+32,64) ||
       !f.read((char*)b.data(),b.size()) || f.peek()!=EOF)
        throw std::runtime_error("W17 hot proxy does not match cold certificate");
    auto lib=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
    using Digest=unsigned char*(*)(const unsigned char*,size_t,unsigned char*);
    auto hash=lib?reinterpret_cast<Digest>(dlsym(lib,"SHA256")):nullptr;
    unsigned char digest[32];
    if(!hash || !hash(b.data(),b.size(),digest) || memcmp(hdr+96,digest,32))
        throw std::runtime_error("W17 hot proxy SHA256 mismatch");
    dlclose(lib);
    check(cudaMalloc(&p->hot,sizeof(Hot)));
    check(cudaMalloc(&p->tmp,sizeof(HotTemp)));
    check(cudaMemcpy(p->hot,b.data(),b.size(),cudaMemcpyHostToDevice));
    fprintf(stderr,"[W17_HOT] E2M1 group16 FP16-scale PCA32 bytes=%zu tables=%zu\n",sizeof(Hot),sizeof(Table)+sizeof(Hot));
}
__global__ void w17_cs_hot_proj(const BF* x,const Hot* t,HotTemp* a){
    int m=blockIdx.y,k=blockIdx.x;
    __shared__ double tmp[8];
    double v=0;
    #pragma unroll
    for(int j=threadIdx.x;j<D;j+=256){
        double h=double(float(x[m*D+j]));
        v+=h*(k<32?double(t->ut[k][j]):h);
    }
    v=blocksum(v,tmp);
    if(!threadIdx.x){
        if(k<32) a->u[m][k]=__double2float_rn(v);
        else{
            double hn=sqrt(v);
            a->hn[m]=hn<=1.e24?__double2float_ru(hn*(1.+1.e-10)):CUDART_INF_F;
            a->lower[m]=0;
            if(!m) a->candidates=0;
        }
    }
}
// Decode E2M1 exactly via FP32 exponent construction. 0 and .5 are
// subnormals in E2M1. Group scales are stored as positive normal halves.
__device__ __forceinline__ float deq(unsigned q,float scale){
    unsigned mag=q&7;
    unsigned bits=mag<2?mag*0x3f000000u:((126u<<23)+(mag<<22));
    return __uint_as_float(bits|((q&8)<<28))*scale;
}
template<int N>
__global__ void w17_cs_hot_est(const BF* x,const Hot* t,HotTemp* a,int m){
    int lane=threadIdx.x%32,r=blockIdx.y*4+threadIdx.x/32,m0=blockIdx.x*N;
    float z[N]={};
    #pragma unroll 1
    for(int k=0;k<8;k++){
        int i=32*k+lane;
        unsigned code=t->q[r][i];
        float scale=float(t->scales[r][i/2]);
        float v[8];
        #pragma unroll
        for(int j=0;j<8;j++) v[j]=deq(code>>(4*j),scale);
        #pragma unroll
        for(int b=0;b<N;b++) if(m0+b<m){
            uint4 raw=reinterpret_cast<const uint4*>(x+(m0+b)*D)[i];
            #pragma unroll
            for(int j=0;j<8;j++){
                unsigned short h=reinterpret_cast<unsigned short*>(&raw)[j];
                z[b]=__fmaf_rn(v[j],__uint_as_float(unsigned(h)<<16),z[b]);
            }
        }
    }
    float c=float(t->coeff[r][lane]);
    #pragma unroll
    for(int b=0;b<N;b++) if(m0+b<m){
        int j=m0+b;
        float q=z[b],p=c*a->u[j][lane];
        #pragma unroll
        for(int i=16;i;i>>=1) {
            q+=__shfl_xor_sync(~0u,q,i);
            p+=__shfl_xor_sync(~0u,p,i);
        }
        if(!lane) {
            auto meta=t->meta[r];
            // gamma_70 bounds both the proxy dot and canonical oracle.
            // The second term also covers the 32-D projection and 5 adds.
            float sum=__fadd_ru(float(meta[1]),__fadd_ru(float(meta[2]),float(meta[3])));
            float rad=__fmaf_ru(1.e-5f,sum,float(meta[0]));
            rad=__fmaf_ru(rad,a->hn[j],1.e-30f);
            float hi=__fadd_ru(__fadd_ru(q,p),rad);
            float lo=__fsub_rd(__fadd_rd(q,p),rad);
            a->upper[j][r]=hi;
            if(isfinite(lo)) atomicMax(&a->lower[j],unsigned(pack(lo,0)>>32));
        }
    }
}
__global__ void w17_cs_hot_filter(HotTemp* a,Work* w,bool count){
    int i=blockIdx.x*256+threadIdx.x,j=blockIdx.y;
    unsigned l=a->lower[j];
    float z=l?score(Pack(l)<<32):-CUDART_INF_F;
    unsigned mask=__ballot_sync(~0u,!(a->upper[j][i]<z));
    if(!(threadIdx.x&31)){
        w->keep[j][i/32]=mask;
        if(count) atomicAdd(&a->candidates,__popc(mask));
    }
}
// Accessed only by the isolated microbenchmark, after its timed region.
int hot_count(const Head& h){
    if(!h.p->tmp) return -1;
    unsigned count;
    check(cudaMemcpy(&count,&h.p->tmp->candidates,sizeof(count),cudaMemcpyDeviceToHost));
    return int(count);
}
