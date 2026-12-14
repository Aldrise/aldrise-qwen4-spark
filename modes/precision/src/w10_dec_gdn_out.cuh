#pragma once
namespace q4_eng {
// TP1 out_proj, K7 weights, SK=2. Four-stage asynchronous K32 ring.
// Preserve the wt42 warp and accumulation order. The HC path still
// consumes two unscaled FP32 partials per output.
template<int MT>
__global__ void __launch_bounds__(64,4)
w10_gdn_out_k(const __half2* __restrict__ x, const uint4* __restrict__ w,
              const uint32_t* __restrict__ lut,float* __restrict__ out,int M) {
    constexpr int G=MT/8;
    __shared__ alignas(16) uint32_t table[512];
    __shared__ alignas(16) uint4 code[2][4][28];
    __shared__ alignas(16) __half2 act[2][4][MT][16];
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31, group=lane>>2, sub=lane&3;
    const int n=blockIdx.x, split=blockIdx.y, k=2*split+wid;
    auto issue=[&](int i) {
        const int b=k+i*4, s=i&3;
        {
            if(lane<28) eng_cp_async_cg_16(code[wid][s]+lane,w+(128*n+b)*28+lane,true);
            #pragma unroll
            for(int g=0;g<G;++g) {
                int row=8*g+group;
                auto* dest=reinterpret_cast<uint4*>(act[wid][s][row])+(sub^(group>>2));
                auto* source=reinterpret_cast<const uint4*>(x+(row<M?row:0)*2048+b*16)+sub;
                eng_cp_async_cg_16(dest,source,row<M);
            }
        }
        eng_cp_async_commit();
    };
    w4_lut<64>(table,lut);
    __syncthreads();
    ENG_PDL_WAIT();
    #pragma unroll
    for(int i=0;i<3;++i) issue(i);
    float sums[2][G][4]={};
    #pragma unroll 1
    for(int i=0;i<32;++i) {
        if(i<29) { issue(i+3); eng_cp_async_wait<3>(); }
        else eng_cp_async_wait<0>();
        __syncwarp();
        const int s=i&3;
        auto* bits=reinterpret_cast<const uint32_t*>(code[wid][s]);
        #pragma unroll
        for(int j=0;j<2;++j) {
            uint32_t b0[G],b1[G];
            const int r=lane&7,c=(((lane>>3)&1)^(r>>2))*4;
            #pragma unroll
            for(int g=0;g<G;++g)
                eng_ldmatrix_x2(b0[g],b1[g],&act[wid][s][8*g+r][8*j+c]);
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t a0,a1,a2,a3;
                w4_frag<7>(a0,a1,a2,a3,bits+(2*j+h)*28,table,lane);
                #pragma unroll
                for(int g=0;g<G;++g) {
                    auto& v=sums[h][g];
                    eng_mma_m16n8k16_f32_f16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0[g],b1[g]);
                }
            }
        }
        __syncwarp();
    }
    eng_cp_async_wait<0>();
    __syncthreads();
    auto* red=reinterpret_cast<float*>(act);
    #pragma unroll
    for(int g=0;g<G;++g) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            #pragma unroll
            for(int r=0;r<4;++r) {
                const int col=(16*h+8*(r>>1)+group)^(8*sub);
                red[wid*256+(2*sub+(r&1))*32+col]=sums[h][g][r];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int row=wid;row<8;row+=2) {
            int m=g*8+row;
            if(m<M) {
                const float* a=red+row*32+(lane^((row>>1)*8));
                out[(split*M+m)*2048+n*32+lane]=a[0]+a[256];
            }
        }
        if(g+1<G) __syncthreads();
    }
    ENG_PDL_TRIGGER();
}
static inline void w10_launch_gdn_out(const __half2* x,const uint4* w,
    const uint32_t* lut,float* out,int M,cudaStream_t stream) {
    auto f=M<=8?w10_gdn_out_k<8>:(M<=16?w10_gdn_out_k<16>:M<=24?w10_gdn_out_k<24>:w10_gdn_out_k<32>);
    eng_launch_pdl(dim3(64,2),64,0,stream,f,x,w,lut,out,M);
}

} // namespace q4_eng
