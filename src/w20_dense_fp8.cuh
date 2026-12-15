// SPDX-License-Identifier: Apache-2.0
#pragma once
// TP1 dense FP8 diagnostic. Evaluate each query with the 16-way split,
// MMA fragment order and online reduction of the unmodified M1 kernel.
// Compacted ancestors are sorted in prefix order, including the query.
namespace q4_eng {
template<bool Sparse=false>
__global__ void __launch_bounds__(256,1) w20_fp8_one_query_k(
    const __nv_bfloat16* __restrict__ q, const __nv_fp8_e4m3* __restrict__ kc,
    const __nv_fp8_e4m3* __restrict__ vc, float* __restrict__ po,
    float* __restrict__ pm,float* __restrict__ pl,const int* base,const uint64_t* mask,
    const int* __restrict__ groups=nullptr,const int* __restrict__ counts=nullptr) {
    const int t=blockIdx.z, kv=blockIdx.y, sp=blockIdx.x;
    const int tid=threadIdx.x, w=tid>>5, l=tid&31, g=l>>2, b=l&3;
    const int h=kv*8+w, row=t*16+h, part=row*16+sp;
    const int prefix=*base;
    // A linear SAM batch can be much longer than a 32-bit tree mask.
    const unsigned path=mask?unsigned(mask[t]):0u;
    const int end=prefix+(mask?__popc(path):t+1);
    const int selected=Sparse?4*counts[t]:0;
    const int len=Sparse?selected+(end&3):end, split=(len+15)/16;
    const int first=sp*split,last=min(len,first+split);
    auto dst=reinterpret_cast<float4*>(po+part*256);
    if(first>=last) {
        if(!l){pm[part]=-1e30f;pl[part]=0.f;}
        dst[l]=dst[32+l]=make_float4(0.f,0.f,0.f,0.f);
        return;
    }
    __shared__ uint4 tile[2][16][32];
    __shared__ __half2 P[8][16][4];
    constexpr float scale=(1.f/16.f)*1.4426950408889634f;
    uint32_t qb[16][2];
    float lo[16],hi[16];
    #pragma unroll
    for(int d=0;d<16;d++) {
        lo[d]=hi[d]=0.f;
        #pragma unroll
        for(int j=0;j<2;j++) {
            uint32_t bits=0;
            if(!g) {
                const auto pair=*reinterpret_cast<const __nv_bfloat162*>(q+row*256+d*16+j*8+b*2);
                float2 z=__bfloat1622float2(pair);
                __half2 x=__floats2half2_rn(z.x*scale,z.y*scale);
                memcpy(&bits,&x,4);
            }
            qb[d][j]=bits;
        }
    }
    float mx=-1e30f,sum=0.f;
    #pragma unroll 1
    for(int start=first;start<last;start+=16) {
        const int r=tid>>4,c=tid&15,n=min(16,last-start);
        int pos=start+r;
        // Resolve the sorted complete groups and then the incomplete tail
        // in logical prefix order before mapping any speculative ancestors.
        if constexpr (Sparse) {
            if(r<n) pos=pos<selected ? 4*groups[t*512+(pos>>2)]+(pos&3)
                                     : (end&~3)+(pos-selected);
        }
        if(mask && r<n && pos>=prefix) {
            unsigned bits=path;
            for(int i=prefix;i<pos;i++) bits&=bits-1;
            pos=prefix+__ffs(bits)-1;
        }
        #pragma unroll
        for(int j=0;j<2;j++) {
            uint4 raw=make_uint4(0,0,0,0);
            if(r<n)raw=eng_ld_cs_u4(reinterpret_cast<const uint4*>((j?vc:kc)+(pos*2+kv)*256)+c);
            __align__(16) __half2 v[8];
            eng_unpack4_fp8_h2_hw(raw.x,v); eng_unpack4_fp8_h2_hw(raw.y,v+2);
            eng_unpack4_fp8_h2_hw(raw.z,v+4); eng_unpack4_fp8_h2_hw(raw.w,v+6);
            tile[j][r][(2*c)^(r&7)]=*reinterpret_cast<uint4*>(v);
            tile[j][r][(2*c+1)^(r&7)]=*reinterpret_cast<uint4*>(v+4);
        }
        __syncthreads();
        float x=0.f,y=0.f,z=0.f,a=0.f;
        #pragma unroll
        for(int d=0;d<16;d++) {
            uint32_t k0,k1,k2,k3;
            eng_ldmatrix_x4(k0,k1,k2,k3,&tile[0][l&15][(2*d+(l>>4))^(l&7)]);
            eng_mma_m16n8k16_f32_f16(x,y,z,a,k0,k1,k2,k3,qb[d][0],qb[d][1]);
        }
        if(b || g>=n)x=-1e20f;
        if(b || g+8>=n)z=-1e20f;
        float mt=fmaxf(x,z);
        #pragma unroll
        for(int off=4;off<=16;off*=2)mt=fmaxf(mt,__shfl_xor_sync(0xffffffffu,mt,off));
        const bool ok=mt>-1e19f;
        const float nm=ok?fmaxf(mx,mt):mx;
        const float alpha=ok && mx>-1e19f && nm>mx?eng_exp2f(mx-nm):1.f;
        const float p0=ok && g<n ? eng_exp2f(x-nm):0.f;
        const float p2=ok && g+8<n ? eng_exp2f(z-nm):0.f;
        float s=p0+p2;
        #pragma unroll
        for(int off=4;off<=16;off*=2)s+=__shfl_xor_sync(0xffffffffu,s,off);
        if(ok){sum=sum*alpha+s;mx=nm;}
        P[w][g][b]=__floats2half2_rn(p0,0.f);
        P[w][g+8][b]=__floats2half2_rn(p2,0.f);
        __syncwarp();
        uint32_t p,q1;
        eng_ldmatrix_x2_trans(p,q1,&P[w][l&15][0]);
        const int vr=(l&7)+(l>>4)*8;
        #pragma unroll
        for(int d=0;d<16;d++) {
            uint32_t v0,v1,v2,v3;
            eng_ldmatrix_x4_trans(v0,v1,v2,v3,&tile[1][vr][(d*2+((l>>3)&1))^(vr&7)]);
            float unused1=0.f,unused3=0.f;
            lo[d]*=alpha;hi[d]*=alpha;
            eng_mma_m16n8k16_f32_f16(lo[d],unused1,hi[d],unused3,v0,v1,v2,v3,p,q1);
        }
        __syncthreads();
    }
    if(!l){pm[part]=mx>-1e19f?mx*0.6931471805599453f:-1e30f;pl[part]=sum;}
    float* scratch=reinterpret_cast<float*>(tile[0])+w*256;
    if(!b) {
        #pragma unroll
        for(int d=0;d<16;d++){scratch[16*d+g]=lo[d];scratch[16*d+g+8]=hi[d];}
    }
    __syncwarp();
    dst[l]=reinterpret_cast<float4*>(scratch)[l];
    dst[32+l]=reinterpret_cast<float4*>(scratch)[32+l];
}
} // namespace q4_eng
