#pragma once
#include "w14_dec_dense.cuh"
#include "w14_dec_panel.cuh"
#include "w14_dec_in.cuh"
namespace q4_eng {
inline void w14_launch(int mode,const __half2* x,const float* xs,const uint4* w,
                       const __half* rs,const uint32_t* lut,__nv_bfloat16* y,
                       int m,int n,int k,float* parts,cudaStream_t st) {
    if(parts) {
        auto f=mode==3 ? w14_dense_k<32,4,2,true> : mode==2 ? w14_dense_k<32,4,1,true> :
               m==16 ? w14_dense_k<16,4,0,true> : m==24 ? w14_dense_k<24,4,0,true> : w14_dense_k<32,4,0,true>;
        eng_launch_pdl(dim3(n/32,1,2),64,0,st,f,x,xs,w,rs,lut,y,m,n,k,parts);
    } else if(mode>=2) {
        auto f=mode==3 ? w14_dense_k<64,3,2> : mode==2 ? w14_dense_k<64,3,1> : w14_dense_k<160,2>;
        int mt=mode>=4 ? 160 : 64;
        eng_launch_pdl(dim3(n/32,(m+mt-1)/mt),128,0,st,f,x,xs,w,rs,lut,y,m,n,k,parts);
    } else {
        auto f=m==16 ? w14_panel_k<16,4,1> : m==24 ? w14_panel_k<24,4,1> :
               m==32 ? w14_panel_k<32,4,1> : m==96 ? w14_panel_k<48,3,1> :
               m==160 ? w14_panel_k<80,2,1> : w14_panel_k<64,2,1>;
        eng_launch_pdl(dim3(n/32,m<=64?1:2),128,0,st,f,x,xs,w,rs,lut,y,m,n,k);
    }
}
}
