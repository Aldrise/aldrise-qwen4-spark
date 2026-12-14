#pragma once
#include <vector>
#include <stdint.h>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

// Layout [N/16][K/32][plane][lane]. Every pair of successive MMA
// instructions reads 8 FP16x2 fragments per lane. Mode 1 stores the 11
// significant hash bits at 12-bit intervals. Mode 2 stores the exact FP16x2.
namespace w6hc {
inline int mode() {
    const char* v=std::getenv("Q4_W6_HC");
    return !v ? 0 : (!std::strcmp(v,"1") ? 1 : (!std::strcmp(v,"2") ? 2 : 0));
}
inline uint32_t key(const uint32_t* w, int pair) {
    const int end=(pair+1)*7;
    // Window consists of the 16 bits ending at this pair, left padded by 0.
    const int b=end-16;
    uint32_t s;
    if (b<0) s=w[0]<<(-b);
    else {
        s=w[b/32]>>(b%32);
        if (b%32>16) s|=w[b/32+1]<<(32-b%32);
    }
    uint32_t h=(s&65535u)*0x9E3779B1u+0x85EBCA6Bu;
    h=(h^(h>>16))*0xC2B2AE35u;
    return (h>>22) | ((h>>5)&1024u);
}
inline uint32_t value(const uint32_t* lut,uint32_t i) {
    uint32_t v=lut[(i>>1)&255u];
    if(i&1u) v=(v<<16)|(v>>16);
    return v ^ ((i&512u)<<22) ^ ((i&1024u)<<5);
}
inline void convert(std::vector<uint4>& q,const uint32_t* lut,int K,int mode) {
    if (q.size()!=4096*14 || (K!=256 && K!=8192) || (mode!=1 && mode!=2))
        throw std::invalid_argument("invalid HC K7 projection");
    const int planes=mode==1?3:8;
    std::vector<uint4> out(4096*planes*8);
    for (int group=0;group<4096;++group) {
        const int n16=group/(K/32),k32=group%(K/32);
        uint32_t t[2][28];
        for (int k=0;k<2;++k)
            std::memcpy(t[k],q.data()+((n16/2*(K/16)+2*k32+k)*2+n16%2)*7,112);
        uint32_t words[8][32];
        for (int lane=0;lane<32;++lane) {
            uint32_t c[8];
            for (int j=0;j<8;++j) {
                int r=lane/4+8*(j&1), p=lane%4+4*((j>>1)&1);
                c[j]=key(t[j>>2],r*8+p);
            }
            if (mode==1) {
                words[0][lane]=c[0] | (c[1]<<12) | (c[2]<<24);
                words[1][lane]=(c[2]>>8) | (c[3]<<4) | (c[4]<<16) | (c[5]<<28);
                words[2][lane]=(c[5]>>4) | (c[6]<<8) | (c[7]<<20);
            } else {
                for (int j=0;j<8;++j) words[j][lane]=value(lut,c[j]);
            }
        }
        std::memcpy(out.data()+group*planes*8,words,128*planes);
    }
    q.swap(out);
}
}
