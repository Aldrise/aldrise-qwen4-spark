// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace w81_full {
constexpr int Tile=256;

inline bool needs_row(float temperature,int top_k,float penalty,bool packed,float rep_penalty=1.0f) {
    const bool has_rep = (rep_penalty != 1.0f && rep_penalty > 0.0f);
    return penalty!=0.f || has_rep || (temperature>0.f && (top_k<=0 || top_k>(packed ? 32 : 64)));
}

#ifdef __CUDACC__
#define W81_HD __host__ __device__
#else
#define W81_HD
#endif

W81_HD inline int support(int vocab,int k) { return k>0 && k<vocab ? k : vocab; }

// Each tile is summed in ascending rank order. Its final entry is added to
// the preceding tiles in that same order, so the composite CDF is monotone.
W81_HD inline double scan_tile(double* a,int n) {
    double sum=0.;
    for(int i=0;i<n;++i) { sum+=a[i]; a[i]=sum; }
    return sum;
}

W81_HD inline double mass(const double* offsets,const double* cdf,int rank) {
    const int b=rank/Tile;
    return (b ? offsets[b-1] : 0.)+cdf[rank];
}

W81_HD inline int crossing(const double* offsets,const double* cdf,int n,double value,bool strict) {
    int begin=0,end=n;
    while(begin<end) {
        const int mid=(begin+end)/2;
        const double s=mass(offsets,cdf,mid);
        if(strict ? s>value : s>=value) end=mid;
        else begin=mid+1;
    }
    return begin;
}

// Returns a sorted rank. Keep the nucleus crossing token, then select by
// inverse CDF. A draw rounded to the endpoint chooses the last positive bin.
W81_HD inline int pick(double* totals,const double* cdf,int n,double p,double u) {
    double total=scan_tile(totals,(n+Tile-1)/Tile);
    if(!(total>0.)) return -1;
    if(p>0. && p<1.) {
        int i=crossing(totals,cdf,n,p*total,false);
        if(i>=n) return -1;
        n=i+1;
        total=mass(totals,cdf,i);
    }
    const double draw=u*total;
    return crossing(totals,cdf,n,draw<total ? draw : total,draw<total);
}
#undef W81_HD
} // namespace w81_full
