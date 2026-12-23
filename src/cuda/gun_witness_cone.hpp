#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define GOLX_CONE_HD __host__ __device__ __forceinline__
#else
#define GOLX_CONE_HD inline
#endif
namespace golx::cuda::detail {
// A row-wise conservative hull of possible errors between a finite dead-padded
// board and the infinite, initially identically empty exterior. Any first
// outside discrepancy needs a finite live seed on the boundary one tick before
// (B0=0). Later discrepancies travel at most one Moore neighbor per tick.
// A shortest Chebyshev path between points of the square stays in the square.
// Thus dilating all prior error hulls and adding the current boundary live seeds
// over-covers every possible discrepancy, including those that leave and return.
struct GunErrorRow {
    int lo,hi;
    GOLX_CONE_HD static GunErrorRow empty(){return {65535,-65535};}
    GOLX_CONE_HD void include(int l,int h){if(l<lo)lo=l;if(h>hi)hi=h;}
    GOLX_CONE_HD static GunErrorRow grow(GunErrorRow a,GunErrorRow b,GunErrorRow c,int width){
        a.include(b.lo,b.hi);a.include(c.lo,c.hi);
        if(a.lo<=a.hi){if(a.lo>0)--a.lo;if(a.hi<width-1)++a.hi;}
        return a;
    }
    GOLX_CONE_HD bool has_exact_difference(int first,int last)const {
        return first<lo || last>hi;
    }
};
}
#undef GOLX_CONE_HD
