#pragma once
#include "state24.hpp"
#ifdef __CUDACC__
#define ORDER24 __device__ __host__ __forceinline__
#else
#define ORDER24 inline
#endif
namespace r24 {namespace order24 {
// Rank of the producer in the original stable evaluation list. Never predict an
// unbounded allocation: if a missing neighbor will actually be woken, redo this
// metadata wave through the original growable serial directory.
struct Effect {u16 send=0;u8 dirty=0;bool growth=false;};
template<class G> ORDER24 bool at(const G&g,int tile,int exclusive){
    if(tile<0)return false;
    int rank=g.rank(tile);if(rank>=0&&rank<exclusive){auto&d=g.result(rank);
        if(d.flags&15u)return d.pop!=0;}
    return g.pop(tile)!=0;
}
template<class G> ORDER24 Effect effect(const G&g,int j){
    Effect z;int i=g.id(j);const auto&d=g.result(j);
    if(!(d.flags&15u))return z;
    z.dirty=d.diff_rim;
    if(!g.queued(i)&&(d.pop||g.previous(i)))z.send=1;
    unsigned wm=0;
    if(d.pop){wm=255;
        // Capture native AVX's v4 wake masks at the beginning of the
        // *pair*, not the instant of this tile or after all outputs.
        for(unsigned mask=z.dirty;mask;mask&=mask-1){int k=0;
#ifdef __CUDA_ARCH__
            k=__ffs(mask)-1;
#else
            k=__builtin_ctz(mask);
#endif
            if(!at(g,g.neighbor(i,k),j&~1)){wm=d.cur_rim;break;}
        }
    }
    for(unsigned mask=z.dirty;mask;mask&=mask-1){
#ifdef __CUDA_ARCH__
        int k=__ffs(mask)-1;
#else
        int k=__builtin_ctz(mask);
#endif
        int n=g.neighbor(i,k);
        if(n<0){if(wm&(1u<<k))z.growth=true;continue;}
        if(!g.queued(n)&&((wm&(1u<<k))||at(g,n,j)))z.send|=u16(2u<<k);
    }
    return z;
}
}} // namespace r24::order24
#undef ORDER24
