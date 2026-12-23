#pragma once
#include "state24.hpp"
#include <algorithm>
#include <cstdio>
namespace wake_test{
inline unsigned long long waves=0,groups=0,idle_groups=0,examined=0,needs=0,added=0,grown=0;
struct Report{~Report(){std::fprintf(stderr,"prewake waves=%llu groups=%llu idle_groups=%llu sources=%llu replay_sources=%llu queue_appends=%llu new_tiles=%llu\n",waves,groups,idle_groups,examined,needs,added,grown);}};
inline Report statistics;
template<int N>void wake(r24::State<N>&g){
    ++waves;
    for(int base=0;base<g.na&&!g.overflow;){
        int end=std::min(base+32,g.na);unsigned replay=0; ++groups;
        // Determine candidates against precisely the immutable queue prefix
        // before the group. Marking only adds members to the queue.
        for(int j=base;j<end;++j){int id=g.active[j];const auto&t=g.t[id];unsigned mask=t.rim&r24::expand_dirty(t.dirty);bool needed=false;
            while(mask){int d=__builtin_ctz(mask);mask&=mask-1;int n=t.nbr[d];if(n<0||!g.t[n].queued){needed=true;break;}}
            if(needed)replay|=1u<<(j-base);}
        examined+=end-base;needs+=__builtin_popcount(replay);idle_groups+=!replay;
        for(;replay&&!g.overflow;replay&=replay-1){int bit=__builtin_ctz(replay),old=g.na,n=g.nt;g.wake(g.active[base+bit]);added+=g.na-old;grown+=g.nt-n;}
        base=end;
    }
}
}
