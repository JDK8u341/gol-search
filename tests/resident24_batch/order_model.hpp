#pragma once
#include "order24.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
namespace order_test{
using namespace r24;
inline unsigned long long waves=0,grow=0,events=0,evaluated=0,nt=0;
struct Report{~Report(){std::fprintf(stderr,"ordered sparse waves=%llu growth=%llu eval=%llu stable-unique-marks=%llu tiles=%llu\n",waves,grow,evaluated,events,nt);}};
inline Report log;
template<int N> struct V{State<N>&s;Update*d;int*rr;
    int id(int j)const{return s.eval[j];}int rank(int i)const{return rr[i];}
    int neighbor(int i,int k)const{return s.t[i].nbr[k];}
    bool queued(int i)const{return s.t[i].queued;}bool previous(int i)const{return s.t[i].prev_nz;}
    int pop(int i)const{return s.t[i].pop;}const Update&result(int j)const{return d[j];}
};
template<int N> bool commit(State<N>&g,Update*o){
    int rank[N],first[N],effect[N]{};std::fill_n(rank,g.nt,-1);std::fill_n(first,g.nt,INT_MAX);
    std::array<order24::Effect,N> emit; V<N> v{g,o,rank};++waves;nt+=g.nt;evaluated+=g.ne;
    for(int j=0;j<g.ne;++j)rank[g.eval[j]]=j;
    for(int j=0;j<g.ne;++j){emit[j]=order24::effect(v,j); if(emit[j].growth){++grow;return false;}}
    // Proposals and parity flips can be produced in any order. The minimum
    // serial event rank per tile is its one stable destination in the next queue.
    int added=0,delta=0;u8 f=0;for(int j=g.ne-1;j>=0;--j){int id=g.eval[j];auto&t=g.t[id];auto&d=o[j];f|=d.flags;
       if(!(d.flags&15))continue;auto&z=emit[j];delta+=int(d.pop)-t.pop;
       for(int a=0;a<=8;++a)if(z.send&(1u<<a)){int k=a?t.nbr[a-1]:id;first[k]=std::min(first[k],9*j+a);}
       for(int dir=0;dir<8;++dir){int k=t.nbr[dir];if(k>=0){int bit=1u<<(7-dir);
           if(z.dirty&(1u<<dir))effect[k]|=bit;
           if(bool(t.pop)!=bool(d.pop))effect[k]|=bit<<(d.pop?8:16);}}
    }
    for(int i=0;i<g.nt;++i){auto&t=g.t[i];int r=rank[i],m=effect[i];t.dirty|=u8(m);t.nz=(t.nz|u8(m>>8))&~u8(m>>16);
        if(r>=0&&(o[r].flags&15))t.pop=o[r].pop;
        if(first[i]!=INT_MAX){t.active=t.queued=true;++added;}else if(r>=0&&!t.queued)t.active=false;}
    g.live+=delta;g.nn=0;
    for(int j=0;j<g.ne;++j){int id=g.eval[j];auto&t=g.t[id];for(int a=0;a<=8;++a)if(emit[j].send&(1u<<a)){int k=a?t.nbr[a-1]:id;
        if(first[k]==9*j+a)g.next[g.nn++]=u16(k);}}
    if(added!=g.nn)std::abort();g.flags(f);g.na=g.nn;std::copy_n(g.next,g.na,g.active);events+=added;return true;
}
}
