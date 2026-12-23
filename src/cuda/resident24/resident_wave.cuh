#include "state24.hpp"
#include <cuda_runtime.h>
namespace r24 {
constexpr int cap=384,workcap=192;
constexpr unsigned full=0xffffffff;
struct Work {u32 halo[workcap][32];u8 eligible[workcap];Update out[workcap];};
__device__ __forceinline__ u32 warp_step(u32 c,int lane){u32 n=__shfl_up_sync(full,c,1),s=__shfl_down_sync(full,c,1);return life(lane?n:0,c,lane<31?s:0);}
__device__ __forceinline__ void warp_eval(const Tile&t,Update&o,int l) {
    u32 a=t.row[l],b=warp_step(a,l),c=warp_step(b,l),d=warp_step(c,l),e=warp_step(d,l);
    const bool core=l>=4&&l<28;u32 mask=core?Core:0,p=core?t.prev[l-4]:0;
    u32 d1=(b^p)&mask,d2=(c^a)&mask,d3=(d^b)&mask,d4=(e^c)&mask;
    u32 z=d1|d2|d3|d4;d&=mask;e&=mask;if(core){o.cur[l-4]=e;o.prev[l-4]=d;}
    u32 m=rim(z,l)|(rim(e,l)<<8)|(rim(d|e,l)<<16), pop=__popc(e);
    #pragma unroll
    for(int n=16;n;n>>=1){m|=__shfl_down_sync(full,m,n);pop+=__shfl_down_sync(full,pop,n);}
    u32 f=unsigned(__any_sync(full,d1))|(unsigned(__any_sync(full,d2))<<1)|(unsigned(__any_sync(full,d3))<<2)|(unsigned(__any_sync(full,d4))<<3)|(unsigned(__any_sync(full,d))<<4);
    if(!l){o.pop=pop;o.flags=f;o.diff_rim=m;o.cur_rim=m>>8;o.pair_rim=m>>16;}
}
// CPU and GPU wave operators are deliberately separate implementations. The
// warp path never races a halo refresh write with a neighbor's core read:
// every halo is prepared to staging before ANY cached row is updated.
template<int C=cap>
__device__ __forceinline__ bool block_wave(State<C>&g,Work&w) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,stride=blockDim.x>>5;
    if(!tid){g.ne=g.nn=0;for(int j=0;j<g.na&&!g.overflow;++j){int i=g.active[j];if(g.t[i].dirty)g.wake(i);}
        if(g.na>workcap)g.overflow=true;}
    __syncthreads();
    if(g.overflow)return false;
    for(int j=warp;j<g.na;j+=stride){Tile&a=g.t[g.active[j]];u32 v=a.dirty?g.refreshed(a,lane):a.row[lane];
        w.halo[j][lane]=v;bool any=__any_sync(full,v!=0);unsigned cnt=__popc(v);for(int k=16;k;k>>=1)cnt+=__shfl_down_sync(full,cnt,k);if(!lane)w.eligible[j]=a.pop||a.prev_nz||(a.dirty&&((a.dirty&0x18)?cnt>=3:(a.nz&&any)));}
    __syncthreads();
    for(int j=warp;j<g.na;j+=stride){Tile&a=g.t[g.active[j]];a.row[lane]=w.halo[j][lane];
        if(!lane){a.dirty=0;a.queued=false;if(!w.eligible[j])a.active=false;}}
    if(!tid)for(int j=0;j<g.na;++j)if(w.eligible[j])g.eval[g.ne++]=g.active[j];
    __syncthreads();
    for(int j=warp;j<g.ne;j+=stride){Tile&a=g.t[g.eval[j]];Update&o=w.out[j];warp_eval(a,o,lane);}
    __syncthreads();
    for(int j=warp;j<g.ne;j+=stride){const Update&o=w.out[j];if(o.flags&15u){Tile&a=g.t[g.eval[j]];
        if(lane<24){a.row[lane+4]=(a.row[lane+4]&~Core)|o.cur[lane];a.prev[lane]=o.prev[lane];}
        if(!lane){a.prev_nz=bool(o.flags&16u)||(j<(g.ne&~1)&&o.pop!=0u);a.rim=o.pair_rim;}}}
    __syncthreads();
    if(!tid){u8 f=0;for(int j=0;j<g.ne&&!g.overflow;j+=2){int i=g.eval[j],k=j+1<g.ne?int(g.eval[j+1]):-1;
        const Update&a=w.out[j];u8 m=g.vwm(i,a),n=k<0?0:g.vwm(k,w.out[j+1]);f|=a.flags;g.commit(i,a,m);
        if(k>=0&&!g.overflow){f|=w.out[j+1].flags;g.commit(k,w.out[j+1],n);}}
        g.flags(f);g.na=g.nn;}
    __syncthreads();if(g.overflow)return false;
    for(int j=tid;j<g.na;j+=blockDim.x)g.active[j]=g.next[j];
    __syncthreads();return true;
}
} // namespace r24

#include "control24.hpp"
namespace r24 {
constexpr int track_cap=96;
struct Execution { Control c{}; Track tracks[track_cap]{}; int ntracks{}; };
struct Pause { int rounds{}; Gate why=Gate::run; bool post=false; };
__device__ __forceinline__ void until_gate_one(State<cap>&g,Work&w,Execution&e,int cap_rounds,Pause*out) {
    __shared__ Gate why;int rounds=0;bool after=false;
    for(;rounds<cap_rounds;){if(!threadIdx.x)why=e.ntracks>track_cap?Gate::capacity:pre(g,e.c);__syncthreads();
        if(why!=Gate::run)break;
        if(!block_wave(g,w)){if(!threadIdx.x)why=Gate::capacity;__syncthreads();break;}
        if(!threadIdx.x){e.c.at+=4;e.c.hist[e.c.count++&31]=g.live;why=post(g,e.c,e.tracks,e.ntracks);}
        ++rounds;__syncthreads();if(why!=Gate::run){after=true;break;}
    }if(!threadIdx.x)*out={rounds,cap_rounds>0?why:Gate::run,after};
}
}
