// An entire sparse soup stays on one CUDA block for a resident span. Its
// authoritative queues/directory are staged on SM, while per-tile cell planes
// are kept global. No other block aliases this slot. Copy back on every gate.
#pragma once
#include "order24.hpp"
namespace r24 {
struct SMeta {
    int x,y; short n[8]; u16 pop;
    u8 nz,dirty,rim,active,queued,prev_nz;
};
struct Transition {u16 pop;u8 flags,diff_rim,cur_rim;};
constexpr int chunk_tiles=32,hash_slots=1024;
struct Onchip {
    SMeta meta[cap];u8 parity[cap];u16 q[2][cap],ev[cap],index[hash_slots];
    u32 window[chunk_tiles][32];u8 eligible[workcap];Transition delta[workcap];
    Control c;Track tracks[track_cap];
    int count,nt,na,nn,ne,side,rounds;
    int64_t live;
    bool overflow,last_b4,last_odd,after;
    Gate why;
};
struct TileView {const u32*row,*prev;int x,y;u16 pop;u8 nz;};
struct TilesView {SMeta*m;Tile*data;
    __device__ __forceinline__ TileView operator[](int i)const{
        const auto&a=m[i];return{data[i].row,data[i].prev,a.x,a.y,a.pop,a.nz};
    }
};
struct ControlView {TilesView t;const u16*active;int nt,na;int64_t live;bool overflow;};
__device__ __forceinline__ ControlView readview(Onchip&s,Tile*data){
    return{{s.meta,data},s.q[s.side],s.nt,s.na,s.live,s.overflow};
}
__device__ __forceinline__ unsigned bucket(int x,int y){
    u32 h=u32(x)*0x9e3779b1u ^ u32(y)*0x85ebca77u;
    return (h^(h>>16))&(hash_slots-1);
}
__device__ __forceinline__ int sfind(const Onchip&s,int x,int y){
    unsigned p=bucket(x,y);for(;;){int v=s.index[p];if(!v)return -1;
        int i=v-1;if(s.meta[i].x==x&&s.meta[i].y==y)return i;p=(p+1)&(hash_slots-1);}
}
__device__ __forceinline__ void index_insert(Onchip&s,int id){
    unsigned p=bucket(s.meta[id].x,s.meta[id].y);while(s.index[p])p=(p+1)&(hash_slots-1);s.index[p]=u16(id+1);
}
__device__ __forceinline__ int sget(Onchip&s,Tile*data,int x,int y){
    int id=sfind(s,x,y);if(id>=0)return id;if(s.nt>=cap){s.overflow=true;return -1;}
    id=s.nt++;s.parity[id]=0;SMeta&a=s.meta[id];a.x=x;a.y=y;a.pop=0;a.nz=0;a.dirty=255;a.rim=a.active=a.queued=a.prev_nz=0;
    for(int j=0;j<32;++j)data[id].row[j]=0;for(int j=0;j<24;++j)data[id].prev[j]=0;
    for(int d=0;d<8;++d){int v=sfind(s,x+dx(d),y+dy(d));a.n[d]=short(v);
        if(v>=0){s.meta[v].n[7-d]=short(id);if(s.meta[v].pop)a.nz|=u8(1u<<d);}}
    index_insert(s,id);return id;
}
__device__ __forceinline__ void smark(Onchip&s,int i,bool next){
    if(i<0){s.overflow=true;return;}auto&a=s.meta[i];a.active=1;if(a.queued)return;
    a.queued=1;int&n=next?s.nn:s.na;if(n>=cap){s.overflow=true;return;}s.q[s.side^int(next)][n++]=u16(i);
}
__device__ __forceinline__ void swake(Onchip&s,Tile*data,int i){
    auto&a=s.meta[i];unsigned mask=a.rim&expand_dirty(a.dirty);
    while(mask){int d=__ffs(mask)-1;mask&=mask-1;int v=a.n[d];if(v<0)v=sget(s,data,a.x+dx(d),a.y+dy(d));
        if(s.overflow)return;if(!s.meta[v].queued)smark(s,v,false);}
}
// Inside a frontier expansion membership only moves false -> true. If a
// source sees every requested neighbor already queued it can never become
// necessary later in this prefix, including after directory growth. Classify
// 32 frozen sources together and replay ONLY potentially effectful ones in
// source/direction order. Newly appended sources enter the next prefix.
__device__ __forceinline__ void wake_prefix(Onchip&s,Tile*data,bool filter){
    const int tid=threadIdx.x,l=tid&31;
    if(filter){
        if(tid<32){
            if(!l)s.nn=s.ne=0;
            int base=0;
            while(true){
                const int end=min(base+32,__shfl_sync(full,s.na,0));
                if(base>=end||__shfl_sync(full,int(s.overflow),0))break;
                bool need=false;
                if(base+l<end){const int i=s.q[s.side][base+l];const auto&a=s.meta[i];
                    unsigned m=a.rim&expand_dirty(a.dirty);
                    while(m){int d=__ffs(m)-1;m&=m-1;int n=a.n[d];
                        if(n<0||!s.meta[n].queued){need=true;break;}}}
                unsigned mask=__ballot_sync(full,need);
                // Explicit fence separates all old-word metadata reads from
                // lane zero's ordered mutations under independent scheduling.
                __syncwarp(full);
                if(!l){while(mask&&!s.overflow){int bit=__ffs(mask)-1;mask&=mask-1;swake(s,data,s.q[s.side][base+bit]);}}
                __syncwarp(full);base=end;
            }
            if(!l&&s.na>workcap)s.overflow=true;
        }
    }else if(!tid){s.nn=s.ne=0;
        for(int j=0;j<s.na&&!s.overflow;++j){int id=s.q[s.side][j];if(s.meta[id].dirty)swake(s,data,id);}
        if(s.na>workcap)s.overflow=true;
    }
}
__device__ __forceinline__ u32 snrow(const Onchip&s,const Tile*data,const SMeta&a,int d,int y){
    int j=a.n[d];return j>=0&&s.meta[j].pop?data[j].row[y]:0u;
}
__device__ __forceinline__ u32 srefreshed(const Onchip&s,const Tile*data,int id,int y){
    const auto&a=s.meta[id];u8 d=a.dirty;u32 v=data[id].row[y];
    if(y<4||y>=28){int off=y<4?0:5,sy=y<4?y+24:y-24;
        if(d&(1u<<off))v=(v&~15u)|(snrow(s,data,a,off,sy)>>24&15u);
        if(d&(2u<<off))v=(v&~Core)|(snrow(s,data,a,off+1,sy)&Core);
        if(d&(4u<<off))v=(v&~0xf0000000u)|(snrow(s,data,a,off+2,sy)<<24&0xf0000000u);
    }else{
        if(d&8u)v=(v&~15u)|(snrow(s,data,a,3,y)>>24&15u);
        if(d&16u)v=(v&~0xf0000000u)|(snrow(s,data,a,4,y)<<24&0xf0000000u);
    }return v;
}
__device__ __forceinline__ void spop(Onchip&s,int i,u16 p){
    auto&a=s.meta[i];int prior=a.pop;a.pop=p;s.live+=int(p)-prior;if((prior==0)==(p==0))return;
    for(int d=0;d<8;++d){int j=a.n[d];if(j>=0){auto&v=s.meta[j].nz;u8 mask=1u<<(7-d);if(p)v|=mask;else v&=u8(~mask);}}
}
struct OnchipErase {
    Onchip&s; Tile*data;
    template<class View> __device__ __forceinline__ void operator()(View&g,int ai,int id)const{
        auto&t=s.meta[id];spop(s,id,0);
        t.active=t.queued=t.prev_nz=0;t.rim=0;t.dirty=255;s.parity[id]=0;
        for(int i=0;i<32;++i)data[id].row[i]=0;
        for(int i=0;i<24;++i)data[id].prev[i]=0;
        for(int d=0;d<8;++d){int v=t.n[d];if(v>=0)s.meta[v].dirty|=u8(1u<<(7-d));}
        s.q[s.side][ai]=s.q[s.side][--s.na];g.na=s.na;g.live=s.live;
    }
};
__device__ __forceinline__ u8 swm(const Onchip&s,int i,const Transition&o){
    return !o.pop?0u:(o.diff_rim&~s.meta[i].nz)?o.cur_rim:255u;
}
__device__ __forceinline__ void scommit(Onchip&s,Tile*data,int i,const Transition&o,u8 wm){
    auto&a=s.meta[i];if(!(o.flags&15u)){if(!a.queued)a.active=false;return;}
    spop(s,i,o.pop);if(o.pop||a.prev_nz)smark(s,i,true);else if(!a.queued)a.active=0;
    unsigned mask=o.diff_rim;while(mask){int d=__ffs(mask)-1;mask&=mask-1;int j=a.n[d];
        if(j>=0){auto&b=s.meta[j];b.dirty|=u8(1u<<(7-d));if(!b.queued&&(b.pop||(wm&(1u<<d))))smark(s,j,true);}
        else if(wm&(1u<<d)){j=sget(s,data,a.x+dx(d),a.y+dy(d));if(s.overflow)return;smark(s,j,true);}}
}
__device__ __forceinline__ void sfused(Tile&a,SMeta&m,Transition&o,int l,bool paired){
    u32 a0=a.row[l],b=warp_step(a0,l),c=warp_step(b,l),d=warp_step(c,l),e=warp_step(d,l);
    bool inside=l>=4&&l<28;u32 mask=inside?Core:0,prev=inside?a.prev[l-4]:0;
    u32 d1=(b^prev)&mask,d2=(c^a0)&mask,d3=(d^b)&mask,d4=(e^c)&mask;u32 z=d1|d2|d3|d4;
    d&=mask;e&=mask;u32 flags=unsigned(d1!=0)|(unsigned(d2!=0)<<1)|(unsigned(d3!=0)<<2)|(unsigned(d4!=0)<<3)|(unsigned(d!=0)<<4);
    u32 summary=rim(z,l)|(rim(e,l)<<8)|(rim(d|e,l)<<16)|(flags<<24);u32 pop=__popc(e);
    #pragma unroll
    for(int k=16;k;k>>=1){summary|=__shfl_down_sync(full,summary,k);pop+=__shfl_down_sync(full,pop,k);}
    // All input halos across this wave are now frozen; no other warp reads
    // a neighbor here. Write the result in place, without materializing 48
    // full row words in global scratch before rereading them.
    bool changed=__any_sync(full,z!=0);if(changed&&inside){a.row[l]=(a0&~Core)|e;a.prev[l-4]=d;}
    if(!l){flags=summary>>24;o.pop=u16(pop);o.flags=u8(flags);o.diff_rim=u8(summary);o.cur_rim=u8(summary>>8);
        if(changed){m.prev_nz=bool(flags&16u)||(paired&&pop);m.rim=u8(summary>>16);}}
}
__device__ __forceinline__ void swave(Onchip&s,Tile*data,bool filtered_wake){
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31,stride=blockDim.x>>5;
    wake_prefix(s,data,filtered_wake);
    __syncthreads();if(s.overflow)return;
    for(int first=0;first<s.na;first+=chunk_tiles){int end=min(s.na,first+chunk_tiles);
        for(int j=first+warp;j<end;j+=stride){const int id=s.q[s.side][j];auto&m=s.meta[id];
            bool use=m.pop||m.prev_nz;if(m.dirty){u32 v=srefreshed(s,data,id,lane);s.window[j-first][lane]=v;
                if(!use){if(m.dirty&0x18){int nz=__popc(__ballot_sync(full,v!=0));
                    use=nz>=3||(nz==2&&__any_sync(full,(v&(v-1))!=0))||(nz==1&&__any_sync(full,__popc(v)>=3));}
                    else use=m.nz&&__any_sync(full,v!=0);}}
            if(!lane)s.eligible[j]=use;
        }
        // Every thread read before any thread refreshes a shared 32-bit
        // word. Across windows, already-updated cached halo bits never
        // enter another tile's core, so the next window may read safely.
        __syncthreads();
        for(int j=first+warp;j<end;j+=stride){int id=s.q[s.side][j];auto&m=s.meta[id];
            if(m.dirty)data[id].row[lane]=s.window[j-first][lane];
            __syncwarp(full);
            if(!lane){m.dirty=0;m.queued=0;if(!s.eligible[j])m.active=0;}}
        __syncthreads();
    }
    if(!tid)for(int j=0;j<s.na;++j)if(s.eligible[j])s.ev[s.ne++]=s.q[s.side][j];
    __syncthreads();
    for(int j=warp;j<s.ne;j+=stride){int id=s.ev[j];sfused(data[id],s.meta[id],s.delta[j],lane,j<(s.ne&~1));}
    __syncthreads();
    if(!tid){u8 f=0;for(int j=0;j<s.ne&&!s.overflow;j+=2){int i=s.ev[j],k=j+1<s.ne?int(s.ev[j+1]):-1;
        auto&a=s.delta[j];u8 m=swm(s,i,a),n=k<0?0:swm(s,k,s.delta[j+1]);f|=a.flags;scommit(s,data,i,a,m);
        if(k>=0&&!s.overflow){f|=s.delta[j+1].flags;scommit(s,data,k,s.delta[j+1],n);}}
        if(s.ne){bool b1=f&1,b2=f&2,b3=f&4,b4=f&8;if(s.last_b4&&!b1)s.last_odd=true;else if(b1&&!b2)s.last_odd=false;
            else if(b2&&!b3)s.last_odd=true;else if(b3&&!b4)s.last_odd=false;s.last_b4=b4;}
        s.na=s.nn;s.side^=1;}
    // Caller executes post-wave control on the same thread as ordered commit,
    // then one block barrier makes both sets of changes visible.
}

// Versioned tile rows: all neighboring reads in one wave observe the exact
// old halo/core word; no warp publishes parity until every tile is finished.
// The odd predecessor is local to a tile, so it needs no extra plane.
struct PlaneView {SMeta*m;Tile*data;Work*w;const u8*parity;
    __device__ __forceinline__ TileView operator[](int i)const{
        const auto&a=m[i];return{parity[i]?w->halo[i]:data[i].row,data[i].prev,a.x,a.y,a.pop,a.nz};
    }
};
struct VersionedControlView {PlaneView t;const u16*active;int nt,na;int64_t live;bool overflow;};
template<bool Plane> __device__ __forceinline__ auto view24(Onchip&s,Tile*t,Work*w){
    if constexpr(Plane)return VersionedControlView{{s.meta,t,w,s.parity},s.q[s.side],s.nt,s.na,s.live,s.overflow};
    else return readview(s,t);
}
__device__ __forceinline__ u32 old_word(Onchip&s,Tile*t,Work*w,int id,int y){
    return s.parity[id]?w->halo[id][y]:t[id].row[y];
}
__device__ __forceinline__ u32 p_nrow(Onchip&s,Tile*t,Work*w,const SMeta&a,int d,int y){
    int id=a.n[d];return id>=0&&s.meta[id].pop?old_word(s,t,w,id,y):0;
}
__device__ __forceinline__ u32 p_refresh(Onchip&s,Tile*t,Work*w,const SMeta&a,u32 v,int y){
    const u8 dm=a.dirty;
    if(y<4||y>=28){const int off=y<4?0:5,yy=y<4?y+24:y-24;
        if(dm&(1u<<off))v=(v&~15u)|(p_nrow(s,t,w,a,off,yy)>>24&15u);
        if(dm&(2u<<off))v=(v&~Core)|(p_nrow(s,t,w,a,off+1,yy)&Core);
        if(dm&(4u<<off))v=(v&~0xf0000000u)|(p_nrow(s,t,w,a,off+2,yy)<<24&0xf0000000u);
    }else{
        if(dm&8u)v=(v&~15u)|(p_nrow(s,t,w,a,3,y)>>24&15u);
        if(dm&16u)v=(v&~0xf0000000u)|(p_nrow(s,t,w,a,4,y)<<24&0xf0000000u);
    }
    return v;
}

struct MarkSort {
    int first[cap]; unsigned alter[cap]; u16 send[workcap]; u8 rank[cap];int pop,flags;
};
struct OrderView {
    Onchip&s;MarkSort&m;
    __device__ __forceinline__ int id(int j)const{return s.ev[j];}
    __device__ __forceinline__ int rank(int i)const{return int(m.rank[i])-1;}
    __device__ __forceinline__ int neighbor(int i,int d)const{return s.meta[i].n[d];}
    __device__ __forceinline__ bool queued(int i)const{return s.meta[i].queued;}
    __device__ __forceinline__ bool previous(int i)const{return s.meta[i].prev_nz;}
    __device__ __forceinline__ int pop(int i)const{return s.meta[i].pop;}
    __device__ __forceinline__ const Transition& result(int j)const{return s.delta[j];}
};
// All proposals only affect scratch until it is known that the whole wave can
// be expressed on the existing fixed directory. Losing the growth test is a
// regular path and makes zero changes to queue order, pop, dirty or live.
__device__ __forceinline__ bool mark_sort(Onchip&s,MarkSort& m){
    const int tid=threadIdx.x,l=tid&31;
    for(int i=tid;i<s.nt;i+=blockDim.x){m.rank[i]=0;m.first[i]=2047;m.alter[i]=0;}
    if(!tid){m.pop=0;m.flags=0;}
    __syncthreads();
    for(int j=tid;j<s.ne;j+=blockDim.x)m.rank[s.ev[j]]=u8(j+1);
    __syncthreads();
    bool grow=false;int dp=0;unsigned f=0;OrderView v{s,m};
    for(int j=tid;j<s.ne;j+=blockDim.x){int i=s.ev[j];const auto&d=s.delta[j];f|=d.flags;
        auto z=order24::effect(v,j);grow|=z.growth;m.send[j]=z.send;
        if(!(d.flags&15))continue;const auto&a=s.meta[i];dp+=int(d.pop)-a.pop;
        for(unsigned marks=z.send;marks;marks&=marks-1){int bit=__ffs(marks)-1,id=bit?a.n[bit-1]:i;atomicMin(m.first+id,9*j+bit);}
        bool nonzero=bool(d.pop)!=bool(a.pop);
        for(unsigned dirs=nonzero?255u:z.dirty;dirs;dirs&=dirs-1){int k=__ffs(dirs)-1,n=a.n[k];if(n<0)continue;
            unsigned update=((z.dirty>>k)&1u) | (nonzero?(d.pop?256u:65536u):0u);
            atomicOr(m.alter+n,update<<(7-k));}
    }
    for(int k=16;k;k>>=1){dp+=__shfl_down_sync(full,dp,k);f|=__shfl_down_sync(full,f,k);}
    if(!l){if(dp)atomicAdd(&m.pop,dp);if(f)atomicOr((unsigned*)&m.flags,f);}
    if(__syncthreads_or(grow))return false;
    // Each destination owns all of its final metadata; the first proposal
    // (minimum serial event rank) owns its unique ordered queue position.
    for(int i=tid;i<s.nt;i+=blockDim.x){auto&a=s.meta[i];unsigned bits=m.alter[i];int r=int(m.rank[i])-1;
        a.dirty|=u8(bits);a.nz=(a.nz|u8(bits>>8))&~u8(bits>>16);
        if(r>=0&&(s.delta[r].flags&15u))a.pop=s.delta[r].pop;
        if(m.first[i]!=2047){a.queued=a.active=1;}else if(r>=0&&!a.queued)a.active=0;
    }
    if(tid<32){int base=0;for(int begin=0;begin<s.ne;begin+=32){
        int j=begin+l,id=j<s.ne?s.ev[j]:0;unsigned won=0;
        for(unsigned marks=j<s.ne?m.send[j]:0;marks;marks&=marks-1){int bit=__ffs(marks)-1,target=bit?s.meta[id].n[bit-1]:id;
            if(m.first[target]==9*j+bit)won|=1u<<bit;}
        int c=__popc(won),sum=c;
        for(int k=1;k<32;k*=2){int lower=__shfl_up_sync(full,sum,k);if(l>=k)sum+=lower;}
        int out=base+sum-c;
        for(unsigned marks=won;marks;marks&=marks-1){int bit=__ffs(marks)-1;int target=bit?s.meta[id].n[bit-1]:id;s.q[s.side^1][out++]=u16(target);}
        base+=__shfl_sync(full,sum,31);
    }if(!l){u8 ff=m.flags;s.live+=m.pop;s.nn=base;s.na=base;
        if(s.ne){bool b1=ff&1,b2=ff&2,b3=ff&4,b4=ff&8;if(s.last_b4&&!b1)s.last_odd=true;else if(b1&&!b2)s.last_odd=false;
            else if(b2&&!b3)s.last_odd=true;else if(b3&&!b4)s.last_odd=false;s.last_b4=b4;}
        s.side^=1;}}
    __syncthreads();return true;
}
template<bool Order> __device__ __forceinline__ void plane_wave(Onchip&s,Tile*t,Work*w,MarkSort* order,bool filtered_wake){

    const int tid=threadIdx.x,l=tid&31,warp=tid>>5,nw=blockDim.x>>5;
    wake_prefix(s,t,filtered_wake);
    __syncthreads();if(s.overflow)return;
    for(int j=warp;j<s.na;j+=nw){
        int id=s.q[s.side][j];SMeta&m=s.meta[id];
        bool alt=s.parity[id];u32 a0=alt?w->halo[id][l]:t[id].row[l];
        if(m.dirty)a0=p_refresh(s,t,w,m,a0,l);
        bool use=m.pop||m.prev_nz;
        if(!use&&m.dirty){if(m.dirty&0x18){int nz=__popc(__ballot_sync(full,a0!=0));
            use=nz>=3||(nz==2&&__any_sync(full,(a0&(a0-1))!=0))||(nz==1&&__any_sync(full,__popc(a0)>=3));}
            else use=m.nz&&__any_sync(full,a0!=0);}
        bool changed=false;u32 out=a0;
        if(use){
            u32 b=warp_step(a0,l),c=warp_step(b,l),d=warp_step(c,l),e=warp_step(d,l);
            bool inside=l>=4&&l<28;u32 mask=inside?Core:0,oldprev=inside?t[id].prev[l-4]:0;
            u32 d1=(b^oldprev)&mask,d2=(c^a0)&mask,d3=(d^b)&mask,d4=(e^c)&mask,z=d1|d2|d3|d4;
            d&=mask;e&=mask;u32 f=unsigned(d1!=0)|(unsigned(d2!=0)<<1)|(unsigned(d3!=0)<<2)|(unsigned(d4!=0)<<3)|(unsigned(d!=0)<<4);
            u32 sum=rim(z,l)|(rim(e,l)<<8)|(rim(d|e,l)<<16)|(f<<24);u32 pop=__popc(e);
            #pragma unroll
            for(int k=16;k;k>>=1){sum|=__shfl_down_sync(full,sum,k);pop+=__shfl_down_sync(full,pop,k);}
            changed=__any_sync(full,z!=0);if(changed&&inside){out=(a0&~Core)|e;t[id].prev[l-4]=d;}
            if(!l){auto&delta=s.delta[j];f=sum>>24;delta.pop=u16(pop);delta.flags=u8(f);delta.diff_rim=u8(sum);
                delta.cur_rim=u8(sum>>8);if(changed){m.prev_nz=bool(f&16u)||pop;m.rim=u8(sum>>16);}}
        }
        const bool copy=changed||m.dirty;
        if(copy){if(alt)t[id].row[l]=out;else w->halo[id][l]=out;}
        if(!l){s.eligible[j]=u8(use)|(u8(copy)<<1);}
    }
    __syncthreads();
    if(!tid){for(int j=0;j<s.na;++j){int id=s.q[s.side][j];auto&m=s.meta[id];u8 f=s.eligible[j];
        s.parity[id]^=f>>1;m.dirty=m.queued=0;if(!(f&1)){m.active=0;continue;}
        s.ev[s.ne]=u16(id);if(s.ne!=j)s.delta[s.ne]=s.delta[j];++s.ne;}
        // Native AVX processes a trailing unpaired lane differently for
        // the conservative previous-plane nonempty marker.
        if(s.ne&1){const int k=s.ne-1;auto&z=s.delta[k];if(z.flags&15)s.meta[s.ev[k]].prev_nz=bool(z.flags&16);}
    }
    if constexpr(Order){__syncthreads();if(mark_sort(s,*order))return;}
    if(!tid){
        u8 f=0;for(int j=0;j<s.ne&&!s.overflow;j+=2){int i=s.ev[j],k=j+1<s.ne?int(s.ev[j+1]):-1;
            auto&a=s.delta[j];u8 m=swm(s,i,a),n=k<0?0:swm(s,k,s.delta[j+1]);f|=a.flags;scommit(s,t,i,a,m);
            if(k>=0&&!s.overflow){f|=s.delta[j+1].flags;scommit(s,t,k,s.delta[j+1],n);}}
        if(s.ne){bool b1=f&1,b2=f&2,b3=f&4,b4=f&8;if(s.last_b4&&!b1)s.last_odd=true;else if(b1&&!b2)s.last_odd=false;
            else if(b2&&!b3)s.last_odd=true;else if(b3&&!b4)s.last_odd=false;s.last_b4=b4;}
        s.na=s.nn;s.side^=1;}
}
template<bool Plane=false,bool Order=false,class E,class P> __device__ __forceinline__ void onchip_span(State<cap>&g,E&e,int bound,P*out,Work*w=nullptr,bool filtered_wake=false){
    __shared__ Onchip s;const int tid=threadIdx.x;
    if(!tid){s.nt=g.nt;s.na=g.na;s.ne=s.nn=s.rounds=s.side=0;s.live=g.live;s.overflow=g.overflow;
        s.last_odd=g.last_odd;s.last_b4=g.last_b4;s.c=e.c;s.count=e.ntracks;s.after=false;s.why=Gate::run;}
    for(int i=tid;i<hash_slots;i+=blockDim.x)s.index[i]=0;
    for(int i=tid;i<g.na;i+=blockDim.x)s.q[0][i]=g.active[i];
    for(int i=tid;i<g.nt;i+=blockDim.x){s.parity[i]=0;auto&a=g.t[i];auto&m=s.meta[i];
        m.x=a.x;m.y=a.y;for(int d=0;d<8;++d)m.n[d]=short(a.nbr[d]);m.pop=a.pop;m.nz=a.nz;m.dirty=a.dirty;m.rim=a.rim;m.active=a.active;m.queued=a.queued;m.prev_nz=a.prev_nz;}
    for(int i=tid;i<e.ntracks&&i<track_cap;i+=blockDim.x)s.tracks[i]=e.tracks[i];
    __syncthreads();
    if(!tid){for(int i=0;i<s.nt;++i)index_insert(s,i);
        s.why=s.count>track_cap?Gate::capacity:pre(view24<Plane>(s,g.t,w),s.c);}
    __syncthreads();
    while(s.why==Gate::run&&s.rounds<bound){
        if constexpr(Order){__shared__ MarkSort mark;plane_wave<true>(s,g.t,w,&mark,filtered_wake);}
        else if constexpr(Plane)plane_wave<false>(s,g.t,w,nullptr,filtered_wake);else swave(s,g.t,filtered_wake);
        if(!tid){if(s.overflow)s.why=Gate::capacity;else{++s.rounds;s.c.at+=4;s.c.hist[s.c.count++&31]=s.live;
            auto cv=view24<Plane>(s,g.t,w);s.why=post(cv,s.c,s.tracks,s.count);
            if(s.why==Gate::possible_peel&&s.c.device_peel){OnchipErase erase{s,g.t};
                if(device_peel(cv,s.c,s.tracks,s.count,track_cap,erase))s.why=Gate::run;}
            if(s.why!=Gate::run)s.after=true;else if(s.rounds<bound)s.why=pre(view24<Plane>(s,g.t,w),s.c);}}
        __syncthreads();
    }
    if(!tid){out->rounds=s.rounds;out->why=s.why;out->post=s.after;g.overflow=s.overflow;g.nt=s.nt;g.na=s.na;g.nn=s.nn;g.ne=s.ne;
        g.live=s.live;g.last_b4=s.last_b4;g.last_odd=s.last_odd;e.c=s.c;
        for(int j=e.ntracks;j<s.count&&j<track_cap;++j)e.tracks[j]=s.tracks[j];e.ntracks=s.count;}
    if constexpr(Plane){const int l=tid&31;for(int i=tid>>5;i<s.nt;i+=blockDim.x>>5){
        if(s.parity[i])g.t[i].row[l]=w->halo[i][l];}}
    for(int i=tid;i<s.na;i+=blockDim.x)g.active[i]=s.q[s.side][i];
    for(int i=tid;i<s.ne;i+=blockDim.x)g.eval[i]=s.ev[i];
    for(int i=tid;i<s.nt;i+=blockDim.x){auto&a=g.t[i];const auto&m=s.meta[i];
        a.x=m.x;a.y=m.y;for(int d=0;d<8;++d)a.nbr[d]=m.n[d];a.pop=m.pop;a.nz=m.nz;a.dirty=m.dirty;a.rim=m.rim;a.active=m.active;a.queued=m.queued;a.prev_nz=m.prev_nz;}
}
} // namespace r24
