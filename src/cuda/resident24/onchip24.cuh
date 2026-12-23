// An entire sparse soup stays on one CUDA block for a resident span. Its
// authoritative queues/directory are staged on SM, while per-tile cell planes
// are kept global. No other block aliases this slot. Copy back on every gate.
#pragma once
namespace r24 {
struct SMeta {
    int x,y; short n[8]; u16 pop;
    u8 nz,dirty,rim,active,queued,prev_nz;
};
struct Transition {u16 pop;u8 flags,diff_rim,cur_rim;};
constexpr int chunk_tiles=32,hash_slots=1024;
struct Onchip {
    SMeta meta[cap];u16 q[2][cap],ev[cap],index[hash_slots];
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
    id=s.nt++;SMeta&a=s.meta[id];a.x=x;a.y=y;a.pop=0;a.nz=0;a.dirty=255;a.rim=a.active=a.queued=a.prev_nz=0;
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
__device__ __forceinline__ void swave(Onchip&s,Tile*data){
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31,stride=blockDim.x>>5;
    if(!tid){s.nn=s.ne=0;
        for(int j=0;j<s.na&&!s.overflow;++j){int i=s.q[s.side][j];if(s.meta[i].dirty)swake(s,data,i);}
        if(s.na>workcap)s.overflow=true;}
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
template<class E,class P> __device__ __forceinline__ void onchip_span(State<cap>&g,E&e,int bound,P*out){
    __shared__ Onchip s;const int tid=threadIdx.x;
    if(!tid){s.nt=g.nt;s.na=g.na;s.ne=s.nn=s.rounds=s.side=0;s.live=g.live;s.overflow=g.overflow;
        s.last_odd=g.last_odd;s.last_b4=g.last_b4;s.c=e.c;s.count=e.ntracks;s.after=false;s.why=Gate::run;}
    for(int i=tid;i<hash_slots;i+=blockDim.x)s.index[i]=0;
    for(int i=tid;i<g.na;i+=blockDim.x)s.q[0][i]=g.active[i];
    for(int i=tid;i<g.nt;i+=blockDim.x){auto&a=g.t[i];auto&m=s.meta[i];
        m.x=a.x;m.y=a.y;for(int d=0;d<8;++d)m.n[d]=short(a.nbr[d]);m.pop=a.pop;m.nz=a.nz;m.dirty=a.dirty;m.rim=a.rim;m.active=a.active;m.queued=a.queued;m.prev_nz=a.prev_nz;}
    for(int i=tid;i<e.ntracks&&i<track_cap;i+=blockDim.x)s.tracks[i]=e.tracks[i];
    __syncthreads();
    if(!tid){for(int i=0;i<s.nt;++i)index_insert(s,i);
        s.why=s.count>track_cap?Gate::capacity:pre(readview(s,g.t),s.c);}
    __syncthreads();
    while(s.why==Gate::run&&s.rounds<bound){
        swave(s,g.t);
        if(!tid){if(s.overflow)s.why=Gate::capacity;else{++s.rounds;s.c.at+=4;s.c.hist[s.c.count++&31]=s.live;
            s.why=post(readview(s,g.t),s.c,s.tracks,s.count);
            if(s.why!=Gate::run)s.after=true;else if(s.rounds<bound)s.why=pre(readview(s,g.t),s.c);}}
        __syncthreads();
    }
    if(!tid){out->rounds=s.rounds;out->why=s.why;out->post=s.after;g.overflow=s.overflow;g.nt=s.nt;g.na=s.na;g.nn=s.nn;g.ne=s.ne;
        g.live=s.live;g.last_b4=s.last_b4;g.last_odd=s.last_odd;e.c=s.c;}
    for(int i=tid;i<s.na;i+=blockDim.x)g.active[i]=s.q[s.side][i];
    for(int i=tid;i<s.ne;i+=blockDim.x)g.eval[i]=s.ev[i];
    for(int i=tid;i<s.nt;i+=blockDim.x){auto&a=g.t[i];const auto&m=s.meta[i];
        a.x=m.x;a.y=m.y;for(int d=0;d<8;++d)a.nbr[d]=m.n[d];a.pop=m.pop;a.nz=m.nz;a.dirty=m.dirty;a.rim=m.rim;a.active=m.active;a.queued=m.queued;a.prev_nz=m.prev_nz;}
}
} // namespace r24
