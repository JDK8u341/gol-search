#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define R24HD __host__ __device__ __forceinline__
#else
#define R24HD inline
#endif
namespace r24 {
constexpr unsigned Core=0x0ffffff0u;
using u8=uint8_t;using u16=uint16_t;using u32=uint32_t;
struct Tile {u32 row[32]{},prev[24]{}; int x=0,y=0,nbr[8]{-1,-1,-1,-1,-1,-1,-1,-1};u16 pop{};u8 nz{},dirty=255,rim{};bool active{},queued{},prev_nz{};};
struct Update {u32 cur[24]{},prev[24]{};u16 pop{};u8 flags{},diff_rim{},cur_rim{},pair_rim{};};
R24HD int dx(int d){return d==0||d==3||d==5?-1:d==2||d==4||d==7?1:0;}
R24HD int dy(int d){return d<3?-1:d>=5?1:0;}
R24HD u8 expand_dirty(unsigned dm){
    return ((dm&1)?0x0b:0)|((dm&2)?0x07:0)|((dm&4)?0x16:0)|((dm&8)?0x29:0)
          |((dm&16)?0x94:0)|((dm&32)?0x68:0)|((dm&64)?0xe0:0)|((dm&128)?0xd0:0);
}
template<int C> struct State {
    Tile t[C];u16 active[C]{},next[C]{},eval[C]{};
    int nt{},na{},nn{},ne{};bool overflow{},last_odd{},last_b4{true};int64_t live{};
    // Linear vacancy lookup only occurs on frontier growth. No hashed
    // coordinates mean capacity failures cannot alias negative world positions.
    R24HD int find(int x,int y)const{for(int i=0;i<nt;++i)if(t[i].x==x&&t[i].y==y)return i;return -1;}
    R24HD int get(int x,int y){
        int k=find(x,y);if(k>=0)return k;
        if(nt==C){overflow=true;return -1;}
        k=nt++;Tile &a=t[k];a=Tile{};a.x=x;a.y=y;
        for(int d=0;d<8;++d){int j=find(x+dx(d),y+dy(d));if(j>=0){a.nbr[d]=j;t[j].nbr[7-d]=k;if(t[j].pop)a.nz|=u8(1u<<d);}}
        return k;
    }
    R24HD void mark(int i,bool to_next){
        if(i<0){overflow=true;return;}
        auto& a=t[i];a.active=true;if(a.queued)return;a.queued=true;
        if(to_next){if(nn>=C){overflow=true;return;}next[nn++]=u16(i);}
        else{if(na>=C){overflow=true;return;}active[na++]=u16(i);}
    }
    R24HD void set_pop(int i,u16 p){
        auto& a=t[i];int old=a.pop;a.pop=p;live+=int(p)-old;
        if((old==0)==(p==0))return;
        for(int d=0;d<8;++d){int n=a.nbr[d];if(n>=0){const u8 bit=u8(1u<<(7-d));if(p)t[n].nz|=bit;else t[n].nz&=u8(~bit);}}
    }
    // Writes only the cached halo of tile i. Uses the original
    // exact halo cache semantics even when dm does not touch some directions.
    R24HD u32 nbrrow(const Tile& a,int d,int y)const{int j=a.nbr[d];return j>=0&&t[j].pop?t[j].row[y]:0u;}
    R24HD u32 refreshed(const Tile&a,int y)const{
        const u8 d=a.dirty;u32 v=a.row[y];
        if(y<4||y>=28){const int off=y<4?0:5,sy=y<4?y+24:y-24;
            if(d&(1u<<off))v=(v&~15u)|((nbrrow(a,off,sy)>>24)&15u);
            if(d&(2u<<off))v=(v&~Core)|(nbrrow(a,off+1,sy)&Core);
            if(d&(4u<<off))v=(v&~0xf0000000u)|((nbrrow(a,off+2,sy)<<24)&0xf0000000u);
        }else{
            if(d&8u)v=(v&~15u)|((nbrrow(a,3,y)>>24)&15u);
            if(d&16u)v=(v&~0xf0000000u)|((nbrrow(a,4,y)<<24)&0xf0000000u);
        }return v;
    }
    R24HD void wake(int i){
        auto& a=t[i];unsigned rw=a.rim&expand_dirty(a.dirty);
        for(int d=0;d<8;++d)if(rw&(1u<<d)){int j=a.nbr[d];if(j<0)j=get(a.x+dx(d),a.y+dy(d));if(overflow)return;if(!t[j].queued)mark(j,false);}
    }
    R24HD void commit(int i,const Update&o,u8 vwm){
        auto& a=t[i];
        if(!(o.flags&15u)){if(!a.queued)a.active=false;return;}
        // Native evaluates both lanes BEFORE committing the first one; vwm
        // was prefetched for that pair by its caller, not reread here.
        set_pop(i,o.pop);
        if(o.pop||a.prev_nz)mark(i,true);else if(!a.queued)a.active=false;
        for(int d=0;d<8;++d)if(o.diff_rim&(1u<<d)){int j=a.nbr[d];
            if(j>=0){t[j].dirty|=u8(1u<<(7-d));if(!t[j].queued&&(t[j].pop||(vwm&(1u<<d))))mark(j,true);}
            else if(vwm&(1u<<d)){j=get(a.x+dx(d),a.y+dy(d));if(overflow)return;mark(j,true);}
        }
    }
    R24HD u8 vwm(int i,const Update& o)const{return !o.pop?0u:(o.diff_rim&~t[i].nz)?o.cur_rim:255u;}
    R24HD void apply_rows(int i,const Update&o,bool in_native_pair){
        if(!(o.flags&15u))return;auto& a=t[i];
        for(int y=0;y<24;++y){a.row[y+4]=(a.row[y+4]&~Core)|o.cur[y];a.prev[y]=o.prev[y];}
        a.prev_nz=bool(o.flags&16u)||(in_native_pair&&o.pop!=0u);a.rim=o.pair_rim;
    }
    R24HD void flags(u8 f){
        if(!ne)return;bool b1=f&1,b2=f&2,b3=f&4,b4=f&8;
        if(last_b4&&!b1)last_odd=true;else if(b1&&!b2)last_odd=false;else if(b2&&!b3)last_odd=true;else if(b3&&!b4)last_odd=false;last_b4=b4;
    }
};
R24HD unsigned rim(unsigned v,int y){if(!v)return 0;bool n=y<8,s=y>=24,w=v&0xf0u,e=v&0x0f000000u;
    return (n&&w)|(unsigned(n)<<1)|(unsigned(n&&e)<<2)|(unsigned(w)<<3)|(unsigned(e)<<4)|(unsigned(s&&w)<<5)|(unsigned(s)<<6)|(unsigned(s&&e)<<7);}
R24HD u32 life(u32 n,u32 c,u32 s){
    u32 p=n^c^s,q=(n&c)|(n&s)|(c&s),l=p<<1,r=p>>1,x=l^p^r,y=(l&p)|(l&r)|(p&r);
    l=q<<1;r=q>>1;u32 z=l^q^r,w=(l&q)|(l&r)|(q&r);
    return(x&~w&(z^y))|(~x&c&((~w&z&y)|(w&~(z|y))));
}
inline Update cpu_eval(const Tile&a){
    Update o{};u32 g[5][32]{};for(int y=0;y<32;++y)g[0][y]=a.row[y];
    for(int ph=1;ph<=4;++ph)for(int y=0;y<32;++y)g[ph][y]=life(y?g[ph-1][y-1]:0,g[ph-1][y],y<31?g[ph-1][y+1]:0);
    for(int y=4;y<28;++y){u32 d[4]{(g[1][y]^a.prev[y-4])&Core,(g[2][y]^g[0][y])&Core,(g[3][y]^g[1][y])&Core,(g[4][y]^g[2][y])&Core};u32 diff=d[0]|d[1]|d[2]|d[3];
        auto u=o.cur[y-4]=g[4][y]&Core,v=o.prev[y-4]=g[3][y]&Core;
        o.flags|=unsigned(d[0]!=0)|(unsigned(d[1]!=0)<<1)|(unsigned(d[2]!=0)<<2)|(unsigned(d[3]!=0)<<3)|(unsigned(v!=0)<<4);
        o.diff_rim|=rim(diff,y);o.cur_rim|=rim(u,y);o.pair_rim|=rim(u|v,y);o.pop+=__builtin_popcount(u);
    }return o;
}
template<int C> inline bool cpu_wave(State<C>&g,Update*scratch){
    g.nn=0;g.ne=0;
    for(int ai=0;ai<g.na;++ai){int i=g.active[ai];auto&a=g.t[i];bool use=a.pop||a.prev_nz;
        if(a.dirty){g.wake(i);if(g.overflow)return false;u32 any=0,total=0;const auto dm=a.dirty;for(int y=0;y<32;++y){a.row[y]=g.refreshed(a,y);any|=a.row[y];total+=__builtin_popcount(a.row[y]);}a.dirty=0;use=use||((dm&0x18)?total>=3:(a.nz&&any));}
        if(use)g.eval[g.ne++]=u16(i);else a.active=false;
    }
    for(int ai=0;ai<g.na;++ai)g.t[g.active[ai]].queued=false;
    u8 f=0;for(int j=0;j<g.ne;++j){int i=g.eval[j];scratch[j]=cpu_eval(g.t[i]);f|=scratch[j].flags;g.apply_rows(i,scratch[j],j<(g.ne&~1));}
    for(int j=0;j<g.ne;j+=2){int i=g.eval[j],k=j+1<g.ne?int(g.eval[j+1]):-1;u8 m=g.vwm(i,scratch[j]),n=k<0?0:g.vwm(k,scratch[j+1]);g.commit(i,scratch[j],m);if(g.overflow)return false;if(k>=0)g.commit(k,scratch[j+1],n);if(g.overflow)return false;}
    g.flags(f);g.na=g.nn;for(int i=0;i<g.na;++i)g.active[i]=g.next[i];return true;
}
} // namespace r24
#undef R24HD
