#pragma once
#include "control24.hpp"
#include <cstddef>
#include <cstring>
#include <type_traits>
#ifdef __CUDACC__
#define RWHD __host__ __device__ __forceinline__
#else
#define RWHD inline
#endif
namespace r24 {
constexpr int C24=384, T24=96, Block24=128;
using BatchState=State<C24>;
struct BatchArg {int slot=0;bool reset=true;BatchState* state=nullptr;Control* ctl=nullptr;const Track* tracks=nullptr;int ntracks=0;
                 int rounds=0; Gate why=Gate::capacity;bool post=false; Track* appended=nullptr;int added=0;};
struct Wire {int slot=0,reset=0,nt=0,na=0,ntracks=0,offset=0,nwords=0,rounds=0;
             int64_t live=0;Control ctl{};bool last_b4=false,last_odd=false,post=false; Gate why=Gate::capacity;};
static_assert(std::is_trivially_copyable<Tile>::value&&sizeof(Tile)==272&&sizeof(Track)%4==0,"wire assumes four-byte POD tiles/tracks");
constexpr int tw=sizeof(Tile)/sizeof(u32),mw=(tw+31)/32;
constexpr int trackw=sizeof(Track)/4;
constexpr int maxwords=C24*(1+tw+mw)+C24+T24*trackw+1;
RWHD u32 word(const void* p,int k){u32 v;memcpy(&v,(const unsigned char*)p+4*k,4);return v;}
RWHD void setword(void* p,int k,u32 v){memcpy((unsigned char*)p+4*k,&v,4);}
RWHD u32 default_word(int k){
    // Tile{} has -1 in eight neighbor entries and dirty=0xff; all other
    // fields and all represented bytes are zero. Layout checked below.
    if(k>=int(offsetof(Tile,nbr)/4)&&k<int(offsetof(Tile,nbr)/4+8))return ~u32(0);
    if(k==int(offsetof(Tile,dirty)/4))return 255u<<((offsetof(Tile,dirty)%4)*8);
    return 0u;
}
RWHD int bits(u32 v){
#ifdef __CUDA_ARCH__
    return __popc(v);
#else
    return __builtin_popcount(v);
#endif
}
struct Mask {u32 b[mw]{};};
RWHD Mask different(const Tile&t,const Tile*base){
    Mask m{};for(int j=0;j<tw;++j)if(word(&t,j)!=(base?word(base,j):default_word(j)))m.b[j>>5]|=1u<<(j&31);return m;
}
RWHD int len(const Mask&m){int n=0;for(int j=0;j<mw;++j)n+=bits(m.b[j]);return n?mw+n:0;}
RWHD void emit(u32*d,const Tile&t,const Mask&m){
    if(!len(m))return;for(int j=0;j<mw;++j)d[j]=m.b[j];int z=mw;
    for(int j=0;j<tw;++j)if(m.b[j>>5]&(1u<<(j&31)))d[z++]=word(&t,j);
}
RWHD bool apply(Tile&t,const u32*d,int n){
    if(!n)return true;if(n<mw)return false;
    if((tw&31)&&(d[mw-1]>>(tw&31)))return false;
    int cnt=0;for(int j=0;j<mw;++j)cnt+=bits(d[j]);if(n!=cnt+mw)return false;
    int k=mw;for(int j=0;j<tw;++j)if(d[j>>5]&(1u<<(j&31)))setword(&t,j,d[k++]);return true;
}
// Host wire packet: ordered active IDs, packed tracks, nt+1 tile offsets,
// then nonempty masked 32-bit exact-word deltas; zero/negative coordinates,
// ghost-only halo writes and even arbitrary neighbor IDs are preserved.
inline int pack_input(BatchArg&a,const BatchState*prior,Wire&h,u32*d){
    const auto&s=*a.state;h.slot=a.slot;h.reset=a.reset;h.nt=s.nt;h.na=s.na;h.ctl=*a.ctl;h.live=s.live;
    h.last_b4=s.last_b4;h.last_odd=s.last_odd;h.ntracks=a.ntracks;
    if(s.nt<0||s.nt>C24||s.na<0||s.na>C24||a.ntracks<0||a.ntracks>T24)return -1;
    for(int j=0;j<s.na;++j)d[j]=s.active[j];
    if(h.ntracks)memcpy(d+s.na,a.tracks,h.ntracks*sizeof(Track));
    u32* offsets=d+s.na+h.ntracks*trackw,*payload=offsets+s.nt+1;int z=0;
    for(int j=0;j<s.nt;++j){offsets[j]=z;const Tile*old=prior&&j<prior->nt?&prior->t[j]:nullptr;
      auto m=different(s.t[j],old);emit(payload+z,s.t[j],m);z+=len(m);}
    offsets[s.nt]=z;h.nwords=int(payload-d)+z;return h.nwords;
}
inline bool accept(BatchArg&a,const Wire&h,const u32*d) {
    a.rounds=h.rounds;a.why=h.why;a.post=h.post;a.added=0;
    if(h.why==Gate::capacity)return true;
    auto&s=*a.state;
    if(h.nt<0||h.nt>C24||h.na<0||h.na>C24||h.ntracks<0||a.ntracks+h.ntracks>T24||(h.ntracks&&!a.appended)||h.nwords<h.na+h.ntracks*trackw+h.nt+1)return false;
    const u32*of=d+h.na+h.ntracks*trackw,*payload=of+h.nt+1;const int lim=h.nwords-int(payload-d);
    if(of[0]!=0||of[h.nt]!=(unsigned)lim)return false;
    for(int i=0;i<h.nt;++i){if(i>=s.nt)s.t[i]=Tile{};if(of[i]>of[i+1]||of[i+1]>(unsigned)lim||!apply(s.t[i],payload+of[i],of[i+1]-of[i]))return false;}
    for(int j=0;j<h.na;++j){if(d[j]>=(uint32_t)h.nt)return false;s.active[j]=u16(d[j]);}
    if(h.ntracks)memcpy(static_cast<void*>(a.appended),d+h.na,h.ntracks*sizeof(Track));
    a.added=h.ntracks;
    s.nt=h.nt;s.na=h.na;s.ne=s.nn=0;s.overflow=false;s.live=h.live;s.last_b4=h.last_b4;s.last_odd=h.last_odd;*a.ctl=h.ctl;
    return true;
}
}
#undef RWHD
// Callers keep their native snapshot authoritative until ALL CUDA operations
// and payload validation return. Each invocation targets independent slot IDs.
extern "C" void* r24_pool_new(int slots);
extern "C" bool r24_pool_call(void*,r24::BatchArg*,int,int);
extern "C" void r24_pool_delete(void*);

// Existing CPU worker may advance other native snapshots while this independent
// group's asynchronous device reply is outstanding. No additional CPU thread.
using R24NativeProgress=bool(*)(void*);
extern "C" bool r24_pool_assist(void*,r24::BatchArg*,int,int,R24NativeProgress,void*);
