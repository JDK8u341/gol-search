#pragma once
#include "state24.hpp"
#include <climits>
#if defined(__CUDACC__)
#define RCTL __host__ __device__ __forceinline__
#else
#define RCTL inline
#endif
namespace r24 {
// Layout is exactly 32 bytes. Outbound records preserve both phases,
// including the odd-plane five-by-five patch required for later reinjection.
struct Track {
    int64_t x=0,y=0; int at=0; u32 m25=0; int16_t dx=0,dy=0; u16 m9=0,pad=0;
    Track()=default;
    RCTL Track(int64_t xx,int64_t yy,int ddx,int ddy,int time,u16 mask9=0,u32 mask25=0):
        x(xx),y(yy),at(time),m25(mask25),dx(int16_t(ddx)),dy(int16_t(ddy)),m9(mask9){}
};
static_assert(sizeof(Track)==32,"compact complete tracked-glider record");
struct Control {
    int at,limit,count,ray,peel,check,force;
    int64_t hist[32];
    bool peel_enabled,allow,device_peel;
};
enum class Gate : unsigned char {run,terminal,possible_ray,possible_peel,component,capacity,tail};
RCTL bool periodic(const Control&c){
    if(c.count>=6){const int64_t p=c.hist[(c.count-1)&31];bool same=true;for(int k=2;k<=6;++k)same&=c.hist[(c.count-k)&31]==p;if(same)return true;}
    if(c.count&3)return false;
    for(int pb=2;pb<=15&&c.count>=pb+5;++pb){bool eq=true;for(int k=1;k<=4;++k)eq&=c.hist[(c.count-k)&31]==c.hist[(c.count-k-pb)&31];if(eq)return true;}return false;
}
struct Box {int64_t x0,y0,x1,y1;};
RCTL int lsb(u32 x){
#ifdef __CUDA_ARCH__
    return __ffs(x)-1;
#else
    return __builtin_ctz(x);
#endif
}
RCTL int msb(u32 x){
#ifdef __CUDA_ARCH__
    return 31-__clz(x);
#else
    return 31-__builtin_clz(x);
#endif
}
RCTL int glider_dir(unsigned m){
    switch(m){
        case 0x06b:case 0x08f:case 0x11e:case 0x15a:return 4;
        case 0x073:case 0x0a7:case 0x12e:case 0x172:return 3;
        case 0x09d:case 0x0e9:case 0x19c:case 0x1ca:return 2;
        case 0x0b5:case 0x0f1:case 0x1ac:case 0x1e2:return 1;
        default:return 0;
    }
}
template<class T> RCTL Box whole(const T&t){const int64_t x=24ll*t.x,y=24ll*t.y;return {x,y,x+23,y+23};}
template<class T> RCTL Box tight(const T&t){
    Box b=whole(t);int lo=24,hi=-1;u32 occ=0;
    for(int y=0;y<24;++y){u32 row=(t.row[y+4]>>4)&0xffffffu;if(row){if(hi<0)lo=y;hi=y;occ|=row;}}
    if(!occ)return {0,0,-1,-1};
    return {b.x0+lsb(occ),b.y0+lo,b.x0+msb(occ),b.y0+hi};
}
RCTL int64_t gap(int64_t px,int64_t py,int dx,int dy,const Box&b){
    int64_t a=dx>0?px-b.x1:b.x0-px-2, z=dy>0?py-b.y1:b.y0-py-2;
    return a>z?a:z;
}
template<class T> RCTL int possible_peel(const T&t,int& x,int&y,u32&m){
    if(t.pop!=5)return 0;
    Box b=tight(t);const int64_t bx=24ll*t.x,by=24ll*t.y;
    x=int(b.x0-bx);y=int(b.y0-by);
    if(b.x1-b.x0!=2||b.y1-b.y0!=2||x<1||x>20||y<1||y>20)return 0;
    m=0;for(int i=0;i<3;++i)m|=((t.row[y+4+i]>>(4+x))&7u)<<(3*i);
    return glider_dir(m);
}
// Classify only when no native edit has yet been committed at this time.
// Original peel boxes are based on the first M9 candidate (including one
// rejected by a later test). All subsequent tests share that first boundary.
template<class G> RCTL bool peel_candidate(const G&g,int id,const Track*tracks,int n,int at,int&first,Box&edge,Track*record){
        const auto&t=g.t[id];
        int x=0,y=0;u32 m=0;int d=possible_peel(t,x,y,m);if(!d)return false;
        if(first<0){first=id;edge={INT64_MAX,INT64_MAX,INT64_MIN,INT64_MIN};
            for(int j=0;j<g.nt;++j){const auto&o=g.t[j];if(j==id||!o.pop)continue;
                if(o.x<edge.x0)edge.x0=o.x;if(o.y<edge.y0)edge.y0=o.y;
                if(o.x>edge.x1)edge.x1=o.x;if(o.y>edge.y1)edge.y1=o.y;}}
        const int dx=(d==1||d==3)?1:-1,dy=(d==1||d==2)?1:-1;
        const int64_t gx=24ll*t.x+x,gy=24ll*t.y+y;
        bool pass=true;
        if(t.nz){u32 mask=31u<<(x+3);
            for(int yy=0;yy<24;++yy){u32 row=t.prev[yy]&Core;
                if(row&&(yy<y-1||yy>y+3||(row&~mask))){pass=false;break;}}}
        if(!pass)return false;
        for(int j=0;j<g.nt&&pass;++j){const auto&o=g.t[j];if(j==id||!o.pop)continue;
            Box b=whole(o);
            if(gap(gx,gy,dx,dy,b)>=8)continue;
            // Edge coordinates are in tile units, not cell units. Avoid
            // adding ±1 to an empty sentinel in the single-tile case.
            if(!(j!=first&&edge.x0<=edge.x1&&o.x>edge.x0+1&&o.x<edge.x1-1&&o.y>edge.y0+1&&o.y<edge.y1-1)){
                b=tight(o);if(b.x1<b.x0)continue;
            }
            if(gap(gx,gy,dx,dy,b)<8)pass=false;
        }
        if(!pass)return false;
        for(int j=0;j<n&&pass;++j){const auto&p=tracks[j];int64_t k=(int64_t(at)-p.at)>>2;
            int64_t xx=gx-p.x-k*p.dx,yy=gy-p.y-k*p.dy;
            if(xx>-8&&xx<8&&yy>-8&&yy<8){pass=false;break;}
            int rx=dx-p.dx,ry=dy-p.dy;
            if((rx||ry)&&!((rx>0&&xx>5)||(rx<0&&xx<-5)||(ry>0&&yy>5)||(ry<0&&yy<-5)))pass=false;
        }
        if(!pass)return false;
        if(record){u32 odd=0;for(int ry=0;ry<5;++ry)odd|=((t.prev[y-1+ry]>>(x+3))&31u)<<(5*ry);
            *record=Track(gx,gy,dx,dy,at,u16(m),odd);}
        return true;
}
template<class G> RCTL bool actual_peel(const G&g,const Track*tracks,int n,int at,bool&nonempty){
    int first=-1;Box edge{};
    for(int ai=0;ai<g.na;++ai){int id=g.active[ai];nonempty|=g.t[id].pop!=0;
        if(peel_candidate(g,id,tracks,n,at,first,edge,nullptr))return true;}
    return false;
}
// A scheduled peel is an exact discrete event, not merely a test that a tile
// resembles a glider. Only consume the event when we can finish this entire
// native post-wave branch without a subsequent component/terminal handoff at
// the same tick. Otherwise the native owner resumes BEFORE any mutation.
template<class G,class Erase> RCTL bool device_peel(G&g,Control&c,Track*tracks,int&n,int cap,Erase&erase){
    if(!c.device_peel || c.at>=c.force || (c.at>=c.check&&periodic(c)))return false;
    bool anchor=false;int upper=0;
    for(int j=0;j<g.na;++j){const int pop=g.t[g.active[j]].pop;upper+=pop==5;anchor|=pop!=0&&pop!=5;}
    if(!anchor || n+upper>cap)return false;
    const int start=n;int first=-1;Box frozen{};
    for(int ai=0;ai<g.na;){const int id=g.active[ai];Track add{};
        if(!peel_candidate(g,id,tracks,n,c.at,first,frozen,&add)){++ai;continue;}
        tracks[n++]=add;erase(g,ai,id); // swap-with-last: reprocess ai, keep frozen edge.
    }
    if(n==start)return false;
    c.ray=0;c.peel=c.at+32;return true;
}
// Independent host implementation used by differential and wire fault tests.
template<int N> struct NativeErase {
    RCTL void operator()(State<N>&g,int ai,int id)const{
        auto&t=g.t[id];g.set_pop(id,0);t.active=t.queued=t.prev_nz=false;t.rim=0;t.dirty=255;
        for(int i=0;i<32;++i)t.row[i]=0;for(int i=0;i<24;++i)t.prev[i]=0;
        for(int d=0;d<8;++d){int v=t.nbr[d];if(v>=0)g.t[v].dirty|=u8(1u<<(7-d));}
        g.active[ai]=g.active[--g.na];
    }
};
template<class G> RCTL Gate pre(const G&g,const Control&c){
    if(g.overflow)return Gate::capacity;
    if(g.na==0||g.live==0||c.at>=c.limit)return Gate::terminal;
    if(c.limit-c.at<4)return Gate::tail;return Gate::run;
}
// Called after a confirmed exact wave, including native pop_hist append. Use
// temporaries for skipped timers: on a pause the CPU resumes *at the beginning*
// of its original post-wave control block, with all uncompromised original timers.
template<class G> RCTL Gate post(const G&g,Control&c,const Track*tracks,int numtracks){
    if(g.overflow)return Gate::capacity;
    if(c.at>=c.limit)return Gate::terminal;
    int ray=c.ray, peel=c.peel;
    if(numtracks&&!c.allow&&c.at>=c.ray){
        int64_t x0=INT64_MAX,y0=INT64_MAX,x1=INT64_MIN,y1=INT64_MIN;
        for(int j=0;j<g.na;++j){const auto&t=g.t[g.active[j]];if(!t.pop)continue;
            int64_t x=24ll*t.x,y=24ll*t.y;if(x<x0)x0=x;if(y<y0)y0=y;if(x+23>x1)x1=x+23;if(y+23>y1)y1=y+23;}
        int budget=1000000;
        if(x1>=x0)for(int j=0;j<numtracks;++j){
            const auto&p=tracks[j];int64_t k=(int64_t(c.at)-p.at)>>2;
            const int64_t px=p.x+k*p.dx,py=p.y+k*p.dy;
            const int64_t gx=p.dx>0?px-x1:x0-(px+2),gy=p.dy>0?py-y1:y0-(py+2);
            if(gx<8&&gy<8){
                // Coarse result ambiguous: replay the original *per-active-tile*
                // full box then tight bounding box, not individual occupied cells.
                for(int ai=0;ai<g.na;++ai){const auto&t=g.t[g.active[ai]];if(!t.pop)continue;
                    if(gap(px,py,p.dx,p.dy,whole(t))>=8)continue;
                    const Box b=tight(t);if(b.x1>=b.x0&&gap(px,py,p.dx,p.dy,b)<8)return Gate::possible_ray;
                }
                budget=0;continue;
            }
            const int64_t dist=gx>gy?gx:gy;
            const int64_t sg=dist>8?((dist-6)/5)*4:0;if(sg<budget)budget=int(sg);
        }
        ray=c.at+budget;
    }
    if(!g.na||!g.live)return Gate::terminal;
    if(c.peel_enabled&&c.at>=c.peel){
        bool nonempty=false;
        if(actual_peel(g,tracks,numtracks,c.at,nonempty))return Gate::possible_peel;
        if(!nonempty)return Gate::terminal;
        peel=c.at+32;
    }
    if(c.at>=c.force||(c.at>=c.check&&periodic(c))) return Gate::component;
    c.ray=ray;c.peel=peel;return Gate::run;
}
} // namespace r24
#undef RCTL
