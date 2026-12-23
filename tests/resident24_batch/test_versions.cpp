// CPU differential for the old-word versioning protocol. Evaluations are
// deliberately shuffled rather than performed in native active order. This
// is not a throughput test; the device-vs-AVX oracle remains mandatory.
#include "state24.hpp"
#ifdef GOLX_V4_WAKE
#include "wake_model.hpp"
#endif
#ifdef GOLX_V4_ORDER
#include "order_model.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
using namespace r24;constexpr int N=384;
struct Model {
    State<N> g;
    std::array<std::array<u32,32>,N> other{};
    std::array<bool,N> parity{};
    int swapped=0, cross=0;
    u32 row(int id,int y)const{return parity[id]?other[id][y]:g.t[id].row[y];}
    u32 refresh(const Tile&a,int i,int y) const{
        auto rd=[&](int d,int yy){int j=a.nbr[d];return j>=0&&g.t[j].pop?row(j,yy):0u;};
        u32 v=row(i,y);if(y<4||y>=28){int o=y<4?0:5,yy=y<4?y+24:y-24;
            if(a.dirty&(1u<<o))v=(v&~15u)|(rd(o,yy)>>24&15u);
            if(a.dirty&(2u<<o))v=(v&~Core)|(rd(o+1,yy)&Core);
            if(a.dirty&(4u<<o))v=(v&~0xf0000000u)|(rd(o+2,yy)<<24&0xf0000000u);
        }else{if(a.dirty&8)v=(v&~15u)|(rd(3,y)>>24&15u);if(a.dirty&16)v=(v&~0xf0000000u)|(rd(4,y)<<24&0xf0000000u);}
        return v;
    }
    void copy_canonical(State<N>&dst)const{dst=g;for(int j=0;j<g.nt;++j)if(parity[j])std::copy_n(other[j].begin(),32,dst.t[j].row);}
    bool wave(std::mt19937&rng){
        g.nn=g.ne=0;
#ifdef GOLX_V4_WAKE
        wake_test::wake(g);
#else
        for(int j=0;j<g.na&&!g.overflow;++j){int id=g.active[j];if(g.t[id].dirty)g.wake(id);}
#endif
        if(g.overflow)return false;
        std::array<unsigned,N> q{},flag{};std::array<Update,N> out{};
        std::iota(q.begin(),q.begin()+g.na,0);std::shuffle(q.begin(),q.begin()+g.na,rng);
        for(int idx=0;idx<g.na;++idx){
            int j=q[idx],id=g.active[j];auto&a=g.t[id];Tile tmp=a;int cnt=0;u32 any=0;
            for(int y=0;y<32;++y){u32 v=tmp.row[y]=a.dirty?refresh(a,id,y):row(id,y);cnt+=__builtin_popcount(v);any|=v;}
            bool use=a.pop||a.prev_nz||(a.dirty&&((a.dirty&0x18)?cnt>=3:(a.nz&&any)));
            bool change=false;if(use){auto z=out[j]=cpu_eval(tmp);change=z.flags&15;
                if(change){a.prev_nz=(z.flags&16)||z.pop;a.rim=z.pair_rim;
                    for(int y=0;y<24;++y){tmp.row[y+4]=(tmp.row[y+4]&~Core)|z.cur[y];a.prev[y]=z.prev[y];}}}
            flag[j]=unsigned(use)|(unsigned(change||a.dirty)<<1);
            if(flag[j]&2){u32*dst=parity[id]?a.row:other[id].data();std::copy_n(tmp.row,32,dst);}
        }
        for(int j=0;j<g.na;++j){int id=g.active[j];auto&a=g.t[id];a.dirty=a.queued=0;
            if(flag[j]&2){parity[id]=!parity[id];++swapped;}if(!(flag[j]&1)){a.active=false;continue;}
            g.eval[g.ne]=id;if(g.ne!=j)out[g.ne]=out[j];++g.ne;}
        if(g.ne&1){int k=g.ne-1;if(out[k].flags&15)g.t[g.eval[k]].prev_nz=out[k].flags&16;}
#ifdef GOLX_V4_ORDER
        if(order_test::commit(g,out.data()))return true;
#endif
        u8 acc=0;for(int j=0;j<g.ne;j+=2){int id=g.eval[j],k=j+1<g.ne?g.eval[j+1]:-1;u8 a=g.vwm(id,out[j]),b=k>=0?g.vwm(k,out[j+1]):0;
            acc|=out[j].flags;g.commit(id,out[j],a);if(g.overflow)return false;
            if(k>=0){acc|=out[j+1].flags;g.commit(k,out[j+1],b);if(g.overflow)return false;}}
        g.flags(acc);g.na=g.nn;std::copy_n(g.next,g.na,g.active);return true;
    }
};
static bool same(const State<N>&a,const State<N>&b){
    if(a.nt!=b.nt||a.na!=b.na||a.ne!=b.ne||a.live!=b.live||a.last_odd!=b.last_odd||a.last_b4!=b.last_b4)return false;
    return !std::memcmp(a.t,b.t,a.nt*sizeof(Tile))&&!std::memcmp(a.active,b.active,a.na*sizeof(u16))&&!std::memcmp(a.eval,b.eval,a.ne*sizeof(u16));
}
#ifdef GOLX_V4_ACTUAL
extern "C" int compare_wave_batch(const State<N>*in,const State<N>*expect,int n,int*cap){
    static std::mt19937 rng(5789205);static auto model=std::make_unique<Model>();static auto out=std::make_unique<State<N>>();
    int accepted=0;for(int j=0;j<n;++j){model->g=in[j];model->parity.fill(false);if(!model->wave(rng)){++*cap;continue;}
        model->copy_canonical(*out);if(!same(*out,expect[j])){std::fprintf(stderr,"real 4-gen native state diverged\n");std::abort();}++accepted;}return accepted;
}
#else
int main(){
    std::mt19937 rng(547189);auto model=std::make_unique<Model>();auto ref=std::make_unique<State<N>>(),out=std::make_unique<State<N>>();
    auto tmp=std::make_unique<Update[]>(N);unsigned ticks=0,flips=0,mixed=0;
    for(int p=0;p<140;++p){*ref={};auto&g=*ref;
        for(int t=0;t<1+p%12;++t){int x=int(rng()%8)-4,y=int(rng()%7)-3;int id=g.get(x,y);
            if(g.t[id].pop)continue;auto&a=g.t[id];u16 pop=0;
            for(int y=4;y<28;++y){u32 v=0;for(int x=4;x<28;++x)if(rng()%100<2+p%38)v|=1u<<x;a.row[y]=v;
                a.prev[y-4]=p%3?v:0;a.prev_nz|=bool(a.prev[y-4]);a.rim|=rim(v,y);pop+=__builtin_popcount(v);}
            g.set_pop(id,pop);g.mark(id,false);}
        model->g=g;model->parity.fill(false);model->swapped=0;
        for(int j=0;j<42&&g.na&&g.live;++j){bool ok=cpu_wave(g,tmp.get());if(ok!=model->wave(rng))return 1;if(!ok)break;
            model->copy_canonical(*out);if(!same(g,*out)){std::fprintf(stderr,"p%d j%d divergence\n",p,j);return 2;}++ticks;
            for(int i=0;i<g.nt;++i)for(int n:g.t[i].nbr)if(n>=0&&model->parity[i]!=model->parity[n])++mixed;}
        flips+=model->swapped;
    }std::printf("exact %u multiwave states, %u version switches, %u cross-version neighbor edges\n",ticks,flips,mixed);
}
#endif
