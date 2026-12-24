#pragma once
#include "golx/core/bit_sim.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <cstdint>
#include <bit>
#include <vector>
namespace golx::detail {
// Prove a finite spacetime factorization of the full world at a checkpoint.
// Each factor is an exactly periodic (possibly translating) component. All
// eight-neighbor radius-one neighborhoods of distinct factors are proved
// disjoint at every source step of a proposed jump.
struct FlightPhase {
    uint64_t bits=0;
    int8_t x=0,y=0,w=0,h=0,pop=0;
};
struct FlightOrbit {
    std::array<FlightPhase,4> phase{};
    int8_t period=0,dx=0,dy=0;
};
inline FlightOrbit find_flight_orbit(uint64_t shape) {
    FlightOrbit o;
    if(!shape)return o;
    uint16_t r[2][18]{};
    // 4 generations of padding on every side. Even an outermost live
    // cell after the fourth step is exact; no further step ever reads it.
    for(int y=0;y<8;y++)r[0][y+5]=uint16_t((shape>>(8*y))&255u)<<4;
    for(int t=0;t<=4;t++){
        auto* cur=r[t&1];uint16_t all=0;int y0=16,y1=-1;
        for(int y=0;y<16;y++)if(cur[1+y]){all|=cur[1+y];y0=std::min(y0,y);y1=y;}
        if(!all)return {};
        int x0=std::countr_zero(all),x1=15-std::countl_zero(all);
        if(x1-x0>=8||y1-y0>=8)return {};
        uint64_t bits=0;
        for(int y=y0;y<=y1;y++)bits|=uint64_t(cur[y+1]>>x0)<<(8*(y-y0));
        if(t>0&&bits==shape){
            o.period=int8_t(t);o.dx=int8_t(x0-4);o.dy=int8_t(y0-4);return o;
        }
        if(t==4)break;
        o.phase[t]={bits,int8_t(x0-4),int8_t(y0-4),int8_t(x1-x0+1),int8_t(y1-y0+1),int8_t(std::popcount(bits))};
        auto* dst=r[(t+1)&1];
        for(int y=1;y<=16;y++){
            uint16_t a=cur[y-1],b=cur[y],c=cur[y+1];
            auto h=[](uint16_t v){return uint16_t(v^(v<<1)^(v>>1));};
            auto k=[](uint16_t v){return uint16_t((v&(v<<1))|((v>>1)&(v^(v<<1))));};
            auto ah=h(a),bh=h(b),ch=h(c),ak=k(a),bk=k(b),ck=k(c);
            uint16_t b0=ah^bh^ch,b1=(ah&bh)|(ch&(ah^bh)),b2=ak^bk^ck,b4=(ak&bk)|(ck&(ak^bk));
            dst[y]=(b0&(b1^b2)&~b4)|(~b0&b&((b1&b2&~b4)|(~b1&~b2&b4)));
        }
    }
    return {};
}
struct FlightCache {
    struct Entry{uint64_t bits=0; FlightOrbit orbit;};
    std::vector<Entry> slots;
    FlightCache():slots(4096){}
    const FlightOrbit& operator()(uint64_t bits) {
        uint64_t h=bits^(bits>>31);h*=0x9e3779b97f4a7c15ULL;
        auto& e=slots[h>>52];
        if(e.bits!=bits){e.bits=bits;e.orbit=find_flight_orbit(bits);}
        return e.orbit;
    }
    static uint64_t shape(const Pattern2D& p){
        if(p.width>8||p.height>8||p.cells.empty())return 0;
        uint64_t key=0;
        for(auto[x,y]:p.cells)key|=1ULL<<(8*y+x);
        return key;
    }
};
class FlightPlan {
    struct Obj {int64_t x,y;FlightOrbit o;};
    std::vector<Obj> obs;
    std::vector<Obj> movers;
    bool complete=false;
    struct Box {int64_t x0,y0,x1,y1;};
    std::vector<Box> boxes;
    static Box bbox(const Obj& z,int t){
        int q=t/z.o.period;auto& f=z.o.phase[t%z.o.period];
        int64_t x=z.x+int64_t(q)*z.o.dx+f.x,y=z.y+int64_t(q)*z.o.dy+f.y;
        return {x,y,x+f.w-1,y+f.h-1};
    }
    static bool disjoint(Box a,Box b){
        return a.x1+2<b.x0||b.x1+2<a.x0||a.y1+2<b.y0||b.y1+2<a.y0;
    }
    static Box path(const Obj& z,int horizon){
        Box out=bbox(z,0);
        for(int ph=0;ph<z.o.period&&ph<horizon;ph++){
            int last=ph+((horizon-1-ph)/z.o.period)*z.o.period;
            Box a=bbox(z,ph),b=bbox(z,last);
            out.x0=std::min({out.x0,a.x0,b.x0});out.y0=std::min({out.y0,a.y0,b.y0});
            out.x1=std::max({out.x1,a.x1,b.x1});out.y1=std::max({out.y1,a.y1,b.y1});
        }
        return out;
    }
    // Near misses with interleaved boxes: prove actual distance >2 by
    // testing relative placements at each cycle. If at fixed phases the
    // relative displacement is constant, one complete common period suffices.
    static bool separated(const Obj& a,const Obj& b,int horizon){
        int period=a.o.period*b.o.period; // common multiple, not necessarily smallest
        int n=horizon;
        if(a.o.dx*b.o.period==b.o.dx*a.o.period && a.o.dy*b.o.period==b.o.dy*a.o.period)n=std::min(n,period);
        if(n>96)return false; // decline expensive/uncertain geometry, never guess
        for(int t=0;t<n;t++){
            Box aa=bbox(a,t),bb=bbox(b,t);
            if(disjoint(aa,bb))continue;
            auto bitsa=a.o.phase[t%a.o.period].bits, bitsb=b.o.phase[t%b.o.period].bits;
            for(uint64_t v=bitsa;v;v&=v-1) {
                int ac=std::countr_zero(v);auto x=aa.x0+(ac&7),y=aa.y0+(ac>>3);
                int x0=int(std::max<int64_t>(0,x-bb.x0-2)),x1=int(std::min<int64_t>(7,x-bb.x0+2));
                int y0=int(std::max<int64_t>(0,y-bb.y0-2)),y1=int(std::min<int64_t>(7,y-bb.y0+2));
                if(x0>x1||y0>y1)continue;
                uint64_t mask=((1u<<(x1-x0+1))-1u)<<x0;
                for(int r=y0;r<=y1;r++)if((bitsb>>(8*r))&mask)return false;
            }
        }
        return true;
    }
    std::array<uint64_t,12> phase_pop{};
public:
    void load(const std::vector<MooreComponent>& cs,FlightCache& cache) {
        obs.clear();movers.clear();complete=false;
        if(cs.empty()||cs.size()>128)return;
        complete=true;
        for(const auto& c:cs) {
            auto bits=FlightCache::shape(c.pattern);
            if(!bits){complete=false;continue;}
            const auto& orb=cache(bits);if(!orb.period){complete=false;continue;}
            obs.push_back({c.min_x,c.min_y,orb});
            if(orb.dx||orb.dy)movers.push_back(obs.back());
        }
    }
    bool prove(int horizon) {
        if(!complete||obs.empty()||horizon<1)return false;
        boxes.clear();for(auto& z:obs)boxes.push_back(path(z,horizon));
        for(size_t i=0;i<obs.size();i++)for(size_t j=0;j<i;j++)if(!disjoint(boxes[i],boxes[j])&&!separated(obs[i],obs[j],horizon))return false;
        phase_pop={};
        for(const auto& z:obs)for(int i=0;i<12;i++)phase_pop[i]+=z.o.phase[i%z.o.period].pop;
        return true;
    }
    uint64_t population(int t)const{return phase_pop[t%12];}
    void store(SparseTileGrid& dst,int t) {
        dst.clear();
        for(auto& a:obs){auto bb=bbox(a,t);auto v=a.o.phase[t%a.o.period].bits;
            for(;v;v&=v-1){int b=std::countr_zero(v);dst.set_cell(bb.x0+(b&7),bb.y0+(b>>3),true);}
        }
        reset();
    }
    void reset(){movers.clear();obs.clear();complete=false;}
    static void paint(SparseTileGrid& grid,const Obj& z,int t,bool on) {
        Box b=bbox(z,t);uint64_t bits=z.o.phase[t%z.o.period].bits;
        while(bits){int i=std::countr_zero(bits);bits&=bits-1;grid.set_cell(b.x0+(i&7),b.y0+(i>>3),on);}
    }
    static bool occupied(const SparseTileGrid& grid,Box b) {
        int phase=int(grid.generation()&1);
        const auto& ts=grid.tiles();
        for(int64_t ty=b.y0>>5;ty<=b.y1>>5;ty++)for(int64_t tx=b.x0>>5;tx<=b.x1>>5;tx++){
            auto i=grid.find_tile_index(int32_t(tx),int32_t(ty));
            if(i<0||!ts[i].phase_pop[phase])continue;
            int x0=int(std::max<int64_t>(0,b.x0-32*tx)),x1=int(std::min<int64_t>(31,b.x1-32*tx));
            int y0=int(std::max<int64_t>(0,b.y0-32*ty)),y1=int(std::min<int64_t>(31,b.y1-32*ty));
            uint32_t mask=(~0u<<x0)&(~0u>>(31-x1));const uint32_t* r=ts[i].phase_rows[phase];
            for(int y=y0;y<=y1;y++)if(r[y]&mask)return true;
        }
        return false;
    }
    // Return native-only work to the caller when no positive certificate is possible.
    // If some sources are independent for the entire interval, evolve those
    // analytically alongside the unchanged native residual. Cone checks use
    // the native state on entry to each subinterval; a reintroduced source can
    // now interact and must itself be included in all subsequent cone tests.
    template<class Observe>
    bool advance_mixed(SparseTileGrid& sim,int n,Observe observe) {
        if(movers.empty()||n<8){reset();return true;}
        auto& a=movers;
        // Pairwise possible contacts are left in the native residual from t=0.
        std::vector<uint8_t> retain(a.size());
        boxes.clear();for(auto& z:a)boxes.push_back(path(z,n));
        for(size_t i=0;i<a.size();i++)for(size_t j=0;j<i;j++)
            if(!disjoint(boxes[i],boxes[j])&&!separated(a[i],a[j],n))retain[i]=retain[j]=1;
        size_t m=0;for(size_t i=0;i<a.size();i++)if(!retain[i])a[m++]=a[i];a.resize(m);
        if(a.empty()){reset();return true;}
        for(const auto& z:a)paint(sim,z,0,false);
        for(int t=0;t<n&&!a.empty();) {
            const int h=std::min(12,n-t);
            // For i in [0,h), all nonanalytical source cells are inside the
            // current residual's Chebyshev-i dilation (rule has B0=0).
            // The larger box below also excludes two cells of Moore separation.
            bool again;
            do{
                again=false;
                for(size_t i=0;i<a.size();) {
                    Box b=bbox(a[i],t);
                    for(int j=1;j<h;j++){Box q=bbox(a[i],t+j);
                        b.x0=std::min(b.x0,q.x0);b.y0=std::min(b.y0,q.y0);
                        b.x1=std::max(b.x1,q.x1);b.y1=std::max(b.y1,q.y1);}
                    const int pad=h+1;b.x0-=pad;b.y0-=pad;b.x1+=pad;b.y1+=pad;
                    if(occupied(sim,b)){
                        paint(sim,a[i],t,true);a[i]=a.back();a.pop_back();again=true;
                    }else ++i;
                }
            }while(again&&!a.empty());
            if(a.empty())break; // caller continues exact ordinary native world
            std::array<uint64_t,12> extra{};
            for(auto& z:a)for(int j=0;j<h;j++)extra[j]+=z.o.phase[(t+j+1)%z.o.period].pop;
            for(int j=0;j<h;j++){sim.step();if(!observe(sim.population()+extra[j])){reset();return false;}}
            t+=h;
            if(t==n)for(const auto& z:a)paint(sim,z,t,true);
        }
        reset();return true;
    }
};
}
