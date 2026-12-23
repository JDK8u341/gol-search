#pragma once
#include "shape_match.hpp"
#include <algorithm>
#include <cstdint>

namespace golx::cuda::detail {
#ifdef __CUDACC__
#define FLEET_HD __host__ __device__ __forceinline__
#else
#define FLEET_HD inline
#endif

// Scaled extrema of (bbox(t) - v*t) over one certified, radius-two connected
// cycle. All 64^2 input coordinates and denominators <= 12 fit signed int.
struct FleetOrbit {
    int16_t xl, yl, xh, yh;
    int8_t dx, dy; uint8_t p, pop, category;
};
struct FleetTable {
    static constexpr int cap=GpuShipPeelTable::kMaxEntries+AshTable::count;
    ShapeIndex<cap,6> index{};
    FleetOrbit items[cap]{};
    uint8_t count=0;
};
FLEET_HD bool fleet_separate(const FleetOrbit& a, int ax, int ay,
                             const FleetOrbit& b, int bx, int by) {
    const int pp=a.p*b.p, rx=a.dx*b.p-b.dx*a.p, ry=a.dy*b.p-b.dy*a.p;
    return (rx>=0 && (ax-bx-2)*pp+a.xl*b.p-b.xh*a.p>0) ||
           (rx<=0 && (bx-ax-2)*pp+b.xl*a.p-a.xh*b.p>0) ||
           (ry>=0 && (ay-by-2)*pp+a.yl*b.p-b.yh*a.p>0) ||
           (ry<=0 && (by-ay-2)*pp+b.yl*a.p-a.yh*b.p>0);
}
FLEET_HD uint64_t fleet_widen(uint64_t v){return v|(v<<1)|(v>>1)|(v<<2)|(v>>2);}
FLEET_HD unsigned fleet_window(uint64_t v,int sx) {
    return unsigned(sx<7 ? v<<(7-sx) : v>>(sx-7))&65535u;
}
inline bool fleet_connected(uint64_t c) {
    if(!c)return false;
    const uint64_t R=0x7f7f7f7f7f7f7f7full,L=0xfefefefefefefefeull;
    uint64_t s=c&(-c), old;
    do {
        old=s;uint64_t h=s|((s&R)<<1)|((s&L)>>1);h|=((h&R)<<1)|((h&L)>>1);
        s=c&(h|(h<<8)|(h>>8)|(h<<16)|(h>>16));
    } while(s!=old);
    return s==c;
}

// Verify the full input LUT on every phase. No nominal rule or APG name is
// trusted for geometric independence. Every scalar update includes the whole one-cell halo of
// its current bounding box. Anything larger than 8x8 falls back.
inline bool fleet_orbit(const GpuRulePlan& rule,uint64_t start,int expect_p,
                         int edx,int edy,FleetOrbit& o) {
    if(!start || !fleet_connected(start) || (rule.lut_words[0]&1u)) return false;
    int sx=0,sy=0; uint64_t bits=start;
    int x0[12],y0[12],x1[12],y1[12];
    auto pop=[](uint64_t x){int n=0;while(x){x&=x-1;++n;}return n;};o.pop=uint8_t(pop(start));
    // Work in a freshly normalized <=8 shape for each literal scalar update.
    for(int t=0;t<expect_p;++t) {
        int w=0,h=0;
        for(int y=0;y<8;++y){unsigned u=unsigned(bits>>(8*y))&255u;if(u)h=y+1;
            for(int x=w;x<8;++x)if(u>>x&1)w=x+1;}
        x0[t]=sx;y0[t]=sy;x1[t]=sx+w-1;y1[t]=sy+h-1;
        int nx=9,ny=9,mx=-3,my=-3;uint16_t dst[10]{},r[10]{};
        for(int y=0;y<h;++y)r[1+y]=uint16_t((bits>>(8*y)&255u)<<1);
        for(int y=0;y<h+2;++y)for(int x=0;x<w+2;++x){
            unsigned m=0;
            // LUT bit order: SE,S,SW,E,W,NE,N,NW,C.
            const auto val=[&](int i,int j)->unsigned{return i<0||j<0||j>=10?0u:(r[j]>>i)&1u;};
            m=val(x+1,y+1)|(val(x,y+1)<<1)|(val(x-1,y+1)<<2)|
              (val(x+1,y)<<3)|(val(x-1,y)<<4)|(val(x+1,y-1)<<5)|
              (val(x,y-1)<<6)|(val(x-1,y-1)<<7)|(val(x,y)<<8);
            if((rule.lut_words[m>>5]>>(m&31))&1u){
                dst[y]|=uint16_t(1u<<x);nx=std::min(nx,x);ny=std::min(ny,y);
                mx=std::max(mx,x);my=std::max(my,y);
            }
        }
        if(mx<nx || mx-nx>=8 || my-ny>=8)return false;
        bits=0;for(int y=ny;y<=my;++y)bits|=uint64_t(dst[y]>>nx)<<(8*(y-ny));
        sx+=nx-1;sy+=ny-1;
        if(!fleet_connected(bits))return false;
        if(bits==start) {
            const int period=t+1;
            if((edx||edy) && period!=expect_p)return false;
            if(sx!=edx || sy!=edy)return false;
            o.p=uint8_t(period);o.dx=int8_t(sx);o.dy=int8_t(sy);
            o.xl=o.yl=32767;o.xh=o.yh=-32767;
            for(int k=0;k<period;++k){
                o.xl=std::min(o.xl,int16_t(period*x0[k]-k*sx));
                o.yl=std::min(o.yl,int16_t(period*y0[k]-k*sy));
                o.xh=std::max(o.xh,int16_t(period*x1[k]-k*sx));
                o.yh=std::max(o.yh,int16_t(period*y1[k]-k*sy));
            }
            return true;
        }
    }
    return false;
}
inline FleetTable make_fleet(const GpuRulePlan& rule,const GpuShipPeelTable* ships,
                             uint32_t ash_mask) {
    FleetTable out{};uint64_t keys[FleetTable::cap]{};
    auto add=[&](uint64_t b,int p,int dx,int dy,unsigned cat) {
        if(!b || !(b&255u) || p<1 || p>12 || (b>>48))return;
        unsigned width=0;for(int y=0;y<6;++y)width|=unsigned(b>>(8*y))&255u;
        if(!(width&1u)||width>63u)return;
        for(unsigned i=0;i<out.count;++i)if(keys[i]==b)return;
        FleetOrbit o{};o.category=uint8_t(cat);
        if(!fleet_orbit(rule,b,p,dx,dy,o))return;
        const unsigned id=out.count++,anchor=[](uint64_t v){unsigned x=0;while(!(v&(1ull<<x)))++x;return x;}(b);
        keys[id]=b;out.items[id]=o;uint32_t rows[10]{};
        for(int y=0;y<6;++y)rows[y+2]=unsigned(b>>(8*y)&255u)<<(7-anchor);
        out.index.add(id,anchor,rows);
    };
    constexpr auto ash=make_ash_table();
    for(auto e:ash.patterns)if((ash_mask>>e.id)&1u){
        uint64_t b=0;for(int j=0;j<4;++j)b|=uint64_t((e.bits>>(4*j))&15u)<<(8*j);
        add(b,2,0,0,e.id);
    }
    if(ships&&ships->num_entries<=GpuShipPeelTable::kMaxEntries)
        for(unsigned i=0;i<ships->num_entries;++i){const auto& e=ships->entries[i];
            if(e.ship_class<ships->num_classes&&e.ship_class<GpuShipPeelTable::kMaxClasses)
                add(e.bb,e.period,e.dx,e.dy,GpuAshStripPlan::kNumShapes+e.ship_class);
        }
    return out;
}
#undef FLEET_HD
} // namespace golx::cuda::detail
