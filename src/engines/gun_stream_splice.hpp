#pragma once
#include "golx/core/bit_sim.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace golx::detail {
// Absolute support envelope of a finite configuration (nonempty).
struct StreamBounds {
    int64_t x0=0,y0=0,x1=0,y1=0;
    bool read(const SparseTileGrid& g) {return g.bounding_box(x0,y0,x1,y1);}
    bool separate(const StreamBounds& b)const {
        // Closed radius-one Moore neighborhoods of the source cells cannot
        // overlap when one coordinate gap is greater than two.
        return x0>b.x1+2 || b.x0>x1+2 || y0>b.y1+2 || b.y0>y1+2;
    }
    StreamBounds expanded(int k)const{return {x0-k,y0-k,x1+k,y1+k};}
    StreamBounds moved(int64_t x,int64_t y)const{return {x0+x,y0+y,x1+x,y1+y};}
};
struct StreamPhasePosition { Pattern2D pat;int64_t x=0,y=0; };

// Let X_u=F^u(C) and S_u=F^u(S), with X_P=C disjoint-union S. A caller
// supplies exact even-tick X bounds. If X_u,S_u,S_{P+u} are pairwise
// source-separated for u=0..P-1, locality of F gives
// F^{P+u}(C)=X_u | S_u, F^{2P+u}(C)=X_u | S_u | S_{P+u} (0<=u<=P).
// No asymptotic assertion is needed. Return two actual translated finite
// stream snapshots. Decline on any inconclusive geometry or rule, leaving
// the caller to simulate its original 2P and 3P worlds.
inline bool splice_stream_periods(const CompiledRule& compiled,const Pattern2D& s,
                                  int64_t ox,int64_t oy,int P,const std::vector<StreamBounds>& xeven,
                                  std::array<StreamPhasePosition,2>& out) {
    if(P<1 || P>4096 || s.cells.empty() || (compiled.spec().lut[0]!=0) ||
       xeven.size()<size_t((P+1)/2))return false;
    SparseTileGrid grid(&compiled);grid.load_pattern(s);
    // s was sorted by the fixed-core caller, but don't require ordering for
    // this selector. Exact set equality via occupancy and population.
    std::array<StreamBounds,33> phase{};
    if(!phase[0].read(grid))return false;
    const auto b0=phase[0];const uint64_t pop0=grid.population();
    int per=0;int64_t dx=0,dy=0;
    for(int j=1;j<=std::min(P,32);++j){
        grid.step();auto& b=phase[j];if(!b.read(grid))return false;
        if(grid.population()!=pop0 || b.x1-b.x0!=b0.x1-b0.x0 || b.y1-b.y0!=b0.y1-b0.y0)continue;
        const int64_t vx=b.x0-b0.x0,vy=b.y0-b0.y0;
        bool same=true;for(auto[x,y]:s.cells)if(!grid.get_cell(vx+x,vy+y)){same=false;break;}
        if(!same)continue;
        if(!vx&&!vy)return false; // A stationary stream cannot satisfy this certificate.
        per=j;dx=vx;dy=vy;break;
    }
    if(!per)return false;
    auto envelope=[&](int t){return phase[t%per].moved(ox+int64_t(t/per)*dx,oy+int64_t(t/per)*dy);};
    for(int u=0;u<P;++u) {
        // Between two ROI samples the infinite-plane support can advance
        // at most one cell per dimension in one step, since B0 is false.
        const auto c=xeven[u/2].expanded(u&1),a=envelope(u),b=envelope(P+u);
        if(!c.separate(a)||!c.separate(b)||!a.separate(b))return false;
    }
    for(int j=0;j<2;++j){
        int t=(j+1)*P, rem=t%per;auto& z=out[j];
        if(!rem){
            z.pat=s;z.x=ox+int64_t(t/per)*dx;z.y=oy+int64_t(t/per)*dy;
        }else{
            grid.clear();grid.load_pattern(s);grid.step(rem);
            int64_t x=0,y=0;z.pat=grid.to_pattern(&x,&y);
            z.x=ox+x+int64_t(t/per)*dx;z.y=oy+y+int64_t(t/per)*dy;
        }
    }
    return true;
}
}
