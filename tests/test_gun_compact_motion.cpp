#include "../src/engines/gun_compact_motion.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/common/rle.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace golx;
static std::pair<int64_t,int64_t> reference(const Pattern2D& p,const CompiledRule& r,int hi){
    SparseTileGrid g(&r);g.load_pattern(p,117,-53);auto xs=p.cells;std::sort(xs.begin(),xs.end());
    for(int t=1;t<=hi;++t){g.step();if(!g.population())return {};if(g.population()!=xs.size())continue;
        int64_t x,y;auto z=g.to_pattern(&x,&y);if(z.width!=p.width||z.height!=p.height)continue;
        std::sort(z.cells.begin(),z.cells.end());if(z.cells==xs)return{x-117,y+53};}
    return {};
}
int main(){
    std::mt19937_64 rng(903468);int checked=0,fallback=0,positive=0;
    for(const auto* name:{"B3/S23","B3/S2-i34q"}){
        CompiledRule cr(parse_rule(name));auto run=[&](const Pattern2D& p,int hi){
            int64_t dx,dy;auto ref=reference(p,cr,hi);
            if(!detail::compact_motion(p,cr,hi,dx,dy)){++fallback;return;}
            if(std::pair{dx,dy}!=ref)throw std::runtime_error("wrong compact motion");
            ++checked;positive+=bool(dx||dy);
        };
        for(int i=0;i<2100;++i){int w=1+rng()%40,h=1+rng()%38;SparseTileGrid sim(&cr);
            int n=1+rng()%32;for(int j=0;j<n;++j)sim.set_cell(rng()%w,rng()%h,true);
            auto p=sim.to_pattern();run(p,1+rng()%48);}
        // Opposite-moving LWSSs: exact unbounded input, guaranteed fallback
        // before gaining or losing a live cell outside the finite window.
        Pattern2D outward;outward.width=60;outward.height=4;
        auto wship=parse_rle("bo2bo$o4b$o3bo$4o!");
        for(auto [x,y]:wship.cells){outward.cells.emplace_back(x,y);outward.cells.emplace_back(59-x,y);}
        run(outward,48);
        for(const char* s:{"bo$2bo$3o!","bo2bo$o4b$o3bo$4o!","2o$2o!","3o!","2bo$2o$bo!"}){
            auto p=parse_rle(s);for(int i=1;i<=38;++i)run(p,i);
        }
    }
    if(!positive||!fallback||checked<4000) throw std::runtime_error("insufficient oracle coverage");
    std::cout<<"compact unbounded motion comparisons "<<checked<<" including "<<positive<<" translated, "<<fallback<<" delegated\n";
}
