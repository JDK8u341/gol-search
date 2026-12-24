// General coordinate-list and deferred compact-phase routes must agree,
// including cases where short-cycle simulation falls back to the sparse grid.
#include "golx/common/rle.hpp"
#include "golx/core/apgcode.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
using namespace golx;
int main() {
    const auto life=parse_rule("B3/S23"), other=parse_rule("B3/S2-i34q");
    const CompiledRule lr(life), tr(other);
    std::mt19937 rng(463472);
    unsigned nphase=0,ncycles=0;
    for(int i=0;i<1400;++i) {
        Pattern2D p; const int w=1+rng()%85,h=1+rng()%79,scale=2+rng()%37;
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(rng()%scale==0)p.cells.emplace_back(x-40,y-38);
        RuleSymmetry sym=life.sym;
        if(i%3==0) sym={};
        if(i%3==1){sym={};sym.rot180=true;}
        if(encode_wechsler(p,sym)!=encode_deferred_wechsler(p,sym)) return 1;
        ++nphase;
    }
    for (const auto* r : {&lr,&tr}) {
        for (const char* s : {"2o$2o!","3o!","bo$2bo$3o!","bo$2o!","o!","!",
                                "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o!",
                                "2o59b2o$2o59b2o!","2o66b2o$2o66b2o!",
                                "64o4b2o$70b2o!"}) {
            Pattern2D p=parse_rle(s);
            for(int t=0;t<8;++t) {
                for(auto& [x,y]:p.cells){std::swap(x,y); x=-x+27; if(t==3)y=-y;}
                // Fresh caches force each layout to actually perform encoding.
                FastAshCache a(16),b(16);
                const auto actual=a.get_or_encode(p,r->spec(),r,96);
                const auto other=b.get_or_encode_deferred(p,r->spec(),*r,96);
                if(actual!=other){std::fprintf(stderr,"%s vs %s\n",actual.c_str(),other.c_str());return 2;}
                ++ncycles;
            }
        }
    }
    std::printf("%u phase encodings, %u fresh-cache complete ash encodings agree\n",nphase,ncycles);
}
