#include "gun-early-active.cpp"
#include <iostream>
#include <random>
using namespace golx;
int main() {
  std::mt19937 rng(74188); uint64_t checked=0,patterns=0;
  for(auto r : {"B3/S23","B3/S2-i34q","B2e3-jnqr8/S234cijrty"}){
    auto rule=parse_rule(r);CompiledRule compiled(rule);
    for(int trial=0;trial<300;trial++){
      Pattern2D p;p.width=8+rng()%72;p.height=8+rng()%65;
      for(int y=0;y<p.height;y++)for(int x=0;x<p.width;x++)
        if(rng()%(3+trial%37)==0 || (x==0&&y==0)||(x==p.width-1&&y==p.height-1)) p.cells.emplace_back(x,y);
      int period=1+rng()%96;
      auto comps=extract_moore_components(p);
      Radius2Activity full(p,compiled,period),early(p,compiled,period,&comps);
      for(const auto& mc:comps) {
        bool a=false,b=false;
        for(auto [x,y]:mc.pattern.cells) {
          a|=full.touches(mc.min_x+x,mc.min_y+y);
          b|=early.touches(mc.min_x+x,mc.min_y+y);
        }
        if(a!=b)return 1; checked++;
      }
      patterns++;
    }
  }
  // Deliberate separated stable block and oscillator; all-active and inert paths.
  auto rule=parse_rule("B3/S23");CompiledRule compiled(rule);
  for(int stable=0;stable<=1;++stable){
    Pattern2D p;p.width=42;p.height=42;
    p.cells={{2,2},{3,2},{4,2},{35,35},{36,35},{37,35}};
    if(stable){p.cells.emplace_back(35,36);p.cells.emplace_back(36,36);p.cells.erase(p.cells.begin()+5);}
    auto comps=extract_moore_components(p);
    Radius2Activity full(p,compiled,120),early(p,compiled,120,&comps);
    for(const auto& mc:comps) {
      bool a=false,b=false;
      for(auto [x,y]:mc.pattern.cells){a|=full.touches(mc.min_x+x,mc.min_y+y);b|=early.touches(mc.min_x+x,mc.min_y+y);}
      if(a!=b)return 2;checked++;
    }
  }
  std::cout<<patterns<<" random patterns, "<<checked<<" component witnesses matched\n";
}
