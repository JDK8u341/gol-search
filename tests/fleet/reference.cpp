#include "../../src/cuda/orbit_fleet64.hpp"
#include "golx/rules/rule_compiler.hpp"
#include <iostream>
#include <bit>
#include <stdexcept>
#include "golx/common/hashsoup.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"

#include <unordered_set>
#include <array>
#include <cstring>
#include <cstdio>
#include <string>
using namespace golx;

struct A{int x,y,j;};
int main(int argc,char**argv){int n=argc>1?atoi(argv[1]):50000;
std::string prefix=argc>2?argv[2]:"gpubench_tlife_",rule=argc>3?argv[3]:"B3/S2-i34q";
CompiledRule cr(parse_rule(rule));std::vector<std::string> shipcodes;
auto ships=cuda::build_gpu_ship_peel_table(cr,&shipcodes);std::string codes[8];
auto ash=cuda::build_gpu_ash_strip_plan(cr.spec(),cr,codes);
auto tab=cuda::detail::make_fleet(cuda::build_gpu_rule_plan(cr),&ships,ash.enable_mask);
const auto bad=[](const char* why){throw std::runtime_error(why);};
int total=0,cert=0;
for(int s=0;s<n;++s){auto seed=hashsoup(prefix+std::to_string(s),"C1");alignas(64) uint64_t c[64]{},p[64],q[64];for(int i=0;i<seed.height;++i)c[(64-seed.height)/2+i]=seed.rows[i]<<((64-seed.width)/2);bool border=false,eq=false;int gen=0;
for(;gen<256;){cr.step_64x64(c,p);cr.step_64x64(p,q);gen+=2;uint64_t all=q[0]|p[0]|q[1]|p[1]|q[62]|p[62]|q[63]|p[63];uint64_t col=0;for(int i=0;i<64;++i)col|=q[i]|p[i];border=all||(col&0xc000000000000003ull);eq=!memcmp(c,q,sizeof c);memcpy(c,q,sizeof c);if(eq||border)break;}
if(eq&&!border)continue;++total;
int pop=0,covered=0;for(auto a:c)pop+=std::popcount(a);if(!pop||pop>64)continue;
std::vector<A> actions;auto row=[&](int y)->uint64_t{return y>=0&&y<64?c[y]:0;};
for(int y=0;y<64;++y){
 const uint64_t r=c[y];uint64_t cand=r&~(r<<1)&~(r<<2)&~cuda::detail::fleet_widen(row(y-1)|row(y-2));
 while(cand){int x=std::countr_zero(cand);cand&=cand-1;
 int i=tab.index.match([&](int j){return cuda::detail::fleet_window(row(y+j-2),x);});
 if(i>=0){x-=tab.index.anchor[i];if(x<0)bad("anchor outside board");
 actions.push_back({x,y,i});covered+=tab.items[i].pop;}}
}
if(covered>pop)bad("double-covered component");
if(covered!=pop||actions.size()>32)continue;
bool safe=true;
for(size_t i=0;i<actions.size();++i)for(size_t j=0;j<i;++j){
 auto a=actions[i],b=actions[j];safe&=cuda::detail::fleet_separate(tab.items[a.j],a.x,a.y,tab.items[b.j],b.x,b.y);}
if(!safe)continue;++cert;std::cout<<s;
for(auto a:actions){int cat=tab.items[a.j].category;const std::string&code=cat<8?codes[cat]:shipcodes.at(cat-8);std::cout<<" "<<code;}
std::cout<<"\n";
}
std::cerr<<"eligible Stage-A promotions "<<total<<"; certified "<<cert<<"; LUT-verified catalogue items "<<int(tab.count)<<"\n";
}
