#include "../src/engines/gun_stream_splice.hpp"
#include "golx/common/rle.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace golx;
using namespace golx::detail;
static void check(bool a){if(!a)std::abort();}
static void same(const SparseTileGrid& a,const SparseTileGrid& b){
  int64_t x=0,y=0,u=0,v=0;auto p=a.to_pattern(&x,&y),q=b.to_pattern(&u,&v);check(x==u&&y==v&&p.cells==q.cells);
}
static void add(SparseTileGrid& grid,const Pattern2D& p,int64_t x,int64_t y){for(auto[u,v]:p.cells)grid.set_cell(x+u,y+v,true);}
static void merge(SparseTileGrid& dst,const SparseTileGrid& input){
 int64_t x=0,y=0;auto p=input.to_pattern(&x,&y);add(dst,p,x,y);
}
int main(){
 std::mt19937_64 rng(201231);int n=0,cert=0,decline=0;
 for(auto name:{"B3/S23","B3/S2-i34q"}){
  auto rule=parse_rule(name);CompiledRule cr(rule);auto cat=cuda::build_gpu_ship_peel_table(cr);check(cat.num_entries>0);
  for(int i=0;i<420;i++){
   auto&e=cat.entries[rng()%cat.num_entries];
   Pattern2D s;s.width=e.w;s.height=e.h;
   for(int j=0;j<64;j++)if((e.bb>>j)&1)s.cells.emplace_back(j&7,j>>3);
   if(i%7==0){auto orig=s.cells;for(auto[x,y]:orig)s.cells.emplace_back(x+8,y+9);s.width+=8;s.height+=9;}
   if(i%11==0)s=parse_rle("2o$2o!"); // complete exact recurrence but stationary
   auto source=i%3==0?parse_rle("bo$2bo$3o!"):i%3==1?parse_rle("2o$2o!"):parse_rle("b2o$2ob$bo!");
   int64_t cx=int(rng()%200)-100,cy=int(rng()%200)-100;
   if(i%17==0){cx+=20000000;cy-=10000000;}
   int64_t sx=cx+int(rng()%(i%4?201u:7u))-(i%4?100:3);
   int64_t sy=cy+int(rng()%(i%4?201u:7u))-(i%4?100:3);
   const int P=1+int(rng()%97);
   SparseTileGrid core(&cr),stream(&cr),a(&cr),b(&cr);
   add(core,source,cx,cy);add(stream,s,sx,sy);
   std::vector<StreamBounds> bounds;bool nonempty=true;
   for(int t=0;t<P;t++){if(!(t&1)){StreamBounds x;if(!x.read(core)){nonempty=false;break;}bounds.push_back(x);}core.step();}
   if(!nonempty)continue;
   ++n;std::array<StreamPhasePosition,2> ps;
   if(!splice_stream_periods(cr,s,sx,sy,P,bounds,ps)){++decline;continue;}
   ++cert;stream.step(P);add(b,ps[0].pat,ps[0].x,ps[0].y);same(b,stream);
   const SparseTileGrid sp=stream;stream.step(P);b.clear();add(b,ps[1].pat,ps[1].x,ps[1].y);same(b,stream);
   // Two rounds of the factorization in isolation, independently of whether
   // this artificial source itself returns to a core-plus-stream state.
   a.clear();add(a,source,cx,cy);add(a,s,sx,sy);a.step(P);
   b.clear();merge(b,core);merge(b,sp);same(a,b);
   a.clear();add(a,source,cx,cy);add(a,s,sx,sy);merge(a,sp);a.step(P);
   merge(b,stream);same(a,b);
  }
 }
 check(cert>=100&&decline>=100);std::printf("stream isolation: %d complete trials, %d positive finite spacetime proofs checked against four literal worlds, %d safe declines\n",n,cert,decline);
}
