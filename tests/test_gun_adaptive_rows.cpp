#include "../src/engines/gun_adaptive_rows.hpp"
#include "golx/common/rle.hpp"
#include "golx/common/cpu_features.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace golx;
static void check(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}
static void on(){
#ifdef _WIN32
 _putenv_s("GOLX_GUN_ADAPTIVE_ROWS","1");
#else
 setenv("GOLX_GUN_ADAPTIVE_ROWS","1",1);
#endif
}
int main(){on();std::mt19937 rng(183173);unsigned packed=0,expanded=0,wide=0,worlds=0,words=0,stable=0;
for(const char* rule:{"B3/S2-i34q","B3/S23","B36/S23"}){
 auto spec=parse_rule(rule);CompiledRule cr(spec);const bool eligible=std::string(rule)=="B3/S2-i34q";
 std::vector<Pattern2D> cases;
 // All 512 actual ordered Moore neighborhoods, not just totalistic counts.
 for(unsigned m=0;m<512&&eligible;++m){Pattern2D p;p.width=p.height=3;for(unsigned i=0;i<9;++i)if(m&(1u<<i))p.cells.emplace_back(i%3,i/3);cases.push_back(p);}
 for(int j=0;j<(eligible?112:18);++j){Pattern2D p;p.width=1+(rng()%71);p.height=1+(rng()%141);
   int n=1+(rng()%180);for(int i=0;i<n;i++)p.cells.emplace_back(rng()%p.width,rng()%p.height);
   if(j%7==0)p.cells.push_back(p.cells[0]);cases.push_back(p);}
 auto table=cuda::build_gpu_ship_peel_table(cr);
 for(unsigned i=0;i<table.num_entries;++i){const auto& e=table.entries[i];if(!e.dx&&!e.dy)continue;
   Pattern2D p;p.width=e.w;p.height=e.h;
   for(int y=0;y<e.h;++y)for(int x=0;x<e.w;++x)if(e.bb&(uint64_t(1)<<(8*y+x)))p.cells.emplace_back(x,y);
   cases.push_back(p);
 }
 for(auto rle:{"3b2o$ob2o$bo2bo$3o$o8$o$3o$bo2bo$ob2o$3b2o!","3bo$3o$3o10$3o$3o$3bo!","2o$2o!","3o!","!"})cases.push_back(parse_rle(rle));
 for(size_t k=0;k<cases.size();++k){const auto&p=cases[k];int64_t dx=int(rng()%321)-160,dy=int(rng()%261)-130;
   detail::AdaptiveGunRows g(&cr);SparseTileGrid ref(&cr);g.load_pattern(p,dx,dy);ref.load_pattern(p,dx,dy);
   bool began=g.packed();check(!began||eligible,"wrong rule dispatch");wide+=eligible&&!p.cells.empty()&&!began;packed+=began;
   std::array<Pattern2D,2> past;std::array<std::pair<int64_t,int64_t>,2> prev_origin{};
   int steps=eligible&&k<512?8:p.cells.size()<36?210:28;
   for(int j=0;j<=steps;++j) {
      int64_t ax,ay,bx,by;auto A=g.to_pattern(&ax,&ay),B=ref.to_pattern(&bx,&by);
      if(!B.cells.empty())check(ax==bx&&ay==by,"active signed origin moved");
      check(A.cells==B.cells&&A.width==B.width&&A.height==B.height&&g.population()==ref.population(),"full literal world mismatch");
      if(!g.active_tile_count()&&g.packed()&&!B.cells.empty()){
        check(j>=2&&past[j&1].cells==B.cells&&prev_origin[j&1]==std::pair{bx,by},"unsound dormant phase");
        ++stable;
      }
      past[j&1]=B;prev_origin[j&1]={bx,by};
      for(int s=0;s<3;s++){const int64_t x=dx-36+(rng()%135), yy=dy-42+(rng()%217);
        const int tx=int(x>>5),ty=int(yy>>5);const unsigned ry=unsigned(yy)&31u;
        uint32_t bits=0;for(int m=0;m<32;m++)bits|=uint32_t(ref.get_cell(int64_t(tx)*32+m,yy))<<m;
        check(bits==g.row32(tx,ty,ry),"absolute 32-bit sample mismatch");
        check(g.get_cell(x,yy)==ref.get_cell(x,yy),"absolute cell mismatch");++words;
        const int64_t left=x-13;uint64_t win=0;
        for(int m=0;m<64;++m)win|=uint64_t(ref.get_cell(left+m,yy))<<m;
        check(g.window64(left,yy)==win,"signed nonaligned 64-bit sample mismatch");
      }
      ++worlds;if(j<steps){g.step();ref.step();}
   }
   expanded+=began&&!g.packed();
 }
}
// Exercise the portable fixed row law and AVX2 fallback even on an
// AVX-512 host. Never announce an instruction set the machine lacks.
unsigned tiers=0,tier_steps=0;
for(int k=0;k<2;++k) {
 CpuFeatures f{};if(k){auto real=detect_cpu_features();if(!real.avx2)continue;f.avx2=true;f.bmi2=real.bmi2;}
 CompiledRule cr(parse_rule("B3/S2-i34q"),f);++tiers;
 for(int q=0;q<45;++q){Pattern2D p;
    if(q==0)p=parse_rle("3bo$3o$3o10$3o$3o$3bo!");
    else {p.width=3+rng()%54;p.height=4+rng()%70;for(int i=0;i<q*3;++i)p.cells.emplace_back(rng()%p.width,rng()%p.height);}
    detail::AdaptiveGunRows g(&cr);SparseTileGrid ref(&cr);g.load_pattern(p,-67,34);ref.load_pattern(p,-67,34);
    for(int j=0;j<(q?24:330);++j){int64_t x1,y1,x2,y2;auto a=g.to_pattern(&x1,&y1),b=ref.to_pattern(&x2,&y2);
      check(a.cells==b.cells&&(a.cells.empty()||(x1==x2&&y1==y2))&&g.population()==ref.population(),"forced CPU tier mismatch");
      g.step();ref.step();++tier_steps;}
 }
}
std::cout<<tiers<<" forced host tiers, "<<tier_steps<<" exact states\n";
unsigned activity_cases=0,activity_queries=0;
{
 const auto spec=parse_rule("B3/S2-i34q");CompiledRule cr(spec);
 for(unsigned k=0;k<78;++k){
   Pattern2D p;p.width=1+int(rng()%60);p.height=1+int(rng()%80);
   for(unsigned i=0;i<2+k%70;++i)p.cells.emplace_back(rng()%p.width,rng()%p.height);
   if(k%8==0)p=parse_rle("3bo$3o$3o10$3o$3o$3bo!");
   int n=(k%8==0?360:6+int(k%28));detail::AdaptiveGunRows f(&cr);f.load_pattern(p);
   detail::AdaptiveActivityRect rect;check(rect.prepare(f,p,n),"rect fallback on in-bounds seed");
   SparseTileGrid literal(&cr);literal.load_pattern(p);
   std::vector<std::pair<int,int>> watch;
   for(auto[x,y]:p.cells)for(int oy=-2;oy<=2;++oy)for(int ox=-2;ox<=2;++ox)watch.emplace_back(x+ox,y+oy);
   std::sort(watch.begin(),watch.end());watch.erase(std::unique(watch.begin(),watch.end()),watch.end());
   std::vector<char> last(watch.size()),changed(watch.size());for(size_t i=0;i<watch.size();++i)last[i]=literal.get_cell(watch[i].first,watch[i].second);
   for(int t=0;t<n;++t){literal.step();for(size_t i=0;i<watch.size();++i){char v=literal.get_cell(watch[i].first,watch[i].second);changed[i]|=char(v!=last[i]);last[i]=v;}}
   std::vector<uint64_t> exact(p.height+4);for(size_t i=0;i<watch.size();++i)if(changed[i])exact[watch[i].second+2]|=uint64_t(1)<<(watch[i].first+2);
   check(exact==rect.delta,"full radius-two activity matrix mismatch");
   for(auto [x,y]:watch){bool z=false;for(size_t i=0;i<watch.size()&&!z;++i)if(changed[i]&&std::abs(watch[i].first-x)<=2&&std::abs(watch[i].second-y)<=2)z=true;
     check(rect.touches(x,y)==z,"original component activity differs");++activity_queries;}
   ++activity_cases;
 }
}
std::cout<<activity_cases<<" full literal activity matrices; "<<activity_queries<<" radius-two queries\n";
check(packed>400&&expanded>5&&wide>5&&stable>100,"missing signed/boundary/fallback/periodic cases");
std::cout<<worlds<<" complete finite/unbounded phase pairs; "<<words<<" signed masked rows; "<<packed
 <<" packed starts, "<<expanded<<" actual unbounded handoffs, "<<wide<<" oversized starts, "<<stable<<" exact dormant phases\n";
}
