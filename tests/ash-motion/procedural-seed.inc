// Optional, slower original-seed regression. The stored data contain no
// trajectory or capture: construct both the 16x16 soup and previous terminal
// observation from the original generator and an unbounded B3/S23 evolution.
#include "golx/common/hashsoup.hpp"
namespace golx {
namespace {
std::vector<Cells> native_test_components(Cells world) {
 std::vector<Cells> result;
 while(!world.empty()){
  std::vector<std::pair<int,int>> q{*world.begin()};world.erase(world.begin());Cells c;
  for(size_t i=0;i<q.size();i++){auto [x,y]=q[i];c.insert({x,y});
   for(int dx=-2;dx<=2;dx++)for(int dy=-2;dy<=2;dy++){auto p=std::make_pair(x+dx,y+dy);if(world.erase(p))q.push_back(p);}}
  result.push_back(std::move(c));}
 return result;
}
Pattern2D normalized(const Cells& c) {
 int mx=c.begin()->first,my=c.begin()->second,hx=mx,hy=my;
 for(auto[x,y]:c){mx=std::min(mx,x);my=std::min(my,y);hx=std::max(hx,x);hy=std::max(hy,y);}
 Pattern2D p;p.width=hx-mx+1;p.height=hy-my+1;for(auto[x,y]:c)p.cells.emplace_back(x-mx,y-my);
 return p;
}
using Census=std::map<std::string,uint64_t>;
Census literal_census(const Cells& world,const CompiledRule& cr) {
 Census c;for(auto& component:native_test_components(world))++c[encode_apgcode(normalized(component),cr,4096)];return c;
}
Census host_seed(const RuleSpec& r,const CompiledRule& cr,const Pattern2D* prior) {
 SoupConfig cfg;cfg.seed="gpubench_b3s23_";cfg.soups=100000;cfg.use_gpu=true;
 WorkerContext c(cfg,r,cr,cr.cpu(),0);
 if(prior){uint64_t rows[64]{};for(auto[x,y]:prior->cells)rows[y+16]|=uint64_t(1)<<(x+16);
  c.extract_ash_64x64(rows,0,true);std::fill(c.id_counts.begin(),c.id_counts.end(),0);}
 c.run_chunk(71162,71163);Census out;for(size_t i=0;i<c.id_counts.size();i++)if(c.id_counts[i])out[c.id_to_code[i]]=c.id_counts[i];
 return out;
}
}
int procedural_seed_71162(){
 const auto r=parse_rule("B3/S23");const CompiledRule cr(r);
 if(!cr.cpu().avx2){std::puts("ASH_MOTION_71162 skip=requires-AVX2-Tile24");return 0;}
 auto soup=hashsoup("gpubench_b3s23_71162","C1");
 Cells world;for(int y=0;y<soup.height;y++)for(int x=0;x<soup.width;x++)if(soup.rows[y]&(uint64_t(1)<<x))world.emplace(x,y);
 Pattern2D prime;Census transient,correct,late;
 for(int t=0;t<=1024;++t){
  if(t==260){for(auto& c:native_test_components(world)){auto p=normalized(c);
    if(p.width==3&&p.height==7&&literal_step(c)==c&&encode_apgcode(p,cr,4096)=="xs12_3560653"){prime=p;break;}}}
  if(t==312)transient=literal_census(world,cr);
  if(t==524)correct=literal_census(world,cr);
  if(t==1024)late=literal_census(world,cr);
  world=literal_step(world);
 }
 if(prime.cells.empty()||transient==correct||late!=correct)return 3;
 auto cold=host_seed(r,cr,nullptr), warmed=host_seed(r,cr,&prime);
 std::printf("ASH_MOTION_71162 cold_correct=%d primed_correct=%d primed_transient=%d\n",int(cold==correct),int(warmed==correct),int(warmed==transient));
 return cold==correct && warmed==correct ? 0:1;
}
}
