// No GPU code or timing here. Replays the original multi-stage output-view API on
// independent T4-produced sampled G2 handoffs; several contain one, not two, phases.
#include "golx/cuda/soup_cuda.hpp"
#include "golx/engines/soup_engine.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
#include <stdexcept>
namespace golx::cuda {
using H=GpuSoupCompactHeader;
static std::vector<H> head[4];static std::vector<uint64_t> payload[4];
static std::vector<GpuExportedShip> ship;
bool is_cuda_available(){return true;}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig&,const GpuSoupViewCallback& cb,const GpuSoupHostSeedFn&){
 GpuSoupChunkView v{};
 v.n_a_items=head[0].size();v.a_headers=head[0].data();v.a_payload=payload[0].data();
 v.n_b_items=head[1].size();v.b_headers=head[1].data();v.b_payload=payload[1].data();
 v.n_b2_items=head[2].size();v.b2_headers=head[2].data();v.b2_payload=payload[2].data();
 v.n_b3_items=head[3].size();v.b3_headers=head[3].data();v.b3_payload=payload[3].data();
 v.n_peeled_ships=ship.size();v.peeled_ships=ship.data();cb(v);return true;
}
void load(const char* path) {
 std::ifstream f(path,std::ios::binary);auto get=[&](void* b,size_t n){if(n&&!f.read((char*)b,n))throw std::runtime_error("truncated record");};
 char magic[8];get(magic,8);if(std::memcmp(magic,"GLG2H001",8))throw std::runtime_error("wrong file");
 while(f.peek()!=std::char_traits<char>::eof()){
  int32_t a[9];get(a,sizeof(a));auto[idx,W,flags,gen,y0,y1,n,np,ps]=a;
  if(idx<0||idx>=50000||(W!=1&&W!=2&&W!=4&&W!=8)||n<0||n>W*64||n!=std::max(0,y1-y0+1)||(n&&(y0<0||y1>=W*64))||(np!=1&&np!=2)||ps<0||ps>4096)throw std::runtime_error("bad header");
  const int slot=std::countr_zero((unsigned)W);auto& vec=payload[slot];
  H h{};h.local_idx=idx;h.flags=flags;h.gen=gen;h.min_y=y0;h.max_y=y1;h.payload_off=vec.size()/W;h.peeled_off=ship.size();h.peeled_cnt=ps;
  const size_t off=vec.size(),add=size_t(n)*W*np;vec.resize(off+add);if(add)get(vec.data()+off,add*8);
  for(int k=0;k<ps;++k){int32_t t[7];get(t,sizeof t);GpuExportedShip q{};q.x0=t[0];q.y0=t[1];q.dx=t[2];q.dy=t[3];q.period=t[4];q.ship_class=t[5];q.gen_peeled=t[6];ship.push_back(q);}
  head[slot].push_back(h);
 }
}
}
int main(int argc,char**argv){
 using namespace golx;if(argc<2)return 2;cuda::load(argv[1]);const auto spec=parse_rule("B3/S2-i34q");auto features=detect_cpu_features();if(std::getenv("GOLX_REPLAY_NO_VPOPCNT"))features.avx512vpopcntdq=false;CompiledRule cr(spec,features);
 SoupConfig cfg;cfg.soups=50000;cfg.max_gen=25000;cfg.threads=argc>2?std::atoi(argv[2]):1;cfg.seed="gpubench_tlife_";cfg.use_gpu=true;cfg.sample_count=50000;
 auto r=run_soup_search(cfg,spec,cr);std::fprintf(stderr,"Captured CPU replay only %.7fs / %llu objects\n",r.elapsed_sec,(unsigned long long)r.total_objects);
 for(auto&[code,n]:r.census)std::cout<<"census "<<code<<" "<<n<<"\n";
 for(auto&[idx,counts]:r.sample_censuses)for(auto&[code,n]:counts)std::cout<<"sample "<<idx<<" "<<code<<" "<<n<<"\n";
}
