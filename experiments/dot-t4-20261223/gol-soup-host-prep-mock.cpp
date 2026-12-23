// Compile together with src/engines/soup_engine.cpp using -DGOLX_HAS_CUDA=1 -Iinclude -fsanitize=thread -pthread; link the CPU-only libgolx_lib.a. Test fake backend only, not GPU timings.
#include "golx/cuda/soup_cuda.hpp"
#include "golx/engines/soup_engine.hpp"
#include <iostream>
#include <stdexcept>
namespace golx::cuda {
struct GpuAshScreenHooks;
int mode=0;
bool is_cuda_available(){return true;}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&,const GpuAshScreenHooks*){return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig& cfg,const GpuSoupViewCallback& cb,const GpuSoupHostSeedFn&){
    if(mode==1)return false;
    if(mode==2)throw std::runtime_error("injected producer failure");
    GpuSoupCompactHeader headers[4]{};uint64_t data[8]{};
    for(int i=0;i<4;++i){headers[i].local_idx=i; headers[i].flags=GPU_SOUP_STABLE_64;
       headers[i].gen=8; headers[i].min_y=16; headers[i].max_y=17; headers[i].payload_off=i*2;
       data[i*2]=3u<<10;data[i*2+1]=3u<<10;}
    for(unsigned i=0;i<3;++i){GpuSoupChunkView view{};view.base_soup_idx=i*4;view.n_a_items=4;view.a_headers=headers;view.a_payload=data;cb(view);}
    return true;
}
}
int main(){
    using namespace golx;const auto rule=parse_rule("B3/S23");CompiledRule compiled(rule);
    SoupConfig cfg;cfg.threads=1;cfg.soups=12;cfg.max_gen=32;cfg.sample_count=3;cfg.use_gpu=true;
    auto expected=run_soup_search(cfg,rule,compiled);
    if(expected.total_objects!=12 || expected.census.at("xs4_33")!=12) return 1;
    for(int nt:{2,3,8,2,4}){
        cfg.threads=nt;auto r=run_soup_search(cfg,rule,compiled);
        if(r.census!=expected.census||r.sample_censuses!=expected.sample_censuses||r.soups_completed!=12)return 2;
    }
    cuda::mode=2;try{run_soup_search(cfg,rule,compiled);return 3;}catch(const std::runtime_error& e){if(std::string(e.what())!="injected producer failure")return 4;}
    cuda::mode=1;cfg.soups=3;cfg.threads=2;auto fallback=run_soup_search(cfg,rule,compiled);cfg.use_gpu=false;auto cpu=run_soup_search(cfg,rule,compiled);
    if(fallback.census!=cpu.census||fallback.sample_censuses!=cpu.sample_censuses)return 5;
    std::cout<<"mock GPU views at 1/2/3/4/8 threads; producer exception and CPU fallback match\n";
}
