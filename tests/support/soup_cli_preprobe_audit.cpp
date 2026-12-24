// Structural test shim only, no measured production executable links this.
#include "golx/engines/soup_engine.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
using namespace golx;
namespace {
const char* env(const char* name){const char*v=std::getenv(name);return v?v:"<unset>";}
bool eq(const char*a,const char*b){return std::strcmp(a,b)==0;}
bool in_search=false; int dev_calls=0;
void mark(const char* e,int n=0){
  const char* p=std::getenv("GOLX_Q_TRACE");
  if(p){FILE*f=std::fopen(p,"a");if(!f)std::abort();std::fprintf(f,"%s\t%s\t%s\t%d\t%lld\n",e,env("CUDA_DEVICE_MAX_CONNECTIONS"),env("CUDA_DEVICE_MAX_COPY_CONNECTIONS"),n,(long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());std::fclose(f);}
  if(std::getenv("GOLX_Q_INTERLEAVE"))std::fprintf(stderr,"@qa %s\n",e);
  if(eq(e,env("GOLX_Q_DELAY")))std::this_thread::sleep_for(std::chrono::milliseconds(150));
  if(eq(e,env("GOLX_Q_THROW")))throw std::runtime_error(std::string("injected ")+e);
}
void exiting(){mark("exit");}
}
extern "C" RuleSpec real_parse(const std::string&) asm("__real__ZN4golx10parse_ruleERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE");
extern "C" RuleSpec wrap_parse(const std::string&) asm("__wrap__ZN4golx10parse_ruleERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE");
extern "C" RuleSpec wrap_parse(const std::string& s){if(!in_search)mark("parse");return real_parse(s);}
extern "C" void real_compile(CompiledRule*,const RuleSpec&,const CpuFeatures&) asm("__real__ZN4golx12CompiledRuleC1ERKNS_8RuleSpecERKNS_11CpuFeaturesE");
extern "C" void wrap_compile(CompiledRule*,const RuleSpec&,const CpuFeatures&) asm("__wrap__ZN4golx12CompiledRuleC1ERKNS_8RuleSpecERKNS_11CpuFeaturesE");
extern "C" void wrap_compile(CompiledRule*x,const RuleSpec&r,const CpuFeatures&c){if(!in_search)mark("compile");real_compile(x,r,c);}
extern "C" SoupResult real_engine(const SoupConfig&,const RuleSpec&,const CompiledRule&) asm("__real__ZN4golx15run_soup_searchERKNS_10SoupConfigERKNS_8RuleSpecERKNS_12CompiledRuleE");
extern "C" SoupResult wrap_engine(const SoupConfig&,const RuleSpec&,const CompiledRule&) asm("__wrap__ZN4golx15run_soup_searchERKNS_10SoupConfigERKNS_8RuleSpecERKNS_12CompiledRuleE");
extern "C" SoupResult wrap_engine(const SoupConfig&c,const RuleSpec&r,const CompiledRule&k){
 mark("enter");in_search=true;try{auto x=real_engine(c,r,k);in_search=false;mark("leave");return x;}catch(...){in_search=false;mark("unwind");throw;}
}
namespace golx::cuda {
bool is_cuda_available(){if(++dev_calls==1)std::atexit(exiting);mark(dev_calls==1?"first":"again");return !eq(env("GOLX_Q_DEVICE"),"0");}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){mark("baseline");return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){mark("ash");return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig& cfg,const GpuSoupViewCallback& cb,const GpuSoupHostSeedFn&){
 mark("pipeline",int(cfg.batch_size));if(eq(env("GOLX_Q_REJECT"),"1"))return false;
 if(cb){GpuSoupChunkView view{};cb(view);}return true;
}
}
