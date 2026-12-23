#include "../src/engines/soup_cli_context.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
using namespace golx;
static void ck(bool q,const char*m){if(!q)throw std::runtime_error(m);}
int main(){
#if defined(__linux__)
    setenv("CUDA_VISIBLE_DEVICES","",1);
    unsetenv("GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES");unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
    unsetenv("CUDA_DEVICE_MAX_COPY_CONNECTIONS");
    SoupConfig cfg;cfg.use_gpu=true;cfg.max_gen=25000;cfg.soups=32;cfg.threads=2;cfg.seed="native-queues";
    const auto req=[&](bool p=false,bool c=true){return detail::soup_cli_queue_requested(cfg,p,c);};
    ck(!req(),"disabled default");
    for(const char*v:{"", "0","01","true","2"}){setenv("GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES",v,1);ck(!req(),"nonexact opt-in");}
    setenv("GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES","1",1);
    ck(req()&&!req(true)&&!req(false,false),"build and progress");
    cfg.use_baseline_cuda=true;ck(!req(),"baseline");cfg.use_baseline_cuda=false;cfg.use_gpu=false;ck(!req(),"CPU");cfg.use_gpu=true;
    cfg.soups=0;ck(!req(),"empty input");cfg.soups=32;cfg.max_gen=0;ck(!req(),"zero limit");cfg.max_gen=25000;
    for(const char*v:{"","1","2","8","bad"}){
        setenv("CUDA_DEVICE_MAX_CONNECTIONS",v,1);ck(!req(),"explicit connections bypass");
        {detail::SoupCliQueueScope q(true);ck(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))==v,"value preserved");}
        ck(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))==v,"lifetime preserved");unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
        setenv("CUDA_DEVICE_MAX_COPY_CONNECTIONS",v,1);ck(!req(),"copy connection override bypass");unsetenv("CUDA_DEVICE_MAX_COPY_CONNECTIONS");
    }
    try{detail::SoupCliQueueScope s(true);ck(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))=="2","exact double buffer count");throw 5;}catch(int){}
    ck(!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"exception restored");
    {detail::SoupCliQueueScope q(true);setenv("CUDA_DEVICE_MAX_CONNECTIONS","9",1);q.restore();ck(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))=="9","foreign update preserved");}unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
    {detail::SoupCliQueueScope q(false);ck(!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"public scope untouched");}
    const auto spec=parse_rule("B3/S2-i34q");const CompiledRule tl(spec);
    unsigned plans=0,allowed=0,refused=0;
    for(const char* rs:{"B3/S23","B36/S23","B3/S2-i34q","B38/S23","B2/S","B0/S23","B3/S23-a","B3a/S12","B2n3/S23","B35/S245","B2e3-jnqr8/S234cijrty"}){
        const auto r=parse_rule(rs);const CompiledRule c(r);const auto plan=cuda::build_gpu_rule_plan(c);
        for(uint64_t n:{2ULL,8192ULL,8193ULL,32768ULL,32769ULL,50000ULL})for(int maxgen:{0,1,256,2047,2048,2049,25000}){
            bool use=detail::soup_cli_only_ordinary_streams(c,maxgen,n);++plans;
            if(use)++allowed;
            else ++refused;
            ck(!use || (!r.lut[0] && maxgen>0 && cuda::detail::only_soup_producer_streams(plan.tier,maxgen) && n>cuda::detail::requested_soup_batch_size(plan.tier,n)),"accepted incompatible device plan");
            if(plan.tier==cuda::GpuRuleTier::B3S23Fast || cuda::detail::soup_uses_deferred_device_ash(plan.tier,maxgen)) ck(!use,"additional stream or resident permitted");
        }
    }
    ck(detail::soup_cli_only_ordinary_streams(tl,25000,50000)&&!detail::soup_cli_only_ordinary_streams(tl,2048,50000),"actual long/short INT topology");
    // The public entry may be used in a process that already owns the GPU.
    // The opt-in is not an engine option and does not install process policy.
    cfg.soups=7;
    const auto base=run_soup_search(cfg,spec,tl);
    ck(base.soups_completed==7 && !getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"embedding changed process settings");
    {detail::SoupCliQueueScope q(true);const auto other=run_soup_search(cfg,spec,tl);
     ck(other.census==base.census && other.sample_censuses==base.sample_censuses &&
        other.total_objects==base.total_objects && std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))=="2",
        "embedding changed existing owned setting or CPU fallback result");}
    ck(!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"restore after normal return");
    std::printf("SOUP_PREPROBE_QA plans=%u accepted=%u refused=%u slots=%d user_overrides=10 library_clean=yes fallback=exact\n",
                plans,allowed,refused,cuda::detail::kSoupProducerSlots);
#endif
}
