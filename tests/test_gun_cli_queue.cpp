#include "../src/engines/gun_cli_context.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
using namespace golx;
static void require(bool x,const char* m){if(!x)throw std::runtime_error(m);}
int main(){
#if defined(__linux__)
    // This process deliberately hides devices; these are control-flow and
    // failure-contract checks, not timings or an emulation of a T4 result.
    setenv("CUDA_VISIBLE_DEVICES","",1);
    unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");unsetenv("GOLX_GUN_CLI_SINGLE_QUEUE");
    GunConfig c;c.use_gpu=true;c.soups=20;c.max_gen=8;c.screen_gen=8;c.max_period=4;
    c.seed="queue-policy-test";c.threads=2;c.max_solutions=0;
    const auto life=parse_rule("B3/S23"), other=parse_rule("B3/S2-i34q"),high=parse_rule("B36/S23"),b0=parse_rule("B0/S23");
    const CompiledRule b3(life),tl(other),hl(high),zero(b0);
    auto req=[&](bool p=false,bool built=true){return detail::gun_cli_queue_requested(c,p,built);};
    require(!req(),"original default must inherit");setenv("GOLX_GUN_CLI_SINGLE_QUEUE","1",1);
    require(req() && !req(true) && !req(false,false),"progress/build control");
    c.mode=GunMode::Reaction;require(!req(),"reaction control");c.mode=GunMode::Soup;
    c.max_time_sec=1;require(!req(),"time-budget control");
    c.max_time_sec=std::numeric_limits<double>::quiet_NaN();require(!req(),"non-finite budget");c.max_time_sec=0;
    c.use_gpu=false;require(!req(),"CPU control");c.use_gpu=true;
    require(!detail::gun_cli_serial_screen(b3) && !detail::gun_cli_serial_screen(zero) &&
             detail::gun_cli_serial_screen(tl) && detail::gun_cli_serial_screen(hl),"true topology guard");
    for(const auto* rule:{&b3,&tl,&hl,&zero})require(
        detail::supports_parallel_gun_device_paths(*rule)==
        (cuda::build_gpu_rule_plan(*rule).tier==cuda::GpuRuleTier::B3S23Fast),"old device dispatch equivalence");
    for(const char* v:{"","1","2","8","31"}){
        setenv("CUDA_DEVICE_MAX_CONNECTIONS",v,1);
        require(!req(),"explicit choices must bypass policy");
        {detail::GunCliQueueScope guard(true);require(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))==v,"external setting overwritten");}
        require(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))==v,"external setting removed");
    }
    unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
    {detail::GunCliQueueScope guard(false);require(!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"library guard set env");}
    try{
        detail::GunCliQueueScope guard(true);
        require(std::string(getenv("CUDA_DEVICE_MAX_CONNECTIONS"))=="1","wrong in-scope value");
        throw 1;
    }catch(int){}
    require(!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"exception did not restore env");
    const std::string notice="[golx] note: CUDA unavailable, falling back to CPU\n";
    std::ostringstream warnings;
    struct Capture { std::streambuf* orig; ~Capture(){std::cerr.rdbuf(orig);} } capture{std::cerr.rdbuf(warnings.rdbuf())};
    const auto before=run_gun_search(c,other,tl);
    require(warnings.str().empty()&&!getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"embedded API changed");
    const auto after=detail::run_standalone_serial_queue(c,other,tl,true);
    require(warnings.str()==notice && !getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"explicit fallback count or cleanup");
    warnings.str("");warnings.clear();
    const auto automatic=detail::run_standalone_serial_queue(c,other,tl,false);
    require(warnings.str().empty() && !getenv("CUDA_DEVICE_MAX_CONNECTIONS"),"auto fallback should be quiet");
    for(const auto* r:{&after,&automatic})require(
        r->backend=="cpu"&&before.backend==r->backend&&r->rule==before.rule&&r->mode==before.mode&&
        r->candidates_tested==before.candidates_tested&&r->candidates_screened_in==before.candidates_screened_in&&
        r->exhausted==before.exhausted&&r->records.size()==before.records.size(),"CPU result changed");
    std::printf("gun CLI context: option/legacy/topology/warning/restore checks, no-device CPU fallback exact\n");
#else
    std::printf("gun CLI context: Linux-only mechanism unavailable on this platform\n");
#endif
}
