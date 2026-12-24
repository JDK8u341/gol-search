// Offline CPU-only *replay* of independently exported B2 state; never GPU timing evidence.
#include "golx/cuda/soup_cuda.hpp"
#include "golx/engines/soup_engine.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace golx::cuda {
static std::vector<GpuSoupCompactHeader> hs;
static std::vector<uint64_t> data;
static std::vector<GpuExportedShip> ships;
bool is_cuda_available(){return true;}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig&,const GpuSoupViewCallback& cb,const GpuSoupHostSeedFn&){
    GpuSoupChunkView v{};v.n_b2_items=hs.size();v.b2_headers=hs.data();v.b2_payload=data.data();
    v.n_peeled_ships=ships.size();v.peeled_ships=ships.data();
    // Optional deliberately fragmented callback schedule for slot-lifetime
    // testing. Header-local offsets still index the same immutable payload.
    const char* f=std::getenv("GOLX_ORACLE_VIEW_RECORDS");
    const size_t width=f ? std::max<size_t>(1,std::atoi(f)) : hs.size();
    for(size_t off=0;off<hs.size();off+=width){
        v.b2_headers=hs.data()+off; v.n_b2_items=std::min(width,hs.size()-off);
        cb(v);
    }
    return true;
}
void load(const char *file) {
    std::ifstream in(file,std::ios::binary);char magic[8];
    if(!in.read(magic,8)||std::memcmp(magic,"GLB2CA01",8))throw std::runtime_error("invalid magic");
    while(in.peek()!=std::char_traits<char>::eof()) {
        int32_t z[6];if(!in.read((char*)z,sizeof z))throw std::runtime_error("truncated header");
        if(z[0]<0||z[0]>=1000000||z[4]<0||z[4]>2048||z[5]<0||z[5]>256||z[5]!=std::max(0,z[3]-z[2]+1))throw std::runtime_error("invalid header");
        GpuSoupCompactHeader h{};h.local_idx=z[0];h.flags=GPU_SOUP_PROMOTE_CPU_256;h.gen=z[1];h.min_y=z[2];h.max_y=z[3];h.peeled_off=ships.size();h.peeled_cnt=z[4];h.payload_off=data.size()/4;
        const size_t off=data.size();data.resize(off+8*z[5]);if(!in.read((char*)(data.data()+off),64*z[5]))throw std::runtime_error("truncated board");
        for(int k=0;k<z[4];++k){int32_t t[7];if(!in.read((char*)t,sizeof t))throw std::runtime_error("truncated track");ships.push_back({(int16_t)t[0],(int16_t)t[1],(int8_t)t[2],(int8_t)t[3],(uint8_t)t[4],(uint8_t)t[5],t[6]});}hs.push_back(h);
    }
    if(hs.empty())throw std::runtime_error("empty");
    std::sort(hs.begin(),hs.end(),[](auto a,auto b){return a.local_idx<b.local_idx;});
}
}
int main(int argc,char** argv) {
    using namespace golx;
    if(argc<2)return 2;cuda::load(argv[1]);
    auto spec=parse_rule("B3/S23");CompiledRule comp(spec);
    SoupConfig cfg;cfg.threads=argc>2?atoi(argv[2]):1;cfg.soups=100000;cfg.max_gen=25000;
    cfg.seed="gpubench_b3s23_";cfg.use_gpu=true;cfg.sample_count=(std::getenv("GOLX_ORACLE_ALL_SAMPLES")&&std::getenv("GOLX_ORACLE_ALL_SAMPLES")[0]=='1')?100000:100;
    auto res=run_soup_search(cfg,spec,comp);
    std::fprintf(stderr,"CPU replay %zu handoffs / %.6fs / %llu objects only (not benchmark)\n",cuda::hs.size(),res.elapsed_sec,(unsigned long long)res.total_objects);
    for(auto &[k,v]:res.census)std::cout<<k<<" "<<v<<"\n";
    for(auto &[id,counts]:res.sample_censuses) for(auto &[code,n]:counts)
        std::cout<<"sample "<<id<<" "<<code<<" "<<n<<"\n";
}
