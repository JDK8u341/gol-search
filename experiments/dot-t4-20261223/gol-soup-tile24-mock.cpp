// Build with the actual CUDA-enabled soup_engine.cpp and CPU-only remainder
// of libgolx_lib.a. The fake backend supplies synthetic promoted 256x256
// states and a deliberately INDEPENDENT scalar transport. No GPU timings.
#include "golx/cuda/soup_cuda.hpp"
#include "golx/cuda/tile24_batch.hpp"
#include "golx/engines/soup_engine.hpp"
#include "tile24_reference.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <atomic>
#include <mutex>
#include <cassert>
namespace golx::cuda {
std::atomic<int> transport_calls{}, transported_tiles{},fail_after{-1};
struct MockState{std::vector<Tile24Input> i;std::vector<Tile24Output> o;};
Tile24Batch::~Tile24Batch(){delete static_cast<MockState*>(opaque);}
bool Tile24Batch::reserve(size_t n){if(!opaque)opaque=new MockState;auto& s=*static_cast<MockState*>(opaque);s.i.resize(n);s.o.resize(n);inputs=s.i.data();outputs=s.o.data();return true;}
bool Tile24Batch::execute(size_t n){int k=++transport_calls;if(fail_after==k) return false;
    transported_tiles+=n;for(size_t i=0;i<n;++i) outputs[i]=golx::test::reference24(inputs[i]); return true;}
bool is_cuda_available(){return true;}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig& cfg,const GpuSoupViewCallback& cb,const GpuSoupHostSeedFn&){
    const int n=cfg.total_soups;
    std::vector<GpuSoupCompactHeader> hs(n);std::vector<uint64_t> data(2048*n);std::vector<GpuExportedShip> ships(n);
    std::mt19937 rng(329177);
    for(int i=0;i<n;++i){
        auto& h=hs[i];h.local_idx=i;h.gen=256+(i%4)*2;h.min_y=0;h.max_y=255;h.flags=GPU_SOUP_PROMOTE_CPU_256;h.payload_off=512*i;
        for(int a=0;a<4;++a){
            int x=15+int(rng()%215),y=15+int(rng()%215);
            for(int j=0;j<9;++j)for(int k=0;k<7;++k)if((rng()&3)!=0)data[2048*i+(y+j)*4+(x+k)/64]|=1ull<<((x+k)&63);
        }
        std::memcpy(&data[2048*i+1024], &data[2048*i],1024*sizeof(uint64_t));
        if(i%3) {h.peeled_cnt=1;h.peeled_off=i;ships[i]={245,244,1,1,4,0,h.gen};}
    }
    GpuSoupChunkView v{};v.n_b2_items=n;v.b2_headers=hs.data();v.b2_payload=data.data();
    v.n_peeled_ships=n;v.peeled_ships=ships.data();cb(v);return true;
}
}
int main(int argc,char**) {
    using namespace golx;auto r=parse_rule("B3/S23");CompiledRule c(r);
    SoupConfig cfg;cfg.threads=1;cfg.soups=70;cfg.max_gen=argc>1?472:343;cfg.sample_count=70;cfg.use_gpu=true;
    unsetenv("GOLX_GPU_TILE24_BATCH");auto orig=run_soup_search(cfg,r,c);
    for(int fail:{-1,3}){
        setenv("GOLX_GPU_TILE24_BATCH","64",1);cuda::fail_after=fail;cuda::transport_calls=0;cuda::transported_tiles=0;
        const auto fresh=run_soup_search(cfg,r,c);
        std::printf("fail_after=%d calls=%d tiles=%d soups=%llu objects=%llu codes=%zu\n",fail,(int)cuda::transport_calls,(int)cuda::transported_tiles,(unsigned long long)fresh.soups_completed,(unsigned long long)fresh.total_objects,fresh.census.size());
        if(!cuda::transported_tiles || fresh.census!=orig.census||fresh.sample_censuses!=orig.sample_censuses||fresh.soups_completed!=orig.soups_completed||fresh.stage_b_promoted!=orig.stage_b_promoted||fresh.total_objects!=orig.total_objects)return 3;
    }
}
