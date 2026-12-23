// Independent oracle: unbounded sparse CPU evolution vs finite CUDA snapshots.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include <stdexcept>
#include "golx/common/rle.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/gun_cuda.hpp"
#include "golx/cuda/soup_cuda.hpp"

static void ensure(bool v,const char* why) { if(!v) throw std::runtime_error(why); }

int main() {
    if (!golx::cuda::is_cuda_available()) {
        std::cout<<"SKIP: no CUDA device\n"; return 0;
    }
    using Rows=std::array<uint64_t,64>;
    std::vector<Rows> seeds(35);
    uint64_t st=0x5329c83;
    for (size_t i=0;i<32;++i) for(int y=0;y<16;++y) {
        st^=st<<13;st^=st>>7;st^=st<<17;
        seeds[i][4+y+(i&7u)] = (st&0xffffu)<<(i%48);
    }
    // Isolated left-moving LWSS starting near the left edge, its mirror,
    // and a seed that dies immediately. The first must request fallback.
    const auto ship=golx::parse_rle("bo2bo$o4b$o3bo$4o!");
    for (auto [x,y]:ship.cells) {
        seeds[32][27+y]|=uint64_t{1}<<x;
        seeds[33][37+y]|=uint64_t{1}<<(63-x);
    }
    seeds[34][31]=uint64_t{1}<<31;
    for(const char* name: {"B3/S23","B3/S2-i34q"}) {
        const auto rs=golx::parse_rule(name);
        const golx::CompiledRule rule(rs);
        const auto plan=golx::cuda::build_gpu_rule_plan(rule);
        for(int steps: {1,17,64,256}) {
            std::vector<golx::cuda::CudaGunCheckpoint> traces;
            ensure(golx::cuda::exact_gun_checkpoint_cuda(plan,seeds,steps,traces),"device call failed");
            ensure(traces.size()==seeds.size(),"truncated traces");
            size_t bad=0;
            for(size_t i=0;i<seeds.size();++i) {
                golx::SparseTileGrid ref(&rule);ref.load_64x64(seeds[i].data());
                const auto& trace=traces[i];
                bool contained=true; std::vector<unsigned> pops;
                pops.push_back(ref.population());
                for(int g=1;g<=steps;++g) {
                    ref.step();pops.push_back(ref.population());
                    int64_t x0,y0,x1,y1;
                    if(ref.bounding_box(x0,y0,x1,y1) &&
                       (x0 < -94 || y0 < -94 || x1 >157 || y1 >157)) contained=false;
                }
                ensure(bool(trace.valid)==contained,"incorrect edge fallback");
                if(!trace.valid) {++bad;continue;}
                for(int g=0;g<=steps;++g) ensure(trace.population[g]==pops[g],"population changed");
                for(int g=steps+1;g<=256;++g) ensure(trace.population[g]==0,"uninitialised tail");
                uint32_t expected[256][8]{};
                int64_t ox=0,oy=0;auto pat=ref.to_pattern(&ox,&oy);
                for(auto [px,py]:pat.cells) {
                    const int x=int(ox)+px+96,y=int(oy)+py+96;
                    ensure(x>=0&&x<256&&y>=0&&y<256,"invalid unbounded coordinates");
                    expected[y][x/32]|=1u<<(x%32);
                }
                for(int y=0;y<256;++y) for(int w=0;w<8;++w)
                    ensure(trace.rows[y][w]==expected[y][w],"snapshot changed");
            }
            if(std::string(name)=="B3/S23" && steps==256) ensure(bad>0,"missing outward ship coverage");
            std::cout<<name<<' '<<steps<<" matched "<<seeds.size()<<" traces ("<<bad<<" boundary fallbacks)\n";
        }
    }
}
