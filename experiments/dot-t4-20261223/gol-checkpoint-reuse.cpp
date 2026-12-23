// Diagnostic: actual native CUDA first reaction checkpoint on the exact G6 seed+reason vectors.
// Keys compare *all* world bits and, conservatively, every stored population including generation 0.
#include "golx/engines/gun_engine.hpp"
#include "golx/cuda/gun_cuda.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=3)return 2;
    using Seed=std::array<uint64_t,64>;
    std::ifstream sf(argv[1],std::ios::binary),ff(argv[2],std::ios::binary);
    std::vector<Seed> hits;Seed seed{};char flag;unsigned nall=0,invalid=0,empty=0,nonempty=0;
    while(sf.read(reinterpret_cast<char*>(seed.data()),sizeof(seed))){if(!ff.get(flag))return 3;++nall;if(flag)hits.push_back(seed);}
    if(!sf.eof()||ff.get(flag)||!nall||hits.empty())return 4;
    auto spec=golx::parse_rule("B3/S23");golx::CompiledRule cr(spec);auto gp=golx::cuda::build_gpu_rule_plan(cr);
    std::array<std::unordered_map<std::string,unsigned>,4> groups;
    for(size_t off=0;off<hits.size();off+=192){size_t lim=std::min(hits.size(),off+192);
        std::vector<Seed> slice(hits.begin()+off,hits.begin()+lim);std::vector<golx::cuda::CudaGunCheckpoint> cps;
        if(!golx::cuda::exact_gun_checkpoint_cuda(gp,slice,64,cps)||cps.size()!=slice.size())return 5;
        for(size_t j=0;j<cps.size();j++){
            auto& c=cps[j];if(!c.valid){invalid++;continue;}if(!c.population[64]){empty++;continue;}++nonempty;
            std::string hist;auto append=[](std::string& dst,const auto& v){dst.append(reinterpret_cast<const char*>(&v),sizeof(v));};
            uint32_t p0=0;for(auto z:slice[j])p0+=std::popcount(z);append(hist,p0);hist.append(reinterpret_cast<const char*>(c.population+1),64*sizeof(c.population[0]));
            int x0=257,x1=-1,y0=257,y1=-1;std::vector<std::pair<int,int>> cells;
            for(int y=0;y<256;y++)for(int w=0;w<8;w++)for(uint32_t z=c.rows[y][w];z;z&=z-1){int x=w*32+std::countr_zero(z);cells.emplace_back(x,y);x0=std::min(x0,x);x1=std::max(x1,x);y0=std::min(y0,y);y1=std::max(y1,y);}
            if(cells.size()!=c.population[64])return 6;
            std::string raw,normal;append(raw,x0);append(raw,y0);append(normal,x1-x0+1);append(normal,y1-y0+1);
            for(auto [x,y]:cells){normal.push_back(static_cast<char>(x-x0));normal.push_back(static_cast<char>(y-y0));}
            raw+=normal;groups[0][raw]++;groups[1][raw+hist]++;groups[2][normal]++;groups[3][normal+hist]++;
        }
    }
    std::printf("G6_CA_CHECKPOINT_FILTER seeds=%u hits=%zu nonempty=%u empty=%u invalid=%u\n",nall,hits.size(),nonempty,empty,invalid);
    const char* names[]={"same_absolute_state","same_absolute_state_and_population","same_translated_state","same_translated_state_and_population"};
    for(int j=0;j<4;j++){unsigned m=0,dups=0;for(auto const& [k,count]:groups[j]){m=std::max(m,count);dups+=count-1;}std::printf("G6_CA_CHECKPOINT_GROUP %s unique=%zu duplicates=%u max=%u\n",names[j],groups[j].size(),dups,m);}
}
