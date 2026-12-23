#include "gun_engine.cpp"
#include <iostream>
#include <fstream>
using namespace golx;
int main(int argc,char**av){
    if(argc<3)return 1;
    int bench=std::atoi(av[1]),mode=std::atoi(av[2]);
    GunConfig cfg;cfg.seed=bench==4?"m5_int_gun_":"gpubench_b3s23_gun_";cfg.symmetry=bench==4?"D2_+1":"C1";
    auto spec=parse_rule(bench==4?"B3/S2-i34q":"B3/S23"); CompiledRule cr(spec);
    cfg.max_gen=2048;cfg.max_period=256;cfg.screen_gen=512;cfg.max_solutions=0;
    std::vector<unsigned> ids;
    if(argc>=4){std::ifstream f(av[3],std::ios::binary);char x;unsigned i=0;while(f.get(x)){if(x)ids.push_back(i);++i;}}
    else for(unsigned i=0;i<96;i++)ids.push_back(13+i*151);
    if(!ids.size()){std::cerr<<"no ids\n";return 2;}
    std::vector<std::array<uint64_t,64>> rows(ids.size());
    for(size_t i=0;i<ids.size();i++)center_seed_to_64x64(hashsoup(cfg.seed+std::to_string(ids[i]),cfg.symmetry),rows[i]);

    std::vector<cuda::CudaGunCheckpoint> snaps(ids.size());
    const int first=256; unsigned valid=0;
    bool cp=argc>4;
    if(cp){
      std::ifstream fi(av[4],std::ios::binary);
      if(!fi || !fi.read(reinterpret_cast<char*>(snaps.data()),snaps.size()*sizeof(snaps[0]))){
        for(size_t i=0;i<ids.size();i++){
          auto& c=snaps[i]; SparseTileGrid g(&cr);g.load_64x64(rows[i].data());
          c.valid=1; c.population[0]=g.population();
          for(int j=1;j<=first;++j){g.step(); c.population[j]=g.population();
            int64_t ax=0,bx=0,ay=0,by=0;
            if(c.valid&&g.bounding_box(ax,ay,bx,by) && (ax < -94 || ay < -94 || bx > 157 || by > 157)) c.valid=0; }
          if(c.valid){
            int64_t ox=0,oy=0;auto p=g.to_pattern(&ox,&oy);
            for(auto [x,y]:p.cells){ const int ax=x+ox+96, ay=y+oy+96; c.rows[ay][ax>>5]|=1u<<(ax&31); }
          }
        }
        std::ofstream f(av[4],std::ios::binary);f.write(reinterpret_cast<const char*>(snaps.data()),snaps.size()*sizeof(snaps[0]));
      }
      for(auto& q:snaps)valid+=q.valid;
    }
    MotionCache motions;
    auto start=std::chrono::steady_clock::now(); double ct0=double(std::clock())/CLOCKS_PER_SEC;
    uint64_t digest=0;unsigned susp=0,guns=0;
    for(size_t i=0;i<ids.size();i++){
        GunRecord rec; auto task=make_gun_probe(rows[i],ids[i],cfg,spec,cr,"cpu",start,motions,rec,cp?&snaps[i]:nullptr);
        while(!task.done()){
            task.resume(); if(!task.done()){const auto& pat=*task.h.promise().query;
                uint64_t h=0;for(auto[x,y]:pat.cells)h+=splitmix64((uint64_t(uint32_t(x))<<32)|uint32_t(y));
                digest=splitmix64(digest^h^uint64_t(pat.width*8191+pat.height));++susp;
                task.h.promise().skip=(mode==1); // common external decision for exact compares; 0 uses native full probe
            }
        }
        if(task.result()){++guns;digest+=rec.gun_period+rec.core_pop*5;
          std::cout<<ids[i]<<" "<<rec.type<<" "<<rec.rule<<" "<<rec.apgcode<<" "<<rec.gun_period<<" "<<rec.emission_period<<" "
             <<rec.ship_period<<" "<<rec.ship_dx<<" "<<rec.ship_dy<<" "<<rec.ships_per_cycle<<" "<<rec.ship_apgcode<<" "
             <<rec.core_pop<<" "<<rec.core_width<<" "<<rec.core_height<<" "<<rec.settle_gen<<" "<<rec.source_index<<" "
             <<rec.verified<<" "<<rec.backend<<" "<<rec.rle<<"\n"; }
    }
    std::cerr<<(double(std::clock())/CLOCKS_PER_SEC-ct0)<<"s CPU "<<valid<<" validCP "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s "<<ids.size()<<" ids "<<susp<<" queries "<<guns<<" positives "<<digest<<"\n";
}
