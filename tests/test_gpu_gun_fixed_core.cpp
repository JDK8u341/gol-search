// Independent unbounded sparse replay, with optional real per-probe geometries.
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "golx/common/rle.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include "golx/cuda/gun_cuda.hpp"
using Core=golx::cuda::CudaFixedGunCore;
static void check(bool x,const char* t){if(!x)throw std::runtime_error(t);}
using Wide=golx::cuda::CudaWideFixedGunCore;
template<typename Grid> static constexpr int grid_side=std::is_same_v<Grid,Core>?128:256;
template<typename Grid> static void add(Grid& c,int x,int y){c.rows[y][x/32]|=uint32_t(1)<<(x%32);}
template<typename Grid> static int oracle(const Grid& seed,const golx::CompiledRule& rule,int lo,int hi) {
    golx::SparseTileGrid s(&rule);
    std::vector<std::pair<int,int>> original,halo;
    constexpr int N=grid_side<Grid>;
    std::array<uint8_t,N*N> mask{};
    for(int y=0;y<N;++y)for(int w=0;w<N/32;++w)for(uint32_t v=seed.rows[y][w];v;v&=v-1) {
        const int x=32*w+std::countr_zero(v);s.set_cell(x,y,true);original.emplace_back(x,y);
        for(int yy=std::max(0,y-2);yy<=std::min(N-1,y+2);++yy)
            for(int xx=std::max(0,x-2);xx<=std::min(N-1,x+2);++xx)mask[N*yy+xx]=1;
    }
    for(auto[x,y]:original)mask[N*y+x]=0;
    for(int y=0;y<N;++y)for(int x=0;x<N;++x)if(mask[N*y+x])halo.emplace_back(x,y);
    for(int t=0;t<=hi;++t) {
        if(t)s.step();
        int64_t x0,y0,x1,y1;
        if(!s.bounding_box(x0,y0,x1,y1))return 0;
        if(x0<2||y0<2||x1>N-3||y1>N-3)return 2;
        if(t<lo||s.population()<=original.size())continue;
        bool same=true;
        for(auto[x,y]:original)if(!s.get_cell(x,y)){same=false;break;}
        if(same)for(auto[x,y]:halo)if(s.get_cell(x,y)){same=false;break;}
        if(same)return 1;
    }
    return 0;
}
template<typename Grid> static std::vector<Grid> fixtures(){
    constexpr int N=grid_side<Grid>;
    std::vector<Grid> result;std::mt19937_64 rng(594312);
    for(int j=0;j<80;++j){Grid c;int bx=10+j%(N-68),by=15+j%(N-87);for(int y=0;y<16;++y)for(int x=0;x<17;++x)if(rng()&1)add(c,x+bx,y+by);result.push_back(c);}
    for(auto rle:{"24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!","2o$2o!","bo$2bo$3o!","o!"}) {
        auto p=golx::parse_rle(rle);for(int shift:{0,23,45}){Grid c;for(auto[x,y]:p.cells)add(c,x+shift,y+shift);result.push_back(c);}
    }
    if constexpr(N==256) {
        Grid c;add(c,253,250);add(c,253,251);add(c,253,252);result.push_back(c);
        auto gun=golx::parse_rle("24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!");
        Grid pair;for(auto[x,y]:gun.cells){add(pair,4+x,27+y);add(pair,200+x,170+y);}result.push_back(pair);
    }return result;
}
template<typename Grid> static std::vector<Grid> read_inputs(const char* path,int& lo,int& hi,size_t& too_large){
   std::ifstream f(path,std::ios::binary);check(f.good(),"cannot open recorded test inputs");std::vector<Grid> all; constexpr int N=grid_side<Grid>;
   for(;;){uint32_t h[7];f.read(reinterpret_cast<char*>(h),sizeof(h));if(f.eof()&&f.gcount()==0)break;
       check(f.good()&&h[6]<128*256&&h[4]<=160&&h[5]<=160,"corrupt fixture header");
       if(all.empty()){lo=h[2];hi=h[3];}else check(h[2]==uint32_t(lo)&&h[3]==uint32_t(hi),"mixed periods");
       const bool fits=int(h[4])<=N-8&&int(h[5])<=N-8;Grid c;int dx=(N-int(h[4]))/2,dy=(N-int(h[5]))/2;
       for(unsigned i=0;i<h[6];++i){uint8_t xy[2];f.read(reinterpret_cast<char*>(xy),2);check(f.good()&&xy[0]<h[4]&&xy[1]<h[5],"corrupt fixture cell");if(fits)add(c,dx+xy[0],dy+xy[1]);}if(fits)all.push_back(c);else ++too_large;
   }return all;
}
template<typename Grid> static void run(const char*name,const std::vector<Grid>& cores,int lo,int hi) {
    auto rs=golx::parse_rule(name);golx::CompiledRule cr(rs);auto gp=golx::cuda::build_gpu_rule_plan(cr);
    std::vector<uint8_t> d;auto now=[](){return std::chrono::steady_clock::now();};auto st=now();
    bool ok=false;
    if constexpr(std::is_same_v<Grid,Core>)ok=golx::cuda::possible_gun_core_cuda(gp,cores,lo,hi,d);
    else ok=golx::cuda::possible_wide_gun_core_cuda(gp,cores,lo,hi,d);
    check(ok,"GPU call failed");auto t1=now();check(d.size()==cores.size(),"truncated probe result");
    std::array<unsigned,3> cnt{};for(size_t i=0;i<cores.size();++i){int expected=oracle(cores[i],cr,lo,hi);check(expected==d[i],"fixed-core certificate mismatch");++cnt[expected];}
    std::cout<<name<<" grid="<<grid_side<Grid><<" periods "<<lo<<".."<<hi<<" inputs="<<cores.size()<<" certified_negative="<<cnt[0]<<" possible="<<cnt[1]<<" fallback="<<cnt[2]
             <<" device_call_s="<<std::chrono::duration<double>(t1-st).count()<<" unbounded_reference_s="<<std::chrono::duration<double>(now()-t1).count()<<std::endl;
}
template<typename Grid> static void tests(int argc,char**argv) {
    if(argc==3){int lo=4,hi=256;size_t large=0;auto f=read_inputs<Grid>(argv[2],lo,hi,large);run(argv[1],f,lo,hi);std::cout<<"large_fallback="<<large<<'\n';return;}
    auto f=fixtures<Grid>();for(auto name:{"B3/S23","B3/S2-i34q"})for(auto it:{std::pair{1,15},std::pair{4,256},std::pair{37,91}})run(name,f,it.first,it.second);
}
int main(int argc,char**argv){if(!golx::cuda::is_cuda_available()){std::cout<<"SKIP: no CUDA device\n";return 0;}tests<Core>(argc,argv);tests<Wide>(argc,argv);}
