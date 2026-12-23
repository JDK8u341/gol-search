#include "../src/cuda/gun_witness_cone.hpp"
#include "../src/cuda/gun_wide_absence.hpp"
#include "golx/common/rle.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/cuda/gun_cuda.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>
using namespace golx;
using R=cuda::detail::GunErrorRow;
static void ck(bool b){if(!b)std::abort();}
static void step(const std::vector<uint8_t>& a,std::vector<uint8_t>& b,int n,const std::array<uint8_t,512>& lut){
    for(int y=0;y<n;y++)for(int x=0;x<n;x++){
        unsigned m=a[y*n+x];for(int i=0;i<9;i++)if(i!=4){
            int yy=y-1+i/3,xx=x-1+i%3;m=2*m+(xx>=0&&xx<n&&yy>=0&&yy<n?a[yy*n+xx]:0);
        }b[y*n+x]=lut[m];
    }
}
#if defined(GOLX_HAS_CUDA) && !defined(_WIN32)
// Literal unbounded counterpart: 0 may be returned only if every allowed
// phase misses the fixed-seed/clear-halo/extra-population predicate.
static bool absent(const cuda::CudaWideFixedGunCore& c,const CompiledRule& cr,int lo,int hi){
    SparseTileGrid g(&cr);std::vector<std::pair<int,int>> cell,halo;
    for(int y=0;y<256;y++)for(int x=0;x<256;x++)if((c.rows[y][x/32]>>(x%32))&1u){cell.emplace_back(x,y);g.set_cell(x,y,1);}
    for(auto [x,y]:cell)for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++){
        if(!g.get_cell(x+dx,y+dy))halo.emplace_back(x+dx,y+dy);
    }
    for(int t=1;t<=hi;t++){
        g.step();if(t<lo||g.population()<=cell.size())continue;
        bool f=true;for(auto [x,y]:cell)if(!g.get_cell(x,y)){f=false;break;}
        if(f){for(auto [x,y]:halo)if(g.get_cell(x,y)){f=false;break;}}
        if(f)return false;
    }return true;
}
#endif
int main(){
    constexpr int n=24,steps=24,pad=steps+2,N=n+pad*2;
    std::mt19937_64 rng(755101);uint64_t inner=0,disagree=0;
    auto life=parse_rule("B3/S23"),tlife=parse_rule("B3/S2-i34q");
    for(int trial=0;trial<170;trial++){
        auto lut=(trial%3?life:tlife).lut;
        if(trial%4==0){for(auto& q:lut)q=uint8_t(rng()&1u);lut[0]=0;}
        std::vector<uint8_t>a(n*n),b(n*n),world(N*N),next(N*N);
        for(int y=0;y<n;y++)for(int x=0;x<n;x++)if((rng()%100)<(trial%3?12:35))a[y*n+x]=world[(y+pad)*N+x+pad]=1;
        std::array<R,n+2> u,v;u.fill(R::empty());v=u;
        for(int t=0;t<=steps;t++){
            for(int y=0;y<n;y++){
                R k=t?R::grow(u[y],u[y+1],u[y+2],n):R::empty();
                for(int x=0;x<n;x++)if((x<2||x>=n-2||y<2||y>=n-2)&&a[y*n+x])k.include(x,x);
                v[y+1]=k;
                for(int x=0;x<n;x++){bool equal=a[y*n+x]==world[(y+pad)*N+x+pad];
                    if(k.has_exact_difference(x,x)){++inner;ck(equal);}
                    else if(!equal)++disagree;
                }
            }u=v;if(t<steps){step(a,b,n,lut);a.swap(b);step(world,next,N,lut);world.swap(next);}
        }
    }
    ck(disagree>500&&inner>10000);
    std::printf("causal row hull: %llu outside-hull cells exact, %llu real boundary discrepancies safely covered, 170 literal pairs\n",(unsigned long long)inner,(unsigned long long)disagree);
#if defined(GOLX_HAS_CUDA) && !defined(_WIN32)
    if(cuda::is_cuda_available()){
        CompiledRule cr(life);auto plan=cuda::build_gpu_rule_plan(cr);
        std::vector<cuda::CudaWideFixedGunCore> cases(181);
        for(size_t i=0;i<cases.size();i++){
            auto& seed=cases[i];auto put=[&](int x,int y){seed.rows[y][x/32]|=1u<<(x%32);};
            auto glider=[&](int x,int y){put(x+1,y);put(x+2,y+1);put(x,y+2);put(x+1,y+2);put(x+2,y+2);};
            glider(int(60+rng()%55),int(40+rng()%50));glider(246,int(20+rng()%170));
            if(i%4==0)for(int j=0;j<35;j++)put(110+rng()%18,110+rng()%18);
            if(i%7==0)put(1,100); // pre-existing guard remains conservative
            if(i%9==0){put(120,150);put(121,150);put(120,151);put(121,151);}
        }
        std::vector<uint8_t> off,on,proof;setenv("GOLX_GUN_WIDE_WITNESS","0",1);
        ck(cuda::possible_wide_gun_core_cuda(plan,cases,4,160,off));setenv("GOLX_GUN_WIDE_WITNESS","1",1);
        ck(cuda::possible_wide_gun_core_cuda(plan,cases,4,160,on));ck(off==on && on.size()==cases.size());
        ck(cuda::detail::certified_wide_gun_absence_cuda(plan,cases,4,160,proof));ck(proof.size()==on.size());
        int gains=0;
        for(size_t i=0;i<off.size();++i) {
            ck(proof[i]<=1 && (off[i]!=0 || proof[i]) && (off[i]!=1 || !proof[i]));
            if(proof[i])ck(absent(cases[i],cr,4,160));
            gains+=(off[i]==2 && proof[i]);
        }
        // Two public raw-border outcomes with opposite actual answers. The
        // first is original regression fixture #5 (first edge at t=223).
        // The second emits at t=30 after first touching the guard at t=28.
        std::vector<cuda::CudaWideFixedGunCore> edges(2);
        std::mt19937_64 old(594312);
        for(int i=0;i<=5;++i) for(int y=0;y<16;++y)for(int x=0;x<17;++x) {
            bool live=(old()&1u)!=0u;
            if(i==5&&live){int xx=x+15,yy=y+20;edges[0].rows[yy][xx/32]|=1u<<(xx%32);}
        }
        auto emitter=parse_rle("24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!");
        for(auto [x,y]:emitter.cells){int xx=x+2,yy=y+243;edges[1].rows[yy][xx/32]|=1u<<(xx%32);}
        ck(cuda::possible_wide_gun_core_cuda(plan,edges,4,256,on));ck((on==std::vector<uint8_t>{2,2}));
        ck(cuda::detail::certified_wide_gun_absence_cuda(plan,edges,4,256,proof));ck((proof==std::vector<uint8_t>{1,0}));
        ck(absent(edges[0],cr,4,256));ck(absent(edges[1],cr,4,29));ck(!absent(edges[1],cr,30,30));
        std::puts("GPU: legacy raw borderline (t=223) preserved; genuine recurrence (t=30 after t=28 guard) not pruned");
        ck(gains>30);std::printf("GPU: %d genuine border fallbacks additionally certified, all negatives unbounded-exact across 181 inputs; public raw wide OFF/ON byte-identical\n",gains);
    }
#endif
}
