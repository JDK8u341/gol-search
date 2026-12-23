// Deliberately use the authoritative pre-existing wave entry point as oracle.
// Links to the normal golx static library for shared baseline rule code.
#include "../../src/engines/soup_engine.cpp"
#include <random>
#include <cstdio>
#include <cstdlib>
#include <chrono>
using namespace golx;

struct Inputs {alignas(64) uint64_t core[64*8],old[48*8];std::array<uint8_t,8> has;int lanes;};
static bool same(const Tile48BatchOut&a,const Tile48BatchOut&b,int n) {
    for(int j=0;j<n;++j){
        if(a.diff_all[j]!=b.diff_all[j]||a.diff_n[j]!=b.diff_n[j]||a.diff_s[j]!=b.diff_s[j]||
           a.v8_all[j]!=b.v8_all[j]||a.v8_n[j]!=b.v8_n[j]||a.v8_s[j]!=b.v8_s[j]||a.new_pop[j]!=b.new_pop[j])return false;
        for(int y=0;y<48;++y)if(a.v7[8*y+j]!=b.v7[8*y+j]||a.v8[8*y+j]!=b.v8[8*y+j])return false;
    }
    return true;
}
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
static bool all_truth_rows(const RuleSpec& spec) {
    for(unsigned base=0;base<512;base+=8) {
        alignas(64) uint64_t rr[3][8]{},got[8];
        // LUT fields SE,S,SW,E,W,NE,N,NW,centre, at output x=1.
        const int yy[9]={2,2,2,1,1,0,0,0,1},xx[9]={2,1,0,2,0,2,1,0,1};
        for(unsigned l=0;l<8;++l)for(int b=0;b<9;++b)rr[yy[b]][l]|=uint64_t(((base+l)>>b)&1u)<<xx[b];
        const auto r=detail::or48_step(detail::or48_row(_mm512_load_si512(rr[0])),detail::or48_row(_mm512_load_si512(rr[1])),detail::or48_row(_mm512_load_si512(rr[2])));
        _mm512_store_si512(got,r);for(unsigned l=0;l<8;++l)if(((got[l]>>1)&1)!=spec.lut[base+l])return false;
    }
    return true;
}
int main(){
  auto cpu=detect_cpu_features();if(!(cpu.avx512f&&cpu.avx512vl&&cpu.avx512bw&&cpu.avx512dq))return 77;
  CompiledRule cr(parse_rule("B3/S2-i34q"),cpu);if(!detail::center_orbit_toggle(cr.orbit_table())||!all_truth_rows(cr.spec()))return 10;
  std::mt19937_64 rng(873012);constexpr int N=280;std::vector<Inputs> in(N);
  for(int i=0;i<N;++i){
    Inputs& x=in[i];x.lanes=1+i%8;int regime=i%7;
    for(auto& z:x.has)z=uint8_t(rng()&1);
    for(int y=0;y<64;++y)for(int l=0;l<8;++l){
       uint64_t v=rng();
       if(regime==0)v=0;
       if(regime==1)v&=rng()&rng();
       if(regime==2)v&=rng()&rng()&rng()&rng()&rng();
       if(regime==3 && y!=0 && y!=63)v&=0xc000000000000003ull;
       if(regime==4 && (y<18||y>37))v=0;
       if(regime==5)v=(((y+l)%8)==0)?(1ull<<(rng()&63)):0;
       x.core[y*8+l]=l<x.lanes?v:0;
    }
    for(int y=0;y<48;++y)for(int l=0;l<8;++l)
       x.old[8*y+l]=(regime<3?(rng()&kMask48):((x.core[(8+y)*8+l]>>8)&kMask48));
  }
  if(std::getenv("GOLX_EXPERIMENTAL_OR48"))return 11;
  Tile48BatchOut a{},b{};
  for(const Inputs& x:in){
    for(int f=0;f<2;++f){
       auto c=cpu;if(f)c.avx512vpopcntdq=false;
       eval_tile48_8gen_generic<8>(cr,c,false,x.core,x.old,x.has.data(),x.lanes,a);
       detail::center_orbit_tile48(x.core,x.old,x.has.data(),x.lanes,b);
       if(!same(a,b,x.lanes)){std::fprintf(stderr,"CPU mode %d mismatch index %td\n",f,&x-in.data());return 1;}
    }
  }
  std::printf("%d causal cones including both CPU diff dispatch paths; random, blank, sparse, rim, P2 contracts all exact.\n",N);
  for(int v=0;v<2;++v){
    double t[2]{};auto c=cpu;if(v)c.avx512vpopcntdq=false;
    for(int round=0;round<6;++round)for(int z=0;z<2;++z){
       const int which=z^(round&1);const auto t0=std::chrono::steady_clock::now();uint64_t hash=0;
       for(int k=0;k<4;++k)for(const auto& x:in){
         if(which)detail::center_orbit_tile48(x.core,x.old,x.has.data(),x.lanes,b);
         else eval_tile48_8gen_generic<8>(cr,c,false,x.core,x.old,x.has.data(),x.lanes,b);
         hash^=b.diff_all[k]+b.new_pop[0];}
       asm volatile("" : "+r"(hash)::"memory");
       if(round)t[which]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    }
    std::printf("vpop=%d reference %.6f opt %.6f ratio %.4f (synthetic tile cones only)\n",int(c.avx512vpopcntdq),t[0],t[1],t[0]/t[1]);
  }
}
