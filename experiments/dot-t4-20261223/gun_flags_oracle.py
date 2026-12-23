"""Run the production screen API and write its entire source-index -> reason-byte map.
No effect on the official comparison; independent from final record verification.
"""
from pathlib import Path
import sys, subprocess, shlex, re
src=r'''
#include <fstream>
#include <filesystem>
#include <iostream>
#include GUN_SOURCE
static void ck(bool b){if(!b)throw std::runtime_error("invalid flag enumeration");}
int main(int argc,char**argv) {
if(argc!=2)return 1;
std::filesystem::path out(argv[1]);
for(int c=4;c<=6;++c) {
    golx::GunConfig cfg;cfg.symmetry=c==4?"D2_+1":"C1";
    cfg.seed=c==4?"m5_int_gun_":"gpubench_b3s23_gun_";cfg.screen_gen=c==6?256:512;cfg.max_gen=c==6?1024:2048;
    auto rs=golx::parse_rule(c==4?"B3/S2-i34q":"B3/S23");golx::CompiledRule cr(rs);
    auto plan=golx::cuda::build_gpu_rule_plan(cr);auto ships=golx::cuda::build_gpu_ship_peel_table(cr);
    std::vector<std::array<uint64_t,64>> seeds;
    if(c==6) {cfg.mode=golx::GunMode::Reaction;cfg.input_rle="24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!";
      seeds=golx::build_reaction_seeds(cfg,rs,cr);std::ofstream f(out/"G6-seeds.bin",std::ios::binary);
      f.write(reinterpret_cast<const char*>(seeds.data()),seeds.size()*sizeof(seeds[0]));ck(f.good());}
    size_t n=c==6?seeds.size():32768;
    for (int scheme=0;scheme<2;++scheme) {
      const size_t step=scheme==0?n:((n+2)/3);
      std::vector<unsigned char> regs(n);
      for(size_t off=0;off<n;off+=step) {
        size_t k=std::min(step,n-off);
        if(c==6) {std::vector<uint8_t> hit;ck(golx::cuda::screen_guns_reaction_cuda_ptr(plan,seeds.data()+off,k,cfg.screen_gen,cfg.max_gen,cfg.min_period,cfg.max_period,&ships,hit));
          ck(hit.size()==k);std::copy(hit.begin(),hit.end(),regs.begin()+off);
        } else {
          golx::cuda::CudaGunSoupRequest q;q.start_idx=off;q.count=k;q.seed_prefix=cfg.seed;q.symmetry=cfg.symmetry;q.use_hashsoup=true;
          q.prng_seed_hash=golx::compute_seed_hash(cfg.seed);q.width=cfg.width;q.height=cfg.height;q.density_pct=cfg.density_pct;
          q.screen_gen=cfg.screen_gen;q.max_gen=cfg.max_gen;q.min_period=cfg.min_period;q.max_period=cfg.max_period;q.ship_table=&ships;
          std::vector<golx::cuda::CudaGunCandidateHit> hit;ck(golx::cuda::screen_guns_soup_cuda(plan,q,hit));
          uint64_t last=0;bool first=true;for(auto v:hit) {ck(v.source_index>=off&&v.source_index<off+k&&(first||v.source_index>last)&&v.reason_flags);
            ck(!regs[v.source_index]);regs[v.source_index]=v.reason_flags;last=v.source_index;first=false;}
        }
      }
      std::ofstream f(out/("G"+std::to_string(c)+"-flags-"+std::to_string(scheme)+".bin"),std::ios::binary);f.write(reinterpret_cast<const char*>(regs.data()),regs.size());ck(f.good());
      std::cout<<c<<" scheme="<<scheme<<" n="<<n<<" positive="<<std::count_if(regs.begin(),regs.end(),[](auto x){return x!=0;})<<'\n';
    }
}
}
'''
def build(tree,out):
    tree=Path(tree).resolve();build=tree/'build';out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    f=out/'flags.cpp';f.write_text(src);o=out/'flags.o';exe=out/'golx-flag-oracle'
    flags=(build/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    ln=shlex.split((build/'CMakeFiles/golx.dir/link.txt').read_text());ln=[a for a in ln if not a.startswith('-Wl,--dependency-file=')]
    subprocess.run([ln[0],*cfg,'-DGUN_SOURCE="'+str(tree/'src/engines/gun_engine.cpp')+'"','-c',f,'-o',o],cwd=build,check=True)
    ln[next(i for i,x in enumerate(ln) if x.endswith('main.cpp.o'))]=str(o);ln[ln.index('-o')+1]=str(exe)
    subprocess.run(ln,cwd=build,check=True);return exe
if __name__=='__main__':
    out=Path(sys.argv[2]).resolve();exe=build(sys.argv[1],out);subprocess.run([exe,out],check=True)
