"""Build a side executable for unscored, sampled inclusive timing inside G4/G5/G6 verification.
Sums are over worker intervals and include nesting; not engine wall times. Does not modify any source.
"""
from pathlib import Path
import re,shlex,subprocess,sys
def build(tree,out):
 t=Path(tree).resolve();out=Path(out).resolve();out.mkdir(exist_ok=True,parents=True);b=next(p for p in(t/'build',t/'build-cpu') if (p/'CMakeFiles/golx.dir/link.txt').is_file())
 f=t/'src/engines/gun_engine.cpp';s=f.read_text()
 pre=r'''
#include <atomic>
#include <array>
#include <chrono>
#include <cstdio>
namespace {constexpr const char *ggnames[]={"strict_verify","pure_ship_fallback","strip_outward","peel_inert","phase_adjust","probe_core","filter_core_halo","is_pop_settled","sim_advance","sim_delay","probe_step","extract_components","compact_motion","gpu_narrow","gpu_wide","make_seeds"};
struct GunSums {std::atomic<unsigned long long> ct[16]{},ns[16]{},samp[16]{};~GunSums(){for(int i=0;i<16;i++)if(ct[i])std::fprintf(stderr,"GUN_STAGE_V %s %llu %llu %llu\n",ggnames[i],ct[i].load(),samp[i].load(),ns[i].load());}};
static GunSums gg;struct GunPerThread {unsigned long long ct[16]{},ns[16]{},samp[16]{};~GunPerThread(){for(int i=0;i<16;i++)if(ct[i]){gg.ct[i].fetch_add(ct[i],std::memory_order_relaxed);gg.ns[i].fetch_add(ns[i],std::memory_order_relaxed);gg.samp[i].fetch_add(samp[i],std::memory_order_relaxed);}}};
static thread_local GunPerThread gl;
struct GunSpan {int id;bool take;std::chrono::steady_clock::time_point start;GunSpan(int i,int mask):id(i),take((gl.ct[i]++&mask)==0){if(take){gl.samp[i]++;start=std::chrono::steady_clock::now();}}~GunSpan(){if(take)gl.ns[id]+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();}};
} 
'''
 def rep(a,b,n=1):
  nonlocal s
  assert s.count(a)==n,(a,s.count(a));s=s.replace(a,b)
 for idx,sig,mask in [(0,'bool verify_gun_with_options(',0),(1,'PureShipInfo detect_pure_spaceship(',7),(2,'auto strip_outward_ships =',7),(3,'auto peel_inert_bystanders =',0),(4,'auto try_phase_adjust_and_verify =',0),(5,'auto probe_core =',7),(6,'bool check_grid_core_and_halo(',127),(7,'auto is_pop_settled =',63),(15,'std::vector<std::array<uint64_t, 64>> build_reaction_seeds(',0)]:
  assert s.count(sig)==1,(sig,s.count(sig));i=s.index('{',s.index(sig))+1;s=s[:i]+'\nGunSpan gspan('+str(idx)+','+str(mask)+');\n'+s[i:]
 for idx,cmd,mask in [(8,'sim.step(1);',127),(9,'sim.step();',127),(10,'probe.step();',127)]:
  rep('            '+cmd,'            {GunSpan gstep('+str(idx)+','+str(mask)+');'+cmd+'}')
 for idx,cmd,mask in [(11,'extract_moore_components(grid)',15),(12,'detail::compact_motion(pattern,compiled,32,ct.si.dx,ct.si.dy)',63),(13,'cuda::possible_gun_core_cuda(gpu_plan,cores,lo,hi,cert)',0),(14,'cuda::possible_wide_gun_core_cuda(gpu_plan,wide,lo,hi,cert)',0)]:
  rep(cmd,'([&](){GunSpan gs('+str(idx)+','+str(mask)+');return '+cmd+';}())')
 c=out/'gun.cpp';c.write_text(pre+s);fm=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();opts=[v for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+k+r' = ?(.*)$',fm,re.M)] if m for v in shlex.split(m[1])]
 link=[v for v in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not v.startswith('-Wl,--dependency-file=')];o=out/'probe.o';subprocess.run([link[0],*opts,'-I'+str(f.parent),'-c',c,'-o',o],cwd=b,check=True);link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(out/'golx-probe');subprocess.run(link,cwd=b,check=True)
if __name__=='__main__':build(*sys.argv[1:])
