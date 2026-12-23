"""Build a soup-only unscored NVTX side executable without modifying production source.
Preserves compile-time resident24's source-local macro and the exact existing CUDA objects.
"""
from pathlib import Path
import re,shlex,subprocess,sys
def build(tree,out):
 t=Path(tree).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 b=next(x for x in (t/'build',t/'build-cpu') if (x/'CMakeFiles/golx.dir/link.txt').is_file());s=(t/'src/engines/soup_engine.cpp').read_text()
 marks=r'''
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define HAS_V3_NVTX 1
#else
#define HAS_V3_NVTX 0
#endif
#include <cstdio>
#include <time.h>
namespace {double vstage_wall(){timespec ts{};clock_gettime(CLOCK_MONOTONIC,&ts);return double(ts.tv_sec)+double(ts.tv_nsec)*1e-9;}
struct VStageMark{const char* name;double from;explicit VStageMark(const char* n):name(n),from(vstage_wall()){
#if HAS_V3_NVTX
nvtxRangePushA(n);
#endif
std::fprintf(stderr,"V3STAGE B %s %.9f\n",n,from);}
~VStageMark(){
#if HAS_V3_NVTX
nvtxRangePop();
#endif
std::fprintf(stderr,"V3STAGE E %s %.9f\n",name,vstage_wall());}};}
'''
 def append(old,new):
  nonlocal s
  if s.count(old)!=1:raise ValueError((old,s.count(old)))
  s=s.replace(old,old+new)
 append('const auto t0 = std::chrono::steady_clock::now();','\n    VStageMark full("golx.soup.engine");')
 append('auto on_view = [&](const cuda::GpuSoupChunkView& view) {','\n                VStageMark callback("golx.soup.on_view");')
 flag=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=[v for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+k+r' = ?(.*)$',flag,re.M)] if m for v in shlex.split(m[1])]
 cm=(b/'CMakeCache.txt').read_text();cuda='GOLX_ENABLE_CUDA:BOOL=ON' in cm;resident='GOLX_EXPERIMENTAL_RESIDENT24:BOOL=ON' in cm and cuda
 if resident:cfg+=['-DGOLX_HAS_RESIDENT24=1']
 if cuda:marks+='#if !HAS_V3_NVTX\n#error CUDA V3 timeline needs nvtx3/nvToolsExt.h\n#endif\n'
 src=out/'soup.cpp';obj=out/'soup-time.o';src.write_text(marks+s)
 link=[v for v in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not v.startswith('-Wl,--dependency-file=')];subprocess.run([link[0],*cfg,'-I'+str(t/'src/engines'),'-c',src,'-o',obj],cwd=b,check=True)
 link.insert(link.index('-o'),str(obj));link[link.index('-o')+1]=str(out/'golx-v3-timeline')
 subprocess.run(link,cwd=b,check=True);print('timeline side build, CUDA',cuda,'resident',resident)
if __name__=='__main__':build(*sys.argv[1:])
