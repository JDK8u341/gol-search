"""Replay actual source/host consumption and fallback using an AVX-oracle-created wire packet. Never a hardware result."""
from pathlib import Path
import argparse,os,subprocess,sys,gzip,re
a=argparse.ArgumentParser();a.add_argument('tree',type=Path);a.add_argument('cpu_static_lib',type=Path);a.add_argument('out',type=Path);a.add_argument('capture',type=Path);t=a.parse_args()
root=t.tree.resolve();o=t.out.resolve();o.mkdir(parents=True,exist_ok=True);h=root/'tests/resident24_forward';old=root/'tests/resident24_batch';r=root/'src/cuda/resident24'
raw=t.capture.read_bytes();p=o/'capture.bin';p.write_bytes(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
opts=['c++','-O3','-DNDEBUG','-std=c++20','-ffunction-sections','-fdata-sections','-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(h),'-I'+str(r),'-I'+str(root/'include'),'-I'+str(root/'src/engines')]
src=(old/'replay.cpp').read_text();src='#include "qa_provider.hpp"\n'+src
src=src.replace('        cb(v);','''        auto mode=std::getenv("GOLX_QA_FORWARD");void*prov=nullptr;
        if(mode&&std::strcmp(mode,"none")){prov=fqa::make(v.b2_headers,v.n_b2_items,data.data(),data.size()/4,ships.data(),ships.size(),25000,false,true,1024,mode);v.prefix_context=prov;v.read_prefix=&fqa::read;}
        cb(v);if(prov)fqa::release(prov);v.prefix_context=nullptr;v.read_prefix=nullptr;''');(o/'replay.cpp').write_text(src)
objs=[]
from concurrent.futures import ThreadPoolExecutor
def one(z):
 name,f,more=z;obj=o/(name+'.o')
 subprocess.run([*opts,*more,'-c',f,'-o',obj],check=True);return obj
with ThreadPoolExecutor(max_workers=2) as ex:objs=list(ex.map(one,[('ref',h/'native_expected.cpp',['-Drun_soup_search=reference_unused_search']),('app',o/'replay.cpp',[]),('pool',old/'pool_mock.cpp',[]),('provider',h/'qa_provider_cpu.cpp',[]),('engine',root/'src/engines/soup_engine.cpp',[])]))
exe=o/'test';subprocess.run(['c++','-Wl,--gc-sections',*objs,t.cpu_static_lib.resolve(),'-pthread','-o',exe],check=True)
for samples in ('0','1'):
 gold=None
 for mode in ('none','normal','lost','cap'):
  env=dict(os.environ,GOLX_QA_FORWARD=mode,GOLX_GPU_RESIDENT24='0' if mode=='none' else '192',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_GPU_RESIDENT24_CARRY='1',GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_RESIDENT_STATS='1',GOLX_ORACLE_ALL_SAMPLES=samples)
  x=subprocess.run([exe,p,'2'],text=True,capture_output=True,env=env);(o/(samples+'-'+mode+'.log')).write_text(x.stderr)
  if x.returncode:print(x.stderr[-3000:]);sys.exit(x.returncode)
  if gold is None:gold=x.stdout
  else:assert gold==x.stdout,(samples,mode)
  counts=re.findall(r'FORWARD_CPU_TRANSPORT accepted=(\d+) dropped=(\d+) refused=(\d+) over256=(\d+)',x.stderr)
  applied=[tuple(map(int,z)) for z in re.findall(r'GOLX_FORWARD_APPLIED jobs=(\d+) waves=(\d+) beyond256=(\d+)',x.stderr)]
  if mode=='normal':assert sum(z[0] for z in applied)==38 and sum(z[1] for z in applied)==8864,(mode,counts,applied)
  if mode=='lost':assert counts and int(counts[0][1])==38 and not applied
  if mode=='cap':assert counts and sum(z[0] for z in applied)==int(counts[0][0])>0 and int(counts[0][2])>0
  print(samples,mode,counts,applied,'same complete normalized output',flush=True)
