"""Full original source replay and direct physical producer check. The input capture is regenerated at the GPU; this script does not transfer it.
Usage: python check.py TREE MATCHING_BUILD OUT handoff.gz nvcc [--cpu | --compile-only]
"""
from pathlib import Path
import gzip,os,re,shlex,subprocess,sys
here=Path(__file__).resolve().parent
tree,b,out,record=map(lambda a:Path(a).resolve(),sys.argv[1:5]);nvcc=sys.argv[5]
out.mkdir(exist_ok=True,parents=True);raw=record.read_bytes();f=out/'input.bin';f.write_bytes(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
link0=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link0=[v for v in link0 if not v.startswith('-Wl,--dependency-file=')]
from shutil import which
kit=Path(which(nvcc) or nvcc).resolve().parent.parent
kitflags=['-L'+str(kit/'lib64'),'-L'+str(kit/'lib'),'-L'+str(kit/'targets/x86_64-linux/lib'),'-Wl,-rpath,'+str(kit/'lib'),'-Wl,-rpath,'+str(kit/'lib64'),'-lcudart','-pthread','-ldl']
r=tree/'src/cuda/resident24';cpp=tree/'src/engines/soup_engine.cpp'
extra=['-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(r),'-I'+str(tree/'src/engines'),'-I'+str(tree/'include'),'-I'+str(here)]
def cc(src,dst):subprocess.run([link0[0],*extra,*cfg,'-ffunction-sections','-fdata-sections','-c',src,'-o',dst],cwd=b,check=True)
def cu(src,dst):subprocess.run([nvcc,'-O3','-std=c++17','-arch=sm_75',*extra,'-c',src,'-o',dst],check=True)
def link(obj,name):
 l=link0[:];i=next(i for i,x in enumerate(l) if 'src/cli/main.cpp.o' in x);l[i:i+1]=[str(v) for v in obj];l[l.index('-o')+1]=str(out/name)
 subprocess.run([*l,'-Wl,--gc-sections',*kitflags],cwd=b,check=True)
direct,provider,pool,expected,oc,host,main=[out/(x+'.o') for x in ['direct','provider','pool','expected','oc','host','main']]
cu(r/'producer_prefix.cu',direct);cu(here/'qa_provider.cu',provider);cu(r/'pool24.cu',pool)
cc(here/'native_expected.cpp',expected);cc(here/'oracle.cpp',oc)
# Actual production host + prepared physical messages. First mode never uses a prefix.
replay=(tree/'tests/resident24_batch/replay.cpp').read_text()
replay='#include "qa_provider.hpp"\n'+replay
needle='        cb(v);';assert replay.count(needle)==1
replay=replay.replace(needle,'''        void* prefix=nullptr;const char* mode=std::getenv("GOLX_QA_FORWARD");
        if(mode && std::strcmp(mode,"none")){
          prefix=fqa::make(v.b2_headers,v.n_b2_items,data.data(),unsigned(data.size()/4),
                  ships.data(),unsigned(ships.size()),25000,false,true,1024,mode);
          v.prefix_context=prefix;v.read_prefix=&fqa::read;
        }
        cb(v);
        if(prefix)fqa::release(prefix);v.prefix_context=nullptr;v.read_prefix=nullptr;''')
# Original pool functions run on real T4 in the production transport comparison.
src=out/'replay.cpp';src.write_text(replay);cc(cpp,host);cc(src,main)
link([oc,expected,provider,direct,pool],'actual-prefix');link([main,host,provider,direct,pool],'actual-pipeline')
if '--compile-only' in sys.argv[6:]:print('Linked both complete CUDA/AVX oracles');sys.exit(0)
cmd=[out/'actual-prefix',f]+(['--cpu'] if '--cpu' in sys.argv[6:] else [])
res=subprocess.run(cmd,text=True,capture_output=True);(out/'direct.log').write_text(res.stdout+res.stderr)
for ln in res.stderr.splitlines():
 if ln.startswith(('FORWARD_ORACLE','FORWARD_SOURCE','FORWARD_NATIVE')):print(ln,flush=True)
if res.returncode:print(res.stderr[-3000:],flush=True);sys.exit(res.returncode)
if '--cpu' in sys.argv[6:]:sys.exit(0)
for samples in ['0','1']:
 gold=None
 for mode in ['none','normal','lost','cap']:
  env=dict(os.environ,GOLX_QA_FORWARD=mode,GOLX_GPU_RESIDENT24='0' if mode=='none' else '192',
    GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_GPU_RESIDENT24_CARRY='1',
    GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_RESIDENT_STATS='1',GOLX_ORACLE_ALL_SAMPLES=samples)
  q=subprocess.run([out/'actual-pipeline',f,'2'],env=env,text=True,capture_output=True);(out/(samples+'-'+mode+'.log')).write_text(q.stderr)
  if q.returncode:print(q.stderr[-2400:],flush=True);sys.exit(q.returncode)
  if gold is None:gold=q.stdout
  else:assert q.stdout==gold,(samples,mode,'entire original census/sample output')
  obs=[tuple(map(int,z)) for z in re.findall(r'FORWARD_SOURCE accepted=(\d+) acquired_lost=(\d+) refused=(\d+) beyond256=(\d+) original_immutable=(\d+)',q.stderr)]
  applied=[tuple(map(int,z)) for z in re.findall(r'GOLX_FORWARD_APPLIED jobs=(\d+) waves=(\d+) beyond256=(\d+)',q.stderr)]
  if mode!='none':assert len(obs)==1 and obs[0][4]==1,(mode,obs)
  if mode in ('normal','cap'):assert sum(z[0] for z in applied)==obs[0][0]>0 and sum(z[2] for z in applied)>0,(mode,obs,applied)
  if mode=='lost':assert obs[0][1]==38 and not applied,(mode,obs,applied)
  if mode=='normal':assert obs[0][0]==38 and sum(z[1] for z in applied)==8864,(mode,obs,applied)
  if mode=='cap':assert obs[0][0]+obs[0][2]==38 and obs[0][2]>0,(mode,obs)
  print('TRANSPORT',samples,mode,obs,applied,'full original output identical',flush=True)
