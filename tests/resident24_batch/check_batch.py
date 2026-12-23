"""Check actual opt-in full source with 38 captured native handoffs, using real or mock pooled transport.
TREE must contain applied r24 candidate sources; BUILD should hold a matching regular golx library build.
For real T4: python check_batch.py TREE BUILD OUT HANDOFF.GZ --device nvcc
For offline CPU only: --mock, optionally --compile-only on either route.
"""
from pathlib import Path
import gzip,os,re,shlex,subprocess,sys
proto=Path(__file__).resolve().parent;tree=Path(sys.argv[1]).resolve();b=Path(sys.argv[2]).resolve();out=Path(sys.argv[3]).resolve();out.mkdir(exist_ok=True,parents=True)
inp=Path(sys.argv[4]);raw=inp.read_bytes();f=out/'records.bin';f.write_bytes(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
rdir=tree/'src/cuda/resident24'; flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
cpp=tree/'src/engines/soup_engine.cpp';co=out/'host.o';mo=out/'main.o';bo=out/'pool.o';exe=out/'g-batch'
for src,obj in ((cpp,co),(proto/'replay.cpp',mo)):
   subprocess.run([link[0],*cfg,'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(tree/'src/engines'),'-c',src,'-o',obj],cwd=b,check=True)
if '--mock' in sys.argv:
   subprocess.run([link[0],*cfg,'-I'+str(rdir),'-c',proto/'pool_mock.cpp','-o',bo],cwd=b,check=True)
else:
   faultobj=out/'fault.o';subprocess.run([link[0],*cfg,'-I'+str(rdir),'-c',proto/'pool_device_faults.cpp','-o',faultobj],cwd=b,check=True)
   link.insert(link.index('-o'),str(faultobj))
   nvcc=sys.argv[sys.argv.index('--device')+1];subprocess.run([nvcc,'-Dr24_pool_call=r24_real_pool_call','-Dr24_pool_assist=r24_real_pool_assist','-O3','-std=c++17','-arch=sm_75','-c',rdir/'pool24.cu','-o',bo],check=True)
   if not any('cudart' in arg for arg in link):
      from shutil import which
      kit=Path(which(nvcc) or nvcc).resolve().parent.parent;link.extend(['-L'+str(kit/'lib64'),'-L'+str(kit/'lib'),'-L'+str(kit/'targets/x86_64-linux/lib'),'-lcudart','-pthread','-ldl'])
cli=next(a for a in link if 'src/cli/main.cpp.o' in a);link[link.index(cli):link.index(cli)+1]=map(str,(mo,co,bo));link[link.index('-o')+1]=str(exe)
subprocess.run(link,cwd=b,check=True)
if '--compile-only' in sys.argv:print('linked full pooled opt-in candidate');sys.exit(0)
for sample in ['0','1']:
  ref=None;modes=[('0','0'),('32','0'),('8','0'),('32','3'),('32','cap50')] if '--mock' in sys.argv else [('0','0'),('32','0'),('8','0'),('32','lost3'),('32','cap50')]
  for level,fail in modes:
    env=dict(os.environ,GOLX_GPU_RESIDENT24=level,GOLX_MOCK_BATCH_FAIL=fail,GOLX_ORACLE_ALL_SAMPLES=sample,GOLX_RESIDENT_STATS='1')
    if '--assist' in sys.argv and level!='0':env['GOLX_GPU_RESIDENT24_ASSIST']='1'
    if fail=='cap50':env['GOLX_MOCK_TILE_LIMIT']='50'
    if fail=='lost3':env['GOLX_TEST_LOST_DEVICE_REPLY']='3'
    r=subprocess.run([exe,f,'1'],text=True,capture_output=True,env=env,check=True)
    if ref is None:ref=r.stdout
    else:
       assert ref==r.stdout,(level,fail,sample)
       assert ('R24_MOCK calls=' if '--mock' in sys.argv else 'GOLX_R24_BATCH groups=') in r.stderr,'all CPU'
       assert 'fallback:' not in r.stderr
       if fail=='cap50':assert ('R24_DEVICE_CAP refused=' in r.stderr) if '--device' in sys.argv else int(re.search(r'cap=(\d+)',r.stderr)[1])>0
       if fail=='lost3':assert 'R24_DEVICE_LOST acquired=' in r.stderr
    if '--assist' in sys.argv and level=='32' and fail=='0':assert 'GOLX_R24_SPARE quanta=' in r.stderr,'no true native progress'
    print('sample',sample,'level',level,'fail',fail,r.stderr.strip(),flush=True)
