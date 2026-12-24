"""Offline multi-stage actual-hand-off replay and per-record parity. Not a full T4 benchmark.
usage: python handoff.py TREE BUILD OUT INPUT.gz
"""
from pathlib import Path
import os,subprocess,re,shlex,gzip,sys,statistics,hashlib
tree,b,out,inp=map(lambda s:Path(s).resolve(),sys.argv[1:5])
out.mkdir(exist_ok=True,parents=True);f=out/'g2.bin';raw=inp.read_bytes();f.write_bytes(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
cfg=['-I'+str(tree/'include'),*sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',flags,re.M)) else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])]
link=[v for v in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not v.startswith('-Wl,--dependency-file=')]
for n,src in zip(('host','replay'),(tree/'src/engines/soup_engine.cpp',tree/'tests/orbit48/handoff.cpp')):
 subprocess.run([link[0],*cfg,'-DGOLX_HAS_CUDA=1','-I'+str(tree/'src/engines'),'-c',src,'-o',out/(n+'.o')],cwd=b,check=True)
i=next(i for i,x in enumerate(link) if 'src/cli/main.cpp.o' in x);link[i:i+1]=[str(out/'host.o'),str(out/'replay.o')];exe=out/'replay';link[link.index('-o')+1]=str(exe);subprocess.run(link,cwd=b,check=True)
if '--compile-only' in sys.argv:sys.exit(0)
for threads in (1,2):
 for no_v in (False,True):
  ref=None;times=[[],[]]
  for r in range(6):
   for w in (r&1,1-(r&1)):
    env=dict(os.environ,GOLX_EXPERIMENTAL_OR48=str(w))
    if no_v:env['GOLX_REPLAY_NO_VPOPCNT']='1'
    else:env.pop('GOLX_REPLAY_NO_VPOPCNT',None)
    res=subprocess.run([exe,f,str(threads)],text=True,capture_output=True,env=env,check=True)
    data=sorted(res.stdout.splitlines())
    if ref is None:ref=data
    assert ref==data,(r,w,no_v)
    if r:times[w].append(float(re.search(r'only ([0-9.]+)s',res.stderr)[1]))
  med=[statistics.median(x) for x in times]
  print('actual handoffs CPU-only replay: threads',threads,'no_vpop',no_v,'origin/current medians',med,'ratio',med[0]/med[1],'records+codes',len(ref),'digest',hashlib.sha256('\n'.join(ref).encode()).hexdigest(),flush=True)
