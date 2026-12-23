#!/usr/bin/env python3
"""Prove both source projections of the joint experiment. Offline, read-only inputs.
Usage: python verify_projection.py V6A V6A_PLUS_PRODUCER V6A_PLUS_CPU64 JOINT
Each directory must contain the complete, unmodified source checkout. The new
joint tests are the only omitted tracked source paths. No device is required.
"""
import difflib, hashlib, subprocess, sys, tempfile
from pathlib import Path
if len(sys.argv)!=5: raise SystemExit(__doc__)
A,P,R,C=(Path(x).resolve() for x in sys.argv[1:])
K='src/engines/soup_engine.cpp'
def read(d):return (d/K).read_text()
def sha(x):return hashlib.sha256(x).hexdigest()
def only(s,old,new):
 if s.count(old)!=1:raise ValueError(('absent or ambiguous source anchor',s.count(old),old[:90]))
 return s.replace(old,new)
def manifest(root):
 files=[root/'CMakeLists.txt',root/'README.md',root/'README.zh-CN.md',root/'LICENSE',root/'.gitignore']
 for scope in ('src','include','scripts','docs','tests'):files.extend((root/scope).rglob('*'))
 return {str(f.relative_to(root)):sha(f.read_bytes()) for f in files if f.is_file() and
         '__pycache__' not in f.parts and f.suffix!='.pyc' and not ({'resident24_joint','resident24_mixed'} & set(f.relative_to(root).parts))}
def changes(a,b):return {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
am,pm,rm,cm=map(manifest,(A,P,R,C));pd,rd=changes(am,pm),changes(am,rm)
assert (len(pd),len(rd),pd&rd)==(15,6,{K}) and changes(am,cm)==pd|rd
assert all(cm[k]==pm[k] for k in pd-{K}) and all(cm[k]==rm[k] for k in rd-{K})
assert all(m[K]==h for m,h in [(am,'13c10f9f8591e4e391a9002d2add898c2f7842ec1fb3b164e48a5512b69eec11'),(pm,'f82125428cf4ddb6baccbf9e44ced584971877aa51f1e03559c385fbffd0cf6f'),(rm,'b57c96912f0443be0fa927483e922631dfc47acdef6b8c0ee624f662804a968d')])
p=read(P);start=p.index('                                bool post=false;r24::Gate reason=r24::Gate::capacity;',p.index('} else if (f & cuda::GPU_SOUP_PROMOTE_CPU_256)'));stop=p.index('                                if(r_count==size_t(r_size)',start);block=p[start:stop];p0=only(p,block,'')
s=read(C)
for old,new in [
 ('{auto& g=j.g;g.load_64x64','{g.load_64x64'),
 ('admit_native([&](ResidentJob& j){g.load_64x64','admit_native([&](FastSparseGrid24& g){g.load_64x64'),
 ('admit_native([&](ResidentJob& j){\n                                    auto& g=j.g;\n','admit_native([&](FastSparseGrid24& g){\n'),
 ('auto& j=r24jobs[slot];j.fresh=true;load(j);','auto& j=r24jobs[slot];j.fresh=true;load(j.g);'),
 ('                                    attach_gpu_peeled_gliders_24(g,view,h);\n'+''.join('    '+x for x in block.splitlines(keepends=True))+'                                });','                                    attach_gpu_peeled_gliders_24(g,view,h);\n                                });')]:
 s=only(s,old,new)
for removed,side,want in [('producer',p0,read(R)),('cpu64',read(R),p0)]:
 with tempfile.TemporaryDirectory() as td:
  t=Path(td);f=t/K;f.parent.mkdir(parents=True);f.write_text(s)
  patch=''.join(difflib.unified_diff(read(A).splitlines(keepends=True),side.splitlines(keepends=True),fromfile='a/'+K,tofile='b/'+K))
  subprocess.run(['git','apply','--no-index','-R','-'],input=patch,text=True,cwd=t,check=True)
  q=f.read_text();assert q==want
  if removed=='cpu64':
   pos='                                attach_gpu_peeled_gliders_24(j.g,view,h);\n';q=only(q,pos,pos+block);assert q==p
  print('removed '+removed+': exact full other host TU '+sha(q.encode()))
print('20-path union; every non-overlapping source file is also identical.')
