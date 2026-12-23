"""Unscored full native gate differential, original cold scope and input. No raw records exported.
Usage: python3 scripts/check-sparse48-native.py EXISTING_CUDA_BUILD [optional seed].
Original flags (incl. OR48 / fleet) may be inherited; this forces the opt-in feature being audited.
"""
from pathlib import Path
import re,shlex,sys,subprocess as sp,os,tempfile
root=Path(__file__).resolve().parents[1];build=Path(sys.argv[1]).resolve();seed=sys.argv[2] if len(sys.argv)>2 else 'gpubench_tlife_'
flags=(build/'CMakeFiles/golx_lib.dir/flags.make').read_text();opts=[a for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+k+r' = ?(.*)$',flags,re.M)] if m for a in shlex.split(m[1])]
extra=re.search(r'^# Custom defines: .*?/soup_engine.cpp.o_DEFINES = (.*)$',flags,re.M)
if extra:opts.extend('-D'+x for x in extra[1].split(';') if x)
link=[x for x in shlex.split((build/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
with tempfile.TemporaryDirectory(dir=build) as d:
 d=Path(d);o=d/'verify.o';exe=d/'verify';sp.run([link[0],*opts,'-DGOLX_VERIFY_SPARSE48=1','-I'+str(root/'src/engines'),'-c',str(root/'src/engines/soup_engine.cpp'),'-o',o],cwd=build,check=True)
 link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe);sp.run(link,cwd=build,check=True)
 p=sp.run([exe,'soup','--rule','B3/S2-i34q','--sym','C1','-n','50000','--max-gen','25000','-s',seed,'--backend','gpu','--threads','2','--json',d/'report.json'],cwd=build,env={**os.environ,'GOLX_GPU_SOUP_SPARSE48':'1'},capture_output=True,text=True,check=True)
 matches=[list(map(int,m)) for m in re.findall(r'SPARSE48_NATIVE_PART matched=(\d+) wrong=(\d+) unvisited=(\d+) escaped=(\d+) fixed=(\d+) limit=(\d+) population=(\d+) forced=(\d+)',p.stderr)]
 if len(matches)!=2: raise RuntimeError('missing native worker gate records: '+p.stderr[-1400:]);
 total=list(map(sum,zip(*matches)));ok=total[0]>=250 and total[1]==0 and total[2]==0 and total[3]>0 and total[6]>0 and total[7]>0
 print('SPARSE48_NATIVE_QA',*total,'ok='+str(ok));
 if not ok: print('\n'.join(row for row in p.stderr.splitlines() if row.startswith('SPARSE48_WRONG'))[:1600]);sys.exit(1)
