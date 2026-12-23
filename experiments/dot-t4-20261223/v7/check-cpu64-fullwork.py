"""Unscored host-only attribution on an entire original mixed 64/256 G1 pool.
Usage: python check_cpu64_fullwork.py CAND V5 V5_BUILD OUT [--syntax-only | --local-replay CHECK64_BUILD RAW]
CUDA kernels, release binaries, timer and scheduling logic stay untouched. No raw board is exported.
"""
import json,os,re,shlex,subprocess,sys
from pathlib import Path
C,V,B,O=(Path(a).resolve() for a in sys.argv[1:5]);O.mkdir(parents=True,exist_ok=True)
def one(s,q,v):
 assert s.count(q)==1,(q[:70],s.count(q));return s.replace(q,v)
s=(C/'src/engines/soup_engine.cpp').read_text()
q='struct FastSparseGrid24 {';s=one(s,q,q+'\n    bool r64_origin=false,r64_seen_device=false;')
a=s.index(q);z=s.index('    void rehash',a);k='    void reset() {'
s=s[:a]+one(s[a:z],k,k+'r64_origin=r64_seen_device=false;')+s[z:]
q='struct WorkerContext {';s=one(s,q,q+'''
    struct R64Trace {unsigned long long slots=0,direct=0,seengpu=0,tagged=0,accept=0,gpu=0,host=0,assist=0,cap=0,lost=0,tracks=0;
    ~R64Trace(){if(slots||direct)std::fprintf(stderr,"GOLX_R64_MIX slots=%llu direct=%llu seengpu=%llu tagged=%llu accept=%llu gpu=%llu host=%llu assist=%llu cap=%llu lost=%llu added_tracks=%llu\\n",slots,direct,seengpu,tagged,accept,gpu,host,assist,cap,lost,tracks);}} r64m;
''')
q='g.load_64x64(rows,prev,h.gen,soup_idx);});';s=one(s,q,'g.load_64x64(rows,prev,h.gen,soup_idx);g.r64_origin=true;++r64m.slots;});')
q='stage_b_grid24.load_64x64(rows, prev, h.gen, soup_idx);';s=one(s,q,q+'stage_b_grid24.r64_origin=true;++r64m.direct;')
q='g.gen += 4;\n            g.has_prev_odd = true;';s=one(s,q,q+'if(g.r64_origin)++r64m.host;')
q='v.w.run_stage_b_grid24_body<true>(g,false);';s=one(s,q,'auto before64=v.w.r64m.host;'+q+'v.w.r64m.assist+=v.w.r64m.host-before64;')
q='const int ngpu=width-reserved;';s=one(s,q,q+'\n            for(int i=0;i<ngpu;++i)r64m.tagged+=r24jobs[r24batch[i].slot].g.r64_origin;')
q='r24failed=true;fallback();return;\n            }';s=one(s,q,'for(int i=0;i<ngpu;++i)r64m.lost+=r24jobs[r24batch[i].slot].g.r64_origin;'+q)
q='if(a.why==r24::Gate::capacity){run_stage_b_grid24_body<false>(j.g,false);continue;}';s=one(s,q,'''if(j.g.r64_origin){if(a.why==r24::Gate::capacity)++r64m.cap;else{
 ++r64m.accept;r64m.gpu+=a.rounds;r64m.tracks+=a.added;if(a.rounds&&!j.g.r64_seen_device){++r64m.seengpu;j.g.r64_seen_device=true;}}}
                '''+q)
src=O/'mixed.cpp';src.write_text(s)
common=['-I'+str(C/'include'),'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(C/'src/engines')]
if '--syntax-only' in sys.argv:
 subprocess.run(['g++','-std=c++20','-march=native',*common,'-fsyntax-only',src],check=True);print('Validated origin diagnostic TU');sys.exit(0)
flags=(B/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',flags,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
args=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
obj=O/'worker.o';subprocess.run([args[0],*common,*cfg,'-c',src,'-o',obj],cwd=B,check=True)
local='--local-replay' in sys.argv;i=next(i for i,x in enumerate(args) if 'src/cli/main.cpp.o' in x)
if local:
 p=Path(sys.argv[sys.argv.index('--local-replay')+1]).resolve();raw=Path(sys.argv[sys.argv.index('--local-replay')+2]).resolve();args[i:i+1]=[str(p/'loader.o'),str(obj),str(p/'pool.o')]
else:args[i:i]=[str(obj)]
binary=O/'origin-work';args[args.index('-o')+1]=str(binary);subprocess.run(args,cwd=B,check=True)
env=dict(os.environ,GOLX_GPU_R24_CPU64='1',GOLX_GPU_RESIDENT24='192',GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_RESIDENT_STATS='1')
for k in ('GOLX_TEST_LOST_DEVICE_REPLY','GOLX_MOCK_BATCH_FAIL','GOLX_MOCK_TILE_LIMIT','GOLX_R64_FIRST_ORACLE'):env.pop(k,None)
def call(bin,cmd,e,label):
 r=subprocess.run([bin,*cmd],env=e,capture_output=True,text=True,timeout=1800);(O/(label+'.stderr')).write_text(r.stderr)
 if r.returncode:raise RuntimeError((label,r.returncode,r.stderr[-1400:]))
 return r
def counts(stderr):
 t={}
 for l in stderr.splitlines():
  if l.startswith('GOLX_R64_MIX '):
   for k,v in re.findall(r' (\w+)=(\d+)',l):t[k]=t.get(k,0)+int(v)
 return t
baseenv=env.copy();baseenv['GOLX_GPU_R24_CPU64']='0'
if local:
 cmd=[raw,'2'];env['GOLX_ORACLE_ALL_SAMPLES']=baseenv['GOLX_ORACLE_ALL_SAMPLES']='1'
 prior=call(binary,cmd,baseenv,'direct')
 n=(raw.stat().st_size-8)//1032;baseline_waves=counts(prior.stderr)['host']
else:
 sys.path.insert(0,str(V/'scripts'));from compare_revisions import cases
 name,orig=next((n,c)for n,c in cases(False,O) if n.startswith('G1_'));assert orig[orig.index('-n')+1]=='100000'
 cmd=orig+['--backend','gpu','--threads','2','--json',O/'result.json'];bcmd=list(cmd);bcmd[-1]=O/'baseline.json'
 prior=call(B/'golx',bcmd,baseenv,'pristine');tracecmd=list(cmd);tracecmd[-1]=O/'reference-count.json'
 native=call(binary,tracecmd,baseenv,'original-64-counted');nt=counts(native.stderr);n=335
 assert nt['direct']==n and not nt['slots'] and not nt['gpu'] and not nt['tagged']
 baseline_waves=nt['host'];assert baseline_waves==235670
r=call(binary,cmd,env,'mixed')
if not local:
 a,b,c=(json.loads((O/n).read_text()) for n in ('result.json','baseline.json','reference-count.json'))
 for x in (a,b,c):x.pop('elapsed_sec');x.pop('soups_per_sec')
 assert a==b==c and 'GOLX_R24_BATCH groups=' in r.stderr
else:assert sorted(r.stdout.splitlines())==sorted(prior.stdout.splitlines())
t=counts(r.stderr);assert t['slots']==n and not t['direct'] and t['tagged']==t['accept']+t['cap']+t['lost']
assert t['gpu']>0 and t['seengpu']>0 and t['host']>=t['assist'] and t['gpu']+t['host']==baseline_waves
# Ordinary ordering may assign the CPU64 cohort disproportionately to GPU; do not
# invent origin-specific helper progress if genuine assistance used other origins.
assert re.search(r'GOLX_R24_SPARE quanta=[1-9]',r.stderr)
(O/'cpu64-work-counts.json').write_text(json.dumps({'unscored':True,'actual_full_mixed_G1':not local,'independent_native_waves':baseline_waves,'counts':t},sort_keys=True)+'\n')
print('R64_COMPLETE',json.dumps(t,sort_keys=True),flush=True)
