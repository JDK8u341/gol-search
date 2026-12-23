#!/usr/bin/env python3
"""Non-scoring independent CLI/clock/recovery regression (GNU/Linux, C++20).

  python3 scripts/check-soup-cli-preprobe.py PRISTINE_486_TREE CANDIDATE_TREE CANDIDATE_CPU_RELEASE_BUILD

The corresponding native release CTests exercise the real API. This separate
test recompiles each actual CLI and engine, injects only a test CUDA interface,
forwards every parse/CPU compile/search through the true implementation, and
checks both the visible result and event sequence. It never queries a real GPU,
warms a scored executable or reports a performance result.
"""
import os,sys,re,subprocess,tempfile,pathlib,hashlib
if not __debug__: raise SystemExit('Assertions are mandatory: run python without -O')
if len(sys.argv)!=4:raise SystemExit(__doc__)
base,src,build=[pathlib.Path(x).resolve() for x in sys.argv[1:]]
cache=(build/'CMakeCache.txt').read_text()
if not (re.search(r'^GOLX_ENABLE_CUDA:BOOL=OFF$',cache,re.M) and
        re.search(r'^CMAKE_BUILD_TYPE:STRING=Release$',cache,re.M) and
        re.search(r'^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$',cache,re.M)[1]==str(src)):
 raise SystemExit('Supply the matching candidate CPU-only Release build as the native support archive.')
pins={'src/cli/main.cpp': '5fde36e6f294534977ad4184b4e8a9edbb4e4b76a6568f9c593c299185ac3bd8', 'src/engines/soup_engine.cpp': '13c10f9f8591e4e391a9002d2add898c2f7842ec1fb3b164e48a5512b69eec11', 'include/golx/engines/soup_engine.hpp': 'd00c34753a49e38e5a559540a8f6edc258552fa8de87f5365fe230e736f71e51'}
if any(hashlib.sha256((base/f).read_bytes()).hexdigest()!=sha for f,sha in pins.items()):
 raise SystemExit('Reference CLI/engine differs from the pinned 486dfd72 reference.')
if (build/'libgolx_lib.a').is_file()==False:raise SystemExit('Build golx_lib first')
tmp=tempfile.TemporaryDirectory(prefix="golx-preprobe-audit-");q=pathlib.Path(tmp.name)
cxx=os.environ.get('CXX','c++')
abi=['_ZN4golx10parse_ruleERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE','_ZN4golx12CompiledRuleC1ERKNS_8RuleSpecERKNS_11CpuFeaturesE','_ZN4golx15run_soup_searchERKNS_10SoupConfigERKNS_8RuleSpecERKNS_12CompiledRuleE']
def obj(tr,f,name):
 o=q/(name+'.o');subprocess.run([cxx,'-std=c++20','-O3','-DNDEBUG','-DGOLX_HAS_CUDA=1','-I'+str(tr/'include'),'-c',str(f),'-o',str(o)],check=True);return o
audit=obj(src,src/'tests/support/soup_cli_preprobe_audit.cpp','audit')
for side,tr in [('base',base),('candidate',src)]:
 main=obj(tr,tr/'src/cli/main.cpp',side+'-main');engine=obj(tr,tr/'src/engines/soup_engine.cpp',side+'-engine')
 subprocess.run([cxx,str(main),str(engine),str(audit),*['-Wl,--wrap='+f for f in abi],str(build/'libgolx_lib.a'),'-pthread','-o',str(q/('audit-'+side))],check=True)
ENV='GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES';CON='CUDA_DEVICE_MAX_CONNECTIONS';COPY='CUDA_DEVICE_MAX_COPY_CONNECTIONS';NA='<unset>'
flags={'GOLX_GPU_FIXED_PROBE':'1','GOLX_GPU_FIXED_WIDE':'1','GOLX_GUN_COMPACT_MOTION':'1','GOLX_GPU_PARK_WAITS':'1','GOLX_GPU_RESIDENT24':'192','GOLX_GPU_RESIDENT24_ASSIST':'1','GOLX_EXPERIMENTAL_OR48':'1','GOLX_GUN_REACTION_CP_MEMO':'1','GOLX_GPU_RESIDENT24_REFILL':'1','GOLX_GPU_RESIDENT24_PEEL':'1','GOLX_GPU_RESIDENT24_WAKE':'1','GOLX_GPU_SOUP_FLEET':'1','GOLX_GUN_FLIGHT':'1','GOLX_GUN_FLIGHT_MIXED':'1','GOLX_GUN_STREAM_SPLICE':'1','GOLX_GPU_SOUP_SPARSE48':'1','GOLX_GUN_CLI_SINGLE_QUEUE':'1'}
def call(side,args,env):
 p=q/'qtrace';p.write_text('')
 ee={k:v for k,v in os.environ.items() if not (k in [CON,COPY,'GOL_DESKTOP_PROGRESS','GOLX_SOUP_CLI_TWO_QUEUES',ENV] or k.startswith('GOLX_Q_'))}
 ee.update(flags);ee.update({ENV:'1','GOLX_Q_TRACE':str(p),'GOLX_Q_INTERLEAVE':'1'});ee.update(env)
 r=subprocess.run([q/('audit-'+side),*args],env=ee,capture_output=True,text=True,timeout=100)
 events=[v.split('\t') for v in p.read_text().splitlines()]
 et=[l for l in r.stderr.splitlines() if not l.startswith('@qa ')]
 # progress timestamps can add repeated snapshots; preserve first/last values and
 # warning/LUT/error order. Tiny control workloads avoid time-based drift.
 return r.returncode,r.stdout,'\n'.join(et),events,r.stderr.splitlines()
def norm(s):return re.sub(r'\b(elapsed|rate)=[\d.]+',r'\1=TIMING',s)
def soup(rule='B3/S2-i34q',n=8193,mg=25000,backend=('--backend','gpu')):
 return ['soup','--rule',rule,'-n',str(n),'--max-gen',str(mg),'--threads','2','--seed','preprobe-native-qa',*backend]
jobs=[]
def add(name,args,two=False,early=True,env=None):jobs.append((name,args,two,early,env or {}))
for flag,ask in [(('--backend','gpu'),True),(('--gpu',),True),(('--backend','auto'),True),(('--backend','cpu'),False),((),False)]:add('backend:'+str(flag),soup(n=8193 if ask else 5,backend=flag),ask,ask)
add('G1',soup('B3/S23',100000,25000))
add('G2',soup('B3/S2-i34q',50000,25000),True)
add('G3',soup('B2e3-jnqr8/S234cijrty',2000,1000))
add('other_totalistic',soup('B36/S23',40000,3000),True)
add('other_robdd',soup('B2e3-jnqr8/S234cijrty',50000,25000))
for n in (0,1,8192,8193,32768,32769):add('n'+str(n),soup(n=n),n>8192,n>0)
for g in (0,1,2048,2049):add('max'+str(g),soup(mg=g),g>2048,g>0)
for v in ('','0','01','true'):add('feature'+v,soup(),False,False,{ENV:v})
for name in [CON,COPY]:
 for v in ('','1','2','8','invalid'):add(name+v,soup(),False,False,{name:v})
add('oldflag_not_alias',soup(),False,False,{ENV:'0','GOLX_SOUP_CLI_TWO_QUEUES':'1'})
add('unavailable_explicit',soup(),True,True,{'GOLX_Q_DEVICE':'0'})
add('unavailable_implicit',soup(backend=('--gpu',)),True,True,{'GOLX_Q_DEVICE':'0'})
add('unavailable_auto',soup(backend=('--backend','auto')),True,True,{'GOLX_Q_DEVICE':'0'})
add('runtime_declined',soup(),True,True,{'GOLX_Q_REJECT':'1'})
add('baseline',soup(n=7,backend=('--gpu-baseline',)),False,False)
add('conflict',soup(backend=('--gpu-baseline','--backend','cpu')),False,False)
add('alternating',soup('B0/S23'),False,True,{'GOLX_Q_DEVICE':'0'})
add('syntax',soup('not_a_rule'),False,True,{'GOLX_Q_DEVICE':'0'})
add('unknown_option',soup()+['--bad-option'],False,False)
add('bad_n',soup()+['-n','-1'],False,False);add('invalid_stage',soup()+['--stage-a-gen','-1'],False,False)
add('stage_a_zero',soup()+['--stage-a-gen','0'],True)
add('progress_cli',soup(n=4,mg=2)+['--progress-stream'],False,False,{'GOLX_Q_DEVICE':'0'})
add('progress_env',soup(n=4,mg=2),False,False,{'GOL_DESKTOP_PROGRESS':'1','GOLX_Q_DEVICE':'0'})
for fault in ('parse','compile','first','again','pipeline'):
 add('throw_'+fault,soup(),fault not in ('parse','compile'),True,{'GOLX_Q_THROW':fault,'GOLX_Q_DEVICE':'0' if fault in ('parse','compile') else '1'})
add('throw_compile_progress',soup(n=4,mg=2)+['--progress-stream'],False,False,{'GOLX_Q_THROW':'compile','GOLX_Q_DEVICE':'0'})
report=[]
for name,args,two,early,env in jobs:
 a=call('base',args,env);b=call('candidate',args,env)
 assert a[0]==b[0] and norm(a[1])==norm(b[1]) and a[2]==b[2],(name,'visible mismatch',a[:3],b[:3])
 orig=env.get(CON,NA);cpy=env.get(COPY,NA)
 for i,r in enumerate((a,b)):
  rows=r[3];ev=[x[0] for x in rows]
  if not rows:continue
  assert all(x[2]==cpy for x in rows),(name,'copy override',rows)
  if 'first' in ev:
   assert ev.count('first')==1 and ev[-1]=='exit', (name,ev)
   assert rows[ev.index('first')][1]==('2' if i and two else orig) and rows[-1][1]==orig,(name,'first or exit',i,rows)
  if 'enter' in ev:
   assert ev.index('first')<ev.index('enter') and ev.index('parse')<ev.index('enter') and ev.index('compile')<ev.index('enter'),(name,ev)
   assert 'again' not in ev or ev.index('enter')<ev.index('again'),(name,ev)
  assert ev.count('parse')<=1 and ev.count('compile')<=1, (name,'duplicate',ev)
  if 'parse' in ev and 'first'in ev:assert (ev.index('parse')<ev.index('first'))==bool(i and early),(name,i,early,ev)
  if 'compile' in ev and 'first'in ev:assert (ev.index('compile')<ev.index('first'))==bool(i and early),(name,i,early,ev)
  if any(v.startswith('@lut ') for v in r[4]):
   lut=next(idx for idx,v in enumerate(r[4]) if v.startswith('@lut '))
   assert r[4].index('@qa first')<lut<r[4].index('@qa compile'),(name,r[4])
  for e,cap,_,_,_ in rows:
   if i and two and e in ('first','enter','again','pipeline','leave','unwind'):assert cap=='2',(name,rows)
   else:assert cap==orig,(name,e,cap,orig)
 ae=[x[0] for x in a[3] if x[0] not in ('parse','compile')];be=[x[0] for x in b[3] if x[0] not in ('parse','compile')]
 assert ae==be,(name,'extra/missing/relocated CUDA calls',ae,be)
 rank={r[0]:i for i,r in enumerate(b[3])}
 if name in ('G1','G2','G3','syntax','throw_compile','throw_compile_progress','progress_env'):print(name,b[0],[r[:4] for r in b[3][:8]],flush=True)
 report.append({'name':name,'two':two,'early':early,'pristine':[r[0] for r in a[3]],'candidate':[r[0] for r in b[3]]})
print('PREPROBE_CONTROLS_OK',len(report),'cases',sum(r['two'] for r in report),'eligible_two_queue_cases',flush=True)
# Delays do not model a driver. The exact t0/t1 interval must be bracketed
# by our independent monotonic entry/return markers even under CPU contention.
for event in ('parse','compile','first','again','pipeline'):
 pair=[]
 for side in ('base','candidate'):
  r=call(side,soup(),{'GOLX_Q_DELAY':event})
  assert r[0]==0
  rows=r[3];idx={row[0]:i for i,row in enumerate(rows)};t=lambda e:int(rows[idx[e]][4])
  elapsed=float(re.search('elapsed=([.0-9]+)',r[1])[1]);pair.append(elapsed)
  # Four-decimal CLI elapsed rounding plus tiny cross-clock measurement error.
  assert 0<=elapsed<=(t('leave')-t('enter'))*1e-9+.001,(event,side,'outside search bracket')
  assert idx[event]+1<len(rows) and (int(rows[idx[event]+1][4])-t(event))*1e-9>=.145,(event,'missing deliberate delay')
  if event in ('parse','compile','first'):
   assert idx[event]<idx['enter'],(event,'prep moved inside public search')
  else:
   assert idx['enter']<idx[event]<idx['leave'] and elapsed>=.145,(event,'missed timed operation')
 print('PREPROBE_SYNTHETIC_DELAY_OK',event,'unscored',*pair,flush=True)
