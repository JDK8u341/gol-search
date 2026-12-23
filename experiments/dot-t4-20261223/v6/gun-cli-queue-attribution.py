#!/usr/bin/env python3
"""Unscored V6A + c2a5efc2 availability/timer attribution; fresh CLI processes only.

  python gun-cli-queue-attribution.py build SOURCE EXISTING_RELEASE_BUILD EMPTY_DIR
  python gun-cli-queue-attribution.py capture EMPTY_DIR -- gun --backend gpu ...original eligible arguments...
  python gun-cli-queue-attribution.py capture-ineligible EMPTY_DIR -- soup --backend gpu ...original negative control...
For an ineligible B3 gun/reaction, capture-ineligible also accepts gun arguments.
On a CPU-only build, append --cpu-control to 'build' to test marker semantics and
the actual no-device fallback (clearly labeled, never a hardware measurement).
GNU Makefiles / ELF linker. Never edits or scores the production executable.
The source of is_cuda_available() is pinned: its sole device call is cudaGetDeviceCount.
Reports that function's inclusive duration, not a separate cuInit-only duration.
"""
from pathlib import Path
import hashlib, json, os, re, shlex, subprocess, sys
H = {
 'src/cli/main.cpp':'5fde36e6f294534977ad4184b4e8a9edbb4e4b76a6568f9c593c299185ac3bd8',
 'src/engines/gun_engine.cpp':'b554b0dc3815bd087226448fe04f0b6bf0862cc4a4a1ebebf8184fb8e5d07827',
 'src/engines/gun_cli_context.hpp':'976af7eab6f297a4c5753aade2597b10824c9dedbd256cf4fe4e1315eaa8cdbf',
 'src/cuda/soup_cuda.cu':'a7b1339c7bde6434383b0bdb8a3d75e22774b6e945e19bb55a5242afc5206d1e',
 'src/cuda/gun_cuda.cu':'d3e7f14e26be9e261a6d6ae8cc028d34ca2650dd0860f42f32533c18929a58cc',
 'include/golx/cuda/soup_cuda.hpp':'2ae17e208a66bc3fe2d795757ae4a36025afcd4b69c54948ce543c817f42351e'}
def need(ok,msg):
 if not ok: raise SystemExit("queue-attribution: "+msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace1(s,a,b):
 need(s.count(a)==1,'source marker count');return s.replace(a,b)
def build(tree,b,out,cpu):
 tree,b,out=(Path(x).resolve() for x in (tree,b,out));out.mkdir(parents=True,exist_ok=True)
 need(not any(out.iterdir()),'use a fresh empty output directory')
 for k,h in H.items():need(digest(tree/k)==h,'source digest mismatch: '+k)
 real=b/'golx';before=digest(real);flagsfile=b/'CMakeFiles/golx_lib.dir/flags.make';raw=flagsfile.read_text()
 flags=[a for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for a in shlex.split(re.search('^'+k+r' = ?(.*)$',raw,re.M)[1])]
 has=any(x.startswith('-DGOLX_HAS_CUDA') for x in flags)
 need(has!=cpu,'real CUDA build required, or explicitly --cpu-control for CPU fallback test only')
 link=[z for z in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not z.startswith('-Wl,--dependency-file=')]
 exe=out/'golx-unscored';main=[i for i,z in enumerate(link) if z.endswith('/src/cli/main.cpp.o')]
 need(len(main)==1 and link.count('-o')==1,'unsupported CMake link command')
 def obj(name,s):
  p=out/(name+'.cpp');o=out/(name+'.o');p.write_text(s)
  subprocess.run([link[0],*flags,'-I'+str(tree/'src/engines'),'-I'+str(tree/'src/cli'),'-c',p,'-o',o],cwd=b,check=True)
  return str(o)
 defns='extern "C" void qstamp(const char*, int, int);\n'
 g=(tree/'src/engines/gun_engine.cpp').read_text()
 for anchor,key in [('const auto t_start = std::chrono::steady_clock::now();','engine.begin'),('const auto t_end = std::chrono::steady_clock::now();','engine.end')]:
  g=replace1(g,anchor,anchor+' qstamp("'+key+'",0,-1);')
 target='_ZN4golx4cuda17is_cuda_availableEv';objects=[]
 if cpu:
  # Only this separately labeled CPU control uses a forwarding shim since the
  # real CPU-only library's header inlines its no-device return.
  target='qcpuunavailable';d='extern "C" bool qcpuunavailable();\n';defns+=d
  c=(tree/'src/cli/main.cpp').read_text()
  c=replace1(c,'detail::gun_cli_queue_requested(cfg,desktop::enabled.load())','detail::gun_cli_queue_requested(cfg,desktop::enabled.load(),true)')
  qs=c.index('int cmd_soup(');qe=c.index('int cmd_ship(',qs);c=c[:qs]+replace1(c[qs:qe],'const bool cuda_avail = cuda::is_cuda_available();','const bool cuda_avail = qcpuunavailable();')+c[qe:]
  c=replace1(c,'explicit_backend_gpu && !cuda::is_cuda_available())detail::warn_gun_cuda_fallback()', 'explicit_backend_gpu && !qcpuunavailable())detail::warn_gun_cuda_fallback()')
  link[main[0]]=obj('main-cpu-only',d+c)
  g=replace1(g,'cfg.use_gpu && cuda::is_cuda_available()','cfg.use_gpu && qcpuunavailable()')
  objects.append(obj('original-cpu-stub','#include "golx/cuda/soup_cuda.hpp"\nextern "C" bool qcpuunavailable(){return golx::cuda::is_cuda_available();}\n'))
 wrapper=r'''
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
extern "C" void qstamp(const char* phase,int id,int ok){
 struct timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);
 const char* q=std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
 std::fprintf(stderr,"QTRACE %s %d %d %d %lld\n",phase,id,ok,!q?0:!std::strcmp(q,"1")?1:2,
              1000000000LL*t.tv_sec+t.tv_nsec);
}
extern "C" bool __real_SYMBOL();
extern "C" bool __wrap_SYMBOL(){
 static std::atomic<int> serial(0);const int id=++serial;qstamp("probe.begin",id,-1);
 const bool ok=__real_SYMBOL();qstamp("probe.end",id,ok?1:0);return ok;
}
'''.replace('SYMBOL',target)
 objects += [obj('engine-clock',defns+g),obj('availability-wrapper',wrapper)]
 at=main[0]+1;link[at:at]=[*objects,'-Wl,--wrap='+target];link[link.index('-o')+1]=str(exe)
 subprocess.run(link,cwd=b,check=True)
 need(before==digest(real),'original binary changed')
 (out/'build.json').write_text(json.dumps({'reference':str(real),'reference_sha256':before,'diagnostic_sha256':digest(exe),'cpu_control':cpu}))
 print('BUILD_OK',('CPU_CONTROL_NO_GPU' if cpu else 'T4_DIAGNOSTIC_ONLY'),'original and source unchanged')
def capture(out,args,negative):
 out=Path(out);m=json.loads((out/'build.json').read_text());ref=Path(m['reference']);exe=out/'golx-unscored'
 need(digest(ref)==m['reference_sha256'] and digest(exe)==m['diagnostic_sha256'],'binary digest changed')
 need('CUDA_DEVICE_MAX_CONNECTIONS' not in os.environ,'supply original unmodified no-preset environment')
 need(args and args[0] in (('gun','soup') if negative else ('gun',)) and any(args[i:i+2]==['--backend','gpu'] for i in range(len(args))),'use original explicit --backend gpu gun arguments')
 pat=re.compile(r'^QTRACE (engine\.begin|engine\.end|probe\.begin|probe\.end) (\d+) (-?\d+) ([012]) (\d+)$')
 def run(file,env):
  r=subprocess.run([str(file),*args],env=env,capture_output=True,check=False)
  need(r.returncode==0,'original command failed; no measurements reported')
  lines=r.stderr.decode().splitlines(keepends=True);trace=[];rest=[]
  for l in lines:
   if l.startswith('QTRACE '):
    x=pat.fullmatch(l.rstrip('\r\n'));need(x is not None,'bad trace record')
    trace.append((x[1],int(x[2]),int(x[3]),int(x[4]),int(x[5])))
   else:rest.append(l)
  norm=re.sub(rb'\belapsed=\d+(?:\.\d+)?s\b',b'elapsed=TIME',r.stdout)
  norm=re.sub(rb'\brate=\d+(?:\.\d+)?\b',b'rate=RATE',norm)
  return (norm,''.join(rest)),trace
 controls=[];summaries=[]
 for mode in (0,1):
  env=dict(os.environ);env['GOLX_GUN_CLI_SINGLE_QUEUE']=str(mode)
  reference,none=run(ref,env);result,tr=run(exe,env)
  need(not none and result==reference,'diagnostic result or warning differs from original');controls.append(result)
  start=[e for e in tr if e[0]=='engine.begin'];end=[e for e in tr if e[0]=='engine.end']
  if negative:
   need(len(start)==len(end)==int(args[0]=='gun'),'unexpected gun engine on negative path')
   need(all(x[3]==0 for x in tr),'ineligible path mutated queue')
   a={x[1]:x for x in tr if x[0]=='probe.begin'};z={x[1]:x for x in tr if x[0]=='probe.end'}
   need(bool(a) and a.keys()==z.keys() and all(a[k][4]<=z[k][4] and z[k][2]==int(not m['cpu_control']) for k in a),'incomplete negative control')
   prefix=sum(z[k][4]<=start[0][4] for k in a) if start else None
   if start:need(prefix>=1,'missing original unmanaged gun preflight')
   summaries.append({'mode':mode,'capture':'CPU_CONTROL_NO_GPU' if m['cpu_control'] else 'T4_UNSCORED','negative':args[0],'all_probe_queues_unset':True,'n_probes':len(a),'gun_preflight_probes':prefix,'gun_entries':len(start),'first_probe_ms':round((z[1][4]-a[1][4])*1e-6,5)});continue
  need(len(start)==len(end)==1 and start[0][3]==end[0][3]==0,'engine marker or restore mismatch')
  begin,finish=start[0][4],end[0][4];need(begin<finish,'invalid timer bounds')
  need([e[4] for e in tr]==sorted(e[4] for e in tr),'non-serial trace (wrong workload?)')
  left=[e for e in tr if e[0]=='probe.begin'];right=[e for e in tr if e[0]=='probe.end']
  need(len(left)==len(right) and len(left)>=2-mode and [e[1] for e in left]==list(range(1,len(left)+1)),'incomplete probe list')
  rows=[]
  for a,z in zip(left,right):
   need(a[1]==z[1] and a[4]<=z[4] and a[3]==z[3] and z[2]==int(not m['cpu_control']),'invalid device probe')
   region='preflight' if z[4]<=begin else 'engine' if begin<=a[4]<=z[4]<=finish else 'invalid'
   need(region!='invalid' and a[3]==mode,'queue or location mismatch')
   rows.append({'id':a[1],'region':region,'queue':a[3],'start_from_engine_ms':round((a[4]-begin)*1e-6,5),'duration_ms':round((z[4]-a[4])*1e-6,5)})
  need([x['region'] for x in rows]==(['preflight'] if not mode else [])+['engine']*(len(rows)-int(not mode)),'first probe is not charged as expected')
  need(any(x['region']=='engine' for x in rows),'missing existing engine availability check')
  summaries.append({'mode':mode,'capture':'CPU_CONTROL_NO_GPU' if m['cpu_control'] else 'T4_UNSCORED','engine_ms':round(1e-6*(finish-begin),5),'probes':rows})
 need(controls[0]==controls[1],'OFF vs ON normalized output/warning mismatch')
 for s in summaries:
  s['inherited_cuda_presets_present']={k:(k in os.environ) for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_MODULE_LOADING','CUDA_MODULE_DATA_LOADING','CUDA_FORCE_PRELOAD_LIBRARIES')};print(json.dumps(s,sort_keys=True))
 print('CAPTURE_OK baseline_output=exact warning=exact time_is_unscored=1',('ineligible_queue_never_changed=1' if negative else 'first_device_probe_is_charged=1 env_restored=1'))
if __name__=='__main__':
 a=sys.argv[1:]
 if len(a) in (4,5) and a[0]=='build':
  need(len(a)==4 or a[4]=='--cpu-control','unknown build option');build(*a[1:4],len(a)==5)
 elif len(a)>=4 and a[0] in ('capture','capture-ineligible') and a[2]=='--':capture(a[1],a[3:],a[0]=='capture-ineligible')
 else:raise SystemExit(__doc__)
