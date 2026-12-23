#!/usr/bin/env python3
"""Unscored actual preprobe CLI diagnostic for V14 (corrected joint treatment with both stationary-P3 companion and shared oscillator-clock census corrections), observing both ordinary and priority stream creators.

  python v14-priority-soup-device-witness.py build TREE EXISTING_CUDA_RELEASE_BUILD NEW_DIR
  python v14-priority-soup-device-witness.py capture NEW_DIR G2 -- ORIGINAL_SOUP_ARGUMENTS
  # Also run capture ... G1/G3/G4. Include "soup"/"gun" and its original "--backend gpu" or "--gpu".
  # Dot with real CUDA binary but no GPU: "capture-nogpu" instead of "capture".
Production binaries/source stay untouched. Each diagnostic forwards original
CUDA calls. Only original executable and unscored sidecar results are compared;
there is no timing score or warmup. Do not upload any generated inputs/reports.
"""
from pathlib import Path
import hashlib,json,os,re,shlex,subprocess,sys,tempfile
HASHES={
 "src/cuda/resident24/producer_prefix.cu": "035b93074ba7dfb641543539fdbe3668b619fc4861196f04f88ee17f00610d8f",
 "src/cuda/resident24/pool24.cu": "977733008a0bf59eb0a1d52ad4675bf93b53272892bbf237c79b4a84652aadee",
 "src/engines/soup_engine.cpp": "a96ab69f1e6f65d4e418cedaa1acd1fde8344bd89d254e7ea27cd03f9161000b",
 "src/engines/gun_engine.cpp": "b554b0dc3815bd087226448fe04f0b6bf0862cc4a4a1ebebf8184fb8e5d07827",
 "src/engines/soup_cli_context.hpp": "ea38b5046bf19bb00c96cda9adfd2e0dac762f0c853e082ae7badd024fc46b3f",
 "src/engines/standalone_cuda_connections.hpp": "fb767d9d4581254da53e198aeb8c43b98c61cf1eb0236ccdff6160e04c73595c",
 "src/engines/gun_cli_context.hpp": "89d0fe0aede907797b1f56d10ce5a44414087dfe0a9cf219aa815b8130841ced",
 "src/cuda/soup_pipeline_topology.hpp": "fb77a3fd5bb31dc42ee2af15c5661e7d300ac232173faab87b90e566c188373d",
 "src/cuda/soup_cuda.cu": "eab4fbce198928d94d927639584e8a060ea392e3cf20c3c8c45e36caebd876d7",
 "src/cuda/gun_cuda.cu": "d3e7f14e26be9e261a6d6ae8cc028d34ca2650dd0860f42f32533c18929a58cc",
 "src/cli/main.cpp": "40846bf91071f491245ab1bc59a821c173a1737602dbf9df782a4c323482b8cc",
 "include/golx/cuda/soup_cuda.hpp": "f21701d38eb86520fb24136b6c0935f3930d6c22c1c087b2c34412d0dc2afc93",
 "src/engines/soup_p3_companions.hpp": "6a80a2a4c4f002f9f5d06f2101f049d947955dfd553896c1ec2c8eb4ff19ca79",
 "src/rules/rule_ir.cpp": "9d016336774fa1b4af5d9ba2d9d8a5ca8c780bb07dd5ccffec71455a68dd4a51",
 "src/rules/rule_compiler.cpp": "1ca7474544e9e429955bfe39922bad375f9848e43a4395f91b027a561083a12e",
 "src/cuda/gpu_rule_plan.cpp": "6644de1cbf4a7cd294cc3d928a290100372c5f29daae596c8d2c38f8db491dcd",
 "include/golx/cuda/gpu_rule_plan.hpp": "eb0c147510c4bcd81e927c6de0675dd9fdd0901aec402860897fc510b70fdee9",
 "include/golx/rules/rule_compiler.hpp": "50141ac2c6125048f0b0bd1ea68a2f5d076c670c9dc95c22327de075ad14f47d",
 "include/golx/rules/rule_ir.hpp": "13240073783adb369c5213aa5240fb99cf5ecc0b1966ab23c3156085b5224c92",
 "include/golx/engines/soup_engine.hpp": "d00c34753a49e38e5a559540a8f6edc258552fa8de87f5365fe230e736f71e51",
 "src/engines/soup_joint_clock.hpp": "421703629532983dc8749ee221910e7a50aff72ce01d0039e296f00d4af70b5a"
}
Q,C='CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'
def need(b,s):
 if not b:raise SystemExit('queue-witness: '+s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def marked(s,a,b,n):
 need(s.count(a)==n,'non-unique original clock anchor '+a);return s.replace(a,a+b)
WRAPS=('cudaGetDeviceCount','cudaStreamCreateWithFlags','cudaStreamCreateWithPriority','cudaStreamDestroy','cudaLaunchKernel','cudaLaunchKernelExC','cudaMemcpyAsync')
WRAPPER=r"""
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
namespace {
struct S{cudaStream_t s;unsigned k,c;bool alive;}; S ss[256]{};unsigned last=0,peak=0,live=0,foreign=0,probes=0;
pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
struct Hold{Hold(){pthread_mutex_lock(&lock);}~Hold(){pthread_mutex_unlock(&lock);}};
const char* val(const char* key){
 const char*v=std::getenv(key);if(!v)return "unset";if(!*v)return "empty";
 for(const char*t:{"1","2","3","4","8"})if(!std::strcmp(v,t))return t;return "other";
}
long long now(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000LL+t.tv_nsec;}
void mark(const char* key,unsigned a=0,int b=0){
 std::fprintf(stderr,"QW %s %u %d %s %s %lld\n",key,a,b,val("CUDA_DEVICE_MAX_CONNECTIONS"),val("CUDA_DEVICE_MAX_COPY_CONNECTIONS"),now());
}
void work(cudaStream_t s,bool kernel){
 if(!s)return;Hold h;for(unsigned i=last;i>0;i--)if(ss[i].alive&&ss[i].s==s){
  if(kernel)++ss[i].k;else ++ss[i].c;return;
 }++foreign;
}
void leave(){Hold h;mark("exit");}
}
extern "C" void qclock(const char* key){Hold h;mark(key);
 if(std::strstr(key,".end")){
  for(unsigned i=1;i<=last;i++)std::fprintf(stderr,"QW streams %u %u %u\n",i,ss[i].k,ss[i].c);
  std::fprintf(stderr,"QW summary %u %u %u\n",last,peak,foreign);
 }
}
extern "C" cudaError_t __real_cudaGetDeviceCount(int*);
extern "C" cudaError_t __wrap_cudaGetDeviceCount(int*n){
 unsigned id;{Hold h;id=++probes;if(id==1)std::atexit(leave);mark("probe.begin",id);}
 auto e=__real_cudaGetDeviceCount(n);{Hold h;mark("probe.end",id,e==cudaSuccess&&n?*n:-1);}return e;
}
// Record successful stream creation only, after the real call returns and
// before the application gets its new handle. Unknown streams remain errors.
extern "C" cudaError_t CUDARTAPI __real_cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
extern "C" cudaError_t CUDARTAPI __real_cudaStreamCreateWithPriority(cudaStream_t*, unsigned int, int);
static_assert(std::is_same_v<decltype(&cudaStreamCreateWithFlags),decltype(&__real_cudaStreamCreateWithFlags)>);
static_assert(std::is_same_v<decltype(&cudaStreamCreateWithPriority),decltype(&__real_cudaStreamCreateWithPriority)>);
namespace {
void note_created(cudaError_t status,cudaStream_t *s,unsigned flags,bool has_priority,int priority) {
 if(status!=cudaSuccess)return;
 Hold h;if(!s||!*s||last+1>=256)std::abort();
 ss[++last]={*s,0,0,true};if(++live>peak)peak=live;
 mark("stream.create",last,static_cast<int>(flags));
 if(has_priority)mark("stream.priority",last,priority);
}
}
extern "C" cudaError_t CUDARTAPI __wrap_cudaStreamCreateWithFlags(cudaStream_t*s,unsigned int f){
 auto e=__real_cudaStreamCreateWithFlags(s,f);note_created(e,s,f,false,0);return e;
}
extern "C" cudaError_t CUDARTAPI __wrap_cudaStreamCreateWithPriority(cudaStream_t*s,unsigned int f,int p){
 auto e=__real_cudaStreamCreateWithPriority(s,f,p);note_created(e,s,f,true,p);return e;
}
extern "C" cudaError_t __real_cudaStreamDestroy(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t s){
 unsigned sid=0;
 if(s){Hold h;for(unsigned i=last;i>0;i--)if(ss[i].alive&&ss[i].s==s){sid=i;break;}}
 auto e=__real_cudaStreamDestroy(s);
 if(e==cudaSuccess&&s){Hold h;
  if(!sid||!ss[sid].alive||ss[sid].s!=s){++foreign;}
  else{ss[sid].alive=false;--live;}
 }return e;
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*,dim3,dim3,void**,size_t,cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void*f,dim3 g,dim3 b,void**a,size_t n,cudaStream_t s){
 auto e=__real_cudaLaunchKernel(f,g,b,a,n,s);if(e==cudaSuccess)work(s,true);return e;
}
#ifdef GOLQ_WRAP_DEVICE_HANDLE
extern "C" cudaError_t CUDARTAPI __real___cudaLaunchKernel(cudaKernel_t,dim3,dim3,void**,size_t,cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap___cudaLaunchKernel(cudaKernel_t k,dim3 g,dim3 b,void**a,size_t n,cudaStream_t s){
 auto e=__real___cudaLaunchKernel(k,g,b,a,n,s);if(e==cudaSuccess)work(s,true);return e;
}
#endif
extern "C" cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*,const void*,void**);
extern "C" cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* c,const void*f,void**a){
 auto e=__real_cudaLaunchKernelExC(c,f,a);if(e==cudaSuccess&&c)work(c->stream,true);return e;
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void*d,const void*p,size_t n,cudaMemcpyKind k,cudaStream_t s){
 auto e=__real_cudaMemcpyAsync(d,p,n,k,s);if(e==cudaSuccess)work(s,false);return e;
}
"""
def build(tr,build_dir,output):
 tr,b,out=map(lambda p:Path(p).resolve(),(tr,build_dir,output));out.mkdir(exist_ok=True,parents=True)
 need(not any(out.iterdir()),'use a new empty output directory');ref=b/'golx';before=sha(ref)
 good=lambda hs:all((tr/f).is_file() and sha(tr/f)==h for f,h in hs.items())
 preprobe=good(HASHES)
 need(preprobe,'source is not the pinned corrected V14 production treatment')
 cache=(b/'CMakeCache.txt').read_text();need(re.search(r'^GOLX_ENABLE_CUDA:BOOL=ON$',cache,re.M),'real CUDA build required')
 need(re.search(r'^GOLX_EXPERIMENTAL_RESIDENT24:BOOL=ON$',cache,re.M),'full resident/producer release required')
 need(re.search(r'^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$',cache,re.M)[1]==str(tr),'source/build differ')
 flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
 args=[x for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for x in shlex.split(re.search(r'^'+k+r' = ?(.*)$',flags,re.M)[1])]
 need('-DGOLX_HAS_CUDA=1' in args,'real CUDA only');cpp=re.search(r'^CMAKE_CXX_COMPILER:[^=]+=(.*)$',cache,re.M)[1]
 nv=Path(re.search(r'^CMAKE_CUDA_COMPILER:[^=]+=(.*)$',cache,re.M)[1]).resolve().parent.parent
 cudaincs=[p for p in [nv/'include',*nv.glob('targets/*/include'),Path('/usr/local/cuda/include'),Path('/usr/include')] if (p/'cuda_runtime_api.h').is_file()]
 need(cudaincs,'CUDA API headers missing')
 # CUDA 13 emits a different ABI (cudaKernel_t handle, not a host function
 # stub). Only add that linker forwarding shim if this exact archive needs it
 # AND the installed kernel-launch header declares the precise six argument ABI.
 nm=subprocess.check_output(['nm','-A','-u',str(b/'libgolx_lib.a')],text=True,stderr=subprocess.DEVNULL)
 # This treatment really uses both producer-slot and distinct priority lanes.
 # If a later compile emits another stream-creation ABI, stop rather than
 # considering unobserved work an ordinary producer stream.
 creators={z[-1] for line in nm.splitlines() if (z:=line.split()) and z[-1].startswith(('cudaStreamCreate','cuStreamCreate'))}
 need(creators=={'cudaStreamCreateWithFlags','cudaStreamCreateWithPriority'},'unsupported/missing native stream creation ABI: '+str(sorted(creators)))
 priority_tus={line.split(':')[-2] for line in nm.splitlines() if line.split() and line.split()[-1]=='cudaStreamCreateWithPriority'}
 need(priority_tus=={'producer_prefix.cu.o'},'unexpected V14 priority-stream owner TU: '+str(sorted(priority_tus)))
 launches={line.split()[-1] for line in nm.splitlines() if line.split() and 'cudaLaunchKernel' in line.split()[-1]}
 need(launches and launches<=set(WRAPS)|{'__cudaLaunchKernel'},'unsupported/missing native launch ABI: '+str(sorted(launches)))
 use_handle='__cudaLaunchKernel' in launches
 if use_handle:
  hh=[p/'crt/device_functions.h' for p in cudaincs if (p/'crt/device_functions.h').is_file()]
  sig=r"cudaError_t\s+CUDARTAPI\s+__cudaLaunchKernel\s*\(\s*cudaKernel_t\s+\w+\s*,\s*dim3\s+\w+\s*,\s*dim3\s+\w+\s*,\s*void\s*\*\s*\*\s*\w+\s*,\s*size_t\s+\w+\s*,\s*cudaStream_t\s+\w+\s*\)\s*;"
  need(any(re.search(sig,p.read_text()) for p in hh),'unrecognized installed __cudaLaunchKernel signature; do not infer a kernel count')
 wrap_names=(*WRAPS,*(['__cudaLaunchKernel'] if use_handle else []))
 def obj(label,text,source_path=None):
  src=out/(label+'.cpp');o=out/(label+'.o');src.write_text(text);extra=[]
  if source_path:
   # Preserve actual soup-only build definitions such as GOLX_HAS_RESIDENT24.
   f='CMakeFiles/golx_lib.dir/'+source_path+'.o'
   for match in re.finditer(r'^# Custom (defines|options): '+re.escape(f)+r'_(?:DEFINES|OPTIONS) = (.*)$',flags,re.M):
    extra += [('-D' if match[1]=='defines' else '')+a for a in match[2].split(';') if a]
   if source_path.endswith('/soup_engine.cpp') and re.search(r'^GOLX_EXPERIMENTAL_RESIDENT24:BOOL=ON$',cache,re.M):
    need('-DGOLX_HAS_RESIDENT24=1' in args+extra,'missing build-specific resident definition')
  subprocess.run([cpp,*args,*extra,'-I'+str(tr/'src/engines'),'-I'+str(cudaincs[0]),'-c',str(src),'-o',str(o)],cwd=b,check=True)
  return str(o)
 objects=[];head='extern "C" void qclock(const char*);\n'
 for mode,first,last,n in [('soup','t0','t1',4),('gun','t_start','t_end',1)]:
  p='src/engines/'+mode+'_engine.cpp';s=(tr/p).read_text()
  for v,ev,m in ((first,'begin',1),(last,'end',n)):
   anchor='const auto '+v+' = std::chrono::steady_clock::now();';s=marked(s,anchor,' qclock("'+mode+'.'+ev+'");',m)
  objects.append(obj(mode,head+s,p))
 objects.append(obj('wrap',('#define GOLQ_WRAP_DEVICE_HANDLE 1\n' if use_handle else '')+'#include <initializer_list>\n'+WRAPPER))
 link=[t for t in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not t.startswith('-Wl,--dependency-file=')]
 idx=[i for i,x in enumerate(link) if x.endswith('/src/cli/main.cpp.o')];need(len(idx)==1 and link.count('-o')==1,'unsupported link command')
 exe=out/'golx-unscored';link[link.index('-o')+1]=str(exe);link[idx[0]+1:idx[0]+1]=objects+['-Wl,--wrap='+fn for fn in wrap_names]
 subprocess.run(link,cwd=b,check=True);need(sha(ref)==before,'reference binary modified')
 (out/'build.json').write_text(json.dumps(dict(ref=str(ref),sha=before,diagnostic=sha(exe),preprobe=preprobe,source='V14',observer='priority-v2',soup_source_sha=HASHES['src/engines/soup_engine.cpp'],companion_header_sha=HASHES['src/engines/soup_p3_companions.hpp'],joint_clock_header_sha=HASHES['src/engines/soup_joint_clock.hpp'])))
 print('BUILD_OK real CUDA, production original ELF unchanged',before,'observed project launch ABI:',','.join(sorted(launches)))
def capture(out,case,args,hardware):
 out=Path(out);m=json.loads((out/'build.json').read_text());ref=Path(m['ref']);diag=out/'golx-unscored'
 need(m.get('source')=='V14' and m.get('observer')=='priority-v2' and m.get('preprobe') is True and m.get('soup_source_sha')==HASHES['src/engines/soup_engine.cpp'] and m.get('companion_header_sha')==HASHES['src/engines/soup_p3_companions.hpp'] and m.get('joint_clock_header_sha')==HASHES['src/engines/soup_joint_clock.hpp'],'sidecar was not built for this V14 source')
 need(sha(ref)==m['sha'] and sha(diag)==m['diagnostic'],'ELF changed')
 need(Q not in os.environ and C not in os.environ,'start without inherited queue presets; only diagnostic override scenarios will set them')
 need(case in ('G1','G2','G3','G4'),'case must be G1/G2/G3/G4')
 mode='gun' if case=='G4' else 'soup'
 need(args and args[0]==mode and ('--gpu' in args or any(args[i:i+2]==['--backend','gpu'] for i in range(len(args)))),'supply requested original GPU CLI entry')
 # Redirect any original report arguments into an independently private output;
 # normalize only original timing fields. No sample records leave this process.
 safe=[];i=0
 while i<len(args):
  if args[i] in ('--json','--out'):i+=2
  else:safe.append(args[i]);i+=1
 def run(exe,env,d):
  r=subprocess.run([str(exe),*safe,'--json',str(d)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  need(r.returncode==0,'CLI failed: '+str(r.returncode))
  stderr=r.stderr.decode().splitlines();qw=[l.split() for l in stderr if l.startswith('QW ')]
  stderr=[l for l in stderr if not l.startswith('QW ')]
  report=json.loads(d.read_bytes());d.unlink()
  if mode=='soup':
   for k in ('elapsed_sec','soups_per_sec'):
    need(k in report,'missing native soup report field '+k);del report[k]
  norm=re.sub(rb'\b(?:elapsed|rate)=[0-9]+(?:\.[0-9]+)?s?\b',b'timing=NA',r.stdout)
  return (norm,stderr,report),qw
 # In G4 vary its own switch as in the accepted source; also enable the soup
 # switch to check it never interferes. Else leave G4 switch enabled throughout.
 jobs=[('OFF',0,None,None),('ON',1,None,None)]
 if case=='G2':jobs += [('USER_MAX',1,'4',None),('USER_COPY',1,None,'2'),('USER_BOTH',1,'4','2')]
 elif case=='G4':jobs += [('USER_MAX',1,'4',None)]
 canonical=None
 with tempfile.TemporaryDirectory() as folder:
  for job,opt,user_q,user_copy in jobs:
   env=dict(os.environ);env['GOLX_GUN_CLI_SINGLE_QUEUE']=str(opt if mode=='gun' else 1);env['GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES']=str(opt if mode!='gun' else 1)
   if user_q is not None:env[Q]=user_q
   if user_copy is not None:env[C]=user_copy
   d=Path(folder)/'report.json'
   baseline,empty=run(ref,env,d);actual,trace=run(diag,env,d)
   need(not empty and actual==baseline,'reference vs witness output, records or warning changed at '+job)
   if canonical is None:canonical=baseline
   else:need(actual==canonical,'control vs mode full original output/warning changed at '+job)
   needs_scope=job=='ON' and (case=='G4' or (case=='G2' and m['preprobe']))
   orig_q=user_q or 'unset';orig_c=user_copy or 'unset';scoped_q=('2' if case=='G2' else '1') if needs_scope else orig_q
   events=[(row[1],int(row[2]),int(row[3]),row[4],row[5],int(row[6])) for row in trace if row[1] not in ('streams','summary')]
   starts=[x for x in events if x[0]==mode+'.begin'];ends=[x for x in events if x[0]==mode+'.end'];exits=[x for x in events if x[0]=='exit']
   need(len(starts)==len(ends)==len(exits)==1,'engine marker or exit missing '+job)
   b,e=starts[0][-1],ends[0][-1];need(b<e<=exits[0][-1],'timer order')
   # Preprobe scope belongs to the CLI, not to the engine. It is already set
   # at engine start and still set at engine end; restoration precedes exit.
   engine_q=scoped_q if (needs_scope and case=='G2') else orig_q
   need(all(x[3:5]==(engine_q,orig_c) for x in (starts[0],ends[0])) and exits[0][3:5]==(orig_q,orig_c),'queue inheritance/restoration mismatch '+job)
   a={x[1]:x for x in events if x[0]=='probe.begin'};z={x[1]:x for x in events if x[0]=='probe.end'}
   need(a and a.keys()==z.keys() and 1 in a,'missing first real cudaGetDeviceCount')
   need(all(a[j][-1]<=r[-1] and r[3:5]==a[j][3:5]==(scoped_q,orig_c) for j,r in z.items()),'queue at actual probes changed '+job)
   region=lambda j: 'before' if z[j][-1]<=b else 'inside' if b<=a[j][-1]<=z[j][-1]<=e else 'outside'
   need(region(1)==('inside' if needs_scope and case=='G4' else 'before'),'first CUDA call not in expected region')
   if case=='G2':
    # CLI availability + timed engine availability + timed ordinary pipeline
    # entry. With no device, the pipeline is not entered. No hidden extra probe.
    need(sorted(a)==list(range(1,4 if hardware else 3)),'G2 native availability count or sequence is not exact')
   need(all(region(j)=='inside' for j in a if j!=1) and any(region(j)=='inside' for j in a),'unexpected later calls')
   need(all((x[2]>0)==hardware for x in z.values()),'actual device availability differs from test mode')
   created=[x for x in events if x[0]=='stream.create'];rows=[tuple(map(int,v[2:])) for v in trace if v[1]=='streams']
   sums=[tuple(map(int,v[2:])) for v in trace if v[1]=='summary'];need(len(sums)==1,'stream summary missing')
   n,peak,foreign=sums[0];need(n==len(created)==len(rows) and foreign==0,'unknown call stream or stream missing '+job)
   need(all(b<=x[-1]<=e and x[2]==1 and x[3:5]==(scoped_q,orig_c) for x in created),'stream creation outside engine, wrong flags, or incorrect environment')
   priority=[x for x in events if x[0]=='stream.priority']; pri_by_id={x[1]:x[2] for x in priority}
   ids={sid for sid,k,c in rows}; made={x[1]:x for x in created}
   need(len(ids)==len(made)==n and ids==set(made)==set(range(1,n+1)) and len(pri_by_id)==len(priority) and pri_by_id.keys()<=ids,'stream creator identity mismatch')
   need(all(made[x[1]][-1]<=x[-1]<=e and x[3:5]==(scoped_q,orig_c) for x in priority),'priority creator timing/queue mismatch')
   if hardware:
    if case=='G1':
     # Original full G1 with both producer+CPU64 feeds both real prefix lanes.
     # Two siblings use the verified unique priority creator TU. Recheck the full
     # six-source topology measured previously, including actual work for each.
     need(all(re.fullmatch(r'[1-9][0-9]*',env.get(k,'')) for k in ('GOLX_GPU_RESIDENT24','GOLX_GPU_PRODUCER_PREFIX','GOLX_GPU_R24_CPU64')),'full G1 both-flags witness requires producer, resident, CPU64')
     need(n==peak==6,'full original G1 must have six simultaneously live sources')
     need(len(pri_by_id)==2 and all(k>0 and c>0 for sid,k,c in rows if sid in pri_by_id),'both priority prefix lanes must launch and copy')
     need(sum(k>0 and c>0 for sid,k,c in rows if sid not in pri_by_id)==4,'all four ordinary G1 streams must launch and copy')
    else:need(not priority,'unexpected priority-stream creator outside enabled B3 producer case')
    need(n>0 and len([x for x in rows if x[1]+x[2]>0])>0,'test did not route real work')
    if case=='G3':
     need(n==peak==3 and all(k+c>0 for _,k,c in rows),'full original G3 must have three simultaneously live working ordinary sources')
    if case in ('G2','G4'):
     expected=2 if case=='G2' else 1
     need(n==peak==expected and all(k>0 and c>0 for _,k,c in rows),'real launched/copying streams differ from plan '+job)
    else:
     # The generic plan permits additional resident/deferred streams, but whether a
     # particular callback uses them depends on the input/flags. Report, do not assume.
     need(peak>=2 and sum(k>0 and c>0 for _,k,c in rows)>=2,'producer slots did not both do real work '+job)
   else:need(n==peak==0,'no-device fallback unexpectedly created streams')
   print(json.dumps(dict(case=case,mode=job,device='T4_UNSCORED' if hardware else 'REAL_CUDA_NO_DEVICE',source=m['source'],probe_count=len(a),first=region(1),second=region(2) if 2 in a else None,second_vs_engine_ms=round((a[2][-1]-b)*1e-6,3) if 2 in a else None,second_probe_ms=round((z[2][-1]-a[2][-1])*1e-6,3) if 2 in a else None,queue_at_second=a[2][3] if 2 in a else None,queue_at_t0=starts[0][3],queue_at_t1=ends[0][3],queue_at_exit=exits[0][3],queue_at_first=a[1][3],copy_at_first=a[1][4],first_probe_ms=round((z[1][-1]-a[1][-1])*1e-6,3),first_vs_engine_ms=round((a[1][-1]-b)*1e-6,3),peak_live_nonblocking=peak,observer=m['observer'],unknown_owner_events=foreign,streams=[dict(id=s,kernels=k,copies=c,creator=('priority' if s in pri_by_id else 'flags'),requested_priority=pri_by_id.get(s)) for s,k,c in rows],original_output='exact',restored=True),sort_keys=True),flush=True)
 print('QUEUE_WITNESS_OK',case,('T4_UNSCORED' if hardware else 'REAL_CUDA_NO_DEVICE'),len(jobs),flush=True)
if __name__=='__main__':
 a=sys.argv[1:]
 if len(a)==4 and a[0]=='build':build(*a[1:])
 elif len(a)>=6 and a[0] in ('capture','capture-nogpu') and a[3]=='--':capture(a[1],a[2],a[4:],a[0]=='capture')
 else:raise SystemExit(__doc__)
