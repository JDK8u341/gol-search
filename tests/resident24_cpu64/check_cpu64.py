"""Unscored immutable CPU64 admission/first-event/rollback suite.
Usage: python check_cpu64.py CAND_TREE V5_REF CMAKE_BUILD OUT (--mock | --device NVCC) [--input local-file | --capture] [--compile-only].
--capture reuses the pristine V5 source and runs the ORIGINAL full 100000-soup G1 on this VM to capture its actual 335 CPU64 headers. Never transfer the resulting raw file.
"""
import sys,re,subprocess,shlex,os,shutil
from pathlib import Path
here=Path(__file__).resolve().parent;tree,ref,b,out=map(lambda p:Path(p).resolve(),sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
mock='--mock' in sys.argv;co='--compile-only' in sys.argv;nv=None if mock else sys.argv[sys.argv.index('--device')+1]
driver=lambda path,name:'-I'+str(path/name);rdir=tree/'src/cuda/resident24';rr=ref/'tests/resident24_batch';headers=out/'headers';shutil.copytree(rdir,headers,dirs_exist_ok=True)
def one(s,old,new):
 assert s.count(old)==1,(s.count(old),old[:95]);return s.replace(old,new)
flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();cxx=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',flags,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
link=[x for x in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
def cc(p,o):
 subprocess.run([link[0],'-I'+str(tree/'include'),*cxx,'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(tree/'src/engines'),'-I'+str(headers),'-I'+str(here),'-c',p,'-o',o],cwd=b,check=True)
def make(objs,outname,keepcli=False,real=False):
 args=link.copy();cli=next(i for i,x in enumerate(args) if 'src/cli/main.cpp.o' in x);args[cli:cli+int(not keepcli)]=[str(x) for x in objs];args[args.index('-o')+1]=str(outname)
 if real and not any('cudart' in a for a in args):
  kit=Path(shutil.which(nv) or nv).resolve().parent.parent;args+=['-L'+str(z) for z in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib') if z.is_dir()]+['-lcudart','-pthread','-ldl']
 subprocess.run(args,cwd=b,check=True)
raw=Path(sys.argv[sys.argv.index('--input')+1]).resolve() if '--input' in sys.argv else out/'actual-r64.bin'
def exe(exe,args,env,label):
 r=subprocess.run([str(exe),*map(str,args)],text=True,capture_output=True,timeout=1800,env=env);(out/(label+'.stderr')).write_text(r.stderr);(out/(label+'.stdout')).write_text(r.stdout)
 if r.returncode:raise RuntimeError((label,r.returncode,r.stderr[-2200:]))
 return r
if '--capture' in sys.argv:
 assert not mock;s=(ref/'src/engines/soup_engine.cpp').read_text();q='stage_b_grid24.load_64x64(rows, prev, h.gen, soup_idx);'
 s=one(s,q,'''{static std::mutex r64logmtx;std::lock_guard<std::mutex>lk(r64logmtx);if(!std::getenv("GOLX_CAPTURE_R64"))std::abort();auto*f64=std::fopen(std::getenv("GOLX_CAPTURE_R64"),"ab");if(!f64)std::abort();
 uint32_t hi[2]={uint32_t(soup_idx),uint32_t(h.gen)};if(std::fwrite(hi,sizeof hi,1,f64)!=1||std::fwrite(rows,512,1,f64)!=1||std::fwrite(prev,512,1,f64)!=1||std::fclose(f64))std::abort();}
                            '''+q)
 (out/'native-capture.cpp').write_text(s);cc(out/'native-capture.cpp',out/'native-capture.o');make([out/'native-capture.o'],out/'r64capt',True,True)
 if not co:
  import json
  sys.path.insert(0,str(ref/'scripts'));from compare_revisions import cases
  name,cmd=next((n,c)for n,c in cases(False,out) if n.startswith('G1_'));assert cmd[cmd.index('-n')+1]=='100000'
  raw.write_bytes(b'R64RAW01');env=dict(os.environ,GOLX_CAPTURE_R64=str(raw));env.pop('GOLX_GPU_R24_CPU64',None)
  old=exe(b/'golx',cmd+['--backend','gpu','--threads','2','--json',out/'old.json'],env,'old');cap=exe(out/'r64capt',cmd+['--backend','gpu','--threads','2','--json',out/'caught.json'],env,'capture')
  a,c=(json.loads((out/p).read_text())for p in ('old.json','caught.json'))
  for obj in (a,c):obj.pop('elapsed_sec');obj.pop('soups_per_sec')
  assert a==c and (raw.stat().st_size-8)/1032==335,'capture mismatch with unchanged original G1'
if not co:
 import hashlib
 from struct import unpack_from
 fbytes=raw.read_bytes();assert fbytes[:8]==b'R64RAW01' and (len(fbytes)-8)%1032==0
 rec=sorted((fbytes[i:i+1032] for i in range(8,len(fbytes),1032)),key=lambda r:unpack_from('<I',r)[0]);assert len({r[:4] for r in rec})==len(rec)
 digest=hashlib.sha256(b''.join(rec)).hexdigest();print('R64_RECORDS n=%d canonical_digest=%s'%(len(rec),digest),flush=True)
 if '--expected-sha' in sys.argv:assert digest==sys.argv[sys.argv.index('--expected-sha')+1]
# Inject first-action hooks into *actual native* guards; none enters release.
s=(tree/'src/engines/soup_engine.cpp').read_text();q='namespace golx {\nnamespace {'
api='extern "C" bool r64_arm(int);extern "C" int r64_read(r24::BatchState*,r24::Control*);\n'
s=one(s,q,api+q);q='    struct R24Spare {';s=one(s,q,(here/'r64_first.inc').read_text()+q)
a=s.index('void run_stage_b_grid24_body(FastSparseGrid24& g,bool from_resident_post)');e=s.index('void run_stage_b_grid24(){run_stage_b_grid24_body',a);batch=s[a:e]
for k,q in enumerate(['if (rem_gens <= 0 || g.active_tiles.empty() || g.live_pop == 0) {','if (rem_gens < 4) {','if (tg >= cfg.max_gen) {','if (tg >= g.next_ray_gen) {','if (g.active_tiles.empty() || g.live_pop == 0 || tg >= cfg.max_gen) {','if (g.peel_enabled && tg >= g.next_peel_gen) {','if (force_check || (tg >= g.next_check_gen && g.is_pop_periodic())) {']):
 batch=one(batch,q,q+'if(qa64_watching)qa64_hit(g,'+str(k+1)+');')
s=s[:a]+batch+s[e:];q='if(admit64 && r_size && !r24failed){';s=one(s,q,'if(std::getenv("GOLX_R64_FIRST_ORACLE")){qa64_first(rows,prev,h.gen,soup_idx);}else '+q)
(out/'worker.cpp').write_text(s)
# Read the exact original CPU64 header + compact payload (two 64-word planes).
loader=(rr/'replay.cpp').read_text().replace('n_b2_items','n_a_items').replace('b2_headers','a_headers').replace('b2_payload','a_payload')
a=loader.index('if(!in.read(magic,8)');e=loader.index('    if(hs.empty())',a)
loader=loader[:a]+'''if(!in.read(magic,8)||std::memcmp(magic,"R64RAW01",8))throw std::runtime_error("bad CPU64 magic");
    while(in.peek()!=std::char_traits<char>::eof()){uint32_t id,g;if(!in.read((char*)&id,4)||!in.read((char*)&g,4))throw std::runtime_error("bad CPU64 header");
      GpuSoupCompactHeader h{};h.local_idx=id;h.flags=GPU_SOUP_PROMOTE_CPU_64;h.gen=g;h.min_y=0;h.max_y=63;h.payload_off=data.size();auto a=data.size();data.resize(a+128);
      if(!in.read((char*)(data.data()+a),1024))throw std::runtime_error("bad CPU64 phases");hs.push_back(h);}
'''+loader[e:];(out/'loader.cpp').write_text(loader)
cc(out/'worker.cpp',out/'worker.o');cc(out/'loader.cpp',out/'loader.o')
if mock:
 src=(rr/'pool_mock.cpp').read_text();q='extern "C" void* r24_pool_new'
 helper='''namespace{int q64_target=0,q64_hits=0;r24::BatchState q64_saved;r24::Control q64_c;}
extern "C" bool r64_arm(int at){q64_target=at;q64_hits=0;return true;}
extern "C" int r64_read(r24::BatchState*g,r24::Control*c){*g=q64_saved;*c=q64_c;q64_target=0;return q64_hits;}
'''
 src=one(src,q,helper+q);q='gate=post(g,c,tracks.data(),ntracks);';src=one(src,q,'if(q64_target&&c.at==q64_target){q64_saved=g;q64_c=c;++q64_hits;}'+q)
 q='if(inject>0&&m.calls%inject==0&&q==n/2)return false;'
 src=one(src,q,'if(inject>0&&m.calls%inject==0&&q==n/2){std::fprintf(stderr,"R64_LOSS acquired=%d call=%llu\\n",n,m.calls);return false;}')
 (out/'poolmock.cpp').write_text(src);cc(out/'poolmock.cpp',out/'pool.o');others=[]
else:
 src=(headers/'onchip24.cuh').read_text();q='template<bool Plane=false,bool Order=false,class E,class P> __device__ __forceinline__ void onchip_span'
 src=one(src,q,(here/'r64_observe.cuh').read_text()+'\n'+q);q='auto cv=view24<Plane>(s,g.t,w);s.why=post(cv,s.c,s.tracks,s.count);'
 src=one(src,q,'auto cv=view24<Plane>(s,g.t,w);r64_observe(s,g.t,cv);s.why=post(cv,s.c,s.tracks,s.count);');(headers/'onchip24.cuh').write_text(src)
 (headers/'probe.cu').write_text((headers/'pool24.cu').read_text()+(here/'r64_observe_wrap.cu').read_text())
 subprocess.run([nv,'-DGOLX_HAS_CUDA=1','-Dr24_pool_call=r24_real_pool_call','-Dr24_pool_assist=r24_real_pool_assist','-O3','-std=c++17','-arch=sm_75','-c',headers/'probe.cu','-o',out/'pool.o'],check=True)
 fault=(rr/'pool_device_faults.cpp').read_text()
 fault=one(fault,'R24_DEVICE_LOST acquired=%d accepted_native=0\\n",n','R24_DEVICE_LOST acquired=%d call=%u accepted_native=0\\n",n,calls')
 (out/'faults.cpp').write_text(fault);cc(out/'faults.cpp',out/'faults.o');others=[out/'faults.o']
run=out/'r64-oracle';make([out/'loader.o',out/'worker.o',out/'pool.o',*others],run,real=not mock)
if co:print('Native first-event two-phase observer and authentic queue linked.');sys.exit(0)
env=dict(os.environ,GOLX_GPU_R24_CPU64='1',GOLX_GPU_RESIDENT24='32',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_ASSIST='0',GOLX_RESIDENT_STATS='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_ORACLE_ALL_SAMPLES='1')
for k in ('GOLX_TEST_LOST_DEVICE_REPLY','GOLX_MOCK_BATCH_FAIL','GOLX_MOCK_TILE_LIMIT','GOLX_GPU_RESIDENT24_PLANES','GOLX_GPU_RESIDENT24_ORDER','GOLX_R64_FIRST_ORACLE'):env.pop(k,None)
refout=exe(run,[raw,1],dict(env,GOLX_GPU_R24_CPU64='0'),'direct').stdout
r=exe(run,[raw,1],dict(env,GOLX_R64_FIRST_ORACLE='1'),'preaction')
m=re.search(r'R64_FIRST native=(\d+) captured=(\d+) waves=(\d+) internal=(\d+) host_gates=(\d+) odd=(\d+) paired_tiles=(\d+) types=([^\s]+)',r.stderr)
n=(raw.stat().st_size-8)//1032;assert m and int(m[1])==int(m[2])==int(m[4])+int(m[5])==n and int(m[3])>=n and int(m[7])>=n
print(m[0],flush=True)
if '--capture' in sys.argv:assert n==335 and int(m[8].split(',')[5])==n and int(m[3])==1644,'full unfiltered native origin/first due census mismatch'
print('original independent all-soup results are checked, including each soup census',flush=True)
for label,envplus in [('clean',{}),('fragmented',{'GOLX_ORACLE_VIEW_RECORDS':'17','GOLX_GPU_RESIDENT24_ASSIST':'1'}),('refused',{'GOLX_MOCK_TILE_LIMIT':'15'}),('lost1',{'GOLX_MOCK_BATCH_FAIL':'1','GOLX_TEST_LOST_DEVICE_REPLY':'1','GOLX_GPU_RESIDENT24_ASSIST':'1'}),('lost3',{'GOLX_MOCK_BATCH_FAIL':'3','GOLX_TEST_LOST_DEVICE_REPLY':'3'})]:
 z=exe(run,[raw,1],dict(env,**envplus),label);assert z.stdout==refout,label+' changed per-soup census'
 if mock:
  calls=re.findall(r'R24_MOCK calls=(\d+) jobs=(\d+) accepted=(\d+) waves=(\d+) bytes=(\d+) cap=(\d+)',z.stderr);assert calls and sum(int(x[0]) for x in calls)>0
  if label not in ('lost1',):assert sum(int(x[3]) for x in calls)>0
  if label=='refused':assert sum(int(x[5]) for x in calls)>0
  if label.startswith('lost'):assert re.search(r'R64_LOSS acquired=[1-9]\d* call='+label[4:]+r'\b',z.stderr)
 else:
  assert 'GOLX_R24_BATCH groups=' in z.stderr,'no physical CUDA groups'
  if label=='refused':assert re.search(r'R24_DEVICE_CAP refused=[1-9]',z.stderr)
  if label.startswith('lost'):assert re.search(r'R24_DEVICE_LOST acquired=[1-9]\d* call='+label[4:]+r'\b',z.stderr)
  physical=re.findall(r'GOLX_R24_BATCH groups=(\d+) jobs=(\d+) accepted_waves=(\d+)',z.stderr)
  assert physical and sum(int(x[0]) for x in physical)>0 and sum(int(x[2]) for x in physical)>0, 'no real cooperative V5 work'
 if label in ('fragmented','lost1'):assert re.search(r'GOLX_R24_SPARE quanta=[1-9]',z.stderr),'no genuine concurrent native tail'
 print('R64_FINAL',label,'all original per-soup outputs exact',flush=True)

# Base/shuffled scheduling equality on multiple workers with recycled slots.
two_old=exe(run,[raw,2],dict(env,GOLX_GPU_R24_CPU64='0'),'two_old')
two=exe(run,[raw,2],dict(env,GOLX_ORACLE_VIEW_RECORDS='23',GOLX_GPU_RESIDENT24_ASSIST='1'),'two')
assert sorted(two.stdout.splitlines())==sorted(two_old.stdout.splitlines())==sorted(refout.splitlines())
assert ('R24_MOCK calls=' if mock else 'GOLX_R24_BATCH groups=') in two.stderr
print('R64_FINAL two_worker_recycled all original per-soup outputs exact',flush=True)
