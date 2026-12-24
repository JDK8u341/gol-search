"""Joint, UNSCORED R64 + producer first-origin/rollback/census check. Both raw captures must already exist on this machine.
Usage: python check_mixed.py COMBINED IMMUTABLE_V6A COMBINED_RELEASE_BUILD OUT CPU64.bin CPU256.bin (--mock | --device NVCC) [--compile-only].
All full states, tables, input records and per-soup output remain on this machine. No timing or production source changes.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,re,subprocess,shlex,json,struct,hashlib,gzip,shutil
C,A,B,O,S,P=map(lambda x:Path(x).resolve(),sys.argv[1:7]);here=Path(__file__).resolve().parent;O.mkdir(parents=True,exist_ok=True)
mock='--mock' in sys.argv;nv=None if mock else sys.argv[sys.argv.index('--device')+1];only='--compile-only' in sys.argv
def inputz(p,name):
 d=p.read_bytes();d=gzip.decompress(d) if d[:2]==b'\x1f\x8b' else d;q=O/name;q.write_bytes(d);return q,d
if not only:
 S,sa=inputz(S,'a.bin');P,pb=inputz(P,'b.bin')
 assert sa[:8]==b'R64RAW01' and len(sa)==8+335*1032
 als=sorted((sa[i:i+1032] for i in range(8,len(sa),1032)),key=lambda z:struct.unpack_from('<I',z)[0])
 aid={struct.unpack_from('<I',z)[0] for z in als};assert len(aid)==335
 # CPU64 canonical digest excludes stream magic; match the independent original standalone check.
 assert hashlib.sha256(b''.join(als)).hexdigest()=='6a523bbcedc77f8c0189e4025c735beb77eafa95615c3993bd606f76c6a068aa'
 bls=[];i=8;assert pb[:8]==b'GLB2CA01'
 while i<len(pb):
  idx,gen,lo,hi,nt,nr=struct.unpack_from('<6i',pb,i);assert nr==hi-lo+1 and 0<=nt<=96 and 1<=nr<=256
  k=24+28*nt+64*nr;assert i+k<=len(pb);bls.append((idx,pb[i:i+k]));i+=k
 assert i==len(pb) and len(bls)==38 and len({j for j,k in bls})==38 and not (aid&{j for j,k in bls})
 assert hashlib.sha256(pb[:8]+b''.join(k for j,k in sorted(bls))).hexdigest()=='c0ead81a17383ea60d7a56824973b832149e7adb3b3a88f92a09674cf5dd3a5a'
worker='src/engines/soup_engine.cpp';s=(C/worker).read_text()
def one(s,a,b):
 assert s.count(a)==1,(s.count(a),a);return s.replace(a,b)
q='namespace golx {\nnamespace {'
s=one(s,q,'extern "C" void mx_admit(void*,int,unsigned,unsigned,int,size_t,bool);extern "C" void mx_work_id(unsigned long long,int,int);extern "C" void mx_lost_member(unsigned long long);\n'+q)
# Independent observed native identities (not just output counts). Access after genuine load & ledger, before importing any producer packet.
for orig,native,reg,loc in [(64,'g.load_64x64(rows,prev,h.gen,soup_idx);','g',1),(64,'stage_b_grid24.load_64x64(rows, prev, h.gen, soup_idx);','stage_b_grid24',0),
 (256,'attach_gpu_peeled_gliders_24(g,view,h);','g',1),(256,'stage_b_grid24.load_256x256(src_cur, src_prev, h.min_y, h.max_y, h.gen, soup_idx);\n                            attach_gpu_peeled_gliders_24(stage_b_grid24, view, h);','stage_b_grid24',0)]:
 z=f'mx_admit(this,{("int(&j-r24jobs.data())" if loc else "-1")},unsigned({reg}.soup_idx),{orig},{reg}.start_gen,{reg}.peeled_gliders.size(),{("j.fresh" if loc else "true")});'
 s=one(s,native,native+z)
q='g.gen += 4;\n            g.has_prev_odd = true;';s=one(s,q,q+'mx_work_id(g.soup_idx,0,1);')
q='const int ngpu=width-reserved;';s=one(s,q,q+'for(int mi=0;mi<ngpu;++mi)mx_work_id(r24jobs[r24batch[mi].slot].g.soup_idx,7,1);')
q='r24failed=true;fallback();return;\n            }';s=one(s,q,'for(int mi=0;mi<ngpu;++mi){auto id=r24jobs[r24batch[mi].slot].g.soup_idx;mx_lost_member(id);mx_work_id(id,5,1);}'+q)
q='if(a.why==r24::Gate::capacity){run_stage_b_grid24_body<false>(j.g,false);continue;}'
s=one(s,q,'if(a.why==r24::Gate::capacity)mx_work_id(j.g.soup_idx,4,1);else{mx_work_id(j.g.soup_idx,3,1);mx_work_id(j.g.soup_idx,1,a.rounds);}'+q)
q='++producer_applied;producer_waves+=j.ctrl.count;producer_crossed+=j.ctrl.count>256;';s=one(s,q,q+'mx_work_id(j.g.soup_idx,2,j.ctrl.count);mx_work_id(j.g.soup_idx,6,1);')
(O/'combined_observer.cpp').write_text(s)
# On the pristine original worker the only instrumentation is an independent +1
# at the already executed AVX 4-generation update; no new allocator or flow.
old=(A/worker).read_text();q='namespace golx {\nnamespace {';old=one(old,q,'extern "C" void mx_work_id(unsigned long long,int,int);\n'+q)
q='g.gen += 4;\n            g.has_prev_odd = true;';old=one(old,q,q+'mx_work_id(g.soup_idx,0,1);');(O/'pristine_observer.cpp').write_text(old)

rdir=C/'src/cuda/resident24';h=C/'tests/resident24_forward';batch=C/'tests/resident24_batch'
def cfg(x):
 f=(x/'CMakeFiles/golx_lib.dir/flags.make').read_text();return sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',f,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
flags=cfg(B)
link=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
# Unchanged baseline/combined TUs have different view layouts; compile both loader+worker with matching headers.
def cc(inp,out,base=C,more=()):
 args=[link[0],'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(base/'include'),'-I'+str(base/'src/engines'),'-I'+str(base/'src/cuda/resident24'),'-I'+str(h),*more,*flags,'-ffunction-sections','-fdata-sections','-c',str(inp),'-o',str(out)]
 subprocess.run(args,cwd=B,check=True)
def cu(src,dst,extra=()):subprocess.run([nv,'-O3','-std=c++17','-arch=sm_75','-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(C/'include'),'-I'+str(h),'-I'+str(rdir),*extra,'-c',src,'-o',dst],check=True)
def make(objs,name):
 l=link.copy();i=next(i for i,x in enumerate(l) if 'src/cli/main.cpp.o' in x);l[i:i+1]=[str(O/(z+'.o')) for z in objs];l[l.index('-o')+1]=str(O/name)
 if not mock:
  kit=Path(shutil.which(nv) or nv).resolve().parent.parent;l +=['-L'+str(z) for z in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib') if z.is_dir()]+['-lcudart','-ldl','-pthread']
 l+=['-Wl,--gc-sections'];subprocess.run(l,cwd=B,check=True)
tasks=[(O/'combined_observer.cpp','worker',C,()),(here/'mixed-replay.cpp','load',C,()),(O/'pristine_observer.cpp','oldworker',A,()),(here/'mixed-replay.cpp','oldload',A,('-DMX_PRISTINE',))]
if mock:tasks+= [(h/'native_expected.cpp','expected',C,('-Drun_soup_search=unused_mixed_oracle_search',)),(h/'qa_provider_cpu.cpp','provider',C,())]
# Stock real pool protocol, or stock CPU emulation. The only fault-wrapper change is printing call number after acquiring the reply. No scheduling/counters used for scores.
if mock:
 pm=(batch/'pool_mock.cpp').read_text();q='if(inject>0&&m.calls%inject==0&&q==n/2)return false;';pm=one(pm,q,'if(inject>0&&m.calls%inject==0&&q==n/2){mx_ack_loss(n);std::fprintf(stderr,"MX_POOL_LOST acquired=%d call=%llu\\n",n,m.calls);return false;}');(O/'poolmock.cpp').write_text('extern "C" void mx_ack_loss(int);\n'+pm);tasks.append((O/'poolmock.cpp','pool',C,()))
else:
 f=(batch/'pool_device_faults.cpp').read_text();f=one(f,'std::fprintf(stderr,"R24_DEVICE_LOST','mx_ack_loss(n);std::fprintf(stderr,"R24_DEVICE_LOST');f=one(f,'R24_DEVICE_LOST acquired=%d accepted_native=0\\n",n','MX_POOL_LOST acquired=%d call=%u accepted_native=0\\n",n,calls');(O/'faults.cpp').write_text('extern "C" void mx_ack_loss(int);\n'+f);tasks.append((O/'faults.cpp','faults',C,()))
# Private, disposable directory: permit explicit reuse of already compiled sources across local acceptance checks.
if '--run-only' not in sys.argv:
 if '--relink-loader' in sys.argv:tasks=[z for z in tasks if z[1] in ('load','oldload','oldworker')]
 with ThreadPoolExecutor(max_workers=2) as t:
  list(t.map(lambda z:cc(z[0],O/(z[1]+'.o'),z[2],z[3]),tasks))
 if not mock and '--relink-loader' not in sys.argv:
  cu(rdir/'pool24.cu',O/'pool.o',['-Dr24_pool_call=r24_real_pool_call','-Dr24_pool_assist=r24_real_pool_assist']);cu(h/'qa_provider.cu',O/'provider.o');cu(rdir/'producer_prefix.cu',O/'pfx.o')
 common=['pool']+([] if mock else ['faults'])
 make(['oldload','oldworker',*common],'pristine')
 make(['load','worker','provider',*( ['expected'] if mock else ['pfx']),*common],'combined')
if only:print('MX: linked native standalone + complete mixed '+('portable' if mock else 'SM75 physical')+' replay.');sys.exit(0)
# Counterbalanced performance is separate. The checks below compare exact complete per-soup output as full strings, not just hash counts.
base={k:v for k,v in os.environ.items() if not k.startswith(('MX_','GOLX_GPU_R24_CPU64','GOLX_GPU_PRODUCER','GOLX_TEST_','GOLX_MOCK_','GOLX_ORACLE_','GOLX_R64_FIRST'))}
base.update(GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_GPU_RESIDENT24_CARRY='1',GOLX_RESIDENT_STATS='1')
def run(binary,label,schedule,th,sample,a,p,res='24',pfx_fault='normal',pool_fault=''):
 env=dict(base,MX_SCHEDULE=schedule,MX_SAMPLE=sample,MX_FAULT=pfx_fault,GOLX_GPU_R24_CPU64=str(a),GOLX_GPU_PRODUCER_PREFIX=str(p),GOLX_GPU_RESIDENT24=res)
 if pool_fault.startswith('lost'):env.update(GOLX_MOCK_BATCH_FAIL=pool_fault[4:],GOLX_TEST_LOST_DEVICE_REPLY=pool_fault[4:])
 if pool_fault=='cap':env.update(GOLX_MOCK_TILE_LIMIT='15')
 x=subprocess.run([str(O/binary),str(S),str(P),str(th)],capture_output=True,text=True,env=env,timeout=1800);(O/(label+'.log')).write_text(x.stderr)
 if x.returncode:raise RuntimeError((label,x.returncode,x.stderr[-1800:]))
 v=tuple(sorted(x.stdout.splitlines()));assert any(z.startswith('summary 100000 0 373 ') for z in v),label
 return v,x.stderr
def fields(t,k):
 return [{a:int(b) for a,b in re.findall(r'(\w+)=(\d+)',q)}for q in t.splitlines() if q.startswith(k+' ')]
def per_id(t):
 v=[ln.split()[1:] for ln in t.splitlines() if ln.startswith('MX_ORDERED_ID_WAVES ')];assert len(v)==1 and len(v[0])==373;return tuple(map(int,v[0]))
gold={};native={};result={};digest=lambda v:hashlib.sha256(('\n'.join(v)+'\n').encode()).hexdigest()
for sample in ('orig','all'):
 label='pristine-'+sample;gold[sample],pt=run('pristine',label,'bins',1,sample,0,0,'0');per_origin_seed=per_id(pt)
 label='combined-native-'+sample;v,t=run('combined',label,'bins',1,sample,0,0,'0');assert v==gold[sample] and per_id(t)==per_origin_seed,label
 ws={z['origin']:z for z in fields(t,'MX_WAVES')};assert set(ws)=={64,256} and all(not sum(z[k] for k in ('device','prefix','submitted','prefix_jobs')) for z in ws.values())
 native[sample]={ori:v['host']for ori,v in ws.items()};assert native[sample][64]==235670
 print('MX_NATIVE',sample,'origins',native[sample], 'all-object/sample/metadata sha',digest(v),flush=True)
 def case(label,sched,th,a,p,res='24',pf='normal',xf=''):
  key=sample+'-'+label;v,t=run('combined',key,sched,th,sample,a,p,res,pf,xf);assert v==gold[sample] and per_id(t)==per_origin_seed,key+' full per-soup census, per-soup native generations or summary'
  assert fields(t,'MX_VIEWS')[0]['originals_immutable']==1,key+' original CPU64/B256 planes/headers/tracks changed'
  binds=fields(t,'MX_BIND');assert len(binds)==1 and binds[0]['original']==373
  z=binds[0];w={q['origin']:q for q in fields(t,'MX_WAVES')};assert set(w)=={64,256}
  for ori in (64,256):
   q=w[ori];assert q['host']+q['device']+q['prefix']==native[sample][ori],(key,ori,q,native[sample])
   assert q['submitted']==q['accepts']+q['capacity']+q['lost'],(key,ori,q)
  assert not w[64]['prefix'] and not w[64]['prefix_jobs'] and (a or w[64]['submitted']==0),(key,w[64])
  if a and not xf:assert w[64]['device']>0,(key,w[64])
  if not p:assert not z['reads'] and not w[256]['prefix'],key
  if p and not xf:assert z['reads']==38,key
  if p and pf=='normal' and not xf:assert w[256]['prefix']==8864 and w[256]['prefix_jobs']==38,key
  if p and pf=='lost':
   assert w[256]['prefix']==w[256]['prefix_jobs']==0,key
   tag,field=('FORWARD_CPU_TRANSPORT','dropped') if mock else ('FORWARD_SOURCE','acquired_lost');assert sum(j[field]for j in fields(t,tag))==z['reads']>0,key
  if p and pf=='cap':
   tag,refuse=('FORWARD_CPU_TRANSPORT','refused') if mock else ('FORWARD_SOURCE','refused');obs=fields(t,tag)
   assert sum(j[refuse] for j in obs)>0 and sum(j['accepted']for j in obs)==w[256]['prefix_jobs']>0 and z['reads']==38,key
  if xf.startswith('lost'):
   q=fields(t,'MX_POOL_LOST');assert q and any(j['call']==int(xf[4:]) and j['acquired']>0 for j in q) and w[64]['lost']+w[256]['lost']>0,(key,q,w)
  if xf=='cap':assert w[64]['capacity']>0 and w[256]['capacity']>0,(key,w)
  if a and p and sched=='bins' and th==1:assert z['reuse64to256']>0 and z['reuse256to64']>0,(key,z)
  if a and p and not xf:assert z['slots']>0,key
  if not mock and not xf.startswith('lost'):assert fields(t,'GOLX_R24_BATCH'),key+' no physical pool activity'
  result[key]={'bind':z,'work':w,'acknowledged_lost_group':fields(t,'MX_MIXLOST'),'mixed_views':fields(t,'MX_VIEWS')[0]['mixed'],'census_sha256':digest(v)}
  print('MX_EXACT',key,'schedule',sched,'reuse',z['reuse64to256'],z['reuse256to64'],'producer',w[256]['prefix'],'poolloss',w[64]['lost'],w[256]['lost'],'poolcap',w[64]['capacity'],w[256]['capacity'],flush=True)
 # Exact original captured index bins, 4 independent flags, actual work only for the enabled origin.
 for a,p in ((0,0),(1,0),(0,1),(1,1)):case('native-bins-'+str(a)+str(p),'bins',1,a,p)
 # Fragmentation/true raw identity under simultaneous scheduling and both cross-origin reuse directions.
 case('two-workers','stress',2,1,1,'12')
 # Entire B2 source as one bounded transaction to force both positive accepted checkpoints and refusals.
 case('prefix-lost','full',1,1,1,'24','lost')
 case('prefix-cap','full',1,1,1,'24','cap')
 # Genuine mixed slots at first/third returned transaction, then exact fallback; separate origin-specific simultaneous caps.
 case('pool-lost1','stress',1,1,1,'8','normal','lost1')
 case('pool-lost3','stress',1,1,1,'8','normal','lost3')
 case('pool-cap','stress',1,1,1,'8','normal','cap')
 # Cross-boundary: lose physically acquired producer checkpoint while the pool independently refuses bounded states.
 case('both-faults','full',1,1,1,'24','lost','cap')
for sample in ('orig','all'):
 losses=[j for k,v in result.items() if k.startswith(sample+'-pool-lost') for j in v['acknowledged_lost_group']]
 assert any(z['cpu64']>0 and z['prior_prefix256']>0 and z['cpu64']+z['cpu256']==z['total'] for z in losses),('No single genuinely acquired-and-discarded group mixed CPU64 with anchored accepted producer checkpoint',losses)
res={'unscored':True,'mode':'mock' if mock else 'physical-device','direct_all_waves':native,'cases':result};(O/'mixed-numeric.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
print('MIXED_GATES_PASS',len(result),'native references=4','unique origins=373','positive per-origin work with all possible fault matrices tested above')
