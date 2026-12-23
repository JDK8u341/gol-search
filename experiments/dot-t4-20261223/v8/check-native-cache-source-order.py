"""GOL-test only: deterministic two-order native legacy-cache witness with the 373 existing authentic inputs.
Requires the previously built joint accepted-packet + pristine pair. No source ID, board, key or raw output is embedded.
  python check-native-cache-source-order.py MIXED_DIR COMBINED PRISTINE_V6A BUILD PACKET_OBSERVER NEW_OUT --mock
  python check-native-cache-source-order.py MIXED_DIR COMBINED PRISTINE_V6A BUILD PACKET_OBSERVER NEW_OUT --device NVCC
Both original binary dispatch and a complete standard, no-carry/no-refill diagnostic queue are supported by the production code.
The second mode enforces the order between real views (first singleton drains) without inserting a cache entry or editing any engine.
For a separately built correctness fix ONLY, add --fixed-expectations to require both true gates at native generations 1524/1588 in both orders.
Do not time this audit. Raw phase/census/board/id files stay in the original test runtime. Use a fresh output directory per run.
"""
from pathlib import Path
import os,shlex,subprocess,struct,re,sys,collections,shutil,json
from concurrent.futures import ThreadPoolExecutor
M,C,A,B,P,O=map(lambda x:Path(x).resolve(),sys.argv[1:7]);mock='--mock' in sys.argv;fixed='--fixed-expectations' in sys.argv
assert A!=C and not O.exists(),'need genuine independent V6A reference and fresh output'
O.mkdir(parents=True)
def one(s,a,b):
 assert s.count(a)==1,(s.count(a),a[:100]);return s.replace(a,b)
def tab(fn):
 return [l.split() for l in fn.read_text().splitlines()]
s64=(M/'a.bin').read_bytes();s256=(M/'b.bin').read_bytes();assert s64[:8]==b'R64RAW01' and s256[:8]==b'GLB2CA01'
origin={struct.unpack_from('<I',s64,j)[0]:64 for j in range(8,len(s64),1032)};j=8;assert len(origin)==335
while j<len(s256):
 i,g,l,h,n,r=struct.unpack_from('<6i',s256,j);assert 0<=n<=96 and r==h-l+1 and i not in origin;origin[i]=256;j+=24+28*n+64*r
assert j==len(s256) and len(origin)==373;order=sorted(origin)
def waves(s):
 matches=re.findall(r'^MX_ORDERED_ID_WAVES (.*)$',s,re.M);assert len(matches)==1
 w=list(map(int,matches[0].split()));assert len(w)==len(order);return dict(zip(order,w))
origw=waves((M/'pristine-orig.log').read_text());watch,=[i for i in order if i<16384 and origin[i]==64 and origw[i]==352]
# This is the original separately observed failing seed *in this runtime*, not a shipped list.
watchfile=M/'private-watch-id.txt'
if watchfile.exists():assert int(watchfile.read_text().strip())==watch
base={k:v for k,v in os.environ.items() if not k.startswith(('GOLX_','MX_'))}
base.update(MX_SCHEDULE='bins',MX_FAULT='normal',GOLX_GPU_PRODUCER_PREFIX='0',GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_RESIDENT_STATS='1',MX_WATCH_ID=str(watch))
def run(exe,label,sample='orig',joint=False,first=None,key=None):
 d=O/label;d.mkdir();e=dict(base,MX_SAMPLE=sample,MX_TRACE_DIR=str(d),GOLX_GPU_R24_CPU64='1' if joint else '0',GOLX_GPU_RESIDENT24='24' if joint else '0')
 if first is not None:e['MX_FIRST_GENUINE_ORIGIN']=str(first)
 if key:e['MX_WATCH_BB_LOCAL']=key
 z=subprocess.run([exe,M/'a.bin',M/'b.bin','1'],env=e,timeout=1200,text=True,capture_output=True)
 (d/'local-stdout.txt').write_text(z.stdout);(d/'local-stderr.txt').write_text(z.stderr);assert z.returncode==0,(label,z.returncode)
 w=waves(z.stderr);v=sorted(z.stdout.splitlines());assert any(x.startswith('summary 100000 0 373 ') for x in v)
 states={int(f.name[:9]):f.read_bytes() for f in d.glob('*-states.bin')};assert 1524 in states
 pr=tab(d/'000001524-pre-cache.log');assert all(len(x)>=16 for x in pr)
 target,=[x for x in pr if x[1:3]==['1','1'] and int(x[4])-int(x[3])+1==3 and int(x[6])-int(x[5])+1==4]
 info=tuple(map(int,target[8:16]));post,=[a for a in tab(d/'000001524-post-cache.log')if a[0]==target[0]];postinfo=tuple(map(int,post[8:16]));geo={int(f.name[:9]):f.read_bytes()for f in d.glob('*-geometry.log')};verdict=[tuple(map(int,v)) for v in re.findall(r'MXC_VERDICT at=(\d+) stable=(\d+) peeled_collision=(\d+)',z.stderr)]
 return dict(w=w,v=v,states=states,t=info,post=postinfo,geometry=geo,key=target[7],verdict=verdict,srcids={int(x)for x in re.findall(r'^MX_LOCAL_P2_CERT (\d+)$',z.stderr,re.M)},packets=z.stderr.count('MXP_EXACT '),positive=sum(int(x) for x in re.findall(r'MX_WAVES origin=\d+ host=\d+ device=(\d+)',z.stderr)))
flags=(B/'CMakeFiles/golx_lib.dir/flags.make').read_text()
cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',flags,re.M))else [] for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
ccmd=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text())if not x.startswith('-Wl,--dependency-file=')]
s=(P/'pristine.cpp').read_text()
tag='                                       bool verified_p2_stable) {\n        if (!defer_unknown_ash || verified_p2_stable) {'
s=one(s,tag,'''                                       bool verified_p2_stable) {
        // Native, read-only: logs each authentic donor even when the original cache already has its full metadata.
        const char*cur=std::getenv("MX_WATCH_BB_LOCAL");if(verified_p2_stable&&cur&&bb==std::strtoull(cur,nullptr,16))std::fprintf(stderr,"MX_LOCAL_P2_CERT %llu\\n",(unsigned long long)soup_idx);
        if (!defer_unknown_ash || verified_p2_stable) {''')
(O/'scanner.cpp').write_text(s)
s=(C/'tests/resident24_mixed/mixed-replay.cpp').read_text()
q=' const auto ac=snap(A.b),bc=snap(B.b),at=snap(A.h),bt=snap(B.h),st=snap(tr);'
s=one(s,q,''' // Move one immutable, complete authentic input record. No synthetic cells, flags, cache inserts or forced gate.
 if(const char*req=std::getenv("MX_FIRST_GENUINE_ORIGIN")){const unsigned chosen=std::strtoul(req,nullptr,10);Chunk f{};unsigned n=0;for(auto&q:batches){auto pop=[&](auto&hs,auto&dst){for(auto it=hs.begin();it!=hs.end();++it)if(q.base+it->local_idx==chosen){auto h=*it;h.local_idx+=q.base;dst.push_back(h);hs.erase(it);++n;return;}};pop(q.a,f.a);pop(q.b,f.b);}must(n==1,"existing source exactly once");batches.insert(batches.begin(),std::move(f));}
'''+q);(O/'loader.cpp').write_text(s)
def cc(z):
 file,root,name,extra=z;subprocess.run([ccmd[0],'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(root/'include'),'-I'+str(root/'src/engines'),'-I'+str(root/'src/cuda/resident24'),'-I'+str(C/'tests/resident24_forward'),*cfg,*extra,'-ffunction-sections','-fdata-sections','-c',str(file),'-o',str(O/(name+'.o'))],cwd=B,check=True)
with ThreadPoolExecutor(max_workers=2)as t:list(t.map(cc,[(O/'loader.cpp',C,'load',[]),(O/'loader.cpp',A,'oldload',['-DMX_PRISTINE']),(O/'scanner.cpp',A,'scanner',[])]))
extra=[]
if not mock:
 nv=sys.argv[sys.argv.index('--device')+1];k=Path(shutil.which(nv)or nv).resolve().parent.parent
 extra=['-L'+str(p) for p in(k/'lib64',k/'lib',k/'targets/x86_64-linux/lib')if p.is_dir()]+['-lcudart','-ldl','-pthread']
def link(n,objs):
 l=list(ccmd);i=next(i for i,x in enumerate(l)if 'src/cli/main.cpp.o' in x);l[i:i+1]=list(map(str,objs));l[l.index('-o')+1]=str(O/n);subprocess.run([*l,'-Wl,--gc-sections',*extra],cwd=B,check=True)
pool=[M/'pool.o']+([] if mock else [M/'faults.o'])
link('native',[O/'oldload.o',O/'scanner.o',*pool]);link('joint',[O/'load.o',P/'probe.o',M/'provider.o',M/('expected.o' if mock else 'pfx.o'),*pool])
if '--link-only' in sys.argv:
 print('ORDER_LINKED matched pristine/current observers and authentic order loader; no execution or timing');sys.exit(0)
proto=run(O/'native','n0');assert proto['w']==origw and proto['w'][watch]==352
scan=run(O/'native','s0',key=proto['key']);assert scan['v']==proto['v'] and scan['w']==proto['w'] and scan['states']==proto['states']
candidates={k for k in scan['srcids'] if k!=watch and k//16384==watch//16384 and k in origin};assert len(candidates)==1,('genuine same-bin writer count',len(candidates))
first,=candidates;assert origin[first]==64
report={'native_genuine_p2_issuers':len(scan['srcids']),'same_bin_issuers':len(candidates),'all_inputs':373,'physical':not mock,'fixed_only':fixed,'cases':[]}
for sam in ('orig','all'):
 canon=run(O/'native',sam+'-native-base',sam);primed=run(O/'native',sam+'-native-first',sam,first=first)
 true=(5,1,0,0,0,2,0,3);deg=(5,2,0,0,0,0,0,0)
 def pre_safe(q):
  # A code-only/missing fact is NOT a periodic certificate and must take the genuine fresh path. It is not a changed geometric decision.
  f,p,dx,dy,l,r,t,b=q
  return f in(-1,0,4) or (f&1 and not(f&2) and p in(1,2) and (dx,dy,l,r,t,b)==(0,0,0,2,0,3))
 def post_safe(q):return q[0] in(1,5) and q[1] in(1,2) and q[2:]==(0,0,0,2,0,3)
 assert canon['w']==origw and canon['v']==primed['v'] and canon['verdict']==[(1524,0,0),(1588,1,0)]
 assert pre_safe(canon['t']) and post_safe(canon['post']) and canon['states'][1524]==primed['states'][1524]
 if fixed:
  assert pre_safe(primed['t']) and post_safe(primed['post']) and primed['w']==origw and primed['verdict']==canon['verdict']
  assert primed['states']==canon['states'] and primed['geometry']==canon['geometry']
 else:
  assert canon['post']==true and primed['t']==primed['post']==deg and primed['w'][watch]==336
  assert [i for i in order if canon['w'][i]!=primed['w'][i]]==[watch] and primed['verdict']==[(1524,1,0)]
 for typ,firstarg,r in [('base',None,canon),('first',first,primed)]:
  d=run(O/'joint',sam+'-joint-'+typ,sam,True,firstarg)
  states_exact=d['states']==r['states'];waves_exact=d['w']==r['w'];census_exact=d['v']==r['v'];geometry_exact=d['geometry']==r['geometry'] and d['verdict']==r['verdict'];pre_ok=(pre_safe(d['t']) if (fixed or typ=='base') else d['t']==deg);post_ok=(post_safe(d['post']) if fixed else d['post']==r['post'])
  case={'sample':sam,'order':typ,'native_watch_waves':r['w'][watch],'joint_watch_waves':d['w'][watch],'all_states_exact':states_exact,'all_373_lengths_exact':waves_exact,'full_census_exact':census_exact,'cache_geometry_verdict_exact':geometry_exact,'pre_certificate_expected':bool(pre_ok),'post_certificate_expected':bool(post_ok),'g1524_state_bytes':len(d['states'][1524]),'watched_accepted_packets':d['packets'],'all_joint_device_rounds':d['positive']};report['cases'].append(case);print('ORDER_CASE',case,flush=True)
  assert states_exact and waves_exact and census_exact and geometry_exact and pre_ok and post_ok and d['positive']>0 and d['packets']>0
print('ORDER_DONE',report['native_genuine_p2_issuers'],report['same_bin_issuers'],len(report['cases']),flush=True);(O/'aggregate.json').write_text(json.dumps(report,indent=2))
