"""No-timing witness. Record only *ownership* of unchanged native units and accepted physical spans on the existing mixed CPU64-only run, then re-enact that same schedule with the true pristine native AVX worker and original inputs.
python chronological.py MIXED_DIR D48_PACKET_DIR JOINT V6A JOINT_BUILD OUT (--mock MOCK_CADENCE_OBJECT | --device NVCC --faults QUALIFIED_FIXED_FAULTS_OBJECT) [--correction AA1520_PATCH]
Add --exercise LOCAL_WATCH_ID_FILE to run both authentic sample modes and both schedules plus every accepted packet. For already fully fixed input code, use --fixed-expectations without --correction. Use a new, empty result directory for every invocation. Do not copy input, private trace, tape, or detailed output off the runtime. Each role needs its proper ABI. Original semantic gates still run; this test never uses a tape-provided verdict, phase, cache insertion or state.
"""
from pathlib import Path
import sys,re,shlex,subprocess,shutil
M,P,C,V,B,O=map(lambda x:Path(x).resolve(),sys.argv[1:7]); O.mkdir(parents=True,exist_ok=True)
mock='--mock' in sys.argv;fault=Path(sys.argv[sys.argv.index('--mock' if mock else '--faults')+1]).resolve()
def one(s,a,b):
 assert s.count(a)==1,(s.count(a),a[:80]);return s.replace(a,b)
def corrected(s):
 if '--correction' not in sys.argv:return s
 q=Path(sys.argv[sys.argv.index('--correction')+1]).read_text();assert 'diff --git a/src/engines/soup_engine.cpp' in q;q=q.split('diff --git a/src/engines/soup_engine.cpp')[1].split('diff --git')[0]
 hunks=re.split(r'^@@[^\n]*\n',q,flags=re.M)[1:];assert len(hunks)==2
 for h in hunks:
  ls=h.splitlines(True);a=''.join(k[1:]for k in ls if k.startswith((' ','-')));b=''.join(k[1:]for k in ls if k.startswith((' ','+')));s=one(s,a,b)
 return s
rec=r"""
    static void mx_ownership(uint32_t kind,uint64_t id,int at,int n){
     static thread_local std::FILE*out=nullptr;
     if(!out){const char*p=std::getenv("MX_OWN_TAPE");if(!p||!*p)std::abort();out=std::fopen(p,"wb");if(!out||std::fwrite("MXOWN01\n",8,1,out)!=1)std::abort();}
     const uint32_t values[4]={kind,uint32_t(id),uint32_t(at),uint32_t(n)};
     if(id>UINT32_MAX||at<0||n<0||std::fwrite(values,sizeof(values),1,out)!=1)std::abort();
    }
"""
z=corrected((P/'probe.cpp').read_text());z=one(z,'    struct R24Spare {',rec+'    struct R24Spare {')
z=one(z,'            if (!from_resident_post) {','            if (!from_resident_post) {mx_ownership(0,g.soup_idx,g.total_gen(),1);')
z=one(z,'                import_r24(j,a.rounds);','                mx_ownership(1,j.g.soup_idx,j.g.total_gen(),a.rounds);import_r24(j,a.rounds);')
q='        bcfg.prefix_allow=cfg.allow_glider_peeling;';z=one(z,q,'        if(bcfg.enable_producer_prefix||cfg.threads!=1)std::abort();\n'+q)
(O/'record.cpp').write_text(z)
rep=r"""
    // Diagnostic path ONLY. The original queue headers are fresh, both source
    // planes and incoming B256 tracks are loaded through the native helpers.
    // The tape supplies just id + count of original native owner turns.
    if(!std::getenv("MX_OWN_TAPE")||cfg.threads!=1)throw std::runtime_error("private single-worker ownership tape required");
    WorkerContext w(cfg,rule,compiled,cpu,actual_samples);std::map<unsigned,FastSparseGrid24> st;
    cuda::GpuSoupBatchConfig sc{};sc.max_gen=cfg.max_gen;sc.total_soups=cfg.soups;
    cuda::GpuRulePlan plan=cuda::build_gpu_rule_plan(compiled);size_t n64=0,n256=0;
    const bool fetched=cuda::eval_soups_pipeline_view_cuda(plan,sc,[&](const cuda::GpuSoupChunkView&v){
        for(size_t i=0;i<v.n_a_items;i++){auto &h=v.a_headers[i];if(h.flags!=cuda::GPU_SOUP_PROMOTE_CPU_64)std::abort();unsigned id=v.base_soup_idx+h.local_idx;
            auto [it,ok]=st.try_emplace(id);if(!ok)std::abort();uint64_t cur[64]{},odd[64]{};auto*p=v.a_payload+h.payload_off;int n=h.max_y-h.min_y+1;
            for(int k=0;k<n;k++){cur[k+h.min_y]=p[k];odd[k+h.min_y]=p[n+k];}it->second.load_64x64(cur,odd,h.gen,id);++w.stage_b_promoted;++n64;}
        for(size_t i=0;i<v.n_b2_items;i++){auto &h=v.b2_headers[i];if(h.flags!=cuda::GPU_SOUP_PROMOTE_CPU_256)std::abort();unsigned id=v.base_soup_idx+h.local_idx;
            auto [it,ok]=st.try_emplace(id);if(!ok)std::abort();auto*p=v.b2_payload+4ull*h.payload_off;int n=h.max_y-h.min_y+1;
            it->second.load_256x256(p,p+4*n,h.min_y,h.max_y,h.gen,id);w.attach_gpu_peeled_gliders_24(it->second,v,h);++w.stage_b_promoted;++n256;}
    },{});if(!fetched||n64!=335||n256!=38)throw std::runtime_error("unexpected real source coverage");
    auto*f=std::fopen(std::getenv("MX_OWN_TAPE"),"rb");char magic[8];if(!f||std::fread(magic,8,1,f)!=1||std::memcmp(magic,"MXOWN01\n",8))throw std::runtime_error("bad ownership tape");
    uint32_t r[4];size_t got;uint64_t events=0,gpu_spans=0,host_ticks=0,pre_no_four=0,virtual_waves=0;
    while((got=std::fread(r,1,sizeof(r),f))!=0){
       if(got!=sizeof(r)||r[0]>1||r[3]>256||(r[0]==0&&r[3]!=1))throw std::runtime_error("bad ownership unit");
       ++events;auto&g=st.at(r[1]);
       if(!g.in_use||g.soup_idx!=r[1]||g.total_gen()!=int(r[2])){std::fprintf(stderr,"MXT_CURSOR_WRONG ordinal=%llu expected=%u observed=%d live=%d kind=%u budget=%u\n",(unsigned long long)events,r[2],g.total_gen(),int(g.in_use),r[0],r[3]);std::abort();}
       host_ticks+=r[0]==0;gpu_spans+=r[0]==1;if(r[0])virtual_waves+=r[3];
       for(unsigned u=0;u<r[3];u++){
           if(!g.in_use)throw std::runtime_error("native FIRST stop before assigned owner yield");
           // Genuine pristine AVX operator: this independently evaluates all
           // peels, component checks/collisions, cache edits and real finishes.
           const bool pre_gate=cfg.max_gen-g.total_gen()<4 || g.active_tiles.empty() || g.live_pop==0;
           if(pre_gate&&r[0])throw std::runtime_error("actual packet claims wave across true native pre-gate");
           pre_no_four+=pre_gate;w.run_stage_b_grid24_body<true>(g,false);
       }
    }
    if(!std::feof(f)||std::fclose(f))throw std::runtime_error("truncated tape");for(auto&x:st)if(x.second.in_use)throw std::runtime_error("tape abandoned a native soup");
    if(!gpu_spans||!host_ticks||!virtual_waves)throw std::runtime_error("no mixed ownership");
    res.soups_completed=total_soups;res.stage_a_stabilized=w.stage_a_stabilized;res.stage_b_promoted=w.stage_b_promoted;
    for(size_t i=0;i<w.id_to_code.size();i++){const auto n=w.id_counts[i];if(n){res.census[w.id_to_code[i]]+=n;res.total_objects+=n;}}
    for(uint64_t s=0;s<actual_samples;s++){auto& m=res.sample_censuses[s];for(auto&k:w.sample_local_counts[s])m[w.id_to_code[k.first]]+=k.second;}
    std::fprintf(stderr,"MXT_PRISTINE actual64=%zu actual256=%zu ownership_events=%llu native_quanta=%llu no_four_step_prechecks=%llu submitted_spans=%llu submitted_waves=%llu independent_all_finished=1\n",n64,n256,(unsigned long long)events,(unsigned long long)host_ticks,(unsigned long long)pre_no_four,(unsigned long long)gpu_spans,(unsigned long long)virtual_waves);
    return res;
"""
z=corrected((P/'pristine.cpp').read_text());q='SoupResult run_soup_search(const SoupConfig& cfg,';a=z.index(q);q='    const CpuFeatures cpu = compiled.cpu();';z=z[:a]+one(z[a:],q,q+rep);(O/'replay.cpp').write_text('#include <map>\n'+z)
s=(B/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',s,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
l=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text())if not x.startswith('-Wl,--dependency-file=')]
for k,t,prefix in [('record',C,'load'),('replay',V,'oldload')]:
 if '--run-linked' in sys.argv:continue
 subprocess.run([l[0],'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(t/'include'),'-I'+str(t/'src/engines'),'-I'+str(t/'src/cuda/resident24'),*cfg,'-ffunction-sections','-fdata-sections','-c',str(O/(k+'.cpp')),'-o',str(O/(k+'.o'))],cwd=B,check=True)
 objs=[M/(prefix+'.o'),O/(k+'.o')];objs+=([M/'provider.o',M/('expected.o' if mock else 'pfx.o')] if k=='record' else []);objs+=([fault] if mock else [M/'pool.o',fault])
 cmd=l.copy();i=next(i for i,v in enumerate(cmd)if 'src/cli/main.cpp.o'in v);cmd[i:i+1]=list(map(str,objs));cmd[cmd.index('-o')+1]=str(O/k);cmd+=['-Wl,--gc-sections']
 if not mock:
  nv=sys.argv[sys.argv.index('--device')+1];kit=Path(shutil.which(nv)or nv).resolve().parent.parent;cmd+=['-L'+str(p)for p in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib')if p.is_dir()]+['-lcudart','-ldl','-pthread']
 subprocess.run(cmd,cwd=B,check=True)
print('MXT: fixed physical/portable ownership recorder and independently re-enacted native AVX semantic tape linked; diagnostic only.')
if '--exercise' in sys.argv:
 import os,hashlib
 watch=Path(sys.argv[sys.argv.index('--exercise')+1]).read_text().strip();assert watch.isdecimal()
 fixed='--fixed-expectations' in sys.argv or '--correction' in sys.argv
 base={k:v for k,v in os.environ.items() if not k.startswith(('MX_','GOLX_'))}
 base.update(GOLX_GPU_R24_CPU64='1',GOLX_GPU_PRODUCER_PREFIX='0',GOLX_GPU_RESIDENT24='24',GOLX_GPU_RESIDENT24_WAKE='1',GOLX_GPU_RESIDENT24_PEEL='1',GOLX_GPU_RESIDENT24_REFILL='1',GOLX_GPU_RESIDENT24_CARRY='1',GOLX_GPU_RESIDENT24_ASSIST='1',GOLX_RESIDENT_STATS='1',MX_SCHEDULE='bins',MX_FAULT='normal',MX_QTAIL='3')
 def field(src):
  v=[x.split()[1:] for x in src.splitlines() if x.startswith('MX_ORDERED_ID_WAVES ')];assert len(v)==1 and len(v[0])==373
  return tuple(map(int,v[0]))
 def run(exe,folder,name,env):
  env=dict(env,MX_TRACE_DIR=str(folder/(name+'-traces')));Path(env['MX_TRACE_DIR']).mkdir()
  e=subprocess.run([O/exe,M/'a.bin',M/'b.bin','1'],capture_output=True,text=True,env=env,timeout=1800)
  (folder/(name+'.out')).write_text(e.stdout);(folder/(name+'.err')).write_text(e.stderr)
  assert not e.returncode,(name,e.returncode,'see private logs');out=tuple(sorted(e.stdout.splitlines()))
  assert any(x.startswith('summary 100000 0 373 ') for x in out)
  return out,field(e.stderr),e.stderr
 def trace(p):return {x.name:x.read_bytes() for x in p.iterdir()}
 for sm in ('orig','all'):
  cases={}
  for high in (False,True):
   label=sm+('-long' if high else '-short');o=O/('checked-'+label);o.mkdir()
   tape=o/'private-owner.tape';e=dict(base,MX_SAMPLE=sm,MX_WATCH_ID=watch,MX_OWN_TAPE=str(tape),MX_Q1='156' if high else '3',MX_Q2='184' if high else '3')
   if high and mock:e['MX_LATE_SECOND']='1'
   v,per,err=run('record',o,'record',e)
   served=[tuple(map(int,z)) for z in re.findall(r'(?:MX_TWO|MXQ_ASSIST) seq=(\d+) requested=(\d+) served=(\d+)',err)]
   assert served[:2]==([(1,156,156),(2,184,184)] if high else [(1,3,3),(2,3,3)])
   pv,pp,pr=run('replay',o,'pristine',dict(e,GOLX_GPU_RESIDENT24='0',GOLX_GPU_R24_CPU64='0'));assert v==pv and per==pp
   tr=trace(o/'record-traces');assert tr==trace(o/'pristine-traces') and tr['000001524-states.bin']
   expected=[('1524','1')] if high and not fixed else [('1524','0'),('1588','1')]
   for src in (err,pr):assert re.findall(r'MXC_VERDICT at=(\d+) stable=(\d+)',src)==expected
   archive=re.search(r'MXT_PRISTINE actual64=335 actual256=38 ownership_events=(\d+) native_quanta=(\d+) no_four_step_prechecks=(\d+) submitted_spans=(\d+) submitted_waves=(\d+) independent_all_finished=1',pr);assert archive
   ev,host,zero,pkts,waves=map(int,archive.groups());assert ev==host+pkts and host-zero+waves==sum(per)
   wr=[{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',ln)} for ln in err.splitlines() if ln.startswith('MX_WAVES ')]
   assert len(wr)==2 and {w['origin']for w in wr}=={64,256}
   assert sum(w['host']for w in wr)==host-zero and sum(w['device']for w in wr)==waves and sum(w['accepts']for w in wr)==pkts and sum(w['prefix']+w['lost']for w in wr)==0
   eall=dict(e,MX_WATCH_ID='*',MX_OWN_TAPE=str(o/'private-check-all.tape'));av,ap,ae=run('record',o,'every-packet',eall)
   assert v==av and per==ap and tape.read_bytes()==(o/'private-check-all.tape').read_bytes()
   proof=[int(x) for x in re.findall(r'^MXP_EXACT [^\n]*? waves=(\d+) ',ae,re.M)];assert len(proof)==pkts and sum(proof)==waves
   assert 'MXP_BAD' not in ae and len(re.findall(r'^MXP_CAP ',ae,re.M))==sum(w['capacity']for w in wr)
   checksum=hashlib.sha256(('\n'.join(v)+'\n').encode()).hexdigest()
   cases[high]=v,per,tr['000001524-states.bin'];print('MXT_OK',label,'373 native per-source + complete objects + full cache/state traces exact;',ev,'owners,',host,'native turns (',zero,'native first prechecks without a four-gen evaluation),',pkts,'real accepted packets,',waves,'packet waves; objectSHA',checksum,flush=True)
  a,b=cases[False],cases[True];assert a[0]==b[0] and a[2]==b[2]
  ds=[(x,y) for x,y in zip(a[1],b[1]) if x!=y];assert ds==([] if fixed else [(352,336)])
 print('MXT_DONE','corrected' if fixed else 'historical','all 4 owner runs, 4 pure pristine native replays and 4 all-packet audits passed. Private evidence stays on runtime.')
