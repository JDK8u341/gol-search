#!/usr/bin/env python3
"""Unscored, source-pinned V14+atlas activation witness (original production ELF untouched).

python3 THIS.py build /path/to/atlas-source /path/to/fresh-resident-SM75-Release /path/to/empty-sidecar
python3 THIS.py capture /path/to/sidecar G1
# Also capture G2 and G3 with all the original production flags in the environment.
# capture-cpu is an explicit no-device local test, never accepted as GPU evidence.

Only output aggregate activity and immutable hashes. No patterns, samples, or census cross the machine.
"""
from pathlib import Path
import hashlib,json,os,re,shlex,subprocess,sys,tempfile

FLAG='GOLX_GPU_SOUP_PHASE_ATLAS'
PINS={
 'src/engines/soup_engine.cpp':'c6d08905e9ae9c14756a49d488221efbe54084acfd5653ec880682aa2fcfcaf8',
 'src/engines/soup_phase_atlas.hpp':'560d65a73ac888ec41a414d55982b5c2c09464a65a86159fc0822aabefd39b5e',
 'src/engines/soup_phase_atlas_data.inc':'1600ac61d795929122d913312336ccb50ee53b663939933e01401761f900d08e',
 'src/engines/soup_p3_companions.hpp':'6a80a2a4c4f002f9f5d06f2101f049d947955dfd553896c1ec2c8eb4ff19ca79',
 'src/engines/soup_joint_clock.hpp':'421703629532983dc8749ee221910e7a50aff72ce01d0039e296f00d4af70b5a',
 'src/cli/main.cpp':'40846bf91071f491245ab1bc59a821c173a1737602dbf9df782a4c323482b8cc',
 'scripts/run_benchmarks.py':'d7471032500c52129c4f314f83d35516a5cc738c2dfb49962dc1e0820e8c18c2'}
CASES={'G1':('B3/S23',100000,25000,'gpubench_b3s23_'),'G2':('B3/S2-i34q',50000,25000,'gpubench_tlife_'),'G3':('B2e3-jnqr8/S234cijrty',2000,1000,'gpubench_semiexp_')}
def need(b,why):
 if not b:raise SystemExit('unscored atlas witness: '+why)
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def field(s,k):
 m=re.findall(r'^'+re.escape(k)+r':[^=]+=(.+)$',s,re.M);need(len(m)==1,'bad/missing CMake '+k);return m[0]
def once(s,a,b):
 need(s.count(a)==1,'production anchor not unique: '+a[:64]);return s.replace(a,b)
# Frozen tracked-file names from the previously qualified 194-file V14+atlas tree.
# An out-of-tree build, .git metadata and unrelated experiment files never enter
# the canonical source hash; no census or test output is read here.
TRACKED=""".gitignore
CMakeLists.txt
LICENSE
README.md
README.zh-CN.md
docs/ALGORITHM.md
docs/ALGORITHM.zh-CN.md
docs/BENCHMARKS.md
docs/BENCHMARKS.zh-CN.md
docs/GUN_CLI_SINGLE_QUEUE.md
docs/JOINT_CLOCK_CENSUS.md
docs/P3_STATIONARY_COMPANIONS.md
docs/SOUP_CLI_PREPROBE_TWO_QUEUES.md
docs/SPARSE48_EXPERIMENT.md
docs/ash-motion-envelope-correctness.md
docs/soup-phase-atlas.md
include/golx/common/cpu_features.hpp
include/golx/common/hashsoup.hpp
include/golx/common/rle.hpp
include/golx/common/types.hpp
include/golx/core/apgcode.hpp
include/golx/core/bit_sim.hpp
include/golx/cuda/catalyst_cuda.hpp
include/golx/cuda/gpu_rule_plan.hpp
include/golx/cuda/gun_cuda.hpp
include/golx/cuda/soup_cuda.hpp
include/golx/engines/gun_engine.hpp
include/golx/engines/react_engine.hpp
include/golx/engines/ship_engine.hpp
include/golx/engines/soup_engine.hpp
include/golx/progress.hpp
include/golx/rules/rule_compiler.hpp
include/golx/rules/rule_ir.hpp
include/golx/solver/mini_cdcl.hpp
scripts/build.ps1
scripts/build.sh
scripts/check-ash-motion-native.py
scripts/check-joint-clock-native.py
scripts/check-periodic-parts-native.py
scripts/check-soup-cli-preprobe.py
scripts/check-sparse48-native.py
scripts/check-sparse48.sh
scripts/compare_revisions.py
scripts/experiments/t4_gun_phase_replay.cpp
scripts/generate_soup_phase_atlas.cpp
scripts/run_benchmarks.py
scripts/setup_baselines.ps1
scripts/setup_baselines.sh
scripts/small_phase_enumerator.hpp
src/cli/main.cpp
src/common/cpu_features.cpp
src/common/hashsoup.cpp
src/common/rle.cpp
src/core/apgcode.cpp
src/core/bit_sim.cpp
src/core/grid_snapshot.hpp
src/cuda/ash_translation.hpp
src/cuda/catalyst_cuda.cu
src/cuda/column_orbits.hpp
src/cuda/gpu_kernels_common.cuh
src/cuda/gpu_rule_plan.cpp
src/cuda/gun_cuda.cu
src/cuda/gun_wide_absence.hpp
src/cuda/gun_witness_cone.hpp
src/cuda/orbit_fleet64.hpp
src/cuda/period_history.hpp
src/cuda/resident24/control24.hpp
src/cuda/resident24/onchip24.cuh
src/cuda/resident24/order24.hpp
src/cuda/resident24/pool24.cu
src/cuda/resident24/producer_prefix.cu
src/cuda/resident24/producer_prefix.hpp
src/cuda/resident24/resident_wave.cuh
src/cuda/resident24/state24.hpp
src/cuda/resident24/wire24.hpp
src/cuda/shape_match.hpp
src/cuda/soup_cuda.cu
src/cuda/soup_cuda_baseline.cu
src/cuda/soup_pipeline_topology.hpp
src/cuda/soup_ray_slack.hpp
src/cuda/soup_sparse48.cuh
src/cuda/soup_tile_wake.hpp
src/cuda/soup_vertical_life.cuh
src/cuda/stream_parking.cuh
src/cuda/stream_parking_core.hpp
src/engines/center_orbit_tile48.hpp
src/engines/drifter_windows.hpp
src/engines/gun_adaptive_rows.hpp
src/engines/gun_checkpoint_negatives.hpp
src/engines/gun_cli_context.hpp
src/engines/gun_compact_motion.hpp
src/engines/gun_engine.cpp
src/engines/gun_flight.hpp
src/engines/gun_stream_splice.hpp
src/engines/orbit_forest.hpp
src/engines/packed_soup_components.hpp
src/engines/react_engine.cpp
src/engines/ship_engine.cpp
src/engines/soup_cli_context.hpp
src/engines/soup_engine.cpp
src/engines/soup_joint_clock.hpp
src/engines/soup_p3_companions.hpp
src/engines/soup_phase_atlas.hpp
src/engines/soup_phase_atlas_data.inc
src/engines/standalone_cuda_connections.hpp
src/rules/isotropic.hpp
src/rules/isotropic_simd.hpp
src/rules/life_simd.hpp
src/rules/rule_compiler.cpp
src/rules/rule_ir.cpp
src/rules/rule_kernels_avx2.cpp
src/rules/rule_kernels_avx512.cpp
src/rules/rule_kernels_scalar.cpp
src/solver/mini_cdcl.cpp
tests/ash-motion/native-envelope.inc
tests/ash-motion/procedural-seed.inc
tests/fleet/README.md
tests/fleet/check.py
tests/fleet/reference.cpp
tests/forest/oracle.cpp
tests/joint-clock/native_routes.inc
tests/orbit48/README.md
tests/orbit48/check.cpp
tests/orbit48/check.py
tests/orbit48/handoff.cpp
tests/orbit48/handoff.py
tests/periodic-parts/native_worker.inc
tests/resident24_batch/README.md
tests/resident24_batch/check_batch.py
tests/resident24_batch/check_native_peels.py
tests/resident24_batch/check_onchip.py
tests/resident24_batch/check_refill.py
tests/resident24_batch/native_reference/check_actual_gpu.py
tests/resident24_batch/native_reference/device_wave_compare.cu
tests/resident24_batch/native_reference/replay.cpp
tests/resident24_batch/native_reference/test_resident.cu
tests/resident24_batch/oracle_onchip.cuh
tests/resident24_batch/order_model.hpp
tests/resident24_batch/pool_device_faults.cpp
tests/resident24_batch/pool_mock.cpp
tests/resident24_batch/replay.cpp
tests/resident24_batch/test_versions.cpp
tests/resident24_batch/test_wire.cpp
tests/resident24_batch/wake_model.hpp
tests/resident24_cpu64/README.md
tests/resident24_cpu64/check_cpu64.py
tests/resident24_cpu64/r64_first.inc
tests/resident24_cpu64/r64_observe.cuh
tests/resident24_cpu64/r64_observe_wrap.cu
tests/resident24_forward/README.md
tests/resident24_forward/check.py
tests/resident24_forward/check_cpu_transport.py
tests/resident24_forward/native_expected.cpp
tests/resident24_forward/native_expected.hpp
tests/resident24_forward/oracle.cpp
tests/resident24_forward/qa_provider.cu
tests/resident24_forward/qa_provider.hpp
tests/resident24_forward/qa_provider_cpu.cpp
tests/resident24_joint/README.md
tests/resident24_joint/verify_projection.py
tests/resident24_mixed/README.md
tests/resident24_mixed/check_mixed.py
tests/resident24_mixed/mixed-replay.cpp
tests/sparse48/check.cu
tests/sparse48/reference.hpp
tests/support/soup_cli_preprobe_audit.cpp
tests/test_ash_translation.cpp
tests/test_column_orbits.cpp
tests/test_core_solver.cpp
tests/test_cuda_and_gun.cpp
tests/test_deferred_phase_layout.cpp
tests/test_engines.cpp
tests/test_gpu_gun_checkpoints.cpp
tests/test_gpu_gun_fixed_core.cpp
tests/test_gun_adaptive_rows.cpp
tests/test_gun_checkpoint_negatives.cpp
tests/test_gun_cli_queue.cpp
tests/test_gun_compact_motion.cpp
tests/test_gun_periodic_flight.cpp
tests/test_gun_residual_flight.cpp
tests/test_gun_stream_splice.cpp
tests/test_gun_wide_witness.cpp
tests/test_joint_clock.cpp
tests/test_p3_stationary_companions.cpp
tests/test_packed_soup_components.cpp
tests/test_rules.cpp
tests/test_soup_cli_preprobe.cpp
tests/test_soup_phase_atlas.cpp
tests/test_soup_ray_slack.cpp
tests/test_soup_tile_wake.cpp
tests/test_stream_parking.cpp
tests/test_stream_parking_cuda.cu
tests/test_wechsler_shortlex.cpp
tests/verify_results.py""".splitlines()
def source_tree(r):
 def obj(tag,buf):return hashlib.sha1(tag+b' '+str(len(buf)).encode()+b'\0'+buf).digest()
 root={}
 for k in TRACKED:
  f=r/k;need(f.is_file() and not f.is_symlink(),'missing/unexpected tracked source: '+k)
  cur=root;ls=k.split('/')
  for d in ls[:-1]:cur=cur.setdefault(d,{})
  cur[ls[-1]]=(b'100755' if f.stat().st_mode&0o111 else b'100644',obj(b'blob',f.read_bytes()))
 def tree(d):
  rows=[]
  for k,v in d.items():
   if isinstance(v,dict):m,digest=b'40000',tree(v);order=k.encode()+b'/'
   else:m,digest=v;order=k.encode()
   rows.append((order,m+b' '+k.encode()+b'\0'+digest))
  return obj(b'tree',b''.join(z for _,z in sorted(rows)))
 return tree(root).hex()
def pin(r):
 need(all((r/k).is_file() and h(r/k)==v for k,v in PINS.items()),'not exact V14 plus isolated atlas sources')
 need(len(TRACKED)==194 and source_tree(r)=='584741bb35981d1de7b1fb9bc691072d327f5d16','194-file canonical source or executable modes changed')
def build(src,build_dir,out_dir):
 r,b,o=map(lambda s:Path(s).resolve(),(src,build_dir,out_dir));pin(r)
 need(o!=r and o!=b and (not o.exists() or (o.is_dir() and not any(o.iterdir()))),'use empty independent sidecar directory')
 ref=b/'golx';lib=b/'libgolx_lib.a';before=h(ref);archive_before=h(lib)
 cm=(b/'CMakeCache.txt').read_text();need(Path(field(cm,'CMAKE_HOME_DIRECTORY')).resolve()==r,'real source/CMake mismatch')
 for k,v in [('CMAKE_BUILD_TYPE','Release'),('GOLX_ENABLE_CUDA','ON'),('GOLX_EXPERIMENTAL_RESIDENT24','ON'),('CMAKE_CUDA_ARCHITECTURES','75')]:need(field(cm,k)==v,'not expected resident SM75 Release '+k)
 names=subprocess.check_output(['ar','t',str(lib)],text=True).splitlines()
 for k in ('soup_engine.cpp.o','pool24.cu.o','producer_prefix.cu.o','soup_cuda.cu.o'):need(names.count(k)==1,'incomplete true archive: '+k)
 orig=(b/'CMakeFiles/golx_lib.dir/src/engines/soup_engine.cpp.o').read_bytes()
 need(FLAG.encode() in orig and FLAG.encode() in ref.read_bytes() and subprocess.check_output(['ar','p',str(lib),'soup_engine.cpp.o'])==orig,'production ELF/archive lacks real matching atlas object')
 o.mkdir(parents=True,exist_ok=True);cc=field(cm,'CMAKE_CXX_COMPILER');flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();opts=[]
 for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):
  m=re.findall(r'^'+k+r' = ?(.*)$',flags,re.M);need(len(m)==1,'unsupported CMake host flags '+k);opts.extend(shlex.split(m[0]))
 for k,extra in re.findall(r'^# Custom (defines|options): CMakeFiles/golx_lib.dir/src/engines/soup_engine.cpp.o_(?:DEFINES|OPTIONS) = (.*)$',flags,re.M):
  opts.extend(('-D' if k=='defines' else '')+x for x in extra.split(';') if x)
 need('-DGOLX_HAS_CUDA=1' in opts and '-DGOLX_HAS_RESIDENT24=1' in opts,'genuine CUDA/resident flags missing')
 s=(r/'src/engines/soup_engine.cpp').read_text()
 decl='    bool use_phase_atlas = false;'
 methods=r'''
    // Disposable observer only; unique per WorkerContext, relaxed counts do not alter return values.
    std::atomic<uint64_t> probe_calls{0},probe_attempts{0},probe_hits{0},probe_mask{0};
    void report_atlas_route(char kind) const {
        uint64_t obj=0,slots=0; for(auto c:id_counts)obj+=c;
        for(unsigned k=0;k<phase_atlas_ids.size();k++)if(phase_atlas_ids[k])slots|=uint64_t(1)<<k;
        std::fprintf(stderr,"ATLAS_ROUTE_1 %c %u %llu %llu %llu %llu %llu %llu\n",kind,unsigned(use_phase_atlas),
                   (unsigned long long)probe_calls.load(),(unsigned long long)probe_attempts.load(),
                   (unsigned long long)probe_hits.load(),(unsigned long long)probe_mask.load(),
                   (unsigned long long)slots,(unsigned long long)obj);
    }
'''
 s=once(s,decl,decl+methods)
 k='    uint32_t classify_pattern_slow(const Pattern2D& pat) {\n        if (use_phase_atlas) {\n            const int k = detail::phase_atlas::lookup(pat);'
 s=once(s,k,k.replace('        if (use_phase_atlas)', '        probe_calls.fetch_add(1,std::memory_order_relaxed);\n        if (use_phase_atlas)').replace('            const int k','            probe_attempts.fetch_add(1,std::memory_order_relaxed);\n            const int k'))
 k='            if (k >= 0) {\n                uint32_t& id1 = phase_atlas_ids[static_cast<unsigned>(k)];'
 s=once(s,k,k.replace('                uint32_t& id1','                probe_hits.fetch_add(1,std::memory_order_relaxed);\n                probe_mask.fetch_or(uint64_t(1)<<static_cast<unsigned>(k),std::memory_order_relaxed);\n                uint32_t& id1'))
 # Records are emitted in the actual successful-production branch AFTER worker join,
 # not at construction, nor based solely on a driver's "device available" answer.
 for tag,k in [('D','        if (gpu_ok) {\n            for (const auto& wptr : workers) {\n                const WorkerContext& ctx = *wptr;'),('C','\n    for (const auto& wptr : workers) {\n        const WorkerContext& ctx = *wptr;')]:
  s=once(s,k,k+"\n        ctx.report_atlas_route('"+tag+"');")
 srcfile=o/'host-witness.cpp';srcfile.write_text('#include <cstdio>\n'+s);obj=o/'host-witness.o'
 subprocess.run([cc,*opts,'-I'+str(r/'src/engines'),'-c',str(srcfile),'-o',str(obj)],cwd=b,check=True)
 args=[x for x in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
 ix=[i for i,x in enumerate(args) if x.endswith('/src/cli/main.cpp.o')]
 need(len(ix)==1 and args.count('-o')==1 and any(x.endswith('libgolx_lib.a')for x in args),'unsupported native release link')
 diag=o/'golx-atlas-unscored';args[args.index('-o')+1]=str(diag);args.insert(ix[0]+1,str(obj));subprocess.run(args,cwd=b,check=True)
 need(h(ref)==before and h(lib)==archive_before,'production release changed')
 meta={'source_tree':'584741bb35981d1de7b1fb9bc691072d327f5d16','pins':PINS,'original':str(ref),'production_elf':before,'production_archive':archive_before,'sidecar_elf':h(diag)}
 (o/'build.json').write_text(json.dumps(meta,sort_keys=True));print('ATLAS_UNSCORED_BUILD',meta['source_tree'],before,meta['sidecar_elf'],flush=True)
def capture(directory,case,physical=True):
 o=Path(directory).resolve();m=json.loads((o/'build.json').read_text());ref=Path(m['original']);diag=o/'golx-atlas-unscored'
 need(m['source_tree']=='584741bb35981d1de7b1fb9bc691072d327f5d16' and m['pins']==PINS and h(ref)==m['production_elf'] and h(diag)==m['sidecar_elf'] and h(ref.parent/'libgolx_lib.a')==m['production_archive'],'sidecar or production binary identity changed')
 need(case in CASES,'only original G1/G2/G3')
 need(all(x not in os.environ for x in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS')),'start without externally forced CUDA queue configurations')
 for k in ('GOLX_GPU_RESIDENT24','GOLX_GPU_PRODUCER_PREFIX','GOLX_GPU_R24_CPU64','GOLX_GPU_SOUP_SPARSE48','GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES'):need(re.fullmatch('[1-9][0-9]*',os.getenv(k,'')),'keep the original qualified V14 flags, missing '+k)
 rule,n,gens,seed=CASES[case];args=['soup','--rule',rule,'--sym','C1','-n',str(n),'--max-gen',str(gens),'-s',seed,'--backend','gpu','--threads','2']
 def run(binary,env,out):
  q=subprocess.run([str(binary),*args,'--json',str(out)],env=env,capture_output=True,text=True,timeout=1800);need(q.returncode==0,'CLI failed; no scored result')
  names=re.findall(r'^\[golx soup\].*? backend=([^ ]+) ',q.stdout,re.M);need(names==[('gpu' if physical else 'cpu')],'wrong reported backend')
  logs=q.stderr.splitlines();rows=[];rest=[]
  for line in logs:
   if line.startswith('ATLAS_ROUTE_1'):
    z=line.split();need(len(z)==9 and z[1] in ('C','D') and all(v.isdigit() for v in z[2:]),'malformed observer record');rows.append([z[1],*[int(v) for v in z[2:]]])
   else:rest.append(line)
  report=json.loads(out.read_bytes());out.unlink();need(report.pop('elapsed_sec')>0 and report.pop('soups_per_sec')>0,'timing scope missing')
  need(report['rule']==rule and report['soups']==n and report['seed']==seed and report['max_gen']==gens and len(report['sample_indices'])==len(report['sample_censuses'])==100,'not the full original workload/probe')
  return (re.sub(r'\b(?:elapsed|rate)=\d+(?:\.\d+)?s?', 'timing=NA',q.stdout),rest,report),rows
 prior=None
 with tempfile.TemporaryDirectory(dir=o) as td:
  out=Path(td)/'local-report.json'
  for flag in (0,1):
   env=dict(os.environ);env[FLAG]=str(flag)
   base,none=run(ref,env,out);seen,rows=run(diag,env,out)
   need(not none and base==seen and (prior is None or prior==base),'release/observer/flag output mismatch');prior=base
   need(len(rows)==2 and all(row[0]==('D' if physical else 'C') for row in rows),'did not observe two genuine successful-path workers')
   wants=int(case=='G2' and flag==1);calls=tries=hits=mask=objects=0
   for _,active,c,a,hits1,used,cached,n1 in rows:
    need(active==wants and a==(c if active else 0) and 0<=hits1<=a and used==cached and used<1024 and (used!=0)==(hits1!=0),'worker activation, lookup, or actual stored label-ID mask differs')
    calls+=c;tries+=a;hits+=hits1;mask|=used;objects+=n1
   need(calls>0 and objects==base[2]['total_objects']==sum(base[2]['census'].values())>0,'actual original host work/reduction missing')
   if wants:need(0<hits<tries and mask.bit_count()>=2,'no convincing real hits/misses/distinct native IDs')
   else:need(tries==hits==mask==0,'disabled or unsupported rule ran lookup')
   print('ATLAS_ACTIVATION',json.dumps(dict(case=case,flag=flag,route='PHYSICAL_GPU' if physical else 'NO_DEVICE_NATIVE',workers=len(rows),calls=calls,attempts=tries,exact_hits=hits,native_misses=tries-hits,distinct_cached_ids=mask.bit_count(),objects=objects,normalized_release_and_toggle_exact=True,production_elf=m['production_elf']),sort_keys=True),flush=True)
 print('ATLAS_ACTIVATION_OK',case,('PHYSICAL_UNSCORED' if physical else 'LOCAL_NO_DEVICE'),flush=True)
if __name__=='__main__':
 a=sys.argv[1:]
 if len(a)==4 and a[0]=='build':build(*a[1:])
 elif len(a)==3 and a[0] in ('capture','capture-cpu'):capture(a[1],a[2],a[0]=='capture')
 else:raise SystemExit(__doc__)
