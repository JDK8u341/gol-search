"""Build an unscored G2/G4 host-stage sampler. No changes to source / CUDA objects / official executable.
    python gol-cold-stages.py /path/to/source /path/to/diagnostic_dir
Uses current CMake flags and $build/CMakeFiles/golx.dir/link.txt. Requires POSIX clock_gettime.
Usage: call the produced sampler executable with identical golx CLI args; stderr lines prefixed GOLX_STAGE.
Times: monotonic seconds and cumulative process and calling-thread CPU seconds; subtract first marker.
"""
from pathlib import Path
import re,shlex,subprocess,sys
PRE='''
#include <time.h>
#include <cstdio>
namespace {
struct ColdProcSampler {
static double read_clock(clockid_t c){timespec t{};clock_gettime(c,&t);return double(t.tv_sec)+double(t.tv_nsec)*1e-9;}
static void stamp(const char *label){double w=read_clock(CLOCK_MONOTONIC);
std::fprintf(stderr,"GOLX_STAGE %s %.9f %.9f %.9f\\n",label,w,read_clock(CLOCK_PROCESS_CPUTIME_ID),read_clock(CLOCK_THREAD_CPUTIME_ID));}
const char *end; explicit ColdProcSampler(const char *begin,const char*e):end(e){stamp(begin);}
~ColdProcSampler(){stamp(end);}
}; }
'''
def ch(s,old,new):
 if s.count(old)!=1: raise ValueError(f'{old!r}: {s.count(old)} matches, wanted exactly one')
 return s.replace(old,new)
def build(tree,out):
 tree=Path(tree).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 b=next(x for x in (tree/'build',tree/'build-cpu') if (x/'CMakeFiles/golx.dir/link.txt').is_file())
 flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
 cfg=[x for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+key+r' = ?(.*)$',flags,re.M)] if m for x in shlex.split(m[1])]
 link=[c for c in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not c.startswith('-Wl,--dependency-file=')]
 e=tree/'src'/'engines';os=[]
 def obj(name,s):
  fn=out/(name+'.cpp');o=out/(name+'.o');fn.write_text(PRE+s);subprocess.run([link[0],*cfg,'-I'+str(e),'-o',o,'-c',fn],cwd=b,check=True);os.append(str(o))
 def mark(name):return f'\nColdProcSampler::stamp("{name}");\n'
 def scoped(name):return f'\nColdProcSampler sampling("{name}.begin","{name}.end");\n'
 s=(e/'soup_engine.cpp').read_text();cut=s.index('SoupResult run_soup_search(');before=s[:cut];s=s[cut:]
 s=ch(s,'const auto t0 = std::chrono::steady_clock::now();','const auto t0 = std::chrono::steady_clock::now();'+mark('soup.begin'))
 for token,label in [('const cuda::GpuRulePlan plan = cuda::build_gpu_rule_plan(compiled);','soup.rule_plan'),('cuda::build_gpu_ash_strip_plan(rule, compiled, ash_shape_codes);','soup.ash_plan'),('cuda::build_gpu_ship_peel_table(compiled, &ship_class_codes);','soup.ship_plan'),('bcfg.allow_stage_b_odd_phase = workers[0]->use_tile24;','soup.workers')]:s=ch(s,token,token+mark(label))
 token='auto on_view = [&](const cuda::GpuSoupChunkView& view) {';s=ch(s,token,token+scoped('soup.on_view'))
 token='gpu_ok = cuda::eval_soups_pipeline_view_cuda(plan, bcfg, on_view, host_seed_fn);';s=ch(s,token,scoped('soup.pipeline')+token)
 token='stop_pool();\n\n        if (gpu_ok) {';s=ch(s,token,'stop_pool();'+mark('soup.after_stop')+'\n        if (gpu_ok) {')
 obj('soup-phases',before+s)
 g=(e/'gun_engine.cpp').read_text()
 for token,label in [('const auto t_start = std::chrono::steady_clock::now();','gun.begin'),('const bool try_gpu = (cfg.use_gpu && cuda::is_cuda_available());','gun.available'),('gpu_plan = cuda::build_gpu_rule_plan(compiled);','gun.rule_plan'),('gpu_ship_table = cuda::build_gpu_ship_peel_table(compiled);','gun.ship_plan')]:g=ch(g,token,token+mark(label))
 token='gpu = screen_gpu(base + offset, n, hits);';g=ch(g,token,mark('gun.screen.begin')+token+mark('gun.screen.end'))
 token='if (pending.valid()) pending.get();';g=ch(g,token,mark('gun.checkpoint.end')+token)
 token='const std::vector<cuda::CudaGunCheckpoint>& state) {';g=ch(g,token,token+scoped('gun.verify'))
 token='const auto t_end = std::chrono::steady_clock::now();';g=ch(g,token,mark('gun.end')+token)
 obj('gun-phases',g)
 li=link.index('-o');link[li:li]=os;link[link.index('-o')+1]=str(out/'golx-phases');subprocess.run(link,cwd=b,check=True);print('diagnostic',out/'golx-phases')
if __name__=='__main__':build(*sys.argv[1:])
