"""Build a separate diagnostics-only wrapper; leave timed binaries and worktree unchanged."""
from pathlib import Path
import subprocess, sys, os, shlex, re
def compile_probe(tree,build,out):
    tree,build,out=map(Path,(tree,build,out)); out.mkdir(exist_ok=True,parents=True)
    src=(tree/'src/engines/gun_engine.cpp').read_text()
    src='#include <cstdio>\n'+src
    needle='const auto t_start = std::chrono::steady_clock::now();'
    pos=src.index(needle,src.index('GunResult run_gun_search('))
    src=src[:pos]+src[pos:].replace(needle,needle+'''
    auto diag_sec=[](auto t) {return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();};
    auto diag_stamp=[&](const char* stage) {std::fprintf(stderr, "STAMP %s %.7f\\n",stage,diag_sec(t_start));};
''',1)
    def rep(a,b):
        nonlocal src
        assert src.count(a)==1, a
        src=src.replace(a,b)
    rep('    cuda::GpuRulePlan gpu_plan{};','    diag_stamp("availability");\n    cuda::GpuRulePlan gpu_plan{};')
    rep('    const uint64_t seed_hash = compute_seed_hash(cfg.seed);','    diag_stamp("rule/ship tables");\n    const uint64_t seed_hash = compute_seed_hash(cfg.seed);')
    rep('            if (hits.empty()) return;','            if (hits.empty()) return;\n            auto vstart=std::chrono::steady_clock::now();')
    rep('            if (stop.load(std::memory_order_relaxed)) stopped_early = true;','''            std::fprintf(stderr,"VERIFY %zu %.7f\\n",hits.size(),diag_sec(vstart));
            if (stop.load(std::memory_order_relaxed)) stopped_early = true;''')
    rep('                gpu = screen_gpu(base + offset, n, hits);','''                auto ss=std::chrono::steady_clock::now();
                gpu = screen_gpu(base + offset, n, hits);
                std::fprintf(stderr,"GPU %zu %zu %.7f\\n",n,hits.size(),diag_sec(ss));
                if (const char* path=std::getenv("GOLX_DIAGNOSTIC_HITS")) {
                    if(FILE* fp=std::fopen(path,"a")) {
                        for(auto v:hits) std::fprintf(fp,"%llu\\n",static_cast<unsigned long long>(v));
                        std::fclose(fp);
                    }
                }''')
    rep('= build_reaction_seeds(cfg, rule, compiled);','= build_reaction_seeds(cfg, rule, compiled);\n        diag_stamp("ordered reaction seeds");')
    diagcpp=out/'gun_probe.cpp';exe=out/'golx-profile';obj=out/'gun_probe.o';diagcpp.write_text(src)
    link=shlex.split((build/'CMakeFiles/golx.dir/link.txt').read_text())
    link=[a for a in link if not a.startswith('-Wl,--dependency-file=')]
    flags=(build/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    subprocess.run([link[0],*cfg,'-c',diagcpp,'-o',obj],cwd=build,check=True)
    link.insert(link.index('-o'),str(obj));link[link.index('-o')+1]=str(exe)
    subprocess.run(link,cwd=build,check=True)
    return exe
def run_all(tree,build,logs,description):
    tree,build,logs=map(Path,(tree,build,logs)); logs.mkdir(parents=True,exist_ok=True); out=logs/description
    exe=compile_probe(tree,build,out)
    sys.path.insert(0,str(tree/'scripts'));from compare_revisions import cases
    for n,cmd in cases(False,out):
        case=n.split('_',1)[0]
        if case not in ('G4','G5','G6'):continue
        hits=out/(case+'-hit-ids.txt');hits.write_text('')
        env=dict(os.environ,GOLX_DIAGNOSTIC_HITS=str(hits))
        proc=subprocess.run([exe,*cmd,'--backend','gpu','--threads','2','--json',str(out/(case+'-records.json'))],
                            env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
        (out/(case+'.log')).write_text(proc.stdout);print(n,proc.stdout[:1850],flush=True)
if __name__=='__main__': run_all(*sys.argv[1:5])
