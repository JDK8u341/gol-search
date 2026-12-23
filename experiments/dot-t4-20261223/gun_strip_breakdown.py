"""Diagnose the production checkpoint/cooperative host verification and component work, outside reported timings."""
from pathlib import Path
import os,sys,subprocess,shlex
HEADER=r'''
#include <chrono>
#include <atomic>
#include <cstdio>
namespace strip_diag {
static const char* labels[]={"component_extract","motion_compact_miss","motion_other_miss","all_strip","tag_source","seed_to_first","checkpoint_advance","next16","cpu_fixed_probe","cpu_phase","core_pack","compact_call","wide_call"};
struct Counter{std::atomic<unsigned long long> ns{},n{},u{};};
static Counter ct[13];
using clock=std::chrono::steady_clock;
struct Scope{int k;unsigned long long units=0;clock::time_point t=clock::now();~Scope(){auto& c=ct[k];c.ns.fetch_add((clock::now()-t).count(),std::memory_order_relaxed);++c.n;c.u+=units;}};
struct AtEnd{~AtEnd(){for(int i=0;i<13;++i)if(ct[i].n)std::fprintf(stderr,"STRIP_PROFILE %s n=%llu us=%llu units=%llu\n",labels[i],ct[i].n.load(),ct[i].ns.load()/1000,ct[i].u.load());}};static AtEnd at_end;
}
'''
def build(tree,output):
    tree=Path(tree).resolve();b=tree/'build' if (tree/'build').is_dir() else tree/'build-cpu';output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    s=(tree/'src/engines/gun_engine.cpp').read_text()
    def rep(a,z):
        nonlocal s
        assert s.count(a)==1,a;s=s.replace(a,z)
    rep('        had_ships = false;\n        std::vector<MooreComponent> comps = extract_moore_components(grid);',
        '        strip_diag::Scope all{3};had_ships = false;\n        auto comps = [&]{strip_diag::Scope cl{0,grid.population()};return extract_moore_components(grid);}();all.units=comps.size();')
    rep('                    const auto ship = detect_pure_spaceship(pattern, ct.mc.min_x, ct.mc.min_y, compiled, 32);',
        '                    strip_diag::Scope cl{key?1:2,pattern.cells.size()};const auto ship = detect_pure_spaceship(pattern, ct.mc.min_x, ct.mc.min_y, compiled, 32);')
    rep('        peel_inert_bystanders(cand_core, pg);','        strip_diag::Scope phase{9,(unsigned long long)pg};peel_inert_bystanders(cand_core, pg);')
    rep('        probe.clear();\n        probe.load_pattern(core);','        strip_diag::Scope cp{8,core.cells.size()};probe.clear();\n        probe.load_pattern(core);')
    rep('        while (cur_g < cp) {','        {strip_diag::Scope cp_advance{6,(unsigned long long)std::max(0,cp-cur_g)};while (cur_g < cp) {')
    rep('        Pattern2D base_core;','        }\n        Pattern2D base_core;')
    rep('            for (int i = 0; i < delay; ++i) {','            {strip_diag::Scope next16{7,delay};for (int i = 0; i < delay; ++i) {')
    rep('            Pattern2D base2;','            }\n            Pattern2D base2;')
    if 'auto pack=[](const Pattern2D& c,auto& bits,int side) {' in s:
        rep('auto pack=[](const Pattern2D& c,auto& bits,int side) {','auto pack=[](const Pattern2D& c,auto& bits,int side) {strip_diag::Scope cl{10,c.cells.size()};')
    for fn,id_ in [('possible_gun_core_cuda',11),('possible_wide_gun_core_cuda',12)]:
        for v in ['cores','wide']:
            k='cuda::'+fn+'(gpu_plan,'+v+',lo,hi,cert)'
            if k in s:rep(k,'([&]{strip_diag::Scope cl{'+str(id_)+','+v+'.size()};return '+k+';})()')
    f=output/'strip.cpp';o=output/'strip.o';h=output/'strip-probe';f.write_text(HEADER+s)
    fl=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text().splitlines()
    arg=sum((shlex.split(next((l.split('=',1)[1] for l in fl if l.startswith(k+' =')),'')) for k in ['CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS']),[])
    link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[x for x in link if not x.startswith('-Wl,--dependency-file=')]
    subprocess.run([link[0],*arg,'-c',f,'-I'+str(tree/'src/engines'),'-o',o],cwd=b,check=True);link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(h);subprocess.run(link,cwd=b,check=True);return h
if __name__=='__main__':
    tree,out=map(Path,sys.argv[1:3]);gpu=not(len(sys.argv)>3 and sys.argv[3]=='cpu');exe=build(tree,out);sys.path.insert(0,str(tree/'scripts'));from compare_revisions import cases
    for name,args in cases(False,out):
        if name[:2] not in ('G4','G5','G6'):continue
        if not gpu and '-n' in args:args[args.index('-n')+1]='8192'
        tag=name[:2];p=subprocess.run([exe,*args,'--backend','gpu' if gpu else 'cpu','--threads','2','--json',out/(tag+'-records.json')],env=dict(os.environ,GOLX_GPU_FIXED_PROBE='1',GOLX_GPU_FIXED_WIDE='1'),capture_output=True,text=True,check=True);(out/(tag+'.log')).write_text(p.stdout+p.stderr)
        print(tag,*[l for l in p.stderr.splitlines() if 'STRIP_PROFILE' in l],sep='\n',flush=True)
