"""Compile a diagnostics-only profiler for the fixed-core probe and export exact input geometries.
No change to the timed binary or raw search. Included project source is local to diagnostics."""
from pathlib import Path
import sys,subprocess,os,shlex,struct,collections
code=r'''
#include <array>
#include <cstdio>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cstdint>
namespace diag_probe {
struct Cnt{std::atomic<unsigned long long> calls{},ns{},gens{},qualified{},checked{},wins{};};
static Cnt cnt[10],strip,phase;
static std::mutex out_mtx;
struct Timer{Cnt& c; std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
  unsigned long long gens=0,qual=0,check=0,win=0;
  ~Timer(){++c.calls;c.ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();c.gens+=gens;c.qualified+=qual;c.checked+=check;c.wins+=win;}};
static void report(const char* name,int i,Cnt&c){fprintf(stderr,"SUBPROBE %s %d calls=%llu worker_s=%.6f gens=%llu contained=%llu halo=%llu verified=%llu\n",name,i,c.calls.load(),1e-9*c.ns.load(),c.gens.load(),c.qualified.load(),c.checked.load(),c.wins.load());}
struct Finish{~Finish(){for(int i=0;i<10;++i)report("core",i,cnt[i]);report("strip",-1,strip);report("phase",-1,phase);}};static Finish fin;
template<class P>void save(const P& p, uint64_t idx,int g,int minp,int maxp){const char*path=std::getenv("GOLX_PROBE_INPUTS");if(!path||p.width>160||p.height>160)return;
std::lock_guard guard(out_mtx);FILE*f=fopen(path,"ab");if(!f)return;
uint32_t hd[7]={uint32_t(idx),uint32_t(g),uint32_t(minp),uint32_t(maxp),uint32_t(p.width),uint32_t(p.height),uint32_t(p.cells.size())};
fwrite(hd,sizeof(hd),1,f);for(auto[x,y]:p.cells){unsigned char xy[2]={static_cast<unsigned char>(x),static_cast<unsigned char>(y)};fwrite(xy,2,1,f);}fclose(f);}
}
'''
def build(tree,out):
    tree=Path(tree).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);b=tree/'build' if (tree/'build').is_dir() else tree/'build-cpu';s=(tree/'src/engines/gun_engine.cpp').read_text()
    def rep(a,t):
        nonlocal s
        if s.count(a)!=1:raise RuntimeError(a)
        s=s.replace(a,t,1)
    rep('        had_ships = false;\n        std::vector<MooreComponent> comps', '        diag_probe::Timer strip_clock{diag_probe::strip};\n        had_ships = false;\n        std::vector<MooreComponent> comps')
    rep('        peel_inert_bystanders(cand_core, pg);','        diag_probe::Timer phase_clock{diag_probe::phase};\n        peel_inert_bystanders(cand_core, pg);')
    rep('        probe.clear();\n        probe.load_pattern(core);','''        const int first=cfg.mode==GunMode::Reaction?64:256;
        const int cat=(settle_gen==first||settle_gen==first+16?0:5)+(core.width<=32&&core.height<=32?0:core.width<=64&&core.height<=64?1:core.width<=128&&core.height<=128?2:core.width<=160&&core.height<=160?3:4);
        diag_probe::Timer probe_clock{diag_probe::cnt[cat]};diag_probe::save(core,source_index,settle_gen,min_p,max_p);
        probe.clear();
        probe.load_pattern(core);''')
    pos=s.index('auto probe_core =');start=s.index('            probe.step();',pos);s=s[:start]+s[start:].replace('            probe.step();','            ++probe_clock.gens;probe.step();',1)
    if 'if (base.empty())' in s[pos:]:
        start=s.index('if (base.empty())',pos);s=s[:start]+s[start:].replace('if (base.empty())','++probe_clock.qual; if (base.empty())',1)
    p=out/'diagnostic.cpp';o=out/'diagnostic.o';h=out/'diagnostic';p.write_text(code+s)
    flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text().splitlines()
    args=sum((shlex.split(next((l.split('=',1)[1] for l in flags if l.startswith(k+' =')),'')) for k in ['CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS']),[])
    cmd=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());cmd=[x for x in cmd if not x.startswith('-Wl,--dependency-file=')]
    subprocess.run([cmd[0],*args,'-c',p,'-I'+str(tree/'src/engines'),'-o',o],cwd=b,check=True)
    cmd.insert(cmd.index('-o'),str(o));cmd[cmd.index('-o')+1]=str(h);subprocess.run(cmd,cwd=b,check=True);return h
if __name__=='__main__':
    tree,out=map(Path,sys.argv[1:3]);x=build(tree,out)
    sys.path.insert(0,str(tree/'scripts'));from compare_revisions import cases
    for name,args in cases(False,out):
        if not name.startswith(('G4_','G5_','G6_')):continue
        tag=name.split('_')[0];f=out/(tag+'-inputs.bin');f.write_bytes(b'')
        p=subprocess.run([x,*args,'--backend','gpu','--threads','2','--json',out/(tag+'-records.json')],env=dict(os.environ,GOLX_PROBE_INPUTS=str(f)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
        (out/(tag+'.log')).write_text(p.stdout);print(tag,'; '.join(l for l in p.stdout.splitlines() if 'SUBPROBE' in l),flush=True)
