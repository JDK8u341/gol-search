"""Diagnostic only: measure *actual* control events and evolved prefix of native B2 continuations.
Usage: python gol-soup-g1-controls.py TREE OUT [gpu|cpu] [soup count]
Builds an isolated object and executable; source tree/benchmarked binaries are not changed.
"""
from pathlib import Path
import collections, json, os, re, shlex, subprocess, sys

def build(tree, out):
    tree,out=Path(tree).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    b=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').is_file() else tree/'build-cpu'
    s='#include <cstdio>\n'+(tree/'src/engines/soup_engine.cpp').read_text()
    def after(a,b,data):
        nonlocal s
        pos=s.index(b,s.index(a))+len(b);s=s[:pos]+data+s[pos:]
    after('struct WorkerContext {','struct WorkerContext {',r"""
    struct ControlStats {
        int input_gen=0, first_tg=0, first=0, nc=0, nf=0, nr=0, np=0, ni=0, nt=0, r=0;
        unsigned long long ev=0, first_ev=0, post_reload=0;
        int pre_r=0, ray_tests=0, peel_tests=0, first_w=0, first_h=0;
    } cs;
    bool control_diag=false;
    void cevent(int kind, FastSparseGrid24& g) {
        if(!control_diag) return;
        if(cs.first==0) {
            cs.first=kind; cs.first_tg=g.total_gen(); cs.first_ev=cs.ev; cs.pre_r=cs.r;
        }
    }
    void cend(uint64_t idx) {
        std::fprintf(stderr,"GOLX_B2CONTROL %llu %d %d %d %llu %llu %d %d %d %d %d %d %d %d %llu %d %d %d %d\n",
            (unsigned long long)idx,cs.input_gen,cs.first,cs.first_tg,cs.first_ev,cs.ev,cs.pre_r,cs.r,cs.nc,cs.nf,cs.nr,cs.np,cs.ni,cs.nt,cs.post_reload,cs.ray_tests,cs.peel_tests,cs.first_w,cs.first_h);
        control_diag=false;
    }
""")
    after('void reinject_glider_24','int tg) {','\n        if(control_diag){++cs.ni;cevent(2,g);}')
    after('void reload_seed_grid24','uint64_t soup_idx) {','\n        if(control_diag){++cs.nr;cevent(3,g);}')
    after('void finish_stage_b_grid24','bool already_extracted = false) {','\n        if(control_diag){++cs.nt;cevent(5,g);}')
    after('void try_peel_gliders_24','if (!g.peel_enabled || g.active_tiles.empty()) return;','\n        if(control_diag)++cs.peel_tests;')
    after('void try_peel_gliders_24','g.peeled_gliders.push_back(PeeledGlider{gx0, gy0, dx, dy, tg, static_cast<uint16_t>(m9), m25});','\n            if(control_diag){++cs.np;cevent(1,g);}')
    for name in ['inline void step4_grid24_avx512_impl','void step4_grid24_avx2']:
        after(name,'const size_t eval_n = eval24_tids.size();','\n        if(control_diag){cs.ev+=eval_n; ++cs.r; if(cs.nr)cs.post_reload+=eval_n;}')
    after('void run_stage_b_grid24()','if (tg >= g.next_ray_gen) {','\n                    if(control_diag)++cs.ray_tests;')
    after('void run_stage_b_grid24()','if (force_check || (tg >= g.next_check_gen && g.is_pop_periodic())) {','\n                if(control_diag){++cs.nc;cevent(4,g);}')
    after('void run_stage_b_grid24()','                if (peel_coll && !cfg.allow_glider_peeling) {','\n                    /* all unsuccessful checks counted below */')
    after('void run_stage_b_grid24()','finish_stage_b_grid24(g, true);\n                    return;\n                }','\n                if(control_diag) ++cs.nf;')
    p=s.index('} else if (f & cuda::GPU_SOUP_PROMOTE_CPU_256) {')
    k=s.index('                            run_stage_b_grid24();',p)
    s=s[:k]+s[k:].replace('                            run_stage_b_grid24();',r'''                            cs=ControlStats{}; control_diag=true;cs.input_gen=h.gen;
                            int64_t cx0=0,cy0=0,cx1=-1,cy1=-1;
                            if (stage_b_grid24.bounding_box(cx0,cy0,cx1,cy1,false)) {
                                cs.first_w=static_cast<int>(cx1-cx0+1);cs.first_h=static_cast<int>(cy1-cy0+1);
                            }
                            run_stage_b_grid24();
                            cend(soup_idx);''',1)
    cpp=out/'controls.cpp'; o=out/'controls.o';exe=out/'golx-controls';cpp.write_text(s)
    flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
    subprocess.run([link[0],*cfg,'-I'+str(tree/'src/engines'),'-c',cpp,'-o',o],cwd=b,check=True)
    link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe)
    subprocess.run(link,cwd=b,check=True);return exe

def summarize(lines):
    names='idx inputgen first gen pre ev pre_r r checks fail reload peel reinj finish after_reload ray_tests peel_tests width height'.split()
    cases=[dict(zip(names,map(int,l.split()[1:]))) for l in lines.splitlines() if l.startswith('GOLX_B2CONTROL ')]
    kinds={1:'new_peel',2:'reinject',3:'reload',4:'component_check',5:'finish'}
    def totals(xs):
        return dict(n=len(xs),**{name:sum(c[name] for c in xs) for name in ['pre','ev','pre_r','r','checks','fail','reload','peel','reinj','finish','after_reload','ray_tests','peel_tests']})
    ans=dict(all=totals(cases),first={k:totals([c for c in cases if c['first']==v]) for v,k in kinds.items()})
    for lab,pred in [('any_reload',lambda c:c['reload']>0),('any_peel',lambda c:c['peel']>0),('check_rejected',lambda c:c['fail']>0),('no_state_edit',lambda c:c['peel']+c['reload']+c['reinj']==0),('starts_128sq',lambda c:max(c['width'],c['height'])<=128)]:
        ans[lab]=totals([c for c in cases if pred(c)])
    return ans
if __name__=='__main__':
    tree,out=sys.argv[1:3]
    out=Path(out).resolve();exe=build(tree,out)
    backend=sys.argv[3] if len(sys.argv)>3 else 'gpu';count=sys.argv[4] if len(sys.argv)>4 else '100000'
    cmd=[exe,'soup','--rule','B3/S23','--sym','C1','-n',count,'--max-gen','25000','-s','gpubench_b3s23_','--backend',backend,'--threads','2','--json',out/'G1-controls-result.json']
    run=subprocess.run(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
    (out/'raw.txt').write_text(run.stdout);summary=summarize(run.stdout);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
