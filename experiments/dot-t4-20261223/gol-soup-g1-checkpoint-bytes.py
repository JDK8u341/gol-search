"""Diagnostic only: projected resident T24 checkpoint traffic on actual B2 soup handoffs.
The dot-cloud native/Colab build is separate from measured binaries. No timing claims.
Usage: python SCRIPT SOURCE_WITH_BUILD OUT [gpu|cpu] [n=100000].
"""
from pathlib import Path
import re,shlex,subprocess,sys,json
def main(tree,out,backend='gpu',n='100000'):
    tree,out=Path(tree).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    b=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').exists() else tree/'build-cpu'
    s='#include <cstdio>\n'+(tree/'src/engines/soup_engine.cpp').read_text()
    def after(a,needle,t):
        nonlocal s
        k=s.index(needle,s.index(a))+len(needle);s=s[:k]+t+s[k:]
    after('struct WorkerContext {','struct WorkerContext {',r"""
    struct CheckpointTraffic {
        // 0=peel_due,1=possible_peel,2=ray_due,3=ambiguous_ray,
        // 4=component_check,5=finish,6=unique_any_due,7=unique_refined.
        struct Bin {unsigned long long n=0,active=0,all=0,dirty=0,nz=0;};
        std::array<Bin,8> bins{};
        bool enabled=false;
        std::array<std::vector<uint8_t>,2> touched;
        std::array<unsigned,2> dirty_n{};
        std::array<bool,2> sampled{};
        int max_alloc=0,max_active=0;
        unsigned nr_reloads=0, soup_n=0, step=0;
        void reset_track() {sampled.fill(false);dirty_n.fill(0); for(auto& x:touched)x.clear();}
        void start(){enabled=true;reset_track();++soup_n;step=0;}
        void mark(unsigned tile){
            if(!enabled)return;
            for(int k=0;k<2;++k){
                auto& v=touched[k];if(v.size()<=tile)v.resize(tile+1);
                if(!v[tile]){v[tile]=1;++dirty_n[k];}
            }
        }
        void round(){if(enabled){sampled.fill(false);++step;}}
        void capture(int kind,const FastSparseGrid24& g) {
            if(!enabled)return;
            max_alloc=std::max(max_alloc,int(g.tiles.size()));
            max_active=std::max(max_active,int(g.active_tiles.size()));
            auto count=[&](int b){ auto& a=bins[b];++a.n;a.active+=g.active_tiles.size();a.all+=g.tiles.size();};
            count(kind);
            // Full mirror at every due event, or only if the cheap original
            // reject cannot prove no work. All events in one *round*, not gen
            // number, share one snapshot; reload invalidates both mirrors.
            for(int k=int(kind==0||kind==2?0:1);k>=0;--k){
                if(sampled[k])continue;
                sampled[k]=true;count(6+k);
                auto& a=bins[6+k];a.dirty+=dirty_n[k];dirty_n[k]=0; touched[k].clear();
                for(const auto& t:g.tiles) a.nz += (t.pop!=0 || t.r1_nz);
            }
        }
        ~CheckpointTraffic(){
            std::fprintf(stderr,"GOLX_CTRLPEAK %u %d %d %u\n",soup_n,max_alloc,max_active,nr_reloads);
            for(int i=0;i<8;++i){const auto&a=bins[i];std::fprintf(stderr,"GOLX_CTRLBYTES %d %llu %llu %llu %llu %llu\n",i,a.n,a.active,a.all,a.dirty,a.nz);}
        }
    } traffic;
""")
    after('inline void commit_tile24_result','uint16_t new_pop) {','\n        traffic.mark(tid);')
    after('void run_stage_b_grid24()','while (g.in_use) {','\n            traffic.round();')
    after('void run_stage_b_grid24()','if (tg >= g.next_ray_gen) {','\n                    traffic.capture(2,g);bool first_ambig=true;')
    after('void run_stage_b_grid24()','                            bool violated = false;','\n                            if(first_ambig){traffic.capture(3,g);first_ambig=false;}')
    after('void try_peel_gliders_24','if (!g.peel_enabled || g.active_tiles.empty()) return;','\n        traffic.capture(0,g);')
    after('void try_peel_gliders_24','            if (!boxes_built) {','\n                traffic.capture(1,g);')
    after('void run_stage_b_grid24()','if (force_check || (tg >= g.next_check_gen && g.is_pop_periodic())) {','\n                traffic.capture(4,g);')
    after('void finish_stage_b_grid24','bool already_extracted = false) {','\n        traffic.capture(5,g);')
    after('void reload_seed_grid24','uint64_t soup_idx) {','\n        if(traffic.enabled){++traffic.nr_reloads;traffic.reset_track();}')
    p=s.index('} else if (f & cuda::GPU_SOUP_PROMOTE_CPU_256) {')
    k=s.index('                            run_stage_b_grid24();',p)
    s=s[:k]+s[k:].replace('                            run_stage_b_grid24();','                            traffic.start();run_stage_b_grid24();traffic.enabled=false;',1)
    cpp=out/'bytes.cpp';cpp.write_text(s);o=out/'bytes.o';exe=out/'golx-bytes'
    flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
    subprocess.run([link[0],*cfg,'-I'+str(tree/'src/engines'),'-c',cpp,'-o',o],cwd=b,check=True);link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe);subprocess.run(link,cwd=b,check=True)
    cmd=[exe,'soup','--rule','B3/S23','--sym','C1','-n',n,'--max-gen','25000','-s','gpubench_b3s23_','--backend',backend,'--threads','2','--json',out/'result.json']
    run=subprocess.run(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True);(out/'output.log').write_text(run.stdout)
    labels=['peel_due','possible_peel','ray_due','ambiguous_ray','component_check','finish','unfiltered_unique','filtered_unique']
    data={label:dict(n=0,active=0,alloc=0,committed_dirty=0,nonempty=0) for label in labels};peaks=[]
    for line in run.stdout.splitlines():
        if line.startswith('GOLX_CTRLPEAK '):peaks.append(list(map(int,line.split()[1:])))
        if line.startswith('GOLX_CTRLBYTES '):
            k,*vs=map(int,line.split()[1:]);d=data[labels[k]]
            for key,val in zip(d,vs):d[key]+=val
    ans={'events':data,'peaks_per_worker_soups_max_alloc_max_active_reloads':peaks,
        'hypothetical_one_way_bytes':{k:dict(all_core_planes=192*d['alloc'],
            committed_core_planes=192*d['committed_dirty'],
            full_metadata_at_32B=32*d['alloc'],active_ids_at_4B=4*d['active']) for k,d in data.items() if k.endswith('_unique')},
        'scope':'Counts only, no measured device I/O. Changed means native 4-generation commit since previous checkpoint; host-side additions/reinjections and reset require separate upload. Every commit charged full 2 x 24 x u32 core. Initial/final snapshots, both directions, unbounded replay and launch latency not included.'}
    print(json.dumps(ans));(out/'summary.json').write_text(json.dumps(ans,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
