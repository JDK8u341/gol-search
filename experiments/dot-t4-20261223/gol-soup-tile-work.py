"""Count actual 4-generation CPU tile work in an isolated diagnostic build."""
from pathlib import Path
import os
import re
import shlex
import subprocess
import sys

def build(tree, out):
    tree,out=Path(tree).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    build=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').is_file() else tree/'build-cpu'
    src=(tree/'src/engines/soup_engine.cpp').read_text()
    src='#include <cstdio>\n'+src
    def insert_after(start, needle, text):
        nonlocal src
        pos=src.index(needle,src.index(start))+len(needle)
        src=src[:pos]+text+src[pos:]
    insert_after('struct WorkerContext {','struct WorkerContext {',r'''
    uint64_t tw_calls=0, tw_rounds=0, tw_tiles=0, tw_commits=0, tw_max=0;
    uint64_t tw_hist[10]{};
    void tw_record(size_t n){
        ++tw_rounds;tw_tiles+=n;if(n>tw_max)tw_max=n;
        unsigned bin=0;while(bin<9 && n>(size_t(1)<<bin))++bin;
        ++tw_hist[bin];
    }
    ~WorkerContext(){
        std::fprintf(stderr,"GOLX_TILEWORK calls=%llu rounds=%llu eval=%llu commits=%llu max=%llu hist=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
            (unsigned long long)tw_calls,(unsigned long long)tw_rounds,(unsigned long long)tw_tiles,
            (unsigned long long)tw_commits,(unsigned long long)tw_max,
            (unsigned long long)tw_hist[0],(unsigned long long)tw_hist[1],(unsigned long long)tw_hist[2],
            (unsigned long long)tw_hist[3],(unsigned long long)tw_hist[4],(unsigned long long)tw_hist[5],
            (unsigned long long)tw_hist[6],(unsigned long long)tw_hist[7],(unsigned long long)tw_hist[8],(unsigned long long)tw_hist[9]);
    }
''')
    insert_after('inline void commit_tile24_result','uint16_t new_pop) {','\n        ++tw_commits;')
    insert_after('inline void step4_grid24_avx512_impl','const size_t eval_n = eval24_tids.size();','\n        tw_record(eval_n);')
    insert_after('void step4_grid24_avx2','const size_t eval_n = eval24_tids.size();','\n        tw_record(eval_n);')
    insert_after('void run_stage_b_grid24()','void run_stage_b_grid24() {','\n        ++tw_calls;')
    cpp=out/'tilework.cpp';o=out/'tilework.o';exe=out/'golx-tilework'
    cpp.write_text(src)
    flags=(build/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    link=shlex.split((build/'CMakeFiles/golx.dir/link.txt').read_text())
    link=[a for a in link if not a.startswith('-Wl,--dependency-file=')]
    subprocess.run([link[0],*cfg,'-c',cpp,'-I'+str(tree/'src/engines'),'-o',o],cwd=build,check=True)
    link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe)
    subprocess.run(link,cwd=build,check=True)
    return exe

if __name__=='__main__':
    tree,out=sys.argv[1:3]
    backend=sys.argv[3] if len(sys.argv)>3 else 'gpu'
    count=sys.argv[4] if len(sys.argv)>4 else '100000'
    exe=build(tree,out)
    cmd=[exe,'soup','--rule','B3/S23','--sym','C1','-n',count,'--max-gen','25000','-s','gpubench_b3s23_','--backend',backend,'--threads','2','--json',Path(out).resolve()/'G1-tilework.json']
    log=subprocess.run(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True).stdout
    (Path(out)/'G1-tilework.txt').write_text(log)
    print(log)
