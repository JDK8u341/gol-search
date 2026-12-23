"""Rebuild only host objects to isolate G1 regression without retiming CUDA/altering GPU code.
Usage: python gol-soup-g1-isolate.py SELECTED_SOURCE_AND_BUILD OUT [R2_APG_SOURCE_GIT_REV]
Produces apg-r2, sparse-unfused, both and fresh-relink executables to use in paired benchmark.
"""
from pathlib import Path
import hashlib,re,shlex,subprocess,sys
def build(tree,out,ref='e031d0f'):
    tree,out=Path(tree).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    b=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').exists() else tree/'build-cpu'
    q='src/core/apgcode.cpp'
    apg=subprocess.check_output(['git','show',ref+':'+q],cwd=tree)
    # SHA256 of the shared host encoder used by both original and R2.
    if hashlib.sha256(apg).hexdigest()!='f39d0ea7439f696bb64e27fecaa2577de18353ac2b5e59241e406b8516459a57':
        raise ValueError('unexpected R2 encoder hash; refusing')
    t=(tree/'src/core/bit_sim.cpp').read_text()
    needle='const bool fuse_life = use_life && fixed == &detail::life_avx512;'
    if t.count(needle)!=1:raise ValueError('missing sparse fused toggle in selected source')
    t=t.replace(needle,'const bool fuse_life = false;')
    flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
    def obj(name,source):
        cpp=out/(name+'.cpp');o=out/(name+'.o');cpp.write_bytes(source)
        subprocess.run([link[0],*cfg,'-I'+str(tree/'src/core'),'-c',cpp,'-o',o],cwd=b,check=True);return str(o)
    a,c=obj('apg-r2',apg),obj('unfused',t.encode())
    for name,objects in [('apg-r2',[a]),('sparse-unfused',[c]),('both',[a,c]),('fresh-relink',[])]:
        cmd=[*link];i=cmd.index('-o');cmd[i:i]=objects;cmd[cmd.index('-o')+1]=str(out/name);subprocess.run(cmd,cwd=b,check=True)
if __name__=='__main__':build(*sys.argv[1:])
