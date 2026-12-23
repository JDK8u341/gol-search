"""Capture deterministic sample of actual B2 CPU handoffs for offline replay (not a benchmark).
Usage: python SCRIPT TREE OUT [stride=64] [count=100000]. Writes OUT/handoff.gz.
Generated Life boards only, no device IDs or notebook state.
"""
from pathlib import Path
import gzip,hashlib,json,os,re,shlex,struct,subprocess,sys
def main(tree,out,stride=64,count=100000):
    stride,count=int(stride),int(count)
    if not 1<=stride<=10000 or not 1<=count<=1000000: raise ValueError('range')
    tree,out=Path(tree).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    build=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').is_file() else tree/'build-cpu'
    src='#include <cstdio>\n'+(tree/'src/engines/soup_engine.cpp').read_text()
    pos=src.index('} else if (f & cuda::GPU_SOUP_PROMOTE_CPU_256) {')
    pos=src.index('                        if (use_tile24) {',pos)
    prefix=r"""
                        if (soup_idx % STRIDE == 0) {
                            static std::mutex capture_guard;
                            std::lock_guard<std::mutex> guard(capture_guard);
                            const char* capture_file=std::getenv("GOLX_HANDOFF_SAMPLE");
                            auto* stream=capture_file ? std::fopen(capture_file,"ab") : nullptr;
                            if(!stream) std::abort();
                            // Fixed-width little-endian fields; interleaving between
                            // workers is forbidden but records need not be sorted.
                            const int32_t words[6]{int32_t(soup_idx),h.gen,h.min_y,h.max_y,int32_t(h.peeled_cnt),nrows};
                            std::fwrite(words,sizeof(words[0]),6,stream);
                            if(nrows)std::fwrite(src_cur,sizeof(uint64_t),size_t(8)*nrows,stream);
                            for(uint32_t k=0;k<h.peeled_cnt;++k){
                                const auto& p=view.peeled_ships[h.peeled_off+k];
                                const int32_t z[7]{p.x0,p.y0,p.dx,p.dy,p.period,p.ship_class,p.gen_peeled};
                                std::fwrite(z,sizeof(z[0]),7,stream);
                            }
                            std::fclose(stream);
                        }
"""
    src=src[:pos]+prefix.replace('STRIDE',str(stride))+src[pos:]
    cpp=out/'handoff.cpp';cpp.write_text(src);o=out/'handoff.o';exe=out/'golx-handoff'
    flags=(build/'CMakeFiles/golx_lib.dir/flags.make').read_text()
    cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
    link=shlex.split((build/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
    subprocess.run([link[0],*cfg,'-I'+str(tree/'src/engines'),'-c',cpp,'-o',o],cwd=build,check=True);link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe);subprocess.run(link,cwd=build,check=True)
    data=out/'b2-sample.bin';data.write_bytes(b'GLB2CA01');cmd=[exe,'soup','--rule','B3/S23','--sym','C1','-n',str(count),'--max-gen','25000','-s','gpubench_b3s23_','--backend','gpu','--threads','2','--json',out/'control-result.json']
    with open(out/'run.log','w') as log:
        subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,GOLX_HANDOFF_SAMPLE=str(data)),check=True)
    raw=data.read_bytes();i=8;n=0
    while i<len(raw):
        idx,g,y0,y1,ships,rows=struct.unpack_from('<6i',raw,i)
        if idx%stride or not 0<=rows<=256 or not 0<=ships<=2048:raise ValueError('invalid export')
        i+=24+64*rows+28*ships;n+=1
    if i!=len(raw) or not n:raise ValueError('no complete GPU exports')
    gz=gzip.compress(raw,mtime=0);(out/'handoff.gz').write_bytes(gz)
    print(json.dumps(dict(records=n,compressed_bytes=len(gz),uncompressed_bytes=len(raw),sha256_gz=hashlib.sha256(gz).hexdigest())))
if __name__=='__main__':main(*sys.argv[1:])
