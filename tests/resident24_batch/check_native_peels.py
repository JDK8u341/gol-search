"""Differential test: compare each admitted local peel transaction against native AVX soup mutation.
Reads ordinary CUDA handoff records, never changes or times the production binary. Usage:
python tests/resident24_batch/check_native_peels.py TREE BUILD OUT HANDOFF.GZ
"""
from pathlib import Path
import gzip,re,shlex,subprocess,sys
tree,b,out=map(lambda z:Path(z).resolve(),sys.argv[1:4]);f=Path(sys.argv[4]);out.mkdir(exist_ok=True,parents=True)
inp=f.read_bytes();(out/'raw.bin').write_bytes(gzip.decompress(inp) if inp[:2]==b'\x1f\x8b' else inp)
s=(tree/'src/engines/soup_engine.cpp').read_text()
i=s.index('    void try_peel_gliders_24(FastSparseGrid24& g) {')
s=s[:i]+s[i:].replace('    void try_peel_gliders_24(FastSparseGrid24& g) {', '''    unsigned long long peel_observe=0,peel_applied=0,peel_records=0,peel_multi=0;
    ~WorkerContext(){fprintf(stderr,"PEEL_NATIVE ticks=%llu edits=%llu records=%llu multiple=%llu\\n",peel_observe,peel_applied,peel_records,peel_multi);}
    std::unique_ptr<r24::BatchState> observed;
    void try_peel_gliders_24(FastSparseGrid24& g) {
        if(!g.peel_enabled||g.active_tiles.empty()||g.tiles.size()>r24::C24||g.peeled_gliders.size()>r24::T24){
            native_peel24_unmodified(g);return;
        }
        ++peel_observe;if(!observed)observed=std::make_unique<r24::BatchState>();
        auto& rr=*observed;rr.nt=g.tiles.size();rr.na=g.active_tiles.size();rr.live=g.live_pop;
        std::copy(g.active_tiles.begin(),g.active_tiles.end(),rr.active);
        auto load=[](r24::Tile&v,const Tile24&t){
            v.x=t.tx;v.y=t.ty;std::copy_n(t.row,32,v.row);std::copy_n(t.r1+4,24,v.prev);std::copy_n(t.nbr,8,v.nbr);
            v.pop=t.pop;v.rim=t.rim_wm;v.dirty=t.dirty_mask;v.nz=t.nbr_nz_mask;v.active=t.active;v.queued=t.queued;v.prev_nz=t.r1_nz;
        };
        for(int k=0;k<rr.nt;++k)load(rr.t[k],g.tiles[k]);
        r24::Track tracks[r24::T24]{};int nt=0;
        for(const auto&t:g.peeled_gliders)tracks[nt++]={t.x0,t.y0,t.dx,t.dy,t.gen_peeled,t.m9,t.m25_r1};
        int start=nt;r24::Control ctl{};ctl.count=g.pop_count;ctl.at=g.total_gen();ctl.peel=g.next_peel_gen;ctl.check=g.next_check_gen;ctl.force=g.unconditional_next;
        std::copy_n(g.pop_hist.begin(),32,ctl.hist);ctl.ray=g.next_ray_gen;ctl.device_peel=true;
        r24::NativeErase<r24::C24> erase;
        bool admitted=r24::device_peel(rr,ctl,tracks,nt,r24::T24,erase);
        native_peel24_unmodified(g);
        if(!admitted)return;
        ++peel_applied;peel_records+=nt-start;peel_multi+=nt-start>1;
        if(nt!=(int)g.peeled_gliders.size()||rr.live!=g.live_pop||rr.na!=(int)g.active_tiles.size()||g.next_ray_gen!=ctl.ray)abort();
        if(!std::equal(g.active_tiles.begin(),g.active_tiles.end(),rr.active))abort();
        for(int k=0;k<rr.nt;++k){r24::Tile exact{};load(exact,g.tiles[k]);if(std::memcmp(&exact,&rr.t[k],sizeof exact))abort();}
        for(int k=0;k<nt;++k){const auto&t=g.peeled_gliders[k];const auto&a=tracks[k];
            if(t.x0!=a.x||t.y0!=a.y||t.dx!=a.dx||t.dy!=a.dy||t.gen_peeled!=a.at||t.m9!=a.m9||t.m25_r1!=a.m25)abort();}
    }
    void native_peel24_unmodified(FastSparseGrid24& g) {''',1)
# Use V3-native route, never dispatch pooled device functions.
s='#include "wire24.hpp"\n'+s
(out/'test.cpp').write_text(s)
flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
cfg=[x for x in cfg if not x.startswith('-DGOLX_HAS_RESIDENT24')]
link=[z for z in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not z.startswith('-Wl,--dependency-file=')]
for src,obj in [(out/'test.cpp',out/'host.o'),(tree/'tests/resident24_batch/replay.cpp',out/'replay.o')]:
    subprocess.run([link[0],*cfg,'-DGOLX_HAS_CUDA=1','-U','GOLX_HAS_RESIDENT24','-I'+str(tree/'src/cuda/resident24'),'-I'+str(tree/'src/engines'),'-c',src,'-o',obj],cwd=b,check=True)
cli=next(x for x in link if 'src/cli/main.cpp.o' in x);k=link.index(cli);link[k:k+1]=[str(out/'host.o'),str(out/'replay.o')]
exe=out/'diff-peel';link[link.index('-o')+1]=str(exe);subprocess.run(link,cwd=b,check=True)
r=subprocess.run([exe,out/'raw.bin','1'],text=True,capture_output=True,check=True);(out/'log.txt').write_text(r.stderr+'\n'+r.stdout)
print(r.stderr.strip());m=re.search(r'PEEL_NATIVE ticks=(\d+) edits=(\d+) records=(\d+) multiple=(\d+)',r.stderr);assert m and int(m[2])>0 and int(m[3])>=int(m[2])
