"""Differential test for actual T4: build against the existing selected source+CUDA build, replay the captured CPU handoffs and compare all GPU tile/control fields with original AVX at *every* full native wave.
Usage python tests/resident24/check_actual_gpu.py TREE OUT handoff.gz [nvcc]
Bench time is deliberately not measured. Original checkout is untouched.
"""
from pathlib import Path
import gzip,os,re,shlex,subprocess,sys
base=Path(__file__).resolve().parent;tree=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True,parents=True)
inp=Path(sys.argv[3]);raw=inp.read_bytes();f=out/'record.bin';f.write_bytes(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
nvcc=sys.argv[4] if len(sys.argv)>4 else 'nvcc'
b=tree/'build' if (tree/'build'/'CMakeFiles/golx.dir/link.txt').exists() else tree/'build-cpu'
s='#include "state24.hpp"\n#include <cstdio>\nextern "C" int compare_wave_batch(const r24::State<384>*,const r24::State<384>*,int,int*);\n'+(tree/'src/engines/soup_engine.cpp').read_text()
pos=s.index('struct WorkerContext {')+len('struct WorkerContext {')
s=s[:pos]+r"""
    using OracleState=r24::State<384>;
    std::unique_ptr<OracleState[]> before, expected;
    int batch=0;bool fits=false;unsigned long long gpu_matches=0,in_capacity=0,wave_tiles=0;int device_capacity=0;
    void snapshot(OracleState&r,const FastSparseGrid24&g,bool after){
        const auto&active=after ? g.next_active_tiles:g.active_tiles;
        r.overflow=false;r.nt=int(g.tiles.size());r.na=int(active.size());r.nn=0;r.ne=after?int(eval24_tids.size()):0;
        r.live=g.live_pop;r.last_b4=g.last_b4;r.last_odd=g.last_stab_odd;
        for(int i=0;i<r.nt;++i){const auto&a=g.tiles[i];auto&v=r.t[i];v.x=a.tx;v.y=a.ty;v.pop=a.pop;v.nz=a.nbr_nz_mask;v.rim=a.rim_wm;v.dirty=a.dirty_mask;v.active=a.active;v.queued=a.queued;v.prev_nz=a.r1_nz;
            std::copy_n(a.nbr,8,v.nbr);std::copy_n(a.row,32,v.row);std::copy_n(a.r1+4,24,v.prev);}
        std::copy(active.begin(),active.end(),r.active);if(after)std::copy(eval24_tids.begin(),eval24_tids.end(),r.eval);
    }
    void begin_wave_oracle(const FastSparseGrid24&g){
        if(!before){before=std::make_unique<OracleState[]>(16);expected=std::make_unique<OracleState[]>(16);}
        fits=g.tiles.size()<=384&&g.active_tiles.size()<=192;if(fits)snapshot(before[batch],g,false);else ++in_capacity;
    }
    void flush_wave_oracle(){if(batch){gpu_matches+=compare_wave_batch(before.get(),expected.get(),batch,&device_capacity);batch=0;}}
    void end_wave_oracle(const FastSparseGrid24&g){
        if(!fits)return;if(g.tiles.size()>384||g.next_active_tiles.size()>384||eval24_tids.size()>384){++in_capacity;return;}
        snapshot(expected[batch],g,true);wave_tiles+=eval24_tids.size();if(++batch==16)flush_wave_oracle();
    }
    ~WorkerContext(){flush_wave_oracle();std::fprintf(stderr,"GOLX_R24_DEVICE waves_checked=%llu native_tile_evals=%llu capacity_pre=%llu capacity_device=%d\n",gpu_matches,wave_tiles,in_capacity,device_capacity);}
"""+s[pos:]
k=s.index('inline void step4_grid24_avx512_impl(FastSparseGrid24& g) {')+len('inline void step4_grid24_avx512_impl(FastSparseGrid24& g) {')
s=s[:k]+'\n        begin_wave_oracle(g);'+s[k:];k=s.index('\n    }\n\n    __attribute__((target("avx2,popcnt")))',k);s=s[:k]+'\n        end_wave_oracle(g);'+s[k:]
cpp=out/'host.cpp';cpp.write_text(s);obj=out/'host.o';app=out/'replay.o';dev=out/'device.o';exe=out/'r24-diff-device'
flags=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+key+r' = ?(.*)$',flags,re.M)) else [] for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
link=shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text());link=[v for v in link if not v.startswith('-Wl,--dependency-file=')]
for cc,o in [(cpp,obj),(base/'replay.cpp',app)]:
    subprocess.run([link[0],*cfg,'-DGOLX_HAS_CUDA=1','-I'+str(base),'-I'+str(tree/'src/engines'),'-c',cc,'-o',o],cwd=b,check=True)
subprocess.run([nvcc,'-O3','-std=c++17','-arch=sm_75','-c',base/'device_wave_compare.cu','-o',dev],check=True)
cli=next(a for a in link if 'src/cli/main.cpp.o' in a);link[link.index(cli):link.index(cli)+1]=[str(app),str(obj),str(dev)]
link[link.index('-o')+1]=str(exe)
if not any('cudart' in arg for arg in link):
    from shutil import which
    kit=Path(which(nvcc) or nvcc).resolve().parent.parent; link.extend(['-L'+str(kit/'lib64'),'-L'+str(kit/'lib'),'-L'+str(kit/'targets/x86_64-linux/lib'),'-lcudart','-pthread','-ldl'])
subprocess.run(link,cwd=b,check=True)
if '--compile-only' in sys.argv[5:]:print('Linked full NVIDIA-vs-AVX oracle.');sys.exit(0)
log=subprocess.run([exe,str(f),'1'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True);(out/'result.txt').write_text(log.stdout)
print('\n'.join(l for l in log.stdout.splitlines() if l.startswith(('GOLX_R24_DEVICE','CPU replay'))))
m=re.search(r'GOLX_R24_DEVICE waves_checked=(\d+)',log.stdout);assert m and int(m[1])>0, 'no CUDA-vs-native AVX512 comparisons'
