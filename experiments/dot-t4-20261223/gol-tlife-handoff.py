"""Read-only-source sampler for actual G2 non-totalistic CA handoffs (side executable, never scored).
 call: python gol-tlife-handoff.py TREE OUT
Format GLG2H001 + repeats 9 LE int32 (soup_idx, words_per_row, flags, gen, y0, y1, nrows, nplanes, npeel),
then nrows*words*nplanes LE uint64, then npeel*7 LE int32 (x0,y0,dx,dy,period,ship_class,gen_peeled).
One or two compact planes: terminal GT2 has current only; true promoted has current then previous.
Select index%5==0 promotions, plus every width128 promotion; index%127==0 periodic-flag terminals.
"""
from pathlib import Path
import subprocess,shlex,struct,hashlib,re,gzip,json,os,sys
def make(tree,out):
 t=Path(tree).resolve();b=next(b for b in (t/'build',t/'build-cpu') if (b/'CMakeFiles/golx.dir/link.txt').is_file());out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);f=t/'src/engines/soup_engine.cpp';s=f.read_text()
 head=r'''
#include <cstdio>
#include <atomic>
#include <cstdlib>
namespace {struct DiagG2Periodic{std::atomic<unsigned> n[2][2]{};~DiagG2Periodic(){for(int j=0;j<2;j++)std::fprintf(stderr,"G2_PERIODIC %d %u %u\n",j?256:128,n[j][0].load(),n[j][1].load());}};static DiagG2Periodic dg2count;
static bool g2periodic(bool verified,unsigned flags){++dg2count.n[(flags&16u)?0:1][verified?1:0];return verified;}}
'''
 where=s.index('void process_gpu_view_generic(');fin=s.index('void process_gpu_view(',where);a=s[where:fin]
 old='try_extract_periodic_no_patho_48(scratch_grid48, soup_idx)';assert a.count(old)==2;a=a.replace(old,'g2periodic('+old+',h.flags)');s=s[:where]+a+s[fin:]
 token='auto on_view = [&](const cuda::GpuSoupChunkView& view) {';assert s.count(token)==1
 s=s.replace(token,token+r'''
{auto* stream=std::fopen(std::getenv("GOLX_TLIFE_CAPTURE"),"ab");if(!stream)std::abort();
auto wr=[&](const void* b,size_t n){if(n&&std::fwrite(b,1,n,stream)!=n)std::abort();};
auto group=[&](int W,uint32_t n,const cuda::GpuSoupCompactHeader* H,const uint64_t* p,uint32_t prom){
 for(uint32_t k=0;k<n;k++){const auto& h=H[k];int idx=int(view.base_soup_idx+h.local_idx),planes=(h.flags&prom)?2:1;
 if(planes==2){if(W!=2&&idx%5)continue;}else if(!(h.flags&cuda::GPU_SOUP_PERIODIC_GT2)||idx%127)continue;
 const int nr=std::max(0,h.max_y-h.min_y+1);
 const int32_t head[9]{idx,W,int32_t(h.flags),h.gen,h.min_y,h.max_y,nr,planes,int32_t(h.peeled_cnt)};
 wr(head,sizeof(head));if(nr)wr(p+static_cast<size_t>(h.payload_off)*W,size_t(nr)*planes*W*8);
 for(uint32_t j=0;j<h.peeled_cnt;j++){const auto& o=view.peeled_ships[h.peeled_off+j];const int32_t z[7]{o.x0,o.y0,o.dx,o.dy,o.period,o.ship_class,o.gen_peeled};wr(z,sizeof(z));}
 }};
group(1,view.n_a_items,view.a_headers,view.a_payload,cuda::GPU_SOUP_PROMOTE_CPU_64);
group(2,view.n_b_items,view.b_headers,view.b_payload,cuda::GPU_SOUP_PROMOTE_CPU_128);
group(4,view.n_b2_items,view.b2_headers,view.b2_payload,cuda::GPU_SOUP_PROMOTE_CPU_256);
group(8,view.n_b3_items,view.b3_headers,view.b3_payload,cuda::GPU_SOUP_PROMOTE_CPU_512);
if(std::fclose(stream))std::abort();}
''')
 fm=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();opts=[z for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+k+r' = ?(.*)$',fm,re.M)] if m for z in shlex.split(m[1])]
 link=[v for v in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not v.startswith('-Wl,--dependency-file=')];src=out/'capture.cpp';src.write_text(head+s);o=out/'capture.o';exe=out/'capture-g2';subprocess.run([link[0],*opts,'-I'+str(f.parent),'-c',src,'-o',o],cwd=b,check=True);link.insert(link.index('-o'),str(o));link[link.index('-o')+1]=str(exe);subprocess.run(link,cwd=b,check=True)
 if '--compile-only' in sys.argv:return
 fn=out/'captured.bin';fn.write_bytes(b'GLG2H001');q=subprocess.run([exe,'soup','--rule','B3/S2-i34q','--sym','C1','-n','50000','--max-gen','25000','-s','gpubench_tlife_','--backend','gpu','--threads','2','--json',out/'census.json'],env=dict(os.environ,GOLX_TLIFE_CAPTURE=str(fn)),capture_output=True,text=True);assert q.returncode==0,q.stderr[-1600:];print(q.stderr.strip());buf=fn.read_bytes();i=8;hist={};records=[]
 while i<len(buf):
  st=i;idx,W,flags,gen,y0,y1,n,planes,npeel=struct.unpack_from('<9i',buf,i);assert W in(1,2,4,8) and planes in(1,2) and 0<=idx<50000 and 0<=n<=64*W and 0<=npeel<10000 and n==max(0,y1-y0+1)
  i+=36+n*W*planes*8+npeel*28;assert i<=len(buf);records.append((idx,buf[st:i]));key=f'{W*64}x{planes}';hist[key]=hist.get(key,0)+1
 assert i==len(buf) and len(records)>40 and len(set(x[0] for x in records))==len(records)
 raw=buf[:8]+b''.join(v for _,v in sorted(records));z=gzip.compress(raw,mtime=0);(out/'tlife-handoff.gz').write_bytes(z);print(json.dumps({'records':len(records),'hist':hist,'bytes':len(z),'raw':len(raw),'sha256':hashlib.sha256(z).hexdigest()}))
if __name__=='__main__':make(*sys.argv[1:3])
