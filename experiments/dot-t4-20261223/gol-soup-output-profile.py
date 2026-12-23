"""Diagnostic only: side relink, no production source changes. Captures exact counts, not scored times."""
from pathlib import Path
import re,shlex,subprocess,sys
def make(tree,out):
 t=Path(tree).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 b=next(b for b in(t/'build',t/'build-cpu') if (b/'CMakeFiles/golx.dir/link.txt').is_file())
 fm=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text();opts=[x for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for m in [re.search('^'+k+r' = ?(.*)$',fm,re.M)] if m for x in shlex.split(m[1])]
 li=[s for s in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not s.startswith('-Wl,--dependency-file=')];f=t/'src/engines/soup_engine.cpp';s=f.read_text()
 pre=r'''
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include <vector>
namespace {
constexpr const char* cold_names[]={"extract64","extract128","extract256","extract512","bb64","encode_slow","classify_or_defer_bb64","classify_or_defer_pat","drainB","tile24","process_view","packed_comp","flush_deferred","record_id"};
struct FineD {std::array<uint64_t,14> call{},samples{},elapsed{};
uint64_t hits=0;~FineD(){for(int i=0;i<14;i++)if(call[i])std::fprintf(stderr,"G2_FUNC %s %llu %llu %llu\n",cold_names[i],(unsigned long long)call[i],(unsigned long long)samples[i],(unsigned long long)elapsed[i]);std::fprintf(stderr,"G2_BB_CACHE_HITS %llu\n",(unsigned long long)hits);}
};
static thread_local FineD fd;
struct FineSpan{using Clock=std::chrono::steady_clock;int id;bool take;Clock::time_point start;FineSpan(int i,int mask=31):id(i),take((fd.call[i]++&mask)==0){
if(take){fd.samples[i]++;start=Clock::now();}}
~FineSpan(){if(take)fd.elapsed[id]+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();}
};
struct OutputDist {
std::map<std::vector<uint64_t>,uint64_t> unique;
struct Bin {uint64_t n=0,rows=0,pop=0,peeled=0;};
std::map<std::pair<int,uint32_t>,Bin> bins;
uint64_t empty_gpu=0,ash_gpu=0,ships_gpu=0,terminal=0,duplicate=0,empty_payload=0,hops=0;
template<class H> void group(int words,uint32_t n,const H* hdr,const uint64_t* payload,uint32_t promote){
  for(uint32_t j=0;j<n;j++){const auto& h=hdr[j];const int count=std::max(0,int(h.max_y-h.min_y+1));auto &bin=bins[{words,h.flags}];bin.n++;bin.peeled+=h.peeled_cnt;bin.rows+=count;
    const bool prm=(h.flags&promote)!=0;if(prm)hops++;
    const uint64_t* p=count?payload+static_cast<size_t>(h.payload_off)*words:nullptr;
    int x0=64*words,x1=-1,y0=count,y1=-1;uint64_t pc=0;
    for(int y=0;y<count;y++)for(int k=0;k<words;k++){uint64_t v=p[y*words+k];if(!v)continue;x0=std::min(x0,k*64+__builtin_ctzll(v));x1=std::max(x1,k*64+63-__builtin_clzll(v));y0=std::min(y0,y);y1=y;pc+=__builtin_popcountll(v);}
    bin.pop+=pc;if(prm)continue;terminal++;if(x1<x0){empty_payload++;continue;}
    const int ww=x1-x0+1,hh=y1-y0+1,W=(ww+63)/64;
    // Full translated board, dimensions, original stage and status flags.
    // Map compares complete vectors, never just a hash. Never compare continuations.
    std::vector<uint64_t> key(5+W*hh);key[0]=words;key[1]=h.flags;key[2]=ww;key[3]=hh;key[4]=pc;
    for(int y=y0;y<=y1;y++)for(int k=0;k<words;k++){uint64_t v=p[words*y+k];while(v){int x=64*k+__builtin_ctzll(v)-x0;key[5+(y-y0)*W+x/64]|=1ULL<<(x%64);v&=v-1;}}
    auto& ct=unique[std::move(key)];if(ct++)duplicate++;
  }
}
void dump(){using U=unsigned long long;std::fprintf(stderr,"G2_RAW_OUT %llu %llu %llu %llu %llu %llu %llu %llu\n",(U)empty_gpu,(U)ash_gpu,(U)ships_gpu,(U)terminal,(U)empty_payload,(U)duplicate,(U)unique.size(),(U)hops);
for(const auto& [key,b]:bins)std::fprintf(stderr,"G2_BUCKET %d %u %llu %llu %llu %llu\n",key.first,key.second,(U)b.n,(U)b.rows,(U)b.pop,(U)b.peeled);
std::vector<std::pair<uint64_t,std::vector<uint64_t>>> top;for(auto &v:unique)if(v.second>=20)top.emplace_back(v.second,v.first);
std::sort(top.rbegin(),top.rend());size_t n=0;for(auto& [ct,k]:top){if(n++==18)break;std::fprintf(stderr,"G2_COMMON %llu %llu %llu %llu %llu %llu\n",(U)ct,(U)k[0],(U)k[1],(U)k[2],(U)k[3],(U)k[4]);}
}
};}
'''
 def before_closing_fn(sig,code):
  nonlocal s
  assert s.count(sig)==1,(sig,s.count(sig));i=s.index('{',s.index(sig))+1;s=s[:i]+code+s[i:]
 for idx,name,mask in [(0,'void extract_ash_64x64(',31),(1,'void extract_ash_128x128(',15),(2,'void extract_ash_256x256(',3),(3,'void extract_ash_512x512(',3),(4,'inline uint32_t classify_bb64(',63),(5,'uint32_t classify_pattern_slow(',0),(6,'inline void classify_or_defer_bb64(',63),(7,'inline void classify_or_defer_pat(',15),(8,'void drain_stage_b_pool(',3),(9,'void run_stage_b_grid24()',0),(10,'void process_gpu_view_generic(',0),(11,'void classify_packed_components(',15),(12,'auto flush_deferred_ash =',0),(13,'inline void record_code_id(',127)]:
  before_closing_fn(name,'\nFineSpan fine_scope('+str(idx)+','+str(mask)+');\n')
 i=s.index('inline uint32_t classify_bb64(');j=s.index('if (e->flags & 4u) {',i)+len('if (e->flags & 4u) {');s=s[:j]+' ++fd.hits; '+s[j:]
 needle='auto on_view = [&](const cuda::GpuSoupChunkView& view) {';assert s.count(needle)==1
 s=s.replace(needle,'''OutputDist dist;struct FinalDist { OutputDist& d;~FinalDist(){d.dump();} } finaldist{dist};
            '''+needle+'''
dist.empty_gpu+=view.empty_stage_a+view.empty_maxgen_a+view.empty_stage_b;for(const auto n:view.ash_counts)dist.ash_gpu+=n;for(const auto n:view.ship_counts)dist.ships_gpu+=n;
dist.group(1,view.n_a_items,view.a_headers,view.a_payload,cuda::GPU_SOUP_PROMOTE_CPU_64);
dist.group(2,view.n_b_items,view.b_headers,view.b_payload,cuda::GPU_SOUP_PROMOTE_CPU_128);
dist.group(4,view.n_b2_items,view.b2_headers,view.b2_payload,cuda::GPU_SOUP_PROMOTE_CPU_256);
dist.group(8,view.n_b3_items,view.b3_headers,view.b3_payload,cuda::GPU_SOUP_PROMOTE_CPU_512);
''')
 src=out/'detail.cpp';obj=out/'detail.o';src.write_text(pre+s);subprocess.run([li[0],*opts,'-I'+str(f.parent),'-c',src,'-o',obj],cwd=b,check=True);i=li.index('-o');li[i:i]=[str(obj)];li[li.index('-o')+1]=str(out/'golx-detail');subprocess.run(li,cwd=b,check=True);print('diagnostic',out/'golx-detail')
if __name__=='__main__':make(*sys.argv[1:])
