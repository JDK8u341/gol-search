#define GOLX_HAS_CUDA 1
#define GOLX_HAS_RESIDENT24 1
#include "soup_engine.cpp"
#include "native_expected.hpp"
using namespace golx;
struct NativeTile{const uint32_t*row,*prev;int x,y;uint16_t pop;uint8_t nz;};
struct NativeTiles{FastSparseGrid24&g;NativeTile operator[](int k)const{auto&m=g.tiles[k];return{m.row,m.r1+4,m.tx,m.ty,m.pop,m.nbr_nz_mask};}};
struct NativeView{NativeTiles t;const uint32_t*active;int nt,na;int64_t live;bool overflow;};
static NativeView as_view(FastSparseGrid24&g){return{{g},g.active_tiles.data(),int(g.tiles.size()),int(g.active_tiles.size()),g.live_pop,false};}
struct AVXErase{FastSparseGrid24&g;void operator()(NativeView&v,int ai,int id){auto&m=g.tiles[id];g.set_tile_pop(id,0);m.active=m.queued=m.r1_nz=false;m.rim_wm=0;m.dirty_mask=255;
 memset(m.row,0,128);memset(m.r1,0,128);for(int d=0;d<8;d++)if(m.nbr[d]>=0)g.tiles[m.nbr[d]].dirty_mask|=uint8_t(1u<<(7-d));
 g.active_tiles[ai]=g.active_tiles.back();g.active_tiles.pop_back();v.na=g.active_tiles.size();v.live=g.live_pop;}};
extern "C" int native_avx_prefix(int idx,int gen,int y0,int y1,const unsigned long long*rows,const r24::Track* tracks,int ntracks,int maxwaves,int maxgen,bool allow,bool peel,PrefixResult*out){
 static SoupConfig cfg;static auto spec=parse_rule("B3/S23");static CompiledRule comp(spec);static WorkerContext w(cfg,spec,comp,comp.cpu(),0);static FastSparseGrid24 g;
 using namespace r24;
 // Same physical-host dispatch as the original WorkerContext. VPOPCNTDQ is
 // optional on the AVX512F/BW/DQ/VL systems where the production pool runs.
 const bool force_bw=std::getenv("GOLX_QA_NATIVE_BW")!=nullptr;
 const int backend=w.use_avx512 ? ((w.cpu.avx512vpopcntdq&&!force_bw)?2:1) : (w.cpu.avx2?0:-1);
 if(backend<0 || (force_bw && backend!=1))throw std::runtime_error("no required genuine native tile24 CPU backend");
 static bool announced[3]{};if(!announced[backend]){announced[backend]=true;std::fprintf(stderr,"FORWARD_NATIVE backend=%s vpopcntdq=%d\n",backend==2?"avx512vpopcntdq":(backend==1?"avx512bw":"avx2"),int(w.cpu.avx512vpopcntdq));}
 g.load_256x256((const uint64_t*)rows,((const uint64_t*)rows)+4*(y1-y0+1),y0,y1,gen,idx);
 for(int i=0;i<ntracks;i++){auto&t=tracks[i];g.peeled_gliders.push_back({t.x,t.y,int8_t(t.dx),int8_t(t.dy),t.at,0,0});}
 auto&c=out->ctl;c={};c.at=gen;c.limit=maxgen;c.ray=0;c.peel=std::max(128,gen);c.check=std::max(160,gen+24);c.force=4096;while(c.force<=gen)c.force*=2;c.peel_enabled=true;c.device_peel=peel;c.allow=allow;for(int k=0;k<32;k++)c.hist[k]=k*918273+1234;
 out->ntracks=ntracks;out->post=false;out->nwaves=out->why=0;memcpy(out->tr,tracks,ntracks*sizeof(Track));
 for(int i=0;i<maxwaves;i++){auto v=as_view(g);Gate why=pre(v,c);if(why!=Gate::run){out->why=int(why);break;}
  if(backend==2)w.step4_grid24_avx512(g);else if(backend==1)w.step4_grid24_avx512_bw(g);else w.step4_grid24_avx2(g);
  g.active_tiles.swap(g.next_active_tiles);g.gen+=4;g.has_prev_odd=true;c.at+=4;c.hist[c.count++&31]=g.live_pop;out->nwaves++;
  auto q=as_view(g);why=post(q,c,out->tr,out->ntracks);if(why==Gate::possible_peel){AVXErase er{g};if(device_peel(q,c,out->tr,out->ntracks,96,er))why=Gate::run;}
  if(why!=Gate::run){out->why=int(why);out->post=true;break;}
 }
 auto&r=out->s;r.overflow=false;r.nt=g.tiles.size();r.na=g.active_tiles.size();r.ne=r.nn=0;r.live=g.live_pop;r.last_b4=g.last_b4;r.last_odd=g.last_stab_odd;
 for(int i=0;i<r.nt;++i){const auto&a=g.tiles[i];auto&v=r.t[i];v.x=a.tx;v.y=a.ty;v.pop=a.pop;v.nz=a.nbr_nz_mask;v.rim=a.rim_wm;v.dirty=a.dirty_mask;v.active=a.active;v.queued=a.queued;v.prev_nz=a.r1_nz;
  std::copy_n(a.nbr,8,v.nbr);std::copy_n(a.row,32,v.row);std::copy_n(a.r1+4,24,v.prev);}
 std::copy(g.active_tiles.begin(),g.active_tiles.end(),r.active);return out->nwaves;
}
