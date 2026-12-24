// Consume published B256 records on a sibling stream while the host still handles
// the previous view. No source header, plane or ship word is ever modified.
// A budget yield is not a semantic event: retain the exact ordinary sparse state
// locally until its first real event or our finite per-job fairness limit.
#include "producer_prefix.hpp"
#include "resident_wave.cuh"
#include "onchip24.cuh"
#include "wire24.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <vector>
namespace r24prefix {
using namespace r24;
using golx::cuda::GpuSoupCompactHeader;using golx::cuda::GpuExportedShip;using golx::cuda::GpuProducedPrefix;
using golx::cuda::GPU_SOUP_PROMOTE_CPU_256;
struct Record {Wire packet;uint32_t index;int input_gen;uint32_t original_tracks;};
struct Counts{uint32_t next,words,accepted,oversize,beyond,rounds;};
struct Scratch{BatchState g;Execution e;};
struct SeedSM{u32 planes[121];short loc[169];};
struct Shared {union{SeedSM seed;u32 off[C24+1];};u32 raw,offset,length;Pause p;};
constexpr u32 nope=~u32(0);
__device__ __forceinline__ u32 row24(const uint64_t*data,int x,int y,int lo,int hi){
 if(y<lo||y>hi||x<0||x>10)return 0;const auto*q=data+4*(y-lo);
 const int bit=x*24,w=bit>>6,k=bit&63;uint64_t v=q[w]>>k;
 if(k>40&&w<3)v|=q[w+1]<<(64-k);
 return (u32(v)&0xffffffu)<<4;
}
__device__ __forceinline__ int getseed(BatchState &g,SeedSM&s,int x,int y){
 const int pos=(y+1)*13+x+1;
 if(s.loc[pos])return s.loc[pos]-1;
 const int id=g.nt++;s.loc[pos]=short(id+1);auto&a=g.t[id];
 a.x=x;a.y=y;a.pop=0;a.nz=0;a.dirty=255;a.rim=0;a.prev_nz=a.active=a.queued=false;
 for(int k=0;k<8;k++){int xx=x+dx(k)+1,yy=y+dy(k)+1,n=(unsigned(xx)<13&&unsigned(yy)<13)?s.loc[yy*13+xx]-1:-1;
  a.nbr[k]=n;if(n>=0){g.t[n].nbr[7-k]=id;if(g.t[n].pop)a.nz|=u8(1u<<k);}}
 return id;
}
__device__ __forceinline__ void decode(Scratch&slot,SeedSM&s,const GpuSoupCompactHeader&h,const uint64_t*payload,
 const GpuExportedShip*ships,int max_gen,Settings cfg){
 int t=threadIdx.x,l=t&31,w=t>>5;auto&g=slot.g;auto&e=slot.e;
 int nr=h.max_y-h.min_y+1;const uint64_t*ev=payload+size_t(h.payload_off)*4,*od=ev+size_t(nr)*4;
 for(int i=t;i<169;i+=blockDim.x)s.loc[i]=0;
 for(int id=w;id<121;id+=blockDim.x/32){
  int x=id%11,y=id/11;
  u32 a=l<24?row24(ev,x,24*y+l,h.min_y,h.max_y):0,b=l<24?row24(od,x,24*y+l,h.min_y,h.max_y):0;
  u32 p=__popc(a),v=rim(a|b,l+4);bool prev=__any_sync(0xffffffffu,b!=0);
  for(int step=16;step;step>>=1){p+=__shfl_down_sync(0xffffffffu,p,step);v|=__shfl_down_sync(0xffffffffu,v,step);}
  if(!l)s.planes[id]=p|(u32(prev)<<10)|(v<<16);
 }
 __syncthreads();
 if(!t){g.nt=g.na=g.nn=g.ne=0;g.live=0;g.last_odd=g.overflow=false;g.last_b4=true;
  for(int id=0;id<121;id++){u32 z=s.planes[id];if(!(z&2047))continue;
   int i=getseed(g,s,id%11,id/11);g.t[i].prev_nz=bool(z&1024);g.t[i].rim=u8(z>>16);g.set_pop(i,u16(z&1023));g.mark(i,false);}
  const int original=g.na;
  for(int j=0;j<original;j++){auto&a=g.t[g.active[j]];unsigned m=a.rim;
   while(m){int k=__ffs(m)-1;m&=m-1;g.mark(getseed(g,s,a.x+dx(k),a.y+dy(k)),false);}}
  e.c=Control{};e.c.at=h.gen;e.c.limit=max_gen;e.c.peel=max(128,h.gen);e.c.check=max(160,h.gen+24);
  e.c.force=4096;while(e.c.force<=h.gen)e.c.force*=2;
  e.c.ray=0;e.c.allow=cfg.allow;e.c.peel_enabled=true;e.c.device_peel=cfg.peel;e.ntracks=int(h.peeled_cnt);
 }
 __syncthreads();
 for(int i=w;i<g.nt;i+=blockDim.x/32){auto&a=g.t[i];int x=a.x,y=a.y;
  a.row[l]=(l>=4&&l<28)?row24(ev,x,y*24+l-4,h.min_y,h.max_y):0;
  if(l<24)a.prev[l]=row24(od,x,y*24+l,h.min_y,h.max_y);
 }
 for(unsigned i=t;i<h.peeled_cnt;i+=blockDim.x){auto p=ships[h.peeled_off+i];e.tracks[i]=Track(p.x0,p.y0,p.dx,p.dy,p.gen_peeled);}
 __syncthreads();
}
__device__ __forceinline__ u32 reserve(Counts*c,u32 words,u32 cap){
 u32 before=atomicAdd(&c->words,0u);
 while(before<=cap&&words<=cap-before){u32 now=atomicCAS(&c->words,before,before+words);if(now==before)return before;before=now;}
 return nope;
}
__global__ void direct_prefix(Scratch*local,Record*rec,u32*arena,u32 arena_n,Counts*ctr,
 const u32*nheaders,const u32*npayload,u32 header_cap,const GpuSoupCompactHeader*hdr,const uint64_t*rawBoard,
 const GpuExportedShip*rawTracks,u32 ship_cap,int max_gen,Settings cfg){
 __shared__ Shared sh;const int t=threadIdx.x;auto&slot=local[blockIdx.x];auto&g=slot.g;auto&e=slot.e;
 const unsigned nj=min(*nheaders,header_cap);
 for(;;){
  if(!t)sh.raw=atomicAdd(&ctr->next,1u);__syncthreads();u32 ix=sh.raw;if(ix>=nj)return;
  auto h=hdr[ix];auto&rr=rec[ix];
  if(!t){rr.packet.nwords=0;rr.index=h.local_idx;rr.input_gen=h.gen;rr.original_tracks=h.peeled_cnt;}
  const int nr=h.max_y-h.min_y+1;
  if(h.flags!=GPU_SOUP_PROMOTE_CPU_256||h.min_y<0||h.max_y>=256||nr<=0||h.gen<0||h.gen>=(1<<29)||
     h.gen>=max_gen||h.payload_off>*npayload||2u*unsigned(nr)>*npayload-h.payload_off||h.peeled_cnt>T24||
     h.peeled_off>ship_cap||h.peeled_cnt>ship_cap-h.peeled_off){__syncthreads();continue;}
  decode(slot,sh.seed,h,rawBoard,rawTracks,max_gen,cfg);
  onchip_span<false>(g,e,cfg.wave_cap,&sh.p,nullptr,cfg.wake);
  __syncthreads();
  if(sh.p.why==Gate::capacity||g.overflow){if(!t)atomicAdd(&ctr->oversize,1u);__syncthreads();continue;}
  const int added=e.ntracks-int(h.peeled_cnt);
  for(int i=t;i<g.nt;i+=blockDim.x)sh.off[i]=len(different(g.t[i],nullptr));
  __syncthreads();
  if(!t){u32 sum=0;for(int i=0;i<g.nt;i++){u32 k=sh.off[i];sh.off[i]=sum;sum+=k;}sh.off[g.nt]=sum;
   sh.length=g.na+added*trackw+g.nt+1+sum;sh.offset=reserve(ctr,sh.length,arena_n);
   if(sh.offset!=nope){Wire&z=rr.packet;z.reset=1;z.slot=int(ix);z.offset=sh.offset;z.nwords=sh.length;z.nt=g.nt;z.na=g.na;z.ntracks=added;z.ctl=e.c;
    z.live=g.live;z.last_b4=g.last_b4;z.last_odd=g.last_odd;z.post=sh.p.post;z.why=sh.p.why;z.rounds=sh.p.rounds;
    atomicAdd(&ctr->accepted,1u);atomicAdd(&ctr->rounds,u32(z.rounds));if(z.rounds>256)atomicAdd(&ctr->beyond,1u);
   }else atomicAdd(&ctr->oversize,1u);}
  __syncthreads();
  if(sh.offset!=nope){u32*out=arena+sh.offset,*of=out+g.na+added*trackw,*body=of+g.nt+1;
   for(int i=t;i<g.na;i+=blockDim.x)out[i]=g.active[i];
   for(int i=t;i<added;i+=blockDim.x)memcpy(out+g.na+i*trackw,e.tracks+h.peeled_cnt+i,sizeof(Track));
   for(int i=t;i<=g.nt;i+=blockDim.x)of[i]=sh.off[i];
   for(int i=t;i<g.nt;i+=blockDim.x)if(sh.off[i]!=sh.off[i+1])emit(body+sh.off[i],g.t[i],different(g.t[i],nullptr));}
  __syncthreads();
 }
}
struct Lane{
 Settings cfg;int cap,blocks=0;u32 words=0;bool ok=true,started=false,fetched=false,log=false;std::mutex read;
 cudaStream_t stream=nullptr;cudaEvent_t source=nullptr,ready=nullptr;
 Scratch*slots=nullptr;Record *drec=nullptr,*hrec=nullptr;u32 *dwords=nullptr,*hwords=nullptr;Counts*dc=nullptr,*hc=nullptr;
 unsigned nrec=0;unsigned long long batches=0,jobs=0,rounds=0,beyond=0,refused=0,ready_before=0,fetches=0;double waiting_ms=0;
 explicit Lane(int c,Settings s):cfg(s),cap(c){log=std::getenv("GOLX_RESIDENT_STATS")!=nullptr;}
 bool ck(cudaError_t e){if(e!=cudaSuccess)ok=false;return ok;}
 bool init(){
  int dev=0,sm=0,least=0,greatest=0;if(!ck(cudaGetDevice(&dev))||!ck(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev))||
   !ck(cudaDeviceGetStreamPriorityRange(&least,&greatest))||!ck(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,least))||
   !ck(cudaEventCreateWithFlags(&source,cudaEventDisableTiming))||!ck(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming|cudaEventBlockingSync)))return false;
  // Memory, output and work caps are independent of seed/rule parameters. On capacity each unseen row follows its intact original path.
  blocks=std::min(cap,std::max(1,sm*2));words=std::min<u32>(4u<<20,std::max<u32>(32u<<10,u32(cap)*256));
  return ck(cudaMalloc(&slots,size_t(blocks)*sizeof(Scratch)))&&ck(cudaMalloc(&drec,size_t(cap)*sizeof(Record)))&&ck(cudaMalloc(&dwords,size_t(words)*4))&&ck(cudaMalloc(&dc,sizeof(Counts)))&&
         ck(cudaMallocHost(&hrec,size_t(cap)*sizeof(Record)))&&ck(cudaMallocHost(&hwords,size_t(words)*4))&&ck(cudaMallocHost(&hc,sizeof(Counts)));
 }
 void close_batch(){if(started&&stream)ck(cudaStreamSynchronize(stream));started=false;fetched=false;}
 ~Lane(){close_batch();if(log&&batches)fprintf(stderr,"GOLX_PRODUCER_PREFIX batches=%llu accepted=%llu waves=%llu beyond256=%llu refused=%llu ready_before_request=%llu/%llu first_reply_wait_ms=%.3f\n",batches,jobs,rounds,beyond,refused,ready_before,fetches,waiting_ms);
  if(slots)cudaFree(slots);if(drec)cudaFree(drec);if(dwords)cudaFree(dwords);if(dc)cudaFree(dc);
  if(hrec)cudaFreeHost(hrec);if(hwords)cudaFreeHost(hwords);if(hc)cudaFreeHost(hc);
  if(source)cudaEventDestroy(source);if(ready)cudaEventDestroy(ready);if(stream)cudaStreamDestroy(stream);}
 bool start(cudaStream_t from,const u32*nh,const u32*np,const GpuSoupCompactHeader*hdr,const uint64_t*raw,
  const GpuExportedShip*tr,u32 trcap,int maxgen){
  close_batch();if(!ok)return false;started=true;++batches;
  if(!ck(cudaEventRecord(source,from))||!ck(cudaStreamWaitEvent(stream,source,0))||!ck(cudaMemsetAsync(dc,0,sizeof(Counts),stream)))return false;
  direct_prefix<<<blocks,Block24,0,stream>>>(slots,drec,dwords,words,dc,nh,np,cap,hdr,raw,tr,trcap,maxgen,cfg);
  return ck(cudaGetLastError())&&ck(cudaMemcpyAsync(hc,dc,sizeof(Counts),cudaMemcpyDeviceToHost,stream))&&ck(cudaEventRecord(ready,stream));
 }
 bool fetch(unsigned raw_count){
  if(!started||!ok||raw_count>unsigned(cap))return false;
  const auto before=std::chrono::steady_clock::now();
  if(log){++fetches;const auto ready_now=cudaEventQuery(ready);ready_before+=ready_now==cudaSuccess;
    if(ready_now!=cudaSuccess&&ready_now!=cudaErrorNotReady)return ck(ready_now);}
  if(!ck(cudaEventSynchronize(ready)))return false;
  if(log)waiting_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count();
  if(hc->words>words||hc->accepted>raw_count){ok=false;return false;}nrec=raw_count;
  if(nrec&&!ck(cudaMemcpyAsync(hrec,drec,size_t(nrec)*sizeof(Record),cudaMemcpyDeviceToHost,stream)))return false;
  if(hc->words&&!ck(cudaMemcpyAsync(hwords,dwords,size_t(hc->words)*4,cudaMemcpyDeviceToHost,stream)))return false;
  if(!ck(cudaStreamSynchronize(stream)))return false;jobs+=hc->accepted;rounds+=hc->rounds;beyond+=hc->beyond;refused+=hc->oversize;fetched=true;return true;
 }
};
void* create(int cap,Settings cfg){if(cap<=0||cfg.wave_cap<=0)return nullptr;auto*p=new(std::nothrow)Lane(cap,cfg);if(p&&!p->init()){delete p;/* An optional allocation failure is not a producer-kernel launch error. */ (void)cudaGetLastError();return nullptr;}return p;}
void destroy(void*v){delete static_cast<Lane*>(v);}
bool begin(void*v,cudaStream_t s,const u32*n,const u32*np,const GpuSoupCompactHeader*h,const uint64_t*b,const GpuExportedShip*t,unsigned tc,int mg){
 return v&&static_cast<Lane*>(v)->start(s,n,np,h,b,t,tc,mg);}
void end(void*v){if(v)static_cast<Lane*>(v)->close_batch();}
bool result(void*v,unsigned i,const GpuSoupCompactHeader&h,GpuProducedPrefix&out){
 if(!v)return false;auto&q=*static_cast<Lane*>(v);std::lock_guard<std::mutex> lock(q.read);
 if(!q.fetched&&!q.fetch(out.view_count))return false;if(i>=q.nrec)return false;
 const auto&r=q.hrec[i];const auto&z=r.packet;if(z.nwords<=0||r.index!=h.local_idx||r.input_gen!=h.gen||r.original_tracks!=h.peeled_cnt||
   z.offset<0||u32(z.offset)>q.hc->words||u32(z.nwords)>q.hc->words-u32(z.offset)||
   z.rounds<0||z.rounds>q.cfg.wave_cap||int64_t(h.gen)+int64_t(z.rounds)*4!=z.ctl.at||z.why==Gate::capacity)return false;
 out.header=&z;out.words=q.hwords+z.offset;return true;
}
}
