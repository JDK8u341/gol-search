// Portable transport/host validation ONLY. Does not provide GPU evidence. Compute
// each original first gate with the real project's AVX512 engine, then encode the
// result independently with the existing host codec. Raw source is never modified.
#include "qa_provider.hpp"
#include "native_expected.hpp"
#include <vector>
#include <array>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <memory>
namespace fqa {
struct Item {r24::Wire w;std::vector<r24::u32> data;};
struct Host {std::vector<Item> list;bool lost=false;unsigned seen=0,dropped=0,missed=0,over=0;std::mutex lock;};
void* make(const GpuSoupCompactHeader*h,unsigned n,const uint64_t*b,unsigned,const GpuExportedShip*ship,unsigned,int maxgen,bool allow,bool peel,int bound,const char*mode){
 using namespace r24;auto x=std::make_unique<Host>();x->lost=!strcmp(mode,"lost");bool cap=!strcmp(mode,"cap");size_t used=0;
 auto r=std::make_unique<PrefixResult>();x->list.resize(n);
 for(unsigned i=0;i<n;i++){auto&in=h[i];std::vector<Track> tr;for(unsigned j=0;j<in.peeled_cnt;j++){const auto&t=ship[in.peeled_off+j];tr.emplace_back(t.x0,t.y0,t.dx,t.dy,t.gen_peeled);}
  native_avx_prefix(in.local_idx,in.gen,in.min_y,in.max_y,(const unsigned long long*)(b+4ull*in.payload_off),tr.data(),tr.size(),bound,maxgen,allow,peel,r.get());
  auto&row=x->list[i];row.data.resize(maxwords);auto&c=r->ctl;for(int j=std::min(c.count,32);j<32;j++)c.hist[j]=0;
  BatchArg a{};a.slot=int(i);a.reset=true;a.state=&r->s;a.ctl=&c;a.tracks=r->tr+tr.size();a.ntracks=r->ntracks-tr.size();
  int k=pack_input(a,nullptr,row.w,row.data.data());if(k<=0)std::abort();row.data.resize(k);
  row.w.why=Gate(r->why);row.w.post=r->post;row.w.rounds=r->nwaves;
  if(cap&&used+row.data.size()>32768)row.data.clear();else used+=row.data.size();
 }return x.release();}
bool read(void*v,unsigned i,const GpuSoupCompactHeader&,GpuProducedPrefix&out){auto&h=*static_cast<Host*>(v);std::lock_guard<std::mutex> l(h.lock);
 if(i>=h.list.size()||h.list[i].data.empty()){h.missed++;return false;}auto&r=h.list[i];h.over+=r.w.rounds>256;
 if(h.lost){h.dropped++;return false;}h.seen++;out.header=&r.w;out.words=r.data.data();return true;}
bool immutable(void*){return true;}
void release(void*v){auto*q=static_cast<Host*>(v);fprintf(stderr,"FORWARD_CPU_TRANSPORT accepted=%u dropped=%u refused=%u over256=%u\n",q->seen,q->dropped,q->missed,q->over);delete q;}
}
