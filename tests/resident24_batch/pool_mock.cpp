// Independent CPU endpoint for the real batch host path, including the same
// lossless wire format, per-slot persistence and full-call rollback. Tests only.
#include "wire24.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
namespace { using namespace r24;
struct Mock {int slots;std::vector<BatchState> ds,mirror;std::vector<u32> in=std::vector<u32>(maxwords),out=std::vector<u32>(maxwords);
  std::unique_ptr<Update[]> scratch=std::make_unique<Update[]>(C24);std::unique_ptr<BatchState> before=std::make_unique<BatchState>();
  unsigned long long calls=0,rounds=0,words=0,jobs=0,returned=0,cap=0;Mock(int n):slots(n),ds(n),mirror(n){}
  ~Mock(){std::fprintf(stderr,"R24_MOCK calls=%llu jobs=%llu accepted=%llu waves=%llu bytes=%llu cap=%llu\n",calls,jobs,returned,rounds,4*words,cap);}};
}
extern "C" void* r24_pool_new(int n){return new Mock(n);}
extern "C" void r24_pool_delete(void*p){delete static_cast<Mock*>(p);}
extern "C" bool r24_pool_call(void*ctx,r24::BatchArg*a,int n,int bound){
  using namespace r24;auto&m=*static_cast<Mock*>(ctx);++m.calls;int inject=std::getenv("GOLX_MOCK_BATCH_FAIL")?std::atoi(std::getenv("GOLX_MOCK_BATCH_FAIL")):0;
  for(int q=0;q<n;++q){auto&j=a[q];Wire w{};auto&g=m.ds[j.slot];auto&old=m.mirror[j.slot];int prior=j.reset?0:g.nt;
    if(pack_input(j,j.reset?nullptr:&old,w,m.in.data())<0)return false;
    const u32*of=m.in.data()+w.na+w.ntracks*trackw,*data=of+w.nt+1;
    if(w.na)for(int k=0;k<w.na;++k)g.active[k]=m.in[k];
    std::vector<Track> tracks(T24);int ntracks=w.ntracks;if(w.ntracks)memcpy(tracks.data(),m.in.data()+w.na,w.ntracks*sizeof(Track));
    for(int i=0;i<w.nt;++i){if(i>=prior)g.t[i]=Tile{};if(!apply(g.t[i],data+of[i],of[i+1]-of[i]))std::abort();
      if(memcmp(g.t+i,j.state->t+i,sizeof(Tile)))std::abort();}
    g.overflow=false;g.nt=w.nt;g.na=w.na;g.ne=g.nn=0;g.live=w.live;g.last_odd=w.last_odd;g.last_b4=w.last_b4;auto c=w.ctl;
    auto&copy=*m.before;memcpy(copy.t,g.t,w.nt*sizeof(Tile));copy.nt=w.nt;
    int steps=0;Gate gate=Gate::run;bool after=false;
    while(steps<bound){gate=pre(g,c);if(gate!=Gate::run)break;
      if(g.na>192||!cpu_wave(g,m.scratch.get())||g.na>192||(std::getenv("GOLX_MOCK_TILE_LIMIT")&&g.nt>std::atoi(std::getenv("GOLX_MOCK_TILE_LIMIT")))){gate=Gate::capacity;break;}
      ++steps;c.at+=4;c.hist[c.count++&31]=g.live;gate=post(g,c,tracks.data(),ntracks);
      if(gate==Gate::possible_peel&&c.device_peel){NativeErase<C24> er;
          if(device_peel(g,c,tracks.data(),ntracks,T24,er))gate=Gate::run;}
      if(gate!=Gate::run){after=true;break;}}
    ++m.jobs;
    if(inject>0&&m.calls%inject==0&&q==n/2)return false; // previous jobs' scratch mutated, native checkpoints untouched
    Wire o{};o.why=gate;o.rounds=steps;o.post=after;
    if(gate!=Gate::capacity){BatchArg returned=j;returned.state=&g;returned.ctl=&c;returned.tracks=tracks.data()+w.ntracks;returned.ntracks=ntracks-w.ntracks;
       if(pack_input(returned,&copy,o,m.out.data())<0)return false;m.words+=o.nwords+w.nwords+2*sizeof(Wire)/4;
       if(!accept(j,o,m.out.data()))std::abort();
       if(memcmp(g.t,j.state->t,g.nt*sizeof(Tile))||memcmp(j.state->active,g.active,g.na*sizeof(g.active[0])))std::abort();
       old.nt=g.nt;memcpy(old.t,g.t,g.nt*sizeof(Tile));++m.returned;m.rounds+=steps;
    }else{j.why=gate;++m.cap;}
  }return true;
}
extern "C" bool r24_pool_assist(void*p,r24::BatchArg*a,int n,int bound,R24NativeProgress fn,void*cookie){
    // Deterministic mock simulates host-side forward progress while awaiting
    // unrelated device slots. Force partial native work before injected loss.
    if(fn)for(int j=0;j<3;++j)if(!fn(cookie))break;
    return r24_pool_call(p,a,n,bound);
}
