// All raw inputs are procedurally regenerated in the active test runtime.
#include "qa_provider.hpp"
#include "producer_prefix.hpp"
#include "wire24.hpp"
#include <vector>
#include <memory>
#include <cstring>
#include <cassert>
#include <stdexcept>
#include <cstdio>
#include <atomic>
#include <mutex>
namespace fqa{
static void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}
struct Tx{
 const GpuSoupCompactHeader*hh;const uint64_t*hb;const GpuExportedShip*ht;unsigned nh,np,nt;
 GpuSoupCompactHeader*dh=nullptr;uint64_t*db=nullptr;GpuExportedShip*dt=nullptr;unsigned*n=nullptr;
 void*lane=nullptr;cudaStream_t source=nullptr;bool lost=false;std::atomic<int>got{0},drop{0},reject{0},over{0};
 Tx(const GpuSoupCompactHeader*h,unsigned a,const uint64_t*b,unsigned c,const GpuExportedShip*t,unsigned k):hh(h),hb(b),ht(t),nh(a),np(c),nt(k){}
 ~Tx(){r24prefix::destroy(lane);if(source)cudaStreamDestroy(source);if(n)cudaFree(n);if(dh)cudaFree(dh);if(db)cudaFree(db);if(dt)cudaFree(dt);}
 template<class T>void upload(T*&d,const T*h,size_t n){ck(cudaMalloc(&d,std::max<size_t>(n,1)*sizeof(T)));if(n)ck(cudaMemcpyAsync(d,h,n*sizeof(T),cudaMemcpyHostToDevice,source));}
 void init(int maxgen,bool allow,bool peel,int bound,const char*mode){lost=!strcmp(mode,"lost");
  ck(cudaStreamCreateWithFlags(&source,cudaStreamNonBlocking));upload(dh,hh,nh);upload(db,hb,4ull*np);upload(dt,ht,nt);
  unsigned sizes[2]={nh,np};upload(n,sizes,2);ck(cudaStreamSynchronize(source));
  bool tight=!strcmp(mode,"cap");lane=r24prefix::create(tight?nh:std::max(1024u,nh),{allow,peel,true,bound});if(!lane)throw std::runtime_error("no actual CUDA prefix lane");
  if(!r24prefix::begin(lane,source,n,n+1,dh,db,dt,nt,maxgen))throw std::runtime_error("no actual CUDA prefix begin");}
 template<class T>bool unchanged(const T*d,const T*h,size_t n){std::vector<T>v(n);if(n)ck(cudaMemcpy(v.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost));return !n||!memcmp(v.data(),h,sizeof(T)*n);}
};
void* make(const GpuSoupCompactHeader*h,unsigned n,const uint64_t*b,unsigned np,const GpuExportedShip*t,unsigned nt,int m,bool a,bool p,int bound,const char*mode){
 auto q=std::make_unique<Tx>(h,n,b,np,t,nt);q->init(m,a,p,bound,mode);return q.release();}
bool read(void*v,unsigned i,const GpuSoupCompactHeader&h,GpuProducedPrefix&out){
 auto&q=*static_cast<Tx*>(v);bool genuine=r24prefix::result(q.lane,i,h,out);if(!genuine){++q.reject;return false;}
 const auto&z=*static_cast<const r24::Wire*>(out.header);q.over.fetch_add(z.rounds>256);
 if(q.lost){++q.drop;out.header=nullptr;out.words=nullptr;return false;}++q.got;return true;}
bool immutable(void*v){auto&q=*static_cast<Tx*>(v);r24prefix::end(q.lane);
 return q.unchanged(q.dh,q.hh,q.nh)&&q.unchanged(q.db,q.hb,4ull*q.np)&&q.unchanged(q.dt,q.ht,q.nt);}
void release(void*v){if(!v)return;auto*q=static_cast<Tx*>(v);bool same=immutable(q);
 fprintf(stderr,"FORWARD_SOURCE accepted=%d acquired_lost=%d refused=%d beyond256=%d original_immutable=%d\n",q->got.load(),q->drop.load(),q->reject.load(),q->over.load(),int(same));
 if(!same)std::abort();delete q;}
}
