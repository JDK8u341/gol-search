// Opt-in sparse persistent soup slots. Full original end-to-end benchmark includes
// this pool's creation, codec, all transfers, kernels, native callbacks and CPU
// fallback. No persistent cache of results/inputs across independent searches.
#include "resident_wave.cuh"
#include "onchip24.cuh"
#include "wire24.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>
namespace r24 {
__global__ void wire_load(BatchState* state,BatchState* before,Execution*exec,const Wire*h,const u32*in){
    int bi=blockIdx.x,tid=threadIdx.x;const Wire&z=h[bi];auto&g=state[z.slot];auto&old=before[z.slot];auto&e=exec[z.slot];
    const u32*d=in+z.offset,*of=d+z.na+z.ntracks*trackw,*payload=of+z.nt+1;
    __shared__ int prev_nt;
    if(!tid){prev_nt=z.reset?0:g.nt;old.nt=z.nt;}
    __syncthreads();
    for(int i=tid;i<z.nt;i+=blockDim.x){auto&t=g.t[i];if(i>=prev_nt)t=Tile{};
        apply(t,payload+of[i],of[i+1]-of[i]);old.t[i]=t;}
    for(int j=tid;j<z.na;j+=blockDim.x)g.active[j]=u16(d[j]);
    for(int j=tid;j<z.ntracks;j+=blockDim.x)memcpy(e.tracks+j,d+z.na+j*trackw,sizeof(Track));
    if(!tid){g.nt=z.nt;g.na=z.na;g.ne=g.nn=0;g.overflow=false;g.live=z.live;g.last_b4=z.last_b4;g.last_odd=z.last_odd;e.c=z.ctl;e.ntracks=z.ntracks;}
}
template<bool Plane,bool Order=false> __global__ void wire_run(BatchState*s,Work*w,Execution*e,const Wire*h,int limit,Pause*p,bool filtered){
    int i=blockIdx.x,slot=h[i].slot;onchip_span<Plane,Order>(s[slot],e[slot],limit,p+i,w+slot,filtered);
}
__global__ void wire_pack(const BatchState* state,const BatchState* before,const Execution* e,Wire*h,const Pause*pa,u32*chunks){
    int i=blockIdx.x,tid=threadIdx.x;Wire&z=h[i];const int slot=z.slot;const auto&g=state[slot];const auto&old=before[slot];const auto&p=pa[i];
    if(p.why==Gate::capacity||g.overflow){if(!tid){z.why=Gate::capacity;z.nwords=0;z.rounds=0;z.post=false;}return;}
    __shared__ u32 sizes[C24+1],masks[C24][mw];
    __shared__ int old_n,added;
    if(!tid){old_n=z.ntracks;added=e[slot].ntracks-old_n;}
    __syncthreads();
    u32*base=chunks+i*maxwords,*of=base+g.na+added*trackw,*payload=of+g.nt+1;
    for(int t=tid;t<g.nt;t+=blockDim.x){auto m=different(g.t[t],t<old.nt?&old.t[t]:nullptr);
        for(int j=0;j<mw;++j)masks[t][j]=m.b[j];sizes[t]=len(m);}
    __syncthreads();
    if(!tid){int k=0;for(int t=0;t<g.nt;++t){int n=sizes[t];sizes[t]=k;k+=n;}sizes[g.nt]=k;
      z.nwords=g.na+added*trackw+g.nt+1+k;z.ntracks=added;z.nt=g.nt;z.na=g.na;z.live=g.live;z.last_b4=g.last_b4;z.last_odd=g.last_odd;
      z.ctl=e[slot].c;z.rounds=p.rounds;z.why=p.why;z.post=p.post;}
    __syncthreads();
    for(int j=tid;j<g.na;j+=blockDim.x)base[j]=g.active[j];
    for(int j=tid;j<added;j+=blockDim.x)memcpy(base+g.na+j*trackw,e[slot].tracks+old_n+j,sizeof(Track));
    for(int j=tid;j<=g.nt;j+=blockDim.x)of[j]=sizes[j];
    for(int t=tid;t<g.nt;t+=blockDim.x)if(sizes[t+1]!=sizes[t]){
        Mask m;for(int j=0;j<mw;++j)m.b[j]=masks[t][j];emit(payload+sizes[t],g.t[t],m);}
}
__global__ void wire_offsets(Wire*h,int n){int off=0;for(int i=0;i<n;++i){h[i].offset=off;off+=h[i].nwords;}}
__global__ void wire_gather(const Wire*h,const u32*chunks,u32*linear){
    int i=blockIdx.x,start=h[i].offset,n=h[i].nwords;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)linear[start+j]=chunks[i*maxwords+j];
}
struct Pool {
    int slots;bool bad=false,stats=false,planes=false,order=false,filtered_wake=false;cudaStream_t stream=nullptr;cudaEvent_t ka=nullptr,kb=nullptr,ready=nullptr;
    BatchState*s=nullptr,*before=nullptr,*mir=nullptr;Work*w=nullptr;Execution*e=nullptr;Wire*h=nullptr,*hh=nullptr;
    Pause*p=nullptr;u32 *din=nullptr,*dout=nullptr,*chunks=nullptr,*hostin=nullptr,*hostout=nullptr;
    unsigned long long calls=0,jobs=0,fails=0,rounds=0,h2d=0,d2h=0,assist_checks=0,assist_units=0,added_tracks=0;double kt=0,ct=0;
    Pool(int n):slots(n){const char*mode=std::getenv("GOLX_GPU_RESIDENT24_PLANES");planes=mode&&std::atoi(mode)>0;const char*om=std::getenv("GOLX_GPU_RESIDENT24_ORDER");order=om&&std::atoi(om)>0;const char*fw=std::getenv("GOLX_GPU_RESIDENT24_WAKE");filtered_wake=fw&&std::atoi(fw)>0;}
    ~Pool(){if(stats&&calls)std::fprintf(stderr,"GOLX_R24_BATCH groups=%llu jobs=%llu accepted_waves=%llu capacity=%llu H2D=%llu D2H=%llu evolve_ms=%.3f driver_ms=%.3f\n",calls,jobs,rounds,fails,h2d,d2h,kt,ct);
      if(stats&&added_tracks)std::fprintf(stderr,"GOLX_R24_EDITS full_two_phase_tracks=%llu\n",added_tracks);
      if(stats&&assist_checks)std::fprintf(stderr,"GOLX_R24_ASSIST GPU_wait_checks=%llu useful_quanta=%llu\n",assist_checks,assist_units);
      if(stream)cudaStreamSynchronize(stream);if(ready)cudaEventDestroy(ready);if(ka)cudaEventDestroy(ka);if(kb)cudaEventDestroy(kb);
      cudaFree(s);cudaFree(before);cudaFree(w);cudaFree(e);cudaFree(h);cudaFree(p);cudaFree(din);cudaFree(dout);cudaFree(chunks);
      cudaFreeHost(hh);cudaFreeHost(hostin);cudaFreeHost(hostout);if(stream)cudaStreamDestroy(stream);delete[]mir;}
    bool ck(cudaError_t err){if(err!=cudaSuccess){if(!bad&&stats)std::fprintf(stderr,"GOLX_R24_BATCH fallback: %s\n",cudaGetErrorString(err));bad=true;}return !bad;}
    template<class T>bool dev(T**dst,size_t n){return ck(cudaMalloc(dst,n*sizeof(T)));}
    template<class T>bool pinned(T**dst,size_t n){return ck(cudaMallocHost(dst,n*sizeof(T)));}
    bool init(){if(slots<=0||slots>192)return false;stats=std::getenv("GOLX_RESIDENT_STATS")!=nullptr;
      if(!ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return false;
      if(stats&&(!ck(cudaEventCreate(&ka))||!ck(cudaEventCreate(&kb))))return false;
      mir=new(std::nothrow) BatchState[slots];const size_t heap=size_t(maxwords)*slots;
      return mir&&dev(&s,slots)&&dev(&before,slots)&&dev(&w,slots)&&dev(&e,slots)&&dev(&h,slots)&&dev(&p,slots)&&dev(&din,heap)&&dev(&dout,heap)&&dev(&chunks,heap)&&pinned(&hh,slots)&&pinned(&hostin,heap)&&pinned(&hostout,heap);}
    bool wait_header(R24NativeProgress progress,void*cookie){
      if(!progress)return ck(cudaStreamSynchronize(stream));
      if(!ready&&!ck(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming|cudaEventBlockingSync)))return false;
      if(!ck(cudaEventRecord(ready,stream)))return false;
      while(true){
        const auto result=cudaEventQuery(ready);
        if(result==cudaSuccess)return true;
        if(result!=cudaErrorNotReady)return ck(result);
        ++assist_checks;
        if(!progress(cookie))return ck(cudaEventSynchronize(ready));
        ++assist_units;
      }
    }
    bool run(BatchArg* a,int n,int wave_limit,R24NativeProgress progress=nullptr,void*cookie=nullptr){
      if(bad||n<=0||n>slots||wave_limit<=0)return false;
      const auto start=std::chrono::steady_clock::now();int total=0;bool used[192]{};
      for(int j=0;j<n;++j){const int k=a[j].slot;if(k<0||k>=slots||used[k])return false;used[k]=true;
        auto&hz=hh[j];hz=Wire{};hz.offset=total;
        int nm=pack_input(a[j],a[j].reset?nullptr:&mir[k],hz,hostin+total);if(nm<0||nm>maxwords)return false;total+=nm;}
      ++calls;jobs+=n;h2d+=size_t(n)*sizeof(Wire)+size_t(total)*4;
      if(!ck(cudaMemcpyAsync(h,hh,n*sizeof(Wire),cudaMemcpyHostToDevice,stream))||!ck(cudaMemcpyAsync(din,hostin,total*4,cudaMemcpyHostToDevice,stream)))return false;
      wire_load<<<n,Block24,0,stream>>>(s,before,e,h,din);if(!ck(cudaGetLastError()))return false;
      if(stats&&!ck(cudaEventRecord(ka,stream)))return false;
      if(order)wire_run<true,true><<<n,Block24,0,stream>>>(s,w,e,h,wave_limit,p,filtered_wake);
      else if(planes)wire_run<true><<<n,Block24,0,stream>>>(s,w,e,h,wave_limit,p,filtered_wake);
      else wire_run<false><<<n,Block24,0,stream>>>(s,w,e,h,wave_limit,p,filtered_wake);if(!ck(cudaGetLastError()))return false;
      if(stats&&!ck(cudaEventRecord(kb,stream)))return false;
      wire_pack<<<n,Block24,0,stream>>>(s,before,e,h,p,chunks);if(!ck(cudaGetLastError()))return false;
      wire_offsets<<<1,1,0,stream>>>(h,n);if(!ck(cudaGetLastError()))return false;
      wire_gather<<<n,Block24,0,stream>>>(h,chunks,dout);if(!ck(cudaGetLastError()))return false;
      if(!ck(cudaMemcpyAsync(hh,h,n*sizeof(Wire),cudaMemcpyDeviceToHost,stream))||!wait_header(progress,cookie))return false;
      total=hh[n-1].offset+hh[n-1].nwords;if(total<0||total>maxwords*n){bad=true;return false;}
      d2h+=size_t(n)*sizeof(Wire)+size_t(total)*4;
      if(total&&(!ck(cudaMemcpyAsync(hostout,dout,total*4,cudaMemcpyDeviceToHost,stream))||!ck(cudaStreamSynchronize(stream))))return false;
      for(int j=0;j<n;++j){auto&z=hh[j];if(z.slot!=a[j].slot||z.offset<0||z.nwords<0||z.offset+z.nwords>total||!accept(a[j],z,hostout+z.offset)){bad=true;return false;}
        if(a[j].why==Gate::capacity){++fails;continue;}rounds+=a[j].rounds;added_tracks+=a[j].added;auto&dst=mir[z.slot];auto&src=*a[j].state;dst.nt=src.nt;memcpy(dst.t,src.t,src.nt*sizeof(Tile));}
      if(stats){float ms=0;if(!ck(cudaEventElapsedTime(&ms,ka,kb)))return false;kt+=ms;ct+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
      return true;
    }
};
}
extern "C" void* r24_pool_new(int n){auto*p=new(std::nothrow) r24::Pool(n);if(p&&!p->init()){delete p;return nullptr;}return p;}
extern "C" bool r24_pool_call(void* p,r24::BatchArg*a,int n,int waves){return p&&static_cast<r24::Pool*>(p)->run(a,n,waves);}
extern "C" void r24_pool_delete(void* p){delete static_cast<r24::Pool*>(p);}

extern "C" bool r24_pool_assist(void*p,r24::BatchArg*a,int n,int waves,R24NativeProgress fn,void*cookie){
    return p&&static_cast<r24::Pool*>(p)->run(a,n,waves,fn,cookie);
}
