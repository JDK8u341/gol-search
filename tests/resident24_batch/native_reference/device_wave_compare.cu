#include "resident_wave.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
// Called by one CPU worker only in this differential harness.
extern "C" int compare_wave_batch(const r24::State<r24::cap>* inputs,const r24::State<r24::cap>* expected,int n,int *capacity) {
    using R = r24::State<r24::cap>;
    struct Bench {R*dev=nullptr;r24::Work*work=nullptr;int* done=nullptr;std::vector<R> host=std::vector<R>(16);
        ~Bench(){cudaFree(dev);cudaFree(work);cudaFree(done);}
    };
    static Bench b;
    if(n<1||n>16)return -1;
    auto check=[&](cudaError_t err,const char* what){if(err!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",what,cudaGetErrorString(err));std::abort();}};
    if(!b.dev){check(cudaMalloc(&b.dev,16*sizeof(R)),"states");check(cudaMalloc(&b.work,16*sizeof(r24::Work)),"scratch");check(cudaMalloc(&b.done,16*sizeof(int)),"rounds");}
    check(cudaMemcpy(b.dev,inputs,n*sizeof(R),cudaMemcpyHostToDevice),"H2D");
    r24::r24_test_advance<<<n,128>>>(b.dev,b.work,n,1,b.done);check(cudaGetLastError(),"advance");
    check(cudaMemcpy(b.host.data(),b.dev,n*sizeof(R),cudaMemcpyDeviceToHost),"D2H");int counts[16];check(cudaMemcpy(counts,b.done,n*sizeof(int),cudaMemcpyDeviceToHost),"rounds read");
    int accepted=0;
    for(int i=0;i<n;++i){auto&a=expected[i];auto&g=b.host[i];auto fail=[&](int t,const char* name){std::fprintf(stderr,"GPU wave i=%d tid=%d mismatched %s\n",i,t,name);std::abort();};
        if(g.overflow){++*capacity;continue;}
        if(g.nt!=a.nt||g.na!=a.na||g.ne!=a.ne||a.live!=g.live||g.last_odd!=a.last_odd||a.last_b4!=g.last_b4||counts[i]!=1)fail(-1,"wave/phase");
        if(std::memcmp(g.active,a.active,g.na*sizeof(*g.active)))fail(-1,"active-queue");
        if(std::memcmp(g.eval,a.eval,g.ne*sizeof(*g.eval)))fail(-1,"eval-queue");
        for(int j=0;j<g.nt;++j){auto&u=a.t[j];auto&v=g.t[j];if(u.x!=v.x||u.y!=v.y||u.pop!=v.pop||u.nz!=v.nz||u.dirty!=v.dirty||u.rim!=v.rim||u.active!=v.active||u.queued!=v.queued||u.prev_nz!=v.prev_nz)fail(j,"ordered tile metadata");
            if(std::memcmp(u.nbr,v.nbr,sizeof(u.nbr)))fail(j,"8 neighbor ids");
            if(std::memcmp(u.row,v.row,sizeof(u.row)))fail(j,"32 current+halo rows");
            if(std::memcmp(u.prev,v.prev,sizeof(u.prev)))fail(j,"24 previous core rows");
        }++accepted;
    }return accepted;
}
