// Test-only transport boundary. The native caller cannot trust ANY job in a
// failed group even if a valid CUDA payload already entered its scratch slots.
#include "wire24.hpp"
#include <cstdio>
#include <cstdlib>
extern "C" bool r24_real_pool_call(void*,r24::BatchArg*,int,int);
extern "C" bool r24_real_pool_assist(void*,r24::BatchArg*,int,int,R24NativeProgress,void*);
static bool with_fault(r24::BatchArg*a,int n,bool ok){
    if(!ok)return false;
    const char*h=std::getenv("GOLX_TEST_LOST_DEVICE_REPLY");
    static thread_local unsigned calls=0;++calls;
    if(h&&std::atoi(h)>0&&calls%std::atoi(h)==0){
        std::fprintf(stderr,"R24_DEVICE_LOST acquired=%d accepted_native=0\n",n);return false;
    }
    if(const char*t=std::getenv("GOLX_MOCK_TILE_LIMIT")){
        int cap=std::atoi(t),refused=0;
        for(int i=0;i<n;++i)if(a[i].state->nt>cap&&a[i].why!=r24::Gate::capacity){a[i].why=r24::Gate::capacity;++refused;}
        if(refused)std::fprintf(stderr,"R24_DEVICE_CAP refused=%d lim=%d\n",refused,cap);
    }return true;
}

extern "C" bool r24_pool_call(void*p,r24::BatchArg*a,int n,int bound){
    return with_fault(a,n,r24_real_pool_call(p,a,n,bound));
}
extern "C" bool r24_pool_assist(void*p,r24::BatchArg*a,int n,int bound,R24NativeProgress fn,void*cookie){
    return with_fault(a,n,r24_real_pool_assist(p,a,n,bound,fn,cookie));
}
