// Standalone real-device oracle: call twice with GOLX_GPU_PARK_WAITS=0 and =1.
#include "../src/cuda/stream_parking.cuh"
#include <cstdint>
#include <cstdio>
#define TRY(x) do { const auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 1;} } while(0)
__global__ void paint(uint32_t* p,uint32_t k){const uint32_t i=blockDim.x*blockIdx.x+threadIdx.x;p[i]=((i*2654435761u)^k)+1234567u;}
int main(){
    constexpr unsigned n=4096;
    cudaStream_t s[2];uint32_t *d[2],*h[2];golx::cuda::detail::CudaStreamParking f[2];
    for(int j=0;j<2;j++){TRY(cudaStreamCreateWithFlags(&s[j],cudaStreamNonBlocking));TRY(cudaMalloc(&d[j],n*4));TRY(cudaHostAlloc(&h[j],n*4,cudaHostAllocDefault));}
    for(uint32_t round=0;round<91;round++){
        for(int j=0;j<2;j++){paint<<<n/128,128,0,s[j]>>>(d[j],3*round+j);TRY(cudaGetLastError());TRY(cudaMemcpyAsync(h[j],d[j],n*4,cudaMemcpyDeviceToHost,s[j]));}
        for(int k=0;k<2;k++){int j=(k+(round&1u))&1;TRY(f[j].wait(s[j]));for(uint32_t i=0;i<n;i++)if(h[j][i]!=(((i*2654435761u)^(3*round+j))+1234567u))return 2;}
        if(round==38)for(auto& q:f)q.reset();
    }
    for(int j=0;j<2;j++){f[j].reset();TRY(cudaStreamDestroy(s[j]));TRY(cudaFree(d[j]));TRY(cudaFreeHost(h[j]));}
    std::puts("PASS 745472 device writes, 182 ordered async copies across two independent reusable fences");
}
