#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include "stream_parking_core.hpp"
namespace golx::cuda::detail {
struct CudaStreamFenceApi {
    using Event=cudaEvent_t; using Stream=cudaStream_t; using Error=cudaError_t;
    static constexpr Error success=cudaSuccess;
    static Error create(Event& e) { return cudaEventCreateWithFlags(&e,cudaEventBlockingSync|cudaEventDisableTiming); }
    static Error record(Event e,Stream s) { return cudaEventRecord(e,s); }
    static Error event_sync(Event e) { return cudaEventSynchronize(e); }
    static Error stream_sync(Stream s) { return cudaStreamSynchronize(s); }
    static void destroy(Event e) { (void)cudaEventDestroy(e); }
};
struct CudaStreamParking : StreamParking<CudaStreamFenceApi> {
    cudaError_t wait(cudaStream_t stream) {
        static const bool enabled=[]{
            const char* v=std::getenv("GOLX_GPU_PARK_WAITS");
            return v&&v[0]=='1'&&v[1]=='\0';
        }();
        return StreamParking<CudaStreamFenceApi>::wait(stream,enabled);
    }
};
} // namespace golx::cuda::detail
