// Internal opt-in interface: compact B256 outputs are immutable for the entire source view.
#pragma once
#include "golx/cuda/soup_cuda.hpp"
#include <cuda_runtime.h>
namespace r24prefix {
struct Settings { bool allow,peel,wake; int wave_cap=1024; };
void* create(int header_capacity,Settings);
void destroy(void*);
bool begin(void*,cudaStream_t producer,const uint32_t* nheaders,const uint32_t* npayload,
           const golx::cuda::GpuSoupCompactHeader*,const uint64_t*,const golx::cuda::GpuExportedShip*,
           unsigned ship_cap,int max_gen);
bool result(void*,unsigned raw_index,const golx::cuda::GpuSoupCompactHeader&,
            golx::cuda::GpuProducedPrefix&);
void end(void*);
}
