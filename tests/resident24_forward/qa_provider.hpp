#pragma once
#include "golx/cuda/soup_cuda.hpp"
namespace fqa {
using namespace golx::cuda;
void* make(const GpuSoupCompactHeader*,unsigned,const uint64_t*,unsigned,const GpuExportedShip*,unsigned,int maxgen,bool allow,bool peel,int bound,const char*mode);
bool read(void*,unsigned,const GpuSoupCompactHeader&,GpuProducedPrefix&);
bool immutable(void*);
void release(void*);
}
