#pragma once

#include "golx/cuda/gun_cuda.hpp"

namespace golx::cuda::detail {
// Private search filter, not the public raw fixed-box classifier. One means
// the necessary unbounded core/clear-halo/extra-live-cell predicate has been
// proved absent in every requested generation; zero is unknown, not positive.
// Caller must preserve native verification on unknown or failed GPU calls.
#ifdef GOLX_HAS_CUDA
bool certified_wide_gun_absence_cuda(const GpuRulePlan&,const std::vector<CudaWideFixedGunCore>&,
                                     int lo,int hi,std::vector<uint8_t>& absent);
#else
inline bool certified_wide_gun_absence_cuda(const GpuRulePlan&,const std::vector<CudaWideFixedGunCore>&,
                                            int,int,std::vector<uint8_t>& absent) {
    absent.clear();return false;
}
#endif
}
