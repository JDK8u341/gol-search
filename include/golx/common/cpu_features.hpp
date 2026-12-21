#pragma once

#include "golx/common/types.hpp"

namespace golx {

CpuFeatures detect_cpu_features();
bool cpu_has_popcnt();

}  // namespace golx
