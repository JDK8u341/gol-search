#pragma once

#include <string>

#include "golx/common/types.hpp"

namespace golx {

SoupSeed hashsoup(const std::string& seed_str, const std::string& symmetry = "C1");

}  // namespace golx
