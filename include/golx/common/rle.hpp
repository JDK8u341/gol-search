#pragma once

#include <string>

#include "golx/common/types.hpp"

namespace golx {

Pattern2D parse_rle(const std::string& text, std::string* rule_out = nullptr);
std::string to_rle(const Pattern2D& pat, const std::string& rule = "B3/S23");

}  // namespace golx
