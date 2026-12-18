#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace golx {

struct CpuFeatures {
    bool avx2 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512vpopcntdq = false;
    bool bmi2 = false;
};

struct Velocity {
    int dx = 0;
    int dy = 0;      // dy >= 0
    int period = 1;  // period >= 1
};

struct Pattern2D {
    int width = 0;
    int height = 0;
    std::vector<std::pair<int, int>> cells;
    std::vector<uint8_t> lh_states;
};

struct SoupSeed {
    int width = 0;
    int height = 0;
    std::array<uint64_t, 32> rows{};
};

struct SearchRecord {
    std::string type;
    std::string rule;
    std::string apgcode;
    std::string rle;
    int period = 0;
    int dx = 0;
    int dy = 0;
    bool completed = true;
    bool verified = false;
    int max_gen = 0;
    std::string active_rle;
    std::vector<std::string> catalyst_rles;
};

}  // namespace golx
