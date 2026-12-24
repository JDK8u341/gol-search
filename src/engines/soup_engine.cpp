// Modified for Gol Desktop: opt-in progress counters.
#include "golx/progress.hpp"
#include "golx/engines/soup_engine.hpp"
#include "../cuda/soup_pipeline_topology.hpp"
#include "packed_soup_components.hpp"
#include "center_orbit_tile48.hpp"
#include "orbit_forest.hpp"
#include "soup_phase_atlas.hpp"
#include <cstdlib>
#if defined(GOLX_HAS_RESIDENT24)
#include "../cuda/resident24/wire24.hpp"
#include <cstdio>
#include <cstdlib>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <memory>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#endif

#include "golx/common/cpu_features.hpp"
#include "golx/common/hashsoup.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "soup_joint_clock.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/cuda/soup_cuda.hpp"

namespace golx {
namespace {

constexpr uint64_t kMask48 = (1ULL << 48) - 1ULL;
constexpr int32_t kNbrDx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
constexpr int32_t kNbrDy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

inline int ctz32(uint32_t x) { return std::countr_zero(x); }
inline int clz32(uint32_t x) { return std::countl_zero(x); }
inline int ctz64(uint64_t x) { return std::countr_zero(x); }
inline int clz64(uint64_t x) { return std::countl_zero(x); }

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("popcnt")))
inline uint32_t fast_popcnt64(uint64_t x) {
    return static_cast<uint32_t>(__builtin_popcountll(x));
}
#else
inline uint32_t fast_popcnt64(uint64_t x) {
    return static_cast<uint32_t>(std::popcount(x));
}
#endif

// =============================================================================
// Fast Zero-Allocation Hashsoup (100% bit-identical to golx::hashsoup)
// =============================================================================

inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static constexpr uint32_t K64[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(m[i - 15], 7) ^ sha_rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = sha_rotr(m[i - 2], 17) ^ sha_rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K64[i] + m[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

void sha256_bytes(const uint8_t* data, size_t len, uint8_t digest[32]) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64];
    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_transform(state, data + offset);
        offset += 64;
    }
    const size_t rem = len - offset;
    if (rem > 0) std::memcpy(buf, data + offset, rem);
    buf[rem] = 0x80;
    if (rem < 56) {
        std::memset(buf + rem + 1, 0, 56 - (rem + 1));
    } else {
        std::memset(buf + rem + 1, 0, 64 - (rem + 1));
        sha256_transform(state, buf);
        std::memset(buf, 0, 56);
    }
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
    for (int b = 0; b < 8; ++b) {
        buf[63 - b] = static_cast<uint8_t>((bitlen >> (8 * b)) & 0xFFu);
    }
    sha256_transform(state, buf);
    for (int w = 0; w < 8; ++w) {
        digest[4 * w + 0] = static_cast<uint8_t>((state[w] >> 24) & 0xFFu);
        digest[4 * w + 1] = static_cast<uint8_t>((state[w] >> 16) & 0xFFu);
        digest[4 * w + 2] = static_cast<uint8_t>((state[w] >> 8) & 0xFFu);
        digest[4 * w + 3] = static_cast<uint8_t>(state[w] & 0xFFu);
    }
}

inline void transpose8rS32(const uint8_t* A, int m, int n, uint8_t* B) {
    uint32_t x = (static_cast<uint32_t>(A[0]) << 24) |
                 (static_cast<uint32_t>(A[m]) << 16) |
                 (static_cast<uint32_t>(A[2 * m]) << 8) |
                 static_cast<uint32_t>(A[3 * m]);
    uint32_t y = (static_cast<uint32_t>(A[4 * m]) << 24) |
                 (static_cast<uint32_t>(A[5 * m]) << 16) |
                 (static_cast<uint32_t>(A[6 * m]) << 8) |
                 static_cast<uint32_t>(A[7 * m]);

    uint32_t t = (x ^ (x >> 7)) & 0x00AA00AAu;
    x = x ^ t ^ (t << 7);
    t = (y ^ (y >> 7)) & 0x00AA00AAu;
    y = y ^ t ^ (t << 7);

    t = (x ^ (x >> 14)) & 0x0000CCCCu;
    x = x ^ t ^ (t << 14);
    t = (y ^ (y >> 14)) & 0x0000CCCCu;
    y = y ^ t ^ (t << 14);

    t = (x & 0xF0F0F0F0u) | ((y >> 4) & 0x0F0F0F0Fu);
    y = ((x << 4) & 0xF0F0F0F0u) | (y & 0x0F0F0F0Fu);
    x = t;

    B[0] = static_cast<uint8_t>(x >> 24);
    B[n] = static_cast<uint8_t>(x >> 16);
    B[2 * n] = static_cast<uint8_t>(x >> 8);
    B[3 * n] = static_cast<uint8_t>(x);
    B[4 * n] = static_cast<uint8_t>(y >> 24);
    B[5 * n] = static_cast<uint8_t>(y >> 16);
    B[6 * n] = static_cast<uint8_t>(y >> 8);
    B[7 * n] = static_cast<uint8_t>(y);
}

inline void transpose16(const uint8_t* A, uint8_t* B) {
    transpose8rS32(A, 2, 2, B);
    transpose8rS32(A + 16, 2, 2, B + 1);
    transpose8rS32(A + 1, 2, 2, B + 16);
    transpose8rS32(A + 17, 2, 2, B + 17);
}

inline uint16_t reverse16(uint16_t x) {
    x = static_cast<uint16_t>(((x & 0xAAAAu) >> 1) | ((x & 0x5555u) << 1));
    x = static_cast<uint16_t>(((x & 0xCCCCu) >> 2) | ((x & 0x3333u) << 2));
    x = static_cast<uint16_t>(((x & 0xF0F0u) >> 4) | ((x & 0x0F0Fu) << 4));
    return static_cast<uint16_t>((x >> 8) | (x << 8));
}

enum class SoupSymKind {
    C1,
    D2_xo,
    D2_p1,
    D2_p2,
    D2_p1_gO1s0,
    C2_4,
    C2_2,
    C2_1,
    D4_4_group,
    D4_p2,
    D4_1_group,
    Fallback
};

struct ParsedSym {
    SoupSymKind kind = SoupSymKind::Fallback;
    bool mix_diag = false;
    bool use_tsegid_vh = false;
    bool is_c2_2 = false;
    bool is_10x10 = false;
    std::string norm_sym;
};

ParsedSym parse_soup_sym(const std::string& sym_in) {
    ParsedSym ps;
    std::string sym = sym_in;
    if (!sym.empty() && sym[0] == 'G') sym[0] = 'C';
    else if (!sym.empty() && sym[0] == 'H') sym[0] = 'D';
    ps.norm_sym = sym;

    ps.mix_diag = (sym == "D2_xo" || sym == "D2_x" || sym == "D8_4" ||
                   sym == "D8_1" || sym == "D4_x4" || sym == "D4_x1");
    ps.use_tsegid_vh = (sym == "C4_1" || sym == "C4_4" || sym == "D4_x1" || sym == "D4_x4");
    ps.is_c2_2 = (sym == "C2_2");
    ps.is_10x10 = (sym == "10x10");

    if (sym == "C1" || sym == "G1" || sym == "D2_x" || sym == "10x10") {
        ps.kind = SoupSymKind::C1;
    } else if (sym == "D2_xo") {
        ps.kind = SoupSymKind::D2_xo;
    } else if (sym == "D2_+1") {
        ps.kind = SoupSymKind::D2_p1;
    } else if (sym == "D2_+2") {
        ps.kind = SoupSymKind::D2_p2;
    } else if (sym == "D2_+1_gO1s0") {
        ps.kind = SoupSymKind::D2_p1_gO1s0;
    } else if (sym == "C2_4") {
        ps.kind = SoupSymKind::C2_4;
    } else if (sym == "C2_2") {
        ps.kind = SoupSymKind::C2_2;
    } else if (sym == "C2_1") {
        ps.kind = SoupSymKind::C2_1;
    } else if (sym == "D8_4" || sym == "D4_+4" || sym == "D4_x4" || sym == "C4_4") {
        ps.kind = SoupSymKind::D4_4_group;
    } else if (sym == "D4_+2") {
        ps.kind = SoupSymKind::D4_p2;
    } else if (sym == "D8_1" || sym == "D4_+1" || sym == "D4_x1" || sym == "C4_1") {
        ps.kind = SoupSymKind::D4_1_group;
    } else {
        ps.kind = SoupSymKind::Fallback;
    }
    return ps;
}

inline void extract_16x16_from_digest(const uint8_t d[32], uint16_t rows[16]) {
    for (int y = 0; y < 8; ++y) {
        rows[y] = static_cast<uint16_t>(d[2 * y + 1]) |
                  (static_cast<uint16_t>(d[2 * y]) << 8);
        rows[8 + y] = static_cast<uint16_t>(d[2 * y + 17]) |
                      (static_cast<uint16_t>(d[2 * y + 16]) << 8);
    }
}

void fast_hashsoup(std::string_view prehash_prefix,
                   uint64_t soup_idx,
                   const ParsedSym& ps,
                   const std::string& raw_sym,
                   SoupSeed& out) {
    if (ps.kind == SoupSymKind::Fallback) {
        std::string full(prehash_prefix);
        full += std::to_string(soup_idx);
        out = hashsoup(full, raw_sym);
        return;
    }

    uint8_t stack_msg[256];
    std::string heap_msg;
    const uint8_t* msg_ptr = nullptr;
    size_t msg_len = 0;

    if (prehash_prefix.size() + 24 <= sizeof(stack_msg)) {
        if (!prehash_prefix.empty()) {
            std::memcpy(stack_msg, prehash_prefix.data(), prehash_prefix.size());
        }
        char* num_start = reinterpret_cast<char*>(stack_msg + prehash_prefix.size());
        auto [ptr, ec] = std::to_chars(num_start, reinterpret_cast<char*>(stack_msg + sizeof(stack_msg)), soup_idx);
        (void)ec;
        msg_ptr = stack_msg;
        msg_len = static_cast<size_t>(ptr - reinterpret_cast<char*>(stack_msg));
    } else {
        heap_msg.assign(prehash_prefix);
        heap_msg += std::to_string(soup_idx);
        msg_ptr = reinterpret_cast<const uint8_t*>(heap_msg.data());
        msg_len = heap_msg.size();
    }

    uint8_t digest[32];
    sha256_bytes(msg_ptr, msg_len, digest);

    uint8_t tsegid[32];
    const bool starts_with_l_ = (msg_len >= 2 && msg_ptr[0] == 'l' && msg_ptr[1] == '_');
    if (ps.is_c2_2 && !starts_with_l_) {
        std::memcpy(tsegid, digest, 32);
        transpose16(tsegid, digest);
    } else {
        transpose16(digest, tsegid);
    }

    if (ps.mix_diag) {
        uint8_t diggid[32];
        for (int i = 0; i < 8; ++i) {
            const uint8_t m = static_cast<uint8_t>((1u << (8 - i)) - 1u);
            const uint8_t nm = static_cast<uint8_t>(255u ^ m);
            diggid[2 * i] = static_cast<uint8_t>((digest[2 * i] & m) | (tsegid[2 * i] & nm));
            diggid[2 * i + 17] = static_cast<uint8_t>((digest[2 * i + 17] & m) | (tsegid[2 * i + 17] & nm));
            diggid[2 * i + 1] = digest[2 * i + 1];
            diggid[2 * i + 16] = tsegid[2 * i + 16];
        }
        for (int i = 0; i < 32; ++i) {
            tsegid[i] ^= static_cast<uint8_t>(diggid[i] ^ digest[i]);
        }
        std::memcpy(digest, diggid, 32);
    }

    if (ps.is_10x10) {
        for (int i = 0; i < 10; ++i) digest[2 * i + 1] &= 192u;
        for (int i = 20; i < 32; ++i) digest[i] = 0;
    }

    uint16_t bw[16];
    extract_16x16_from_digest(digest, bw);

    if (ps.kind == SoupSymKind::C1) {
        out.width = 16;
        out.height = 16;
        for (int y = 0; y < 16; ++y) out.rows[y] = bw[y];
        for (int y = 16; y < 32; ++y) out.rows[y] = 0;
        return;
    }

    const uint8_t* vh_src = ps.use_tsegid_vh ? tsegid : digest;
    uint16_t bw2[16];
    if (ps.use_tsegid_vh) {
        extract_16x16_from_digest(vh_src, bw2);
    } else {
        std::memcpy(bw2, bw, sizeof(bw));
    }

    out.rows.fill(0);
    switch (ps.kind) {
        case SoupSymKind::D2_xo: {
            out.width = 16;
            out.height = 16;
            for (int y = 0; y < 16; ++y) out.rows[y] = bw2[15 - y];
            break;
        }
        case SoupSymKind::D2_p1: {
            out.width = 16;
            out.height = 31;
            for (int y = 0; y < 16; ++y) out.rows[y] |= bw2[15 - y];
            for (int y = 0; y < 16; ++y) out.rows[15 + y] |= bw[y];
            break;
        }
        case SoupSymKind::D2_p2: {
            out.width = 16;
            out.height = 32;
            for (int y = 0; y < 16; ++y) out.rows[y] |= bw2[15 - y];
            for (int y = 0; y < 16; ++y) out.rows[16 + y] |= bw[y];
            break;
        }
        case SoupSymKind::D2_p1_gO1s0: {
            out.width = 16;
            out.height = 32;
            for (int y = 0; y < 16; ++y) out.rows[y] |= bw2[15 - y];
            for (int y = 0; y < 15; ++y) out.rows[17 + y] |= bw[y];
            break;
        }
        case SoupSymKind::C2_4: {
            out.width = 32;
            out.height = 32;
            for (int y = 0; y < 16; ++y) out.rows[y] |= (static_cast<uint64_t>(reverse16(bw[15 - y])) << 16);
            for (int y = 0; y < 16; ++y) out.rows[16 + y] |= static_cast<uint64_t>(bw[y]);
            break;
        }
        case SoupSymKind::C2_2: {
            out.width = 32;
            out.height = 31;
            for (int y = 0; y < 16; ++y) out.rows[y] |= (static_cast<uint64_t>(reverse16(bw[15 - y])) << 16);
            for (int y = 0; y < 16; ++y) out.rows[15 + y] |= static_cast<uint64_t>(bw[y]);
            break;
        }
        case SoupSymKind::C2_1: {
            out.width = 31;
            out.height = 31;
            for (int y = 0; y < 16; ++y) out.rows[y] |= (static_cast<uint64_t>(reverse16(bw[15 - y])) << 15);
            for (int y = 0; y < 16; ++y) out.rows[15 + y] |= static_cast<uint64_t>(bw[y]);
            break;
        }
        case SoupSymKind::D4_4_group: {
            out.width = 32;
            out.height = 32;
            for (int y = 0; y < 16; ++y) {
                out.rows[y] = static_cast<uint64_t>(bw2[15 - y]) |
                              (static_cast<uint64_t>(reverse16(bw[15 - y])) << 16);
                out.rows[16 + y] = static_cast<uint64_t>(bw[y]) |
                                   (static_cast<uint64_t>(reverse16(bw2[y])) << 16);
            }
            break;
        }
        case SoupSymKind::D4_p2: {
            out.width = 32;
            out.height = 31;
            for (int y = 0; y < 16; ++y) {
                out.rows[y] |= static_cast<uint64_t>(bw2[15 - y]) |
                               (static_cast<uint64_t>(reverse16(bw[15 - y])) << 16);
                out.rows[15 + y] |= static_cast<uint64_t>(bw[y]) |
                                    (static_cast<uint64_t>(reverse16(bw2[y])) << 16);
            }
            break;
        }
        case SoupSymKind::D4_1_group: {
            out.width = 31;
            out.height = 31;
            for (int y = 0; y < 16; ++y) {
                out.rows[y] |= static_cast<uint64_t>(bw2[15 - y]) |
                               (static_cast<uint64_t>(reverse16(bw[15 - y])) << 15);
                out.rows[15 + y] |= static_cast<uint64_t>(bw[y]) |
                                    (static_cast<uint64_t>(reverse16(bw2[y])) << 15);
            }
            break;
        }
        default:
            break;
    }
}

void fast_prng_soup(uint64_t soup_idx, uint64_t seed_hash, SoupSeed& out) {
    out.width = 16;
    out.height = 16;
    uint64_t s = splitmix64(soup_idx ^ seed_hash);
    for (int y = 0; y < 16; y += 4) {
        uint64_t r = splitmix64(s + static_cast<uint64_t>(y));
        out.rows[y + 0] = (r >> 0) & 0xFFFFULL;
        out.rows[y + 1] = (r >> 16) & 0xFFFFULL;
        out.rows[y + 2] = (r >> 32) & 0xFFFFULL;
        out.rows[y + 3] = (r >> 48) & 0xFFFFULL;
    }
    for (int y = 16; y < 32; ++y) out.rows[y] = 0;
}

// =============================================================================
// L1/L2-Resident 8x8 Bitboard Ash & Motion Cache
// =============================================================================

struct BbEntry {
    uint64_t bb = 0;
    uint32_t code_id = 0;
    uint16_t period = 0;
    int32_t dx = 0;
    int32_t dy = 0;
    int16_t env_l = 0;
    int16_t env_r = 0;
    int16_t env_t = 0;
    int16_t env_b = 0;
    uint32_t stamp = 0;
    uint8_t flags = 0;  // bit 0 = verified periodic from gen 0, bit 1 = unstabilized, bit 2 = apgcode valid
};

class BitboardAshCache {
public:
    explicit BitboardAshCache(size_t num_buckets_pow2 = 4096) {
        size_t cap = 256;
        while (cap < num_buckets_pow2) cap <<= 1;
        slots_.resize(cap * 2);
        bucket_mask_ = cap - 1;
    }

    inline const BbEntry* find(uint64_t bb) const {
        const size_t base = (static_cast<size_t>(splitmix64(bb)) & bucket_mask_) * 2;
        if (slots_[base].bb == bb) return &slots_[base];
        if (slots_[base + 1].bb == bb) return &slots_[base + 1];
        return nullptr;
    }

    inline void insert(uint64_t bb,
                       uint32_t code_id,
                       uint8_t flags = 0,
                       uint16_t period = 0,
                       int32_t dx = 0,
                       int32_t dy = 0,
                       int16_t env_l = 0,
                       int16_t env_r = 0,
                       int16_t env_t = 0,
                       int16_t env_b = 0) {
        const size_t base = (static_cast<size_t>(splitmix64(bb)) & bucket_mask_) * 2;
        for (size_t i = 0; i < 2; ++i) {
            BbEntry& e = slots_[base + i];
            if (e.bb == 0 || e.bb == bb) {
                const bool is_new = (e.bb == 0);
                e.bb = bb;
                if (is_new || (flags & 4u)) {
                    e.code_id = code_id;
                }
                e.stamp = clock_++;
                if (is_new) {
                    e.flags = flags;
                } else if (flags) {
                    e.flags |= flags;
                }
                if (flags & 1u) {
                    e.period = period;
                    e.dx = dx;
                    e.dy = dy;
                    e.env_l = env_l;
                    e.env_r = env_r;
                    e.env_t = env_t;
                    e.env_b = env_b;
                }
                return;
            }
        }
        const size_t victim = (slots_[base].stamp <= slots_[base + 1].stamp) ? base : (base + 1);
        BbEntry& e = slots_[victim];
        e = BbEntry{bb, code_id, period, dx, dy, env_l, env_r, env_t, env_b, clock_++, flags};
    }

private:
    std::vector<BbEntry> slots_;
    size_t bucket_mask_ = 0;
    uint32_t clock_ = 1;
};

// =============================================================================
// FastSparseGrid48: 48x48 Tile Grid with 8-Gen SIMD Batching (8-cell halo)
// =============================================================================

struct Tile48 {
    int32_t tx = 0;
    int32_t ty = 0;
    uint64_t rows[2][48]{};  // [0]=even gen, [1]=odd gen (bits 0..47)
    int32_t nbr[8]{-1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t pop = 0;
    uint8_t rim_wm = 0;
    bool active = false;
    bool queued = false;
};

struct FastSparseGrid48 {
    std::vector<Tile48> tiles;
    std::vector<int32_t> buckets;
    std::vector<uint64_t> bucket_keys;
    std::vector<uint32_t> active_tiles;
    std::vector<uint32_t> next_active_tiles;

    int start_gen = 0;
    int gen = 0;
    uint64_t soup_idx = 0;
    int64_t live_pop = 0;
    bool has_prev_odd = false;
    bool in_use = false;

    std::array<int64_t, 32> pop_hist{};
    int pop_count = 0;
    int next_check_gen = 160;
    int unconditional_next = 512;

    FastSparseGrid48() {
        buckets.assign(64, -1);
        bucket_keys.assign(64, 0);
    }

    static inline uint64_t pack_key(int32_t tx, int32_t ty) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(tx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(ty));
    }

    inline int total_gen() const { return start_gen + gen; }

    void reset() {
        tiles.clear();
        if (buckets.size() > 2048) {
            buckets.assign(128, -1);
            bucket_keys.assign(128, 0);
        } else {
            std::fill(buckets.begin(), buckets.end(), -1);
        }
        active_tiles.clear();
        next_active_tiles.clear();
        start_gen = 0;
        gen = 0;
        soup_idx = 0;
        live_pop = 0;
        has_prev_odd = false;
        in_use = false;
        pop_count = 0;
        next_check_gen = 160;
        unconditional_next = 512;
    }

    void rehash(size_t new_cap) {
        buckets.assign(new_cap, -1);
        bucket_keys.assign(new_cap, 0);
        const size_t mask = new_cap - 1;
        for (uint32_t i = 0; i < static_cast<uint32_t>(tiles.size()); ++i) {
            const uint64_t k = pack_key(tiles[i].tx, tiles[i].ty);
            size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
            while (buckets[pos] >= 0) pos = (pos + 1) & mask;
            buckets[pos] = static_cast<int32_t>(i);
            bucket_keys[pos] = k;
        }
    }

    inline int32_t find_tile(int32_t tx, int32_t ty) const {
        const uint64_t k = pack_key(tx, ty);
        const size_t mask = buckets.size() - 1;
        size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
        while (true) {
            const int32_t idx = buckets[pos];
            if (idx < 0) return -1;
            if (bucket_keys[pos] == k) return idx;
            pos = (pos + 1) & mask;
        }
    }

    uint32_t get_or_create_tile(int32_t tx, int32_t ty) {
        const int32_t ex = find_tile(tx, ty);
        if (ex >= 0) return static_cast<uint32_t>(ex);

        if ((tiles.size() + 1) * 10 >= buckets.size() * 6) {
            rehash(buckets.size() * 2);
        }

        const uint32_t idx = static_cast<uint32_t>(tiles.size());
        tiles.emplace_back();
        Tile48& t = tiles.back();
        t.tx = tx;
        t.ty = ty;
        for (int d = 0; d < 8; ++d) {
            const int32_t ni = find_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
            t.nbr[d] = ni;
            if (ni >= 0) {
                tiles[static_cast<uint32_t>(ni)].nbr[7 - d] = static_cast<int32_t>(idx);
            }
        }

        const uint64_t k = pack_key(tx, ty);
        const size_t mask = buckets.size() - 1;
        size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
        while (buckets[pos] >= 0) pos = (pos + 1) & mask;
        buckets[pos] = static_cast<int32_t>(idx);
        bucket_keys[pos] = k;
        return idx;
    }

    inline void mark_active(uint32_t idx) {
        Tile48& t = tiles[idx];
        t.active = true;
        if (!t.queued) {
            t.queued = true;
            active_tiles.push_back(idx);
        }
    }

    inline void mark_next_active(uint32_t idx) {
        Tile48& t = tiles[idx];
        t.active = true;
        if (!t.queued) {
            t.queued = true;
            next_active_tiles.push_back(idx);
        }
    }

    void load_64x64(const uint64_t cur_rows[64],
                    const uint64_t* prev_odd_rows,
                    int s_gen,
                    uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (prev_odd_rows != nullptr && s_gen >= 2);
        next_check_gen = std::max(512, s_gen + 48);
        unconditional_next = (s_gen < 512) ? 512 : ((s_gen + 128) & ~127);

        // 64x64 spans (tx, ty) in {0, 1} x {0, 1} of 48x48 tiles.
        auto load_sub = [&](int32_t tx, int32_t ty, int x0, int w_bits, int y0, int h_rows) {
            uint64_t any = 0;
            const uint64_t xmask = (w_bits == 48) ? kMask48 : ((1ULL << w_bits) - 1ULL);
            for (int y = 0; y < h_rows; ++y) {
                any |= ((cur_rows[y0 + y] >> x0) & xmask);
                if (prev_odd_rows) any |= ((prev_odd_rows[y0 + y] >> x0) & xmask);
            }
            if (any == 0) return;

            const uint32_t tid = get_or_create_tile(tx, ty);
            Tile48& t = tiles[tid];
            uint32_t pop = 0;
            for (int y = 0; y < h_rows; ++y) {
                const uint64_t cv = (cur_rows[y0 + y] >> x0) & xmask;
                t.rows[0][y] = cv;
                pop += fast_popcnt64(cv);
                if (prev_odd_rows) {
                    t.rows[1][y] = (prev_odd_rows[y0 + y] >> x0) & xmask;
                }
            }
            t.pop = pop;
            live_pop += static_cast<int64_t>(pop);
            mark_active(tid);
        };

        load_sub(0, 0, 0, 48, 0, 48);
        load_sub(1, 0, 48, 16, 0, 48);
        load_sub(0, 1, 0, 48, 48, 16);
        load_sub(1, 1, 48, 16, 48, 16);

        // Initial 8-cell rim neighbor wake-up
        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint64_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 48; ++y) {
                const uint64_t v = tiles[tid].rows[0][y] | tiles[tid].rows[1][y];
                or_all |= v;
                if (y < 8) or_n |= v;
                if (y >= 40) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0xFFULL) wm |= (1u << 0);
            if (or_n != 0) wm |= (1u << 1);
            if ((or_n >> 40) & 0xFFULL) wm |= (1u << 2);
            if (or_all & 0xFFULL) wm |= (1u << 3);
            if ((or_all >> 40) & 0xFFULL) wm |= (1u << 4);
            if (or_s & 0xFFULL) wm |= (1u << 5);
            if (or_s != 0) wm |= (1u << 6);
            if ((or_s >> 40) & 0xFFULL) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_128x128(const uint64_t cur_rows[256],
                      const uint64_t* prev_odd_rows,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (prev_odd_rows != nullptr && s_gen >= 2);
        next_check_gen = std::max(512, s_gen + 48);
        unconditional_next = (s_gen < 512) ? 512 : ((s_gen + 128) & ~127);

        auto get_x48 = [](const uint64_t* r128, int y, int tx) -> uint64_t {
            const uint64_t lo = r128[2 * y + 0];
            const uint64_t hi = r128[2 * y + 1];
            if (tx == 0) return lo & kMask48;
            if (tx == 1) return ((lo >> 48) & 0xFFFFULL) | ((hi & 0xFFFFFFFFULL) << 16);
            return (hi >> 32) & 0xFFFFFFFFULL;
        };

        for (int32_t ty = 0; ty < 3; ++ty) {
            const int y0 = ty * 48;
            const int h_rows = (ty < 2) ? 48 : 32;
            for (int32_t tx = 0; tx < 3; ++tx) {
                uint64_t any = 0;
                for (int y = 0; y < h_rows; ++y) {
                    any |= get_x48(cur_rows, y0 + y, tx);
                    if (prev_odd_rows) any |= get_x48(prev_odd_rows, y0 + y, tx);
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile48& t = tiles[tid];
                uint32_t pop = 0;
                for (int y = 0; y < h_rows; ++y) {
                    const uint64_t cv = get_x48(cur_rows, y0 + y, tx);
                    t.rows[0][y] = cv;
                    pop += fast_popcnt64(cv);
                    if (prev_odd_rows) {
                        t.rows[1][y] = get_x48(prev_odd_rows, y0 + y, tx);
                    }
                }
                t.pop = pop;
                live_pop += static_cast<int64_t>(pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint64_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 48; ++y) {
                const uint64_t v = tiles[tid].rows[0][y] | tiles[tid].rows[1][y];
                or_all |= v;
                if (y < 8) or_n |= v;
                if (y >= 40) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0xFFULL) wm |= (1u << 0);
            if (or_n != 0) wm |= (1u << 1);
            if ((or_n >> 40) & 0xFFULL) wm |= (1u << 2);
            if (or_all & 0xFFULL) wm |= (1u << 3);
            if ((or_all >> 40) & 0xFFULL) wm |= (1u << 4);
            if (or_s & 0xFFULL) wm |= (1u << 5);
            if (or_s != 0) wm |= (1u << 6);
            if ((or_s >> 40) & 0xFFULL) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_256x256(const uint64_t* compact_cur,
                      const uint64_t* compact_prev,
                      int min_y,
                      int max_y,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (compact_prev != nullptr && s_gen >= 2);
        next_check_gen = std::max(512, s_gen + 48);
        unconditional_next = (s_gen < 512) ? 512 : ((s_gen + 128) & ~127);

        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(255, max_y);
        if (y_lo > y_hi) return;

        auto get_x48_row = [](const uint64_t* r4, int tx) -> uint64_t {
            switch (tx) {
                case 0: return r4[0] & kMask48;
                case 1: return ((r4[0] >> 48) & 0xFFFFULL) | ((r4[1] & 0xFFFFFFFFULL) << 16);
                case 2: return ((r4[1] >> 32) & 0xFFFFFFFFULL) | ((r4[2] & 0xFFFFULL) << 32);
                case 3: return (r4[2] >> 16) & kMask48;
                case 4: return r4[3] & kMask48;
                default: return (r4[3] >> 48) & 0xFFFFULL;
            }
        };

        const int ty_lo = y_lo / 48;
        const int ty_hi = y_hi / 48;
        for (int32_t ty = ty_lo; ty <= ty_hi; ++ty) {
            const int y0 = ty * 48;
            const int h_rows = (ty < 5) ? 48 : 16;
            const int ly0 = std::max(0, y_lo - y0);
            const int ly1 = std::min(h_rows - 1, y_hi - y0);
            if (ly0 > ly1) continue;
            for (int32_t tx = 0; tx < 6; ++tx) {
                uint64_t any = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 4;
                    any |= get_x48_row(compact_cur + off, tx);
                    if (compact_prev) any |= get_x48_row(compact_prev + off, tx);
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile48& t = tiles[tid];
                uint32_t pop = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 4;
                    const uint64_t cv = get_x48_row(compact_cur + off, tx);
                    t.rows[0][ly] = cv;
                    pop += fast_popcnt64(cv);
                    if (compact_prev) {
                        t.rows[1][ly] = get_x48_row(compact_prev + off, tx);
                    }
                }
                t.pop = pop;
                live_pop += static_cast<int64_t>(pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint64_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 48; ++y) {
                const uint64_t v = tiles[tid].rows[0][y] | tiles[tid].rows[1][y];
                or_all |= v;
                if (y < 8) or_n |= v;
                if (y >= 40) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0xFFULL) wm |= (1u << 0);
            if (or_n != 0) wm |= (1u << 1);
            if ((or_n >> 40) & 0xFFULL) wm |= (1u << 2);
            if (or_all & 0xFFULL) wm |= (1u << 3);
            if ((or_all >> 40) & 0xFFULL) wm |= (1u << 4);
            if (or_s & 0xFFULL) wm |= (1u << 5);
            if (or_s != 0) wm |= (1u << 6);
            if ((or_s >> 40) & 0xFFULL) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_512x512(const uint64_t* compact_cur,
                      const uint64_t* compact_prev,
                      int min_y,
                      int max_y,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (compact_prev != nullptr && s_gen >= 2);
        next_check_gen = std::max(512, s_gen + 48);
        unconditional_next = (s_gen < 512) ? 512 : ((s_gen + 128) & ~127);

        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(511, max_y);
        if (y_lo > y_hi) return;

        auto get_x48_row = [](const uint64_t* r8, int tx) -> uint64_t {
            if (tx == 10) return (r8[7] >> 32) & 0xFFFFFFFFULL;
            const int bit0 = tx * 48;
            const int w = bit0 >> 6;
            const int bo = bit0 & 63;
            if (bo <= 16) return (r8[w] >> bo) & kMask48;
            return ((r8[w] >> bo) | (r8[w + 1] << (64 - bo))) & kMask48;
        };

        const int ty_lo = y_lo / 48;
        const int ty_hi = y_hi / 48;
        for (int32_t ty = ty_lo; ty <= ty_hi; ++ty) {
            const int y0 = ty * 48;
            const int h_rows = (ty < 10) ? 48 : 32;
            const int ly0 = std::max(0, y_lo - y0);
            const int ly1 = std::min(h_rows - 1, y_hi - y0);
            if (ly0 > ly1) continue;
            for (int32_t tx = 0; tx < 11; ++tx) {
                uint64_t any = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 8;
                    any |= get_x48_row(compact_cur + off, tx);
                    if (compact_prev) any |= get_x48_row(compact_prev + off, tx);
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile48& t = tiles[tid];
                uint32_t pop = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 8;
                    const uint64_t cv = get_x48_row(compact_cur + off, tx);
                    t.rows[0][ly] = cv;
                    pop += fast_popcnt64(cv);
                    if (compact_prev) {
                        t.rows[1][ly] = get_x48_row(compact_prev + off, tx);
                    }
                }
                t.pop = pop;
                live_pop += static_cast<int64_t>(pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint64_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 48; ++y) {
                const uint64_t v = tiles[tid].rows[0][y] | tiles[tid].rows[1][y];
                or_all |= v;
                if (y < 8) or_n |= v;
                if (y >= 40) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0xFFULL) wm |= (1u << 0);
            if (or_n != 0) wm |= (1u << 1);
            if ((or_n >> 40) & 0xFFULL) wm |= (1u << 2);
            if (or_all & 0xFFULL) wm |= (1u << 3);
            if ((or_all >> 40) & 0xFFULL) wm |= (1u << 4);
            if (or_s & 0xFFULL) wm |= (1u << 5);
            if (or_s != 0) wm |= (1u << 6);
            if ((or_s >> 40) & 0xFFULL) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    bool bounding_box(int64_t& min_x, int64_t& min_y, int64_t& max_x, int64_t& max_y) const {
        bool any = false;
        int64_t x0 = std::numeric_limits<int64_t>::max();
        int64_t y0 = std::numeric_limits<int64_t>::max();
        int64_t x1 = std::numeric_limits<int64_t>::min();
        int64_t y1 = std::numeric_limits<int64_t>::min();

        for (const Tile48& t : tiles) {
            if (t.pop == 0) continue;
            uint64_t or_all = 0;
            int first_y = 48, last_y = -1;
            for (int y = 0; y < 48; ++y) {
                const uint64_t r = t.rows[0][y];
                if (r != 0) {
                    or_all |= r;
                    if (first_y == 48) first_y = y;
                    last_y = y;
                }
            }
            if (or_all == 0) continue;
            any = true;
            const int64_t bx = static_cast<int64_t>(t.tx) * 48;
            const int64_t by = static_cast<int64_t>(t.ty) * 48;
            x0 = std::min(x0, bx + ctz64(or_all));
            x1 = std::max(x1, bx + (63 - clz64(or_all)));
            y0 = std::min(y0, by + first_y);
            y1 = std::max(y1, by + last_y);
        }
        if (!any) return false;
        min_x = x0;
        min_y = y0;
        max_x = x1;
        max_y = y1;
        return true;
    }

    inline bool is_pop_periodic() const {
        if (pop_count >= 4) {
            // 4 * 8 = 32 gens constant (still-lifes, p2, p4 gliders/LWSS)
            const int64_t p_last = pop_hist[(pop_count - 1) & 31];
            bool same = true;
            for (int k = 2; k <= 4; ++k) {
                if (pop_hist[(pop_count - k) & 31] != p_last) {
                    same = false;
                    break;
                }
            }
            if (same) return true;
        }
        if (pop_count >= 14) {
            for (int pb = 2; pb <= 8; ++pb) {
                bool ok = true;
                for (int k = 1; k <= 6; ++k) {
                    if (pop_hist[(pop_count - k) & 31] != pop_hist[(pop_count - k - pb) & 31]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return true;
            }
        }
        if (pop_count >= 21) {
            bool ok15 = true;
            for (int k = 1; k <= 6; ++k) {
                if (pop_hist[(pop_count - k) & 31] != pop_hist[(pop_count - k - 15) & 31]) {
                    ok15 = false;
                    break;
                }
            }
            if (ok15) return true;
        }
        return false;
    }
};

// =============================================================================
// L1d-Resident 8-Step SIMD Batch Evaluator for 8 x Tile48
// =============================================================================

struct Tile48BatchOut {
    alignas(64) uint64_t v8[48 * 8]{};
    alignas(64) uint64_t v7[48 * 8]{};
    uint64_t diff_all[8]{};
    uint64_t diff_n[8]{};
    uint64_t diff_s[8]{};
    uint64_t v8_all[8]{};
    uint64_t v8_n[8]{};
    uint64_t v8_s[8]{};
    uint32_t new_pop[8]{};
};

#if defined(__GNUC__) || defined(__clang__)
void b3s23_eval_tile48_8gen_avx512(const uint64_t* __restrict in_c,
                                   const uint64_t* __restrict in_r1,
                                   const uint8_t* __restrict has_r1,
                                   int count,
                                   Tile48BatchOut& out);
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq,popcnt")))
void eval_tile48_8gen_avx512(const CompiledRule& compiled,
                             const uint64_t* __restrict in_c,
                             const uint64_t* __restrict in_r1,
                             const uint8_t* __restrict has_r1,
                             int count,
                             Tile48BatchOut& out) {
    alignas(64) uint64_t buf_a[64 * 8];
    alignas(64) uint64_t buf_b[64 * 8];
    alignas(64) uint64_t diff_e[48 * 8]{};
    alignas(64) uint64_t diff_o[48 * 8]{};

    const __m512i mask48 = _mm512_set1_epi64(static_cast<long long>(kMask48));

    // Step 1: in_c -> buf_a (g+1)
    compiled.step_8x64_avx512(in_c, buf_a);
    // Step 2: buf_a -> buf_b (g+2)
    compiled.step_8x64_avx512(buf_a, buf_b);

    for (int y = 0; y < 48; ++y) {
        const __m512i r0 = _mm512_and_si512(_mm512_srli_epi64(_mm512_loadu_si512(in_c + (8 + y) * 8), 8), mask48);
        const __m512i r1 = _mm512_loadu_si512(in_r1 + y * 8);
        const __m512i v1 = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_a + (8 + y) * 8), 8), mask48);
        const __m512i v2 = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_b + (8 + y) * 8), 8), mask48);
        _mm512_store_si512(diff_o + y * 8, _mm512_xor_si512(v1, r1));
        _mm512_store_si512(diff_e + y * 8, _mm512_xor_si512(v2, r0));
    }

    // Steps 3..8
    for (int pair = 0; pair < 3; ++pair) {
        compiled.step_8x64_avx512(buf_b, buf_a);
        compiled.step_8x64_avx512(buf_a, buf_b);
        for (int y = 0; y < 48; ++y) {
            const __m512i r0 = _mm512_and_si512(_mm512_srli_epi64(_mm512_loadu_si512(in_c + (8 + y) * 8), 8), mask48);
            const __m512i r1 = _mm512_loadu_si512(in_r1 + y * 8);
            const __m512i vo = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_a + (8 + y) * 8), 8), mask48);
            const __m512i ve = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_b + (8 + y) * 8), 8), mask48);
            const __m512i do_cur = _mm512_load_si512(diff_o + y * 8);
            const __m512i de_cur = _mm512_load_si512(diff_e + y * 8);
            _mm512_store_si512(diff_o + y * 8, _mm512_ternarylogic_epi64(do_cur, vo, r1, 0xF6));
            _mm512_store_si512(diff_e + y * 8, _mm512_ternarylogic_epi64(de_cur, ve, r0, 0xF6));
        }
    }

    __m512i acc_n = _mm512_setzero_si512();
    __m512i acc_s = _mm512_setzero_si512();
    __m512i acc_all = _mm512_setzero_si512();
    __m512i acc_v8n = _mm512_setzero_si512();
    __m512i acc_v8s = _mm512_setzero_si512();
    __m512i acc_v8all = _mm512_setzero_si512();
    __m512i acc_pop = _mm512_setzero_si512();

    for (int y = 0; y < 48; ++y) {
        const __m512i v7 = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_a + (8 + y) * 8), 8), mask48);
        const __m512i v8 = _mm512_and_si512(_mm512_srli_epi64(_mm512_load_si512(buf_b + (8 + y) * 8), 8), mask48);
        _mm512_store_si512(out.v7 + y * 8, v7);
        _mm512_store_si512(out.v8 + y * 8, v8);

        acc_pop = _mm512_add_epi64(acc_pop, _mm512_popcnt_epi64(v8));
        const __m512i d = _mm512_or_si512(_mm512_load_si512(diff_e + y * 8), _mm512_load_si512(diff_o + y * 8));
        const __m512i v78 = _mm512_or_si512(v7, v8);
        acc_all = _mm512_or_si512(acc_all, d);
        acc_v8all = _mm512_or_si512(acc_v8all, v78);
        if (y < 8) {
            acc_n = _mm512_or_si512(acc_n, d);
            acc_v8n = _mm512_or_si512(acc_v8n, v78);
        }
        if (y >= 40) {
            acc_s = _mm512_or_si512(acc_s, d);
            acc_v8s = _mm512_or_si512(acc_v8s, v78);
        }
    }

    _mm512_storeu_si512(out.diff_all, acc_all);
    _mm512_storeu_si512(out.diff_n, acc_n);
    _mm512_storeu_si512(out.diff_s, acc_s);
    _mm512_storeu_si512(out.v8_all, acc_v8all);
    _mm512_storeu_si512(out.v8_n, acc_v8n);
    _mm512_storeu_si512(out.v8_s, acc_v8s);
    alignas(64) uint64_t pops[8];
    _mm512_store_si512(pops, acc_pop);
    for (int l = 0; l < count; ++l) {
        out.new_pop[l] = static_cast<uint32_t>(pops[l]);
        if (!has_r1[l]) out.diff_all[l] |= 1ULL;
    }
}
#endif

template <int NLanes>
void eval_tile48_8gen_generic(const CompiledRule& compiled,
                              const CpuFeatures& cpu,
                              bool is_b3s23,
                              const uint64_t* in_c,
                              const uint64_t* in_r1,
                              const uint8_t* has_r1,
                              int count,
                              Tile48BatchOut& out) {
#if defined(__GNUC__) || defined(__clang__)
    if constexpr (NLanes == 8) {
        if (!is_b3s23 && cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl &&
            detail::center_orbit_toggle(compiled.orbit_table())) {
            static const bool optin=[](){const char* e=std::getenv("GOLX_EXPERIMENTAL_OR48");return e && *e=='1';}();
            if(optin){detail::center_orbit_tile48(in_c,in_r1,has_r1,count,out);return;}
        }
        if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl && cpu.avx512vpopcntdq) {
            if (is_b3s23) {
                b3s23_eval_tile48_8gen_avx512(in_c, in_r1, has_r1, count, out);
            } else {
                eval_tile48_8gen_avx512(compiled, in_c, in_r1, has_r1, count, out);
            }
            return;
        }
    }
#else
    (void)cpu;
    (void)is_b3s23;
#endif
    alignas(64) uint64_t buf_a[64 * NLanes];
    alignas(64) uint64_t buf_b[64 * NLanes];
    alignas(64) uint64_t diff_e[48 * NLanes]{};
    alignas(64) uint64_t diff_o[48 * NLanes]{};

    auto step_fn = [&](const uint64_t* src, uint64_t* dst) {
        if constexpr (NLanes == 8) compiled.step_8x64_avx512(src, dst);
        else if constexpr (NLanes == 4) compiled.step_4x64_avx2(src, dst);
        else compiled.step_64x64(src, dst);
    };

    for (int pair = 0; pair < 4; ++pair) {
        step_fn(pair == 0 ? in_c : buf_b, buf_a);
        step_fn(buf_a, buf_b);
        for (int y = 0; y < 48; ++y) {
            for (int l = 0; l < count; ++l) {
                const uint64_t r0 = (in_c[(8 + y) * NLanes + l] >> 8) & kMask48;
                const uint64_t r1 = in_r1[y * NLanes + l];
                const uint64_t vo = (buf_a[(8 + y) * NLanes + l] >> 8) & kMask48;
                const uint64_t ve = (buf_b[(8 + y) * NLanes + l] >> 8) & kMask48;
                diff_o[y * NLanes + l] |= (vo ^ r1);
                diff_e[y * NLanes + l] |= (ve ^ r0);
            }
        }
    }

    for (int l = 0; l < count; ++l) {
        out.diff_all[l] = 0;
        out.diff_n[l] = 0;
        out.diff_s[l] = 0;
        out.v8_all[l] = 0;
        out.v8_n[l] = 0;
        out.v8_s[l] = 0;
        out.new_pop[l] = 0;
    }
    for (int y = 0; y < 48; ++y) {
        for (int l = 0; l < count; ++l) {
            const uint64_t v7 = (buf_a[(8 + y) * NLanes + l] >> 8) & kMask48;
            const uint64_t v8 = (buf_b[(8 + y) * NLanes + l] >> 8) & kMask48;
            out.v7[y * 8 + l] = v7;
            out.v8[y * 8 + l] = v8;
            out.new_pop[l] += fast_popcnt64(v8);
            const uint64_t d = diff_e[y * NLanes + l] | diff_o[y * NLanes + l];
            const uint64_t v78 = v7 | v8;
            out.diff_all[l] |= d;
            out.v8_all[l] |= v78;
            if (y < 8) {
                out.diff_n[l] |= d;
                out.v8_n[l] |= v78;
            }
            if (y >= 40) {
                out.diff_s[l] |= d;
                out.v8_s[l] |= v78;
            }
        }
    }
    for (int l = 0; l < count; ++l) {
        if (!has_r1[l]) out.diff_all[l] |= 1ULL;
    }
}

// =============================================================================
// B3/S23 Streaming AVX-512 Stage A (8 x 64x64) & Tile16 Engine (16 x 16x16)
// =============================================================================

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
inline __m512i fa_sum_512(__m512i a, __m512i b, __m512i c) {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
inline __m512i fa_carry_512(__m512i a, __m512i b, __m512i c) {
    return _mm512_ternarylogic_epi64(a, b, c, 0xE8);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
inline __m512i b3s23_eval_512(__m512i c, __m512i hsn, __m512i hsc, __m512i hss,
                              __m512i hcn, __m512i hcc, __m512i hcs) {
    const __m512i b0  = fa_sum_512(hsn, hsc, hss);
    const __m512i c1a = fa_carry_512(hsn, hsc, hss);
    const __m512i s12 = fa_sum_512(hcn, hcc, hcs);
    const __m512i c12 = fa_carry_512(hcn, hcc, hcs);
    const __m512i eq1 = _mm512_ternarylogic_epi64(c12, s12, c1a, 0x06);
    const __m512i eq2 = _mm512_ternarylogic_epi64(c12, s12, c1a, 0x18);
    return _mm512_ternarylogic_epi64(b0, eq1, _mm512_and_si512(eq2, c), 0xCA);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
void b3s23_step_8x64_avx512(const uint64_t* __restrict src, uint64_t* __restrict dst) {
    __m512i hsp = _mm512_setzero_si512();
    __m512i hcp = _mm512_setzero_si512();
    __m512i cc  = _mm512_load_si512(src);
    __m512i hsc = fa_sum_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));
    __m512i hcc = fa_carry_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));
    for (int y = 0; y < 63; ++y) {
        const __m512i cn  = _mm512_load_si512(src + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        _mm512_store_si512(dst + y * 8, b3s23_eval_512(cc, hsp, hsc, hsn, hcp, hcc, hcn));
        cc = cn;
        hsp = hsc; hcp = hcc;
        hsc = hsn; hcc = hcn;
    }
    const __m512i zero = _mm512_setzero_si512();
    _mm512_store_si512(dst + 63 * 8, b3s23_eval_512(cc, hsp, hsc, zero, hcp, hcc, zero));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
void check_8x64_avx512(const uint64_t* __restrict cur,
                              const uint64_t* __restrict p1,
                              const uint64_t* __restrict p2,
                              uint8_t& out_diff_nz,
                              uint8_t& out_border) {
    __m512i diff_v = _mm512_setzero_si512();
    __m512i col_v = _mm512_setzero_si512();
    __m512i rb_v = _mm512_setzero_si512();

    for (int y = 0; y < 2; ++y) {
        const __m512i cv = _mm512_load_si512(cur + y * 8);
        const __m512i p1v = _mm512_load_si512(p1 + y * 8);
        const __m512i p2v = _mm512_load_si512(p2 + y * 8);
        diff_v = _mm512_ternarylogic_epi64(diff_v, cv, p2v, 0xF6);
        const __m512i both = _mm512_or_si512(cv, p1v);
        col_v = _mm512_or_si512(col_v, both);
        rb_v = _mm512_or_si512(rb_v, both);
    }
    for (int y = 2; y < 62; ++y) {
        const __m512i cv = _mm512_load_si512(cur + y * 8);
        const __m512i p1v = _mm512_load_si512(p1 + y * 8);
        const __m512i p2v = _mm512_load_si512(p2 + y * 8);
        diff_v = _mm512_ternarylogic_epi64(diff_v, cv, p2v, 0xF6);
        col_v = _mm512_ternarylogic_epi64(col_v, cv, p1v, 0xFE);
    }
    for (int y = 62; y < 64; ++y) {
        const __m512i cv = _mm512_load_si512(cur + y * 8);
        const __m512i p1v = _mm512_load_si512(p1 + y * 8);
        const __m512i p2v = _mm512_load_si512(p2 + y * 8);
        diff_v = _mm512_ternarylogic_epi64(diff_v, cv, p2v, 0xF6);
        const __m512i both = _mm512_or_si512(cv, p1v);
        col_v = _mm512_or_si512(col_v, both);
        rb_v = _mm512_or_si512(rb_v, both);
    }
    const __m512i cborder = _mm512_set1_epi64(static_cast<long long>(0xC000000000000003ULL));
    out_diff_nz = static_cast<uint8_t>(_mm512_test_epi64_mask(diff_v, diff_v));
    out_border = static_cast<uint8_t>(_mm512_test_epi64_mask(rb_v, rb_v) |
                                      _mm512_test_epi64_mask(col_v, cborder));
}

template <bool SrcUnaligned, bool InitDiff, bool RefIsInC>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
inline void b3s23_step_8x64_diff_avx512(const uint64_t* __restrict src,
                                        uint64_t* __restrict dst,
                                        const uint64_t* __restrict ref,
                                        uint64_t* __restrict diff) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask48 = _mm512_set1_epi64(static_cast<long long>(kMask48));
    __m512i hsp = zero;
    __m512i hcp = zero;
    __m512i cc  = SrcUnaligned ? _mm512_loadu_si512(src) : _mm512_load_si512(src);
    __m512i hsc = fa_sum_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));
    __m512i hcc = fa_carry_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));

    for (int y = 0; y < 8; ++y) {
        const __m512i cn  = SrcUnaligned ? _mm512_loadu_si512(src + (y + 1) * 8) : _mm512_load_si512(src + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        _mm512_store_si512(dst + y * 8, b3s23_eval_512(cc, hsp, hsc, hsn, hcp, hcc, hcn));
        cc = cn; hsp = hsc; hcp = hcc; hsc = hsn; hcc = hcn;
    }
    for (int y = 8; y < 56; ++y) {
        const __m512i cn  = SrcUnaligned ? _mm512_loadu_si512(src + (y + 1) * 8) : _mm512_load_si512(src + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i ov  = b3s23_eval_512(cc, hsp, hsc, hsn, hcp, hcc, hcn);
        _mm512_store_si512(dst + y * 8, ov);
        const int ry = y - 8;
        const __m512i vm = _mm512_and_si512(_mm512_srli_epi64(ov, 8), mask48);
        const __m512i rv = RefIsInC
            ? _mm512_and_si512(_mm512_srli_epi64(_mm512_loadu_si512(ref + y * 8), 8), mask48)
            : _mm512_loadu_si512(ref + ry * 8);
        if constexpr (InitDiff) {
            _mm512_store_si512(diff + ry * 8, _mm512_xor_si512(vm, rv));
        } else {
            const __m512i dc = _mm512_load_si512(diff + ry * 8);
            _mm512_store_si512(diff + ry * 8, _mm512_ternarylogic_epi64(dc, vm, rv, 0xF6));
        }
        cc = cn; hsp = hsc; hcp = hcc; hsc = hsn; hcc = hcn;
    }
    for (int y = 56; y < 63; ++y) {
        const __m512i cn  = SrcUnaligned ? _mm512_loadu_si512(src + (y + 1) * 8) : _mm512_load_si512(src + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        _mm512_store_si512(dst + y * 8, b3s23_eval_512(cc, hsp, hsc, hsn, hcp, hcc, hcn));
        cc = cn; hsp = hsc; hcp = hcc; hsc = hsn; hcc = hcn;
    }
    _mm512_store_si512(dst + 63 * 8, b3s23_eval_512(cc, hsp, hsc, zero, hcp, hcc, zero));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")))
void b3s23_eval_tile48_8gen_avx512(const uint64_t* __restrict in_c,
                                   const uint64_t* __restrict in_r1,
                                   const uint8_t* __restrict has_r1,
                                   int count,
                                   Tile48BatchOut& out) {
    alignas(64) uint64_t buf_a[64 * 8];
    alignas(64) uint64_t buf_b[64 * 8];
    alignas(64) uint64_t diff_e[48 * 8];
    alignas(64) uint64_t diff_o[48 * 8];

    b3s23_step_8x64_diff_avx512<true,  true,  false>(in_c,  buf_a, in_r1, diff_o); // g+1
    b3s23_step_8x64_diff_avx512<false, true,  true >(buf_a, buf_b, in_c,  diff_e); // g+2
    b3s23_step_8x64_diff_avx512<false, false, false>(buf_b, buf_a, in_r1, diff_o); // g+3
    b3s23_step_8x64_diff_avx512<false, false, true >(buf_a, buf_b, in_c,  diff_e); // g+4
    b3s23_step_8x64_diff_avx512<false, false, false>(buf_b, buf_a, in_r1, diff_o); // g+5
    b3s23_step_8x64_diff_avx512<false, false, true >(buf_a, buf_b, in_c,  diff_e); // g+6
    b3s23_step_8x64_diff_avx512<false, false, false>(buf_b, buf_a, in_r1, diff_o); // g+7

    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask48 = _mm512_set1_epi64(static_cast<long long>(kMask48));
    __m512i hsp = zero;
    __m512i hcp = zero;
    __m512i cc  = _mm512_load_si512(buf_a);
    __m512i hsc = fa_sum_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));
    __m512i hcc = fa_carry_512(_mm512_slli_epi64(cc, 1), cc, _mm512_srli_epi64(cc, 1));

    for (int y = 0; y < 8; ++y) {
        const __m512i cn  = _mm512_load_si512(buf_a + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        cc = cn; hsp = hsc; hcp = hcc; hsc = hsn; hcc = hcn;
    }

    __m512i acc_n = zero, acc_s = zero, acc_all = zero;
    __m512i acc_v8n = zero, acc_v8s = zero, acc_v8all = zero;
    __m512i acc_pop = zero;

    for (int ry = 0; ry < 48; ++ry) {
        const int y = 8 + ry;
        const __m512i cn  = _mm512_load_si512(buf_a + (y + 1) * 8);
        const __m512i hsn = fa_sum_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i hcn = fa_carry_512(_mm512_slli_epi64(cn, 1), cn, _mm512_srli_epi64(cn, 1));
        const __m512i v8_raw = b3s23_eval_512(cc, hsp, hsc, hsn, hcp, hcc, hcn);
        const __m512i v8 = _mm512_and_si512(_mm512_srli_epi64(v8_raw, 8), mask48);
        const __m512i v7 = _mm512_and_si512(_mm512_srli_epi64(cc, 8), mask48);
        _mm512_store_si512(out.v8 + ry * 8, v8);
        _mm512_store_si512(out.v7 + ry * 8, v7);

        const __m512i r0 = _mm512_and_si512(_mm512_srli_epi64(_mm512_loadu_si512(in_c + y * 8), 8), mask48);
        const __m512i de = _mm512_ternarylogic_epi64(_mm512_load_si512(diff_e + ry * 8), v8, r0, 0xF6);
        const __m512i d  = _mm512_or_si512(de, _mm512_load_si512(diff_o + ry * 8));
        const __m512i v78 = _mm512_or_si512(v7, v8);

        acc_pop = _mm512_add_epi64(acc_pop, _mm512_popcnt_epi64(v8));
        acc_all = _mm512_or_si512(acc_all, d);
        acc_v8all = _mm512_or_si512(acc_v8all, v78);
        if (ry < 8) {
            acc_n = _mm512_or_si512(acc_n, d);
            acc_v8n = _mm512_or_si512(acc_v8n, v78);
        }
        if (ry >= 40) {
            acc_s = _mm512_or_si512(acc_s, d);
            acc_v8s = _mm512_or_si512(acc_v8s, v78);
        }

        cc = cn; hsp = hsc; hcp = hcc; hsc = hsn; hcc = hcn;
    }

    _mm512_storeu_si512(out.diff_all, acc_all);
    _mm512_storeu_si512(out.diff_n, acc_n);
    _mm512_storeu_si512(out.diff_s, acc_s);
    _mm512_storeu_si512(out.v8_all, acc_v8all);
    _mm512_storeu_si512(out.v8_n, acc_v8n);
    _mm512_storeu_si512(out.v8_s, acc_v8s);
    alignas(64) uint64_t pops[8];
    _mm512_store_si512(pops, acc_pop);
    for (int l = 0; l < count; ++l) {
        out.new_pop[l] = static_cast<uint32_t>(pops[l]);
        if (!has_r1[l]) out.diff_all[l] |= 1ULL;
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline void b3s23_step32_tb(__m512i& t, __m512i& b, __m512i zero) {
    const __m512i t_up = _mm512_alignr_epi32(t, zero, 15);
    const __m512i t_dn = _mm512_alignr_epi32(b, t, 1);
    const __m512i b_up = _mm512_alignr_epi32(b, t, 15);
    const __m512i b_dn = _mm512_alignr_epi32(zero, b, 1);

    const __m512i vs_t = fa_sum_512(t_up, t, t_dn);
    const __m512i vc_t = fa_carry_512(t_up, t, t_dn);
    const __m512i vs_b = fa_sum_512(b_up, b, b_dn);
    const __m512i vc_b = fa_carry_512(b_up, b, b_dn);

    t = b3s23_eval_512(t,
        _mm512_slli_epi32(vs_t, 1), vs_t, _mm512_srli_epi32(vs_t, 1),
        _mm512_slli_epi32(vc_t, 1), vc_t, _mm512_srli_epi32(vc_t, 1));
    b = b3s23_eval_512(b,
        _mm512_slli_epi32(vs_b, 1), vs_b, _mm512_srli_epi32(vs_b, 1),
        _mm512_slli_epi32(vc_b, 1), vc_b, _mm512_srli_epi32(vc_b, 1));
}
#endif

struct alignas(64) Tile24 {
    uint32_t row[32]{}; // gen g: rows [4..27] core bits [4..27], halo rows/cols cached in-place
    uint32_t r1[32]{};  // gen g-1, rows [4..27] core bits [4..27]
    int32_t tx = 0;
    int32_t ty = 0;
    int32_t nbr[8]{-1, -1, -1, -1, -1, -1, -1, -1};
    uint16_t pop = 0;
    uint8_t nbr_nz_mask = 0;
    uint8_t dirty_mask = 0xFFu;
    uint8_t rim_wm = 0;
    bool active = false;
    bool queued = false;
    bool r1_nz = false;
};

static constexpr std::array<uint8_t, 256> kDirtyToRim = []() {
    std::array<uint8_t, 256> lut{};
    for (int dm = 0; dm < 256; ++dm) {
        uint8_t r = 0;
        if (dm & 0x01) r |= 0x0Bu; // NW -> NW,N,W
        if (dm & 0x02) r |= 0x07u; // N  -> NW,N,NE
        if (dm & 0x04) r |= 0x16u; // NE -> N,NE,E
        if (dm & 0x08) r |= 0x29u; // W  -> NW,W,SW
        if (dm & 0x10) r |= 0x94u; // E  -> NE,E,SE
        if (dm & 0x20) r |= 0x68u; // SW -> W,SW,S
        if (dm & 0x40) r |= 0xE0u; // S  -> SW,S,SE
        if (dm & 0x80) r |= 0xD0u; // SE -> E,S,SE
        lut[dm] = r;
    }
    return lut;
}();

static inline uint8_t compute_tile24_rim_scalar(const uint32_t row[32], const uint32_t r1[32]) {
    uint32_t or_n = 0, or_s = 0, or_all = 0;
    for (int y = 4; y < 28; ++y) {
        const uint32_t v = (row[y] | r1[y]) & 0x0FFFFFF0U;
        or_all |= v;
        if (y < 8) or_n |= v;
        if (y >= 24) or_s |= v;
    }
    uint8_t wm = 0;
    if (or_n & 0x000000F0U) wm |= (1u << 0);
    if (or_n != 0)          wm |= (1u << 1);
    if (or_n & 0x0F000000U) wm |= (1u << 2);
    if (or_all & 0x000000F0U) wm |= (1u << 3);
    if (or_all & 0x0F000000U) wm |= (1u << 4);
    if (or_s & 0x000000F0U) wm |= (1u << 5);
    if (or_s != 0)          wm |= (1u << 6);
    if (or_s & 0x0F000000U) wm |= (1u << 7);
    return wm;
}

struct PeeledGlider {
    int64_t x0 = 0;
    int64_t y0 = 0;
    int8_t dx = 0;
    int8_t dy = 0;
    int gen_peeled = 0;
    uint16_t m9 = 0;
    uint32_t m25_r1 = 0;
};

// 9-bit normalized 3x3 mask -> 0=not glider, 1=SE(+1,+1), 2=SW(-1,+1), 3=NE(+1,-1), 4=NW(-1,-1)
inline constexpr std::array<uint8_t, 512> make_glider_dir_lut() {
    std::array<uint8_t, 512> lut{};
    lut[0x06bu] = 4; lut[0x08fu] = 4; lut[0x11eu] = 4; lut[0x15au] = 4; // NW (-1,-1)
    lut[0x073u] = 3; lut[0x0a7u] = 3; lut[0x12eu] = 3; lut[0x172u] = 3; // NE (+1,-1)
    lut[0x09du] = 2; lut[0x0e9u] = 2; lut[0x19cu] = 2; lut[0x1cau] = 2; // SW (-1,+1)
    lut[0x0b5u] = 1; lut[0x0f1u] = 1; lut[0x1acu] = 1; lut[0x1e2u] = 1; // SE (+1,+1)
    return lut;
}
inline constexpr auto kGliderDirLut = make_glider_dir_lut();

struct FastSparseGrid24 {
    std::vector<Tile24> tiles;
    std::vector<int32_t> buckets;
    std::vector<uint64_t> bucket_keys;
    std::vector<uint32_t> active_tiles;
    std::vector<uint32_t> next_active_tiles;
    std::vector<PeeledGlider> peeled_gliders;

    int start_gen = 0;
    int gen = 0;
    uint64_t soup_idx = 0;
    int64_t live_pop = 0;
    bool has_prev_odd = false;
    bool in_use = false;
    bool peel_enabled = false;
    bool last_b4 = true;
    bool last_stab_odd = false;
    int next_peel_gen = 192;
    int next_ray_gen = 0;

    std::array<int64_t, 32> pop_hist{};
    int pop_count = 0;
    int next_check_gen = 160;
    int unconditional_next = 4096;

    FastSparseGrid24() {
        buckets.assign(64, -1);
        bucket_keys.assign(64, 0);
    }

    static inline uint64_t pack_key(int32_t tx, int32_t ty) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(tx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(ty));
    }

    inline int total_gen() const { return start_gen + gen; }

    void reset() {
        tiles.clear();
        if (buckets.size() > 2048) {
            buckets.assign(128, -1);
            bucket_keys.assign(128, 0);
        } else {
            std::fill(buckets.begin(), buckets.end(), -1);
        }
        if (tiles.capacity() < 256) tiles.reserve(256);
        active_tiles.clear();
        next_active_tiles.clear();
        peeled_gliders.clear();
        start_gen = 0;
        gen = 0;
        soup_idx = 0;
        live_pop = 0;
        has_prev_odd = false;
        in_use = false;
        peel_enabled = false;
        last_b4 = true;
        last_stab_odd = false;
        next_peel_gen = 192;
        next_ray_gen = 0;
        pop_count = 0;
        next_check_gen = 160;
        unconditional_next = 4096;
    }

    void rehash(size_t new_cap) {
        buckets.assign(new_cap, -1);
        bucket_keys.assign(new_cap, 0);
        const size_t mask = new_cap - 1;
        for (uint32_t i = 0; i < static_cast<uint32_t>(tiles.size()); ++i) {
            const uint64_t k = pack_key(tiles[i].tx, tiles[i].ty);
            size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
            while (buckets[pos] >= 0) pos = (pos + 1) & mask;
            buckets[pos] = static_cast<int32_t>(i);
            bucket_keys[pos] = k;
        }
    }

    inline int32_t find_tile(int32_t tx, int32_t ty) const {
        const uint64_t k = pack_key(tx, ty);
        const size_t mask = buckets.size() - 1;
        size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
        while (true) {
            const int32_t idx = buckets[pos];
            if (idx < 0) return -1;
            if (bucket_keys[pos] == k) return idx;
            pos = (pos + 1) & mask;
        }
    }

    uint32_t get_or_create_tile(int32_t tx, int32_t ty) {
        const int32_t ex = find_tile(tx, ty);
        if (ex >= 0) return static_cast<uint32_t>(ex);

        if ((tiles.size() + 1) * 10 >= buckets.size() * 6) {
            rehash(buckets.size() * 2);
        }

        const uint32_t idx = static_cast<uint32_t>(tiles.size());
        tiles.emplace_back();
        Tile24& t = tiles.back();
        t.tx = tx;
        t.ty = ty;
        for (int d = 0; d < 8; ++d) {
            const int32_t ni = find_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
            t.nbr[d] = ni;
            if (ni >= 0) {
                Tile24& nt = tiles[static_cast<uint32_t>(ni)];
                nt.nbr[7 - d] = static_cast<int32_t>(idx);
                if (nt.pop != 0) t.nbr_nz_mask |= static_cast<uint8_t>(1u << d);
            }
        }

        const uint64_t k = pack_key(tx, ty);
        const size_t mask = buckets.size() - 1;
        size_t pos = static_cast<size_t>(splitmix64(k)) & mask;
        while (buckets[pos] >= 0) pos = (pos + 1) & mask;
        buckets[pos] = static_cast<int32_t>(idx);
        bucket_keys[pos] = k;
        return idx;
    }

    inline void set_tile_pop(uint32_t tid, uint16_t new_pop) {
        Tile24& t = tiles[tid];
        const uint16_t old_pop = t.pop;
        live_pop += static_cast<int64_t>(new_pop) - static_cast<int64_t>(old_pop);
        t.pop = new_pop;
        if ((old_pop == 0) != (new_pop == 0)) {
            const bool is_nz = (new_pop != 0);
            for (int d = 0; d < 8; ++d) {
                const int32_t ni = t.nbr[d];
                if (ni >= 0) {
                    const uint8_t rev = static_cast<uint8_t>(1u << (7 - d));
                    if (is_nz) tiles[static_cast<uint32_t>(ni)].nbr_nz_mask |= rev;
                    else       tiles[static_cast<uint32_t>(ni)].nbr_nz_mask &= static_cast<uint8_t>(~rev);
                }
            }
        }
    }

    inline void mark_active(uint32_t idx) {
        Tile24& t = tiles[idx];
        t.active = true;
        if (!t.queued) {
            t.queued = true;
            active_tiles.push_back(idx);
        }
    }

    inline void mark_next_active(uint32_t idx) {
        Tile24& t = tiles[idx];
        t.active = true;
        if (!t.queued) {
            t.queued = true;
            next_active_tiles.push_back(idx);
        }
    }

    void load_64x64(const uint64_t cur_rows[64],
                    const uint64_t* prev_odd_rows,
                    int s_gen,
                    uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (prev_odd_rows != nullptr && s_gen >= 2);
        peel_enabled = true;
        next_peel_gen = std::max(128, s_gen);
        next_check_gen = std::max(160, s_gen + 24);
        unconditional_next = 4096;
        while (unconditional_next <= s_gen) unconditional_next *= 2;

        for (int32_t ty = 0; ty < 3; ++ty) {
            const int y0 = ty * 24;
            const int h_rows = (ty < 2) ? 24 : 16;
            for (int32_t tx = 0; tx < 3; ++tx) {
                const int x0 = tx * 24;
                const uint64_t xmask = (tx < 2) ? 0xFFFFFFULL : 0xFFFFULL;
                uint32_t any = 0;
                for (int y = 0; y < h_rows; ++y) {
                    any |= static_cast<uint32_t>((cur_rows[y0 + y] >> x0) & xmask);
                    if (prev_odd_rows) {
                        any |= static_cast<uint32_t>((prev_odd_rows[y0 + y] >> x0) & xmask);
                    }
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile24& t = tiles[tid];
                uint16_t pop = 0;
                uint32_t any_p = 0;
                for (int y = 0; y < h_rows; ++y) {
                    const uint32_t cv = static_cast<uint32_t>((cur_rows[y0 + y] >> x0) & xmask);
                    t.row[4 + y] = (cv << 4);
                    pop += static_cast<uint16_t>(fast_popcnt64(cv));
                    if (prev_odd_rows) {
                        const uint32_t pv = static_cast<uint32_t>((prev_odd_rows[y0 + y] >> x0) & xmask);
                        t.r1[4 + y] = (pv << 4);
                        any_p |= pv;
                    }
                }
                t.dirty_mask = 0xFFu;
                t.r1_nz = (any_p != 0);
                set_tile_pop(tid, pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint32_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 24; ++y) {
                const uint32_t v = tiles[tid].row[4 + y] | tiles[tid].r1[4 + y];
                or_all |= v;
                if (y < 4) or_n |= v;
                if (y >= 20) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0x000000F0U) wm |= (1u << 0);
            if (or_n != 0)          wm |= (1u << 1);
            if (or_n & 0x0F000000U) wm |= (1u << 2);
            if (or_all & 0x000000F0U) wm |= (1u << 3);
            if (or_all & 0x0F000000U) wm |= (1u << 4);
            if (or_s & 0x000000F0U) wm |= (1u << 5);
            if (or_s != 0)          wm |= (1u << 6);
            if (or_s & 0x0F000000U) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_128x128(const uint64_t cur_rows[256],
                      const uint64_t* prev_odd_rows,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (prev_odd_rows != nullptr && s_gen >= 2);
        peel_enabled = true;
        next_peel_gen = std::max(128, s_gen);
        next_check_gen = std::max(160, s_gen + 24);
        unconditional_next = 4096;
        while (unconditional_next <= s_gen) unconditional_next *= 2;

        auto get_x24 = [](const uint64_t* r128, int y, int tx) -> uint32_t {
            const uint64_t lo = r128[2 * y + 0];
            const uint64_t hi = r128[2 * y + 1];
            switch (tx) {
                case 0: return static_cast<uint32_t>(lo & 0xFFFFFFULL);
                case 1: return static_cast<uint32_t>((lo >> 24) & 0xFFFFFFULL);
                case 2: return static_cast<uint32_t>(((lo >> 48) & 0xFFFFULL) | ((hi & 0xFFULL) << 16));
                case 3: return static_cast<uint32_t>((hi >> 8) & 0xFFFFFFULL);
                case 4: return static_cast<uint32_t>((hi >> 32) & 0xFFFFFFULL);
                default: return static_cast<uint32_t>((hi >> 56) & 0xFFULL);
            }
        };

        for (int32_t ty = 0; ty < 6; ++ty) {
            const int y0 = ty * 24;
            const int h_rows = (ty < 5) ? 24 : 8;
            for (int32_t tx = 0; tx < 6; ++tx) {
                uint32_t any = 0;
                for (int y = 0; y < h_rows; ++y) {
                    any |= get_x24(cur_rows, y0 + y, tx);
                    if (prev_odd_rows) {
                        any |= get_x24(prev_odd_rows, y0 + y, tx);
                    }
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile24& t = tiles[tid];
                uint16_t pop = 0;
                uint32_t any_p = 0;
                for (int y = 0; y < h_rows; ++y) {
                    const uint32_t cv = get_x24(cur_rows, y0 + y, tx);
                    t.row[4 + y] = (cv << 4);
                    pop += static_cast<uint16_t>(fast_popcnt64(cv));
                    if (prev_odd_rows) {
                        const uint32_t pv = get_x24(prev_odd_rows, y0 + y, tx);
                        t.r1[4 + y] = (pv << 4);
                        any_p |= pv;
                    }
                }
                t.dirty_mask = 0xFFu;
                t.r1_nz = (any_p != 0);
                set_tile_pop(tid, pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint32_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 24; ++y) {
                const uint32_t v = tiles[tid].row[4 + y] | tiles[tid].r1[4 + y];
                or_all |= v;
                if (y < 4) or_n |= v;
                if (y >= 20) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0x000000F0U) wm |= (1u << 0);
            if (or_n != 0)          wm |= (1u << 1);
            if (or_n & 0x0F000000U) wm |= (1u << 2);
            if (or_all & 0x000000F0U) wm |= (1u << 3);
            if (or_all & 0x0F000000U) wm |= (1u << 4);
            if (or_s & 0x000000F0U) wm |= (1u << 5);
            if (or_s != 0)          wm |= (1u << 6);
            if (or_s & 0x0F000000U) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_256x256(const uint64_t* compact_cur,
                      const uint64_t* compact_prev,
                      int min_y,
                      int max_y,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (compact_prev != nullptr && s_gen >= 2);
        peel_enabled = true;
        next_peel_gen = std::max(128, s_gen);
        next_check_gen = std::max(160, s_gen + 24);
        unconditional_next = 4096;
        while (unconditional_next <= s_gen) unconditional_next *= 2;

        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(255, max_y);
        if (y_lo > y_hi) return;

        auto get_x24_row = [](const uint64_t* r4, int tx) -> uint32_t {
            const int bit0 = tx * 24;
            if (tx == 10) return static_cast<uint32_t>((r4[3] >> 48) & 0xFFFFULL);
            const int w = bit0 >> 6;
            const int bo = bit0 & 63;
            if (bo <= 40) return static_cast<uint32_t>((r4[w] >> bo) & 0xFFFFFFULL);
            return static_cast<uint32_t>(((r4[w] >> bo) | (r4[w + 1] << (64 - bo))) & 0xFFFFFFULL);
        };

        const int ty_lo = y_lo / 24;
        const int ty_hi = y_hi / 24;
        for (int32_t ty = ty_lo; ty <= ty_hi; ++ty) {
            const int y0 = ty * 24;
            const int h_rows = (ty < 10) ? 24 : 16;
            const int ly0 = std::max(0, y_lo - y0);
            const int ly1 = std::min(h_rows - 1, y_hi - y0);
            if (ly0 > ly1) continue;
            for (int32_t tx = 0; tx < 11; ++tx) {
                uint32_t any = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 4;
                    any |= get_x24_row(compact_cur + off, tx);
                    if (compact_prev) any |= get_x24_row(compact_prev + off, tx);
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile24& t = tiles[tid];
                uint16_t pop = 0;
                uint32_t any_p = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 4;
                    const uint32_t cv = get_x24_row(compact_cur + off, tx);
                    t.row[4 + ly] = (cv << 4);
                    pop += static_cast<uint16_t>(fast_popcnt64(cv));
                    if (compact_prev) {
                        const uint32_t pv = get_x24_row(compact_prev + off, tx);
                        t.r1[4 + ly] = (pv << 4);
                        any_p |= pv;
                    }
                }
                t.dirty_mask = 0xFFu;
                t.r1_nz = (any_p != 0);
                set_tile_pop(tid, pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint32_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 24; ++y) {
                const uint32_t v = tiles[tid].row[4 + y] | tiles[tid].r1[4 + y];
                or_all |= v;
                if (y < 4) or_n |= v;
                if (y >= 20) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0x000000F0U) wm |= (1u << 0);
            if (or_n != 0)          wm |= (1u << 1);
            if (or_n & 0x0F000000U) wm |= (1u << 2);
            if (or_all & 0x000000F0U) wm |= (1u << 3);
            if (or_all & 0x0F000000U) wm |= (1u << 4);
            if (or_s & 0x000000F0U) wm |= (1u << 5);
            if (or_s != 0)          wm |= (1u << 6);
            if (or_s & 0x0F000000U) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    void load_512x512(const uint64_t* compact_cur,
                      const uint64_t* compact_prev,
                      int min_y,
                      int max_y,
                      int s_gen,
                      uint64_t s_idx) {
        reset();
        in_use = true;
        start_gen = s_gen;
        soup_idx = s_idx;
        has_prev_odd = (compact_prev != nullptr && s_gen >= 2);
        peel_enabled = true;
        next_peel_gen = std::max(128, s_gen);
        next_check_gen = std::max(160, s_gen + 24);
        unconditional_next = 4096;
        while (unconditional_next <= s_gen) unconditional_next *= 2;

        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(511, max_y);
        if (y_lo > y_hi) return;

        auto get_x24_row = [](const uint64_t* r8, int tx) -> uint32_t {
            if (tx == 21) return static_cast<uint32_t>((r8[7] >> 56) & 0xFFULL);
            const int bit0 = tx * 24;
            const int w = bit0 >> 6;
            const int bo = bit0 & 63;
            if (bo <= 40) return static_cast<uint32_t>((r8[w] >> bo) & 0xFFFFFFULL);
            return static_cast<uint32_t>(((r8[w] >> bo) | (r8[w + 1] << (64 - bo))) & 0xFFFFFFULL);
        };

        const int ty_lo = y_lo / 24;
        const int ty_hi = y_hi / 24;
        for (int32_t ty = ty_lo; ty <= ty_hi; ++ty) {
            const int y0 = ty * 24;
            const int h_rows = (ty < 21) ? 24 : 8;
            const int ly0 = std::max(0, y_lo - y0);
            const int ly1 = std::min(h_rows - 1, y_hi - y0);
            if (ly0 > ly1) continue;
            for (int32_t tx = 0; tx < 22; ++tx) {
                uint32_t any = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 8;
                    any |= get_x24_row(compact_cur + off, tx);
                    if (compact_prev) any |= get_x24_row(compact_prev + off, tx);
                }
                if (any == 0) continue;

                const uint32_t tid = get_or_create_tile(tx, ty);
                Tile24& t = tiles[tid];
                uint16_t pop = 0;
                uint32_t any_p = 0;
                for (int ly = ly0; ly <= ly1; ++ly) {
                    const int off = (y0 + ly - min_y) * 8;
                    const uint32_t cv = get_x24_row(compact_cur + off, tx);
                    t.row[4 + ly] = (cv << 4);
                    pop += static_cast<uint16_t>(fast_popcnt64(cv));
                    if (compact_prev) {
                        const uint32_t pv = get_x24_row(compact_prev + off, tx);
                        t.r1[4 + ly] = (pv << 4);
                        any_p |= pv;
                    }
                }
                t.dirty_mask = 0xFFu;
                t.r1_nz = (any_p != 0);
                set_tile_pop(tid, pop);
                mark_active(tid);
            }
        }

        const size_t init_n = active_tiles.size();
        for (size_t i = 0; i < init_n; ++i) {
            const uint32_t tid = active_tiles[i];
            uint32_t or_n = 0, or_s = 0, or_all = 0;
            for (int y = 0; y < 24; ++y) {
                const uint32_t v = tiles[tid].row[4 + y] | tiles[tid].r1[4 + y];
                or_all |= v;
                if (y < 4) or_n |= v;
                if (y >= 20) or_s |= v;
            }
            uint8_t wm = 0;
            if (or_n & 0x000000F0U) wm |= (1u << 0);
            if (or_n != 0)          wm |= (1u << 1);
            if (or_n & 0x0F000000U) wm |= (1u << 2);
            if (or_all & 0x000000F0U) wm |= (1u << 3);
            if (or_all & 0x0F000000U) wm |= (1u << 4);
            if (or_s & 0x000000F0U) wm |= (1u << 5);
            if (or_s != 0)          wm |= (1u << 6);
            if (or_s & 0x0F000000U) wm |= (1u << 7);
            tiles[tid].rim_wm = wm;

            const int32_t tx = tiles[tid].tx;
            const int32_t ty = tiles[tid].ty;
            for (int d = 0; d < 8; ++d) {
                if (wm & (1u << d)) {
                    const uint32_t ni = get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    mark_active(ni);
                }
            }
        }
    }

    bool bounding_box(int64_t& min_x, int64_t& min_y, int64_t& max_x, int64_t& max_y, bool use_r1 = false) const {
        bool any = false;
        int64_t x0 = std::numeric_limits<int64_t>::max();
        int64_t y0 = std::numeric_limits<int64_t>::max();
        int64_t x1 = std::numeric_limits<int64_t>::min();
        int64_t y1 = std::numeric_limits<int64_t>::min();

        for (const Tile24& t : tiles) {
            if (t.pop == 0 && !use_r1) continue;
            uint32_t or_all = 0;
            int first_y = 24, last_y = -1;
            for (int y = 0; y < 24; ++y) {
                const uint32_t r = ((use_r1 ? t.r1[4 + y] : t.row[4 + y]) >> 4) & 0xFFFFFFU;
                if (r != 0) {
                    or_all |= r;
                    if (first_y == 24) first_y = y;
                    last_y = y;
                }
            }
            if (or_all == 0) continue;
            any = true;
            const int64_t bx = static_cast<int64_t>(t.tx) * 24;
            const int64_t by = static_cast<int64_t>(t.ty) * 24;
            x0 = std::min(x0, bx + ctz32(or_all));
            x1 = std::max(x1, bx + (31 - clz32(or_all)));
            y0 = std::min(y0, by + first_y);
            y1 = std::max(y1, by + last_y);
        }
        if (!any) return false;
        min_x = x0;
        min_y = y0;
        max_x = x1;
        max_y = y1;
        return true;
    }

    inline bool is_pop_periodic() const {
        if (pop_count >= 6) {
            const int64_t p_last = pop_hist[(pop_count - 1) & 31];
            if (pop_hist[(pop_count - 2) & 31] == p_last &&
                pop_hist[(pop_count - 3) & 31] == p_last &&
                pop_hist[(pop_count - 4) & 31] == p_last &&
                pop_hist[(pop_count - 5) & 31] == p_last &&
                pop_hist[(pop_count - 6) & 31] == p_last) {
                return true;
            }
        }
        if ((pop_count & 3) != 0) return false;
        for (int pb = 2; pb <= 15; ++pb) {
            if (pop_count < pb + 5) break;
            bool ok = true;
            for (int k = 1; k <= 4; ++k) {
                if (pop_hist[(pop_count - k) & 31] != pop_hist[(pop_count - k - pb) & 31]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
        return false;
    }
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512vpopcntdq")))
inline uint16_t popcnt_tb_native(__m512i vt, __m512i vb) {
    return static_cast<uint16_t>(_mm512_reduce_add_epi64(
        _mm512_add_epi64(_mm512_popcnt_epi64(vt), _mm512_popcnt_epi64(vb))));
}

// AVX-512BW predates vector popcount. On those CPUs count two nibbles
// per byte with a lane-local table and reduce both halves in one SAD.
template<bool NativePopcount>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline uint16_t popcnt_tb_512(__m512i vt, __m512i vb) {
    if constexpr (NativePopcount) return popcnt_tb_native(vt, vb);
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m512i mask = _mm512_set1_epi8(15);
    const __m512i tl = _mm512_shuffle_epi8(lut, _mm512_and_si512(vt, mask));
    const __m512i th = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(vt, 4), mask));
    const __m512i bl = _mm512_shuffle_epi8(lut, _mm512_and_si512(vb, mask));
    const __m512i bh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(vb, 4), mask));
    const __m512i sum = _mm512_add_epi8(_mm512_add_epi8(tl, th), _mm512_add_epi8(bl, bh));
    return static_cast<uint16_t>(_mm512_reduce_add_epi64(_mm512_sad_epu8(sum, _mm512_setzero_si512())));
}

template<bool NativePopcount>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline bool update_tile24_boundary_avx512(const FastSparseGrid24& g, Tile24& t) {
    const uint8_t dm = t.dirty_mask;
    if (dm == 0) {
        return (t.pop != 0 || t.r1_nz);
    }

    if ((dm & 0x18u) == 0) {
        if (dm & 0x07u) {
            __m128i top4 = _mm_load_si128(reinterpret_cast<const __m128i*>(t.row));
            uint32_t clr = 0;
            __m128i val = _mm_setzero_si128();
            if (dm & 0x01u) {
                clr |= 0x0000000Fu;
                const int32_t ni = t.nbr[0];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                    val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
                }
            }
            if (dm & 0x02u) {
                clr |= 0x0FFFFFF0u;
                const int32_t ni = t.nbr[1];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                    val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
                }
            }
            if (dm & 0x04u) {
                clr |= 0xF0000000u;
                const int32_t ni = t.nbr[2];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                    val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
                }
            }
            top4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), top4), val);
            _mm_store_si128(reinterpret_cast<__m128i*>(t.row), top4);
        }
        if (dm & 0xE0u) {
            __m128i bot4 = _mm_load_si128(reinterpret_cast<const __m128i*>(t.row + 28));
            uint32_t clr = 0;
            __m128i val = _mm_setzero_si128();
            if (dm & 0x20u) {
                clr |= 0x0000000Fu;
                const int32_t ni = t.nbr[5];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                    val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
                }
            }
            if (dm & 0x40u) {
                clr |= 0x0FFFFFF0u;
                const int32_t ni = t.nbr[6];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                    val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
                }
            }
            if (dm & 0x80u) {
                clr |= 0xF0000000u;
                const int32_t ni = t.nbr[7];
                if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                    const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                    val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
                }
            }
            bot4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), bot4), val);
            _mm_store_si128(reinterpret_cast<__m128i*>(t.row + 28), bot4);
        }
        t.dirty_mask = 0;
        if (t.pop != 0 || t.r1_nz) return true;
        if (t.nbr_nz_mask == 0) return false;
        const __m512i rt = _mm512_load_si512(t.row);
        const __m512i rb = _mm512_load_si512(t.row + 16);
        return (_mm512_test_epi32_mask(rt, rt) | _mm512_test_epi32_mask(rb, rb)) != 0;
    }

    __m512i r_top = _mm512_load_si512(t.row);
    __m512i r_bot = _mm512_load_si512(t.row + 16);

    if (dm & 0x07u) {
        __m128i top4 = _mm512_castsi512_si128(r_top);
        uint32_t clr = 0;
        __m128i val = _mm_setzero_si128();
        if (dm & 0x01u) {
            clr |= 0x0000000Fu;
            const int32_t ni = t.nbr[0];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
            }
        }
        if (dm & 0x02u) {
            clr |= 0x0FFFFFF0u;
            const int32_t ni = t.nbr[1];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
            }
        }
        if (dm & 0x04u) {
            clr |= 0xF0000000u;
            const int32_t ni = t.nbr[2];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
            }
        }
        top4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), top4), val);
        r_top = _mm512_inserti32x4(r_top, top4, 0);
    }

    if (dm & 0xE0u) {
        __m128i bot4 = _mm512_extracti32x4_epi32(r_bot, 3);
        uint32_t clr = 0;
        __m128i val = _mm_setzero_si128();
        if (dm & 0x20u) {
            clr |= 0x0000000Fu;
            const int32_t ni = t.nbr[5];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
            }
        }
        if (dm & 0x40u) {
            clr |= 0x0FFFFFF0u;
            const int32_t ni = t.nbr[6];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
            }
        }
        if (dm & 0x80u) {
            clr |= 0xF0000000u;
            const int32_t ni = t.nbr[7];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
            }
        }
        bot4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), bot4), val);
        r_bot = _mm512_inserti32x4(r_bot, bot4, 3);
    }

    if (dm & 0x18u) {
        if (dm & 0x08u) {
            const __m512i m_w4 = _mm512_set1_epi32(0x0000000Fu);
            const int32_t ni = t.nbr[3];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const Tile24& wt = g.tiles[static_cast<uint32_t>(ni)];
                const __m512i wt_t = _mm512_srli_epi32(_mm512_load_si512(wt.row), 24);
                const __m512i wt_b = _mm512_srli_epi32(_mm512_load_si512(wt.row + 16), 24);
                r_top = _mm512_mask_ternarylogic_epi32(r_top, 0xFFF0u, wt_t, m_w4, 0xD8);
                r_bot = _mm512_mask_ternarylogic_epi32(r_bot, 0x0FFFu, wt_b, m_w4, 0xD8);
            } else {
                const __m512i kw = _mm512_set1_epi32(static_cast<int>(~0x0000000Fu));
                r_top = _mm512_mask_and_epi32(r_top, 0xFFF0u, r_top, kw);
                r_bot = _mm512_mask_and_epi32(r_bot, 0x0FFFu, r_bot, kw);
            }
        }
        if (dm & 0x10u) {
            const __m512i m_e4 = _mm512_set1_epi32(static_cast<int>(0xF0000000u));
            const int32_t ni = t.nbr[4];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const Tile24& et = g.tiles[static_cast<uint32_t>(ni)];
                const __m512i et_t = _mm512_slli_epi32(_mm512_load_si512(et.row), 24);
                const __m512i et_b = _mm512_slli_epi32(_mm512_load_si512(et.row + 16), 24);
                r_top = _mm512_mask_ternarylogic_epi32(r_top, 0xFFF0u, et_t, m_e4, 0xD8);
                r_bot = _mm512_mask_ternarylogic_epi32(r_bot, 0x0FFFu, et_b, m_e4, 0xD8);
            } else {
                const __m512i ke = _mm512_set1_epi32(static_cast<int>(~0xF0000000u));
                r_top = _mm512_mask_and_epi32(r_top, 0xFFF0u, r_top, ke);
                r_bot = _mm512_mask_and_epi32(r_bot, 0x0FFFu, r_bot, ke);
            }
        }
    }

    _mm512_store_si512(t.row, r_top);
    _mm512_store_si512(t.row + 16, r_bot);
    t.dirty_mask = 0;

    if (t.pop != 0 || t.r1_nz) return true;
    const uint32_t nz = _mm512_test_epi32_mask(r_top, r_top) | _mm512_test_epi32_mask(r_bot, r_bot);
    if (nz == 0) return false;
    return popcnt_tb_512<NativePopcount>(r_top, r_bot) >= 3;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline uint8_t compute_tile24_wm_branchless(__m512i vt, __m512i vb) {
    // Form four groups of four rows. The outer groups are the north
    // and south rims. The middle groups cover the two full half-tiles.
    const __m512i edge = _mm512_shuffle_i32x4(vt, vb, _MM_SHUFFLE(2, 2, 1, 1));
    const __m512i mid0 = _mm512_shuffle_i32x4(vt, vb, _MM_SHUFFLE(0, 0, 2, 2));
    const __m512i mid1 = _mm512_shuffle_i32x4(vt, vb, _MM_SHUFFLE(1, 1, 3, 3));
    __m512i folds = _mm512_mask_ternarylogic_epi32(edge, 0x0FF0, mid0, mid1, 0xFE);
    folds = _mm512_or_si512(folds, _mm512_shuffle_epi32(folds, _MM_PERM_CDAB));
    folds = _mm512_or_si512(folds, _mm512_shuffle_epi32(folds, _MM_PERM_BADC));
    // The two copies of W and E collapse into the same mask bits.
    const __m512i indexes = _mm512_setr_epi32(0, 0, 0, 4, 4, 12, 12, 12, 0, 0, 0, 8, 8, 0, 0, 0);
    constexpr int W = 0xF0, E = 0x0F000000, All = 0x0FFFFFF0;
    const __m512i checks = _mm512_setr_epi32(W, All, E, W, E, W, All, E, 0, 0, 0, W, E, 0, 0, 0);
    const uint32_t mask = _mm512_test_epi32_mask(_mm512_permutexvar_epi32(indexes, folds), checks);
    return static_cast<uint8_t>(mask | (mask >> 8));
}

template<bool NativePopcount>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline bool eval_tile24_4gen_inplace_2zmm_avx512(Tile24& __restrict t,
                                                 __m512i& acc_d1,
                                                 __m512i& acc_d2,
                                                 __m512i& acc_d3,
                                                 __m512i& acc_d4,
                                                 uint8_t& out_dt_wm,
                                                 uint8_t& out_v4_wm,
                                                 uint16_t& out_pop) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask24 = _mm512_set1_epi32(0x0FFFFFF0U);

    __m512i top = _mm512_load_si512(t.row);
    __m512i bot = _mm512_load_si512(t.row + 16);
    const __m512i orig_top = top;
    const __m512i orig_bot = bot;

    const __m512i r1_top = _mm512_load_si512(t.r1);
    const __m512i r1_bot = _mm512_load_si512(t.r1 + 16);

    b3s23_step32_tb(top, bot, zero); // g+1
    __m512i dt_top = _mm512_xor_si512(top, r1_top);
    __m512i dt_bot = _mm512_xor_si512(bot, r1_bot);
    acc_d1 = _mm512_ternarylogic_epi32(acc_d1, _mm512_maskz_mov_epi32(0xFFF0u, dt_top), _mm512_maskz_mov_epi32(0x0FFFu, dt_bot), 0xFE);
    const __m512i v1_top = top;
    const __m512i v1_bot = bot;

    b3s23_step32_tb(top, bot, zero); // g+2
    dt_top = _mm512_ternarylogic_epi32(dt_top, top, orig_top, 0xF6);
    dt_bot = _mm512_ternarylogic_epi32(dt_bot, bot, orig_bot, 0xF6);
    acc_d2 = _mm512_ternarylogic_epi32(acc_d2, _mm512_maskz_xor_epi32(0xFFF0u, top, orig_top), _mm512_maskz_xor_epi32(0x0FFFu, bot, orig_bot), 0xFE);
    const __m512i v2_top = top;
    const __m512i v2_bot = bot;

    b3s23_step32_tb(top, bot, zero); // g+3
    dt_top = _mm512_ternarylogic_epi32(dt_top, top, r1_top, 0xF6);
    dt_bot = _mm512_ternarylogic_epi32(dt_bot, bot, r1_bot, 0xF6);
    acc_d3 = _mm512_ternarylogic_epi32(acc_d3, _mm512_maskz_xor_epi32(0xFFF0u, top, v1_top), _mm512_maskz_xor_epi32(0x0FFFu, bot, v1_bot), 0xFE);
    const __m512i v3_top = top;
    const __m512i v3_bot = bot;

    b3s23_step32_tb(top, bot, zero); // g+4
    dt_top = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_top, top, orig_top, 0xF6), mask24);
    dt_bot = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_bot, bot, orig_bot, 0xF6), mask24);
    acc_d4 = _mm512_ternarylogic_epi32(acc_d4, _mm512_maskz_xor_epi32(0xFFF0u, top, v2_top), _mm512_maskz_xor_epi32(0x0FFFu, bot, v2_bot), 0xFE);

    if ((_mm512_mask_test_epi32_mask(0xFFF0u, dt_top, dt_top) |
         _mm512_mask_test_epi32_mask(0x0FFFu, dt_bot, dt_bot)) == 0) {
        return false;
    }

    out_dt_wm = compute_tile24_wm_branchless(dt_top, dt_bot);

    const __m512i c_v3t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, v3_top), mask24);
    const __m512i c_v3b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, v3_bot), mask24);
    _mm512_store_si512(t.r1, c_v3t);
    _mm512_store_si512(t.r1 + 16, c_v3b);
    t.r1_nz = (_mm512_test_epi32_mask(c_v3t, c_v3t) | _mm512_test_epi32_mask(c_v3b, c_v3b)) != 0;

    const __m512i c_v4t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, top), mask24);
    const __m512i c_v4b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, bot), mask24);
    _mm512_mask_store_epi32(t.row, 0xFFF0u, _mm512_ternarylogic_epi32(orig_top, c_v4t, mask24, 0xD8));
    _mm512_mask_store_epi32(t.row + 16, 0x0FFFu, _mm512_ternarylogic_epi32(orig_bot, c_v4b, mask24, 0xD8));

    const uint16_t pop_s = popcnt_tb_512<NativePopcount>(c_v4t, c_v4b);
    out_pop = pop_s;
    t.rim_wm = compute_tile24_wm_branchless(_mm512_or_si512(c_v4t, c_v3t), _mm512_or_si512(c_v4b, c_v3b));
    out_v4_wm = (pop_s == 0) ? 0u : (((out_dt_wm & static_cast<uint8_t>(~t.nbr_nz_mask)) != 0) ? compute_tile24_wm_branchless(c_v4t, c_v4b) : 0xFFu);
    return true;
}

template<bool NativePopcount>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
inline void eval_tile24_4gen_inplace_2zmm_pair_avx512(Tile24& __restrict ta,
                                                      Tile24& __restrict tb,
                                                      __m512i& acc_d1,
                                                      __m512i& acc_d2,
                                                      __m512i& acc_d3,
                                                      __m512i& acc_d4,
                                                      bool& out_act_a, uint8_t& out_dt_a, uint8_t& out_v4_a, uint16_t& out_pop_a,
                                                      bool& out_act_b, uint8_t& out_dt_b, uint8_t& out_v4_b, uint16_t& out_pop_b) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask24 = _mm512_set1_epi32(0x0FFFFFF0U);

    __m512i top_a = _mm512_load_si512(ta.row);
    __m512i bot_a = _mm512_load_si512(ta.row + 16);
    __m512i top_b = _mm512_load_si512(tb.row);
    __m512i bot_b = _mm512_load_si512(tb.row + 16);

    b3s23_step32_tb(top_a, bot_a, zero); // g+1
    b3s23_step32_tb(top_b, bot_b, zero);
    const __m512i r1_ta = _mm512_load_si512(ta.r1);
    const __m512i r1_ba = _mm512_load_si512(ta.r1 + 16);
    const __m512i r1_tb = _mm512_load_si512(tb.r1);
    const __m512i r1_bb = _mm512_load_si512(tb.r1 + 16);
    __m512i dt_top_a = _mm512_xor_si512(top_a, r1_ta);
    __m512i dt_bot_a = _mm512_xor_si512(bot_a, r1_ba);
    __m512i dt_top_b = _mm512_xor_si512(top_b, r1_tb);
    __m512i dt_bot_b = _mm512_xor_si512(bot_b, r1_bb);
    acc_d1 = _mm512_ternarylogic_epi32(acc_d1, _mm512_maskz_mov_epi32(0xFFF0u, dt_top_a), _mm512_maskz_mov_epi32(0x0FFFu, dt_bot_a), 0xFE);
    acc_d1 = _mm512_ternarylogic_epi32(acc_d1, _mm512_maskz_mov_epi32(0xFFF0u, dt_top_b), _mm512_maskz_mov_epi32(0x0FFFu, dt_bot_b), 0xFE);
    const __m512i v1_top_a = top_a, v1_bot_a = bot_a;
    const __m512i v1_top_b = top_b, v1_bot_b = bot_b;

    b3s23_step32_tb(top_a, bot_a, zero); // g+2
    b3s23_step32_tb(top_b, bot_b, zero);
    {
        const __m512i r0_ta = _mm512_load_si512(ta.row);
        const __m512i r0_ba = _mm512_load_si512(ta.row + 16);
        const __m512i r0_tb = _mm512_load_si512(tb.row);
        const __m512i r0_bb = _mm512_load_si512(tb.row + 16);
        dt_top_a = _mm512_ternarylogic_epi32(dt_top_a, top_a, r0_ta, 0xF6);
        dt_bot_a = _mm512_ternarylogic_epi32(dt_bot_a, bot_a, r0_ba, 0xF6);
        dt_top_b = _mm512_ternarylogic_epi32(dt_top_b, top_b, r0_tb, 0xF6);
        dt_bot_b = _mm512_ternarylogic_epi32(dt_bot_b, bot_b, r0_bb, 0xF6);
        acc_d2 = _mm512_ternarylogic_epi32(acc_d2, _mm512_maskz_xor_epi32(0xFFF0u, top_a, r0_ta), _mm512_maskz_xor_epi32(0x0FFFu, bot_a, r0_ba), 0xFE);
        acc_d2 = _mm512_ternarylogic_epi32(acc_d2, _mm512_maskz_xor_epi32(0xFFF0u, top_b, r0_tb), _mm512_maskz_xor_epi32(0x0FFFu, bot_b, r0_bb), 0xFE);
    }
    const __m512i v2_top_a = top_a, v2_bot_a = bot_a;
    const __m512i v2_top_b = top_b, v2_bot_b = bot_b;

    b3s23_step32_tb(top_a, bot_a, zero); // g+3
    b3s23_step32_tb(top_b, bot_b, zero);
    dt_top_a = _mm512_ternarylogic_epi32(dt_top_a, top_a, r1_ta, 0xF6);
    dt_bot_a = _mm512_ternarylogic_epi32(dt_bot_a, bot_a, r1_ba, 0xF6);
    dt_top_b = _mm512_ternarylogic_epi32(dt_top_b, top_b, r1_tb, 0xF6);
    dt_bot_b = _mm512_ternarylogic_epi32(dt_bot_b, bot_b, r1_bb, 0xF6);
    acc_d3 = _mm512_ternarylogic_epi32(acc_d3, _mm512_maskz_xor_epi32(0xFFF0u, top_a, v1_top_a), _mm512_maskz_xor_epi32(0x0FFFu, bot_a, v1_bot_a), 0xFE);
    acc_d3 = _mm512_ternarylogic_epi32(acc_d3, _mm512_maskz_xor_epi32(0xFFF0u, top_b, v1_top_b), _mm512_maskz_xor_epi32(0x0FFFu, bot_b, v1_bot_b), 0xFE);
    const __m512i v3_top_a = top_a;
    const __m512i v3_bot_a = bot_a;
    const __m512i v3_top_b = top_b;
    const __m512i v3_bot_b = bot_b;

    b3s23_step32_tb(top_a, bot_a, zero); // g+4
    b3s23_step32_tb(top_b, bot_b, zero);
    const __m512i old_ta_t = _mm512_load_si512(ta.row);
    const __m512i old_ta_b = _mm512_load_si512(ta.row + 16);
    const __m512i old_tb_t = _mm512_load_si512(tb.row);
    const __m512i old_tb_b = _mm512_load_si512(tb.row + 16);
    dt_top_a = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_top_a, top_a, old_ta_t, 0xF6), mask24);
    dt_bot_a = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_bot_a, bot_a, old_ta_b, 0xF6), mask24);
    dt_top_b = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_top_b, top_b, old_tb_t, 0xF6), mask24);
    dt_bot_b = _mm512_and_si512(_mm512_ternarylogic_epi32(dt_bot_b, bot_b, old_tb_b, 0xF6), mask24);
    acc_d4 = _mm512_ternarylogic_epi32(acc_d4, _mm512_maskz_xor_epi32(0xFFF0u, top_a, v2_top_a), _mm512_maskz_xor_epi32(0x0FFFu, bot_a, v2_bot_a), 0xFE);
    acc_d4 = _mm512_ternarylogic_epi32(acc_d4, _mm512_maskz_xor_epi32(0xFFF0u, top_b, v2_top_b), _mm512_maskz_xor_epi32(0x0FFFu, bot_b, v2_bot_b), 0xFE);


    out_act_a = (_mm512_mask_test_epi32_mask(0xFFF0u, dt_top_a, dt_top_a) |
                 _mm512_mask_test_epi32_mask(0x0FFFu, dt_bot_a, dt_bot_a)) != 0;
    if (out_act_a) {
        out_dt_a = compute_tile24_wm_branchless(dt_top_a, dt_bot_a);
        const __m512i c_v3t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, v3_top_a), mask24);
        const __m512i c_v3b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, v3_bot_a), mask24);
        _mm512_store_si512(ta.r1, c_v3t);
        _mm512_store_si512(ta.r1 + 16, c_v3b);
        const __m512i c_v4t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, top_a), mask24);
        const __m512i c_v4b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, bot_a), mask24);
        _mm512_mask_store_epi32(ta.row, 0xFFF0u, _mm512_ternarylogic_epi32(old_ta_t, c_v4t, mask24, 0xD8));
        _mm512_mask_store_epi32(ta.row + 16, 0x0FFFu, _mm512_ternarylogic_epi32(old_ta_b, c_v4b, mask24, 0xD8));

        const uint16_t pop_s = popcnt_tb_512<NativePopcount>(c_v4t, c_v4b);
        ta.r1_nz = (pop_s != 0) ? true : ((_mm512_test_epi32_mask(c_v3t, c_v3t) | _mm512_test_epi32_mask(c_v3b, c_v3b)) != 0);
        out_pop_a = pop_s;
        ta.rim_wm = compute_tile24_wm_branchless(_mm512_or_si512(c_v4t, c_v3t), _mm512_or_si512(c_v4b, c_v3b));
        out_v4_a = (pop_s == 0) ? 0u : (((out_dt_a & static_cast<uint8_t>(~ta.nbr_nz_mask)) != 0) ? compute_tile24_wm_branchless(c_v4t, c_v4b) : 0xFFu);
    }

    out_act_b = (_mm512_mask_test_epi32_mask(0xFFF0u, dt_top_b, dt_top_b) |
                 _mm512_mask_test_epi32_mask(0x0FFFu, dt_bot_b, dt_bot_b)) != 0;
    if (out_act_b) {
        out_dt_b = compute_tile24_wm_branchless(dt_top_b, dt_bot_b);
        const __m512i c_v3t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, v3_top_b), mask24);
        const __m512i c_v3b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, v3_bot_b), mask24);
        _mm512_store_si512(tb.r1, c_v3t);
        _mm512_store_si512(tb.r1 + 16, c_v3b);
        const __m512i c_v4t = _mm512_and_si512(_mm512_maskz_mov_epi32(0xFFF0u, top_b), mask24);
        const __m512i c_v4b = _mm512_and_si512(_mm512_maskz_mov_epi32(0x0FFFu, bot_b), mask24);
        _mm512_mask_store_epi32(tb.row, 0xFFF0u, _mm512_ternarylogic_epi32(old_tb_t, c_v4t, mask24, 0xD8));
        _mm512_mask_store_epi32(tb.row + 16, 0x0FFFu, _mm512_ternarylogic_epi32(old_tb_b, c_v4b, mask24, 0xD8));

        const uint16_t pop_s = popcnt_tb_512<NativePopcount>(c_v4t, c_v4b);
        tb.r1_nz = (pop_s != 0) ? true : ((_mm512_test_epi32_mask(c_v3t, c_v3t) | _mm512_test_epi32_mask(c_v3b, c_v3b)) != 0);
        out_pop_b = pop_s;
        tb.rim_wm = compute_tile24_wm_branchless(_mm512_or_si512(c_v4t, c_v3t), _mm512_or_si512(c_v4b, c_v3b));
        out_v4_b = (pop_s == 0) ? 0u : (((out_dt_b & static_cast<uint8_t>(~tb.nbr_nz_mask)) != 0) ? compute_tile24_wm_branchless(c_v4t, c_v4b) : 0xFFu);
    }
}
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2"), always_inline))
inline __m256i fa_sum_256(__m256i a, __m256i b, __m256i c) {
    return _mm256_xor_si256(_mm256_xor_si256(a, b), c);
}

__attribute__((target("avx2"), always_inline))
inline __m256i fa_carry_256(__m256i a, __m256i b, __m256i c) {
    const __m256i ax = _mm256_xor_si256(a, b);
    return _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(ax, c));
}

__attribute__((target("avx2"), always_inline))
inline __m256i b3s23_eval_256(__m256i c, __m256i hsn, __m256i hsc, __m256i hss,
                              __m256i hcn, __m256i hcc, __m256i hcs) {
    const __m256i x0  = _mm256_xor_si256(hsn, hsc);
    const __m256i b0  = _mm256_xor_si256(x0, hss);
    const __m256i c1a = _mm256_or_si256(_mm256_and_si256(hsn, hsc), _mm256_and_si256(x0, hss));
    const __m256i x1  = _mm256_xor_si256(hcn, hcc);
    const __m256i s12 = _mm256_xor_si256(x1, hcs);
    const __m256i c12 = _mm256_or_si256(_mm256_and_si256(hcn, hcc), _mm256_and_si256(x1, hcs));
    const __m256i x   = _mm256_xor_si256(c1a, s12);
    const __m256i a   = _mm256_and_si256(c1a, s12);
    const __m256i eq1 = _mm256_andnot_si256(c12, x);
    const __m256i eq2 = _mm256_andnot_si256(_mm256_and_si256(c12, x), _mm256_xor_si256(c12, a));
    const __m256i p3  = _mm256_and_si256(b0, eq1);
    const __m256i p4c = _mm256_and_si256(_mm256_andnot_si256(b0, eq2), c);
    return _mm256_or_si256(p3, p4c);
}

__attribute__((target("avx2")))
void b3s23_step_4x64_avx2(const uint64_t* __restrict src, uint64_t* __restrict dst) {
    __m256i hsp = _mm256_setzero_si256();
    __m256i hcp = _mm256_setzero_si256();
    __m256i cc  = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
    __m256i hsc = fa_sum_256(_mm256_slli_epi64(cc, 1), cc, _mm256_srli_epi64(cc, 1));
    __m256i hcc = fa_carry_256(_mm256_slli_epi64(cc, 1), cc, _mm256_srli_epi64(cc, 1));
    for (int y = 0; y < 63; ++y) {
        const __m256i cn  = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + (y + 1) * 4));
        const __m256i hsn = fa_sum_256(_mm256_slli_epi64(cn, 1), cn, _mm256_srli_epi64(cn, 1));
        const __m256i hcn = fa_carry_256(_mm256_slli_epi64(cn, 1), cn, _mm256_srli_epi64(cn, 1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + y * 4),
                           b3s23_eval_256(cc, hsp, hsc, hsn, hcp, hcc, hcn));
        cc = cn;
        hsp = hsc; hcp = hcc;
        hsc = hsn; hcc = hcn;
    }
    const __m256i zero = _mm256_setzero_si256();
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 63 * 4),
                       b3s23_eval_256(cc, hsp, hsc, zero, hcp, hcc, zero));
}

__attribute__((target("avx2")))
void check_4x64_avx2(const uint64_t* __restrict cur,
                            const uint64_t* __restrict p1,
                            const uint64_t* __restrict p2,
                            uint8_t& out_diff_nz_mask,
                            uint8_t& out_border_mask) {
    const __m256i col_mask = _mm256_set1_epi64x(static_cast<long long>(0xC000000000000003ULL));
    __m256i acc_diff = _mm256_setzero_si256();
    __m256i acc_col  = _mm256_setzero_si256();
    __m256i acc_rb   = _mm256_setzero_si256();
    for (int y = 0; y < 64; ++y) {
        const __m256i c  = _mm256_load_si256(reinterpret_cast<const __m256i*>(cur + y * 4));
        const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + y * 4));
        const __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + y * 4));
        acc_diff = _mm256_or_si256(acc_diff, _mm256_xor_si256(c, r2));
        const __m256i both = _mm256_or_si256(c, r1);
        acc_col = _mm256_or_si256(acc_col, both);
        if (y <= 1 || y >= 62) acc_rb = _mm256_or_si256(acc_rb, both);
    }
    const __m256i zero = _mm256_setzero_si256();
    const __m256i d_nz = _mm256_cmpeq_epi64(acc_diff, zero);
    const __m256i b_or = _mm256_or_si256(acc_rb, _mm256_and_si256(acc_col, col_mask));
    const __m256i b_z  = _mm256_cmpeq_epi64(b_or, zero);
    out_diff_nz_mask = static_cast<uint8_t>((~_mm256_movemask_pd(_mm256_castsi256_pd(d_nz))) & 0x0Fu);
    out_border_mask  = static_cast<uint8_t>((~_mm256_movemask_pd(_mm256_castsi256_pd(b_z)))  & 0x0Fu);
}

__attribute__((target("avx2"), always_inline))
inline __m256i b3s23_eval8_256(__m256i c, __m256i hsn, __m256i hsc, __m256i hss,
                               __m256i hcn, __m256i hcc, __m256i hcs) {
    const __m256i x0  = _mm256_xor_si256(hsn, hsc);
    const __m256i b0  = _mm256_xor_si256(x0, hss);
    const __m256i c1a = _mm256_or_si256(_mm256_and_si256(hsn, hsc), _mm256_and_si256(x0, hss));
    const __m256i x1  = _mm256_xor_si256(hcn, hcc);
    const __m256i s12 = _mm256_xor_si256(x1, hcs);
    const __m256i c12 = _mm256_or_si256(_mm256_and_si256(hcn, hcc), _mm256_and_si256(x1, hcs));
    const __m256i eq  = _mm256_andnot_si256(c12, _mm256_xor_si256(c1a, s12));
    return _mm256_and_si256(eq, _mm256_or_si256(b0, c));
}

__attribute__((target("avx2"), always_inline))
inline __m256i b3s23_step32_blk_avx2(__m256i cur, __m256i up, __m256i dn) {
    const __m256i ud_s = _mm256_xor_si256(up, dn);
    const __m256i ud_c = _mm256_and_si256(up, dn);
    const __m256i vs   = _mm256_xor_si256(ud_s, cur);
    const __m256i vc   = _mm256_or_si256(ud_c, _mm256_and_si256(ud_s, cur));
    return b3s23_eval8_256(cur,
        _mm256_slli_epi32(vs, 1), ud_s, _mm256_srli_epi32(vs, 1),
        _mm256_slli_epi32(vc, 1), ud_c, _mm256_srli_epi32(vc, 1));
}

__attribute__((target("avx2"), always_inline))
inline void b3s23_step32_to_mem_avx2(__m256i r0, __m256i r1, __m256i r2, __m256i r3, __m256i zero, uint32_t* dst) {
    const __m256i m01 = _mm256_permute2x128_si256(r0, r1, 0x21);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), b3s23_step32_blk_avx2(
        r0, _mm256_alignr_epi8(r0, _mm256_permute2x128_si256(zero, r0, 0x21), 12),
        _mm256_alignr_epi8(m01, r0, 4)));
    const __m256i m12 = _mm256_permute2x128_si256(r1, r2, 0x21);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 8), b3s23_step32_blk_avx2(
        r1, _mm256_alignr_epi8(r1, m01, 12), _mm256_alignr_epi8(m12, r1, 4)));
    const __m256i m23 = _mm256_permute2x128_si256(r2, r3, 0x21);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 16), b3s23_step32_blk_avx2(
        r2, _mm256_alignr_epi8(r2, m12, 12), _mm256_alignr_epi8(m23, r2, 4)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 24), b3s23_step32_blk_avx2(
        r3, _mm256_alignr_epi8(r3, m23, 12),
        _mm256_alignr_epi8(_mm256_permute2x128_si256(r3, zero, 0x21), r3, 4)));
}

__attribute__((target("avx2")))
inline bool update_tile24_boundary_avx2(const FastSparseGrid24& g, Tile24& t) {
    const uint8_t dm = t.dirty_mask;
    if (dm == 0) {
        return (t.pop != 0 || t.r1_nz);
    }

    if (dm & 0x07u) {
        __m128i top4 = _mm_load_si128(reinterpret_cast<const __m128i*>(t.row));
        uint32_t clr = 0;
        __m128i val = _mm_setzero_si128();
        if (dm & 0x01u) {
            clr |= 0x0000000Fu;
            const int32_t ni = t.nbr[0];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
            }
        }
        if (dm & 0x02u) {
            clr |= 0x0FFFFFF0u;
            const int32_t ni = t.nbr[1];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
            }
        }
        if (dm & 0x04u) {
            clr |= 0xF0000000u;
            const int32_t ni = t.nbr[2];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 24));
                val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
            }
        }
        top4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), top4), val);
        _mm_store_si128(reinterpret_cast<__m128i*>(t.row), top4);
    }

    if (dm & 0xE0u) {
        __m128i bot4 = _mm_load_si128(reinterpret_cast<const __m128i*>(t.row + 28));
        uint32_t clr = 0;
        __m128i val = _mm_setzero_si128();
        if (dm & 0x20u) {
            clr |= 0x0000000Fu;
            const int32_t ni = t.nbr[5];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(_mm_srli_epi32(s, 24), _mm_set1_epi32(0x0000000Fu)));
            }
        }
        if (dm & 0x40u) {
            clr |= 0x0FFFFFF0u;
            const int32_t ni = t.nbr[6];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(s, _mm_set1_epi32(0x0FFFFFF0u)));
            }
        }
        if (dm & 0x80u) {
            clr |= 0xF0000000u;
            const int32_t ni = t.nbr[7];
            if (ni >= 0 && g.tiles[static_cast<uint32_t>(ni)].pop != 0) {
                const __m128i s = _mm_load_si128(reinterpret_cast<const __m128i*>(g.tiles[static_cast<uint32_t>(ni)].row + 4));
                val = _mm_or_si128(val, _mm_and_si128(_mm_slli_epi32(s, 24), _mm_set1_epi32(static_cast<int>(0xF0000000u))));
            }
        }
        bot4 = _mm_or_si128(_mm_andnot_si128(_mm_set1_epi32(static_cast<int>(clr)), bot4), val);
        _mm_store_si128(reinterpret_cast<__m128i*>(t.row + 28), bot4);
    }

    if (dm & 0x18u) {
        const uint32_t clr_mid = ((dm & 0x08u) ? 0x0000000Fu : 0u) |
                                 ((dm & 0x10u) ? 0xF0000000u : 0u);
        const bool has_w = (dm & 0x08u) && t.nbr[3] >= 0 && g.tiles[static_cast<uint32_t>(t.nbr[3])].pop != 0;
        const bool has_e = (dm & 0x10u) && t.nbr[4] >= 0 && g.tiles[static_cast<uint32_t>(t.nbr[4])].pop != 0;
        const uint32_t* wt_row = has_w ? g.tiles[static_cast<uint32_t>(t.nbr[3])].row : nullptr;
        const uint32_t* et_row = has_e ? g.tiles[static_cast<uint32_t>(t.nbr[4])].row : nullptr;
        {
            const __m128i keep128 = _mm_set1_epi32(static_cast<int>(~clr_mid));
            const __m128i m_w4 = _mm_set1_epi32(0x0000000Fu);
            const __m128i m_e4 = _mm_set1_epi32(static_cast<int>(0xF0000000u));
            for (int off : {4, 24}) {
                __m128i v = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(t.row + off)), keep128);
                if (wt_row) v = _mm_or_si128(v, _mm_and_si128(_mm_srli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(wt_row + off)), 24), m_w4));
                if (et_row) v = _mm_or_si128(v, _mm_and_si128(_mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(et_row + off)), 24), m_e4));
                _mm_store_si128(reinterpret_cast<__m128i*>(t.row + off), v);
            }
        }
        {
            const __m256i keep = _mm256_set1_epi32(static_cast<int>(~clr_mid));
            const __m256i m_w4 = _mm256_set1_epi32(0x0000000Fu);
            const __m256i m_e4 = _mm256_set1_epi32(static_cast<int>(0xF0000000u));
            for (int off : {8, 16}) {
                __m256i v = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + off)), keep);
                if (wt_row) v = _mm256_or_si256(v, _mm256_and_si256(_mm256_srli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(wt_row + off)), 24), m_w4));
                if (et_row) v = _mm256_or_si256(v, _mm256_and_si256(_mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(et_row + off)), 24), m_e4));
                _mm256_store_si256(reinterpret_cast<__m256i*>(t.row + off), v);
            }
        }
    }

    t.dirty_mask = 0;
    if (t.pop != 0 || t.r1_nz) return true;
    if (t.nbr_nz_mask == 0) return false;
    const __m128i e0 = _mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(t.row)),
                                    _mm_load_si128(reinterpret_cast<const __m128i*>(t.row + 4)));
    const __m128i e1 = _mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(t.row + 24)),
                                    _mm_load_si128(reinterpret_cast<const __m128i*>(t.row + 28)));
    const __m256i e23 = _mm256_or_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 8)),
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 16)));
    const __m128i a = _mm_or_si128(_mm_or_si128(e0, e1),
                                   _mm_or_si128(_mm256_castsi256_si128(e23), _mm256_extracti128_si256(e23, 1)));
    if (_mm_testz_si128(a, a)) return false;
    uint32_t hp = 0;
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(t.row);
    for (int i = 0; i < 16; ++i) {
        if (r64[i]) { hp += static_cast<uint32_t>(__builtin_popcountll(r64[i])); if (hp >= 3) return true; }
    }
    return false;
}

static inline uint8_t compute_tile24_wm_rows(const uint32_t r[32]) {
    const uint32_t n_or = (r[4] | r[5] | r[6] | r[7]) & 0x0FFFFFF0U;
    const uint32_t s_or = (r[24] | r[25] | r[26] | r[27]) & 0x0FFFFFF0U;
    uint32_t a_or = n_or | s_or;
    for (int y = 8; y < 24; ++y) a_or |= r[y];
    a_or &= 0x0FFFFFF0U;
    uint32_t wm = 0;
    if (n_or) {
        wm |= 2u;
        if (n_or & 0x000000F0U) wm |= 1u;
        if (n_or & 0x0F000000U) wm |= 4u;
    }
    if (a_or & 0x000000F0U) wm |= 8u;
    if (a_or & 0x0F000000U) wm |= 16u;
    if (s_or) {
        wm |= 64u;
        if (s_or & 0x000000F0U) wm |= 32u;
        if (s_or & 0x0F000000U) wm |= 128u;
    }
    return static_cast<uint8_t>(wm);
}

__attribute__((target("avx2"), always_inline))
inline uint8_t compute_tile24_wm_ymm(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    // Rows outside the core are already masked. Reduce four north rows
    // and four south rows in parallel, then replace the center pair of
    // lanes with the union of all rows for the east and west tests.
    const __m256i edge = _mm256_permute2x128_si256(v0, v3, 0x21);
    __m256i both = _mm256_or_si256(edge, _mm256_or_si256(v1, v2));
    both = _mm256_or_si256(both, _mm256_permute2x128_si256(both, both, 0x01));
    __m256i ends = _mm256_or_si256(edge, _mm256_shuffle_epi32(edge, 0x4E));
    ends = _mm256_or_si256(ends, _mm256_shuffle_epi32(ends, 0xB1));
    both = _mm256_or_si256(both, _mm256_shuffle_epi32(both, 0x4E));
    both = _mm256_or_si256(both, _mm256_shuffle_epi32(both, 0xB1));
    const __m256i sides = _mm256_blend_epi32(ends, both, 0x18);
    constexpr int W = 0xF0, E = 0x0F000000, All = 0x0FFFFFF0;
    const __m256i checks = _mm256_setr_epi32(W, All, E, W, E, W, All, E);
    const __m256i cmp = _mm256_cmpeq_epi32(_mm256_and_si256(sides, checks), _mm256_setzero_si256());
    return static_cast<uint8_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(cmp)));
}

__attribute__((target("avx2"), always_inline))
inline uint16_t popcnt_tile24_avx2(__m256i c0, __m256i c1, __m256i c2, __m256i c3, __m256i zero) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i lo = _mm256_set1_epi8(0x0F);
    const __m256i p0 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(c0, lo)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), lo)));
    const __m256i p1 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(c1, lo)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), lo)));
    const __m256i p2 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(c2, lo)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c2, 4), lo)));
    const __m256i p3 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(c3, lo)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c3, 4), lo)));
    const __m256i sum_b = _mm256_add_epi8(_mm256_add_epi8(p0, p1), _mm256_add_epi8(p2, p3));
    const __m256i sad = _mm256_sad_epu8(sum_b, zero);
    const __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
    const __m128i s64 = _mm_add_epi64(s128, _mm_srli_si128(s128, 8));
    return static_cast<uint16_t>(_mm_cvtsi128_si32(s64));
}

__attribute__((target("avx2"), always_inline))
inline bool eval_tile24_4gen_inplace_4ymm_avx2(Tile24& __restrict t,
                                               __m256i& acc_d1, __m256i& acc_d2, __m256i& acc_d3, __m256i& acc_d4,
                                               uint8_t& out_dt_wm, uint8_t& out_v4_wm, uint16_t& out_pop) {
    const __m256i zero = _mm256_setzero_si256();
    alignas(32) uint32_t v1_buf[32];
    alignas(32) uint32_t v2_buf[32];
    alignas(32) uint32_t v3_buf[32];

    __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row));
    __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 8));
    __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 16));
    __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 24));

    b3s23_step32_to_mem_avx2(r0, r1, r2, r3, zero, v1_buf);
    r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1_buf));
    r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1_buf + 8));
    r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1_buf + 16));
    r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1_buf + 24));
    b3s23_step32_to_mem_avx2(r0, r1, r2, r3, zero, v2_buf);
    r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v2_buf));
    r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v2_buf + 8));
    r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v2_buf + 16));
    r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v2_buf + 24));
    b3s23_step32_to_mem_avx2(r0, r1, r2, r3, zero, v3_buf);
    r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf));
    r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 8));
    r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 16));
    r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 24));
    alignas(32) uint32_t v4_buf[32];
    b3s23_step32_to_mem_avx2(r0, r1, r2, r3, zero, v4_buf);
    r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v4_buf));
    r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v4_buf + 8));
    r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v4_buf + 16));
    r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v4_buf + 24));

    const __m256i mask24 = _mm256_set1_epi32(0x0FFFFFF0U);
    const __m256i m_top = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    const __m256i m_bot = _mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0);
    const __m256i m0 = _mm256_and_si256(mask24, m_top);
    const __m256i m3 = _mm256_and_si256(mask24, m_bot);

    __m256i dt_arr[4];
    for (int ci = 0; ci < 4; ++ci) {
        const int off = ci * 8;
        const __m256i m = (ci == 0) ? m0 : (ci == 3) ? m3 : mask24;
        const __m256i v4 = (ci == 0) ? r0 : (ci == 1) ? r1 : (ci == 2) ? r2 : r3;
        const __m256i o  = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + off));
        const __m256i p  = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.r1 + off));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1_buf + off));
        const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v2_buf + off));
        const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + off));
        const __m256i d1 = _mm256_and_si256(_mm256_xor_si256(v1, p), m);
        const __m256i d2 = _mm256_and_si256(_mm256_xor_si256(v2, o), m);
        const __m256i d3 = _mm256_and_si256(_mm256_xor_si256(v3, v1), m);
        const __m256i d4 = _mm256_and_si256(_mm256_xor_si256(v4, v2), m);
        acc_d1 = _mm256_or_si256(acc_d1, d1);
        acc_d2 = _mm256_or_si256(acc_d2, d2);
        acc_d3 = _mm256_or_si256(acc_d3, d3);
        acc_d4 = _mm256_or_si256(acc_d4, d4);
        dt_arr[ci] = _mm256_or_si256(_mm256_or_si256(d1, d2), _mm256_or_si256(d3, d4));
    }
    const __m256i dt0 = dt_arr[0];
    const __m256i dt1 = dt_arr[1];
    const __m256i dt2 = dt_arr[2];
    const __m256i dt3 = dt_arr[3];

    const __m256i dt_any = _mm256_or_si256(_mm256_or_si256(dt0, dt1), _mm256_or_si256(dt2, dt3));
    if (_mm256_testz_si256(dt_any, dt_any)) {
        return false;
    }

    out_dt_wm = compute_tile24_wm_ymm(dt0, dt1, dt2, dt3);

    const __m256i c3_0 = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf)), m0);
    const __m256i c3_1 = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 8)), mask24);
    const __m256i c3_2 = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 16)), mask24);
    const __m256i c3_3 = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(v3_buf + 24)), m3);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.r1), c3_0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.r1 + 8), c3_1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.r1 + 16), c3_2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.r1 + 24), c3_3);

    const __m256i c4_0 = _mm256_and_si256(r0, m0);
    const __m256i c4_1 = _mm256_and_si256(r1, mask24);
    const __m256i c4_2 = _mm256_and_si256(r2, mask24);
    const __m256i c4_3 = _mm256_and_si256(r3, m3);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.row),      _mm256_or_si256(_mm256_andnot_si256(m0, _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row))), c4_0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.row + 8),  _mm256_or_si256(_mm256_andnot_si256(mask24, _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 8))), c4_1));
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.row + 16), _mm256_or_si256(_mm256_andnot_si256(mask24, _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 16))), c4_2));
    _mm256_store_si256(reinterpret_cast<__m256i*>(t.row + 24), _mm256_or_si256(_mm256_andnot_si256(m3, _mm256_load_si256(reinterpret_cast<const __m256i*>(t.row + 24))), c4_3));

    const uint16_t pop_s = popcnt_tile24_avx2(c4_0, c4_1, c4_2, c4_3, zero);
    out_pop = pop_s;
    if (pop_s != 0) {
        t.r1_nz = true;
    } else {
        const __m256i c3_any = _mm256_or_si256(_mm256_or_si256(c3_0, c3_1), _mm256_or_si256(c3_2, c3_3));
        t.r1_nz = !_mm256_testz_si256(c3_any, c3_any);
    }
    t.rim_wm = compute_tile24_wm_ymm(
        _mm256_or_si256(c4_0, c3_0), _mm256_or_si256(c4_1, c3_1),
        _mm256_or_si256(c4_2, c3_2), _mm256_or_si256(c4_3, c3_3));
    out_v4_wm = (pop_s == 0) ? 0u : (((out_dt_wm & static_cast<uint8_t>(~t.nbr_nz_mask)) != 0) ? compute_tile24_wm_ymm(c4_0, c4_1, c4_2, c4_3) : 0xFFu);
    return true;
}
#endif

// =============================================================================
// Per-Worker State & Zero-Allocation Bitboard Component Extraction
// =============================================================================

struct WorkerContext {
    const SoupConfig& cfg;
    const RuleSpec& rule;
    const CompiledRule& compiled;
    const CpuFeatures cpu;
    bool use_avx512 = false;
    bool use_tile24 = false;
    ParsedSym parsed_sym;
    std::string prehash_prefix;
    uint64_t prng_seed_hash = 0;

    FastAshCache ash_cache;
    BitboardAshCache bb_cache;

    static constexpr int kStageBPoolSize = 16;
    std::array<FastSparseGrid48, kStageBPoolSize> stage_b_pool;
    FastSparseGrid48 scratch_grid48;

    FastSparseGrid24 stage_b_grid24;
    struct TileBox24 {
        uint32_t tid;
        int64_t x0, y0, x1, y1;
    };
    std::vector<TileBox24> peel_boxes_scratch;

    // Reusable scratch buffers for 48x48 and 24x24 Moore-halo flood-fills
    struct RemTile48 {
        int32_t tx = 0;
        int32_t ty = 0;
        uint64_t rows[48]{};
        bool empty = false;
        uint8_t is_active = 1;
    };
    struct RemTile24 {
        int32_t tx = 0;
        int32_t ty = 0;
        uint32_t rows[24]{};
        bool empty = false;
        uint8_t is_active = 1;
    };
    detail::PackedSoupComponents packed_components;
    std::vector<RemTile48> rem_tiles_buf;
    std::vector<RemTile24> rem_tiles24_buf;
    std::vector<int32_t> rem_buckets_buf;
    std::vector<uint64_t> rem_keys_buf;
    std::vector<uint32_t> front_list_buf;
    std::vector<uint32_t> next_front_list_buf;
    std::vector<uint32_t> comp_list_buf;
    std::vector<RemTile48> front_tiles_buf;
    std::vector<RemTile48> next_front_tiles_buf;
    std::vector<RemTile48> comp_tiles_buf;
    std::vector<RemTile24> front_tiles24_buf;
    std::vector<RemTile24> next_front_tiles24_buf;
    std::vector<RemTile24> comp_tiles24_buf;
    std::vector<uint8_t> in_front_buf;
    std::vector<uint8_t> in_next_front_buf;
    std::vector<uint8_t> in_comp_buf;
    std::vector<std::pair<int64_t, int64_t>> abs_cells_scratch;

    // Fast extracted component record (avoids Pattern2D allocs on bb_cache hits!)
    struct FastComp {
        int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
        uint64_t bb = 0;
        bool is_8x8 = false;
        bool in_active_tile = true;
        uint32_t pat_idx = 0;  // index into comp_pats if !is_8x8
    };
    std::vector<FastComp> fast_comps;
    std::vector<Pattern2D> comp_pats;
    size_t comp_pats_used = 0;

    // Reusable per-batch buffers for StageBPool / StageBPool24
    struct PendingTile {
        int grid_slot = 0;
        uint32_t tile_idx = 0;
    };
    std::vector<PendingTile> pool_pending;
    std::vector<uint64_t> pool_buf_c;
    std::vector<uint64_t> pool_buf_r1;
    std::vector<uint8_t> pool_has_r1;
    std::vector<Tile48BatchOut> pool_outs;

    std::vector<uint32_t> eval24_tids;
    std::vector<uint32_t> sleep24_tids;

    // A compound id remains available for motion classification/cache checks.
    // Only census recording expands it, for both total and per-soup counts.
    std::vector<std::vector<uint32_t>> certified_parts;
    std::vector<std::string> id_to_code;
    std::unordered_map<std::string, uint32_t> code_to_id;
    std::vector<uint64_t> id_counts;

    Pattern2D scratch_pat;

    uint32_t glider_code_id = UINT32_MAX;
    uint32_t block_code_id = UINT32_MAX;
    uint32_t blinker_code_id = UINT32_MAX;
    uint64_t stage_a_stabilized = 0;
    uint64_t stage_b_promoted = 0;
    bool defer_unknown_ash = false;
    struct DeferredAsh {
        Pattern2D pat;
        uint64_t h1 = 0;
        uint64_t soup_idx = 0;
        uint64_t bb64 = 0;
        uint32_t unique_idx = 0;
        bool is_sample = false;
        bool has_bb64 = false;
        bool verified_p2_stable = false;
    };
    std::vector<DeferredAsh> deferred_ash;
    uint64_t actual_samples = 0;
    std::vector<std::vector<std::pair<uint32_t, uint64_t>>> sample_local_counts;

    WorkerContext(const SoupConfig& c,
                  const RuleSpec& r,
                  const CompiledRule& cr,
                  const CpuFeatures& cf,
                  uint64_t n_samples)
        : cfg(c),
          rule(r),
          compiled(cr),
          cpu(cf),
#if defined(__GNUC__) || defined(__clang__)
          use_avx512(r.kind == RuleKind::B3S23 && cf.avx512f && cf.avx512bw &&
                     cf.avx512dq && cf.avx512vl && cf.avx2),
          use_tile24(use_avx512 || (r.kind == RuleKind::B3S23 && cf.avx2)),
#else
          use_avx512(false),
          use_tile24(false),
#endif
          parsed_sym(parse_soup_sym(c.symmetry)),
          ash_cache(32768),
          bb_cache(4096),
          actual_samples(n_samples),
          sample_local_counts(static_cast<size_t>(n_samples)) {
        const char* pa = std::getenv("GOLX_GPU_SOUP_PHASE_ATLAS");
        use_phase_atlas = c.use_gpu && pa && *pa == '1' && detail::phase_atlas::supported(r);
        prehash_prefix = c.seed;
        if (!prehash_prefix.empty() && prehash_prefix.front() == '@') {
            prehash_prefix.erase(0, 1);
        }
        uint64_t sh = 0x123456789abcdef0ULL;
        for (char ch : c.seed) {
            sh = splitmix64(sh ^ static_cast<uint8_t>(ch));
        }
        prng_seed_hash = sh;
        ash_cache.preseed(r, &cr);
        if (r.kind == RuleKind::B3S23) {
            glider_code_id = intern_code("xq4_153");
        block_code_id = intern_code("xs4_33");
        blinker_code_id = intern_code("xp2_7");
        }
    }

    uint32_t intern_code(const std::string& code) {
        auto it = code_to_id.find(code);
        if (it != code_to_id.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(id_to_code.size());
        id_to_code.push_back(code);
        id_counts.push_back(0);
        code_to_id.emplace(code, id);
        const bool p3 = code.starts_with("xp3_");
        const int joint_period = p3 ? 0 : soup_joint_clock::candidate_period(code);
        if (p3 || joint_period) {
            // Existing stationary P3+still convention is intentionally separate.
            // Strict-proper joint children have smaller period and keep their
            // own existing census convention when recursively interned.
            const auto parts = p3 ? soup_p3_companions::p3_with_still_companions(code,compiled)
                                  : soup_joint_clock::split(code,joint_period,compiled);
            if (!parts.empty()) {
                std::vector<uint32_t> leaves;
                for (const auto& child : parts) {
                    const uint32_t cid=intern_code(child);
                    if (cid<certified_parts.size() && !certified_parts[cid].empty()) {
                        const auto& more=certified_parts[cid];
                        leaves.insert(leaves.end(),more.begin(),more.end());
                    } else leaves.push_back(cid);
                }
                if (certified_parts.size()<=id) certified_parts.resize(size_t(id)+1);
                certified_parts[id]=std::move(leaves);
            }
        }
        return id;
    }

    inline void record_code_count(uint32_t id, uint64_t count) {
        if (id<certified_parts.size() && !certified_parts[id].empty()) {
            for (uint32_t leaf:certified_parts[id]) id_counts[leaf]+=count;
        } else id_counts[id]+=count;
    }
    inline void record_code_id(uint32_t id, uint64_t soup_idx, bool is_sample) {
        if (id<certified_parts.size() && !certified_parts[id].empty()) {
            for (uint32_t leaf:certified_parts[id]) record_atomic_id(leaf,soup_idx,is_sample);
        } else record_atomic_id(id,soup_idx,is_sample);
    }
    inline void record_atomic_id(uint32_t id, uint64_t soup_idx, bool is_sample) {
        ++id_counts[id];
        if (is_sample) {
            auto& vec = sample_local_counts[static_cast<size_t>(soup_idx)];
            for (auto& kv : vec) {
                if (kv.first == id) {
                    ++kv.second;
                    return;
                }
            }
            vec.emplace_back(id, 1);
        }
    }

    bool use_phase_atlas = false;
    std::array<uint32_t, std::size(detail::phase_atlas::names)> phase_atlas_ids{};

    uint32_t classify_pattern_slow(const Pattern2D& pat) {
        if (use_phase_atlas) {
            const int k = detail::phase_atlas::lookup(pat);
            if (k >= 0) {
                uint32_t& id1 = phase_atlas_ids[static_cast<unsigned>(k)];
                if (!id1) id1 = 1u + intern_code(detail::phase_atlas::names[k]);
                return id1 - 1;
            }
        }
        const int max_p = (cfg.max_gen >= 1024) ? 4096 : 1024;
        const std::string& code = ash_cache.get_or_encode(pat, rule, &compiled, max_p);
        return intern_code(code);
    }

    inline uint32_t classify_bb64(uint64_t bb, int w, int h,
                                  uint8_t flags = 0, uint16_t period = 0,
                                  int32_t dx = 0, int32_t dy = 0,
                                  int16_t env_l = 0, int16_t env_r = 0,
                                  int16_t env_t = 0, int16_t env_b = 0) {
        if (const BbEntry* e = bb_cache.find(bb)) {
            if (e->flags & 4u) {
                if (flags && (e->flags & flags) != flags) {
                    bb_cache.insert(bb, e->code_id, flags | 4u, period, dx, dy, env_l, env_r, env_t, env_b);
                }
                return e->code_id;
            }
        }
        scratch_pat.width = w;
        scratch_pat.height = h;
        scratch_pat.cells.clear();
        scratch_pat.lh_states.clear();
        uint64_t tmp = bb;
        while (tmp != 0) {
            const int bit = ctz64(tmp);
            scratch_pat.cells.emplace_back(bit & 7, bit >> 3);
            tmp &= (tmp - 1);
        }
        const uint32_t cid = classify_pattern_slow(scratch_pat);
        bb_cache.insert(bb, cid, flags | 4u, period, dx, dy, env_l, env_r, env_t, env_b);
        return cid;
    }

    inline void classify_or_defer_bb64(uint64_t bb, int w, int h,
                                       uint64_t soup_idx, bool is_sample,
                                       bool verified_p2_stable) {
        if (!defer_unknown_ash || verified_p2_stable) {
            // This terminal-board observation asks for immediate classification,
            // not a proof of this component's isolated period, drift or swept
            // envelope. Populate those fields only after actual motion detection.
            const uint32_t cid = classify_bb64(bb, w, h);
            record_code_id(cid, soup_idx, is_sample);
            return;
        }
        if (const BbEntry* e = bb_cache.find(bb)) {
            if (e->flags & 4u) {
                record_code_id(e->code_id, soup_idx, is_sample);
                return;
            }
        }
        scratch_pat.width = w;
        scratch_pat.height = h;
        scratch_pat.cells.clear();
        scratch_pat.lh_states.clear();
        uint64_t tmp = bb;
        while (tmp != 0) {
            const int bit = ctz64(tmp);
            scratch_pat.cells.emplace_back(bit & 7, bit >> 3);
            tmp &= (tmp - 1);
        }
        const uint64_t h1 = FastAshCache::canonical_hash(scratch_pat, rule.sym);
        if (auto hit = ash_cache.find(h1)) {
            const uint32_t cid = intern_code(std::string(*hit));
            bb_cache.insert(bb, cid, 4u, 2, 0, 0);
            record_code_id(cid, soup_idx, is_sample);
            return;
        }
        deferred_ash.push_back(DeferredAsh{
            scratch_pat, h1, soup_idx, bb, 0u, is_sample, true, false});
    }

    inline void classify_or_defer_pat(const Pattern2D& pat,
                                      uint64_t soup_idx, bool is_sample,
                                      bool verified_p2_stable = false) {
        if (!defer_unknown_ash || verified_p2_stable ||
            pat.width > 128 || pat.height > 128 || pat.cells.empty()) {
            record_code_id(classify_pattern_slow(pat), soup_idx, is_sample);
            return;
        }
        const uint64_t h1 = FastAshCache::canonical_hash(pat, rule.sym);
        if (auto hit = ash_cache.find(h1)) {
            record_code_id(intern_code(std::string(*hit)), soup_idx, is_sample);
            return;
        }
        deferred_ash.push_back(DeferredAsh{pat, h1, soup_idx, 0ULL, 0u, is_sample, false, false});
    }

    void extract_ash_64x64(const uint64_t rows[64], uint64_t soup_idx, bool verified_p2_stable = false) {
        const bool is_sample = (soup_idx < actual_samples);
        uint64_t rem[64];
        uint64_t active_rows_mask = 0;
        for (int y = 0; y < 64; ++y) {
            const uint64_t r = rows[y];
            rem[y] = r;
            if (r != 0) active_rows_mask |= (1ULL << y);
        }
        if (active_rows_mask == 0) return;
        if (verified_p2_stable && rule.kind == RuleKind::B3S23) {
            uint64_t nb = 0, nbl = 0;
            strip_blocks_blinkers_64(rem, nb, nbl);
            if (nb + nbl != 0) {
                for (uint64_t k = 0; k < nb; ++k) record_code_id(block_code_id, soup_idx, is_sample);
                for (uint64_t k = 0; k < nbl; ++k) record_code_id(blinker_code_id, soup_idx, is_sample);
                active_rows_mask = 0;
                for (int y = 0; y < 64; ++y) {
                    if (rem[y] != 0) active_rows_mask |= (1ULL << y);
                }
                if (active_rows_mask == 0) return;
            }
        }

        uint64_t hd[64] = {};
        uint64_t front[64] = {};
        uint64_t comp[64] = {};

        while (active_rows_mask != 0) {
            const int start_y = ctz64(active_rows_mask);
            while (rem[start_y] != 0) {
                const uint64_t seed = rem[start_y] & (~rem[start_y] + 1ULL);
                rem[start_y] ^= seed;
                if (rem[start_y] == 0) active_rows_mask &= ~(1ULL << start_y);

                int ay0 = std::max(0, start_y - 2);
                int ay1 = std::min(63, start_y + 2);
                int comp_min_y = start_y;
                int comp_max_y = start_y;

                front[start_y] = seed;
                comp[start_y] = seed;
                uint64_t comp_or_x = seed;
                int f_y0 = start_y, f_y1 = start_y;

                bool any_front = true;
                while (any_front) {
                    any_front = false;
                    int ny0 = 64, ny1 = -1;
                    for (int y = f_y0; y <= f_y1; ++y) {
                        const uint64_t r = front[y];
                        hd[y] = (r != 0) ? (r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2)) : 0ULL;
                        front[y] = 0;
                    }
                    const int scan0 = std::max(0, ay0);
                    const int scan1 = std::min(63, ay1);
                    for (int y = scan0; y <= scan1; ++y) {
                        uint64_t v = 0;
                        const int k0 = std::max(f_y0, y - 2);
                        const int k1 = std::min(f_y1, y + 2);
                        for (int k = k0; k <= k1; ++k) v |= hd[k];

                        const uint64_t nf = v & rem[y];
                        if (nf != 0) {
                            front[y] = nf;
                            rem[y] ^= nf;
                            if (rem[y] == 0) active_rows_mask &= ~(1ULL << y);
                            comp[y] |= nf;
                            comp_or_x |= nf;
                            any_front = true;
                            ny0 = std::min(ny0, y);
                            ny1 = std::max(ny1, y);
                            comp_min_y = std::min(comp_min_y, y);
                            comp_max_y = std::max(comp_max_y, y);
                        }
                    }
                    f_y0 = ny0;
                    f_y1 = ny1;
                    ay0 = ny0 - 2;
                    ay1 = ny1 + 2;
                }

                const int min_x = ctz64(comp_or_x);
                const int max_x = 63 - clz64(comp_or_x);
                const int w = max_x - min_x + 1;
                const int h = comp_max_y - comp_min_y + 1;

                if (w <= 8 && h <= 8) {
                    uint64_t bb = 0;
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        bb |= ((comp[y] >> min_x) & 0xFFULL) << ((y - comp_min_y) * 8);
                        comp[y] = 0;
                    }
                    classify_or_defer_bb64(bb, w, h, soup_idx, is_sample, verified_p2_stable);
                } else {
                    scratch_pat.width = w;
                    scratch_pat.height = h;
                    scratch_pat.cells.clear();
                    scratch_pat.lh_states.clear();
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        uint64_t r = comp[y];
                        comp[y] = 0;
                        while (r != 0) {
                            const int x = ctz64(r);
                            scratch_pat.cells.emplace_back(x - min_x, y - comp_min_y);
                            r &= (r - 1);
                        }
                    }
                    classify_or_defer_pat(scratch_pat, soup_idx, is_sample, verified_p2_stable);
                }
            }
        }
    }

    void extract_ash_128x128(const uint64_t rows[256],
                             int min_y_hint,
                             int max_y_hint,
                             uint64_t soup_idx,
                             bool verified_p2_stable = false) {
        const int y_lo = std::max(0, min_y_hint);
        const int y_hi = std::min(127, max_y_hint);
        if (y_lo > y_hi) return;

        uint64_t or_lo = 0, or_hi = 0;
        int real_y0 = 128, real_y1 = -1;
        for (int y = y_lo; y <= y_hi; ++y) {
            const uint64_t lo = rows[2 * y + 0];
            const uint64_t hi = rows[2 * y + 1];
            if ((lo | hi) != 0ULL) {
                or_lo |= lo;
                or_hi |= hi;
                if (real_y0 == 128) real_y0 = y;
                real_y1 = y;
            }
        }
        if ((or_lo | or_hi) == 0ULL) return;

        const int bx0 = (or_lo != 0ULL) ? ctz64(or_lo) : (64 + ctz64(or_hi));
        const int bx1 = (or_hi != 0ULL) ? (64 + (63 - clz64(or_hi))) : (63 - clz64(or_lo));
        if ((bx1 - bx0 + 1) <= 64 && (real_y1 - real_y0 + 1) <= 64) {
            uint64_t rows64[64]{};
            for (int y = real_y0; y <= real_y1; ++y) {
                const uint64_t lo = rows[2 * y + 0];
                const uint64_t hi = rows[2 * y + 1];
                uint64_t r64 = 0ULL;
                if (bx0 == 0) {
                    r64 = lo;
                } else if (bx0 < 64) {
                    r64 = (lo >> bx0) | (hi << (64 - bx0));
                } else {
                    r64 = hi >> (bx0 - 64);
                }
                rows64[y - real_y0] = r64;
            }
            extract_ash_64x64(rows64, soup_idx, verified_p2_stable);
            return;
        }

        const bool is_sample = (soup_idx < actual_samples);
        uint64_t rem_lo[128]{};
        uint64_t rem_hi[128]{};
        uint64_t act_lo = 0ULL;
        uint64_t act_hi = 0ULL;
        for (int y = real_y0; y <= real_y1; ++y) {
            const uint64_t lo = rows[2 * y + 0];
            const uint64_t hi = rows[2 * y + 1];
            rem_lo[y] = lo;
            rem_hi[y] = hi;
            if ((lo | hi) != 0ULL) {
                if (y < 64) act_lo |= (1ULL << y);
                else act_hi |= (1ULL << (y - 64));
            }
        }

        uint64_t hd_lo[128]{};
        uint64_t hd_hi[128]{};
        uint64_t front_lo[128]{};
        uint64_t front_hi[128]{};
        uint64_t comp_lo[128]{};
        uint64_t comp_hi[128]{};

        auto clear_act = [&](int y) {
            if (y < 64) act_lo &= ~(1ULL << y);
            else act_hi &= ~(1ULL << (y - 64));
        };

        while ((act_lo | act_hi) != 0ULL) {
            const int start_y = (act_lo != 0ULL) ? ctz64(act_lo) : (64 + ctz64(act_hi));
            while ((rem_lo[start_y] | rem_hi[start_y]) != 0ULL) {
                uint64_t seed_lo = 0ULL;
                uint64_t seed_hi = 0ULL;
                if (rem_lo[start_y] != 0ULL) {
                    seed_lo = rem_lo[start_y] & (~rem_lo[start_y] + 1ULL);
                    rem_lo[start_y] ^= seed_lo;
                } else {
                    seed_hi = rem_hi[start_y] & (~rem_hi[start_y] + 1ULL);
                    rem_hi[start_y] ^= seed_hi;
                }
                if ((rem_lo[start_y] | rem_hi[start_y]) == 0ULL) clear_act(start_y);

                int ay0 = std::max(real_y0, start_y - 2);
                int ay1 = std::min(real_y1, start_y + 2);
                int comp_min_y = start_y;
                int comp_max_y = start_y;

                front_lo[start_y] = seed_lo;
                front_hi[start_y] = seed_hi;
                comp_lo[start_y] = seed_lo;
                comp_hi[start_y] = seed_hi;
                uint64_t comp_or_lo = seed_lo;
                uint64_t comp_or_hi = seed_hi;
                int f_y0 = start_y, f_y1 = start_y;

                bool any_front = true;
                while (any_front) {
                    any_front = false;
                    int ny0 = 128, ny1 = -1;
                    for (int y = f_y0; y <= f_y1; ++y) {
                        const uint64_t lo = front_lo[y];
                        const uint64_t hi = front_hi[y];
                        if ((lo | hi) != 0ULL) {
                            hd_lo[y] = lo | (lo << 1) | (lo << 2) | (lo >> 1) | (lo >> 2) | (hi << 63) | (hi << 62);
                            hd_hi[y] = hi | (hi << 1) | (hi << 2) | (hi >> 1) | (hi >> 2) | (lo >> 63) | (lo >> 62);
                            front_lo[y] = 0ULL;
                            front_hi[y] = 0ULL;
                        } else {
                            hd_lo[y] = 0ULL;
                            hd_hi[y] = 0ULL;
                        }
                    }
                    const int scan0 = std::max(real_y0, ay0);
                    const int scan1 = std::min(real_y1, ay1);
                    for (int y = scan0; y <= scan1; ++y) {
                        uint64_t vlo = 0ULL, vhi = 0ULL;
                        const int k0 = std::max(f_y0, y - 2);
                        const int k1 = std::min(f_y1, y + 2);
                        for (int k = k0; k <= k1; ++k) {
                            vlo |= hd_lo[k];
                            vhi |= hd_hi[k];
                        }
                        const uint64_t nflo = vlo & rem_lo[y];
                        const uint64_t nfhi = vhi & rem_hi[y];
                        if ((nflo | nfhi) != 0ULL) {
                            front_lo[y] = nflo;
                            front_hi[y] = nfhi;
                            rem_lo[y] ^= nflo;
                            rem_hi[y] ^= nfhi;
                            if ((rem_lo[y] | rem_hi[y]) == 0ULL) clear_act(y);
                            comp_lo[y] |= nflo;
                            comp_hi[y] |= nfhi;
                            comp_or_lo |= nflo;
                            comp_or_hi |= nfhi;
                            any_front = true;
                            ny0 = std::min(ny0, y);
                            ny1 = std::max(ny1, y);
                            comp_min_y = std::min(comp_min_y, y);
                            comp_max_y = std::max(comp_max_y, y);
                        }
                    }
                    f_y0 = ny0;
                    f_y1 = ny1;
                    ay0 = ny0 - 2;
                    ay1 = ny1 + 2;
                }

                const int c_min_x = (comp_or_lo != 0ULL) ? ctz64(comp_or_lo) : (64 + ctz64(comp_or_hi));
                const int c_max_x = (comp_or_hi != 0ULL) ? (64 + (63 - clz64(comp_or_hi))) : (63 - clz64(comp_or_lo));
                const int w = c_max_x - c_min_x + 1;
                const int h = comp_max_y - comp_min_y + 1;

                if (w <= 8 && h <= 8) {
                    uint64_t bb = 0ULL;
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        uint64_t rbits = 0ULL;
                        if (c_min_x == 0) {
                            rbits = comp_lo[y];
                        } else if (c_min_x < 64) {
                            rbits = (comp_lo[y] >> c_min_x) | (comp_hi[y] << (64 - c_min_x));
                        } else {
                            rbits = comp_hi[y] >> (c_min_x - 64);
                        }
                        bb |= (rbits & 0xFFULL) << ((y - comp_min_y) * 8);
                        comp_lo[y] = 0ULL;
                        comp_hi[y] = 0ULL;
                    }
                    classify_or_defer_bb64(bb, w, h, soup_idx, is_sample, verified_p2_stable);
                } else {
                    scratch_pat.width = w;
                    scratch_pat.height = h;
                    scratch_pat.cells.clear();
                    scratch_pat.lh_states.clear();
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        uint64_t rlo = comp_lo[y];
                        uint64_t rhi = comp_hi[y];
                        comp_lo[y] = 0ULL;
                        comp_hi[y] = 0ULL;
                        while (rlo != 0ULL) {
                            const int x = ctz64(rlo);
                            scratch_pat.cells.emplace_back(x - c_min_x, y - comp_min_y);
                            rlo &= (rlo - 1ULL);
                        }
                        while (rhi != 0ULL) {
                            const int x = 64 + ctz64(rhi);
                            scratch_pat.cells.emplace_back(x - c_min_x, y - comp_min_y);
                            rhi &= (rhi - 1ULL);
                        }
                    }
                    classify_or_defer_pat(scratch_pat, soup_idx, is_sample, verified_p2_stable);
                }
            }
        }
    }

    template <int Words>
    void classify_packed_components(const uint64_t* rows, int y0, int y1, uint64_t idx, bool verified_p2) {
        const bool sample = idx < actual_samples;
        packed_components.for_each<Words>(rows, y0, y1,
            [&](int, int, int width, int height, uint64_t bb, const Pattern2D* p) {
                if (p) classify_or_defer_pat(*p, idx, sample, verified_p2);
                else classify_or_defer_bb64(bb, width, height, idx, sample, verified_p2);
            });
    }

    void extract_ash_256x256(const uint64_t* compact_rows,
                             int min_y,
                             int max_y,
                             uint64_t soup_idx,
                             bool verified_p2_stable = false) {
        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(255, max_y);
        if (y_lo > y_hi) return;

        uint64_t or_w[4]{};
        int real_y0 = 256, real_y1 = -1;
        for (int y = y_lo; y <= y_hi; ++y) {
            const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 4u;
            const uint64_t any = r[0] | r[1] | r[2] | r[3];
            if (any != 0ULL) {
                or_w[0] |= r[0];
                or_w[1] |= r[1];
                or_w[2] |= r[2];
                or_w[3] |= r[3];
                if (real_y0 == 256) real_y0 = y;
                real_y1 = y;
            }
        }
        if ((or_w[0] | or_w[1] | or_w[2] | or_w[3]) == 0ULL) return;

        int bx0 = 256, bx1 = -1;
        for (int w = 0; w < 4; ++w) {
            if (or_w[w] != 0ULL) {
                if (bx0 == 256) bx0 = w * 64 + ctz64(or_w[w]);
                bx1 = w * 64 + (63 - clz64(or_w[w]));
            }
        }

        auto extract_u64 = [](const uint64_t* r4, int x0) -> uint64_t {
            if (x0 >= 256) return 0ULL;
            const int w = x0 >> 6;
            const int bo = x0 & 63;
            if (bo == 0) return r4[w];
            uint64_t v = r4[w] >> bo;
            if (w + 1 < 4) v |= (r4[w + 1] << (64 - bo));
            return v;
        };

        const int bw = bx1 - bx0 + 1;
        const int bh = real_y1 - real_y0 + 1;
        if (bw <= 64 && bh <= 64) {
            uint64_t rows64[64]{};
            for (int y = real_y0; y <= real_y1; ++y) {
                const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 4u;
                rows64[y - real_y0] = extract_u64(r, bx0);
            }
            extract_ash_64x64(rows64, soup_idx, verified_p2_stable);
            return;
        }
        if (bw <= 128 && bh <= 128) {
            uint64_t rows128[256]{};
            for (int y = real_y0; y <= real_y1; ++y) {
                const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 4u;
                const int dy = y - real_y0;
                rows128[2 * dy + 0] = extract_u64(r, bx0);
                rows128[2 * dy + 1] = extract_u64(r, bx0 + 64);
            }
            extract_ash_128x128(rows128, 0, bh - 1, soup_idx, verified_p2_stable);
            return;
        }

        classify_packed_components<4>(compact_rows + static_cast<size_t>(real_y0 - min_y) * 4u,
                                      real_y0, real_y1, soup_idx, verified_p2_stable);
    }

    void extract_ash_512x512(const uint64_t* compact_rows,
                             int min_y,
                             int max_y,
                             uint64_t soup_idx,
                             bool verified_p2_stable = false) {
        if (max_y < min_y) return;
        const int y_lo = std::max(0, min_y);
        const int y_hi = std::min(511, max_y);
        if (y_lo > y_hi) return;

        uint64_t or_w[8]{};
        int real_y0 = 512, real_y1 = -1;
        for (int y = y_lo; y <= y_hi; ++y) {
            const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 8u;
            const uint64_t any = r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7];
            if (any != 0ULL) {
                for (int w = 0; w < 8; ++w) or_w[w] |= r[w];
                if (real_y0 == 512) real_y0 = y;
                real_y1 = y;
            }
        }
        if ((or_w[0] | or_w[1] | or_w[2] | or_w[3] | or_w[4] | or_w[5] | or_w[6] | or_w[7]) == 0ULL) return;

        int bx0 = 512, bx1 = -1;
        for (int w = 0; w < 8; ++w) {
            if (or_w[w] != 0ULL) {
                if (bx0 == 512) bx0 = w * 64 + ctz64(or_w[w]);
                bx1 = w * 64 + (63 - clz64(or_w[w]));
            }
        }

        auto extract_u64 = [](const uint64_t* r8, int x0) -> uint64_t {
            if (x0 >= 512) return 0ULL;
            const int w = x0 >> 6;
            const int bo = x0 & 63;
            if (bo == 0) return r8[w];
            uint64_t v = r8[w] >> bo;
            if (w + 1 < 8) v |= (r8[w + 1] << (64 - bo));
            return v;
        };

        const int bw = bx1 - bx0 + 1;
        const int bh = real_y1 - real_y0 + 1;
        if (bw <= 64 && bh <= 64) {
            uint64_t rows64[64]{};
            for (int y = real_y0; y <= real_y1; ++y) {
                const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 8u;
                rows64[y - real_y0] = extract_u64(r, bx0);
            }
            extract_ash_64x64(rows64, soup_idx, verified_p2_stable);
            return;
        }
        if (bw <= 128 && bh <= 128) {
            uint64_t rows128[256]{};
            for (int y = real_y0; y <= real_y1; ++y) {
                const uint64_t* r = compact_rows + static_cast<size_t>(y - min_y) * 8u;
                const int dy = y - real_y0;
                rows128[2 * dy + 0] = extract_u64(r, bx0);
                rows128[2 * dy + 1] = extract_u64(r, bx0 + 64);
            }
            extract_ash_128x128(rows128, 0, bh - 1, soup_idx, verified_p2_stable);
            return;
        }

        classify_packed_components<8>(compact_rows + static_cast<size_t>(real_y0 - min_y) * 8u,
                                      real_y0, real_y1, soup_idx, verified_p2_stable);
    }


    static inline void strip_blocks_blinkers_64(uint64_t rem[64], uint64_t& out_blocks, uint64_t& out_blinkers) {
        uint64_t d5[68]{};
        uint64_t d6[68]{};
        uint64_t d7[68]{};
        for (int y = 0; y < 64; ++y) {
            const uint64_t r = rem[y];
            if (r == 0) continue;
            const uint64_t v5 = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
            d5[y + 2] = v5;
            d6[y + 2] = v5 | (r >> 3); // bit x covers [x-2 .. x+3] (6 bits)
            d7[y + 2] = v5 | (r >> 3) | (r >> 4); // bit x covers [x-2 .. x+4] (7 bits)
        }
        uint64_t n_blocks = 0, n_blinkers = 0;
        // 2x2 blocks
        for (int y = 0; y < 63; ++y) {
            const uint64_t b2 = rem[y] & (rem[y] >> 1) & rem[y + 1] & (rem[y + 1] >> 1);
            if (b2 == 0) continue;
            const uint64_t r0 = rem[y], r1 = rem[y + 1];
            const uint64_t bad0 = (r0 << 2) | (r0 << 1) | (r0 >> 2) | (r0 >> 3);
            const uint64_t bad1 = (r1 << 2) | (r1 << 1) | (r1 >> 2) | (r1 >> 3);
            const uint64_t iso = b2 & ~bad0 & ~bad1 & ~d6[y] & ~d6[y + 1] & ~d6[y + 4] & ~d6[y + 5];
            if (iso != 0) {
                n_blocks += static_cast<uint64_t>(fast_popcnt64(iso));
                const uint64_t clr = iso | (iso << 1);
                rem[y] &= ~clr;
                rem[y + 1] &= ~clr;
                // Note: since halo is empty (Chebyshev 2), clearing these bits won't make any remaining pattern falsely match a blinker/block!
                // Wait: what if a nearby non-block pattern had distance >= 3? d5/d6/d7 already saw it, OR clearing updates d5/d6/d7 only makes halo *smaller* (no false matches? Wait: if object B was 3 cells away from block A, B's halo doesn't include A anyway!).
            }
        }
        // 3x1 horizontal blinkers
        for (int y = 0; y < 64; ++y) {
            const uint64_t r = rem[y];
            const uint64_t h3 = r & (r >> 1) & (r >> 2);
            if (h3 == 0) continue;
            const uint64_t bad = (r << 2) | (r << 1) | (r >> 3) | (r >> 4);
            const uint64_t iso = h3 & ~bad & ~d7[y] & ~d7[y + 1] & ~d7[y + 3] & ~d7[y + 4];
            if (iso != 0) {
                n_blinkers += static_cast<uint64_t>(fast_popcnt64(iso));
                const uint64_t clr = iso | (iso << 1) | (iso << 2);
                rem[y] &= ~clr;
            }
        }
        // 1x3 vertical blinkers
        for (int y = 0; y < 62; ++y) {
            const uint64_t v3 = rem[y] & rem[y + 1] & rem[y + 2];
            if (v3 == 0) continue;
            auto bad_v = [](uint64_t rv) -> uint64_t { return (rv << 2) | (rv << 1) | (rv >> 1) | (rv >> 2); };
            const uint64_t iso = v3 & ~bad_v(rem[y]) & ~bad_v(rem[y + 1]) & ~bad_v(rem[y + 2])
                                    & ~d5[y] & ~d5[y + 1] & ~d5[y + 5] & ~d5[y + 6];
            if (iso != 0) {
                n_blinkers += static_cast<uint64_t>(fast_popcnt64(iso));
                rem[y] &= ~iso;
                rem[y + 1] &= ~iso;
                rem[y + 2] &= ~iso;
            }
        }
        out_blocks = n_blocks;
        out_blinkers = n_blinkers;
    }

    void extract_fast_comps_64(const uint64_t rows[64],
                               int64_t origin_x,
                               int64_t origin_y,
                               const uint64_t* active_tile_rows = nullptr) {
        uint64_t rem[64];
        uint64_t active_rows_mask = 0;
        for (int y = 0; y < 64; ++y) {
            const uint64_t r = rows[y];
            rem[y] = r;
            if (r != 0) active_rows_mask |= (1ULL << y);
        }
        uint64_t hd[64] = {};
        uint64_t front[64] = {};
        uint64_t comp[64] = {};

        while (active_rows_mask != 0) {
            const int start_y = ctz64(active_rows_mask);
            while (rem[start_y] != 0) {
                const uint64_t seed = rem[start_y] & (~rem[start_y] + 1ULL);
                rem[start_y] ^= seed;
                if (rem[start_y] == 0) active_rows_mask &= ~(1ULL << start_y);

                int ay0 = std::max(0, start_y - 2);
                int ay1 = std::min(63, start_y + 2);
                int comp_min_y = start_y;
                int comp_max_y = start_y;

                front[start_y] = seed;
                comp[start_y] = seed;
                uint64_t comp_or_x = seed;
                int f_y0 = start_y, f_y1 = start_y;

                bool any_front = true;
                while (any_front) {
                    any_front = false;
                    int ny0 = 64, ny1 = -1;
                    for (int y = f_y0; y <= f_y1; ++y) {
                        const uint64_t r = front[y];
                        hd[y] = (r != 0) ? (r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2)) : 0ULL;
                        front[y] = 0;
                    }
                    const int scan0 = std::max(0, ay0);
                    const int scan1 = std::min(63, ay1);
                    for (int y = scan0; y <= scan1; ++y) {
                        uint64_t v = 0;
                        const int k0 = std::max(f_y0, y - 2);
                        const int k1 = std::min(f_y1, y + 2);
                        for (int k = k0; k <= k1; ++k) v |= hd[k];

                        const uint64_t nf = v & rem[y];
                        if (nf != 0) {
                            front[y] = nf;
                            rem[y] ^= nf;
                            if (rem[y] == 0) active_rows_mask &= ~(1ULL << y);
                            comp[y] |= nf;
                            comp_or_x |= nf;
                            any_front = true;
                            ny0 = std::min(ny0, y);
                            ny1 = std::max(ny1, y);
                            comp_min_y = std::min(comp_min_y, y);
                            comp_max_y = std::max(comp_max_y, y);
                        }
                    }
                    f_y0 = ny0;
                    f_y1 = ny1;
                    ay0 = ny0 - 2;
                    ay1 = ny1 + 2;
                }

                const int min_x = ctz64(comp_or_x);
                const int max_x = 63 - clz64(comp_or_x);
                const int w = max_x - min_x + 1;
                const int h = comp_max_y - comp_min_y + 1;

                FastComp fc;
                fc.min_x = origin_x + min_x;
                fc.min_y = origin_y + comp_min_y;
                fc.max_x = origin_x + max_x;
                fc.max_y = origin_y + comp_max_y;

                uint64_t hit_act = (active_tile_rows == nullptr) ? 1ULL : 0ULL;
                if (w <= 8 && h <= 8) {
                    uint64_t bb = 0;
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        if (active_tile_rows) hit_act |= (comp[y] & active_tile_rows[y]);
                        bb |= ((comp[y] >> min_x) & 0xFFULL) << ((y - comp_min_y) * 8);
                        comp[y] = 0;
                    }
                    fc.is_8x8 = true;
                    fc.bb = bb;
                } else {
                    if (comp_pats_used >= comp_pats.size()) comp_pats.emplace_back();
                    Pattern2D& p = comp_pats[comp_pats_used];
                    p.width = w;
                    p.height = h;
                    p.cells.clear();
                    p.lh_states.clear();
                    for (int y = comp_min_y; y <= comp_max_y; ++y) {
                        uint64_t r = comp[y];
                        if (active_tile_rows) hit_act |= (r & active_tile_rows[y]);
                        comp[y] = 0;
                        while (r != 0) {
                            const int x = ctz64(r);
                            p.cells.emplace_back(x - min_x, y - comp_min_y);
                            r &= (r - 1);
                        }
                    }
                    fc.is_8x8 = false;
                    fc.pat_idx = static_cast<uint32_t>(comp_pats_used++);
                }
                fc.in_active_tile = (hit_act != 0);
                fast_comps.push_back(fc);
            }
        }
    }

    void extract_fast_comps_48(const FastSparseGrid48& g) {
        fast_comps.clear();
        comp_pats_used = 0;
        int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
        if (!g.bounding_box(min_x, min_y, max_x, max_y)) return;

        if ((max_x - min_x + 1) <= 64 && (max_y - min_y + 1) <= 64) {
            uint64_t rows[64]{};
            uint64_t act_rows[64]{};
            for (const Tile48& t : g.tiles) {
                if (t.pop == 0) continue;
                const int64_t bx = static_cast<int64_t>(t.tx) * 48 - min_x;
                const int64_t by = static_cast<int64_t>(t.ty) * 48 - min_y;
                for (int y = 0; y < 48; ++y) {
                    uint64_t r = t.rows[0][y];
                    if (r == 0) continue;
                    const int64_t gy = by + y;
                    if (bx >= 0 && bx <= 16) {
                        const uint64_t shifted = r << bx;
                        rows[gy] |= shifted;
                        if (t.active) act_rows[gy] |= shifted;
                    } else {
                        while (r != 0) {
                            const int lx = ctz64(r);
                            const uint64_t bit = 1ULL << (bx + lx);
                            rows[gy] |= bit;
                            if (t.active) act_rows[gy] |= bit;
                            r &= (r - 1);
                        }
                    }
                }
            }
            extract_fast_comps_64(rows, min_x, min_y, act_rows);
            return;
        }

        // Zero-allocation sparse 48x48 tile flood-fill
        rem_tiles_buf.clear();
        for (const Tile48& t : g.tiles) {
            if (t.pop == 0) continue;
            rem_tiles_buf.emplace_back();
            RemTile48& rt = rem_tiles_buf.back();
            rt.tx = t.tx;
            rt.ty = t.ty;
            std::memcpy(rt.rows, t.rows[0], sizeof(rt.rows));
            rt.empty = false;
            rt.is_active = t.active ? 1 : 0;
        }

        size_t bcap = 64;
        while (bcap < rem_tiles_buf.size() * 2 + 16) bcap <<= 1;
        rem_buckets_buf.assign(bcap, -1);
        rem_keys_buf.assign(bcap, 0);
        const size_t bmask = bcap - 1;

        for (uint32_t i = 0; i < static_cast<uint32_t>(rem_tiles_buf.size()); ++i) {
            const uint64_t k = FastSparseGrid48::pack_key(rem_tiles_buf[i].tx, rem_tiles_buf[i].ty);
            size_t pos = static_cast<size_t>(splitmix64(k)) & bmask;
            while (rem_buckets_buf[pos] >= 0) pos = (pos + 1) & bmask;
            rem_buckets_buf[pos] = static_cast<int32_t>(i);
            rem_keys_buf[pos] = k;
        }

        auto find_rem = [&](int32_t tx, int32_t ty) -> int32_t {
            const uint64_t k = FastSparseGrid48::pack_key(tx, ty);
            size_t pos = static_cast<size_t>(splitmix64(k)) & bmask;
            while (true) {
                const int32_t idx = rem_buckets_buf[pos];
                if (idx < 0) return -1;
                if (rem_keys_buf[pos] == k) return idx;
                pos = (pos + 1) & bmask;
            }
        };

        const size_t n_rt = rem_tiles_buf.size();
        front_tiles_buf.resize(n_rt);
        next_front_tiles_buf.resize(n_rt);
        comp_tiles_buf.resize(n_rt);
        in_front_buf.assign(n_rt, 0);
        in_next_front_buf.assign(n_rt, 0);
        in_comp_buf.assign(n_rt, 0);

        for (uint32_t seed_tid = 0; seed_tid < static_cast<uint32_t>(n_rt); ++seed_tid) {
            while (!rem_tiles_buf[seed_tid].empty) {
                RemTile48& st = rem_tiles_buf[seed_tid];
                int seed_y = -1;
                uint64_t seed_bit = 0;
                for (int y = 0; y < 48; ++y) {
                    if (st.rows[y] != 0) {
                        seed_y = y;
                        seed_bit = st.rows[y] & (~st.rows[y] + 1ULL);
                        st.rows[y] ^= seed_bit;
                        break;
                    }
                }
                if (seed_y < 0) {
                    st.empty = true;
                    break;
                }

                front_list_buf.clear();
                comp_list_buf.clear();

                std::memset(front_tiles_buf[seed_tid].rows, 0, sizeof(front_tiles_buf[seed_tid].rows));
                front_tiles_buf[seed_tid].rows[seed_y] = seed_bit;
                in_front_buf[seed_tid] = 1;
                front_list_buf.push_back(seed_tid);

                std::memset(comp_tiles_buf[seed_tid].rows, 0, sizeof(comp_tiles_buf[seed_tid].rows));
                comp_tiles_buf[seed_tid].rows[seed_y] = seed_bit;
                in_comp_buf[seed_tid] = 1;
                comp_list_buf.push_back(seed_tid);

                while (!front_list_buf.empty()) {
                    next_front_list_buf.clear();
                    for (uint32_t ftid : front_list_buf) {
                        const RemTile48& ft = front_tiles_buf[ftid];
                        const int32_t ftx = rem_tiles_buf[ftid].tx;
                        const int32_t fty = rem_tiles_buf[ftid].ty;

                        // 48 bits + 2 padding each side = 52 bits; 48 rows + 4 = 52 rows
                        uint64_t dil[52]{};
                        for (int y = 0; y < 48; ++y) {
                            const uint64_t row = ft.rows[y];
                            if (row == 0) continue;
                            const uint64_t r = row << 2;
                            const uint64_t hd = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
                            dil[y + 0] |= hd;
                            dil[y + 1] |= hd;
                            dil[y + 2] |= hd;
                            dil[y + 3] |= hd;
                            dil[y + 4] |= hd;
                        }

                        for (int dy = -1; dy <= 1; ++dy) {
                            const int ry0 = (dy == -1) ? 0 : (dy == 0 ? 2 : 50);
                            const int ry_cnt = (dy == 0) ? 48 : 2;
                            const int dst_y0 = (dy == -1) ? 46 : 0;

                            for (int dx = -1; dx <= 1; ++dx) {
                                const int32_t ntid_s = find_rem(ftx + dx, fty + dy);
                                if (ntid_s < 0) continue;
                                const uint32_t ntid = static_cast<uint32_t>(ntid_s);
                                RemTile48& rt = rem_tiles_buf[ntid];
                                if (rt.empty) continue;

                                for (int i = 0; i < ry_cnt; ++i) {
                                    const uint64_t row64 = dil[ry0 + i];
                                    if (row64 == 0) continue;
                                    uint64_t mask48 = 0;
                                    if (dx == -1) {
                                        mask48 = (row64 & 3ULL) << 46;
                                    } else if (dx == 0) {
                                        mask48 = (row64 >> 2) & kMask48;
                                    } else {
                                        mask48 = (row64 >> 50) & 3ULL;
                                    }
                                    const int ty_row = dst_y0 + i;
                                    const uint64_t hit = mask48 & rt.rows[ty_row];
                                    if (hit != 0) {
                                        rt.rows[ty_row] ^= hit;
                                        if (!in_next_front_buf[ntid]) {
                                            in_next_front_buf[ntid] = 1;
                                            std::memset(next_front_tiles_buf[ntid].rows, 0,
                                                        sizeof(next_front_tiles_buf[ntid].rows));
                                            next_front_list_buf.push_back(ntid);
                                        }
                                        next_front_tiles_buf[ntid].rows[ty_row] |= hit;
                                        if (!in_comp_buf[ntid]) {
                                            in_comp_buf[ntid] = 1;
                                            std::memset(comp_tiles_buf[ntid].rows, 0,
                                                        sizeof(comp_tiles_buf[ntid].rows));
                                            comp_list_buf.push_back(ntid);
                                        }
                                        comp_tiles_buf[ntid].rows[ty_row] |= hit;
                                    }
                                }
                            }
                        }
                        in_front_buf[ftid] = 0;
                    }
                    front_list_buf.swap(next_front_list_buf);
                    front_tiles_buf.swap(next_front_tiles_buf);
                    for (uint32_t id : front_list_buf) {
                        in_front_buf[id] = 1;
                        in_next_front_buf[id] = 0;
                    }
                }

                int64_t cx0 = std::numeric_limits<int64_t>::max();
                int64_t cy0 = std::numeric_limits<int64_t>::max();
                int64_t cx1 = std::numeric_limits<int64_t>::min();
                int64_t cy1 = std::numeric_limits<int64_t>::min();
                bool any_active = false;

                for (uint32_t ctid : comp_list_buf) {
                    any_active |= (rem_tiles_buf[ctid].is_active != 0);
                    const int64_t bx = static_cast<int64_t>(rem_tiles_buf[ctid].tx) * 48;
                    const int64_t by = static_cast<int64_t>(rem_tiles_buf[ctid].ty) * 48;
                    const RemTile48& ct = comp_tiles_buf[ctid];
                    uint64_t or_x = 0;
                    for (int y = 0; y < 48; ++y) {
                        const uint64_t r = ct.rows[y];
                        if (r == 0) continue;
                        or_x |= r;
                        const int64_t gy = by + y;
                        cy0 = std::min(cy0, gy);
                        cy1 = std::max(cy1, gy);
                    }
                    if (or_x != 0) {
                        cx0 = std::min(cx0, bx + ctz64(or_x));
                        cx1 = std::max(cx1, bx + (63 - clz64(or_x)));
                    }
                }

                const int64_t cw = cx1 - cx0 + 1;
                const int64_t ch = cy1 - cy0 + 1;
                FastComp fc;
                fc.min_x = cx0;
                fc.min_y = cy0;
                fc.max_x = cx1;
                fc.max_y = cy1;
                fc.in_active_tile = any_active;

                if (cw <= 8 && ch <= 8) {
                    uint64_t bb = 0;
                    for (uint32_t ctid : comp_list_buf) {
                        in_comp_buf[ctid] = 0;
                        const int64_t bx = static_cast<int64_t>(rem_tiles_buf[ctid].tx) * 48;
                        const int64_t by = static_cast<int64_t>(rem_tiles_buf[ctid].ty) * 48;
                        const RemTile48& ct = comp_tiles_buf[ctid];
                        for (int y = 0; y < 48; ++y) {
                            uint64_t r = ct.rows[y];
                            if (r == 0) continue;
                            const int ry = static_cast<int>(by + y - cy0);
                            while (r != 0) {
                                const int lx = ctz64(r);
                                const int rx = static_cast<int>(bx + lx - cx0);
                                bb |= (1ULL << (ry * 8 + rx));
                                r &= (r - 1);
                            }
                        }
                    }
                    fc.is_8x8 = true;
                    fc.bb = bb;
                } else {
                    abs_cells_scratch.clear();
                    for (uint32_t ctid : comp_list_buf) {
                        in_comp_buf[ctid] = 0;
                        const int64_t bx = static_cast<int64_t>(rem_tiles_buf[ctid].tx) * 48;
                        const int64_t by = static_cast<int64_t>(rem_tiles_buf[ctid].ty) * 48;
                        const RemTile48& ct = comp_tiles_buf[ctid];
                        for (int y = 0; y < 48; ++y) {
                            uint64_t r = ct.rows[y];
                            while (r != 0) {
                                const int lx = ctz64(r);
                                abs_cells_scratch.emplace_back(bx + lx, by + y);
                                r &= (r - 1);
                            }
                        }
                    }
                    std::sort(abs_cells_scratch.begin(), abs_cells_scratch.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
                              });
                    if (comp_pats_used >= comp_pats.size()) comp_pats.emplace_back();
                    Pattern2D& p = comp_pats[comp_pats_used];
                    p.width = static_cast<int>(cw);
                    p.height = static_cast<int>(ch);
                    p.cells.clear();
                    p.lh_states.clear();
                    p.cells.reserve(abs_cells_scratch.size());
                    for (const auto& c : abs_cells_scratch) {
                        p.cells.emplace_back(static_cast<int>(c.first - cx0),
                                             static_cast<int>(c.second - cy0));
                    }
                    fc.is_8x8 = false;
                    fc.pat_idx = static_cast<uint32_t>(comp_pats_used++);
                }
                fast_comps.push_back(fc);
            }
        }
    }

    static inline void strip_blocks_blinkers_24_int(uint32_t rem[24], uint64_t& out_blocks, uint64_t& out_blinkers) {
        uint32_t d5[28]{}, d6[28]{}, d7[28]{};
        for (int y = 0; y < 24; ++y) {
            const uint32_t r = rem[y];
            if (r == 0) continue;
            const uint32_t v5 = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
            d5[y + 2] = v5;
            d6[y + 2] = v5 | (r >> 3);
            d7[y + 2] = v5 | (r >> 3) | (r >> 4);
        }
        uint64_t nb = 0, nbl = 0;
        constexpr uint32_t kIntMask2 = 0x001FFFFCU;
        for (int y = 2; y <= 20; ++y) {
            const uint32_t b2 = rem[y] & (rem[y] >> 1) & rem[y + 1] & (rem[y + 1] >> 1) & kIntMask2;
            if (b2 == 0) continue;
            const uint32_t r0 = rem[y], r1 = rem[y + 1];
            const uint32_t bad0 = (r0 << 2) | (r0 << 1) | (r0 >> 2) | (r0 >> 3);
            const uint32_t bad1 = (r1 << 2) | (r1 << 1) | (r1 >> 2) | (r1 >> 3);
            const uint32_t iso = b2 & ~bad0 & ~bad1 & ~d6[y] & ~d6[y + 1] & ~d6[y + 4] & ~d6[y + 5];
            if (iso != 0) {
                nb += static_cast<uint64_t>(__builtin_popcount(iso));
                const uint32_t clr = iso | (iso << 1);
                rem[y] &= ~clr;
                rem[y + 1] &= ~clr;
            }
        }
        constexpr uint32_t kIntMask3 = 0x000FFFFCU;
        for (int y = 2; y <= 21; ++y) {
            const uint32_t r = rem[y];
            const uint32_t h3 = r & (r >> 1) & (r >> 2) & kIntMask3;
            if (h3 == 0) continue;
            const uint32_t bad = (r << 2) | (r << 1) | (r >> 3) | (r >> 4);
            const uint32_t iso = h3 & ~bad & ~d7[y] & ~d7[y + 1] & ~d7[y + 3] & ~d7[y + 4];
            if (iso != 0) {
                nbl += static_cast<uint64_t>(__builtin_popcount(iso));
                const uint32_t clr = iso | (iso << 1) | (iso << 2);
                rem[y] &= ~clr;
            }
        }
        constexpr uint32_t kIntMask1 = 0x003FFFFCU;
        for (int y = 2; y <= 19; ++y) {
            const uint32_t v3 = rem[y] & rem[y + 1] & rem[y + 2] & kIntMask1;
            if (v3 == 0) continue;
            auto bv = [](uint32_t rv) -> uint32_t { return (rv << 2) | (rv << 1) | (rv >> 1) | (rv >> 2); };
            const uint32_t iso = v3 & ~bv(rem[y]) & ~bv(rem[y + 1]) & ~bv(rem[y + 2])
                                    & ~d5[y] & ~d5[y + 1] & ~d5[y + 5] & ~d5[y + 6];
            if (iso != 0) {
                nbl += static_cast<uint64_t>(__builtin_popcount(iso));
                rem[y] &= ~iso;
                rem[y + 1] &= ~iso;
                rem[y + 2] &= ~iso;
            }
        }
        out_blocks += nb;
        out_blinkers += nbl;
    }

    void extract_fast_comps_24(const FastSparseGrid24& g, bool use_r1 = false, uint64_t* out_blocks = nullptr, uint64_t* out_blinkers = nullptr) {
        fast_comps.clear();
        comp_pats_used = 0;
        int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
        if (!g.bounding_box(min_x, min_y, max_x, max_y, use_r1)) return;

        if ((max_x - min_x + 1) <= 64 && (max_y - min_y + 1) <= 64) {
            uint64_t rows[64]{};
            uint64_t act_rows[64]{};
            for (const Tile24& t : g.tiles) {
                if (t.pop == 0 && !use_r1) continue;
                const int64_t bx = static_cast<int64_t>(t.tx) * 24 - min_x;
                const int64_t by = static_cast<int64_t>(t.ty) * 24 - min_y;
                for (int y = 0; y < 24; ++y) {
                    const uint64_t r = static_cast<uint64_t>(((use_r1 ? t.r1[4 + y] : t.row[4 + y]) >> 4) & 0xFFFFFFU);
                    if (r == 0) continue;
                    const int64_t gy = by + y;
                    const uint64_t shifted = (bx >= 0) ? (r << bx) : (r >> (-bx));
                    rows[gy] |= shifted;
                    if (t.active) act_rows[gy] |= shifted;
                }
            }
            extract_fast_comps_64(rows, min_x, min_y, act_rows);
            return;
        }

        // Zero-hash O(1) sparse 24x24 tile flood-fill via g.tiles[orig].nbr[d]
        rem_tiles24_buf.clear();
        rem_buckets_buf.assign(g.tiles.size(), -1);
        rem_keys_buf.clear();
        for (uint32_t gi = 0; gi < static_cast<uint32_t>(g.tiles.size()); ++gi) {
            const Tile24& t = g.tiles[gi];
            if (t.pop == 0 && !use_r1) continue;
            uint32_t any = 0;
            if (use_r1) {
                for (int y = 0; y < 24; ++y) any |= t.r1[4 + y];
                if (any == 0) continue;
            }
            const int32_t ri = static_cast<int32_t>(rem_tiles24_buf.size());
            rem_tiles24_buf.emplace_back();
            RemTile24& rt = rem_tiles24_buf.back();
            rt.tx = t.tx;
            rt.ty = t.ty;
            for (int y = 0; y < 24; ++y) rt.rows[y] = ((use_r1 ? t.r1[4 + y] : t.row[4 + y]) >> 4) & 0xFFFFFFU;
            if (out_blocks != nullptr) {
                strip_blocks_blinkers_24_int(rt.rows, *out_blocks, *out_blinkers);
                uint32_t rem_or = 0;
                for (int y = 0; y < 24; ++y) rem_or |= rt.rows[y];
                if (rem_or == 0) { rem_tiles24_buf.pop_back(); continue; }
            }
            rt.empty = false;
            rt.is_active = t.active ? 1 : 0;
            rem_buckets_buf[gi] = ri;
            rem_keys_buf.push_back(gi);
        }

        const size_t n_rt = rem_tiles24_buf.size();
        front_tiles24_buf.resize(n_rt);
        next_front_tiles24_buf.resize(n_rt);
        comp_tiles24_buf.resize(n_rt);
        in_front_buf.assign(n_rt, 0);
        in_next_front_buf.assign(n_rt, 0);
        in_comp_buf.assign(n_rt, 0);

        for (uint32_t seed_tid = 0; seed_tid < static_cast<uint32_t>(n_rt); ++seed_tid) {
            while (!rem_tiles24_buf[seed_tid].empty) {
                RemTile24& st = rem_tiles24_buf[seed_tid];
                int seed_y = -1;
                uint32_t seed_bit = 0;
                for (int y = 0; y < 24; ++y) {
                    if (st.rows[y] != 0) {
                        seed_y = y;
                        seed_bit = st.rows[y] & (~st.rows[y] + 1U);
                        st.rows[y] ^= seed_bit;
                        break;
                    }
                }
                if (seed_y < 0) {
                    st.empty = true;
                    break;
                }

                // Fast single-tile Moore flood-fill (most components stay inside seed_tid)
                uint32_t l_fr[24]{}, l_cm[24]{};
                l_fr[seed_y] = seed_bit;
                l_cm[seed_y] = seed_bit;
                int lf_y0 = seed_y, lf_y1 = seed_y;
                int lc_y0 = seed_y, lc_y1 = seed_y;
                uint32_t lc_or_x = seed_bit;
                bool spill_nbr = false;
                const Tile24& g_st = g.tiles[rem_keys_buf[seed_tid]];
                const bool has_w = (g_st.nbr[3] >= 0 && rem_buckets_buf[g_st.nbr[3]] >= 0);
                const bool has_e = (g_st.nbr[4] >= 0 && rem_buckets_buf[g_st.nbr[4]] >= 0);
                const bool has_n = (g_st.nbr[1] >= 0 && rem_buckets_buf[g_st.nbr[1]] >= 0) ||
                                   (g_st.nbr[0] >= 0 && rem_buckets_buf[g_st.nbr[0]] >= 0) ||
                                   (g_st.nbr[2] >= 0 && rem_buckets_buf[g_st.nbr[2]] >= 0);
                const bool has_s = (g_st.nbr[6] >= 0 && rem_buckets_buf[g_st.nbr[6]] >= 0) ||
                                   (g_st.nbr[5] >= 0 && rem_buckets_buf[g_st.nbr[5]] >= 0) ||
                                   (g_st.nbr[7] >= 0 && rem_buckets_buf[g_st.nbr[7]] >= 0);
                while (lf_y0 <= lf_y1) {
                    uint32_t hd[28]{};
                    uint32_t hd_or = 0;
                    for (int y = lf_y0; y <= lf_y1; ++y) {
                        const uint32_t r = l_fr[y];
                        if (r == 0) continue;
                        const uint32_t r2 = r << 2;
                        const uint32_t h = r2 | (r2 << 1) | (r2 >> 1) | (r2 << 2) | (r2 >> 2);
                        hd_or |= h;
                        hd[y + 0] |= h; hd[y + 1] |= h; hd[y + 2] |= h; hd[y + 3] |= h; hd[y + 4] |= h;
                        l_fr[y] = 0;
                    }
                    if ((has_w && (hd_or & 3U) != 0) ||
                        (has_e && (hd_or >> 26) != 0) ||
                        (has_n && (hd[0] | hd[1]) != 0) ||
                        (has_s && (hd[26] | hd[27]) != 0)) {
                        spill_nbr = true;
                        break;
                    }
                    int n_y0 = 24, n_y1 = -1;
                    const int sc0 = std::max(0, lf_y0 - 2);
                    const int sc1 = std::min(23, lf_y1 + 2);
                    for (int y = sc0; y <= sc1; ++y) {
                        const uint32_t m24 = (hd[y + 2] >> 2) & 0xFFFFFFU;
                        const uint32_t nf = m24 & st.rows[y];
                        if (nf != 0) {
                            st.rows[y] ^= nf;
                            l_fr[y] = nf;
                            l_cm[y] |= nf;
                            lc_or_x |= nf;
                            n_y0 = std::min(n_y0, y); n_y1 = std::max(n_y1, y);
                            lc_y0 = std::min(lc_y0, y); lc_y1 = std::max(lc_y1, y);
                        }
                    }
                    lf_y0 = n_y0; lf_y1 = n_y1;
                }
                if (!spill_nbr) {
                    const int lx0 = ctz32(lc_or_x);
                    const int lx1 = 31 - clz32(lc_or_x);
                    const int cw = lx1 - lx0 + 1;
                    const int ch = lc_y1 - lc_y0 + 1;
                    const int64_t bx = static_cast<int64_t>(st.tx) * 24;
                    const int64_t by = static_cast<int64_t>(st.ty) * 24;
                    FastComp fc;
                    fc.min_x = bx + lx0; fc.min_y = by + lc_y0;
                    fc.max_x = bx + lx1; fc.max_y = by + lc_y1;
                    fc.in_active_tile = (st.is_active != 0);
                    if (cw <= 8 && ch <= 8) {
                        uint64_t bb = 0;
                        for (int y = lc_y0; y <= lc_y1; ++y) {
                            bb |= static_cast<uint64_t>((l_cm[y] >> lx0) & 0xFFU) << ((y - lc_y0) * 8);
                        }
                        fc.is_8x8 = true; fc.bb = bb;
                    } else {
                        if (comp_pats_used >= comp_pats.size()) comp_pats.emplace_back();
                        Pattern2D& p = comp_pats[comp_pats_used];
                        p.width = cw; p.height = ch; p.cells.clear(); p.lh_states.clear();
                        for (int y = lc_y0; y <= lc_y1; ++y) {
                            uint32_t rv = l_cm[y];
                            while (rv != 0) {
                                const int x = ctz32(rv); rv &= (rv - 1);
                                p.cells.push_back({x - lx0, y - lc_y0});
                            }
                        }
                        fc.is_8x8 = false; fc.pat_idx = comp_pats_used++;
                    }
                    fast_comps.push_back(fc);
                    continue;
                }

                front_list_buf.clear();
                comp_list_buf.clear();

                std::memcpy(front_tiles24_buf[seed_tid].rows, l_cm, sizeof(l_cm));
                in_front_buf[seed_tid] = 1;
                front_list_buf.push_back(seed_tid);

                std::memcpy(comp_tiles24_buf[seed_tid].rows, l_cm, sizeof(l_cm));
                in_comp_buf[seed_tid] = 1;
                comp_list_buf.push_back(seed_tid);

                while (!front_list_buf.empty()) {
                    next_front_list_buf.clear();
                    for (uint32_t ftid : front_list_buf) {
                        const RemTile24& ft = front_tiles24_buf[ftid];
                        const int32_t ftx = rem_tiles24_buf[ftid].tx;
                        const int32_t fty = rem_tiles24_buf[ftid].ty;

                        // 24 bits + 2 padding each side = 28 bits; 24 rows + 4 = 28 rows
                        uint32_t dil[28]{};
                        uint32_t dil_or = 0;
                        for (int y = 0; y < 24; ++y) {
                            const uint32_t row = ft.rows[y];
                            if (row == 0) continue;
                            const uint32_t r = row << 2;
                            const uint32_t hd = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
                            dil_or |= hd;
                            dil[y + 0] |= hd;
                            dil[y + 1] |= hd;
                            dil[y + 2] |= hd;
                            dil[y + 3] |= hd;
                            dil[y + 4] |= hd;
                        }
                        const bool hit_w = (dil_or & 3U) != 0;
                        const bool hit_e = (dil_or >> 26) != 0;
                        const bool hit_n = (dil[0] | dil[1]) != 0;
                        const bool hit_s = (dil[26] | dil[27]) != 0;
                        const Tile24& g_ft = g.tiles[rem_keys_buf[ftid]];
                        (void)ftx; (void)fty;
                        static constexpr int8_t kDxyToNbr[3][3] = {
                            {0, 1, 2},
                            {3, -1, 4},
                            {5, 6, 7}
                        };

                        for (int dy = -1; dy <= 1; ++dy) {
                            if (dy == -1 && !hit_n) continue;
                            if (dy == 1 && !hit_s) continue;
                            const int ry0 = (dy == -1) ? 0 : (dy == 0 ? 2 : 26);
                            const int ry_cnt = (dy == 0) ? 24 : 2;
                            const int dst_y0 = (dy == -1) ? 22 : 0;

                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == -1 && !hit_w) continue;
                                if (dx == 1 && !hit_e) continue;
                                int32_t ntid_s = -1;
                                if (dx == 0 && dy == 0) {
                                    ntid_s = static_cast<int32_t>(ftid);
                                } else {
                                    const int32_t gni = g_ft.nbr[kDxyToNbr[dy + 1][dx + 1]];
                                    if (gni >= 0) ntid_s = rem_buckets_buf[static_cast<uint32_t>(gni)];
                                }
                                if (ntid_s < 0) continue;
                                const uint32_t ntid = static_cast<uint32_t>(ntid_s);
                                RemTile24& rt = rem_tiles24_buf[ntid];
                                if (rt.empty) continue;

                                for (int i = 0; i < ry_cnt; ++i) {
                                    const uint32_t row32 = dil[ry0 + i];
                                    if (row32 == 0) continue;
                                    uint32_t mask24 = 0;
                                    if (dx == -1) {
                                        mask24 = (row32 & 3U) << 22;
                                    } else if (dx == 0) {
                                        mask24 = (row32 >> 2) & 0xFFFFFFU;
                                    } else {
                                        mask24 = (row32 >> 26) & 3U;
                                    }
                                    const int ty_row = dst_y0 + i;
                                    const uint32_t hit = mask24 & rt.rows[ty_row];
                                    if (hit != 0) {
                                        rt.rows[ty_row] ^= hit;
                                        if (!in_next_front_buf[ntid]) {
                                            in_next_front_buf[ntid] = 1;
                                            std::memset(next_front_tiles24_buf[ntid].rows, 0,
                                                        sizeof(next_front_tiles24_buf[ntid].rows));
                                            next_front_list_buf.push_back(ntid);
                                        }
                                        next_front_tiles24_buf[ntid].rows[ty_row] |= hit;
                                        if (!in_comp_buf[ntid]) {
                                            in_comp_buf[ntid] = 1;
                                            std::memset(comp_tiles24_buf[ntid].rows, 0,
                                                        sizeof(comp_tiles24_buf[ntid].rows));
                                            comp_list_buf.push_back(ntid);
                                        }
                                        comp_tiles24_buf[ntid].rows[ty_row] |= hit;
                                    }
                                }
                            }
                        }
                        in_front_buf[ftid] = 0;
                    }
                    front_list_buf.swap(next_front_list_buf);
                    front_tiles24_buf.swap(next_front_tiles24_buf);
                    for (uint32_t id : front_list_buf) {
                        in_front_buf[id] = 1;
                        in_next_front_buf[id] = 0;
                    }
                }

                int64_t cx0 = std::numeric_limits<int64_t>::max();
                int64_t cy0 = std::numeric_limits<int64_t>::max();
                int64_t cx1 = std::numeric_limits<int64_t>::min();
                int64_t cy1 = std::numeric_limits<int64_t>::min();
                bool any_active = false;

                for (uint32_t ctid : comp_list_buf) {
                    any_active |= (rem_tiles24_buf[ctid].is_active != 0);
                    const int64_t bx = static_cast<int64_t>(rem_tiles24_buf[ctid].tx) * 24;
                    const int64_t by = static_cast<int64_t>(rem_tiles24_buf[ctid].ty) * 24;
                    const RemTile24& ct = comp_tiles24_buf[ctid];
                    uint32_t or_x = 0;
                    for (int y = 0; y < 24; ++y) {
                        const uint32_t r = ct.rows[y];
                        if (r == 0) continue;
                        or_x |= r;
                        const int64_t gy = by + y;
                        cy0 = std::min(cy0, gy);
                        cy1 = std::max(cy1, gy);
                    }
                    if (or_x != 0) {
                        cx0 = std::min(cx0, bx + ctz32(or_x));
                        cx1 = std::max(cx1, bx + (31 - clz32(or_x)));
                    }
                }

                const int64_t cw = cx1 - cx0 + 1;
                const int64_t ch = cy1 - cy0 + 1;
                FastComp fc;
                fc.min_x = cx0;
                fc.min_y = cy0;
                fc.max_x = cx1;
                fc.max_y = cy1;
                fc.in_active_tile = any_active;

                if (cw <= 8 && ch <= 8) {
                    uint64_t bb = 0;
                    for (uint32_t ctid : comp_list_buf) {
                        in_comp_buf[ctid] = 0;
                        const int64_t bx = static_cast<int64_t>(rem_tiles24_buf[ctid].tx) * 24;
                        const int64_t by = static_cast<int64_t>(rem_tiles24_buf[ctid].ty) * 24;
                        const RemTile24& ct = comp_tiles24_buf[ctid];
                        for (int y = 0; y < 24; ++y) {
                            uint32_t r = ct.rows[y];
                            if (r == 0) continue;
                            const int ry = static_cast<int>(by + y - cy0);
                            while (r != 0) {
                                const int lx = ctz32(r);
                                const int rx = static_cast<int>(bx + lx - cx0);
                                bb |= (1ULL << (ry * 8 + rx));
                                r &= (r - 1);
                            }
                        }
                    }
                    fc.is_8x8 = true;
                    fc.bb = bb;
                } else {
                    abs_cells_scratch.clear();
                    for (uint32_t ctid : comp_list_buf) {
                        in_comp_buf[ctid] = 0;
                        const int64_t bx = static_cast<int64_t>(rem_tiles24_buf[ctid].tx) * 24;
                        const int64_t by = static_cast<int64_t>(rem_tiles24_buf[ctid].ty) * 24;
                        const RemTile24& ct = comp_tiles24_buf[ctid];
                        for (int y = 0; y < 24; ++y) {
                            uint32_t r = ct.rows[y];
                            while (r != 0) {
                                const int lx = ctz32(r);
                                abs_cells_scratch.emplace_back(bx + lx, by + y);
                                r &= (r - 1);
                            }
                        }
                    }
                    std::sort(abs_cells_scratch.begin(), abs_cells_scratch.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
                              });
                    if (comp_pats_used >= comp_pats.size()) comp_pats.emplace_back();
                    Pattern2D& p = comp_pats[comp_pats_used];
                    p.width = static_cast<int>(cw);
                    p.height = static_cast<int>(ch);
                    p.cells.clear();
                    p.lh_states.clear();
                    p.cells.reserve(abs_cells_scratch.size());
                    for (const auto& c : abs_cells_scratch) {
                        p.cells.emplace_back(static_cast<int>(c.first - cx0),
                                             static_cast<int>(c.second - cy0));
                    }
                    fc.is_8x8 = false;
                    fc.pat_idx = static_cast<uint32_t>(comp_pats_used++);
                }
                fast_comps.push_back(fc);
            }
        }
    }

    struct PeriodEnv {
        SparseTileGrid::PeriodInfo pi{};
        int64_t ex0 = 0;
        int64_t ex1 = 0;
        int64_t ey0 = 0;
        int64_t ey1 = 0;
    };

    PeriodEnv detect_period_fast(const Pattern2D& pat, int max_period, bool allow_sparse = true) {
        if (pat.cells.empty()) {
            return PeriodEnv{SparseTileGrid::PeriodInfo{true, 1, 0, 0, true, false}, 0, 0, 0, 0};
        }
        if (pat.width <= 40 && pat.height <= 40) {
            uint64_t rows[64]{};
            uint64_t next_rows[64]{};
            uint64_t gen0_rows[40]{};
            const int ox = 12;
            const int oy = 12;
            for (const auto& c : pat.cells) {
                rows[oy + c.second] |= (1ULL << (ox + c.first));
                gen0_rows[c.second] |= (1ULL << c.first);
            }
            const int gen0_w = pat.width;
            const int gen0_h = pat.height;
            int64_t ux0 = 0, ux1 = static_cast<int64_t>(gen0_w - 1);
            int64_t uy0 = 0, uy1 = static_cast<int64_t>(gen0_h - 1);
            int64_t acc_dx = 0;
            int64_t acc_dy = 0;
            bool fell_back = false;

            for (int t = 1; t <= max_period; ++t) {
                compiled.step_64x64(rows, next_rows);

                int min_x = 64, max_x = -1, min_y = 64, max_y = -1;
                uint64_t or_x = 0;
                for (int y = 0; y < 64; ++y) {
                    const uint64_t r = next_rows[y];
                    if (r != 0) {
                        if (min_y == 64) min_y = y;
                        max_y = y;
                        or_x |= r;
                    }
                }
                if (or_x == 0) {
                    return PeriodEnv{SparseTileGrid::PeriodInfo{true, 1, 0, 0, true, false}, 0, 0, 0, 0};
                }
                min_x = ctz64(or_x);
                max_x = 63 - clz64(or_x);
                const int w = max_x - min_x + 1;
                const int h = max_y - min_y + 1;

                if (w > 56 || h > 56) {
                    fell_back = true;
                    break;
                }

                if (w == gen0_w && h == gen0_h) {
                    bool match = true;
                    for (int y = 0; y < h; ++y) {
                        if ((next_rows[min_y + y] >> min_x) != gen0_rows[y]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        SparseTileGrid::PeriodInfo pi;
                        pi.periodic = true;
                        pi.period = t;
                        pi.dx = acc_dx + (min_x - ox);
                        pi.dy = acc_dy + (min_y - oy);
                        return PeriodEnv{pi, ux0, ux1, uy0, uy1};
                    }
                }

                ux0 = std::min(ux0, acc_dx + (min_x - ox));
                ux1 = std::max(ux1, acc_dx + (max_x - ox));
                uy0 = std::min(uy0, acc_dy + (min_y - oy));
                uy1 = std::max(uy1, acc_dy + (max_y - oy));

                if (min_x <= 2 || max_x >= 61 || min_y <= 2 || max_y >= 61) {
                    if (w > 40 || h > 40) {
                        fell_back = true;
                        break;
                    }
                    std::memset(rows, 0, sizeof(rows));
                    for (int y = 0; y < h; ++y) {
                        rows[oy + y] = (next_rows[min_y + y] >> min_x) << ox;
                    }
                    acc_dx += (min_x - ox);
                    acc_dy += (min_y - oy);
                } else {
                    std::memcpy(rows, next_rows, sizeof(rows));
                }
            }
            if (!fell_back) {
                SparseTileGrid::PeriodInfo pi;
                pi.pathological = true;
                return PeriodEnv{pi, 0, 0, 0, 0};
            }
        }

        if (!allow_sparse) {
            SparseTileGrid::PeriodInfo pi;
            pi.pathological = true;
            return PeriodEnv{pi, 0, 0, 0, 0};
        }
        SparseTileGrid g(&compiled);
        g.load_pattern(pat, 0, 0);
        const auto pi = g.detect_period_or_ship(compiled, max_period, max_period);
        if (!pi.periodic || pi.empty || pi.pathological) {
            return PeriodEnv{pi, 0, 0, 0, 0};
        }
        int64_t ux0 = 0, ux1 = static_cast<int64_t>(std::max(0, pat.width - 1));
        int64_t uy0 = 0, uy1 = static_cast<int64_t>(std::max(0, pat.height - 1));
        if (pi.period > 1) {
            SparseTileGrid g2(&compiled);
            g2.load_pattern(pat, 0, 0);
            for (int t = 1; t < pi.period; ++t) {
                g2.step(compiled, 1);
                int64_t bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
                if (g2.bounding_box(bx0, by0, bx1, by1)) {
                    ux0 = std::min(ux0, bx0);
                    ux1 = std::max(ux1, bx1);
                    uy0 = std::min(uy0, by0);
                    uy1 = std::max(uy1, by1);
                }
            }
        }
        return PeriodEnv{pi, ux0, ux1, uy0, uy1};
    }

    struct StatBox {
        int64_t x0, x1, y0, y1;
    };
    struct MoverInfo {
        int64_t x0, x1, y0, y1;
        int64_t p, dx, dy;
    };
    std::vector<StatBox> stat_boxes_scratch;
    std::vector<MoverInfo> movers_scratch;

    bool check_fast_comps_stabilized(int large_max_p = 256,
                                     const std::vector<PeeledGlider>* peeled = nullptr,
                                     int tg = 0,
                                     bool* peeled_collision = nullptr) {
        if (peeled_collision) *peeled_collision = false;
        stat_boxes_scratch.clear();
        movers_scratch.clear();

        for (const FastComp& fc : fast_comps) {
            if (!fc.in_active_tile) {
                stat_boxes_scratch.push_back(StatBox{fc.min_x, fc.max_x, fc.min_y, fc.max_y});
                continue;
            }
            if (fc.is_8x8) {
                if (const BbEntry* e = bb_cache.find(fc.bb)) {
                    if (e->flags & 2u) return false;
                    if (e->flags & 1u) {
                        const int64_t ex0 = fc.min_x + e->env_l;
                        const int64_t ex1 = fc.min_x + e->env_r;
                        const int64_t ey0 = fc.min_y + e->env_t;
                        const int64_t ey1 = fc.min_y + e->env_b;
                        if (e->dx == 0 && e->dy == 0) {
                            stat_boxes_scratch.push_back(StatBox{ex0, ex1, ey0, ey1});
                        } else {
                            movers_scratch.push_back(MoverInfo{ex0, ex1, ey0, ey1,
                                                               e->period, e->dx, e->dy});
                        }
                        continue;
                    }
                }
                // Build scratch_pat for bb
                scratch_pat.width = static_cast<int>(fc.max_x - fc.min_x + 1);
                scratch_pat.height = static_cast<int>(fc.max_y - fc.min_y + 1);
                scratch_pat.cells.clear();
                scratch_pat.lh_states.clear();
                uint64_t tmp = fc.bb;
                while (tmp != 0) {
                    const int bit = ctz64(tmp);
                    scratch_pat.cells.emplace_back(bit & 7, bit >> 3);
                    tmp &= (tmp - 1);
                }
                auto pe = detect_period_fast(scratch_pat, 256, false);
                const auto& pi = pe.pi;
                if (!pi.periodic || pi.empty || pi.pathological) {
                    bb_cache.insert(fc.bb, 0, 2u);
                    return false;
                }
                const int16_t el = static_cast<int16_t>(std::clamp<int64_t>(pe.ex0, -32768, 32767));
                const int16_t er = static_cast<int16_t>(std::clamp<int64_t>(pe.ex1, -32768, 32767));
                const int16_t et = static_cast<int16_t>(std::clamp<int64_t>(pe.ey0, -32768, 32767));
                const int16_t eb = static_cast<int16_t>(std::clamp<int64_t>(pe.ey1, -32768, 32767));
                classify_bb64(fc.bb, scratch_pat.width, scratch_pat.height,
                              1u, static_cast<uint16_t>(pi.period),
                              static_cast<int32_t>(pi.dx), static_cast<int32_t>(pi.dy),
                              el, er, et, eb);
                const int64_t ex0 = fc.min_x + pe.ex0;
                const int64_t ex1 = fc.min_x + pe.ex1;
                const int64_t ey0 = fc.min_y + pe.ey0;
                const int64_t ey1 = fc.min_y + pe.ey1;
                if (pi.dx == 0 && pi.dy == 0) {
                    stat_boxes_scratch.push_back(StatBox{ex0, ex1, ey0, ey1});
                } else {
                    movers_scratch.push_back(MoverInfo{ex0, ex1, ey0, ey1,
                                                       pi.period, pi.dx, pi.dy});
                }
            } else {
                const Pattern2D& pat = comp_pats[fc.pat_idx];
                auto pe = detect_period_fast(pat, large_max_p, large_max_p >= 256);
                const auto& pi = pe.pi;
                if (!pi.periodic || pi.empty || pi.pathological) {
                    return false;
                }
                const int64_t ex0 = fc.min_x + pe.ex0;
                const int64_t ex1 = fc.min_x + pe.ex1;
                const int64_t ey0 = fc.min_y + pe.ey0;
                const int64_t ey1 = fc.min_y + pe.ey1;
                if (pi.dx == 0 && pi.dy == 0) {
                    stat_boxes_scratch.push_back(StatBox{ex0, ex1, ey0, ey1});
                } else {
                    movers_scratch.push_back(MoverInfo{ex0, ex1, ey0, ey1,
                                                       pi.period, pi.dx, pi.dy});
                }
            }
        }

        if (movers_scratch.empty() && (!peeled || peeled->empty())) return true;

        auto check_all_collisions = [&]() -> bool {
            for (const auto& m : movers_scratch) {
                for (const auto& sb : stat_boxes_scratch) {
                    const bool sep = (m.dx > 0 && m.x0 > sb.x1 + 3) ||
                                     (m.dx < 0 && m.x1 < sb.x0 - 3) ||
                                     (m.dy > 0 && m.y0 > sb.y1 + 3) ||
                                     (m.dy < 0 && m.y1 < sb.y0 - 3);
                    if (!sep) return false;
                }
            }
            for (size_t i = 0; i < movers_scratch.size(); ++i) {
                const auto& a = movers_scratch[i];
                for (size_t j = i + 1; j < movers_scratch.size(); ++j) {
                    const auto& b = movers_scratch[j];
                    const int64_t rdx = a.dx * b.p - b.dx * a.p;
                    const int64_t rdy = a.dy * b.p - b.dy * a.p;
                    if (rdx == 0 && rdy == 0) continue;
                    const bool sep = (rdx > 0 && a.x0 > b.x1 + 3) ||
                                     (rdx < 0 && a.x1 < b.x0 - 3) ||
                                     (rdy > 0 && a.y0 > b.y1 + 3) ||
                                     (rdy < 0 && a.y1 < b.y0 - 3);
                    if (!sep) return false;
                }
            }
            return true;
        };

        if (!check_all_collisions()) return false;

        if (peeled && !peeled->empty()) {
            for (const PeeledGlider& pg : *peeled) {
                const int64_t steps = static_cast<int64_t>(tg - pg.gen_peeled) >> 2;
                const int64_t px0 = pg.x0 + steps * pg.dx;
                const int64_t py0 = pg.y0 + steps * pg.dy;
                const int64_t gx0 = std::min(px0, px0 + pg.dx);
                const int64_t gx1 = std::max(px0 + 2, px0 + 2 + pg.dx);
                const int64_t gy0 = std::min(py0, py0 + pg.dy);
                const int64_t gy1 = std::max(py0 + 2, py0 + 2 + pg.dy);
                movers_scratch.push_back(MoverInfo{gx0, gx1, gy0, gy1, 4, pg.dx, pg.dy});
            }
            if (!check_all_collisions()) {
                if (peeled_collision) *peeled_collision = true;
                return false;
            }
        }
        return true;
    }

    void finish_stage_b_grid(FastSparseGrid48& g, bool already_extracted = false, bool verified_p2_stable = false) {
        const uint64_t soup_idx = g.soup_idx;
        const bool is_sample = (soup_idx < actual_samples);

        if (!already_extracted) {
            int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
            if (!g.bounding_box(min_x, min_y, max_x, max_y)) {
                g.reset();
                return;
            }
            if ((max_x - min_x + 1) <= 64 && (max_y - min_y + 1) <= 64) {
                uint64_t rows[64]{};
                for (const Tile48& t : g.tiles) {
                    if (t.pop == 0) continue;
                    const int64_t bx = static_cast<int64_t>(t.tx) * 48 - min_x;
                    const int64_t by = static_cast<int64_t>(t.ty) * 48 - min_y;
                    for (int y = 0; y < 48; ++y) {
                        uint64_t r = t.rows[0][y];
                        if (r == 0) continue;
                        const int64_t gy = by + y;
                        if (bx >= 0 && bx <= 16) {
                            rows[gy] |= (r << bx);
                        } else {
                            while (r != 0) {
                                const int lx = ctz64(r);
                                rows[gy] |= (1ULL << (bx + lx));
                                r &= (r - 1);
                            }
                        }
                    }
                }
                extract_ash_64x64(rows, soup_idx, g.active_tiles.empty());
                g.reset();
                return;
            }
            extract_fast_comps_48(g);
        }

        for (const FastComp& fc : fast_comps) {
            if (fc.is_8x8) {
                classify_or_defer_bb64(fc.bb,
                                       static_cast<int>(fc.max_x - fc.min_x + 1),
                                       static_cast<int>(fc.max_y - fc.min_y + 1),
                                       soup_idx, is_sample, verified_p2_stable);
            } else {
                classify_or_defer_pat(comp_pats[fc.pat_idx], soup_idx, is_sample, verified_p2_stable);
            }
        }
        g.reset();
    }

    void step1_grid48(FastSparseGrid48& g) {
        if (g.active_tiles.empty()) {
            g.gen += 1;
            g.has_prev_odd = true;
            g.pop_hist[g.pop_count++ & 31] = g.live_pop;
            return;
        }
        for (size_t i = 0; i < g.active_tiles.size(); ++i) {
            const uint32_t tid = g.active_tiles[i];
            const uint8_t rw = g.tiles[tid].rim_wm;
            if (rw == 0) continue;
            const int32_t tx = g.tiles[tid].tx;
            const int32_t ty = g.tiles[tid].ty;
            uint32_t m = rw;
            while (m != 0) {
                const int d = ctz32(m);
                m &= (m - 1);
                const int32_t ni = g.tiles[tid].nbr[d];
                if (ni >= 0) {
                    if (!g.tiles[static_cast<uint32_t>(ni)].queued) {
                        g.mark_active(static_cast<uint32_t>(ni));
                    }
                } else {
                    const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    g.mark_active(nidx);
                }
            }
        }

        const size_t n_act = g.active_tiles.size();
        struct Step48Out {
            uint32_t tid = 0;
            uint64_t next_rows[48]{};
            uint64_t prev_rows[48]{};
            uint64_t diff_all = 0;
            uint64_t diff_n = 0;
            uint64_t diff_s = 0;
            uint64_t v_all = 0;
            uint64_t v_n = 0;
            uint64_t v_s = 0;
            uint32_t pop = 0;
        };
        std::vector<Step48Out> outs(n_act);
        static const uint64_t kZero48[48] = {};

        for (size_t i = 0; i < n_act; ++i) {
            const uint32_t tid = g.active_tiles[i];
            Tile48& t = g.tiles[tid];
            t.queued = false;
            auto get_r = [&](int d) -> const uint64_t* {
                const int32_t ni = t.nbr[d];
                return (ni >= 0) ? g.tiles[static_cast<uint32_t>(ni)].rows[0] : kZero48;
            };
            const uint64_t* nw = get_r(0);
            const uint64_t* n  = get_r(1);
            const uint64_t* ne = get_r(2);
            const uint64_t* w  = get_r(3);
            const uint64_t* e  = get_r(4);
            const uint64_t* sw = get_r(5);
            const uint64_t* s  = get_r(6);
            const uint64_t* se = get_r(7);

            uint64_t src[64]{};
            uint64_t dst[64]{};
            for (int y = 0; y < 8; ++y) {
                src[y] = ((nw[40 + y] >> 40) & 0xFFULL) | (n[40 + y] << 8) | ((ne[40 + y] & 0xFFULL) << 56);
                src[56 + y] = ((sw[y] >> 40) & 0xFFULL) | (s[y] << 8) | ((se[y] & 0xFFULL) << 56);
            }
            for (int y = 0; y < 48; ++y) {
                src[8 + y] = ((w[y] >> 40) & 0xFFULL) | (t.rows[0][y] << 8) | ((e[y] & 0xFFULL) << 56);
            }
            compiled.step_64x64(src, dst);

            Step48Out& o = outs[i];
            o.tid = tid;
            for (int y = 0; y < 48; ++y) {
                const uint64_t r0 = t.rows[0][y];
                const uint64_t nv = (dst[8 + y] >> 8) & kMask48;
                o.prev_rows[y] = r0;
                o.next_rows[y] = nv;
                o.pop += fast_popcnt64(nv);
                const uint64_t d = nv ^ r0;
                const uint64_t both = nv | r0;
                o.diff_all |= d;
                o.v_all |= both;
                if (y < 8) { o.diff_n |= d; o.v_n |= both; }
                if (y >= 40) { o.diff_s |= d; o.v_s |= both; }
            }
        }

        g.next_active_tiles.clear();
        for (size_t i = 0; i < n_act; ++i) {
            const Step48Out& o = outs[i];
            Tile48& t = g.tiles[o.tid];
            if (o.diff_all == 0) {
                if (!t.queued) t.active = false;
                continue;
            }
            for (int y = 0; y < 48; ++y) {
                t.rows[0][y] = o.next_rows[y];
                t.rows[1][y] = o.prev_rows[y];
            }
            g.live_pop += static_cast<int64_t>(o.pop) - static_cast<int64_t>(t.pop);
            t.pop = o.pop;

            uint8_t vwm = 0;
            if (o.v_n & 0xFFULL) vwm |= (1u << 0);
            if (o.v_n != 0) vwm |= (1u << 1);
            if ((o.v_n >> 40) & 0xFFULL) vwm |= (1u << 2);
            if (o.v_all & 0xFFULL) vwm |= (1u << 3);
            if ((o.v_all >> 40) & 0xFFULL) vwm |= (1u << 4);
            if (o.v_s & 0xFFULL) vwm |= (1u << 5);
            if (o.v_s != 0) vwm |= (1u << 6);
            if ((o.v_s >> 40) & 0xFFULL) vwm |= (1u << 7);
            t.rim_wm = vwm;
            g.mark_next_active(o.tid);

            uint8_t wm = 0;
            if (o.diff_n & 0xFFULL) wm |= (1u << 0);
            if (o.diff_n != 0) wm |= (1u << 1);
            if ((o.diff_n >> 40) & 0xFFULL) wm |= (1u << 2);
            if (o.diff_all & 0xFFULL) wm |= (1u << 3);
            if ((o.diff_all >> 40) & 0xFFULL) wm |= (1u << 4);
            if (o.diff_s & 0xFFULL) wm |= (1u << 5);
            if (o.diff_s != 0) wm |= (1u << 6);
            if ((o.diff_s >> 40) & 0xFFULL) wm |= (1u << 7);
            if (wm != 0) {
                const int32_t tx = t.tx;
                const int32_t ty = t.ty;
                int32_t nbr_copy[8];
                std::memcpy(nbr_copy, t.nbr, sizeof(nbr_copy));
                for (int d = 0; d < 8; ++d) {
                    if (wm & (1u << d)) {
                        const int32_t ni = nbr_copy[d];
                        if (ni >= 0) {
                            if (g.tiles[static_cast<uint32_t>(ni)].pop != 0 || (vwm & (1u << d)) != 0) {
                                g.mark_next_active(static_cast<uint32_t>(ni));
                            }
                        } else if (vwm & (1u << d)) {
                            const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                            g.mark_next_active(nidx);
                        }
                    }
                }
            }
        }
        g.active_tiles.swap(g.next_active_tiles);
        g.gen += 1;
        g.has_prev_odd = true;
        g.pop_hist[g.pop_count++ & 31] = g.live_pop;
    }

    detail::forest::Cache orbit_forest_cache;
    std::vector<detail::forest::Actor> forest_actors;
    uint64_t forest_attempts=0,forest_accepts=0;
    bool finish_certified_forest(FastSparseGrid48& g) {
        static const bool enabled=[](){const char*e=std::getenv("GOLX_GPU_SOUP_FOREST");return e && *e=='1';}();
        if(!enabled || !cfg.use_gpu || g.gen || !g.has_prev_odd || defer_unknown_ash ||
           g.live_pop<1 || g.live_pop>96 || rule.lut[0])return false;
        ++forest_attempts;
        extract_fast_comps_48(g);
        if(fast_comps.empty() || fast_comps.size()>20)return false;
        forest_actors.clear();
        for(const auto& fc:fast_comps){
            if(!fc.is_8x8)return false;
            auto orbit=orbit_forest_cache.get(fc.bb,compiled);
            if(!orbit.p)return false;
            detail::forest::Actor a{fc.min_x,fc.min_y,orbit};
            for(const auto&prev:forest_actors)
                if(!detail::forest::permanently_separate(prev,a))return false;
            forest_actors.push_back(a);
        }
        ++forest_accepts;
        finish_stage_b_grid(g,true);
        return true;
    }

    template <int NLanes>
    void step_stage_b_pool_once() {
        pool_pending.clear();
        for (int s = 0; s < kStageBPoolSize; ++s) {
            FastSparseGrid48& g = stage_b_pool[s];
            if (!g.in_use) continue;
            if (finish_certified_forest(g)) continue;
            const int rem_gens = cfg.max_gen - g.total_gen();
            if (rem_gens <= 0 || g.active_tiles.empty() || g.live_pop == 0) {
                finish_stage_b_grid(g, false);
                continue;
            }
            if (rem_gens < 8) {
                for (int step = 0; step < rem_gens; ++step) {
                    step1_grid48(g);
                }
                finish_stage_b_grid(g, false);
                continue;
            }
            // Sound transitive 8-cell rim pre-wake before 8-gen batch
            for (size_t i = 0; i < g.active_tiles.size(); ++i) {
                const uint32_t tid = g.active_tiles[i];
                const uint8_t rw = g.tiles[tid].rim_wm;
                if (rw == 0) continue;
                const int32_t tx = g.tiles[tid].tx;
                const int32_t ty = g.tiles[tid].ty;
                uint32_t m = rw;
                while (m != 0) {
                    const int d = ctz32(m);
                    m &= (m - 1);
                    const int32_t ni = g.tiles[tid].nbr[d];
                    if (ni >= 0) {
                        if (!g.tiles[static_cast<uint32_t>(ni)].queued) {
                            g.mark_active(static_cast<uint32_t>(ni));
                        }
                    } else {
                        const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                        g.mark_active(nidx);
                    }
                }
            }
            g.next_active_tiles.clear();
            for (uint32_t tid : g.active_tiles) {
                pool_pending.push_back(PendingTile{s, tid});
            }
        }

        const size_t total_tiles = pool_pending.size();
        if (total_tiles > 0) {
            const size_t n_batches = (total_tiles + NLanes - 1) / NLanes;
            const size_t c_words = n_batches * 64 * NLanes;
            const size_t r1_words = n_batches * 48 * NLanes;
            if (pool_buf_c.size() < c_words) pool_buf_c.resize(c_words);
            if (pool_buf_r1.size() < r1_words) pool_buf_r1.resize(r1_words);
            if (pool_has_r1.size() < n_batches * NLanes) pool_has_r1.resize(n_batches * NLanes);
            if (pool_outs.size() < n_batches) pool_outs.resize(n_batches);

            static const uint64_t kZero48[48] = {};

            // Phase A: Pack ALL active tiles across the pool
            for (size_t b = 0; b < n_batches; ++b) {
                uint64_t* dst = pool_buf_c.data() + b * 64 * NLanes;
                uint64_t* dst_r1 = pool_buf_r1.data() + b * 48 * NLanes;
                uint8_t* dst_has_r1 = pool_has_r1.data() + b * NLanes;
                const size_t count = std::min<size_t>(NLanes, total_tiles - b * NLanes);

                for (size_t l = 0; l < count; ++l) {
                    const PendingTile pt = pool_pending[b * NLanes + l];
                    const FastSparseGrid48& g = stage_b_pool[pt.grid_slot];
                    const Tile48& t = g.tiles[pt.tile_idx];
                    dst_has_r1[l] = g.has_prev_odd ? 1 : 0;

                    auto get_r = [&](int d) -> const uint64_t* {
                        const int32_t ni = t.nbr[d];
                        return (ni >= 0) ? g.tiles[static_cast<uint32_t>(ni)].rows[0] : kZero48;
                    };
                    const uint64_t* nw = get_r(0);
                    const uint64_t* n  = get_r(1);
                    const uint64_t* ne = get_r(2);
                    const uint64_t* w  = get_r(3);
                    const uint64_t* e  = get_r(4);
                    const uint64_t* sw = get_r(5);
                    const uint64_t* s  = get_r(6);
                    const uint64_t* se = get_r(7);

                    for (int y = 0; y < 8; ++y) {
                        dst[y * NLanes + l] =
                            ((nw[40 + y] >> 40) & 0xFFULL) |
                            (n[40 + y] << 8) |
                            ((ne[40 + y] & 0xFFULL) << 56);
                    }
                    for (int y = 0; y < 48; ++y) {
                        dst[(8 + y) * NLanes + l] =
                            ((w[y] >> 40) & 0xFFULL) |
                            (t.rows[0][y] << 8) |
                            ((e[y] & 0xFFULL) << 56);
                        dst_r1[y * NLanes + l] = t.rows[1][y];
                    }
                    for (int y = 0; y < 8; ++y) {
                        dst[(56 + y) * NLanes + l] =
                            ((sw[y] >> 40) & 0xFFULL) |
                            (s[y] << 8) |
                            ((se[y] & 0xFFULL) << 56);
                    }
                }
                for (size_t l = count; l < NLanes; ++l) {
                    dst_has_r1[l] = 1;
                    for (int y = 0; y < 64; ++y) dst[y * NLanes + l] = 0ULL;
                    for (int y = 0; y < 48; ++y) dst_r1[y * NLanes + l] = 0ULL;
                }
            }

            // Phase B: L1d-resident 8-gen SIMD step + diff + popcount per batch
            for (size_t b = 0; b < n_batches; ++b) {
                const int count = static_cast<int>(std::min<size_t>(NLanes, total_tiles - b * NLanes));
                eval_tile48_8gen_generic<NLanes>(
                    compiled, cpu, rule.kind == RuleKind::B3S23,
                    pool_buf_c.data() + b * 64 * NLanes,
                    pool_buf_r1.data() + b * 48 * NLanes,
                    pool_has_r1.data() + b * NLanes,
                    count,
                    pool_outs[b]);
            }

            // Phase C: Clear queued flags before commits/wakeups
            for (size_t idx = 0; idx < total_tiles; ++idx) {
                const PendingTile pt = pool_pending[idx];
                stage_b_pool[pt.grid_slot].tiles[pt.tile_idx].queued = false;
            }

            for (size_t idx = 0; idx < total_tiles; ++idx) {
                const size_t b = idx / NLanes;
                const size_t l = idx % NLanes;
                const Tile48BatchOut& bo = pool_outs[b];
                const PendingTile pt = pool_pending[idx];
                FastSparseGrid48& g = stage_b_pool[pt.grid_slot];
                const uint32_t tid = pt.tile_idx;
                Tile48& t = g.tiles[tid];

                const uint64_t diff_all = bo.diff_all[l];
                if (diff_all == 0) {
                    if (!t.queued) t.active = false;
                    continue;
                }

                for (int y = 0; y < 48; ++y) {
                    t.rows[0][y] = bo.v8[y * 8 + l];
                    t.rows[1][y] = bo.v7[y * 8 + l];
                }
                const uint32_t new_pop = bo.new_pop[l];
                g.live_pop += static_cast<int64_t>(new_pop) - static_cast<int64_t>(t.pop);
                t.pop = new_pop;

                const uint64_t vn = bo.v8_n[l];
                const uint64_t vs = bo.v8_s[l];
                const uint64_t va = bo.v8_all[l];
                uint8_t v8wm = 0;
                if (vn & 0xFFULL) v8wm |= (1u << 0);
                if (vn != 0) v8wm |= (1u << 1);
                if ((vn >> 40) & 0xFFULL) v8wm |= (1u << 2);
                if (va & 0xFFULL) v8wm |= (1u << 3);
                if ((va >> 40) & 0xFFULL) v8wm |= (1u << 4);
                if (vs & 0xFFULL) v8wm |= (1u << 5);
                if (vs != 0) v8wm |= (1u << 6);
                if ((vs >> 40) & 0xFFULL) v8wm |= (1u << 7);
                t.rim_wm = v8wm;

                g.mark_next_active(tid);

                const uint64_t dn = bo.diff_n[l];
                const uint64_t ds = bo.diff_s[l];
                uint8_t wm = 0;
                if (dn & 0xFFULL) wm |= (1u << 0);
                if (dn != 0) wm |= (1u << 1);
                if ((dn >> 40) & 0xFFULL) wm |= (1u << 2);
                if (diff_all & 0xFFULL) wm |= (1u << 3);
                if ((diff_all >> 40) & 0xFFULL) wm |= (1u << 4);
                if (ds & 0xFFULL) wm |= (1u << 5);
                if (ds != 0) wm |= (1u << 6);
                if ((ds >> 40) & 0xFFULL) wm |= (1u << 7);

                if (wm != 0) {
                    const int32_t tx = t.tx;
                    const int32_t ty = t.ty;
                    int32_t nbr_copy[8];
                    std::memcpy(nbr_copy, t.nbr, sizeof(nbr_copy));
                    for (int d = 0; d < 8; ++d) {
                        if (wm & (1u << d)) {
                            const int32_t ni = nbr_copy[d];
                            if (ni >= 0) {
                                if (g.tiles[static_cast<uint32_t>(ni)].pop != 0 || (v8wm & (1u << d)) != 0) {
                                    g.mark_next_active(static_cast<uint32_t>(ni));
                                }
                            } else if (v8wm & (1u << d)) {
                                const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                                g.mark_next_active(nidx);
                            }
                        }
                    }
                }
            }
        }

        for (int s = 0; s < kStageBPoolSize; ++s) {
            FastSparseGrid48& g = stage_b_pool[s];
            if (!g.in_use) continue;
            g.active_tiles.swap(g.next_active_tiles);
            g.gen += 8;
            g.has_prev_odd = true;
            g.pop_hist[g.pop_count++ & 31] = g.live_pop;

            const int tg = g.total_gen();
            if (g.active_tiles.empty() || g.live_pop == 0 || tg >= cfg.max_gen) {
#ifdef GOLX_VERIFY_SPARSE48
                audit_sparse48(g,g.active_tiles.empty()||g.live_pop==0?1u:2u);
#endif
                finish_stage_b_grid(g, false);
                continue;
            }

            const bool force_check = (tg >= g.unconditional_next);
            if (force_check) {
                while (g.unconditional_next <= tg) g.unconditional_next *= 2;
            }

            if (force_check || (tg >= g.next_check_gen && g.is_pop_periodic())) {
#ifdef GOLX_VERIFY_SPARSE48
                audit_sparse48(g,force_check?4u:3u);
#endif
                extract_fast_comps_48(g);
                const int large_max_p = (force_check || tg >= 2048) ? 256 : 32;
                if (check_fast_comps_stabilized(large_max_p)) {
                    finish_stage_b_grid(g, true);
                    continue;
                }
                const int cd = (tg < 1024) ? 64 : (tg < 2560 ? 128 : 256);
                g.next_check_gen = tg + cd;
            }
        }
    }

    int find_free_stage_b_slot() const {
        for (int s = 0; s < kStageBPoolSize; ++s) {
            if (!stage_b_pool[s].in_use) return s;
        }
        return -1;
    }

    bool any_stage_b_active() const {
        for (int s = 0; s < kStageBPoolSize; ++s) {
            if (stage_b_pool[s].in_use) return true;
        }
        return false;
    }

    template <int NLanes>
    void drain_stage_b_pool(bool drain_all) {
        while (any_stage_b_active()) {
            step_stage_b_pool_once<NLanes>();
            if (!drain_all && find_free_stage_b_slot() >= 0) break;
        }
    }

    static inline int64_t floor_div24(int64_t a) {
        return (a >= 0) ? (a / 24) : ((a - 23) / 24);
    }

    static inline bool glider_ray_clear(const PeeledGlider& pg, int tg,
                                        int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
        const int64_t steps = static_cast<int64_t>(tg - pg.gen_peeled) >> 2;
        const int64_t px0 = pg.x0 + steps * pg.dx;
        const int64_t py0 = pg.y0 + steps * pg.dy;
        const int64_t px1 = px0 + 2;
        const int64_t py1 = py0 + 2;
        const bool sep_x = (pg.dx > 0) ? (px0 >= x1 + 8) : (px1 <= x0 - 8);
        const bool sep_y = (pg.dy > 0) ? (py0 >= y1 + 8) : (py1 <= y0 - 8);
        return sep_x || sep_y;
    }

    void reinject_glider_24(FastSparseGrid24& g, const PeeledGlider& pg, int tg) {
        const int64_t steps = static_cast<int64_t>(tg - pg.gen_peeled) >> 2;
        const int64_t cx0 = pg.x0 + steps * pg.dx;
        const int64_t cy0 = pg.y0 + steps * pg.dy;
        for (int ry = 0; ry < 5; ++ry) {
            const int64_t gy = cy0 - 1 + ry;
            const int32_t ty = static_cast<int32_t>(floor_div24(gy));
            const int ly = static_cast<int>(gy - static_cast<int64_t>(ty) * 24);
            for (int rx = 0; rx < 5; ++rx) {
                const bool in_r1 = ((pg.m25_r1 >> (ry * 5 + rx)) & 1U) != 0;
                const bool in_r0 = (ry >= 1 && ry <= 3 && rx >= 1 && rx <= 3) &&
                                   (((pg.m9 >> ((ry - 1) * 3 + (rx - 1))) & 1U) != 0);
                if (!in_r1 && !in_r0) continue;
                const int64_t gx = cx0 - 1 + rx;
                const int32_t tx = static_cast<int32_t>(floor_div24(gx));
                const int lx = static_cast<int>(gx - static_cast<int64_t>(tx) * 24);
                const uint32_t tid = g.get_or_create_tile(tx, ty);
                Tile24& t = g.tiles[tid];
                if (in_r1) {
                    t.r1[4 + ly] |= (1U << (lx + 4));
                    t.r1_nz = true;
                }
                if (in_r0) {
                    const uint32_t bit = (1U << (lx + 4));
                    if ((t.row[4 + ly] & bit) == 0) {
                        t.row[4 + ly] |= bit;
                        g.set_tile_pop(tid, static_cast<uint16_t>(t.pop + 1));
                    }
                }
                t.dirty_mask = 0xFFu;
                t.rim_wm = compute_tile24_rim_scalar(t.row, t.r1);
                for (int d = 0; d < 8; ++d) {
                    const int32_t ni = t.nbr[d];
                    if (ni >= 0) g.tiles[static_cast<uint32_t>(ni)].dirty_mask |= static_cast<uint8_t>(1u << (7 - d));
                }
                g.mark_active(tid);
                if (lx < 4 || lx >= 20 || ly < 4 || ly >= 20) {
                    for (int d = 0; d < 8; ++d) {
                        const uint32_t ni = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                        g.mark_active(ni);
                    }
                }
            }
        }
    }

    void try_peel_gliders_24(FastSparseGrid24& g) {
        if (!g.peel_enabled || g.active_tiles.empty()) return;
        const int tg = g.total_gen();
        bool boxes_built = false;

        for (size_t idx = 0; idx < g.active_tiles.size(); ) {
            const uint32_t tid = g.active_tiles[idx];
            Tile24& t = g.tiles[tid];
            if (t.pop != 5) { ++idx; continue; }

            int y0 = 24, y1 = -1;
            uint32_t or_x = 0;
            for (int y = 0; y < 24; ++y) {
                const uint32_t r = (t.row[4 + y] >> 4) & 0xFFFFFFU;
                if (r != 0) {
                    if (y0 == 24) y0 = y;
                    y1 = y;
                    or_x |= r;
                }
            }
            if (y1 - y0 != 2) { ++idx; continue; }
            const int x0 = ctz32(or_x);
            const int x1 = 31 - clz32(or_x);
            if (x1 - x0 != 2 || x0 < 1 || x1 > 22 || y0 < 1 || y1 > 22) { ++idx; continue; }

            const uint32_t m9 = (((t.row[4 + y0 + 0] >> (x0 + 4)) & 7U)) |
                                (((t.row[4 + y0 + 1] >> (x0 + 4)) & 7U) << 3) |
                                (((t.row[4 + y0 + 2] >> (x0 + 4)) & 7U) << 6);
            const uint8_t dir = kGliderDirLut[m9];
            if (dir == 0) { ++idx; continue; }

            if (!boxes_built) {
                boxes_built = true;
                peel_boxes_scratch.clear();
                int32_t mn_tx = INT32_MAX, mx_tx = INT32_MIN, mn_ty = INT32_MAX, mx_ty = INT32_MIN;
                for (uint32_t j = 0; j < static_cast<uint32_t>(g.tiles.size()); ++j) {
                    const Tile24& ot = g.tiles[j];
                    if (ot.pop == 0 || j == tid) continue;
                    if (ot.tx < mn_tx) mn_tx = ot.tx;
                    if (ot.tx > mx_tx) mx_tx = ot.tx;
                    if (ot.ty < mn_ty) mn_ty = ot.ty;
                    if (ot.ty > mx_ty) mx_ty = ot.ty;
                }
                for (uint32_t j = 0; j < static_cast<uint32_t>(g.tiles.size()); ++j) {
                    const Tile24& ot = g.tiles[j];
                    if (ot.pop == 0) continue;
                    const int64_t bx = static_cast<int64_t>(ot.tx) * 24;
                    const int64_t by = static_cast<int64_t>(ot.ty) * 24;
                    if (j != tid && ot.tx > mn_tx + 1 && ot.tx < mx_tx - 1 && ot.ty > mn_ty + 1 && ot.ty < mx_ty - 1) {
                        peel_boxes_scratch.push_back(TileBox24{j, bx, by, bx + 23, by + 23});
                    } else {
                        uint32_t oo = 0;
                        int fy = 24, ly = -1;
                        for (int y = 0; y < 24; ++y) {
                            const uint32_t r = (ot.row[4 + y] >> 4) & 0xFFFFFFU;
                            if (r != 0) { oo |= r; if (fy == 24) fy = y; ly = y; }
                        }
                        if (oo == 0) continue;
                        peel_boxes_scratch.push_back(TileBox24{
                            j, bx + ctz32(oo), by + fy, bx + (31 - clz32(oo)), by + ly});
                    }
                }
            }

            const int8_t dx = (dir == 1 || dir == 3) ? 1 : -1;
            const int8_t dy = (dir == 1 || dir == 2) ? 1 : -1;
            const int64_t gx0 = static_cast<int64_t>(t.tx) * 24 + x0;
            const int64_t gy0 = static_cast<int64_t>(t.ty) * 24 + y0;
            const int64_t gx1 = gx0 + 2;
            const int64_t gy1 = gy0 + 2;

            if (t.nbr_nz_mask != 0) {
                const uint32_t m5 = (x0 >= 1) ? (0x1FU << (x0 + 3)) : (0x0FU << 4);
                bool r1_stray = false;
                for (int y = 0; y < 24; ++y) {
                    const uint32_t r = t.r1[4 + y] & 0x0FFFFFF0U;
                    if (r != 0 && (y < y0 - 1 || y > y1 + 1 || (r & ~m5) != 0)) { r1_stray = true; break; }
                }
                if (r1_stray) { ++idx; continue; }
            }
            bool box_sep = true;
            for (const TileBox24& tb : peel_boxes_scratch) {
                if (tb.tid == tid) continue;
                const bool sep_x = (dx > 0) ? (gx0 >= tb.x1 + 8) : (gx1 <= tb.x0 - 8);
                const bool sep_y = (dy > 0) ? (gy0 >= tb.y1 + 8) : (gy1 <= tb.y0 - 8);
                if (!sep_x && !sep_y) { box_sep = false; break; }
            }
            if (!box_sep) { ++idx; continue; }

            bool ok_pg = true;
            for (const PeeledGlider& pg : g.peeled_gliders) {
                const int64_t steps = static_cast<int64_t>(tg - pg.gen_peeled) >> 2;
                const int64_t px0 = pg.x0 + steps * pg.dx;
                const int64_t py0 = pg.y0 + steps * pg.dy;
                if (std::max(std::abs(gx0 - px0), std::abs(gy0 - py0)) < 8) {
                    ok_pg = false;
                    break;
                }
                const int64_t rdx = static_cast<int64_t>(dx - pg.dx);
                const int64_t rdy = static_cast<int64_t>(dy - pg.dy);
                if (rdx != 0 || rdy != 0) {
                    const bool sep = (rdx > 0 && gx0 > px0 + 5) ||
                                     (rdx < 0 && gx1 < px0 - 3) ||
                                     (rdy > 0 && gy0 > py0 + 5) ||
                                     (rdy < 0 && gy1 < py0 - 3);
                    if (!sep) { ok_pg = false; break; }
                }
            }
            if (!ok_pg) { ++idx; continue; }

            uint32_t m25 = 0;
            for (int ry = 0; ry < 5; ++ry) {
                m25 |= ((t.r1[4 + y0 - 1 + ry] >> (x0 + 4 - 1)) & 0x1FU) << (ry * 5);
            }
            g.next_ray_gen = 0;
            g.peeled_gliders.push_back(PeeledGlider{gx0, gy0, dx, dy, tg, static_cast<uint16_t>(m9), m25});
            g.set_tile_pop(tid, 0);
            t.active = false;
            t.queued = false;
            std::memset(t.row, 0, sizeof(t.row));
            std::memset(t.r1, 0, sizeof(t.r1));
            t.r1_nz = false;
            t.rim_wm = 0;
            t.dirty_mask = 0xFFu;
            for (int d = 0; d < 8; ++d) {
                const int32_t ni = t.nbr[d];
                if (ni >= 0) g.tiles[static_cast<uint32_t>(ni)].dirty_mask |= static_cast<uint8_t>(1u << (7 - d));
            }
            for (size_t bi = 0; bi < peel_boxes_scratch.size(); ++bi) {
                if (peel_boxes_scratch[bi].tid == tid) {
                    peel_boxes_scratch[bi] = peel_boxes_scratch.back();
                    peel_boxes_scratch.pop_back();
                    break;
                }
            }
            g.active_tiles[idx] = g.active_tiles.back();
            g.active_tiles.pop_back();
        }
    }

    void reload_seed_grid24(FastSparseGrid24& g, uint64_t soup_idx) {
        SoupSeed seed;
        make_seed(soup_idx, seed);
        uint64_t rows[64]{};
        load_seed_soa(rows, 1, 0, seed);
        g.load_64x64(rows, nullptr, 0, soup_idx);
        g.peel_enabled = false;
    }

    void attach_gpu_peeled_gliders_24(FastSparseGrid24& g,
                                      const cuda::GpuSoupChunkView& view,
                                      const cuda::GpuSoupCompactHeader& h) {
        if (h.peeled_cnt == 0u || !view.peeled_ships ||
            h.peeled_off + h.peeled_cnt > view.n_peeled_ships) {
            return;
        }
        g.next_ray_gen = 0;
        for (uint32_t i = 0u; i < h.peeled_cnt; ++i) {
            const cuda::GpuExportedShip& es = view.peeled_ships[h.peeled_off + i];
            g.peeled_gliders.push_back(PeeledGlider{
                static_cast<int64_t>(es.x0), static_cast<int64_t>(es.y0),
                es.dx, es.dy, es.gen_peeled, 0u, 0u});
        }
    }

    std::vector<uint32_t> tmp_periodic_cids;

    bool try_extract_periodic_no_patho_48(FastSparseGrid48& g, uint64_t soup_idx) {
        extract_fast_comps_48(g);
        tmp_periodic_cids.clear();
        tmp_periodic_cids.reserve(fast_comps.size());
        for (const FastComp& fc : fast_comps) {
            const uint32_t cid = fc.is_8x8
                ? classify_bb64(fc.bb,
                                static_cast<int>(fc.max_x - fc.min_x + 1),
                                static_cast<int>(fc.max_y - fc.min_y + 1))
                : classify_pattern_slow(comp_pats[fc.pat_idx]);
            if (id_to_code[cid] == "PATHOLOGICAL") {
                g.reset();
                return false;
            }
            tmp_periodic_cids.push_back(cid);
        }
        const bool is_sample = (soup_idx < actual_samples);
        for (uint32_t cid : tmp_periodic_cids) {
            record_code_id(cid, soup_idx, is_sample);
        }
        g.reset();
        return true;
    }

    static inline bool has_gpu_peeled(const FastSparseGrid24& g) {
        for (const PeeledGlider& pg : g.peeled_gliders) {
            if (pg.m9 == 0u) return true;
        }
        return false;
    }

    void finish_stage_b_grid24(FastSparseGrid24& g, bool already_extracted = false) {
        const uint64_t soup_idx = g.soup_idx;
        const bool is_sample = (soup_idx < actual_samples);
        const size_t n_peeled = g.peeled_gliders.size();

        if (!already_extracted) {
            if (n_peeled > 0 && g.live_pop > 0 && g.total_gen() >= cfg.max_gen) {
                int64_t f_min_x = 0, f_min_y = 0, f_max_x = 0, f_max_y = 0;
                bool clear = true;
                if (g.bounding_box(f_min_x, f_min_y, f_max_x, f_max_y, false)) {
                    const int tg_cur = g.total_gen();
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        if (!glider_ray_clear(pg, tg_cur, f_min_x, f_min_y, f_max_x, f_max_y)) {
                            clear = false;
                            break;
                        }
                    }
                }
                if (!clear && !cfg.allow_glider_peeling) {
                    if (has_gpu_peeled(g)) {
                        reload_seed_grid24(g, soup_idx);
                        return;
                    }
                    const int tg_cur = g.total_gen();
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        reinject_glider_24(g, pg, tg_cur);
                    }
                    g.peeled_gliders.clear();
                    g.peel_enabled = false;
                    return;
                }
                extract_fast_comps_24(g);
                for (const FastComp& fc : fast_comps) {
                    uint32_t cid = fc.is_8x8
                        ? classify_bb64(fc.bb,
                                        static_cast<int>(fc.max_x - fc.min_x + 1),
                                        static_cast<int>(fc.max_y - fc.min_y + 1))
                        : classify_pattern_slow(comp_pats[fc.pat_idx]);
                    record_code_id(cid, soup_idx, is_sample);
                }
                for (size_t i = 0; i < n_peeled; ++i) {
                    record_code_id(glider_code_id, soup_idx, is_sample);
                }
                g.reset();
                return;
            }
            bool skip_to_fast64 = false;
            bool peeled_bbox_clear = false;
            int64_t f_min_x = 0, f_min_y = 0, f_max_x = 0, f_max_y = 0;
            if (n_peeled > 0 && g.live_pop > 0 && g.active_tiles.empty() && !g.last_stab_odd) {
                if (g.bounding_box(f_min_x, f_min_y, f_max_x, f_max_y, false)) {
                    bool clear = true;
                    const int tg_cur = g.total_gen();
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        if (!glider_ray_clear(pg, tg_cur, f_min_x, f_min_y, f_max_x, f_max_y)) { clear = false; break; }
                    }
                    if (clear) {
                        peeled_bbox_clear = true;
                        if ((f_max_x - f_min_x + 1) <= 64 && (f_max_y - f_min_y + 1) <= 64) {
                            skip_to_fast64 = true;
                        }
                    }
                }
            }
            if (n_peeled > 0 && g.live_pop > 0 && !skip_to_fast64) {
                if (peeled_bbox_clear && rule.kind == RuleKind::B3S23) {
                    uint64_t nb24 = 0, nbl24 = 0;
                    extract_fast_comps_24(g, false, &nb24, &nbl24);
                    for (uint64_t k = 0; k < nb24; ++k) record_code_id(block_code_id, soup_idx, is_sample);
                    for (uint64_t k = 0; k < nbl24; ++k) record_code_id(blinker_code_id, soup_idx, is_sample);
                } else {
                    extract_fast_comps_24(g);
                    bool peel_coll = false;
                    if (!check_fast_comps_stabilized(256, &g.peeled_gliders, g.total_gen(), &peel_coll)) {
                        if (peel_coll && !cfg.allow_glider_peeling) {
                            bool has_gpu_peel = false;
                            for (const PeeledGlider& pg : g.peeled_gliders) {
                                if (pg.m9 == 0u) { has_gpu_peel = true; break; }
                            }
                            if (has_gpu_peel) {
                                reload_seed_grid24(g, soup_idx);
                                return;
                            }
                            const int tg_cur = g.total_gen();
                            for (const PeeledGlider& pg : g.peeled_gliders) {
                                reinject_glider_24(g, pg, tg_cur);
                            }
                            g.peeled_gliders.clear();
                            g.peel_enabled = false;
                            return;
                        }
                    }
                }
                for (const FastComp& fc : fast_comps) {
                    uint32_t cid = fc.is_8x8
                        ? classify_bb64(fc.bb,
                                        static_cast<int>(fc.max_x - fc.min_x + 1),
                                        static_cast<int>(fc.max_y - fc.min_y + 1))
                        : classify_pattern_slow(comp_pats[fc.pat_idx]);
                    record_code_id(cid, soup_idx, is_sample);
                }
                for (size_t i = 0; i < n_peeled; ++i) {
                    record_code_id(glider_code_id, soup_idx, is_sample);
                }
                g.reset();
                return;
            }

            const bool use_r1 = (g.active_tiles.empty() && g.peeled_gliders.empty() && g.last_stab_odd);
            int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
            if (!g.bounding_box(min_x, min_y, max_x, max_y, use_r1)) {
                for (size_t i = 0; i < n_peeled; ++i) {
                    record_code_id(glider_code_id, soup_idx, is_sample);
                }
                g.reset();
                return;
            }
            if ((max_x - min_x + 1) <= 64 && (max_y - min_y + 1) <= 64) {
                uint64_t rows[64]{};
                for (const Tile24& t : g.tiles) {
                    if (t.pop == 0 && !use_r1) continue;
                    const int64_t bx = static_cast<int64_t>(t.tx) * 24 - min_x;
                    const int64_t by = static_cast<int64_t>(t.ty) * 24 - min_y;
                    for (int y = 0; y < 24; ++y) {
                        const uint64_t r = static_cast<uint64_t>(((use_r1 ? t.r1[4 + y] : t.row[4 + y]) >> 4) & 0xFFFFFFU);
                        if (r != 0) rows[by + y] |= ((bx >= 0) ? (r << bx) : (r >> (-bx)));
                    }
                }
                extract_ash_64x64(rows, soup_idx, g.active_tiles.empty());
                for (size_t i = 0; i < n_peeled; ++i) {
                    record_code_id(glider_code_id, soup_idx, is_sample);
                }
                g.reset();
                return;
            }
            uint64_t nb24 = 0, nbl24 = 0;
            if (g.active_tiles.empty() && rule.kind == RuleKind::B3S23) {
                extract_fast_comps_24(g, use_r1, &nb24, &nbl24);
                for (uint64_t k = 0; k < nb24; ++k) record_code_id(block_code_id, soup_idx, is_sample);
                for (uint64_t k = 0; k < nbl24; ++k) record_code_id(blinker_code_id, soup_idx, is_sample);
            } else {
                extract_fast_comps_24(g, use_r1);
            }
        }

        for (const FastComp& fc : fast_comps) {
            uint32_t cid = 0;
            if (fc.is_8x8) {
                cid = classify_bb64(fc.bb,
                                    static_cast<int>(fc.max_x - fc.min_x + 1),
                                    static_cast<int>(fc.max_y - fc.min_y + 1));
            } else {
                cid = classify_pattern_slow(comp_pats[fc.pat_idx]);
            }
            record_code_id(cid, soup_idx, is_sample);
        }
        for (size_t i = 0; i < n_peeled; ++i) {
            record_code_id(glider_code_id, soup_idx, is_sample);
        }
        g.reset();
    }

    static void update_tile24_boundary_scalar(const FastSparseGrid24& g, Tile24& t) {
        const uint8_t dm = t.dirty_mask;
        if (dm == 0) return;

        auto load_nbr_row = [&](int d, int src_y) -> uint32_t {
            const int32_t ni = t.nbr[d];
            if (ni < 0) return 0u;
            const Tile24& nt = g.tiles[static_cast<uint32_t>(ni)];
            return (nt.pop != 0) ? nt.row[src_y] : 0u;
        };

        if (dm & 0x07u) {
            for (int y = 0; y < 4; ++y) {
                uint32_t v = t.row[y];
                if (dm & 0x01u) v = (v & ~0x0000000Fu) | ((load_nbr_row(0, 24 + y) >> 24) & 0x0000000Fu);
                if (dm & 0x02u) v = (v & ~0x0FFFFFF0u) | (load_nbr_row(1, 24 + y) & 0x0FFFFFF0u);
                if (dm & 0x04u) v = (v & ~0xF0000000u) | ((load_nbr_row(2, 24 + y) << 24) & 0xF0000000u);
                t.row[y] = v;
            }
        }
        if (dm & 0xE0u) {
            for (int y = 0; y < 4; ++y) {
                uint32_t v = t.row[28 + y];
                if (dm & 0x20u) v = (v & ~0x0000000Fu) | ((load_nbr_row(5, 4 + y) >> 24) & 0x0000000Fu);
                if (dm & 0x40u) v = (v & ~0x0FFFFFF0u) | (load_nbr_row(6, 4 + y) & 0x0FFFFFF0u);
                if (dm & 0x80u) v = (v & ~0xF0000000u) | ((load_nbr_row(7, 4 + y) << 24) & 0xF0000000u);
                t.row[28 + y] = v;
            }
        }
        if (dm & 0x18u) {
            const int32_t wi = t.nbr[3];
            const int32_t ei = t.nbr[4];
            const Tile24* wt = (wi >= 0 && g.tiles[static_cast<uint32_t>(wi)].pop != 0) ? &g.tiles[static_cast<uint32_t>(wi)] : nullptr;
            const Tile24* et = (ei >= 0 && g.tiles[static_cast<uint32_t>(ei)].pop != 0) ? &g.tiles[static_cast<uint32_t>(ei)] : nullptr;
            for (int y = 4; y < 28; ++y) {
                uint32_t v = t.row[y];
                if (dm & 0x08u) {
                    v = (v & ~0x0000000Fu) | (wt ? ((wt->row[y] >> 24) & 0x0000000Fu) : 0u);
                }
                if (dm & 0x10u) {
                    v = (v & ~0xF0000000u) | (et ? ((et->row[y] << 24) & 0xF0000000u) : 0u);
                }
                t.row[y] = v;
            }
        }
        t.dirty_mask = 0;
    }

    void step1_grid24(FastSparseGrid24& g) {
        for (size_t i = 0; i < g.active_tiles.size(); ++i) {
            const uint32_t tid = g.active_tiles[i];
            const uint8_t rw = g.tiles[tid].rim_wm;
            if (rw == 0) continue;
            const int32_t tx = g.tiles[tid].tx;
            const int32_t ty = g.tiles[tid].ty;
            uint32_t m = rw;
            while (m != 0) {
                const int d = ctz32(m);
                m &= (m - 1);
                const int32_t ni = g.tiles[tid].nbr[d];
                if (ni >= 0) {
                    if (!g.tiles[static_cast<uint32_t>(ni)].queued) {
                        g.mark_active(static_cast<uint32_t>(ni));
                    }
                } else {
                    const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    g.mark_active(nidx);
                }
            }
        }

        const size_t total_tiles = g.active_tiles.size();
        g.next_active_tiles.clear();
        if (eval24_tids.size() < total_tiles) eval24_tids.resize(total_tiles);

        size_t eval_n = 0;
        for (size_t idx = 0; idx < total_tiles; ++idx) {
            const uint32_t tid = g.active_tiles[idx];
            Tile24& t = g.tiles[tid];
            t.queued = false;
            update_tile24_boundary_scalar(g, t);
            bool nz = (t.pop != 0 || t.r1_nz);
            if (!nz) {
                uint32_t acc = 0;
                for (int y = 0; y < 32; ++y) acc |= t.row[y];
                nz = (acc != 0);
            }
            if (nz) {
                eval24_tids[eval_n++] = tid;
            } else {
                t.active = false;
            }
        }

        struct Step1Out24 {
            uint32_t tid;
            uint32_t new_row[24];
            uint32_t new_r1[24];
            uint16_t new_pop;
            uint8_t dtwm;
            uint8_t v1wm;
        };
        std::vector<Step1Out24> outs;
        outs.reserve(eval_n);

        for (size_t ei = 0; ei < eval_n; ++ei) {
            const uint32_t tid = eval24_tids[ei];
            const Tile24& t = g.tiles[tid];
            Step1Out24 o{};
            o.tid = tid;
            uint32_t dt_buf[32]{};
            uint32_t v1_buf[32]{};
            uint32_t dt_any = 0;
            uint16_t pop_s = 0;

            for (int y = 4; y < 28; ++y) {
                const uint32_t up = t.row[y - 1];
                const uint32_t cur = t.row[y];
                const uint32_t dn = t.row[y + 1];
                const uint32_t vs = up ^ cur ^ dn;
                const uint32_t vc = (up & cur) | ((up ^ cur) & dn);
                const uint32_t hsn = vs << 1, hsc = vs, hss = vs >> 1;
                const uint32_t hcn = vc << 1, hcc = vc, hcs = vc >> 1;
                const uint32_t b0 = hsn ^ hsc ^ hss;
                const uint32_t c1a = (hsn & hsc) | ((hsn ^ hsc) & hss);
                const uint32_t s12 = hcn ^ hcc ^ hcs;
                const uint32_t c12 = (hcn & hcc) | ((hcn ^ hcc) & hcs);
                const uint32_t eq1 = (~c12) & (s12 ^ c1a);
                const uint32_t eq2 = ((~c12) & (c1a & s12)) | (c12 & (~(c1a | s12)));
                const uint32_t nxt = ((b0 & eq1) | ((~b0) & eq2 & cur)) & 0x0FFFFFF0U;

                const uint32_t old_i = cur & 0x0FFFFFF0U;
                const uint32_t r1_i = t.r1[y] & 0x0FFFFFF0U;
                o.new_row[y - 4] = nxt;
                o.new_r1[y - 4] = old_i;
                pop_s += static_cast<uint16_t>(fast_popcnt64(nxt));
                const uint32_t d = (nxt ^ old_i) | (g.has_prev_odd ? (nxt ^ r1_i) : 0xFFFFFFFFU);
                dt_buf[y] = d;
                v1_buf[y] = nxt;
                dt_any |= d;
            }
            if (dt_any != 0) {
                o.new_pop = pop_s;
                o.dtwm = compute_tile24_wm_rows(dt_buf);
                o.v1wm = compute_tile24_wm_rows(v1_buf);
                outs.push_back(o);
            } else {
                Tile24& tm = g.tiles[tid];
                if (!tm.queued) tm.active = false;
            }
        }

        for (const Step1Out24& o : outs) {
            Tile24& t = g.tiles[o.tid];
            g.set_tile_pop(o.tid, o.new_pop);
            bool any_r1 = false;
            for (int y = 0; y < 24; ++y) {
                t.row[4 + y] = (t.row[4 + y] & ~0x0FFFFFF0U) | o.new_row[y];
                t.r1[4 + y] = o.new_r1[y];
                if (o.new_r1[y] != 0) any_r1 = true;
            }
            t.r1_nz = any_r1;
            t.rim_wm = compute_tile24_rim_scalar(t.row, t.r1);
            if (o.new_pop != 0 || t.r1_nz) {
                g.mark_next_active(o.tid);
            } else if (!t.queued) {
                t.active = false;
            }
            if (o.dtwm != 0) {
                const int32_t tx = t.tx;
                const int32_t ty = t.ty;
                int32_t nbr_copy[8];
                std::memcpy(nbr_copy, t.nbr, sizeof(nbr_copy));
                for (int d = 0; d < 8; ++d) {
                    if ((o.dtwm & (1u << d)) == 0) continue;
                    const int32_t ni = nbr_copy[d];
                    if (ni >= 0) {
                        Tile24& nt = g.tiles[static_cast<uint32_t>(ni)];
                        nt.dirty_mask |= static_cast<uint8_t>(1u << (7 - d));
                        if (!nt.queued && (nt.pop != 0 || (o.v1wm & (1u << d)) != 0)) {
                            g.mark_next_active(static_cast<uint32_t>(ni));
                        }
                    } else if (o.v1wm & (1u << d)) {
                        const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                        g.mark_next_active(nidx);
                    }
                }
            }
        }

        g.active_tiles.swap(g.next_active_tiles);
        g.gen += 1;
        g.has_prev_odd = true;
        g.pop_hist[g.pop_count++ & 31] = g.live_pop;
    }

#if defined(__GNUC__) || defined(__clang__)
    inline void commit_tile24_result(FastSparseGrid24& g, uint32_t tid, uint8_t dtwm, uint8_t v4wm, uint16_t new_pop) {
        Tile24& t = g.tiles[tid];
        const uint16_t old_pop = t.pop;
        if (old_pop != 0 && new_pop != 0) {
            g.live_pop += static_cast<int64_t>(new_pop) - static_cast<int64_t>(old_pop);
            t.pop = new_pop;
        } else {
            g.set_tile_pop(tid, new_pop);
        }

        if (new_pop != 0 || t.r1_nz) {
            g.mark_next_active(tid);
        } else if (!t.queued) {
            t.active = false;
        }

        if (dtwm != 0) {
            const int32_t tx = t.tx;
            const int32_t ty = t.ty;
            uint32_t m = dtwm;
            while (m != 0) {
                const int d = ctz32(m);
                m &= (m - 1);
                const int32_t ni = g.tiles[tid].nbr[d];
                if (ni >= 0) {
                    Tile24& nt = g.tiles[static_cast<uint32_t>(ni)];
                    nt.dirty_mask |= static_cast<uint8_t>(1u << (7 - d));
                    if (!nt.queued && (nt.pop != 0 || (v4wm & (1u << d)) != 0)) {
                        g.mark_next_active(static_cast<uint32_t>(ni));
                    }
                } else if (v4wm & (1u << d)) {
                    const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                    g.mark_next_active(nidx);
                }
            }
        }
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq,avx2")))
    void step4_grid24_avx512(FastSparseGrid24& g) {
        step4_grid24_avx512_impl<true>(g);
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2")))
    void step4_grid24_avx512_bw(FastSparseGrid24& g) {
        step4_grid24_avx512_impl<false>(g);
    }

    template<bool NativePopcount>
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2"), always_inline))
    inline void step4_grid24_avx512_impl(FastSparseGrid24& g) {
        g.next_active_tiles.clear();
        eval24_tids.clear();
        sleep24_tids.clear();
        for (size_t idx = 0; idx < g.active_tiles.size(); ++idx) {
            if (idx + 3 < g.active_tiles.size()) {
                const Tile24& pt = g.tiles[g.active_tiles[idx + 3]];
                __builtin_prefetch(&pt.tx, 0, 3);
                __builtin_prefetch(pt.row, 0, 3);
            }
            const uint32_t tid = g.active_tiles[idx];
            {
                const Tile24& t = g.tiles[tid];
                if (t.dirty_mask == 0) {
                    if (t.pop != 0 || t.r1_nz) eval24_tids.push_back(tid);
                    else sleep24_tids.push_back(tid);
                    continue;
                }
                const uint8_t rw = t.rim_wm & kDirtyToRim[t.dirty_mask];
                if (rw != 0) {
                    const int32_t tx = t.tx;
                    const int32_t ty = t.ty;
                    uint32_t m = rw;
                    while (m != 0) {
                        const int d = ctz32(m);
                        m &= (m - 1);
                        const int32_t ni = g.tiles[tid].nbr[d];
                        if (ni >= 0) {
                            if (!g.tiles[static_cast<uint32_t>(ni)].queued) {
                                g.mark_active(static_cast<uint32_t>(ni));
                            }
                        } else {
                            const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                            g.mark_active(nidx);
                        }
                    }
                }
            }
            if (update_tile24_boundary_avx512<NativePopcount>(g, g.tiles[tid])) {
                eval24_tids.push_back(tid);
            } else {
                sleep24_tids.push_back(tid);
            }
        }
        for (uint32_t eid : eval24_tids) {
            g.tiles[eid].queued = false;
        }
        for (uint32_t sid : sleep24_tids) {
            Tile24& st = g.tiles[sid];
            st.queued = false;
            st.active = false;
        }
        const size_t eval_n = eval24_tids.size();

        __m512i acc_d1 = _mm512_setzero_si512();
        __m512i acc_d2 = _mm512_setzero_si512();
        __m512i acc_d3 = _mm512_setzero_si512();
        __m512i acc_d4 = _mm512_setzero_si512();

        size_t ei = 0;
        for (; ei + 1 < eval_n; ei += 2) {
            const uint32_t tid_a = eval24_tids[ei];
            const uint32_t tid_b = eval24_tids[ei + 1];
            if (ei + 3 < eval_n) {
                const Tile24& pa = g.tiles[eval24_tids[ei + 2]];
                const Tile24& pb = g.tiles[eval24_tids[ei + 3]];
                __builtin_prefetch(pa.row, 0, 3);
                __builtin_prefetch(pa.r1, 0, 3);
                __builtin_prefetch(pb.row, 0, 3);
                __builtin_prefetch(pb.r1, 0, 3);
            }
            bool act_a = false, act_b = false;
            uint8_t dtwm_a = 0, v4wm_a = 0, dtwm_b = 0, v4wm_b = 0;
            uint16_t pop_a = 0, pop_b = 0;
            eval_tile24_4gen_inplace_2zmm_pair_avx512<NativePopcount>(
                g.tiles[tid_a], g.tiles[tid_b],
                acc_d1, acc_d2, acc_d3, acc_d4,
                act_a, dtwm_a, v4wm_a, pop_a,
                act_b, dtwm_b, v4wm_b, pop_b);
            if (act_a) commit_tile24_result(g, tid_a, dtwm_a, v4wm_a, pop_a);
            else if (!g.tiles[tid_a].queued) g.tiles[tid_a].active = false;
            if (act_b) commit_tile24_result(g, tid_b, dtwm_b, v4wm_b, pop_b);
            else if (!g.tiles[tid_b].queued) g.tiles[tid_b].active = false;
        }
        if (ei < eval_n) {
            const uint32_t tid = eval24_tids[ei];
            Tile24& t = g.tiles[tid];
            uint8_t dtwm = 0, v4wm = 0;
            uint16_t new_pop = 0;
            if (eval_tile24_4gen_inplace_2zmm_avx512<NativePopcount>(t, acc_d1, acc_d2, acc_d3, acc_d4, dtwm, v4wm, new_pop)) {
                commit_tile24_result(g, tid, dtwm, v4wm, new_pop);
            } else if (!g.tiles[tid].queued) {
                g.tiles[tid].active = false;
            }
        }
        if (eval_n > 0) {
            const __m512i m24 = _mm512_set1_epi32(0x0FFFFFF0U);
            const bool b1 = (_mm512_test_epi32_mask(acc_d1, m24) != 0);
            const bool b2 = (_mm512_test_epi32_mask(acc_d2, m24) != 0);
            const bool b3 = (_mm512_test_epi32_mask(acc_d3, m24) != 0);
            const bool b4 = (_mm512_test_epi32_mask(acc_d4, m24) != 0);
            if (g.last_b4 && !b1)      g.last_stab_odd = true;
            else if (b1 && !b2)        g.last_stab_odd = false;
            else if (b2 && !b3)        g.last_stab_odd = true;
            else if (b3 && !b4)        g.last_stab_odd = false;
            g.last_b4 = b4;
        }
    }

    __attribute__((target("avx2,popcnt")))
    void step4_grid24_avx2(FastSparseGrid24& g) {
        g.next_active_tiles.clear();
        eval24_tids.clear();
        sleep24_tids.clear();
        for (size_t idx = 0; idx < g.active_tiles.size(); ++idx) {
            if (idx + 3 < g.active_tiles.size()) {
                const Tile24& pt = g.tiles[g.active_tiles[idx + 3]];
                __builtin_prefetch(&pt.tx, 0, 3);
                __builtin_prefetch(pt.row, 0, 3);
            }
            const uint32_t tid = g.active_tiles[idx];
            {
                const Tile24& t = g.tiles[tid];
                if (t.dirty_mask == 0) {
                    if (t.pop != 0 || t.r1_nz) eval24_tids.push_back(tid);
                    else sleep24_tids.push_back(tid);
                    continue;
                }
                const uint8_t rw = t.rim_wm & kDirtyToRim[t.dirty_mask];
                if (rw != 0) {
                    const int32_t tx = t.tx;
                    const int32_t ty = t.ty;
                    uint32_t m = rw;
                    while (m != 0) {
                        const int d = ctz32(m);
                        m &= (m - 1);
                        const int32_t ni = g.tiles[tid].nbr[d];
                        if (ni >= 0) {
                            if (!g.tiles[static_cast<uint32_t>(ni)].queued) {
                                g.mark_active(static_cast<uint32_t>(ni));
                            }
                        } else {
                            const uint32_t nidx = g.get_or_create_tile(tx + kNbrDx[d], ty + kNbrDy[d]);
                            g.mark_active(nidx);
                        }
                    }
                }
            }
            if (update_tile24_boundary_avx2(g, g.tiles[tid])) {
                eval24_tids.push_back(tid);
            } else {
                sleep24_tids.push_back(tid);
            }
        }
        for (uint32_t eid : eval24_tids) {
            g.tiles[eid].queued = false;
        }
        for (uint32_t sid : sleep24_tids) {
            Tile24& st = g.tiles[sid];
            st.queued = false;
            st.active = false;
        }
        const size_t eval_n = eval24_tids.size();

        __m256i acc_d1 = _mm256_setzero_si256();
        __m256i acc_d2 = _mm256_setzero_si256();
        __m256i acc_d3 = _mm256_setzero_si256();
        __m256i acc_d4 = _mm256_setzero_si256();
        for (size_t ei = 0; ei < eval_n; ++ei) {
            const uint32_t tid = eval24_tids[ei];
            if (ei + 1 < eval_n) {
                const Tile24& pn = g.tiles[eval24_tids[ei + 1]];
                __builtin_prefetch(pn.row, 0, 3);
                __builtin_prefetch(pn.r1, 0, 3);
            }
            Tile24& t = g.tiles[tid];
            uint8_t dtwm = 0, v4wm = 0;
            uint16_t new_pop = 0;
            if (eval_tile24_4gen_inplace_4ymm_avx2(t, acc_d1, acc_d2, acc_d3, acc_d4, dtwm, v4wm, new_pop)) {
                commit_tile24_result(g, tid, dtwm, v4wm, new_pop);
            } else if (!g.tiles[tid].queued) {
                g.tiles[tid].active = false;
            }
        }
        if (eval_n > 0) {
            const bool b1 = !_mm256_testz_si256(acc_d1, acc_d1);
            const bool b2 = !_mm256_testz_si256(acc_d2, acc_d2);
            const bool b3 = !_mm256_testz_si256(acc_d3, acc_d3);
            const bool b4 = !_mm256_testz_si256(acc_d4, acc_d4);
            if (g.last_b4 && !b1)      g.last_stab_odd = true;
            else if (b1 && !b2)        g.last_stab_odd = false;
            else if (b2 && !b3)        g.last_stab_odd = true;
            else if (b3 && !b4)        g.last_stab_odd = false;
            g.last_b4 = b4;
        }
    }

#ifdef GOLX_HAS_RESIDENT24
    // Resume a device span exactly before or after its last native 4-generation
    // wave. All authoritative mutation, classification and stopping logic stays here.
    template<bool Single>
    void run_stage_b_grid24_body(FastSparseGrid24& g,bool from_resident_post) {
        bool done_single=false;
        while (g.in_use && (!Single || !done_single)) {
            done_single=true;
            if (!from_resident_post) {
#else
    void run_stage_b_grid24() {
        FastSparseGrid24& g = stage_b_grid24;
        while (g.in_use) {
#endif
            const int rem_gens = cfg.max_gen - g.total_gen();
            if (rem_gens <= 0 || g.active_tiles.empty() || g.live_pop == 0) {
                if (!g.peeled_gliders.empty() && !cfg.allow_glider_peeling && !has_gpu_peeled(g)) {
                    const int tg_now = g.total_gen();
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        reinject_glider_24(g, pg, tg_now);
                    }
                    g.peeled_gliders.clear();
                    g.peel_enabled = false;
                }
                finish_stage_b_grid24(g, false);
                if (g.in_use) continue;
                return;
            }
            if (rem_gens < 4) {
                if (!g.peeled_gliders.empty() && !cfg.allow_glider_peeling) {
                    if (has_gpu_peeled(g)) {
                        reload_seed_grid24(g, g.soup_idx);
                        continue;
                    }
                    const int tg_now = g.total_gen();
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        reinject_glider_24(g, pg, tg_now);
                    }
                    g.peeled_gliders.clear();
                    g.peel_enabled = false;
                }
                for (int step = 0; step < rem_gens; ++step) {
                    if (g.active_tiles.empty() || g.live_pop == 0) break;
                    step1_grid24(g);
                }
                finish_stage_b_grid24(g, false);
                return;
            }

            if (!g.active_tiles.empty()) {
                if (use_avx512) {
                    if (cpu.avx512vpopcntdq) step4_grid24_avx512(g);
                    else step4_grid24_avx512_bw(g);
                } else {
                    step4_grid24_avx2(g);
                }
            } else {
                g.next_active_tiles.clear();
            }

            g.active_tiles.swap(g.next_active_tiles);
            g.gen += 4;
            g.has_prev_odd = true;
            g.pop_hist[g.pop_count++ & 31] = g.live_pop;

#ifdef GOLX_HAS_RESIDENT24
            }
            from_resident_post=false;
#endif
            const int tg = g.total_gen();
            if (!g.peeled_gliders.empty() && !cfg.allow_glider_peeling) {
                if (tg >= cfg.max_gen) {
                    if (!has_gpu_peeled(g)) {
                        for (const PeeledGlider& pg : g.peeled_gliders) {
                            reinject_glider_24(g, pg, tg);
                        }
                        g.peeled_gliders.clear();
                        g.peel_enabled = false;
                    }
                    finish_stage_b_grid24(g, false);
                    if (g.in_use) continue;
                    return;
                }
                if (tg >= g.next_ray_gen) {
                    int64_t act_x0 = std::numeric_limits<int64_t>::max();
                    int64_t act_y0 = std::numeric_limits<int64_t>::max();
                    int64_t act_x1 = std::numeric_limits<int64_t>::min();
                    int64_t act_y1 = std::numeric_limits<int64_t>::min();
                    for (uint32_t tid : g.active_tiles) {
                        const Tile24& at = g.tiles[tid];
                        if (at.pop == 0) continue;
                        const int64_t bx = static_cast<int64_t>(at.tx) * 24;
                        const int64_t by = static_cast<int64_t>(at.ty) * 24;
                        act_x0 = std::min(act_x0, bx);
                        act_y0 = std::min(act_y0, by);
                        act_x1 = std::max(act_x1, bx + 23);
                        act_y1 = std::max(act_y1, by + 23);
                    }
                    int min_safe_gens = 1000000;
                    bool reloaded_gpu_peel = false;
                    if (act_x1 >= act_x0) {
                        for (size_t pi = 0; pi < g.peeled_gliders.size(); ) {
                            const PeeledGlider& pg = g.peeled_gliders[pi];
                            if (glider_ray_clear(pg, tg, act_x0, act_y0, act_x1, act_y1)) {
                                const int64_t steps = static_cast<int64_t>(tg - pg.gen_peeled) >> 2;
                                const int64_t px0 = pg.x0 + steps * pg.dx;
                                const int64_t py0 = pg.y0 + steps * pg.dy;
                                const int64_t gx_gap = (pg.dx > 0) ? (px0 - act_x1) : (act_x0 - (px0 + 2));
                                const int64_t gy_gap = (pg.dy > 0) ? (py0 - act_y1) : (act_y0 - (py0 + 2));
                                const int64_t gap = std::max<int64_t>(0, std::max(gx_gap, gy_gap));
                                if (gap > 8) {
                                    const int sg = static_cast<int>(((gap - 6) / 5) * 4);
                                    if (sg < min_safe_gens) min_safe_gens = sg;
                                } else {
                                    min_safe_gens = 0;
                                }
                                ++pi;
                                continue;
                            }
                            bool violated = false;
                            for (uint32_t tid : g.active_tiles) {
                                const Tile24& at = g.tiles[tid];
                                if (at.pop == 0) continue;
                                const int64_t bx = static_cast<int64_t>(at.tx) * 24;
                                const int64_t by = static_cast<int64_t>(at.ty) * 24;
                                if (!glider_ray_clear(pg, tg, bx, by, bx + 23, by + 23)) {
                                    uint32_t oo = 0;
                                    int fy = 24, ly = -1;
                                    for (int y = 0; y < 24; ++y) {
                                        const uint32_t r = (at.row[4 + y] >> 4) & 0xFFFFFFU;
                                        if (r != 0) { oo |= r; if (fy == 24) fy = y; ly = y; }
                                    }
                                    if (oo != 0 && !glider_ray_clear(pg, tg,
                                                                     bx + ctz32(oo), by + fy,
                                                                     bx + (31 - clz32(oo)), by + ly)) {
                                        violated = true;
                                        break;
                                    }
                                }
                            }
                            if (violated) {
                                if (pg.m9 == 0u) {
                                    reload_seed_grid24(g, g.soup_idx);
                                    reloaded_gpu_peel = true;
                                    break;
                                }
                                reinject_glider_24(g, pg, tg);
                                g.peeled_gliders[pi] = g.peeled_gliders.back();
                                g.peeled_gliders.pop_back();
                            } else {
                                min_safe_gens = 0;
                                ++pi;
                            }
                        }
                    }
                    if (reloaded_gpu_peel) continue;
                    g.next_ray_gen = tg + min_safe_gens;
                }
            }

            if (g.active_tiles.empty() || g.live_pop == 0 || tg >= cfg.max_gen) {
                finish_stage_b_grid24(g, false);
                if (g.in_use) continue;
                return;
            }

            if (g.peel_enabled && tg >= g.next_peel_gen) {
                try_peel_gliders_24(g);
                g.next_peel_gen = tg + 32;
                bool any_nonempty_act = false;
                for (uint32_t tid : g.active_tiles) {
                    if (g.tiles[tid].pop != 0) { any_nonempty_act = true; break; }
                }
                if (!any_nonempty_act) {
                    for (uint32_t tid : g.active_tiles) g.tiles[tid].active = false;
                    g.active_tiles.clear();
                }
                if (g.active_tiles.empty() || g.live_pop == 0) {
                    finish_stage_b_grid24(g, false);
                    if (g.in_use) continue;
                    return;
                }
            }

            const bool force_check = (tg >= g.unconditional_next);
            if (force_check) {
                while (g.unconditional_next <= tg) g.unconditional_next *= 2;
            }

            if (force_check || (tg >= g.next_check_gen && g.is_pop_periodic())) {
                if (g.peel_enabled) {
                    try_peel_gliders_24(g);
                    bool any_nonempty_act = false;
                    for (uint32_t tid : g.active_tiles) {
                        if (g.tiles[tid].pop != 0) { any_nonempty_act = true; break; }
                    }
                    if (!any_nonempty_act) {
                        for (uint32_t tid : g.active_tiles) g.tiles[tid].active = false;
                        g.active_tiles.clear();
                        finish_stage_b_grid24(g, false);
                        if (g.in_use) continue;
                        return;
                    }
                }
                extract_fast_comps_24(g);
                const int large_max_p = (force_check || tg >= 2048) ? 256 : 32;
                bool peel_coll = false;
                if (check_fast_comps_stabilized(large_max_p, &g.peeled_gliders, tg, &peel_coll)) {
                    finish_stage_b_grid24(g, true);
                    return;
                }
                if (peel_coll && !cfg.allow_glider_peeling) {
                    bool has_gpu_peel = false;
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        if (pg.m9 == 0u) { has_gpu_peel = true; break; }
                    }
                    if (has_gpu_peel) {
                        reload_seed_grid24(g, g.soup_idx);
                        continue;
                    }
                    for (const PeeledGlider& pg : g.peeled_gliders) {
                        reinject_glider_24(g, pg, tg);
                    }
                    g.peeled_gliders.clear();
                    g.peel_enabled = false;
                    g.next_check_gen = tg + 24;
                    continue;
                }
                const int cd = (tg < 512) ? 32 : (tg < 2048 ? 64 : 128);
                g.next_check_gen = tg + cd;
            }
        }
    }

#ifdef GOLX_HAS_RESIDENT24
    void run_stage_b_grid24(){run_stage_b_grid24_body<false>(stage_b_grid24,false);}
    struct ResidentJob {
        FastSparseGrid24 g;
        std::unique_ptr<r24::BatchState> r;
        r24::Control ctrl{};
        std::vector<r24::Track> tracks;std::array<r24::Track,r24::T24> returned_tracks{};
        bool fresh=true;
    };
    struct ResidentDeleter {void operator()(void*ptr)const{r24_pool_delete(ptr);}};
    std::unique_ptr<void,ResidentDeleter> r24pool;
    bool r24failed=false;
    std::vector<ResidentJob> r24jobs;
    // High-water index of the stable device slots allocated to this view stream.
    size_t resident_pending = 0;
    std::vector<size_t> resident_free;
    size_t resident_partial_yields=0, resident_reused_slots=0;
    uint64_t producer_applied=0,producer_waves=0,producer_crossed=0;
    std::vector<r24::BatchArg> r24batch;

    static void export_r24(ResidentJob&j) {
        auto&g=j.g;if(!j.r) j.r=std::make_unique<r24::BatchState>();auto&r=*j.r;
        r.overflow=false;r.nt=g.tiles.size();r.na=g.active_tiles.size();r.ne=r.nn=0;r.live=g.live_pop;r.last_b4=g.last_b4;r.last_odd=g.last_stab_odd;
        for(int i=0;i<r.nt;++i){const auto&a=g.tiles[i];auto&v=r.t[i];v.x=a.tx;v.y=a.ty;v.pop=a.pop;v.nz=a.nbr_nz_mask;v.rim=a.rim_wm;v.dirty=a.dirty_mask;v.active=a.active;v.queued=a.queued;v.prev_nz=a.r1_nz;
            std::copy_n(a.nbr,8,v.nbr);std::copy_n(a.row,32,v.row);std::copy_n(a.r1+4,24,v.prev);}
        std::copy(g.active_tiles.begin(),g.active_tiles.end(),r.active);
        j.tracks.clear();for(const auto&t:g.peeled_gliders)j.tracks.emplace_back(t.x0,t.y0,t.dx,t.dy,t.gen_peeled,t.m9,t.m25_r1);
        auto&c=j.ctrl;c.at=g.total_gen();c.limit=0;c.count=g.pop_count;c.ray=g.next_ray_gen;c.peel=g.next_peel_gen;c.check=g.next_check_gen;c.force=g.unconditional_next;
        c.peel_enabled=g.peel_enabled;std::copy(g.pop_hist.begin(),g.pop_hist.end(),c.hist);
    }
    static void import_r24(ResidentJob&j,int rounds) {
        auto&g=j.g;auto&r=*j.r;auto&c=j.ctrl;const bool grew=size_t(r.nt)!=g.tiles.size();
        g.tiles.resize(r.nt);
        for(int i=0;i<r.nt;++i){auto&a=g.tiles[i];const auto&v=r.t[i];a.tx=v.x;a.ty=v.y;a.pop=v.pop;a.nbr_nz_mask=v.nz;a.rim_wm=v.rim;a.dirty_mask=v.dirty;
            a.active=v.active;a.queued=v.queued;a.r1_nz=v.prev_nz;
            std::copy_n(v.nbr,8,a.nbr);std::copy_n(v.row,32,a.row);std::fill_n(a.r1,4,0u);std::fill_n(a.r1+28,4,0u);std::copy_n(v.prev,24,a.r1+4);}
        if(grew){size_t m=g.buckets.size();while(size_t(r.nt)*10>=m*6)m*=2;g.rehash(m);}
        g.active_tiles.assign(r.active,r.active+r.na);g.next_active_tiles.clear();g.live_pop=r.live;g.last_b4=r.last_b4;g.last_stab_odd=r.last_odd;
        g.gen=c.at-g.start_gen;if(rounds)g.has_prev_odd=true;g.pop_count=c.count;std::copy_n(c.hist,32,g.pop_hist.begin());
        g.next_ray_gen=c.ray;g.next_peel_gen=c.peel;g.next_check_gen=c.check;g.unconditional_next=c.force;
    }

    // Only publish after the complete independent packet has passed bounds and
    // tile-mask validation. j.g remains the authoritative original otherwise.
    static bool import_produced_prefix(ResidentJob& j,const cuda::GpuSoupChunkView& v,
                                      uint32_t raw,const cuda::GpuSoupCompactHeader& h,bool& after,r24::Gate& reason){
        if(!v.read_prefix||!v.prefix_context)return false;
        cuda::GpuProducedPrefix p{};p.view_count=v.n_b2_items;
        if(!v.read_prefix(v.prefix_context,raw,h,p)||!p.header||!p.words)return false;
        const auto&z=*static_cast<const r24::Wire*>(p.header);
        if(z.why==r24::Gate::capacity || unsigned(z.why)>unsigned(r24::Gate::tail) || z.slot!=int(raw) || z.reset!=1 ||
           z.nwords<=0 || z.nwords>r24::maxwords || z.rounds>1024 || int64_t(h.gen)+4ll*z.rounds!=z.ctl.at ||
           z.rounds<0 || z.ntracks<0 || size_t(z.ntracks)+j.g.peeled_gliders.size()>r24::T24)return false;
        if(!j.r)j.r=std::make_unique<r24::BatchState>();
        // This packet is a full sparse image relative to default tiles, not a delta
        // against an arbitrary prior resident slot. Never expose decoded scratch on failure.
        j.r->nt=0;r24::Control c{};r24::BatchArg a{};a.state=j.r.get();a.ctl=&c;a.ntracks=int(j.g.peeled_gliders.size());
        a.appended=j.returned_tracks.data();if(!r24::accept(a,z,p.words))return false;
        // The native reset clears the count, not unused ring entries. These must
        // remain byte-exact even when a short new soup inherits a previously used slot.
        if(c.count<0||c.count!=a.rounds||c.at>c.limit || h.peeled_cnt!=j.g.peeled_gliders.size())return false;
        for(int i=0;i<j.r->nt;i++)for(int k=0;k<8;k++){const int n=j.r->t[i].nbr[k];
            if(n< -1||n>=j.r->nt||(n>=0&&j.r->t[n].nbr[7-k]!=i))return false;}
        for(int k=std::min(c.count,32);k<32;++k)c.hist[k]=j.g.pop_hist[k];
        j.ctrl=c;import_r24(j,a.rounds);
        for(int i=0;i<a.added;i++){const auto&t=j.returned_tracks[i];
            j.g.peeled_gliders.push_back({t.x,t.y,int8_t(t.dx),int8_t(t.dy),t.at,t.m9,t.m25});}
        after=a.post;reason=a.why;return true;
    }
    struct R24Spare {
        WorkerContext& w;
        r24::BatchArg* jobs;int n,cursor=0;
        uint64_t quanta=0,iterations=0,completed=0;
        // Bound a quantum to 16 original native four-generation/control
        // iterations. CPU-only mutations target ONLY the reserved tail:
        // none is included in the in-flight prefix on the device. A lost
        // reply cannot roll back this independent, already-accepted work.
        static bool pump(void*opaque){
            auto&v=*static_cast<R24Spare*>(opaque);int accepted=0,empty=0;
            while(accepted<16 && empty<v.n){
                int i=v.cursor++;if(v.cursor==v.n)v.cursor=0;
                auto&g=v.w.r24jobs[v.jobs[i].slot].g;
                if(!g.in_use){++empty;continue;}
                empty=0;v.w.run_stage_b_grid24_body<true>(g,false);
                ++accepted;v.completed+=!g.in_use;
            }
            if(accepted)++v.quanta;v.iterations+=accepted;return accepted!=0;
        }
    };
    void drain_resident24(size_t count,int poolsize,size_t release_quota=0) {
        // The scalar native path is cheaper than launching a short CUDA grid
        // once only a few independent stragglers remain. This is a count of
        // live independent jobs, never a seed or benchmark identifier.
        constexpr int min_jobs=8;
        auto fallback=[&](){for(size_t i=0;i<count;++i)if(r24jobs[i].g.in_use)run_stage_b_grid24_body<false>(r24jobs[i].g,false);};
        if(count<min_jobs || r24failed){fallback();return;}
        if(!r24pool)r24pool.reset(r24_pool_new(poolsize));
        if(!r24pool){r24failed=true;fallback();return;}
        const char*assist=std::getenv("GOLX_GPU_RESIDENT24_ASSIST");
        const int requested=assist?std::atoi(assist):0;
        const char*peel_flag=std::getenv("GOLX_GPU_RESIDENT24_PEEL");
        const bool device_peel=peel_flag&&std::atoi(peel_flag)>0;
        // Percentage of currently live independent soups available to the
        // same CPU worker. They are not copied into the submitted GPU group;
        // subsequent groups see any native changes via their ordinary deltas.
        const int share=requested>0?(requested==1?35:std::clamp(requested,5,70)):0;
        const bool count_stats=share&&std::getenv("GOLX_RESIDENT_STATS");
        uint64_t native_q=0,native_iters=0,native_done=0;
        struct LogSpare {bool enabled;uint64_t &q,&it,&done;
            ~LogSpare(){if(enabled&&it)std::fprintf(stderr,"GOLX_R24_SPARE quanta=%llu iterations=%llu finished=%llu\n",
                static_cast<unsigned long long>(q),static_cast<unsigned long long>(it),static_cast<unsigned long long>(done));}} log{count_stats,native_q,native_iters,native_done};
        while(true){
            // Every submitted slot has now been accepted or replayed natively.
            // Yield full, unchanged survivors in their original slot IDs;
            // only finished slots can accept a new independent soup.
            if (release_quota) {
                size_t vacancies=0;
                for(size_t i=0;i<count;++i) vacancies+=!r24jobs[i].g.in_use;
                if(vacancies>=release_quota) {
                    resident_partial_yields+=vacancies<count;
                    return;
                }
            }
            r24batch.clear();
            for(size_t i=0;i<count;++i){auto&j=r24jobs[i];auto&g=j.g;if(!g.in_use)continue;
                if(g.active_tiles.empty()||!g.live_pop||cfg.max_gen-g.total_gen()<4||g.tiles.size()>r24::C24||g.active_tiles.size()>192||g.peeled_gliders.size()>r24::T24){
                    run_stage_b_grid24_body<false>(g,false);continue;}
                export_r24(j);j.ctrl.limit=cfg.max_gen;j.ctrl.allow=cfg.allow_glider_peeling;j.ctrl.device_peel=device_peel;
                r24batch.push_back({int(i),j.fresh,j.r.get(),&j.ctrl,j.tracks.data(),int(j.tracks.size())});r24batch.back().appended=j.returned_tracks.data();
            }
            if(r24batch.size()<min_jobs){fallback();return;}
            int width=int(r24batch.size());
            const int reserved=share&&width>=2*min_jobs?std::min(width-min_jobs,(width*share+99)/100):0;
            const int ngpu=width-reserved;
            R24Spare spare{*this,r24batch.data()+ngpu,reserved};
            bool ok=reserved?r24_pool_assist(r24pool.get(),r24batch.data(),ngpu,256,&R24Spare::pump,&spare)
                            :r24_pool_call(r24pool.get(),r24batch.data(),ngpu,256);
            native_q+=spare.quanta;native_iters+=spare.iterations;native_done+=spare.completed;
            if(!ok){
                // The submitted native checkpoints are untouched. Reserved CPU
                // jobs retain their own exact progress, including completions.
                r24failed=true;fallback();return;
            }
            for(int jgpu=0;jgpu<ngpu;++jgpu){auto&a=r24batch[jgpu];auto&j=r24jobs[a.slot];j.fresh=false;
                if(a.why==r24::Gate::capacity){run_stage_b_grid24_body<false>(j.g,false);continue;}
                import_r24(j,a.rounds);
                for(int k=0;k<a.added;++k){const auto&t=j.returned_tracks[k];j.g.peeled_gliders.push_back({
                    t.x,t.y,int8_t(t.dx),int8_t(t.dy),t.at,t.m9,t.m25});}
                if(a.why!=r24::Gate::run)run_stage_b_grid24_body<true>(j.g,a.post);
            }
        }
    }
#endif
#endif

    void drain_stage_b_pool24(bool drain_all) {
        (void)drain_all;
#if defined(__GNUC__) || defined(__clang__)
        run_stage_b_grid24();
#endif
    }

    inline void make_seed(uint64_t soup_idx, SoupSeed& seed_out) const {
        if (cfg.use_hashsoup) {
            fast_hashsoup(prehash_prefix, soup_idx, parsed_sym, cfg.symmetry, seed_out);
        } else {
            fast_prng_soup(soup_idx, prng_seed_hash, seed_out);
        }
    }

    inline void load_seed_soa(uint64_t* plane, int stride, int lane, const SoupSeed& seed) {
        const int w = std::clamp(seed.width, 0, 64);
        const int h = std::clamp(seed.height, 0, 32);
        const int ox = (64 - w) / 2;
        const int oy = (64 - h) / 2;
        const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
        for (int y = 0; y < oy; ++y) plane[y * stride + lane] = 0ULL;
        for (int y = 0; y < h; ++y) plane[(oy + y) * stride + lane] = (seed.rows[y] & mask) << ox;
        for (int y = oy + h; y < 64; ++y) plane[y * stride + lane] = 0ULL;
    }

    inline void clear_lane_soa(uint64_t* plane, int stride, int lane) {
        for (int y = 0; y < 64; ++y) plane[y * stride + lane] = 0ULL;
    }

    template <int NLanes>
    void process_chunk_simd(uint64_t start_idx, uint64_t end_idx) {
        const int eff_stage_a_max = (std::max(0, std::min(cfg.stage_a_max_gen, cfg.max_gen)) & ~1);
        if (eff_stage_a_max < 2 || rule.lut[0] != 0) {
            SoupSeed seed;
            uint64_t rows[64];
            for (uint64_t idx = start_idx; idx < end_idx; ++idx) {
                make_seed(idx, seed);
                load_seed_soa(rows, 1, 0, seed);
                if (cfg.max_gen == 0) {
                    ++stage_a_stabilized;
                    extract_ash_64x64(rows, idx, false);
                } else {
                    ++stage_b_promoted;
                    if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                        stage_b_grid24.load_64x64(rows, nullptr, 0, idx);
                        run_stage_b_grid24();
#endif
                    } else {
                        int slot = find_free_stage_b_slot();
                        if (slot < 0) {
                            drain_stage_b_pool<NLanes>(false);
                            slot = find_free_stage_b_slot();
                        }
                        stage_b_pool[slot].load_64x64(rows, nullptr, 0, idx);
                    }
                }
            }
            if (use_tile24) drain_stage_b_pool24(true);
            else drain_stage_b_pool<NLanes>(true);
            return;
        }

        // 4 rotating 4 KiB planes (16 KiB total, L1d resident) for exact odd/even p2 parity
        alignas(64) uint64_t buf0[64 * NLanes]{};
        alignas(64) uint64_t buf1[64 * NLanes]{};
        alignas(64) uint64_t buf2[64 * NLanes]{};
        alignas(64) uint64_t buf3[64 * NLanes]{};
        uint64_t* cur = buf0;
        uint64_t* p1 = buf1;
        uint64_t* p2 = buf2;
        uint64_t* p3 = buf3;

        uint64_t lane_soup[NLanes]{};
        int lane_gen[NLanes]{};
        uint8_t active_mask = 0;

        uint64_t next_idx = start_idx;
        SoupSeed seed;

        for (int l = 0; l < NLanes; ++l) {
            if (next_idx < end_idx) {
                lane_soup[l] = next_idx++;
                lane_gen[l] = 0;
                make_seed(lane_soup[l], seed);
                load_seed_soa(cur, NLanes, l, seed);
                active_mask |= static_cast<uint8_t>(1u << l);
            }
        }

        constexpr uint64_t kColBorderMask = 0xC000000000000003ULL;

        while (active_mask != 0) {
            if constexpr (NLanes == 8) {
#if defined(__GNUC__) || defined(__clang__)
                if (rule.kind == RuleKind::B3S23) {
                    b3s23_step_8x64_avx512(cur, p3);
                    b3s23_step_8x64_avx512(p3, p2);
                } else {
                    compiled.step_8x64_avx512(cur, p3);
                    compiled.step_8x64_avx512(p3, p2);
                }
#else
                compiled.step_8x64_avx512(cur, p3);
                compiled.step_8x64_avx512(p3, p2);
#endif
            } else if constexpr (NLanes == 4) {
#if defined(__GNUC__) || defined(__clang__)
                if (rule.kind == RuleKind::B3S23) {
                    b3s23_step_4x64_avx2(cur, p3);
                    b3s23_step_4x64_avx2(p3, p2);
                } else {
                    compiled.step_4x64_avx2(cur, p3);
                    compiled.step_4x64_avx2(p3, p2);
                }
#else
                compiled.step_4x64_avx2(cur, p3);
                compiled.step_4x64_avx2(p3, p2);
#endif
            } else {
                compiled.step_64x64(cur, p3);
                compiled.step_64x64(p3, p2);
            }

            uint64_t* old_cur = cur;
            uint64_t* old_p1 = p1;
            cur = p2;
            p1 = p3;
            p2 = old_cur;
            p3 = old_p1;

            uint8_t diff_nz_mask = 0;
            uint8_t border_mask = 0;
            if constexpr (NLanes == 8) {
#if defined(__GNUC__) || defined(__clang__)
                check_8x64_avx512(cur, p1, p2, diff_nz_mask, border_mask);
#else
                for (int y = 0; y < 64; ++y) {
                    const uint64_t* c_r = cur + y * 8;
                    const uint64_t* p1_r = p1 + y * 8;
                    const uint64_t* p2_r = p2 + y * 8;
                    const bool is_border_row = (y <= 1 || y >= 62);
                    for (int l = 0; l < 8; ++l) {
                        if (c_r[l] != p2_r[l]) diff_nz_mask |= static_cast<uint8_t>(1u << l);
                        const uint64_t both = c_r[l] | p1_r[l];
                        if (both & kColBorderMask) border_mask |= static_cast<uint8_t>(1u << l);
                        if (is_border_row && both) border_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
#endif
            } else if constexpr (NLanes == 4) {
#if defined(__GNUC__) || defined(__clang__)
                check_4x64_avx2(cur, p1, p2, diff_nz_mask, border_mask);
#else
                uint64_t diff[4]{};
                uint64_t col_or[4]{};
                uint64_t row_border_or[4]{};
                for (int y = 0; y < 64; ++y) {
                    const uint64_t* c_r = cur + y * 4;
                    const uint64_t* p1_r = p1 + y * 4;
                    const uint64_t* p2_r = p2 + y * 4;
                    const bool is_border_row = (y <= 1 || y >= 62);
                    for (int l = 0; l < 4; ++l) {
                        diff[l] |= (c_r[l] ^ p2_r[l]);
                        const uint64_t both = c_r[l] | p1_r[l];
                        col_or[l] |= both;
                        if (is_border_row) row_border_or[l] |= both;
                    }
                }
                for (int l = 0; l < 4; ++l) {
                    if (diff[l] != 0) diff_nz_mask |= static_cast<uint8_t>(1u << l);
                    if ((row_border_or[l] != 0) || ((col_or[l] & kColBorderMask) != 0)) {
                        border_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
#endif
            } else {
                uint64_t diff[NLanes]{};
                uint64_t col_or[NLanes]{};
                uint64_t row_border_or[NLanes]{};
                for (int y = 0; y < 64; ++y) {
                    const uint64_t* c_r = cur + y * NLanes;
                    const uint64_t* p1_r = p1 + y * NLanes;
                    const uint64_t* p2_r = p2 + y * NLanes;
                    const bool is_border_row = (y <= 1 || y >= 62);
                    for (int l = 0; l < NLanes; ++l) {
                        diff[l] |= (c_r[l] ^ p2_r[l]);
                        const uint64_t both = c_r[l] | p1_r[l];
                        col_or[l] |= both;
                        if (is_border_row) row_border_or[l] |= both;
                    }
                }
                for (int l = 0; l < NLanes; ++l) {
                    if (diff[l] != 0) diff_nz_mask |= static_cast<uint8_t>(1u << l);
                    if ((row_border_or[l] != 0) || ((col_or[l] & kColBorderMask) != 0)) {
                        border_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
            }

            for (int l = 0; l < NLanes; ++l) {
                if ((active_mask & (1u << l)) == 0) continue;
                lane_gen[l] += 2;

                const bool border = ((border_mask & (1u << l)) != 0);
                const bool p2_eq = ((diff_nz_mask & (1u << l)) == 0);
                const bool timeout = (lane_gen[l] >= eff_stage_a_max);

                if (border || p2_eq || timeout) {
                    uint64_t lane_rows[64];
                    for (int y = 0; y < 64; ++y) lane_rows[y] = cur[y * NLanes + l];

                    if (p2_eq && !border) {
                        ++stage_a_stabilized;
                        if (lane_gen[l] >= 4) {
                            uint64_t diff_odd = 0;
                            for (int y = 0; y < 64; ++y) {
                                diff_odd |= (p1[y * NLanes + l] ^ p3[y * NLanes + l]);
                            }
                            if (diff_odd == 0) {
                                for (int y = 0; y < 64; ++y) lane_rows[y] = p1[y * NLanes + l];
                            }
                        }
                        extract_ash_64x64(lane_rows, lane_soup[l], true);
                    } else if (lane_gen[l] >= cfg.max_gen) {
                        extract_ash_64x64(lane_rows, lane_soup[l], false);
                    } else {
                        uint64_t prev_rows[64];
                        for (int y = 0; y < 64; ++y) prev_rows[y] = p1[y * NLanes + l];

                        if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                            ++stage_b_promoted;
                            stage_b_grid24.load_64x64(lane_rows, prev_rows, lane_gen[l], lane_soup[l]);
                            run_stage_b_grid24();
#endif
                        } else {
                            ++stage_b_promoted;
                            int slot = find_free_stage_b_slot();
                            if (slot < 0) {
                                drain_stage_b_pool<NLanes>(false);
                                slot = find_free_stage_b_slot();
                            }
                            stage_b_pool[slot].load_64x64(lane_rows, prev_rows, lane_gen[l], lane_soup[l]);
                        }
                    }

                    if (next_idx < end_idx) {
                        lane_soup[l] = next_idx++;
                        lane_gen[l] = 0;
                        make_seed(lane_soup[l], seed);
                        load_seed_soa(cur, NLanes, l, seed);
                    } else {
                        clear_lane_soa(cur, NLanes, l);
                        active_mask &= static_cast<uint8_t>(~(1u << l));
                    }
                }
            }
        }

        if (use_tile24) {
            drain_stage_b_pool24(true);
        } else {
            drain_stage_b_pool<NLanes>(true);
        }
    }

    void run_chunk(uint64_t start_idx, uint64_t end_idx) {
        if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl) {
            process_chunk_simd<8>(start_idx, end_idx);
        } else if (cpu.avx2) {
            process_chunk_simd<4>(start_idx, end_idx);
        } else {
            process_chunk_simd<1>(start_idx, end_idx);
        }
    }

    template <int NLanes>
    void process_gpu_items_generic(const std::vector<cuda::GpuSoupResultItem>& items,
                                   std::atomic<size_t>& next_item) {
        const size_t total = items.size();
        const size_t kBatch = (use_tile24 && total >= 2048) ? 8 : 1;
        while (true) {
            const size_t start = next_item.fetch_add(kBatch, std::memory_order_relaxed);
            if (start >= total) break;
            const size_t end = std::min(total, start + kBatch);
            for (size_t idx = start; idx < end; ++idx) {
                const cuda::GpuSoupResultItem& it = items[idx];
                const uint32_t f = it.flags;
                if (f & cuda::GPU_SOUP_EMPTY_64) {
                    ++stage_a_stabilized;
                } else if (f & cuda::GPU_SOUP_STABLE_64) {
                    ++stage_a_stabilized;
                    extract_ash_64x64(it.rows_64.data(), it.soup_idx, true);
                } else if (f & cuda::GPU_SOUP_MAXGEN_64) {
                    extract_ash_64x64(it.rows_64.data(), it.soup_idx, false);
                } else if (f & cuda::GPU_SOUP_STABLE_128) {
                    ++stage_b_promoted;
                    extract_ash_128x128(it.rows_128.data(), it.min_y, it.max_y, it.soup_idx, true);
                } else if (f & cuda::GPU_SOUP_MAXGEN_128) {
                    ++stage_b_promoted;
                    extract_ash_128x128(it.rows_128.data(), it.min_y, it.max_y, it.soup_idx, false);
                } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_64) {
                    ++stage_b_promoted;
                    if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                        stage_b_grid24.load_64x64(it.rows_64.data(), it.prev_64.data(), it.gen, it.soup_idx);
                        run_stage_b_grid24();
#endif
                    } else {
                        int slot = find_free_stage_b_slot();
                        if (slot < 0) {
                            drain_stage_b_pool<NLanes>(false);
                            slot = find_free_stage_b_slot();
                        }
                        stage_b_pool[slot].load_64x64(it.rows_64.data(), it.prev_64.data(), it.gen, it.soup_idx);
                    }
                } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_128) {
                    ++stage_b_promoted;
                    if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                        stage_b_grid24.load_128x128(it.rows_128.data(), it.prev_128.data(), it.gen, it.soup_idx);
                        run_stage_b_grid24();
#endif
                    } else {
                        int slot = find_free_stage_b_slot();
                        if (slot < 0) {
                            drain_stage_b_pool<NLanes>(false);
                            slot = find_free_stage_b_slot();
                        }
                        stage_b_pool[slot].load_128x128(it.rows_128.data(), it.prev_128.data(), it.gen, it.soup_idx);
                    }
                }
            }
        }
        if (use_tile24) {
            drain_stage_b_pool24(true);
        } else {
            drain_stage_b_pool<NLanes>(true);
        }
    }

    void process_gpu_items(const std::vector<cuda::GpuSoupResultItem>& items,
                           std::atomic<size_t>& next_item) {
        if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl) {
            process_gpu_items_generic<8>(items, next_item);
        } else if (cpu.avx2) {
            process_gpu_items_generic<4>(items, next_item);
        } else {
            process_gpu_items_generic<1>(items, next_item);
        }
    }

#ifdef GOLX_VERIFY_SPARSE48
    struct Audit48 {cuda::GpuSparse48Snapshot snap; int width;};
    std::map<uint64_t,Audit48> s48audit; unsigned s48matched=0,s48bad=0,s48outside=0,s48types[5]{};
    void audit_sparse48(const FastSparseGrid48&g,unsigned why){
        auto it=s48audit.find(g.soup_idx);if(it==s48audit.end())return;
        auto &v=it->second.snap;const int limit=it->second.width;std::vector<uint32_t> cells;bool outside=false;
        for(const auto&t:g.tiles)for(int ly=0;ly<48;ly++){uint64_t b=t.rows[0][ly];while(b){const int x=t.tx*48+ctz64(b),y=t.ty*48+ly;b&=b-1;
            outside|=x<0||y<0||x>=limit||y>=limit;cells.push_back(uint32_t(x+16384)|(uint32_t(y+16384)<<15)|(uint32_t(t.active)<<30));}}
        std::sort(cells.begin(),cells.end());bool ok=v.kind==why&&v.at==g.total_gen()&&v.n==cells.size()&&v.n<=v.capacity;
        if(ok){std::sort(v.cell,v.cell+v.n);ok=std::equal(cells.begin(),cells.end(),v.cell);}
        if(ok){++s48matched;s48outside+=outside;++s48types[why];}else{++s48bad;std::fprintf(stderr,"SPARSE48_WRONG soup=%llu nativeGen=%d nativeWhy=%u pktGen=%d pktWhy=%u\n",(unsigned long long)g.soup_idx,g.total_gen(),why,v.at,v.kind);}
        s48audit.erase(it);
    }
#endif
    unsigned sparse48_trials=0,sparse48_finished=0;
    bool consume_sparse48(const cuda::GpuSoupChunkView&v,const cuda::GpuSoupCompactHeader&h,uint64_t si){
        if(use_tile24 || !(h.flags&cuda::GPU_SOUP_SPARSE48_SNAPSHOT) || h.peeled_cnt ||
           !v.sparse48 || h.peeled_off>=v.n_sparse48)return false;
        const auto&z=v.sparse48[h.peeled_off];
        if(z.kind<1 || z.kind>4 || z.n>cuda::GpuSparse48Snapshot::capacity || z.at<=h.gen || z.at>cfg.max_gen || ((z.at-h.gen)&7))return false;
        ++sparse48_trials;
        auto&g=scratch_grid48;g.reset();g.start_gen=h.gen;g.gen=z.at-h.gen;g.soup_idx=si;g.in_use=true;
        for(unsigned i=0;i<z.n;i++){
            uint32_t p=z.cell[i];int x=int(p&32767u)-16384,y=int((p>>15)&32767u)-16384;
            int tx=x>=0?x/48:-((-x+47)/48),ty=y>=0?y/48:-((-y+47)/48);
            uint32_t id=g.get_or_create_tile(tx,ty);auto&t=g.tiles[id];const auto bit=1ull<<(x-tx*48);
            if(t.rows[0][y-ty*48]&bit){g.reset();return false;}
            t.rows[0][y-ty*48]|=bit;++t.pop;++g.live_pop;
            if(p&(1u<<30))g.mark_active(id);
        }
        if(z.kind<3){finish_stage_b_grid(g,false);return true;}
        extract_fast_comps_48(g);
        if(!check_fast_comps_stabilized((z.kind==4 || z.at>=2048)?256:32)){g.reset();return false;}
        finish_stage_b_grid(g,true);return true;
    }

    template <int NLanes>
    void process_gpu_view_generic(const cuda::GpuSoupChunkView& view,
                                  std::atomic<size_t>& next_item,
                                  const uint32_t* order, bool final_view) {
        const size_t n_a = view.n_a_items;
        const size_t n_b = view.n_b_items;
        const size_t n_b2 = view.n_b2_items;
        const size_t n_b3 = view.n_b3_items;
        const bool v_sparse48_active=view.n_sparse48!=0;
        const size_t total = n_a + n_b + n_b2 + n_b3;
        const size_t kBatch = (!order && total >= 2048) ? 8 : 1;

#if defined(GOLX_HAS_RESIDENT24)
        // This optional transition computes exactly the B3/S23 truth table and
        // AVX512 pair ordering. Ineligible rules/CPUs keep their original route.
        const char*setting=std::getenv("GOLX_GPU_RESIDENT24");
        const int level=setting?std::atoi(setting):0;
        const int r_size=level>0 && !r24failed && use_avx512 && cuda::detail::soup_has_resident_worker_capability(rule)
            ? (level==1?96:std::clamp(level,8,192)):0;
        const bool carry = std::getenv("GOLX_GPU_RESIDENT24_CARRY") != nullptr;
        const char* rfill=std::getenv("GOLX_GPU_RESIDENT24_REFILL");
        const int pct=rfill?std::atoi(rfill):0;
        // Refill at the quarter-empty watermark by default. Changing the
        // watermark affects only admission, not a soup's state or its limits.
        const size_t refill=(r_size && pct>0)
            ? std::max<size_t>(1,(size_t(r_size)*(pct==1?25:std::clamp(pct,5,90))+99)/100) : 0;
        size_t& r_count=resident_pending;
        const char* admit64_cfg=std::getenv("GOLX_GPU_R24_CPU64");
        const bool admit64=admit64_cfg && std::atoi(admit64_cfg)>0;
        // Only the source loader differs. Keep one original transaction queue,
        // one release/refill order and one authoritative fallback for all jobs.
        auto admit_native=[&](auto&& load) {
            size_t slot;
            if(refill && !resident_free.empty()){
                slot=resident_free.back();resident_free.pop_back();++resident_reused_slots;
            } else {
                slot=r_count++;if(slot==r24jobs.size())r24jobs.emplace_back();
            }
            auto& j=r24jobs[slot];j.fresh=true;load(j);
            if(r_count==size_t(r_size) && resident_free.empty()){
                drain_resident24(r_count,r_size,refill);
                if(refill && !r24failed){
                    for(size_t k=r_count;k>0;--k)if(!r24jobs[k-1].g.in_use)resident_free.push_back(k-1);
                } else {r_count=0;resident_free.clear();}
            }
        };
#endif
        while (true) {
            const size_t start = next_item.fetch_add(kBatch, std::memory_order_relaxed);
            if (start >= total) break;
            const size_t end = std::min(total, start + kBatch);
            for (size_t pos = start; pos < end; ++pos) {
                const size_t idx = order ? order[pos] : pos;
                if(v_sparse48_active && idx<n_a+n_b+n_b2){
                    const auto& sh=idx<n_a?view.a_headers[idx]:(idx<n_a+n_b?view.b_headers[idx-n_a]:view.b2_headers[idx-n_a-n_b]);
#if defined(GOLX_VERIFY_SPARSE48)
                    if((sh.flags&cuda::GPU_SOUP_SPARSE48_SNAPSHOT)&&sh.peeled_off<view.n_sparse48&&view.sparse48)
                        s48audit[view.base_soup_idx+sh.local_idx]={view.sparse48[sh.peeled_off],idx<n_a?64:idx<n_a+n_b?128:256};
#else
                    if((sh.flags&cuda::GPU_SOUP_SPARSE48_SNAPSHOT)&&consume_sparse48(view,sh,view.base_soup_idx+sh.local_idx)){++sparse48_finished;++stage_b_promoted;continue;}
#endif
                }
                if (idx < n_a) {
                    const cuda::GpuSoupCompactHeader& h = view.a_headers[idx];
                    const uint64_t soup_idx = view.base_soup_idx + h.local_idx;
                    const uint32_t f = h.flags;
                    if (f & cuda::GPU_SOUP_EMPTY_64) {
                        ++stage_a_stabilized;
                    } else if (f & (cuda::GPU_SOUP_STABLE_64 | cuda::GPU_SOUP_MAXGEN_64)) {
                        const bool is_stab = (f & cuda::GPU_SOUP_STABLE_64) != 0u;
                        if (is_stab) ++stage_a_stabilized;
                        if (h.max_y >= h.min_y) {
                            uint64_t rows[64]{};
                            const int nrows = h.max_y - h.min_y + 1;
                            const uint64_t* src = view.a_payload + h.payload_off;
                            for (int r = 0; r < nrows; ++r) {
                                rows[h.min_y + r] = src[r];
                            }
                            extract_ash_64x64(rows, soup_idx, is_stab);
                        }
                    } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_64) {
                        ++stage_b_promoted;
                        uint64_t rows[64]{};
                        uint64_t prev[64]{};
                        if (h.max_y >= h.min_y) {
                            const int nrows = h.max_y - h.min_y + 1;
                            const uint64_t* src = view.a_payload + h.payload_off;
                            for (int r = 0; r < nrows; ++r) {
                                rows[h.min_y + r] = src[r];
                                prev[h.min_y + r] = src[nrows + r];
                            }
                        }
                        if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
#ifdef GOLX_HAS_RESIDENT24
                            if(admit64 && r_size && !r24failed){
                                // The original 64² header is the unpeeled immutable Stage-A
                                // checkpoint. Do not use the abandoned B256 generation/ledger.
                                admit_native([&](ResidentJob& j){auto& g=j.g;g.load_64x64(rows,prev,h.gen,soup_idx);});
                            }else
#endif
                            {
                            stage_b_grid24.load_64x64(rows, prev, h.gen, soup_idx);
                            run_stage_b_grid24();
                            }
#endif
                        } else {
                            int slot = find_free_stage_b_slot();
                            if (slot < 0) {
                                drain_stage_b_pool<NLanes>(false);
                                slot = find_free_stage_b_slot();
                            }
                            stage_b_pool[slot].load_64x64(rows, prev, h.gen, soup_idx);
                        }
                    }
                } else if (idx < n_a + n_b) {
                    const cuda::GpuSoupCompactHeader& h = view.b_headers[idx - n_a];
                    const uint64_t soup_idx = view.base_soup_idx + h.local_idx;
                    const uint32_t f = h.flags;
                    if (f & (cuda::GPU_SOUP_STABLE_128 | cuda::GPU_SOUP_MAXGEN_128)) {
                        ++stage_b_promoted;
                        if (h.max_y >= h.min_y) {
                            uint64_t rows128[256]{};
                            const int nrows = h.max_y - h.min_y + 1;
                            const uint64_t* src = view.b_payload + static_cast<size_t>(h.payload_off) * 2u;
                            for (int r = 0; r < nrows; ++r) {
                                const int y = h.min_y + r;
                                rows128[2 * y + 0] = src[static_cast<size_t>(r) * 2u + 0u];
                                rows128[2 * y + 1] = src[static_cast<size_t>(r) * 2u + 1u];
                            }
                            if ((f & cuda::GPU_SOUP_PERIODIC_GT2) != 0u) {
                                scratch_grid48.load_128x128(rows128, nullptr, h.gen, soup_idx);
                                if (!try_extract_periodic_no_patho_48(scratch_grid48, soup_idx)) {
                                    if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                                        stage_b_grid24.load_128x128(rows128, nullptr, h.gen, soup_idx);
                                        run_stage_b_grid24();
#endif
                                    } else {
                                        int slot = find_free_stage_b_slot();
                                        if (slot < 0) {
                                            drain_stage_b_pool<NLanes>(false);
                                            slot = find_free_stage_b_slot();
                                        }
                                        stage_b_pool[slot].load_128x128(rows128, nullptr, h.gen, soup_idx);
                                    }
                                }
                            } else {
                                extract_ash_128x128(rows128, h.min_y, h.max_y, soup_idx,
                                                    (f & cuda::GPU_SOUP_STABLE_128) != 0u);
                            }
                        }
                    } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_128) {
                        ++stage_b_promoted;
                        uint64_t rows128[256]{};
                        uint64_t prev128[256]{};
                        if (h.max_y >= h.min_y) {
                            const int nrows = h.max_y - h.min_y + 1;
                            const uint64_t* src = view.b_payload + static_cast<size_t>(h.payload_off) * 2u;
                            for (int r = 0; r < nrows; ++r) {
                                const int y = h.min_y + r;
                                rows128[2 * y + 0] = src[static_cast<size_t>(r) * 2u + 0u];
                                rows128[2 * y + 1] = src[static_cast<size_t>(r) * 2u + 1u];
                                prev128[2 * y + 0] = src[static_cast<size_t>(nrows + r) * 2u + 0u];
                                prev128[2 * y + 1] = src[static_cast<size_t>(nrows + r) * 2u + 1u];
                            }
                        }
                        if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                            stage_b_grid24.load_128x128(rows128, prev128, h.gen, soup_idx);
                            attach_gpu_peeled_gliders_24(stage_b_grid24, view, h);
                            run_stage_b_grid24();
#endif
                        } else {
                            int slot = find_free_stage_b_slot();
                            if (slot < 0) {
                                drain_stage_b_pool<NLanes>(false);
                                slot = find_free_stage_b_slot();
                            }
                            stage_b_pool[slot].load_128x128(rows128, prev128, h.gen, soup_idx);
                        }
                    }
                } else if (idx < n_a + n_b + n_b2) {
                    const cuda::GpuSoupCompactHeader& h = view.b2_headers[idx - n_a - n_b];
                    const uint64_t soup_idx = view.base_soup_idx + h.local_idx;
                    const uint32_t f = h.flags;
                    if (f & (cuda::GPU_SOUP_STABLE_256 | cuda::GPU_SOUP_MAXGEN_256)) {
                        ++stage_b_promoted;
                        if (h.max_y >= h.min_y) {
                            const uint64_t* src = view.b2_payload + static_cast<size_t>(h.payload_off) * 4u;
                            if ((f & cuda::GPU_SOUP_PERIODIC_GT2) != 0u) {
                                scratch_grid48.load_256x256(src, nullptr, h.min_y, h.max_y, h.gen, soup_idx);
                                if (!try_extract_periodic_no_patho_48(scratch_grid48, soup_idx)) {
                                    if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                                        stage_b_grid24.load_256x256(src, nullptr, h.min_y, h.max_y, h.gen, soup_idx);
                                        run_stage_b_grid24();
#endif
                                    } else {
                                        int slot = find_free_stage_b_slot();
                                        if (slot < 0) {
                                            drain_stage_b_pool<NLanes>(false);
                                            slot = find_free_stage_b_slot();
                                        }
                                        stage_b_pool[slot].load_256x256(src, nullptr, h.min_y, h.max_y, h.gen, soup_idx);
                                    }
                                }
                            } else {
                                extract_ash_256x256(src, h.min_y, h.max_y, soup_idx,
                                                    (f & cuda::GPU_SOUP_STABLE_256) != 0u);
                            }
                        }
                    } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_256) {
                        ++stage_b_promoted;
                        const uint64_t* src_cur = view.b2_payload + static_cast<size_t>(h.payload_off) * 4u;
                        const int nrows = (h.max_y >= h.min_y) ? (h.max_y - h.min_y + 1) : 0;
                        const uint64_t* src_prev = (nrows > 0) ? (src_cur + static_cast<size_t>(nrows) * 4u) : nullptr;
                        if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
#ifdef GOLX_HAS_RESIDENT24
                            if(r_size && !r24failed) {
                                admit_native([&](ResidentJob& j){
                                    auto& g=j.g;
                                    g.load_256x256(src_cur,src_prev,h.min_y,h.max_y,h.gen,soup_idx);
                                    attach_gpu_peeled_gliders_24(g,view,h);
                                    bool post=false;r24::Gate reason=r24::Gate::capacity;
                                    if(import_produced_prefix(j,view,uint32_t(idx-n_a-n_b),h,post,reason)){
                                        ++producer_applied;producer_waves+=j.ctrl.count;producer_crossed+=j.ctrl.count>256;
                                        // A finite fairness yield has no post obligations; true
                                        // pre/post events are handed to the original native owner.
                                        if(reason!=r24::Gate::run)run_stage_b_grid24_body<true>(j.g,post);
                                    }
                                });
                            } else
#endif
                            {
                            stage_b_grid24.load_256x256(src_cur, src_prev, h.min_y, h.max_y, h.gen, soup_idx);
                            attach_gpu_peeled_gliders_24(stage_b_grid24, view, h);
                            run_stage_b_grid24();
                            }
#endif
                        } else {
                            int slot = find_free_stage_b_slot();
                            if (slot < 0) {
                                drain_stage_b_pool<NLanes>(false);
                                slot = find_free_stage_b_slot();
                            }
                            stage_b_pool[slot].load_256x256(src_cur, src_prev, h.min_y, h.max_y, h.gen, soup_idx);
                        }
                    }
                } else {
                    const cuda::GpuSoupCompactHeader& h = view.b3_headers[idx - n_a - n_b - n_b2];
                    const uint64_t soup_idx = view.base_soup_idx + h.local_idx;
                    const uint32_t f = h.flags;
                    if (f & (cuda::GPU_SOUP_STABLE_512 | cuda::GPU_SOUP_MAXGEN_512)) {
                        ++stage_b_promoted;
                        if (h.max_y >= h.min_y) {
                            const uint64_t* src = view.b3_payload + static_cast<size_t>(h.payload_off) * 8u;
                            extract_ash_512x512(src, h.min_y, h.max_y, soup_idx,
                                                ((f & cuda::GPU_SOUP_STABLE_512) != 0u) &&
                                                ((f & cuda::GPU_SOUP_PERIODIC_GT2) == 0u));
                        }
                    } else if (f & cuda::GPU_SOUP_PROMOTE_CPU_512) {
                        ++stage_b_promoted;
                        const uint64_t* src_cur = view.b3_payload + static_cast<size_t>(h.payload_off) * 8u;
                        const int nrows = (h.max_y >= h.min_y) ? (h.max_y - h.min_y + 1) : 0;
                        const uint64_t* src_prev = (nrows > 0) ? (src_cur + static_cast<size_t>(nrows) * 8u) : nullptr;
                        if (use_tile24) {
#if defined(__GNUC__) || defined(__clang__)
                            stage_b_grid24.load_512x512(src_cur, src_prev, h.min_y, h.max_y, h.gen, soup_idx);
                            run_stage_b_grid24();
#endif
                        } else {
                            int slot = find_free_stage_b_slot();
                            if (slot < 0) {
                                drain_stage_b_pool<NLanes>(false);
                                slot = find_free_stage_b_slot();
                            }
                            stage_b_pool[slot].load_512x512(src_cur, src_prev, h.min_y, h.max_y, h.gen, soup_idx);
                        }
                    }
                }
            }
        }
#if defined(GOLX_HAS_RESIDENT24)
        if(r_count && ((!carry && !refill) || final_view)){
            drain_resident24(r_count,r_size); r_count=0; resident_free.clear();
        }
        if(final_view && refill && std::getenv("GOLX_RESIDENT_STATS"))
            std::fprintf(stderr,"GOLX_R24_REFILL partial_yields=%zu reused_slots=%zu\n",
                         resident_partial_yields,resident_reused_slots);
#endif
        if (use_tile24) {
            drain_stage_b_pool24(true);
        } else {
            drain_stage_b_pool<NLanes>(true);
        }
    }

    void process_gpu_view(const cuda::GpuSoupChunkView& view,
                          std::atomic<size_t>& next_item,
                          const uint32_t* order = nullptr, bool final_view = true) {
        if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl) {
            process_gpu_view_generic<8>(view, next_item, order, final_view);
        } else if (cpu.avx2) {
            process_gpu_view_generic<4>(view, next_item, order, final_view);
        } else {
            process_gpu_view_generic<1>(view, next_item, order, final_view);
        }
    }
};

}  // namespace

SoupResult run_soup_search(const SoupConfig& cfg,
                           const RuleSpec& rule,
                           const CompiledRule& compiled) {
    desktop::reset();
    const auto t0 = std::chrono::steady_clock::now();

    if (rule.lut[0] != 0) {
        throw std::invalid_argument("run_soup_search does not support B0 rules (alternating vacuum): " + rule.canonical_name);
    }

    desktop::report("soups", true);

    SoupResult res;
    res.rule = rule.canonical_name;
    res.symmetry = cfg.symmetry;
    res.seed = cfg.seed;

    const uint64_t total_soups = cfg.soups;
    const uint64_t actual_samples = std::min<uint64_t>(total_soups, cfg.sample_count);
    res.sample_indices.reserve(static_cast<size_t>(actual_samples));
    for (uint64_t i = 0; i < actual_samples; ++i) {
        res.sample_indices.push_back(i);
    }

    if (total_soups == 0) {
        desktop::report("soups", true);
        const auto t1 = std::chrono::steady_clock::now();
        res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        return res;
    }

    const CpuFeatures cpu = compiled.cpu();

    if (cfg.use_baseline_cuda && cuda::is_cuda_available() && rule.lut[0] == 0 && cfg.max_gen > 0) {
        const ParsedSym parsed_sym = parse_soup_sym(cfg.symmetry);
        std::string prefix = cfg.seed;
        if (!prefix.empty() && prefix.front() == '@') prefix.erase(0, 1);
        uint64_t sh = 0x123456789abcdef0ULL;
        for (char ch : cfg.seed) sh = splitmix64(sh ^ static_cast<uint8_t>(ch));

        constexpr uint64_t kGpuBatch = 4096;
        WorkerContext host_ctx(cfg, rule, compiled, cpu, actual_samples);
        const int eff_stage_a_max = (std::max(0, std::min(cfg.stage_a_max_gen, cfg.max_gen)) & ~1);

        std::vector<SoupSeed> seeds;
        std::vector<cuda::CudaSoupOutcome> outcomes;
        bool gpu_ok = true;

        for (uint64_t base = 0; base < total_soups; base += kGpuBatch) {
            const uint64_t cnt = std::min(kGpuBatch, total_soups - base);
            seeds.resize(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                if (cfg.use_hashsoup) {
                    fast_hashsoup(prefix, base + i, parsed_sym, cfg.symmetry, seeds[static_cast<size_t>(i)]);
                } else {
                    fast_prng_soup(base + i, sh, seeds[static_cast<size_t>(i)]);
                }
            }
            if (!cuda::eval_soups_stage_a_cuda_baseline(rule.lut, seeds, eff_stage_a_max, outcomes)) {
                gpu_ok = false;
                break;
            }
            desktop::advance("soups", cnt, total_soups);
            for (uint64_t i = 0; i < cnt; ++i) {
                const auto& o = outcomes[static_cast<size_t>(i)];
                if (o.p2_stable && !o.border_touched) {
                    ++host_ctx.stage_a_stabilized;
                    host_ctx.extract_ash_64x64(o.rows.data(), base + i, true);
                } else if (o.gen >= cfg.max_gen) {
                    host_ctx.extract_ash_64x64(o.rows.data(), base + i, false);
                } else {
                    ++host_ctx.stage_b_promoted;
                    int slot = host_ctx.find_free_stage_b_slot();
                    if (slot < 0) {
                        host_ctx.drain_stage_b_pool<8>(false);
                        slot = host_ctx.find_free_stage_b_slot();
                    }
                    host_ctx.stage_b_pool[slot].load_64x64(o.rows.data(), o.prev_rows.data(), o.gen, base + i);
                }
            }
            host_ctx.drain_stage_b_pool<8>(true);
        }

        if (gpu_ok) {
            res.soups_completed = total_soups;
            res.stage_a_stabilized = host_ctx.stage_a_stabilized;
            res.stage_b_promoted = host_ctx.stage_b_promoted;
            for (size_t id = 0; id < host_ctx.id_to_code.size(); ++id) {
                const uint64_t c = host_ctx.id_counts[id];
                if (c > 0) {
                    res.census[host_ctx.id_to_code[id]] += c;
                    res.total_objects += c;
                }
            }
            for (uint64_t s = 0; s < actual_samples; ++s) {
                auto& sc_map = res.sample_censuses[s];
                for (const auto& kv : host_ctx.sample_local_counts[static_cast<size_t>(s)]) {
                    sc_map[host_ctx.id_to_code[kv.first]] += kv.second;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
            res.soups_per_sec = (res.elapsed_sec > 0.0) ? (static_cast<double>(total_soups) / res.elapsed_sec) : 0.0;
            desktop::report("soups", true);
            return res;
        }
        desktop::reset();
        desktop::report("soups", true);
    }

    if (cfg.use_gpu && !cfg.use_baseline_cuda && cuda::is_cuda_available() && rule.lut[0] == 0 && cfg.max_gen > 0) {
        const ParsedSym parsed_sym = parse_soup_sym(cfg.symmetry);
        std::string prefix = cfg.seed;
        if (!prefix.empty() && prefix.front() == '@') prefix.erase(0, 1);
        uint64_t sh = 0x123456789abcdef0ULL;
        for (char ch : cfg.seed) sh = splitmix64(sh ^ static_cast<uint8_t>(ch));

        const cuda::GpuRulePlan plan = cuda::build_gpu_rule_plan(compiled);
        std::string ash_shape_codes[cuda::GpuAshStripPlan::kNumShapes];
        const cuda::GpuAshStripPlan ash_plan =
            cuda::build_gpu_ash_strip_plan(rule, compiled, ash_shape_codes);
        std::vector<std::string> ship_class_codes;
        const cuda::GpuShipPeelTable gpu_ships =
            cuda::build_gpu_ship_peel_table(compiled, &ship_class_codes);

        cuda::GpuSoupBatchConfig bcfg;
        bcfg.native_sparse48_checkpoints=true;
        bcfg.total_soups = total_soups;
        bcfg.seed_prefix = prefix;
        bcfg.symmetry = cfg.symmetry;
        bcfg.use_hashsoup = cfg.use_hashsoup;
        bcfg.prng_seed_hash = sh;
        bcfg.eff_stage_a_max = (std::max(0, std::min(cfg.stage_a_max_gen, cfg.max_gen)) & ~1);
        bcfg.max_gen = cfg.max_gen;
        bcfg.stage_b_max_delta = (plan.tier == cuda::GpuRuleTier::B3S23Fast) ? 8192 : 1024;
        bcfg.sample_count = actual_samples;
        bcfg.batch_size = cuda::detail::requested_soup_batch_size(plan.tier,total_soups);
        bcfg.ash_strip = ash_plan;
        bcfg.ship_table = (gpu_ships.num_entries > 0u) ? &gpu_ships : nullptr;
        bcfg.enable_stage_b2_256 = true;
        bcfg.enable_stage_b3_512 = (cfg.max_gen <= 2048) || (plan.tier == cuda::GpuRuleTier::B3S23Fast);

        const int n_threads = std::max(1, cfg.threads);
        const bool use_gpu_ash_screen = cuda::detail::soup_uses_deferred_device_ash(plan.tier,cfg.max_gen);
        std::vector<std::unique_ptr<WorkerContext>> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.push_back(std::make_unique<WorkerContext>(cfg, rule, compiled, cpu, actual_samples));
            workers.back()->defer_unknown_ash = use_gpu_ash_screen;
        }
        bcfg.allow_stage_b_odd_phase = workers[0]->use_tile24;
#ifdef GOLX_HAS_RESIDENT24
        auto enabled=[](const char*k){const char*v=std::getenv(k);return v&&std::atoi(v)>0;};
        bcfg.enable_producer_prefix=workers[0]->use_avx512&&rule.kind==RuleKind::B3S23&&
            enabled("GOLX_GPU_RESIDENT24")&&enabled("GOLX_GPU_PRODUCER_PREFIX");
        bcfg.prefix_allow=cfg.allow_glider_peeling;bcfg.prefix_peel=enabled("GOLX_GPU_RESIDENT24_PEEL");
        bcfg.prefix_wake=enabled("GOLX_GPU_RESIDENT24_WAKE");
#endif

        uint32_t ash_code_ids[cuda::GpuAshStripPlan::kNumShapes];
        for (int s = 0; s < cuda::GpuAshStripPlan::kNumShapes; ++s) {
            if ((ash_plan.enable_mask & (1u << s)) != 0u && !ash_shape_codes[s].empty()) {
                ash_code_ids[s] = workers[0]->intern_code(ash_shape_codes[s]);
            } else {
                ash_code_ids[s] = UINT32_MAX;
            }
        }
        std::vector<uint32_t> ship_code_ids(ship_class_codes.size(), UINT32_MAX);
        for (size_t k = 0; k < ship_class_codes.size(); ++k) {
            if (!ship_class_codes[k].empty()) {
                ship_code_ids[k] = workers[0]->intern_code(ship_class_codes[k]);
            }
        }

        std::mutex mtx;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        const cuda::GpuSoupChunkView* cur_view = nullptr;
        bool cur_final_view = false;
        std::vector<uint32_t> order;
        std::atomic<size_t> next_item{0};
        uint64_t epoch = 0;
        int active_workers = 0;
        bool stop = false;
        std::vector<std::thread> pool;

        if (n_threads > 1) {
            pool.reserve(static_cast<size_t>(n_threads - 1));
            for (int t = 1; t < n_threads; ++t) {
                pool.emplace_back([&, t]() {
                    uint64_t my_epoch = 0;
                    WorkerContext& ctx = *workers[static_cast<size_t>(t)];
                    while (true) {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || epoch != my_epoch; });
                        if (stop) break;
                        my_epoch = epoch;
                        const auto* view_ptr = cur_view;
                        const bool final_view = cur_final_view;
                        lk.unlock();

                        if (view_ptr) {
                            ctx.process_gpu_view(*view_ptr, next_item, order.empty() ? nullptr : order.data(), final_view);
                        }

                        lk.lock();
                        if (--active_workers == 0) {
                            cv_done.notify_one();
                        }
                    }
                });
            }
        }

        auto stop_pool = [&]() {
            if (!pool.empty()) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stop = true;
                    cv_work.notify_all();
                }
                for (auto& th : pool) {
                    if (th.joinable()) th.join();
                }
                pool.clear();
            }
        };

        bool gpu_ok = false;

        auto flush_deferred_ash = [&]() {
            size_t total_def = 0;
            for (const auto& w : workers) total_def += w->deferred_ash.size();
            if (total_def == 0) return;

            std::vector<const Pattern2D*> unique_ptrs;
            unique_ptrs.reserve(total_def);
            std::unordered_map<uint64_t, std::vector<uint32_t>> dedup_map;
            dedup_map.reserve(total_def);

            for (auto& w : workers) {
                for (auto& da : w->deferred_ash) {
                    auto& bucket = dedup_map[da.h1];
                    uint32_t found_u = UINT32_MAX;
                    for (uint32_t uid : bucket) {
                        const Pattern2D* rep = unique_ptrs[uid];
                        if (rep->width == da.pat.width &&
                            rep->height == da.pat.height &&
                            rep->cells == da.pat.cells) {
                            found_u = uid;
                            break;
                        }
                    }
                    if (found_u == UINT32_MAX) {
                        found_u = static_cast<uint32_t>(unique_ptrs.size());
                        unique_ptrs.push_back(&da.pat);
                        bucket.push_back(found_u);
                    }
                    da.unique_idx = found_u;
                }
            }

            const int max_p = (cfg.max_gen >= 1024) ? 4096 : 1024;
            std::vector<uint8_t> is_patho(unique_ptrs.size(), 0u);
            if (unique_ptrs.size() >= 8) {
                cuda::screen_ash_periods_cuda(plan, max_p, unique_ptrs, is_patho);
            }

            std::vector<std::string> unique_codes(unique_ptrs.size());
            std::vector<uint32_t> todo_cpu;
            todo_cpu.reserve(unique_ptrs.size());
            for (uint32_t u = 0; u < static_cast<uint32_t>(unique_ptrs.size()); ++u) {
                if (is_patho[u] == 1u) {
                    unique_codes[u] = "PATHOLOGICAL";
                } else {
                    todo_cpu.push_back(u);
                }
            }

            if (!todo_cpu.empty()) {
                auto encode_one = [&](WorkerContext& ctx, uint32_t u) {
                    if (is_patho[u] == 2u) {
                        const Pattern2D& p = *unique_ptrs[u];
                        const std::string w = encode_deferred_wechsler(p, rule.sym);
                        unique_codes[u] = (w == "#")
                            ? ("ov_s" + std::to_string(p.cells.size()))
                            : ("xs" + std::to_string(p.cells.size()) + "_" + w);
                    } else {
                        unique_codes[u] = ctx.ash_cache.get_or_encode_deferred(
                            *unique_ptrs[u], rule, compiled, max_p);
                    }
                };
                if (todo_cpu.size() < 16 || n_threads == 1) {
                    for (uint32_t u : todo_cpu) {
                        encode_one(*workers[0], u);
                    }
                } else {
                    std::atomic<size_t> next_todo{0};
                    const int nt = static_cast<int>(std::min<size_t>(
                        static_cast<size_t>(n_threads), todo_cpu.size()));
                    auto run_tail = [&](int tid) {
                        WorkerContext& ctx = *workers[static_cast<size_t>(tid)];
                        while (true) {
                            const size_t i = next_todo.fetch_add(1, std::memory_order_relaxed);
                            if (i >= todo_cpu.size()) break;
                            encode_one(ctx, todo_cpu[i]);
                        }
                    };
                    std::vector<std::thread> tpool;
                    tpool.reserve(static_cast<size_t>(nt - 1));
                    for (int t = 1; t < nt; ++t) tpool.emplace_back(run_tail, t);
                    run_tail(0);
                    for (auto& th : tpool) th.join();
                }
            }

            for (auto& w : workers) {
                WorkerContext& ctx = *w;
                for (const auto& da : ctx.deferred_ash) {
                    const std::string& code = unique_codes[da.unique_idx];
                    const uint32_t cid = ctx.intern_code(code);
                    if (!ctx.ash_cache.find(da.h1)) {
                        ctx.ash_cache.insert(da.h1, code);
                    }
                    if (da.has_bb64) {
                        ctx.bb_cache.insert(da.bb64, cid, 4u);
                    }
                    ctx.record_code_id(cid, da.soup_idx, da.is_sample);
                }
                ctx.deferred_ash.clear();
            }
        };
        try {
            bool finalizing=false;
            auto on_view = [&](const cuda::GpuSoupChunkView& view) {
                workers[0]->stage_a_stabilized += view.empty_stage_a;
                workers[0]->stage_b_promoted += view.empty_stage_b;
                for (int s = 0; s < cuda::GpuAshStripPlan::kNumShapes; ++s) {
                    if (view.ash_counts[s] > 0 && ash_code_ids[s] != UINT32_MAX) {
                        workers[0]->record_code_count(ash_code_ids[s], view.ash_counts[s]);
                    }
                }
                for (size_t k = 0; k < ship_code_ids.size(); ++k) {
                    if (view.ship_counts[k] > 0 && ship_code_ids[k] != UINT32_MAX) {
                        workers[0]->record_code_count(ship_code_ids[k], view.ship_counts[k]);
                    }
                }
                const uint64_t total_items =
                    static_cast<uint64_t>(view.n_a_items) +
                    static_cast<uint64_t>(view.n_b_items) +
                    static_cast<uint64_t>(view.n_b2_items) +
                    static_cast<uint64_t>(view.n_b3_items);
                const uint64_t chunk_count =
                    total_items + view.empty_stage_a + view.empty_maxgen_a + view.empty_stage_b;
                desktop::advance("soups", chunk_count, total_soups);
                const bool final_view = finalizing;
                if (total_items == 0 && !final_view) return;

                if (n_threads == 1) {
                    next_item.store(0, std::memory_order_relaxed);
                    workers[0]->process_gpu_view(view, next_item, nullptr, final_view);
                } else {
                    // A CPU continuation can take thousands of generations.
                    // Distribute these first, one per claim, then use the cheap
                    // ash extractions to fill the tail of the batch. Build the
                    // index before waking the pool and keep the view immutable.
                    order.clear();
                    if (total_items >= 256 && !use_gpu_ash_screen) {
                        order.resize(static_cast<size_t>(total_items));
                        uint32_t front = 0, back = static_cast<uint32_t>(total_items);
                        uint32_t index = 0;
                        auto enqueue = [&](const cuda::GpuSoupCompactHeader* headers, uint32_t count,
                                           uint32_t promote_flag) {
                            for (uint32_t i = 0; i < count; ++i) {
                                const bool continued = (headers[i].flags & promote_flag) != 0u;
                                order[continued ? front++ : --back] = index++;
                            }
                        };
                        enqueue(view.a_headers, view.n_a_items, cuda::GPU_SOUP_PROMOTE_CPU_64);
                        enqueue(view.b_headers, view.n_b_items, cuda::GPU_SOUP_PROMOTE_CPU_128);
                        enqueue(view.b2_headers, view.n_b2_items, cuda::GPU_SOUP_PROMOTE_CPU_256);
                        enqueue(view.b3_headers, view.n_b3_items, cuda::GPU_SOUP_PROMOTE_CPU_512);
                        if (front == 0) order.clear();
                    }
                    if(view.read_prefix && view.n_b2_items){
                        // Other independent CPU work can overlap the sibling. Preserve
                        // the existing relative order within both classes and each
                        // individual soup's complete original event order.
                        if(order.empty()){order.resize(total_items);std::iota(order.begin(),order.end(),0u);}
                        const size_t lo=size_t(view.n_a_items)+view.n_b_items,hi=lo+view.n_b2_items;
                        std::stable_partition(order.begin(),order.end(),[&](uint32_t i){
                            return i<lo||i>=hi||view.b2_headers[i-lo].flags!=cuda::GPU_SOUP_PROMOTE_CPU_256;});
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        cur_view = &view;
                        cur_final_view = final_view;
                        next_item.store(0, std::memory_order_relaxed);
                        active_workers = n_threads - 1;
                        ++epoch;
                        cv_work.notify_all();
                    }
                    workers[0]->process_gpu_view(view, next_item, order.empty() ? nullptr : order.data(), final_view);
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_done.wait(lk, [&]() { return active_workers == 0; });
                    }
                }
                if (use_gpu_ash_screen) {
                    flush_deferred_ash();
                }
            };

            auto host_seed_fn = [&](uint64_t start_idx, uint32_t count, std::vector<SoupSeed>& out_seeds) {
                out_seeds.resize(count);
                for (uint32_t i = 0; i < count; ++i) {
                    fast_hashsoup(prefix, start_idx + i, parsed_sym, cfg.symmetry, out_seeds[i]);
                }
            };

            gpu_ok = cuda::eval_soups_pipeline_view_cuda(plan, bcfg, on_view, host_seed_fn);
#ifdef GOLX_HAS_RESIDENT24
            // Producer success is the actual end-of-input signal. Never infer
            // finality from the compact output count or future batch layout.
            if(gpu_ok && std::any_of(workers.begin(),workers.end(),[](const auto& w) {
                return w->resident_pending!=0;
            })){
                finalizing=true;
                on_view(cuda::GpuSoupChunkView{});
            }
#endif
        } catch (...) {
            stop_pool();
            throw;
        }
        stop_pool();

        if (gpu_ok) {
            for (const auto& wptr : workers) {
                const WorkerContext& ctx = *wptr;
#ifdef GOLX_VERIFY_SPARSE48
                std::fprintf(stderr,"SPARSE48_NATIVE_PART matched=%u wrong=%u unvisited=%zu escaped=%u fixed=%u limit=%u population=%u forced=%u\n",ctx.s48matched,ctx.s48bad,ctx.s48audit.size(),ctx.s48outside,ctx.s48types[1],ctx.s48types[2],ctx.s48types[3],ctx.s48types[4]);
#endif
                if(ctx.sparse48_trials&&std::getenv("GOLX_SOUP_SPARSE48_STATS")) std::fprintf(stderr,"SPARSE48_CHECK accepted=%u attempts=%u\n",ctx.sparse48_finished,ctx.sparse48_trials);
#ifdef GOLX_HAS_RESIDENT24
                if(ctx.producer_applied && std::getenv("GOLX_RESIDENT_STATS"))
                    std::fprintf(stderr,"GOLX_FORWARD_APPLIED jobs=%llu waves=%llu beyond256=%llu\n",
                      (unsigned long long)ctx.producer_applied,(unsigned long long)ctx.producer_waves,(unsigned long long)ctx.producer_crossed);
#endif
                if (ctx.forest_attempts && std::getenv("GOLX_SOUP_FOREST_STATS"))
                    std::fprintf(stderr, "GOLX_FOREST accepted=%llu attempts=%llu\n",
                        (unsigned long long)ctx.forest_accepts,(unsigned long long)ctx.forest_attempts);
                res.stage_a_stabilized += ctx.stage_a_stabilized;
                res.stage_b_promoted += ctx.stage_b_promoted;
                for (size_t id = 0; id < ctx.id_to_code.size(); ++id) {
                    const uint64_t c = ctx.id_counts[id];
                    if (c > 0) {
                        res.census[ctx.id_to_code[id]] += c;
                        res.total_objects += c;
                    }
                }
                for (uint64_t s = 0; s < actual_samples; ++s) {
                    const auto& vec = ctx.sample_local_counts[static_cast<size_t>(s)];
                    if (!vec.empty()) {
                        auto& sc_map = res.sample_censuses[s];
                        for (const auto& kv : vec) {
                            sc_map[ctx.id_to_code[kv.first]] += kv.second;
                        }
                    }
                }
            }
            for (uint64_t s = 0; s < actual_samples; ++s) {
                res.sample_censuses[s];
            }
            res.soups_completed = total_soups;
            const auto t1 = std::chrono::steady_clock::now();
            res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
            res.soups_per_sec = (res.elapsed_sec > 0.0) ? (static_cast<double>(total_soups) / res.elapsed_sec) : 0.0;
            desktop::report("soups", true);
            return res;
        }
        desktop::reset();
        desktop::report("soups", true);
    }

    const int n_threads = std::max(1, cfg.threads);
    const uint64_t chunk_size = (total_soups >= static_cast<uint64_t>(n_threads) * 2048ULL) ? 256ULL
                              : std::max<uint64_t>(8ULL, total_soups / static_cast<uint64_t>(n_threads * 4));

    std::atomic<uint64_t> next_soup{0};
    std::vector<std::unique_ptr<WorkerContext>> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        workers.push_back(std::make_unique<WorkerContext>(cfg, rule, compiled, cpu, actual_samples));
    }

    auto worker_fn = [&](int tid) {
        WorkerContext& ctx = *workers[static_cast<size_t>(tid)];
        while (true) {
            const uint64_t start = next_soup.fetch_add(chunk_size, std::memory_order_relaxed);
            if (start >= total_soups) break;
            const uint64_t end = std::min(total_soups, start + chunk_size);
            ctx.run_chunk(start, end);
            desktop::advance("soups", end - start, total_soups);
        }
    };

    if (n_threads == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            pool.emplace_back(worker_fn, t);
        }
        worker_fn(0);
        for (auto& th : pool) th.join();
    }

    for (const auto& wptr : workers) {
        const WorkerContext& ctx = *wptr;
        res.stage_a_stabilized += ctx.stage_a_stabilized;
        res.stage_b_promoted += ctx.stage_b_promoted;
        for (size_t id = 0; id < ctx.id_to_code.size(); ++id) {
            const uint64_t c = ctx.id_counts[id];
            if (c > 0) {
                res.census[ctx.id_to_code[id]] += c;
                res.total_objects += c;
            }
        }
        for (uint64_t s = 0; s < actual_samples; ++s) {
            const auto& vec = ctx.sample_local_counts[static_cast<size_t>(s)];
            if (!vec.empty()) {
                auto& sc_map = res.sample_censuses[s];
                for (const auto& kv : vec) {
                    sc_map[ctx.id_to_code[kv.first]] += kv.second;
                }
            }
        }
    }
    for (uint64_t s = 0; s < actual_samples; ++s) {
        res.sample_censuses[s];
    }

    res.soups_completed = total_soups;
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    res.soups_per_sec = (res.elapsed_sec > 0.0) ? (static_cast<double>(total_soups) / res.elapsed_sec) : 0.0;
    desktop::report("soups", true);
    return res;
}

}  // namespace golx
