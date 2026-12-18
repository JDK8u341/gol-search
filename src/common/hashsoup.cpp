#include "golx/common/hashsoup.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>

namespace golx {
namespace {

// Self-contained FIPS 180-4 SHA-256 implementation
class Sha256 {
public:
    void init() {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bitlen_ = 0;
        buflen_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buflen_++] = data[i];
            if (buflen_ == 64) {
                transform(buf_.data());
                bitlen_ += 512;
                buflen_ = 0;
            }
        }
    }

    void final(uint8_t digest[32]) {
        size_t i = buflen_;
        if (buflen_ < 56) {
            buf_[i++] = 0x80;
            while (i < 56) buf_[i++] = 0x00;
        } else {
            buf_[i++] = 0x80;
            while (i < 64) buf_[i++] = 0x00;
            transform(buf_.data());
            std::memset(buf_.data(), 0, 56);
        }

        bitlen_ += static_cast<uint64_t>(buflen_) * 8ULL;
        for (int b = 0; b < 8; ++b) {
            buf_[63 - b] = static_cast<uint8_t>((bitlen_ >> (8 * b)) & 0xFFu);
        }
        transform(buf_.data());

        for (int w = 0; w < 8; ++w) {
            digest[4 * w + 0] = static_cast<uint8_t>((state_[w] >> 24) & 0xFFu);
            digest[4 * w + 1] = static_cast<uint8_t>((state_[w] >> 16) & 0xFFu);
            digest[4 * w + 2] = static_cast<uint8_t>((state_[w] >> 8) & 0xFFu);
            digest[4 * w + 3] = static_cast<uint8_t>(state_[w] & 0xFFu);
        }
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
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
            0x90beffau + 0x00000000u /* fixed below */};
        // Wait: ensure exact K[60..63]! Let's write K cleanly below.
        (void)K;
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
            uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K64[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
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

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bitlen_ = 0;
    size_t buflen_ = 0;
    std::array<uint8_t, 64> buf_{};
};

inline uint64_t uint64_hreflect(uint64_t x) {
    uint64_t y = ((x & 0xaaaaaaaaaaaaaaaaull) >> 1) | ((x & 0x5555555555555555ull) << 1);
    y = ((y & 0xccccccccccccccccull) >> 2) | ((y & 0x3333333333333333ull) << 2);
    y = ((y & 0xf0f0f0f0f0f0f0f0ull) >> 4) | ((y & 0x0f0f0f0f0f0f0f0full) << 4);
    return y;
}

inline uint64_t uint64_vreflect(uint64_t x) {
    uint64_t y = ((x & 0xff00ff00ff00ff00ull) >> 8) | ((x & 0x00ff00ff00ff00ffull) << 8);
    y = ((y & 0xffff0000ffff0000ull) >> 16) | ((y & 0x0000ffff0000ffffull) << 16);
    y = ((y & 0xffffffff00000000ull) >> 32) | ((y & 0x00000000ffffffffull) << 32);
    return y;
}

void transpose8rS32(const uint8_t* A, int m, int n, uint8_t* B) {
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

void transpose16(const uint8_t* A, uint8_t* B) {
    transpose8rS32(A, 2, 2, B);
    transpose8rS32(A + 16, 2, 2, B + 1);
    transpose8rS32(A + 1, 2, 2, B + 16);
    transpose8rS32(A + 17, 2, 2, B + 17);
}

struct TileWorld {
    std::map<std::pair<int32_t, int32_t>, uint64_t> world;

    void add(const TileWorld& other) {
        for (const auto& [k, v] : other.world) {
            if (v) world[k] |= v;
        }
    }

    bool getcell(int64_t x, int64_t y) const {
        int32_t u = static_cast<int32_t>(x >> 3);
        int32_t v = static_cast<int32_t>(y >> 3);
        auto it = world.find({u, v});
        if (it == world.end()) return false;
        return ((it->second >> ((x & 7) | ((y & 7) << 3))) & 1ull) != 0;
    }

    static TileWorld shift_left(const TileWorld& a, uint32_t s) {
        if (s == 0) return a;
        TileWorld b;
        uint64_t mask = 0x0101010101010101ull * ((1u << s) - 1u);
        for (const auto& [k, v] : a.world) {
            if (!v) continue;
            uint64_t main_part = (v >> s) & (~(0x0101010101010101ull * (0xFFu << (8 - s))));
            // Actually in apgmera bitworld: bit 0 is left (x=0), bit 7 is right (x=7)
            // Shifting LEFT (decreasing x by s) moves bits RIGHT in uint64_t (>> s),
            // and bits [0..s-1] spill into tile u-1 at bits [8-s .. 7]!
            uint64_t stay = (v & ~mask) >> s;
            uint64_t spill = (v & mask) << (8 - s);
            if (stay) b.world[k] |= stay;
            if (spill) b.world[{k.first - 1, k.second}] |= spill;
        }
        return b;
    }

    static TileWorld shift_up(const TileWorld& a, uint32_t s) {
        if (s == 0) return a;
        TileWorld b;
        for (const auto& [k, v] : a.world) {
            if (!v) continue;
            uint64_t stay = v >> (8 * s);
            uint64_t spill = v << (8 * (8 - s));
            if (stay) b.world[k] |= stay;
            if (spill) b.world[{k.first, k.second - 1}] |= spill;
        }
        return b;
    }

    static TileWorld shift(const TileWorld& a, int64_t sx, int64_t sy) {
        uint32_t sl = static_cast<uint32_t>(-sx) & 7u;
        uint32_t su = static_cast<uint32_t>(-sy) & 7u;
        int32_t dx = static_cast<int32_t>((static_cast<int64_t>(sl) + sx) >> 3);
        int32_t dy = static_cast<int32_t>((static_cast<int64_t>(su) + sy) >> 3);
        TileWorld b;
        for (const auto& [k, v] : a.world) {
            if (v) b.world[{k.first + dx, k.second + dy}] = v;
        }
        if (sl) b = shift_left(b, sl);
        if (su) b = shift_up(b, su);
        return b;
    }
};

}  // namespace

SoupSeed hashsoup(const std::string& seed_str, const std::string& symmetry_in) {
    std::string prehash = seed_str;
    if (!prehash.empty() && prehash.front() == '@') {
        prehash.erase(0, 1);
    }

    std::string symmetry = symmetry_in;
    if (!symmetry.empty() && symmetry[0] == 'G') {
        symmetry = "C" + symmetry.substr(1);
    } else if (!symmetry.empty() && symmetry[0] == 'H') {
        symmetry = "D" + symmetry.substr(1);
    }

    uint8_t digest[32]{};
    Sha256 ctx;
    ctx.init();
    ctx.update(reinterpret_cast<const uint8_t*>(prehash.data()), prehash.size());
    ctx.final(digest);

    uint8_t tsegid[32]{};
    if ((symmetry == "C2_2") && (prehash.substr(0, 2) != "l_")) {
        std::memcpy(tsegid, digest, 32);
        transpose16(tsegid, digest);
    } else {
        transpose16(digest, tsegid);
    }

    if (symmetry == "D2_xo" || symmetry == "D2_x" || symmetry == "D8_4" ||
        symmetry == "D8_1" || symmetry == "D4_x4" || symmetry == "D4_x1") {
        uint8_t diggid[32]{};
        for (int i = 0; i < 8; ++i) {
            diggid[2 * i] = static_cast<uint8_t>(
                (digest[2 * i] & ((1 << (8 - i)) - 1)) |
                (tsegid[2 * i] & (256 - (1 << (8 - i)))));
            diggid[2 * i + 17] = static_cast<uint8_t>(
                (digest[2 * i + 17] & ((1 << (8 - i)) - 1)) |
                (tsegid[2 * i + 17] & (256 - (1 << (8 - i)))));
            diggid[2 * i + 1] = digest[2 * i + 1];
            diggid[2 * i + 16] = tsegid[2 * i + 16];
        }
        for (int i = 0; i < 32; ++i) {
            tsegid[i] ^= static_cast<uint8_t>(diggid[i] ^ digest[i]);
        }
        std::memcpy(digest, diggid, 32);
    }

    if (symmetry == "10x10") {
        for (int i = 0; i < 10; ++i) digest[2 * i + 1] &= 192u;
        for (int i = 20; i < 32; ++i) digest[i] = 0;
    }

    uint64_t a = 0, b = 0, c = 0, d = 0;
    for (int j = 0; j < 8; ++j) {
        a |= (static_cast<uint64_t>(digest[2 * j]) << (8 * j));
        b |= (static_cast<uint64_t>(digest[2 * j + 1]) << (8 * j));
        c |= (static_cast<uint64_t>(digest[2 * j + 16]) << (8 * j));
        d |= (static_cast<uint64_t>(digest[2 * j + 17]) << (8 * j));
    }

    TileWorld bw;
    int min_x = 0, min_y = 0, width = 16, height = 16;

    if (symmetry == "C1" || symmetry == "G1" || symmetry == "D2_x" || symmetry == "10x10") {
        bw.world[{1, 1}] = b;
        bw.world[{2, 1}] = a;
        bw.world[{1, 2}] = d;
        bw.world[{2, 2}] = c;
        min_x = 8;
        min_y = 8;
        width = 16;
        height = 16;
    } else {
        bw.world[{0, 0}] = b;
        bw.world[{1, 0}] = a;
        bw.world[{0, 1}] = d;
        bw.world[{1, 1}] = c;

        TileWorld dbw;
        dbw.world[{0, 0}] = uint64_vreflect(uint64_hreflect(c));
        dbw.world[{1, 0}] = uint64_vreflect(uint64_hreflect(d));
        dbw.world[{0, 1}] = uint64_vreflect(uint64_hreflect(a));
        dbw.world[{1, 1}] = uint64_vreflect(uint64_hreflect(b));

        if (symmetry == "C4_1" || symmetry == "C4_4" || symmetry == "D4_x1" || symmetry == "D4_x4") {
            a = b = c = d = 0;
            for (int j = 0; j < 8; ++j) {
                a |= (static_cast<uint64_t>(tsegid[2 * j]) << (8 * j));
                b |= (static_cast<uint64_t>(tsegid[2 * j + 1]) << (8 * j));
                c |= (static_cast<uint64_t>(tsegid[2 * j + 16]) << (8 * j));
                d |= (static_cast<uint64_t>(tsegid[2 * j + 17]) << (8 * j));
            }
        }

        TileWorld vbw;
        vbw.world[{0, 0}] = uint64_vreflect(d);
        vbw.world[{1, 0}] = uint64_vreflect(c);
        vbw.world[{0, 1}] = uint64_vreflect(b);
        vbw.world[{1, 1}] = uint64_vreflect(a);

        TileWorld hbw;
        hbw.world[{0, 0}] = uint64_hreflect(a);
        hbw.world[{1, 0}] = uint64_hreflect(b);
        hbw.world[{0, 1}] = uint64_hreflect(c);
        hbw.world[{1, 1}] = uint64_hreflect(d);

        if (symmetry == "D2_xo") {
            bw = TileWorld::shift(vbw, 0, -15);
            min_x = 0;
            min_y = -15;
            width = 16;
            height = 16;
        } else if (symmetry == "D2_+1") {
            bw.add(TileWorld::shift(vbw, 0, -15));
            min_x = 0;
            min_y = -15;
            width = 16;
            height = 31;
        } else if (symmetry == "D2_+2") {
            bw.add(TileWorld::shift(vbw, 0, -16));
            min_x = 0;
            min_y = -16;
            width = 16;
            height = 32;
        } else if (symmetry == "D2_+1_gO1s0") {
            bw.add(TileWorld::shift(vbw, 0, -17));
            min_x = 0;
            min_y = -17;
            width = 16;
            height = 33;
        } else if (symmetry == "C2_4") {
            bw.add(TileWorld::shift(dbw, 16, -16));
            min_x = 0;
            min_y = -16;
            width = 32;
            height = 32;
        } else if (symmetry == "C2_2") {
            bw.add(TileWorld::shift(dbw, 16, -15));
            min_x = 0;
            min_y = -15;
            width = 32;
            height = 31;
        } else if (symmetry == "C2_1") {
            bw.add(TileWorld::shift(dbw, 15, -15));
            min_x = 0;
            min_y = -15;
            width = 31;
            height = 31;
        } else if (symmetry == "D8_4" || symmetry == "D4_+4" ||
                   symmetry == "D4_x4" || symmetry == "C4_4") {
            bw.add(TileWorld::shift(vbw, 0, -16));
            bw.add(TileWorld::shift(hbw, 16, 0));
            bw.add(TileWorld::shift(dbw, 16, -16));
            min_x = 0;
            min_y = -16;
            width = 32;
            height = 32;
        } else if (symmetry == "D4_+2") {
            bw.add(TileWorld::shift(vbw, 0, -15));
            bw.add(TileWorld::shift(hbw, 16, 0));
            bw.add(TileWorld::shift(dbw, 16, -15));
            min_x = 0;
            min_y = -15;
            width = 32;
            height = 31;
        } else if (symmetry == "D8_1" || symmetry == "D4_+1" ||
                   symmetry == "D4_x1" || symmetry == "C4_1") {
            bw.add(TileWorld::shift(vbw, 0, -15));
            bw.add(TileWorld::shift(hbw, 15, 0));
            bw.add(TileWorld::shift(dbw, 15, -15));
            min_x = 0;
            min_y = -15;
            width = 31;
            height = 31;
        } else {
            // Fallback to C1
            min_x = 0;
            min_y = 0;
            width = 16;
            height = 16;
        }
    }

    SoupSeed seed{};
    seed.width = width;
    seed.height = std::min(height, 32);
    for (int y = 0; y < seed.height; ++y) {
        uint64_t row = 0;
        for (int x = 0; x < std::min(width, 64); ++x) {
            if (bw.getcell(min_x + x, min_y + y)) {
                row |= (1ull << x);
            }
        }
        seed.rows[static_cast<size_t>(y)] = row;
    }
    return seed;
}

}  // namespace golx
