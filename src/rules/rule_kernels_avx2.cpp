#include "golx/rules/rule_compiler.hpp"
#include "life_simd.hpp"
#include "isotropic_simd.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace golx::detail {
namespace {

template <uint8_t M>
inline __m256i eval_lut2_avx2(__m256i x, __m256i y) {
    const __m256i ones = _mm256_set1_epi64x(-1);
    if constexpr (M == 0x0) return _mm256_setzero_si256();
    else if constexpr (M == 0x1) return _mm256_andnot_si256(_mm256_or_si256(x, y), ones);
    else if constexpr (M == 0x2) return _mm256_andnot_si256(x, y);
    else if constexpr (M == 0x3) return _mm256_xor_si256(x, ones);
    else if constexpr (M == 0x4) return _mm256_andnot_si256(y, x);
    else if constexpr (M == 0x5) return _mm256_xor_si256(y, ones);
    else if constexpr (M == 0x6) return _mm256_xor_si256(x, y);
    else if constexpr (M == 0x7) return _mm256_xor_si256(_mm256_and_si256(x, y), ones);
    else if constexpr (M == 0x8) return _mm256_and_si256(x, y);
    else if constexpr (M == 0x9) return _mm256_xor_si256(_mm256_xor_si256(x, y), ones);
    else if constexpr (M == 0xA) return y;
    else if constexpr (M == 0xB) return _mm256_or_si256(_mm256_xor_si256(x, ones), y);
    else if constexpr (M == 0xC) return x;
    else if constexpr (M == 0xD) return _mm256_or_si256(x, _mm256_xor_si256(y, ones));
    else if constexpr (M == 0xE) return _mm256_or_si256(x, y);
    else return ones;
}

template <uint8_t IMM8>
inline __m256i eval_lut3_avx2(__m256i a, __m256i b, __m256i c) {
    const __m256i ones = _mm256_set1_epi64x(-1);
    if constexpr (IMM8 == 0x00) return _mm256_setzero_si256();
    else if constexpr (IMM8 == 0xFF) return ones;
    else if constexpr (IMM8 == 0xF0) return a;
    else if constexpr (IMM8 == 0x0F) return _mm256_xor_si256(a, ones);
    else if constexpr (IMM8 == 0xCC) return b;
    else if constexpr (IMM8 == 0x33) return _mm256_xor_si256(b, ones);
    else if constexpr (IMM8 == 0xAA) return c;
    else if constexpr (IMM8 == 0x55) return _mm256_xor_si256(c, ones);
    else if constexpr (IMM8 == 0x96) return _mm256_xor_si256(_mm256_xor_si256(a, b), c);
    else if constexpr (IMM8 == 0x69) {
        return _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(a, b), c), ones);
    } else if constexpr (IMM8 == 0xE8) {
        __m256i ab_and = _mm256_and_si256(a, b);
        __m256i ab_xor = _mm256_xor_si256(a, b);
        return _mm256_or_si256(ab_and, _mm256_and_si256(ab_xor, c));
    } else if constexpr (IMM8 == 0xCA) {
        return _mm256_or_si256(_mm256_and_si256(a, b), _mm256_andnot_si256(a, c));
    } else if constexpr ((IMM8 & 0x0F) == (IMM8 >> 4)) {
        return eval_lut2_avx2<IMM8 & 0x0F>(b, c);
    } else if constexpr ((IMM8 & 0x33) == ((IMM8 >> 2) & 0x33)) {
        constexpr uint8_t m = static_cast<uint8_t>(((IMM8 & 0x30) >> 2) | (IMM8 & 0x03));
        return eval_lut2_avx2<m>(a, c);
    } else if constexpr ((IMM8 & 0x55) == ((IMM8 >> 1) & 0x55)) {
        constexpr uint8_t m = static_cast<uint8_t>(
            ((IMM8 & 0x40) >> 3) | ((IMM8 & 0x10) >> 2) | ((IMM8 & 0x04) >> 1) | (IMM8 & 0x01));
        return eval_lut2_avx2<m>(a, b);
    } else {
        __m256i lo = eval_lut2_avx2<IMM8 & 0x0F>(b, c);
        __m256i hi = eval_lut2_avx2<(IMM8 >> 4) & 0x0F>(b, c);
        return _mm256_or_si256(_mm256_andnot_si256(a, lo), _mm256_and_si256(a, hi));
    }
}

template <uint8_t IMM8>
void batch_lut3_avx2(__m256i* __restrict dst, const __m256i* __restrict a,
                     const __m256i* __restrict b, const __m256i* __restrict c, int n) {
    for (int r = 0; r < n; ++r) {
        dst[r] = eval_lut3_avx2<IMM8>(a[r], b[r], c[r]);
    }
}

#define GOLX_CASE16_A2(BASE, FN, ...)                                 \
    case (BASE) + 0x0: FN<(BASE) + 0x0>(__VA_ARGS__); break;           \
    case (BASE) + 0x1: FN<(BASE) + 0x1>(__VA_ARGS__); break;           \
    case (BASE) + 0x2: FN<(BASE) + 0x2>(__VA_ARGS__); break;           \
    case (BASE) + 0x3: FN<(BASE) + 0x3>(__VA_ARGS__); break;           \
    case (BASE) + 0x4: FN<(BASE) + 0x4>(__VA_ARGS__); break;           \
    case (BASE) + 0x5: FN<(BASE) + 0x5>(__VA_ARGS__); break;           \
    case (BASE) + 0x6: FN<(BASE) + 0x6>(__VA_ARGS__); break;           \
    case (BASE) + 0x7: FN<(BASE) + 0x7>(__VA_ARGS__); break;           \
    case (BASE) + 0x8: FN<(BASE) + 0x8>(__VA_ARGS__); break;           \
    case (BASE) + 0x9: FN<(BASE) + 0x9>(__VA_ARGS__); break;           \
    case (BASE) + 0xA: FN<(BASE) + 0xA>(__VA_ARGS__); break;           \
    case (BASE) + 0xB: FN<(BASE) + 0xB>(__VA_ARGS__); break;           \
    case (BASE) + 0xC: FN<(BASE) + 0xC>(__VA_ARGS__); break;           \
    case (BASE) + 0xD: FN<(BASE) + 0xD>(__VA_ARGS__); break;           \
    case (BASE) + 0xE: FN<(BASE) + 0xE>(__VA_ARGS__); break;           \
    case (BASE) + 0xF: FN<(BASE) + 0xF>(__VA_ARGS__); break;

#define GOLX_SWITCH256_A2(IMM, FN, ...)            \
    switch (IMM) {                                 \
        GOLX_CASE16_A2(0x00, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x10, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x20, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x30, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x40, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x50, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x60, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x70, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x80, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0x90, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xA0, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xB0, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xC0, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xD0, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xE0, FN, __VA_ARGS__)      \
        GOLX_CASE16_A2(0xF0, FN, __VA_ARGS__)      \
    }

inline void run_ops_batch_avx2(const std::vector<TernaryLutOp>& ops, __m256i* regs,
                               int stride, int n) {
    for (const TernaryLutOp& op : ops) {
        __m256i* dst = regs + static_cast<size_t>(op.dst) * stride;
        const __m256i* a = regs + static_cast<size_t>(op.a) * stride;
        const __m256i* b = regs + static_cast<size_t>(op.b) * stride;
        const __m256i* c = regs + static_cast<size_t>(op.c) * stride;
        GOLX_SWITCH256_A2(op.imm8, batch_lut3_avx2, dst, a, b, c, n)
    }
}

inline __m256i fa_sum_a2(__m256i a, __m256i b, __m256i c) {
    return _mm256_xor_si256(_mm256_xor_si256(a, b), c);
}

inline __m256i fa_carry_a2(__m256i a, __m256i b, __m256i c) {
    return _mm256_or_si256(_mm256_and_si256(a, b),
                           _mm256_and_si256(_mm256_xor_si256(a, b), c));
}

inline __m256i b3s23_eval_a2(__m256i c, __m256i hsn, __m256i hsc, __m256i hss,
                             __m256i hcn, __m256i hcc, __m256i hcs) {
    __m256i b0 = fa_sum_a2(hsn, hsc, hss);
    __m256i c1a = fa_carry_a2(hsn, hsc, hss);
    __m256i s12 = fa_sum_a2(hcn, hcc, hcs);
    __m256i c12 = fa_carry_a2(hcn, hcc, hcs);

    __m256i eq1 = _mm256_andnot_si256(c12, _mm256_xor_si256(s12, c1a));
    __m256i s12_and_c1a = _mm256_and_si256(s12, c1a);
    __m256i ns12_and_nc1a = _mm256_andnot_si256(_mm256_or_si256(s12, c1a),
                                                _mm256_set1_epi64x(-1));
    __m256i eq2 = _mm256_or_si256(_mm256_and_si256(c12, ns12_and_nc1a),
                                  _mm256_andnot_si256(c12, s12_and_c1a));

    __m256i p3 = _mm256_and_si256(b0, eq1);
    __m256i p4c = _mm256_andnot_si256(b0, _mm256_and_si256(eq2, c));
    return _mm256_or_si256(p3, p4c);
}

void step_totalistic_batch_avx2(uint32_t birth_mask, uint32_t surv_mask,
                                const __m256i* c_arr,
                                const __m256i* s0_arr, const __m256i* s1_arr,
                                const __m256i* s2_arr, const __m256i* s3_arr,
                                __m256i* out, int n) {
    alignas(32) __m256i b07[32];
    alignas(32) __m256i s07[32];
    uint8_t bm = static_cast<uint8_t>(birth_mask & 0xFFu);
    uint8_t sm = static_cast<uint8_t>(surv_mask & 0xFFu);
    GOLX_SWITCH256_A2(bm, batch_lut3_avx2, b07, s2_arr, s1_arr, s0_arr, n)
    GOLX_SWITCH256_A2(sm, batch_lut3_avx2, s07, s2_arr, s1_arr, s0_arr, n)

    const bool b8 = ((birth_mask >> 8) & 1u) != 0;
    const bool s8 = ((surv_mask >> 8) & 1u) != 0;
    for (int r = 0; r < n; ++r) {
        __m256i c = c_arr[r];
        __m256i res07 = _mm256_or_si256(_mm256_and_si256(c, s07[r]),
                                        _mm256_andnot_si256(c, b07[r]));
        __m256i s3 = s3_arr[r];
        if (!b8 && !s8) {
            out[r] = _mm256_andnot_si256(s3, res07);
        } else if (b8 && s8) {
            out[r] = _mm256_or_si256(res07, s3);
        } else if (b8 && !s8) {
            __m256i nc = _mm256_xor_si256(c, _mm256_set1_epi64x(-1));
            out[r] = _mm256_or_si256(_mm256_and_si256(s3, nc),
                                     _mm256_andnot_si256(s3, res07));
        } else {
            out[r] = _mm256_or_si256(_mm256_and_si256(s3, c),
                                     _mm256_andnot_si256(s3, res07));
        }
    }
}

void eval_totalistic_64_avx2(uint32_t birth_mask, uint32_t surv_mask,
                             const __m256i in_padded[66], const __m256i hs[66],
                             const __m256i hc[66], __m256i out[64]) {
    alignas(32) __m256i s0[32], s1[32], s2[32], s3[32];
    for (int base = 0; base < 64; base += 32) {
        for (int r = 0; r < 32; ++r) {
            int y = base + r;
            __m256i row = in_padded[y + 1];
            __m256i w = _mm256_slli_epi64(row, 1);
            __m256i e = _mm256_srli_epi64(row, 1);
            __m256i ms = _mm256_xor_si256(w, e);
            __m256i mc = _mm256_and_si256(w, e);

            __m256i hsn = hs[y];
            __m256i hss = hs[y + 2];
            s0[r] = fa_sum_a2(hsn, ms, hss);
            __m256i c1a = fa_carry_a2(hsn, ms, hss);

            __m256i hcn = hc[y];
            __m256i hcs = hc[y + 2];
            __m256i ts = fa_sum_a2(hcn, mc, hcs);
            __m256i tc = fa_carry_a2(hcn, mc, hcs);

            s1[r] = _mm256_xor_si256(ts, c1a);
            __m256i c2b = _mm256_and_si256(ts, c1a);
            s2[r] = _mm256_xor_si256(tc, c2b);
            s3[r] = _mm256_and_si256(tc, c2b);
        }
        step_totalistic_batch_avx2(birth_mask, surv_mask, in_padded + base + 1,
                                   s0, s1, s2, s3, out + base, 32);
    }
}

struct alignas(32) AlignedM256 {
    __m256i v;
};

void eval_ops_4x64_avx2(const KernelPlan& plan, const __m256i in_padded[66], __m256i out[64]) {
    constexpr int kBatch = 16;
    alignas(32) __m256i stack_regs[48 * kBatch]{};
    std::vector<AlignedM256> heap_regs;
    __m256i* regs = stack_regs;
    if (plan.exec_num_regs > 48) {
        heap_regs.resize(static_cast<size_t>(plan.exec_num_regs) * kBatch);
        regs = &heap_regs[0].v;
    }

    for (int base = 0; base < 64; base += kBatch) {
        for (int r = 0; r < kBatch; ++r) {
            __m256i rn = in_padded[base + r];
            __m256i rc = in_padded[base + r + 1];
            __m256i rs = in_padded[base + r + 2];
            regs[0 * kBatch + r] = _mm256_srli_epi64(rs, 1);  // se
            regs[1 * kBatch + r] = rs;                        // s
            regs[2 * kBatch + r] = _mm256_slli_epi64(rs, 1);  // sw
            regs[3 * kBatch + r] = _mm256_srli_epi64(rc, 1);  // e
            regs[4 * kBatch + r] = _mm256_slli_epi64(rc, 1);  // w
            regs[5 * kBatch + r] = _mm256_srli_epi64(rn, 1);  // ne
            regs[6 * kBatch + r] = rn;                        // n
            regs[7 * kBatch + r] = _mm256_slli_epi64(rn, 1);  // nw
            regs[8 * kBatch + r] = rc;                        // c
        }
        run_ops_batch_avx2(plan.exec_ops, regs, kBatch, kBatch);
        const __m256i* res = regs + static_cast<size_t>(plan.exec_out_reg) * kBatch;
        for (int r = 0; r < kBatch; ++r) {
            out[base + r] = res[r];
        }
    }
}

struct LifeOps {
    using V = __m256i;
    static V bit_and(V a, V b) { return _mm256_and_si256(a, b); }
    static V bit_or(V a, V b) { return _mm256_or_si256(a, b); }
    static V bit_xor(V a, V b) { return _mm256_xor_si256(a, b); }
    static bool empty(V v) { return _mm256_testz_si256(v, v) != 0; }
    static V sum(V a, V b, V c) { return fa_sum_a2(a, b, c); }
    static V carry(V a, V b, V c) { return fa_carry_a2(a, b, c); }
    static V eval(V c, V sn, V sc, V ss, V hn, V hc, V hs) {
        return b3s23_eval_a2(c, sn, sc, ss, hn, hc, hs);
    }
    static V broadcast(uint64_t x) { return _mm256_set1_epi32(static_cast<int>(x)); }
    static V left(V w, V c) {
        return _mm256_or_si256(_mm256_slli_epi32(c, 1), _mm256_srli_epi32(w, 31));
    }
    static V right(V c, V e) {
        return _mm256_or_si256(_mm256_srli_epi32(c, 1), _mm256_slli_epi32(e, 31));
    }

    template<int width>
    static void sides(V c, V& w, V& e) {
        w = _mm256_slli_epi64(c, 1);
        e = _mm256_srli_epi64(c, 1);
        if constexpr (width == 128) {
            w = _mm256_or_si256(w, _mm256_srli_epi64(_mm256_slli_si256(c, 8), 63));
            e = _mm256_or_si256(e, _mm256_slli_epi64(_mm256_srli_si256(c, 8), 63));
        }
    }

    template<int bytes>
    static V north(V prev, V cur) {
        const V bridge = _mm256_permute2x128_si256(prev, cur, 0x21);
        if constexpr (bytes == 16) return bridge;
        return _mm256_alignr_epi8(cur, bridge, 16 - bytes);
    }
    template<int bytes>
    static V south(V cur, V next) {
        const V bridge = _mm256_permute2x128_si256(cur, next, 0x21);
        if constexpr (bytes == 16) return bridge;
        return _mm256_alignr_epi8(bridge, cur, bytes);
    }
};

using Life = LifeSimd<LifeOps>;
using Orbits = OrbitSimd<LifeOps>;

}  // namespace

const FixedKernels life_avx2{
    Life::board<64>, Life::board<128>, Life::tile, Orbits::board<64>, Orbits::board<128>, Orbits::tile};

void step_4x64_avx2_impl(const KernelPlan& plan, const uint64_t* in_soa_rows_64x4,
                         uint64_t* out_soa_rows_64x4) {
    alignas(32) __m256i in_padded[66];
    in_padded[0] = _mm256_setzero_si256();
    in_padded[65] = _mm256_setzero_si256();
    for (int y = 0; y < 64; ++y) {
        in_padded[y + 1] = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(in_soa_rows_64x4 + static_cast<size_t>(y) * 4));
    }

    alignas(32) __m256i out[64];

    if (plan.orbits) {
        for (int y = 0; y < 64; ++y) {
            out[y] = Orbits::eval<64>(*plan.orbits, in_padded[y], in_padded[y + 1], in_padded[y + 2]);
        }
    } else if (plan.tier == KernelTier::B3S23Fast) {
        alignas(32) __m256i hs[66];
        alignas(32) __m256i hc[66];
        hs[0] = hs[65] = _mm256_setzero_si256();
        hc[0] = hc[65] = _mm256_setzero_si256();
        for (int y = 1; y <= 64; ++y) {
            __m256i c = in_padded[y];
            __m256i w = _mm256_slli_epi64(c, 1);
            __m256i e = _mm256_srli_epi64(c, 1);
            hs[y] = fa_sum_a2(w, c, e);
            hc[y] = fa_carry_a2(w, c, e);
        }
        for (int y = 0; y < 64; ++y) {
            out[y] = b3s23_eval_a2(in_padded[y + 1], hs[y], hs[y + 1], hs[y + 2],
                                   hc[y], hc[y + 1], hc[y + 2]);
        }
    } else if (plan.tier == KernelTier::TotalisticBS) {
        alignas(32) __m256i hs[66];
        alignas(32) __m256i hc[66];
        hs[0] = hs[65] = _mm256_setzero_si256();
        hc[0] = hc[65] = _mm256_setzero_si256();
        for (int y = 1; y <= 64; ++y) {
            __m256i c = in_padded[y];
            __m256i w = _mm256_slli_epi64(c, 1);
            __m256i e = _mm256_srli_epi64(c, 1);
            hs[y] = fa_sum_a2(w, c, e);
            hc[y] = fa_carry_a2(w, c, e);
        }
        eval_totalistic_64_avx2(plan.base_birth_mask, plan.base_surv_mask,
                                in_padded, hs, hc, out);
    } else if (plan.tier == KernelTier::IntPatch) {
        alignas(32) __m256i hs[66];
        alignas(32) __m256i hc[66];
        hs[0] = hs[65] = _mm256_setzero_si256();
        hc[0] = hc[65] = _mm256_setzero_si256();
        for (int y = 1; y <= 64; ++y) {
            __m256i c = in_padded[y];
            __m256i w = _mm256_slli_epi64(c, 1);
            __m256i e = _mm256_srli_epi64(c, 1);
            hs[y] = fa_sum_a2(w, c, e);
            hc[y] = fa_carry_a2(w, c, e);
        }
        alignas(32) __m256i base_out[64];
        alignas(32) __m256i patch_out[64];
        eval_totalistic_64_avx2(plan.base_birth_mask, plan.base_surv_mask,
                                in_padded, hs, hc, base_out);
        eval_ops_4x64_avx2(plan, in_padded, patch_out);
        for (int y = 0; y < 64; ++y) {
            out[y] = _mm256_xor_si256(base_out[y], patch_out[y]);
        }
    } else {
        eval_ops_4x64_avx2(plan, in_padded, out);
    }

    for (int y = 0; y < 64; ++y) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(out_soa_rows_64x4 + static_cast<size_t>(y) * 4), out[y]);
    }
}

void step_tile32x32_avx2_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                              uint32_t out_rows[32]) {
    // 8 chunks of 4 rows: chunk k covers rows [4k .. 4k+3]
    alignas(32) __m256i rn[8], rc[8], rs[8], res[8];
    for (int k = 0; k < 8; ++k) {
        int y = k * 4;
        rn[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_halo_34rows + y));
        rc[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_halo_34rows + y + 1));
        rs[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_halo_34rows + y + 2));
    }

    auto eval_totalistic_tile = [&](__m256i out_arr[8]) {
        alignas(32) __m256i s0[8], s1[8], s2[8], s3[8];
        for (int k = 0; k < 8; ++k) {
            __m256i n_w = _mm256_slli_epi64(rn[k], 1);
            __m256i n_e = _mm256_srli_epi64(rn[k], 1);
            __m256i hsn = fa_sum_a2(n_w, rn[k], n_e);
            __m256i hcn = fa_carry_a2(n_w, rn[k], n_e);

            __m256i c_w = _mm256_slli_epi64(rc[k], 1);
            __m256i c_e = _mm256_srli_epi64(rc[k], 1);
            __m256i ms = _mm256_xor_si256(c_w, c_e);
            __m256i mc = _mm256_and_si256(c_w, c_e);

            __m256i s_w = _mm256_slli_epi64(rs[k], 1);
            __m256i s_e = _mm256_srli_epi64(rs[k], 1);
            __m256i hss = fa_sum_a2(s_w, rs[k], s_e);
            __m256i hcs = fa_carry_a2(s_w, rs[k], s_e);

            s0[k] = fa_sum_a2(hsn, ms, hss);
            __m256i c1a = fa_carry_a2(hsn, ms, hss);
            __m256i ts = fa_sum_a2(hcn, mc, hcs);
            __m256i tc = fa_carry_a2(hcn, mc, hcs);
            s1[k] = _mm256_xor_si256(ts, c1a);
            __m256i c2b = _mm256_and_si256(ts, c1a);
            s2[k] = _mm256_xor_si256(tc, c2b);
            s3[k] = _mm256_and_si256(tc, c2b);
        }
        step_totalistic_batch_avx2(plan.base_birth_mask, plan.base_surv_mask,
                                   rc, s0, s1, s2, s3, out_arr, 8);
    };

    auto eval_ops_tile = [&](__m256i out_arr[8]) {
        constexpr int kBatch = 8;
        alignas(32) __m256i stack_regs[48 * kBatch]{};
        std::vector<AlignedM256> heap_regs;
        __m256i* regs = stack_regs;
        if (plan.exec_num_regs > 48) {
            heap_regs.resize(static_cast<size_t>(plan.exec_num_regs) * kBatch);
            regs = &heap_regs[0].v;
        }
        for (int k = 0; k < 8; ++k) {
            regs[0 * kBatch + k] = _mm256_srli_epi64(rs[k], 1);
            regs[1 * kBatch + k] = rs[k];
            regs[2 * kBatch + k] = _mm256_slli_epi64(rs[k], 1);
            regs[3 * kBatch + k] = _mm256_srli_epi64(rc[k], 1);
            regs[4 * kBatch + k] = _mm256_slli_epi64(rc[k], 1);
            regs[5 * kBatch + k] = _mm256_srli_epi64(rn[k], 1);
            regs[6 * kBatch + k] = rn[k];
            regs[7 * kBatch + k] = _mm256_slli_epi64(rn[k], 1);
            regs[8 * kBatch + k] = rc[k];
        }
        run_ops_batch_avx2(plan.exec_ops, regs, kBatch, kBatch);
        const __m256i* rptr = regs + static_cast<size_t>(plan.exec_out_reg) * kBatch;
        for (int k = 0; k < 8; ++k) out_arr[k] = rptr[k];
    };

    if (plan.orbits) {
        for (int k = 0; k < 8; ++k) {
            res[k] = Orbits::eval<64>(*plan.orbits, rn[k], rc[k], rs[k]);
        }
    } else if (plan.tier == KernelTier::B3S23Fast) {
        for (int k = 0; k < 8; ++k) {
            __m256i hsn = fa_sum_a2(_mm256_slli_epi64(rn[k], 1), rn[k], _mm256_srli_epi64(rn[k], 1));
            __m256i hcn = fa_carry_a2(_mm256_slli_epi64(rn[k], 1), rn[k], _mm256_srli_epi64(rn[k], 1));
            __m256i hsc = fa_sum_a2(_mm256_slli_epi64(rc[k], 1), rc[k], _mm256_srli_epi64(rc[k], 1));
            __m256i hcc = fa_carry_a2(_mm256_slli_epi64(rc[k], 1), rc[k], _mm256_srli_epi64(rc[k], 1));
            __m256i hss = fa_sum_a2(_mm256_slli_epi64(rs[k], 1), rs[k], _mm256_srli_epi64(rs[k], 1));
            __m256i hcs = fa_carry_a2(_mm256_slli_epi64(rs[k], 1), rs[k], _mm256_srli_epi64(rs[k], 1));
            res[k] = b3s23_eval_a2(rc[k], hsn, hsc, hss, hcn, hcc, hcs);
        }
    } else if (plan.tier == KernelTier::TotalisticBS) {
        eval_totalistic_tile(res);
    } else if (plan.tier == KernelTier::IntPatch) {
        alignas(32) __m256i base_out[8], patch_out[8];
        eval_totalistic_tile(base_out);
        eval_ops_tile(patch_out);
        for (int k = 0; k < 8; ++k) {
            res[k] = _mm256_xor_si256(base_out[k], patch_out[k]);
        }
    } else {
        eval_ops_tile(res);
    }

    for (int k = 0; k < 8; ++k) {
        alignas(32) uint64_t tmp[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), _mm256_srli_epi64(res[k], 1));
        out_rows[k * 4 + 0] = static_cast<uint32_t>(tmp[0]);
        out_rows[k * 4 + 1] = static_cast<uint32_t>(tmp[1]);
        out_rows[k * 4 + 2] = static_cast<uint32_t>(tmp[2]);
        out_rows[k * 4 + 3] = static_cast<uint32_t>(tmp[3]);
    }
}

}  // namespace golx::detail
