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

template <uint8_t IMM8>
void batch_lut3_avx512(__m512i* __restrict dst, const __m512i* __restrict a,
                       const __m512i* __restrict b, const __m512i* __restrict c, int n) {
    for (int r = 0; r < n; ++r) {
        dst[r] = _mm512_ternarylogic_epi64(a[r], b[r], c[r], IMM8);
    }
}

#define GOLX_CASE16_A512(BASE, FN, ...)                               \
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

#define GOLX_SWITCH256_A512(IMM, FN, ...)          \
    switch (IMM) {                                 \
        GOLX_CASE16_A512(0x00, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x10, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x20, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x30, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x40, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x50, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x60, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x70, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x80, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0x90, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xA0, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xB0, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xC0, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xD0, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xE0, FN, __VA_ARGS__)    \
        GOLX_CASE16_A512(0xF0, FN, __VA_ARGS__)    \
    }

inline void run_ops_batch_avx512(const std::vector<TernaryLutOp>& ops, __m512i* regs,
                                 int stride, int n) {
    for (const TernaryLutOp& op : ops) {
        __m512i* dst = regs + static_cast<size_t>(op.dst) * stride;
        const __m512i* a = regs + static_cast<size_t>(op.a) * stride;
        const __m512i* b = regs + static_cast<size_t>(op.b) * stride;
        const __m512i* c = regs + static_cast<size_t>(op.c) * stride;
        GOLX_SWITCH256_A512(op.imm8, batch_lut3_avx512, dst, a, b, c, n)
    }
}

inline __m512i fa_sum_a512(__m512i a, __m512i b, __m512i c) {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

inline __m512i fa_carry_a512(__m512i a, __m512i b, __m512i c) {
    return _mm512_ternarylogic_epi64(a, b, c, 0xE8);
}

inline __m512i b3s23_eval_a512(__m512i c, __m512i hsn, __m512i hsc, __m512i hss,
                               __m512i hcn, __m512i hcc, __m512i hcs) {
    __m512i b0 = fa_sum_a512(hsn, hsc, hss);
    __m512i c1a = fa_carry_a512(hsn, hsc, hss);
    __m512i s12 = fa_sum_a512(hcn, hcc, hcs);
    __m512i c12 = fa_carry_a512(hcn, hcc, hcs);

    __m512i eq1 = _mm512_ternarylogic_epi64(c12, s12, c1a, 0x06);
    __m512i eq2 = _mm512_ternarylogic_epi64(c12, s12, c1a, 0x18);

    __m512i p3 = _mm512_and_si512(b0, eq1);
    __m512i p4c = _mm512_ternarylogic_epi64(b0, eq2, c, 0x08);
    return _mm512_or_si512(p3, p4c);
}

void step_totalistic_batch_avx512(uint32_t birth_mask, uint32_t surv_mask,
                                  const __m512i* c_arr,
                                  const __m512i* s0_arr, const __m512i* s1_arr,
                                  const __m512i* s2_arr, const __m512i* s3_arr,
                                  __m512i* out, int n) {
    alignas(64) __m512i b07[32];
    alignas(64) __m512i s07[32];
    uint8_t bm = static_cast<uint8_t>(birth_mask & 0xFFu);
    uint8_t sm = static_cast<uint8_t>(surv_mask & 0xFFu);
    GOLX_SWITCH256_A512(bm, batch_lut3_avx512, b07, s2_arr, s1_arr, s0_arr, n)
    GOLX_SWITCH256_A512(sm, batch_lut3_avx512, s07, s2_arr, s1_arr, s0_arr, n)

    const bool b8 = ((birth_mask >> 8) & 1u) != 0;
    const bool s8 = ((surv_mask >> 8) & 1u) != 0;
    for (int r = 0; r < n; ++r) {
        __m512i c = c_arr[r];
        __m512i res07 = _mm512_ternarylogic_epi64(c, s07[r], b07[r], 0xCA);
        __m512i s3 = s3_arr[r];
        if (!b8 && !s8) {
            out[r] = _mm512_andnot_si512(s3, res07);
        } else if (b8 && s8) {
            out[r] = _mm512_or_si512(res07, s3);
        } else if (b8 && !s8) {
            out[r] = _mm512_ternarylogic_epi64(s3, res07, c, 0x5C);
        } else {
            out[r] = _mm512_ternarylogic_epi64(s3, res07, c, 0xAC);
        }
    }
}

void eval_totalistic_64_avx512(uint32_t birth_mask, uint32_t surv_mask,
                               const __m512i in_padded[66], const __m512i hs[66],
                               const __m512i hc[66], __m512i out[64]) {
    alignas(64) __m512i s0[32], s1[32], s2[32], s3[32];
    for (int base = 0; base < 64; base += 32) {
        for (int r = 0; r < 32; ++r) {
            int y = base + r;
            __m512i row = in_padded[y + 1];
            __m512i w = _mm512_slli_epi64(row, 1);
            __m512i e = _mm512_srli_epi64(row, 1);
            __m512i ms = _mm512_xor_si512(w, e);
            __m512i mc = _mm512_and_si512(w, e);

            __m512i hsn = hs[y];
            __m512i hss = hs[y + 2];
            s0[r] = fa_sum_a512(hsn, ms, hss);
            __m512i c1a = fa_carry_a512(hsn, ms, hss);

            __m512i hcn = hc[y];
            __m512i hcs = hc[y + 2];
            __m512i ts = fa_sum_a512(hcn, mc, hcs);
            __m512i tc = fa_carry_a512(hcn, mc, hcs);

            s1[r] = _mm512_xor_si512(ts, c1a);
            __m512i c2b = _mm512_and_si512(ts, c1a);
            s2[r] = _mm512_xor_si512(tc, c2b);
            s3[r] = _mm512_and_si512(tc, c2b);
        }
        step_totalistic_batch_avx512(birth_mask, surv_mask, in_padded + base + 1,
                                     s0, s1, s2, s3, out + base, 32);
    }
}

struct alignas(64) AlignedM512 {
    __m512i v;
};

void eval_ops_8x64_avx512(const KernelPlan& plan, const __m512i in_padded[66], __m512i out[64]) {
    constexpr int kBatch = 16;
    alignas(64) __m512i stack_regs[48 * kBatch]{};
    std::vector<AlignedM512> heap_regs;
    __m512i* regs = stack_regs;
    if (plan.exec_num_regs > 48) {
        heap_regs.resize(static_cast<size_t>(plan.exec_num_regs) * kBatch);
        regs = &heap_regs[0].v;
    }

    for (int base = 0; base < 64; base += kBatch) {
        for (int r = 0; r < kBatch; ++r) {
            __m512i rn = in_padded[base + r];
            __m512i rc = in_padded[base + r + 1];
            __m512i rs = in_padded[base + r + 2];
            regs[0 * kBatch + r] = _mm512_srli_epi64(rs, 1);  // se
            regs[1 * kBatch + r] = rs;                        // s
            regs[2 * kBatch + r] = _mm512_slli_epi64(rs, 1);  // sw
            regs[3 * kBatch + r] = _mm512_srli_epi64(rc, 1);  // e
            regs[4 * kBatch + r] = _mm512_slli_epi64(rc, 1);  // w
            regs[5 * kBatch + r] = _mm512_srli_epi64(rn, 1);  // ne
            regs[6 * kBatch + r] = rn;                        // n
            regs[7 * kBatch + r] = _mm512_slli_epi64(rn, 1);  // nw
            regs[8 * kBatch + r] = rc;                        // c
        }
        run_ops_batch_avx512(plan.exec_ops, regs, kBatch, kBatch);
        const __m512i* res = regs + static_cast<size_t>(plan.exec_out_reg) * kBatch;
        for (int r = 0; r < kBatch; ++r) {
            out[base + r] = res[r];
        }
    }
}

struct LifeOps {
    using V = __m512i;
    static V bit_and(V a, V b) { return _mm512_and_si512(a, b); }
    static V bit_or(V a, V b) { return _mm512_or_si512(a, b); }
    static V bit_xor(V a, V b) { return _mm512_xor_si512(a, b); }
    static bool empty(V v) { return !_mm512_test_epi64_mask(v, v); }
    static V sum(V a, V b, V c) { return fa_sum_a512(a, b, c); }
    static V carry(V a, V b, V c) { return fa_carry_a512(a, b, c); }
    static V eval(V c, V sn, V sc, V ss, V hn, V hc, V hs) {
        return b3s23_eval_a512(c, sn, sc, ss, hn, hc, hs);
    }
    static V broadcast(uint64_t x) { return _mm512_set1_epi32(static_cast<int>(x)); }
    static V left(V w, V c) {
        return _mm512_or_si512(_mm512_slli_epi32(c, 1), _mm512_srli_epi32(w, 31));
    }
    static V right(V c, V e) {
        return _mm512_or_si512(_mm512_srli_epi32(c, 1), _mm512_slli_epi32(e, 31));
    }

    template<int width>
    static void sides(V c, V& w, V& e) {
        w = _mm512_slli_epi64(c, 1);
        e = _mm512_srli_epi64(c, 1);
        if constexpr (width == 128) {
            const V other = _mm512_shuffle_epi32(c, static_cast<_MM_PERM_ENUM>(_MM_SHUFFLE(1, 0, 3, 2)));
            w = _mm512_or_si512(w, _mm512_maskz_srli_epi64(0xAA, other, 63));
            e = _mm512_or_si512(e, _mm512_maskz_slli_epi64(0x55, other, 63));
        }
    }

    template<int bytes>
    static V north(V prev, V cur) { return _mm512_alignr_epi32(cur, prev, 16 - bytes / 4); }
    template<int bytes>
    static V south(V cur, V next) { return _mm512_alignr_epi32(next, cur, bytes / 4); }
};

using Life = LifeSimd<LifeOps>;
using Orbits = OrbitSimd<LifeOps>;

}  // namespace

const FixedKernels life_avx512{
    Life::board<64>, Life::board<128>, Life::tile, Orbits::board<64>, Orbits::board<128>, Orbits::tile};

uint32_t life_tile32_commit_avx512(const uint32_t* west, const uint32_t* center,
                                   const uint32_t* east, uint64_t top,
                                   uint64_t bottom, uint32_t* next) {
    alignas(64) uint32_t tmp[32];
    Life::tile(west, center, east, top, bottom, tmp);
    const __m512i a = _mm512_load_si512(tmp);
    const __m512i b = _mm512_load_si512(tmp + 16);
    const __m512i lo = _mm512_xor_si512(a, _mm512_loadu_si512(next));
    const __m512i hi = _mm512_xor_si512(b, _mm512_loadu_si512(next + 16));
    const __m512i changed = _mm512_or_si512(lo, hi);
    if (!_mm512_test_epi32_mask(changed, changed)) return 0;
    const auto north = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm512_castsi512_si128(lo)));
    const auto south = static_cast<uint32_t>(_mm_extract_epi32(_mm512_extracti32x4_epi32(hi, 3), 3));
    uint32_t wake = (north & 1u) | (uint32_t(north != 0) << 1) | ((north >> 31) << 2) |
        (uint32_t(_mm512_test_epi32_mask(changed, _mm512_set1_epi32(1)) != 0) << 3) |
        (uint32_t(_mm512_movepi32_mask(changed) != 0) << 4) | ((south & 1u) << 5) |
        (uint32_t(south != 0) << 6) | ((south >> 31) << 7);
    // AVX512BW is guaranteed by this dispatch; VPOPCNTDQ is not.
    const __m128i table = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m512i lut = _mm512_broadcast_i32x4(table), low4 = _mm512_set1_epi8(15);
    auto nibbles = [lut,low4](__m512i x) {
        return _mm512_add_epi8(_mm512_shuffle_epi8(lut, _mm512_and_si512(x,low4)),
                     _mm512_shuffle_epi8(lut,_mm512_and_si512(_mm512_srli_epi16(x,4),low4)));
    };
    const __m512i bytes = _mm512_add_epi8(nibbles(a),nibbles(b));
    const auto pop = static_cast<uint32_t>(_mm512_reduce_add_epi64(
                         _mm512_sad_epu8(bytes, _mm512_setzero_si512())));
    _mm512_storeu_si512(next, a);
    _mm512_storeu_si512(next + 16, b);
    return wake | 0x100u | (pop << 9);
}

void step_8x64_avx512_impl(const KernelPlan& plan, const uint64_t* in_soa_rows_64x8,
                           uint64_t* out_soa_rows_64x8) {
    alignas(64) __m512i in_padded[66];
    in_padded[0] = _mm512_setzero_si512();
    in_padded[65] = _mm512_setzero_si512();
    for (int y = 0; y < 64; ++y) {
        in_padded[y + 1] = _mm512_loadu_si512(
            reinterpret_cast<const void*>(in_soa_rows_64x8 + static_cast<size_t>(y) * 8));
    }

    alignas(64) __m512i out[64];

    if (plan.orbits) {
        for (int y = 0; y < 64; ++y) {
            out[y] = Orbits::eval<64>(*plan.orbits, in_padded[y], in_padded[y + 1], in_padded[y + 2]);
        }
    } else if (plan.tier == KernelTier::B3S23Fast) {
        alignas(64) __m512i hs[66];
        alignas(64) __m512i hc[66];
        hs[0] = hs[65] = _mm512_setzero_si512();
        hc[0] = hc[65] = _mm512_setzero_si512();
        for (int y = 1; y <= 64; ++y) {
            __m512i c = in_padded[y];
            __m512i w = _mm512_slli_epi64(c, 1);
            __m512i e = _mm512_srli_epi64(c, 1);
            hs[y] = fa_sum_a512(w, c, e);
            hc[y] = fa_carry_a512(w, c, e);
        }
        for (int y = 0; y < 64; ++y) {
            out[y] = b3s23_eval_a512(in_padded[y + 1], hs[y], hs[y + 1], hs[y + 2],
                                     hc[y], hc[y + 1], hc[y + 2]);
        }
    } else if (plan.tier == KernelTier::TotalisticBS) {
        alignas(64) __m512i hs[66];
        alignas(64) __m512i hc[66];
        hs[0] = hs[65] = _mm512_setzero_si512();
        hc[0] = hc[65] = _mm512_setzero_si512();
        for (int y = 1; y <= 64; ++y) {
            __m512i c = in_padded[y];
            __m512i w = _mm512_slli_epi64(c, 1);
            __m512i e = _mm512_srli_epi64(c, 1);
            hs[y] = fa_sum_a512(w, c, e);
            hc[y] = fa_carry_a512(w, c, e);
        }
        eval_totalistic_64_avx512(plan.base_birth_mask, plan.base_surv_mask,
                                  in_padded, hs, hc, out);
    } else if (plan.tier == KernelTier::IntPatch) {
        alignas(64) __m512i hs[66];
        alignas(64) __m512i hc[66];
        hs[0] = hs[65] = _mm512_setzero_si512();
        hc[0] = hc[65] = _mm512_setzero_si512();
        for (int y = 1; y <= 64; ++y) {
            __m512i c = in_padded[y];
            __m512i w = _mm512_slli_epi64(c, 1);
            __m512i e = _mm512_srli_epi64(c, 1);
            hs[y] = fa_sum_a512(w, c, e);
            hc[y] = fa_carry_a512(w, c, e);
        }
        alignas(64) __m512i base_out[64];
        alignas(64) __m512i patch_out[64];
        eval_totalistic_64_avx512(plan.base_birth_mask, plan.base_surv_mask,
                                  in_padded, hs, hc, base_out);
        eval_ops_8x64_avx512(plan, in_padded, patch_out);
        for (int y = 0; y < 64; ++y) {
            out[y] = _mm512_xor_si512(base_out[y], patch_out[y]);
        }
    } else {
        eval_ops_8x64_avx512(plan, in_padded, out);
    }

    for (int y = 0; y < 64; ++y) {
        _mm512_storeu_si512(
            reinterpret_cast<void*>(out_soa_rows_64x8 + static_cast<size_t>(y) * 8), out[y]);
    }
}

void step_tile32x32_avx512_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                                uint32_t out_rows[32]) {
    // 4 chunks of 8 rows: chunk k covers rows [8k .. 8k+7]
    alignas(64) __m512i rn[4], rc[4], rs[4], res[4];
    for (int k = 0; k < 4; ++k) {
        int y = k * 8;
        rn[k] = _mm512_loadu_si512(reinterpret_cast<const void*>(in_halo_34rows + y));
        rc[k] = _mm512_loadu_si512(reinterpret_cast<const void*>(in_halo_34rows + y + 1));
        rs[k] = _mm512_loadu_si512(reinterpret_cast<const void*>(in_halo_34rows + y + 2));
    }

    auto eval_totalistic_tile = [&](__m512i out_arr[4]) {
        alignas(64) __m512i s0[4], s1[4], s2[4], s3[4];
        for (int k = 0; k < 4; ++k) {
            __m512i n_w = _mm512_slli_epi64(rn[k], 1);
            __m512i n_e = _mm512_srli_epi64(rn[k], 1);
            __m512i hsn = fa_sum_a512(n_w, rn[k], n_e);
            __m512i hcn = fa_carry_a512(n_w, rn[k], n_e);

            __m512i c_w = _mm512_slli_epi64(rc[k], 1);
            __m512i c_e = _mm512_srli_epi64(rc[k], 1);
            __m512i ms = _mm512_xor_si512(c_w, c_e);
            __m512i mc = _mm512_and_si512(c_w, c_e);

            __m512i s_w = _mm512_slli_epi64(rs[k], 1);
            __m512i s_e = _mm512_srli_epi64(rs[k], 1);
            __m512i hss = fa_sum_a512(s_w, rs[k], s_e);
            __m512i hcs = fa_carry_a512(s_w, rs[k], s_e);

            s0[k] = fa_sum_a512(hsn, ms, hss);
            __m512i c1a = fa_carry_a512(hsn, ms, hss);
            __m512i ts = fa_sum_a512(hcn, mc, hcs);
            __m512i tc = fa_carry_a512(hcn, mc, hcs);
            s1[k] = _mm512_xor_si512(ts, c1a);
            __m512i c2b = _mm512_and_si512(ts, c1a);
            s2[k] = _mm512_xor_si512(tc, c2b);
            s3[k] = _mm512_and_si512(tc, c2b);
        }
        step_totalistic_batch_avx512(plan.base_birth_mask, plan.base_surv_mask,
                                     rc, s0, s1, s2, s3, out_arr, 4);
    };

    auto eval_ops_tile = [&](__m512i out_arr[4]) {
        constexpr int kBatch = 4;
        alignas(64) __m512i stack_regs[48 * kBatch]{};
        std::vector<AlignedM512> heap_regs;
        __m512i* regs = stack_regs;
        if (plan.exec_num_regs > 48) {
            heap_regs.resize(static_cast<size_t>(plan.exec_num_regs) * kBatch);
            regs = &heap_regs[0].v;
        }
        for (int k = 0; k < 4; ++k) {
            regs[0 * kBatch + k] = _mm512_srli_epi64(rs[k], 1);
            regs[1 * kBatch + k] = rs[k];
            regs[2 * kBatch + k] = _mm512_slli_epi64(rs[k], 1);
            regs[3 * kBatch + k] = _mm512_srli_epi64(rc[k], 1);
            regs[4 * kBatch + k] = _mm512_slli_epi64(rc[k], 1);
            regs[5 * kBatch + k] = _mm512_srli_epi64(rn[k], 1);
            regs[6 * kBatch + k] = rn[k];
            regs[7 * kBatch + k] = _mm512_slli_epi64(rn[k], 1);
            regs[8 * kBatch + k] = rc[k];
        }
        run_ops_batch_avx512(plan.exec_ops, regs, kBatch, kBatch);
        const __m512i* rptr = regs + static_cast<size_t>(plan.exec_out_reg) * kBatch;
        for (int k = 0; k < 4; ++k) out_arr[k] = rptr[k];
    };

    if (plan.orbits) {
        for (int k = 0; k < 4; ++k) {
            res[k] = Orbits::eval<64>(*plan.orbits, rn[k], rc[k], rs[k]);
        }
    } else if (plan.tier == KernelTier::B3S23Fast) {
        for (int k = 0; k < 4; ++k) {
            __m512i hsn = fa_sum_a512(_mm512_slli_epi64(rn[k], 1), rn[k], _mm512_srli_epi64(rn[k], 1));
            __m512i hcn = fa_carry_a512(_mm512_slli_epi64(rn[k], 1), rn[k], _mm512_srli_epi64(rn[k], 1));
            __m512i hsc = fa_sum_a512(_mm512_slli_epi64(rc[k], 1), rc[k], _mm512_srli_epi64(rc[k], 1));
            __m512i hcc = fa_carry_a512(_mm512_slli_epi64(rc[k], 1), rc[k], _mm512_srli_epi64(rc[k], 1));
            __m512i hss = fa_sum_a512(_mm512_slli_epi64(rs[k], 1), rs[k], _mm512_srli_epi64(rs[k], 1));
            __m512i hcs = fa_carry_a512(_mm512_slli_epi64(rs[k], 1), rs[k], _mm512_srli_epi64(rs[k], 1));
            res[k] = b3s23_eval_a512(rc[k], hsn, hsc, hss, hcn, hcc, hcs);
        }
    } else if (plan.tier == KernelTier::TotalisticBS) {
        eval_totalistic_tile(res);
    } else if (plan.tier == KernelTier::IntPatch) {
        alignas(64) __m512i base_out[4], patch_out[4];
        eval_totalistic_tile(base_out);
        eval_ops_tile(patch_out);
        for (int k = 0; k < 4; ++k) {
            res[k] = _mm512_xor_si512(base_out[k], patch_out[k]);
        }
    } else {
        eval_ops_tile(res);
    }

    for (int k = 0; k < 4; ++k) {
        __m256i packed32 = _mm512_cvtepi64_epi32(_mm512_srli_epi64(res[k], 1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_rows + k * 8), packed32);
    }
}

}  // namespace golx::detail
