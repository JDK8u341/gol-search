#include "golx/rules/rule_compiler.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace golx::detail {
namespace {

template <uint8_t M>
inline uint64_t eval_lut2_u64(uint64_t x, uint64_t y) {
    if constexpr (M == 0x0) return 0ULL;
    else if constexpr (M == 0x1) return (~x) & (~y);
    else if constexpr (M == 0x2) return (~x) & y;
    else if constexpr (M == 0x3) return ~x;
    else if constexpr (M == 0x4) return x & (~y);
    else if constexpr (M == 0x5) return ~y;
    else if constexpr (M == 0x6) return x ^ y;
    else if constexpr (M == 0x7) return ~(x & y);
    else if constexpr (M == 0x8) return x & y;
    else if constexpr (M == 0x9) return ~(x ^ y);
    else if constexpr (M == 0xA) return y;
    else if constexpr (M == 0xB) return (~x) | y;
    else if constexpr (M == 0xC) return x;
    else if constexpr (M == 0xD) return x | (~y);
    else if constexpr (M == 0xE) return x | y;
    else return ~0ULL;
}

template <uint8_t IMM8>
inline uint64_t eval_lut3_u64(uint64_t a, uint64_t b, uint64_t c) {
    if constexpr (IMM8 == 0x00) return 0ULL;
    else if constexpr (IMM8 == 0xFF) return ~0ULL;
    else if constexpr (IMM8 == 0xF0) return a;
    else if constexpr (IMM8 == 0x0F) return ~a;
    else if constexpr (IMM8 == 0xCC) return b;
    else if constexpr (IMM8 == 0x33) return ~b;
    else if constexpr (IMM8 == 0xAA) return c;
    else if constexpr (IMM8 == 0x55) return ~c;
    else if constexpr (IMM8 == 0x96) return a ^ b ^ c;
    else if constexpr (IMM8 == 0x69) return ~(a ^ b ^ c);
    else if constexpr (IMM8 == 0xE8) return (a & b) | ((a ^ b) & c);
    else if constexpr (IMM8 == 0xCA) return (a & b) | ((~a) & c);
    else if constexpr ((IMM8 & 0x0F) == (IMM8 >> 4)) {
        return eval_lut2_u64<IMM8 & 0x0F>(b, c);
    } else if constexpr ((IMM8 & 0x33) == ((IMM8 >> 2) & 0x33)) {
        constexpr uint8_t m = static_cast<uint8_t>(((IMM8 & 0x30) >> 2) | (IMM8 & 0x03));
        return eval_lut2_u64<m>(a, c);
    } else if constexpr ((IMM8 & 0x55) == ((IMM8 >> 1) & 0x55)) {
        constexpr uint8_t m = static_cast<uint8_t>(
            ((IMM8 & 0x40) >> 3) | ((IMM8 & 0x10) >> 2) | ((IMM8 & 0x04) >> 1) | (IMM8 & 0x01));
        return eval_lut2_u64<m>(a, b);
    } else {
        uint64_t lo = eval_lut2_u64<IMM8 & 0x0F>(b, c);
        uint64_t hi = eval_lut2_u64<(IMM8 >> 4) & 0x0F>(b, c);
        return ((~a) & lo) | (a & hi);
    }
}

template <uint8_t IMM8>
void batch_lut3_u64(uint64_t* __restrict dst, const uint64_t* __restrict a,
                    const uint64_t* __restrict b, const uint64_t* __restrict c, int n) {
    for (int r = 0; r < n; ++r) {
        dst[r] = eval_lut3_u64<IMM8>(a[r], b[r], c[r]);
    }
}

#define GOLX_CASE16(BASE, FN, ...)                                    \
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

#define GOLX_SWITCH256(IMM, FN, ...)               \
    switch (IMM) {                                 \
        GOLX_CASE16(0x00, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x10, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x20, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x30, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x40, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x50, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x60, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x70, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x80, FN, __VA_ARGS__)         \
        GOLX_CASE16(0x90, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xA0, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xB0, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xC0, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xD0, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xE0, FN, __VA_ARGS__)         \
        GOLX_CASE16(0xF0, FN, __VA_ARGS__)         \
    }

inline void run_ops_batch_u64(const std::vector<TernaryLutOp>& ops, uint64_t* regs,
                              int stride, int n) {
    for (const TernaryLutOp& op : ops) {
        uint64_t* dst = regs + static_cast<size_t>(op.dst) * stride;
        const uint64_t* a = regs + static_cast<size_t>(op.a) * stride;
        const uint64_t* b = regs + static_cast<size_t>(op.b) * stride;
        const uint64_t* c = regs + static_cast<size_t>(op.c) * stride;
        GOLX_SWITCH256(op.imm8, batch_lut3_u64, dst, a, b, c, n)
    }
}

void step_b3s23_rows_u64(const uint64_t* in_rows, int n_in_offset, int n_out_rows,
                         const uint64_t* hs, const uint64_t* hc, uint64_t* out_rows) {
    // Wait: for B3/S23, in_rows[0..n_in_offset + n_out_rows] is indexed at y + n_in_offset
    for (int y = 0; y < n_out_rows; ++y) {
        uint64_t c = in_rows[y + n_in_offset];
        uint64_t hsn = hs[y];
        uint64_t hsc = hs[y + 1];
        uint64_t hss = hs[y + 2];
        uint64_t hcn = hc[y];
        uint64_t hcc = hc[y + 1];
        uint64_t hcs = hc[y + 2];

        uint64_t b0 = hsn ^ hsc ^ hss;
        uint64_t c1a = (hsn & hsc) | ((hsn ^ hsc) & hss);

        uint64_t s12 = hcn ^ hcc ^ hcs;
        uint64_t c12 = (hcn & hcc) | ((hcn ^ hcc) & hcs);

        uint64_t eq1 = (~c12) & (s12 ^ c1a);
        uint64_t eq2 = (c12 & (~s12) & (~c1a)) | ((~c12) & s12 & c1a);

        out_rows[y] = (b0 & eq1) | ((~b0) & eq2 & c);
    }
}

void step_totalistic_batch_u64(uint32_t birth_mask, uint32_t surv_mask,
                               const uint64_t* c_arr,
                               const uint64_t* s0_arr, const uint64_t* s1_arr,
                               const uint64_t* s2_arr, const uint64_t* s3_arr,
                               uint64_t* out, int n) {
    uint64_t b07[32]{};
    uint64_t s07[32]{};
    uint8_t bm = static_cast<uint8_t>(birth_mask & 0xFFu);
    uint8_t sm = static_cast<uint8_t>(surv_mask & 0xFFu);
    GOLX_SWITCH256(bm, batch_lut3_u64, b07, s2_arr, s1_arr, s0_arr, n)
    GOLX_SWITCH256(sm, batch_lut3_u64, s07, s2_arr, s1_arr, s0_arr, n)

    const bool b8 = ((birth_mask >> 8) & 1u) != 0;
    const bool s8 = ((surv_mask >> 8) & 1u) != 0;
    for (int r = 0; r < n; ++r) {
        uint64_t c = c_arr[r];
        uint64_t res07 = (c & s07[r]) | ((~c) & b07[r]);
        uint64_t s3 = s3_arr[r];
        if (!b8 && !s8) {
            out[r] = res07 & (~s3);
        } else if (b8 && s8) {
            out[r] = res07 | s3;
        } else if (b8 && !s8) {
            out[r] = (s3 & (~c)) | ((~s3) & res07);
        } else {
            out[r] = (s3 & c) | ((~s3) & res07);
        }
    }
}

void eval_totalistic_64_u64(uint32_t birth_mask, uint32_t surv_mask,
                            const uint64_t in_padded[66], const uint64_t hs[66],
                            const uint64_t hc[66], uint64_t out[64]) {
    uint64_t s0[32], s1[32], s2[32], s3[32];
    for (int base = 0; base < 64; base += 32) {
        for (int r = 0; r < 32; ++r) {
            int y = base + r;
            uint64_t row = in_padded[y + 1];
            uint64_t w = row << 1;
            uint64_t e = row >> 1;
            uint64_t ms = w ^ e;
            uint64_t mc = w & e;

            uint64_t hsn = hs[y];
            uint64_t hss = hs[y + 2];
            s0[r] = hsn ^ ms ^ hss;
            uint64_t c1a = (hsn & ms) | ((hsn ^ ms) & hss);

            uint64_t hcn = hc[y];
            uint64_t hcs = hc[y + 2];
            uint64_t ts = hcn ^ mc ^ hcs;
            uint64_t tc = (hcn & mc) | ((hcn ^ mc) & hcs);

            s1[r] = ts ^ c1a;
            uint64_t c2b = ts & c1a;
            s2[r] = tc ^ c2b;
            s3[r] = tc & c2b;
        }
        step_totalistic_batch_u64(birth_mask, surv_mask, in_padded + base + 1,
                                  s0, s1, s2, s3, out + base, 32);
    }
}

void eval_ops_rows_u64(const KernelPlan& plan, const uint64_t* in_padded, int n_rows,
                       uint64_t* out_rows) {
    constexpr int kBatch = 32;
    std::array<uint64_t, 64 * kBatch> stack_regs{};
    std::vector<uint64_t> heap_regs;
    uint64_t* regs = stack_regs.data();
    if (plan.exec_num_regs > 64) {
        heap_regs.resize(static_cast<size_t>(plan.exec_num_regs) * kBatch);
        regs = heap_regs.data();
    }

    for (int base = 0; base < n_rows; base += kBatch) {
        int n = std::min(kBatch, n_rows - base);
        for (int r = 0; r < n; ++r) {
            uint64_t rn = in_padded[base + r];
            uint64_t rc = in_padded[base + r + 1];
            uint64_t rs = in_padded[base + r + 2];
            regs[0 * kBatch + r] = rs >> 1;  // se
            regs[1 * kBatch + r] = rs;       // s
            regs[2 * kBatch + r] = rs << 1;  // sw
            regs[3 * kBatch + r] = rc >> 1;  // e
            regs[4 * kBatch + r] = rc << 1;  // w
            regs[5 * kBatch + r] = rn >> 1;  // ne
            regs[6 * kBatch + r] = rn;       // n
            regs[7 * kBatch + r] = rn << 1;  // nw
            regs[8 * kBatch + r] = rc;       // c
        }
        run_ops_batch_u64(plan.exec_ops, regs, kBatch, n);
        const uint64_t* res = regs + static_cast<size_t>(plan.exec_out_reg) * kBatch;
        for (int r = 0; r < n; ++r) {
            out_rows[base + r] = res[r];
        }
    }
}

}  // namespace

void step_64x64_scalar_impl(const KernelPlan& plan, const uint64_t in_rows[64],
                            uint64_t out_rows[64]) {
    uint64_t in_padded[66]{};
    for (int y = 0; y < 64; ++y) in_padded[y + 1] = in_rows[y];

    if (plan.tier == KernelTier::B3S23Fast) {
        uint64_t hs[66]{};
        uint64_t hc[66]{};
        for (int y = 1; y <= 64; ++y) {
            uint64_t c = in_padded[y];
            uint64_t w = c << 1;
            uint64_t e = c >> 1;
            hs[y] = w ^ c ^ e;
            hc[y] = (w & c) | ((w ^ c) & e);
        }
        step_b3s23_rows_u64(in_padded, 1, 64, hs, hc, out_rows);
    } else if (plan.tier == KernelTier::TotalisticBS) {
        uint64_t hs[66]{};
        uint64_t hc[66]{};
        for (int y = 1; y <= 64; ++y) {
            uint64_t c = in_padded[y];
            uint64_t w = c << 1;
            uint64_t e = c >> 1;
            hs[y] = w ^ c ^ e;
            hc[y] = (w & c) | ((w ^ c) & e);
        }
        eval_totalistic_64_u64(plan.base_birth_mask, plan.base_surv_mask,
                               in_padded, hs, hc, out_rows);
    } else if (plan.tier == KernelTier::IntPatch) {
        uint64_t hs[66]{};
        uint64_t hc[66]{};
        for (int y = 1; y <= 64; ++y) {
            uint64_t c = in_padded[y];
            uint64_t w = c << 1;
            uint64_t e = c >> 1;
            hs[y] = w ^ c ^ e;
            hc[y] = (w & c) | ((w ^ c) & e);
        }
        uint64_t base_out[64];
        uint64_t patch_out[64];
        eval_totalistic_64_u64(plan.base_birth_mask, plan.base_surv_mask,
                               in_padded, hs, hc, base_out);
        eval_ops_rows_u64(plan, in_padded, 64, patch_out);
        for (int y = 0; y < 64; ++y) out_rows[y] = base_out[y] ^ patch_out[y];
    } else {
        eval_ops_rows_u64(plan, in_padded, 64, out_rows);
    }
}

void step_tile32x32_scalar_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                                uint32_t out_rows[32]) {
    uint64_t out64[32];
    if (plan.tier == KernelTier::B3S23Fast) {
        uint64_t hs[34];
        uint64_t hc[34];
        for (int y = 0; y < 34; ++y) {
            uint64_t c = in_halo_34rows[y];
            uint64_t w = c << 1;
            uint64_t e = c >> 1;
            hs[y] = w ^ c ^ e;
            hc[y] = (w & c) | ((w ^ c) & e);
        }
        step_b3s23_rows_u64(in_halo_34rows, 1, 32, hs, hc, out64);
    } else if (plan.tier == KernelTier::TotalisticBS || plan.tier == KernelTier::IntPatch) {
        uint64_t hs[34];
        uint64_t hc[34];
        for (int y = 0; y < 34; ++y) {
            uint64_t c = in_halo_34rows[y];
            uint64_t w = c << 1;
            uint64_t e = c >> 1;
            hs[y] = w ^ c ^ e;
            hc[y] = (w & c) | ((w ^ c) & e);
        }
        uint64_t s0[32], s1[32], s2[32], s3[32];
        for (int r = 0; r < 32; ++r) {
            uint64_t row = in_halo_34rows[r + 1];
            uint64_t w = row << 1;
            uint64_t e = row >> 1;
            uint64_t ms = w ^ e;
            uint64_t mc = w & e;

            uint64_t hsn = hs[r];
            uint64_t hss = hs[r + 2];
            s0[r] = hsn ^ ms ^ hss;
            uint64_t c1a = (hsn & ms) | ((hsn ^ ms) & hss);

            uint64_t hcn = hc[r];
            uint64_t hcs = hc[r + 2];
            uint64_t ts = hcn ^ mc ^ hcs;
            uint64_t tc = (hcn & mc) | ((hcn ^ mc) & hcs);

            s1[r] = ts ^ c1a;
            uint64_t c2b = ts & c1a;
            s2[r] = tc ^ c2b;
            s3[r] = tc & c2b;
        }
        step_totalistic_batch_u64(plan.base_birth_mask, plan.base_surv_mask,
                                  in_halo_34rows + 1, s0, s1, s2, s3, out64, 32);
        if (plan.tier == KernelTier::IntPatch) {
            uint64_t patch64[32];
            eval_ops_rows_u64(plan, in_halo_34rows, 32, patch64);
            for (int y = 0; y < 32; ++y) out64[y] ^= patch64[y];
        }
    } else {
        eval_ops_rows_u64(plan, in_halo_34rows, 32, out64);
    }

    for (int y = 0; y < 32; ++y) {
        out_rows[y] = static_cast<uint32_t>(out64[y] >> 1);
    }
}

}  // namespace golx::detail
