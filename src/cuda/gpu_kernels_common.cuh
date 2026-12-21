#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>

#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda::detail {

// =============================================================================
// PTX lop3.b32 & 32-bit Rule Steppers (Zero-Spill, Bank-Conflict-Free)
// =============================================================================

template <uint8_t IMM8>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

// Fast inline 3-LUT evaluator: single-cycle hardware lop3 for common ROBDD/INT
// opcodes + branchless 7-lop3 inline fallback for arbitrary imm8 (zero call overhead).
// Note: imm8 is uniform across all threads in a warp, so the switch has zero divergence.
__device__ __forceinline__ uint32_t eval_lop3_fast(uint8_t imm8,
                                                   uint32_t a,
                                                   uint32_t b,
                                                   uint32_t c) {
    if (imm8 == 0xCAu) return lop3<0xCA>(a, b, c);
    switch (imm8) {
        case 0x00: return 0u;
        case 0xFF: return 0xFFFFFFFFu;
        case 0xAC: return lop3<0xAC>(a, b, c);
        case 0xE8: return lop3<0xE8>(a, b, c);
        case 0x96: return lop3<0x96>(a, b, c);
        case 0x80: return lop3<0x80>(a, b, c);
        case 0xFE: return lop3<0xFE>(a, b, c);
        case 0xC0: return lop3<0xC0>(a, b, c);
        case 0xFC: return lop3<0xFC>(a, b, c);
        case 0x0C: return lop3<0x0C>(a, b, c);
        case 0xCF: return lop3<0xCF>(a, b, c);
        case 0xA0: return lop3<0xA0>(a, b, c);
        case 0xFA: return lop3<0xFA>(a, b, c);
        case 0x88: return lop3<0x88>(a, b, c);
        case 0xEE: return lop3<0xEE>(a, b, c);
        case 0xF0: return a;
        case 0x0F: return ~a;
        case 0xCC: return b;
        case 0x33: return ~b;
        case 0xAA: return c;
        case 0x55: return ~c;
        case 0x01: return lop3<0x01>(a, b, c);
        case 0x02: return lop3<0x02>(a, b, c);
        case 0x03: return lop3<0x03>(a, b, c);
        case 0x04: return lop3<0x04>(a, b, c);
        case 0x06: return lop3<0x06>(a, b, c);
        case 0x07: return lop3<0x07>(a, b, c);
        case 0x08: return lop3<0x08>(a, b, c);
        case 0x10: return lop3<0x10>(a, b, c);
        case 0x17: return lop3<0x17>(a, b, c);
        case 0x18: return lop3<0x18>(a, b, c);
        case 0x20: return lop3<0x20>(a, b, c);
        case 0x37: return lop3<0x37>(a, b, c);
        case 0x3C: return lop3<0x3C>(a, b, c);
        case 0x3F: return lop3<0x3F>(a, b, c);
        case 0x40: return lop3<0x40>(a, b, c);
        case 0x57: return lop3<0x57>(a, b, c);
        case 0x5A: return lop3<0x5A>(a, b, c);
        case 0x60: return lop3<0x60>(a, b, c);
        case 0x66: return lop3<0x66>(a, b, c);
        case 0x68: return lop3<0x68>(a, b, c);
        case 0x6A: return lop3<0x6A>(a, b, c);
        case 0x7E: return lop3<0x7E>(a, b, c);
        case 0xA8: return lop3<0xA8>(a, b, c);
        case 0xB8: return lop3<0xB8>(a, b, c);
        case 0xCE: return lop3<0xCE>(a, b, c);
        case 0xD8: return lop3<0xD8>(a, b, c);
        case 0xE2: return lop3<0xE2>(a, b, c);
        case 0xEA: return lop3<0xEA>(a, b, c);
        case 0xEC: return lop3<0xEC>(a, b, c);
        case 0xF8: return lop3<0xF8>(a, b, c);
        default: {
            const uint32_t m0 = (imm8 & 0x01u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m1 = (imm8 & 0x02u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m2 = (imm8 & 0x04u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m3 = (imm8 & 0x08u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m4 = (imm8 & 0x10u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m5 = (imm8 & 0x20u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m6 = (imm8 & 0x40u) ? 0xFFFFFFFFu : 0u;
            const uint32_t m7 = (imm8 & 0x80u) ? 0xFFFFFFFFu : 0u;
            const uint32_t lo0 = lop3<0xCA>(c, m1, m0);
            const uint32_t lo1 = lop3<0xCA>(c, m3, m2);
            const uint32_t hi0 = lop3<0xCA>(c, m5, m4);
            const uint32_t hi1 = lop3<0xCA>(c, m7, m6);
            const uint32_t lo = lop3<0xCA>(b, lo1, lo0);
            const uint32_t hi = lop3<0xCA>(b, hi1, hi0);
            return lop3<0xCA>(a, hi, lo);
        }
    }
}

__device__ __forceinline__ uint32_t eval_lop3_switch(uint8_t imm8,
                                                     uint32_t a,
                                                     uint32_t b,
                                                     uint32_t c) {
    return eval_lop3_fast(imm8, a, b, c);
}

__device__ __forceinline__ uint32_t eval_b3s23_from_hshc(uint32_t c,
                                                         uint32_t hsn,
                                                         uint32_t hsc,
                                                         uint32_t hss,
                                                         uint32_t hcn,
                                                         uint32_t hcc,
                                                         uint32_t hcs) {
    const uint32_t b0  = lop3<0x96>(hsn, hsc, hss);
    const uint32_t c1a = lop3<0xE8>(hsn, hsc, hss);
    const uint32_t s12 = lop3<0x96>(hcn, hcc, hcs);
    const uint32_t c12 = lop3<0xE8>(hcn, hcc, hcs);
    const uint32_t eq1 = lop3<0x06>(c12, s12, c1a);
    const uint32_t eq2 = lop3<0x18>(c12, s12, c1a);
    return lop3<0xCA>(b0, eq1, eq2 & c);
}

__device__ __forceinline__ uint32_t eval_b3s23_word(uint32_t se, uint32_t s, uint32_t sw,
                                                    uint32_t e,  uint32_t w,
                                                    uint32_t ne, uint32_t n, uint32_t nw,
                                                    uint32_t c) {
    const uint32_t hsn = lop3<0x96>(nw, n, ne);
    const uint32_t hcn = lop3<0xE8>(nw, n, ne);
    const uint32_t hsc = lop3<0x96>(w, c, e);
    const uint32_t hcc = lop3<0xE8>(w, c, e);
    const uint32_t hss = lop3<0x96>(sw, s, se);
    const uint32_t hcs = lop3<0xE8>(sw, s, se);
    return eval_b3s23_from_hshc(c, hsn, hsc, hss, hcn, hcc, hcs);
}

__device__ __forceinline__ uint32_t eval_lut3_runtime(uint8_t imm8,
                                                      uint32_t s2,
                                                      uint32_t s1,
                                                      uint32_t s0) {
    const uint32_t m00 = (~s1) & (~s0);
    const uint32_t m01 = (~s1) & s0;
    const uint32_t m10 = s1 & (~s0);
    const uint32_t m11 = s1 & s0;

    const uint32_t lo = ((imm8 & 0x01u) ? m00 : 0u) |
                        ((imm8 & 0x02u) ? m01 : 0u) |
                        ((imm8 & 0x04u) ? m10 : 0u) |
                        ((imm8 & 0x08u) ? m11 : 0u);
    const uint32_t hi = ((imm8 & 0x10u) ? m00 : 0u) |
                        ((imm8 & 0x20u) ? m01 : 0u) |
                        ((imm8 & 0x40u) ? m10 : 0u) |
                        ((imm8 & 0x80u) ? m11 : 0u);
    return lop3<0xCA>(s2, hi, lo);
}

__device__ __forceinline__ uint32_t eval_totalistic_from_hshc(uint32_t birth_mask,
                                                              uint32_t surv_mask,
                                                              uint32_t c,
                                                              uint32_t w,
                                                              uint32_t e,
                                                              uint32_t hsn,
                                                              uint32_t hss,
                                                              uint32_t hcn,
                                                              uint32_t hcs) {
    const uint32_t ms  = w ^ e;
    const uint32_t mc  = w & e;
    const uint32_t s0  = lop3<0x96>(hsn, ms, hss);
    const uint32_t c1a = lop3<0xE8>(hsn, ms, hss);
    const uint32_t ts  = lop3<0x96>(hcn, mc, hcs);
    const uint32_t tc  = lop3<0xE8>(hcn, mc, hcs);
    const uint32_t s1  = ts ^ c1a;
    const uint32_t c2b = ts & c1a;
    const uint32_t s2  = tc ^ c2b;
    const uint32_t s3  = tc & c2b;

    const uint32_t b07 = eval_lut3_runtime(static_cast<uint8_t>(birth_mask & 0xFFu), s2, s1, s0);
    const uint32_t s07 = eval_lut3_runtime(static_cast<uint8_t>(surv_mask & 0xFFu), s2, s1, s0);
    const uint32_t res07 = lop3<0xCA>(c, s07, b07);

    const uint32_t res8 = (((surv_mask >> 8) & 1u) ? c : 0u) |
                          (((birth_mask >> 8) & 1u) ? (~c) : 0u);
    return lop3<0xCA>(s3, res8, res07);
}

__device__ __forceinline__ uint32_t eval_totalistic_word(uint32_t birth_mask,
                                                         uint32_t surv_mask,
                                                         uint32_t se, uint32_t s, uint32_t sw,
                                                         uint32_t e,  uint32_t w,
                                                         uint32_t ne, uint32_t n, uint32_t nw,
                                                         uint32_t c) {
    const uint32_t hsn = lop3<0x96>(nw, n, ne);
    const uint32_t hcn = lop3<0xE8>(nw, n, ne);
    const uint32_t hss = lop3<0x96>(sw, s, se);
    const uint32_t hcs = lop3<0xE8>(sw, s, se);
    return eval_totalistic_from_hshc(birth_mask, surv_mask, c, w, e, hsn, hss, hcn, hcs);
}

static constexpr uint32_t kFastRegCount = 0u;

template <uint32_t Stride>
static __device__ __noinline__ uint32_t eval_ops_word_dyn_t(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    uint32_t* __restrict__ base = s_regs + tid;
    base[0u * Stride] = se;
    base[1u * Stride] = s;
    base[2u * Stride] = sw;
    base[3u * Stride] = e;
    base[4u * Stride] = w;
    base[5u * Stride] = ne;
    base[6u * Stride] = n;
    base[7u * Stride] = nw;
    base[8u * Stride] = c;

    const uint16_t nops = plan.num_ops;
    for (uint16_t i = 0; i < nops; ++i) {
        const GpuLut3Op op = plan.ops[i];
        const uint32_t va = base[static_cast<uint32_t>(op.a) * Stride];
        const uint32_t vb = base[static_cast<uint32_t>(op.b) * Stride];
        const uint32_t vc = base[static_cast<uint32_t>(op.c) * Stride];
        base[static_cast<uint32_t>(op.dst) * Stride] = eval_lop3_fast(op.imm8, va, vb, vc);
    }
    return base[static_cast<uint32_t>(plan.out_reg) * Stride];
}

__device__ __forceinline__ uint32_t eval_ops_word_dyn(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    if (stride == 256u) {
        return eval_ops_word_dyn_t<256u>(plan, s_regs, tid, se, s, sw, e, w, ne, n, nw, c);
    }
    return eval_ops_word_dyn_t<128u>(plan, s_regs, tid, se, s, sw, e, w, ne, n, nw, c);
}

__device__ __forceinline__ uint32_t eval_ops_word_shmem(
    const GpuRulePlan& plan,
    uint32_t (&s_regs)[GpuRulePlan::kMaxGpuRegs][128],
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    return eval_ops_word_dyn(plan, &s_regs[0][0], 128u, tid, se, s, sw, e, w, ne, n, nw, c);
}

// =============================================================================
// Horizontal-First B3/S23 Helpers (reuses horizontal half-adder across rows!)
// =============================================================================

__device__ __forceinline__ void row64_hshc(uint2 r, uint2& hs, uint2& hc) {
    const uint32_t wx = r.x << 1;
    const uint32_t ex = __funnelshift_r(r.x, r.y, 1);
    hs.x = lop3<0x96>(wx, r.x, ex);
    hc.x = lop3<0xE8>(wx, r.x, ex);

    const uint32_t wy = __funnelshift_l(r.x, r.y, 1);
    const uint32_t ey = r.y >> 1;
    hs.y = lop3<0x96>(wy, r.y, ey);
    hc.y = lop3<0xE8>(wy, r.y, ey);
}

__device__ __forceinline__ uint2 eval_b3s23_row64_from_hshc(
    uint2 rc, uint2 hsn, uint2 hsc, uint2 hss, uint2 hcn, uint2 hcc, uint2 hcs) {
    return make_uint2(
        eval_b3s23_from_hshc(rc.x, hsn.x, hsc.x, hss.x, hcn.x, hcc.x, hcs.x),
        eval_b3s23_from_hshc(rc.y, hsn.y, hsc.y, hss.y, hcn.y, hcc.y, hcs.y));
}

__device__ __forceinline__ void row128_hshc(uint4 r, uint4& hs, uint4& hc) {
    const uint32_t wx = r.x << 1;
    const uint32_t ex = __funnelshift_r(r.x, r.y, 1);
    hs.x = lop3<0x96>(wx, r.x, ex);
    hc.x = lop3<0xE8>(wx, r.x, ex);

    const uint32_t wy = __funnelshift_l(r.x, r.y, 1);
    const uint32_t ey = __funnelshift_r(r.y, r.z, 1);
    hs.y = lop3<0x96>(wy, r.y, ey);
    hc.y = lop3<0xE8>(wy, r.y, ey);

    const uint32_t wz = __funnelshift_l(r.y, r.z, 1);
    const uint32_t ez = __funnelshift_r(r.z, r.w, 1);
    hs.z = lop3<0x96>(wz, r.z, ez);
    hc.z = lop3<0xE8>(wz, r.z, ez);

    const uint32_t ww = __funnelshift_l(r.z, r.w, 1);
    const uint32_t ew = r.w >> 1;
    hs.w = lop3<0x96>(ww, r.w, ew);
    hc.w = lop3<0xE8>(ww, r.w, ew);
}

__device__ __forceinline__ uint4 eval_b3s23_row128_from_hshc(
    uint4 rc, uint4 hsn, uint4 hsc, uint4 hss, uint4 hcn, uint4 hcc, uint4 hcs) {
    return make_uint4(
        eval_b3s23_from_hshc(rc.x, hsn.x, hsc.x, hss.x, hcn.x, hcc.x, hcs.x),
        eval_b3s23_from_hshc(rc.y, hsn.y, hsc.y, hss.y, hcn.y, hcc.y, hcs.y),
        eval_b3s23_from_hshc(rc.z, hsn.z, hsc.z, hss.z, hcn.z, hcc.z, hcs.z),
        eval_b3s23_from_hshc(rc.w, hsn.w, hsc.w, hss.w, hcn.w, hcc.w, hcs.w));
}

__device__ __forceinline__ void row256_hshc(uint4 lo, uint4 hi,
                                            uint4& hs_lo, uint4& hc_lo,
                                            uint4& hs_hi, uint4& hc_hi) {
    const uint32_t wx0 = lo.x << 1,                       ex0 = __funnelshift_r(lo.x, lo.y, 1);
    const uint32_t wx1 = __funnelshift_l(lo.x, lo.y, 1),  ex1 = __funnelshift_r(lo.y, lo.z, 1);
    const uint32_t wx2 = __funnelshift_l(lo.y, lo.z, 1),  ex2 = __funnelshift_r(lo.z, lo.w, 1);
    const uint32_t wx3 = __funnelshift_l(lo.z, lo.w, 1),  ex3 = __funnelshift_r(lo.w, hi.x, 1);
    hs_lo.x = lop3<0x96>(wx0, lo.x, ex0); hc_lo.x = lop3<0xE8>(wx0, lo.x, ex0);
    hs_lo.y = lop3<0x96>(wx1, lo.y, ex1); hc_lo.y = lop3<0xE8>(wx1, lo.y, ex1);
    hs_lo.z = lop3<0x96>(wx2, lo.z, ex2); hc_lo.z = lop3<0xE8>(wx2, lo.z, ex2);
    hs_lo.w = lop3<0x96>(wx3, lo.w, ex3); hc_lo.w = lop3<0xE8>(wx3, lo.w, ex3);

    const uint32_t wx4 = __funnelshift_l(lo.w, hi.x, 1),  ex4 = __funnelshift_r(hi.x, hi.y, 1);
    const uint32_t wx5 = __funnelshift_l(hi.x, hi.y, 1),  ex5 = __funnelshift_r(hi.y, hi.z, 1);
    const uint32_t wx6 = __funnelshift_l(hi.y, hi.z, 1),  ex6 = __funnelshift_r(hi.z, hi.w, 1);
    const uint32_t wx7 = __funnelshift_l(hi.z, hi.w, 1),  ex7 = hi.w >> 1;
    hs_hi.x = lop3<0x96>(wx4, hi.x, ex4); hc_hi.x = lop3<0xE8>(wx4, hi.x, ex4);
    hs_hi.y = lop3<0x96>(wx5, hi.y, ex5); hc_hi.y = lop3<0xE8>(wx5, hi.y, ex5);
    hs_hi.z = lop3<0x96>(wx6, hi.z, ex6); hc_hi.z = lop3<0xE8>(wx6, hi.z, ex6);
    hs_hi.w = lop3<0x96>(wx7, hi.w, ex7); hc_hi.w = lop3<0xE8>(wx7, hi.w, ex7);
}

__device__ __forceinline__ uint32_t eval_lut512_word(const uint32_t lut_words[16],
                                                     uint32_t se, uint32_t s, uint32_t sw,
                                                     uint32_t e,  uint32_t w,
                                                     uint32_t ne, uint32_t n, uint32_t nw,
                                                     uint32_t c) {
    uint32_t out = 0;
    #pragma unroll 4
    for (int bit = 0; bit < 32; ++bit) {
        const uint32_t idx =
            (((se >> bit) & 1u) << 0) |
            (((s  >> bit) & 1u) << 1) |
            (((sw >> bit) & 1u) << 2) |
            (((e  >> bit) & 1u) << 3) |
            (((w  >> bit) & 1u) << 4) |
            (((ne >> bit) & 1u) << 5) |
            (((n  >> bit) & 1u) << 6) |
            (((nw >> bit) & 1u) << 7) |
            (((c  >> bit) & 1u) << 8);
        const uint32_t res = (lut_words[idx >> 5] >> (idx & 31u)) & 1u;
        out |= (res << bit);
    }
    return out;
}

// A D4-invariant rule has just 51 different neighbourhoods for each
// centre state. Classify the four edge and corner bits independently.
// In cyclic order each quartet has six classes (0,1,2 adjacent,3,4,
// 2 opposite). The 36 pairs split into 51 orbits by relative orientation.
// Evaluate the same Boolean circuit on 32 sites, without a per-op dispatch
// loop, shared register file, data-dependent loads or a rule-name test.
struct Quartet {
    uint32_t odd, adjacent, opposite, many;

    __host__ __device__ Quartet(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
        : odd(a ^ b ^ c ^ d), adjacent((a ^ c) & (b ^ d)), opposite(a ^ b),
          many((a & b) | ((a ^ b) & c)) {}

    __host__ __device__ uint32_t select(uint32_t zero, uint32_t one, uint32_t two,
                                      uint32_t three, uint32_t four, uint32_t opp) const {
        const uint32_t uniform = (many & four) | (~many & zero);
        const uint32_t even = (opposite & opp) | (~opposite & uniform);
        const uint32_t pair = (adjacent & two) | (~adjacent & even);
        const uint32_t single = (many & three) | (~many & one);
        return (odd & single) | (~odd & pair);
    }
};

__host__ __device__ inline uint32_t eval_orbits(
    const uint32_t* lut, uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e, uint32_t w, uint32_t ne, uint32_t n, uint32_t nw, uint32_t c) {
    const Quartet edges(n, e, s, w), corners(ne, se, sw, nw);
    // Treat a triple as its missing singleton when computing incidence.
    const uint32_t ie = edges.odd & edges.many;
    const uint32_t ic = corners.odd & corners.many;
    n ^= ie; e ^= ie; s ^= ie; w ^= ie;
    ne ^= ic; se ^= ic; sw ^= ic; nw ^= ic;
    const uint32_t touch = (n & (nw | ne)) | (e & (ne | se)) |
                           (s & (se | sw)) | (w & (sw | nw));
    const uint32_t edge_between = (n & nw & ne) | (e & ne & se) | (s & se & sw) | (w & sw & nw);
    const uint32_t corner_between = (ne & n & e) | (se & e & s) | (sw & s & w) | (nw & w & n);

    // Representative neighbourhoods use the public LUT order (SE in bit
    // zero, NW in bit seven). Centre bit eight switches birth to survival.
    auto value = [&](unsigned m) {
        const uint32_t birth = 0u - ((lut[m >> 5] >> (m & 31)) & 1u);
        const uint32_t stay = 0u - ((lut[8 + (m >> 5)] >> (m & 31)) & 1u);
        return (c & stay) | (~c & birth);
    };
    auto pair = [&](uint32_t bit, unsigned x, unsigned y) {
        return (~bit & value(x)) | (bit & value(y));
    };
    auto triple = [&](uint32_t both, unsigned x, unsigned y, unsigned z) {
        return (~both & pair(touch, x, y)) | (both & value(z));
    };
    return edges.select(
        corners.select(value(0), value(1), value(5), value(37), value(165), value(36)),
        corners.select(value(2), pair(touch,12,3), triple(edge_between,49,13,7),
                       pair(touch,39,53), value(167), value(38)),
        corners.select(value(10), triple(corner_between,50,14,11), pair(edge_between,51,15),
                       triple(corner_between,47,55,117), value(175), pair(corner_between,46,54)),
        corners.select(value(26), pair(touch,27,58), triple(edge_between,31,59,93),
                       pair(touch,119,63), value(191), value(62)),
        corners.select(value(90), value(91), value(95), value(127), value(255), value(126)),
        corners.select(value(24), value(25), pair(edge_between,29,57), value(61), value(189), value(60)));
}

// Keep the public compiler plan intact. Robdd3Lut includes both complex
// isotropic rules and asymmetric MAPs. Only dispatch to the IntPatch kernel
// after matching the complete truth table, including the centre bit.
inline GpuRuleTier kernel_tier(const GpuRulePlan& plan) {
    if (plan.tier != GpuRuleTier::Robdd3Lut) return plan.tier;
    for (unsigned i = 0; i < 16; ++i) {
        const uint32_t word = eval_orbits(plan.lut_words, 0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u,
            0xFF00FF00u, 0xFFFF0000u, 0u - (i & 1u), 0u - ((i >> 1) & 1u),
            0u - ((i >> 2) & 1u), 0u - (i >> 3));
        if (word != plan.lut_words[i]) return plan.tier;
    }
    return GpuRuleTier::IntPatch;
}

static __device__ __noinline__ uint32_t eval_int_word(
    const GpuRulePlan& plan, uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e, uint32_t w, uint32_t ne, uint32_t n, uint32_t nw, uint32_t c) {
    return eval_orbits(plan.lut_words, se, s, sw, e, w, ne, n, nw, c);
}

template <GpuRuleTier Tier>
__device__ __forceinline__ uint32_t eval_rule_word_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    if constexpr (Tier == GpuRuleTier::B3S23Fast) {
        return eval_b3s23_word(se, s, sw, e, w, ne, n, nw, c);
    } else if constexpr (Tier == GpuRuleTier::TotalisticBS) {
        return eval_totalistic_word(plan.birth_mask, plan.surv_mask,
                                    se, s, sw, e, w, ne, n, nw, c);
    } else if constexpr (Tier == GpuRuleTier::IntPatch) {
        if (((plan.lut_words[0] & 1u) == 0u) &&
            ((se | s | sw | e | w | ne | n | nw | c) == 0u)) {
            return 0u;
        }
        return eval_int_word(plan, se, s, sw, e, w, ne, n, nw, c);
    } else if constexpr (Tier == GpuRuleTier::Robdd3Lut) {
        if (((plan.lut_words[0] & 1u) == 0u) &&
            ((se | s | sw | e | w | ne | n | nw | c) == 0u)) {
            return 0u;
        }
        return eval_ops_word_dyn(plan, s_regs, stride, tid, se, s, sw, e, w, ne, n, nw, c);
    } else {
        if (((plan.lut_words[0] & 1u) == 0u) &&
            ((se | s | sw | e | w | ne | n | nw | c) == 0u)) {
            return 0u;
        }
        return eval_lut512_word(plan.lut_words, se, s, sw, e, w, ne, n, nw, c);
    }
}

template <GpuRuleTier Tier>
__device__ __forceinline__ uint2 eval_rule_row64_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    uint2 rn, uint2 rc, uint2 rs) {
    if (((plan.lut_words[0] & 1u) == 0u) &&
        ((rn.x | rn.y | rc.x | rc.y | rs.x | rs.y) == 0u)) {
        return make_uint2(0u, 0u);
    }
    uint2 out;
    out.x = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        rs.y >> 1, rs.y, __funnelshift_l(rs.x, rs.y, 1),
        rc.y >> 1, __funnelshift_l(rc.x, rc.y, 1),
        rn.y >> 1, rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    return out;
}

template <GpuRuleTier Tier>
__device__ __forceinline__ uint4 eval_rule_row128_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    uint4 rn, uint4 rc, uint4 rs) {
    if ((rn.x | rn.y | rn.z | rn.w | rc.x | rc.y | rc.z | rc.w | rs.x | rs.y | rs.z | rs.w) == 0u) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    uint4 out;
    out.x = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        __funnelshift_r(rs.y, rs.z, 1), rs.y, __funnelshift_l(rs.x, rs.y, 1),
        __funnelshift_r(rc.y, rc.z, 1), __funnelshift_l(rc.x, rc.y, 1),
        __funnelshift_r(rn.y, rn.z, 1), rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    out.z = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        __funnelshift_r(rs.z, rs.w, 1), rs.z, __funnelshift_l(rs.y, rs.z, 1),
        __funnelshift_r(rc.z, rc.w, 1), __funnelshift_l(rc.y, rc.z, 1),
        __funnelshift_r(rn.z, rn.w, 1), rn.z, __funnelshift_l(rn.y, rn.z, 1),
        rc.z);
    out.w = eval_rule_word_tier<Tier>(
        plan, s_regs, stride, tid,
        rs.w >> 1, rs.w, __funnelshift_l(rs.z, rs.w, 1),
        rc.w >> 1, __funnelshift_l(rc.z, rc.w, 1),
        rn.w >> 1, rn.w, __funnelshift_l(rn.z, rn.w, 1),
        rc.w);
    return out;
}

template <GpuRuleTier Tier>
__device__ __forceinline__ void eval_rule_row256_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    const uint32_t rn[8],
    const uint32_t rc[8],
    const uint32_t rs[8],
    uint32_t out[8]) {
    #pragma unroll 2
    for (int w = 0; w < 8; ++w) {
        const uint32_t se = (w < 7) ? __funnelshift_r(rs[w], rs[w + 1], 1) : (rs[w] >> 1);
        const uint32_t sw = (w > 0) ? __funnelshift_l(rs[w - 1], rs[w], 1) : (rs[w] << 1);
        const uint32_t e  = (w < 7) ? __funnelshift_r(rc[w], rc[w + 1], 1) : (rc[w] >> 1);
        const uint32_t wl = (w > 0) ? __funnelshift_l(rc[w - 1], rc[w], 1) : (rc[w] << 1);
        const uint32_t ne = (w < 7) ? __funnelshift_r(rn[w], rn[w + 1], 1) : (rn[w] >> 1);
        const uint32_t nw = (w > 0) ? __funnelshift_l(rn[w - 1], rn[w], 1) : (rn[w] << 1);
        out[w] = eval_rule_word_tier<Tier>(plan, s_regs, stride, tid,
                                           se, rs[w], sw, e, wl, ne, rn[w], nw, rc[w]);
    }
}

template <GpuRuleTier Tier>
__device__ __forceinline__ void eval_rule_row512_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    const uint32_t rn[16],
    const uint32_t rc[16],
    const uint32_t rs[16],
    uint32_t out[16]) {
    #pragma unroll 2
    for (int w = 0; w < 16; ++w) {
        const uint32_t se = (w < 15) ? __funnelshift_r(rs[w], rs[w + 1], 1) : (rs[w] >> 1);
        const uint32_t sw = (w > 0) ? __funnelshift_l(rs[w - 1], rs[w], 1) : (rs[w] << 1);
        const uint32_t e  = (w < 15) ? __funnelshift_r(rc[w], rc[w + 1], 1) : (rc[w] >> 1);
        const uint32_t wl = (w > 0) ? __funnelshift_l(rc[w - 1], rc[w], 1) : (rc[w] << 1);
        const uint32_t ne = (w < 15) ? __funnelshift_r(rn[w], rn[w + 1], 1) : (rn[w] >> 1);
        const uint32_t nw = (w > 0) ? __funnelshift_l(rn[w - 1], rn[w], 1) : (rn[w] << 1);
        out[w] = eval_rule_word_tier<Tier>(plan, s_regs, stride, tid,
                                           se, rs[w], sw, e, wl, ne, rn[w], nw, rc[w]);
    }
}

// Zero-stack streaming row evaluator for W_WORDS = 8 (256x256) or 16 (512x512).
// Eliminates all local-memory uint32_t[8]/[16] stack arrays, skips all-zero 3x3 words,
// and fuses diff/or/col-border/edge-diff tracking in a single shared-memory/L2 pass.
template <GpuRuleTier Tier, int W_WORDS>
__device__ __forceinline__ void eval_row_stream_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    const uint32_t* __restrict__ rn,
    const uint32_t* __restrict__ rc,
    const uint32_t* __restrict__ rs,
    uint32_t* __restrict__ dst,
    uint32_t& out_diff,
    uint32_t& out_or,
    uint32_t& out_col_border,
    uint32_t& out_edge_diff) {
    uint32_t nl = 0u, nc = rn[0];
    uint32_t cl = 0u, cc = rc[0];
    uint32_t sl = 0u, sc = rs[0];
    #pragma unroll 1
    for (int w = 0; w < W_WORDS; ++w) {
        const uint32_t nr = (w + 1 < W_WORDS) ? rn[w + 1] : 0u;
        const uint32_t cr = (w + 1 < W_WORDS) ? rc[w + 1] : 0u;
        const uint32_t sr = (w + 1 < W_WORDS) ? rs[w + 1] : 0u;

        uint32_t nv = 0u;
        if ((nl | nc | nr | cl | cc | cr | sl | sc | sr) != 0u) {
            const uint32_t se = (w + 1 < W_WORDS) ? __funnelshift_r(sc, sr, 1) : (sc >> 1);
            const uint32_t sw = (w > 0) ? __funnelshift_l(sl, sc, 1) : (sc << 1);
            const uint32_t e  = (w + 1 < W_WORDS) ? __funnelshift_r(cc, cr, 1) : (cc >> 1);
            const uint32_t wl = (w > 0) ? __funnelshift_l(cl, cc, 1) : (cc << 1);
            const uint32_t ne = (w + 1 < W_WORDS) ? __funnelshift_r(nc, nr, 1) : (nc >> 1);
            const uint32_t nw = (w > 0) ? __funnelshift_l(nl, nc, 1) : (nc << 1);
            nv = eval_rule_word_tier<Tier>(plan, s_regs, stride, tid,
                                           se, sc, sw, e, wl, ne, nc, nw, cc);
        }
        const uint32_t old_v = dst[w];
        const uint32_t dv = nv ^ old_v;
        out_diff |= dv;
        out_or |= nv;
        if (w == 0) {
            out_col_border |= (nv & 0x00000003u);
            out_edge_diff |= (dv & 0x0FFFFFF0u);
        } else if (w == W_WORDS - 1) {
            out_col_border |= (nv & 0xC0000000u);
            out_edge_diff |= (dv & 0x0FFFFFF0u);
        }
        dst[w] = nv;

        nl = nc; nc = nr;
        cl = cc; cc = cr;
        sl = sc; sc = sr;
    }
}

// Register-resident 256-bit row evaluator (2 x uint4) with exact half-row zero skip.
template <GpuRuleTier Tier>
__device__ __forceinline__ void eval_rule_row256_regs_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    uint4 rn_lo, uint4 rn_hi,
    uint4 rc_lo, uint4 rc_hi,
    uint4 rs_lo, uint4 rs_hi,
    uint4& out_lo, uint4& out_hi) {
    const uint32_t lo_nz =
        rn_lo.x | rn_lo.y | rn_lo.z | rn_lo.w |
        rc_lo.x | rc_lo.y | rc_lo.z | rc_lo.w |
        rs_lo.x | rs_lo.y | rs_lo.z | rs_lo.w |
        ((rn_hi.x | rc_hi.x | rs_hi.x) & 1u);
    if (lo_nz == 0u) {
        out_lo = make_uint4(0u, 0u, 0u, 0u);
    } else {
        out_lo.x = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_lo.x, rs_lo.y, 1), rs_lo.x, rs_lo.x << 1,
            __funnelshift_r(rc_lo.x, rc_lo.y, 1), rc_lo.x << 1,
            __funnelshift_r(rn_lo.x, rn_lo.y, 1), rn_lo.x, rn_lo.x << 1,
            rc_lo.x);
        out_lo.y = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_lo.y, rs_lo.z, 1), rs_lo.y, __funnelshift_l(rs_lo.x, rs_lo.y, 1),
            __funnelshift_r(rc_lo.y, rc_lo.z, 1), __funnelshift_l(rc_lo.x, rc_lo.y, 1),
            __funnelshift_r(rn_lo.y, rn_lo.z, 1), rn_lo.y, __funnelshift_l(rn_lo.x, rn_lo.y, 1),
            rc_lo.y);
        out_lo.z = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_lo.z, rs_lo.w, 1), rs_lo.z, __funnelshift_l(rs_lo.y, rs_lo.z, 1),
            __funnelshift_r(rc_lo.z, rc_lo.w, 1), __funnelshift_l(rc_lo.y, rc_lo.z, 1),
            __funnelshift_r(rn_lo.z, rn_lo.w, 1), rn_lo.z, __funnelshift_l(rn_lo.y, rn_lo.z, 1),
            rc_lo.z);
        out_lo.w = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_lo.w, rs_hi.x, 1), rs_lo.w, __funnelshift_l(rs_lo.z, rs_lo.w, 1),
            __funnelshift_r(rc_lo.w, rc_hi.x, 1), __funnelshift_l(rc_lo.z, rc_lo.w, 1),
            __funnelshift_r(rn_lo.w, rn_hi.x, 1), rn_lo.w, __funnelshift_l(rn_lo.z, rn_lo.w, 1),
            rc_lo.w);
    }

    const uint32_t hi_nz =
        rn_hi.x | rn_hi.y | rn_hi.z | rn_hi.w |
        rc_hi.x | rc_hi.y | rc_hi.z | rc_hi.w |
        rs_hi.x | rs_hi.y | rs_hi.z | rs_hi.w |
        ((rn_lo.w | rc_lo.w | rs_lo.w) & 0x80000000u);
    if (hi_nz == 0u) {
        out_hi = make_uint4(0u, 0u, 0u, 0u);
    } else {
        out_hi.x = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_hi.x, rs_hi.y, 1), rs_hi.x, __funnelshift_l(rs_lo.w, rs_hi.x, 1),
            __funnelshift_r(rc_hi.x, rc_hi.y, 1), __funnelshift_l(rc_lo.w, rc_hi.x, 1),
            __funnelshift_r(rn_hi.x, rn_hi.y, 1), rn_hi.x, __funnelshift_l(rn_lo.w, rn_hi.x, 1),
            rc_hi.x);
        out_hi.y = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_hi.y, rs_hi.z, 1), rs_hi.y, __funnelshift_l(rs_hi.x, rs_hi.y, 1),
            __funnelshift_r(rc_hi.y, rc_hi.z, 1), __funnelshift_l(rc_hi.x, rc_hi.y, 1),
            __funnelshift_r(rn_hi.y, rn_hi.z, 1), rn_hi.y, __funnelshift_l(rn_hi.x, rn_hi.y, 1),
            rc_hi.y);
        out_hi.z = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            __funnelshift_r(rs_hi.z, rs_hi.w, 1), rs_hi.z, __funnelshift_l(rs_hi.y, rs_hi.z, 1),
            __funnelshift_r(rc_hi.z, rc_hi.w, 1), __funnelshift_l(rc_hi.y, rc_hi.z, 1),
            __funnelshift_r(rn_hi.z, rn_hi.w, 1), rn_hi.z, __funnelshift_l(rn_hi.y, rn_hi.z, 1),
            rc_hi.z);
        out_hi.w = eval_rule_word_tier<Tier>(
            plan, s_regs, stride, tid,
            rs_hi.w >> 1, rs_hi.w, __funnelshift_l(rs_hi.z, rs_hi.w, 1),
            rc_hi.w >> 1, __funnelshift_l(rc_hi.z, rc_hi.w, 1),
            rn_hi.w >> 1, rn_hi.w, __funnelshift_l(rn_hi.z, rn_hi.w, 1),
            rc_hi.w);
    }
}

// Single-pass streaming row evaluator for 512x512 ash screening: fuses popcount,
// warp-reduced per-word OR mask, row_or, and col_border directly into the step
// (zero stack frame, no 2nd global-memory read pass).
template <GpuRuleTier Tier, int W_WORDS>
__device__ __forceinline__ void eval_row_stream_stats_tier(
    const GpuRulePlan& plan,
    uint32_t* __restrict__ s_regs,
    uint32_t stride,
    uint32_t tid,
    int lane,
    int w_lo,
    int w_hi,
    const uint32_t* __restrict__ rn,
    const uint32_t* __restrict__ rc,
    const uint32_t* __restrict__ rs,
    uint32_t* __restrict__ dst,
    uint32_t& out_pop,
    uint32_t& out_row_or,
    uint32_t& out_col_border,
    uint32_t* __restrict__ s_warp_or) {
    uint32_t nl = (w_lo > 0) ? rn[w_lo - 1] : 0u;
    uint32_t nc = rn[w_lo];
    uint32_t cl = (w_lo > 0) ? rc[w_lo - 1] : 0u;
    uint32_t cc = rc[w_lo];
    uint32_t sl = (w_lo > 0) ? rs[w_lo - 1] : 0u;
    uint32_t sc = rs[w_lo];
    #pragma unroll 1
    for (int w = w_lo; w <= w_hi; ++w) {
        const uint32_t nr = (w + 1 < W_WORDS) ? rn[w + 1] : 0u;
        const uint32_t cr = (w + 1 < W_WORDS) ? rc[w + 1] : 0u;
        const uint32_t sr = (w + 1 < W_WORDS) ? rs[w + 1] : 0u;

        uint32_t nv = 0u;
        if ((nl | nc | nr | cl | cc | cr | sl | sc | sr) != 0u) {
            const uint32_t se = (w + 1 < W_WORDS) ? __funnelshift_r(sc, sr, 1) : (sc >> 1);
            const uint32_t sw = (w > 0) ? __funnelshift_l(sl, sc, 1) : (sc << 1);
            const uint32_t e  = (w + 1 < W_WORDS) ? __funnelshift_r(cc, cr, 1) : (cc >> 1);
            const uint32_t wl = (w > 0) ? __funnelshift_l(cl, cc, 1) : (cc << 1);
            const uint32_t ne = (w + 1 < W_WORDS) ? __funnelshift_r(nc, nr, 1) : (nc >> 1);
            const uint32_t nw = (w > 0) ? __funnelshift_l(nl, nc, 1) : (nc << 1);
            nv = eval_rule_word_tier<Tier>(plan, s_regs, stride, tid,
                                           se, sc, sw, e, wl, ne, nc, nw, cc);
        }
        dst[w] = nv;
        if (nv != 0u) {
            out_pop += static_cast<uint32_t>(__popc(nv));
            out_row_or |= nv;
            if (w == 0) out_col_border |= (nv & 0x00000003u);
            else if (w == W_WORDS - 1) out_col_border |= (nv & 0xC0000000u);
        }
        if (__any_sync(0xFFFFFFFFu, nv != 0u)) {
            uint32_t vor = nv;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                vor |= __shfl_xor_sync(0xFFFFFFFFu, vor, off);
            }
            if (lane == 0) s_warp_or[w] |= vor;
        }

        nl = nc; nc = nr;
        cl = cc; cc = cr;
        sl = sc; sc = sr;
    }
}

__device__ __forceinline__ void dilate5_u4_pair(uint4 lo, uint4 hi, uint4& dlo, uint4& dhi) {
    const uint32_t r[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    uint32_t d[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t cur = r[w];
        const uint32_t l1 = (w > 0) ? __funnelshift_l(r[w - 1], cur, 1) : (cur << 1);
        const uint32_t l2 = (w > 0) ? __funnelshift_l(r[w - 1], cur, 2) : (cur << 2);
        const uint32_t r1 = (w < 7) ? __funnelshift_r(cur, r[w + 1], 1) : (cur >> 1);
        const uint32_t r2 = (w < 7) ? __funnelshift_r(cur, r[w + 1], 2) : (cur >> 2);
        d[w] = cur | l1 | l2 | r1 | r2;
    }
    dlo = make_uint4(d[0], d[1], d[2], d[3]);
    dhi = make_uint4(d[4], d[5], d[6], d[7]);
}

__device__ __forceinline__ uint4 dilate5_u4(uint4 v) {
    const uint32_t r[4] = {v.x, v.y, v.z, v.w};
    uint32_t d[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t cur = r[w];
        const uint32_t l1 = (w > 0) ? __funnelshift_l(r[w - 1], cur, 1) : (cur << 1);
        const uint32_t l2 = (w > 0) ? __funnelshift_l(r[w - 1], cur, 2) : (cur << 2);
        const uint32_t r1 = (w < 3) ? __funnelshift_r(cur, r[w + 1], 1) : (cur >> 1);
        const uint32_t r2 = (w < 3) ? __funnelshift_r(cur, r[w + 1], 2) : (cur >> 2);
        d[w] = cur | l1 | l2 | r1 | r2;
    }
    return make_uint4(d[0], d[1], d[2], d[3]);
}

// =============================================================================
// Shared GPU Isolated Component Helpers (Ash Stripper <=4x4 & Rim Ship <=6x6)
// =============================================================================

template <int W_WORDS>
__device__ __forceinline__ uint32_t extract_window16(const uint32_t* row, int x_start) {
    constexpr int W_BITS = W_WORDS * 32;
    if (x_start + 16 <= 0 || x_start >= W_BITS) return 0u;
    const int wi = (x_start >= 0) ? (x_start >> 5) : -((-x_start + 31) >> 5);
    const int bit_off = x_start - (wi << 5);
    const uint32_t lo = (wi >= 0 && wi < W_WORDS) ? row[wi] : 0u;
    const uint32_t hi = (wi + 1 >= 0 && wi + 1 < W_WORDS) ? row[wi + 1] : 0u;
    const uint32_t combined = (bit_off == 0) ? lo : __funnelshift_r(lo, hi, static_cast<uint32_t>(bit_off));
    return combined & 0xFFFFu;
}

template <int W_WORDS>
__device__ __forceinline__ void clear_row_bits_atomic(uint32_t* row, int x0, uint32_t bits) {
    if (bits == 0u) return;
    const int wi = x0 >> 5;
    const int bo = x0 & 31;
    if (wi >= 0 && wi < W_WORDS) {
        atomicAnd(&row[wi], ~(bits << bo));
    }
    if (bo > 24 && (wi + 1) >= 0 && (wi + 1) < W_WORDS) {
        const uint32_t hi_bits = bits >> (32 - bo);
        if (hi_bits != 0u) {
            atomicAnd(&row[wi + 1], ~hi_bits);
        }
    }
}

// Compute 5-bit horizontal dilation (radius 2) of a W_WORDS-word row into dst[W_WORDS].
template <int W_WORDS>
__device__ __forceinline__ void dilate5_row(const uint32_t src[W_WORDS], uint32_t dst[W_WORDS]) {
    #pragma unroll
    for (int w = 0; w < W_WORDS; ++w) {
        const uint32_t r = src[w];
        const uint32_t l1 = (w > 0) ? __funnelshift_l(src[w - 1], r, 1) : (r << 1);
        const uint32_t l2 = (w > 0) ? __funnelshift_l(src[w - 1], r, 2) : (r << 2);
        const uint32_t r1 = (w + 1 < W_WORDS) ? __funnelshift_r(r, src[w + 1], 1) : (r >> 1);
        const uint32_t r2 = (w + 1 < W_WORDS) ? __funnelshift_r(r, src[w + 1], 2) : (r >> 2);
        dst[w] = r | l1 | l2 | r1 | r2;
    }
}

// Given candidate top-left seed (sx, sy) in a shared-memory grid s_plane[H+2][W_WORDS]
// (where row y is at s_plane[y + 1]), extracts an exact Moore-2 isolated component
// fitting inside 4x4. Returns shape_id in [0..7] if matched & enabled, else -1.
__device__ __forceinline__ int match_ash_4x4_mask16(uint16_t m16) {
    switch (m16) {
        case 0x0033u: return 0;  // block (2x2)
        case 0x0007u:
        case 0x0111u: return 1;  // blinker (3x1, 1x3)
        case 0x0696u:
        case 0x2552u: return 2;  // beehive (4x3, 3x4)
        case 0x4A96u:
        case 0x2596u:
        case 0x69A4u:
        case 0x6952u: return 3;  // loaf (4x4, 4 orientations)
        case 0x0253u:
        case 0x0256u:
        case 0x0352u:
        case 0x0652u: return 4;  // boat (3x3, 4 orientations)
        case 0x0252u: return 5;  // tub (3x3)
        case 0x0653u:
        case 0x0356u: return 6;  // ship (3x3, 2 orientations)
        case 0x6996u: return 7;  // pond (4x4)
        default: return -1;
    }
}

// Extracts an exact Moore-2 isolated component starting at top-most left-most seed (sx, sy)
// inside a 12x8 window [sx-4..sx+7] x [sy-2..sy+5] from s_plane[H+2][W_WORDS].
// Returns shape_id in [0..7] if matched & enabled (and populates out_x0, out_y0, out_rows4[4]).
template <int H, int W_WORDS>
__device__ __forceinline__ int try_match_isolated_ash4(
    const uint32_t s_plane[][W_WORDS],
    int sx,
    int sy,
    uint32_t enable_mask,
    int& out_x0,
    int& out_y0,
    uint32_t out_rows4[4]) {
    uint32_t win[8];
    const int x_base = sx - 4;
    #pragma unroll
    for (int ry = 0; ry < 8; ++ry) {
        const int gy = sy - 2 + ry;
        if (gy >= 0 && gy < H) {
            win[ry] = extract_window16<W_WORDS>(s_plane[gy + 1], x_base) & 0x0FFFu;
        } else {
            win[ry] = 0u;
        }
    }

    uint32_t comp[8] = {0u, 0u, 1u << 4, 0u, 0u, 0u, 0u, 0u};
    uint32_t front[8] = {0u, 0u, 1u << 4, 0u, 0u, 0u, 0u, 0u};
    win[2] &= ~(1u << 4);

    // Bounded Moore-2 flood fill (<= 5 iterations covers any <= 4x4 connected object)
    #pragma unroll
    for (int iter = 0; iter < 5; ++iter) {
        uint32_t hd[8];
        uint32_t any_f = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t f = front[r];
            any_f |= f;
            hd[r] = (f | (f << 1) | (f << 2) | (f >> 1) | (f >> 2)) & 0x0FFFu;
            front[r] = 0u;
        }
        if (any_f == 0u) break;

        uint32_t new_any = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint32_t v = hd[r];
            if (r >= 1) v |= hd[r - 1];
            if (r >= 2) v |= hd[r - 2];
            if (r + 1 < 8) v |= hd[r + 1];
            if (r + 2 < 8) v |= hd[r + 2];
            const uint32_t hit = v & win[r];
            if (hit != 0u) {
                front[r] = hit;
                comp[r] |= hit;
                win[r] ^= hit;
                new_any |= hit;
            }
        }
        if (new_any == 0u) break;
    }

    // If component touched window border (rows 0,1,6,7 or cols 0,1,10,11) or still has unfinished frontier, abort!
    if ((comp[0] | comp[1] | comp[6] | comp[7]) != 0u) return -1;
    uint32_t or_x = comp[2] | comp[3] | comp[4] | comp[5];
    if ((or_x & 0x0C03u) != 0u) return -1;
    // Also check if any cell in remaining win[] is within Moore-2 of comp[2..5] (handles >4x4 spillover)
    {
        uint32_t hd[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t f = comp[r + 2];
            hd[r] = (f | (f << 1) | (f << 2) | (f >> 1) | (f >> 2)) & 0x0FFFu;
        }
        uint32_t rem_touch = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint32_t v = 0u;
            if (r >= 2 && r <= 5) v |= hd[r - 2];
            if (r >= 1 && r <= 4) v |= hd[r - 1];
            if (r >= 0 && r <= 3) v |= hd[r];
            if (r >= 3 && r <= 6) v |= hd[r - 3];
            if (r >= 4 && r <= 7) v |= hd[r - 4];
            rem_touch |= (v & win[r]);
        }
        if (rem_touch != 0u) return -1;
    }

    // Enforce canonical uniqueness: (sx, sy) must be the top-most left-most live cell of comp!
    // Since comp[0..1]==0 and comp[2] has bit 4 set, sy == min_y; verify bit 4 is LSB of comp[2]:
    if ((comp[2] & 0x000Fu) != 0u) return -1;

    const int lx0 = __ffs(static_cast<int>(or_x)) - 1;
    const int lx1 = 31 - __clz(static_cast<int>(or_x));
    const int w = lx1 - lx0 + 1;
    if (w > 4) return -1;

    const uint32_t r0 = (comp[2] >> lx0) & 0xFu;
    const uint32_t r1 = (comp[3] >> lx0) & 0xFu;
    const uint32_t r2 = (comp[4] >> lx0) & 0xFu;
    const uint32_t r3 = (comp[5] >> lx0) & 0xFu;
    const uint16_t m16 = static_cast<uint16_t>(r0 | (r1 << 4) | (r2 << 8) | (r3 << 12));
    const int shape_id = match_ash_4x4_mask16(m16);
    if (shape_id < 0 || ((enable_mask & (1u << shape_id)) == 0u)) return -1;

    out_x0 = x_base + lx0;
    out_y0 = sy;
    out_rows4[0] = r0;
    out_rows4[1] = r1;
    out_rows4[2] = r2;
    out_rows4[3] = r3;
    return shape_id;
}

// Extracts an exact Moore-2 isolated component <= 6x6 starting at top-most left-most seed (sx, sy)
// inside a 16x10 window [sx-7..sx+8] x [sy-2..sy+7] from s_plane[H+2][W_WORDS].
// Matches against `ship_tbl`. Returns entry index in [0..num_entries-1] if matched, else -1.
template <int H, int W_WORDS>
__device__ __forceinline__ int try_match_isolated_ship6(
    const uint32_t s_plane[][W_WORDS],
    const GpuShipPeelTable& ship_tbl,
    int sx,
    int sy,
    int& out_x0,
    int& out_y0,
    uint8_t& out_w,
    uint8_t& out_h,
    uint32_t out_rows6[6]) {
    if (ship_tbl.num_entries == 0u) return -1;

    uint32_t win[10];
    const int x_base = sx - 7;
    #pragma unroll
    for (int ry = 0; ry < 10; ++ry) {
        const int gy = sy - 2 + ry;
        if (gy >= 0 && gy < H) {
            win[ry] = extract_window16<W_WORDS>(s_plane[gy + 1], x_base);
        } else {
            win[ry] = 0u;
        }
    }

    uint32_t comp[10] = {0u, 0u, 1u << 7, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t front[10] = {0u, 0u, 1u << 7, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    win[2] &= ~(1u << 7);

    #pragma unroll
    for (int iter = 0; iter < 6; ++iter) {
        uint32_t hd[10];
        uint32_t any_f = 0u;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            const uint32_t f = front[r];
            any_f |= f;
            hd[r] = (f | (f << 1) | (f << 2) | (f >> 1) | (f >> 2)) & 0xFFFFu;
            front[r] = 0u;
        }
        if (any_f == 0u) break;

        uint32_t new_any = 0u;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            uint32_t v = hd[r];
            if (r >= 1) v |= hd[r - 1];
            if (r >= 2) v |= hd[r - 2];
            if (r + 1 < 10) v |= hd[r + 1];
            if (r + 2 < 10) v |= hd[r + 2];
            const uint32_t hit = v & win[r];
            if (hit != 0u) {
                front[r] = hit;
                comp[r] |= hit;
                win[r] ^= hit;
                new_any |= hit;
            }
        }
        if (new_any == 0u) break;
    }

    if ((comp[0] | comp[1] | comp[8] | comp[9]) != 0u) return -1;
    uint32_t or_x = comp[2] | comp[3] | comp[4] | comp[5] | comp[6] | comp[7];
    if ((or_x & 0xC003u) != 0u) return -1;

    // Verify zero remaining Moore-2 neighbor in win[]
    {
        uint32_t hd[6];
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            const uint32_t f = comp[r + 2];
            hd[r] = (f | (f << 1) | (f << 2) | (f >> 1) | (f >> 2)) & 0xFFFFu;
        }
        uint32_t rem_touch = 0u;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            uint32_t v = 0u;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int d = r - (k + 2);
                if (d >= -2 && d <= 2) v |= hd[k];
            }
            rem_touch |= (v & win[r]);
        }
        if (rem_touch != 0u) return -1;
    }

    // Canonical uniqueness: bit 7 must be the left-most live cell in top row comp[2]
    if ((comp[2] & 0x007Fu) != 0u) return -1;

    const int lx0 = __ffs(static_cast<int>(or_x)) - 1;
    const int lx1 = 31 - __clz(static_cast<int>(or_x));
    const int w = lx1 - lx0 + 1;
    if (w > 6) return -1;

    int ly1 = 0;
    uint64_t bb = 0ULL;
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        const uint32_t row_b = (comp[r + 2] >> lx0) & 0x3Fu;
        out_rows6[r] = row_b;
        if (row_b != 0u) ly1 = r;
        bb |= (static_cast<uint64_t>(row_b) << (r * 8));
    }
    const int h = ly1 + 1;

    const uint32_t ne = ship_tbl.num_entries;
    for (uint32_t i = 0; i < ne; ++i) {
        const GpuShipEntry& e = ship_tbl.entries[i];
        if (e.bb == bb && e.w == static_cast<uint8_t>(w) && e.h == static_cast<uint8_t>(h)) {
            out_x0 = x_base + lx0;
            out_y0 = sy;
            out_w = e.w;
            out_h = e.h;
            return static_cast<int>(i);
        }
    }
    return -1;
}

__device__ __forceinline__ uint32_t eval_rule_word(
    const GpuRulePlan& plan,
    uint32_t (&s_regs)[GpuRulePlan::kMaxGpuRegs][128],
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    switch (plan.tier) {
        case GpuRuleTier::B3S23Fast:
            return eval_b3s23_word(se, s, sw, e, w, ne, n, nw, c);
        case GpuRuleTier::TotalisticBS:
            return eval_totalistic_word(plan.birth_mask, plan.surv_mask,
                                        se, s, sw, e, w, ne, n, nw, c);
        case GpuRuleTier::IntPatch:
            return eval_int_word(plan, se, s, sw, e, w, ne, n, nw, c);
        case GpuRuleTier::Robdd3Lut:
            return eval_ops_word_shmem(plan, s_regs, tid, se, s, sw, e, w, ne, n, nw, c);
        case GpuRuleTier::Lut512Fallback:
        default:
            return eval_lut512_word(plan.lut_words, se, s, sw, e, w, ne, n, nw, c);
    }
}

__device__ __forceinline__ uint2 eval_rule_row64(
    const GpuRulePlan& plan,
    uint32_t (&s_regs)[GpuRulePlan::kMaxGpuRegs][128],
    uint32_t tid,
    uint2 rn,
    uint2 rc,
    uint2 rs) {
    uint2 out;
    out.x = eval_rule_word(
        plan, s_regs, tid,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_rule_word(
        plan, s_regs, tid,
        rs.y >> 1, rs.y, __funnelshift_l(rs.x, rs.y, 1),
        rc.y >> 1, __funnelshift_l(rc.x, rc.y, 1),
        rn.y >> 1, rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    return out;
}

__device__ __forceinline__ uint4 eval_rule_row128(
    const GpuRulePlan& plan,
    uint32_t (&s_regs)[GpuRulePlan::kMaxGpuRegs][128],
    uint32_t tid,
    uint4 rn,
    uint4 rc,
    uint4 rs) {
    uint4 out;
    out.x = eval_rule_word(
        plan, s_regs, tid,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_rule_word(
        plan, s_regs, tid,
        __funnelshift_r(rs.y, rs.z, 1), rs.y, __funnelshift_l(rs.x, rs.y, 1),
        __funnelshift_r(rc.y, rc.z, 1), __funnelshift_l(rc.x, rc.y, 1),
        __funnelshift_r(rn.y, rn.z, 1), rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    out.z = eval_rule_word(
        plan, s_regs, tid,
        __funnelshift_r(rs.z, rs.w, 1), rs.z, __funnelshift_l(rs.y, rs.z, 1),
        __funnelshift_r(rc.z, rc.w, 1), __funnelshift_l(rc.y, rc.z, 1),
        __funnelshift_r(rn.z, rn.w, 1), rn.z, __funnelshift_l(rn.y, rn.z, 1),
        rc.z);
    out.w = eval_rule_word(
        plan, s_regs, tid,
        rs.w >> 1, rs.w, __funnelshift_l(rs.z, rs.w, 1),
        rc.w >> 1, __funnelshift_l(rc.z, rc.w, 1),
        rn.w >> 1, rn.w, __funnelshift_l(rn.z, rn.w, 1),
        rc.w);
    return out;
}

// =============================================================================
// Full Multi-Block FIPS 180-4 SHA-256 Hashsoup & SplitMix64 Seed Helpers
// =============================================================================

enum class GpuSoupSymKind : uint8_t {
    C1 = 0,
    D2_xo = 1,
    D2_p1 = 2,
    D2_p2 = 3,
    D2_p1_gO1s0 = 4,
    C2_4 = 5,
    C2_2 = 6,
    C2_1 = 7,
    D4_4_group = 8,
    D4_p2 = 9,
    D4_1_group = 10,
    Fallback = 11
};

struct GpuSoupSymSpec {
    GpuSoupSymKind kind = GpuSoupSymKind::Fallback;
    uint8_t mix_diag = 0;
    uint8_t use_tsegid_vh = 0;
    uint8_t is_c2_2 = 0;
    uint8_t is_10x10 = 0;
};

inline GpuSoupSymSpec parse_gpu_soup_sym(const std::string& sym_in) {
    GpuSoupSymSpec ps{};
    std::string sym = sym_in;
    if (!sym.empty() && sym[0] == 'G') sym[0] = 'C';
    else if (!sym.empty() && sym[0] == 'H') sym[0] = 'D';

    ps.mix_diag = (sym == "D2_xo" || sym == "D2_x" || sym == "D8_4" ||
                   sym == "D8_1" || sym == "D4_x4" || sym == "D4_x1") ? 1 : 0;
    ps.use_tsegid_vh = (sym == "C4_1" || sym == "C4_4" || sym == "D4_x1" || sym == "D4_x4") ? 1 : 0;
    ps.is_c2_2 = (sym == "C2_2") ? 1 : 0;
    ps.is_10x10 = (sym == "10x10") ? 1 : 0;

    if (sym == "C1" || sym == "G1" || sym == "D2_x" || sym == "10x10") {
        ps.kind = GpuSoupSymKind::C1;
    } else if (sym == "D2_xo") {
        ps.kind = GpuSoupSymKind::D2_xo;
    } else if (sym == "D2_+1") {
        ps.kind = GpuSoupSymKind::D2_p1;
    } else if (sym == "D2_+2") {
        ps.kind = GpuSoupSymKind::D2_p2;
    } else if (sym == "D2_+1_gO1s0") {
        ps.kind = GpuSoupSymKind::D2_p1_gO1s0;
    } else if (sym == "C2_4") {
        ps.kind = GpuSoupSymKind::C2_4;
    } else if (sym == "C2_2") {
        ps.kind = GpuSoupSymKind::C2_2;
    } else if (sym == "C2_1") {
        ps.kind = GpuSoupSymKind::C2_1;
    } else if (sym == "D8_4" || sym == "D4_+4" || sym == "D4_x4" || sym == "C4_4") {
        ps.kind = GpuSoupSymKind::D4_4_group;
    } else if (sym == "D4_+2") {
        ps.kind = GpuSoupSymKind::D4_p2;
    } else if (sym == "D8_1" || sym == "D4_+1" || sym == "D4_x1" || sym == "C4_1") {
        ps.kind = GpuSoupSymKind::D4_1_group;
    } else {
        ps.kind = GpuSoupSymKind::Fallback;
    }
    return ps;
}

__device__ __forceinline__ uint64_t splitmix64_device(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t sha_rotr_dev(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static __device__ __noinline__ void sha256_transform_dev(uint32_t state[8], const uint8_t block[64]) {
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
        const uint32_t s0 = sha_rotr_dev(m[i - 15], 7) ^ sha_rotr_dev(m[i - 15], 18) ^ (m[i - 15] >> 3);
        const uint32_t s1 = sha_rotr_dev(m[i - 2], 17) ^ sha_rotr_dev(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = sha_rotr_dev(e, 6) ^ sha_rotr_dev(e, 11) ^ sha_rotr_dev(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + K64[i] + m[i];
        const uint32_t S0 = sha_rotr_dev(a, 2) ^ sha_rotr_dev(a, 13) ^ sha_rotr_dev(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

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

__device__ __forceinline__ void sha256_hashsoup_msg_dev(const uint8_t* prefix,
                                                        uint32_t prefix_len,
                                                        uint64_t soup_idx,
                                                        uint8_t digest[32]) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64];
    uint32_t buflen = 0;
    uint64_t bitlen = 0;

    auto push_byte = [&](uint8_t byte) {
        buf[buflen++] = byte;
        if (buflen == 64u) {
            sha256_transform_dev(state, buf);
            bitlen += 512ULL;
            buflen = 0u;
        }
    };

    for (uint32_t i = 0; i < prefix_len; ++i) {
        push_byte(prefix[i]);
    }

    uint8_t digits[24];
    int ndigits = 0;
    if (soup_idx == 0ULL) {
        digits[ndigits++] = static_cast<uint8_t>('0');
    } else {
        uint64_t v = soup_idx;
        while (v > 0ULL) {
            digits[ndigits++] = static_cast<uint8_t>('0' + (v % 10ULL));
            v /= 10ULL;
        }
    }
    for (int i = ndigits - 1; i >= 0; --i) {
        push_byte(digits[i]);
    }

    const uint64_t total_bits = bitlen + static_cast<uint64_t>(buflen) * 8ULL;
    buf[buflen++] = 0x80u;
    if (buflen > 56u) {
        while (buflen < 64u) buf[buflen++] = 0x00u;
        sha256_transform_dev(state, buf);
        buflen = 0u;
    }
    while (buflen < 56u) buf[buflen++] = 0x00u;

    for (int b = 0; b < 8; ++b) {
        buf[63 - b] = static_cast<uint8_t>((total_bits >> (8 * b)) & 0xFFu);
    }
    sha256_transform_dev(state, buf);

    for (int w = 0; w < 8; ++w) {
        digest[4 * w + 0] = static_cast<uint8_t>((state[w] >> 24) & 0xFFu);
        digest[4 * w + 1] = static_cast<uint8_t>((state[w] >> 16) & 0xFFu);
        digest[4 * w + 2] = static_cast<uint8_t>((state[w] >> 8) & 0xFFu);
        digest[4 * w + 3] = static_cast<uint8_t>(state[w] & 0xFFu);
    }
}

__device__ __forceinline__ void transpose8rS32_dev(const uint8_t* A, int m, int n, uint8_t* B) {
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

__device__ __forceinline__ void transpose16_dev(const uint8_t* A, uint8_t* B) {
    transpose8rS32_dev(A, 2, 2, B);
    transpose8rS32_dev(A + 16, 2, 2, B + 1);
    transpose8rS32_dev(A + 1, 2, 2, B + 16);
    transpose8rS32_dev(A + 17, 2, 2, B + 17);
}

__device__ __forceinline__ uint16_t reverse16_dev(uint16_t x) {
    x = static_cast<uint16_t>(((x & 0xAAAAu) >> 1) | ((x & 0x5555u) << 1));
    x = static_cast<uint16_t>(((x & 0xCCCCu) >> 2) | ((x & 0x3333u) << 2));
    x = static_cast<uint16_t>(((x & 0xF0F0u) >> 4) | ((x & 0x0F0Fu) << 4));
    return static_cast<uint16_t>((x >> 8) | (x << 8));
}

__device__ __forceinline__ void extract_16x16_dev(const uint8_t d[32], uint16_t rows[16]) {
    for (int y = 0; y < 8; ++y) {
        rows[y] = static_cast<uint16_t>(d[2 * y + 1]) |
                  (static_cast<uint16_t>(d[2 * y]) << 8);
        rows[8 + y] = static_cast<uint16_t>(d[2 * y + 17]) |
                      (static_cast<uint16_t>(d[2 * y + 16]) << 8);
    }
}

__device__ __forceinline__ void hashsoup_to_seed_device(const uint8_t* prefix,
                                                        uint32_t prefix_len,
                                                        uint64_t soup_idx,
                                                        GpuSoupSymSpec ps,
                                                        uint32_t out_rows[32],
                                                        int& out_width,
                                                        int& out_height) {
    uint8_t digest[32];
    sha256_hashsoup_msg_dev(prefix, prefix_len, soup_idx, digest);

    uint8_t tsegid[32];
    const bool starts_with_l_ = (prefix_len >= 2u && prefix[0] == 'l' && prefix[1] == '_');
    if (ps.is_c2_2 && !starts_with_l_) {
        for (int i = 0; i < 32; ++i) tsegid[i] = digest[i];
        transpose16_dev(tsegid, digest);
    } else {
        transpose16_dev(digest, tsegid);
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
        for (int i = 0; i < 32; ++i) digest[i] = diggid[i];
    }

    if (ps.is_10x10) {
        for (int i = 0; i < 10; ++i) digest[2 * i + 1] &= 192u;
        for (int i = 20; i < 32; ++i) digest[i] = 0;
    }

    uint16_t bw[16];
    extract_16x16_dev(digest, bw);

    for (int y = 0; y < 32; ++y) out_rows[y] = 0u;

    if (ps.kind == GpuSoupSymKind::C1) {
        out_width = 16;
        out_height = 16;
        for (int y = 0; y < 16; ++y) out_rows[y] = bw[y];
        return;
    }

    uint16_t bw2[16];
    if (ps.use_tsegid_vh) {
        extract_16x16_dev(tsegid, bw2);
    } else {
        for (int y = 0; y < 16; ++y) bw2[y] = bw[y];
    }

    switch (ps.kind) {
        case GpuSoupSymKind::D2_xo: {
            out_width = 16;
            out_height = 16;
            for (int y = 0; y < 16; ++y) out_rows[y] = bw2[15 - y];
            break;
        }
        case GpuSoupSymKind::D2_p1: {
            out_width = 16;
            out_height = 31;
            for (int y = 0; y < 16; ++y) out_rows[y] |= bw2[15 - y];
            for (int y = 0; y < 16; ++y) out_rows[15 + y] |= bw[y];
            break;
        }
        case GpuSoupSymKind::D2_p2: {
            out_width = 16;
            out_height = 32;
            for (int y = 0; y < 16; ++y) out_rows[y] |= bw2[15 - y];
            for (int y = 0; y < 16; ++y) out_rows[16 + y] |= bw[y];
            break;
        }
        case GpuSoupSymKind::D2_p1_gO1s0: {
            out_width = 16;
            out_height = 32;
            for (int y = 0; y < 16; ++y) out_rows[y] |= bw2[15 - y];
            for (int y = 0; y < 15; ++y) out_rows[17 + y] |= bw[y];
            break;
        }
        case GpuSoupSymKind::C2_4: {
            out_width = 32;
            out_height = 32;
            for (int y = 0; y < 16; ++y) out_rows[y] |= (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 16);
            for (int y = 0; y < 16; ++y) out_rows[16 + y] |= static_cast<uint32_t>(bw[y]);
            break;
        }
        case GpuSoupSymKind::C2_2: {
            out_width = 32;
            out_height = 31;
            for (int y = 0; y < 16; ++y) out_rows[y] |= (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 16);
            for (int y = 0; y < 16; ++y) out_rows[15 + y] |= static_cast<uint32_t>(bw[y]);
            break;
        }
        case GpuSoupSymKind::C2_1: {
            out_width = 31;
            out_height = 31;
            for (int y = 0; y < 16; ++y) out_rows[y] |= (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 15);
            for (int y = 0; y < 16; ++y) out_rows[15 + y] |= static_cast<uint32_t>(bw[y]);
            break;
        }
        case GpuSoupSymKind::D4_4_group: {
            out_width = 32;
            out_height = 32;
            for (int y = 0; y < 16; ++y) {
                out_rows[y] = static_cast<uint32_t>(bw2[15 - y]) |
                              (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 16);
                out_rows[16 + y] = static_cast<uint32_t>(bw[y]) |
                                   (static_cast<uint32_t>(reverse16_dev(bw2[y])) << 16);
            }
            break;
        }
        case GpuSoupSymKind::D4_p2: {
            out_width = 32;
            out_height = 31;
            for (int y = 0; y < 16; ++y) {
                out_rows[y] |= static_cast<uint32_t>(bw2[15 - y]) |
                               (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 16);
                out_rows[15 + y] |= static_cast<uint32_t>(bw[y]) |
                                    (static_cast<uint32_t>(reverse16_dev(bw2[y])) << 16);
            }
            break;
        }
        case GpuSoupSymKind::D4_1_group: {
            out_width = 31;
            out_height = 31;
            for (int y = 0; y < 16; ++y) {
                out_rows[y] |= static_cast<uint32_t>(bw2[15 - y]) |
                               (static_cast<uint32_t>(reverse16_dev(bw[15 - y])) << 15);
                out_rows[15 + y] |= static_cast<uint32_t>(bw[y]) |
                                    (static_cast<uint32_t>(reverse16_dev(bw2[y])) << 15);
            }
            break;
        }
        default: {
            out_width = 16;
            out_height = 16;
            for (int y = 0; y < 16; ++y) out_rows[y] = bw[y];
            break;
        }
    }
}

__device__ __forceinline__ void center_seed32_to_64x64(const uint32_t seed_rows[32],
                                                      int width,
                                                      int height,
                                                      uint64_t out_rows64[64]) {
    for (int y = 0; y < 64; ++y) out_rows64[y] = 0ULL;
    const int w = (width < 0) ? 0 : ((width > 32) ? 32 : width);
    const int h = (height < 0) ? 0 : ((height > 32) ? 32 : height);
    const int ox = (64 - w) / 2;
    const int oy = (64 - h) / 2;
    const uint64_t mask = (w == 32) ? 0xFFFFFFFFULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
    for (int y = 0; y < h; ++y) {
        out_rows64[oy + y] = (static_cast<uint64_t>(seed_rows[y]) & mask) << ox;
    }
}

__device__ __forceinline__ void hashsoup_to_64x64_device(const uint8_t* prefix,
                                                         uint32_t prefix_len,
                                                         uint64_t soup_idx,
                                                         GpuSoupSymSpec ps,
                                                         uint64_t out_rows64[64]) {
    uint32_t seed_rows[32];
    int width = 16;
    int height = 16;
    hashsoup_to_seed_device(prefix, prefix_len, soup_idx, ps, seed_rows, width, height);
    center_seed32_to_64x64(seed_rows, width, height, out_rows64);
}

__device__ __forceinline__ void fast_prng_soup_to_64x64_device(uint64_t soup_idx,
                                                               uint64_t seed_hash,
                                                               uint64_t out_rows64[64]) {
    for (int y = 0; y < 64; ++y) out_rows64[y] = 0ULL;
    const uint64_t s = splitmix64_device(soup_idx ^ seed_hash);
    constexpr int ox = (64 - 16) / 2;
    constexpr int oy = (64 - 16) / 2;
    for (int y = 0; y < 16; y += 4) {
        const uint64_t r = splitmix64_device(s + static_cast<uint64_t>(y));
        out_rows64[oy + y + 0] = ((r >> 0) & 0xFFFFULL) << ox;
        out_rows64[oy + y + 1] = ((r >> 16) & 0xFFFFULL) << ox;
        out_rows64[oy + y + 2] = ((r >> 32) & 0xFFFFULL) << ox;
        out_rows64[oy + y + 3] = ((r >> 48) & 0xFFFFULL) << ox;
    }
}

}  // namespace golx::cuda::detail
