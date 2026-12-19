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

#define GOLX_CUDA_CASE16(BASE)                                                     \
    case (BASE) + 0x0: return lop3<(BASE) + 0x0>(a, b, c);                         \
    case (BASE) + 0x1: return lop3<(BASE) + 0x1>(a, b, c);                         \
    case (BASE) + 0x2: return lop3<(BASE) + 0x2>(a, b, c);                         \
    case (BASE) + 0x3: return lop3<(BASE) + 0x3>(a, b, c);                         \
    case (BASE) + 0x4: return lop3<(BASE) + 0x4>(a, b, c);                         \
    case (BASE) + 0x5: return lop3<(BASE) + 0x5>(a, b, c);                         \
    case (BASE) + 0x6: return lop3<(BASE) + 0x6>(a, b, c);                         \
    case (BASE) + 0x7: return lop3<(BASE) + 0x7>(a, b, c);                         \
    case (BASE) + 0x8: return lop3<(BASE) + 0x8>(a, b, c);                         \
    case (BASE) + 0x9: return lop3<(BASE) + 0x9>(a, b, c);                         \
    case (BASE) + 0xA: return lop3<(BASE) + 0xA>(a, b, c);                         \
    case (BASE) + 0xB: return lop3<(BASE) + 0xB>(a, b, c);                         \
    case (BASE) + 0xC: return lop3<(BASE) + 0xC>(a, b, c);                         \
    case (BASE) + 0xD: return lop3<(BASE) + 0xD>(a, b, c);                         \
    case (BASE) + 0xE: return lop3<(BASE) + 0xE>(a, b, c);                         \
    case (BASE) + 0xF: return lop3<(BASE) + 0xF>(a, b, c);

static __device__ __noinline__ uint32_t eval_lop3_switch(uint8_t imm8,
                                                         uint32_t a,
                                                         uint32_t b,
                                                         uint32_t c) {
    switch (imm8) {
        GOLX_CUDA_CASE16(0x00)
        GOLX_CUDA_CASE16(0x10)
        GOLX_CUDA_CASE16(0x20)
        GOLX_CUDA_CASE16(0x30)
        GOLX_CUDA_CASE16(0x40)
        GOLX_CUDA_CASE16(0x50)
        GOLX_CUDA_CASE16(0x60)
        GOLX_CUDA_CASE16(0x70)
        GOLX_CUDA_CASE16(0x80)
        GOLX_CUDA_CASE16(0x90)
        GOLX_CUDA_CASE16(0xA0)
        GOLX_CUDA_CASE16(0xB0)
        GOLX_CUDA_CASE16(0xC0)
        GOLX_CUDA_CASE16(0xD0)
        GOLX_CUDA_CASE16(0xE0)
        GOLX_CUDA_CASE16(0xF0)
    }
    return 0u;
}

#undef GOLX_CUDA_CASE16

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

__device__ __forceinline__ uint32_t eval_ops_word_shmem(
    const GpuRulePlan& plan,
    uint32_t (&s_regs)[GpuRulePlan::kMaxGpuRegs][128],
    uint32_t tid,
    uint32_t se, uint32_t s, uint32_t sw,
    uint32_t e,  uint32_t w,
    uint32_t ne, uint32_t n, uint32_t nw,
    uint32_t c) {
    s_regs[0][tid] = se;
    s_regs[1][tid] = s;
    s_regs[2][tid] = sw;
    s_regs[3][tid] = e;
    s_regs[4][tid] = w;
    s_regs[5][tid] = ne;
    s_regs[6][tid] = n;
    s_regs[7][tid] = nw;
    s_regs[8][tid] = c;

    for (uint16_t i = 0; i < plan.num_ops; ++i) {
        const GpuLut3Op op = plan.ops[i];
        const uint32_t va = s_regs[op.a][tid];
        const uint32_t vb = s_regs[op.b][tid];
        const uint32_t vc = s_regs[op.c][tid];
        s_regs[op.dst][tid] = eval_lop3_switch(op.imm8, va, vb, vc);
    }
    return s_regs[plan.out_reg][tid];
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
        case GpuRuleTier::IntPatch: {
            const uint32_t base = eval_totalistic_word(plan.birth_mask, plan.surv_mask,
                                                       se, s, sw, e, w, ne, n, nw, c);
            const uint32_t patch = eval_ops_word_shmem(plan, s_regs, tid,
                                                       se, s, sw, e, w, ne, n, nw, c);
            return base ^ patch;
        }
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
