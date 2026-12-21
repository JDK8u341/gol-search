#include "golx/common/cpu_features.hpp"

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <cpuid.h>
#endif

namespace golx {
namespace {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
inline void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t& eax, uint32_t& ebx,
                        uint32_t& ecx, uint32_t& edx) {
#if defined(_MSC_VER)
    int info[4]{};
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<uint32_t>(info[0]);
    ebx = static_cast<uint32_t>(info[1]);
    ecx = static_cast<uint32_t>(info[2]);
    edx = static_cast<uint32_t>(info[3]);
#else
    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);
#endif
}

inline uint64_t read_xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}
#endif

CpuFeatures detect_cpu_features_impl() {
    CpuFeatures f{};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    query_cpuid(0, 0, eax, ebx, ecx, edx);
    const uint32_t max_leaf = eax;
    if (max_leaf < 1) {
        return f;
    }

    query_cpuid(1, 0, eax, ebx, ecx, edx);
    const bool has_osxsave = ((ecx >> 27) & 1u) != 0;
    const bool has_avx = ((ecx >> 28) & 1u) != 0;

    bool os_ymm = false;
    bool os_zmm = false;
    if (has_osxsave) {
        const uint64_t xcr0 = read_xcr0();
        os_ymm = (xcr0 & 0x06ull) == 0x06ull;  // XMM (bit 1) + YMM (bit 2)
        os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;  // + opmask (5) + ZMM_Hi256 (6) + Hi16_ZMM (7)
    }

    if (max_leaf >= 7) {
        query_cpuid(7, 0, eax, ebx, ecx, edx);
        f.bmi2 = ((ebx >> 8) & 1u) != 0;
        f.avx2 = has_avx && os_ymm && (((ebx >> 5) & 1u) != 0);
        if (os_zmm) {
            f.avx512f = ((ebx >> 16) & 1u) != 0;
            f.avx512dq = ((ebx >> 17) & 1u) != 0;
            f.avx512bw = ((ebx >> 30) & 1u) != 0;
            f.avx512vl = ((ebx >> 31) & 1u) != 0;
            f.avx512vpopcntdq = ((ecx >> 14) & 1u) != 0;
        }
    }
#endif
    return f;
}

}  // namespace

bool cpu_has_popcnt() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    static const bool available = [] {
        uint32_t eax, ebx, ecx, edx;
        query_cpuid(1, 0, eax, ebx, ecx, edx);
        return (ecx & (1u << 23)) != 0;
    }();
    return available;
#else
    return false;
#endif
}

CpuFeatures detect_cpu_features() {
    static const CpuFeatures cached = detect_cpu_features_impl();
    return cached;
}

}  // namespace golx
