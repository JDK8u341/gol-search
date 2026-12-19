#pragma once
// Modified for Gol Desktop. One CLI invocation runs one task.
// Emit machine-readable counters only when the desktop explicitly opts in.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <functional>
#include <string>

namespace desktop {
inline const bool enabled = std::getenv("GOL_DESKTOP_PROGRESS") != nullptr;
inline std::atomic<uint64_t> done{0}, nodes{0};
inline thread_local bool verifying = false;

template<class Rule>
inline void send_rule(const Rule& rule) {
    if (!enabled) return;
    char table[513]{};
    for (int i = 0; i < 512; ++i) table[i] = '0' + rule.lut[i];
    std::fprintf(stderr, "@lut %s\n", table);
    std::fflush(stderr);
}

inline void report(const char* phase, bool force = false) {
    if (!enabled) return;
    using namespace std::chrono;
    static std::atomic<int64_t> next{0};
    static std::mutex output;
    const auto now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    if (!force && now < next.load(std::memory_order_relaxed)) return;
    std::lock_guard lock(output);
    if (!force && now < next.load(std::memory_order_relaxed)) return;
    next.store(now + 80, std::memory_order_relaxed);
    std::fprintf(stderr, "@golx %s %llu %llu\n", phase,
        static_cast<unsigned long long>(done.load()),
        static_cast<unsigned long long>(nodes.load()));
    std::fflush(stderr);
}

inline void advance(const char* phase, uint64_t amount, uint64_t total) {
    if (!enabled) return;
    const auto count = done.fetch_add(amount, std::memory_order_relaxed) + amount;
    report(phase, count == total);
}

inline void visit(uint64_t n) {
    if (!enabled) return;
    const auto count = nodes.fetch_add(n, std::memory_order_relaxed) + n;
    if (n > 1 || count < 64 || count % 64 == 0) report("search");
}

template<class T> inline std::function<std::string(const T&)> serialize;
template<class T> inline void found(const T& record) {
    if (!enabled) return;
    if (serialize<T>) {
        auto json = serialize<T>(record);
        std::fprintf(stderr, "@record %s\n", json.c_str());
        std::fflush(stderr);
    }
    done.fetch_add(1, std::memory_order_relaxed);
    report("search");
}
} // namespace desktop
