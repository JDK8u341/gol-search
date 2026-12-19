#pragma once
// Official machine-readable progress, rule LUT, and record streaming protocol.
// Emit machine-readable counters only when enabled via GOL_DESKTOP_PROGRESS or --progress-stream.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>

namespace desktop {

inline bool init_progress_env() {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, "GOL_DESKTOP_PROGRESS") != 0 || !buf) {
        return false;
    }
    const bool ok = (buf[0] != '\0' && std::string(buf) != "0");
    std::free(buf);
    return ok;
#else
    const char* val = std::getenv("GOL_DESKTOP_PROGRESS");
    return (val != nullptr && val[0] != '\0' && std::string(val) != "0");
#endif
}

inline std::atomic<bool> enabled{init_progress_env()};
inline std::atomic<uint64_t> done{0}, nodes{0};
inline std::atomic<int64_t> next_report_ms{0};
inline thread_local bool verifying = false;

inline std::mutex& output_mutex() {
    static std::mutex m;
    return m;
}

inline void reset() {
    done.store(0, std::memory_order_relaxed);
    nodes.store(0, std::memory_order_relaxed);
    next_report_ms.store(0, std::memory_order_relaxed);
    verifying = false;
}

template <class Rule>
inline void send_rule(const Rule& rule) {
    if (!enabled.load(std::memory_order_relaxed)) return;
    char table[513]{};
    for (int i = 0; i < 512; ++i) table[i] = static_cast<char>('0' + rule.lut[i]);
    std::lock_guard<std::mutex> lock(output_mutex());
    std::fprintf(stderr, "@lut %s\n", table);
    std::fflush(stderr);
}

inline void report(const char* phase, bool force = false) {
    if (!enabled.load(std::memory_order_relaxed)) return;
    using namespace std::chrono;
    const auto now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    if (!force && now < next_report_ms.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lock(output_mutex());
    if (!force && now < next_report_ms.load(std::memory_order_relaxed)) return;
    next_report_ms.store(now + 80, std::memory_order_relaxed);
    std::fprintf(stderr, "@golx %s %llu %llu\n", phase,
                 static_cast<unsigned long long>(done.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(nodes.load(std::memory_order_relaxed)));
    std::fflush(stderr);
}

inline void advance(const char* phase, uint64_t amount, uint64_t total) {
    if (!enabled.load(std::memory_order_relaxed)) return;
    const auto count = done.fetch_add(amount, std::memory_order_relaxed) + amount;
    report(phase, count == total);
}

inline void visit(uint64_t n) {
    if (!enabled.load(std::memory_order_relaxed)) return;
    const auto count = nodes.fetch_add(n, std::memory_order_relaxed) + n;
    if (n > 1 || count < 64 || count % 64 == 0) report("search");
}

template <class T>
inline std::function<std::string(const T&)> serialize;

template <class T>
inline void found(const T& record) {
    if (!enabled.load(std::memory_order_relaxed)) return;
    if (serialize<T>) {
        auto json = serialize<T>(record);
        {
            std::lock_guard<std::mutex> lock(output_mutex());
            std::fprintf(stderr, "@record %s\n", json.c_str());
            std::fflush(stderr);
        }
    }
    done.fetch_add(1, std::memory_order_relaxed);
    report("search");
}

}  // namespace desktop
