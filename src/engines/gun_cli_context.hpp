#pragma once
#include "golx/engines/gun_engine.hpp"
#include <cstdlib>
#include <iostream>

namespace golx::detail {
// Only the standalone Linux CLI may request a process initialization policy.
// This is deliberately not a GunConfig field; embedding the search engine
// must not change CUDA settings of an application's other streams.
inline constexpr bool gun_cuda_cli_built =
#if defined(__linux__) && defined(GOLX_HAS_CUDA)
    true;
#else
    false;
#endif

inline bool gun_cli_queue_requested(const GunConfig& cfg,bool progress,
                                    bool cuda_build=gun_cuda_cli_built) {
    if(!cuda_build || !cfg.use_gpu || cfg.mode!=GunMode::Soup ||
       cfg.max_time_sec!=0.0 || progress)return false;
    const char* opt=std::getenv("GOLX_GUN_CLI_SINGLE_QUEUE");
    return opt && opt[0]=='1' && !opt[1] && !std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
}

// Shared by the real process_batch launch/scheduler below, not a proxy
// based on a rule name, symmetry, seed, batch length or benchmark case.
inline bool supports_parallel_gun_device_paths(const CompiledRule& rule) {
    return rule.tier()==KernelTier::B3S23Fast;
}
inline bool gun_cli_serial_screen(const CompiledRule& rule) {
    // The device overlap scheduler and fixed/wide probe workers in
    // process_batch are enabled only for B3S23Fast. Every other soup rule
    // uses the same exclusive pool stream for screen and exact checkpoint,
    // followed by pure host verification. This includes generic LUTs.
    return !rule.spec().lut[0] && !supports_parallel_gun_device_paths(rule);
}

inline bool configure_gun_cli_queue() {
#if defined(__linux__)
    // Never override an environment choice, including an empty value. Do
    // not start a thread, create a context, touch a device or persist state.
    return std::getenv("CUDA_DEVICE_MAX_CONNECTIONS")==nullptr &&
           ::setenv("CUDA_DEVICE_MAX_CONNECTIONS","1",0)==0;
#else
    return false;
#endif
}

class GunCliQueueScope {
    bool installed;
public:
    explicit GunCliQueueScope(bool selected):installed(selected && configure_gun_cli_queue()) {}
    GunCliQueueScope(const GunCliQueueScope&)=delete;
    GunCliQueueScope& operator=(const GunCliQueueScope&)=delete;
    void restore() noexcept {
#if defined(__linux__)
        if(installed){
            const char* v=std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
            if(v && v[0]=='1' && !v[1])::unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
            installed=false;
        }
#endif
    }
    ~GunCliQueueScope(){restore();}
};

inline void warn_gun_cuda_fallback() {
    std::cerr << "[golx] note: CUDA unavailable, falling back to CPU\n";
}

// Private CLI entry point, at most one call in a process; the public API
// remains exactly the original signature, and never selects this mode.
GunResult run_standalone_serial_queue(const GunConfig&,const RuleSpec&,const CompiledRule&,
                                      bool explicit_gpu);
}  // namespace golx::detail
