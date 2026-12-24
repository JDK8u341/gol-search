#pragma once
#include "golx/engines/soup_engine.hpp"
#include "../cuda/soup_pipeline_topology.hpp"
#include "standalone_cuda_connections.hpp"
#include <cstdlib>

namespace golx::detail {
inline constexpr bool soup_cuda_cli_built =
#if defined(__linux__) && defined(GOLX_HAS_CUDA)
    true;
#else
    false;
#endif

inline bool soup_cli_queue_requested(const SoupConfig& cfg,bool progress,
                                     bool cuda_build=soup_cuda_cli_built) {
    if(!cuda_build || !cfg.use_gpu || cfg.use_baseline_cuda || !cfg.soups ||
       cfg.max_gen<=0 || progress)return false;
    const char* v=std::getenv("GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES");
    return v && v[0]=='1' && !v[1] && !std::getenv("CUDA_DEVICE_MAX_CONNECTIONS")
           && !std::getenv("CUDA_DEVICE_MAX_COPY_CONNECTIONS");
}

// This pure predicate reads host metadata already compiled by the CLI. It
// does not build the timed GPU plan, query CUDA, or touch the environment.
// An IntPatch plan can fall back during checked GPU
// register encoding; require BOTH outcomes to have exactly the same topology.
// A Robdd plan may also fall back; conservatively decline its ambiguous case.
inline bool soup_cli_only_ordinary_streams(const CompiledRule& rule,int max_gen,uint64_t total) {
    using T=cuda::GpuRuleTier;
    using cuda::detail::only_soup_producer_streams;
    if(rule.spec().lut[0] || max_gen<=0 || cuda::detail::soup_has_resident_worker_capability(rule.spec()))return false;
    const auto two_active=[&](T tier){
        return only_soup_producer_streams(tier,max_gen) && total>cuda::detail::requested_soup_batch_size(tier,total);
    };
    switch(rule.tier()) {
        case KernelTier::TotalisticBS: return two_active(T::TotalisticBS);
        case KernelTier::IntPatch: return two_active(T::IntPatch) && two_active(T::Lut512Fallback);
        case KernelTier::B3S23Fast:
        case KernelTier::Robdd3Lut:
        default: return false;
    }
}
using SoupCliQueueScope=StandaloneCudaConnections<cuda::detail::kSoupProducerSlots>;

}  // namespace golx::detail
