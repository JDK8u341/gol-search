#pragma once
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx::cuda::detail {
// The producer really allocates this many nonblocking streams (one per slot)
// and launches the next batch while transferring/consuming the previous one.
inline constexpr int kSoupProducerSlots=2;
static_assert(kSoupProducerSlots==2,"the existing producer's ping/pong index uses XOR 1");

// Shared with SoupConfig -> GpuSoupBatchConfig so small one-batch runs are
// not described as concurrent. The device further clamps to total, never lifts
// this requested size. Non-CLI callers may provide a different batch size.
inline constexpr uint32_t requested_soup_batch_size(GpuRuleTier tier,uint64_t total) {
    return tier==GpuRuleTier::Robdd3Lut ? 1024u : (total<=32768ULL ? 8192u : 16384u);
}

inline constexpr bool soup_uses_deferred_device_ash(GpuRuleTier tier,int max_gen) {
    return tier==GpuRuleTier::Robdd3Lut || (tier!=GpuRuleTier::B3S23Fast && max_gen<=2048);
}

// A conservative topology proof, not a choice of speeds/inputs. B3's resident
// worker and optional prefix producer can do device work in a host callback.
// Deferred ash owns a separate CUDA stream; its callback can overlap the next
// producer batch. Neither route is permitted to claim just the producer slots.
inline bool soup_has_resident_worker_capability(const RuleSpec& rule) {
    return rule.kind==RuleKind::B3S23;
}
inline constexpr bool only_soup_producer_streams(GpuRuleTier tier,int max_gen) {
    return tier!=GpuRuleTier::B3S23Fast && !soup_uses_deferred_device_ash(tier,max_gen);
}
}  // namespace golx::cuda::detail
