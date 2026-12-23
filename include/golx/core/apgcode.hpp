#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

// Encodes a single phase into canonical Wechsler representation over ONLY
// the orientations permitted by `sym` (full D8 only when sym.is_isotropic).
// Returns "#" if the pattern exceeds apgmera's Wechsler bounds.
std::string encode_wechsler(const Pattern2D& pat, const RuleSymmetry& sym);

// For objects already routed to deferred compact-ash classification. The
// result is identical to the general coordinate-list encoder.
std::string encode_deferred_wechsler(const Pattern2D& pat, const RuleSymmetry& sym);

// Simulates `obj` under `rule` to detect exact period & displacement and
// produces standard Catagolue apgcode (xs/xp/xq/ov_/zz_LINEAR/PATHOLOGICAL).
std::string encode_apgcode(const Pattern2D& obj,
                           const RuleSpec& rule,
                           int max_period = 1048576);

std::string encode_apgcode(const Pattern2D& obj,
                           const CompiledRule& compiled,
                           int max_period = 1048576);

// -----------------------------------------------------------------------------
// FastAshCache: Bounded 2-way set-associative cache keyed by a
// rule-symmetry-canonical 64-bit hash (+ secondary 64-bit verification hash).
// Thread-local friendly with O(1) bounded memory.
// -----------------------------------------------------------------------------
class FastAshCache {
public:
    explicit FastAshCache(size_t num_buckets_pow2 = 32768);

    // Computes canonical 64-bit hash of `pat` over symmetries allowed by `sym`.
    static uint64_t canonical_hash(const Pattern2D& pat, const RuleSymmetry& sym);

    void clear();

    // Pre-populates cache with common still-lifes, oscillators, and ships
    // evaluated under `rule`.
    void preseed(const RuleSpec& rule, const CompiledRule* compiled = nullptr);

    std::optional<std::string_view> find(uint64_t canonical_h) const;
    void insert(uint64_t canonical_h, std::string apgcode);

    // Fast path for soup census: hashes `pat` under `rule.sym`, checks cache
    // (verifying secondary hash + pop), and encodes + caches on miss.
    const std::string& get_or_encode(const Pattern2D& pat,
                                     const RuleSpec& rule,
                                     const CompiledRule* compiled = nullptr,
                                     int max_period = 1048576);

    // Deferred batches already have compact phase boards; only this entry
    // point opts in to the transposed-bitboard short-cycle encoder.
    const std::string& get_or_encode_deferred(const Pattern2D& pat,
                                              const RuleSpec& rule,
                                              const CompiledRule& compiled,
                                              int max_period);

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }

private:
    const std::string& get_or_encode_impl(const Pattern2D& pat, const RuleSpec& rule,
                                          const CompiledRule* compiled, int max_period,
                                          bool deferred_boards);
    struct Entry {
        uint64_t hash1 = 0;
        uint64_t hash2 = 0;
        uint32_t pop = 0;
        uint32_t stamp = 0;
        bool occupied = false;
        std::string apgcode;
    };

    std::vector<Entry> slots_;  // 2 * num_buckets slots (2-way set associative)
    size_t bucket_mask_ = 0;
    uint32_t clock_ = 1;
    size_t hits_ = 0;
    size_t misses_ = 0;
};

}  // namespace golx
