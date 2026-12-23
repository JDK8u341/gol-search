#include "golx/progress.hpp"
#include "gun_compact_motion.hpp"
#include "gun_flight.hpp"
#include "gun_adaptive_rows.hpp"
#include "gun_cli_context.hpp"
#include "golx/engines/gun_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <coroutine>
#include <exception>
#include <future>
#include <iterator>
#include <limits>
#include <mutex>
#include <memory>
#include <type_traits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/hashsoup.hpp"
#include "golx/common/rle.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/cuda/gun_cuda.hpp"
#include "gun_checkpoint_negatives.hpp"
#include "../cuda/gun_wide_absence.hpp"
#include "gun_stream_splice.hpp"
#include "golx/cuda/soup_cuda.hpp"

namespace golx {
namespace {

// =============================================================================
// Bit / Hash / Geometry Utilities
// =============================================================================

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t pack_xy64(int64_t x, int64_t y) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(y));
}

inline std::pair<int64_t, int64_t> unpack_xy64(uint64_t k) {
    return {static_cast<int32_t>(static_cast<uint32_t>(k >> 32)),
            static_cast<int32_t>(static_cast<uint32_t>(k & 0xFFFFFFFFULL))};
}

inline std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline uint64_t compute_seed_hash(const std::string& seed) {
    uint64_t sh = 0x123456789abcdef0ULL;
    for (unsigned char ch : seed) {
        sh = splitmix64(sh ^ static_cast<uint64_t>(ch));
    }
    return sh;
}

bool is_gpu_hashsoup_direct_sym(const std::string& sym_in, size_t prefix_len) {
    if (prefix_len > 1024u) return false;
    std::string sym = sym_in;
    if (!sym.empty() && sym[0] == 'G') sym[0] = 'C';
    else if (!sym.empty() && sym[0] == 'H') sym[0] = 'D';
    return (sym == "C1" || sym == "G1" || sym == "D2_x" || sym == "10x10" ||
            sym == "D2_xo" || sym == "D2_+1" || sym == "D2_+2" || sym == "D2_+1_gO1s0" ||
            sym == "C2_4" || sym == "C2_2" || sym == "C2_1" ||
            sym == "D8_4" || sym == "D4_+4" || sym == "D4_x4" || sym == "C4_4" ||
            sym == "D4_+2" ||
            sym == "D8_1" || sym == "D4_+1" || sym == "D4_x1" || sym == "C4_1");
}

uint64_t gun_prng_row_host(uint64_t soup_idx,
                           uint64_t seed_hash,
                           int width,
                           int height,
                           int density_pct,
                           int grid_y) {
    const int ox = (64 - width) / 2;
    const int oy = (64 - height) / 2;
    if (grid_y < oy || grid_y >= oy + height) return 0ULL;
    const int ry = grid_y - oy;

    if (width == 16 && height == 16 && density_pct == 50) {
        const uint64_t s = splitmix64(soup_idx ^ seed_hash);
        const uint64_t r = splitmix64(s + static_cast<uint64_t>(ry & ~3));
        const int shift = (ry & 3) * 16;
        return ((r >> shift) & 0xFFFFULL) << ox;
    }

    const uint64_t row_seed = splitmix64(soup_idx ^ seed_hash) + static_cast<uint64_t>(ry) * 16ULL;
    const uint32_t thresh = static_cast<uint32_t>(density_pct) * 65536u;
    uint64_t row_bits = 0ULL;
    for (int x = 0; x < width; x += 4) {
        const uint64_t rnd = splitmix64(row_seed + static_cast<uint64_t>(x >> 2));
        const int lim = (x + 4 <= width) ? 4 : (width - x);
        for (int k = 0; k < lim; ++k) {
            const uint32_t v = static_cast<uint32_t>((rnd >> (16 * k)) & 0xFFFFULL);
            if (v * 100u < thresh) {
                row_bits |= (1ULL << (ox + x + k));
            }
        }
    }
    return row_bits;
}

void generate_prng_64x64(uint64_t soup_idx,
                         uint64_t seed_hash,
                         int width,
                         int height,
                         int density_pct,
                         std::array<uint64_t, 64>& out_rows) {
    out_rows.fill(0ULL);
    const int oy = (64 - height) / 2;
    for (int y = oy; y < oy + height; ++y) {
        out_rows[static_cast<size_t>(y)] =
            gun_prng_row_host(soup_idx, seed_hash, width, height, density_pct, y);
    }
}

void center_seed_to_64x64(const SoupSeed& s, std::array<uint64_t, 64>& out_rows) {
    out_rows.fill(0ULL);
    const int w = std::clamp(s.width, 0, 64);
    const int h = std::clamp(s.height, 0, 32);
    const int ox = (64 - w) / 2;
    const int oy = (64 - h) / 2;
    const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
    for (int y = 0; y < h; ++y) {
        out_rows[static_cast<size_t>(oy + y)] = (s.rows[static_cast<size_t>(y)] & mask) << ox;
    }
}

// =============================================================================
// Mathematical Gun Verifier Helpers (§5.1)
// =============================================================================

struct CellSet {
    std::vector<std::pair<int64_t, int64_t>> sorted_cells;
    std::unordered_set<uint64_t> keys;
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;

    static CellSet from_pattern(const Pattern2D& pat, int64_t ox = 0, int64_t oy = 0) {
        CellSet cs;
        if (pat.cells.empty()) return cs;
        cs.sorted_cells.reserve(pat.cells.size());
        cs.keys.reserve(pat.cells.size() * 2 + 1);
        for (const auto& c : pat.cells) {
            const int64_t x = ox + c.first;
            const int64_t y = oy + c.second;
            const uint64_t pk = pack_xy64(x, y);
            if (cs.keys.insert(pk).second) {
                cs.sorted_cells.emplace_back(x, y);
            }
        }
        std::sort(cs.sorted_cells.begin(), cs.sorted_cells.end(),
                  [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
                  });
        cs.recompute_bbox();
        return cs;
    }

    template<class World> static CellSet from_grid(const World& grid) {
        int64_t gx = 0, gy = 0;
        Pattern2D p = grid.to_pattern(&gx, &gy);
        return from_pattern(p, gx, gy);
    }

    void recompute_bbox() {
        if (sorted_cells.empty()) {
            min_x = min_y = max_x = max_y = 0;
            return;
        }
        min_x = max_x = sorted_cells[0].first;
        min_y = max_y = sorted_cells[0].second;
        for (const auto& c : sorted_cells) {
            min_x = std::min(min_x, c.first);
            max_x = std::max(max_x, c.first);
            min_y = std::min(min_y, c.second);
            max_y = std::max(max_y, c.second);
        }
    }

    bool empty() const { return sorted_cells.empty(); }
    size_t size() const { return sorted_cells.size(); }

    Pattern2D to_norm_pattern() const {
        Pattern2D pat;
        if (sorted_cells.empty()) return pat;
        pat.width = static_cast<int>(max_x - min_x + 1);
        pat.height = static_cast<int>(max_y - min_y + 1);
        pat.cells.reserve(sorted_cells.size());
        for (const auto& c : sorted_cells) {
            pat.cells.emplace_back(static_cast<int>(c.first - min_x),
                                   static_cast<int>(c.second - min_y));
        }
        return pat;
    }
};

std::vector<std::pair<int64_t, int64_t>> build_halo2_minus_core(const CellSet& c0) {
    // Compact cores fit with their two-cell halo in one word. Construct
    // the exact Moore-radius-2 dilation by rows, avoiding 25 hash probes
    // and insertions per cell. Wide or very tall inputs retain the original path.
    const int64_t w = c0.max_x - c0.min_x + 1, h = c0.max_y - c0.min_y + 1;
    if (!c0.empty() && w <= 60 && h <= 1024) {
        std::vector<uint64_t> rows(static_cast<size_t>(h)+4,0);
        for (const auto& [x,y]:c0.sorted_cells) {
            rows[static_cast<size_t>(y-c0.min_y)+2] |= 1ULL << (x-c0.min_x+2);
        }
        std::vector<std::pair<int64_t,int64_t>> out;
        out.reserve(c0.size()*4);
        for(size_t y=0;y<rows.size();++y) {
            uint64_t r=0;
            for(size_t i=y>=2?y-2:0;i<rows.size()&&i<=y+2;++i)r|=rows[i];
            r=(r|(r<<1)|(r>>1)|(r<<2)|(r>>2))&~rows[y];
            while(r){const int bit=std::countr_zero(r);r&=r-1;
                out.emplace_back(c0.min_x+bit-2,c0.min_y+static_cast<int64_t>(y)-2);}
        }
        return out;
    }
    std::unordered_set<uint64_t> halo;
    halo.reserve(c0.size() * 25 + 1);
    for (const auto& [cx, cy] : c0.sorted_cells) {
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                const uint64_t pk = pack_xy64(cx + dx, cy + dy);
                if (c0.keys.find(pk) == c0.keys.end()) {
                    halo.insert(pk);
                }
            }
        }
    }
    std::vector<std::pair<int64_t, int64_t>> out;
    out.reserve(halo.size());
    for (uint64_t pk : halo) out.push_back(unpack_xy64(pk));
    return out;
}

template<class World> bool check_grid_core_and_halo(const World& grid,
                              const CellSet& c0,
                              const std::vector<std::pair<int64_t, int64_t>>& halo2_only,
                              bool require_nonempty_extra) {
    if (require_nonempty_extra && grid.population() <= c0.size()) return false;
    if (grid.population() < c0.size()) return false;
    for (const auto& [x, y] : c0.sorted_cells) {
        if (!grid.get_cell(x, y)) return false;
    }
    for (const auto& [hx, hy] : halo2_only) {
        if (grid.get_cell(hx, hy)) return false;
    }
    return true;
}

// Reuse fixed core/halo row masks throughout the mathematical verifier.
// The last missing core row is tested first on subsequent generations.
struct PreparedCoreCheck {
    struct Row { int32_t tx,ty; uint32_t y,mask; };
    std::vector<Row> core,halo;
    size_t missing=0,core_size=0;
    static std::vector<Row> pack(const std::vector<std::pair<int64_t,int64_t>>& cells) {
        std::vector<Row> rows;rows.reserve(cells.size());
        for(const auto& [x,y]:cells)
            rows.push_back({static_cast<int32_t>(x>>5),static_cast<int32_t>(y>>5),
                            static_cast<uint32_t>(y)&31u,1u<<(static_cast<uint32_t>(x)&31u)});
        auto less=[](const Row& a,const Row& b){
            if(a.tx!=b.tx)return a.tx<b.tx;
            if(a.ty!=b.ty)return a.ty<b.ty;
            return a.y<b.y;
        };
        std::sort(rows.begin(),rows.end(),less);
        size_t n=0;
        for(const auto r:rows) {
            if(n&&!less(rows[n-1],r))rows[n-1].mask|=r.mask;
            else rows[n++]=r;
        }
        rows.resize(n);
        return rows;
    }
    PreparedCoreCheck(const CellSet& c0,const std::vector<std::pair<int64_t,int64_t>>& halo2)
        :core(pack(c0.sorted_cells)),halo(pack(halo2)),core_size(c0.size()) {}
    bool check(const SparseTileGrid& g) {
        if(g.population()<core_size)return false;
        const auto& tiles=g.tiles();
        const int phase=static_cast<int>(g.generation()&1u);
        const Row& a=core[missing];
        int32_t idx=g.find_tile_index(a.tx,a.ty),tx=a.tx,ty=a.ty;
        if(idx<0 || (tiles[static_cast<uint32_t>(idx)].phase_rows[phase][a.y]&a.mask)!=a.mask)return false;
        for(size_t i=0;i<core.size();++i) {
            const auto& r=core[i];
            if(r.tx!=tx||r.ty!=ty){tx=r.tx;ty=r.ty;idx=g.find_tile_index(tx,ty);}
            if(idx<0 || (tiles[static_cast<uint32_t>(idx)].phase_rows[phase][r.y]&r.mask)!=r.mask){missing=i;return false;}
        }
        for(const auto& r:halo){
            if(r.tx!=tx||r.ty!=ty){tx=r.tx;ty=r.ty;idx=g.find_tile_index(tx,ty);}
            if(idx>=0 && (tiles[static_cast<uint32_t>(idx)].phase_rows[phase][r.y]&r.mask)!=0)return false;
        }
        return true;
    }
    bool check(const detail::AdaptiveGunRows& g) {
        if(!g.packed())return check(g.native());
        if(g.population()<core_size)return false;
        auto has=[&](const Row& a){return (g.row32(a.tx,a.ty,a.y)&a.mask)==a.mask;};
        if(!has(core[missing]))return false;
        for(size_t i=0;i<core.size();++i)if(!has(core[i])){missing=i;return false;}
        for(const auto& a:halo)if(g.row32(a.tx,a.ty,a.y)&a.mask)return false;
        return true;
    }

};

// The inert-bystander test ultimately queries a radius-two neighborhood
// of each *initial* cell. All other changed cells are irrelevant to it.
// Observe exactly the union of these neighborhoods, using row masks rather
// than materializing every generation's complete cell set and hash halo.
struct Radius2Activity {
    using Row=PreparedCoreCheck::Row;
    std::vector<Row> watch;
    std::vector<uint32_t> prev,changed;

    static bool less(const Row& a,const Row& b) {
        if(a.tx!=b.tx)return a.tx<b.tx;
        if(a.ty!=b.ty)return a.ty<b.ty;
        return a.y<b.y;
    }
    detail::AdaptiveActivityRect rectangle;
    Radius2Activity(const Pattern2D& p,const CompiledRule& compiled,int period) {
        if(detail::AdaptiveGunRows::enabled(compiled) && !p.cells.empty() &&
           p.width>0 && p.width<=60 && p.height>0 && p.height<=132) {
            detail::AdaptiveGunRows g(&compiled);g.load_pattern(p);
            if(rectangle.prepare(g,p,period))return;
        }
        const auto base=CellSet::from_pattern(p);
        auto halo=build_halo2_minus_core(base);
        halo.insert(halo.end(),base.sorted_cells.begin(),base.sorted_cells.end());
        watch=PreparedCoreCheck::pack(halo);
        prev.resize(watch.size(),0);
        changed.resize(watch.size(),0);
        SparseTileGrid g(&compiled);
        g.load_pattern(p,0,0);
        auto capture=[&](bool initial){
            const auto& tiles=g.tiles();
            const int phase=static_cast<int>(g.generation()&1u);
            int32_t tx=0,ty=0,idx=-1;
            bool first=true;
            for(size_t i=0;i<watch.size();++i) {
                const auto& r=watch[i];
                if(first||tx!=r.tx||ty!=r.ty){tx=r.tx;ty=r.ty;idx=g.find_tile_index(tx,ty);first=false;}
                uint32_t now=idx<0?0u:(tiles[static_cast<uint32_t>(idx)].phase_rows[phase][r.y]&r.mask);
                if(!initial)changed[i]|=now^prev[i];
                prev[i]=now;
            }
        };
        capture(true);
        for(int t=1;t<=period;++t){g.step(1);capture(false);}
    }
    bool touches(int64_t x,int64_t y) const {
        if(!rectangle.delta.empty())return rectangle.touches(x,y);
        const int64_t xmin=x-2,xmax=x+2;
        const int32_t first_tx=static_cast<int32_t>(xmin>>5),last_tx=static_cast<int32_t>(xmax>>5);
        for(int dy=-2;dy<=2;++dy){
            const int64_t yy=y+dy;
            const auto ty=static_cast<int32_t>(yy>>5);
            const auto ry=static_cast<uint32_t>(yy)&31u;
            for(int64_t tx=first_tx;tx<=last_tx;++tx) {
                const Row key{static_cast<int32_t>(tx),ty,ry,0};
                auto it=std::lower_bound(watch.begin(),watch.end(),key,less);
                if(it==watch.end()||less(key,*it))continue;
                const unsigned lo=tx==first_tx?(static_cast<uint32_t>(xmin)&31u):0u;
                const unsigned hi=tx==last_tx?(static_cast<uint32_t>(xmax)&31u):31u;
                const uint32_t mask=(0xffffffffu<<lo)&(0xffffffffu>>(31u-hi));
                if(changed[static_cast<size_t>(it-watch.begin())]&mask)return true;
            }
        }
        return false;
    }
};

struct PureShipInfo {
    bool valid = false;
    int period = 0;
    int64_t dx = 0;
    int64_t dy = 0;
    int64_t env_min_x = 0;
    int64_t env_min_y = 0;
    int64_t env_max_x = 0;
    int64_t env_max_y = 0;
};

// Strictly verifies that `comp` is a pure periodic spaceship (no transient prefix!)
// with minimal period p <= max_ship_period and (dx, dy) != (0, 0).
PureShipInfo detect_pure_spaceship(const Pattern2D& comp,
                                   int64_t origin_x,
                                   int64_t origin_y,
                                   const CompiledRule& compiled,
                                   int max_ship_period = 1024) {
    PureShipInfo info;
    if (comp.cells.empty()) return info;

    SparseTileGrid grid(&compiled);
    grid.load_pattern(comp, origin_x, origin_y);

    // Both callers pass distinct, normalized Moore components. With
    // equal populations, testing membership proves exact equality without
    // materializing or sorting a second copy of a moving pattern.
    int64_t ex0 = origin_x, ey0 = origin_y;
    int64_t ex1 = origin_x + comp.width - 1, ey1 = origin_y + comp.height - 1;
    const int limit = std::max(1, max_ship_period);
    for (int t = 1; t <= limit; ++t) {
        grid.step();
        int64_t cx0, cy0, cx1, cy1;
        if (!grid.bounding_box(cx0, cy0, cx1, cy1)) return info;
        if (grid.population() == comp.cells.size() &&
            cx1 - cx0 + 1 == comp.width && cy1 - cy0 + 1 == comp.height &&
            std::all_of(comp.cells.begin(), comp.cells.end(), [&](const auto& c) {
                return grid.get_cell(cx0 + c.first, cy0 + c.second);
            })) {
            const int64_t dx = cx0 - origin_x;
            const int64_t dy = cy0 - origin_y;
            if (dx == 0 && dy == 0) return info;
            info.valid = true;
            info.period = t;
            info.dx = dx;
            info.dy = dy;
            info.env_min_x = ex0;
            info.env_min_y = ey0;
            info.env_max_x = ex1;
            info.env_max_y = ey1;
            return info;
        }
        ex0 = std::min(ex0, cx0);
        ey0 = std::min(ey0, cy0);
        ex1 = std::max(ex1, cx1);
        ey1 = std::max(ey1, cy1);
    }

    return info;
}

inline bool box_clears_forward(int64_t s_x0, int64_t s_x1, int64_t s_y0, int64_t s_y1,
                               int64_t c_x0, int64_t c_x1, int64_t c_y0, int64_t c_y1,
                               int64_t dx, int64_t dy) {
    return (dx > 0 && s_x0 > c_x1 + 2) ||
           (dx < 0 && s_x1 < c_x0 - 2) ||
           (dy > 0 && s_y0 > c_y1 + 2) ||
           (dy < 0 && s_y1 < c_y0 - 2);
}

std::string build_gun_apgcode(const Pattern2D& core_norm,
                              int gun_period,
                              const RuleSymmetry& sym) {
    std::string w = encode_wechsler(core_norm, sym);
    if (w == "#") {
        return "yl" + std::to_string(gun_period) + "_ov" + std::to_string(core_norm.cells.size());
    }
    return "yl" + std::to_string(gun_period) + "_" + w;
}

template<class World> bool verify_gun_impl(const Pattern2D& pat,
                             const RuleSpec& rule,
                             const CompiledRule& compiled,
                             GunRecord& out_record,
                             int expected_period,
                             int max_period,
                             bool require_k1_bbox_clearance, bool* strict_on_success) {
    if (rule.lut[0] != 0) {
        throw std::invalid_argument("verify_gun_pattern does not support B0 rules (lut[0] == 1)");
    }

    out_record = GunRecord{};
    out_record.type = "gun";
    out_record.rule = rule.canonical_name;
    out_record.verified = false;
    out_record.backend = "cpu";

    if (pat.cells.empty() || expected_period < 0) return false;

    const CellSet c0 = CellSet::from_pattern(pat, 0, 0);
    if (c0.empty()) return false;

    const std::vector<std::pair<int64_t, int64_t>> halo2_only = build_halo2_minus_core(c0);
    PreparedCoreCheck prepared(c0,halo2_only);
    const int search_max_p = (expected_period > 0) ? expected_period : std::max(1, max_period);
    if (search_max_p <= 0) return false;

    std::vector<uint8_t> ok_1(static_cast<size_t>(search_max_p) + 1, 0);
    std::vector<uint8_t> ok_2_init(static_cast<size_t>(search_max_p) + 1, 0);
    std::vector<int> cand_periods;
    // The fixed-period caller has only one candidate. Reuse the exact
    // snapshots from the mandatory minimality/clearance simulation.
    std::array<CellSet, 3> fixed_snapshots;

    World sim2(&compiled);
    if constexpr(std::is_same_v<World,SparseTileGrid>) {
        for(const auto& [x,y]:c0.sorted_cells)sim2.set_cell(x,y,true);
    } else sim2.load_pattern(pat);

    const bool use_splice = expected_period>0 && expected_period<=4096 &&
        []{const char* e=std::getenv("GOLX_GUN_STREAM_SPLICE");return e&&std::string_view(e)=="1";}();
    std::vector<detail::StreamBounds> source_envelope;
    if(use_splice) {
        source_envelope.reserve(size_t((expected_period+1)/2));
        source_envelope.push_back({c0.min_x,c0.min_y,c0.max_x,c0.max_y});
    }
    for (int t = 1; t <= search_max_p; ++t) {
        sim2.step(1);
        if (sim2.population() == 0) return false;
        if(use_splice && !(t&1) && t<expected_period) {
            detail::StreamBounds b;
            if(!sim2.bounding_box(b.x0,b.y0,b.x1,b.y1))return false;
            source_envelope.push_back(b);
        }
        // With a fixed period P, a non-emitting phase cannot be an
        // ok_1 candidate; its ok_2 predicate matters only as the double
        // of an already-qualified earlier phase. Keep the unrestricted
        // verifier unchanged, since it also reads triples of many periods.
        const bool needed = expected_period == 0 || sim2.population() > c0.size() ||
                            ((t & 1) == 0 && ok_1[static_cast<size_t>(t/2)]);
        const bool has_core = needed && prepared.check(sim2);
        if (has_core) {
            ok_2_init[static_cast<size_t>(t)] = 1;
            if (sim2.population() > c0.size()) {
                ok_1[static_cast<size_t>(t)] = 1;
                if (expected_period == 0 || t == expected_period) {
                    cand_periods.push_back(t);
                    if (expected_period > 0) fixed_snapshots[0] = CellSet::from_grid(sim2);
                }
            }
        }
    }

    if (cand_periods.empty()) return false;

    const size_t max_cand_p = static_cast<size_t>(cand_periods.back());
    const size_t need_2t_max = 2u * (max_cand_p - 1u);
    const size_t ok2_size = std::max({static_cast<size_t>(search_max_p), need_2t_max, 3u * max_cand_p}) + 1u;
    std::vector<uint8_t> ok_2(ok2_size, 0);
    std::copy(ok_2_init.begin(), ok_2_init.end(), ok_2.begin());

    int cur_t = search_max_p;
    auto advance_sim2_to = [&](int target_t) -> bool {
        while (cur_t < target_t) {
            sim2.step(1);
            ++cur_t;
            if (sim2.population() == 0) return false;
            const bool needed = expected_period == 0 ||
                static_cast<int64_t>(cur_t) == 2LL * expected_period ||
                static_cast<int64_t>(cur_t) == 3LL * expected_period ||
                ((cur_t & 1) == 0 && cur_t/2 < expected_period && ok_1[static_cast<size_t>(cur_t/2)]);
            if (needed && prepared.check(sim2)) {
                ok_2[static_cast<size_t>(cur_t)] = 1;
                if (expected_period > 0) {
                    if (static_cast<int64_t>(cur_t) == 2LL * expected_period)
                        fixed_snapshots[1] = CellSet::from_grid(sim2);
                    else if (static_cast<int64_t>(cur_t) == 3LL * expected_period)
                        fixed_snapshots[2] = CellSet::from_grid(sim2);
                }
            }
        }
        return true;
    };

    // We need exact snapshots G_{P_g}, G_{2 P_g}, G_{3 P_g}.
    // Since cand_periods are in ascending order, we test each candidate P_g in order!
    for (int Pg : cand_periods) {
        // Enforce exact minimality predicate for all 1 <= t < Pg:
        // MUST NOT hold: ok_1[t] && ok_2[2*t]
        bool minimality_violated = false;
        for (int t = 1; t < Pg; ++t) {
            if (!ok_1[static_cast<size_t>(t)]) continue;
            if (2 * t > cur_t) {
                if (!advance_sim2_to(2 * t)) return false;
            }
            if (ok_2[static_cast<size_t>(2 * t)]) {
                minimality_violated = true;
                break;
            }
        }
        if (minimality_violated) {
            // Once some t < Pg satisfies ok_1[t] && ok_2[2*t], NO Pg' > t can satisfy minimality!
            return false;
        }

        // Advance sim2 up to 3 * Pg to verify k = 1, 2, 3 and capture G_{Pg}, G_{2 Pg}, G_{3 Pg}
        // Notice sim2 might already be past Pg if search_max_p > Pg, so we simulate a clean grid
        // for G_0 -> G_{Pg} -> G_{2 Pg} -> G_{3 Pg} while checking |G_t| > 0!
        bool spliced=false;
        std::array<CellSet,2> detached;
        // Earlier possible primitive periods need their own exact 2*t samples.
        // If there is any such candidate, retain the full native trajectory.
        if(use_splice && cur_t==Pg &&
           std::none_of(ok_1.begin()+1,ok_1.begin()+Pg,[](uint8_t f){return f!=0;})){
            CellSet emission;
            // The filtered source is already sorted; only its bbox and exact
            // normalized coordinates are needed to test the independent orbit.
            for(auto xy:fixed_snapshots[0].sorted_cells)if(!c0.keys.count(pack_xy64(xy.first,xy.second)))
                emission.sorted_cells.push_back(xy);
            emission.recompute_bbox();
            std::array<detail::StreamPhasePosition,2> phase;
            if(detail::splice_stream_periods(compiled,emission.to_norm_pattern(),emission.min_x,emission.min_y,
                                             Pg,source_envelope,phase)) {
                spliced=true;
                for(int k=0;k<2;++k) {
                    detached[k]=CellSet::from_pattern(phase[k].pat,phase[k].x,phase[k].y);
                    auto& whole=fixed_snapshots[k+1];const auto& prior=fixed_snapshots[k];
                    whole.sorted_cells.reserve(prior.size()+detached[k].size());
                    std::set_union(prior.sorted_cells.begin(),prior.sorted_cells.end(),
                                    detached[k].sorted_cells.begin(),detached[k].sorted_cells.end(),
                                    std::back_inserter(whole.sorted_cells),[](auto a,auto b) {
                                        return a.second<b.second || (a.second==b.second && a.first<b.first);
                                    });
                    whole.keys.reserve(2*whole.sorted_cells.size()+1);
                    for(auto[x,y]:whole.sorted_cells)whole.keys.insert(pack_xy64(x,y));
                    whole.recompute_bbox();
                    // C_0 was present at P and is retained by the proved unions.
                    bool clear=true;
                    for(auto[x,y]:halo2_only)if(fixed_snapshots[k+1].keys.count(pack_xy64(x,y))){clear=false;break;}
                    ok_2[size_t(k+2)*Pg]=clear;
                }
            }
        }
        if (!spliced && !advance_sim2_to(3 * Pg)) return false;
        if (!ok_2[static_cast<size_t>(Pg)] ||
            !ok_2[static_cast<size_t>(2 * Pg)] ||
            !ok_2[static_cast<size_t>(3 * Pg)]) {
            continue;
        }

        CellSet g1, g2, g3;
        if (expected_period > 0) {
            g1 = std::move(fixed_snapshots[0]);
            g2 = std::move(fixed_snapshots[1]);
            g3 = std::move(fixed_snapshots[2]);
        } else {
            SparseTileGrid g_exact(&compiled);
            for (const auto& [x, y] : c0.sorted_cells) {
                g_exact.set_cell(x, y, true);
            }
            g_exact.step(Pg);
            g1 = CellSet::from_grid(g_exact);
            g_exact.step(Pg);
            g2 = CellSet::from_grid(g_exact);
            g_exact.step(Pg);
            g3 = CellSet::from_grid(g_exact);
        }

        auto subtract_c0 = [&](const CellSet& g) -> CellSet {
            Pattern2D p;
            for (const auto& xy : g.sorted_cells) {
                if (c0.keys.find(pack_xy64(xy.first, xy.second)) == c0.keys.end()) {
                    p.cells.emplace_back(static_cast<int>(xy.first), static_cast<int>(xy.second));
                }
            }
            return CellSet::from_pattern(p, 0, 0);
        };

        const CellSet s1 = subtract_c0(g1);
        const CellSet s2 = subtract_c0(g2);
        const CellSet s3 = subtract_c0(g3);
        if (s1.empty() || s2.empty() || s3.empty()) continue;

        // Decompose S_1 into Moore-halo (Chebyshev <= 2) components
        Pattern2D s1_pat_abs = s1.to_norm_pattern();
        SparseTileGrid s1_grid(&compiled);
        s1_grid.load_pattern(s1_pat_abs, s1.min_x, s1.min_y);
        std::vector<MooreComponent> comps = extract_moore_components(s1_grid);
        if (comps.empty()) continue;

        std::sort(comps.begin(), comps.end(), [](const MooreComponent& a, const MooreComponent& b) {
            if (a.min_y != b.min_y) return a.min_y < b.min_y;
            return a.min_x < b.min_x;
        });

        struct ShipChecked {
            int period = 0;
            int64_t dx = 0;
            int64_t dy = 0;
            int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
            std::string apgcode;
        };
        std::vector<ShipChecked> ships;
        ships.reserve(comps.size());

        bool all_ships_ok = true;
        bool all_ships_clear_k1 = true;
        for (const auto& comp : comps) {
            PureShipInfo si = detect_pure_spaceship(comp.pattern, comp.min_x, comp.min_y, compiled, 1024);
            if (!si.valid) {
                all_ships_ok = false;
                break;
            }

            // Forward ray clearance against C_0's bounding box
            bool clears_k1 = box_clears_forward(comp.min_x, comp.max_x, comp.min_y, comp.max_y,
                                                c0.min_x, c0.max_x, c0.min_y, c0.max_y,
                                                si.dx, si.dy);
            if (!clears_k1) {
                all_ships_clear_k1 = false;
                if (require_k1_bbox_clearance) {
                    all_ships_ok = false;
                    break;
                }
                // Check k = 3 (F^{2*Pg}(comp)) across all P_s phases so e.g. standard t=0 Gosper gun
                // or L-shaped core passes without any false positives!
                SparseTileGrid fgrid(&compiled);
                fgrid.load_pattern(comp.pattern, comp.min_x, comp.min_y);
                fgrid.step(2 * Pg);
                int64_t fx0 = 0, fy0 = 0, fx1 = 0, fy1 = 0;
                if (!fgrid.bounding_box(fx0, fy0, fx1, fy1)) {
                    all_ships_ok = false;
                    break;
                }
                bool clears_k3 = true;
                for (int ph = 0; ph < si.period; ++ph) {
                    if (ph > 0) {
                        fgrid.step(1);
                        if (!fgrid.bounding_box(fx0, fy0, fx1, fy1)) {
                            clears_k3 = false;
                            break;
                        }
                    }
                    if (!box_clears_forward(fx0, fx1, fy0, fy1,
                                            c0.min_x, c0.max_x, c0.min_y, c0.max_y,
                                            si.dx, si.dy)) {
                        clears_k3 = false;
                        break;
                    }
                }
                if (!clears_k3) {
                    all_ships_ok = false;
                    break;
                }
            }

            ShipChecked sc;
            sc.period = si.period;
            sc.dx = si.dx;
            sc.dy = si.dy;
            sc.min_x = comp.min_x;
            sc.min_y = comp.min_y;
            sc.max_x = comp.max_x;
            sc.max_y = comp.max_y;
            sc.apgcode = encode_apgcode(comp.pattern, compiled, 1024);
            ships.push_back(std::move(sc));
        }
        if (!all_ships_ok) continue;

        // Pairwise multi-ship separation check (for m > 1)
        if (ships.size() > 1) {
            bool pairs_ok = true;
            for (size_t i = 0; i < ships.size() && pairs_ok; ++i) {
                for (size_t j = i + 1; j < ships.size(); ++j) {
                    const int64_t rdx = ships[i].dx * ships[j].period - ships[j].dx * ships[i].period;
                    const int64_t rdy = ships[i].dy * ships[j].period - ships[j].dy * ships[i].period;
                    if (rdx == 0 && rdy == 0) continue;
                    const bool sep =
                        (rdx > 0 && ships[i].min_x > ships[j].max_x + 3) ||
                        (rdx < 0 && ships[i].max_x < ships[j].min_x - 3) ||
                        (rdy > 0 && ships[i].min_y > ships[j].max_y + 3) ||
                        (rdy < 0 && ships[i].max_y < ships[j].min_y - 3);
                    if (!sep) {
                        pairs_ok = false;
                        break;
                    }
                }
            }
            if (!pairs_ok) continue;
        }

        // Stream Additivity & 3-Cycle Exactness:
        // Evolve S_1 alone for Pg and 2*Pg gens
        CellSet f_p1,f_p2;
        if(spliced) {
            f_p1=std::move(detached[0]);f_p2=std::move(detached[1]);
        }else{
            SparseTileGrid stream_grid(&compiled);
            for(const auto& [x,y]:s1.sorted_cells)stream_grid.set_cell(x,y,true);
            stream_grid.step(Pg);f_p1=CellSet::from_grid(stream_grid);
            stream_grid.step(Pg);f_p2=CellSet::from_grid(stream_grid);
        }

        if (f_p1.size() != s1.size() || f_p2.size() != s1.size()) continue;

        // Zero overlap into C_0 or C_0's 2-cell halo
        auto overlaps_c0_halo = [&](const CellSet& cs) -> bool {
            for (const auto& [x, y] : cs.sorted_cells) {
                const uint64_t pk = pack_xy64(x, y);
                if (c0.keys.find(pk) != c0.keys.end()) return true;
            }
            for (const auto& [hx, hy] : halo2_only) {
                if (cs.keys.find(pack_xy64(hx, hy)) != cs.keys.end()) return true;
            }
            return false;
        };
        if (overlaps_c0_halo(f_p1) || overlaps_c0_halo(f_p2)) continue;

        // Check (G_{2*Pg} \ C_0) \ F^{Pg}(S_1) == S_1  (disjoint union S_1 |_| F^{Pg}(S_1) == S_2)
        if (s1.size() + f_p1.size() != s2.size()) continue;
        bool s2_exact = true;
        for (const auto& [x, y] : s1.sorted_cells) {
            const uint64_t pk = pack_xy64(x, y);
            if (f_p1.keys.find(pk) != f_p1.keys.end() || s2.keys.find(pk) == s2.keys.end()) {
                s2_exact = false;
                break;
            }
        }
        if (s2_exact) {
            for (const auto& [x, y] : f_p1.sorted_cells) {
                if (s2.keys.find(pack_xy64(x, y)) == s2.keys.end()) {
                    s2_exact = false;
                    break;
                }
            }
        }
        if (!s2_exact) continue;

        // Check G_{3*Pg} \ C_0 == F^{2*Pg}(S_1) |_| F^{Pg}(S_1) |_| S_1
        if (s1.size() + f_p1.size() + f_p2.size() != s3.size()) continue;
        bool s3_exact = true;
        for (const auto& [x, y] : s1.sorted_cells) {
            const uint64_t pk = pack_xy64(x, y);
            if (f_p2.keys.find(pk) != f_p2.keys.end() || s3.keys.find(pk) == s3.keys.end()) {
                s3_exact = false;
                break;
            }
        }
        if (s3_exact) {
            for (const auto& [x, y] : f_p1.sorted_cells) {
                const uint64_t pk = pack_xy64(x, y);
                if (f_p2.keys.find(pk) != f_p2.keys.end() || s3.keys.find(pk) == s3.keys.end()) {
                    s3_exact = false;
                    break;
                }
            }
        }
        if (s3_exact) {
            for (const auto& [x, y] : f_p2.sorted_cells) {
                if (s3.keys.find(pack_xy64(x, y)) == s3.keys.end()) {
                    s3_exact = false;
                    break;
                }
            }
        }
        if (!s3_exact) continue;

        // All §5.1 mathematical invariants verified! Populate GunRecord.
        const Pattern2D core_norm = c0.to_norm_pattern();
        out_record.type = "gun";
        out_record.rule = rule.canonical_name;
        out_record.apgcode = build_gun_apgcode(core_norm, Pg, rule.sym);
        out_record.rle = to_rle(core_norm, rule.canonical_name);
        out_record.gun_period = Pg;
        out_record.emission_period = Pg;
        out_record.ship_period = ships[0].period;
        out_record.ship_dx = static_cast<int>(ships[0].dx);
        out_record.ship_dy = static_cast<int>(ships[0].dy);
        out_record.ships_per_cycle = static_cast<int>(ships.size());
        out_record.ship_apgcode = ships[0].apgcode;
        out_record.core_pop = static_cast<int>(c0.size());
        out_record.core_width = core_norm.width;
        out_record.core_height = core_norm.height;
        out_record.settle_gen = 0;
        out_record.source_index = 0;
        out_record.verified = true;
        out_record.backend = "cpu";
        if (strict_on_success) *strict_on_success=all_ships_clear_k1;
        return true;
    }

    return false;
}

bool verify_gun_with_options(const Pattern2D& pat,
                             const RuleSpec& rule,
                             const CompiledRule& compiled,
                             GunRecord& out_record,
                             int expected_period,
                             int max_period,
                             bool require_k1_bbox_clearance, bool* strict_on_success=nullptr) {
    if(detail::AdaptiveGunRows::enabled(compiled))
        return verify_gun_impl<detail::AdaptiveGunRows>(pat,rule,compiled,out_record,expected_period,max_period,require_k1_bbox_clearance,strict_on_success);
    return verify_gun_impl<SparseTileGrid>(pat,rule,compiled,out_record,expected_period,max_period,require_k1_bbox_clearance,strict_on_success);
}

// =============================================================================
// CPU Stage A (64x64) + Stage B (128x128) Screening Matching GPU Contract
// =============================================================================

inline bool is_border_64(const uint64_t cur[64], const uint64_t prv[64]) {
    if ((cur[0] | cur[1] | cur[62] | cur[63] | prv[0] | prv[1] | prv[62] | prv[63]) != 0ULL) {
        return true;
    }
    uint64_t col_or = 0ULL;
    for (int y = 2; y < 62; ++y) {
        col_or |= (cur[y] | prv[y]);
    }
    return (col_or & 0xC000000000000003ULL) != 0ULL;
}

void step_128x128_cpu(const CompiledRule& compiled,
                      const std::array<uint64_t, 256>& cur,
                      std::array<uint64_t, 256>& nxt) {
    nxt.fill(0ULL);
    // Grid is 4x4 of 32x32 tiles: row y in 0..127 -> cur[2*y] (cols 0..63), cur[2*y+1] (cols 64..127).
    auto get_tile_row = [&](int tx, int ty, int ry) -> uint32_t {
        if (tx < 0 || tx >= 4 || ty < 0 || ty >= 4) return 0u;
        const int gy = ty * 32 + ry;
        const uint64_t w = cur[static_cast<size_t>(gy) * 2u + static_cast<size_t>(tx >> 1)];
        return static_cast<uint32_t>((tx & 1) ? (w >> 32) : (w & 0xFFFFFFFFULL));
    };

    bool tile_nz[4][4]{};
    for (int ty = 0; ty < 4; ++ty) {
        for (int tx = 0; tx < 4; ++tx) {
            uint32_t any = 0u;
            for (int ry = 0; ry < 32; ++ry) any |= get_tile_row(tx, ty, ry);
            tile_nz[ty][tx] = (any != 0u);
        }
    }

    for (int ty = 0; ty < 4; ++ty) {
        for (int tx = 0; tx < 4; ++tx) {
            bool any_nbr = false;
            for (int dy = -1; dy <= 1 && !any_nbr; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int ny = ty + dy;
                    const int nx = tx + dx;
                    if (nx >= 0 && nx < 4 && ny >= 0 && ny < 4 && tile_nz[ny][nx]) {
                        any_nbr = true;
                        break;
                    }
                }
            }
            if (!any_nbr) continue;

            uint64_t halo[34]{};
            if (ty > 0) {
                const uint32_t nw = (tx > 0) ? get_tile_row(tx - 1, ty - 1, 31) : 0u;
                const uint32_t n = get_tile_row(tx, ty - 1, 31);
                const uint32_t ne = (tx < 3) ? get_tile_row(tx + 1, ty - 1, 31) : 0u;
                halo[0] = (static_cast<uint64_t>(nw >> 31) & 1ULL) |
                          (static_cast<uint64_t>(n) << 1) |
                          (static_cast<uint64_t>(ne & 1u) << 33);
            }
            for (int ry = 0; ry < 32; ++ry) {
                const uint32_t w = (tx > 0) ? get_tile_row(tx - 1, ty, ry) : 0u;
                const uint32_t c = get_tile_row(tx, ty, ry);
                const uint32_t e = (tx < 3) ? get_tile_row(tx + 1, ty, ry) : 0u;
                halo[ry + 1] = (static_cast<uint64_t>(w >> 31) & 1ULL) |
                               (static_cast<uint64_t>(c) << 1) |
                               (static_cast<uint64_t>(e & 1u) << 33);
            }
            if (ty < 3) {
                const uint32_t sw = (tx > 0) ? get_tile_row(tx - 1, ty + 1, 0) : 0u;
                const uint32_t s = get_tile_row(tx, ty + 1, 0);
                const uint32_t se = (tx < 3) ? get_tile_row(tx + 1, ty + 1, 0) : 0u;
                halo[33] = (static_cast<uint64_t>(sw >> 31) & 1ULL) |
                           (static_cast<uint64_t>(s) << 1) |
                           (static_cast<uint64_t>(se & 1u) << 33);
            }

            uint32_t out_rows[32]{};
            compiled.step_tile32x32(halo, out_rows);
            for (int ry = 0; ry < 32; ++ry) {
                if (out_rows[ry] == 0u) continue;
                const int gy = ty * 32 + ry;
                const size_t widx = static_cast<size_t>(gy) * 2u + static_cast<size_t>(tx >> 1);
                if (tx & 1) {
                    nxt[widx] |= (static_cast<uint64_t>(out_rows[ry]) << 32);
                } else {
                    nxt[widx] |= static_cast<uint64_t>(out_rows[ry]);
                }
            }
        }
    }
}

uint8_t screen_single_64x64_cpu(const CompiledRule& compiled,
                                const std::array<uint64_t, 64>& init_rows,
                                int screen_gen) {
    uint64_t cur[64];
    std::memcpy(cur, init_rows.data(), sizeof(cur));

    uint64_t any0 = 0ULL;
    for (int y = 0; y < 64; ++y) any0 |= cur[y];
    if (any0 == 0ULL) return 0u;
    if (screen_gen <= 0) return 1u;

    uint64_t zero_rows[64]{};
    int gen = 0;
    uint64_t prv[64]{};
    uint64_t p2[64]{};
    const auto* fixed = detail::fixed_kernels(compiled.cpu());
    auto step128 = [&](const auto& in, auto& out) {
        if (fixed && compiled.tier() == KernelTier::B3S23Fast) {
            fixed->board128(in.data(), out.data());
        } else if (fixed && compiled.orbit_table()) {
            fixed->orbit128(*compiled.orbit_table(), in.data(), out.data());
        } else {
            step_128x128_cpu(compiled, in, out);
        }
    };

    bool promote_128 = is_border_64(cur, zero_rows);
    if (!promote_128) {
        const int stage_a_cap = (screen_gen < 256) ? (screen_gen & ~1) : 256;
        while (gen < stage_a_cap) {
            std::memcpy(p2, cur, sizeof(cur));
            compiled.step_64x64(p2, prv);
            compiled.step_64x64(prv, cur);
            gen += 2;

            uint64_t any_c = 0ULL;
            for (int y = 0; y < 64; ++y) any_c |= cur[y];
            if (any_c == 0ULL) return 0u;

            if (is_border_64(cur, prv)) {
                promote_128 = true;
                break;
            }

            bool diff = false;
            for (int y = 0; y < 64; ++y) {
                if (cur[y] != p2[y]) {
                    diff = true;
                    break;
                }
            }
            if (!diff) return 0u;
        }

        if (!promote_128 && gen == stage_a_cap && screen_gen <= 256) {
            if (gen < screen_gen) {
                std::memcpy(p2, prv, sizeof(prv));
                std::memcpy(prv, cur, sizeof(cur));
                compiled.step_64x64(prv, cur);
                gen += 1;

                uint64_t any_c = 0ULL;
                for (int y = 0; y < 64; ++y) any_c |= cur[y];
                if (any_c == 0ULL) return 0u;
                if (is_border_64(cur, prv)) return 1u;

                bool eq1 = true, eq2 = (gen >= 2);
                for (int y = 0; y < 64; ++y) {
                    if (cur[y] != prv[y]) eq1 = false;
                    if (eq2 && cur[y] != p2[y]) eq2 = false;
                }
                if (eq1 || eq2) return 0u;
            }
            return 1u;
        }
    }

    // Stage B: 128x128
    std::array<uint64_t, 256> b_cur{};
    std::array<uint64_t, 256> b_p1{};
    std::array<uint64_t, 256> b_p2{};
    for (int y = 0; y < 64; ++y) {
        const uint64_t r = cur[y];
        if (r == 0ULL) continue;
        const size_t gy = static_cast<size_t>(32 + y);
        b_cur[gy * 2u + 0u] = (r & 0xFFFFFFFFULL) << 32;
        b_cur[gy * 2u + 1u] = (r >> 32);
    }

    auto is_border_128 = [](const std::array<uint64_t, 256>& c,
                            const std::array<uint64_t, 256>& p) -> bool {
        if ((c[0] | c[1] | c[2] | c[3] | p[0] | p[1] | p[2] | p[3] |
             c[252] | c[253] | c[254] | c[255] | p[252] | p[253] | p[254] | p[255]) != 0ULL) {
            return true;
        }
        uint64_t lo_or = 0ULL, hi_or = 0ULL;
        for (int y = 2; y < 126; ++y) {
            lo_or |= (c[static_cast<size_t>(y) * 2u] | p[static_cast<size_t>(y) * 2u]);
            hi_or |= (c[static_cast<size_t>(y) * 2u + 1u] | p[static_cast<size_t>(y) * 2u + 1u]);
        }
        return ((lo_or & 3ULL) != 0ULL) || ((hi_or & (3ULL << 62)) != 0ULL);
    };

    while (gen + 2 <= screen_gen) {
        b_p2 = b_cur;
        step128(b_p2, b_p1);
        step128(b_p1, b_cur);
        gen += 2;

        uint64_t any = 0ULL;
        for (uint64_t w : b_cur) any |= w;
        if (any == 0ULL) return 0u;
        if (is_border_128(b_cur, b_p1)) return 2u;
        if (b_cur == b_p2) return 0u;
    }

    if (gen < screen_gen) {
        b_p2 = b_p1;
        b_p1 = b_cur;
        step128(b_p1, b_cur);
        gen += 1;

        uint64_t any = 0ULL;
        for (uint64_t w : b_cur) any |= w;
        if (any == 0ULL) return 0u;
        if (is_border_128(b_cur, b_p1)) return 2u;
        if (b_cur == b_p1 || (gen >= 2 && b_cur == b_p2)) return 0u;
    }

    return 1u;
}

// =============================================================================
// Core Isolation, Phase Selection, and Gun Verification (extract_and_verify_gun)
// =============================================================================

// The separation pass needs only the displacement, not the absolute
// trajectory envelope. Cache by the entire normalised pattern, per rule
// and worker, including the common still-life and oscillator negatives.
struct ShipMotion {
    int64_t dx;
    int64_t dy;
};
using MotionCache = std::unordered_map<uint64_t, ShipMotion>;

// A routine stops only at its own exact necessary-condition probe. Each
// suspended Pattern2D belongs to its coroutine frame; the scheduler either
// supplies a proven negative for that pattern or runs the unchanged verifier.
struct GunProbeContinuation {
    struct promise_type;
    using H=std::coroutine_handle<promise_type>;
    H h;
    explicit GunProbeContinuation(H h) : h(h) {}
    GunProbeContinuation(GunProbeContinuation&& rhs) noexcept : h(std::exchange(rhs.h,{})) {}
    GunProbeContinuation(const GunProbeContinuation&)=delete;
    ~GunProbeContinuation(){if(h)h.destroy();}
    struct promise_type {
        const Pattern2D* query=nullptr;
        bool skip=false,result=false;
        std::exception_ptr exception;
        GunProbeContinuation get_return_object(){return GunProbeContinuation(H::from_promise(*this));}
        std::suspend_always initial_suspend() noexcept{return {};}
        std::suspend_always final_suspend() noexcept{return {};}
        void unhandled_exception(){exception=std::current_exception();}
        void return_value(bool r){result=r;}
        struct Decision {
            promise_type& p;
            bool await_ready() const noexcept{return false;}
            void await_suspend(H) const noexcept{}
            bool await_resume() const noexcept{return p.skip;}
        };
        Decision yield_value(const Pattern2D& c) noexcept {query=&c;skip=false;return {*this};}
    };
    void resume(){h.resume();}
    bool done() const{return h.done();}
    bool result() const{if(h.promise().exception)std::rethrow_exception(h.promise().exception);return h.promise().result;}
};

GunProbeContinuation make_gun_probe(std::array<uint64_t, 64> init_rows,
                            uint64_t source_index,
                            const GunConfig& cfg,
                            const RuleSpec& rule,
                            const CompiledRule& compiled,
                            const char* backend_name,
                            std::chrono::steady_clock::time_point t_start,
                            MotionCache& motions, GunRecord& out_record,
                            const cuda::CudaGunCheckpoint* checkpoint = nullptr) {
    SparseTileGrid sim(&compiled);
    sim.load_64x64(init_rows.data());
    if (sim.population() == 0) co_return false;

    const int min_p = std::max(1, cfg.min_period);
    const int max_p = std::max(min_p, cfg.max_period);
    const int max_gen = std::max(min_p * 3, cfg.max_gen);

    // Checkpoints across [0..max_gen]
    std::vector<int> checkpoints;
    if (cfg.mode == GunMode::Reaction) {
        for (int g : {64, 192, 384, 640, 1024, 1536, 2048, 3072, 4096}) {
            if (g <= max_gen) checkpoints.push_back(g);
        }
    } else {
        for (int g : {256, 512, 768, 1024, 1536, 2048, 3072, 4096}) {
            if (g <= max_gen) checkpoints.push_back(g);
        }
    }
    if (checkpoints.empty() || checkpoints.back() != max_gen) {
        checkpoints.push_back(max_gen);
    }

    const bool use_compact_motion = rule.kind==RuleKind::B3S23 &&
        [] {const char* e=std::getenv("GOLX_GUN_COMPACT_MOTION");return e&&std::string_view(e)=="1";}();
    const bool use_flight = cfg.max_time_sec <= 0 && rule.kind==RuleKind::B3S23 &&
        []{const char* e=std::getenv("GOLX_GUN_FLIGHT");return e&&std::string_view(e)=="1";}();
    const bool use_mixed = use_flight && [] {const char* e=std::getenv("GOLX_GUN_FLIGHT_MIXED");return e&&std::string_view(e)=="1";}();
    detail::FlightPlan flight;
    auto flight_cache=[]() -> detail::FlightCache& {thread_local detail::FlightCache c;return c;};
    auto strip_outward_ships = [&](const SparseTileGrid& grid, Pattern2D& out_core,
                                   int64_t& out_ox, int64_t& out_oy,
                                   bool& had_ships) -> bool {
        had_ships = false;
        std::vector<MooreComponent> comps = extract_moore_components(grid);
        if(use_flight && &grid==&sim)flight.load(comps,flight_cache());
        if (comps.size() < 2) return false;

        struct CompTag {
            MooreComponent mc;
            bool is_ship = false;
            ShipMotion si{};
        };
        std::vector<CompTag> tags;
        tags.reserve(comps.size());
        for (auto& mc : comps) {
            CompTag ct;
            ct.mc = std::move(mc);
            if (ct.mc.pattern.cells.size() <= 32) {
                const auto& pattern = ct.mc.pattern;
                uint64_t key = 0;
                if (pattern.width <= 8 && pattern.height <= 8) {
                    for (const auto& [x, y] : pattern.cells) key |= 1ULL << (8 * y + x);
                }
                const auto it = key ? motions.find(key) : motions.end();
                if (it != motions.end()) {
                    ct.si = it->second;
                } else {
                    const auto* known=(key&&use_flight)?&flight_cache()(key):nullptr;
                    if(known&&known->period) {ct.si={known->dx,known->dy};}
                    else if(!use_compact_motion || !detail::compact_motion(pattern,compiled,32,ct.si.dx,ct.si.dy)) {
                        const auto ship = detect_pure_spaceship(pattern, ct.mc.min_x, ct.mc.min_y, compiled, 32);
                        if (ship.valid) ct.si={ship.dx,ship.dy};
                    }
                    if (key && motions.size() < 4096) motions.emplace(key, ct.si);
                }
                ct.is_ship = ct.si.dx != 0 || ct.si.dy != 0;
            }
            tags.push_back(std::move(ct));
        }

        // Compute bounding box of definitely non-ship (core) components
        bool any_nonship = false;
        int64_t cx0 = std::numeric_limits<int64_t>::max();
        int64_t cy0 = std::numeric_limits<int64_t>::max();
        int64_t cx1 = std::numeric_limits<int64_t>::min();
        int64_t cy1 = std::numeric_limits<int64_t>::min();
        for (const auto& ct : tags) {
            if (!ct.is_ship) {
                any_nonship = true;
                cx0 = std::min(cx0, ct.mc.min_x);
                cy0 = std::min(cy0, ct.mc.min_y);
                cx1 = std::max(cx1, ct.mc.max_x);
                cy1 = std::max(cy1, ct.mc.max_y);
            }
        }
        if (!any_nonship) return false;

        // Keep non-ships + any ship that is NOT clearly moving outward away from core bbox
        std::vector<std::pair<int64_t, int64_t>> kept;
        for (const auto& ct : tags) {
            if (ct.is_ship) {
                // Check if ship clears core bbox at t=0 OR in forward direction (meaning it's escaping!)
                bool outward = box_clears_forward(ct.mc.min_x, ct.mc.max_x, ct.mc.min_y, ct.mc.max_y,
                                                  cx0, cx1, cy0, cy1, ct.si.dx, ct.si.dy);
                if (!outward) {
                    // Also check if forward displacement moves strictly away from core center
                    const int64_t twice_core_cx = cx0 + cx1;
                    const int64_t twice_core_cy = cy0 + cy1;
                    const int64_t twice_ship_cx = ct.mc.min_x + ct.mc.max_x;
                    const int64_t twice_ship_cy = ct.mc.min_y + ct.mc.max_y;
                    const int64_t dot = (twice_ship_cx - twice_core_cx) * ct.si.dx +
                                        (twice_ship_cy - twice_core_cy) * ct.si.dy;
                    const bool disjoint_from_core_box =
                        (ct.mc.max_x < cx0 - 2 || ct.mc.min_x > cx1 + 2 ||
                         ct.mc.max_y < cy0 - 2 || ct.mc.min_y > cy1 + 2);
                    if (dot > 0 && disjoint_from_core_box) outward = true;
                }
                if (outward) {
                    had_ships = true;
                    continue;
                }
            }
            for (const auto& c : ct.mc.pattern.cells) {
                kept.emplace_back(ct.mc.min_x + c.first, ct.mc.min_y + c.second);
            }
        }
        if (kept.empty()) return false;

        int64_t kx0 = kept[0].first, kx1 = kx0, ky0 = kept[0].second, ky1 = ky0;
        for (const auto& [x, y] : kept) {
            kx0 = std::min(kx0, x);
            kx1 = std::max(kx1, x);
            ky0 = std::min(ky0, y);
            ky1 = std::max(ky1, y);
        }
        out_ox = kx0;
        out_oy = ky0;
        out_core = Pattern2D{};
        out_core.width = static_cast<int>(kx1 - kx0 + 1);
        out_core.height = static_cast<int>(ky1 - ky0 + 1);
        out_core.cells.reserve(kept.size());
        for (const auto& [x, y] : kept) {
            out_core.cells.emplace_back(static_cast<int>(x - kx0), static_cast<int>(y - ky0));
        }
        return true;
    };

    // Strip causally disconnected inert bystander components from a verified gun core
    // Fixed period, same rule, identical normalized core: the relaxed
    // proof has executed every strict test except the immediate ray predicate.
    // Record that one predicate alongside the accepted full proof. No cached
    // result is used when phase-zero stripping changed the input set.
    struct PeelProof { GunRecord rec; bool strict=false; };
    const bool reuse_proof=[] { const char* e=std::getenv("GOLX_GUN_PEELED_PROOF");return e && std::string_view(e)=="1"; }();
    auto peel_inert_bystanders = [&](Pattern2D& core_pat, int pg, PeelProof* proof) {
        std::vector<MooreComponent> comps = extract_moore_components(core_pat);
        if (comps.size() <= 1) return;

        const Radius2Activity activity(core_pat,compiled,pg);

        // Keep only components that touch active_halo
        Pattern2D trimmed;
        int minx = std::numeric_limits<int>::max(), miny = std::numeric_limits<int>::max();
        int maxx = std::numeric_limits<int>::min(), maxy = std::numeric_limits<int>::min();
        std::vector<std::pair<int, int>> kept_cells;
        for (const auto& mc : comps) {
            bool touches = false;
            for (const auto& c : mc.pattern.cells) {
                if (activity.touches(mc.min_x + c.first, mc.min_y + c.second)) {
                    touches = true;
                    break;
                }
            }
            if (touches) {
                for (const auto& c : mc.pattern.cells) {
                    const int x = static_cast<int>(mc.min_x) + c.first;
                    const int y = static_cast<int>(mc.min_y) + c.second;
                    kept_cells.emplace_back(x, y);
                    minx = std::min(minx, x);
                    maxx = std::max(maxx, x);
                    miny = std::min(miny, y);
                    maxy = std::max(maxy, y);
                }
            }
        }
        if (kept_cells.empty() || kept_cells.size() == core_pat.cells.size()) return;

        trimmed.width = maxx - minx + 1;
        trimmed.height = maxy - miny + 1;
        trimmed.cells.reserve(kept_cells.size());
        for (const auto& [x, y] : kept_cells) {
            trimmed.cells.emplace_back(x - minx, y - miny);
        }
        GunRecord test_rec;
        if (verify_gun_with_options(trimmed, rule, compiled, test_rec, pg, pg, false,
                                    proof ? &proof->strict : nullptr)) {
            core_pat = std::move(trimmed);
            if(proof) proof->rec=std::move(test_rec);
        }
    };

    // Phase selection: try advancing up to 4*Pg cycles (and 0..Pg-1 intra-cycle phases) so S_1 clears C_0 bbox
    auto try_phase_adjust_and_verify = [&](Pattern2D cand_core, int pg, int settle_g) -> bool {
        PeelProof proof;
        peel_inert_bystanders(cand_core, pg, reuse_proof?&proof:nullptr);

        // First try strict k1 bbox clearance across up to Pg phases (including phase 0)
        SparseTileGrid pgrid(&compiled);
        pgrid.load_pattern(cand_core, 0, 0);

        for (int ph = 0; ph < pg; ++ph) {
            if (ph > 0) pgrid.step(1);
            Pattern2D cur_core;
            int64_t ox = 0, oy = 0;
            bool had_ships = false;
            if (!strip_outward_ships(pgrid, cur_core, ox, oy, had_ships)) {
                cur_core = pgrid.to_pattern();
            }
            GunRecord rec;
            bool known = ph==0 && proof.rec.verified && !had_ships;
            if (known ? proof.strict : verify_gun_with_options(cur_core, rule, compiled, rec, pg, pg, true)) {
                if(known) rec=std::move(proof.rec);
                rec.settle_gen = settle_g + ph;
                rec.source_index = source_index;
                rec.backend = backend_name;
                out_record = std::move(rec);
                return true;
            }
        }

        // Fall back to relaxed k=3 forward-ray clearance (e.g. deep concave L-shaped core)
        for (int cycle = 0; cycle <= 4; ++cycle) {
            SparseTileGrid cgrid(&compiled);
            cgrid.load_pattern(cand_core, 0, 0);
            if (cycle > 0) {
                cgrid.step(cycle * pg);
                Pattern2D stripped;
                int64_t ox = 0, oy = 0;
                bool had_ships = false;
                if (strip_outward_ships(cgrid, stripped, ox, oy, had_ships)) {
                    cand_core = std::move(stripped);
                }
            }
            GunRecord rec;
            const bool known = cycle==0 && proof.rec.verified;
            if (known || verify_gun_with_options(cand_core, rule, compiled, rec, pg, pg, false)) {
                if(known) rec=std::move(proof.rec);
                rec.settle_gen = settle_g + cycle * pg;
                rec.source_index = source_index;
                rec.backend = backend_name;
                out_record = std::move(rec);
                return true;
            }
        }
        return false;
    };

    // A cell that failed containment often rules out many successive phases.
    SparseTileGrid sparse_probe(&compiled);
    std::unique_ptr<detail::AdaptiveGunRows> adaptive_probe;
    if(detail::AdaptiveGunRows::enabled(compiled))adaptive_probe=std::make_unique<detail::AdaptiveGunRows>(&compiled);

    // Gun search checks two cores 16 generations apart. If the first core
    // reaches the second exactly, their simulations share a trajectory.
    // Only skip the second probe when every possible period of the later
    // core fails a necessary condition. A possible hit always goes through
    // the original verifier, in the original order.
    constexpr int delay = 16;
    struct LaterCore {
        const Pattern2D& pattern;
        int64_t dx, dy;
        bool excluded = false;
    };
    auto run_probe = [&](auto& probe,const Pattern2D& core, int settle_gen, LaterCore* later) {
        auto contains = [&](const Pattern2D& pattern, size_t& missing, int64_t dx, int64_t dy) {
            const auto& anchor = pattern.cells[missing];
            if (!probe.get_cell(dx + anchor.first, dy + anchor.second)) return false;
            for (size_t i = 0; i < pattern.cells.size(); ++i) {
                const auto& [x, y] = pattern.cells[i];
                if (!probe.get_cell(dx + x, dy + y)) {
                    missing = i;
                    return false;
                }
            }
            return true;
        };


        probe.clear();
        probe.load_pattern(core);
        const uint64_t core_pop = probe.population();
        if (!core_pop) return false;
        size_t missing = 0, later_missing = 0;
        CellSet base;
        std::vector<std::pair<int64_t, int64_t>> halo;
        unsigned dormant_miss_streak = 0;
        for (int64_t t = 1; t <= max_p || (later && later->excluded && t - delay <= max_p); ++t) {
            probe.step();
            const uint64_t pop = probe.population();
            if (!pop) break;
            if (later) {
                const auto size = later->pattern.cells.size();
                if (t == delay && pop == size) {
                    later->excluded = contains(later->pattern, later_missing, later->dx, later->dy);
                } else if (later->excluded && t - delay >= min_p && pop > size &&
                           contains(later->pattern, later_missing, later->dx, later->dy)) {
                    later->excluded = false;
                }
            }
            if (t > max_p || t < min_p) continue;
            const bool possible = pop > core_pop && contains(core, missing, 0, 0);
            // With no active tiles the two phase bitmaps cannot change.
            // If neither consecutive phase can contain a candidate, no
            // future phase can. A deferred later core is independently
            // probed unless its own trajectory exclusion was completed.
            if (probe.active_tile_count() == 0 && !possible) {
                if (++dormant_miss_streak == 2) {
                    if (later) later->excluded = false;
                    return false;
                }
            } else {
                dormant_miss_streak = 0;
            }
            if (!possible) continue;
            if (base.empty()) {
                base = CellSet::from_pattern(core);
                halo = build_halo2_minus_core(base);
            }
            if (check_grid_core_and_halo(probe, base, halo, true) &&
                try_phase_adjust_and_verify(core, static_cast<int>(t), settle_gen)) return true;
        }
        return false;
    };

    auto probe_core = [&](const Pattern2D& core,int settle_gen,LaterCore* later=nullptr) {
        return adaptive_probe ? run_probe(*adaptive_probe,core,settle_gen,later)
                              : run_probe(sparse_probe,core,settle_gen,later);
    };
    int cur_g = 0;
    const size_t hist_len = static_cast<size_t>(max_p) + 64u;
    std::vector<uint64_t> pop_hist;
    pop_hist.reserve(static_cast<size_t>(max_gen) + 1u);
    pop_hist.push_back(sim.population());

    // Eligible calls have max_p >= first checkpoint and no wall deadline.
    // Thus the original settled-population test (needs max_p+64 samples)
    // cannot have fired yet. B0 rules are rejected, so a nonempty snapshot
    // also proves the trajectory never went through the empty state.
    if (checkpoint && checkpoint->valid) {
        const int first=checkpoints.front();
        if (!checkpoint->population[first]) co_return false;
        sim.clear();
        for (int y=0;y<256;++y) for (int w=0;w<8;++w) {
            for (uint32_t bits=checkpoint->rows[y][w];bits;bits&=bits-1)
                sim.set_cell(32*w+std::countr_zero(bits)-96,y-96,true);
        }
        pop_hist.insert(pop_hist.end(), checkpoint->population+1,checkpoint->population+first+1);
        cur_g=first;
    }

    auto is_pop_settled = [&]() -> bool {
        if (pop_hist.size() < hist_len) return false;
        const size_t n = pop_hist.size();
        const size_t check_w = static_cast<size_t>(max_p) + 32u;
        for (size_t p = 1; p <= 32u; ++p) {
            bool ok = true;
            for (size_t k = 0; k < check_w; ++k) {
                if (pop_hist[n - 1u - k] != pop_hist[n - 1u - k - p]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
        return false;
    };

    auto advance_flight=[&](int end,bool settling) {
        const int span=end-cur_g;
        if(!use_flight || span<=0)return true;
        if(!flight.prove(span)){
            if(!use_mixed){flight.reset();return true;}
            return flight.advance_mixed(sim,span,[&](uint64_t pop){
                pop_hist.push_back(pop);++cur_g;
                return !(settling && (cur_g&63)==0 && cur_g<end && is_pop_settled());
            });
        }
        for(int i=1;i<=span;i++){
            pop_hist.push_back(flight.population(i));++cur_g;
            if(settling && (cur_g&63)==0 && cur_g<end && is_pop_settled())return false;
        }
        flight.store(sim,span);return true;
    };
    for (int cp : checkpoints) {
        if(!advance_flight(cp,true))co_return false;
        while (cur_g < cp) {
            sim.step(1);
            ++cur_g;
            const uint64_t p = sim.population();
            if (p == 0) co_return false;
            pop_hist.push_back(p);
            if ((cur_g & 63) == 0) {
                if (cfg.max_time_sec > 0.0) {
                    const double el = std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - t_start)
                                          .count();
                    if (el >= cfg.max_time_sec) co_return false;
                }
                if (cur_g < cp && is_pop_settled()) {
                    co_return false;
                }
            }
        }

        Pattern2D base_core;
        int64_t ox = 0, oy = 0;
        bool had_ships = false;
        if (!strip_outward_ships(sim, base_core, ox, oy, had_ships) || !had_ships) {
            if (is_pop_settled()) co_return false;
            continue;
        }

        const int first_gen = cur_g;
        const bool has_later = max_gen - cur_g >= delay;
        // Preserve time-limited searches' original checkpoint order.
        const bool defer_probe = has_later && cfg.max_time_sec <= 0.0;
        if (!defer_probe && !(co_yield base_core) && probe_core(base_core, first_gen)) co_return true;

        if (has_later) {
            const int later_g=cur_g+delay;
            advance_flight(later_g,false);
            while(cur_g<later_g) {
                sim.step();
                ++cur_g;
                const uint64_t p = sim.population();
                if (!p) co_return defer_probe && !(co_yield base_core) && probe_core(base_core, first_gen);
                pop_hist.push_back(p);
            }
            Pattern2D base2;
            int64_t ox2 = 0, oy2 = 0;
            bool had_ships2 = false;
            const bool check2 = strip_outward_ships(sim, base2, ox2, oy2, had_ships2) && had_ships2;
            LaterCore later{base2, ox2 - ox, oy2 - oy};
            if (defer_probe && !(co_yield base_core) && probe_core(base_core, first_gen, check2 ? &later : nullptr)) co_return true;
            if (check2 && !later.excluded && !(co_yield base2) && probe_core(base2, cur_g)) co_return true;
        }
        if (is_pop_settled()) co_return false;
    }

    co_return false;
}

// =============================================================================
bool extract_and_verify_gun(const std::array<uint64_t,64>& input,uint64_t index,
                            const GunConfig& cfg,const RuleSpec& rule,const CompiledRule& cr,
                            const char* backend,std::chrono::steady_clock::time_point start,
                            MotionCache& motions,GunRecord& record,
                            const cuda::CudaGunCheckpoint* checkpoint=nullptr) {
    auto task=make_gun_probe(input,index,cfg,rule,cr,backend,start,motions,record,checkpoint);
    while(!task.done()) task.resume();  // No certificate: exact original path.
    return task.result();
}

// Reaction Mode Helpers: Multi-RLE Parsing, Rule-Filtered Catalog, Symmetry
// =============================================================================

std::vector<Pattern2D> parse_multi_rle_patterns(const std::string& text) {
    std::vector<Pattern2D> out;
    std::istringstream iss(text);
    std::string line;
    std::string block;
    bool has_data = false;

    auto push_normalized = [&](const std::string& blk) {
        Pattern2D pat = parse_rle(blk);
        if (pat.cells.empty()) return;
        int minx = pat.cells[0].first, maxx = minx;
        int miny = pat.cells[0].second, maxy = miny;
        for (auto [x, y] : pat.cells) {
            minx = std::min(minx, x);
            maxx = std::max(maxx, x);
            miny = std::min(miny, y);
            maxy = std::max(maxy, y);
        }
        Pattern2D norm;
        norm.width = maxx - minx + 1;
        norm.height = maxy - miny + 1;
        for (auto [x, y] : pat.cells) {
            norm.cells.emplace_back(x - minx, y - miny);
        }
        std::sort(norm.cells.begin(), norm.cells.end());
        norm.cells.erase(std::unique(norm.cells.begin(), norm.cells.end()), norm.cells.end());
        out.push_back(std::move(norm));
    };

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        block += line + "\n";
        std::string t = trim_copy(line);
        if (!t.empty() && t[0] != '#' && t[0] != 'x') {
            has_data = true;
        }
        if (has_data && !t.empty() && t[0] != '#' && t.find('!') != std::string::npos) {
            push_normalized(block);
            block.clear();
            has_data = false;
        }
    }
    if (has_data && !trim_copy(block).empty()) {
        push_normalized(block);
    }
    return out;
}

std::vector<Pattern2D> generate_d8_orientations(const Pattern2D& pat, const RuleSymmetry& sym) {
    std::array<bool, 8> allowed{};
    allowed[0] = true;
    if (sym.is_isotropic) {
        allowed.fill(true);
    } else {
        if (sym.rot90) {
            allowed[1] = true;
            allowed[2] = true;
            allowed[3] = true;
        }
        if (sym.rot180) allowed[2] = true;
        if (sym.flip_h) allowed[4] = true;
        if (sym.flip_v) allowed[5] = true;
        if (sym.flip_diag) allowed[6] = true;
        if (sym.flip_anti) allowed[7] = true;
    }

    std::vector<Pattern2D> res;
    for (int op = 0; op < 8; ++op) {
        if (!allowed[op]) continue;
        std::vector<std::pair<int, int>> pts;
        pts.reserve(pat.cells.size());
        int minx = std::numeric_limits<int>::max(), miny = std::numeric_limits<int>::max();
        int maxx = std::numeric_limits<int>::min(), maxy = std::numeric_limits<int>::min();
        for (auto [x, y] : pat.cells) {
            int nx = x, ny = y;
            switch (op) {
                case 0: nx = x; ny = y; break;
                case 1: nx = -y; ny = x; break;
                case 2: nx = -x; ny = -y; break;
                case 3: nx = y; ny = -x; break;
                case 4: nx = -x; ny = y; break;
                case 5: nx = x; ny = -y; break;
                case 6: nx = y; ny = x; break;
                case 7: nx = -y; ny = -x; break;
            }
            pts.emplace_back(nx, ny);
            minx = std::min(minx, nx);
            maxx = std::max(maxx, nx);
            miny = std::min(miny, ny);
            maxy = std::max(maxy, ny);
        }
        for (auto& p : pts) {
            p.first -= minx;
            p.second -= miny;
        }
        std::sort(pts.begin(), pts.end());
        bool dup = false;
        for (const auto& existing : res) {
            if (existing.cells == pts) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            Pattern2D ori;
            ori.width = maxx - minx + 1;
            ori.height = maxy - miny + 1;
            ori.cells = std::move(pts);
            res.push_back(std::move(ori));
        }
    }
    return res;
}

struct CatalogItem {
    Pattern2D pat;
    int tier = 0;  // 0 = user catalyst or rule-verified still-life, 1 = raw 1..4-cell perturbation
};

std::vector<CatalogItem> build_reaction_catalog(const GunConfig& cfg,
                                                const RuleSpec& rule,
                                                const CompiledRule& compiled) {
    std::vector<Pattern2D> raw;
    std::vector<CatalogItem> catalog;

    auto add_unique_orientations = [&](const Pattern2D& pat, int tier) {
        auto oris = generate_d8_orientations(pat, rule.sym);
        for (auto& o : oris) {
            bool dup = false;
            for (const auto& ex : catalog) {
                if (ex.pat.cells == o.cells) {
                    dup = true;
                    break;
                }
            }
            if (!dup) catalog.push_back(CatalogItem{std::move(o), tier});
        }
    };

    if (!cfg.catalysts_rle.empty()) {
        raw = parse_multi_rle_patterns(cfg.catalysts_rle);
        for (const Pattern2D& p : raw) {
            add_unique_orientations(p, 0);
        }
        return catalog;
    }

    // 1. Standard small still-lifes filtered dynamically by `step(pat, rule) == pat`
    static constexpr const char* kStdStillLifes[] = {
        "2o$2o!",               // block
        "b2o$o2bo$b2o!",        // beehive
        "b2o$o2bo$bobo$2bo!",   // loaf
        "2o$obo$bo!",           // boat
        "bo$obo$bo!",           // tub
        "2o$obo$b2o!",          // ship
        "2o$obo$2bo$2b2o!",     // eater1
        "b2o$o2bo$o2bo$b2o!",   // pond
        "2o$obo$bobo$2bo!",     // long boat
        "bo$obo$bobo$2bo!",     // barge
    };
    for (const char* rle_str : kStdStillLifes) {
        Pattern2D p = parse_rle(rle_str);
        SparseTileGrid chk(&compiled);
        chk.load_pattern(p, 0, 0);
        const uint64_t h0 = chk.canonical_hash();
        const uint64_t pop0 = chk.population();
        chk.step(1);
        if (chk.population() == pop0 && chk.canonical_hash() == h0) {
            Pattern2D p1 = chk.to_pattern();
            if (p1.cells == p.cells) {
                add_unique_orientations(p, 0);
            }
        }
    }

    // 2. Systematic 1..4-cell cluster perturbations (valid across all rules)
    static constexpr const char* kClusters[] = {
        "o!",             // 1-cell
        "2o!",            // 2-cell ortho
        "bo$o!",          // 2-cell diag
        "3o!",            // 3-cell I
        "2o$o!",          // 3-cell L
        "bo$o$bo!",       // 3-cell bent
        "o$bo$2bo!",      // 3-cell diag
        "2o$2o!",         // 4-cell O
        "4o!",            // 4-cell I
        "3o$bo!",         // 4-cell T
        "3o$o!",          // 4-cell L
        "b2o$2o!",        // 4-cell S
    };
    for (const char* rle_str : kClusters) {
        Pattern2D p = parse_rle(rle_str);
        add_unique_orientations(p, 1);
    }

    return catalog;
}

inline void dilate_64x64(const std::array<uint64_t, 64>& src, std::array<uint64_t, 64>& dst) {
    for (int y = 0; y < 64; ++y) {
        uint64_t b = src[static_cast<size_t>(y)];
        if (y > 0) b |= src[static_cast<size_t>(y - 1)];
        if (y + 1 < 64) b |= src[static_cast<size_t>(y + 1)];
        dst[static_cast<size_t>(y)] = (b << 1) | b | (b >> 1);
    }
}

inline bool is_valid_reaction_sym(const std::string& sym) {
    return (sym == "C1" || sym == "D2_+1" || sym == "D2_+2" ||
            sym == "C2_1" || sym == "C2_2" || sym == "C2_4");
}

uint64_t hash_64x64(const std::array<uint64_t, 64>& rows) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int y = 0; y < 64; ++y) {
        if (rows[static_cast<size_t>(y)] != 0ULL) {
            h = splitmix64(h ^ (rows[static_cast<size_t>(y)] + static_cast<uint64_t>(y) * 0x517cc1b727220a95ULL));
        }
    }
    return h;
}

std::vector<std::array<uint64_t, 64>> build_reaction_seeds(const GunConfig& cfg,
                                                           const RuleSpec& rule,
                                                           const CompiledRule& compiled) {
    const std::vector<Pattern2D> inputs = parse_multi_rle_patterns(cfg.input_rle);
    if (inputs.empty()) {
        throw std::invalid_argument("gun --mode reaction input_rle contains no live cells");
    }

    const std::vector<CatalogItem> catalog = build_reaction_catalog(cfg, rule, compiled);
    if (catalog.empty()) return {};

    struct RawCand {
        int tier, t_hit, cat_pop, cat_idx, dy, dx;
        size_t seed_index;
    };
    std::vector<RawCand> raw_cands;
    std::vector<std::array<uint64_t, 64>> unsorted;
    std::unordered_set<uint64_t> seen_hashes;

    // Source coordinates lie in [3,59]. All supported reflections therefore
    // stay in the original allowed [2,61] box, including odd symmetry axes.
    const bool paired = cfg.symmetry != "C1";
    const bool turn = cfg.symmetry.rfind("C2_", 0) == 0;
    const int x_axis = cfg.symmetry == "C2_1" ? 62 : 63;
    const int y_axis = (cfg.symmetry == "D2_+1" || cfg.symmetry == "C2_1" ||
                        cfg.symmetry == "C2_2") ? 62 : 63;

    const int traj_max = std::min(std::max(cfg.screen_gen, 64), 256);

    for (const Pattern2D& inp : inputs) {
        std::array<uint64_t, 64> base{};
        const int ox = (64 - inp.width) / 2;
        const int oy = (64 - inp.height) / 2;
        for (auto [x, y] : inp.cells) {
            const int gx = ox + x;
            const int gy = oy + y;
            if (gx >= 2 && gx < 62 && gy >= 2 && gy < 62) {
                base[static_cast<size_t>(gy)] |= (1ULL << gx);
            }
        }
        uint64_t any_base = 0ULL;
        for (uint64_t r : base) any_base |= r;
        if (any_base == 0ULL) continue;

        std::vector<std::array<uint64_t, 64>> traj(static_cast<size_t>(traj_max) + 1);
        std::vector<std::array<uint64_t, 64>> halo_traj(static_cast<size_t>(traj_max) + 1);
        std::array<uint64_t, 64> halo_union{};

        traj[0] = base;
        dilate_64x64(traj[0], halo_traj[0]);
        for (int y = 0; y < 64; ++y) halo_union[static_cast<size_t>(y)] |= halo_traj[0][static_cast<size_t>(y)];

        int valid_gens = 0;
        for (int t = 0; t < traj_max; ++t) {
            compiled.step_64x64(traj[static_cast<size_t>(t)].data(),
                                       traj[static_cast<size_t>(t + 1)].data());
            if ((traj[static_cast<size_t>(t + 1)][1] | traj[static_cast<size_t>(t + 1)][62]) != 0ULL) break;
            uint64_t col_or = 0ULL;
            for (int y = 2; y < 62; ++y) col_or |= traj[static_cast<size_t>(t + 1)][static_cast<size_t>(y)];
            if (col_or & ((1ULL << 1) | (1ULL << 62))) break;
            dilate_64x64(traj[static_cast<size_t>(t + 1)], halo_traj[static_cast<size_t>(t + 1)]);
            for (int y = 0; y < 64; ++y) {
                halo_union[static_cast<size_t>(y)] |= halo_traj[static_cast<size_t>(t + 1)][static_cast<size_t>(y)];
            }
            valid_gens = t + 1;
        }

        // Also compute dilated halo_union (Chebyshev <= 2 from trajectory)
        std::array<uint64_t, 64> halo2_union{};
        dilate_64x64(halo_union, halo2_union);

        // Earliest t for which a 1-neighbourhood around (x,y) intersects
        // halo_traj[t] *in rows 2..61*. Dilation is symmetric: clip those rows
        // before dilating, then fill each grid entry only on its first visit.
        constexpr uint16_t never = std::numeric_limits<uint16_t>::max();
        std::array<std::array<uint16_t,64>,64> first;
        for (auto& line : first) line.fill(never);
        std::array<uint64_t,64> seen{};
        for (int t = 0; t <= valid_gens; ++t) {
            auto middle = halo_traj[t];
            middle[0] = middle[1] = middle[62] = middle[63] = 0;
            std::array<uint64_t,64> eligible;
            dilate_64x64(middle, eligible);
            for (int y = 0; y < 64; ++y) {
                for (uint64_t bits = eligible[y] & ~seen[y]; bits; bits &= bits - 1) {
                    first[y][std::countr_zero(bits)] = static_cast<uint16_t>(t);
                }
                seen[y] |= eligible[y];
            }
        }

        for (size_t ci = 0; ci < catalog.size(); ++ci) {
            const Pattern2D& cat = catalog[ci].pat;
            const int ctier = catalog[ci].tier;
            const int cpop = static_cast<int>(cat.cells.size());
            const bool is_small_cluster = (ctier == 1);

            const auto& forbidden = is_small_cluster ? base : halo_traj[0];
            const auto& touching = is_small_cluster ? halo2_union : halo_union;
            for (int dy = 3; dy <= 60 - cat.height; ++dy) {
                for (int dx = 3; dx <= 60 - cat.width; ++dx) {
                    bool bad = false, touches_union = false;
                    uint16_t t_hit = never;
                    auto inspect = [&](int x, int y) {
                        const uint64_t bit = uint64_t{1} << x;
                        bad |= (forbidden[y] & bit) != 0;
                        touches_union |= (touching[y] & bit) != 0;
                        t_hit = std::min(t_hit, first[y][x]);
                    };
                    for (auto [cx, cy] : cat.cells) {
                        const int x = dx + cx, y = dy + cy;
                        inspect(x, y);
                        if (paired) inspect(turn ? x_axis - x : x, y_axis - y);
                        if (bad) break;
                    }
                    if (bad || !touches_union || t_hit == never) continue;
                    // Do not materialize a 64-row board for rejected placements.
                    auto comb = base;
                    for (auto [cx, cy] : cat.cells) {
                        const int x = dx + cx, y = dy + cy;
                        comb[y] |= uint64_t{1} << x;
                        if (paired) comb[y_axis-y] |= uint64_t{1} << (turn ? x_axis-x : x);
                    }
                    const uint64_t kh = hash_64x64(comb);
                    if (!seen_hashes.insert(kh).second) continue;

                    raw_cands.push_back({ctier, t_hit, cpop, static_cast<int>(ci), dy, dx, unsorted.size()});
                    unsorted.push_back(comb);
                }
            }
        }
    }

    std::stable_sort(raw_cands.begin(), raw_cands.end(), [](const RawCand& a, const RawCand& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        const int ba = a.t_hit >> 5;
        const int bb = b.t_hit >> 5;
        if (ba != bb) return ba < bb;
        if (a.cat_pop != b.cat_pop) return a.cat_pop < b.cat_pop;
        if (a.t_hit != b.t_hit) return a.t_hit < b.t_hit;
        if (a.cat_idx != b.cat_idx) return a.cat_idx < b.cat_idx;
        if (a.dy != b.dy) return a.dy < b.dy;
        return a.dx < b.dx;
    });

    std::vector<std::array<uint64_t, 64>> seeds;
    seeds.reserve(raw_cands.size());
    for (const auto& rc : raw_cands) seeds.push_back(unsorted[rc.seed_index]);
    return seeds;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

bool verify_gun_pattern(const Pattern2D& pat,
                        const RuleSpec& rule,
                        const CompiledRule& compiled,
                        GunRecord& out_record,
                        int expected_period,
                        int max_period) {
    return verify_gun_with_options(pat, rule, compiled, out_record,
                                   expected_period, max_period, false);
}

static GunResult run_gun_search_impl(const GunConfig& cfg,
                         const RuleSpec& rule,const CompiledRule& compiled,
                         bool standalone_serial,bool warn_if_unavailable) {
    if (rule.lut[0] != 0) {
        throw std::invalid_argument("gun_engine does not support B0 rules (lut[0] == 1)");
    }
    if (cfg.width < 1 || cfg.width > 48 || cfg.height < 1 || cfg.height > 48) {
        throw std::invalid_argument("gun --size width and height must be in [1, 48]");
    }
    if (cfg.density_pct < 1 || cfg.density_pct > 99) {
        throw std::invalid_argument("gun --density must be in [1, 99]");
    }
    if (cfg.mode == GunMode::Reaction) {
        if (trim_copy(cfg.input_rle).empty()) {
            throw std::invalid_argument("gun --mode reaction requires non-empty input_rle");
        }
        if (!is_valid_reaction_sym(cfg.symmetry)) {
            throw std::invalid_argument(
                "gun --mode reaction supports --sym in {C1, D2_+1, D2_+2, C2_1, C2_2, C2_4}");
        }
    }

    desktop::reset();
    const auto t_start = std::chrono::steady_clock::now();
    desktop::report("search", true);

    GunResult result;
    result.rule = rule.canonical_name;
    result.mode = cfg.mode;
    result.backend = "cpu";

    const int nthreads = std::max(1, cfg.threads);
    // The unchanged engine clock above includes installing the queue setting,
    // first cudaGetDeviceCount (driver initialization), primary context
    // creation, allocations, kernels, copies and native verification.
    detail::GunCliQueueScope queue_scope(standalone_serial);
    const bool try_gpu = (cfg.use_gpu && cuda::is_cuda_available());
    if(standalone_serial && warn_if_unavailable && !try_gpu)detail::warn_gun_cuda_fallback();
    cuda::GpuRulePlan gpu_plan{};
    cuda::GpuShipPeelTable gpu_ship_table{};
    if (try_gpu) {
        gpu_plan = cuda::build_gpu_rule_plan(compiled);
        gpu_ship_table = cuda::build_gpu_ship_peel_table(compiled);
    }

    const uint64_t seed_hash = compute_seed_hash(cfg.seed);
    std::string prehash_prefix = cfg.seed;
    if (!prehash_prefix.empty() && prehash_prefix.front() == '@') {
        prehash_prefix.erase(0, 1);
    }
    const bool need_host_fallback =
        cfg.use_hashsoup && !is_gpu_hashsoup_direct_sym(cfg.symmetry, prehash_prefix.size());

    std::vector<GunRecord> all_verified;
    std::unordered_set<std::string> seen_apgcodes;
    bool stopped_early = false;
    // All verify calls that mutate this cache are joined before the next verify;
    // only screening of a different chunk can run concurrently. Never shares
    // state across searches/rules or deadline-/solution-limited jobs.
    detail::GunCheckpointNegatives<> checkpoint_negatives;
    const bool use_checkpoint_negatives = cfg.mode==GunMode::Reaction &&
        cfg.max_time_sec<=0 && cfg.max_solutions==0 && cfg.max_gen>=64 && cfg.max_period>=64 &&
        []{const char* v=std::getenv("GOLX_GUN_REACTION_CP_MEMO");return v&&std::string_view(v)=="1";}();
    bool any_gpu_ran = false;
    bool any_cpu_ran = false;

    auto accept_chunk_records = [&](std::vector<GunRecord>& chunk_recs) {
        std::sort(chunk_recs.begin(), chunk_recs.end(), [](const GunRecord& a, const GunRecord& b) {
            if (a.source_index != b.source_index) return a.source_index < b.source_index;
            return a.apgcode < b.apgcode;
        });
        for (auto& r : chunk_recs) {
            if (cfg.max_solutions > 0 && all_verified.size() >= cfg.max_solutions) {
                stopped_early = true;
                break;
            }
            if (seen_apgcodes.insert(r.apgcode).second) {
                all_verified.push_back(std::move(r));
                desktop::found(all_verified.back());
                if (cfg.max_solutions > 0 && all_verified.size() >= cfg.max_solutions) {
                    stopped_early = true;
                    break;
                }
            }
        }
    };

    auto time_exceeded = [&]() -> bool {
        if (cfg.max_time_sec <= 0.0) return false;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return el >= cfg.max_time_sec;
    };

    // The logical batch remains the boundary for stopping, ordering and
    // publishing records. For long GPU runs, give the CPU the first hits
    // while the caller's CUDA context screens the next part of that batch.
    using Rows = std::array<uint64_t, 64>;
    using Indices = std::vector<uint64_t>;
    auto process_batch = [&](uint64_t base, size_t count, bool can_split,
                             auto screen_gpu, auto load_rows) {
        std::vector<GunRecord> chunk_recs;
        std::vector<MotionCache> motions(static_cast<size_t>(nthreads));
        auto parallel = [&](auto work) {
            std::vector<std::jthread> threads;
            for (int t = 1; t < nthreads; ++t) threads.emplace_back(work, t);
            work(0);
        };
        // The standalone initialization policy interrogates this same actual
        // scheduling gate before selecting a single device work queue.
        const bool parallel_device_paths=detail::supports_parallel_gun_device_paths(compiled);
        const bool use_fixed_batch=try_gpu && cfg.max_time_sec<=0 &&
            !desktop::enabled.load(std::memory_order_relaxed) &&
            parallel_device_paths &&
            [] { const char* e=std::getenv("GOLX_GPU_FIXED_PROBE");return e && std::string_view(e)=="1"; }();
        const bool use_wide=use_fixed_batch && [] {const char* e=std::getenv("GOLX_GPU_FIXED_WIDE");return e&&std::string_view(e)=="1";}();
        const bool use_wide_absence=use_wide && [] {
            const char* v=std::getenv("GOLX_GUN_WIDE_WITNESS");
            return v && std::string_view(v)=="1";
        }();
        const int fixed_bound=use_wide?248:120;
        const int original_device=use_fixed_batch ? cuda::gun_probe_device() : -1;
        auto verify_original = [&](const Indices& hits, bool gpu,
                          const std::vector<cuda::CudaGunCheckpoint>& state) {
            if (hits.empty()) return;
            if (gpu && use_fixed_batch && hits.size()>=8 && original_device>=0 &&
                cuda::gun_probe_device()==original_device) {
                std::vector<GunRecord> outputs(hits.size());
                std::vector<GunProbeContinuation> tasks;
                tasks.reserve(hits.size());
                Rows seed;
                for(size_t i=0;i<hits.size();++i) {
                    const auto idx=hits[i];
                    tasks.emplace_back(make_gun_probe(load_rows(idx,seed),idx,cfg,rule,compiled,"gpu",
                        t_start,motions[i%size_t(nthreads)],outputs[i],state.empty()?nullptr:&state[i]));
                }
                for(;;) {
                    // Fixed ownership of each MotionCache across every wave.
                    parallel([&](int tid) {
                        for(size_t i=size_t(tid);i<tasks.size();i+=size_t(nthreads)) {
                            auto& task=tasks[i];
                            if(!task.done())task.resume();
                            while(!task.done()) {
                                const auto* c=task.h.promise().query;
                                if(c && c->width>0 && c->height>0 && c->width<=fixed_bound && c->height<=fixed_bound) break;
                                task.resume();
                            }
                        }
                    });
                    std::vector<cuda::CudaFixedGunCore> cores;
                    std::vector<size_t> idxs,wide_idxs;
                    bool pending=false;
                    auto pack=[](const Pattern2D& c,auto& bits,int side) {
                        const int ox=(side-c.width)/2,oy=(side-c.height)/2;
                        for(auto[x,y]:c.cells) {
                            if(x<0||x>=c.width||y<0||y>=c.height)return false;
                            const int xx=x+ox;bits.rows[y+oy][xx/32]|=1u<<(xx%32);
                        }
                        return true;
                    };
                    for(size_t i=0;i<tasks.size();++i) {
                        auto& task=tasks[i];if(task.done())continue;
                        pending=true;const auto& c=*task.h.promise().query;
                        if(c.width>120||c.height>120){if(use_wide)wide_idxs.push_back(i);continue;}
                        if(pack(c,cores.emplace_back(),128))idxs.push_back(i);else cores.pop_back();
                    }
                    if(!pending)break;
                    const int lo=std::max(1,cfg.min_period),hi=std::max(lo,cfg.max_period);
                    std::vector<uint8_t> cert;
                    if(cores.size()>=8 && cuda::possible_gun_core_cuda(gpu_plan,cores,lo,hi,cert) &&
                       cert.size()==idxs.size()) {
                        for(size_t i=0;i<cert.size();++i) {
                            tasks[idxs[i]].h.promise().skip=(cert[i]==0);
                            if(use_wide && cert[i]==2)wide_idxs.push_back(idxs[i]);
                        }
                    }
                    if(use_wide && wide_idxs.size()>=8) {
                        std::vector<cuda::CudaWideFixedGunCore> wide;std::vector<size_t> valid;
                        for(auto i:wide_idxs) {
                            if(pack(*tasks[i].h.promise().query,wide.emplace_back(),256))valid.push_back(i);else wide.pop_back();
                        }
                        if(!valid.empty()) {
                            if(use_wide_absence) {
                                if(cuda::detail::certified_wide_gun_absence_cuda(gpu_plan,wide,lo,hi,cert) && cert.size()==valid.size())
                                    for(size_t j=0;j<cert.size();++j) tasks[valid[j]].h.promise().skip=cert[j]!=0;
                            } else if(cuda::possible_wide_gun_core_cuda(gpu_plan,wide,lo,hi,cert) && cert.size()==valid.size()) {
                                for(size_t j=0;j<cert.size();++j) tasks[valid[j]].h.promise().skip=cert[j]==0;
                            }
                        }
                    }
                }
                for(size_t i=0;i<tasks.size();++i)if(tasks[i].result())chunk_recs.push_back(std::move(outputs[i]));
                return;
            }

            std::atomic<size_t> next{0};
            std::atomic<bool> stop{false};
            std::vector<std::vector<GunRecord>> records(static_cast<size_t>(nthreads));
            parallel([&](int tid) {
                Rows rows{};
                while (!stop.load(std::memory_order_relaxed)) {
                    const size_t h = next.fetch_add(1, std::memory_order_relaxed);
                    if (h >= hits.size()) break;
                    if (cfg.max_time_sec > 0.0 && (h & 31u) == 0u && time_exceeded()) {
                        stop.store(true, std::memory_order_relaxed);
                        break;
                    }
                    const uint64_t idx = hits[h];
                    GunRecord rec;
                    if (extract_and_verify_gun(load_rows(idx, rows), idx, cfg, rule, compiled,
                                               gpu ? "gpu" : "cpu", t_start, motions[tid], rec, state.empty() ? nullptr : &state[h])) {
                        records[tid].push_back(std::move(rec));
                    }
                }
            });
            for (auto& batch : records) {
                for (auto& record : batch) chunk_recs.push_back(std::move(record));
            }
            if (stop.load(std::memory_order_relaxed)) stopped_early = true;
        };

        auto verify = [&](const Indices& hits,bool gpu,const std::vector<cuda::CudaGunCheckpoint>& cp) {
            if(!use_checkpoint_negatives || !gpu || cp.size()!=hits.size()){
                verify_original(hits,gpu,cp);return;
            }
            auto pop=[&](uint64_t index){
                Rows storage;const auto& in=load_rows(index,storage);uint32_t n=0;
                for(uint64_t v:in)n+=static_cast<uint32_t>(std::popcount(v));
                return n;
            };
            auto run=[&](const Indices& ids,const std::vector<cuda::CudaGunCheckpoint>& states){
                const size_t old=chunk_recs.size();
                verify_original(ids,true,states);
                std::vector<uint64_t> yes;
                for(size_t j=old;j<chunk_recs.size();j++)yes.push_back(chunk_recs[j].source_index);
                return std::pair{!stopped_early,std::move(yes)};
            };
            // The existing reaction path builds its first exact checkpoint at
            // generation 64. Invalid/unsupported states still verify individually.
            detail::verify_checkpoint_groups(hits,cp,64,checkpoint_negatives,pop,run);
        };
        bool gpu = try_gpu;
        size_t screened = 0;
        if (gpu) {
            const bool overlap = can_split && nthreads > 1 && count >= 16384 &&
                cfg.max_time_sec <= 0 && !desktop::enabled.load(std::memory_order_relaxed) &&
                parallel_device_paths;
            // Balance the parts instead of leaving a tiny launch at the
            // end. Larger batches have enough work for three launches.
            const size_t parts = !overlap ? 1 : (count <= 24576 ? 2 : 3);
            const size_t part_size = (count + parts - 1) / parts;
            std::future<void> pending;
            for (size_t offset = 0; offset < count; offset += part_size) {
                const size_t n = std::min(part_size, count - offset);
                Indices hits;
                gpu = screen_gpu(base + offset, n, hits);
                std::vector<cuda::CudaGunCheckpoint> checkpoints;
                const int first = cfg.mode==GunMode::Reaction ? 64 : 256;
                if (gpu && !hits.empty() && cfg.max_time_sec<=0 && cfg.max_gen>=first &&
                    cfg.max_period>=first && !desktop::enabled.load(std::memory_order_relaxed)) {
                    std::vector<Rows> inputs;
                    inputs.reserve(hits.size());
                    Rows tmp;
                    for (auto h : hits) inputs.push_back(load_rows(h,tmp));
                    if (!cuda::exact_gun_checkpoint_cuda(gpu_plan,inputs,first,checkpoints)) checkpoints.clear();
                }
                // At most one CPU task owns the per-worker caches and records.
                if (pending.valid()) pending.get();
                if (!gpu) break;
                screened += hits.size();
                if (offset + n == count) {
                    desktop::visit(count);
                    verify(hits, true, checkpoints);
                } else if (!hits.empty()) {
                    pending = std::async([&, part = std::move(hits), state = std::move(checkpoints)] { verify(part, true, state); });
                }
            }
        }
        if (gpu) {
            any_gpu_ran = true;
        } else {
            // A failed device launch discards all partial results and
            // screens the original batch on the CPU, as in the serial path.
            any_cpu_ran = true;
            chunk_recs.clear();
            std::vector<uint8_t> flags(count);
            std::atomic<size_t> next{0};
            parallel([&](int) {
                Rows rows{};
                for (;;) {
                    const size_t begin = next.fetch_add(64, std::memory_order_relaxed);
                    if (begin >= count) break;
                    const size_t end = std::min(begin + 64, count);
                    for (size_t i = begin; i < end; ++i) {
                        flags[i] = screen_single_64x64_cpu(compiled, load_rows(base + i, rows), cfg.screen_gen);
                    }
                    desktop::visit(end - begin);
                }
            });
            Indices hits;
            for (size_t i = 0; i < count; ++i) {
                if (flags[i]) hits.push_back(base + i);
            }
            screened = hits.size();
            verify(hits, false, {});
        }
        result.candidates_tested += count;
        result.candidates_screened_in += screened;
        accept_chunk_records(chunk_recs);
    };

    if (cfg.mode == GunMode::Soup) {
        const uint64_t total_soups = cfg.soups;
        const uint64_t max_batch = try_gpu ? 49152ULL : 8192ULL;
        uint64_t batch_size = (cfg.max_solutions > 0) ? 2048ULL : max_batch;

        uint64_t start_idx = 0ULL;
        while (start_idx < total_soups && !stopped_early) {
            if (time_exceeded()) {
                stopped_early = true;
                break;
            }
            const uint32_t count = static_cast<uint32_t>(std::min(batch_size, total_soups - start_idx));
            if (batch_size < max_batch) batch_size = std::min<uint64_t>(max_batch, batch_size * 2ULL);

            std::vector<SoupSeed> fallback_seeds;
            if (try_gpu && need_host_fallback) {
                fallback_seeds.resize(count);
                for (uint32_t i = 0; i < count; ++i) {
                    fallback_seeds[i] = hashsoup(cfg.seed + std::to_string(start_idx + i), cfg.symmetry);
                }
            }

            auto screen = [&](uint64_t start, size_t n, Indices& indices) {
                cuda::CudaGunSoupRequest req;
                req.start_idx = start;
                req.count = static_cast<uint32_t>(n);
                req.seed_prefix = cfg.seed;
                req.symmetry = cfg.symmetry;
                req.use_hashsoup = cfg.use_hashsoup;
                req.prng_seed_hash = seed_hash;
                req.width = cfg.width;
                req.height = cfg.height;
                req.density_pct = cfg.density_pct;
                req.screen_gen = cfg.screen_gen;
                req.max_gen = cfg.max_gen;
                req.min_period = cfg.min_period;
                req.max_period = cfg.max_period;
                req.host_seeds_fallback = need_host_fallback ? &fallback_seeds : nullptr;
                req.ship_table = &gpu_ship_table;
                std::vector<cuda::CudaGunCandidateHit> hits;
                if (!cuda::screen_guns_soup_cuda(gpu_plan, req, hits)) return false;
                indices.reserve(hits.size());
                for (const auto& hit : hits) indices.push_back(hit.source_index);
                return true;
            };
            auto load = [&](uint64_t index, Rows& rows) -> const Rows& {
                if (!fallback_seeds.empty()) {
                    center_seed_to_64x64(fallback_seeds[static_cast<size_t>(index - start_idx)], rows);
                } else if (cfg.use_hashsoup) {
                    center_seed_to_64x64(hashsoup(cfg.seed + std::to_string(index), cfg.symmetry), rows);
                } else {
                    generate_prng_64x64(index, seed_hash, cfg.width, cfg.height, cfg.density_pct, rows);
                }
                return rows;
            };
            process_batch(start_idx, count, !need_host_fallback, screen, load);
            start_idx += count;
        }
    } else {
        // GunMode::Reaction
        const auto make_seeds = [&] { return build_reaction_seeds(cfg, rule, compiled); };
        std::vector<std::array<uint64_t, 64>> seeds;
        if (try_gpu && nthreads > 1 && cfg.max_time_sec <= 0.0 &&
            !desktop::enabled.load(std::memory_order_relaxed)) {
            // Both operations remain inside the engine timer. Initialising the
            // required CUDA stream does not depend on generated reaction seeds.
            auto generating = std::async(std::launch::async, make_seeds);
            cuda::prepare_gun_reaction_stream();
            seeds = generating.get();
        } else {
            seeds = make_seeds();
        }
        const size_t total_seeds = seeds.size();
        const size_t max_batch = try_gpu ? 49152u : 8192u;
        size_t batch_size = (cfg.max_solutions > 0) ? 512u : max_batch;

        size_t offset = 0u;
        while (offset < total_seeds && !stopped_early) {
            if (time_exceeded()) {
                stopped_early = true;
                break;
            }
            const size_t count = std::min(batch_size, total_seeds - offset);
            if (batch_size < max_batch) batch_size = std::min<size_t>(max_batch, batch_size * 2u);

            auto screen = [&](uint64_t start, size_t n, Indices& indices) {
                std::vector<uint8_t> flags;
                if (!cuda::screen_guns_reaction_cuda_ptr(
                        gpu_plan, seeds.data() + start, n,
                        cfg.screen_gen, cfg.max_gen, cfg.min_period, cfg.max_period,
                        &gpu_ship_table, flags)) return false;
                for (size_t i = 0; i < n; ++i) {
                    if (flags[i]) indices.push_back(start + i);
                }
                return true;
            };
            auto load = [&](uint64_t index, Rows&) -> const Rows& { return seeds[index]; };
            process_batch(offset, count, true, screen, load);
            offset += count;
        }
    }

    // Final deterministic sort & dedup across all records
    std::sort(all_verified.begin(), all_verified.end(), [](const GunRecord& a, const GunRecord& b) {
        if (a.source_index != b.source_index) return a.source_index < b.source_index;
        return a.apgcode < b.apgcode;
    });
    if (cfg.max_solutions > 0 && all_verified.size() > cfg.max_solutions) {
        all_verified.resize(cfg.max_solutions);
    }

    queue_scope.restore();  // charge cleanup as well
    const auto t_end = std::chrono::steady_clock::now();
    result.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    result.candidates_per_sec = (result.elapsed_sec > 0.0)
                                    ? (static_cast<double>(result.candidates_tested) / result.elapsed_sec)
                                    : 0.0;
    result.exhausted = !stopped_early;
    result.backend = (any_gpu_ran && !any_cpu_ran) ? "gpu" : "cpu";
    result.records = std::move(all_verified);
    desktop::report("search", true);
    return result;
}

GunResult run_gun_search(const GunConfig& cfg,const RuleSpec& rule,const CompiledRule& compiled) {
    return run_gun_search_impl(cfg,rule,compiled,false,false);
}

GunResult detail::run_standalone_serial_queue(const GunConfig& cfg,const RuleSpec& rule,
                                               const CompiledRule& compiled,bool explicit_gpu) {
    return run_gun_search_impl(cfg,rule,compiled,true,explicit_gpu);
}

}  // namespace golx
