#include "../scripts/small_phase_enumerator.hpp"
#include "../src/engines/soup_phase_atlas.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
void require(bool b) { if (!b) { std::fputs("phase atlas test failed\n", stderr); std::abort(); } }
}

int main() {
    using namespace golx;
    using namespace detail::phase_atlas;
    const auto spec = parse_rule("B3/S2-i34q");
    CompiledRule cr(spec);
    phase_enumeration::Evidence ev;
    const auto truth = phase_enumeration::enumerate(cr, ev);
    require(ev.starts == 1942 && ev.cycles == 28 && truth.size() == 378);
    require(truth.size() == std::size(entries) && supported(spec));
    unsigned checks = 0;
    for (const auto& [shape, code] : truth) {
        auto p = phase_enumeration::pattern(shape);
        for (int t = 0; t < 8; ++t) {
            auto q = p;
            if (t & 4) { std::swap(q.width, q.height); for (auto& c : q.cells) std::swap(c.first, c.second); }
            if (t & 1) for (auto& c : q.cells) c.first = q.width - c.first - 1;
            if (t & 2) for (auto& c : q.cells) c.second = q.height - c.second - 1;
            std::reverse(q.cells.begin(), q.cells.end());
            const int idx = lookup(q);
            require(idx >= 0 && names[idx] == code);
            require(encode_apgcode(q, cr, 1024) == code && encode_apgcode(q, cr, 4096) == code);
            ++checks;
        }
        auto duplicate = p; duplicate.cells.emplace_back(p.cells.front()); require(lookup(duplicate) == -1);
        auto escaped = p; escaped.cells.emplace_back(-1, 0); require(lookup(escaped) == -1);
        auto states = p; states.lh_states.push_back(1); require(lookup(states) == -1);
    }
    for (unsigned i = 0; i < 512; ++i) { auto r = spec; r.lut[i] ^= 1; require(!supported(r)); }
    auto other = spec; other.sym.flip_anti = !other.sym.flip_anti; require(!supported(other));
    auto wrong_kind = spec; wrong_kind.kind = RuleKind::GeneralMAP; require(!supported(wrong_kind));
    require(!supported(parse_rule("B3/S23")));
    Pattern2D miss; miss.width = miss.height = 1; miss.cells = {{0,0}}; require(lookup(miss) == -1);
    std::array<std::uint16_t,12> a{}, b{}, z{}; a[0]=1; b[0]=2; z[0]=3;
    Entry collisions[] = {{7,a,2,1,4},{7,b,2,1,5}};
    require(find_in(collisions, collisions+2, 7, 2, 1, b)==5);
    require(find_in(collisions, collisions+2, 7, 2, 1, z)==-1);
    std::printf("PHASE_ATLAS_QA starts=%u cycles=%u phases=%zu literal_D8=%u native_encodings=%u LUT_negatives=512 ok\n",
                ev.starts, ev.cycles, truth.size(), checks, 2*checks);
}
