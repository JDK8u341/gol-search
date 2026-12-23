// Included after src/engines/soup_engine.cpp in a private standalone check.
// The production target has no new test-only export or runtime switch.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>

namespace golx {
namespace {
using Cells = std::set<std::pair<int,int>>;
const Cells boat{{4,0},{4,1},{3,0},{3,2},{2,1},{2,3},{1,2},{1,4},{0,3}};
const Cells glider{{5,-5},{6,-4},{4,-3},{5,-3},{6,-3}};
Cells literal_step(const Cells& cells) {
    std::map<std::pair<int,int>, unsigned> counts;
    for (auto [x,y] : cells)
        for (int i=-1; i<=1; ++i) for (int j=-1; j<=1; ++j)
            if (i || j) ++counts[{x+i,y+j}];
    Cells next;
    for (auto [cell,n] : counts)
        if (n == 3 || (n == 2 && cells.count(cell))) next.insert(cell);
    return next;
}
Cells join(Cells a, const Cells& b) { a.insert(b.begin(),b.end()); return a; }
template<class Entry> void print_envelope(const Entry& e) {
    if constexpr (requires {e.env_l; e.env_r; e.env_t; e.env_b;})
        std::printf(" bounds=%d,%d,%d,%d",e.env_l,e.env_r,e.env_t,e.env_b);
}
bool accepted(bool previous_terminal, int ray_x) {
    const auto rule = parse_rule("B3/S23");
    CompiledRule cr(rule);
    SoupConfig cfg;
    WorkerContext worker(cfg,rule,cr,cr.cpu(),1);
    std::uint64_t packed=0, rows[64]{};
    for (auto [x,y] : boat) {
        packed |= std::uint64_t(1) << (8*y+x);
        rows[16+y] |= std::uint64_t(1) << (16+x);
    }
    // Use the actual earlier stable-board extraction (including native pattern
    // construction and cache updates), not a manually injected cache entry.
    if (previous_terminal) worker.extract_ash_64x64(rows,0,true);
    WorkerContext::FastComp fc{};
    fc.bb = packed; fc.is_8x8 = true; fc.in_active_tile = true;
    fc.max_x = 4; fc.max_y = 4;
    worker.fast_comps.assign(1,fc);
    PeeledGlider pg{}; pg.x0=ray_x; pg.y0=-5; pg.dx=1; pg.dy=1; pg.gen_peeled=0;
    const std::vector<PeeledGlider> previous_ray{pg};
    bool collision=false;
    const bool pass=worker.check_fast_comps_stabilized(256,&previous_ray,0,&collision);
    const auto* entry=worker.bb_cache.find(packed);
    if (!entry) std::abort();
    std::printf("ASH_MOTION_NATIVE primed=%d x=%d accepted=%d collision=%d period=%u",
                previous_terminal,ray_x,pass,collision,unsigned(entry->period));
    print_envelope(*entry); std::puts("");
    return pass;
}
} // namespace
int run_ash_motion_check() {
    if (literal_step(boat) != boat) return 2;
    const Cells one=literal_step(join(boat,glider)), isolated_one=join(boat,literal_step(glider));
    const Cells two=literal_step(one), isolated_two=join(boat,literal_step(literal_step(glider)));
    Cells actual_expected=isolated_two; actual_expected.insert({4,-1});
    if (one!=isolated_one || two!=actual_expected || actual_expected.size()!=15 || isolated_two.size()!=14) return 3;
    std::printf("ASH_MOTION_LITERAL first_difference=2 joint=%zu independent=%zu\n",two.size(),isolated_two.size());
    const bool cold=accepted(false,4), primed=accepted(true,4);
    const bool cold_far=accepted(false,24), primed_far=accepted(true,24);
    return cold || primed || !cold_far || !primed_far ? 1 : 0;
}
} // namespace golx
#include "procedural-seed.inc"
int main(int argc, char**) {
    const int minimal = golx::run_ash_motion_check();
    const int sample = (argc > 1) ? golx::procedural_seed_71162() : 0;
    return minimal != 0 || sample != 0;
}
