#pragma once

// An APG spelling alone identifies an orbit, not necessarily an indivisible
// object. A phase-dependent Moore-halo join must not depend on which GPU tier
// happened to hand a soup to its CPU owner. This incremental correction applies ONLY to one exact stationary
// period-three oscillator and one or more independent still companions.
// An individual static label, moving object or other period keeps its identity.
// This does NOT claim a universal phase convention or solve the separate
// general pseudo-oscillator taxonomy. Check only on first interning a label.
// encode_apgcode only normalizes over symmetries actually permitted by the rule.
#include "golx/core/apgcode.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace golx::soup_p3_companions {
using Board = std::array<uint64_t, 64>;
inline constexpr int max_period = 3;
inline constexpr int max_population = 512;
inline constexpr int max_islands = 32;
inline constexpr int max_trials = max_period * (1 + max_islands);

inline int digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return 10 + c - 'a';
    return -1;
}

// Wechsler strips encode five vertically consecutive cells per digit. 'y'
// consumes the NEXT character (including 'z'); an unescaped 'z' starts a strip.
// The input must decode to a nonempty compact board with a live-cell guard
// margin. Exceeding any bound retains the original single-object code.
inline bool decode(std::string_view s, Board& board, int& period, int required_osc_period=max_period) {
    if (s.size() < 5 || s.size() > 512 || !(s.starts_with("xp") || s.starts_with("xs"))) return false;
    const bool fixed=s[1]=='s';
    size_t i = 2;
    int p = 0;
    if (s[i] < '1' || s[i] > '9') return false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        p = p * 10 + s[i++] - '0';
        if (p > (fixed?max_population:required_osc_period)) return false;
    }
    if ((!fixed && p != required_osc_period) || i >= s.size() || s[i++] != '_') return false;
    int x = 0, y = 0, w = 0, h = 0, population = 0;
    Board tmp{};
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (c == 'z') { x = 0; y += 5; if (y >= 60) return false; continue; }
        if (c == 'w' || c == 'x' || c == 'y') {
            int d = c == 'w' ? 2 : 3;
            if (c == 'y') {
                if (++i >= s.size() || digit(s[i]) < 0) return false;
                d = digit(s[i]) + 4;
            }
            x += d;
            if (x >= 60) return false;
            continue;
        }
        int v = digit(c);
        if (v < 0 || v > 31 || x >= 60) return false;
        for (int j = 0; j < 5; ++j) if ((v >> j) & 1) {
            if (y + j >= 60 || ++population > max_population) return false;
            tmp[y+j] |= uint64_t(1) << x;
            w = std::max(w,x+1); h = std::max(h,y+j+1);
        }
        ++x;
    }
    if (!population || (fixed && population!=p)) return false;
    board = {};
    for (int j=0; j<h; ++j) board[j+(64-h)/2] = tmp[j] << ((64-w)/2);
    period = fixed ? 1 : p;
    return true;
}

inline bool interior(const Board& b) {
    if (b.front() || b.back()) return false;
    for (auto r:b) if (r & 0x8000000000000001ULL) return false;
    return true;
}
inline int population(const Board& b) {
    int n=0; for (auto r:b) n+=std::popcount(r); return n;
}
inline Pattern2D pattern(const Board& b) {
    Pattern2D p;
    int ly = 64, hy = -1, lx = 64, hx = -1;
    for (int y=0; y<64; ++y) if (b[y]) {
        ly=std::min(ly,y); hy=y;
        lx=std::min(lx,std::countr_zero(b[y]));
        hx=std::max(hx,63-std::countl_zero(b[y]));
    }
    if (hy < ly) return p;
    p.width=hx-lx+1; p.height=hy-ly+1;
    for (int y=ly; y<=hy; ++y) for (auto r=b[y]; r; r&=r-1)
        p.cells.emplace_back(std::countr_zero(r)-lx,y-ly);
    return p;
}

// Candidate blocks are the SAME radius-two islands used by stage C. They are
// hypotheses only: separation in one phase is never itself an independence proof.
inline std::vector<Board> islands(Board rem) {
    std::vector<Board> out;
    for (int y=0; y<64; ++y) while(rem[y]) {
        Board part{};
        std::vector<int> q;
        int x=std::countr_zero(rem[y]);
        q.push_back(y*64+x); rem[y]&=rem[y]-1; part[y]|=uint64_t(1)<<x;
        for (size_t i=0; i<q.size(); ++i) {
            int cx=q[i]&63, cy=q[i]>>6;
            uint64_t bit=uint64_t(1)<<cx, mask=bit|(bit<<1)|(bit>>1)|(bit<<2)|(bit>>2);
            for (int ny=std::max(0,cy-2); ny<=std::min(63,cy+2); ++ny) {
                uint64_t v=rem[ny]&mask;
                rem[ny]&=~v; part[ny]|=v;
                while (v) { q.push_back(ny*64+std::countr_zero(v)); v&=v-1; }
            }
        }
        out.push_back(part);
    }
    return out;
}

inline bool verifies_all(const std::vector<Board>& orbit, int t, const std::vector<Board>& parts,
                        const CompiledRule& cr) {
    if (parts.size()<2 || parts.size()>max_islands || orbit.empty()) return false;
    const int p=static_cast<int>(orbit.size());
    Board initial_union{};
    for(const auto& a:parts) {
        if (!population(a)) return false;
        for(int y=0;y<64;++y) {
            if(initial_union[y]&a[y]) return false;
            initial_union[y]|=a[y];
        }
    }
    if(initial_union!=orbit[t]) return false;
    std::vector<Board> now=parts;
    Board next{};
    for(int k=1;k<=p;++k) {
        // Each accepted input plane is a subset of this strictly interior
        // original phase, hence no outside birth can be lost when lut[0]==0.
        Board joint{};
        for(auto& a:now) {
            cr.step_64x64_scalar(a.data(),next.data());
            for(int y=0;y<64;++y) {
                if(joint[y]&next[y]) return false;
                joint[y]|=next[y];
            }
            a=next;
        }
        if(joint!=orbit[(t+k)%p]) return false;
    }
    // Whole closure does not imply actor closure (an L triplet can become
    // a block at exactly the time its separate fourth cell disappears).
    return now==parts;
}
inline bool verifies(const std::vector<Board>& orbit,int t,const Board& a,const Board& b,
                     const CompiledRule& cr) {
    return verifies_all(orbit,t,{a,b},cr);
}
// Returns two or more positive certified child codes or an empty vector meaning no
// change. The canonical input fixes the reference phase, orientation, search
// order and budget, independent of worker schedule and absolute generation.
inline std::vector<std::string> split(std::string_view code,const CompiledRule& cr) {
    Board initial{}; int p=0;
    if (cr.spec().lut[0] || !decode(code,initial,p)) return {};
    std::vector<Board> orbit; orbit.reserve(p);
    Board cur=initial, next{};
    for (int i=0; i<p; ++i) {
        if (!interior(cur) || population(cur)>max_population) return {};
        if (i && cur==initial) return {};
        orbit.push_back(cur);
        cr.step_64x64_scalar(cur.data(),next.data()); cur=next;
    }
    if (cur!=initial) return {}; // exact original orbit, never an eventual cycle
    // First seek the finest *actual* phase partition. If some islands are
    // coupled (e.g. phases of a pentadecathlon), try one island vs the rest;
    // every branch still passes the full independent-orbit proof. A static
    // complement is recursively considered by the same routine with P=1:
    // otherwise a binary split can manufacture one disconnected xs code for
    // two ordinary still lifes which direct phase extraction reports separately.
    std::vector<std::pair<int,int>> order;
    for (int t=0;t<p;++t) {
        auto n=islands(orbit[t]).size();
        if(n>1 && n<=max_islands) order.emplace_back(-int(n),t);
    }
    std::sort(order.begin(),order.end());
    int trials=0;
    auto codes=[&](const std::vector<Board>& parts) -> std::vector<std::string> {
        if(encode_apgcode(pattern(initial),cr,p)!=code) return {};
        std::vector<std::string> r;
        for(const auto& part:parts) {
            auto name=encode_apgcode(pattern(part),cr,p);
            if(!(name.starts_with("xs")||name.starts_with("xp")) || name==code) return {};
            r.push_back(std::move(name));
        }
        std::sort(r.begin(),r.end());return r;
    };
    for(auto [neg,t]:order) {
        auto pieces=islands(orbit[t]);
        if(++trials>max_trials) return {};
        if(verifies_all(orbit,t,pieces,cr)) return codes(pieces);
    }
    for(auto [neg,t]:order) {
        if(neg==-2) continue; // already tried exactly these two together
        const auto pieces=islands(orbit[t]);
        for(const auto& a:pieces) {
            if(++trials>max_trials) return {};
            Board b{};for(int y=0;y<64;++y)b[y]=orbit[t][y]^a[y];
            if(verifies(orbit,t,a,b,cr)) return codes({a,b});
        }
    }
    return {};
}
// Keep a stand-alone static census label unchanged. Only a proper static
// remainder made while proving an oscillator may itself split into certified
// independently quiescent islands. Do this before looking anything up in the
// Worker's intern table: an earlier unqualified occurrence of that same static
// label must not affect the result, nor vice versa. For each recursive proper
// split the mean population over a full common period strictly decreases,
// because the other constituent is nonempty in every phase (quiescent vacuum).
inline std::vector<std::string> p3_with_still_companions(std::string_view code,const CompiledRule& cr) {
    if (!code.starts_with("xp3_")) return {};
    auto pending=split(code,cr);
    std::vector<std::string> result;
    while (!pending.empty()) {
        std::string child=std::move(pending.back()); pending.pop_back();
        if (child.starts_with("xs") || child.starts_with("xp3_")) {
            // A binary cut may leave a compound P3 remainder. Follow *all*
            // certified cuts before counting cores, not just the static ones:
            // a multi-P3 remainder must not be mistaken for one oscillator.
            auto parts=split(child,cr);
            if (!parts.empty()) {
                for (auto& part:parts) pending.push_back(std::move(part));
                continue;
            }
        }
        result.push_back(std::move(child));
    }
    // A stationary parent of minimal period three can only have closed
    // children of period one or three. Deliberately do not reclassify
    // multiple independently resolved oscillators. This is a bounded
    // decomposition under the proposed radius-two partitions, not a claim
    // that every possible exotic factorization is discovered.
    if (result.size()<2 || std::count_if(result.begin(),result.end(),[](const auto& c){
            return c.starts_with("xp3_");
        })!=1 || std::any_of(result.begin(),result.end(),[](const auto& c){
            return !c.starts_with("xp3_") && !c.starts_with("xs");
        })) return {};
    std::sort(result.begin(),result.end());
    return result;
}
} // namespace golx::soup_p3_companions
