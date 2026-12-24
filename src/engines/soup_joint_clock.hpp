#pragma once

#include "soup_p3_companions.hpp"

#include <numeric>

namespace golx::soup_joint_clock {
using soup_p3_companions::Board;
using Parts = std::vector<Board>;
inline constexpr int period_limit=64;
inline constexpr int actor_limit=32;

// A prime power cannot be the LCM of strictly smaller divisors of itself.
// Check before decoding/extending any board. Reject malformed or oversized keys.
inline int candidate_period(std::string_view key) {
    if(key.size()<5 || key.size()>512 || !key.starts_with("xp") || key[2]<'1'||key[2]>'9')return 0;
    int p=0;size_t i=2;
    for(;i<key.size() && key[i]>='0'&&key[i]<='9';++i){
        p=10*p+key[i]-'0';if(p>period_limit)return 0;
    }
    if(i==key.size()||key[i]!='_'||p<6)return 0;
    int n=p, distinct=0;
    for(int f=2;f<=n;++f)if(n%f==0){
        ++distinct;do n/=f;while(n%f==0);
    }
    return distinct>=2?p:0;
}

// A live bit attributable to an anchored actor with period d|P, d<P, must
// recur at every translate by some maximal proper divisor P/q, q prime.
// At each (t,x,y), allow *any* such divisor, independently of the next bit.
// A miss proves no decomposition; a pass proves nothing about interactions.
inline bool proper_period_coverage(const Parts& orbit) {
    const int p=static_cast<int>(orbit.size());if(p<2||p>period_limit)return false;
    int n=p;std::array<int,8> stride{};int k=0;
    for(int q=2;q<=n;++q)if(n%q==0){
        stride[k++]=p/q;do n/=q;while(n%q==0);
    }
    for(int y=0;y<64;++y){
        std::array<uint64_t,period_limit> cover{};
        for(int a=0;a<k;++a){
            int h=stride[a];
            for(int j=0;j<h;++j){
                uint64_t live=orbit[j][y];
                for(int t=j+h;live && t<p;t+=h)live &= orbit[t][y];
                if(live)for(int t=j;t<p;t+=h)cover[t]|=live;
            }
        }
        for(int t=0;t<p;++t)if(cover[t]!=orbit[t][y])return false;
    }
    return true;
}

// Only the repository's actual radius-two extraction islands may nominate
// actors. Choose a phase with most islands. If ANY other disconnected phase
// has a partial grouping, a fragmented actor, or a different assignment, the
// old code remains opaque. Artificial binary subset unions aren't proposals.
inline std::vector<std::string> split(std::string_view key,int p,const CompiledRule& cr) {
    namespace prior=soup_p3_companions;
    if(p<6 || p>period_limit || !key.starts_with("xp") || cr.spec().lut[0])return {};
    Board first{},cur{},next{};int actual=0;
    if(!prior::decode(key,first,actual,p)||actual!=p)return {};
    Parts orbit;orbit.reserve(p);cur=first;
    for(int t=0;t<p;++t){
        if(!prior::interior(cur)||prior::population(cur)>prior::max_population||(t&&cur==first))return {};
        orbit.push_back(cur);cr.step_64x64_scalar(cur.data(),next.data());cur=next;
    }
    if(cur!=first||!proper_period_coverage(orbit))return {};
    std::vector<Parts> extraction(p);int chosen=-1,max_count=0;bool has_join=false;
    for(int t=0;t<p;++t){
        extraction[t]=prior::islands(orbit[t]);int count=static_cast<int>(extraction[t].size());
        if(count<1 || count>actor_limit)return {};
        if(count==1){has_join=true;continue;}
        std::sort(extraction[t].begin(),extraction[t].end());
        if(count>max_count){chosen=t;max_count=count;}
    }
    if(!has_join||chosen<0)return {};
    const auto& initial=extraction[chosen];
    Parts actors=initial;std::vector<int> period(actors.size(),0);std::vector<Board> sorted;
    for(int j=1;j<=p;++j){
        int t=(chosen+j)%p;Board together{};
        for(size_t i=0;i<actors.size();++i){
            cr.step_64x64_scalar(actors[i].data(),next.data());
            if(!prior::population(next))return {};
            for(int y=0;y<64;++y){
                if(together[y]&next[y])return {};
                together[y]|=next[y];
            }
            actors[i]=next;
            if(!period[i] && next==initial[i])period[i]=j;
        }
        if(together!=orbit[t])return {};
        // Inputs to every successful tick are subsets of a strictly interior
        // whole plane. No outside birth can be missed for a radius-one rule
        // with quiescent vacuum. No phase, including the old odd one, is skipped.
        if(extraction[t].size()>1){
            if(extraction[t].size()!=actors.size())return {};
            sorted=actors;std::sort(sorted.begin(),sorted.end());
            if(sorted!=extraction[t])return {};
        }
    }
    if(actors!=initial)return {};
    int common=1;
    for(int q:period){
        if(q<1 || q>=p || p%q!=0)return {};
        common=std::lcm(common,q); // each q divides p <= 64
    }
    if(common!=p || encode_apgcode(prior::pattern(first),cr,p)!=key)return {};
    std::vector<std::string> result;result.reserve(actors.size());
    for(size_t i=0;i<actors.size();++i){
        auto name=encode_apgcode(prior::pattern(initial[i]),cr,period[i]);
        if(!(period[i]==1 ? name.starts_with("xs") : name.starts_with("xp"+std::to_string(period[i])+"_")))return {};
        result.push_back(std::move(name));
    }
    std::sort(result.begin(),result.end());return result;
}
} // namespace golx::soup_joint_clock
