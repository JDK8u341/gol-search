// A match describes the complete post-checkpoint simulation, including
// *absolute* cell coordinates and every prior population seen by the old
// settle test. Per search only. This is not the weaker repeated-core cache.
#pragma once
#include "golx/cuda/gun_cuda.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
namespace golx::detail {
inline std::string gun_checkpoint_key(const cuda::CudaGunCheckpoint& c,uint32_t initial,int first) {
    if (!c.valid || first<1 || first>256) return {};
    // Never read unused future history, padding, or any source-id-dependent data.
    std::string key;
    key.reserve(sizeof(c.rows)+(2u+static_cast<unsigned>(first))*sizeof(uint32_t));
    const uint32_t gen=static_cast<uint32_t>(first);
    auto add=[&](const void* p,size_t n){key.append(static_cast<const char*>(p),n);};
    add(&gen,sizeof(gen));add(&initial,sizeof(initial));
    add(c.population+1,static_cast<size_t>(first)*sizeof(c.population[0]));add(c.rows,sizeof(c.rows));
    return key;
}
template<class H=std::hash<std::string>> struct GunCheckpointNegatives {
    explicit GunCheckpointNegatives(size_t max_bytes=8u<<20):cap(max_bytes){}
    bool has(const std::string& k)const{return !k.empty()&&accepted.count(k)!=0;}
    void remember(const std::string& k){
        if(k.empty()||k.size()>cap-used||accepted.size()>=4096)return;
        if(accepted.insert(k).second)used+=k.size();
    }
    size_t bytes()const{return used;}
private:
    size_t cap,used=0;
    std::unordered_set<std::string,H> accepted;
};
// run() returns {completed, positive_source_ids} for exactly the selected inputs.
// Valid only when the caller's rule, config, first stage and timing policy are fixed,
// and no time/solution limit can interrupt the batch. Never invent positive records.
template<class H,class Pop,class Run>
void verify_checkpoint_groups(const std::vector<uint64_t>& hits,const std::vector<cuda::CudaGunCheckpoint>& states,
                             int first,GunCheckpointNegatives<H>& memo,Pop population,Run run){
    using Check=cuda::CudaGunCheckpoint;
    // Bound both input subset temporaries and keys; large batches keep the original route.
    if(hits.empty()||states.size()!=hits.size()||hits.size()>(8u<<20)/sizeof(Check)){
        if(!hits.empty()) (void)run(hits,states);
        return;
    }
    struct Row {std::string k;size_t owner;};
    std::vector<Row> g(hits.size());std::vector<size_t> rep,followers;
    std::unordered_map<std::string_view,size_t> local;
    rep.reserve(hits.size());followers.reserve(hits.size());local.reserve(hits.size());
    for(size_t i=0;i<hits.size();i++){
        g[i].owner=i;
        if(states[i].valid)g[i].k=gun_checkpoint_key(states[i],population(hits[i]),first);
        if(g[i].k.empty()){rep.push_back(i);continue;}
        if(memo.has(g[i].k))continue;
        // String views reference fixed-size g; its keys are not subsequently changed.
        const auto [it,inserted]=local.emplace(g[i].k,i);
        if(inserted)rep.push_back(i);else{g[i].owner=it->second;followers.push_back(i);}
    }
    auto subset=[&](const std::vector<size_t>& sel){
        if(sel.size()==hits.size())return run(hits,states);
        std::vector<uint64_t> ii;std::vector<Check> cc;ii.reserve(sel.size());cc.reserve(sel.size());
        for(auto i:sel){ii.push_back(hits[i]);cc.push_back(states[i]);}
        return run(ii,cc);
    };
    if(rep.empty())return;
    auto verified=subset(rep);
    const std::unordered_set<uint64_t> positive(verified.second.begin(),verified.second.end());
    if(verified.first)for(auto i:rep)if(!positive.count(hits[i]))memo.remember(g[i].k);
    std::vector<size_t> rerun;
    for(auto i:followers)if(!verified.first || positive.count(hits[g[i].owner]))rerun.push_back(i);
    if(!rerun.empty())(void)subset(rerun);
}
} // namespace golx::detail
