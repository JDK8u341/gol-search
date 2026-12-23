#include "../src/engines/gun_checkpoint_negatives.hpp"
#include <cstdio>
#include <stdexcept>
#include <random>
using namespace golx;
struct Constant {size_t operator()(const std::string&)const{return 0;}};
void check(bool v){if(!v)throw std::runtime_error("whole checkpoint grouping mismatch");}
int main(){
    cuda::CudaGunCheckpoint a{},b{},c{},d{},e{};a.valid=1;a.rows[123][3]=31;for(int g=0;g<=64;g++)a.population[g]=g%5+3;
    b=a;b.rows[123][3]=62;c=a;c.population[42]++;d=a;d.population[222]=999;e=a;e.valid=0;
    using detail::gun_checkpoint_key;
    detail::GunCheckpointNegatives<Constant> prior;auto ka=gun_checkpoint_key(a,5,64);prior.remember(ka);
    check(prior.has(gun_checkpoint_key(d,5,64))&&!prior.has(gun_checkpoint_key(c,5,64))&&!prior.has(gun_checkpoint_key(b,5,64)));
    check(!prior.has(gun_checkpoint_key(a,4,64))&&!prior.has(gun_checkpoint_key(a,5,63))&&!prior.has(gun_checkpoint_key(e,5,64)));
    detail::GunCheckpointNegatives<> small(3);small.remember(ka);check(!small.has(ka)&&!small.bytes());
    std::mt19937 rng(20261223);for(int pass=0;pass<120;pass++){
        detail::GunCheckpointNegatives<Constant> memo;std::vector<uint64_t> hits(73);std::vector<cuda::CudaGunCheckpoint> cps(73);
        std::unordered_map<uint64_t,bool> expected;std::unordered_map<uint64_t,uint32_t> pops;
        for(size_t i=0;i<hits.size();i++){
            hits[i]=1000*pass+i;int pick=rng()%6;cps[i]=pick<=1?a:pick==2?b:pick==3?c:pick==4?d:e;
            pops[hits[i]]=3+(rng()%3);expected[hits[i]]=cps[i].valid&&cps[i].rows[123][3]==62&&pops[hits[i]]!=4;
        }
        for(int round=0;round<2;round++){
            std::vector<uint64_t> got;std::unordered_map<uint64_t,unsigned> calls;
            auto body=[&](const auto& idx,const auto& states){
                check(idx.size()==states.size());std::vector<uint64_t> pos;
                for(size_t j=0;j<idx.size();j++){auto id=idx[j];++calls[id];check(cps[id-1000*pass].valid==states[j].valid);if(expected[id]){pos.push_back(id);got.push_back(id);}}
                return std::pair{true,pos};
            };
            detail::verify_checkpoint_groups(hits,cps,64,memo,[&](uint64_t id){return pops[id];},body);
            std::sort(got.begin(),got.end());std::vector<uint64_t> oracle;
            for(auto id:hits){if(expected[id]){oracle.push_back(id);check(calls[id]==1);}if(!cps[id-1000*pass].valid)check(calls[id]==1);}
            check(got==oracle);
        }
    }
    detail::GunCheckpointNegatives<> incomplete;std::vector<uint64_t> h{11,12,13};std::vector<cuda::CudaGunCheckpoint> cc(3,a);
    unsigned ran=0;detail::verify_checkpoint_groups(h,cc,64,incomplete,[](uint64_t){return 5u;},[&](auto const& ids,auto const& states){check(ids.size()==states.size());ran+=ids.size();return std::pair{false,std::vector<uint64_t>{}};});
    check(ran==3&&!incomplete.bytes());
    std::puts("PASS exact absolute state, relevant history/initial population and phase; 17520 synthetic source comparisons, positives rerun, collision/cap/incomplete guards");
}
