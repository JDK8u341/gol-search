// Included after the production host engine, so this exercises the genuine
// intern table / bulk total / sample paths without a production-only test hook.
#include <map>
#include <stdexcept>
#include <set>
#include <vector>
namespace golx {
bool check_census_context(bool parent_first) {
    const auto rule=parse_rule("B3/S23"); CompiledRule cr(rule); SoupConfig cfg;
    WorkerContext w(cfg,rule,cr,cr.cpu(),2);
    const std::string core="xp3_co9nas0san9oczgoldlo0oldlogz1047210127401";
    const std::string parent="xp3_255208ogxgo8zx36ada707ada63zxc65rle0elr56cz4aa4011y111";
    // Build the bare code of its two static companions independently from
    // the actual separated phase. Do not manufacture a cache entry by hand.
    namespace q=soup_p3_companions;
    q::Board board{};int period=0;if(!q::decode(parent,board,period)||period!=3)return false;
    std::string bare;
    for(int t=0;t<3 && bare.empty();++t){
        auto parts=q::islands(board);q::Board stat{};int n=0;
        for(const auto& one:parts){q::Board next{};cr.step_64x64_scalar(one.data(),next.data());if(next!=one)continue;
            for(int y=0;y<64;++y)stat[y]|=one[y];++n;}
        if(n==2)bare=encode_apgcode(q::pattern(stat),cr,1);
        q::Board next{};cr.step_64x64_scalar(board.data(),next.data());board=next;
    }
    if(!bare.starts_with("xs12_"))return false;
    uint32_t bare_id=0,parent_id=0;
    if (parent_first) {parent_id=w.intern_code(parent);bare_id=w.intern_code(bare);}
    else {bare_id=w.intern_code(bare);parent_id=w.intern_code(parent);}
    if(w.intern_code(bare)!=bare_id || w.intern_code(parent)!=parent_id) return false;
    w.record_code_id(parent_id,0,true);w.record_code_id(bare_id,0,true);
    w.record_code_id(parent_id,1,true);w.record_code_id(parent_id,0,false);
    w.record_code_count(parent_id,11);w.record_code_count(bare_id,7);
    std::map<std::string,uint64_t> totals, sampled0, sampled1;
    for(size_t i=0;i<w.id_counts.size();++i) if(w.id_counts[i])totals[w.id_to_code[i]]+=w.id_counts[i];
    for(auto[id,n]:w.sample_local_counts[0])sampled0[w.id_to_code[id]]+=n;
    for(auto[id,n]:w.sample_local_counts[1])sampled1[w.id_to_code[id]]+=n;
    const std::map<std::string,uint64_t> want_total={{bare,8},{core,14},{"xs6_696",28}};
    const std::map<std::string,uint64_t> want0={{bare,1},{core,1},{"xs6_696",2}};
    const std::map<std::string,uint64_t> want1={{core,1},{"xs6_696",2}};
    return totals==want_total && sampled0==want0 && sampled1==want1;
}
// No captured board: regenerate the public procedural case using unbounded,
// literal signed-coordinate Life (independent of native accelerated evolution).
using P3Cell=std::pair<int,int>;using P3Cells=std::set<P3Cell>;
P3Cells p3_literal_next(const P3Cells& world) {
    std::map<P3Cell,int> sums;for(auto[x,y]:world)
        for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)if(dx||dy)++sums[{x+dx,y+dy}];
    P3Cells r;for(const auto&[pos,n]:sums)if(n==3||(n==2&&world.count(pos)))r.insert(pos);
    return r;
}
bool check_p3_native_routes() {
    const auto seed=hashsoup("gpubench_b3s23_46417","C1");P3Cells cur,prev;
    for(int y=0;y<seed.height;++y)for(int x=0;x<seed.width;++x)
        if((seed.rows[y]>>x)&1)cur.emplace(x,y);
    prev=cur;const auto rule=parse_rule("B3/S23");CompiledRule cr(rule);
    struct Route {int n,cut,finish;};
    const Route route[]={{64,160,432},{128,368,432},{256,624,656},{512,1136,1168}};
    const std::map<std::string,uint64_t> want={{"xp2_7",2},{"xp3_co9nas0san9oczgoldlo0oldlogz1047210127401",1},
        {"xq4_153",2},{"xs4_33",5},{"xs6_25a4",1},{"xs7_2596",1},{"xs9_3308kc",1}};
    for(int t=0;t<=1136;++t){
        for(auto[n,cut,finish]:route)if(t==cut) {
            auto rows=[&](const P3Cells& b){
                std::vector<uint64_t> out(size_t(n)*n/64);
                for(auto[x,y]:b){x+=(n-16)/2;y+=(n-16)/2;
                    if(x<0||x>=n||y<0||y>=n)throw std::runtime_error("actual route did not fit");
                    out[size_t(y)*(n/64)+x/64]|=1ULL<<(x%64);}
                return out;};
            auto even=rows(cur),odd=rows(prev);
            SoupConfig cfg;cfg.threads=1;cfg.soups=100000;cfg.max_gen=25000;cfg.sample_count=100000;
            cfg.seed="gpubench_b3s23_";WorkerContext w(cfg,rule,cr,cr.cpu(),100000);auto& g=w.stage_b_grid24;
            constexpr unsigned ix=46417;
            if(n==64)g.load_64x64(even.data(),odd.data(),cut,ix);
            if(n==128)g.load_128x128(even.data(),odd.data(),cut,ix);
            if(n==256)g.load_256x256(even.data(),odd.data(),0,255,cut,ix);
            if(n==512)g.load_512x512(even.data(),odd.data(),0,511,cut,ix);
            p3_test_finishes=0;p3_test_generation=-1;p3_test_peeled=-1;w.run_stage_b_grid24();
            std::map<std::string,uint64_t> global,sample;
            for(size_t i=0;i<w.id_counts.size();++i)if(w.id_counts[i])global[w.id_to_code[i]]+=w.id_counts[i];
            for(auto[id,nr]:w.sample_local_counts[ix])sample[w.id_to_code[id]]+=nr;
            if(g.in_use||p3_test_finishes!=1||p3_test_generation!=finish||p3_test_peeled!=2||
                global!=want||sample!=want)return false;
            std::printf("P3_NATIVE_ROUTING width=%d start=%d first_native_finish=%d peeled=2 independent_objects=13 block=5 global_and_sample=exact\n",n,cut,finish);
        }
        if(t<1136){prev=cur;cur=p3_literal_next(cur);}
    }
    return true;
}
} // namespace golx
int main(){
    if(!golx::check_census_context(false)||!golx::check_census_context(true)||!golx::check_p3_native_routes()) return 1;
    std::puts("PERIODIC_PARTS_NATIVE opposite_cache_orders=2 bare_static=opaque totals=50 sampled=7 bulk=40 exact");
}
