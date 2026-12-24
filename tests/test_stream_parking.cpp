#include "../src/cuda/stream_parking_core.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>
struct Api {
    using Error=int;using Event=int;using Stream=int;
    static constexpr int success=0;
    inline static int fail=0, last_stream=0, alive=0, next=0;
    inline static std::string log;
    static int create(int& e){log+='c';if(fail==1)return 11;e=++next;++alive;return 0;}
    static int record(int e,int s){log+='r';last_stream=s;return !e || fail==2 ? 12 : 0;}
    static int event_sync(int e){log+='e';return !e || fail==3 ? 13 : 0;}
    static int stream_sync(int s){log+='s';last_stream=s;return fail==4?14:0;}
    static void destroy(int){log+='d';--alive;}
};
using Fence=golx::cuda::detail::StreamParking<Api>;
void check(bool x){if(!x)throw std::runtime_error("stream fence schedule mismatch");}
int main(){
    Fence a,b;
    check(a.wait(21,false)==0 && a.event==0 && Api::log=="s");Api::log.clear();
    check(a.wait(21,true)==0 && Api::last_stream==21);check(b.wait(22,true)==0 && a.event!=b.event);
    check(a.wait(21,true)==0 && Api::log=="crecrere" && Api::last_stream==21);Api::log.clear();
    a.reset();a.reset();b.reset();check(Api::alive==0 && Api::log=="dd");
    for(int k=1;k<=3;k++){
        Api::log.clear();Api::fail=k;Fence f;check(f.wait(17,true)==10+k && Api::last_stream==17);
        check(Api::log==(k==1?"cs":k==2?"crs":"cres"));f.reset();check(Api::alive==0);
    }
    Api::fail=4;check(a.wait(29,false)==14 && Api::last_stream==29);Api::fail=0;
    check(a.wait(3,true)==0&&Api::alive==1);a.reset();check(!Api::alive);
    std::puts("PASS: per-stream ordering, reuse, reset, and all three asynchronous failure/drain paths");
}
