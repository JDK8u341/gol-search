#pragma once
#include <cstdlib>

namespace golx::detail {
// Shared only by private, opt-in standalone CLI entries. At this point no
// workers or CUDA context exist. Never persist or overwrite a caller's choice.
template<int Count>
class StandaloneCudaConnections {
    static_assert(Count==1 || Count==2);
    static constexpr char value[2]={char('0'+Count), '\0'};
    bool installed_;
public:
    static bool install_if_absent() noexcept {
#if defined(__linux__)
        return !std::getenv("CUDA_DEVICE_MAX_CONNECTIONS") &&
               ::setenv("CUDA_DEVICE_MAX_CONNECTIONS",value,0)==0;
#else
        return false;
#endif
    }
    explicit StandaloneCudaConnections(bool selected):installed_(selected && install_if_absent()) {}
    StandaloneCudaConnections(const StandaloneCudaConnections&)=delete;
    StandaloneCudaConnections& operator=(const StandaloneCudaConnections&)=delete;
    void restore() noexcept {
#if defined(__linux__)
        if(installed_){
            const char* v=std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
            if(v && v[0]==value[0] && !v[1])::unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
            installed_=false;
        }
#endif
    }
    ~StandaloneCudaConnections(){restore();}
};
}  // namespace golx::detail
