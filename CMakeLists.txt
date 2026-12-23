cmake_minimum_required(VERSION 3.20)
project(gol_search LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GOLX_ENABLE_CUDA "Enable optional CUDA soup acceleration" OFF)
option(GOLX_ENABLE_JIT "Enable optional guarded x86-64 JIT for Tier-2 rules" OFF)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3>)
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3>)
    endif()
endif()

find_package(Threads REQUIRED)

set(GOLX_CANDIDATE_SOURCES
    src/common/cpu_features.cpp
    src/common/rle.cpp
    src/common/hashsoup.cpp
    src/rules/rule_ir.cpp
    src/rules/rule_compiler.cpp
    src/rules/rule_kernels_scalar.cpp
    src/rules/rule_kernels_avx2.cpp
    src/rules/rule_kernels_avx512.cpp
    src/core/bit_sim.cpp
    src/core/apgcode.cpp
    src/solver/mini_cdcl.cpp
    src/engines/soup_engine.cpp
    src/engines/ship_engine.cpp
    src/engines/react_engine.cpp
    src/engines/gun_engine.cpp
    src/cuda/gpu_rule_plan.cpp
)

set(GOLX_LIB_SOURCES)
foreach(src_file IN LISTS GOLX_CANDIDATE_SOURCES)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
        list(APPEND GOLX_LIB_SOURCES "${src_file}")
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/rules/rule_kernels_avx512.cpp")
    if(MSVC)
        set_source_files_properties(src/rules/rule_kernels_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(src/rules/rule_kernels_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mbmi2")
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/rules/rule_kernels_avx2.cpp")
    if(MSVC)
        set_source_files_properties(src/rules/rule_kernels_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/rules/rule_kernels_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mbmi2")
    endif()
endif()

option(GOLX_EXPERIMENTAL_RESIDENT24 "Build the experimental Linux sparse CUDA continuation (runtime opt-in)" OFF)
set(GOLX_BUILD_RESIDENT24 OFF)
set(GOLX_CUDA_SOURCES)
if(GOLX_ENABLE_CUDA)
    if(GOLX_EXPERIMENTAL_RESIDENT24 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        set(GOLX_BUILD_RESIDENT24 ON)
        list(APPEND GOLX_CUDA_SOURCES src/cuda/resident24/pool24.cu src/cuda/resident24/producer_prefix.cu)
    endif()
    foreach(cu_file
            src/cuda/soup_cuda.cu
            src/cuda/soup_cuda_baseline.cu
            src/cuda/catalyst_cuda.cu
            src/cuda/gun_cuda.cu)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${cu_file}")
            list(APPEND GOLX_CUDA_SOURCES "${cu_file}")
        endif()
    endforeach()
endif()

set(_golx_win_gnu_driver FALSE)
if(WIN32 AND NOT MSVC)
    set(_golx_win_gnu_driver TRUE)
endif()

if(GOLX_ENABLE_CUDA AND GOLX_CUDA_SOURCES)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89" CACHE STRING "CUDA architectures" FORCE)
    endif()
    if(_golx_win_gnu_driver AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
        set(CMAKE_CUDA_RUNTIME_LIBRARY "None" CACHE STRING "CUDA runtime library" FORCE)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    if(_golx_win_gnu_driver)
        find_package(CUDAToolkit REQUIRED)
    endif()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    if(MSVC OR (WIN32 AND NOT MINGW))
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>)
    else()
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3>)
    endif()
    list(APPEND GOLX_LIB_SOURCES ${GOLX_CUDA_SOURCES})
endif()

add_library(golx_lib STATIC ${GOLX_LIB_SOURCES})
target_include_directories(golx_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(golx_lib PUBLIC Threads::Threads)

if(GOLX_ENABLE_CUDA AND GOLX_CUDA_SOURCES)
    target_compile_definitions(golx_lib PUBLIC GOLX_HAS_CUDA=1)
    if(GOLX_BUILD_RESIDENT24)
        set_property(SOURCE src/engines/soup_engine.cpp src/cuda/soup_cuda.cu APPEND PROPERTY COMPILE_DEFINITIONS GOLX_HAS_RESIDENT24=1)
    endif()
    if(_golx_win_gnu_driver)
        find_library(GOLX_CUDART_STATIC_LIB
            NAMES cudart_static
            HINTS "${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES}" "${CUDAToolkit_LIBRARY_DIR}"
            REQUIRED)
        target_link_libraries(golx_lib PUBLIC "${GOLX_CUDART_STATIC_LIB}")
    endif()
endif()

if(GOLX_ENABLE_JIT)
    target_compile_definitions(golx_lib PUBLIC GOLX_ENABLE_JIT=1)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/main.cpp")
    add_executable(golx src/cli/main.cpp)
    target_link_libraries(golx PRIVATE golx_lib Threads::Threads)
endif()

enable_testing()

set(GOLX_REGISTERED_TESTS)
foreach(test_name test_rules test_core_solver test_engines test_cuda_and_gun test_gpu_gun_checkpoints test_deferred_phase_layout)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${test_name}.cpp")
        add_executable(${test_name} "tests/${test_name}.cpp")
        target_link_libraries(${test_name} PRIVATE golx_lib Threads::Threads)
        add_test(NAME ${test_name} COMMAND ${test_name})
        list(APPEND GOLX_REGISTERED_TESTS "${test_name}")
    endif()
endforeach()

file(GLOB GOLX_EXTRA_TEST_FILES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
foreach(test_path IN LISTS GOLX_EXTRA_TEST_FILES)
    get_filename_component(test_name "${test_path}" NAME_WE)
    list(FIND GOLX_REGISTERED_TESTS "${test_name}" idx)
    if(idx EQUAL -1)
        add_executable(${test_name} "${test_path}")
        target_link_libraries(${test_name} PRIVATE golx_lib Threads::Threads)
        add_test(NAME ${test_name} COMMAND ${test_name})
        list(APPEND GOLX_REGISTERED_TESTS "${test_name}")
    endif()
endforeach()
