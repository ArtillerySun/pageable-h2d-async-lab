cmake_minimum_required(VERSION 3.24)

project(pageable-h2d-async-lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(CUDAToolkit 12.0 REQUIRED)
find_package(Threads REQUIRED)

set(PROJECT_WARNING_FLAGS)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(
        APPEND
        PROJECT_WARNING_FLAGS
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
    )
endif()

set(TRANSFER_BENCH_SOURCES
    src/main.cpp
    src/blocking_baseline.cpp
    src/transfer_context.cpp
    src/admission_context.cpp
)

# This benchmark uses CUDA host APIs only.  Keeping nvcc out of the build makes
# the standalone project insensitive to nvcc/host-compiler version pairing.
add_executable(transfer_bench ${TRANSFER_BENCH_SOURCES})

target_include_directories(transfer_bench PRIVATE include src)
target_link_libraries(transfer_bench PRIVATE CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_compile_options(transfer_bench PRIVATE ${PROJECT_WARNING_FLAGS})

set_target_properties(transfer_bench PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(
    transfer_research_tests
    src/research_tests.cpp
    src/transfer_context.cpp
    src/admission_context.cpp
)

target_include_directories(transfer_research_tests PRIVATE include src)
target_link_libraries(
    transfer_research_tests
    PRIVATE CUDA::cudart CUDA::cuda_driver Threads::Threads
)
target_compile_options(transfer_research_tests PRIVATE ${PROJECT_WARNING_FLAGS})

set_target_properties(
    transfer_research_tests
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

include(CTest)

if(BUILD_TESTING)
    add_test(
        NAME transfer_research_device0
        COMMAND transfer_research_tests --device 0
    )
    add_test(
        NAME transfer_bench_smoke
        COMMAND
            transfer_bench
            --device 0
            --backend all
            --bytes-mib 64
            --warmup 1
            --iterations 2
    )
    set_tests_properties(
        transfer_research_device0
        transfer_bench_smoke
        PROPERTIES
            RUN_SERIAL TRUE
            TIMEOUT 45
    )
endif()
