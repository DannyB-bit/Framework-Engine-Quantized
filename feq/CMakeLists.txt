cmake_minimum_required(VERSION 3.16)
project(qwen4_anywhere LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(QMXY_FORCE_SCALAR "Force portable scalar C11 kernels (disable AVX2/NEON)" OFF)
option(QMXY_USE_METAL "Enable Apple Metal GPU backend on macOS" ON)
option(QMXY_USE_CUDA "Enable NVIDIA CUDA GPU backend" OFF)
option(QMXY_USE_ROCM "Enable AMD ROCm/HIP GPU backend" OFF)

find_package(Threads REQUIRED)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_compile_definitions(_GNU_SOURCE _FILE_OFFSET_BITS=64)
endif()

set(CORE_SRCS
    qmxy_kernels.c
    qmxy_ops.c
    qmxy_vision.c
)

set(GPU_SRCS qmxy_gpu_stub.c)
set(EXTRA_LIBS Threads::Threads)
if(NOT MSVC)
    list(APPEND EXTRA_LIBS m)
endif()

if(QMXY_USE_CUDA)
    enable_language(CUDA)
    set(GPU_SRCS qmxy_gpu_cuda.cu)
elseif(QMXY_USE_ROCM)
    enable_language(HIP)
    set(GPU_SRCS qmxy_gpu_cuda.cu)
    add_compile_definitions(QMXY_USE_HIP)
elseif(APPLE AND QMXY_USE_METAL)
    enable_language(OBJC)
    set(GPU_SRCS qmxy_metal.m)
    set_source_files_properties(qmxy_metal.m PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    list(APPEND EXTRA_LIBS "-framework Metal" "-framework Foundation")
endif()

if(QMXY_FORCE_SCALAR)
    add_compile_definitions(QMXY_FORCE_SCALAR)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(_HAS_AVX2 1)
    if(APPLE)
        execute_process(COMMAND sysctl -n hw.optional.avx2_0 OUTPUT_VARIABLE _AVX2_OUT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(NOT _AVX2_OUT STREQUAL "1")
            set(_HAS_AVX2 0)
        endif()
    elseif(UNIX)
        execute_process(COMMAND grep -qw avx2 /proc/cpuinfo RESULT_VARIABLE _AVX2_RC ERROR_QUIET)
        if(NOT _AVX2_RC EQUAL 0)
            set(_HAS_AVX2 0)
        endif()
    endif()
    if(NOT _HAS_AVX2)
        message(STATUS "CPU lacks AVX2 — automatically falling back to portable SCALAR-C11 kernels.")
        add_compile_definitions(QMXY_FORCE_SCALAR)
    elseif(MSVC)
        add_compile_options(/O2 /arch:AVX2 /experimental:c11atomics)
    else()
        add_compile_options(-O3 -march=native -mavx2 -mfma -mf16c)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    if(APPLE)
        add_compile_definitions(QMXY_USE_ACCELERATE)
        list(APPEND EXTRA_LIBS "-framework Accelerate")
    elseif(NOT MSVC)
        add_compile_options(-O3 -march=armv8-a+fp+simd)
    endif()
endif()

if(WIN32)
    if(MSVC)
        add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    endif()
    list(APPEND EXTRA_LIBS psapi)
endif()

add_executable(qmxy_qwen4_256 qmxy_qwen4_256.c ${CORE_SRCS} ${GPU_SRCS})
target_link_libraries(qmxy_qwen4_256 PRIVATE ${EXTRA_LIBS})

add_executable(qmxy_muse_glimmer_30b qmxy_muse_glimmer_30b.c ${CORE_SRCS} ${GPU_SRCS})
target_link_libraries(qmxy_muse_glimmer_30b PRIVATE ${EXTRA_LIBS})

add_executable(qmxy_tune qmxy_tune.c ${CORE_SRCS} ${GPU_SRCS})
target_link_libraries(qmxy_tune PRIVATE ${EXTRA_LIBS})

# Place compiled binaries directly in engine/ so chat_qwen4.py and autotune.py find them immediately
foreach(_tgt qmxy_qwen4_256 qmxy_muse_glimmer_30b qmxy_tune)
    set_target_properties(${_tgt} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endforeach()
