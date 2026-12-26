cmake_minimum_required(VERSION 3.14)
project(unit_test C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(unit_test
    ../unit_test.cpp
    ../unit_test/fp16_table.cpp
    ../unit_test/stubs.cpp
    ../unit_test/bench.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_kquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_legacy_quants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_quantize.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/ggml-quants.c
    # Dispatch + fused-MoE entry points (iqk_dequant_type, iqk_convert_repack,
    # iqk_mul_mat_moe, iqk_moe_fused_up_gate) live in iqk_mul_mat.cpp, which
    # needs the remaining kernel tables linked: iquants, iqk_quants, 1bit,
    # ktquants, nt (floats are header-only). Verified link-clean: these TUs only
    # need the ggml shims already in stubs.cpp (row_size, abort, fudge) plus
    # ggml_type_name / ggml_internal_get_type_traits added there.
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_mul_mat.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_floats.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_iquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_iqk_quants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_1bit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_ktquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_nt.cpp
)

target_include_directories(unit_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include
)

target_compile_definitions(unit_test PRIVATE
    _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
    GGML_USE_IQK_MULMAT
    IQK_IMPLEMENT
    # Enables test_dispatch_pipeline + test_moe_fused_up_gate in unit_test.cpp
    TEST_DISPATCH
)

# Bake branch/commit into bench result sheets so every displayed result is
# attributable to the binary that produced it (see build_id() in bench.cpp).
# Degrades to nogit/unknown when git is unavailable; never fatal.
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..
        OUTPUT_VARIABLE NXS_BENCH_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --abbrev-ref HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..
        OUTPUT_VARIABLE NXS_BENCH_BRANCH OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT NXS_BENCH_COMMIT)
    set(NXS_BENCH_COMMIT "nogit")
endif()
if(NOT NXS_BENCH_BRANCH)
    set(NXS_BENCH_BRANCH "unknown")
endif()
target_compile_definitions(unit_test PRIVATE
    NXS_BENCH_BRANCH="${NXS_BENCH_BRANCH}"
    NXS_BENCH_COMMIT="${NXS_BENCH_COMMIT}"
)

if (MSVC)
    target_compile_options(unit_test PRIVATE /arch:AVX2)
    target_compile_definitions(unit_test PRIVATE __AVXVNNI__ __AVXVNNIINT8__)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(unit_test PRIVATE "-mavxvnni" "-mavxvnniint8")
    endif()
else()
    target_compile_options(unit_test PRIVATE -mavx2 -mfma -mf16c -mavxvnni -mavxvnniint8)
endif()

# The fixed converter + reference quantizers are compiled directly into this
# executable (with IQK_IMPLEMENT). We do not link the ggml/llama DLLs.
target_link_libraries(unit_test PRIVATE ${CMAKE_THREAD_LIBS_INIT})

# Differential VNNI battery: identical sources built WITH vs WITHOUT the
# VNNI fast paths. Both exes run the same fixed battery over identical
# random bytes and dump raw GEMM outputs; outputs must be bit-identical
# (integer dot products + identical float tails). Any differing byte is a
# behavioral change from the guard flips, not quantization noise.
set(DUMP_GEMM_SRCS
    ../unit_test/dump_kquants_vnni.cpp
    ../unit_test/stubs.cpp
    ../unit_test/fp16_table.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_kquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_quantize.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/ggml-quants.c
    # Same dispatch-capable TU set as unit_test above: quantize.cpp's vec_dot
    # wrappers call iqk_mul_mat, which is only defined when iqk_mul_mat.cpp
    # is linked. Both dump variants get the identical set so the VNNI vs
    # fallback comparison stays apples-to-apples.
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_mul_mat.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_floats.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_iquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_iqk_quants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_1bit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_ktquants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_nt.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/iqk/iqk_gemm_legacy_quants.cpp
)

function(dump_gemm_target name vnni)
    add_executable(${name} ${DUMP_GEMM_SRCS})
    target_include_directories(${name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include
    )
    target_compile_definitions(${name} PRIVATE
        _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
        GGML_USE_IQK_MULMAT
        IQK_IMPLEMENT
    )
    if (${vnni})
        if (MSVC)
            target_compile_options(${name} PRIVATE /arch:AVX2)
            target_compile_definitions(${name} PRIVATE __AVXVNNI__ __AVXVNNIINT8__)
            if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(${name} PRIVATE "-mavxvnni" "-mavxvnniint8")
            endif()
        else()
            target_compile_options(${name} PRIVATE -mavx2 -mfma -mf16c -mavxvnni -mavxvnniint8)
        endif()
    else()
        # Fallback path: plain AVX2, no VNNI macros (mirrors pre-flip codegen).
        if (MSVC)
            target_compile_options(${name} PRIVATE /arch:AVX2)
        else()
            target_compile_options(${name} PRIVATE -mavx2 -mfma -mf16c)
        endif()
    endif()
    target_link_libraries(${name} PRIVATE ${CMAKE_THREAD_LIBS_INIT})
endfunction()

dump_gemm_target(dump_kquants_vnni TRUE)
dump_gemm_target(dump_kquants_fallback FALSE)
