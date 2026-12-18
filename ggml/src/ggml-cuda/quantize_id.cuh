#pragma once

#include "common.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

//static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
//static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

void quantize_mmq_q8_1_cuda_id(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// Gathered Q8_1 quantization of silu(x_gate) * x_up, reading both sources through the
// same compact row ids. x_gate and x_up must share the same layout/strides. This fuses
// the standalone silu-mul activation kernel into the down-projection input quantization
// (limit semantics match ggml_fused_mul_unary: clamp only when limit >= 1e-6).
void quantize_mmq_q8_1_cuda_id_silu_mul(
        const float * x_gate, const float * x_up, const int32_t * ids, void * vy,
        ggml_type type_src0, float limit,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);
