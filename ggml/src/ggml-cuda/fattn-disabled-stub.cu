#include "fattn.cuh"

// Compiled instead of the fattn*.cu translation units and the
// template-instances/fattn-*.cu instances when GGML_CUDA_FA=OFF: reporting
// FLASH_ATTN_EXT as unsupported keeps such ops off the CUDA backend (the
// scheduler falls back), and the launcher is unreachable in that case.

bool ggml_cuda_fattn_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("CUDA FlashAttention kernels not compiled (GGML_CUDA_FA=OFF)");
}
