#include "mmq.cuh"
#include "mmq_id.cuh"

// Compiled instead of mmq.cu / mmq_id.cu and their template instances when
// GGML_CUDA_MMQ and/or GGML_CUDA_MMQ_ID is OFF (or GGML_CUDA_FORCE_CUBLAS=ON,
// which forces both off): the can-use queries report false so quantized
// mul_mat / mul_mat_id stay on the cuBLAS and mmvq paths, and the launchers
// are unreachable.

#ifdef GGML_CUDA_MMQ_DISABLED
bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11) {
    GGML_UNUSED(type);
    GGML_UNUSED(cc);
    GGML_UNUSED(ne11);
    return false;
}

void ggml_cuda_op_mul_mat_q(ggml_backend_cuda_context & ctx, enum ggml_type type, const mmq_args & args) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(type);
    GGML_UNUSED(args);
    GGML_ABORT("CUDA MMQ kernels not compiled (GGML_CUDA_MMQ=OFF)");
}

void ggml_cuda_op_mul_mat_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src0_dd_i);
    GGML_UNUSED(src1_ddf_i);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(dst_dd_i);
    GGML_UNUSED(row_low);
    GGML_UNUSED(row_high);
    GGML_UNUSED(src1_ncols);
    GGML_UNUSED(src1_padded_row_size);
    GGML_UNUSED(stream);
    GGML_ABORT("CUDA MMQ kernels not compiled (GGML_CUDA_MMQ=OFF)");
}
#endif // GGML_CUDA_MMQ_DISABLED

#ifdef GGML_CUDA_MMQ_ID_DISABLED
bool ggml_cuda_can_use_mmq_id(enum ggml_type type, int cc, int64_t ne11) {
    GGML_UNUSED(type);
    GGML_UNUSED(cc);
    GGML_UNUSED(ne11);
    return false;
}

bool ggml_cuda_can_compute_row_ids(int device, int n_tokens) {
    GGML_UNUSED(device);
    GGML_UNUSED(n_tokens);
    return false;
}

void compute_row_ids(const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int64_t ne02, int64_t ne12, int64_t n_expert_used, int64_t ne11, int64_t nb11, int64_t nb12, int64_t nb21, cudaStream_t stream) {
    GGML_UNUSED(ids);
    GGML_UNUSED(ids_src1);
    GGML_UNUSED(ids_dst);
    GGML_UNUSED(expert_bounds);
    GGML_UNUSED(ne02);
    GGML_UNUSED(ne12);
    GGML_UNUSED(n_expert_used);
    GGML_UNUSED(ne11);
    GGML_UNUSED(nb11);
    GGML_UNUSED(nb12);
    GGML_UNUSED(nb21);
    GGML_UNUSED(stream);
    GGML_ABORT("CUDA MMQ-ID kernels not compiled (GGML_CUDA_MMQ_ID=OFF)");
}

void ggml_cuda_mul_mat_q_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, char * ids_data, char * src1_quantized_data) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(ids);
    GGML_UNUSED(dst);
    GGML_UNUSED(ids_data);
    GGML_UNUSED(src1_quantized_data);
    GGML_ABORT("CUDA MMQ-ID kernels not compiled (GGML_CUDA_MMQ_ID=OFF)");
}
#endif // GGML_CUDA_MMQ_ID_DISABLED
