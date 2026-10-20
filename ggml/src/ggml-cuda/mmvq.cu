//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "mmvq-templates.cuh"

#include "quantize.cuh"

static mmvq_launcher get_mmvq_launcher(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0: return mul_mat_vec_q2_0_q8_1_cuda;
        case GGML_TYPE_Q4_0: return mul_mat_vec_q4_0_q8_1_cuda;
        case GGML_TYPE_Q4_1: return mul_mat_vec_q4_1_q8_1_cuda;
        case GGML_TYPE_Q5_0: return mul_mat_vec_q5_0_q8_1_cuda;
        case GGML_TYPE_Q5_1: return mul_mat_vec_q5_1_q8_1_cuda;
        case GGML_TYPE_Q6_0: return mul_mat_vec_q6_0_q8_1_cuda;
        case GGML_TYPE_Q8_0: return mul_mat_vec_q8_0_q8_1_cuda;
        case GGML_TYPE_Q2_K: return mul_mat_vec_q2_K_q8_1_cuda;
        case GGML_TYPE_Q3_K: return mul_mat_vec_q3_K_q8_1_cuda;
        case GGML_TYPE_Q4_K: return mul_mat_vec_q4_K_q8_1_cuda;
        case GGML_TYPE_Q5_K: return mul_mat_vec_q5_K_q8_1_cuda;
        case GGML_TYPE_Q6_K: return mul_mat_vec_q6_K_q8_1_cuda;
        case GGML_TYPE_IQ2_XXS: return mul_mat_vec_iq2_xxs_q8_1_cuda;
        case GGML_TYPE_IQ2_XS: return mul_mat_vec_iq2_xs_q8_1_cuda;
        case GGML_TYPE_IQ2_S: return mul_mat_vec_iq2_s_q8_1_cuda;
        case GGML_TYPE_IQ3_XXS: return mul_mat_vec_iq3_xxs_q8_1_cuda;
        case GGML_TYPE_IQ3_S: return mul_mat_vec_iq3_s_q8_1_cuda;
        case GGML_TYPE_IQ1_S: return mul_mat_vec_iq1_s_q8_1_cuda;
        case GGML_TYPE_IQ1_M: return mul_mat_vec_iq1_m_q8_1_cuda;
        case GGML_TYPE_IQ4_NL: return mul_mat_vec_iq4_nl_q8_1_cuda;
        case GGML_TYPE_MXFP4: return mul_mat_vec_mxfp4_q8_1_cuda;
        case GGML_TYPE_IQ4_XS: return mul_mat_vec_iq4_xs_q8_1_cuda;
        case GGML_TYPE_TQ2_T: return mul_mat_vec_tq2_t_q8_1_cuda;
        case GGML_TYPE_TQK6: return mul_mat_vec_tqk6_q8_1_cuda;
        case GGML_TYPE_TQK7: return mul_mat_vec_tqk7_q8_1_cuda;
        case GGML_TYPE_TQP5: return mul_mat_vec_tqp5_q8_1_cuda;
        case GGML_TYPE_TQP6: return mul_mat_vec_tqp6_q8_1_cuda;
        case GGML_TYPE_TQP7: return mul_mat_vec_tqp7_q8_1_cuda;
        default: return iqk_get_mmvq_launcher(type);
    }
}

bool ggml_cuda_mmvq_type_supported(ggml_type type) {
    return get_mmvq_launcher(type) != nullptr;
}

static void ggml_cuda_op_mul_mat_vec_q_impl(ggml_backend_cuda_context & ctx, ggml_type type,
        const int64_t ne00, const int64_t ne0, const int64_t ne2,
        const int64_t nb02, const int64_t nb12, const int64_t nb2, const int64_t ids_nb0, const int64_t bias_nb1,
        const char * src0_dd_u, const char * src0_dd_g, const char * src1_ddq_i, float * dst_dd_i, const char * ids_data,
        const void * bias_u, const void * bias_g,
        const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
        const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, float beta, float beta_linear, cudaStream_t stream,
        const char * activation_map_data = nullptr) {

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    if (src1_ncols > MMVQ_MAX_NCOLS_PASCAL) {
        const int64_t src1_col_size = src1_padded_row_size/QK8_1*sizeof(block_q8_1);
        for (int64_t i = 0; i < src1_ncols; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, type, ne00, ne0, ne2, nb02, nb12, nb2, ids_nb0, bias_nb1,
                    src0_dd_u, src0_dd_g, src1_ddq_i + i*src1_col_size, dst_dd_i + i*nrows_dst, ids_data, bias_u, bias_g,
                    row_low, row_high, std::min<int64_t>(src1_ncols - i, MMVQ_MAX_BATCH_SIZE), src1_padded_row_size,
                    unary_op, limit, beta, beta_linear, stream, activation_map_data);
        }
        return;
    }
    if ((type == GGML_TYPE_IQ4_NT || type == GGML_TYPE_IQ3_NT) && src1_ncols > MMVQ_MAX_BATCH_SIZE) {
        const int64_t src1_col_size = src1_padded_row_size/QK8_1*sizeof(block_q8_1);
        const int64_t n0 = (src1_ncols + 1)/2;
        ggml_cuda_op_mul_mat_vec_q_impl(ctx, type, ne00, ne0, ne2, nb02, nb12, nb2, ids_nb0, bias_nb1,
                src0_dd_u, src0_dd_g, src1_ddq_i, dst_dd_i, ids_data, bias_u, bias_g,
                row_low, row_high, n0, src1_padded_row_size, unary_op, limit, beta, beta_linear, stream);
        ggml_cuda_op_mul_mat_vec_q_impl(ctx, type, ne00, ne0, ne2, nb02, nb12, nb2, ids_nb0, bias_nb1,
                src0_dd_u, src0_dd_g, src1_ddq_i + n0*src1_col_size, dst_dd_i + n0*nrows_dst, ids_data, bias_u, bias_g,
                row_low, row_high, src1_ncols - n0, src1_padded_row_size, unary_op, limit, beta, beta_linear, stream);
        return;
    }

    const size_t row_size = ggml_row_size(type, ne00);
    mmvq_args args{/* vx_u     */ src0_dd_u,
                   /* vx_g     */ src0_dd_g,
                   /* bias_u   */ bias_u,
                   /* bias_g   */ bias_g,
                   /* vy       */ src1_ddq_i,
                   /* dst      */ dst_dd_i,
                   /* ids_data */ ids_data,
                   /* activation_map_data */ activation_map_data,
                   /* ncols_x  */ int(ne00),
                   /* nrows_x  */ int(row_diff),
                   /* nrows_y  */ int(src1_padded_row_size),
                   /* ncols_y  */ int(src1_ncols),
                   /* nrows_dst*/ int(nrows_dst),
                   /* ne2      */ int(ne2),
                   /* nb02     */ uint64_t(nb02),
                   /* nb12     */ uint64_t(nb12),
                   /* nb2      */ uint64_t(nb2),
                   /* ids_nb0  */ uint64_t(ids_nb0),
                   /* bias_nb1 */ uint64_t(bias_nb1),
                   /* unary_op */ unary_op,
                   /* limit    */ limit > 1e-6f ? limit : INFINITY,
                   /* beta     */ beta,
                   /* beta_linear */ beta_linear,
                   row_size, row_size, uint64_t(nb02)
    };

    auto launch = get_mmvq_launcher(type);
    GGML_ASSERT(launch);
    launch(args, stream);
}

void ggml_cuda_moe_cache_mmv(ggml_backend_cuda_context & ctx, ggml_type type,
        const void * up, const void * gate, const void * activations_q8, const int32_t * slot_ids,
        const int32_t * activation_map, float * output, int64_t k, int64_t m,
        size_t expert_bytes, int32_t n_hits, int64_t padded_k,
        ggml_unary_op unary_op, float limit, cudaStream_t stream) {
    const int64_t q8_row_bytes = padded_k / QK8_1 * sizeof(block_q8_1);
    ggml_cuda_op_mul_mat_vec_q_impl(ctx, type, k, m, n_hits,
            (int64_t) expert_bytes, q8_row_bytes, m*sizeof(float), sizeof(int32_t), 0,
            (const char *) up, (const char *) gate, (const char *) activations_q8, output,
            (const char *) slot_ids, nullptr, nullptr, 0, m, 1, padded_k,
            unary_op, limit, 0.0f, 0.0f, stream, (const char *) activation_map);
}

void ggml_cuda_op_mul_mat_vec_q_3D(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src0->ne[2] == src1->ne[2] && src0->ne[2] == dst->ne[2]);

    const int64_t ne0 = dst->ne[0];

    const int64_t src1_row_size = ggml_row_size(GGML_TYPE_Q8_1, src1_padded_row_size);

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dst->ne[2],
        src0->nb[2], src1_row_size, dst->nb[2], 0, 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, nullptr, nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, 0.0f, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}

void ggml_cuda_op_mul_mat_vec_q_biased(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    if (bias) {
        if (bias->ne[0] != ne0) {
            printf("Oops: bias %s is %ld x %ld x %ld x %ld, dst %s is %ld x %ld x %ld x %ld\n",
                    bias->name, bias->ne[0], bias->ne[1], bias->ne[2], bias->ne[3],
                    dst->name, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
        }
        GGML_ASSERT(bias->ne[0] == ne0);
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        if (ggml_nrows(bias) != 1) {
            printf("Oops: bias %s is %ld x %ld x %ld x %ld\n", bias->name, bias->ne[0], bias->ne[1], bias->ne[2], bias->ne[3]);
        }
        GGML_ASSERT(ggml_nrows(bias) == 1);
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, 1, 0, 0, 0, 0, 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, nullptr, bias ? bias->data : nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, 0.0f, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}
void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {
    ggml_cuda_op_mul_mat_vec_q_biased(ctx, src0, src1, dst, nullptr, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high, src1_ncols,
            src1_padded_row_size, stream);
}

void ggml_cuda_op_mul_mat_vec_q_id(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && src1->ne[2] == 1);
    GGML_ASSERT(ids->ne[0] == dst->ne[2]);

    const int64_t ne0 = dst->ne[0];

    if (bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(bias->ne[0] == ne0);
        if (ids) {
            //GGML_ASSERT(bias->ne[1] == src0->ne[2]);
            GGML_ASSERT(bias->ne[2] == 1 && bias->ne[3] == 1);
        } else {
            GGML_ASSERT(ggml_nrows(bias) == 1);
        }
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dst->ne[2],
        src0->nb[2], src1->nb[2], dst->nb[2], ids->nb[0], bias ? bias->nb[1] : 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, (const char *)ids->data, bias ? bias->data : nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, 0.0f, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}

void ggml_cuda_op_fused_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, float beta, float beta_linear, cudaStream_t stream) {

    if (!bias_u && !bias_g) {
        GGML_ASSERT(ggml_cuda_mmvq_unary_supported(unary_op));
    } else {
        GGML_ASSERT(unary_op == GGML_UNARY_OP_SWIGLU_OAI || unary_op == GGML_UNARY_OP_SITU_GLU);
        GGML_ASSERT(bias_u && bias_g);
        GGML_ASSERT(bias_u->data && bias_g->data);
        GGML_ASSERT(bias_u->nb[1] == bias_g->nb[1]);
        GGML_ASSERT(bias_u->ne[0] == dst->ne[0]);
        GGML_ASSERT(bias_g->ne[0] == dst->ne[0]);
    }
    GGML_ASSERT(src0_dd_u && src0_dd_g);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->ne[1] == 1 && src1->ne[2] == 1);
    //if (ids && ids->ne[0] != dst->ne[2]) {
    //    printf("%s(%s->%s): unexpected situation\n", __func__, src0->name, dst->name);
    //    printf("  src0 = %ld x %ld x %ld x %ld\n", src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3]);
    //    printf("  src1 = %ld x %ld x %ld x %ld\n", src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
    //    printf("   ids = %ld x %ld x %ld x %ld\n", ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3]);
    //    printf("   dst = %ld x %ld x %ld x %ld\n", dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    //    GGML_ABORT("Fatal error");
    //}

    const int64_t ne0 = dst->ne[0];

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dst->ne[2],
        src0->nb[2], src1->nb[2], dst->nb[2], ids ? ids->nb[0] : 0, bias_u ? bias_u->nb[1] : 0,
        src0_dd_u, src0_dd_g, src1_ddq_i, dst_dd_i, ids ? (const char *)ids->data : nullptr,
        bias_u ? bias_u->data : nullptr, bias_g ? bias_g->data : nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, unary_op, limit, beta, beta_linear, stream);

    GGML_UNUSED(src1_ddf_i);
}


bool ggml_cuda_op_mul_mat_vec_nt_dual(const ggml_tensor * src0_u, const ggml_tensor * src0_g, const ggml_tensor * src1,
        const char * src1_ddq, float * dst_u, float * dst_g, int64_t src1_padded_row_size, cudaStream_t stream) {
    if (src0_u->type != src0_g->type || (src0_u->type != GGML_TYPE_IQ4_NT && src0_u->type != GGML_TYPE_IQ3_NT)) return false;
    if (src0_u->ne[0] != src0_g->ne[0] || src0_u->ne[1] != src0_g->ne[1] || src1->ne[1] > MMVQ_MAX_BATCH_SIZE || src1->ne[1] < 1) return false;
    mmvq_args args{ src0_u->data,
                    src0_g->data,
                    nullptr,
                    nullptr,
                    src1_ddq,
                    dst_u,
                    nullptr,
                    nullptr,
                    int(src0_u->ne[0]),
                    int(src0_u->ne[1]),
                    int(src1_padded_row_size),
                    int(src1->ne[1]),
                    int(src0_u->ne[1]),
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    GGML_UNARY_OP_COUNT,
                    INFINITY,
                    0.0f,
                    0.0f
    };
    args.row_size_u = src0_u->nb[1];
    args.row_size_g = src0_g->nb[1];
    args.gate_nb2 = src0_g->nb[2];
    args.dst_g = dst_g;
    iqk_get_mmvq_launcher(src0_u->type)(args, stream);
    return true;
}

bool ggml_cuda_op_mul_mat_vec_nt_dual_id(const ggml_tensor * src0_u, const ggml_tensor * src0_g, const ggml_tensor * ids,
        const char * src1_ddq, int64_t src1_nb2, float * dst_u, float * dst_g, int64_t dst_nb2, int64_t src1_padded_row_size, cudaStream_t stream) {
    if (src0_u->type != src0_g->type || (src0_u->type != GGML_TYPE_IQ4_NT && src0_u->type != GGML_TYPE_IQ3_NT)) return false;
    if (!ggml_are_same_shape(src0_u, src0_g) || src0_u->nb[2] != src0_g->nb[2]) return false;
    mmvq_args args{ src0_u->data,
                    src0_g->data,
                    nullptr,
                    nullptr,
                    src1_ddq,
                    dst_u,
                    (const char *)ids->data,
                    nullptr,
                    int(src0_u->ne[0]),
                    int(src0_u->ne[1]),
                    int(src1_padded_row_size),
                    1,
                    int(src0_u->ne[1]),
                    int(ids->ne[0]),
                    uint64_t(src0_u->nb[2]),
                    uint64_t(src1_nb2),
                    uint64_t(dst_nb2),
                    uint64_t(ids->nb[0]),
                    0,
                    GGML_UNARY_OP_COUNT,
                    INFINITY,
                    0.0f,
                    0.0f
    };
    args.row_size_u = src0_u->nb[1];
    args.row_size_g = src0_g->nb[1];
    args.gate_nb2 = src0_g->nb[2];
    args.dst_g = dst_g;
    iqk_get_mmvq_launcher(src0_u->type)(args, stream);
    return true;
}

void ggml_cuda_batch_mmvq_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * bias) {
    const bool fused = dst->op == GGML_OP_MOE_FUSED_UP_GATE;
    const auto * w = dst->src[0];
    const auto * gate = fused && dst->src[1] ? dst->src[1] : w;
    const auto * x = dst->src[fused ? 2 : 1];
    const auto * ids = dst->src[fused ? 3 : 2];
    auto stream = ctx.stream();
    const int padded = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
    const size_t qrow = ggml_row_size(GGML_TYPE_Q8_1, padded);
    const int nrows = ggml_nrows(x);
    ggml_cuda_pool_alloc<char> q(ctx.pool(), qrow*nrows);
    quantize_row_q8_1_cuda((const float *)x->data, q.get(), x->ne[0], nrows, 1, padded, w->type, stream);
    const char * up = (const char *)w->data;
    if (fused && !dst->src[1]) up += dst->ne[0]*w->nb[1];
    const auto * params = (const float *)dst->op_params;
    mmvq_args args{up, fused ? gate->data : nullptr, bias ? bias->data : nullptr, nullptr, q.get(), (float *)dst->data, (const char *)ids->data, nullptr,
        int(x->ne[0]), int(dst->ne[0]), padded, 1, int(dst->ne[0]), int(ids->ne[0]),
        w->nb[2], x->ne[1] == 1 ? 0 : qrow, dst->nb[1], ids->nb[0], bias ? bias->nb[1] : 0,
        fused ? (ggml_unary_op)dst->op_params[0] : GGML_UNARY_OP_COUNT, params[1] > 1e-6f ? params[1] : INFINITY, params[2], params[3],
        w->nb[1], gate->nb[1], gate->nb[2], int(dst->ne[2]),
        x->ne[1] > 1 && x->ne[1] < ids->ne[0] ? int(x->ne[1]) : 0,
        ids->nb[1], qrow*x->ne[1], dst->nb[2]};
    // Every launcher skips slots whose SER expert id is negative (dropped expert), so the
    // corresponding dst rows would otherwise keep uninitialized/stale data. That is not merely
    // cosmetic: the combine step multiplies those rows by a zero routing weight, and 0 * NaN
    // (or 0 * Inf) propagates NaN. The non-batched fallback below zeroes dst for the same reason.
    // With the ADD_ID fusion dst aliases the ADD_ID output (the fusion requires next->data ==
    // dst->data), so this single memset also clears the fused destination that add-id.cu would
    // have zero-filled on its own.
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    get_mmvq_launcher(w->type)(args, stream);
    CUDA_CHECK(cudaGetLastError());
}
