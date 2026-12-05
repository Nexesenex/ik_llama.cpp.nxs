//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "iqk_mmvq.cuh"
#include "iqk_mmvq_templates.cuh"

mmvq_launcher iqk_get_mmvq_launcher(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_BN: return mul_mat_vec_iq1_bn_q8_1_cuda;
        case GGML_TYPE_IQ2_BN: return mul_mat_vec_iq2_bn_q8_1_cuda;
        case GGML_TYPE_PQ2_0: return mul_mat_vec_pq2_0_q8_1_cuda;
        case GGML_TYPE_IQ2_K: return mul_mat_vec_iq2_k_q8_1_cuda;
        case GGML_TYPE_IQ3_K: return mul_mat_vec_iq3_k_q8_1_cuda;
        case GGML_TYPE_IQ2_KL: return mul_mat_vec_iq2_kl_q8_1_cuda;
        case GGML_TYPE_IQ3_KS: return mul_mat_vec_iq3_ks_q8_1_cuda;
        case GGML_TYPE_IQ4_K: return mul_mat_vec_iq4_k_q8_1_cuda;
        case GGML_TYPE_IQ4_KS: return mul_mat_vec_iq4_ks_q8_1_cuda;
        case GGML_TYPE_NVFP4_KS: return mul_mat_vec_nvfp4_ks_q8_1_cuda;
        case GGML_TYPE_IQ4_KSS: return mul_mat_vec_iq4_kss_q8_1_cuda;
        case GGML_TYPE_IQ4_NT: return mul_mat_vec_iq4_nt_q8_1_cuda;
        case GGML_TYPE_IQ3_NT: return mul_mat_vec_iq3_nt_q8_1_cuda;
        case GGML_TYPE_IQ1_KT: return mul_mat_vec_iq1_kt_q8_1_cuda;
        case GGML_TYPE_IQ2_KT: return mul_mat_vec_iq2_kt_q8_1_cuda;
        case GGML_TYPE_IQ3_KT: return mul_mat_vec_iq3_kt_q8_1_cuda;
        case GGML_TYPE_IQ4_KT: return mul_mat_vec_iq4_kt_q8_1_cuda;
        case GGML_TYPE_IQ2_KS: return mul_mat_vec_iq2_ks_q8_1_cuda;
        case GGML_TYPE_IQ5_K: return mul_mat_vec_iq5_k_q8_1_cuda;
        case GGML_TYPE_IQ5_KS: return mul_mat_vec_iq5_ks_q8_1_cuda;
        case GGML_TYPE_IQ6_K: return mul_mat_vec_iq6_k_q8_1_cuda;
        case GGML_TYPE_IQ2_K_R4: return mul_mat_vec_iq2_k_r4_q8_1_cuda;
        case GGML_TYPE_MXFP4_R8: return mul_mat_vec_mxfp4_r8_q8_1_cuda;
        case GGML_TYPE_IQ3_K_R4: return mul_mat_vec_iq3_k_r4_q8_1_cuda;
        case GGML_TYPE_Q3_K_R4: return mul_mat_vec_q3_k_r4_q8_1_cuda;
        case GGML_TYPE_IQ3_S_R4: return mul_mat_vec_iq3_s_r4_q8_1_cuda;
        case GGML_TYPE_IQ2_S_R4: return mul_mat_vec_iq2_s_r4_q8_1_cuda;
        case GGML_TYPE_IQ3_XXS_R4: return mul_mat_vec_iq3_xxs_r4_q8_1_cuda;
        case GGML_TYPE_IQ4_K_R4: return mul_mat_vec_iq4_k_r4_q8_1_cuda;
        case GGML_TYPE_IQ4_KS_R4: return mul_mat_vec_iq4_ks_r4_q8_1_cuda;
        case GGML_TYPE_IQ5_K_R4: return mul_mat_vec_iq5_k_r4_q8_1_cuda;
        case GGML_TYPE_IQ5_KS_R4: return mul_mat_vec_iq5_ks_r4_q8_1_cuda;
        case GGML_TYPE_IQ1_S_R4: return mul_mat_vec_iq1_s_r4_q8_1_cuda;
        case GGML_TYPE_IQ1_M_R4: return mul_mat_vec_iq1_m_r4_q8_1_cuda;
        case GGML_TYPE_IQ3_KS_R16: return mul_mat_vec_iq3ks_r16_q8_1_cuda;
        case GGML_TYPE_IQ4_KS_R16: return mul_mat_vec_iq4_ks_r16_q8_1_cuda;
        case GGML_TYPE_IQ5_KS_R16: return mul_mat_vec_iq5_ks_r16_q8_1_cuda;
        default:
            return nullptr;
    }
}
