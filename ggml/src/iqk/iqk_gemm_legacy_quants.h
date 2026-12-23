#pragma once

#include "iqk_common.h"

#ifdef IQK_IMPLEMENT

#include <array>
#include <utility>

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16);

void iqk_gemm_legacy_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step);

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x);

#ifdef __x86_64__
extern "C" void iqk_test_gemm_mxfp4_r8(int n, const void * vx, size_t bx,
                                       const DataInfo& info, int nrc_x, int nrc_y);
extern "C" void iqk_test_gemm_iq3_ks_r16(int n, const void * vx, size_t bx,
                                         const DataInfo& info, int nrc_x, int nrc_y);
#endif

#endif
