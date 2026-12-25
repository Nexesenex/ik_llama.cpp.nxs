//
// Copyright (C) 2026 Nexesenex
// MIT license
// SPDX-License-Identifier: MIT
//
// Bit-exact CUDA legacy GGUF quants (RN intrinsics, no FMA; host sigma2 in CPU order),
// base family file: Q8_0, Q6_0, Q6_1, Q5_0, Q4_0, Q5_1, Q4_1 (kernels + drivers here) plus
// the shared helpers (qleg-encoder.cuh) used by qk-encoder.cu and iq-encoder.cu.
// Family entry ggml_cuda_quantize_qleg(), routed from kt-encoder.cu like Joel's KS entry.
// All plain encoders replay the CPU weighted-OLS refs in one thread per block;
// Q8_0 uses its own fudge factor and a weighted-LS imatrix path.

#include "qleg-encoder.cuh"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <algorithm>
#include <vector>
#include <mutex>

#include "../ggml-quants.h"


// --- kernels ---

// 5th-bit qh bitmap + nibble pack for one-thread-per-block Q5 kernels
// (L in [0,31]).
static __device__ void pack_q5_qh_device(const uint8_t * L, uint8_t * qs, uint8_t * qh) {
    uint32_t bits = 0;
    for (int j = 0; j < 16; ++j) {
        const uint8_t xi0 = L[j];
        const uint8_t xi1 = L[j + 16];
        qs[j] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
        bits |= ((uint32_t)((xi0 & 0x10u) >> 4)) << (j + 0);
        bits |= ((uint32_t)((xi1 & 0x10u) >> 4)) << (j + 16);
    }
    qh[0] = (uint8_t)(bits >>  0);
    qh[1] = (uint8_t)(bits >>  8);
    qh[2] = (uint8_t)(bits >> 16);
    qh[3] = (uint8_t)(bits >> 24);
}

// Plain kernels: one thread per quant block, so the weighted-OLS accumulators
// follow the exact CPU summation order. Fudge scales the stored d only; the
// codes (and Q4_1/Q5_1 m) are computed from the un-fudged scale.

// --- Q8_0 (quantize_row_q8_0_ref: w = v*v, roundf codes) ---
static __global__ void quantize_q8_0_kernel(
        const float * __restrict__ x, void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK8_0;

    // MAX() scan from the ref (NaN-propagating, unlike fmaxf).
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        const float av = fabsf(xb[j]);
        amax = amax > av ? amax : av;
    }

    // __fdiv_rn for exact rounding under -use_fast_math; 1-ulp flips roundf() on k+0.5 ties.
    const float d  = __fdiv_rn(amax, 127.0f);
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    block_q8_0 * y = (block_q8_0 *)vy;

    // CPU order: j ascending, each w*q*v / w*q*q term rounded separately.
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        const float v = xb[j];
        const float q = roundf(__fmul_rn(v, id));
        const float w = __fmul_rn(v, v);
        sumqx = __fadd_rn(sumqx, __fmul_rn(__fmul_rn(w, q), v));
        sumq2 = __fadd_rn(sumq2, __fmul_rn(__fmul_rn(w, q), q));
        y[ib].qs[j] = (int8_t)q;
    }

    // Raw-bit copy (ushort assignment would corrupt bits, e.g. 0x29f2->0x713e).
    // Bit-twiddle (not hardware RN) so NaN payloads match ggml_compute_fp32_to_fp16.
    // CPU evaluates fudge*sumqx/sumq2 as (fudge*sumqx)/sumq2.
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
            ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)
            : __fmul_rn(fudge, d)));
}

// --- Q4_0 (quantize_row_q4_0_ref: w = v*v, MAX(15, ...) truncation) ---
static __global__ void quantize_q4_0_kernel(
        const float * __restrict__ x, void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK4_0;

    // Argmax |x|, first occurrence wins |x| ties (fixes the sign of d).
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < QK4_0; ++j) {
        const float v = xb[j];
        const float av = fabsf(v);
        if (amax < av) {
            amax = av;
            max  = v;
        }
    }

    const float d  = __fdiv_rn(max, -8.0f);
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t L[QK4_0];
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK4_0/2; ++j) {
        const float v0 = xb[j];
        const float v1 = xb[j + QK4_0/2];

        // MIN(15, (int8_t)(x*id + 8.5f)): truncation toward zero, then clamp.
        const int t0 = (int)__fadd_rn(__fmul_rn(v0, id), 8.5f);
        const int t1 = (int)__fadd_rn(__fmul_rn(v1, id), 8.5f);
        const int xi0 = t0 > 15 ? 15 : t0;
        const int xi1 = t1 > 15 ? 15 : t1;

        const float q0 = (float)(xi0 - 8);
        const float q1 = (float)(xi1 - 8);
        const float w0 = __fmul_rn(v0, v0);
        const float w1 = __fmul_rn(v1, v1);
        // CPU groups each pair: sum += w0*q0*v0 + w1*q1*v1.
        const float p0 = __fmul_rn(__fmul_rn(w0, q0), v0);
        const float p1 = __fmul_rn(__fmul_rn(w1, q1), v1);
        sumqx = __fadd_rn(sumqx, __fadd_rn(p0, p1));
        const float r0 = __fmul_rn(__fmul_rn(w0, q0), q0);
        const float r1 = __fmul_rn(__fmul_rn(w1, q1), q1);
        sumq2 = __fadd_rn(sumq2, __fadd_rn(r0, r1));

        L[j]           = (uint8_t)xi0;
        L[j + QK4_0/2] = (uint8_t)xi1;
    }

    block_q4_0 * y = (block_q4_0 *)vy;
    pack_q4_nibbles_device(L, y[ib].qs);
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
            ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)   // raw bits, see Q8_0 kernel
            : __fmul_rn(fudge, d)));
}

// --- Q5_0 (quantize_row_q5_0_ref: w = v*v, MAX(31, ...) truncation) ---
static __global__ void quantize_q5_0_kernel(
        const float * __restrict__ x, void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK5_0;

    // Argmax |x|, first occurrence wins |x| ties (fixes the sign of d).
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < QK5_0; ++j) {
        const float v = xb[j];
        const float av = fabsf(v);
        if (amax < av) {
            amax = av;
            max  = v;
        }
    }

    const float d  = __fdiv_rn(max, -16.0f);
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t L[QK5_0];
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float v0 = xb[j];
        const float v1 = xb[j + QK5_0/2];

        // MIN(31, (int8_t)(x*id + 16.5f)): truncation toward zero, then clamp.
        const int t0 = (int)__fadd_rn(__fmul_rn(v0, id), 16.5f);
        const int t1 = (int)__fadd_rn(__fmul_rn(v1, id), 16.5f);
        const int xi0 = t0 > 31 ? 31 : t0;
        const int xi1 = t1 > 31 ? 31 : t1;

        const float q0 = (float)(xi0 - 16);
        const float q1 = (float)(xi1 - 16);
        const float w0 = __fmul_rn(v0, v0);
        const float w1 = __fmul_rn(v1, v1);
        const float p0 = __fmul_rn(__fmul_rn(w0, q0), v0);
        const float p1 = __fmul_rn(__fmul_rn(w1, q1), v1);
        sumqx = __fadd_rn(sumqx, __fadd_rn(p0, p1));
        const float r0 = __fmul_rn(__fmul_rn(w0, q0), q0);
        const float r1 = __fmul_rn(__fmul_rn(w1, q1), q1);
        sumq2 = __fadd_rn(sumq2, __fadd_rn(r0, r1));

        L[j]           = (uint8_t)xi0;
        L[j + QK5_0/2] = (uint8_t)xi1;
    }

    block_q5_0 * y = (block_q5_0 *)vy;
    pack_q5_qh_device(L, y[ib].qs, y[ib].qh);
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
            ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)   // raw bits, see Q8_0 kernel
            : __fmul_rn(fudge, d)));
}

// --- Q5_1 (quantize_row_q5_1_ref: w = v*v, no clamp) ---
static __global__ void quantize_q5_1_kernel(
        const float * __restrict__ x, void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK5_1;

    float min = FLT_MAX, max = -FLT_MAX;
    for (int j = 0; j < QK5_1; ++j) {
        const float v = xb[j];
        if (v < min) min = v;
        if (v > max) max = v;
    }

    const float d  = __fdiv_rn(__fsub_rn(max, min), 31.0f);
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t L[QK5_1];
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float v0 = xb[j];
        const float v1 = xb[j + QK5_1/2];
        const float vm0 = __fsub_rn(v0, min);
        const float vm1 = __fsub_rn(v1, min);

        // (x-min)*id + 0.5f truncation toward zero, no clamp (matches ref).
        const int t0 = (int)__fadd_rn(__fmul_rn(vm0, id), 0.5f);
        const int t1 = (int)__fadd_rn(__fmul_rn(vm1, id), 0.5f);
        const uint32_t xi0 = (uint32_t)t0;
        const uint32_t xi1 = (uint32_t)t1;

        const float q0 = (float)xi0;
        const float q1 = (float)xi1;
        const float w0 = __fmul_rn(v0, v0);
        const float w1 = __fmul_rn(v1, v1);
        const float p0 = __fmul_rn(__fmul_rn(w0, q0), vm0);
        const float p1 = __fmul_rn(__fmul_rn(w1, q1), vm1);
        sumqx = __fadd_rn(sumqx, __fadd_rn(p0, p1));
        const float r0 = __fmul_rn(__fmul_rn(w0, q0), q0);
        const float r1 = __fmul_rn(__fmul_rn(w1, q1), q1);
        sumq2 = __fadd_rn(sumq2, __fadd_rn(r0, r1));

        L[j]           = (uint8_t)xi0;
        L[j + QK5_1/2] = (uint8_t)xi1;
    }

    block_q5_1 * y = (block_q5_1 *)vy;
    // Raw bits via twiddle (see Q8_0 kernel) so NaN payloads match CPU.
    // Fudge scales the stored d only; m and the codes stay unchanged.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
                    ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)
                    : __fmul_rn(fudge, d))),
                              __ushort_as_half(fp32_to_fp16_ggml(min)));
    pack_q5_qh_device(L, y[ib].qs, y[ib].qh);
}

// --- Q4_1 (quantize_row_q4_1_ref: w = v*v, MIN(15)) ---
static __global__ void quantize_q4_1_kernel(
        const float * __restrict__ x, void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK4_1;

    float min = FLT_MAX, max = -FLT_MAX;
    for (int j = 0; j < QK4_1; ++j) {
        const float v = xb[j];
        if (v < min) min = v;
        if (v > max) max = v;
    }

    const float d  = __fdiv_rn(__fsub_rn(max, min), 15.0f);
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t L[QK4_1];
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK4_1/2; ++j) {
        const float v0 = xb[j];
        const float v1 = xb[j + QK4_1/2];
        const float vm0 = __fsub_rn(v0, min);
        const float vm1 = __fsub_rn(v1, min);

        // MIN(15, (int8_t)((x-min)*id + 0.5f)) truncation toward zero.
        const int t0 = (int)__fadd_rn(__fmul_rn(vm0, id), 0.5f);
        const int t1 = (int)__fadd_rn(__fmul_rn(vm1, id), 0.5f);
        const uint32_t xi0 = (uint32_t)(t0 > 15 ? 15 : t0);
        const uint32_t xi1 = (uint32_t)(t1 > 15 ? 15 : t1);

        const float q0 = (float)xi0;
        const float q1 = (float)xi1;
        const float w0 = __fmul_rn(v0, v0);
        const float w1 = __fmul_rn(v1, v1);
        const float p0 = __fmul_rn(__fmul_rn(w0, q0), vm0);
        const float p1 = __fmul_rn(__fmul_rn(w1, q1), vm1);
        sumqx = __fadd_rn(sumqx, __fadd_rn(p0, p1));
        const float r0 = __fmul_rn(__fmul_rn(w0, q0), q0);
        const float r1 = __fmul_rn(__fmul_rn(w1, q1), q1);
        sumq2 = __fadd_rn(sumq2, __fadd_rn(r0, r1));

        L[j]           = (uint8_t)xi0;
        L[j + QK4_1/2] = (uint8_t)xi1;
    }

    block_q4_1 * y = (block_q4_1 *)vy;
    // Raw bits via twiddle (see Q8_0 kernel) so NaN payloads match CPU.
    // Fudge scales the stored d only; m and the codes stay unchanged.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
                    ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)
                    : __fmul_rn(fudge, d))),
                              __ushort_as_half(fp32_to_fp16_ggml(min)));
    pack_q4_nibbles_device(L, y[ib].qs);
}

// --- Q8_0 imatrix (weighted LS over plain signed codes; w=qw*sqrt(sigma2+x*x)) ---
static __global__ void quantize_q8_0_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK8_0;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK8_0;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK8_0];
    imatrix_weights_device(xb, qb, s2, weight, QK8_0);

    // MAX() scan from quantize_row_q8_0_impl (NaN-propagating, unlike fmaxf).
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        const float av = fabsf(xb[j]);
        amax = amax > av ? amax : av;
    }
    const float d0  = __fdiv_rn(amax, 127.0f);
    const float id0 = d0 ? __fdiv_rn(1.0f, d0) : 0.0f;

    block_q8_0 * y = (block_q8_0 *)vy;
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        const float v = xb[j];
        const int8_t q = (int8_t) roundf(__fmul_rn(v, id0));
        const float qf = (float)q;
        y[ib].qs[j] = q;
        sumqx = __fadd_rn(sumqx, __fmul_rn(__fmul_rn(weight[j], qf), v));
        sumq2 = __fadd_rn(sumq2, __fmul_rn(__fmul_rn(weight[j], qf), qf));
    }

    // Fudge scales the stored d only; codes stay based on the un-fudged d0.
    // CPU evaluates fudge*sumqx/sumq2 as (fudge*sumqx)/sumq2.
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(sumq2 > 0.0f
            ? __fdiv_rn(__fmul_rn(fudge, sumqx), sumq2)
            : __fmul_rn(fudge, d0)));
}

// --- Removable Q4_0 imatrix kernel (one thread/block; base keeps chunk indexing exact) ---
static __global__ void quantize_q4_0_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK4_0;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK4_0;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK4_0];
    int8_t L[QK4_0];
    imatrix_weights_device(xb, qb, s2, weight, QK4_0);

    const float d = make_qx_quants_device(QK4_0, 8, xb, L, weight);

    block_q4_0 * y = (block_q4_0 *)vy;
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d)));
    pack_q4_nibbles_device((const uint8_t *)L, y[ib].qs);
}

// --- Q4_1 imatrix via make_qkx3 (nmax=15) ---
static __global__ void quantize_q4_1_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK4_1;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK4_1;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK4_1];
    uint8_t L[QK4_1], Laux[QK4_1];
    imatrix_weights_device(xb, qb, s2, weight, QK4_1);

    float the_min;
    const float d = make_qkx3_quants_device(QK4_1, 15, xb, weight, L, &the_min, Laux, -0.9f, 0.05f, 36, false);

    block_q4_1 * y = (block_q4_1 *)vy;
    // Bit-twiddle FP16 (NaN payload is CPU-vendor semantics).
    // Fudge scales the stored d only; m and the codes stay unchanged.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d))),
                              __ushort_as_half(fp32_to_fp16_ggml(-the_min)));
    pack_q4_nibbles_device(L, y[ib].qs);
}

        // --- Removable Q5_0 imatrix (nmax=16 + qh bitmap) ---
static __global__ void quantize_q5_0_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK5_0;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK5_0;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK5_0];
    int8_t L[QK5_0];
    imatrix_weights_device(xb, qb, s2, weight, QK5_0);

    const float d = make_qx_quants_device(QK5_0, 16, xb, L, weight);

    block_q5_0 * y = (block_q5_0 *)vy;
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d)));

    pack_q5_qh_device((const uint8_t *)L, y[ib].qs, y[ib].qh);
}

// --- Q5_1 imatrix via make_qkx3 (nmax=31) ---
static __global__ void quantize_q5_1_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK5_1;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK5_1;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK5_1];
    uint8_t L[QK5_1], Laux[QK5_1];
    imatrix_weights_device(xb, qb, s2, weight, QK5_1);

    float the_min;
    const float d = make_qkx3_quants_device(QK5_1, 31, xb, weight, L, &the_min, Laux, -0.9f, 0.05f, 36, false);

    block_q5_1 * y = (block_q5_1 *)vy;
    // bit-twiddle FP16 (see Q4_1 imatrix kernel): NaN-scale payload must match.
    // Fudge scales the stored d only; m and the codes stay unchanged.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d))),
                              __ushort_as_half(fp32_to_fp16_ggml(-the_min)));

    pack_q5_qh_device(L, y[ib].qs, y[ib].qh);
}

// Q6 low nibbles + 2-bit qh pack (L in [0,63]), shared by imatrix/OLS kernels.
static __device__ void pack_q6_0_device(const int8_t * L, block_q6_0 * y, int64_t ib) {
    for (int j = 0; j < QK6_0/2; ++j) {
        const uint8_t xi0 = (uint8_t)L[j];
        const uint8_t xi1 = (uint8_t)L[j + QK6_0/2];
        y[ib].qs[j] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
    }
    for (int k = 0; k < QK6_0/4; ++k) {
        const uint8_t a0 = (uint8_t)L[k];
        const uint8_t a1 = (uint8_t)L[k + QK6_0/2];
        const uint8_t b0 = (uint8_t)L[k + QK6_0/4];
        const uint8_t b1 = (uint8_t)L[k + 3*(QK6_0/4)];
        y[ib].qh[k] = (uint8_t)((a0 >> 4) | ((a1 >> 4) << 2)
                              | (((b0 >> 4) | ((b1 >> 4) << 2)) << 4));
    }
}

// --- Q6_0 imatrix (nmax=32, 2-bit qh) ---
static __global__ void quantize_q6_0_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK6_0;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK6_0;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK6_0];
    int8_t L[QK6_0];
    imatrix_weights_device(xb, qb, s2, weight, QK6_0);

    const float d = make_qx_quants_device(QK6_0, 32, xb, L, weight);

    block_q6_0 * y = (block_q6_0 *)vy;
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d)));

    pack_q6_0_device(L, y, ib);
}

// --- Q6_0 OLS kernel (w=x*x, make_qx+fudge) ---
static __global__ void quantize_q6_0_ols_kernel(
        const float * __restrict__ x,
        void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK6_0;

    float weight[QK6_0];
    int8_t L[QK6_0];
    for (int j = 0; j < QK6_0; ++j) {
        weight[j] = __fmul_rn(xb[j], xb[j]);
    }

    const float d = make_qx_quants_device(QK6_0, 32, xb, L, weight);

    block_q6_0 * y = (block_q6_0 *)vy;
    y[ib].d = __ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d)));

    pack_q6_0_device(L, y, ib);
}

// Q6 low nibbles + 2-bit qh pack for uint8_t L in [0,63] (Q6_1 kernels).
// Same geometry as pack_q6_0_device; L element type differs (uint8_t).
static __device__ void pack_q6_1_device(const uint8_t * L, block_q6_1 * y, int64_t ib) {
    for (int j = 0; j < QK6_1/2; ++j) {
        const uint8_t xi0 = L[j];
        const uint8_t xi1 = L[j + QK6_1/2];
        y[ib].qs[j] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
    }
    for (int k = 0; k < QK6_1/4; ++k) {
        const uint8_t a0 = L[k];
        const uint8_t a1 = L[k + QK6_1/2];
        const uint8_t b0 = L[k + QK6_1/4];
        const uint8_t b1 = L[k + 3*(QK6_1/4)];
        y[ib].qh[k] = (uint8_t)((a0 >> 4) | ((a1 >> 4) << 2)
                              | (((b0 >> 4) | ((b1 >> 4) << 2)) << 4));
    }
}

// --- Q6_1 plain (quantize_row_q6_1_ref replay: min/max, OLS w=v*v, fudge fallback) ---
// One thread per block, serial CPU order, RN intrinsics only (never fuse).
static __global__ void quantize_q6_1_kernel(
        const float * __restrict__ x,
        void * __restrict__ vy, const int64_t nblocks, const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const float * xb = x + ib*QK6_1;

    float bmin = FLT_MAX;
    float bmax = -FLT_MAX;
    for (int j = 0; j < QK6_1; ++j) {
        const float v = xb[j];
        if (v < bmin) bmin = v;
        if (v > bmax) bmax = v;
    }

    const float d0 = __fdiv_rn(__fsub_rn(bmax, bmin), 63.0f);
    const float id = d0 ? __fdiv_rn(1.0f, d0) : 0.0f;

    uint8_t L[QK6_1];
    // Joint (d, m) least-squares refit, same double order as quantize_row_q6_1_ref.
    double sumw = 0.0, sumwq = 0.0, sumwq2 = 0.0, sumwx = 0.0, sumwxq = 0.0;
    for (int j = 0; j < QK6_1/2; ++j) {
        const float v0 = xb[j];
        const float v1 = xb[j + QK6_1/2];
        const float x0 = __fmul_rn(__fsub_rn(v0, bmin), id);
        const float x1 = __fmul_rn(__fsub_rn(v1, bmin), id);

        // MIN(63, (int)(x + 0.5f)) truncation toward zero, no lower clamp (matches ref).
        int c0 = (int32_t)__fadd_rn(x0, 0.5f);
        int c1 = (int32_t)__fadd_rn(x1, 0.5f);
        c0 = c0 > 63 ? 63 : c0;
        c1 = c1 > 63 ? 63 : c1;
        L[j] = (uint8_t)c0;
        L[j + QK6_1/2] = (uint8_t)c1;

        const double w0 = __dmul_rn((double)v0, (double)v0);
        const double w1 = __dmul_rn((double)v1, (double)v1);
        const double q0 = (double)(uint8_t)c0;
        const double q1 = (double)(uint8_t)c1;
        sumw   = __dadd_rn(sumw,   __dadd_rn(w0, w1));
        sumwq  = __dadd_rn(sumwq,  __dadd_rn(__dmul_rn(w0, q0), __dmul_rn(w1, q1)));
        sumwq2 = __dadd_rn(sumwq2, __dadd_rn(__dmul_rn(__dmul_rn(w0, q0), q0),
                                             __dmul_rn(__dmul_rn(w1, q1), q1)));
        sumwx  = __dadd_rn(sumwx,  __dadd_rn(__dmul_rn(w0, (double)v0), __dmul_rn(w1, (double)v1)));
        sumwxq = __dadd_rn(sumwxq, __dadd_rn(__dmul_rn(__dmul_rn(w0, q0), (double)v0),
                                             __dmul_rn(__dmul_rn(w1, q1), (double)v1)));
    }

    double dfinal, mfinal;
    const double D = __dsub_rn(__dmul_rn(sumw, sumwq2), __dmul_rn(sumwq, sumwq));
    if (D > 0.0) {
        dfinal = __ddiv_rn(__dsub_rn(__dmul_rn(sumw, sumwxq), __dmul_rn(sumwq, sumwx)), D);
        mfinal = __ddiv_rn(__dsub_rn(__dmul_rn(sumwq2, sumwx), __dmul_rn(sumwq, sumwxq)), D);
    } else {
        dfinal = (double)__fmul_rn(fudge, d0);
        mfinal = (double)bmin;
    }

    block_q6_1 * y = (block_q6_1 *)vy;
    // bit-twiddle FP16 (see Q5_1 imatrix kernel): NaN-scale payload must match.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(__double2float_rn(dfinal))),
                              __ushort_as_half(fp32_to_fp16_ggml(__double2float_rn(mfinal))));

    pack_q6_1_device(L, y, ib);
}

// --- Q6_1 imatrix via make_qkx3 (nmax=63, fudge) ---
static __global__ void quantize_q6_1_imatrix_kernel(
        const float * __restrict__ x, const float * __restrict__ qw, const float * __restrict__ sigma2,
        void * __restrict__ vy, const int64_t base, const int64_t nblocks, const int32_t blocks_per_row,
        const float fudge) {
    const int64_t ib = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (ib >= nblocks) {
        return;
    }
    const int64_t gb = base + ib;
    const float * xb = x + ib*QK6_1;
    const float * qb = qw + (int32_t)(gb % blocks_per_row)*QK6_1;
    const float s2   = sigma2[gb / blocks_per_row];

    float weight[QK6_1];
    uint8_t L[QK6_1], Laux[QK6_1];
    imatrix_weights_device(xb, qb, s2, weight, QK6_1);

    float the_min;
    const float d = make_qkx3_quants_device(QK6_1, 63, xb, weight, L, &the_min, Laux, -0.9f, 0.05f, 36, false);

    block_q6_1 * y = (block_q6_1 *)vy;
    // bit-twiddle FP16 (see Q5_1 imatrix kernel): NaN-scale payload must match.
    y[ib].dm = __halves2half2(__ushort_as_half(fp32_to_fp16_ggml(__fmul_rn(fudge, d))),
                              __ushort_as_half(fp32_to_fp16_ggml(-the_min)));

    pack_q6_1_device(L, y, ib);
}

// Shared chunked driver. block_size > 0 launches one thread per quant block
// (all current legacy encoders use 256); block_size = 0 keeps the legacy
// warp-per-block launch shape (qk threads, grid-stride kernels).
// ~128 MiB F32 chunks bound VRAM use.
size_t ggml_cuda_quantize_generic(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        int64_t qk, size_t blk_size, quantize_kernel_t kernel, const char * name, float fudge, int block_size) {
    GGML_ASSERT(nrows > 0);
    GGML_ASSERT(n_per_row % qk == 0);

    const int64_t nblocks_total = nrows*(n_per_row/qk);

    int n_devices = 0;
    if (cudaGetDeviceCount(&n_devices) != cudaSuccess || n_devices == 0) {
        return 0;
    }
    // Runs on the ambient CUDA device selected by the ggml_cuda_quantize
    // dispatcher (ggml_cuda_set_device); device 0 when called directly.

    // Chunked ~128 MiB F32 input so large tensors avoid huge VRAM allocs.
    const int64_t chunk_blocks = std::max<int64_t>(1, (128ll << 20)/(qk*(int64_t)sizeof(float)));
    // one warp per quant block (block_size 0, grid-stride loop in kernel)
    // or one thread per quant block (block_size > 0)
    const unsigned int launch_bs = block_size ? (unsigned)block_size : (unsigned)qk;
    const bool warp_path = !block_size;
    auto launch = [&](float * dx, uint8_t * dy, int64_t base, int64_t nblocks, cudaStream_t st) {
        (void) base;
        if (warp_path) {
            kernel<<<(unsigned)nblocks, launch_bs, 0, st>>>(dx, dy, nblocks, fudge);
        } else {
            kernel<<<(unsigned)((nblocks + launch_bs - 1)/launch_bs), launch_bs, 0, st>>>(dx, dy, nblocks, fudge);
        }
    };

    return quantize_exec_chunked(src, dst, nblocks_total, qk, blk_size, chunk_blocks, name, launch);
}


// Shared chunked driver for all imatrix kernels. sigma covers sigma_len values
// per entry: a full row (sum/n_per_row, CPU row order) or one quant unit
// (sum*(2/qk), CPU block order); kernels index it per row or per block.
size_t ggml_cuda_quantize_imatrix_generic(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix, int64_t qk, size_t blk_size, imatrix_kernel_t kernel, const char * name, float fudge,
        bool per_block_sigma) {
    GGML_ASSERT(nrows > 0);
    GGML_ASSERT(n_per_row % qk == 0);

    const int64_t nblocks_total = nrows*(n_per_row/qk);
    const int32_t blocks_per_row = (int32_t)(n_per_row/qk);

    int n_devices = 0;
    if (cudaGetDeviceCount(&n_devices) != cudaSuccess || n_devices == 0) {
        return 0;
    }
    // Runs on the ambient device (dispatcher selects it).

    const int64_t nsigma = per_block_sigma ? nblocks_total : nrows;
    const int64_t sigma_len = per_block_sigma ? qk : n_per_row;
    std::vector<float> sigma2(nsigma);
    for (int64_t i = 0; i < nsigma; ++i) {
        const float * xr = src + i*sigma_len;
        float sum = 0.0f;
        for (int64_t j = 0; j < sigma_len; ++j) {
            sum += xr[j]*xr[j];
        }
        sigma2[i] = per_block_sigma ? sum*(2.0f/(float)qk) : sum/(float)n_per_row;
    }

    const int64_t chunk_blocks = std::max<int64_t>(1, (128ll << 20)/(qk*(int64_t)sizeof(float)));

    float   * q_dev = nullptr;
    float   * s_dev = nullptr;

    cudaError_t err = cudaMalloc(&q_dev, n_per_row*sizeof(float));
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s: cudaMalloc(q_dev): %s\n", __func__, name, cudaGetErrorString(err));
        (void) cudaGetLastError(); return 0;
    }
    err = cudaMalloc(&s_dev, nsigma*sizeof(float));
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s: cudaMalloc(s_dev): %s\n", __func__, name, cudaGetErrorString(err));
        cudaFree(q_dev);
        (void) cudaGetLastError(); return 0;
    }

    err = cudaMemcpy(q_dev, imatrix, n_per_row*sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s: cudaMemcpy imatrix H2D: %s\n", __func__, name, cudaGetErrorString(err));
        cudaFree(q_dev);
        cudaFree(s_dev);
        (void) cudaGetLastError(); return 0;
    }
    err = cudaMemcpy(s_dev, sigma2.data(), nsigma*sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s: cudaMemcpy sigma2 H2D: %s\n", __func__, name, cudaGetErrorString(err));
        cudaFree(q_dev);
        cudaFree(s_dev);
        (void) cudaGetLastError(); return 0;
    }

    auto launch = [&](float * dx, uint8_t * dy, int64_t base, int64_t nblocks, cudaStream_t st) {
        kernel<<<(unsigned)((nblocks + 256 - 1)/256), 256, 0, st>>>(
                dx, q_dev, s_dev, dy, base, nblocks, blocks_per_row, fudge);
    };

    const size_t out = quantize_exec_chunked(src, dst, nblocks_total, qk, blk_size, chunk_blocks, name, launch);

    cudaFree(q_dev);
    cudaFree(s_dev);

    return out;
}

// Order Q8_0/Q6_0/Q5_0/Q4_0.
static size_t ggml_cuda_quantize_q8_0(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const float fudge = ggml_get_quantize_fudge_factor(GGML_TYPE_Q8_0);
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row,
            QK8_0, sizeof(block_q8_0), quantize_q8_0_kernel, "q8_0", fudge, 256);
}


// --- Removable Q5_0 section (delete kernel+helpers+cases to drop) ---
static size_t ggml_cuda_quantize_q5_0(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const float fudge = ggml_get_quantize_fudge_factor(GGML_TYPE_Q5_0);
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row,
            QK5_0, sizeof(block_q5_0), quantize_q5_0_kernel, "q5_0", fudge, 256);
}

// --- Removable Q4_0 section (delete kernel+helpers+cases to drop) ---
static size_t ggml_cuda_quantize_q4_0(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const float fudge = ggml_get_quantize_fudge_factor(GGML_TYPE_Q4_0);
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row,
            QK4_0, sizeof(block_q4_0), quantize_q4_0_kernel, "q4_0", fudge, 256);
}

// --- Q4_1 (quantize_row_q4_1_ref) ---
static size_t ggml_cuda_quantize_q4_1(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const float fudge = ggml_get_quantize_fudge_factor(GGML_TYPE_Q4_1);
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row,
            QK4_1, sizeof(block_q4_1), quantize_q4_1_kernel, "q4_1", fudge, 256);
}

// --- Removable Q4_0 imatrix (reuses row imatrix like CPU) ---
static size_t ggml_cuda_quantize_q4_0_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK4_0, sizeof(block_q4_0),
            quantize_q4_0_imatrix_kernel, "q4_0_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q4_0), false);
}

// --- Removable Q5_0 imatrix (mirror of Q4_0 imatrix) ---
static size_t ggml_cuda_quantize_q5_0_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK5_0, sizeof(block_q5_0),
            quantize_q5_0_imatrix_kernel, "q5_0_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q5_0), false);
}

// --- Q6_0 OLS imatrix (mirror of Q4_0 imatrix, nmax=32) ---
static size_t ggml_cuda_quantize_q6_0_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK6_0, sizeof(block_q6_0),
            quantize_q6_0_imatrix_kernel, "q6_0_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q6_0), false);
}

// --- Q5_1 (quantize_row_q5_1_ref) ---
static size_t ggml_cuda_quantize_q5_1(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const float fudge = ggml_get_quantize_fudge_factor(GGML_TYPE_Q5_1);
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row,
            QK5_1, sizeof(block_q5_1), quantize_q5_1_kernel, "q5_1", fudge, 256);
}

// --- Q5_1 imatrix via make_qkx3 ---
static size_t ggml_cuda_quantize_q5_1_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK5_1, sizeof(block_q5_1),
            quantize_q5_1_imatrix_kernel, "q5_1_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q5_1), false);
}

// --- Q4_1 imatrix via make_qkx3 ---
static size_t ggml_cuda_quantize_q4_1_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK4_1, sizeof(block_q4_1),
            quantize_q4_1_imatrix_kernel, "q4_1_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q4_1), false);
}

// --- Q6_0 OLS driver (w=x*x, make_qx+fudge) ---
static size_t ggml_cuda_quantize_q6_0(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row, QK6_0, sizeof(block_q6_0),
            quantize_q6_0_ols_kernel, "q6_0", ggml_get_quantize_fudge_factor(GGML_TYPE_Q6_0), 256);
}

// --- Q6_1 plain driver (min/max + OLS replay, w=v*v, fudge fallback) ---
static size_t ggml_cuda_quantize_q6_1(const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    return ggml_cuda_quantize_generic(src, dst, nrows, n_per_row, QK6_1, sizeof(block_q6_1),
            quantize_q6_1_kernel, "q6_1", ggml_get_quantize_fudge_factor(GGML_TYPE_Q6_1), 256);
}

// --- Q6_1 imatrix driver (make_qkx3 nmax=63, fudge) ---
static size_t ggml_cuda_quantize_q6_1_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK6_1, sizeof(block_q6_1),
            quantize_q6_1_imatrix_kernel, "q6_1_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q6_1), false);
}

// --- Q8_0 imatrix (weighted LS, not make_qx; row sigma2 in CPU order) ---
static size_t ggml_cuda_quantize_q8_0_imatrix(const float * src, void * dst, int64_t nrows, int64_t n_per_row,
        const float * imatrix) {
    return ggml_cuda_quantize_imatrix_generic(src, dst, nrows, n_per_row, imatrix, QK8_0, sizeof(block_q8_0),
            quantize_q8_0_imatrix_kernel, "q8_0_imatrix", ggml_get_quantize_fudge_factor(GGML_TYPE_Q8_0), false);
}

// Family entry: plain or imatrix driver per slice (Q8_0 uses weighted LS with an imatrix).
size_t ggml_cuda_quantize_qleg(int device, ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix) {
    (void) device; // ambient device selected by the dispatcher
    const size_t row_size = ggml_row_size(type, n_per_row);
    const int64_t nelements = nrows*n_per_row;
    size_t total = 0;
    for (int64_t s = 0; s < nslice; ++s) {
        const float * s_src = src + s*nelements;
        char * s_dst = (char *)dst + s*nrows*row_size;
        const float * s_im = imatrix ? imatrix + s*n_per_row : nullptr;
        size_t nb = 0;
        switch (type) {
            case GGML_TYPE_Q8_0: nb = s_im ? ggml_cuda_quantize_q8_0_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q8_0(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q6_0: nb = s_im ? ggml_cuda_quantize_q6_0_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q6_0(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q6_1: nb = s_im ? ggml_cuda_quantize_q6_1_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q6_1(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q5_0: nb = s_im ? ggml_cuda_quantize_q5_0_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q5_0(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q4_0: nb = s_im ? ggml_cuda_quantize_q4_0_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q4_0(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q5_1: nb = s_im ? ggml_cuda_quantize_q5_1_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q5_1(s_src, s_dst, nrows, n_per_row); break;
            case GGML_TYPE_Q4_1: nb = s_im ? ggml_cuda_quantize_q4_1_imatrix(s_src, s_dst, nrows, n_per_row, s_im)
                                           : ggml_cuda_quantize_q4_1(s_src, s_dst, nrows, n_per_row); break;
            default: return 0;
        }
        if (nb == 0) {
            return 0;
        }
        total += nb;
    }
    return total;
}
