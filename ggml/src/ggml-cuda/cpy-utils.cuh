#pragma once

#include "ggml-common.h"

template<typename src_t, typename dst_t>
static __device__ __forceinline__ void convert_flt(const src_t * src, dst_t * dst) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        *dst = *src;
    } else {
        *dst = float(*src);
    }
}

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_0/2; ++j) {
        const float v0 = x[0       + j];
        const float v1 = x[QK4_0/2 + j];
        const float x0 = v0*id;
        const float x1 = v1*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));
        float q0 = xi0 - 8;
        float q1 = xi1 - 8;
        float w0 = v0*v0;
        float w1 = v1*v1;
        sumqx += w0*q0*v0 + w1*q1*v1;
        sumq2 += w0*q0*q0 + w1*q1*q1;

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
    if (sumq2 > 0) {
        y->d = sumqx/sumq2;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_1/2; ++j) {
        const float v0 = x[0       + j];
        const float v1 = x[QK4_1/2 + j];
        const float x0 = (v0 - vmin)*id;
        const float x1 = (v1 - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));
        float q0 = xi0;
        float q1 = xi1;
        float w0 = v0*v0;
        float w1 = v1*v1;
        sumqx += w0*q0*(v0 - vmin) + w1*q1*(v1 - vmin);
        sumq2 += w0*q0*q0 + w1*q1*q1;

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
    if (sumq2 > 0) {
        y->dm.x = sumqx/sumq2;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float v0 = x[0       + j];
        const float v1 = x[QK5_0/2 + j];
        const float x0 = v0*id;
        const float x1 = v1*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));
        float q0 = xi0 - 16;
        float q1 = xi1 - 16;
        float w0 = v0*v0;
        float w1 = v1*v1;
        sumqx += w0*q0*v0 + w1*q1*v1;
        sumq2 += w0*q0*q0 + w1*q1*q1;

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    if (sumq2 > 0) {
        y->d = sumqx/sumq2;
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    float sumqx = 0, sumq2 = 0;
    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float v0 = x[0       + j];
        const float v1 = x[QK5_1/2 + j];
        const float x0 = (v0 - min)*id;
        const float x1 = (v1 - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);
        float q0 = xi0;
        float q1 = xi1;
        float w0 = v0*v0;
        float w1 = v1*v1;
        sumqx += w0*q0*(v0 - min) + w1*q1*(v1 - min);
        sumq2 += w0*q0*q0 + w1*q1*q1;

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    if (sumq2 > 0) {
        y->dm.x = sumqx/sumq2;
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK8_0; ++j) {
        const float v = x[j];
        const float x0 = v*id;
        const int8_t xi = roundf(x0);
        float q = xi;
        float w = v*v;
        sumqx += w*q*v;
        sumq2 += w*q*q;
        y->qs[j] = xi;
    }
    if (sumq2 > 0) {
        y->d = sumqx/sumq2;
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    //y->d = d;
    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

static __device__ void quantize_f32_q6_0_block(const float * __restrict__ xi, block_q6_0 * __restrict__ y) {

    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK6_0; ++j) {
        const float v  = xi[j];
        const float av = fabsf(xi[j]);
        if (amax < av) {
            amax = av;
            vmax = v;
        }
    }

    const float d  = vmax / -32;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;
    memset(y->qh, 0, QK6_0/4);

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK6_0/2; ++j) {
        const float v0 = xi[0       + j];
        const float v1 = xi[QK6_0/2 + j];
        const float x0 = v0*id;
        const float x1 = v1*id;

        const uint8_t xi0 = min(63, (int8_t)(x0 + 32.5f));
        const uint8_t xi1 = min(63, (int8_t)(x1 + 32.5f));
        float q0 = xi0 - 32;
        float q1 = xi1 - 32;
        float w0 = v0*v0;
        float w1 = v1*v1;
        sumqx += w0*q0*v0 + w1*q1*v1;
        sumq2 += w0*q0*q0 + w1*q1*q1;

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        const uint8_t h = (xi0 >> 4) | ((xi1 >> 4) << 2);
        y->qh[j%(QK6_0/4)] |= (h << 4*(j/(QK6_0/4)));
    }
    if (sumq2 > 0) {
        y->d = sumqx/sumq2;
    }
}

static __device__ void quantize_f32_q6_1_block(const float * __restrict__ xi, block_q6_1 * __restrict__ y) {

    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK6_1; ++j) {
        const float v  = xi[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = __fdiv_rn(__fsub_rn(vmax, vmin), (float)((1 << 6) - 1));
    const float id = d ? __fdiv_rn(1.0f, d) : 0.0f;

    memset(y->qh, 0, QK6_1/4);

    // Joint (d, m) least-squares refit, same double order as
    // quantize_row_q6_1_ref (RN intrinsics: this file builds under
    // -use_fast_math, plain operators could fuse).
    uint8_t L[QK6_1];
    double sumw = 0.0, sumwq = 0.0, sumwq2 = 0.0, sumwx = 0.0, sumwxq = 0.0;
    for (int j = 0; j < QK6_1/2; ++j) {
        const float v0 = xi[0       + j];
        const float v1 = xi[QK6_1/2 + j];
        const float x0 = __fmul_rn(__fsub_rn(v0, vmin), id);
        const float x1 = __fmul_rn(__fsub_rn(v1, vmin), id);

        int c0 = (int)(__fadd_rn(x0, 0.5f));
        int c1 = (int)(__fadd_rn(x1, 0.5f));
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

    const double D = __dsub_rn(__dmul_rn(sumw, sumwq2), __dmul_rn(sumwq, sumwq));
    double dfinal, mfinal;
    if (D > 0.0) {
        dfinal = __ddiv_rn(__dsub_rn(__dmul_rn(sumw, sumwxq), __dmul_rn(sumwq, sumwx)), D);
        mfinal = __ddiv_rn(__dsub_rn(__dmul_rn(sumwq2, sumwx), __dmul_rn(sumwq, sumwxq)), D);
    } else {
        // Degenerate (constant) block: naive scale, data min (exact); no
        // fudge on this runtime path, matching the previous behavior.
        dfinal = (double)d;
        mfinal = (double)vmin;
    }
    y->dm.x = __float2half_rn((float)dfinal);
    y->dm.y = __float2half_rn((float)mfinal);

    for (int j = 0; j < QK6_1/2; ++j) {
        y->qs[j]  = (L[j] & 0xf) | ((L[j + QK6_1/2] & 0xf) << 4);
        const uint8_t h = (L[j] >> 4) | ((L[j + QK6_1/2] >> 4) << 2);
        y->qh[j%(QK6_1/4)] |= (h << 4*(j/(QK6_1/4)));
    }
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q6_0(const char * cxi, char * cdsti) {
    quantize_f32_q6_0_block((const float *)cxi, (block_q6_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q6_1(const char * cxi, char * cdsti) {
    quantize_f32_q6_1_block((const float *)cxi, (block_q6_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_flt(const char * cxi, char * cdsti) {
    convert_flt((const src_t *)cxi, (dst_t *)cdsti);
}
