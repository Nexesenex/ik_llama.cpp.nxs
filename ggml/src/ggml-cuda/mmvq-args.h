#pragma once

#include "common.cuh"

struct mmvq_args {
    const void * vx_u;
    const void * vx_g;
    const void * bias_u;
    const void * bias_g;
    const void * vy;
    float      * dst;
    const char * ids_data;
    const char * activation_map_data;
    const int    ncols_x;
    const int    nrows_x;
    const int    nrows_y;
    const int    ncols_y;
    const int    nrows_dst;
    const int    ne2;
    const uint64_t nb02;
    const uint64_t nb12;
    const uint64_t nb2;
    const uint64_t ids_nb0;
    const uint64_t bias_nb1;
    ggml_unary_op  unary_op;
    float          limit;
    float          beta;
    float          beta_linear;
    size_t row_size_u;
    size_t row_size_g;
    size_t gate_nb2;
    int n_tokens = 1;
    int broadcast = 0;
    size_t ids_nb1 = 0;
    size_t input_nb_token = 0;
    size_t dst_nb_token = 0;
    float        * dst_g = nullptr;

    __device__ int expert() const {
        return ids_data ? *(const int *)(ids_data + blockIdx.y*ids_nb0 + blockIdx.z*ids_nb1) : int(blockIdx.y);
    }

    __device__ const char * input() const {
        const int slot = broadcast ? blockIdx.y % broadcast : blockIdx.y;
        const int activation = activation_map_data ? *(const int *)(activation_map_data + blockIdx.y*sizeof(int)) : slot;
        return (const char *)vy + activation*nb12 + blockIdx.z*input_nb_token;
    }

    __device__ float * output() const {
        return (float *)((char *)dst + blockIdx.y*nb2 + blockIdx.z*dst_nb_token);
    }
};
