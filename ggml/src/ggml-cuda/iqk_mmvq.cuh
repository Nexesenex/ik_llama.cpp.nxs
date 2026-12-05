//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "common.cuh"

struct mmvq_args;

using mmvq_launcher = void (*)(const mmvq_args &, cudaStream_t);
mmvq_launcher iqk_get_mmvq_launcher(ggml_type type);

