#pragma once

#include "common-context.cuh"

#include "ggml-backend-impl.h"

#include <cuda_fp16.h>
#include <cstdint>

struct d2_max {
    float v;
    int   id;
};

static __device__ __forceinline__ bool d2_greater(const d2_max a, const d2_max b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
}

// PCA shortlist estimate for the 14 omitted 256-column units of an LM-head row
struct d2_row {
    half   bias;
    int8_t dir[6];
};

static __device__ __forceinline__ float d2_estimate(const d2_row r, const float * coef) {
    float s = __half2float(r.bias);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        s += (float) r.dir[i] * coef[i];
    }
    return s;
}

void ggml_cuda_op_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_dflash2_lattice_supported(const ggml_tensor * dst);
void ggml_cuda_op_dflash2_lattice(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Flash attention for the block of a DFlash2 drafter: at most 16 tokens, f16 cache with 4 query heads of 128 values per K/V head.
bool ggml_cuda_dflash2_attn_supported(const ggml_tensor * dst);
// mm: matmul with soa-repack weights that follows; its activations are quantized directly into p2 format on the fly.
void ggml_cuda_dflash2_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mm = nullptr);

// Fusion of small operations between matmuls in DFlash2 draft layers, returns the number of nodes to skip.
int  ggml_cuda_dflash2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_dflash2_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
