#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

// Fused sm_89 kernels for non-matmul ops (Muse-Glimmer, q8_0 KV cache, head_dim=128, GQA 32:2).
// SMALLOPS bitmask (default 15 = all):
//   3: Q/K norm + RoPE + Hadamard + q8_0 KV store -> lossless 2-plane q8_0 FlashAttention -> inv-Hadamard + sigmoid gate
//   4: post-norm -> residual add -> next norm
//   8: logit scale + softcap
int ggml_cuda_smallops_mode();

// Returns the number of nodes to skip after node i, or 0 if nothing was fused.
int ggml_cuda_try_fuse_smallops(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

void ggml_cuda_op_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#define SMALLOPS_TOP_K 128

struct ggml_cuda_top_k_row { // same layout as llama_top_k_row
    int32_t n; // valid entries or -1
    int32_t id   [SMALLOPS_TOP_K];
    float   logit[SMALLOPS_TOP_K];
};

// The rows stay readable with get_row until the backend computes the next graph.
void ggml_backend_cuda_top_k_async  (ggml_backend_t backend, const ggml_tensor * logits, int64_t n_rows, void * host);
void ggml_backend_cuda_top_k_get_row(ggml_backend_t backend, int64_t row, float * dst);
