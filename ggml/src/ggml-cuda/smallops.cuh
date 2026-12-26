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
