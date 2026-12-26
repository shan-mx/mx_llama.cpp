#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

struct d2_row;
struct d2_max;

// Partial LM-head matmul for IQ4_XS (DFlash-2 shortlist: computes only units set in `units` bitmask + PCA estimate + 64-row group maxima).
void ggml_cuda_iq4_xs_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, uint32_t units, const d2_row * rows, const float * coef, d2_max * maxima);
