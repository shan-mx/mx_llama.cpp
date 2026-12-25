#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Whether two weight types share the same quantized src1 q8_1 layout in few-row MMQ (eligible for shared activation quantization).
bool ggml_cuda_mmq_few_groupable_pair(ggml_type a, ggml_type b);

// Execute a group of MUL_MAT nodes sharing the same src1 with a single quantize_mmq_few_q8_1_cuda pass.
void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);

struct u4_row;
struct u4_max;

// Partial LM-head matmul for IQ4_XS (DFlash-2 shortlist: computes only the units set in `units` bitmask + shortlist estimate + 64-row group maxima).
void ggml_cuda_iq4_xs_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima);

#include "gsq-repack.cuh"

// High-throughput sm_89 INT8-MMA prefill path for GSQ-RCO quant types (IQ3_S, IQ3_XXS, Q3_K, IQ4_XS) at N >= 64.
bool ggml_cuda_should_use_gsq_prefill(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_gsq_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
