#pragma once

#include "common-context.cuh"

struct u4_act_p2_q;
struct u4_act_p2_s;
struct d2_row;
struct d2_max;

// Zero-VRAM-overhead in-place Lane-SOA repacking + zero-SMEM ld.global.cs kernels for GGUF K/IQ quant types:
//   IQ3_S, IQ3_XXS, Q3_K, IQ4_XS, Q4_K, Q5_K, Q6_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M,
// plus zero-repack Q8_0 p2 Split-K decode (ne01 <= 512, N <= 32) so Attention Q+K+V+gate fuse in smallops.
// Covers all N >= 1 (N=1..32 software-pipelined INT32 decode, N>=33 64x128 prefill), plus
// built-in Rank-1 LoRA epilogue, SwiGLU->p2 fusion, and smallops pre-quantized entry points.

bool ggml_cuda_soa_repack_is_active(const ggml_tensor * src0, int cc);
bool ggml_cuda_should_use_soa_repack(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
bool ggml_cuda_soa_repack_is_repacked_range(int device, const void * ptr, size_t nbytes);
bool ggml_cuda_soa_repack_prequant_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_soa_repack_prepare_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
void ggml_cuda_soa_repack_gather(ggml_cgraph * cgraph, int cc);
void ggml_cuda_soa_repack_evict_range(int device, void * ptr, size_t size);
uint64_t ggml_cuda_soa_repack_epoch(int device);
void ggml_cuda_soa_repack_ensure_tensor(ggml_backend_cuda_context & ctx, const ggml_tensor * src0);

// Atomic layout-aware MUL_MAT entry for mm.cu: returns true if handled via soa-repack (either newly
// repacked or reusing an already-repacked weight), or false if the weight is pinned/ineligible for
// repacking and must execute on raw kernels. Never lets a raw kernel read a repacked weight.
bool ggml_cuda_try_mul_mat_soa_repack(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        int cc, bool bad_padding_clear, bool scale_fold);

// Partial LM-head matmul over Lane-SOA repacked IQ4_XS or Q4_K weights (DFlash-2 shortlist, zero SMEM ring).
void ggml_cuda_soa_repack_mul_mat_part(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, uint32_t units,
        const d2_row * rows, const float * coef, d2_max * maxima);

int  ggml_cuda_soa_repack_p2_ncg_total(int ncol);

void ggml_cuda_mul_mat_soa_repack(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_mul_mat_soa_repack_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
void ggml_cuda_mul_mat_soa_repack_lora_r1(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float * lora_a, const float * lora_b, float lora_scale);
void ggml_cuda_mul_mat_soa_repack_prequant(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, int n_mats,
        const u4_act_p2_q * act_q, const u4_act_p2_s * act_s, int ncol,
        const float * lora_b = nullptr, float lora_scale = 0.0f);
void ggml_cuda_swiglu_soa_repack(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * src0, ggml_tensor * dst,
        const float * lora_a = nullptr, const float * lora_b = nullptr, float lora_scale = 0.0f);
