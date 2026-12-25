#pragma once

// High-throughput sm_89 INT8-MMA Prefill kernels for GSQ-RCO quant types
// (IQ3_S, IQ3_XXS, Q3_K, IQ4_XS, IQ2_S, IQ2_XS, IQ2_XXS) on RTX 4090 (sm_89).
//
// Design:
// - 64x128 output tile (WM=1, WN=4 -> 4 warps = 128 threads/block, MB=2 blocks/SM):
//   * 2 independent blocks/SM (8 warps/SM) hide decode & __syncthreads() latency across blocks
//     while keeping 255 regs/thread (zero register spills) and ~48-60 KB L1 for activations.
//   * 128-column tile amortizes cooperative weight decode 4x across all 4 warps.
//   * 20-26 KB SMEM/block (sA_qs: 17.4 KB with +4 int32 padding for zero ldmatrix bank conflicts).
// - Reuses u4_quantize_p2 (per-256-element INT8 activations with 1 float scale per 256 values),
//   eliminating ggml MMQ's per-32-element I2F + FMUL + FFMA bottleneck (8x fewer FP32 scale ops).
// - Q3_K losslessly upcasts sc*(4 - q_u) into int8 [-128, 124] via 16-threads/row decode so
//   all 8 sub-blocks accumulate directly into int32 with zero per-sub-block scaling.
// - IQ2_S / IQ2_XS share the per-32 s_max re-quantization to signed int8 {±16, ±50, ±86}
//   with integer s_max in [1..31] and unit scale d/16.

#include "u4-prefill.cuh"

static constexpr __host__ __device__ int gsq_pf_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        default:                return 0;
    }
}

static constexpr __host__ __device__ int gsq_pf_lut_bytes(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return 512  * sizeof(uint32_t);
        case GGML_TYPE_IQ3_XXS: return 256  * sizeof(uint32_t);
        case GGML_TYPE_IQ2_XXS: return 256  * sizeof(uint64_t);
        case GGML_TYPE_IQ2_XS:  return 512  * sizeof(uint64_t);
        case GGML_TYPE_IQ2_S:   return 1024 * sizeof(uint64_t);
        default:                return 0;
    }
}

static constexpr int GSQ_PF_M_OUT      = 64;
static constexpr int GSQ_PF_N_OUT      = 128;
static constexpr int GSQ_PF_STRIDE_QS  = 68; // 64 int32 (256 int8) + 4 int32 padding -> zero ldmatrix bank conflicts
static constexpr int GSQ_PF_QS_BYTES   = GSQ_PF_M_OUT * GSQ_PF_STRIDE_QS * sizeof(int); // 17,408 B
static constexpr int GSQ_PF_LS_BYTES   = GSQ_PF_M_OUT * 8;                              //    512 B
static constexpr int GSQ_PF_D_BYTES    = GSQ_PF_M_OUT * sizeof(float);                  //    256 B

static constexpr __host__ __device__ int gsq_pf_smem_bytes(const ggml_type type) {
    return GSQ_PF_QS_BYTES + GSQ_PF_LS_BYTES + GSQ_PF_D_BYTES + gsq_pf_lut_bytes(type);
}

// Cooperatively decode 64 rows x 1 unit (256 elements) from global memory into SMEM (sA_qs, sA_ls, sA_d).
template <ggml_type type>
static __device__ __forceinline__ void gsq_pf_load_tile_s8(
        const char * __restrict__ x, const int blk_row0, const int nrows_x,
        const int64_t stride_row_x, const int u,
        int * __restrict__ sA_qs, int8_t * __restrict__ sA_ls, float * __restrict__ sA_d,
        const uint32_t * __restrict__ s_lut, const int tid) {
    constexpr int unit_size = gsq_pf_unit_size(type);

    if constexpr (type == GGML_TYPE_Q3_K) {
        const int kqsx = tid & 15;
        const int r_in = tid >> 4; // 0..7, 8 iterations = 64 rows
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int i   = it * 8 + r_in;
            const int row = min(blk_row0 + i, nrows_x - 1);
            const block_q3_K * bx = (const block_q3_K *) (x + (int64_t) row * stride_row_x + (int64_t) u * unit_size);

            const int x_ql = get_int_b2(bx->qs, kqsx);
            const int x_qh = get_int_b2(bx->hmask, kqsx & 7) >> (4 * (kqsx >> 3));

            const int sc_packed = unpack_scales_q3_K(bx->scales, kqsx >> 2);
            const int sc  = (int) (int8_t) (sc_packed >> (8 * (kqsx & 3)));
            const int sc2 = sc + sc;
            const int sc3 = sc2 + sc;
            const int sc4 = sc2 + sc2;
            const uint32_t lo01   = __byte_perm(sc4,  sc3,  0x0040);
            const uint32_t lo23   = __byte_perm(sc2,  sc,   0x0040);
            const uint32_t lut_lo = __byte_perm(lo01, lo23, 0x5410);
            const uint32_t hi01   = __byte_perm(0,   -sc,   0x0040);
            const uint32_t hi23   = __byte_perm(-sc2,-sc3,  0x0040);
            const uint32_t lut_hi = __byte_perm(hi01, hi23, 0x5410);

            int * row_qs = sA_qs + i * GSQ_PF_STRIDE_QS;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int k = (kqsx >> 3) * 32 + l * 8 + (kqsx & 7);
                const int s = k >> 2;
                const uint32_t lut_lo_s = __shfl_sync(0xFFFFFFFF, lut_lo, s, 16);
                const uint32_t lut_hi_s = __shfl_sync(0xFFFFFFFF, lut_hi, s, 16);
                const int q_u = ((x_ql >> (2 * l)) & 0x03030303) | (((x_qh >> l) & 0x01010101) << 2);
                const uint32_t sel = __byte_perm(q_u | (q_u >> 4), 0, 0x0020);
                row_qs[k] = (int) __byte_perm(lut_lo_s, lut_hi_s, sel);
            }
            if (kqsx == 0) {
                sA_d[i] = -__half2float(bx->d);
            }
        }
    } else {
        const int s    = tid & 7;  // sub-block 0..7
        const int r_in = tid >> 3; // 0..15, 4 iterations = 64 rows
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i   = it * 16 + r_in;
            const int row = min(blk_row0 + i, nrows_x - 1);
            const char * xp = x + (int64_t) row * stride_row_x + (int64_t) u * unit_size;
            int * dst_qs = sA_qs + i * GSQ_PF_STRIDE_QS + 8 * s;

            if constexpr (type == GGML_TYPE_IQ3_S) {
                const block_iq3_s * bx = (const block_iq3_s *) xp;
                const int2 qs_packed = make_int2(get_int_b2(bx->qs, 2 * s + 0), get_int_b2(bx->qs, 2 * s + 1));
                const uint8_t * qs   = (const uint8_t *) &qs_packed;
                const int qh         = bx->qh[s];
                const uint32_t signs32 = get_int_b2(bx->signs, s);

#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0 = s_lut[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)];
                    const uint32_t g1 = s_lut[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)];
                    const uint32_t sb = __byte_perm(signs32, 0u, 0x1111u * l);
                    const int m0 = __vcmpne4(sb & 0x08040201u, 0);
                    const int m1 = __vcmpne4(sb & 0x80402010u, 0);
                    dst_qs[2 * l + 0] = __vsub4((int) g0 ^ m0, m0);
                    dst_qs[2 * l + 1] = __vsub4((int) g1 ^ m1, m1);
                }
                const int ls = 1 + 2 * ((bx->scales[s >> 1] >> (4 * (s & 1))) & 0x0F);
                sA_ls[i * 8 + s] = (int8_t) ls;
                if (s == 0) {
                    sA_d[i] = __half2float(bx->d);
                }
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                const block_iq3_xxs * bx = (const block_iq3_xxs *) xp;
                const int2 q3_packed = make_int2(get_int_b2(bx->qs, 2 * s + 0), get_int_b2(bx->qs, 2 * s + 1));
                const uint8_t * q3   = (const uint8_t *) &q3_packed;
                const uint32_t aux32 = get_int_b2(bx->qs, QK_K / 16 + s);

#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0 = s_lut[q3[2 * l + 0]];
                    const uint32_t g1 = s_lut[q3[2 * l + 1]];
                    const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));
                    const int m0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int m1 = __vcmpne4(signs & 0x80402010u, 0);
                    dst_qs[2 * l + 0] = __vsub4((int) g0 ^ m0, m0);
                    dst_qs[2 * l + 1] = __vsub4((int) g1 ^ m1, m1);
                }
                sA_ls[i * 8 + s] = (int8_t) (2 * int(aux32 >> 28) + 1);
                if (s == 0) {
                    sA_d[i] = 0.25f * __half2float(bx->d);
                }
            } else if constexpr (type == GGML_TYPE_IQ4_XS) {
                const block_iq4_xs * bx = (const block_iq4_xs *) xp;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16 * s, t), kvalues_iq4nl);
                    dst_qs[t + 0] = v.x;
                    dst_qs[t + 4] = v.y;
                }
                const int sc_l = (bx->scales_l[s >> 1] >> (4 * (s & 1))) & 0x0F;
                const int sc_h = (bx->scales_h >> (2 * s)) & 0x03;
                sA_ls[i * 8 + s] = (int8_t) ((sc_l | (sc_h << 4)) - 32);
                if (s == 0) {
                    sA_d[i] = __half2float(bx->d);
                }
            } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                const block_iq2_xxs * bx = (const block_iq2_xxs *) xp;
                const int aux0       = get_int_b2(bx->qs, 2 * s + 0);
                const uint8_t * aux8 = (const uint8_t *) &aux0;
                const uint32_t aux32 = get_int_b2(bx->qs, 2 * s + 1);
                const uint2 * lut2   = (const uint2 *) s_lut;

#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint2 gp       = lut2[aux8[l]];
                    const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));
                    const int m0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int m1 = __vcmpne4(signs & 0x80402010u, 0);
                    dst_qs[2 * l + 0] = __vsub4((int) gp.x ^ m0, m0);
                    dst_qs[2 * l + 1] = __vsub4((int) gp.y ^ m1, m1);
                }
                sA_ls[i * 8 + s] = (int8_t) ((aux32 >> 27) | 1u);
                if (s == 0) {
                    sA_d[i] = 0.125f * __half2float(bx->d);
                }
            } else if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
                constexpr uint32_t lut_max_pos = 0x00563210u; // [+16, +50, +86, 0]
                constexpr uint32_t lut_max_neg = 0x00AACEF0u; // [-16, -50, -86, 0]
                const uint2 * lut2 = (const uint2 *) s_lut;

                int ls_byte;
                half d_h;
                if constexpr (type == GGML_TYPE_IQ2_XS) {
                    const block_iq2_xs * bx = (const block_iq2_xs *) xp;
                    ls_byte = bx->scales[s];
                    d_h     = bx->d;
                } else {
                    const block_iq2_s * bx = (const block_iq2_s *) xp;
                    ls_byte = bx->scales[s];
                    d_h     = bx->d;
                }

                const int s0         = 2 * (ls_byte & 0x0F) + 1;
                const int s1         = 2 * (ls_byte >>   4) + 1;
                const bool s0_is_max = s0 >= s1;
                const int s_max      = s0_is_max ? s0 : s1;
                const int s_min      = s0_is_max ? s1 : s0;

                const float r = (float) s_min / (float) s_max;
                const int q0  = __float2int_rn(16.0f * r);
                const int q1  = __float2int_rn(50.0f * r);
                const int q2v = __float2int_rn(86.0f * r);
                const uint32_t lut_min_pos = __byte_perm(__byte_perm( q0,  q1, 0x0040),  q2v, 0x0410);
                const uint32_t lut_min_neg = __byte_perm(__byte_perm(-q0, -q1, 0x0040), -q2v, 0x0410);

                if constexpr (type == GGML_TYPE_IQ2_XS) {
                    const block_iq2_xs * bx = (const block_iq2_xs *) xp;
                    const int2 q2_packed = make_int2(get_int_b2(bx->qs, 2 * s + 0), get_int_b2(bx->qs, 2 * s + 1));
                    const uint16_t * q2  = (const uint16_t *) &q2_packed;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const bool is_max_sb   = (l < 2) ? s0_is_max : !s0_is_max;
                        const uint32_t lut_pos = is_max_sb ? lut_max_pos : lut_min_pos;
                        const uint32_t lut_neg = is_max_sb ? lut_max_neg : lut_min_neg;
                        const uint2 gp         = lut2[q2[l] & 0x1FF];
                        const uint32_t signs   = unpack_ksigns(q2[l] >> 9);
                        const uint32_t idx0    = ((gp.x >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x08040201u, 0) & 0x04040404u);
                        const uint32_t idx1    = ((gp.y >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x80402010u, 0) & 0x04040404u);
                        const int sel0 = __byte_perm(idx0 | (idx0 >> 4), 0, 0x0020);
                        const int sel1 = __byte_perm(idx1 | (idx1 >> 4), 0, 0x0020);
                        dst_qs[2 * l + 0] = (int) __byte_perm(lut_pos, lut_neg, sel0);
                        dst_qs[2 * l + 1] = (int) __byte_perm(lut_pos, lut_neg, sel1);
                    }
                } else {
                    const block_iq2_s * bx = (const block_iq2_s *) xp;
                    const int qs_packed    = get_int_b2(bx->qs, s);
                    const uint8_t * qs     = (const uint8_t *) &qs_packed;
                    const int qh           = bx->qh[s];
                    const uint32_t signs32 = get_int_b2(bx->qs, QK_K / 32 + s);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const bool is_max_sb   = (l < 2) ? s0_is_max : !s0_is_max;
                        const uint32_t lut_pos = is_max_sb ? lut_max_pos : lut_min_pos;
                        const uint32_t lut_neg = is_max_sb ? lut_max_neg : lut_min_neg;
                        const uint2 gp         = lut2[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
                        const uint32_t signs   = __byte_perm(signs32, 0u, 0x1111u * l);
                        const uint32_t idx0    = ((gp.x >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x08040201u, 0) & 0x04040404u);
                        const uint32_t idx1    = ((gp.y >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x80402010u, 0) & 0x04040404u);
                        const int sel0 = __byte_perm(idx0 | (idx0 >> 4), 0, 0x0020);
                        const int sel1 = __byte_perm(idx1 | (idx1 >> 4), 0, 0x0020);
                        dst_qs[2 * l + 0] = (int) __byte_perm(lut_pos, lut_neg, sel0);
                        dst_qs[2 * l + 1] = (int) __byte_perm(lut_pos, lut_neg, sel1);
                    }
                }
                sA_ls[i * 8 + s] = (int8_t) s_max;
                if (s == 0) {
                    sA_d[i] = (1.0f / 16.0f) * __half2float(d_h);
                }
            }
        }
    }
    GGML_UNUSED(s_lut);
}

template <ggml_type type, int SWZ = 8>
static __global__ void __launch_bounds__(128, 2) gsq_mul_mat_p2_s8(
        const char        * __restrict__ x,
        const u4_act_p2_q * __restrict__ act_q,
        const u4_act_p2_s * __restrict__ act_s,
        float             * __restrict__ dst,
        const int nu, const int nrows_x, const int ncol,
        const int64_t stride_row_x, const int64_t stride_col_dst,
        const int mblks, const int nsets) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int WN        = 4;
    constexpr int NT        = 4;  // 4 x 16 = 64 rows per warp (= M_OUT)
    constexpr int NCG_W     = 4;  // 4 x 8  = 32 cols per warp -> 128 cols/block
    constexpr int NCG_BLK   = WN * NCG_W; // 16 (128 cols)
    constexpr int NTHREADS  = WN * 32;    // 128
    constexpr int lut_bytes = gsq_pf_lut_bytes(type);

    extern __shared__ __align__(16) char smem_raw[];
    int      * const sA_qs = (int      *) smem_raw;
    int8_t   * const sA_ls = (int8_t   *) (smem_raw + GSQ_PF_QS_BYTES);
    float    * const sA_d  = (float    *) (smem_raw + GSQ_PF_QS_BYTES + GSQ_PF_LS_BYTES);
    uint32_t * const s_lut = (uint32_t *) (smem_raw + GSQ_PF_QS_BYTES + GSQ_PF_LS_BYTES + GSQ_PF_D_BYTES);

    // L2-friendly swizzled tile order.
    const int lin    = blockIdx.y * gridDim.x + blockIdx.x;
    const int gid    = lin / (SWZ * nsets);
    const int rem    = lin - gid * (SWZ * nsets);
    const int m_in_g = min(SWZ, mblks - gid * SWZ);
    const int bx     = rem / m_in_g;
    const int by     = gid * SWZ + (rem % m_in_g);

    const int lane = threadIdx.x;
    const int wn   = threadIdx.y; // 0..3
    const int tid  = wn * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int blk_row0  = by * GSQ_PF_M_OUT;
    const int ncg_total = nsets * NCG_BLK;

    const u4_act_p2_q * aq_base = act_q + (int64_t) bx * NCG_BLK + wn * NCG_W;
    const u4_act_p2_s * as_base = act_s + (int64_t) bx * NCG_BLK + wn * NCG_W;

    if constexpr (lut_bytes > 0) {
        int4 * s_lut4 = (int4 *) s_lut;
        const int4 * g_lut4 = nullptr;
        if constexpr (type == GGML_TYPE_IQ3_S)        { g_lut4 = (const int4 *) iq3s_grid; }
        else if constexpr (type == GGML_TYPE_IQ3_XXS) { g_lut4 = (const int4 *) iq3xxs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_XXS) { g_lut4 = (const int4 *) iq2xxs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_XS)  { g_lut4 = (const int4 *) iq2xs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_S)   { g_lut4 = (const int4 *) iq2s_grid; }
        constexpr int n_int4 = lut_bytes / (int) sizeof(int4);
#pragma unroll
        for (int i = tid; i < n_int4; i += NTHREADS) {
            s_lut4[i] = g_lut4[i];
        }
        __syncthreads();
    }

    float sum[NT][NCG_W][4];
#pragma unroll
    for (int k = 0; k < NT; ++k)
#pragma unroll
        for (int c = 0; c < NCG_W; ++c)
            sum[k][c][0] = sum[k][c][1] = sum[k][c][2] = sum[k][c][3] = 0.0f;

    for (int u = 0; u < nu; ++u) {
        gsq_pf_load_tile_s8<type>(x, blk_row0, nrows_x, stride_row_x, u, sA_qs, sA_ls, sA_d, s_lut, tid);
        __syncthreads();

        int acc[NT][NCG_W][4];
#pragma unroll
        for (int k = 0; k < NT; ++k)
#pragma unroll
            for (int c = 0; c < NCG_W; ++c)
                acc[k][c][0] = acc[k][c][1] = acc[k][c][2] = acc[k][c][3] = 0;

        const u4_act_p2_q * aq_u = aq_base + (int64_t) u * ncg_total;
        const u4_act_p2_s * as_u = as_base + (int64_t) u * ncg_total;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 bq[NCG_W];
#pragma unroll
            for (int c = 0; c < NCG_W; ++c) {
                bq[c] = __ldg(&aq_u[c].q[j][lane]);
            }

            // Sub-block 2*j (bq.x, bq.y)
            const int s0 = 2 * j;
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                ggml_cuda_mma::tile<16, 8, int> A;
                ggml_cuda_mma::load_ldmatrix(A, sA_qs + (k * 16) * GSQ_PF_STRIDE_QS + s0 * 8, GSQ_PF_STRIDE_QS);
                if constexpr (type == GGML_TYPE_Q3_K) {
#pragma unroll
                    for (int c = 0; c < NCG_W; ++c) {
                        u4_mma_s8(acc[k][c], (uint32_t) A.x[0], (uint32_t) A.x[1], (uint32_t) A.x[2], (uint32_t) A.x[3], bq[c].x, bq[c].y);
                    }
                } else {
                    const int ls0 = (int) sA_ls[(k * 16 + g + 0) * 8 + s0];
                    const int ls1 = (int) sA_ls[(k * 16 + g + 8) * 8 + s0];
#pragma unroll
                    for (int c = 0; c < NCG_W; ++c) {
                        int q[4] = {0, 0, 0, 0};
                        u4_mma_s8(q, (uint32_t) A.x[0], (uint32_t) A.x[1], (uint32_t) A.x[2], (uint32_t) A.x[3], bq[c].x, bq[c].y);
                        acc[k][c][0] += q[0] * ls0;
                        acc[k][c][1] += q[1] * ls0;
                        acc[k][c][2] += q[2] * ls1;
                        acc[k][c][3] += q[3] * ls1;
                    }
                }
            }

            // Sub-block 2*j + 1 (bq.z, bq.w)
            const int s1 = 2 * j + 1;
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                ggml_cuda_mma::tile<16, 8, int> A;
                ggml_cuda_mma::load_ldmatrix(A, sA_qs + (k * 16) * GSQ_PF_STRIDE_QS + s1 * 8, GSQ_PF_STRIDE_QS);
                if constexpr (type == GGML_TYPE_Q3_K) {
#pragma unroll
                    for (int c = 0; c < NCG_W; ++c) {
                        u4_mma_s8(acc[k][c], (uint32_t) A.x[0], (uint32_t) A.x[1], (uint32_t) A.x[2], (uint32_t) A.x[3], bq[c].z, bq[c].w);
                    }
                } else {
                    const int ls0 = (int) sA_ls[(k * 16 + g + 0) * 8 + s1];
                    const int ls1 = (int) sA_ls[(k * 16 + g + 8) * 8 + s1];
#pragma unroll
                    for (int c = 0; c < NCG_W; ++c) {
                        int q[4] = {0, 0, 0, 0};
                        u4_mma_s8(q, (uint32_t) A.x[0], (uint32_t) A.x[1], (uint32_t) A.x[2], (uint32_t) A.x[3], bq[c].z, bq[c].w);
                        acc[k][c][0] += q[0] * ls0;
                        acc[k][c][1] += q[1] * ls0;
                        acc[k][c][2] += q[2] * ls1;
                        acc[k][c][3] += q[3] * ls1;
                    }
                }
            }
        }

        // Convert int32 accumulators to FP32 ONCE per 256-element unit.
        float d_row[NT][2];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            d_row[k][0] = sA_d[k * 16 + g + 0];
            d_row[k][1] = sA_d[k * 16 + g + 8];
        }
#pragma unroll
        for (int c = 0; c < NCG_W; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                sum[k][c][0] = fmaf(d_row[k][0] * su.x, (float) acc[k][c][0], sum[k][c][0]);
                sum[k][c][1] = fmaf(d_row[k][0] * su.y, (float) acc[k][c][1], sum[k][c][1]);
                sum[k][c][2] = fmaf(d_row[k][1] * su.x, (float) acc[k][c][2], sum[k][c][2]);
                sum[k][c][3] = fmaf(d_row[k][1] * su.y, (float) acc[k][c][3], sum[k][c][3]);
            }
        }

        __syncthreads();
    }

    // SMEM-staged coalesced epilogue: 2 passes of 64 columns (64 * 68 * 4 = 17,408 B == GSQ_PF_QS_BYTES).
    constexpr int STRIDE_R  = GSQ_PF_M_OUT + 4; // 68
    constexpr int PASSES    = 2;
    constexpr int PASS_COLS = GSQ_PF_N_OUT / PASSES; // 64
    float * const sOut = (float *) smem_raw;

    const int blk_col0  = bx * GSQ_PF_N_OUT;
    const int warp_col0 = wn * NCG_W * 8;

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        __syncthreads();
        const int col_lo = pass * PASS_COLS;
        const int col_hi = col_lo + PASS_COLS;
#pragma unroll
        for (int c = 0; c < NCG_W; ++c) {
            const int lc_base = warp_col0 + 8 * c + 2 * t;
            if (lc_base >= col_lo && lc_base < col_hi) {
                const int sc0 = lc_base - col_lo;
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const int sr0 = k * 16 + g;
                    sOut[(sc0 + 0) * STRIDE_R + sr0 + 0] = sum[k][c][0];
                    sOut[(sc0 + 1) * STRIDE_R + sr0 + 0] = sum[k][c][1];
                    sOut[(sc0 + 0) * STRIDE_R + sr0 + 8] = sum[k][c][2];
                    sOut[(sc0 + 1) * STRIDE_R + sr0 + 8] = sum[k][c][3];
                }
            }
        }
        __syncthreads();
        constexpr int VECS_PER_COL = GSQ_PF_M_OUT / 4; // 16
        constexpr int TOTAL_VECS   = PASS_COLS * VECS_PER_COL; // 1024
        const bool full_m = (blk_row0 + GSQ_PF_M_OUT <= nrows_x);
#pragma unroll
        for (int i = 0; i < TOTAL_VECS / NTHREADS; ++i) {
            const int idx = i * NTHREADS + tid;
            const int sc  = idx / VECS_PER_COL;
            const int vr  = idx % VECS_PER_COL;
            const int gc  = blk_col0 + col_lo + sc;
            const int gr  = blk_row0 + vr * 4;
            if (gc < ncol) {
                if (full_m || gr + 3 < nrows_x) {
                    *(float4 *)(&dst[(int64_t) gc * stride_col_dst + gr]) = *(const float4 *)(&sOut[sc * STRIDE_R + vr * 4]);
                } else {
                    for (int r = 0; r < 4 && gr + r < nrows_x; ++r) {
                        dst[(int64_t) gc * stride_col_dst + gr + r] = sOut[sc * STRIDE_R + vr * 4 + r];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, act_q, act_s, dst, nu, nrows_x, ncol, stride_row_x, stride_col_dst, mblks, nsets);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type>
static void launch_gsq_mul_mat_p2(
        const char * x, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s, float * dst,
        const int nu, const int nrows_x, const int ncol, const int64_t stride_row_x, const int64_t stride_col_dst,
        const int nsets, cudaStream_t stream) {
    constexpr int smem = gsq_pf_smem_bytes(type);
    static const bool configured = []() {
        CUDA_SET_SHARED_MEMORY_LIMIT((gsq_mul_mat_p2_s8<type>), smem);
        if constexpr (smem * 2 > 49152) {
            cudaFuncSetAttribute(gsq_mul_mat_p2_s8<type>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        return true;
    }();
    GGML_UNUSED(configured);

    const int mblks = (nrows_x + GSQ_PF_M_OUT - 1) / GSQ_PF_M_OUT;
    const dim3 grid(nsets, mblks, 1);
    const dim3 block(32, 4, 1);
    gsq_mul_mat_p2_s8<type><<<grid, block, smem, stream>>>(
        x, act_q, act_s, dst, nu, nrows_x, ncol, stride_row_x, stride_col_dst, mblks, nsets);
}
