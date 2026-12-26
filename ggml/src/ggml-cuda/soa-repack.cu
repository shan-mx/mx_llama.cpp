#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "quantize.cuh"
#include "quantize-unpack.cuh"
#include "soa-p2.cuh"
#include "dflash2.cuh"
#include "soa-repack.cuh"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

static constexpr int SOA_RP_MAX_NCG   = 4;
static constexpr int SOA_RP_NCOLS     = 8;
static constexpr int SOA_RP_NROWS     = 16;
static constexpr int SOA_RP_MAX_BATCH = 12;

struct soa_rp_mats {
    const char * x[SOA_RP_MAX_BATCH];
    void       * dst[SOA_RP_MAX_BATCH];
    int          tile_end[SOA_RP_MAX_BATCH]; // prefix sum of 16-row tiles across batched siblings
    int          stride_dst[SOA_RP_MAX_BATCH];
    int          n;
};

// Prefill tile constants (64x128 2-blocks/SM layout)
static constexpr int SOA_RP_PF_M_OUT     = 64;
static constexpr int SOA_RP_PF_N_OUT     = 128;
static constexpr int SOA_RP_PF_STRIDE_QS = 68;
static constexpr int SOA_RP_PF_QS_BYTES  = SOA_RP_PF_M_OUT * SOA_RP_PF_STRIDE_QS * (int) sizeof(int); // 17,408 B
static constexpr int SOA_RP_PF_LS_BYTES  = SOA_RP_PF_M_OUT * 8 * (int) sizeof(int8_t);                //    512 B
static constexpr int SOA_RP_PF_D_BYTES   = SOA_RP_PF_M_OUT * (int) sizeof(float);                     //    256 B

static constexpr __host__ __device__ int soa_rp_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);   // 110 -> 1760 B/tile
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs); //  98 -> 1568 B/tile
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);    // 110 -> 1760 B/tile
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);  // 136 -> 2176 B/tile
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);    // 144 -> 2304 B/tile
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);    // 176 -> 2816 B/tile
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);    // 210 -> 3360 B/tile
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);    //  84 -> 1344 B/tile
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);   //  82 -> 1312 B/tile
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);  //  74 -> 1184 B/tile
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs); //  66 -> 1056 B/tile
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);   //  50 ->  800 B/tile
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);   //  56 ->  896 B/tile
        default:                return 0;
    }
}

static constexpr __host__ __device__ int soa_rp_tile_bytes(const ggml_type type) {
    return 16 * soa_rp_unit_size(type);
}

static constexpr __host__ __device__ int soa_rp_lut_bytes(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return  512 * (int) sizeof(uint32_t); // 2048 B
        case GGML_TYPE_IQ3_XXS: return  256 * (int) sizeof(uint32_t); // 1024 B
        case GGML_TYPE_IQ2_XXS: return  256 * (int) sizeof(uint64_t); // 2048 B
        case GGML_TYPE_IQ2_XS:  return  512 * (int) sizeof(uint64_t); // 4096 B
        case GGML_TYPE_IQ2_S:   return 1024 * (int) sizeof(uint64_t); // 8192 B
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return 2048 * (int) sizeof(uint32_t); // 8192 B
        default:                return 0;
    }
}

static __device__ __forceinline__ uint4 soa_ld_cs_u4(const void * p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint2 soa_ld_cs_u2(const void * p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t soa_ld_cs_u32(const void * p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ void soa_mma_k16(int (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// ============================================================================
// 1. In-Place GPU Repack Kernels (1 warp per 16-row x 256-elem tile, 0 extra VRAM)
// ============================================================================

template <ggml_type type>
static __global__ void soa_repack_tile_kernel(
        const char * __restrict__ src, char * __restrict__ dst,
        const int nu, const int64_t stride_row_src) {
    constexpr int unit_size  = soa_rp_unit_size(type);
    constexpr int tile_bytes = soa_rp_tile_bytes(type);

    const int tile_row = blockIdx.x;
    const int u        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    const char * xr0 = src + (int64_t) (tile_row * 16 + g + 0) * stride_row_src + (int64_t) u * unit_size;
    const char * xr1 = src + (int64_t) (tile_row * 16 + g + 8) * stride_row_src + (int64_t) u * unit_size;
    char * out = dst + ((int64_t) tile_row * nu + u) * tile_bytes;

    if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * b0 = (const block_iq3_s *) xr0;
        const block_iq3_s * b1 = (const block_iq3_s *) xr1;

        uint4 qs0, qs1;
        uint32_t * q0p = &qs0.x;
        uint32_t * q1p = &qs1.x;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            q0p[s] = (uint32_t) b0->qs[8 * s + t]
                   | ((uint32_t) b0->qs[8 * s + 4 + t] << 8)
                   | ((uint32_t) b1->qs[8 * s + t] << 16)
                   | ((uint32_t) b1->qs[8 * s + 4 + t] << 24);
            const int s2 = s + 4;
            q1p[s] = (uint32_t) b0->qs[8 * s2 + t]
                   | ((uint32_t) b0->qs[8 * s2 + 4 + t] << 8)
                   | ((uint32_t) b1->qs[8 * s2 + t] << 16)
                   | ((uint32_t) b1->qs[8 * s2 + 4 + t] << 24);
        }
        ((uint4 *) (out +   0))[lane] = qs0;
        ((uint4 *) (out + 512))[lane] = qs1;

        uint4 sg;
        uint32_t * sgp = &sg.x;
        auto pack_sb = [&](const block_iq3_s * bx, const int s) -> uint32_t {
            const uint32_t lo4 = (bx->signs[4 * s + (t >> 1)] >> (4 * (t & 1))) & 0x0Fu;
            const uint32_t hi4 = (bx->signs[4 * s + 2 + (t >> 1)] >> (4 * (t & 1))) & 0x0Fu;
            return lo4 | (hi4 << 4);
        };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
            sgp[p] = pack_sb(b0, s0) | (pack_sb(b1, s0) << 8) | (pack_sb(b0, s1) << 16) | (pack_sb(b1, s1) << 24);
        }
        ((uint4 *) (out + 1024))[lane] = sg;

        uint32_t qh_bits = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t h0 = b0->qh[s];
            const uint32_t h1 = b1->qh[s];
            const uint32_t bits4 = ((h0 >> t) & 1u)
                                 | (((h0 >> (4 + t)) & 1u) << 1)
                                 | (((h1 >> t) & 1u) << 2)
                                 | (((h1 >> (4 + t)) & 1u) << 3);
            qh_bits |= (bits4 << (4 * s));
        }
        ((uint32_t *) (out + 1536))[lane] = qh_bits;

        uint32_t * sc_d = (uint32_t *) (out + 1664);
        if (t == 0) {
            sc_d[3 * g + 0] = (uint32_t) get_int_b2(b0->scales, 0);
        } else if (t == 1) {
            sc_d[3 * g + 1] = (uint32_t) get_int_b2(b1->scales, 0);
        } else if (t == 2) {
            const half2 d01 = make_half2(b0->d, b1->d);
            sc_d[3 * g + 2] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * b0 = (const block_iq3_xxs *) xr0;
        const block_iq3_xxs * b1 = (const block_iq3_xxs *) xr1;

        uint4 qs0, qs1;
        uint32_t * q0p = &qs0.x;
        uint32_t * q1p = &qs1.x;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            q0p[s] = (uint32_t) b0->qs[8 * s + t]
                   | ((uint32_t) b0->qs[8 * s + 4 + t] << 8)
                   | ((uint32_t) b1->qs[8 * s + t] << 16)
                   | ((uint32_t) b1->qs[8 * s + 4 + t] << 24);
            const int s2 = s + 4;
            q1p[s] = (uint32_t) b0->qs[8 * s2 + t]
                   | ((uint32_t) b0->qs[8 * s2 + 4 + t] << 8)
                   | ((uint32_t) b1->qs[8 * s2 + t] << 16)
                   | ((uint32_t) b1->qs[8 * s2 + 4 + t] << 24);
        }
        ((uint4 *) (out +   0))[lane] = qs0;
        ((uint4 *) (out + 512))[lane] = qs1;

        uint4 aux;
        aux.x = (uint32_t) get_int_b2(b0->qs, QK_K / 16 + 2 * t + 0);
        aux.y = (uint32_t) get_int_b2(b1->qs, QK_K / 16 + 2 * t + 0);
        aux.z = (uint32_t) get_int_b2(b0->qs, QK_K / 16 + 2 * t + 1);
        aux.w = (uint32_t) get_int_b2(b1->qs, QK_K / 16 + 2 * t + 1);
        ((uint4 *) (out + 1024))[lane] = aux;

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 1536))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const block_q3_K * b0 = (const block_q3_K *) xr0;
        const block_q3_K * b1 = (const block_q3_K *) xr1;

        uint4 qs0 = make_uint4(
            (uint32_t) get_int_b2(b0->qs +  0, t),
            (uint32_t) get_int_b2(b0->qs + 16, t),
            (uint32_t) get_int_b2(b0->qs + 32, t),
            (uint32_t) get_int_b2(b0->qs + 48, t));
        uint4 qs1 = make_uint4(
            (uint32_t) get_int_b2(b1->qs +  0, t),
            (uint32_t) get_int_b2(b1->qs + 16, t),
            (uint32_t) get_int_b2(b1->qs + 32, t),
            (uint32_t) get_int_b2(b1->qs + 48, t));
        uint4 hm = make_uint4(
            (uint32_t) get_int_b2(b0->hmask +  0, t),
            (uint32_t) get_int_b2(b0->hmask + 16, t),
            (uint32_t) get_int_b2(b1->hmask +  0, t),
            (uint32_t) get_int_b2(b1->hmask + 16, t));
        ((uint4 *) (out +    0))[lane] = qs0;
        ((uint4 *) (out +  512))[lane] = qs1;
        ((uint4 *) (out + 1024))[lane] = hm;

        uint32_t * meta = (uint32_t *) (out + 1536) + 7 * g;
        if (t == 0) {
            meta[0] = (uint32_t) get_int_b2(b0->scales, 0);
            meta[1] = (uint32_t) get_int_b2(b0->scales, 1);
        } else if (t == 1) {
            meta[2] = (uint32_t) get_int_b2(b0->scales, 2);
            meta[3] = (uint32_t) get_int_b2(b1->scales, 0);
        } else if (t == 2) {
            meta[4] = (uint32_t) get_int_b2(b1->scales, 1);
            meta[5] = (uint32_t) get_int_b2(b1->scales, 2);
        } else {
            const half2 d01 = make_half2(b0->d, b1->d);
            meta[6] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs * b0 = (const block_iq4_xs *) xr0;
        const block_iq4_xs * b1 = (const block_iq4_xs *) xr1;

        uint4 q00 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  0, t),
            (uint32_t) get_int_b4(b0->qs + 16, t),
            (uint32_t) get_int_b4(b0->qs + 32, t),
            (uint32_t) get_int_b4(b0->qs + 48, t));
        uint4 q01 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  64, t),
            (uint32_t) get_int_b4(b0->qs +  80, t),
            (uint32_t) get_int_b4(b0->qs +  96, t),
            (uint32_t) get_int_b4(b0->qs + 112, t));
        uint4 q10 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  0, t),
            (uint32_t) get_int_b4(b1->qs + 16, t),
            (uint32_t) get_int_b4(b1->qs + 32, t),
            (uint32_t) get_int_b4(b1->qs + 48, t));
        uint4 q11 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  64, t),
            (uint32_t) get_int_b4(b1->qs +  80, t),
            (uint32_t) get_int_b4(b1->qs +  96, t),
            (uint32_t) get_int_b4(b1->qs + 112, t));
        ((uint4 *) (out +    0))[lane] = q00;
        ((uint4 *) (out +  512))[lane] = q01;
        ((uint4 *) (out + 1024))[lane] = q10;
        ((uint4 *) (out + 1536))[lane] = q11;

        uint32_t m = 0;
        if (t == 0) {
            m = (uint32_t) get_int_b4(b0->scales_l, 0);
        } else if (t == 1) {
            const uint16_t dh = *(const uint16_t *) &b0->d;
            m = (uint32_t) b0->scales_h | ((uint32_t) dh << 16);
        } else if (t == 2) {
            m = (uint32_t) get_int_b4(b1->scales_l, 0);
        } else {
            const uint16_t dh = *(const uint16_t *) &b1->d;
            m = (uint32_t) b1->scales_h | ((uint32_t) dh << 16);
        }
        ((uint32_t *) (out + 2048))[lane] = m;
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        // 16 * 144 = 2,304 B: q00[32](512B) + q01[32](512B) + q10[32](512B) + q11[32](512B) + hdr[32](256B)
        const block_q4_K * b0 = (const block_q4_K *) xr0;
        const block_q4_K * b1 = (const block_q4_K *) xr1;

        uint4 q00 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  0, t),
            (uint32_t) get_int_b4(b0->qs + 16, t),
            (uint32_t) get_int_b4(b0->qs + 32, t),
            (uint32_t) get_int_b4(b0->qs + 48, t));
        uint4 q01 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  64, t),
            (uint32_t) get_int_b4(b0->qs +  80, t),
            (uint32_t) get_int_b4(b0->qs +  96, t),
            (uint32_t) get_int_b4(b0->qs + 112, t));
        uint4 q10 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  0, t),
            (uint32_t) get_int_b4(b1->qs + 16, t),
            (uint32_t) get_int_b4(b1->qs + 32, t),
            (uint32_t) get_int_b4(b1->qs + 48, t));
        uint4 q11 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  64, t),
            (uint32_t) get_int_b4(b1->qs +  80, t),
            (uint32_t) get_int_b4(b1->qs +  96, t),
            (uint32_t) get_int_b4(b1->qs + 112, t));
        ((uint4 *) (out +    0))[lane] = q00;
        ((uint4 *) (out +  512))[lane] = q01;
        ((uint4 *) (out + 1024))[lane] = q10;
        ((uint4 *) (out + 1536))[lane] = q11;

        uint2 hdr;
        if (t < 3) {
            hdr = make_uint2((uint32_t) get_int_b4(b0->scales, t), (uint32_t) get_int_b4(b1->scales, t));
        } else {
            hdr = make_uint2(*(const uint32_t *) &b0->dm, *(const uint32_t *) &b1->dm);
        }
        ((uint2 *) (out + 2048))[lane] = hdr;
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        // 16 * 176 = 2,816 B: q00(512B) + q01(512B) + q10(512B) + q11(512B) + qh(512B) + hdr(256B)
        const block_q5_K * b0 = (const block_q5_K *) xr0;
        const block_q5_K * b1 = (const block_q5_K *) xr1;

        uint4 q00 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  0, t),
            (uint32_t) get_int_b4(b0->qs + 16, t),
            (uint32_t) get_int_b4(b0->qs + 32, t),
            (uint32_t) get_int_b4(b0->qs + 48, t));
        uint4 q01 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  64, t),
            (uint32_t) get_int_b4(b0->qs +  80, t),
            (uint32_t) get_int_b4(b0->qs +  96, t),
            (uint32_t) get_int_b4(b0->qs + 112, t));
        uint4 q10 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  0, t),
            (uint32_t) get_int_b4(b1->qs + 16, t),
            (uint32_t) get_int_b4(b1->qs + 32, t),
            (uint32_t) get_int_b4(b1->qs + 48, t));
        uint4 q11 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  64, t),
            (uint32_t) get_int_b4(b1->qs +  80, t),
            (uint32_t) get_int_b4(b1->qs +  96, t),
            (uint32_t) get_int_b4(b1->qs + 112, t));
        uint4 qh = make_uint4(
            (uint32_t) get_int_b4(b0->qh +  0, t),
            (uint32_t) get_int_b4(b0->qh + 16, t),
            (uint32_t) get_int_b4(b1->qh +  0, t),
            (uint32_t) get_int_b4(b1->qh + 16, t));
        ((uint4 *) (out +    0))[lane] = q00;
        ((uint4 *) (out +  512))[lane] = q01;
        ((uint4 *) (out + 1024))[lane] = q10;
        ((uint4 *) (out + 1536))[lane] = q11;
        ((uint4 *) (out + 2048))[lane] = qh;

        uint2 hdr;
        if (t < 3) {
            hdr = make_uint2((uint32_t) get_int_b4(b0->scales, t), (uint32_t) get_int_b4(b1->scales, t));
        } else {
            hdr = make_uint2(*(const uint32_t *) &b0->dm, *(const uint32_t *) &b1->dm);
        }
        ((uint2 *) (out + 2560))[lane] = hdr;
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        // 16 * 210 = 3,360 B: ql00(512) + ql01(512) + ql10(512) + ql11(512) + qh0(512) + qh1(512) + scw(256) + d01(32)
        // Note: sizeof(block_q6_K) = 210 (2-byte aligned), so all source reads use get_int_b2.
        const block_q6_K * b0 = (const block_q6_K *) xr0;
        const block_q6_K * b1 = (const block_q6_K *) xr1;

        uint4 ql00 = make_uint4(
            (uint32_t) get_int_b2(b0->ql +  0, t),
            (uint32_t) get_int_b2(b0->ql + 16, t),
            (uint32_t) get_int_b2(b0->ql + 32, t),
            (uint32_t) get_int_b2(b0->ql + 48, t));
        uint4 ql01 = make_uint4(
            (uint32_t) get_int_b2(b0->ql +  64, t),
            (uint32_t) get_int_b2(b0->ql +  80, t),
            (uint32_t) get_int_b2(b0->ql +  96, t),
            (uint32_t) get_int_b2(b0->ql + 112, t));
        uint4 ql10 = make_uint4(
            (uint32_t) get_int_b2(b1->ql +  0, t),
            (uint32_t) get_int_b2(b1->ql + 16, t),
            (uint32_t) get_int_b2(b1->ql + 32, t),
            (uint32_t) get_int_b2(b1->ql + 48, t));
        uint4 ql11 = make_uint4(
            (uint32_t) get_int_b2(b1->ql +  64, t),
            (uint32_t) get_int_b2(b1->ql +  80, t),
            (uint32_t) get_int_b2(b1->ql +  96, t),
            (uint32_t) get_int_b2(b1->ql + 112, t));
        uint4 qh0 = make_uint4(
            (uint32_t) get_int_b2(b0->qh +  0, t),
            (uint32_t) get_int_b2(b0->qh + 16, t),
            (uint32_t) get_int_b2(b0->qh + 32, t),
            (uint32_t) get_int_b2(b0->qh + 48, t));
        uint4 qh1 = make_uint4(
            (uint32_t) get_int_b2(b1->qh +  0, t),
            (uint32_t) get_int_b2(b1->qh + 16, t),
            (uint32_t) get_int_b2(b1->qh + 32, t),
            (uint32_t) get_int_b2(b1->qh + 48, t));
        ((uint4 *) (out +    0))[lane] = ql00;
        ((uint4 *) (out +  512))[lane] = ql01;
        ((uint4 *) (out + 1024))[lane] = ql10;
        ((uint4 *) (out + 1536))[lane] = ql11;
        ((uint4 *) (out + 2048))[lane] = qh0;
        ((uint4 *) (out + 2560))[lane] = qh1;

        const uint2 scw = make_uint2(
            (uint32_t) get_int_b2(b0->scales, t),
            (uint32_t) get_int_b2(b1->scales, t));
        ((uint2 *) (out + 3072))[lane] = scw;

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 3328))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const block_q2_K * b0 = (const block_q2_K *) xr0;
        const block_q2_K * b1 = (const block_q2_K *) xr1;

        uint4 qs0 = make_uint4(
            (uint32_t) get_int_b4(b0->qs +  0, t),
            (uint32_t) get_int_b4(b0->qs + 16, t),
            (uint32_t) get_int_b4(b0->qs + 32, t),
            (uint32_t) get_int_b4(b0->qs + 48, t));
        uint4 qs1 = make_uint4(
            (uint32_t) get_int_b4(b1->qs +  0, t),
            (uint32_t) get_int_b4(b1->qs + 16, t),
            (uint32_t) get_int_b4(b1->qs + 32, t),
            (uint32_t) get_int_b4(b1->qs + 48, t));
        ((uint4 *) (out +   0))[lane] = qs0;
        ((uint4 *) (out + 512))[lane] = qs1;

        uint2 sc = make_uint2(
            (uint32_t) get_int_b4(b0->scales, t),
            (uint32_t) get_int_b4(b1->scales, t));
        ((uint2 *) (out + 1024))[lane] = sc;

        if (t == 0) {
            uint2 dm = make_uint2(*(const uint32_t *) &b0->dm, *(const uint32_t *) &b1->dm);
            ((uint2 *) (out + 1280))[g] = dm;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        // 16 * 82 = 1,312 B: qs[32](512B) + sg[32](512B) + qh_sc[32](256B) + d01[8](32B)
        const block_iq2_s * b0 = (const block_iq2_s *) xr0;
        const block_iq2_s * b1 = (const block_iq2_s *) xr1;

        uint4 qs, sg;
        uint32_t * qsp = &qs.x;
        uint32_t * sgp = &sg.x;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
            qsp[p] = (uint32_t) b0->qs[4 * s0 + t]
                   | ((uint32_t) b1->qs[4 * s0 + t] << 8)
                   | ((uint32_t) b0->qs[4 * s1 + t] << 16)
                   | ((uint32_t) b1->qs[4 * s1 + t] << 24);
            sgp[p] = (uint32_t) b0->qs[32 + 4 * s0 + t]
                   | ((uint32_t) b1->qs[32 + 4 * s0 + t] << 8)
                   | ((uint32_t) b0->qs[32 + 4 * s1 + t] << 16)
                   | ((uint32_t) b1->qs[32 + 4 * s1 + t] << 24);
        }
        ((uint4 *) (out +    0))[lane] = qs;
        ((uint4 *) (out +  512))[lane] = sg;

        const uint32_t qh_w = (uint32_t) b0->qh[2 * t + 0]
                            | ((uint32_t) b0->qh[2 * t + 1] << 8)
                            | ((uint32_t) b1->qh[2 * t + 0] << 16)
                            | ((uint32_t) b1->qh[2 * t + 1] << 24);
        const uint32_t sc_w = (uint32_t) b0->scales[2 * t + 0]
                            | ((uint32_t) b0->scales[2 * t + 1] << 8)
                            | ((uint32_t) b1->scales[2 * t + 0] << 16)
                            | ((uint32_t) b1->scales[2 * t + 1] << 24);
        ((uint2 *) (out + 1024))[lane] = make_uint2(qh_w, sc_w);

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 1280))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        // 16 * 74 = 1,184 B: qs0[32](512B) + qs1[32](512B) + sc[32](128B) + d01[8](32B)
        const block_iq2_xs * b0 = (const block_iq2_xs *) xr0;
        const block_iq2_xs * b1 = (const block_iq2_xs *) xr1;

        uint4 qs0, qs1;
        uint32_t * q0p = &qs0.x;
        uint32_t * q1p = &qs1.x;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            q0p[s] = (uint32_t) b0->qs[4 * s + t] | ((uint32_t) b1->qs[4 * s + t] << 16);
            q1p[s] = (uint32_t) b0->qs[4 * (s + 4) + t] | ((uint32_t) b1->qs[4 * (s + 4) + t] << 16);
        }
        ((uint4 *) (out +    0))[lane] = qs0;
        ((uint4 *) (out +  512))[lane] = qs1;

        const uint32_t sc_w = (uint32_t) b0->scales[2 * t + 0]
                            | ((uint32_t) b0->scales[2 * t + 1] << 8)
                            | ((uint32_t) b1->scales[2 * t + 0] << 16)
                            | ((uint32_t) b1->scales[2 * t + 1] << 24);
        ((uint32_t *) (out + 1024))[lane] = sc_w;

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 1152))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        // 16 * 66 = 1,056 B: qs0[32](512B) + qs1[32](512B) + d01[8](32B)
        // Lane t=0: b0 aux8(32b), t=1: b1 aux8(32b), t=2: b0 aux32(32b), t=3: b1 aux32(32b)
        const block_iq2_xxs * b0 = (const block_iq2_xxs *) xr0;
        const block_iq2_xxs * b1 = (const block_iq2_xxs *) xr1;

        uint4 qs0, qs1;
        uint32_t * q0p = &qs0.x;
        uint32_t * q1p = &qs1.x;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int s2 = s + 4;
            if (t == 0) {
                q0p[s] = (uint32_t) get_int_b2(b0->qs, 2 * s  + 0);
                q1p[s] = (uint32_t) get_int_b2(b0->qs, 2 * s2 + 0);
            } else if (t == 1) {
                q0p[s] = (uint32_t) get_int_b2(b1->qs, 2 * s  + 0);
                q1p[s] = (uint32_t) get_int_b2(b1->qs, 2 * s2 + 0);
            } else if (t == 2) {
                q0p[s] = (uint32_t) get_int_b2(b0->qs, 2 * s  + 1);
                q1p[s] = (uint32_t) get_int_b2(b0->qs, 2 * s2 + 1);
            } else {
                q0p[s] = (uint32_t) get_int_b2(b1->qs, 2 * s  + 1);
                q1p[s] = (uint32_t) get_int_b2(b1->qs, 2 * s2 + 1);
            }
        }
        ((uint4 *) (out +   0))[lane] = qs0;
        ((uint4 *) (out + 512))[lane] = qs1;

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 1024))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        // 16 * 50 = 800 B: qs[32](512B) + qh[32](256B) + d01[8](32B)
        const block_iq1_s * b0 = (const block_iq1_s *) xr0;
        const block_iq1_s * b1 = (const block_iq1_s *) xr1;

        uint4 qs;
        uint32_t * qsp = &qs.x;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
            qsp[p] = (uint32_t) b0->qs[4 * s0 + t]
                   | ((uint32_t) b1->qs[4 * s0 + t] << 8)
                   | ((uint32_t) b0->qs[4 * s1 + t] << 16)
                   | ((uint32_t) b1->qs[4 * s1 + t] << 24);
        }
        ((uint4 *) (out + 0))[lane] = qs;

        const uint32_t qh0 = (uint32_t) b0->qh[2 * t + 0] | ((uint32_t) b1->qh[2 * t + 0] << 16);
        const uint32_t qh1 = (uint32_t) b0->qh[2 * t + 1] | ((uint32_t) b1->qh[2 * t + 1] << 16);
        ((uint2 *) (out + 512))[lane] = make_uint2(qh0, qh1);

        if (t == 0) {
            const half2 d01 = make_half2(b0->d, b1->d);
            ((uint32_t *) (out + 768))[g] = *(const uint32_t *) &d01;
        }
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        // 16 * 56 = 896 B: qs[32](512B) + qh[32](256B) + sc[32](128B)
        const block_iq1_m * b0 = (const block_iq1_m *) xr0;
        const block_iq1_m * b1 = (const block_iq1_m *) xr1;

        uint4 qs;
        uint32_t * qsp = &qs.x;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
            qsp[p] = (uint32_t) b0->qs[4 * s0 + t]
                   | ((uint32_t) b1->qs[4 * s0 + t] << 8)
                   | ((uint32_t) b0->qs[4 * s1 + t] << 16)
                   | ((uint32_t) b1->qs[4 * s1 + t] << 24);
        }
        ((uint4 *) (out + 0))[lane] = qs;

        const int s0 = 2 * t;
        const int s1 = 2 * t + 1;
        const uint32_t qh0 = (uint32_t) b0->qh[2 * s0 + 0]
                           | ((uint32_t) b0->qh[2 * s0 + 1] << 8)
                           | ((uint32_t) b1->qh[2 * s0 + 0] << 16)
                           | ((uint32_t) b1->qh[2 * s0 + 1] << 24);
        const uint32_t qh1 = (uint32_t) b0->qh[2 * s1 + 0]
                           | ((uint32_t) b0->qh[2 * s1 + 1] << 8)
                           | ((uint32_t) b1->qh[2 * s1 + 0] << 16)
                           | ((uint32_t) b1->qh[2 * s1 + 1] << 24);
        ((uint2 *) (out + 512))[lane] = make_uint2(qh0, qh1);

        const uint32_t sc0 = (uint32_t) b0->scales[2 * t] | ((uint32_t) b0->scales[2 * t + 1] << 8);
        const uint32_t sc1 = (uint32_t) b1->scales[2 * t] | ((uint32_t) b1->scales[2 * t + 1] << 8);
        ((uint32_t *) (out + 768))[lane] = sc0 | (sc1 << 16);
    }
}

// ============================================================================
// 2. Shared Helpers (LUT staging, Q3_K/Q2_K __byte_perm)
// ============================================================================

template <ggml_type type>
static __device__ __forceinline__ void soa_rp_stage_luts(uint32_t * s_lut, const int tid, const int nthreads) {
    constexpr int lut_bytes = soa_rp_lut_bytes(type);
    if constexpr (lut_bytes > 0) {
        int4 * s_lut4 = (int4 *) s_lut;
        const int4 * g_lut4 = nullptr;
        if constexpr (type == GGML_TYPE_IQ3_S)   { g_lut4 = (const int4 *) iq3s_grid; }
        else if constexpr (type == GGML_TYPE_IQ3_XXS) { g_lut4 = (const int4 *) iq3xxs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_XXS) { g_lut4 = (const int4 *) iq2xxs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_XS)  { g_lut4 = (const int4 *) iq2xs_grid; }
        else if constexpr (type == GGML_TYPE_IQ2_S)   { g_lut4 = (const int4 *) iq2s_grid; }
        else if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) { g_lut4 = (const int4 *) iq1s_grid_gpu; }
        constexpr int n4 = lut_bytes / 16;
#pragma unroll
        for (int i = tid; i < n4; i += nthreads) {
            s_lut4[i] = g_lut4[i];
        }
        __syncthreads();
    }
    GGML_UNUSED_VARS(s_lut, tid, nthreads);
}

static __device__ __forceinline__ int soa_rp_unpack_q3k_sc(const uint32_t s0, const uint32_t s1, const uint32_t s2, const int ksc) {
    uint32_t tmp;
    if (ksc == 0) {
        tmp = (s0 & 0x0F0F0F0Fu) | ((s2 & 0x03030303u) << 4);
    } else if (ksc == 1) {
        tmp = (s1 & 0x0F0F0F0Fu) | (((s2 >> 2) & 0x03030303u) << 4);
    } else if (ksc == 2) {
        tmp = ((s0 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 4) & 0x03030303u) << 4);
    } else {
        tmp = ((s1 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 6) & 0x03030303u) << 4);
    }
    return __vsub4((int) tmp, 0x20202020);
}

static __device__ __forceinline__ uint32_t soa_rp_q3k_apply_sc(const int sc, const int qu) {
    const int sc2 = sc + sc, sc3 = sc2 + sc, sc4 = sc2 + sc2;
    const uint32_t lut_lo = __byte_perm(__byte_perm(sc4, sc3, 0x0040), __byte_perm(sc2, sc, 0x0040), 0x5410);
    const uint32_t lut_hi = __byte_perm(__byte_perm(0, -sc, 0x0040), __byte_perm(-sc2, -sc3, 0x0040), 0x5410);
    const uint32_t sel    = __byte_perm(qu | (qu >> 4), 0, 0x0020);
    return __byte_perm(lut_lo, lut_hi, sel);
}

static __device__ __forceinline__ uint32_t soa_rp_q2k_apply_sc(const uint32_t sc, const uint32_t q4) {
    const uint32_t lut = (sc << 8) | ((2u * sc) << 16) | ((3u * sc) << 24);
    const uint32_t sel = __byte_perm(q4 | (q4 >> 4), 0u, 0x0020);
    return __byte_perm(lut, 0u, sel);
}

// ============================================================================
// 3. Zero-SMEM Software-Pipelined Per-256 INT8 Decode Kernel (N = 1..32)
// ============================================================================

template <ggml_type type>
struct soa_rp_tile_regs;

template <> struct soa_rp_tile_regs<GGML_TYPE_IQ3_S>   { uint4 qs0, qs1, sg; uint32_t qh_w, mv; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ3_XXS> { uint4 qs0, qs1, aux; uint32_t d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_Q3_K>    { uint4 qs0, qs1, hm; uint32_t m0, m1; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ4_XS>  { uint4 q00, q01, q10, q11; uint32_t m; };
template <> struct soa_rp_tile_regs<GGML_TYPE_Q4_K>    { uint4 q00, q01, q10, q11; uint2 hdr; };
template <> struct soa_rp_tile_regs<GGML_TYPE_Q5_K>    { uint4 q00, q01, q10, q11, qh; uint2 hdr; };
template <> struct soa_rp_tile_regs<GGML_TYPE_Q6_K>    { uint4 ql00, ql01, ql10, ql11, qh0, qh1; uint2 scw; uint32_t d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_Q2_K>    { uint4 qs0, qs1; uint2 scw, dmw; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ2_S>   { uint4 qs, sg; uint2 qh_sc; uint32_t d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ2_XS>  { uint4 qs0, qs1; uint32_t sc_w, d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ2_XXS> { uint4 qs0, qs1; uint32_t d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ1_S>   { uint4 qs; uint2 qh; uint32_t d_u; };
template <> struct soa_rp_tile_regs<GGML_TYPE_IQ1_M>   { uint4 qs; uint2 qh; uint32_t sc; };

template <ggml_type type>
static __device__ __forceinline__ soa_rp_tile_regs<type> soa_rp_load_tile(const char * __restrict__ tile_ptr) {
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    soa_rp_tile_regs<type> r;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        r.qs0  = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1  = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.sg   = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.qh_w = soa_ld_cs_u32(tile_ptr + 1536 + lane * 4);
        r.mv   = (t < 3) ? soa_ld_cs_u32(tile_ptr + 1664 + (3 * g + t) * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        r.qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.aux = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1536 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        r.qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.hm  = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint32_t * mp = (const uint32_t *) (tile_ptr + 1536) + 7 * g;
        r.m0 = (t < 3) ? soa_ld_cs_u32(mp + 2 * t + 0) : soa_ld_cs_u32(mp + 6);
        r.m1 = (t < 3) ? soa_ld_cs_u32(mp + 2 * t + 1) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        r.q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        r.m   = soa_ld_cs_u32(tile_ptr + 2048 + lane * 4);
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        r.q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        r.hdr = soa_ld_cs_u2(tile_ptr + 2048 + lane * 8);
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        r.q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        r.qh  = soa_ld_cs_u4(tile_ptr + 2048 + lane * 16);
        r.hdr = soa_ld_cs_u2(tile_ptr + 2560 + lane * 8);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        r.ql00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.ql01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.ql10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        r.ql11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        r.qh0  = soa_ld_cs_u4(tile_ptr + 2048 + lane * 16);
        r.qh1  = soa_ld_cs_u4(tile_ptr + 2560 + lane * 16);
        r.scw  = soa_ld_cs_u2(tile_ptr + 3072 + lane * 8);
        r.d_u  = (t == 0) ? soa_ld_cs_u32(tile_ptr + 3328 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        r.qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.scw = soa_ld_cs_u2(tile_ptr + 1024 + lane * 8);
        r.dmw = (t == 0) ? soa_ld_cs_u2(tile_ptr + 1280 + g * 8) : make_uint2(0u, 0u);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        r.qs    = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.sg    = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.qh_sc = soa_ld_cs_u2(tile_ptr + 1024 + lane * 8);
        r.d_u   = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1280 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        r.qs0  = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1  = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.sc_w = soa_ld_cs_u32(tile_ptr + 1024 + lane * 4);
        r.d_u  = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1152 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        r.qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        r.qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        r.d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1024 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        r.qs  = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
        r.qh  = soa_ld_cs_u2(tile_ptr + 512 + lane * 8);
        r.d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 768 + g * 4) : 0u;
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        r.qs = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
        r.qh = soa_ld_cs_u2(tile_ptr + 512 + lane * 8);
        r.sc = soa_ld_cs_u32(tile_ptr + 768 + lane * 4);
    }
    return r;
}

template <ggml_type type, int ncg, bool has_lora>
static __device__ __forceinline__ void soa_rp_vec_dot_p2(
        const soa_rp_tile_regs<type> & tr,
        const u4_act_p2_q * __restrict__ aq_u,
        const u4_act_p2_s * __restrict__ as_u,
        const uint32_t * __restrict__ s_lut,
        const float lb0, const float lb1,
        float (&sum)[ncg][4]) {
    const int lane = threadIdx.x;
    const int t    = lane & 3;
    const unsigned mask = 0xFFFFFFFFu;

    auto mma_pair_s32 = [&](
            const int (&lo0)[2], const int (&hi0)[2], const int (&ls0)[2],
            const int (&lo1)[2], const int (&hi1)[2], const int (&ls1)[2],
            const int j, int (&acc)[ncg][4]) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const uint4 b2 = __ldg(&aq_u[c].q[j][lane]);
            int q0[4] = {0, 0, 0, 0};
            int q1[4] = {0, 0, 0, 0};
            u4_mma_s8(q0, (uint32_t) lo0[0], (uint32_t) lo0[1], (uint32_t) hi0[0], (uint32_t) hi0[1], b2.x, b2.y);
            u4_mma_s8(q1, (uint32_t) lo1[0], (uint32_t) lo1[1], (uint32_t) hi1[0], (uint32_t) hi1[1], b2.z, b2.w);
            acc[c][0] += q0[0] * ls0[0] + q1[0] * ls1[0];
            acc[c][1] += q0[1] * ls0[0] + q1[1] * ls1[0];
            acc[c][2] += q0[2] * ls0[1] + q1[2] * ls1[1];
            acc[c][3] += q0[3] * ls0[1] + q1[3] * ls1[1];
        }
    };

    auto mma_k16_pair_s32 = [&](
            const int (&lo0)[2], const int (&hi0)[2], const int (&scl0)[2], const int (&sch0)[2],
            const int (&lo1)[2], const int (&hi1)[2], const int (&scl1)[2], const int (&sch1)[2],
            const int j, int (&acc)[ncg][4]) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const uint4 b2 = __ldg(&aq_u[c].q[j][lane]);
            int ql0[4] = {0, 0, 0, 0}, qh0[4] = {0, 0, 0, 0};
            int ql1[4] = {0, 0, 0, 0}, qh1[4] = {0, 0, 0, 0};
            soa_mma_k16(ql0, (uint32_t) lo0[0], (uint32_t) lo0[1], b2.x);
            soa_mma_k16(qh0, (uint32_t) hi0[0], (uint32_t) hi0[1], b2.y);
            soa_mma_k16(ql1, (uint32_t) lo1[0], (uint32_t) lo1[1], b2.z);
            soa_mma_k16(qh1, (uint32_t) hi1[0], (uint32_t) hi1[1], b2.w);
            acc[c][0] += ql0[0] * scl0[0] + qh0[0] * sch0[0] + ql1[0] * scl1[0] + qh1[0] * sch1[0];
            acc[c][1] += ql0[1] * scl0[0] + qh0[1] * sch0[0] + ql1[1] * scl1[0] + qh1[1] * sch1[0];
            acc[c][2] += ql0[2] * scl0[1] + qh0[2] * sch0[1] + ql1[2] * scl1[1] + qh1[2] * sch1[1];
            acc[c][3] += ql0[3] * scl0[1] + qh0[3] * sch0[1] + ql1[3] * scl1[1] + qh1[3] * sch1[1];
        }
    };

    auto finish_unit = [&](const float d0, const float d1, const int (&acc)[ncg][4]) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            sum[c][0] = fmaf(d0 * su.x, (float) acc[c][0], sum[c][0]);
            sum[c][1] = fmaf(d0 * su.y, (float) acc[c][1], sum[c][1]);
            sum[c][2] = fmaf(d1 * su.x, (float) acc[c][2], sum[c][2]);
            sum[c][3] = fmaf(d1 * su.y, (float) acc[c][3], sum[c][3]);
            if constexpr (has_lora) {
                const float2 la = __ldg(&as_u[c].la[t]);
                sum[c][0] = fmaf(lb0, la.x, sum[c][0]);
                sum[c][1] = fmaf(lb0, la.y, sum[c][1]);
                sum[c][2] = fmaf(lb1, la.x, sum[c][2]);
                sum[c][3] = fmaf(lb1, la.y, sum[c][3]);
            }
        }
    };

    if constexpr (type == GGML_TYPE_IQ3_S) {
        const uint32_t sc0 = __shfl_sync(mask, tr.mv, 0, 4);
        const uint32_t sc1 = __shfl_sync(mask, tr.mv, 1, 4);
        const uint32_t d_u = __shfl_sync(mask, tr.mv, 2, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);

        uint32_t qh_w = tr.qh_w;
        const uint32_t q_arr[8]  = { tr.qs0.x, tr.qs0.y, tr.qs0.z, tr.qs0.w, tr.qs1.x, tr.qs1.y, tr.qs1.z, tr.qs1.w };
        const uint32_t sg_arr[4] = { tr.sg.x, tr.sg.y, tr.sg.z, tr.sg.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw0 = q_arr[2 * j + 0];
            const uint32_t qw1 = q_arr[2 * j + 1];
            const uint32_t sgw = sg_arr[j];
            int lo0[2], hi0[2], ls0[2];
            int lo1[2], hi1[2], ls1[2];
            {
                const int g0l = (int) s_lut[((qw0 >>  0) & 0xFFu) | ((qh_w << 8) & 0x100u)];
                const int g0h = (int) s_lut[((qw0 >>  8) & 0xFFu) | ((qh_w << 7) & 0x100u)];
                const int g1l = (int) s_lut[((qw0 >> 16) & 0xFFu) | ((qh_w << 6) & 0x100u)];
                const int g1h = (int) s_lut[((qw0 >> 24) & 0xFFu) | ((qh_w << 5) & 0x100u)];
                qh_w >>= 4;
                const uint32_t sb0 = sgw & 0xFFu;
                const uint32_t sb1 = (sgw >> 8) & 0xFFu;
                const int m0l = __vcmpne4(((sb0 & 0x03u) << 7) | ((sb0 & 0x0Cu) << 21), 0);
                const int m0h = __vcmpne4(((sb0 & 0x30u) << 3) | ((sb0 & 0xC0u) << 17), 0);
                const int m1l = __vcmpne4(((sb1 & 0x03u) << 7) | ((sb1 & 0x0Cu) << 21), 0);
                const int m1h = __vcmpne4(((sb1 & 0x30u) << 3) | ((sb1 & 0xC0u) << 17), 0);
                lo0[0] = __vsub4(g0l ^ m0l, m0l);
                hi0[0] = __vsub4(g0h ^ m0h, m0h);
                lo0[1] = __vsub4(g1l ^ m1l, m1l);
                hi0[1] = __vsub4(g1h ^ m1h, m1h);
                ls0[0] = 1 + 2 * (int) ((sc0 >> (8 * j)) & 0x0Fu);
                ls0[1] = 1 + 2 * (int) ((sc1 >> (8 * j)) & 0x0Fu);
            }
            {
                const int g0l = (int) s_lut[((qw1 >>  0) & 0xFFu) | ((qh_w << 8) & 0x100u)];
                const int g0h = (int) s_lut[((qw1 >>  8) & 0xFFu) | ((qh_w << 7) & 0x100u)];
                const int g1l = (int) s_lut[((qw1 >> 16) & 0xFFu) | ((qh_w << 6) & 0x100u)];
                const int g1h = (int) s_lut[((qw1 >> 24) & 0xFFu) | ((qh_w << 5) & 0x100u)];
                qh_w >>= 4;
                const uint32_t sb0 = (sgw >> 16) & 0xFFu;
                const uint32_t sb1 = (sgw >> 24) & 0xFFu;
                const int m0l = __vcmpne4(((sb0 & 0x03u) << 7) | ((sb0 & 0x0Cu) << 21), 0);
                const int m0h = __vcmpne4(((sb0 & 0x30u) << 3) | ((sb0 & 0xC0u) << 17), 0);
                const int m1l = __vcmpne4(((sb1 & 0x03u) << 7) | ((sb1 & 0x0Cu) << 21), 0);
                const int m1h = __vcmpne4(((sb1 & 0x30u) << 3) | ((sb1 & 0xC0u) << 17), 0);
                lo1[0] = __vsub4(g0l ^ m0l, m0l);
                hi1[0] = __vsub4(g0h ^ m0h, m0h);
                lo1[1] = __vsub4(g1l ^ m1l, m1l);
                hi1[1] = __vsub4(g1h ^ m1h, m1h);
                ls1[0] = 1 + 2 * (int) ((sc0 >> (8 * j + 4)) & 0x0Fu);
                ls1[1] = 1 + 2 * (int) ((sc1 >> (8 * j + 4)) & 0x0Fu);
            }
            mma_pair_s32(lo0, hi0, ls0, lo1, hi1, ls1, j, acc);
        }
        finish_unit(d01.x, d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);
        const uint32_t smask = (t & 1) ? 0x80402010u : 0x08040201u;
        const int sh_lo      = 7 * (t >> 1);
        const int sh_hi      = 7 * (2 + (t >> 1));
        const uint32_t q_arr[8] = { tr.qs0.x, tr.qs0.y, tr.qs0.z, tr.qs0.w, tr.qs1.x, tr.qs1.y, tr.qs1.z, tr.qs1.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a0_0 = __shfl_sync(mask, tr.aux.x, j, 4);
            const uint32_t a1_0 = __shfl_sync(mask, tr.aux.y, j, 4);
            const uint32_t a0_1 = __shfl_sync(mask, tr.aux.z, j, 4);
            const uint32_t a1_1 = __shfl_sync(mask, tr.aux.w, j, 4);
            const uint32_t qw0  = q_arr[2 * j + 0];
            const uint32_t qw1  = q_arr[2 * j + 1];
            int lo0[2], hi0[2], ls0[2];
            int lo1[2], hi1[2], ls1[2];
            {
                const int g0l = (int) s_lut[(qw0 >>  0) & 0xFFu];
                const int g0h = (int) s_lut[(qw0 >>  8) & 0xFFu];
                const int g1l = (int) s_lut[(qw0 >> 16) & 0xFFu];
                const int g1h = (int) s_lut[(qw0 >> 24) & 0xFFu];
                const int m0l = __vcmpne4(unpack_ksigns(a0_0 >> sh_lo) & smask, 0);
                const int m0h = __vcmpne4(unpack_ksigns(a0_0 >> sh_hi) & smask, 0);
                const int m1l = __vcmpne4(unpack_ksigns(a1_0 >> sh_lo) & smask, 0);
                const int m1h = __vcmpne4(unpack_ksigns(a1_0 >> sh_hi) & smask, 0);
                lo0[0] = __vsub4(g0l ^ m0l, m0l);
                hi0[0] = __vsub4(g0h ^ m0h, m0h);
                lo0[1] = __vsub4(g1l ^ m1l, m1l);
                hi0[1] = __vsub4(g1h ^ m1h, m1h);
                ls0[0] = 2 * (int) (a0_0 >> 28) + 1;
                ls0[1] = 2 * (int) (a1_0 >> 28) + 1;
            }
            {
                const int g0l = (int) s_lut[(qw1 >>  0) & 0xFFu];
                const int g0h = (int) s_lut[(qw1 >>  8) & 0xFFu];
                const int g1l = (int) s_lut[(qw1 >> 16) & 0xFFu];
                const int g1h = (int) s_lut[(qw1 >> 24) & 0xFFu];
                const int m0l = __vcmpne4(unpack_ksigns(a0_1 >> sh_lo) & smask, 0);
                const int m0h = __vcmpne4(unpack_ksigns(a0_1 >> sh_hi) & smask, 0);
                const int m1l = __vcmpne4(unpack_ksigns(a1_1 >> sh_lo) & smask, 0);
                const int m1h = __vcmpne4(unpack_ksigns(a1_1 >> sh_hi) & smask, 0);
                lo1[0] = __vsub4(g0l ^ m0l, m0l);
                hi1[0] = __vsub4(g0h ^ m0h, m0h);
                lo1[1] = __vsub4(g1l ^ m1l, m1l);
                hi1[1] = __vsub4(g1h ^ m1h, m1h);
                ls1[0] = 2 * (int) (a0_1 >> 28) + 1;
                ls1[1] = 2 * (int) (a1_1 >> 28) + 1;
            }
            mma_pair_s32(lo0, hi0, ls0, lo1, hi1, ls1, j, acc);
        }
        finish_unit(0.25f * d01.x, 0.25f * d01.y, acc);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const uint32_t s0_0 = __shfl_sync(mask, tr.m0, 0, 4);
        const uint32_t s0_1 = __shfl_sync(mask, tr.m1, 0, 4);
        const uint32_t s0_2 = __shfl_sync(mask, tr.m0, 1, 4);
        const uint32_t s1_0 = __shfl_sync(mask, tr.m1, 1, 4);
        const uint32_t s1_1 = __shfl_sync(mask, tr.m0, 2, 4);
        const uint32_t s1_2 = __shfl_sync(mask, tr.m1, 2, 4);
        const uint32_t d_u  = __shfl_sync(mask, tr.m0, 3, 4);
        const float2 d01    = __half22float2(*(const half2 *) &d_u);

        const uint32_t ql[2][2][2] = {
            {{ tr.qs0.x, tr.qs0.y }, { tr.qs0.z, tr.qs0.w }},
            {{ tr.qs1.x, tr.qs1.y }, { tr.qs1.z, tr.qs1.w }},
        };
        const uint32_t qh[2][2] = {{ tr.hm.x, tr.hm.y }, { tr.hm.z, tr.hm.w }};

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j0  = 2 * p;
                const int j1  = 2 * p + 1;
                const int s0  = 4 * n + j0;
                const int s1  = 4 * n + j1;
                const int ksc = 2 * n + p;
                const int sc_p0 = soa_rp_unpack_q3k_sc(s0_0, s0_1, s0_2, ksc);
                const int sc_p1 = soa_rp_unpack_q3k_sc(s1_0, s1_1, s1_2, ksc);

                const uint32_t a0_lo0 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p0 >>  0), (int) (((ql[0][n][0] >> (2 * j0)) & 0x03030303u) | (((qh[0][0] >> s0) & 0x01010101u) << 2)));
                const uint32_t a0_hi0 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p0 >>  8), (int) (((ql[0][n][1] >> (2 * j0)) & 0x03030303u) | (((qh[0][1] >> s0) & 0x01010101u) << 2)));
                const uint32_t a0_lo1 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p1 >>  0), (int) (((ql[1][n][0] >> (2 * j0)) & 0x03030303u) | (((qh[1][0] >> s0) & 0x01010101u) << 2)));
                const uint32_t a0_hi1 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p1 >>  8), (int) (((ql[1][n][1] >> (2 * j0)) & 0x03030303u) | (((qh[1][1] >> s0) & 0x01010101u) << 2)));

                const uint32_t a1_lo0 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p0 >> 16), (int) (((ql[0][n][0] >> (2 * j1)) & 0x03030303u) | (((qh[0][0] >> s1) & 0x01010101u) << 2)));
                const uint32_t a1_hi0 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p0 >> 24), (int) (((ql[0][n][1] >> (2 * j1)) & 0x03030303u) | (((qh[0][1] >> s1) & 0x01010101u) << 2)));
                const uint32_t a1_lo1 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p1 >> 16), (int) (((ql[1][n][0] >> (2 * j1)) & 0x03030303u) | (((qh[1][0] >> s1) & 0x01010101u) << 2)));
                const uint32_t a1_hi1 = soa_rp_q3k_apply_sc((int) (int8_t) (sc_p1 >> 24), (int) (((ql[1][n][1] >> (2 * j1)) & 0x03030303u) | (((qh[1][1] >> s1) & 0x01010101u) << 2)));

#pragma unroll
                for (int c = 0; c < ncg; ++c) {
                    const uint4 b2 = __ldg(&aq_u[c].q[ksc][lane]);
                    u4_mma_s8(acc[c], a0_lo0, a0_lo1, a0_hi0, a0_hi1, b2.x, b2.y);
                    u4_mma_s8(acc[c], a1_lo0, a1_lo1, a1_hi0, a1_hi1, b2.z, b2.w);
                }
            }
        }
        finish_unit(-d01.x, -d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const uint32_t sl0 = __shfl_sync(mask, tr.m, 0, 4);
        const uint32_t hd0 = __shfl_sync(mask, tr.m, 1, 4);
        const uint32_t sl1 = __shfl_sync(mask, tr.m, 2, 4);
        const uint32_t hd1 = __shfl_sync(mask, tr.m, 3, 4);
        const uint16_t d0h = (uint16_t) (hd0 >> 16);
        const uint16_t d1h = (uint16_t) (hd1 >> 16);
        const float d0 = __half2float(*(const half *) &d0h);
        const float d1 = __half2float(*(const half *) &d1h);

        const uint32_t q0_arr[8] = { tr.q00.x, tr.q00.y, tr.q00.z, tr.q00.w, tr.q01.x, tr.q01.y, tr.q01.z, tr.q01.w };
        const uint32_t q1_arr[8] = { tr.q10.x, tr.q10.y, tr.q10.z, tr.q10.w, tr.q11.x, tr.q11.y, tr.q11.z, tr.q11.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s0 = 2 * j;
            const int s1 = 2 * j + 1;
            const int2 v00 = get_int_from_table_16((int) q0_arr[s0], kvalues_iq4nl);
            const int2 v10 = get_int_from_table_16((int) q1_arr[s0], kvalues_iq4nl);
            const int2 v01 = get_int_from_table_16((int) q0_arr[s1], kvalues_iq4nl);
            const int2 v11 = get_int_from_table_16((int) q1_arr[s1], kvalues_iq4nl);
            const int lo0[2] = { v00.x, v10.x }, hi0[2] = { v00.y, v10.y };
            const int lo1[2] = { v01.x, v11.x }, hi1[2] = { v01.y, v11.y };
            const int ls0[2] = {
                (int) (((sl0 >> (4 * s0)) & 0x0Fu) | (((hd0 >> (2 * s0)) & 0x03u) << 4)) - 32,
                (int) (((sl1 >> (4 * s0)) & 0x0Fu) | (((hd1 >> (2 * s0)) & 0x03u) << 4)) - 32,
            };
            const int ls1[2] = {
                (int) (((sl0 >> (4 * s1)) & 0x0Fu) | (((hd0 >> (2 * s1)) & 0x03u) << 4)) - 32,
                (int) (((sl1 >> (4 * s1)) & 0x0Fu) | (((hd1 >> (2 * s1)) & 0x03u) << 4)) - 32,
            };
            mma_pair_s32(lo0, hi0, ls0, lo1, hi1, ls1, j, acc);
        }
        finish_unit(d0, d1, acc);
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        const uint32_t u0_0 = __shfl_sync(mask, tr.hdr.x, 0, 4);
        const uint32_t u1_0 = __shfl_sync(mask, tr.hdr.x, 1, 4);
        const uint32_t u2_0 = __shfl_sync(mask, tr.hdr.x, 2, 4);
        const uint32_t dm0u = __shfl_sync(mask, tr.hdr.x, 3, 4);
        const uint32_t u0_1 = __shfl_sync(mask, tr.hdr.y, 0, 4);
        const uint32_t u1_1 = __shfl_sync(mask, tr.hdr.y, 1, 4);
        const uint32_t u2_1 = __shfl_sync(mask, tr.hdr.y, 2, 4);
        const uint32_t dm1u = __shfl_sync(mask, tr.hdr.y, 3, 4);
        const float2 dm0 = __half22float2(*(const half2 *) &dm0u);
        const float2 dm1 = __half22float2(*(const half2 *) &dm1u);

        const uint32_t q0_arr[8] = { tr.q00.x, tr.q00.y, tr.q00.z, tr.q00.w, tr.q01.x, tr.q01.y, tr.q01.z, tr.q01.w };
        const uint32_t q1_arr[8] = { tr.q10.x, tr.q10.y, tr.q10.z, tr.q10.w, tr.q11.x, tr.q11.y, tr.q11.z, tr.q11.w };

        auto get_sc_m = [](const uint32_t u0, const uint32_t u1, const uint32_t u2, const int s, int & sc, uint32_t & mn) {
            if (s < 4) {
                sc = (int) ((u0 >> (8 * s)) & 63u);
                mn = (u1 >> (8 * s)) & 63u;
            } else {
                const int k = s - 4;
                sc = (int) (((u2 >> (8 * k)) & 0x0Fu) | (((u0 >> (8 * k + 6)) & 0x03u) << 4));
                mn = ((u2 >> (8 * k + 4)) & 0x0Fu) | (((u1 >> (8 * k + 6)) & 0x03u) << 4);
            }
        };

        int acc_d[ncg][4] = {{0}};
        int acc_m[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s0 = 2 * j;
            const int s1 = 2 * j + 1;
            const uint32_t q0_l = q0_arr[s0], q0_h = q0_arr[s1];
            const uint32_t q1_l = q1_arr[s0], q1_h = q1_arr[s1];

            const int lo0[2] = { (int) (q0_l & 0x0F0F0F0Fu), (int) (q1_l & 0x0F0F0F0Fu) };
            const int hi0[2] = { (int) (q0_h & 0x0F0F0F0Fu), (int) (q1_h & 0x0F0F0F0Fu) };
            const int lo1[2] = { (int) ((q0_l >> 4) & 0x0F0F0F0Fu), (int) ((q1_l >> 4) & 0x0F0F0F0Fu) };
            const int hi1[2] = { (int) ((q0_h >> 4) & 0x0F0F0F0Fu), (int) ((q1_h >> 4) & 0x0F0F0F0Fu) };

            int sc0[2], sc1[2];
            uint32_t mn0[2], mn1[2];
            get_sc_m(u0_0, u1_0, u2_0, s0, sc0[0], mn0[0]);
            get_sc_m(u0_1, u1_1, u2_1, s0, sc0[1], mn0[1]);
            get_sc_m(u0_0, u1_0, u2_0, s1, sc1[0], mn1[0]);
            get_sc_m(u0_1, u1_1, u2_1, s1, sc1[1], mn1[1]);

            const uint32_t m0_0 = mn0[0] * 0x01010101u;
            const uint32_t m0_1 = mn0[1] * 0x01010101u;
            const uint32_t m1_0 = mn1[0] * 0x01010101u;
            const uint32_t m1_1 = mn1[1] * 0x01010101u;

#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const uint4 b2 = __ldg(&aq_u[c].q[j][lane]);
                int q0[4] = {0, 0, 0, 0};
                int q1[4] = {0, 0, 0, 0};
                u4_mma_s8(q0, (uint32_t) lo0[0], (uint32_t) lo0[1], (uint32_t) hi0[0], (uint32_t) hi0[1], b2.x, b2.y);
                u4_mma_s8(acc_m[c], m0_0, m0_1, m0_0, m0_1, b2.x, b2.y);
                u4_mma_s8(q1, (uint32_t) lo1[0], (uint32_t) lo1[1], (uint32_t) hi1[0], (uint32_t) hi1[1], b2.z, b2.w);
                u4_mma_s8(acc_m[c], m1_0, m1_1, m1_0, m1_1, b2.z, b2.w);
                acc_d[c][0] += q0[0] * sc0[0] + q1[0] * sc1[0];
                acc_d[c][1] += q0[1] * sc0[0] + q1[1] * sc1[0];
                acc_d[c][2] += q0[2] * sc0[1] + q1[2] * sc1[1];
                acc_d[c][3] += q0[3] * sc0[1] + q1[3] * sc1[1];
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            sum[c][0] = fmaf(su.x, fmaf(dm0.x, (float) acc_d[c][0], -dm0.y * (float) acc_m[c][0]), sum[c][0]);
            sum[c][1] = fmaf(su.y, fmaf(dm0.x, (float) acc_d[c][1], -dm0.y * (float) acc_m[c][1]), sum[c][1]);
            sum[c][2] = fmaf(su.x, fmaf(dm1.x, (float) acc_d[c][2], -dm1.y * (float) acc_m[c][2]), sum[c][2]);
            sum[c][3] = fmaf(su.y, fmaf(dm1.x, (float) acc_d[c][3], -dm1.y * (float) acc_m[c][3]), sum[c][3]);
            if constexpr (has_lora) {
                const float2 la = __ldg(&as_u[c].la[t]);
                sum[c][0] = fmaf(lb0, la.x, sum[c][0]);
                sum[c][1] = fmaf(lb0, la.y, sum[c][1]);
                sum[c][2] = fmaf(lb1, la.x, sum[c][2]);
                sum[c][3] = fmaf(lb1, la.y, sum[c][3]);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const uint32_t u0_0 = __shfl_sync(mask, tr.hdr.x, 0, 4);
        const uint32_t u1_0 = __shfl_sync(mask, tr.hdr.x, 1, 4);
        const uint32_t u2_0 = __shfl_sync(mask, tr.hdr.x, 2, 4);
        const uint32_t dm0u = __shfl_sync(mask, tr.hdr.x, 3, 4);
        const uint32_t u0_1 = __shfl_sync(mask, tr.hdr.y, 0, 4);
        const uint32_t u1_1 = __shfl_sync(mask, tr.hdr.y, 1, 4);
        const uint32_t u2_1 = __shfl_sync(mask, tr.hdr.y, 2, 4);
        const uint32_t dm1u = __shfl_sync(mask, tr.hdr.y, 3, 4);
        const float2 dm0 = __half22float2(*(const half2 *) &dm0u);
        const float2 dm1 = __half22float2(*(const half2 *) &dm1u);

        const uint32_t q0_arr[8] = { tr.q00.x, tr.q00.y, tr.q00.z, tr.q00.w, tr.q01.x, tr.q01.y, tr.q01.z, tr.q01.w };
        const uint32_t q1_arr[8] = { tr.q10.x, tr.q10.y, tr.q10.z, tr.q10.w, tr.q11.x, tr.q11.y, tr.q11.z, tr.q11.w };

        auto get_sc_m = [](const uint32_t u0, const uint32_t u1, const uint32_t u2, const int s, int & sc, uint32_t & mn) {
            if (s < 4) {
                sc = (int) ((u0 >> (8 * s)) & 63u);
                mn = (u1 >> (8 * s)) & 63u;
            } else {
                const int k = s - 4;
                sc = (int) (((u2 >> (8 * k)) & 0x0Fu) | (((u0 >> (8 * k + 6)) & 0x03u) << 4));
                mn = ((u2 >> (8 * k + 4)) & 0x0Fu) | (((u1 >> (8 * k + 6)) & 0x03u) << 4);
            }
        };

        int acc_d[ncg][4] = {{0}};
        int acc_m[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s0 = 2 * j;
            const int s1 = 2 * j + 1;
            const uint32_t q0_l = q0_arr[s0], q0_h = q0_arr[s1];
            const uint32_t q1_l = q1_arr[s0], q1_h = q1_arr[s1];

            const int lo0[2] = {
                (int) ((q0_l & 0x0F0F0F0Fu) | (((tr.qh.x >> s0) & 0x01010101u) << 4)),
                (int) ((q1_l & 0x0F0F0F0Fu) | (((tr.qh.z >> s0) & 0x01010101u) << 4)),
            };
            const int hi0[2] = {
                (int) ((q0_h & 0x0F0F0F0Fu) | (((tr.qh.y >> s0) & 0x01010101u) << 4)),
                (int) ((q1_h & 0x0F0F0F0Fu) | (((tr.qh.w >> s0) & 0x01010101u) << 4)),
            };
            const int lo1[2] = {
                (int) (((q0_l >> 4) & 0x0F0F0F0Fu) | (((tr.qh.x >> s1) & 0x01010101u) << 4)),
                (int) (((q1_l >> 4) & 0x0F0F0F0Fu) | (((tr.qh.z >> s1) & 0x01010101u) << 4)),
            };
            const int hi1[2] = {
                (int) (((q0_h >> 4) & 0x0F0F0F0Fu) | (((tr.qh.y >> s1) & 0x01010101u) << 4)),
                (int) (((q1_h >> 4) & 0x0F0F0F0Fu) | (((tr.qh.w >> s1) & 0x01010101u) << 4)),
            };

            int sc0[2], sc1[2];
            uint32_t mn0[2], mn1[2];
            get_sc_m(u0_0, u1_0, u2_0, s0, sc0[0], mn0[0]);
            get_sc_m(u0_1, u1_1, u2_1, s0, sc0[1], mn0[1]);
            get_sc_m(u0_0, u1_0, u2_0, s1, sc1[0], mn1[0]);
            get_sc_m(u0_1, u1_1, u2_1, s1, sc1[1], mn1[1]);

            const uint32_t m0_0 = mn0[0] * 0x01010101u;
            const uint32_t m0_1 = mn0[1] * 0x01010101u;
            const uint32_t m1_0 = mn1[0] * 0x01010101u;
            const uint32_t m1_1 = mn1[1] * 0x01010101u;

#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const uint4 b2 = __ldg(&aq_u[c].q[j][lane]);
                int q0[4] = {0, 0, 0, 0};
                int q1[4] = {0, 0, 0, 0};
                u4_mma_s8(q0, (uint32_t) lo0[0], (uint32_t) lo0[1], (uint32_t) hi0[0], (uint32_t) hi0[1], b2.x, b2.y);
                u4_mma_s8(acc_m[c], m0_0, m0_1, m0_0, m0_1, b2.x, b2.y);
                u4_mma_s8(q1, (uint32_t) lo1[0], (uint32_t) lo1[1], (uint32_t) hi1[0], (uint32_t) hi1[1], b2.z, b2.w);
                u4_mma_s8(acc_m[c], m1_0, m1_1, m1_0, m1_1, b2.z, b2.w);
                acc_d[c][0] += q0[0] * sc0[0] + q1[0] * sc1[0];
                acc_d[c][1] += q0[1] * sc0[0] + q1[1] * sc1[0];
                acc_d[c][2] += q0[2] * sc0[1] + q1[2] * sc1[1];
                acc_d[c][3] += q0[3] * sc0[1] + q1[3] * sc1[1];
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            sum[c][0] = fmaf(su.x, fmaf(dm0.x, (float) acc_d[c][0], -dm0.y * (float) acc_m[c][0]), sum[c][0]);
            sum[c][1] = fmaf(su.y, fmaf(dm0.x, (float) acc_d[c][1], -dm0.y * (float) acc_m[c][1]), sum[c][1]);
            sum[c][2] = fmaf(su.x, fmaf(dm1.x, (float) acc_d[c][2], -dm1.y * (float) acc_m[c][2]), sum[c][2]);
            sum[c][3] = fmaf(su.y, fmaf(dm1.x, (float) acc_d[c][3], -dm1.y * (float) acc_m[c][3]), sum[c][3]);
            if constexpr (has_lora) {
                const float2 la = __ldg(&as_u[c].la[t]);
                sum[c][0] = fmaf(lb0, la.x, sum[c][0]);
                sum[c][1] = fmaf(lb0, la.y, sum[c][1]);
                sum[c][2] = fmaf(lb1, la.x, sum[c][2]);
                sum[c][3] = fmaf(lb1, la.y, sum[c][3]);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n      = j >> 1;
            const int hi_nib = j & 1;
            const uint32_t ql0_a = (n == 0) ? tr.ql00.x : tr.ql01.x;
            const uint32_t ql0_b = (n == 0) ? tr.ql00.y : tr.ql01.y;
            const uint32_t ql0_c = (n == 0) ? tr.ql00.z : tr.ql01.z;
            const uint32_t ql0_d = (n == 0) ? tr.ql00.w : tr.ql01.w;
            const uint32_t ql1_a = (n == 0) ? tr.ql10.x : tr.ql11.x;
            const uint32_t ql1_b = (n == 0) ? tr.ql10.y : tr.ql11.y;
            const uint32_t ql1_c = (n == 0) ? tr.ql10.z : tr.ql11.z;
            const uint32_t ql1_d = (n == 0) ? tr.ql10.w : tr.ql11.w;
            const uint32_t qh0_a = (n == 0) ? tr.qh0.x  : tr.qh0.z;
            const uint32_t qh0_b = (n == 0) ? tr.qh0.y  : tr.qh0.w;
            const uint32_t qh1_a = (n == 0) ? tr.qh1.x  : tr.qh1.z;
            const uint32_t qh1_b = (n == 0) ? tr.qh1.y  : tr.qh1.w;

            const int n_sh  = 4 * hi_nib;
            const int h_sh0 = 4 * hi_nib;
            const int h_sh1 = 4 * hi_nib + 2;

            const int lo0[2] = {
                __vsub4((int) (((ql0_a >> n_sh) & 0x0F0F0F0Fu) | (((qh0_a >> h_sh0) & 0x03030303u) << 4)), 0x20202020),
                __vsub4((int) (((ql1_a >> n_sh) & 0x0F0F0F0Fu) | (((qh1_a >> h_sh0) & 0x03030303u) << 4)), 0x20202020),
            };
            const int hi0[2] = {
                __vsub4((int) (((ql0_b >> n_sh) & 0x0F0F0F0Fu) | (((qh0_b >> h_sh0) & 0x03030303u) << 4)), 0x20202020),
                __vsub4((int) (((ql1_b >> n_sh) & 0x0F0F0F0Fu) | (((qh1_b >> h_sh0) & 0x03030303u) << 4)), 0x20202020),
            };
            const int lo1[2] = {
                __vsub4((int) (((ql0_c >> n_sh) & 0x0F0F0F0Fu) | (((qh0_a >> h_sh1) & 0x03030303u) << 4)), 0x20202020),
                __vsub4((int) (((ql1_c >> n_sh) & 0x0F0F0F0Fu) | (((qh1_a >> h_sh1) & 0x03030303u) << 4)), 0x20202020),
            };
            const int hi1[2] = {
                __vsub4((int) (((ql0_d >> n_sh) & 0x0F0F0F0Fu) | (((qh0_b >> h_sh1) & 0x03030303u) << 4)), 0x20202020),
                __vsub4((int) (((ql1_d >> n_sh) & 0x0F0F0F0Fu) | (((qh1_b >> h_sh1) & 0x03030303u) << 4)), 0x20202020),
            };

            const uint32_t sc0_j = __shfl_sync(mask, tr.scw.x, j, 4);
            const uint32_t sc1_j = __shfl_sync(mask, tr.scw.y, j, 4);
            const int scl0[2] = { (int) (int8_t) (sc0_j >>  0), (int) (int8_t) (sc1_j >>  0) };
            const int sch0[2] = { (int) (int8_t) (sc0_j >>  8), (int) (int8_t) (sc1_j >>  8) };
            const int scl1[2] = { (int) (int8_t) (sc0_j >> 16), (int) (int8_t) (sc1_j >> 16) };
            const int sch1[2] = { (int) (int8_t) (sc0_j >> 24), (int) (int8_t) (sc1_j >> 24) };

            mma_k16_pair_s32(lo0, hi0, scl0, sch0, lo1, hi1, scl1, sch1, j, acc);
        }
        finish_unit(d01.x, d01.y, acc);
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const uint32_t dm0_u = __shfl_sync(mask, tr.dmw.x, 0, 4);
        const uint32_t dm1_u = __shfl_sync(mask, tr.dmw.y, 0, 4);
        const float2 dm0 = __half22float2(*(const half2 *) &dm0_u);
        const float2 dm1 = __half22float2(*(const half2 *) &dm1_u);

        const uint32_t qv[2][2][2] = {
            {{ tr.qs0.x, tr.qs0.y }, { tr.qs0.z, tr.qs0.w }},
            {{ tr.qs1.x, tr.qs1.y }, { tr.qs1.z, tr.qs1.w }},
        };
        int acc_d[ncg][4] = {{0}};
        int acc_m[ncg][4] = {{0}};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j0  = 2 * p;
                const int j1  = 2 * p + 1;
                const int ksc = 2 * n + p;
                const uint32_t sc0_w = __shfl_sync(mask, tr.scw.x, ksc, 4);
                const uint32_t sc1_w = __shfl_sync(mask, tr.scw.y, ksc, 4);

                const uint32_t d0_lo0 = soa_rp_q2k_apply_sc((sc0_w >>  0) & 0x0Fu, (qv[0][n][0] >> (2 * j0)) & 0x03030303u);
                const uint32_t d0_hi0 = soa_rp_q2k_apply_sc((sc0_w >>  8) & 0x0Fu, (qv[0][n][1] >> (2 * j0)) & 0x03030303u);
                const uint32_t d0_lo1 = soa_rp_q2k_apply_sc((sc1_w >>  0) & 0x0Fu, (qv[1][n][0] >> (2 * j0)) & 0x03030303u);
                const uint32_t d0_hi1 = soa_rp_q2k_apply_sc((sc1_w >>  8) & 0x0Fu, (qv[1][n][1] >> (2 * j0)) & 0x03030303u);

                const uint32_t m0_lo0 = ((sc0_w >>  4) & 0x0Fu) * 0x01010101u;
                const uint32_t m0_hi0 = ((sc0_w >> 12) & 0x0Fu) * 0x01010101u;
                const uint32_t m0_lo1 = ((sc1_w >>  4) & 0x0Fu) * 0x01010101u;
                const uint32_t m0_hi1 = ((sc1_w >> 12) & 0x0Fu) * 0x01010101u;

                const uint32_t d1_lo0 = soa_rp_q2k_apply_sc((sc0_w >> 16) & 0x0Fu, (qv[0][n][0] >> (2 * j1)) & 0x03030303u);
                const uint32_t d1_hi0 = soa_rp_q2k_apply_sc((sc0_w >> 24) & 0x0Fu, (qv[0][n][1] >> (2 * j1)) & 0x03030303u);
                const uint32_t d1_lo1 = soa_rp_q2k_apply_sc((sc1_w >> 16) & 0x0Fu, (qv[1][n][0] >> (2 * j1)) & 0x03030303u);
                const uint32_t d1_hi1 = soa_rp_q2k_apply_sc((sc1_w >> 24) & 0x0Fu, (qv[1][n][1] >> (2 * j1)) & 0x03030303u);

                const uint32_t m1_lo0 = ((sc0_w >> 20) & 0x0Fu) * 0x01010101u;
                const uint32_t m1_hi0 = ((sc0_w >> 28) & 0x0Fu) * 0x01010101u;
                const uint32_t m1_lo1 = ((sc1_w >> 20) & 0x0Fu) * 0x01010101u;
                const uint32_t m1_hi1 = ((sc1_w >> 28) & 0x0Fu) * 0x01010101u;

#pragma unroll
                for (int c = 0; c < ncg; ++c) {
                    const uint4 b2 = __ldg(&aq_u[c].q[ksc][lane]);
                    u4_mma_s8(acc_d[c], d0_lo0, d0_lo1, d0_hi0, d0_hi1, b2.x, b2.y);
                    u4_mma_s8(acc_m[c], m0_lo0, m0_lo1, m0_hi0, m0_hi1, b2.x, b2.y);
                    u4_mma_s8(acc_d[c], d1_lo0, d1_lo1, d1_hi0, d1_hi1, b2.z, b2.w);
                    u4_mma_s8(acc_m[c], m1_lo0, m1_lo1, m1_hi0, m1_hi1, b2.z, b2.w);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            sum[c][0] = fmaf(su.x, fmaf(dm0.x, (float) acc_d[c][0], -dm0.y * (float) acc_m[c][0]), sum[c][0]);
            sum[c][1] = fmaf(su.y, fmaf(dm0.x, (float) acc_d[c][1], -dm0.y * (float) acc_m[c][1]), sum[c][1]);
            sum[c][2] = fmaf(su.x, fmaf(dm1.x, (float) acc_d[c][2], -dm1.y * (float) acc_m[c][2]), sum[c][2]);
            sum[c][3] = fmaf(su.y, fmaf(dm1.x, (float) acc_d[c][3], -dm1.y * (float) acc_m[c][3]), sum[c][3]);
            if constexpr (has_lora) {
                const float2 la = __ldg(&as_u[c].la[t]);
                sum[c][0] = fmaf(lb0, la.x, sum[c][0]);
                sum[c][1] = fmaf(lb0, la.y, sum[c][1]);
                sum[c][2] = fmaf(lb1, la.x, sum[c][2]);
                sum[c][3] = fmaf(lb1, la.y, sum[c][3]);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);
        const int l_lo     = t >> 1;
        const int l_hi     = 2 + (t >> 1);
        const int odd      = t & 1;

        const uint32_t qs_arr[4] = { tr.qs.x, tr.qs.y, tr.qs.z, tr.qs.w };
        const uint32_t sg_arr[4] = { tr.sg.x, tr.sg.y, tr.sg.z, tr.sg.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh_j = __shfl_sync(mask, tr.qh_sc.x, j, 4);
            const uint32_t sc_j = __shfl_sync(mask, tr.qh_sc.y, j, 4);
            const uint32_t qs_lo = __shfl_sync(mask, qs_arr[j], l_lo, 4);
            const uint32_t qs_hi = __shfl_sync(mask, qs_arr[j], l_hi, 4);
            const uint32_t sg_lo = __shfl_sync(mask, sg_arr[j], l_lo, 4);
            const uint32_t sg_hi = __shfl_sync(mask, sg_arr[j], l_hi, 4);

            auto dec_sb = [&](const uint32_t q_l, const uint32_t q_h, const uint32_t s_l, const uint32_t s_h,
                              const uint32_t qh0, const uint32_t qh1, const uint32_t sc0, const uint32_t sc1,
                              int (&lo)[2], int (&hi)[2], int (&scl)[2], int (&sch)[2]) {
                const int idx0l = (int) (q_l & 0xFFu)        | (((qh0 >> (2 * l_lo)) & 3u) << 8);
                const int idx0h = (int) (q_h & 0xFFu)        | (((qh0 >> (2 * l_hi)) & 3u) << 8);
                const int idx1l = (int) ((q_l >> 8) & 0xFFu) | (((qh1 >> (2 * l_lo)) & 3u) << 8);
                const int idx1h = (int) ((q_h >> 8) & 0xFFu) | (((qh1 >> (2 * l_hi)) & 3u) << 8);
                const int g0l = (int) s_lut[2 * idx0l + odd];
                const int g0h = (int) s_lut[2 * idx0h + odd];
                const int g1l = (int) s_lut[2 * idx1l + odd];
                const int g1h = (int) s_lut[2 * idx1h + odd];
                const int s4_0l = (s_l >> (4 * odd)) & 0x0F;
                const int s4_0h = (s_h >> (4 * odd)) & 0x0F;
                const int s4_1l = (s_l >> (8 + 4 * odd)) & 0x0F;
                const int s4_1h = (s_h >> (8 + 4 * odd)) & 0x0F;
                const int m0l = __vcmpne4(((s4_0l & 0x03) << 7) | ((s4_0l & 0x0C) << 21), 0);
                const int m0h = __vcmpne4(((s4_0h & 0x03) << 7) | ((s4_0h & 0x0C) << 21), 0);
                const int m1l = __vcmpne4(((s4_1l & 0x03) << 7) | ((s4_1l & 0x0C) << 21), 0);
                const int m1h = __vcmpne4(((s4_1h & 0x03) << 7) | ((s4_1h & 0x0C) << 21), 0);
                lo[0] = __vsub4(g0l ^ m0l, m0l); hi[0] = __vsub4(g0h ^ m0h, m0h);
                lo[1] = __vsub4(g1l ^ m1l, m1l); hi[1] = __vsub4(g1h ^ m1h, m1h);
                scl[0] = 2 * (int) (sc0 & 0x0Fu) + 1; sch[0] = 2 * (int) ((sc0 >> 4) & 0x0Fu) + 1;
                scl[1] = 2 * (int) (sc1 & 0x0Fu) + 1; sch[1] = 2 * (int) ((sc1 >> 4) & 0x0Fu) + 1;
            };

            int lo0[2], hi0[2], scl0[2], sch0[2];
            int lo1[2], hi1[2], scl1[2], sch1[2];
            dec_sb(qs_lo, qs_hi, sg_lo, sg_hi,
                   qh_j & 0xFFu, (qh_j >> 16) & 0xFFu, sc_j & 0xFFu, (sc_j >> 16) & 0xFFu,
                   lo0, hi0, scl0, sch0);
            dec_sb(qs_lo >> 16, qs_hi >> 16, sg_lo >> 16, sg_hi >> 16,
                   (qh_j >> 8) & 0xFFu, (qh_j >> 24) & 0xFFu, (sc_j >> 8) & 0xFFu, (sc_j >> 24) & 0xFFu,
                   lo1, hi1, scl1, sch1);
            mma_k16_pair_s32(lo0, hi0, scl0, sch0, lo1, hi1, scl1, sch1, j, acc);
        }
        finish_unit(0.125f * d01.x, 0.125f * d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);
        const int l_lo     = t >> 1;
        const int l_hi     = 2 + (t >> 1);
        const int odd      = t & 1;
        const uint32_t smask = odd ? 0x80402010u : 0x08040201u;
        const uint32_t q_arr[8] = { tr.qs0.x, tr.qs0.y, tr.qs0.z, tr.qs0.w, tr.qs1.x, tr.qs1.y, tr.qs1.z, tr.qs1.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t sc_j = __shfl_sync(mask, tr.sc_w, j, 4);
            auto dec_sb = [&](const uint32_t qw, const uint32_t sc0, const uint32_t sc1,
                              int (&lo)[2], int (&hi)[2], int (&scl)[2], int (&sch)[2]) {
                const uint32_t ql = __shfl_sync(mask, qw, l_lo, 4);
                const uint32_t qh = __shfl_sync(mask, qw, l_hi, 4);
                const uint32_t q0l = ql & 0xFFFFu, q1l = ql >> 16;
                const uint32_t q0h = qh & 0xFFFFu, q1h = qh >> 16;
                const int g0l = (int) s_lut[2 * (q0l & 0x1FFu) + odd];
                const int g0h = (int) s_lut[2 * (q0h & 0x1FFu) + odd];
                const int g1l = (int) s_lut[2 * (q1l & 0x1FFu) + odd];
                const int g1h = (int) s_lut[2 * (q1h & 0x1FFu) + odd];
                const int m0l = __vcmpne4(unpack_ksigns(q0l >> 9) & smask, 0);
                const int m0h = __vcmpne4(unpack_ksigns(q0h >> 9) & smask, 0);
                const int m1l = __vcmpne4(unpack_ksigns(q1l >> 9) & smask, 0);
                const int m1h = __vcmpne4(unpack_ksigns(q1h >> 9) & smask, 0);
                lo[0] = __vsub4(g0l ^ m0l, m0l); hi[0] = __vsub4(g0h ^ m0h, m0h);
                lo[1] = __vsub4(g1l ^ m1l, m1l); hi[1] = __vsub4(g1h ^ m1h, m1h);
                scl[0] = 2 * (int) (sc0 & 0x0Fu) + 1; sch[0] = 2 * (int) ((sc0 >> 4) & 0x0Fu) + 1;
                scl[1] = 2 * (int) (sc1 & 0x0Fu) + 1; sch[1] = 2 * (int) ((sc1 >> 4) & 0x0Fu) + 1;
            };
            int lo0[2], hi0[2], scl0[2], sch0[2];
            int lo1[2], hi1[2], scl1[2], sch1[2];
            dec_sb(q_arr[2 * j + 0], sc_j & 0xFFu, (sc_j >> 16) & 0xFFu, lo0, hi0, scl0, sch0);
            dec_sb(q_arr[2 * j + 1], (sc_j >> 8) & 0xFFu, (sc_j >> 24) & 0xFFu, lo1, hi1, scl1, sch1);
            mma_k16_pair_s32(lo0, hi0, scl0, sch0, lo1, hi1, scl1, sch1, j, acc);
        }
        finish_unit(0.125f * d01.x, 0.125f * d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);
        const int l_lo     = t >> 1;
        const int l_hi     = 2 + (t >> 1);
        const int odd      = t & 1;
        const uint32_t smask = odd ? 0x80402010u : 0x08040201u;
        const uint32_t q_arr[8] = { tr.qs0.x, tr.qs0.y, tr.qs0.z, tr.qs0.w, tr.qs1.x, tr.qs1.y, tr.qs1.z, tr.qs1.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto dec_sb = [&](const uint32_t qw, int (&lo)[2], int (&hi)[2], int (&ls)[2]) {
                const uint32_t i0 = __shfl_sync(mask, qw, 0, 4);
                const uint32_t i1 = __shfl_sync(mask, qw, 1, 4);
                const uint32_t a0 = __shfl_sync(mask, qw, 2, 4);
                const uint32_t a1 = __shfl_sync(mask, qw, 3, 4);
                const int g0l = (int) s_lut[2 * ((i0 >> (8 * l_lo)) & 0xFFu) + odd];
                const int g0h = (int) s_lut[2 * ((i0 >> (8 * l_hi)) & 0xFFu) + odd];
                const int g1l = (int) s_lut[2 * ((i1 >> (8 * l_lo)) & 0xFFu) + odd];
                const int g1h = (int) s_lut[2 * ((i1 >> (8 * l_hi)) & 0xFFu) + odd];
                const int m0l = __vcmpne4(unpack_ksigns(a0 >> (7 * l_lo)) & smask, 0);
                const int m0h = __vcmpne4(unpack_ksigns(a0 >> (7 * l_hi)) & smask, 0);
                const int m1l = __vcmpne4(unpack_ksigns(a1 >> (7 * l_lo)) & smask, 0);
                const int m1h = __vcmpne4(unpack_ksigns(a1 >> (7 * l_hi)) & smask, 0);
                lo[0] = __vsub4(g0l ^ m0l, m0l); hi[0] = __vsub4(g0h ^ m0h, m0h);
                lo[1] = __vsub4(g1l ^ m1l, m1l); hi[1] = __vsub4(g1h ^ m1h, m1h);
                ls[0] = (int) ((a0 >> 27) | 1u);
                ls[1] = (int) ((a1 >> 27) | 1u);
            };
            int lo0[2], hi0[2], ls0[2];
            int lo1[2], hi1[2], ls1[2];
            dec_sb(q_arr[2 * j + 0], lo0, hi0, ls0);
            dec_sb(q_arr[2 * j + 1], lo1, hi1, ls1);
            mma_pair_s32(lo0, hi0, ls0, lo1, hi1, ls1, j, acc);
        }
        finish_unit(0.125f * d01.x, 0.125f * d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        // Exact integer encoding: 8*(grid - 1 +- 0.125) = 8*grid + (-7 or -9) in {-9,-7,-1,+1,+7,+9} (fits s8!).
        const uint32_t d_u = __shfl_sync(mask, tr.d_u, 0, 4);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);
        const int l_lo     = t >> 1;
        const int l_hi     = 2 + (t >> 1);
        const int shift    = 4 * (t & 1);
        const uint32_t qs_arr[4] = { tr.qs.x, tr.qs.y, tr.qs.z, tr.qs.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh_s0 = __shfl_sync(mask, tr.qh.x, j, 4);
            const uint32_t qh_s1 = __shfl_sync(mask, tr.qh.y, j, 4);
            const uint32_t qs_lo = __shfl_sync(mask, qs_arr[j], l_lo, 4);
            const uint32_t qs_hi = __shfl_sync(mask, qs_arr[j], l_hi, 4);

            auto dec_sb = [&](const uint32_t q_l, const uint32_t q_h, const uint32_t qh_w,
                              int (&lo)[2], int (&hi)[2], int (&ls)[2]) {
                const uint32_t qh0 = qh_w & 0xFFFFu;
                const uint32_t qh1 = qh_w >> 16;
                const uint32_t g0l = s_lut[(q_l & 0xFFu)        | (((qh0 >> (3 * l_lo)) & 7u) << 8)];
                const uint32_t g0h = s_lut[(q_h & 0xFFu)        | (((qh0 >> (3 * l_hi)) & 7u) << 8)];
                const uint32_t g1l = s_lut[((q_l >> 8) & 0xFFu) | (((qh1 >> (3 * l_lo)) & 7u) << 8)];
                const uint32_t g1h = s_lut[((q_h >> 8) & 0xFFu) | (((qh1 >> (3 * l_hi)) & 7u) << 8)];
                const uint32_t off0 = (qh0 & 0x8000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                const uint32_t off1 = (qh1 & 0x8000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                lo[0] = __vadd4((int) (((g0l >> shift) & 0x0F0F0F0Fu) << 3), (int) off0);
                hi[0] = __vadd4((int) (((g0h >> shift) & 0x0F0F0F0Fu) << 3), (int) off0);
                lo[1] = __vadd4((int) (((g1l >> shift) & 0x0F0F0F0Fu) << 3), (int) off1);
                hi[1] = __vadd4((int) (((g1h >> shift) & 0x0F0F0F0Fu) << 3), (int) off1);
                ls[0] = (int) (((qh0 >> 11) & 0x0Eu) + 1u);
                ls[1] = (int) (((qh1 >> 11) & 0x0Eu) + 1u);
            };
            int lo0[2], hi0[2], ls0[2];
            int lo1[2], hi1[2], ls1[2];
            dec_sb(qs_lo,       qs_hi,       qh_s0, lo0, hi0, ls0);
            dec_sb(qs_lo >> 16, qs_hi >> 16, qh_s1, lo1, hi1, ls1);
            mma_pair_s32(lo0, hi0, ls0, lo1, hi1, ls1, j, acc);
        }
        finish_unit(0.125f * d01.x, 0.125f * d01.y, acc);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const uint32_t sc_t[4] = {
            __shfl_sync(mask, tr.sc, 0, 4),
            __shfl_sync(mask, tr.sc, 1, 4),
            __shfl_sync(mask, tr.sc, 2, 4),
            __shfl_sync(mask, tr.sc, 3, 4),
        };
        const uint32_t d0u = ((sc_t[0] >> 12) & 0x000Fu) | ((sc_t[1] >>  8) & 0x00F0u)
                           | ((sc_t[2] >>  4) & 0x0F00u) | ((sc_t[3]      ) & 0xF000u);
        const uint32_t d1u = ((sc_t[0] >> 28) & 0x000Fu) | ((sc_t[1] >> 24) & 0x00F0u)
                           | ((sc_t[2] >> 20) & 0x0F00u) | ((sc_t[3] >> 16) & 0xF000u);
        const uint32_t d_u = d0u | (d1u << 16);
        const float2 d01   = __half22float2(*(const half2 *) &d_u);

        const int l_lo     = t >> 1;
        const int l_hi     = 2 + (t >> 1);
        const int shift    = 4 * (t & 1);
        const uint32_t qs_arr[4] = { tr.qs.x, tr.qs.y, tr.qs.z, tr.qs.w };

        int acc[ncg][4] = {{0}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh_s0 = __shfl_sync(mask, tr.qh.x, j, 4);
            const uint32_t qh_s1 = __shfl_sync(mask, tr.qh.y, j, 4);
            const uint32_t qs_lo = __shfl_sync(mask, qs_arr[j], l_lo, 4);
            const uint32_t qs_hi = __shfl_sync(mask, qs_arr[j], l_hi, 4);

            auto dec_sb = [&](const uint32_t q_l, const uint32_t q_h, const uint32_t qh_w, const uint32_t sc_w,
                              int (&lo)[2], int (&hi)[2], int (&scl)[2], int (&sch)[2]) {
                const uint32_t q0_l = (qh_w >> ( 0 + 4 * l_lo)) & 0x0Fu;
                const uint32_t q0_h = (qh_w >> ( 8 + 4 * l_lo)) & 0x0Fu;
                const uint32_t q1_l = (qh_w >> (16 + 4 * l_lo)) & 0x0Fu;
                const uint32_t q1_h = (qh_w >> (24 + 4 * l_lo)) & 0x0Fu;
                const uint32_t g0l  = s_lut[(q_l & 0xFFu)        | ((q0_l & 7u) << 8)];
                const uint32_t g0h  = s_lut[(q_h & 0xFFu)        | ((q0_h & 7u) << 8)];
                const uint32_t g1l  = s_lut[((q_l >> 8) & 0xFFu) | ((q1_l & 7u) << 8)];
                const uint32_t g1h  = s_lut[((q_h >> 8) & 0xFFu) | ((q1_h & 7u) << 8)];
                const uint32_t o0l  = (q0_l & 8u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                const uint32_t o0h  = (q0_h & 8u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                const uint32_t o1l  = (q1_l & 8u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                const uint32_t o1h  = (q1_h & 8u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                lo[0] = __vadd4((int) (((g0l >> shift) & 0x0F0F0F0Fu) << 3), (int) o0l);
                hi[0] = __vadd4((int) (((g0h >> shift) & 0x0F0F0F0Fu) << 3), (int) o0h);
                lo[1] = __vadd4((int) (((g1l >> shift) & 0x0F0F0F0Fu) << 3), (int) o1l);
                hi[1] = __vadd4((int) (((g1h >> shift) & 0x0F0F0F0Fu) << 3), (int) o1h);
                scl[0] = 2 * (int) ((sc_w >>  0) & 7u) + 1;
                sch[0] = 2 * (int) ((sc_w >>  3) & 7u) + 1;
                scl[1] = 2 * (int) ((sc_w >> 16) & 7u) + 1;
                sch[1] = 2 * (int) ((sc_w >> 19) & 7u) + 1;
            };
            int lo0[2], hi0[2], scl0[2], sch0[2];
            int lo1[2], hi1[2], scl1[2], sch1[2];
            dec_sb(qs_lo,       qs_hi,       qh_s0, sc_t[j],      lo0, hi0, scl0, sch0);
            dec_sb(qs_lo >> 16, qs_hi >> 16, qh_s1, sc_t[j] >> 6, lo1, hi1, scl1, sch1);
            mma_k16_pair_s32(lo0, hi0, scl0, sch0, lo1, hi1, scl1, sch1, j, acc);
        }
        finish_unit(0.125f * d01.x, 0.125f * d01.y, acc);
    }
    GGML_UNUSED_VARS(s_lut, lb0, lb1);
}

static constexpr __host__ __device__ int soa_rp_decode_min_blocks(const ggml_type type, const int ncg, const int nwarps) {
    GGML_UNUSED(type);
    // 3 blocks/SM for 4-warp CTAs (up to 168 regs/thread) keeps cur+nxt software pipeline un-squeezed at N=16/24;
    // 6 blocks/SM for 2-warp CTAs (nw=2, nv=1) maintains 384 threads/SM occupancy.
    if (nwarps <= 2) return ncg <= 3 ? 6 : 4;
    if (ncg <= 3) return 3;
    return 2;
}

template <ggml_type type, int ncg, int nw, int nv, bool has_lora, ggml_type type_dst = GGML_TYPE_F32>
__launch_bounds__(nw * nv * WARP_SIZE, soa_rp_decode_min_blocks(type, ncg, nw * nv))
static __global__ void soa_repack_mul_mat_few(
        const __grid_constant__ soa_rp_mats mats,
        const u4_act_p2_q * __restrict__ act_q,
        const u4_act_p2_s * __restrict__ act_s,
        const float       * __restrict__ lora_b,
        const float                      lora_scale,
        const int nu, const int ncols_dst) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int nwarps     = nw * nv;
    constexpr int tile_bytes = soa_rp_tile_bytes(type);
    constexpr int lut_bytes  = soa_rp_lut_bytes(type);

    extern __shared__ char smem_rp[];
    uint32_t * s_lut = (uint32_t *) smem_rp;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int iw   = wid % nw;
    const int iv   = wid / nw;
    const int tid  = wid * WARP_SIZE + lane;
    if constexpr (lut_bytes > 0) {
        soa_rp_stage_luts<type>(s_lut, tid, nwarps * WARP_SIZE);
    }

    const int global_tile = blockIdx.x * nv + iv;
    const int total_tiles = mats.tile_end[mats.n - 1];
    const bool active     = global_tile < total_tiles;
    const char * tile_base = mats.x[0];
    int entry_tile_row = 0;
    if (active) {
        int m = 0;
        while (m + 1 < mats.n && global_tile >= mats.tile_end[m]) {
            ++m;
        }
        const int t0   = (m > 0) ? mats.tile_end[m - 1] : 0;
        entry_tile_row = global_tile - t0;
        tile_base      = mats.x[m] + (int64_t) entry_tile_row * nu * tile_bytes;
    }

    float lb0 = 0.0f, lb1 = 0.0f;
    if constexpr (has_lora) {
        const int g = lane >> 2;
        if (active) {
            lb0 = lora_scale * lora_b[entry_tile_row * SOA_RP_NROWS + g + 0];
            lb1 = lora_scale * lora_b[entry_tile_row * SOA_RP_NROWS + g + 8];
        }
    }

    float sum[ncg][4] = {{0.0f}};
    if (active && iw < nu) {
        soa_rp_tile_regs<type> cur = soa_rp_load_tile<type>(tile_base + (int64_t) iw * tile_bytes);
        for (int iu = iw; iu < nu; iu += nw) {
            soa_rp_tile_regs<type> nxt;
            if (iu + nw < nu) {
                nxt = soa_rp_load_tile<type>(tile_base + (int64_t) (iu + nw) * tile_bytes);
            }
            soa_rp_vec_dot_p2<type, ncg, has_lora>(
                cur,
                act_q + (int64_t) iu * ncg,
                act_s + (int64_t) iu * ncg,
                s_lut, lb0, lb1, sum);
            if (iu + nw < nu) {
                cur = nxt;
            }
        }
    }

    constexpr int nsum = ncg * 4;
    float * sum_flat = &sum[0][0];
    if constexpr (nw > 1) {
        float * buf_sum = (float *) smem_rp;
        __syncthreads();
        if (iw > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((iv * (nw - 1) + (iw - 1)) * nsum + i) * WARP_SIZE + lane] = sum_flat[i];
            }
        }
        __syncthreads();
        if (iw > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nw - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[((iv * (nw - 1) + w) * nsum + i) * WARP_SIZE + lane];
            }
        }
    }

    if (!active) {
        return;
    }

    // Recompute sibling index from __grid_constant__ mats so zero extra registers stay live across the MMA loop.
    int m = 0;
    while (m + 1 < mats.n && global_tile >= mats.tile_end[m]) {
        ++m;
    }
    const int t0       = (m > 0) ? mats.tile_end[m - 1] : 0;
    const int tile_row = global_tile - t0;
    const int nrows_m  = (mats.tile_end[m] - t0) * SOA_RP_NROWS;
    const int stride_m = mats.stride_dst[m];
    const int row0     = tile_row * SOA_RP_NROWS;
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    dst_t * dst_m      = (dst_t *) mats.dst[m];
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = row0 + tile<16, 8, int>::get_i(l);
            const int j = c * SOA_RP_NCOLS + tile<16, 8, int>::get_j(l);
            if (i < nrows_m && j < ncols_dst) {
                dst_m[(int64_t) j * stride_m + i] = ggml_cuda_cast<dst_t>(sum[c][l]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// 4. Repacked 64x128 Prefill Kernel (N >= 33, all Lane-SOA types + LoRA)
// ============================================================================

template <ggml_type type>
static __device__ __forceinline__ void soa_rp_decode_tile_to_sA(
        const char * __restrict__ tile_ptr, int * __restrict__ sA_qs_16,
        int8_t * __restrict__ sA_ls_16, float * __restrict__ sA_d_16,
        const uint32_t * __restrict__ s_lut) {
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const unsigned mask = 0xFFFFFFFFu;

    if constexpr (type == GGML_TYPE_IQ3_S) {
        const uint4 qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 sg  = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        uint32_t qh_w   = soa_ld_cs_u32(tile_ptr + 1536 + lane * 4);
        const uint32_t mv = (t < 3) ? soa_ld_cs_u32(tile_ptr + 1664 + (3 * g + t) * 4) : 0u;
        const uint32_t sc0 = __shfl_sync(mask, mv, 0, 4);
        const uint32_t sc1 = __shfl_sync(mask, mv, 1, 4);
        const uint32_t d_u = __shfl_sync(mask, mv, 2, 4);

        const uint32_t q_arr[8]  = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };
        const uint32_t sg_arr[4] = { sg.x, sg.y, sg.z, sg.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t qw  = q_arr[s];
            const uint32_t sgw = sg_arr[s >> 1] >> (16 * (s & 1));
            const int g0l = (int) s_lut[((qw >>  0) & 0xFFu) | ((qh_w << 8) & 0x100u)];
            const int g0h = (int) s_lut[((qw >>  8) & 0xFFu) | ((qh_w << 7) & 0x100u)];
            const int g1l = (int) s_lut[((qw >> 16) & 0xFFu) | ((qh_w << 6) & 0x100u)];
            const int g1h = (int) s_lut[((qw >> 24) & 0xFFu) | ((qh_w << 5) & 0x100u)];
            qh_w >>= 4;
            const uint32_t sb0 = sgw & 0xFFu;
            const uint32_t sb1 = (sgw >> 8) & 0xFFu;
            const int m0l = __vcmpne4(((sb0 & 0x03u) << 7) | ((sb0 & 0x0Cu) << 21), 0);
            const int m0h = __vcmpne4(((sb0 & 0x30u) << 3) | ((sb0 & 0xC0u) << 17), 0);
            const int m1l = __vcmpne4(((sb1 & 0x03u) << 7) | ((sb1 & 0x0Cu) << 21), 0);
            const int m1h = __vcmpne4(((sb1 & 0x30u) << 3) | ((sb1 & 0xC0u) << 17), 0);
            r0_qs[8 * s + t + 0] = __vsub4(g0l ^ m0l, m0l);
            r0_qs[8 * s + t + 4] = __vsub4(g0h ^ m0h, m0h);
            r1_qs[8 * s + t + 0] = __vsub4(g1l ^ m1l, m1l);
            r1_qs[8 * s + t + 4] = __vsub4(g1h ^ m1h, m1h);
        }
        if (t < 2) {
            const uint32_t sc = (t == 0) ? sc0 : sc1;
            int8_t * dst_ls = sA_ls_16 + (g + 8 * t) * 8;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                dst_ls[s] = (int8_t) (1 + 2 * (int) ((sc >> (4 * s)) & 0x0Fu));
            }
        } else if (t == 2) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = d01.x;
            sA_d_16[g + 8] = d01.y;
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const uint4 qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 aux = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint32_t d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1536 + g * 4) : 0u;

        const uint32_t smask    = (t & 1) ? 0x80402010u : 0x08040201u;
        const int sh_lo         = 7 * (t >> 1);
        const int sh_hi         = 7 * (2 + (t >> 1));
        const uint32_t q_arr[8] = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a0_0 = __shfl_sync(mask, aux.x, j, 4);
            const uint32_t a1_0 = __shfl_sync(mask, aux.y, j, 4);
            const uint32_t a0_1 = __shfl_sync(mask, aux.z, j, 4);
            const uint32_t a1_1 = __shfl_sync(mask, aux.w, j, 4);
            const uint32_t qw0  = q_arr[2 * j + 0];
            const uint32_t qw1  = q_arr[2 * j + 1];

            const int m0l0 = __vcmpne4(unpack_ksigns(a0_0 >> sh_lo) & smask, 0);
            const int m0h0 = __vcmpne4(unpack_ksigns(a0_0 >> sh_hi) & smask, 0);
            const int m1l0 = __vcmpne4(unpack_ksigns(a1_0 >> sh_lo) & smask, 0);
            const int m1h0 = __vcmpne4(unpack_ksigns(a1_0 >> sh_hi) & smask, 0);
            r0_qs[8 * (2 * j + 0) + t + 0] = __vsub4((int) s_lut[(qw0 >>  0) & 0xFFu] ^ m0l0, m0l0);
            r0_qs[8 * (2 * j + 0) + t + 4] = __vsub4((int) s_lut[(qw0 >>  8) & 0xFFu] ^ m0h0, m0h0);
            r1_qs[8 * (2 * j + 0) + t + 0] = __vsub4((int) s_lut[(qw0 >> 16) & 0xFFu] ^ m1l0, m1l0);
            r1_qs[8 * (2 * j + 0) + t + 4] = __vsub4((int) s_lut[(qw0 >> 24) & 0xFFu] ^ m1h0, m1h0);

            const int m0l1 = __vcmpne4(unpack_ksigns(a0_1 >> sh_lo) & smask, 0);
            const int m0h1 = __vcmpne4(unpack_ksigns(a0_1 >> sh_hi) & smask, 0);
            const int m1l1 = __vcmpne4(unpack_ksigns(a1_1 >> sh_lo) & smask, 0);
            const int m1h1 = __vcmpne4(unpack_ksigns(a1_1 >> sh_hi) & smask, 0);
            r0_qs[8 * (2 * j + 1) + t + 0] = __vsub4((int) s_lut[(qw1 >>  0) & 0xFFu] ^ m0l1, m0l1);
            r0_qs[8 * (2 * j + 1) + t + 4] = __vsub4((int) s_lut[(qw1 >>  8) & 0xFFu] ^ m0h1, m0h1);
            r1_qs[8 * (2 * j + 1) + t + 0] = __vsub4((int) s_lut[(qw1 >> 16) & 0xFFu] ^ m1l1, m1l1);
            r1_qs[8 * (2 * j + 1) + t + 4] = __vsub4((int) s_lut[(qw1 >> 24) & 0xFFu] ^ m1h1, m1h1);
        }
        sA_ls_16[(g + 0) * 8 + 2 * t + 0] = (int8_t) (2 * (int) (aux.x >> 28) + 1);
        sA_ls_16[(g + 8) * 8 + 2 * t + 0] = (int8_t) (2 * (int) (aux.y >> 28) + 1);
        sA_ls_16[(g + 0) * 8 + 2 * t + 1] = (int8_t) (2 * (int) (aux.z >> 28) + 1);
        sA_ls_16[(g + 8) * 8 + 2 * t + 1] = (int8_t) (2 * (int) (aux.w >> 28) + 1);
        if (t == 0) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = 0.25f * d01.x;
            sA_d_16[g + 8] = 0.25f * d01.y;
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const uint4 qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 hm  = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint32_t * mp = (const uint32_t *) (tile_ptr + 1536) + 7 * g;
        const uint32_t m0 = (t < 3) ? soa_ld_cs_u32(mp + 2 * t + 0) : soa_ld_cs_u32(mp + 6);
        const uint32_t m1 = (t < 3) ? soa_ld_cs_u32(mp + 2 * t + 1) : 0u;

        const uint32_t s0_0 = __shfl_sync(mask, m0, 0, 4);
        const uint32_t s0_1 = __shfl_sync(mask, m1, 0, 4);
        const uint32_t s0_2 = __shfl_sync(mask, m0, 1, 4);
        const uint32_t s1_0 = __shfl_sync(mask, m1, 1, 4);
        const uint32_t s1_1 = __shfl_sync(mask, m0, 2, 4);
        const uint32_t s1_2 = __shfl_sync(mask, m1, 2, 4);
        const uint32_t d_u  = __shfl_sync(mask, m0, 3, 4);

        const uint32_t ql[2][2][2] = {
            {{ qs0.x, qs0.y }, { qs0.z, qs0.w }},
            {{ qs1.x, qs1.y }, { qs1.z, qs1.w }},
        };
        const uint32_t qh[2][2] = {{ hm.x, hm.y }, { hm.z, hm.w }};
        int * r_qs[2] = { sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS, sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS };

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s   = 4 * n + j;
                const int ksc = s >> 1;
                const int sh  = 16 * (s & 1);
                const int sc_p[2] = {
                    soa_rp_unpack_q3k_sc(s0_0, s0_1, s0_2, ksc) >> sh,
                    soa_rp_unpack_q3k_sc(s1_0, s1_1, s1_2, ksc) >> sh,
                };
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int qu0 = (int) (((ql[r][n][0] >> (2 * j)) & 0x03030303u) | (((qh[r][0] >> s) & 0x01010101u) << 2));
                    const int qu1 = (int) (((ql[r][n][1] >> (2 * j)) & 0x03030303u) | (((qh[r][1] >> s) & 0x01010101u) << 2));
                    r_qs[r][8 * s + t + 0] = (int) soa_rp_q3k_apply_sc((int) (int8_t) sc_p[r], qu0);
                    r_qs[r][8 * s + t + 4] = (int) soa_rp_q3k_apply_sc((int) (int8_t) (sc_p[r] >> 8), qu1);
                }
            }
        }
        if (t == 3) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = -d01.x;
            sA_d_16[g + 8] = -d01.y;
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const uint4 q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint4 q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        const uint32_t m = soa_ld_cs_u32(tile_ptr + 2048 + lane * 4);
        const uint32_t sl0 = __shfl_sync(mask, m, 0, 4);
        const uint32_t hd0 = __shfl_sync(mask, m, 1, 4);
        const uint32_t sl1 = __shfl_sync(mask, m, 2, 4);
        const uint32_t hd1 = __shfl_sync(mask, m, 3, 4);

        const uint32_t q0_arr[8] = { q00.x, q00.y, q00.z, q00.w, q01.x, q01.y, q01.z, q01.w };
        const uint32_t q1_arr[8] = { q10.x, q10.y, q10.z, q10.w, q11.x, q11.y, q11.z, q11.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int2 v0 = get_int_from_table_16((int) q0_arr[s], kvalues_iq4nl);
            const int2 v1 = get_int_from_table_16((int) q1_arr[s], kvalues_iq4nl);
            r0_qs[8 * s + t + 0] = v0.x; r0_qs[8 * s + t + 4] = v0.y;
            r1_qs[8 * s + t + 0] = v1.x; r1_qs[8 * s + t + 4] = v1.y;
        }
        if (t == 0) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                sA_ls_16[(g + 0) * 8 + s] = (int8_t) ((int) (((sl0 >> (4 * s)) & 0x0Fu) | (((hd0 >> (2 * s)) & 0x03u) << 4)) - 32);
            }
            const uint16_t d0h = (uint16_t) (hd0 >> 16);
            sA_d_16[g + 0] = __half2float(*(const half *) &d0h);
        } else if (t == 2) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                sA_ls_16[(g + 8) * 8 + s] = (int8_t) ((int) (((sl1 >> (4 * s)) & 0x0Fu) | (((hd1 >> (2 * s)) & 0x03u) << 4)) - 32);
            }
            const uint16_t d1h = (uint16_t) (hd1 >> 16);
            sA_d_16[g + 8] = __half2float(*(const half *) &d1h);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        const uint4 q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint4 q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        const uint2 hdr = soa_ld_cs_u2(tile_ptr + 2048 + lane * 8);

        const uint32_t u0_r[2] = { __shfl_sync(mask, hdr.x, 0, 4), __shfl_sync(mask, hdr.y, 0, 4) };
        const uint32_t u1_r[2] = { __shfl_sync(mask, hdr.x, 1, 4), __shfl_sync(mask, hdr.y, 1, 4) };
        const uint32_t u2_r[2] = { __shfl_sync(mask, hdr.x, 2, 4), __shfl_sync(mask, hdr.y, 2, 4) };
        const uint32_t dm_u[2] = { __shfl_sync(mask, hdr.x, 3, 4), __shfl_sync(mask, hdr.y, 3, 4) };
        const float2   dm_r[2] = { __half22float2(*(const half2 *) &dm_u[0]), __half22float2(*(const half2 *) &dm_u[1]) };
        const uint32_t q_r[2][8] = {
            { q00.x, q00.y, q00.z, q00.w, q01.x, q01.y, q01.z, q01.w },
            { q10.x, q10.y, q10.z, q10.w, q11.x, q11.y, q11.z, q11.w },
        };
        int * r_qs[2] = { sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS, sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS };

        auto pack_4 = [](const uint32_t nibs, const float ds, const float ms, const float id) -> int {
            const uint32_t b0 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((nibs >>  0) & 0x0Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b1 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((nibs >>  8) & 0x0Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b2 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((nibs >> 16) & 0x0Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b3 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((nibs >> 24) & 0x0Fu) * ds - ms) * id))) & 0xFFu;
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float ds[8], ms[8];
            float amax = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t sc, mn;
                if (s < 4) {
                    sc = (u0_r[r] >> (8 * s)) & 63u;
                    mn = (u1_r[r] >> (8 * s)) & 63u;
                } else {
                    const int k = s - 4;
                    sc = ((u2_r[r] >> (8 * k)) & 0x0Fu) | (((u0_r[r] >> (8 * k + 6)) & 0x03u) << 4);
                    mn = ((u2_r[r] >> (8 * k + 4)) & 0x0Fu) | (((u1_r[r] >> (8 * k + 6)) & 0x03u) << 4);
                }
                ds[s] = dm_r[r].x * (float) sc;
                ms[s] = dm_r[r].y * (float) mn;
                amax  = fmaxf(amax, fmaxf(fabsf(ms[s]), fabsf(15.0f * ds[s] - ms[s])));
            }
            const float d_q8 = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float id   = amax > 0.0f ? (127.0f / amax) : 0.0f;
            if (t == 0) {
                sA_d_16[g + 8 * r] = d_q8;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s0 = 2 * j;
                const int s1 = 2 * j + 1;
                const uint32_t ql = q_r[r][s0];
                const uint32_t qh = q_r[r][s1];
                r_qs[r][8 * s0 + t + 0] = pack_4(ql,      ds[s0], ms[s0], id);
                r_qs[r][8 * s0 + t + 4] = pack_4(qh,      ds[s0], ms[s0], id);
                r_qs[r][8 * s1 + t + 0] = pack_4(ql >> 4, ds[s1], ms[s1], id);
                r_qs[r][8 * s1 + t + 4] = pack_4(qh >> 4, ds[s1], ms[s1], id);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const uint4 q00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 q01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 q10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint4 q11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        const uint4 qh  = soa_ld_cs_u4(tile_ptr + 2048 + lane * 16);
        const uint2 hdr = soa_ld_cs_u2(tile_ptr + 2560 + lane * 8);

        const uint32_t u0_r[2] = { __shfl_sync(mask, hdr.x, 0, 4), __shfl_sync(mask, hdr.y, 0, 4) };
        const uint32_t u1_r[2] = { __shfl_sync(mask, hdr.x, 1, 4), __shfl_sync(mask, hdr.y, 1, 4) };
        const uint32_t u2_r[2] = { __shfl_sync(mask, hdr.x, 2, 4), __shfl_sync(mask, hdr.y, 2, 4) };
        const uint32_t dm_u[2] = { __shfl_sync(mask, hdr.x, 3, 4), __shfl_sync(mask, hdr.y, 3, 4) };
        const float2   dm_r[2] = { __half22float2(*(const half2 *) &dm_u[0]), __half22float2(*(const half2 *) &dm_u[1]) };
        const uint32_t q_r[2][8] = {
            { q00.x, q00.y, q00.z, q00.w, q01.x, q01.y, q01.z, q01.w },
            { q10.x, q10.y, q10.z, q10.w, q11.x, q11.y, q11.z, q11.w },
        };
        const uint32_t qh_r[2][2] = { { qh.x, qh.y }, { qh.z, qh.w } };
        int * r_qs[2] = { sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS, sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS };

        auto pack_4_u5 = [](const uint32_t q5, const float ds, const float ms, const float id) -> int {
            const uint32_t b0 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((q5 >>  0) & 0x1Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b1 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((q5 >>  8) & 0x1Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b2 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((q5 >> 16) & 0x1Fu) * ds - ms) * id))) & 0xFFu;
            const uint32_t b3 = (uint32_t) max(-127, min(127, __float2int_rn(((float) ((q5 >> 24) & 0x1Fu) * ds - ms) * id))) & 0xFFu;
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float ds[8], ms[8];
            float amax = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t sc, mn;
                if (s < 4) {
                    sc = (u0_r[r] >> (8 * s)) & 63u;
                    mn = (u1_r[r] >> (8 * s)) & 63u;
                } else {
                    const int k = s - 4;
                    sc = ((u2_r[r] >> (8 * k)) & 0x0Fu) | (((u0_r[r] >> (8 * k + 6)) & 0x03u) << 4);
                    mn = ((u2_r[r] >> (8 * k + 4)) & 0x0Fu) | (((u1_r[r] >> (8 * k + 6)) & 0x03u) << 4);
                }
                ds[s] = dm_r[r].x * (float) sc;
                ms[s] = dm_r[r].y * (float) mn;
                amax  = fmaxf(amax, fmaxf(fabsf(ms[s]), fabsf(31.0f * ds[s] - ms[s])));
            }
            const float d_q8 = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float id   = amax > 0.0f ? (127.0f / amax) : 0.0f;
            if (t == 0) {
                sA_d_16[g + 8 * r] = d_q8;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s0 = 2 * j;
                const int s1 = 2 * j + 1;
                const uint32_t ql = q_r[r][s0];
                const uint32_t qh_w = q_r[r][s1];
                const uint32_t v0l = (ql & 0x0F0F0F0Fu) | (((qh_r[r][0] >> s0) & 0x01010101u) << 4);
                const uint32_t v0h = (qh_w & 0x0F0F0F0Fu) | (((qh_r[r][1] >> s0) & 0x01010101u) << 4);
                const uint32_t v1l = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh_r[r][0] >> s1) & 0x01010101u) << 4);
                const uint32_t v1h = ((qh_w >> 4) & 0x0F0F0F0Fu) | (((qh_r[r][1] >> s1) & 0x01010101u) << 4);
                r_qs[r][8 * s0 + t + 0] = pack_4_u5(v0l, ds[s0], ms[s0], id);
                r_qs[r][8 * s0 + t + 4] = pack_4_u5(v0h, ds[s0], ms[s0], id);
                r_qs[r][8 * s1 + t + 0] = pack_4_u5(v1l, ds[s1], ms[s1], id);
                r_qs[r][8 * s1 + t + 4] = pack_4_u5(v1h, ds[s1], ms[s1], id);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const uint4 ql00 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 ql01 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint4 ql10 = soa_ld_cs_u4(tile_ptr + 1024 + lane * 16);
        const uint4 ql11 = soa_ld_cs_u4(tile_ptr + 1536 + lane * 16);
        const uint4 qh0  = soa_ld_cs_u4(tile_ptr + 2048 + lane * 16);
        const uint4 qh1  = soa_ld_cs_u4(tile_ptr + 2560 + lane * 16);
        const uint2 scw  = soa_ld_cs_u2(tile_ptr + 3072 + lane * 8);
        const uint32_t d_u_t = (t == 0) ? soa_ld_cs_u32(tile_ptr + 3328 + g * 4) : 0u;
        const uint32_t d_u   = __shfl_sync(mask, d_u_t, 0, 4);
        const float2   d01   = __half22float2(*(const half2 *) &d_u);
        const float    d_r[2]  = { d01.x, d01.y };
        const uint32_t sc_r[2] = { scw.x, scw.y };
        const uint32_t ql_r[2][8] = {
            { ql00.x, ql00.y, ql00.z, ql00.w, ql01.x, ql01.y, ql01.z, ql01.w },
            { ql10.x, ql10.y, ql10.z, ql10.w, ql11.x, ql11.y, ql11.z, ql11.w },
        };
        const uint32_t qh_r[2][4] = {
            { qh0.x, qh0.y, qh0.z, qh0.w },
            { qh1.x, qh1.y, qh1.z, qh1.w },
        };
        int * r_qs[2] = { sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS, sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS };

        auto pack_4_s6 = [](const int q4_s8, const float factor) -> int {
            const uint32_t b0 = (uint32_t) max(-127, min(127, __float2int_rn((float) (int8_t) (q4_s8 >>  0) * factor))) & 0xFFu;
            const uint32_t b1 = (uint32_t) max(-127, min(127, __float2int_rn((float) (int8_t) (q4_s8 >>  8) * factor))) & 0xFFu;
            const uint32_t b2 = (uint32_t) max(-127, min(127, __float2int_rn((float) (int8_t) (q4_s8 >> 16) * factor))) & 0xFFu;
            const uint32_t b3 = (uint32_t) max(-127, min(127, __float2int_rn((float) (int8_t) (q4_s8 >> 24) * factor))) & 0xFFu;
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int max_sc = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int sv = (int) (int8_t) (sc_r[r] >> (8 * b));
                max_sc = max(max_sc, sv < 0 ? -sv : sv);
            }
            max_sc = max(max_sc, __shfl_xor_sync(mask, max_sc, 1, 4));
            max_sc = max(max_sc, __shfl_xor_sync(mask, max_sc, 2, 4));

            const float amax = (float) (max_sc * 32);
            const float d_q8 = max_sc > 0 ? (d_r[r] * amax * (1.0f / 127.0f)) : 0.0f;
            const float inv  = max_sc > 0 ? (127.0f / amax) : 0.0f;
            if (t == 0) {
                sA_d_16[g + 8 * r] = d_q8;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n      = j >> 1;
                const int hi_nib = j & 1;
                const int s0     = 2 * j;
                const int s1     = 2 * j + 1;
                const int n_sh   = 4 * hi_nib;
                const int h_sh0  = 4 * hi_nib;
                const int h_sh1  = 4 * hi_nib + 2;

                const uint32_t sc_j = __shfl_sync(mask, sc_r[r], j, 4);
                const float f_l0 = (float) (int8_t) (sc_j >>  0) * inv;
                const float f_h0 = (float) (int8_t) (sc_j >>  8) * inv;
                const float f_l1 = (float) (int8_t) (sc_j >> 16) * inv;
                const float f_h1 = (float) (int8_t) (sc_j >> 24) * inv;

                const uint32_t ql_a = ql_r[r][4 * n + 0];
                const uint32_t ql_b = ql_r[r][4 * n + 1];
                const uint32_t ql_c = ql_r[r][4 * n + 2];
                const uint32_t ql_d = ql_r[r][4 * n + 3];
                const uint32_t qh_a = qh_r[r][2 * n + 0];
                const uint32_t qh_b = qh_r[r][2 * n + 1];

                const int q_l0 = __vsub4((int) (((ql_a >> n_sh) & 0x0F0F0F0Fu) | (((qh_a >> h_sh0) & 0x03030303u) << 4)), 0x20202020);
                const int q_h0 = __vsub4((int) (((ql_b >> n_sh) & 0x0F0F0F0Fu) | (((qh_b >> h_sh0) & 0x03030303u) << 4)), 0x20202020);
                const int q_l1 = __vsub4((int) (((ql_c >> n_sh) & 0x0F0F0F0Fu) | (((qh_a >> h_sh1) & 0x03030303u) << 4)), 0x20202020);
                const int q_h1 = __vsub4((int) (((ql_d >> n_sh) & 0x0F0F0F0Fu) | (((qh_b >> h_sh1) & 0x03030303u) << 4)), 0x20202020);

                r_qs[r][8 * s0 + t + 0] = pack_4_s6(q_l0, f_l0);
                r_qs[r][8 * s0 + t + 4] = pack_4_s6(q_h0, f_h0);
                r_qs[r][8 * s1 + t + 0] = pack_4_s6(q_l1, f_l1);
                r_qs[r][8 * s1 + t + 4] = pack_4_s6(q_h1, f_h1);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const uint4 qs0 = soa_ld_cs_u4(tile_ptr +    0 + lane * 16);
        const uint4 qs1 = soa_ld_cs_u4(tile_ptr +  512 + lane * 16);
        const uint2 scw = soa_ld_cs_u2(tile_ptr + 1024 + lane * 8);
        uint2 dmw = (t == 0) ? soa_ld_cs_u2(tile_ptr + 1280 + g * 8) : make_uint2(0u, 0u);
        const uint32_t dm0_u = __shfl_sync(mask, dmw.x, 0, 4);
        const uint32_t dm1_u = __shfl_sync(mask, dmw.y, 0, 4);
        const float2 dm_r[2] = { __half22float2(*(const half2 *) &dm0_u), __half22float2(*(const half2 *) &dm1_u) };
        const uint32_t sc_r[2] = { scw.x, scw.y };
        const uint32_t qv[2][2][2] = {
            {{ qs0.x, qs0.y }, { qs0.z, qs0.w }},
            {{ qs1.x, qs1.y }, { qs1.z, qs1.w }},
        };
        int * r_qs[2] = { sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS, sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS };

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float amax = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t scm = (sc_r[r] >> (8 * b)) & 0xFFu;
                const float ds = dm_r[r].x * (float) (scm & 0x0Fu);
                const float ms = dm_r[r].y * (float) (scm >> 4);
                amax = fmaxf(amax, fmaxf(fabsf(ms), fabsf(3.0f * ds - ms)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));

            const float d_q8 = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float id   = amax > 0.0f ? (127.0f / amax) : 0.0f;
            if (t == 0) {
                sA_d_16[g + 8 * r] = d_q8;
            }
            uint32_t luts[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t scm = (sc_r[r] >> (8 * b)) & 0xFFu;
                const float ds = dm_r[r].x * (float) (scm & 0x0Fu);
                const float ms = dm_r[r].y * (float) (scm >> 4);
                const uint32_t q0 = (uint32_t) max(-127, min(127, __float2int_rn((0.0f * ds - ms) * id))) & 0xFFu;
                const uint32_t q1 = (uint32_t) max(-127, min(127, __float2int_rn((1.0f * ds - ms) * id))) & 0xFFu;
                const uint32_t q2 = (uint32_t) max(-127, min(127, __float2int_rn((2.0f * ds - ms) * id))) & 0xFFu;
                const uint32_t q3 = (uint32_t) max(-127, min(127, __float2int_rn((3.0f * ds - ms) * id))) & 0xFFu;
                luts[b] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int s = 4 * n + j;
                    const int src_t = s >> 1;
                    const int b_lo  = 2 * (s & 1);
                    const uint32_t lut0 = __shfl_sync(mask, (b_lo == 0) ? luts[0] : luts[2], src_t, 4);
                    const uint32_t lut1 = __shfl_sync(mask, (b_lo == 0) ? luts[1] : luts[3], src_t, 4);
                    const int q_lo = (int) ((qv[r][n][0] >> (2 * j)) & 0x03030303u);
                    const int q_hi = (int) ((qv[r][n][1] >> (2 * j)) & 0x03030303u);
                    const int sel0 = __byte_perm(q_lo | (q_lo >> 4), 0, 0x0020);
                    const int sel1 = __byte_perm(q_hi | (q_hi >> 4), 0, 0x0020);
                    r_qs[r][8 * s + t + 0] = (int) __byte_perm(lut0, 0, sel0);
                    r_qs[r][8 * s + t + 4] = (int) __byte_perm(lut1, 0, sel1);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint4 qs0 = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
        const uint4 qs1 = soa_ld_cs_u4(tile_ptr + 512 + lane * 16);
        const uint32_t d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1024 + g * 4) : 0u;
        const int l_lo = t >> 1, l_hi = 2 + (t >> 1), odd = t & 1;
        const uint32_t smask = odd ? 0x80402010u : 0x08040201u;
        const uint32_t q_arr[8] = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t i0 = __shfl_sync(mask, q_arr[s], 0, 4);
            const uint32_t i1 = __shfl_sync(mask, q_arr[s], 1, 4);
            const uint32_t a0 = __shfl_sync(mask, q_arr[s], 2, 4);
            const uint32_t a1 = __shfl_sync(mask, q_arr[s], 3, 4);
            const int g0l = (int) s_lut[2 * ((i0 >> (8 * l_lo)) & 0xFFu) + odd];
            const int g0h = (int) s_lut[2 * ((i0 >> (8 * l_hi)) & 0xFFu) + odd];
            const int g1l = (int) s_lut[2 * ((i1 >> (8 * l_lo)) & 0xFFu) + odd];
            const int g1h = (int) s_lut[2 * ((i1 >> (8 * l_hi)) & 0xFFu) + odd];
            const int m0l = __vcmpne4(unpack_ksigns(a0 >> (7 * l_lo)) & smask, 0);
            const int m0h = __vcmpne4(unpack_ksigns(a0 >> (7 * l_hi)) & smask, 0);
            const int m1l = __vcmpne4(unpack_ksigns(a1 >> (7 * l_lo)) & smask, 0);
            const int m1h = __vcmpne4(unpack_ksigns(a1 >> (7 * l_hi)) & smask, 0);
            r0_qs[8 * s + t + 0] = __vsub4(g0l ^ m0l, m0l);
            r0_qs[8 * s + t + 4] = __vsub4(g0h ^ m0h, m0h);
            r1_qs[8 * s + t + 0] = __vsub4(g1l ^ m1l, m1l);
            r1_qs[8 * s + t + 4] = __vsub4(g1h ^ m1h, m1h);
            if (t == 0) {
                sA_ls_16[(g + 0) * 8 + s] = (int8_t) ((a0 >> 27) | 1u);
                sA_ls_16[(g + 8) * 8 + s] = (int8_t) ((a1 >> 27) | 1u);
            }
        }
        if (t == 0) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = 0.125f * d01.x;
            sA_d_16[g + 8] = 0.125f * d01.y;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
        // Unified sub-block rescaling into s_max (sub-block max rescaling)
        constexpr uint32_t lut_max_pos = 0x00563210u; // [+16, +50, +86, 0]
        constexpr uint32_t lut_max_neg = 0x00AACEF0u; // [-16, -50, -86, 0]
        const int l_lo = t >> 1, l_hi = 2 + (t >> 1), odd = t & 1;
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;

        auto make_luts = [](const uint32_t sc_byte, uint32_t & lp0, uint32_t & ln0, uint32_t & lp1, uint32_t & ln1, int & s_max) {
            const int s0 = 2 * (int) (sc_byte & 0x0Fu) + 1;
            const int s1 = 2 * (int) ((sc_byte >> 4) & 0x0Fu) + 1;
            const bool s0_big = s0 >= s1;
            s_max = s0_big ? s0 : s1;
            const float r = (float) (s0_big ? s1 : s0) / (float) s_max;
            const int q0 = __float2int_rn(16.0f * r), q1 = __float2int_rn(50.0f * r), q2 = __float2int_rn(86.0f * r);
            const uint32_t lmp = __byte_perm(__byte_perm( q0,  q1, 0x0040),  q2, 0x0410);
            const uint32_t lmn = __byte_perm(__byte_perm(-q0, -q1, 0x0040), -q2, 0x0410);
            lp0 = s0_big ? lut_max_pos : lmp; ln0 = s0_big ? lut_max_neg : lmn;
            lp1 = s0_big ? lmp : lut_max_pos; ln1 = s0_big ? lmn : lut_max_neg;
        };

        uint32_t d_u = 0;
        if constexpr (type == GGML_TYPE_IQ2_XS) {
            const uint4 qs0 = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
            const uint4 qs1 = soa_ld_cs_u4(tile_ptr + 512 + lane * 16);
            const uint32_t sc_w = soa_ld_cs_u32(tile_ptr + 1024 + lane * 4);
            d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1152 + g * 4) : 0u;
            const uint32_t smask = odd ? 0x80402010u : 0x08040201u;
            const uint32_t q_arr[8] = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint32_t sc_j = __shfl_sync(mask, sc_w, s >> 1, 4) >> (8 * (s & 1));
                const uint32_t ql = __shfl_sync(mask, q_arr[s], l_lo, 4);
                const uint32_t qh = __shfl_sync(mask, q_arr[s], l_hi, 4);
                uint32_t my_lpl = 0u, my_lnl = 0u, my_lph = 0u, my_lnh = 0u;
                int my_sm = 0;
                if (t < 2) {
                    const uint32_t sc_b = (t == 0) ? (sc_j & 0xFFu) : ((sc_j >> 16) & 0xFFu);
                    make_luts(sc_b, my_lpl, my_lnl, my_lph, my_lnh, my_sm);
                    sA_ls_16[(g + 8 * t) * 8 + s] = (int8_t) my_sm;
                }
                const uint32_t lp0l = __shfl_sync(mask, my_lpl, 0, 4);
                const uint32_t ln0l = __shfl_sync(mask, my_lnl, 0, 4);
                const uint32_t lp0h = __shfl_sync(mask, my_lph, 0, 4);
                const uint32_t ln0h = __shfl_sync(mask, my_lnh, 0, 4);
                const uint32_t lp1l = __shfl_sync(mask, my_lpl, 1, 4);
                const uint32_t ln1l = __shfl_sync(mask, my_lnl, 1, 4);
                const uint32_t lp1h = __shfl_sync(mask, my_lph, 1, 4);
                const uint32_t ln1h = __shfl_sync(mask, my_lnh, 1, 4);

                const uint32_t q0l = ql & 0xFFFFu, q1l = ql >> 16;
                const uint32_t q0h = qh & 0xFFFFu, q1h = qh >> 16;
                const uint32_t idx0l = ((s_lut[2 * (q0l & 0x1FFu) + odd] >> 4) & 0x03030303u) | (__vcmpne4(unpack_ksigns(q0l >> 9) & smask, 0) & 0x04040404u);
                const uint32_t idx0h = ((s_lut[2 * (q0h & 0x1FFu) + odd] >> 4) & 0x03030303u) | (__vcmpne4(unpack_ksigns(q0h >> 9) & smask, 0) & 0x04040404u);
                const uint32_t idx1l = ((s_lut[2 * (q1l & 0x1FFu) + odd] >> 4) & 0x03030303u) | (__vcmpne4(unpack_ksigns(q1l >> 9) & smask, 0) & 0x04040404u);
                const uint32_t idx1h = ((s_lut[2 * (q1h & 0x1FFu) + odd] >> 4) & 0x03030303u) | (__vcmpne4(unpack_ksigns(q1h >> 9) & smask, 0) & 0x04040404u);
                r0_qs[8 * s + t + 0] = (int) __byte_perm(lp0l, ln0l, __byte_perm(idx0l | (idx0l >> 4), 0, 0x0020));
                r0_qs[8 * s + t + 4] = (int) __byte_perm(lp0h, ln0h, __byte_perm(idx0h | (idx0h >> 4), 0, 0x0020));
                r1_qs[8 * s + t + 0] = (int) __byte_perm(lp1l, ln1l, __byte_perm(idx1l | (idx1l >> 4), 0, 0x0020));
                r1_qs[8 * s + t + 4] = (int) __byte_perm(lp1h, ln1h, __byte_perm(idx1h | (idx1h >> 4), 0, 0x0020));
            }
        } else {
            const uint4 qs = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
            const uint4 sg = soa_ld_cs_u4(tile_ptr + 512 + lane * 16);
            const uint2 qh_sc = soa_ld_cs_u2(tile_ptr + 1024 + lane * 8);
            d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 1280 + g * 4) : 0u;
            const uint32_t qs_arr[4] = { qs.x, qs.y, qs.z, qs.w };
            const uint32_t sg_arr[4] = { sg.x, sg.y, sg.z, sg.w };
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int j = s >> 1, hi_s = s & 1;
                const uint32_t qh_j = __shfl_sync(mask, qh_sc.x, j, 4) >> (8 * hi_s);
                const uint32_t sc_j = __shfl_sync(mask, qh_sc.y, j, 4) >> (8 * hi_s);
                const uint32_t ql = __shfl_sync(mask, qs_arr[j], l_lo, 4) >> (16 * hi_s);
                const uint32_t qh = __shfl_sync(mask, qs_arr[j], l_hi, 4) >> (16 * hi_s);
                const uint32_t sl = __shfl_sync(mask, sg_arr[j], l_lo, 4) >> (16 * hi_s);
                const uint32_t sh = __shfl_sync(mask, sg_arr[j], l_hi, 4) >> (16 * hi_s);
                uint32_t my_lpl = 0u, my_lnl = 0u, my_lph = 0u, my_lnh = 0u;
                int my_sm = 0;
                if (t < 2) {
                    const uint32_t sc_b = (t == 0) ? (sc_j & 0xFFu) : ((sc_j >> 16) & 0xFFu);
                    make_luts(sc_b, my_lpl, my_lnl, my_lph, my_lnh, my_sm);
                    sA_ls_16[(g + 8 * t) * 8 + s] = (int8_t) my_sm;
                }
                const uint32_t lp0l = __shfl_sync(mask, my_lpl, 0, 4);
                const uint32_t ln0l = __shfl_sync(mask, my_lnl, 0, 4);
                const uint32_t lp0h = __shfl_sync(mask, my_lph, 0, 4);
                const uint32_t ln0h = __shfl_sync(mask, my_lnh, 0, 4);
                const uint32_t lp1l = __shfl_sync(mask, my_lpl, 1, 4);
                const uint32_t ln1l = __shfl_sync(mask, my_lnl, 1, 4);
                const uint32_t lp1h = __shfl_sync(mask, my_lph, 1, 4);
                const uint32_t ln1h = __shfl_sync(mask, my_lnh, 1, 4);

                const uint32_t qh0 = qh_j & 0xFFu, qh1 = (qh_j >> 16) & 0xFFu;
                const int i0l = (int) (ql & 0xFFu)        | (((qh0 >> (2 * l_lo)) & 3u) << 8);
                const int i0h = (int) (qh & 0xFFu)        | (((qh0 >> (2 * l_hi)) & 3u) << 8);
                const int i1l = (int) ((ql >> 8) & 0xFFu) | (((qh1 >> (2 * l_lo)) & 3u) << 8);
                const int i1h = (int) ((qh >> 8) & 0xFFu) | (((qh1 >> (2 * l_hi)) & 3u) << 8);
                const int s4_0l = (sl >> (4 * odd)) & 0x0F, s4_0h = (sh >> (4 * odd)) & 0x0F;
                const int s4_1l = (sl >> (8 + 4 * odd)) & 0x0F, s4_1h = (sh >> (8 + 4 * odd)) & 0x0F;
                const uint32_t idx0l = ((s_lut[2 * i0l + odd] >> 4) & 0x03030303u) | (__vcmpne4(((s4_0l & 3) << 7) | ((s4_0l & 12) << 21), 0) & 0x04040404u);
                const uint32_t idx0h = ((s_lut[2 * i0h + odd] >> 4) & 0x03030303u) | (__vcmpne4(((s4_0h & 3) << 7) | ((s4_0h & 12) << 21), 0) & 0x04040404u);
                const uint32_t idx1l = ((s_lut[2 * i1l + odd] >> 4) & 0x03030303u) | (__vcmpne4(((s4_1l & 3) << 7) | ((s4_1l & 12) << 21), 0) & 0x04040404u);
                const uint32_t idx1h = ((s_lut[2 * i1h + odd] >> 4) & 0x03030303u) | (__vcmpne4(((s4_1h & 3) << 7) | ((s4_1h & 12) << 21), 0) & 0x04040404u);
                r0_qs[8 * s + t + 0] = (int) __byte_perm(lp0l, ln0l, __byte_perm(idx0l | (idx0l >> 4), 0, 0x0020));
                r0_qs[8 * s + t + 4] = (int) __byte_perm(lp0h, ln0h, __byte_perm(idx0h | (idx0h >> 4), 0, 0x0020));
                r1_qs[8 * s + t + 0] = (int) __byte_perm(lp1l, ln1l, __byte_perm(idx1l | (idx1l >> 4), 0, 0x0020));
                r1_qs[8 * s + t + 4] = (int) __byte_perm(lp1h, ln1h, __byte_perm(idx1h | (idx1h >> 4), 0, 0x0020));
            }
        }
        if (t == 0) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = (1.0f / 16.0f) * d01.x;
            sA_d_16[g + 8] = (1.0f / 16.0f) * d01.y;
        }
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        const uint4 qs = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
        const uint2 qh = soa_ld_cs_u2(tile_ptr + 512 + lane * 8);
        const uint32_t d_u = (t == 0) ? soa_ld_cs_u32(tile_ptr + 768 + g * 4) : 0u;
        const int l_lo = t >> 1, l_hi = 2 + (t >> 1), shift = 4 * (t & 1);
        const uint32_t qs_arr[4] = { qs.x, qs.y, qs.z, qs.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j = s >> 1, hi_s = s & 1;
            const uint32_t qh_w = __shfl_sync(mask, hi_s ? qh.y : qh.x, j, 4);
            const uint32_t ql   = __shfl_sync(mask, qs_arr[j], l_lo, 4) >> (16 * hi_s);
            const uint32_t qh_  = __shfl_sync(mask, qs_arr[j], l_hi, 4) >> (16 * hi_s);
            const uint32_t qh0  = qh_w & 0xFFFFu;
            const uint32_t qh1  = qh_w >> 16;
            const uint32_t g0l  = s_lut[(ql  & 0xFFu)        | (((qh0 >> (3 * l_lo)) & 7u) << 8)];
            const uint32_t g0h  = s_lut[(qh_ & 0xFFu)        | (((qh0 >> (3 * l_hi)) & 7u) << 8)];
            const uint32_t g1l  = s_lut[((ql  >> 8) & 0xFFu) | (((qh1 >> (3 * l_lo)) & 7u) << 8)];
            const uint32_t g1h  = s_lut[((qh_ >> 8) & 0xFFu) | (((qh1 >> (3 * l_hi)) & 7u) << 8)];
            const uint32_t off0 = (qh0 & 0x8000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
            const uint32_t off1 = (qh1 & 0x8000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
            r0_qs[8 * s + t + 0] = __vadd4((int) (((g0l >> shift) & 0x0F0F0F0Fu) << 3), (int) off0);
            r0_qs[8 * s + t + 4] = __vadd4((int) (((g0h >> shift) & 0x0F0F0F0Fu) << 3), (int) off0);
            r1_qs[8 * s + t + 0] = __vadd4((int) (((g1l >> shift) & 0x0F0F0F0Fu) << 3), (int) off1);
            r1_qs[8 * s + t + 4] = __vadd4((int) (((g1h >> shift) & 0x0F0F0F0Fu) << 3), (int) off1);
            if (t == 0) {
                sA_ls_16[(g + 0) * 8 + s] = (int8_t) (((qh0 >> 11) & 0x0Eu) + 1u);
                sA_ls_16[(g + 8) * 8 + s] = (int8_t) (((qh1 >> 11) & 0x0Eu) + 1u);
            }
        }
        if (t == 0) {
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = 0.125f * d01.x;
            sA_d_16[g + 8] = 0.125f * d01.y;
        }
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const uint4 qs = soa_ld_cs_u4(tile_ptr +   0 + lane * 16);
        const uint2 qh = soa_ld_cs_u2(tile_ptr + 512 + lane * 8);
        const uint32_t sc_lane = soa_ld_cs_u32(tile_ptr + 768 + lane * 4);
        const uint32_t sc_t[4] = {
            __shfl_sync(mask, sc_lane, 0, 4),
            __shfl_sync(mask, sc_lane, 1, 4),
            __shfl_sync(mask, sc_lane, 2, 4),
            __shfl_sync(mask, sc_lane, 3, 4),
        };
        const int l_lo = t >> 1, l_hi = 2 + (t >> 1), shift = 4 * (t & 1);
        const uint32_t qs_arr[4] = { qs.x, qs.y, qs.z, qs.w };
        int * r0_qs = sA_qs_16 + (g + 0) * SOA_RP_PF_STRIDE_QS;
        int * r1_qs = sA_qs_16 + (g + 8) * SOA_RP_PF_STRIDE_QS;

        auto pack_scaled = [](const uint32_t nibs, const bool neg_d, const float scale12) -> int {
            const float off = neg_d ? -9.0f : -7.0f;
            const uint32_t b0 = (uint32_t) __float2int_rn((8.0f * (float) ((nibs >>  0) & 0x0Fu) + off) * scale12) & 0xFFu;
            const uint32_t b1 = (uint32_t) __float2int_rn((8.0f * (float) ((nibs >>  8) & 0x0Fu) + off) * scale12) & 0xFFu;
            const uint32_t b2 = (uint32_t) __float2int_rn((8.0f * (float) ((nibs >> 16) & 0x0Fu) + off) * scale12) & 0xFFu;
            const uint32_t b3 = (uint32_t) __float2int_rn((8.0f * (float) ((nibs >> 24) & 0x0Fu) + off) * scale12) & 0xFFu;
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j = s >> 1, hi_s = s & 1;
            const uint32_t qh_w = __shfl_sync(mask, hi_s ? qh.y : qh.x, j, 4);
            const uint32_t sc_w = sc_t[j] >> (6 * hi_s);
            const uint32_t ql   = __shfl_sync(mask, qs_arr[j], l_lo, 4) >> (16 * hi_s);
            const uint32_t qh_  = __shfl_sync(mask, qs_arr[j], l_hi, 4) >> (16 * hi_s);

            const int scl0 = 2 * (int) ((sc_w >>  0) & 7u) + 1;
            const int sch0 = 2 * (int) ((sc_w >>  3) & 7u) + 1;
            const int scl1 = 2 * (int) ((sc_w >> 16) & 7u) + 1;
            const int sch1 = 2 * (int) ((sc_w >> 19) & 7u) + 1;
            const int sm0  = scl0 >= sch0 ? scl0 : sch0;
            const int sm1  = scl1 >= sch1 ? scl1 : sch1;
            if (t == 0) {
                sA_ls_16[(g + 0) * 8 + s] = (int8_t) sm0;
                sA_ls_16[(g + 8) * 8 + s] = (int8_t) sm1;
            }
            const float f0l = 12.0f * (float) scl0 / (float) sm0;
            const float f0h = 12.0f * (float) sch0 / (float) sm0;
            const float f1l = 12.0f * (float) scl1 / (float) sm1;
            const float f1h = 12.0f * (float) sch1 / (float) sm1;

            const uint32_t q0_l = (qh_w >> ( 0 + 4 * l_lo)) & 0x0Fu;
            const uint32_t q0_h = (qh_w >> ( 8 + 4 * l_lo)) & 0x0Fu;
            const uint32_t q1_l = (qh_w >> (16 + 4 * l_lo)) & 0x0Fu;
            const uint32_t q1_h = (qh_w >> (24 + 4 * l_lo)) & 0x0Fu;
            const uint32_t g0l  = s_lut[(ql  & 0xFFu)        | ((q0_l & 7u) << 8)];
            const uint32_t g0h  = s_lut[(qh_ & 0xFFu)        | ((q0_h & 7u) << 8)];
            const uint32_t g1l  = s_lut[((ql  >> 8) & 0xFFu) | ((q1_l & 7u) << 8)];
            const uint32_t g1h  = s_lut[((qh_ >> 8) & 0xFFu) | ((q1_h & 7u) << 8)];
            r0_qs[8 * s + t + 0] = pack_scaled(g0l >> shift, (q0_l & 8u) != 0, f0l);
            r0_qs[8 * s + t + 4] = pack_scaled(g0h >> shift, (q0_h & 8u) != 0, f0h);
            r1_qs[8 * s + t + 0] = pack_scaled(g1l >> shift, (q1_l & 8u) != 0, f1l);
            r1_qs[8 * s + t + 4] = pack_scaled(g1h >> shift, (q1_h & 8u) != 0, f1h);
        }
        if (t == 0) {
            const uint32_t d0u = ((sc_t[0] >> 12) & 0x000Fu) | ((sc_t[1] >>  8) & 0x00F0u)
                               | ((sc_t[2] >>  4) & 0x0F00u) | ((sc_t[3]      ) & 0xF000u);
            const uint32_t d1u = ((sc_t[0] >> 28) & 0x000Fu) | ((sc_t[1] >> 24) & 0x00F0u)
                               | ((sc_t[2] >> 20) & 0x0F00u) | ((sc_t[3] >> 16) & 0xF000u);
            const uint32_t d_u = d0u | (d1u << 16);
            const float2 d01 = __half22float2(*(const half2 *) &d_u);
            sA_d_16[g + 0] = (1.0f / 96.0f) * d01.x;
            sA_d_16[g + 8] = (1.0f / 96.0f) * d01.y;
        }
    }
    GGML_UNUSED(s_lut);
}

template <ggml_type type, bool has_lora = false, int SWZ = 8>
static __global__ void __launch_bounds__(128, 2) soa_repack_mul_mat_prefill(
        const char        * __restrict__ x,
        const u4_act_p2_q * __restrict__ act_q,
        const u4_act_p2_s * __restrict__ act_s,
        const float       * __restrict__ lora_b,
        const float                      lora_scale,
        float             * __restrict__ dst,
        const int nu, const int nrows_x, const int ncol,
        const int64_t stride_col_dst, const int mblks, const int nsets) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int WN         = 4;
    constexpr int NT         = 4;
    constexpr int NCG_W      = 4;
    constexpr int NCG_BLK    = WN * NCG_W; // 16 (128 cols)
    constexpr int NTHREADS   = WN * 32;    // 128
    constexpr int tile_bytes = soa_rp_tile_bytes(type);
    constexpr int lut_bytes  = soa_rp_lut_bytes(type);
    constexpr bool has_ls    = (type != GGML_TYPE_Q3_K && type != GGML_TYPE_Q2_K &&
                                type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K);

    extern __shared__ __align__(16) char smem_raw[];
    int      * const sA_qs = (int      *) smem_raw;
    int8_t   * const sA_ls = (int8_t   *) (smem_raw + SOA_RP_PF_QS_BYTES);
    float    * const sA_d  = (float    *) (smem_raw + SOA_RP_PF_QS_BYTES + SOA_RP_PF_LS_BYTES);
    uint32_t * const s_lut = (uint32_t *) (smem_raw + SOA_RP_PF_QS_BYTES + SOA_RP_PF_LS_BYTES + SOA_RP_PF_D_BYTES);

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

    const int blk_row0  = by * SOA_RP_PF_M_OUT;
    const int ntiles_x  = nrows_x / 16;
    const int my_tile   = min(by * 4 + wn, ntiles_x - 1);
    const int ncg_total = nsets * NCG_BLK;

    const u4_act_p2_q * aq_base = act_q + (int64_t) bx * NCG_BLK + wn * NCG_W;
    const u4_act_p2_s * as_base = act_s + (int64_t) bx * NCG_BLK + wn * NCG_W;

    if constexpr (lut_bytes > 0) {
        soa_rp_stage_luts<type>(s_lut, tid, NTHREADS);
    }

    float lb[NT][2];
    if constexpr (has_lora) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int r0 = min(blk_row0 + k * 16 + g + 0, nrows_x - 1);
            const int r1 = min(blk_row0 + k * 16 + g + 8, nrows_x - 1);
            lb[k][0] = lora_scale * lora_b[r0];
            lb[k][1] = lora_scale * lora_b[r1];
        }
    }

    float sum[NT][NCG_W][4];
#pragma unroll
    for (int k = 0; k < NT; ++k)
#pragma unroll
        for (int c = 0; c < NCG_W; ++c)
            sum[k][c][0] = sum[k][c][1] = sum[k][c][2] = sum[k][c][3] = 0.0f;

    const char * my_tile_base = x + (int64_t) my_tile * nu * tile_bytes;

    for (int u = 0; u < nu; ++u) {
        soa_rp_decode_tile_to_sA<type>(
            my_tile_base + (int64_t) u * tile_bytes,
            sA_qs + wn * 16 * SOA_RP_PF_STRIDE_QS,
            sA_ls + wn * 16 * 8,
            sA_d  + wn * 16,
            s_lut);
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

            const int s0 = 2 * j;
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                tile<16, 8, int> A;
                load_ldmatrix(A, sA_qs + (k * 16) * SOA_RP_PF_STRIDE_QS + s0 * 8, SOA_RP_PF_STRIDE_QS);
                if constexpr (!has_ls) {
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

            const int s1 = 2 * j + 1;
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                tile<16, 8, int> A;
                load_ldmatrix(A, sA_qs + (k * 16) * SOA_RP_PF_STRIDE_QS + s1 * 8, SOA_RP_PF_STRIDE_QS);
                if constexpr (!has_ls) {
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

        float d_row[NT][2];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            d_row[k][0] = sA_d[k * 16 + g + 0];
            d_row[k][1] = sA_d[k * 16 + g + 8];
        }
#pragma unroll
        for (int c = 0; c < NCG_W; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            float2 la = make_float2(0.0f, 0.0f);
            if constexpr (has_lora) {
                la = __ldg(&as_u[c].la[t]);
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                sum[k][c][0] = fmaf(d_row[k][0] * su.x, (float) acc[k][c][0], sum[k][c][0]);
                sum[k][c][1] = fmaf(d_row[k][0] * su.y, (float) acc[k][c][1], sum[k][c][1]);
                sum[k][c][2] = fmaf(d_row[k][1] * su.x, (float) acc[k][c][2], sum[k][c][2]);
                sum[k][c][3] = fmaf(d_row[k][1] * su.y, (float) acc[k][c][3], sum[k][c][3]);
                if constexpr (has_lora) {
                    sum[k][c][0] = fmaf(lb[k][0], la.x, sum[k][c][0]);
                    sum[k][c][1] = fmaf(lb[k][0], la.y, sum[k][c][1]);
                    sum[k][c][2] = fmaf(lb[k][1], la.x, sum[k][c][2]);
                    sum[k][c][3] = fmaf(lb[k][1], la.y, sum[k][c][3]);
                }
            }
        }
        __syncthreads();
    }

    constexpr int STRIDE_R  = SOA_RP_PF_M_OUT + 4;
    constexpr int PASSES    = 2;
    constexpr int PASS_COLS = SOA_RP_PF_N_OUT / PASSES;
    float * const sOut = (float *) smem_raw;

    const int blk_col0  = bx * SOA_RP_PF_N_OUT;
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
        constexpr int VECS_PER_COL = SOA_RP_PF_M_OUT / 4;
        constexpr int TOTAL_VECS   = PASS_COLS * VECS_PER_COL;
        const bool full_m = (blk_row0 + SOA_RP_PF_M_OUT <= nrows_x);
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
    GGML_UNUSED_VARS(x, act_q, act_s, lora_b, lora_scale, dst, nu, nrows_x, ncol, stride_col_dst, mblks, nsets);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// 5. Fused SwiGLU -> u4_quant_p2 (+ optional Rank-1 LoRA A dot!)
//    Eliminates 19968xN FP32 ffn_swiglu write + read + u4_quantize_p2 + k_lora_r1_dot!
// ============================================================================

static __global__ void __launch_bounds__(256) soa_swiglu_quantize_p2(
        const float * __restrict__ gate, const float * __restrict__ up,
        const int64_t stride_g, const int64_t stride_u,
        const float * __restrict__ lora_a,
        u4_act_p2_q * __restrict__ aq, u4_act_p2_s * __restrict__ as,
        const int nu, const int ncg_total, const int ncol) {
    const int u  = blockIdx.x;
    const int cg = blockIdx.y;
    const int n  = threadIdx.y;
    const int c  = cg * 8 + n;
    float v[8] = {};
    if (c < ncol) {
        const int off = u * 256 + u4_offset(threadIdx.x);
        const float4 g0 = *(const float4 *) (gate + (int64_t) c * stride_g + off);
        const float4 g1 = *(const float4 *) (gate + (int64_t) c * stride_g + off + 32);
        const float4 u0 = *(const float4 *) (up   + (int64_t) c * stride_u + off);
        const float4 u1 = *(const float4 *) (up   + (int64_t) c * stride_u + off + 32);
        auto silu = [](float x) { return x / (1.0f + __expf(-x)); };
        v[0] = silu(g0.x) * u0.x; v[1] = silu(g0.y) * u0.y;
        v[2] = silu(g0.z) * u0.z; v[3] = silu(g0.w) * u0.w;
        v[4] = silu(g1.x) * u1.x; v[5] = silu(g1.y) * u1.y;
        v[6] = silu(g1.z) * u1.z; v[7] = silu(g1.w) * u1.w;
    }
    const int64_t idx = (int64_t) u * ncg_total + cg;
    u4_quant_p2_warp(v, 1.0f, lora_a ? (lora_a + u * 256) : nullptr, aq[idx], as[idx], n, c < ncol);
}

// ============================================================================
// 6. Thread-safe Per-Device Monotonic Layout Registry (evicted on buffer free)
//    Each eligible weight address range transitions monotonically from:
//      UNDECIDED -> PINNED_RAW                     (first raw consumer pins layout until eviction)
//      UNDECIDED -> REPACKING -> REPACKED          (first strict SoA consumer repacks in-place)
//    All state checks and transitions happen atomically under soa_repack_mutex().
// ============================================================================

enum class soa_layout_state : uint8_t {
    PINNED_RAW = 0, // permanently pinned to raw GGUF layout until buffer eviction
    REPACKING  = 1, // in-place repack in flight on another stream; readers must wait
    REPACKED   = 2, // in-place Lane-SOA layout synchronized and visible to all streams
};

struct soa_repack_entry {
    uintptr_t        ptr;
    size_t           nbytes;
    ggml_type        type;
    soa_layout_state state;
};

static std::mutex & soa_repack_mutex() {
    static std::mutex m;
    return m;
}

static std::condition_variable & soa_repack_cv() {
    static std::condition_variable cv;
    return cv;
}

static std::atomic<uint32_t> & soa_repack_repacked_entries() {
    static std::atomic<uint32_t> cnt{0};
    return cnt;
}

static std::atomic<uint32_t> & soa_repack_pinned_entries() {
    static std::atomic<uint32_t> cnt{0};
    return cnt;
}

static std::atomic<uint64_t> & soa_repack_evict_epoch(const int device) {
    static std::atomic<uint64_t> epochs[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return epochs[device];
}

uint64_t ggml_cuda_soa_repack_epoch(const int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    return soa_repack_evict_epoch(device).load(std::memory_order_acquire);
}

static std::unordered_map<int, std::vector<soa_repack_entry>> & soa_repack_table() {
    static std::unordered_map<int, std::vector<soa_repack_entry>> tbl;
    return tbl;
}

static bool soa_repack_enabled() {
    static const bool en = []() {
        const char * e = getenv("SOA_REPACK");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return en;
}

static bool soa_repack_force_any_buf() {
    static const bool en = []() {
        const char * e = getenv("SOA_REPACK_ANY");
        return e && e[0] == '1';
    }();
    return en;
}

static bool soa_repack_ranges_overlap(const uintptr_t lo_a, const uintptr_t hi_a, const uintptr_t lo_b, const uintptr_t hi_b) {
    return lo_a < hi_b && lo_b < hi_a;
}

static bool soa_repack_is_pinned_raw_any(const void * ptr, const size_t nbytes) {
    if (!ptr || nbytes == 0 || soa_repack_pinned_entries().load(std::memory_order_acquire) == 0) {
        return false;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + nbytes;
    std::lock_guard<std::mutex> lk(soa_repack_mutex());
    for (const auto & kv : soa_repack_table()) {
        for (const auto & e : kv.second) {
            if (e.state == soa_layout_state::PINNED_RAW &&
                    soa_repack_ranges_overlap(lo, hi, e.ptr, e.ptr + e.nbytes)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_cuda_soa_repack_is_repacked_range(const int device, const void * ptr, const size_t nbytes) {
    if (!ptr || nbytes == 0 || soa_repack_repacked_entries().load(std::memory_order_acquire) == 0) {
        return false;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + nbytes;
    std::lock_guard<std::mutex> lk(soa_repack_mutex());
    const auto it = soa_repack_table().find(device);
    if (it == soa_repack_table().end()) {
        return false;
    }
    for (const auto & e : it->second) {
        if (e.state != soa_layout_state::PINNED_RAW &&
                soa_repack_ranges_overlap(lo, hi, e.ptr, e.ptr + e.nbytes)) {
            return true;
        }
    }
    return false;
}

static bool soa_repack_lmhead_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("SOA_REPACK_LMHEAD");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return enabled;
}

static bool soa_repack_eligible_static(const ggml_tensor * src0, const int cc) {
    if (!src0 || !src0->data) {
        return false;
    }
    if (!soa_repack_enabled() || !ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return false;
    }
    if (soa_rp_unit_size(src0->type) == 0) {
        return false;
    }
    if (src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[0] < QK_K || src0->ne[1] % 16 != 0 || src0->ne[1] > 524288) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || !ggml_is_contiguous(src0)) {
        return false;
    }
    if (strcmp(src0->name, "token_embd.weight") == 0) {
        return false;
    }
    if (strcmp(src0->name, "output.weight") == 0 && !soa_repack_lmhead_enabled()) {
        return false;
    }
    if (!soa_repack_force_any_buf()) {
        if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                (src0->flags & GGML_TENSOR_FLAG_PARAM)) {
            return false;
        }
    }
    return ((uintptr_t) src0->data % 16) == 0;
}

static bool soa_repack_eligible(const ggml_tensor * src0, const int cc) {
    if (!soa_repack_eligible_static(src0, cc)) {
        return false;
    }
    return !soa_repack_is_pinned_raw_any(src0->data, ggml_nbytes(src0));
}

// Pin [lo, lo + nbytes) to raw GGUF layout under soa_repack_mutex().
// Returns false if any overlapping range is already REPACKING or REPACKED.
static bool soa_repack_pin_raw_locked(const int device, const uintptr_t lo, const size_t nbytes, const ggml_type type) {
    if (lo == 0 || nbytes == 0) {
        return true;
    }
    const uintptr_t hi = lo + nbytes;
    auto & vec = soa_repack_table()[device];
    soa_repack_entry * existing_pin = nullptr;
    for (auto & e : vec) {
        if (!soa_repack_ranges_overlap(lo, hi, e.ptr, e.ptr + e.nbytes)) {
            continue;
        }
        if (e.state != soa_layout_state::PINNED_RAW) {
            return false;
        }
        if (e.ptr <= lo && e.ptr + e.nbytes >= hi) {
            return true;
        }
        existing_pin = &e;
    }
    if (existing_pin != nullptr) {
        const uintptr_t new_lo = std::min(existing_pin->ptr, lo);
        const uintptr_t new_hi = std::max(existing_pin->ptr + existing_pin->nbytes, hi);
        existing_pin->ptr    = new_lo;
        existing_pin->nbytes = (size_t) (new_hi - new_lo);
        return true;
    }
    vec.push_back({ lo, nbytes, type, soa_layout_state::PINNED_RAW });
    soa_repack_pinned_entries().fetch_add(1, std::memory_order_release);
    return true;
}

void ggml_cuda_soa_repack_evict_range(const int device, void * ptr, const size_t size) {
    if (!ptr || size == 0) return;
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + size;
    bool removed_repacked = false;
    {
        std::lock_guard<std::mutex> lk(soa_repack_mutex());
        auto it = soa_repack_table().find(device);
        if (it != soa_repack_table().end()) {
            auto & vec = it->second;
            uint32_t dec_repacked = 0;
            uint32_t dec_pinned   = 0;
            size_t write = 0;
            for (size_t read = 0; read < vec.size(); ++read) {
                const auto & e = vec[read];
                if (soa_repack_ranges_overlap(lo, hi, e.ptr, e.ptr + e.nbytes)) {
                    if (e.state == soa_layout_state::PINNED_RAW) {
                        dec_pinned++;
                    } else {
                        dec_repacked++;
                    }
                } else {
                    if (write != read) {
                        vec[write] = e;
                    }
                    write++;
                }
            }
            vec.resize(write);
            if (dec_repacked > 0) {
                soa_repack_repacked_entries().fetch_sub(dec_repacked, std::memory_order_release);
                removed_repacked = true;
            }
            if (dec_pinned > 0) {
                soa_repack_pinned_entries().fetch_sub(dec_pinned, std::memory_order_release);
            }
            if ((dec_repacked > 0 || dec_pinned > 0) && device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
                soa_repack_evict_epoch(device).fetch_add(1, std::memory_order_release);
            }
        }
    }
    if (removed_repacked) {
        soa_repack_cv().notify_all();
    }
}

// Execute chunked <= 16 MiB in-place repack AFTER the caller has atomically inserted a REPACKING
// entry for src0 and released soa_repack_mutex(). Synchronizes stream and transitions to REPACKED.
static void soa_repack_execute_claimed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, cudaStream_t stream) {
    const uintptr_t p    = (uintptr_t) src0->data;
    const int nu         = (int) (src0->ne[0] / QK_K);
    const int tiles      = (int) (src0->ne[1] / 16);
    const size_t t_bytes = (size_t) nu * soa_rp_tile_bytes(src0->type);
    const size_t nbytes  = (size_t) tiles * t_bytes;
    GGML_ASSERT(t_bytes > 0 && nbytes == ggml_nbytes(src0));

    // Roll back the in-flight entry if an unexpected exception unwinds before commit.
    struct rollback_guard {
        int device;
        uintptr_t ptr;
        bool committed = false;
        ~rollback_guard() {
            if (!committed) {
                {
                    std::lock_guard<std::mutex> lk(soa_repack_mutex());
                    auto it = soa_repack_table().find(device);
                    if (it != soa_repack_table().end()) {
                        auto & vec = it->second;
                        const size_t before = vec.size();
                        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const soa_repack_entry & e) {
                            return e.ptr == ptr && e.state == soa_layout_state::REPACKING;
                        }), vec.end());
                        const size_t removed = before - vec.size();
                        if (removed > 0) {
                            soa_repack_repacked_entries().fetch_sub((uint32_t) removed, std::memory_order_release);
                        }
                    }
                }
                soa_repack_cv().notify_all();
            }
        }
    } guard{ ctx.device, p, false };

    // Chunked <= 16 MiB in-place repack: each 16-row tile slice occupies the exact same contiguous byte range
    // before and after repacking, so even a 717 MiB IQ4_XS output.weight adds 0 MiB peak VRAM!
    const int chunk_tiles = std::max(1, std::min(tiles, (int) ((16 * 1024 * 1024) / std::max<size_t>(1, t_bytes))));

    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), (size_t) chunk_tiles * t_bytes);
    const dim3 block(32, 1, 1);
    for (int t0 = 0; t0 < tiles; t0 += chunk_tiles) {
        const int nt = std::min(chunk_tiles, tiles - t0);
        const char * src_chunk = (const char *) src0->data + (int64_t) t0 * 16 * src0->nb[1];
        char       * dst_chunk = (char *)       src0->data + (size_t)  t0 * t_bytes;
        const dim3 grid(nt, nu, 1);
        switch (src0->type) {
            case GGML_TYPE_IQ3_S:   soa_repack_tile_kernel<GGML_TYPE_IQ3_S>  <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ3_XXS: soa_repack_tile_kernel<GGML_TYPE_IQ3_XXS><<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_Q3_K:    soa_repack_tile_kernel<GGML_TYPE_Q3_K>   <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ4_XS:  soa_repack_tile_kernel<GGML_TYPE_IQ4_XS> <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_Q4_K:    soa_repack_tile_kernel<GGML_TYPE_Q4_K>   <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_Q5_K:    soa_repack_tile_kernel<GGML_TYPE_Q5_K>   <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_Q6_K:    soa_repack_tile_kernel<GGML_TYPE_Q6_K>   <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_Q2_K:    soa_repack_tile_kernel<GGML_TYPE_Q2_K>   <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ2_S:   soa_repack_tile_kernel<GGML_TYPE_IQ2_S>  <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ2_XS:  soa_repack_tile_kernel<GGML_TYPE_IQ2_XS> <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ2_XXS: soa_repack_tile_kernel<GGML_TYPE_IQ2_XXS><<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ1_S:   soa_repack_tile_kernel<GGML_TYPE_IQ1_S>  <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            case GGML_TYPE_IQ1_M:   soa_repack_tile_kernel<GGML_TYPE_IQ1_M>  <<<grid, block, 0, stream>>>(src_chunk, scratch.get(), nu, (int64_t) src0->nb[1]); break;
            default: GGML_ABORT("unsupported type for soa_repack_ensure");
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_chunk, scratch.get(), (size_t) nt * t_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(soa_repack_mutex());
        auto & vec = soa_repack_table()[ctx.device];
        for (auto & e : vec) {
            if (e.ptr == p && e.state == soa_layout_state::REPACKING) {
                e.state = soa_layout_state::REPACKED;
                break;
            }
        }
        guard.committed = true;
    }
    soa_repack_cv().notify_all();
}

// Atomically ensure src0 is in REPACKED state unless already PINNED_RAW.
// Returns true if src0 is REPACKED and ready for SoA kernels; false if PINNED_RAW.
static bool soa_repack_try_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, cudaStream_t stream) {
    if (src0->type == GGML_TYPE_Q8_0) {
        return true;
    }
    const uintptr_t p    = (uintptr_t) src0->data;
    const size_t nbytes  = ggml_nbytes(src0);
    const uintptr_t hi   = p + nbytes;

    {
        std::unique_lock<std::mutex> lk(soa_repack_mutex());
        auto & vec = soa_repack_table()[ctx.device];
        for (;;) {
            const soa_repack_entry * exact = nullptr;
            bool pinned_raw = false;
            for (const auto & e : vec) {
                if (!soa_repack_ranges_overlap(p, hi, e.ptr, e.ptr + e.nbytes)) {
                    continue;
                }
                if (e.state == soa_layout_state::PINNED_RAW) {
                    pinned_raw = true;
                    break;
                }
                if (e.ptr == p && e.nbytes == nbytes && e.type == src0->type) {
                    exact = &e;
                    break;
                }
                GGML_ABORT("soa_repack: partial overlap with active repacked tensor");
            }
            if (pinned_raw) {
                return false;
            }
            if (exact != nullptr) {
                if (exact->state == soa_layout_state::REPACKED) {
                    return true;
                }
                soa_repack_cv().wait(lk);
                continue;
            }
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
            GGML_ASSERT(cap == cudaStreamCaptureStatusNone);
            vec.push_back({ p, nbytes, src0->type, soa_layout_state::REPACKING });
            soa_repack_repacked_entries().fetch_add(1, std::memory_order_release);
            break;
        }
    }

    soa_repack_execute_claimed(ctx, src0, stream);
    return true;
}

static void soa_repack_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, cudaStream_t stream) {
    const bool ok = soa_repack_try_ensure(ctx, src0, stream);
    GGML_ASSERT(ok);
}

// ============================================================================
// 6b. Zero-Repack Q8_0 p2 Split-K Decode (ne01 <= 512, N <= 32)
//     Allows Attention norm + attn_q + attn_k(Q8_0) + attn_v(Q8_0) + attn_gate
//     to fuse into a single smallops_norm_add_norm_p2 pass (0 extra quantizes!).
// ============================================================================

template <int ncg>
__launch_bounds__(64, 6)
static __global__ void soa_q8_0_p2_splitk(
        const char        * __restrict__ x,
        const int64_t                    stride_row_x,
        const u4_act_p2_q * __restrict__ act_q,
        const u4_act_p2_s * __restrict__ act_s,
        float             * __restrict__ dst_or_partial,
        const int nu, const int nrows_x, const int ncols_dst, const int stride_col_dst,
        const int split_k) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int nw = 2;
    const int lane     = threadIdx.x;
    const int iw       = threadIdx.y; // 0..1
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int tile_row = blockIdx.x;
    const int k_part   = blockIdx.y;
    const int wk       = k_part * nw + iw;
    const int w_step   = split_k * nw;

    const char * r0_base = x + (int64_t) (tile_row * SOA_RP_NROWS + g + 0) * stride_row_x;
    const char * r1_base = x + (int64_t) (tile_row * SOA_RP_NROWS + g + 8) * stride_row_x;

    float sum[ncg][4] = {{0.0f}};
    for (int iu = wk; iu < nu; iu += w_step) {
        const block_q8_0 * b0 = (const block_q8_0 *) r0_base + iu * 8;
        const block_q8_0 * b1 = (const block_q8_0 *) r1_base + iu * 8;
        const u4_act_p2_q * aq_u = act_q + (int64_t) iu * ncg;
        const u4_act_p2_s * as_u = act_s + (int64_t) iu * ncg;

        float u_acc[ncg][4] = {{0.0f}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const block_q8_0 * b0_0 = b0 + (2 * j + 0);
            const block_q8_0 * b1_0 = b1 + (2 * j + 0);
            const block_q8_0 * b0_1 = b0 + (2 * j + 1);
            const block_q8_0 * b1_1 = b1 + (2 * j + 1);

            const uint32_t a0_0 = (uint32_t) get_int_b2(b0_0->qs, t);
            const uint32_t a1_0 = (uint32_t) get_int_b2(b1_0->qs, t);
            const uint32_t a2_0 = (uint32_t) get_int_b2(b0_0->qs, 4 + t);
            const uint32_t a3_0 = (uint32_t) get_int_b2(b1_0->qs, 4 + t);
            const float    d0_0 = __half2float(b0_0->d);
            const float    d1_0 = __half2float(b1_0->d);

            const uint32_t a0_1 = (uint32_t) get_int_b2(b0_1->qs, t);
            const uint32_t a1_1 = (uint32_t) get_int_b2(b1_1->qs, t);
            const uint32_t a2_1 = (uint32_t) get_int_b2(b0_1->qs, 4 + t);
            const uint32_t a3_1 = (uint32_t) get_int_b2(b1_1->qs, 4 + t);
            const float    d0_1 = __half2float(b0_1->d);
            const float    d1_1 = __half2float(b1_1->d);

#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const uint4 b2 = __ldg(&aq_u[c].q[j][lane]);
                int q0[4] = {0, 0, 0, 0};
                int q1[4] = {0, 0, 0, 0};
                u4_mma_s8(q0, a0_0, a1_0, a2_0, a3_0, b2.x, b2.y);
                u4_mma_s8(q1, a0_1, a1_1, a2_1, a3_1, b2.z, b2.w);
                u_acc[c][0] = fmaf(d0_0, (float) q0[0], fmaf(d0_1, (float) q1[0], u_acc[c][0]));
                u_acc[c][1] = fmaf(d0_0, (float) q0[1], fmaf(d0_1, (float) q1[1], u_acc[c][1]));
                u_acc[c][2] = fmaf(d1_0, (float) q0[2], fmaf(d1_1, (float) q1[2], u_acc[c][2]));
                u_acc[c][3] = fmaf(d1_0, (float) q0[3], fmaf(d1_1, (float) q1[3], u_acc[c][3]));
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float4 su = __ldg(&as_u[c].s[t]);
            sum[c][0] = fmaf(su.x, u_acc[c][0], sum[c][0]);
            sum[c][1] = fmaf(su.y, u_acc[c][1], sum[c][1]);
            sum[c][2] = fmaf(su.x, u_acc[c][2], sum[c][2]);
            sum[c][3] = fmaf(su.y, u_acc[c][3], sum[c][3]);
        }
    }

    __shared__ float s_red[ncg * 4][WARP_SIZE];
    float * sum_flat = &sum[0][0];
    if (iw == 1) {
#pragma unroll
        for (int i = 0; i < ncg * 4; ++i) {
            s_red[i][lane] = sum_flat[i];
        }
    }
    __syncthreads();
    if (iw == 1) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ncg * 4; ++i) {
        sum_flat[i] += s_red[i][lane];
    }

    const int row0 = tile_row * SOA_RP_NROWS;
    if (split_k == 1) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + tile<16, 8, int>::get_i(l);
                const int j = c * SOA_RP_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols_dst) {
                    dst_or_partial[(int64_t) j * stride_col_dst + i] = sum[c][l];
                }
            }
        }
    } else {
        float * p_base = dst_or_partial + (int64_t) k_part * ncols_dst * nrows_x;
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + tile<16, 8, int>::get_i(l);
                const int j = c * SOA_RP_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols_dst) {
                    p_base[(int64_t) j * nrows_x + i] = sum[c][l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, stride_row_x, act_q, act_s, dst_or_partial, nu, nrows_x, ncols_dst, stride_col_dst, split_k);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) soa_q8_0_p2_reduce(
        const float * __restrict__ partial,
        float       * __restrict__ dst,
        const int nrows_x, const int ncols_dst, const int stride_col_dst, const int split_k) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = nrows_x * ncols_dst;
    if (idx >= total) return;
    const int i = idx % nrows_x;
    const int j = idx / nrows_x;
    float acc = 0.0f;
    const int64_t plane = (int64_t) ncols_dst * nrows_x;
    for (int k = 0; k < split_k; ++k) {
        acc += partial[(int64_t) k * plane + idx];
    }
    dst[(int64_t) j * stride_col_dst + i] = acc;
}

static void launch_soa_q8_0_p2_decode(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        float * dst_ptr, const int ncols_dst, const int stride_col_dst, const int ncg, cudaStream_t stream) {
    const int nu      = (int) (src0->ne[0] / QK_K);
    const int nrows_x = (int) src0->ne[1];
    const int ntiles  = nrows_x / SOA_RP_NROWS;
    const int nsm     = std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const int split_k = std::min(nu, std::max(1, nsm / std::max(1, ntiles)));
    const char * x    = (const char *) src0->data;
    const int64_t sx  = (int64_t) src0->nb[1];

    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    float * out_ptr = dst_ptr;
    if (split_k > 1) {
        partial.alloc((size_t) split_k * ncols_dst * nrows_x);
        out_ptr = partial.get();
    }
    const dim3 grid(ntiles, split_k, 1);
    const dim3 block(WARP_SIZE, 2, 1);
    switch (ncg) {
        case 1: soa_q8_0_p2_splitk<1><<<grid, block, 0, stream>>>(x, sx, act_q, act_s, out_ptr, nu, nrows_x, ncols_dst, stride_col_dst, split_k); break;
        case 2: soa_q8_0_p2_splitk<2><<<grid, block, 0, stream>>>(x, sx, act_q, act_s, out_ptr, nu, nrows_x, ncols_dst, stride_col_dst, split_k); break;
        case 3: soa_q8_0_p2_splitk<3><<<grid, block, 0, stream>>>(x, sx, act_q, act_s, out_ptr, nu, nrows_x, ncols_dst, stride_col_dst, split_k); break;
        case 4: soa_q8_0_p2_splitk<4><<<grid, block, 0, stream>>>(x, sx, act_q, act_s, out_ptr, nu, nrows_x, ncols_dst, stride_col_dst, split_k); break;
        default: GGML_ABORT("unsupported ncg for soa_q8_0_p2");
    }
    if (split_k > 1) {
        const int total = nrows_x * ncols_dst;
        soa_q8_0_p2_reduce<<<(total + 255) / 256, 256, 0, stream>>>(partial.get(), dst_ptr, nrows_x, ncols_dst, stride_col_dst, split_k);
    }
}

void ggml_cuda_soa_repack_ensure_tensor(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    soa_repack_ensure(ctx, src0, ctx.stream());
}

// ============================================================================
// 6c. Zero-SMEM Lane-SOA Partial LM-Head Kernel (DFlash-2 Shortlist: IQ4_XS / Q4_K)
//     4 warps x 16 rows = 64 rows per block (= DFLASH2_GROUP_P).
//     Reads only active units via ld.global.cs with 2-stage register pipelining.
// ============================================================================

struct soa_rp_part_units {
    int     n_units;
    uint8_t u[32];
};

template <ggml_type type, int ncg>
__launch_bounds__(4 * WARP_SIZE, ncg <= 3 ? 3 : 2)
static __global__ void soa_repack_part_kernel(
        const char        * __restrict__ x,
        const u4_act_p2_q * __restrict__ act_q,
        const u4_act_p2_s * __restrict__ act_s,
        float             * __restrict__ dst,
        const d2_row      * __restrict__ rows,
        const float       * __restrict__ coef,
        d2_max            * __restrict__ maxima,
        const __grid_constant__ soa_rp_part_units pu,
        const int nu, const int nrows_x, const int ncols_dst, const int ncg_total) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int nwarps     = 4;
    constexpr int tile_bytes = soa_rp_tile_bytes(type);
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int ntiles   = nrows_x / SOA_RP_NROWS;
    const int tile_row = blockIdx.x * nwarps + wid;
    const int cg0      = blockIdx.y * ncg;
    const bool active  = tile_row < ntiles;
    const int safe_row = active ? tile_row : (ntiles - 1);
    const char * tile_base = x + (int64_t) safe_row * nu * tile_bytes;

    float sum[ncg][4] = {{0.0f}};
    if (active && pu.n_units > 0) {
        soa_rp_tile_regs<type> cur = soa_rp_load_tile<type>(tile_base + (int64_t) pu.u[0] * tile_bytes);
        for (int idx = 0; idx < pu.n_units; ++idx) {
            soa_rp_tile_regs<type> nxt;
            if (idx + 1 < pu.n_units) {
                nxt = soa_rp_load_tile<type>(tile_base + (int64_t) pu.u[idx + 1] * tile_bytes);
            }
            const int iu = pu.u[idx];
            soa_rp_vec_dot_p2<type, ncg, false>(
                cur,
                act_q + (int64_t) iu * ncg_total + cg0,
                act_s + (int64_t) iu * ncg_total + cg0,
                nullptr, 0.0f, 0.0f, sum);
            if (idx + 1 < pu.n_units) {
                cur = nxt;
            }
        }
    }

    const int row0 = tile_row * SOA_RP_NROWS;
    const int i0   = row0 + g;
    const int i1   = row0 + g + 8;
    const d2_row r0 = rows[min(i0, nrows_x - 1)];
    const d2_row r1 = rows[min(i1, nrows_x - 1)];

    d2_max wmax[ncg][2];
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = (cg0 + c) * SOA_RP_NCOLS + 2 * t + p;
            float cf[6] = {};
            if (col < ncols_dst) {
                *(float4 *) cf       = *(const float4 *) (coef + col * 8);
                *(float2 *) (cf + 4) = *(const float2 *) (coef + col * 8 + 4);
            }
            const float v0 = sum[c][0 + p] + d2_estimate(r0, cf);
            const float v1 = sum[c][2 + p] + d2_estimate(r1, cf);
            if (col < ncols_dst) {
                if (i0 < nrows_x) { dst[(int64_t) col * nrows_x + i0] = v0; }
                if (i1 < nrows_x) { dst[(int64_t) col * nrows_x + i1] = v1; }
            }
            d2_max m = { -INFINITY, 0x7fffffff };
            if (i0 < nrows_x) { d2_max x0 = { v0, i0 }; if (d2_greater(x0, m)) m = x0; }
            if (i1 < nrows_x) { d2_max x1 = { v1, i1 }; if (d2_greater(x1, m)) m = x1; }
#pragma unroll
            for (int o = 4; o < 32; o *= 2) {
                const d2_max xm = { __shfl_xor_sync(0xFFFFFFFF, m.v, o), __shfl_xor_sync(0xFFFFFFFF, m.id, o) };
                if (d2_greater(xm, m)) { m = xm; }
            }
            wmax[c][p] = m;
        }
    }

    __shared__ d2_max s_max[nwarps * ncg * 8];
    if (g == 0) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            s_max[wid * (ncg * 8) + c * 8 + 2 * t + 0] = wmax[c][0];
            s_max[wid * (ncg * 8) + c * 8 + 2 * t + 1] = wmax[c][1];
        }
    }
    __syncthreads();
    if (wid == 0 && g == 0) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = (cg0 + c) * SOA_RP_NCOLS + 2 * t + p;
                if (col < ncols_dst) {
                    const int slot = c * 8 + 2 * t + p;
                    d2_max best = s_max[slot];
#pragma unroll
                    for (int w = 1; w < nwarps; ++w) {
                        const d2_max cand = s_max[w * (ncg * 8) + slot];
                        if (d2_greater(cand, best)) { best = cand; }
                    }
                    maxima[(int64_t) col * gridDim.x + blockIdx.x] = best;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, act_q, act_s, dst, rows, coef, maxima, pu, nu, nrows_x, ncols_dst, ncg_total);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type>
static void launch_soa_repack_part_t(
        const char * x, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        float * dst, const d2_row * rows, const float * coef, d2_max * maxima,
        const soa_rp_part_units & pu, const int nu, const int nrows_x, const int ncols,
        const int ncg_total, const int n_groups, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, 4, 1);
    if (ncg_total == 1) {
        soa_repack_part_kernel<type, 1><<<dim3(n_groups, 1, 1), block, 0, stream>>>(
            x, act_q, act_s, dst, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total);
    } else if (ncg_total == 2) {
        soa_repack_part_kernel<type, 2><<<dim3(n_groups, 1, 1), block, 0, stream>>>(
            x, act_q, act_s, dst, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total);
    } else if (ncg_total == 3) {
        soa_repack_part_kernel<type, 3><<<dim3(n_groups, 1, 1), block, 0, stream>>>(
            x, act_q, act_s, dst, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total);
    } else {
        const int n_slices = (ncg_total + 3) / 4;
        soa_repack_part_kernel<type, 4><<<dim3(n_groups, n_slices, 1), block, 0, stream>>>(
            x, act_q, act_s, dst, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total);
    }
}

void ggml_cuda_soa_repack_mul_mat_part(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const uint32_t units,
        const d2_row * rows, const float * coef, d2_max * maxima) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT((src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_K) && dst->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[1] <= 64);

    cudaStream_t stream = ctx.stream();
    soa_repack_ensure(ctx, src0, stream);

    const int nu        = (int) (src0->ne[0] / QK_K);
    const int ncols     = (int) src1->ne[1];
    const int nrows_x   = (int) src0->ne[1];
    const int ncg_total = (ncols + SOA_RP_NCOLS - 1) / SOA_RP_NCOLS;

    soa_rp_part_units pu = {};
    for (int u = 0; u < nu; ++u) {
        if ((units >> u) & 1u) {
            pu.u[pu.n_units++] = (uint8_t) u;
        }
    }

    ggml_cuda_pool_alloc<u4_act_p2_q> act_q(ctx.pool(), (size_t) nu * ncg_total);
    ggml_cuda_pool_alloc<u4_act_p2_s> act_s(ctx.pool(), (size_t) nu * ncg_total);
    u4_quantize_p2<<<dim3(nu, ncg_total), dim3(32, 8), 0, stream>>>(
        (const float *) src1->data, (int64_t) (src1->nb[1] / sizeof(float)), nullptr,
        act_q.get(), act_s.get(), nu, ncg_total, ncols);

    const int n_groups = (nrows_x + 63) / 64;
    if (src0->type == GGML_TYPE_IQ4_XS) {
        launch_soa_repack_part_t<GGML_TYPE_IQ4_XS>(
            (const char *) src0->data, act_q.get(), act_s.get(), (float *) dst->data, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total, n_groups, stream);
    } else {
        launch_soa_repack_part_t<GGML_TYPE_Q4_K>(
            (const char *) src0->data, act_q.get(), act_s.get(), (float *) dst->data, rows, coef, maxima, pu, nu, nrows_x, ncols, ncg_total, n_groups, stream);
    }
}

// ============================================================================
// 7. Launchers & Public Entry Points
// ============================================================================

template <ggml_type type, int nw, int nv, bool has_lora, ggml_type type_dst>
static void launch_soa_repack_decode_cfg(
        const soa_rp_mats & mats, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale,
        const int nu, const int ncols_dst, const int ncg, cudaStream_t stream) {
    const int lut_b  = soa_rp_lut_bytes(type);
    const int red_b  = nv * (nw - 1) * ncg * 4 * WARP_SIZE * (int) sizeof(float);
    const int smem   = lut_b > red_b ? lut_b : red_b;
    const int ntiles = mats.tile_end[mats.n - 1];
    const dim3 grid((ntiles + nv - 1) / nv, 1, 1);
    const dim3 block(WARP_SIZE, nw * nv, 1);
    switch (ncg) {
        case 1: soa_repack_mul_mat_few<type, 1, nw, nv, has_lora, type_dst><<<grid, block, smem, stream>>>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst); break;
        case 2: soa_repack_mul_mat_few<type, 2, nw, nv, has_lora, type_dst><<<grid, block, smem, stream>>>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst); break;
        case 3: soa_repack_mul_mat_few<type, 3, nw, nv, has_lora, type_dst><<<grid, block, smem, stream>>>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst); break;
        case 4: soa_repack_mul_mat_few<type, 4, nw, nv, has_lora, type_dst><<<grid, block, smem, stream>>>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst); break;
        default: GGML_ABORT("unsupported ncg for soa_repack");
    }
}

template <ggml_type type, bool has_lora>
static void launch_soa_repack_decode_t(
        const soa_rp_mats & mats, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale,
        const ggml_type type_dst, const int nu, const int ncols_dst, const int ncg, cudaStream_t stream) {
    const int total_rows = mats.tile_end[mats.n - 1] * SOA_RP_NROWS;
    const bool use_2x2   = (total_rows >= 12288) || (total_rows >= 4096 && nu >= 48);
    const bool use_2x1   = !use_2x2 && (total_rows >= 4096);
    if constexpr (has_lora) {
        GGML_ASSERT(type_dst == GGML_TYPE_F32);
        if (use_2x2) {
            launch_soa_repack_decode_cfg<type, 2, 2, true, GGML_TYPE_F32>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst, ncg, stream);
        } else if (use_2x1) {
            launch_soa_repack_decode_cfg<type, 2, 1, true, GGML_TYPE_F32>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst, ncg, stream);
        } else {
            launch_soa_repack_decode_cfg<type, 4, 1, true, GGML_TYPE_F32>(mats, act_q, act_s, lora_b, lora_scale, nu, ncols_dst, ncg, stream);
        }
    } else if (type_dst == GGML_TYPE_F32) {
        if (total_rows >= 65536) {
            launch_soa_repack_decode_cfg<type, 1, 4, false, GGML_TYPE_F32>(mats, act_q, act_s, nullptr, 0.0f, nu, ncols_dst, ncg, stream);
        } else if (use_2x2) {
            launch_soa_repack_decode_cfg<type, 2, 2, false, GGML_TYPE_F32>(mats, act_q, act_s, nullptr, 0.0f, nu, ncols_dst, ncg, stream);
        } else if (use_2x1) {
            launch_soa_repack_decode_cfg<type, 2, 1, false, GGML_TYPE_F32>(mats, act_q, act_s, nullptr, 0.0f, nu, ncols_dst, ncg, stream);
        } else {
            launch_soa_repack_decode_cfg<type, 4, 1, false, GGML_TYPE_F32>(mats, act_q, act_s, nullptr, 0.0f, nu, ncols_dst, ncg, stream);
        }
    } else {
        launch_soa_repack_decode_cfg<type, 4, 1, false, GGML_TYPE_BF16>(mats, act_q, act_s, nullptr, 0.0f, nu, ncols_dst, ncg, stream);
    }
}

static void launch_soa_repack_decode_mats(
        const ggml_type src0_type, const soa_rp_mats & mats,
        const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale,
        const ggml_type type_dst, const int nu, const int ncols_dst, const int ncg, cudaStream_t stream) {
    if (lora_b != nullptr) {
        switch (src0_type) {
            case GGML_TYPE_IQ3_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ3_S,   true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ3_XXS: launch_soa_repack_decode_t<GGML_TYPE_IQ3_XXS, true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q3_K:    launch_soa_repack_decode_t<GGML_TYPE_Q3_K,    true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ4_XS:  launch_soa_repack_decode_t<GGML_TYPE_IQ4_XS,  true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q4_K:    launch_soa_repack_decode_t<GGML_TYPE_Q4_K,    true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q5_K:    launch_soa_repack_decode_t<GGML_TYPE_Q5_K,    true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q6_K:    launch_soa_repack_decode_t<GGML_TYPE_Q6_K,    true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q2_K:    launch_soa_repack_decode_t<GGML_TYPE_Q2_K,    true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ2_S,   true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_XS:  launch_soa_repack_decode_t<GGML_TYPE_IQ2_XS,  true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_XXS: launch_soa_repack_decode_t<GGML_TYPE_IQ2_XXS, true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ1_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ1_S,   true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ1_M:   launch_soa_repack_decode_t<GGML_TYPE_IQ1_M,   true>(mats, act_q, act_s, lora_b, lora_scale, type_dst, nu, ncols_dst, ncg, stream); break;
            default: GGML_ABORT("unsupported type for soa_repack decode+lora");
        }
    } else {
        switch (src0_type) {
            case GGML_TYPE_IQ3_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ3_S,   false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ3_XXS: launch_soa_repack_decode_t<GGML_TYPE_IQ3_XXS, false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q3_K:    launch_soa_repack_decode_t<GGML_TYPE_Q3_K,    false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ4_XS:  launch_soa_repack_decode_t<GGML_TYPE_IQ4_XS,  false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q4_K:    launch_soa_repack_decode_t<GGML_TYPE_Q4_K,    false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q5_K:    launch_soa_repack_decode_t<GGML_TYPE_Q5_K,    false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q6_K:    launch_soa_repack_decode_t<GGML_TYPE_Q6_K,    false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_Q2_K:    launch_soa_repack_decode_t<GGML_TYPE_Q2_K,    false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ2_S,   false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_XS:  launch_soa_repack_decode_t<GGML_TYPE_IQ2_XS,  false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ2_XXS: launch_soa_repack_decode_t<GGML_TYPE_IQ2_XXS, false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ1_S:   launch_soa_repack_decode_t<GGML_TYPE_IQ1_S,   false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            case GGML_TYPE_IQ1_M:   launch_soa_repack_decode_t<GGML_TYPE_IQ1_M,   false>(mats, act_q, act_s, nullptr, 0.0f, type_dst, nu, ncols_dst, ncg, stream); break;
            default: GGML_ABORT("unsupported type for soa_repack decode");
        }
    }
}

static void launch_soa_repack_decode_batch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * const * src0s,
        ggml_tensor * const * dsts,
        char * const * dst_ptrs,
        const int n_mats,
        const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale,
        const int ncol, const int ncg, cudaStream_t stream) {
    GGML_ASSERT(n_mats >= 1 && n_mats <= SOA_RP_MAX_BATCH);
    bool done[SOA_RP_MAX_BATCH] = {};
    for (int k = 0; k < n_mats; ++k) {
        if (done[k]) {
            continue;
        }
        const ggml_tensor * w = src0s[k];
        ggml_tensor       * d = dsts[k];
        const float * lb_k    = (k == 0) ? lora_b : nullptr;
        const int d_str       = (int) (d->nb[1] / d->nb[0]);
        if (w->type == GGML_TYPE_Q8_0) {
            GGML_ASSERT(lb_k == nullptr && d->type == GGML_TYPE_F32);
            launch_soa_q8_0_p2_decode(ctx, w, act_q, act_s, (float *) dst_ptrs[k], ncol, d_str, ncg, stream);
            done[k] = true;
            continue;
        }
        soa_rp_mats mats = {};
        const int nu     = (int) (w->ne[0] / QK_K);
        int acc_tiles    = 0;
        if (lb_k != nullptr) {
            mats.x[0]          = (const char *) w->data;
            mats.dst[0]        = dst_ptrs[k];
            mats.tile_end[0]   = (int) (w->ne[1] / SOA_RP_NROWS);
            mats.stride_dst[0] = d_str;
            mats.n             = 1;
            done[k]            = true;
            launch_soa_repack_decode_mats(w->type, mats, act_q, act_s, lb_k, lora_scale, d->type, nu, ncol, ncg, stream);
            continue;
        }
        for (int j = k; j < n_mats && mats.n < SOA_RP_MAX_BATCH; ++j) {
            if (done[j] || (j == 0 && lora_b != nullptr)) {
                continue;
            }
            const ggml_tensor * wj = src0s[j];
            ggml_tensor       * dj = dsts[j];
            if (wj->type != w->type || dj->type != d->type || wj->ne[0] != w->ne[0]) {
                continue;
            }
            acc_tiles += (int) (wj->ne[1] / SOA_RP_NROWS);
            mats.x[mats.n]          = (const char *) wj->data;
            mats.dst[mats.n]        = dst_ptrs[j];
            mats.tile_end[mats.n]   = acc_tiles;
            mats.stride_dst[mats.n] = (int) (dj->nb[1] / dj->nb[0]);
            mats.n++;
            done[j] = true;
        }
        launch_soa_repack_decode_mats(w->type, mats, act_q, act_s, nullptr, 0.0f, d->type, nu, ncol, ncg, stream);
    }
}

template <ggml_type type, bool has_lora>
static void launch_soa_repack_prefill_t(
        const char * x, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale, float * dst,
        const int nu, const int nrows_x, const int ncol, const int64_t stride_col_dst,
        const int nsets, cudaStream_t stream) {
    constexpr int smem = SOA_RP_PF_QS_BYTES + SOA_RP_PF_LS_BYTES + SOA_RP_PF_D_BYTES + soa_rp_lut_bytes(type);
    static const bool configured = []() {
        CUDA_SET_SHARED_MEMORY_LIMIT((soa_repack_mul_mat_prefill<type, has_lora>), smem);
        return true;
    }();
    GGML_UNUSED(configured);
    const int mblks = (nrows_x + SOA_RP_PF_M_OUT - 1) / SOA_RP_PF_M_OUT;
    const dim3 grid(nsets, mblks, 1);
    const dim3 block(32, 4, 1);
    soa_repack_mul_mat_prefill<type, has_lora><<<grid, block, smem, stream>>>(
        x, act_q, act_s, lora_b, lora_scale, dst, nu, nrows_x, ncol, stride_col_dst, mblks, nsets);
}

static void launch_soa_repack_prefill_p2(
        const ggml_tensor * src0, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s,
        const float * lora_b, const float lora_scale, float * dst_ptr,
        const int ncol, const int64_t stride_col_dst, const int nsets, cudaStream_t stream) {
    const int nu      = (int) (src0->ne[0] / QK_K);
    const int nrows_x = (int) src0->ne[1];
    const char * x    = (const char *) src0->data;
    if (lora_b != nullptr) {
        switch (src0->type) {
            case GGML_TYPE_IQ3_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ3_S,   true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ3_XXS: launch_soa_repack_prefill_t<GGML_TYPE_IQ3_XXS, true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q3_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q3_K,    true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ4_XS:  launch_soa_repack_prefill_t<GGML_TYPE_IQ4_XS,  true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q4_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q4_K,    true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q5_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q5_K,    true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q6_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q6_K,    true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q2_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q2_K,    true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ2_S,   true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_XS:  launch_soa_repack_prefill_t<GGML_TYPE_IQ2_XS,  true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_XXS: launch_soa_repack_prefill_t<GGML_TYPE_IQ2_XXS, true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ1_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ1_S,   true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ1_M:   launch_soa_repack_prefill_t<GGML_TYPE_IQ1_M,   true>(x, act_q, act_s, lora_b, lora_scale, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            default: GGML_ABORT("unsupported type for soa_repack prefill+lora");
        }
    } else {
        switch (src0->type) {
            case GGML_TYPE_IQ3_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ3_S,   false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ3_XXS: launch_soa_repack_prefill_t<GGML_TYPE_IQ3_XXS, false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q3_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q3_K,    false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ4_XS:  launch_soa_repack_prefill_t<GGML_TYPE_IQ4_XS,  false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q4_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q4_K,    false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q5_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q5_K,    false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q6_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q6_K,    false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_Q2_K:    launch_soa_repack_prefill_t<GGML_TYPE_Q2_K,    false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ2_S,   false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_XS:  launch_soa_repack_prefill_t<GGML_TYPE_IQ2_XS,  false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ2_XXS: launch_soa_repack_prefill_t<GGML_TYPE_IQ2_XXS, false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ1_S:   launch_soa_repack_prefill_t<GGML_TYPE_IQ1_S,   false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            case GGML_TYPE_IQ1_M:   launch_soa_repack_prefill_t<GGML_TYPE_IQ1_M,   false>(x, act_q, act_s, nullptr, 0.0f, dst_ptr, nu, nrows_x, ncol, stride_col_dst, nsets, stream); break;
            default: GGML_ABORT("unsupported type for soa_repack prefill");
        }
    }
}

int ggml_cuda_soa_repack_p2_ncg_total(const int ncol) {
    if (ncol <= SOA_RP_MAX_NCG * SOA_RP_NCOLS) {
        return (ncol + SOA_RP_NCOLS - 1) / SOA_RP_NCOLS;
    }
    const int nsets = (ncol + SOA_RP_PF_N_OUT - 1) / SOA_RP_PF_N_OUT;
    return nsets * (SOA_RP_PF_N_OUT / 8);
}

bool ggml_cuda_soa_repack_is_active(const ggml_tensor * src0, const int cc) {
    return src0 != nullptr && soa_repack_eligible(src0, cc);
}

static bool soa_q8_0_p2_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!soa_repack_enabled() || !ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[0] < QK_K || src0->ne[1] % 16 != 0 || src0->ne[1] > 512) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q8_0) || !ggml_is_contiguous(src0)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > SOA_RP_MAX_NCG * SOA_RP_NCOLS) {
        return false;
    }
    return ggml_cuda_is_aligned(src1, 16) && ggml_cuda_is_aligned(dst, 16);
}

static bool soa_repack_tensor_elem_aligned(const ggml_tensor * t) {
    const size_t ts = ggml_type_size(t->type);
    return ts > 0 &&
           t->nb[0] == ts &&
           ((uintptr_t) t->data % ts) == 0 &&
           (t->nb[1] % ts) == 0 &&
           (t->nb[2] % ts) == 0 &&
           (t->nb[3] % ts) == 0;
}

static bool soa_repack_can_execute_repacked(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return false;
    }
    if (!src0 || !src1 || !dst || src1->ne[1] < 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16 && dst->type != GGML_TYPE_F16) {
        return false;
    }
    return soa_repack_tensor_elem_aligned(src1) && soa_repack_tensor_elem_aligned(dst);
}

static bool soa_repack_strict_operands_ok(const ggml_tensor * src1, const ggml_tensor * dst) {
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if (src1->ne[1] < 1) {
        return false;
    }
    return ggml_cuda_is_aligned(src1, 16) && ggml_cuda_is_aligned(dst, 16);
}

bool ggml_cuda_should_use_soa_repack(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return soa_repack_eligible(src0, cc) && soa_repack_strict_operands_ok(src1, dst);
}

bool ggml_cuda_soa_repack_prequant_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return ggml_cuda_should_use_soa_repack(src0, src1, dst, cc) || soa_q8_0_p2_supported(src0, src1, dst, cc);
}

// Atomically resolve and stabilize the physical layout of src0 for a MUL_MAT node under a single lock:
// - If already REPACKING/REPACKED: waits for REPACKED if compatible (returning true so caller runs soa-repack,
//   preserving cross-graph compatibility for unaligned/F16/scaled MUL_MAT), or aborts fail-closed if incompatible.
// - If already PINNED_RAW: returns false (caller uses raw kernel; layout never mutates behind captured graphs).
// - If UNDECIDED:
//     - If strict SoA-eligible: atomically claims REPACKING, executes repack outside lock, transitions to REPACKED, returns true.
//     - Otherwise (unaligned / F16 / scaled / bad_padding_clear / etc.): atomically pins to PINNED_RAW until buffer eviction, returns false.
static bool soa_repack_resolve_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        const int cc,
        const bool bad_padding_clear,
        const bool scale_fold,
        cudaStream_t stream) {
    if (!src0 || !src0->data) {
        return false;
    }
    const ggml_tensor * base = src0;
    while (base->view_src != nullptr) {
        base = base->view_src;
    }
    if (!base->data || soa_rp_unit_size(base->type) == 0) {
        return false;
    }
    const bool base_static_eligible = soa_repack_eligible_static(base, cc);
    if (!base_static_eligible) {
        // Cannot ever be repacked, so no need to pin; still fail closed if somehow overlapping a repacked range.
        GGML_ASSERT(!ggml_cuda_soa_repack_is_repacked_range(ctx.device, src0->data, ggml_nbytes(src0)));
        return false;
    }

    const uintptr_t p_src0   = (uintptr_t) src0->data;
    const size_t    nb_src0  = ggml_nbytes(src0);
    const uintptr_t hi_src0  = p_src0 + nb_src0;
    const uintptr_t p_base   = (uintptr_t) base->data;
    const size_t    nb_base  = ggml_nbytes(base);
    const uintptr_t hi_base  = p_base + nb_base;

    const bool can_strict_repack =
        !bad_padding_clear && !scale_fold &&
        src0 == base &&
        soa_repack_strict_operands_ok(src1, dst);

    const bool can_compat_repacked =
        !bad_padding_clear && !scale_fold &&
        src0 == base &&
        soa_repack_can_execute_repacked(src0, src1, dst, cc);

    bool need_execute_repack = false;
    {
        std::unique_lock<std::mutex> lk(soa_repack_mutex());
        auto & vec = soa_repack_table()[ctx.device];
        for (;;) {
            const soa_repack_entry * repacked_overlap = nullptr;
            bool exact_repacked = false;
            bool pinned_raw     = false;

            for (const auto & e : vec) {
                const bool ov_src0 = soa_repack_ranges_overlap(p_src0, hi_src0, e.ptr, e.ptr + e.nbytes);
                const bool ov_base = soa_repack_ranges_overlap(p_base, hi_base, e.ptr, e.ptr + e.nbytes);
                if (!ov_src0 && !ov_base) {
                    continue;
                }
                if (e.state == soa_layout_state::PINNED_RAW) {
                    pinned_raw = true;
                    continue;
                }
                repacked_overlap = &e;
                if (src0 == base && e.ptr == p_src0 && e.nbytes == nb_src0 && e.type == src0->type) {
                    exact_repacked = true;
                }
                break;
            }

            if (repacked_overlap != nullptr) {
                if (!exact_repacked || !can_compat_repacked) {
                    GGML_ABORT("soa_repack: incompatible MUL_MAT attempted on in-place repacked weight");
                }
                if (repacked_overlap->state == soa_layout_state::REPACKED) {
                    return true;
                }
                // Wait for the in-flight repack + cudaStreamSynchronize on another context to finish.
                soa_repack_cv().wait(lk);
                continue;
            }

            if (pinned_raw) {
                return false;
            }

            // Still UNDECIDED on this device: atomically choose either REPACKING or PINNED_RAW.
            if (can_strict_repack) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
                GGML_ASSERT(cap == cudaStreamCaptureStatusNone);
                vec.push_back({ p_src0, nb_src0, src0->type, soa_layout_state::REPACKING });
                soa_repack_repacked_entries().fetch_add(1, std::memory_order_release);
                need_execute_repack = true;
                break;
            }

            // First consumer chooses raw layout (unaligned / F16 / scaled / VIEW / etc.):
            // pin the underlying weight range to RAW layout until buffer eviction so later aligned
            // graphs or concurrent contexts cannot repack it behind this consumer or its captured CUDA graph.
            const bool pinned_ok = soa_repack_pin_raw_locked(ctx.device, p_base, nb_base, base->type);
            GGML_ASSERT(pinned_ok);
            return false;
        }
    }

    if (need_execute_repack) {
        soa_repack_execute_claimed(ctx, src0, stream);
    }
    return true;
}

void ggml_cuda_soa_repack_gather(ggml_cgraph * cgraph, const int cc) {
    if (!soa_repack_enabled() || !ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return;
    }
    const auto is_gatherable = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && !ggml_is_empty(t) &&
            ggml_get_src_scale(t, 0) == nullptr && ggml_get_op_params_i32(t, 1) == GGML_HINT_NONE &&
            ggml_get_op_params_i32(t, 2) == 0 &&
            ggml_cuda_soa_repack_prequant_supported(t->src[0], t->src[1], t, cc);
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!is_gatherable(mm)) {
            continue;
        }
        const ggml_tensor * x = mm->src[1];
        for (int j = i + 1, n = 1; j < std::min(cgraph->n_nodes, i + 64) && n < SOA_RP_MAX_BATCH; ++j) {
            const ggml_tensor * node = cgraph->nodes[j];
            if (node->view_src != nullptr && (node->view_src == x || node->view_src == x->view_src) &&
                    node->op != GGML_OP_RESHAPE && node->op != GGML_OP_VIEW && node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
                break; // written in place
            }
            if (is_gatherable(node) && node->src[1] == x) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                i++;
                n++;
            }
        }
    }
}

void ggml_cuda_soa_repack_prepare_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!soa_repack_enabled()) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return;
    }
    // Pass 1: Atomically pin any tensor read by non-SoA ops (GET_ROWS, CPY, MUL_MAT_ID, etc.) or accessed via
    // a VIEW / incompatible MUL_MAT so raw reads and repacking are mutually exclusive under a single lock.
    // Fail closed if a raw non-SoA consumer attempts to read a weight that is already REPACKING or REPACKED.
    auto pin_raw_consumer = [&](const ggml_tensor * t) {
        if (!t || !t->data) {
            return;
        }
        const ggml_tensor * base = t;
        while (base->view_src != nullptr) {
            base = base->view_src;
        }
        if (!base->data || soa_rp_unit_size(base->type) == 0) {
            return;
        }
        const uintptr_t lo_t = (uintptr_t) t->data;
        const size_t    nb_t = ggml_nbytes(t);
        const uintptr_t lo_b = (uintptr_t) base->data;
        const size_t    nb_b = ggml_nbytes(base);
        const bool base_eligible = soa_repack_eligible_static(base, cc);
        if (!base_eligible && soa_repack_repacked_entries().load(std::memory_order_acquire) == 0) {
            return;
        }
        std::lock_guard<std::mutex> lk(soa_repack_mutex());
        const auto it = soa_repack_table().find(ctx.device);
        if (it != soa_repack_table().end()) {
            for (const auto & e : it->second) {
                if (e.state != soa_layout_state::PINNED_RAW &&
                        (soa_repack_ranges_overlap(lo_t, lo_t + nb_t, e.ptr, e.ptr + e.nbytes) ||
                         soa_repack_ranges_overlap(lo_b, lo_b + nb_b, e.ptr, e.ptr + e.nbytes))) {
                    GGML_ABORT("soa_repack: raw consumer attempted to read an in-place repacked weight");
                }
            }
        }
        if (base_eligible) {
            const bool ok = soa_repack_pin_raw_locked(ctx.device, lo_b, nb_b, base->type);
            GGML_ASSERT(ok);
        }
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * src0 = node->src[0];
            const ggml_tensor * src1 = node->src[1];
            const bool is_iq4xs_part = src0 && src0->type == GGML_TYPE_IQ4_XS && ggml_get_op_params_i32(node, 2) != 0;
            if (src0 && !ggml_is_empty(node) && !is_iq4xs_part) {
                if (src0->view_src != nullptr || !soa_repack_can_execute_repacked(src0, src1, node, cc)) {
                    pin_raw_consumer(src0);
                }
            }
            // Any non-src0 quantized operand on MUL_MAT is read as raw layout.
            for (int k = 1; k < GGML_MAX_SRC; ++k) {
                if (node->src[k]) {
                    pin_raw_consumer(node->src[k]);
                }
            }
        } else if (node->op == GGML_OP_DFLASH2_LATTICE) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (k != 5 && node->src[k]) {
                    pin_raw_consumer(node->src[k]);
                }
            }
        } else {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (node->src[k]) {
                    pin_raw_consumer(node->src[k]);
                }
            }
        }
    }

    // Pass 2: Atomically settle every MUL_MAT / DFLASH2_LATTICE weight into either REPACKED or PINNED_RAW
    // BEFORE CUDA graph capture starts, using the exact same resolver as ggml_cuda_try_mul_mat_soa_repack.
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && !ggml_is_empty(node) && node->src[0] && node->src[1]) {
            const ggml_tensor * src0 = node->src[0];
            if (src0->type == GGML_TYPE_IQ4_XS && ggml_get_op_params_i32(node, 2) != 0) {
                continue; // partial LM-head handled by GGML_OP_DFLASH2_LATTICE
            }
            const bool bad_padding_clear = src0->buffer &&
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                src0->view_src;
            const bool scale_fold = ggml_get_src_scale(node, 0) != NULL &&
                (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) &&
                ggml_nelements(ggml_get_src_scale(node, 0)) == 1;
            soa_repack_resolve_mul_mat(ctx, src0, node->src[1], node, cc, bad_padding_clear, scale_fold, stream);
        } else if (node->op == GGML_OP_DFLASH2_LATTICE && node->src[5]) {
            const ggml_tensor * w = node->src[5];
            if ((w->type == GGML_TYPE_IQ4_XS || w->type == GGML_TYPE_Q4_K) &&
                    soa_repack_eligible_static(w, cc)) {
                // If already PINNED_RAW, try_ensure returns false and dflash2.cu falls back to raw layout.
                soa_repack_try_ensure(ctx, w, stream);
            } else {
                pin_raw_consumer(w);
            }
        }
    }
}

static void soa_repack_write_f32_to_dst(
        ggml_backend_cuda_context & ctx,
        const float * src_f32,
        ggml_tensor * d,
        char * d_slice,
        const int64_t nrows,
        const int64_t ncols,
        cudaStream_t stream) {
    const size_t row_bytes = (size_t) nrows * d->nb[0];
    if (d->type == GGML_TYPE_F32) {
        if (d->nb[1] == row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(d_slice, src_f32, row_bytes * (size_t) ncols, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(d_slice, d->nb[1], src_f32, row_bytes, row_bytes, (size_t) ncols, cudaMemcpyDeviceToDevice, stream));
        }
    } else if (d->type == GGML_TYPE_BF16) {
        const auto from_f32 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        if (d->nb[1] == row_bytes) {
            from_f32(src_f32, (nv_bfloat16 *) d_slice, nrows * ncols, stream);
        } else {
            ggml_cuda_pool_alloc<nv_bfloat16> tmp(ctx.pool(), (size_t) nrows * (size_t) ncols);
            from_f32(src_f32, tmp.get(), nrows * ncols, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(d_slice, d->nb[1], tmp.get(), row_bytes, row_bytes, (size_t) ncols, cudaMemcpyDeviceToDevice, stream));
        }
    } else if (d->type == GGML_TYPE_F16) {
        const auto from_f32 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        if (d->nb[1] == row_bytes) {
            from_f32(src_f32, (half *) d_slice, nrows * ncols, stream);
        } else {
            ggml_cuda_pool_alloc<half> tmp(ctx.pool(), (size_t) nrows * (size_t) ncols);
            from_f32(src_f32, tmp.get(), nrows * ncols, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(d_slice, d->nb[1], tmp.get(), row_bytes, row_bytes, (size_t) ncols, cudaMemcpyDeviceToDevice, stream));
        }
    } else {
        GGML_ABORT("unsupported dst type for soa_repack");
    }
}

static void soa_repack_run_multi(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * const * src0s,
        ggml_tensor * const * dsts,
        const int n_mats,
        const ggml_tensor * src1,
        const float * lora_a,
        const float * lora_b,
        const float lora_scale) {
    cudaStream_t stream = ctx.stream();
    for (int k = 0; k < n_mats; ++k) {
        soa_repack_ensure(ctx, src0s[k], stream);
    }

    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const size_t  nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const int nu       = (int) (ne10 / QK_K);
    const int ncol     = (int) ne11;
    const bool is_few  = (ncol <= SOA_RP_MAX_NCG * SOA_RP_NCOLS);
    const int nsets    = is_few ? 1 : (ncol + SOA_RP_PF_N_OUT - 1) / SOA_RP_PF_N_OUT;
    const int ncg_tot  = ggml_cuda_soa_repack_p2_ncg_total(ncol);

    ggml_cuda_pool_alloc<u4_act_p2_q> act_q(ctx.pool(), (size_t) nu * ncg_tot);
    ggml_cuda_pool_alloc<u4_act_p2_s> act_s(ctx.pool(), (size_t) nu * ncg_tot);

    ggml_cuda_pool_alloc<float> src1_f32(ctx.pool());
    if (src1->type != GGML_TYPE_F32) {
        src1_f32.alloc((size_t) ne10 * ne11);
    }

    bool few_direct_dst = is_few;
    if (is_few) {
        for (int k = 0; k < n_mats; ++k) {
            if (dsts[k]->type != GGML_TYPE_F32 && dsts[k]->type != GGML_TYPE_BF16) {
                few_direct_dst = false;
                break;
            }
        }
    }

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const float * s1_ptr = nullptr;
            int64_t s1_stride    = 0;
            bool s1_aligned_16   = true;
            if (src1->type == GGML_TYPE_F32) {
                const char * s1_slice = (const char *) src1->data + i13 * nb13 + i12 * nb12;
                s1_ptr        = (const float *) s1_slice;
                s1_stride     = (int64_t) (nb11 / sizeof(float));
                s1_aligned_16 = (((uintptr_t) s1_slice % 16) == 0) && ((nb11 % 16) == 0);
            } else {
                const auto to_f32 = ggml_get_to_fp32_nc_cuda(src1->type);
                GGML_ASSERT(to_f32 != nullptr);
                to_f32((const char *) src1->data + i13 * nb13 + i12 * nb12, src1_f32.get(),
                    ne10, ne11, 1, 1, nb11 / nb10, ne10 * ne11, ne10 * ne11, stream);
                s1_ptr        = src1_f32.get();
                s1_stride     = ne10;
                s1_aligned_16 = true;
            }

            if (s1_aligned_16) {
                u4_quantize_p2<true><<<dim3(nu, ncg_tot), dim3(32, 8), 0, stream>>>(
                    s1_ptr, s1_stride, lora_a, act_q.get(), act_s.get(), nu, ncg_tot, ncol);
            } else {
                u4_quantize_p2<false><<<dim3(nu, ncg_tot), dim3(32, 8), 0, stream>>>(
                    s1_ptr, s1_stride, lora_a, act_q.get(), act_s.get(), nu, ncg_tot, ncol);
            }

            if (is_few) {
                if (few_direct_dst) {
                    char * dst_ptrs[SOA_RP_MAX_BATCH];
                    for (int k = 0; k < n_mats; ++k) {
                        dst_ptrs[k] = (char *) dsts[k]->data + i13 * dsts[k]->nb[3] + i12 * dsts[k]->nb[2];
                    }
                    launch_soa_repack_decode_batch(ctx, src0s, dsts, dst_ptrs, n_mats,
                        act_q.get(), act_s.get(), lora_b, lora_scale, ncol, ncg_tot, stream);
                } else {
                    // Fallback for non-F32/BF16 dst (e.g. F16 dst reusing an already-repacked weight).
                    for (int k = 0; k < n_mats; ++k) {
                        const ggml_tensor * w = src0s[k];
                        ggml_tensor       * d = dsts[k];
                        const float * lb_k    = (k == 0) ? lora_b : nullptr;
                        char * d_slice        = (char *) d->data + i13 * d->nb[3] + i12 * d->nb[2];
                        ggml_cuda_pool_alloc<float> dst_f32(ctx.pool(), (size_t) w->ne[1] * (size_t) ne11);
                        ggml_tensor d_tmp = *d;
                        d_tmp.type  = GGML_TYPE_F32;
                        d_tmp.nb[0] = sizeof(float);
                        d_tmp.nb[1] = (size_t) w->ne[1] * sizeof(float);
                        d_tmp.data  = dst_f32.get();
                        ggml_tensor * d_tmp_ptr = &d_tmp;
                        char * out_ptr = (char *) dst_f32.get();
                        launch_soa_repack_decode_batch(ctx, &w, &d_tmp_ptr, &out_ptr, 1,
                            act_q.get(), act_s.get(), lb_k, lora_scale, ncol, ncg_tot, stream);
                        soa_repack_write_f32_to_dst(ctx, dst_f32.get(), d, d_slice, w->ne[1], ne11, stream);
                    }
                }
            } else {
                for (int k = 0; k < n_mats; ++k) {
                    const ggml_tensor * w = src0s[k];
                    ggml_tensor       * d = dsts[k];
                    const float * lb_k    = (k == 0) ? lora_b : nullptr;
                    char * d_slice        = (char *) d->data + i13 * d->nb[3] + i12 * d->nb[2];
                    const int64_t d_str   = (int64_t) (d->nb[1] / d->nb[0]);
                    const bool d_aligned_f32 = (d->type == GGML_TYPE_F32) &&
                        (((uintptr_t) d_slice % 16) == 0) && ((d->nb[1] % 16) == 0);

                    if (d_aligned_f32) {
                        launch_soa_repack_prefill_p2(w, act_q.get(), act_s.get(), lb_k, lora_scale,
                            (float *) d_slice, ncol, d_str, nsets, stream);
                    } else {
                        ggml_cuda_pool_alloc<float> dst_f32(ctx.pool(), (size_t) w->ne[1] * (size_t) ne11);
                        launch_soa_repack_prefill_p2(w, act_q.get(), act_s.get(), lb_k, lora_scale,
                            dst_f32.get(), ncol, w->ne[1], nsets, stream);
                        soa_repack_write_f32_to_dst(ctx, dst_f32.get(), d, d_slice, w->ne[1], ne11, stream);
                    }
                }
            }
        }
    }
}

bool ggml_cuda_try_mul_mat_soa_repack(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int cc, const bool bad_padding_clear, const bool scale_fold) {
    if (!soa_repack_resolve_mul_mat(ctx, src0, src1, dst, cc, bad_padding_clear, scale_fold, ctx.stream())) {
        return false;
    }
    soa_repack_run_multi(ctx, &src0, &dst, 1, src1, nullptr, nullptr, 0.0f);
    return true;
}

void ggml_cuda_mul_mat_soa_repack(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    soa_repack_run_multi(ctx, &src0, &dst, 1, src1, nullptr, nullptr, 0.0f);
}

void ggml_cuda_mul_mat_soa_repack_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    GGML_ASSERT(n >= 1 && n <= SOA_RP_MAX_BATCH);
    const ggml_tensor * src0s[SOA_RP_MAX_BATCH];
    for (int k = 0; k < n; ++k) {
        src0s[k] = nodes[k]->src[0];
    }
    soa_repack_run_multi(ctx, src0s, nodes, n, nodes[0]->src[1], nullptr, nullptr, 0.0f);
}

void ggml_cuda_mul_mat_soa_repack_lora_r1(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float * lora_a, const float * lora_b, const float lora_scale) {
    soa_repack_run_multi(ctx, &src0, &dst, 1, src1, lora_a, lora_b, lora_scale);
}

void ggml_cuda_mul_mat_soa_repack_prequant(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n_mats,
        const u4_act_p2_q * act_q, const u4_act_p2_s * act_s, const int ncol,
        const float * lora_b, const float lora_scale) {
    cudaStream_t stream = ctx.stream();
    const bool is_few   = (ncol <= SOA_RP_MAX_NCG * SOA_RP_NCOLS);
    const int nsets     = is_few ? 1 : (ncol + SOA_RP_PF_N_OUT - 1) / SOA_RP_PF_N_OUT;
    const int ncg_tot   = ggml_cuda_soa_repack_p2_ncg_total(ncol);
    for (int k = 0; k < n_mats; ++k) {
        soa_repack_ensure(ctx, src0s[k], stream);
    }
    if (is_few) {
        char * dst_ptrs[SOA_RP_MAX_BATCH];
        for (int k = 0; k < n_mats; ++k) {
            dst_ptrs[k] = (char *) dsts[k]->data;
        }
        launch_soa_repack_decode_batch(ctx, src0s, dsts, dst_ptrs, n_mats,
            act_q, act_s, lora_b, lora_scale, ncol, ncg_tot, stream);
    } else {
        for (int k = 0; k < n_mats; ++k) {
            const ggml_tensor * w = src0s[k];
            ggml_tensor       * d = dsts[k];
            const float * lb_k    = (k == 0) ? lora_b : nullptr;
            const int64_t d_str   = (int64_t) (d->nb[1] / d->nb[0]);
            GGML_ASSERT(d->type == GGML_TYPE_F32);
            launch_soa_repack_prefill_p2(w, act_q, act_s, lb_k, lora_scale,
                (float *) d->data, ncol, d_str, nsets, stream);
        }
    }
}

void ggml_cuda_swiglu_soa_repack(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * src0, ggml_tensor * dst,
        const float * lora_a, const float * lora_b, const float lora_scale) {
    cudaStream_t stream = ctx.stream();
    soa_repack_ensure(ctx, src0, stream);

    const int nu      = (int) (gate->ne[0] / QK_K);
    const int ncol    = (int) gate->ne[1];
    const int ncg_tot = ggml_cuda_soa_repack_p2_ncg_total(ncol);

    ggml_cuda_pool_alloc<u4_act_p2_q> act_q(ctx.pool(), (size_t) nu * ncg_tot);
    ggml_cuda_pool_alloc<u4_act_p2_s> act_s(ctx.pool(), (size_t) nu * ncg_tot);

    soa_swiglu_quantize_p2<<<dim3(nu, ncg_tot), dim3(32, 8), 0, stream>>>(
        (const float *) gate->data, (const float *) up->data,
        (int64_t) (gate->nb[1] / sizeof(float)), (int64_t) (up->nb[1] / sizeof(float)),
        lora_a, act_q.get(), act_s.get(), nu, ncg_tot, ncol);

    ggml_cuda_mul_mat_soa_repack_prequant(ctx, &src0, &dst, 1, act_q.get(), act_s.get(), ncol, lora_b, lora_scale);
}

#else // GGML_USE_MUSA

int  ggml_cuda_soa_repack_p2_ncg_total(int ncol) { GGML_UNUSED(ncol); return 0; }
bool ggml_cuda_soa_repack_is_active(const ggml_tensor * src0, int cc) { GGML_UNUSED_VARS(src0, cc); return false; }
bool ggml_cuda_should_use_soa_repack(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) { GGML_UNUSED_VARS(src0, src1, dst, cc); return false; }
bool ggml_cuda_soa_repack_is_repacked_range(int device, const void * ptr, size_t nbytes) { GGML_UNUSED_VARS(device, ptr, nbytes); return false; }
bool ggml_cuda_soa_repack_prequant_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) { GGML_UNUSED_VARS(src0, src1, dst, cc); return false; }
void ggml_cuda_soa_repack_prepare_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) { GGML_UNUSED_VARS(ctx, cgraph); }
void ggml_cuda_soa_repack_gather(ggml_cgraph * cgraph, int cc) { GGML_UNUSED_VARS(cgraph, cc); }
void ggml_cuda_soa_repack_evict_range(int device, void * ptr, size_t size) { GGML_UNUSED_VARS(device, ptr, size); }
uint64_t ggml_cuda_soa_repack_epoch(int device) { GGML_UNUSED(device); return 0; }
void ggml_cuda_soa_repack_ensure_tensor(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) { GGML_UNUSED_VARS(ctx, src0); }
bool ggml_cuda_try_mul_mat_soa_repack(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int cc, bool bad_padding_clear, bool scale_fold) { GGML_UNUSED_VARS(ctx, src0, src1, dst, cc, bad_padding_clear, scale_fold); return false; }
void ggml_cuda_soa_repack_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, uint32_t units, const d2_row * rows, const float * coef, d2_max * maxima) { GGML_UNUSED_VARS(ctx, dst, units, rows, coef, maxima); GGML_ABORT("soa_repack not supported on MUSA"); }
void ggml_cuda_mul_mat_soa_repack(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) { GGML_UNUSED_VARS(ctx, src0, src1, dst); GGML_ABORT("soa_repack not supported on MUSA"); }
void ggml_cuda_mul_mat_soa_repack_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n) { GGML_UNUSED_VARS(ctx, nodes, n); GGML_ABORT("soa_repack not supported on MUSA"); }
void ggml_cuda_mul_mat_soa_repack_lora_r1(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const float * lora_a, const float * lora_b, float lora_scale) { GGML_UNUSED_VARS(ctx, src0, src1, dst, lora_a, lora_b, lora_scale); GGML_ABORT("soa_repack not supported on MUSA"); }
void ggml_cuda_mul_mat_soa_repack_prequant(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, int n_mats, const u4_act_p2_q * act_q, const u4_act_p2_s * act_s, int ncol, const float * lora_b, float lora_scale) { GGML_UNUSED_VARS(ctx, src0s, dsts, n_mats, act_q, act_s, ncol, lora_b, lora_scale); GGML_ABORT("soa_repack not supported on MUSA"); }
void ggml_cuda_swiglu_soa_repack(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * src0, ggml_tensor * dst, const float * lora_a, const float * lora_b, float lora_scale) { GGML_UNUSED_VARS(ctx, gate, up, src0, dst, lora_a, lora_b, lora_scale); GGML_ABORT("soa_repack not supported on MUSA"); }

#endif // !defined(GGML_USE_MUSA)
