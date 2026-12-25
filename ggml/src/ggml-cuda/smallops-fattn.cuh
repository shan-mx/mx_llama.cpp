#pragma once

// Flash attention on a q8_0 / q4_1 KV cache: 2 K/V heads per row, 16 query heads per K/V head, head size 128.
// The cache is read as stored (no separate pass to f16), one warp owns one query row with its 16 heads.
// A block handles W query rows on one chunk of the cache and writes partial sums, smallops_attn_combine adds them up.

#include "common.cuh"
#include "cp-async.cuh"

#include <algorithm>
#include <cfloat>

#define SO_D      128              // head size
#define SO_ROT_K  128              // width of the Hadamard rotation of Q and K
#define SO_ROT_V  64               // and of V
#define SO_HEADS  16               // query heads per K/V head
#define SO_ROW    272              // bytes per cache row: 2 heads * 4 q8_0 blocks * 34
#define SO_RAW    144              // bytes copied per head row: 136 bytes padded to 16 byte units
#define SO_ROW_Q4_1 160            // bytes per cache row: 2 heads * 4 q4_1 blocks * 20
#define SO_RAW_Q4_1 80             // bytes copied per head row: 4 q4_1 blocks * 20
#define SO_NB     64               // cache rows per softmax batch
#define SO_STRIDE_K (SO_D + 16)      // values per K tile row, 16 bytes off a multiple of 128 so that the rows of one load hit different memory banks
#define SO_STRIDE_V (SO_D + 8)     // values per V tile row
#define SO_LOG2E  1.4426950408889634f // KQ is kept in units of log2, exp2f is a single instruction
#define SO_W      4                // query rows per block
#define SO_W16_AHI_STRIDE (512 + 4) // padded row of the W=16 shared accumulator spill
#define SO_W16_SMEM_BYTES (8*SO_W16_AHI_STRIDE*(int) sizeof(float)) // 8 floats per thread, 512 threads, padded

// K is used as stored (int8) against Q as 16 bit integers in two int8 planes, so KQ has no error besides the rounding of Q and the f32 sums.
static __device__ __forceinline__ void so_mma_s8(int * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// f16 sums have twice the throughput of f32 sums here, they only span one batch
static __device__ __forceinline__ void so_mma_f16(uint32_t * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool trans>
static __device__ __forceinline__ void so_ldmatrix(uint32_t * b, const void * p) {
    const unsigned int ptr = ggml_cuda_cvta_generic_to_shared((void *) p);
    if constexpr (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    }
}

static __device__ __forceinline__ uint32_t so_pack(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ float2 so_unpack(const uint32_t x) {
    return __half22float2(*(const half2 *) &x);
}

// Hadamard transform of each N consecutive values, N = 64 or 128; thread l holds the values 4*l .. 4*l + 3
template <int N>
static __device__ __forceinline__ void so_fwht(float * r, const int lane) {
    const float a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
    constexpr float scale = N == 64 ? 0.125f : 0.08838834764831845f; // 1/sqrt(N)
    r[0] = scale*(a + c);
    r[1] = scale*(b + d);
    r[2] = scale*(a - c);
    r[3] = scale*(b - d);
#pragma unroll
    for (int h = 1; h < N/4; h *= 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, r[k], h);
            r[k] = (lane & h) == 0 ? r[k] + o : o - r[k];
        }
    }
}

template <bool KQ4>
struct so_tile_t {
    __align__(16) int8_t K[SO_NB*SO_STRIDE_K];
    __align__(16) half   V[SO_NB*SO_STRIDE_V];
    __align__(16) float  d[4][SO_NB]; // scales of K per block of 32 values
};

template <>
struct so_tile_t<true> {
    __align__(16) int8_t K[SO_NB*SO_STRIDE_K];
    __align__(16) half   V[SO_NB*SO_STRIDE_V];
    __align__(16) float  d[4][SO_NB]; // scales of K per block of 32 values
    __align__(16) float  m[4][SO_NB]; // min offsets of K per block of 32 values
};

template <bool KQ4, bool VQ4, bool DBUF>
static constexpr size_t so_w16_smem_bytes() {
    constexpr size_t stages = DBUF ? 2 : 1;
    constexpr size_t raw_k  = SO_NB * (KQ4 ? SO_RAW_Q4_1 : SO_RAW);
    constexpr size_t raw_v  = SO_NB * (VQ4 ? SO_RAW_Q4_1 : SO_RAW);
    constexpr size_t tile   = sizeof(so_tile_t<KQ4>);
    return stages*(raw_k + raw_v + tile) + 16*8*sizeof(float2) + SO_W16_SMEM_BYTES;
}

// The 16 query heads of one row and K/V head as integers in two int8 planes: value = 256*q[0] + q[1], times s.
// Each thread reads its MMA fragments: thread l has the heads l/4 and l/4 + 8 and of each 16 values 4*(l%4) .. 4*(l%4) + 3.
// For Q8_BLK, q[0] holds one int8 plane, qs the 4 per-block scales per head and qsum the exact block sums for Q4_1 K.
struct so_query {
    uint4 q[2][4][32]; // plane, 32 values of K, thread
    float s[16];
    float qsum[4][16];
    float qs[4][16];
};

// copies the 5 units of 16 bytes of each q4_1 head row: 64 rows * 5 = 320 units
template <int W>
static __device__ __forceinline__ void so_fetch_q4_1(const char * src, char * raw) {
    const int tid = threadIdx.x;
    const unsigned int dst0 = ggml_cuda_cvta_generic_to_shared(raw);
    if constexpr (W == 16) {
        if (tid < 320) {
            const int r = tid / 5, c = tid - r*5;
            cp_async_cg_16<0>(dst0 + r*SO_RAW_Q4_1 + 16*c, src + (int64_t) r*SO_ROW_Q4_1 + 16*c);
        }
    } else if constexpr (W == 8) {
        const int r0 = tid / 5, c0 = tid - r0*5;
        cp_async_cg_16<0>(dst0 + r0*SO_RAW_Q4_1 + 16*c0, src + (int64_t) r0*SO_ROW_Q4_1 + 16*c0);
        if (tid < 64) {
            const int u = 256 + tid;
            const int r1 = u / 5, c1 = u - r1*5;
            cp_async_cg_16<0>(dst0 + r1*SO_RAW_Q4_1 + 16*c1, src + (int64_t) r1*SO_ROW_Q4_1 + 16*c1);
        }
    } else {
        constexpr int nt = 32*W;
#pragma unroll
        for (int pass = 0; pass < 256/nt; ++pass) {
            const int u = pass*nt + tid;
            const int r = u / 5, c = u - r*5;
            cp_async_cg_16<0>(dst0 + r*SO_RAW_Q4_1 + 16*c, src + (int64_t) r*SO_ROW_Q4_1 + 16*c);
        }
        if (tid < 320 - 256) {
            const int u = 256 + tid;
            const int r = u / 5, c = u - r*5;
            cp_async_cg_16<0>(dst0 + r*SO_RAW_Q4_1 + 16*c, src + (int64_t) r*SO_ROW_Q4_1 + 16*c);
        }
    }
}

// copies the 9 units of 16 bytes of each q8_0 head row of a batch: the first 8 by 8 threads next to each other, the last ones in an extra round
// (constant trip counts and offsets, because this runs between the MMAs of every batch)
template <int W>
static __device__ __forceinline__ void so_fetch(const char * src, char * raw) {
    const int tid = threadIdx.x;
    const unsigned int dst0 = ggml_cuda_cvta_generic_to_shared(raw);
    const unsigned int dst  = dst0 + (tid/8)*SO_RAW + 16*(tid%8);
    const char       * src1 = src  + (tid/8)*SO_ROW + 16*(tid%8);
#pragma unroll
    for (int k = 0; k < SO_NB/(4*W); ++k) {
        cp_async_cg_16<0>(dst + k*4*W*SO_RAW, src1 + k*4*W*SO_ROW);
    }
    if (tid < SO_NB) {
        cp_async_cg_16<0>(dst0 + tid*SO_RAW + 128, src + tid*SO_ROW + 128);
    }
}

template <bool Q4>
static __device__ __forceinline__ void so_fetch_unit_16(const char * src, const unsigned int dst0, const int u) {
    if constexpr (Q4) {
        const int r = u / 5, c = u - r*5;
        cp_async_cg_16<0>(dst0 + r*SO_RAW_Q4_1 + 16*c, src + (int64_t) r*SO_ROW_Q4_1 + 16*c);
    } else {
        const int r = u < 512 ? u / 8 : u - 512;
        const int c = u < 512 ? u % 8 : 8;
        cp_async_cg_16<0>(dst0 + r*SO_RAW + 16*c, src + (int64_t) r*SO_ROW + 16*c);
    }
}

template <int W, bool KQ4, bool VQ4>
static __device__ __forceinline__ void so_fetch_kv(const char * srcK, const char * srcV, char * rawK, char * rawV) {
    if constexpr (W == 16) {
        const int tid = threadIdx.x;
        constexpr int UK = KQ4 ? 320 : 576;
        constexpr int UV = VQ4 ? 320 : 576;
        constexpr int UT = UK + UV;
        const unsigned int dstK = ggml_cuda_cvta_generic_to_shared(rawK);
        const unsigned int dstV = ggml_cuda_cvta_generic_to_shared(rawV);
#pragma unroll
        for (int pass = 0; pass < (UT + 511)/512; ++pass) {
            const int u = pass*512 + tid;
            if (u < UT) {
                if (u < UK) {
                    so_fetch_unit_16<KQ4>(srcK, dstK, u);
                } else {
                    so_fetch_unit_16<VQ4>(srcV, dstV, u - UK);
                }
            }
        }
    } else {
        if constexpr (KQ4) {
            so_fetch_q4_1<W>(srcK, rawK);
        } else {
            so_fetch<W>(srcK, rawK);
        }
        if constexpr (VQ4) {
            so_fetch_q4_1<W>(srcV, rawV);
        } else {
            so_fetch<W>(srcV, rawV);
        }
    }
}

// one batch of head rows -> aligned int8 values and scales of K, f16 values of V
template <int W, bool KQ4, bool VQ4>
static __device__ __forceinline__ void so_unpack_rows(const char * raw_K, const char * raw_V, const int off, so_tile_t<KQ4> & tile) {
    constexpr int n = SO_NB/(8*W);
    const int j = threadIdx.x % 4, row0 = threadIdx.x/4;
    if constexpr (!KQ4 && !VQ4) {
        uint32_t w[2][n][4][3];
        uint16_t d[2][n][4];
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
            for (int r = 0; r < n; ++r) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const char * blk = (kv ? raw_V : raw_K) + (row0 + r*8*W)*SO_RAW + off + 34*b;
                    const uint32_t * p = (const uint32_t *) (blk + 2*(b%2) + 8*j); // the values of even blocks start in the middle of a word
                    w[kv][r][b][0] = p[0];
                    w[kv][r][b][1] = p[1];
                    w[kv][r][b][2] = b%2 ? 0 : p[2];
                    d[kv][r][b]    = *(const uint16_t *) blk;
                }
            }
        }
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
            for (int r = 0; r < n; ++r) {
                const int row = row0 + r*8*W;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t * p = w[kv][r][b];
                    const uint32_t q[2] = { b%2 ? p[0] : __funnelshift_r(p[0], p[1], 16), b%2 ? p[1] : __funnelshift_r(p[1], p[2], 16) };
                    const uint32_t dd = d[kv][r][b]*0x10001u;
                    if (kv == 0) {
                        *(uint2 *) (tile.K + row*SO_STRIDE_K + 32*b + 8*j) = make_uint2(q[0], q[1]);
                        if (j == 0) {
                            tile.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                        }
                        continue;
                    }
                    // 0x6400 + x is 1024 + x as f16 for 0 <= x < 256, so the values become f16 without a conversion; the product is rounded once
                    uint32_t h[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t x = __byte_perm(q[k/2] ^ 0x80808080u, 0x64646464u, k%2 ? 0x7372 : 0x7170);
                        const half2    y = __hmul2(__hsub2(*(const half2 *) &x, __float2half2_rn(1152.0f)), *(const half2 *) &dd);
                        h[k] = *(const uint32_t *) &y;
                    }
                    *(uint4 *) (tile.V + row*SO_STRIDE_V + 32*b + 8*j) = make_uint4(h[0], h[1], h[2], h[3]);
                }
            }
        }
        return;
    }
    const half2 c1024 = __float2half2_rn(1024.0f);
    const half2 c1152 = __float2half2_rn(1152.0f);
#pragma unroll
    for (int r = 0; r < n; ++r) {
        const int row = row0 + r*8*W;
        if constexpr (KQ4) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_K + row*SO_RAW_Q4_1 + 20*b;
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                *(uint32_t *) (tile.K + row*SO_STRIDE_K + 32*b +      4*j) =  qs       & 0x0F0F0F0Fu;
                *(uint32_t *) (tile.K + row*SO_STRIDE_K + 32*b + 16 + 4*j) = (qs >> 4) & 0x0F0F0F0Fu;
                if (j == 0) {
                    const half2 dm = *(const half2 *) blk;
                    tile.d[b][row] = __half2float(__low2half(dm));
                    tile.m[b][row] = __half2float(__high2half(dm));
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_K + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b%2) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = b%2 ? 0 : p[2];
                const uint32_t q0 = b%2 ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = b%2 ? w1 : __funnelshift_r(w1, w2, 16);
                *(uint2 *) (tile.K + row*SO_STRIDE_K + 32*b + 8*j) = make_uint2(q0, q1);
                if (j == 0) {
                    const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                    tile.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                }
            }
        }
        if constexpr (VQ4) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_V + row*SO_RAW_Q4_1 + 20*b;
                const half2 dm = *(const half2 *) blk;
                const half2 d2 = __low2half2(dm), m2 = __high2half2(dm);
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                const uint32_t qlo = qs & 0x0F0F0F0Fu;
                const uint32_t qhi = (qs >> 4) & 0x0F0F0F0Fu;
                const uint32_t x0 = __byte_perm(qlo, 0x64646464u, 0x7170);
                const uint32_t x1 = __byte_perm(qlo, 0x64646464u, 0x7372);
                const uint32_t x2 = __byte_perm(qhi, 0x64646464u, 0x7170);
                const uint32_t x3 = __byte_perm(qhi, 0x64646464u, 0x7372);
                const half2 h0 = __hfma2(__hsub2(*(const half2 *) &x0, c1024), d2, m2);
                const half2 h1 = __hfma2(__hsub2(*(const half2 *) &x1, c1024), d2, m2);
                const half2 h2 = __hfma2(__hsub2(*(const half2 *) &x2, c1024), d2, m2);
                const half2 h3 = __hfma2(__hsub2(*(const half2 *) &x3, c1024), d2, m2);
                *(uint2 *) (tile.V + row*SO_STRIDE_V + 32*b +      4*j) = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
                *(uint2 *) (tile.V + row*SO_STRIDE_V + 32*b + 16 + 4*j) = make_uint2(*(const uint32_t *) &h2, *(const uint32_t *) &h3);
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_V + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b%2) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = b%2 ? 0 : p[2];
                const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                const uint32_t q0 = b%2 ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = b%2 ? w1 : __funnelshift_r(w1, w2, 16);
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qv = k < 2 ? q0 : q1;
                    const uint32_t x  = __byte_perm(qv ^ 0x80808080u, 0x64646464u, (k & 1) ? 0x7372 : 0x7170);
                    const half2    y  = __hmul2(__hsub2(*(const half2 *) &x, c1152), *(const half2 *) &dd);
                    h[k] = *(const uint32_t *) &y;
                }
                *(uint4 *) (tile.V + row*SO_STRIDE_V + 32*b + 8*j) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

// MASKFREE reads packed (seq_id << 23) | pos entries in kv_pos / q_pos (I32,
// -1 for empty or unpackable cells) instead of the F16 mask. Unpack with
// seq = p >> 23, pos = p & 0x7FFFFF (valid for seq_id < 256, pos < 1 << 23;
// see glimmer_mask_free_pack() in llama-kv-cache.cpp): keep cell c for query
// row i iff kv_pos[c] >= 0, kv seq == q seq, kv pos <= q pos and
// (n_swa <= 0 or q pos - kv pos < n_swa). A -1 query unpacks to seq -1 and so
// keeps nothing. seq_id == 0 packs to pos itself, so single-sequence batches
// are identical to the unpacked form.
// keeps bits for one query row of a 64-cell batch, one warp; active must be warp uniform
static __device__ __forceinline__ void so_maskfree_bits(
        const int32_t * kv_pos, const int kb, const int lane, const int32_t q_s, const int32_t q_p, const int n_swa,
        uint32_t & keep_lo, uint32_t & keep_hi) {
    const int32_t * kp = kv_pos + kb*SO_NB + 2*lane;
    const int32_t p0 = __ldg(kp);
    const int32_t p1 = __ldg(kp + 1);
    const int32_t kv_p0 = p0 & 0x7FFFFF, kv_p1 = p1 & 0x7FFFFF;
    const bool k0 = p0 >= 0 && (p0 >> 23) == q_s && kv_p0 <= q_p && (n_swa <= 0 || q_p - kv_p0 < n_swa);
    const bool k1 = p1 >= 0 && (p1 >> 23) == q_s && kv_p1 <= q_p && (n_swa <= 0 || q_p - kv_p1 < n_swa);
    keep_lo = __ballot_sync(0xFFFFFFFFu, k0);
    keep_hi = __ballot_sync(0xFFFFFFFFu, k1);
}

// true if any active query row in the block keeps a cell of batch kb; has a block barrier, all threads must call it
static __device__ __forceinline__ bool so_block_keeps(
        const int32_t * kv_pos, const int kb, const int lane, const bool active,
        const int32_t q_s, const int32_t q_p, const int n_swa) {
    uint32_t keep = 0;
    if (active) {
        uint32_t lo, hi;
        so_maskfree_bits(kv_pos, kb, lane, q_s, q_p, n_swa, lo, hi);
        keep = lo | hi;
    }
    return __syncthreads_or(keep != 0) != 0;
}

template <int W, bool KQ4, bool VQ4, bool Q8BLK, bool MASKFREE = false>
static __device__ __forceinline__ void so_attn_impl(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale,
        const int32_t * kv_pos, const int32_t * q_pos, const int n_swa, const int skip_empty) {
    constexpr int RAW_K = KQ4 ? SO_RAW_Q4_1 : SO_RAW;
    constexpr int RAW_V = VQ4 ? SO_RAW_Q4_1 : SO_RAW;
    constexpr int ROW_K = KQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int ROW_V = VQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int HOFF_K = KQ4 ? SO_RAW_Q4_1 : 128;
    constexpr int HOFF_V = VQ4 ? SO_RAW_Q4_1 : 128;

    const int lane = threadIdx.x % 32;
    const int head = blockIdx.z;
    const int row  = blockIdx.y*W + threadIdx.x/32;
    const bool active = row < n_rows;

    int32_t q_s = 0, q_p = 0; // unpacked query seq_id and position (MASKFREE only)
    if constexpr (MASKFREE) {
        const int32_t qp = q_pos[active ? row : 0];
        q_s = qp >> 23;
        q_p = qp & 0x7FFFFF;
    } else {
        (void) kv_pos; (void) q_pos; (void) n_swa; (void) skip_empty;
    }

    __shared__ __align__(16) char raw_K[SO_NB*RAW_K];
    __shared__ __align__(16) char raw_V[SO_NB*RAW_V];
    __shared__ so_tile_t<KQ4> tile;

    const int off   = 8*head;  // q8_0 head 1 starts 136 bytes into the row, its 16 byte units at 128
    const int k_beg = (int64_t) n_batches* blockIdx.x     /gridDim.x;
    const int k_end = (int64_t) n_batches*(blockIdx.x + 1)/gridDim.x;

    K    += HOFF_K*head;
    V    += HOFF_V*head;
    if constexpr (!MASKFREE) {
        mask += (active ? row : 0)*mask_stride;
    }

    int kb = k_beg;
    if constexpr (MASKFREE) {
        if (skip_empty) {
            while (kb < k_end && !so_block_keeps(kv_pos, kb, lane, active, q_s, q_p, n_swa)) {
                kb++;
            }
        }
    }
    const auto fetch_kb = [&](const int k) {
        so_fetch_kv<W, KQ4, VQ4>(K + (int64_t) k*SO_NB*ROW_K, V + (int64_t) k*SO_NB*ROW_V, raw_K, raw_V);
    };
    if (kb < k_end) {
        fetch_kb(kb);
    }

    half2 m[SO_NB/8] = {};
    const auto load_mask = [&](const int k) {
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            m[t] = *(const half2 *) (mask + k*SO_NB + 8*t + 2*(lane%4));
        }
    };
    if constexpr (!MASKFREE) {
        load_mask(kb);
    }

    uint32_t q_hi[4][4];
    uint32_t q_lo[4][4];
    uint32_t q_s8[4][4];
    float    q_scale[2];
    float    qs[4][2];
    float    q_qsum[4][2];
    {
        const so_query & Qr = Q[(active ? row : 0)*2 + head];
        if constexpr (Q8BLK) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                *(uint4 *) q_s8[b] = Qr.q[0][b][lane];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    qs[b][i] = scale*SO_LOG2E*Qr.qs[b][lane/4 + 8*i];
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                *(uint4 *) q_hi[b] = Qr.q[0][b][lane];
                *(uint4 *) q_lo[b] = Qr.q[1][b][lane];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                q_scale[i] = scale*SO_LOG2E*Qr.s[lane/4 + 8*i];
            }
        }
        if constexpr (KQ4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    q_qsum[b][i] = Qr.qsum[b][lane/4 + 8*i];
                }
            }
        }
    }

    float acc[SO_D/8][4] = {};
    float vmax[2] = { -INFINITY, -INFINITY };
    float vsum[2] = { 0.0f, 0.0f };

    for (int kb = k_beg; kb < k_end; ) {
        cp_async_wait_all();
        __syncthreads();
        so_unpack_rows<W, KQ4, VQ4>(raw_K, raw_V, off, tile);

        int next_kb = k_end;
        if constexpr (MASKFREE) {
            if (skip_empty) {
                next_kb = kb + 1;
                if (next_kb < k_end) {
                    bool any = so_block_keeps(kv_pos, next_kb, lane, active, q_s, q_p, n_swa);
                    while (!any && next_kb + 1 < k_end) {
                        next_kb++;
                        any = so_block_keeps(kv_pos, next_kb, lane, active, q_s, q_p, n_swa);
                    }
                    if (!any) {
                        next_kb = k_end;
                    }
                } else {
                    __syncthreads();
                    next_kb = k_end;
                }
            } else {
                __syncthreads();
                next_kb = kb + 1;
            }
        } else {
            __syncthreads();
            next_kb = kb + 1;
        }
        if (next_kb < k_end) {
            fetch_kb(next_kb);
        }
        if (!active) {
            kb = next_kb;
            continue;
        }

        // lane l checks cells 2*l and 2*l+1, two ballots pack all 64 keep bits of the batch
        float c[SO_NB/8][4] = {};
        uint32_t keep_lo = 0, keep_hi = 0;
        if constexpr (MASKFREE) {
            so_maskfree_bits(kv_pos, kb, lane, q_s, q_p, n_swa, keep_lo, keep_hi);
            if (skip_empty && (keep_lo | keep_hi) == 0) {
                kb = next_kb;
                continue;
            }
        }

        if constexpr (Q8BLK) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int t0 = 0; t0 < SO_NB/8; t0 += 2) { // rows 8*t0 .. 8*t0 + 15
                    int s[2][4] = {};
                    uint32_t k[4];
                    so_ldmatrix<false>(k, tile.K + (8*t0 + lane%8 + 8*(lane/16))*SO_STRIDE_K + 32*b + 16*((lane/8)%2));
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        so_mma_s8(s[t], q_s8[b], k + 2*t);
                    }
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float2 d = *(const float2 *) (tile.d[b] + 8*(t0 + t) + 2*(lane%4));
                        if constexpr (KQ4) {
                            const float2 mm = *(const float2 *) (tile.m[b] + 8*(t0 + t) + 2*(lane%4));
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const float dx = (e%2 ? d.y : d.x);
                                const float mx = (e%2 ? mm.y : mm.x);
                                c[t0 + t][e] += (dx*(float) s[t][e] + mx*q_qsum[b][e/2])*qs[b][e/2];
                            }
                        } else {
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                c[t0 + t][e] += (e%2 ? d.y : d.x)*(float) s[t][e]*qs[b][e/2];
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int t0 = 0; t0 < SO_NB/8; t0 += 2) { // rows 8*t0 .. 8*t0 + 15
                    int hi[2][4] = {}, lo[2][4] = {};
                    uint32_t k[4];
                    so_ldmatrix<false>(k, tile.K + (8*t0 + lane%8 + 8*(lane/16))*SO_STRIDE_K + 32*b + 16*((lane/8)%2));
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        so_mma_s8(hi[t], q_hi[b], k + 2*t);
                        so_mma_s8(lo[t], q_lo[b], k + 2*t);
                    }
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float2 d = *(const float2 *) (tile.d[b] + 8*(t0 + t) + 2*(lane%4));
                        if constexpr (KQ4) {
                            const float2 mm = *(const float2 *) (tile.m[b] + 8*(t0 + t) + 2*(lane%4));
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const int s = (hi[t][e] << 8) + lo[t][e];
                                const float dx = (e%2 ? d.y : d.x);
                                const float mx = (e%2 ? mm.y : mm.x);
                                c[t0 + t][e] += dx*(float) s + mx*q_qsum[b][e/2];
                            }
                        } else {
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                c[t0 + t][e] += (e%2 ? d.y : d.x)*(float) ((hi[t][e] << 8) + lo[t][e]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            if constexpr (MASKFREE) {
                const int bit = 4*t + (lane & 3);
                const float m0 = (keep_lo >> bit) & 1u ? 0.0f : -INFINITY;
                const float m1 = (keep_hi >> bit) & 1u ? 0.0f : -INFINITY;
                if constexpr (Q8BLK) {
                    c[t][0] += m0;
                    c[t][1] += m1;
                    c[t][2] += m0;
                    c[t][3] += m1;
                } else {
                    c[t][0] = c[t][0]*q_scale[0] + m0;
                    c[t][1] = c[t][1]*q_scale[0] + m1;
                    c[t][2] = c[t][2]*q_scale[1] + m0;
                    c[t][3] = c[t][3]*q_scale[1] + m1;
                }
            } else {
                const float2 mf = __half22float2(m[t]);
                if constexpr (Q8BLK) {
                    c[t][0] += SO_LOG2E*mf.x;
                    c[t][1] += SO_LOG2E*mf.y;
                    c[t][2] += SO_LOG2E*mf.x;
                    c[t][3] += SO_LOG2E*mf.y;
                } else {
                    c[t][0] = c[t][0]*q_scale[0] + SO_LOG2E*mf.x;
                    c[t][1] = c[t][1]*q_scale[0] + SO_LOG2E*mf.y;
                    c[t][2] = c[t][2]*q_scale[1] + SO_LOG2E*mf.x;
                    c[t][3] = c[t][3]*q_scale[1] + SO_LOG2E*mf.y;
                }
            }
        }
        if constexpr (!MASKFREE) {
            if (kb + 1 < k_end) {
                load_mask(kb + 1);
            }
        }

        float mx[2] = { vmax[0], vmax[1] };
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            mx[0] = fmaxf(mx[0], fmaxf(c[t][0], c[t][1]));
            mx[1] = fmaxf(mx[1], fmaxf(c[t][2], c[t][3]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 2));
            const float s = vmax[i] > -INFINITY ? exp2f(vmax[i] - mx[i]) : 0.0f;
            vmax[i] = mx[i];
            // nothing visible yet: exp(-inf) = 0; the weights go up to 16 to lose less at the lower end of the f16 range
            mx[i]   = mx[i] > -INFINITY ? mx[i] - 4.0f : 0.0f;
            if (s != 1.0f) { // new maximum, rare after the first batches
                vsum[i] *= s;
#pragma unroll
                for (int n = 0; n < SO_D/8; ++n) {
                    acc[n][2*i + 0] *= s;
                    acc[n][2*i + 1] *= s;
                }
            }
        }

        uint32_t p[SO_NB/16][4];
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float x = exp2f(c[t][2*i + 0] - mx[i]);
                const float y = exp2f(c[t][2*i + 1] - mx[i]);
                vsum[i] += x + y;
                p[t/2][2*(t%2) + i] = so_pack(x, y);
            }
        }

#pragma unroll
        for (int n = 0; n < SO_D/8; n += 2) {
            uint32_t s[2][2] = {};
#pragma unroll
            for (int k = 0; k < SO_NB/16; ++k) {
                uint32_t v[4];
                so_ldmatrix<true>(v, tile.V + (16*k + lane%16)*SO_STRIDE_V + 8*(n + lane/16));
                so_mma_f16(s[0], p[k], v);
                so_mma_f16(s[1], p[k], v + 2);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 x = so_unpack(s[u][i]);
                    acc[n + u][2*i + 0] += x.x;
                    acc[n + u][2*i + 1] += x.y;
                }
            }
        }
        kb = next_kb;
    }

    if (!active) {
        return;
    }
    const int64_t i0 = ((int64_t) blockIdx.x*n_rows + row)*2*SO_HEADS + head*SO_HEADS + lane/4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sum = vsum[i] + __shfl_xor_sync(0xFFFFFFFF, vsum[i], 1);
        const float all = sum     + __shfl_xor_sync(0xFFFFFFFF, sum,     2);
        if (lane % 4 == 0) {
            meta[i0 + 8*i] = make_float2(vmax[i], all);
        }
#pragma unroll
        for (int n = 0; n < SO_D/8; ++n) {
            *(float2 *) (parts + (i0 + 8*i)*SO_D + 8*n + 2*(lane%4)) = make_float2(acc[n][2*i], acc[n][2*i + 1]);
        }
    }
}

// grid: x = chunk of the cache, y = group of W query rows, z = K/V head
// parts: [chunk][query row][32 heads][128], meta: (max, sum) per [chunk][query row][32 heads]
template <int W, bool KQ4, bool VQ4>
__launch_bounds__(32*W, 8/W)
static __global__ void smallops_attn(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale) {
    so_attn_impl<W, KQ4, VQ4, false, false>(Q, K, V, mask, mask_stride, parts, meta, n_rows, n_batches, scale, nullptr, nullptr, 0, 0);
}

template <int W, bool KQ4, bool VQ4>
__launch_bounds__(32*W, 8/W)
static __global__ void smallops_attn_q8blk(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale) {
    so_attn_impl<W, KQ4, VQ4, true, false>(Q, K, V, mask, mask_stride, parts, meta, n_rows, n_batches, scale, nullptr, nullptr, 0, 0);
}

template <int W, bool KQ4, bool VQ4>
__launch_bounds__(32*W, 8/W)
static __global__ void smallops_attn_maskfree(
        const so_query * Q, const char * K, const char * V, const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale, const int skip_empty) {
    so_attn_impl<W, KQ4, VQ4, false, true>(Q, K, V, nullptr, 0, parts, meta, n_rows, n_batches, scale, kv_pos, q_pos, n_swa, skip_empty);
}

template <int W, bool KQ4, bool VQ4>
__launch_bounds__(32*W, 8/W)
static __global__ void smallops_attn_q8blk_maskfree(
        const so_query * Q, const char * K, const char * V, const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale, const int skip_empty) {
    so_attn_impl<W, KQ4, VQ4, true, true>(Q, K, V, nullptr, 0, parts, meta, n_rows, n_batches, scale, kv_pos, q_pos, n_swa, skip_empty);
}

static __device__ __forceinline__ void so_ldmatrix_x2(uint32_t * b, const void * p) {
    const unsigned int ptr = ggml_cuda_cvta_generic_to_shared((void *) p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(ptr));
}

// W=16 unpack: the first 256 threads unpack K rows, the last 256 unpack V rows
template <bool KQ4, bool VQ4>
static __device__ __forceinline__ void so_unpack_w16(const char * raw_K, const char * raw_V, const int off, so_tile_t<KQ4> & tile) {
    const int j = threadIdx.x & 3;
    const int g = threadIdx.x >> 2;
    const int kv = g >> 6;
    const int row = g & 63;
    if (kv == 0) {
        if constexpr (KQ4) {
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_K + row*SO_RAW_Q4_1 + 20*b;
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                *(uint32_t *) (tile.K + row*SO_STRIDE_K + 32*b +      4*j) =  qs       & 0x0F0F0F0Fu;
                *(uint32_t *) (tile.K + row*SO_STRIDE_K + 32*b + 16 + 4*j) = (qs >> 4) & 0x0F0F0F0Fu;
                if (j == 0) {
                    const half2 dm = *(const half2 *) blk;
                    tile.d[b][row] = __half2float(__low2half(dm));
                    tile.m[b][row] = __half2float(__high2half(dm));
                }
            }
        } else {
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_K + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b & 1) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = (b & 1) ? 0 : p[2];
                const uint32_t q0 = (b & 1) ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = (b & 1) ? w1 : __funnelshift_r(w1, w2, 16);
                *(uint2 *) (tile.K + row*SO_STRIDE_K + 32*b + 8*j) = make_uint2(q0, q1);
                if (j == 0) {
                    const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                    tile.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                }
            }
        }
    } else {
        if constexpr (VQ4) {
            const half2 c1024 = __float2half2_rn(1024.0f);
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_V + row*SO_RAW_Q4_1 + 20*b;
                const half2 dm = *(const half2 *) blk;
                const half2 d2 = __low2half2(dm), m2 = __high2half2(dm);
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                const uint32_t qlo = qs & 0x0F0F0F0Fu;
                const uint32_t qhi = (qs >> 4) & 0x0F0F0F0Fu;
                const uint32_t x0 = __byte_perm(qlo, 0x64646464u, 0x7170);
                const uint32_t x1 = __byte_perm(qlo, 0x64646464u, 0x7372);
                const uint32_t x2 = __byte_perm(qhi, 0x64646464u, 0x7170);
                const uint32_t x3 = __byte_perm(qhi, 0x64646464u, 0x7372);
                const half2 h0 = __hfma2(__hsub2(*(const half2 *) &x0, c1024), d2, m2);
                const half2 h1 = __hfma2(__hsub2(*(const half2 *) &x1, c1024), d2, m2);
                const half2 h2 = __hfma2(__hsub2(*(const half2 *) &x2, c1024), d2, m2);
                const half2 h3 = __hfma2(__hsub2(*(const half2 *) &x3, c1024), d2, m2);
                *(uint2 *) (tile.V + row*SO_STRIDE_V + 32*b +      4*j) = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
                *(uint2 *) (tile.V + row*SO_STRIDE_V + 32*b + 16 + 4*j) = make_uint2(*(const uint32_t *) &h2, *(const uint32_t *) &h3);
            }
        } else {
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw_V + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b & 1) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = (b & 1) ? 0 : p[2];
                const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                const uint32_t q0 = (b & 1) ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = (b & 1) ? w1 : __funnelshift_r(w1, w2, 16);
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qv = k < 2 ? q0 : q1;
                    const uint32_t x  = __byte_perm(qv ^ 0x80808080u, 0x64646464u, (k & 1) ? 0x7372 : 0x7170);
                    const half2    y  = __hmul2(__hsub2(*(const half2 *) &x, __float2half2_rn(1152.0f)), *(const half2 *) &dd);
                    h[k] = *(const uint32_t *) &y;
                }
                *(uint4 *) (tile.V + row*SO_STRIDE_V + 32*b + 8*j) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

// W=16 q8blk prefill kernel: 128 registers, Q reloaded per K block from L1.
// The last two accumulator rows acc[14..15] (8 floats per thread) are kept in
// dynamic shared memory, so acc[0..13] stays in registers and the kernel fits
// in the 128-register budget of __launch_bounds__(512, 1) with no stack spill.
template <bool KQ4, bool VQ4, bool MASKFREE = false, bool DBUF = false>
static __device__ __forceinline__ void so_attn_q8blk_w16_impl(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale,
        const int skip_empty, char * so_smem) {
    constexpr int RAW_K = KQ4 ? SO_RAW_Q4_1 : SO_RAW;
    constexpr int RAW_V = VQ4 ? SO_RAW_Q4_1 : SO_RAW;
    constexpr int ROW_K = KQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int ROW_V = VQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int HOFF_K = KQ4 ? SO_RAW_Q4_1 : 128;
    constexpr int HOFF_V = VQ4 ? SO_RAW_Q4_1 : 128;
    constexpr int STAGES = DBUF ? 2 : 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int head = blockIdx.z;
    const int row  = blockIdx.y*16 + warp;
    const bool active = row < n_rows;

    int32_t q_s = 0, q_p = 0; // unpacked query seq_id and position (MASKFREE only)
    if constexpr (MASKFREE) {
        const int32_t qp = q_pos[active ? row : 0];
        q_s = qp >> 23;
        q_p = qp & 0x7FFFFF;
    } else {
        (void) kv_pos; (void) q_pos; (void) n_swa; (void) skip_empty;
    }

    char * const raw_K = so_smem;
    char * const raw_V = raw_K + STAGES*SO_NB*RAW_K;
    so_tile_t<KQ4> * const tiles = (so_tile_t<KQ4> *) (raw_V + STAGES*SO_NB*RAW_V);
    float2 (* const s_vmax)[8] = (float2 (*)[8]) ((char *) tiles + STAGES*sizeof(so_tile_t<KQ4>));
    float * const so_acc_hi = (float *) (s_vmax + 16);
    float * const ah = so_acc_hi + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        ah[k*SO_W16_AHI_STRIDE] = 0.0f;
    }

    const int k_beg = (int64_t) n_batches* blockIdx.x     /gridDim.x;
    const int k_end = (int64_t) n_batches*(blockIdx.x + 1)/gridDim.x;
    const int off = 8*head;

    K += HOFF_K*head;
    V += HOFF_V*head;
    const auto fetch_kb = [&](const int k, const int stage) {
        so_fetch_kv<16, KQ4, VQ4>(K + (int64_t) k*SO_NB*ROW_K, V + (int64_t) k*SO_NB*ROW_V,
            raw_K + stage*SO_NB*RAW_K, raw_V + stage*SO_NB*RAW_V);
    };

    const so_query * Qr = Q + (active ? row : 0)*2 + head;
    float acc[14][4] = {};
    float vsum0 = 0.0f, vsum1 = 0.0f;
    if ((lane & 3) == 0) {
        s_vmax[warp][lane >> 2] = make_float2(-INFINITY, -INFINITY);
    }
    __syncwarp();
    const float q_scale = scale*SO_LOG2E;

    const auto process = [&](const int kb, so_tile_t<KQ4> & tile) {
        if (!active) {
            return;
        }
        uint32_t keep_lo = 0, keep_hi = 0;
        if constexpr (MASKFREE) {
            so_maskfree_bits(kv_pos, kb, lane, q_s, q_p, n_swa, keep_lo, keep_hi);
            if (skip_empty && (keep_lo | keep_hi) == 0) {
                return;
            }
        }

        union { float c[SO_NB/8][4]; uint32_t p[SO_NB/16][4]; } cp;
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            cp.c[t][0] = cp.c[t][1] = cp.c[t][2] = cp.c[t][3] = 0.0f;
        }
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const uint4 qfrag = __ldg(&Qr->q[0][b][lane]);
            const float qs0 = q_scale*__ldg(&Qr->qs[b][lane >> 2]);
            const float qs1 = q_scale*__ldg(&Qr->qs[b][(lane >> 2) + 8]);
            float qm0 = 0.0f, qm1 = 0.0f;
            if constexpr (KQ4) {
                qm0 = __ldg(&Qr->qsum[b][lane >> 2]);
                qm1 = __ldg(&Qr->qsum[b][(lane >> 2) + 8]);
            }
#pragma unroll
            for (int t = 0; t < SO_NB/8; ++t) {
                uint32_t k[2];
                so_ldmatrix_x2(k, tile.K + (8*t + (lane & 7))*SO_STRIDE_K + 32*b + 16*((lane >> 3) & 1));
                int s[4] = {};
                so_mma_s8(s, (const uint32_t *) &qfrag, k);
                const float2 d = *(const float2 *) (tile.d[b] + 8*t + 2*(lane & 3));
                if constexpr (KQ4) {
                    const float2 mm = *(const float2 *) (tile.m[b] + 8*t + 2*(lane & 3));
                    cp.c[t][0] += (d.x*(float) s[0] + mm.x*qm0)*qs0;
                    cp.c[t][1] += (d.y*(float) s[1] + mm.y*qm0)*qs0;
                    cp.c[t][2] += (d.x*(float) s[2] + mm.x*qm1)*qs1;
                    cp.c[t][3] += (d.y*(float) s[3] + mm.y*qm1)*qs1;
                } else {
                    cp.c[t][0] += d.x*(float) s[0]*qs0;
                    cp.c[t][1] += d.y*(float) s[1]*qs0;
                    cp.c[t][2] += d.x*(float) s[2]*qs1;
                    cp.c[t][3] += d.y*(float) s[3]*qs1;
                }
            }
        }

        const float2 vm = s_vmax[warp][lane >> 2];
        __syncwarp();
        float vmax0 = vm.x, vmax1 = vm.y;
        float mx0 = vmax0, mx1 = vmax1;
        const half * mp = nullptr;
        if constexpr (!MASKFREE) {
            mp = mask + (int64_t) (active ? row : 0)*mask_stride + (int64_t) kb*SO_NB + 2*(lane & 3);
        }
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            float m0, m1;
            if constexpr (MASKFREE) {
                const int bit = 4*t + (lane & 3);
                m0 = (keep_lo >> bit) & 1u ? 0.0f : -INFINITY;
                m1 = (keep_hi >> bit) & 1u ? 0.0f : -INFINITY;
            } else {
                const float2 mf = __half22float2(__ldg((const half2 *) (mp + 8*t)));
                m0 = SO_LOG2E*mf.x;
                m1 = SO_LOG2E*mf.y;
            }
            cp.c[t][0] += m0;
            cp.c[t][1] += m1;
            cp.c[t][2] += m0;
            cp.c[t][3] += m1;
            mx0 = fmaxf(mx0, fmaxf(cp.c[t][0], cp.c[t][1]));
            mx1 = fmaxf(mx1, fmaxf(cp.c[t][2], cp.c[t][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 2));
        const float s0 = vmax0 > -INFINITY ? exp2f(vmax0 - mx0) : 0.0f;
        const float s1 = vmax1 > -INFINITY ? exp2f(vmax1 - mx1) : 0.0f;
        vmax0 = mx0;
        vmax1 = mx1;
        mx0 = mx0 > -INFINITY ? mx0 - 4.0f : 0.0f;
        mx1 = mx1 > -INFINITY ? mx1 - 4.0f : 0.0f;
        if (s0 != 1.0f) {
            vsum0 *= s0;
#pragma unroll
            for (int n = 0; n < 14; ++n) {
                acc[n][0] *= s0;
                acc[n][1] *= s0;
            }
#pragma unroll
            for (int n = 14; n < SO_D/8; ++n) {
                ah[((n - 14)*4 + 0)*SO_W16_AHI_STRIDE] *= s0;
                ah[((n - 14)*4 + 1)*SO_W16_AHI_STRIDE] *= s0;
            }
        }
        if (s1 != 1.0f) {
            vsum1 *= s1;
#pragma unroll
            for (int n = 0; n < 14; ++n) {
                acc[n][2] *= s1;
                acc[n][3] *= s1;
            }
#pragma unroll
            for (int n = 14; n < SO_D/8; ++n) {
                ah[((n - 14)*4 + 2)*SO_W16_AHI_STRIDE] *= s1;
                ah[((n - 14)*4 + 3)*SO_W16_AHI_STRIDE] *= s1;
            }
        }
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            const float x0 = exp2f(cp.c[t][0] - mx0), y0 = exp2f(cp.c[t][1] - mx0);
            const float x1 = exp2f(cp.c[t][2] - mx1), y1 = exp2f(cp.c[t][3] - mx1);
            vsum0 += x0 + y0;
            vsum1 += x1 + y1;
            cp.p[t/2][2*(t%2) + 0] = so_pack(x0, y0);
            cp.p[t/2][2*(t%2) + 1] = so_pack(x1, y1);
        }
        if ((lane & 3) == 0) {
            s_vmax[warp][lane >> 2] = make_float2(vmax0, vmax1);
        }
#pragma unroll
        for (int n = 0; n < SO_D/8; n += 2) {
            uint32_t s[2][2] = {};
#pragma unroll
            for (int k = 0; k < SO_NB/16; ++k) {
                uint32_t v[4];
                so_ldmatrix<true>(v, tile.V + (16*k + (lane & 15))*SO_STRIDE_V + 8*(n + (lane >> 4)));
                so_mma_f16(s[0], cp.p[k], v);
                so_mma_f16(s[1], cp.p[k], v + 2);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 a0 = so_unpack(s[u][0]);
                const float2 a1 = so_unpack(s[u][1]);
                if (n + u < 14) {
                    acc[n + u][0] += a0.x;
                    acc[n + u][1] += a0.y;
                    acc[n + u][2] += a1.x;
                    acc[n + u][3] += a1.y;
                } else {
                    float * p = ah + (n + u - 14)*4*SO_W16_AHI_STRIDE;
                    p[0*SO_W16_AHI_STRIDE] += a0.x;
                    p[1*SO_W16_AHI_STRIDE] += a0.y;
                    p[2*SO_W16_AHI_STRIDE] += a1.x;
                    p[3*SO_W16_AHI_STRIDE] += a1.y;
                }
            }
        }
    };

    if constexpr (DBUF) {
        int kb_cur = k_beg;
        if constexpr (MASKFREE) {
            if (skip_empty) {
                while (kb_cur < k_end && !so_block_keeps(kv_pos, kb_cur, lane, active, q_s, q_p, n_swa)) {
                    kb_cur++;
                }
            }
        }
        if (kb_cur < k_end) {
            fetch_kb(kb_cur, 0);
            cp_async_wait_all();
            __syncthreads();
            so_unpack_w16<KQ4, VQ4>(raw_K, raw_V, off, tiles[0]);
            const auto next_nonempty = [&](int k) {
                if constexpr (MASKFREE) {
                    if (skip_empty) {
                        while (k < k_end && !so_block_keeps(kv_pos, k, lane, active, q_s, q_p, n_swa)) {
                            k++;
                        }
                    }
                }
                return k;
            };
            int kb_nxt = k_end;
            if (kb_cur + 1 < k_end) {
                kb_nxt = next_nonempty(kb_cur + 1);
            }
            if (kb_nxt < k_end) {
                fetch_kb(kb_nxt, 1);
            }
            int cur = 0;
            while (kb_cur < k_end) {
                cp_async_wait_all();
                __syncthreads();
                int kb_nxt2 = k_end;
                if (kb_nxt < k_end && kb_nxt + 1 < k_end) {
                    kb_nxt2 = next_nonempty(kb_nxt + 1);
                }
                if (kb_nxt2 < k_end) {
                    fetch_kb(kb_nxt2, cur);
                }
                process(kb_cur, tiles[cur]);
                if (kb_nxt < k_end) {
                    so_unpack_w16<KQ4, VQ4>(raw_K + (cur ^ 1)*SO_NB*RAW_K, raw_V + (cur ^ 1)*SO_NB*RAW_V, off, tiles[cur ^ 1]);
                }
                kb_cur = kb_nxt;
                kb_nxt = kb_nxt2;
                cur ^= 1;
            }
        }
    } else {
        int kb = k_beg;
        if constexpr (MASKFREE) {
            if (skip_empty) {
                while (kb < k_end && !so_block_keeps(kv_pos, kb, lane, active, q_s, q_p, n_swa)) {
                    kb++;
                }
            }
        }
        if (kb < k_end) {
            fetch_kb(kb, 0);
        }
        for (; kb < k_end; ) {
            cp_async_wait_all();
            __syncthreads();
            so_unpack_w16<KQ4, VQ4>(raw_K, raw_V, off, tiles[0]);

            int next_kb = k_end;
            if constexpr (MASKFREE) {
                if (skip_empty) {
                    next_kb = kb + 1;
                    if (next_kb < k_end) {
                        bool any = so_block_keeps(kv_pos, next_kb, lane, active, q_s, q_p, n_swa);
                        while (!any && next_kb + 1 < k_end) {
                            next_kb++;
                            any = so_block_keeps(kv_pos, next_kb, lane, active, q_s, q_p, n_swa);
                        }
                        if (!any) {
                            next_kb = k_end;
                        }
                    } else {
                        __syncthreads();
                        next_kb = k_end;
                    }
                } else {
                    __syncthreads();
                    next_kb = kb + 1;
                }
            } else {
                __syncthreads();
                next_kb = kb + 1;
            }
            if (next_kb < k_end) {
                fetch_kb(next_kb, 0);
            }
            process(kb, tiles[0]);
            kb = next_kb;
        }
    }

    if (!active) {
        return;
    }
    const float2 vm = s_vmax[warp][lane >> 2];
    const int64_t i0 = ((int64_t) blockIdx.x*n_rows + row)*2*SO_HEADS + head*SO_HEADS + (lane >> 2);
    {
        const float sum = vsum0 + __shfl_xor_sync(0xFFFFFFFF, vsum0, 1);
        const float all = sum   + __shfl_xor_sync(0xFFFFFFFF, sum,   2);
        if ((lane & 3) == 0) {
            meta[i0] = make_float2(vm.x, all);
        }
#pragma unroll
        for (int n = 0; n < 14; ++n) {
            *(float2 *) (parts + i0*SO_D + 8*n + 2*(lane & 3)) = make_float2(acc[n][0], acc[n][1]);
        }
#pragma unroll
        for (int n = 14; n < SO_D/8; ++n) {
            const float * p = ah + (n - 14)*4*SO_W16_AHI_STRIDE;
            *(float2 *) (parts + i0*SO_D + 8*n + 2*(lane & 3)) = make_float2(p[0], p[1*SO_W16_AHI_STRIDE]);
        }
    }
    {
        const float sum = vsum1 + __shfl_xor_sync(0xFFFFFFFF, vsum1, 1);
        const float all = sum   + __shfl_xor_sync(0xFFFFFFFF, sum,   2);
        if ((lane & 3) == 0) {
            meta[i0 + 8] = make_float2(vm.y, all);
        }
#pragma unroll
        for (int n = 0; n < 14; ++n) {
            *(float2 *) (parts + (i0 + 8)*SO_D + 8*n + 2*(lane & 3)) = make_float2(acc[n][2], acc[n][3]);
        }
#pragma unroll
        for (int n = 14; n < SO_D/8; ++n) {
            const float * p = ah + (n - 14)*4*SO_W16_AHI_STRIDE;
            *(float2 *) (parts + (i0 + 8)*SO_D + 8*n + 2*(lane & 3)) = make_float2(p[2*SO_W16_AHI_STRIDE], p[3*SO_W16_AHI_STRIDE]);
        }
    }
}

template <bool KQ4, bool VQ4, bool DBUF = false>
__launch_bounds__(512, 1)
static __global__ void smallops_attn_q8blk_w16(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale) {
    extern __shared__ __align__(16) char so_smem[];
    so_attn_q8blk_w16_impl<KQ4, VQ4, false, DBUF>(Q, K, V, mask, mask_stride, kv_pos, q_pos, n_swa, parts, meta, n_rows, n_batches, scale, 0, so_smem);
}

template <bool KQ4, bool VQ4, bool DBUF = false>
__launch_bounds__(512, 1)
static __global__ void smallops_attn_q8blk_w16_maskfree(
        const so_query * Q, const char * K, const char * V, const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale, const int skip_empty) {
    extern __shared__ __align__(16) char so_smem[];
    so_attn_q8blk_w16_impl<KQ4, VQ4, true, DBUF>(Q, K, V, nullptr, 0, kv_pos, q_pos, n_swa, parts, meta, n_rows, n_batches, scale, skip_empty, so_smem);
}

// Sparse maskfree attention for batched decode: one query row and one K/V head per warp. A prepare pass
// (run once per graph replay and cache) compacts the kept cells of every query row, spread over cache blocks,
// into a per-row list; the attention kernel then processes an equal slice of that list per chunk in batches of
// SNB cells. Empty cells are never loaded or computed.
#define SO_S1_MAX_KV (1 << 20)
#define SO_S1_MAX_ROWS 256
#define SO_S1_PREP_P 4

static __device__ int32_t g_s1_cells[2][SO_S1_MAX_KV];
static __device__ int32_t g_s1_pcnt [2][SO_S1_MAX_ROWS*SO_S1_PREP_P];
static __device__ int32_t g_s1_poff [2][SO_S1_MAX_ROWS*SO_S1_PREP_P];
static __device__ int32_t g_s1_roff [2][SO_S1_MAX_ROWS];
static __device__ int32_t g_s1_rcnt [2][SO_S1_MAX_ROWS];

static __device__ __forceinline__ bool so_s1_keep(const int32_t p, const int32_t q_s, const int32_t q_p, const int n_swa) {
    const int32_t kvp = p & 0x7FFFFF;
    return p >= 0 && (p >> 23) == q_s && kvp <= q_p && (n_swa <= 0 || q_p - kvp < n_swa);
}

// one warp per (row, part): count the kept cells of row in part of the cache
static __global__ void so_s1_prep_count(const int32_t * kv_pos, const int32_t * q_pos, const int n_swa, const int n_words, const int slot) {
    const int row = blockIdx.x, part = blockIdx.y, lane = threadIdx.x;
    const int w_beg = n_words*part/SO_S1_PREP_P;
    const int w_end = n_words*(part + 1)/SO_S1_PREP_P;
    const int32_t qp = __ldg(q_pos + row);
    const int32_t q_s = qp >> 23, q_p = qp & 0x7FFFFF;
    int cnt = 0;
    for (int w = w_beg; w < w_end; w += 8) {
        const int nw = w_end - w < 8 ? w_end - w : 8;
        int32_t pv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nw) {
                pv[k] = __ldg(kv_pos + (int64_t) (w + k)*32 + lane);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nw) {
                cnt += __popc(__ballot_sync(0xFFFFFFFFu, so_s1_keep(pv[k], q_s, q_p, n_swa)));
            }
        }
    }
    if (lane == 0) {
        g_s1_pcnt[slot][row*SO_S1_PREP_P + part] = cnt;
    }
}

// one block: prefix sum of the part counts -> cell offsets and per-row counts
static __global__ void so_s1_prep_offsets(const int n_rows, const int slot) {
    __shared__ int s_warp[8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int cnt = 0, pre[SO_S1_PREP_P];
    if (t < n_rows) {
        for (int p = 0; p < SO_S1_PREP_P; ++p) {
            pre[p] = cnt;
            cnt += g_s1_pcnt[slot][t*SO_S1_PREP_P + p];
        }
    }
    int x = cnt;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (t == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_warp[w];
            s_warp[w] = acc;
            acc += v;
        }
    }
    __syncthreads();
    if (t < n_rows) {
        const int off = s_warp[warp] + (x - cnt);
        g_s1_roff[slot][t] = off;
        g_s1_rcnt[slot][t] = cnt;
        for (int p = 0; p < SO_S1_PREP_P; ++p) {
            g_s1_poff[slot][t*SO_S1_PREP_P + p] = off + pre[p];
        }
    }
}

// one warp per (row, part): store the kept cell indices in ascending order
static __global__ void so_s1_prep_scatter(const int32_t * kv_pos, const int32_t * q_pos, const int n_swa, const int n_words, const int slot) {
    const int row = blockIdx.x, part = blockIdx.y, lane = threadIdx.x;
    const int w_beg = n_words*part/SO_S1_PREP_P;
    const int w_end = n_words*(part + 1)/SO_S1_PREP_P;
    const int32_t qp = __ldg(q_pos + row);
    const int32_t q_s = qp >> 23, q_p = qp & 0x7FFFFF;
    int32_t * const dst = g_s1_cells[slot] + g_s1_poff[slot][row*SO_S1_PREP_P + part];
    const unsigned int mask_lt = (1u << lane) - 1u;
    int pos = 0;
    for (int w = w_beg; w < w_end; w += 8) {
        const int nw = w_end - w < 8 ? w_end - w : 8;
        int32_t pv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nw) {
                pv[k] = __ldg(kv_pos + (int64_t) (w + k)*32 + lane);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nw) {
                const bool keep = so_s1_keep(pv[k], q_s, q_p, n_swa);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                if (mask) {
                    if (keep) {
                        dst[pos + __popc(mask & mask_lt)] = (w + k)*32 + lane;
                    }
                    pos += __popc(mask);
                }
            }
        }
    }
}

template <int SNB, bool KQ4>
struct so_s1_ktile_t {
    __align__(16) int8_t K[SNB*SO_STRIDE_K];
    __align__(16) float  d[4][SNB];
    __align__(16) float  m[4][SNB];
};

template <int SNB>
struct so_s1_vtile_t {
    __align__(16) half V[SNB*SO_STRIDE_V];
};

template <int SNB, bool KQ4, bool VQ4>
struct so_s1_smem_t {
    static constexpr int RAW_K = KQ4 ? SO_RAW_Q4_1 : SO_RAW;
    static constexpr int RAW_V = VQ4 ? SO_RAW_Q4_1 : SO_RAW;
    static constexpr int RAW_MAX = RAW_K > RAW_V ? RAW_K : RAW_V;
    __align__(16) char raw[SNB*RAW_MAX];
    union {
        so_s1_ktile_t<SNB, KQ4> kt;
        so_s1_vtile_t<SNB>      vt;
    } tile;
};

template <bool Q4, int SNB>
static __device__ __forceinline__ void so_s1_gather(const char * src, char * raw, const int * cells, const int nvalid, const int lane) {
    constexpr int UNITS = Q4 ? 5 : 9;
    constexpr int ROW   = Q4 ? SO_ROW_Q4_1 : SO_ROW;
    const int c0 = cells[0];
#pragma unroll
    for (int u = lane; u < SNB*UNITS; u += 32) {
        const int s = u / UNITS;
        const int c = u - s*UNITS;
        const int cell = s < nvalid ? cells[s] : c0;
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(raw + u*16), src + (int64_t) cell*ROW + 16*c);
    }
}

template <int SNB, bool KQ4>
static __device__ __forceinline__ void so_s1_unpack_k(const char * raw, const int off, so_s1_ktile_t<SNB, KQ4> & t) {
    const int j = threadIdx.x & 3, row0 = threadIdx.x >> 2;
    constexpr int n = SNB/8;
#pragma unroll
    for (int r = 0; r < n; ++r) {
        const int row = row0 + r*8;
        if constexpr (KQ4) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw + row*SO_RAW_Q4_1 + 20*b;
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                *(uint32_t *) (t.K + row*SO_STRIDE_K + 32*b +      4*j) =  qs       & 0x0F0F0F0Fu;
                *(uint32_t *) (t.K + row*SO_STRIDE_K + 32*b + 16 + 4*j) = (qs >> 4) & 0x0F0F0F0Fu;
                if (j == 0) {
                    const half2 dm = *(const half2 *) blk;
                    t.d[b][row] = __half2float(__low2half(dm));
                    t.m[b][row] = __half2float(__high2half(dm));
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b & 1) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = (b & 1) ? 0 : p[2];
                const uint32_t q0 = (b & 1) ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = (b & 1) ? w1 : __funnelshift_r(w1, w2, 16);
                *(uint2 *) (t.K + row*SO_STRIDE_K + 32*b + 8*j) = make_uint2(q0, q1);
                if (j == 0) {
                    const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                    t.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                }
            }
        }
    }
}

template <int SNB, bool VQ4>
static __device__ __forceinline__ void so_s1_unpack_v(const char * raw, const int off, so_s1_vtile_t<SNB> & t) {
    const int j = threadIdx.x & 3, row0 = threadIdx.x >> 2;
    constexpr int n = SNB/8;
#pragma unroll
    for (int r = 0; r < n; ++r) {
        const int row = row0 + r*8;
        if constexpr (VQ4) {
            const half2 c1024 = __float2half2_rn(1024.0f);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw + row*SO_RAW_Q4_1 + 20*b;
                const half2 dm = *(const half2 *) blk;
                const half2 d2 = __low2half2(dm), m2 = __high2half2(dm);
                const uint32_t qs = *(const uint32_t *) (blk + 4 + 4*j);
                const uint32_t qlo = qs & 0x0F0F0F0Fu;
                const uint32_t qhi = (qs >> 4) & 0x0F0F0F0Fu;
                const uint32_t x0 = __byte_perm(qlo, 0x64646464u, 0x7170);
                const uint32_t x1 = __byte_perm(qlo, 0x64646464u, 0x7372);
                const uint32_t x2 = __byte_perm(qhi, 0x64646464u, 0x7170);
                const uint32_t x3 = __byte_perm(qhi, 0x64646464u, 0x7372);
                const half2 h0 = __hfma2(__hsub2(*(const half2 *) &x0, c1024), d2, m2);
                const half2 h1 = __hfma2(__hsub2(*(const half2 *) &x1, c1024), d2, m2);
                const half2 h2 = __hfma2(__hsub2(*(const half2 *) &x2, c1024), d2, m2);
                const half2 h3 = __hfma2(__hsub2(*(const half2 *) &x3, c1024), d2, m2);
                *(uint2 *) (t.V + row*SO_STRIDE_V + 32*b +      4*j) = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
                *(uint2 *) (t.V + row*SO_STRIDE_V + 32*b + 16 + 4*j) = make_uint2(*(const uint32_t *) &h2, *(const uint32_t *) &h3);
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = raw + row*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b & 1) + 8*j);
                const uint32_t w0 = p[0], w1 = p[1], w2 = (b & 1) ? 0 : p[2];
                const uint32_t dd = (*(const uint16_t *) blk)*0x10001u;
                const uint32_t q0 = (b & 1) ? w0 : __funnelshift_r(w0, w1, 16);
                const uint32_t q1 = (b & 1) ? w1 : __funnelshift_r(w1, w2, 16);
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qv = k < 2 ? q0 : q1;
                    const uint32_t x  = __byte_perm(qv ^ 0x80808080u, 0x64646464u, (k & 1) ? 0x7372 : 0x7170);
                    const half2    y  = __hmul2(__hsub2(*(const half2 *) &x, __float2half2_rn(1152.0f)), *(const half2 *) &dd);
                    h[k] = *(const uint32_t *) &y;
                }
                *(uint4 *) (t.V + row*SO_STRIDE_V + 32*b + 8*j) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

template <int SNB, bool KQ4, bool VQ4>
static __device__ __forceinline__ void so_attn_s1_impl(
        const so_query * Q, const char * K, const char * V, const int slot,
        float * parts, float2 * meta, const int n_rows, const float scale) {
    constexpr int ROW_K  = KQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int ROW_V  = VQ4 ? SO_ROW_Q4_1 : SO_ROW;
    constexpr int HOFF_K = KQ4 ? SO_RAW_Q4_1 : 128;
    constexpr int HOFF_V = VQ4 ? SO_RAW_Q4_1 : 128;

    __shared__ so_s1_smem_t<SNB, KQ4, VQ4> sm;

    const int lane  = threadIdx.x & 31;
    const int head  = blockIdx.z;
    const int row   = blockIdx.y;
    const int chunk = blockIdx.x;
    const int n_chunks = gridDim.x;

    const char * const Khead = K + HOFF_K*head;
    const char * const Vhead = V + HOFF_V*head;
    const int off = 8*head;

    const so_query & Qr = Q[row*2 + head];
    uint32_t q_s8[4][4];
    float qs[4][2];
    float q_qsum[4][2];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        *(uint4 *) q_s8[b] = Qr.q[0][b][lane];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            qs[b][i] = scale*SO_LOG2E*Qr.qs[b][lane/4 + 8*i];
            if constexpr (KQ4) {
                q_qsum[b][i] = Qr.qsum[b][lane/4 + 8*i];
            }
        }
    }

    float acc[SO_D/8][4] = {};
    float vmax[2] = { -INFINITY, -INFINITY };
    float vsum[2] = { 0.0f, 0.0f };

    const auto process_batch = [&](const int * cells, const int nvalid) {
        so_s1_gather<KQ4, SNB>(Khead, sm.raw, cells, nvalid, lane);
        cp_async_wait_all();
        __syncwarp();
        so_s1_unpack_k<SNB, KQ4>(sm.raw, off, sm.tile.kt);
        __syncwarp();
        so_s1_gather<VQ4, SNB>(Vhead, sm.raw, cells, nvalid, lane);

        union { float c[SNB/8][4]; uint32_t p[SNB/16][4]; } cp;
#pragma unroll
        for (int t = 0; t < SNB/8; ++t) {
            cp.c[t][0] = cp.c[t][1] = cp.c[t][2] = cp.c[t][3] = 0.0f;
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int t0 = 0; t0 < SNB/8; t0 += 2) {
                int s[2][4] = {};
                uint32_t k[4];
                so_ldmatrix<false>(k, sm.tile.kt.K + (8*t0 + (lane & 7) + 8*(lane >> 4))*SO_STRIDE_K + 32*b + 16*((lane >> 3) & 1));
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    so_mma_s8(s[t], q_s8[b], k + 2*t);
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float2 d = *(const float2 *) (sm.tile.kt.d[b] + 8*(t0 + t) + 2*(lane & 3));
                    if constexpr (KQ4) {
                        const float2 mm = *(const float2 *) (sm.tile.kt.m[b] + 8*(t0 + t) + 2*(lane & 3));
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float dx = (e & 1) ? d.y : d.x;
                            const float mx = (e & 1) ? mm.y : mm.x;
                            cp.c[t0 + t][e] += (dx*(float) s[t][e] + mx*q_qsum[b][e/2])*qs[b][e/2];
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            cp.c[t0 + t][e] += ((e & 1) ? d.y : d.x)*(float) s[t][e]*qs[b][e/2];
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SNB/8; ++t) {
            const int col = 8*t + 2*(lane & 3);
            const float m0 = col     < nvalid ? 0.0f : -INFINITY;
            const float m1 = col + 1 < nvalid ? 0.0f : -INFINITY;
            cp.c[t][0] += m0;
            cp.c[t][1] += m1;
            cp.c[t][2] += m0;
            cp.c[t][3] += m1;
        }

        float mx[2] = { vmax[0], vmax[1] };
#pragma unroll
        for (int t = 0; t < SNB/8; ++t) {
            mx[0] = fmaxf(mx[0], fmaxf(cp.c[t][0], cp.c[t][1]));
            mx[1] = fmaxf(mx[1], fmaxf(cp.c[t][2], cp.c[t][3]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 2));
            const float s = vmax[i] > -INFINITY ? exp2f(vmax[i] - mx[i]) : 0.0f;
            vmax[i] = mx[i];
            mx[i] = mx[i] > -INFINITY ? mx[i] - 4.0f : 0.0f;
            if (s != 1.0f) {
                vsum[i] *= s;
#pragma unroll
                for (int n = 0; n < SO_D/8; ++n) {
                    acc[n][2*i + 0] *= s;
                    acc[n][2*i + 1] *= s;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SNB/8; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float x = exp2f(cp.c[t][2*i + 0] - mx[i]);
                const float y = exp2f(cp.c[t][2*i + 1] - mx[i]);
                vsum[i] += x + y;
                cp.p[t/2][2*(t%2) + i] = so_pack(x, y);
            }
        }

        cp_async_wait_all();
        __syncwarp();
        so_s1_unpack_v<SNB, VQ4>(sm.raw, off, sm.tile.vt);
        __syncwarp();

#pragma unroll
        for (int n = 0; n < SO_D/8; n += 2) {
            uint32_t s[2][2] = {};
#pragma unroll
            for (int k = 0; k < SNB/16; ++k) {
                uint32_t v[4];
                so_ldmatrix<true>(v, sm.tile.vt.V + (16*k + (lane & 15))*SO_STRIDE_V + 8*(n + (lane >> 4)));
                so_mma_f16(s[0], cp.p[k], v);
                so_mma_f16(s[1], cp.p[k], v + 2);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 x = so_unpack(s[u][i]);
                    acc[n + u][2*i + 0] += x.x;
                    acc[n + u][2*i + 1] += x.y;
                }
            }
        }
    };

    const int m = g_s1_rcnt[slot][row];
    const int q = m/n_chunks, r = m - q*n_chunks;
    const int start = chunk*q + (chunk < r ? chunk : r);
    const int end = start + q + (chunk < r ? 1 : 0);
    const int * const cells = g_s1_cells[slot] + g_s1_roff[slot][row];
    for (int i = start; i < end; i += SNB) {
        const int nv = end - i < SNB ? end - i : SNB;
        __syncwarp();
        process_batch(cells + i, nv);
    }

    const int64_t i0 = ((int64_t) chunk*n_rows + row)*2*SO_HEADS + head*SO_HEADS + lane/4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sum = vsum[i] + __shfl_xor_sync(0xFFFFFFFF, vsum[i], 1);
        const float all = sum     + __shfl_xor_sync(0xFFFFFFFF, sum,     2);
        if ((lane & 3) == 0) {
            meta[i0 + 8*i] = make_float2(vmax[i], all);
        }
#pragma unroll
        for (int n = 0; n < SO_D/8; ++n) {
            *(float2 *) (parts + (i0 + 8*i)*SO_D + 8*n + 2*(lane & 3)) = make_float2(acc[n][2*i], acc[n][2*i+1]);
        }
    }
}

template <bool KQ4, bool VQ4, int SNB>
__launch_bounds__(32, 12)
static __global__ void smallops_attn_q8blk_s1_maskfree(
        const so_query * Q, const char * K, const char * V, const int slot,
        float * parts, float2 * meta, const int n_rows, const float scale) {
    so_attn_s1_impl<SNB, KQ4, VQ4>(Q, K, V, slot, parts, meta, n_rows, scale);
}

// sums the parts of head i, undoes the Hadamard rotation of V and applies the sigmoid gate: r = H(VKQ)*sigmoid(gate)
template <bool gated>
static __device__ __forceinline__ void so_combine(
        const float4 * parts, const float2 * meta, const float4 * gate, const int i, const int n_heads, const int n_chunks, const int lane, float * r) {
    float4 g = {};
    if constexpr (gated) {
        g = gate[i*32 + lane];
    }
    // sums relative to the largest KQ so far
    float mx  = -FLT_MAX;
    float sum = 0.0f;
    r[0] = r[1] = r[2] = r[3] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < n_chunks; ++c) {
        const float2 ms = meta [ (int64_t) c*n_heads + i];
        const float4 x  = parts[((int64_t) c*n_heads + i)*32 + lane];
        const float  m1 = fmaxf(mx, ms.x);
        const float  s0 = exp2f(mx   - m1);
        const float  s1 = exp2f(ms.x - m1);
        mx   = m1;
        sum  = s0*sum  + s1*ms.y;
        r[0] = s0*r[0] + s1*x.x;
        r[1] = s0*r[1] + s1*x.y;
        r[2] = s0*r[2] + s1*x.z;
        r[3] = s0*r[3] + s1*x.w;
    }
    const float scale = 1.0f/(sum != 0.0f ? sum : 1.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        r[k] *= scale;
    }
    so_fwht<SO_ROT_V>(r, lane);
    if constexpr (gated) {
        r[0] *= 1.0f/(1.0f + expf(-g.x));
        r[1] *= 1.0f/(1.0f + expf(-g.y));
        r[2] *= 1.0f/(1.0f + expf(-g.z));
        r[3] *= 1.0f/(1.0f + expf(-g.w));
    }
}

// one head per warp
template <bool gated>
__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine(
        const float4 * parts, const float2 * meta, const float4 * gate, float4 * dst, const int n_heads, const int n_chunks) {
    const int lane = threadIdx.x % 32;
    const int i    = blockIdx.x*8 + threadIdx.x/32;
    if (i < n_heads) {
        float r[4];
        so_combine<gated>(parts, meta, gate, i, n_heads, n_chunks, lane, r);
        dst[i*32 + lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
}

// Number of cache chunks (gridDim.x) for the attention kernels. The blocks
// per chunk are the actual grid: 2 K/V heads (gridDim.z) times the query-row
// groups of the launched attn_w, so the target must be divided by that count,
// not by the W=4 reference groups: with W=16 the old formula under-split by
// up to 4x and left most of the device idle. GLIMMER_SM86_CHUNKS=0 restores
// the old W=4-based formula for A/B benchmarking (default: enabled).
// parts/meta are pool-allocated from this same n_chunks in so_fuse_attn()
// (smallops.cu), and the combine kernel takes n_chunks as a parameter, so
// raising n_chunks cannot overflow a fixed buffer; the clamp to n_batches
// keeps every chunk non-empty (k_beg < k_end in the kernels).
static int so_attn_chunks(const int n_rows, const int n_batches, const int attn_w, const int device_nsm = 82) {
    if (n_batches <= 0) {
        return 1;
    }
    static const bool sm86_chunks = [] {
        const char * e = getenv("GLIMMER_SM86_CHUNKS");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool dynamic_nsm = [] {
        const char * e = getenv("GLIMMER_SM89_ATTN");
        return e == nullptr || atoi(e) != 0;
    }();
    const int nsm = dynamic_nsm && device_nsm > 0 ? device_nsm : 82;
    const int blocks_1w = dynamic_nsm ? nsm : 80;
    const int blocks_2w = dynamic_nsm ? 2*nsm : 160;
    if (!sm86_chunks || attn_w <= SO_W || attn_w == 8) {
        // two blocks fit on an SM, but more chunks also mean more partial sums to write and add up
        const int ref_groups = 2*((n_rows + SO_W - 1)/SO_W);
        const int blocks = ref_groups*n_batches >= 6*blocks_1w ? blocks_2w : blocks_1w;
        return std::max(1, std::min(n_batches, std::max(5, blocks/ref_groups)));
    }
    // W=16 uses one block per SM; scale decode/concurrency chunks with actual device SM count
    // (82 SMs on RTX 3090 -> 20/164, 128 SMs on RTX 4090 -> 32/256).
    const int groups = 2*((n_rows + attn_w - 1)/attn_w); // blocks per chunk, gridDim.y * gridDim.z
    if (attn_w == 16) {
        if (n_rows >= 256) {
            // prefill: groups already fill the device, combine overhead of extra chunks costs more
            static const int prefill_chunks = [] {
                const char * e = getenv("GLIMMER_SM86_PREFILL_CHUNKS");
                return e && e[0] ? atoi(e) : 0;
            }();
            if (prefill_chunks > 0) {
                return std::max(1, std::min(n_batches, prefill_chunks));
            }
            return 1;
        }
        if (n_rows <= 128) {
            const int min_chunks = dynamic_nsm ? std::max(20, nsm/4) : 20;
            return std::max(1, std::min(n_batches, std::max(min_chunks, blocks_1w/groups)));
        }
        return std::max(1, std::min(n_batches, (2*nsm + groups - 1)/groups));
    }
    const int target_blocks = 2*nsm;
    const int n_chunks = (target_blocks + groups - 1)/groups;
    return std::max(1, std::min(n_batches, n_chunks));
}

// Chunk count for the sparse per-row attention kernel: 32-cell halves are split so that the
// grid (n_chunks * n_rows * 2 warps) fills all device SMs with near-equal blocks per SM.
// GLIMMER_S1_CHUNKS fixes the chunk count and GLIMMER_S1_TARGET sets the target block count.
static int so_s1_chunks(const int n_rows, const int n_batches, const int device_nsm = 82) {
    const int n_half = 2*n_batches;
    if (n_half <= 0) {
        return 1;
    }
    static const int forced = [] {
        const char * e = getenv("GLIMMER_S1_CHUNKS");
        return e && e[0] ? atoi(e) : 0;
    }();
    if (forced > 0) {
        return std::max(1, std::min(n_half, forced));
    }
    static const int target_env = [] {
        const char * e = getenv("GLIMMER_S1_TARGET");
        return e && e[0] ? atoi(e) : 0;
    }();
    static const bool dynamic_nsm = [] {
        const char * e = getenv("GLIMMER_SM89_ATTN");
        return e == nullptr || atoi(e) != 0;
    }();
    const int nsm = dynamic_nsm && device_nsm > 0 ? device_nsm : 82;
    const int target = target_env > 0 ? target_env : 8*nsm;
    const int groups = 2*n_rows;
    const int n_chunks = target / groups;
    return std::max(1, std::min(n_half, n_chunks));
}
