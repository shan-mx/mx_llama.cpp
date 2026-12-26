#pragma once

// Lossless 2-plane FlashAttention directly on q8_0 KV cache (Ampere / Ada / Blackwell):
// 2 K/V heads per row, 16 query heads per K/V head, head size 128.
// Q is quantized into two signed INT8 planes (16-bit precision: 256*q_hi + q_lo) against stored INT8 K.
// Supports both dense F16 masks and zero-VRAM packed compact (seq_id << 23 | pos) mask-free mode
// with empty-block skipping (GLIMMER_MASKFREE_SKIP).

#include "common.cuh"
#include "cp-async.cuh"

#include <algorithm>
#include <cfloat>

#define SO_D        128
#define SO_ROT_K    128
#define SO_ROT_V    64
#define SO_HEADS    16
#define SO_ROW      272             // 2 heads * 4 q8_0 blocks * 34 B
#define SO_RAW      144             // 136 B padded to 16 B units
#define SO_NB       64              // cache rows per softmax batch
#define SO_STRIDE_K (SO_D + 16)
#define SO_STRIDE_V (SO_D + 8)
#define SO_LOG2E    1.4426950408889634f
#define SO_W        4

static __device__ __forceinline__ void so_mma_s8(int * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void so_mma_f16(uint32_t * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool trans>
static __device__ __forceinline__ void so_ldmatrix(uint32_t * b, const void * p) {
    const unsigned int ptr = ggml_cuda_cvta_generic_to_shared((void *) p);
    if constexpr (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    }
}

static __device__ __forceinline__ uint32_t so_pack(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ float2 so_unpack(const uint32_t x) {
    return __half22float2(*(const half2 *) &x);
}

template <int N>
static __device__ __forceinline__ void so_fwht(float * r, const int lane) {
    const float a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
    constexpr float scale = N == 64 ? 0.125f : 0.08838834764831845f; // 1/sqrt(N)
    r[0] = scale * (a + c);
    r[1] = scale * (b + d);
    r[2] = scale * (a - c);
    r[3] = scale * (b - d);
#pragma unroll
    for (int h = 1; h < N / 4; h *= 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, r[k], h);
            r[k] = (lane & h) == 0 ? r[k] + o : o - r[k];
        }
    }
}

struct so_tile_t {
    __align__(16) int8_t K[SO_NB * SO_STRIDE_K];
    __align__(16) half   V[SO_NB * SO_STRIDE_V];
    __align__(16) float  d[4][SO_NB];
};

// 16 query heads of one row and K/V head as 2 signed INT8 planes: value = (256*q[0] + q[1]) * s.
struct so_query {
    uint4 q[2][4][32];
    float s[16];
};

template <int W>
static __device__ __forceinline__ void so_fetch_q8_0(const char * src, char * raw) {
    const int tid = threadIdx.x;
    const unsigned int dst0 = ggml_cuda_cvta_generic_to_shared(raw);
    const unsigned int dst  = dst0 + (tid / 8) * SO_RAW + 16 * (tid % 8);
    const char       * src1 = src  + (tid / 8) * SO_ROW + 16 * (tid % 8);
#pragma unroll
    for (int k = 0; k < SO_NB / (4 * W); ++k) {
        cp_async_cg_16<0>(dst + k * 4 * W * SO_RAW, src1 + k * 4 * W * SO_ROW);
    }
    if (tid < SO_NB) {
        cp_async_cg_16<0>(dst0 + tid * SO_RAW + 128, src + tid * SO_ROW + 128);
    }
}

template <int W>
static __device__ __forceinline__ void so_unpack_q8_0(const char * raw_K, const char * raw_V, const int off, so_tile_t & tile) {
    constexpr int n = SO_NB / (8 * W);
    const int j = threadIdx.x % 4, row0 = threadIdx.x / 4;
    uint32_t w[2][n][4][3];
    uint16_t d[2][n][4];
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
        for (int r = 0; r < n; ++r) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = (kv ? raw_V : raw_K) + (row0 + r * 8 * W) * SO_RAW + off + 34 * b;
                const uint32_t * p = (const uint32_t *) (blk + 2 * (b % 2) + 8 * j);
                w[kv][r][b][0] = p[0];
                w[kv][r][b][1] = p[1];
                w[kv][r][b][2] = b % 2 ? 0 : p[2];
                d[kv][r][b]    = *(const uint16_t *) blk;
            }
        }
    }
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
        for (int r = 0; r < n; ++r) {
            const int row = row0 + r * 8 * W;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t * p = w[kv][r][b];
                const uint32_t q[2] = {
                    b % 2 ? p[0] : __funnelshift_r(p[0], p[1], 16),
                    b % 2 ? p[1] : __funnelshift_r(p[1], p[2], 16)
                };
                const uint32_t dd = d[kv][r][b] * 0x10001u;
                if (kv == 0) {
                    *(uint2 *) (tile.K + row * SO_STRIDE_K + 32 * b + 8 * j) = make_uint2(q[0], q[1]);
                    if (j == 0) {
                        tile.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                    }
                    continue;
                }
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t x = __byte_perm(q[k / 2] ^ 0x80808080u, 0x64646464u, k % 2 ? 0x7372 : 0x7170);
                    const half2    y = __hmul2(__hsub2(*(const half2 *) &x, __float2half2_rn(1152.0f)), *(const half2 *) &dd);
                    h[k] = *(const uint32_t *) &y;
                }
                *(uint4 *) (tile.V + row * SO_STRIDE_V + 32 * b + 8 * j) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

static __device__ __forceinline__ void so_maskfree_bits(
        const int32_t * kv_pos, const int kb, const int lane, const int32_t q_s, const int32_t q_p, const int n_swa,
        uint32_t & keep_lo, uint32_t & keep_hi) {
    const int32_t * kp = kv_pos + kb * SO_NB + 2 * lane;
    const int32_t p0 = __ldg(kp);
    const int32_t p1 = __ldg(kp + 1);
    const int32_t kv_p0 = p0 & 0x7FFFFF, kv_p1 = p1 & 0x7FFFFF;
    const bool k0 = p0 >= 0 && (p0 >> 23) == q_s && kv_p0 <= q_p && (n_swa <= 0 || q_p - kv_p0 < n_swa);
    const bool k1 = p1 >= 0 && (p1 >> 23) == q_s && kv_p1 <= q_p && (n_swa <= 0 || q_p - kv_p1 < n_swa);
    keep_lo = __ballot_sync(0xFFFFFFFFu, k0);
    keep_hi = __ballot_sync(0xFFFFFFFFu, k1);
}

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

template <int W, bool MASKFREE>
static __device__ __forceinline__ void so_attn_impl(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale,
        const int32_t * kv_pos, const int32_t * q_pos, const int n_swa, const int skip_empty) {
    const int lane = threadIdx.x % 32;
    const int head = blockIdx.z;
    const int row  = blockIdx.y * W + threadIdx.x / 32;
    const bool active = row < n_rows;

    int32_t q_s = 0, q_p = 0;
    if constexpr (MASKFREE) {
        const int32_t qp = q_pos[active ? row : 0];
        q_s = qp >> 23;
        q_p = qp & 0x7FFFFF;
    } else {
        (void) kv_pos; (void) q_pos; (void) n_swa; (void) skip_empty;
    }

    __shared__ __align__(16) char raw_K[SO_NB * SO_RAW];
    __shared__ __align__(16) char raw_V[SO_NB * SO_RAW];
    __shared__ so_tile_t tile;

    const int off   = 8 * head;
    const int k_beg = (int64_t) n_batches * blockIdx.x       / gridDim.x;
    const int k_end = (int64_t) n_batches * (blockIdx.x + 1) / gridDim.x;

    K += 128 * head;
    V += 128 * head;
    if constexpr (!MASKFREE) {
        mask += (active ? row : 0) * mask_stride;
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
        so_fetch_q8_0<W>(K + (int64_t) k * SO_NB * SO_ROW, raw_K);
        so_fetch_q8_0<W>(V + (int64_t) k * SO_NB * SO_ROW, raw_V);
    };
    if (kb < k_end) {
        fetch_kb(kb);
    }

    half2 m[SO_NB / 8] = {};
    const auto load_mask = [&](const int k) {
#pragma unroll
        for (int t = 0; t < SO_NB / 8; ++t) {
            m[t] = *(const half2 *) (mask + k * SO_NB + 8 * t + 2 * (lane % 4));
        }
    };
    if constexpr (!MASKFREE) {
        load_mask(kb);
    }

    uint32_t q_hi[4][4];
    uint32_t q_lo[4][4];
    float    q_scale[2];
    {
        const so_query & Qr = Q[(active ? row : 0) * 2 + head];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            *(uint4 *) q_hi[b] = Qr.q[0][b][lane];
            *(uint4 *) q_lo[b] = Qr.q[1][b][lane];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            q_scale[i] = scale * SO_LOG2E * Qr.s[lane / 4 + 8 * i];
        }
    }

    float acc[SO_D / 8][4] = {};
    float vmax[2] = { -INFINITY, -INFINITY };
    float vsum[2] = { 0.0f, 0.0f };

    for (; kb < k_end; ) {
        cp_async_wait_all();
        __syncthreads();
        so_unpack_q8_0<W>(raw_K, raw_V, off, tile);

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

        float c[SO_NB / 8][4] = {};
        uint32_t keep_lo = 0, keep_hi = 0;
        if constexpr (MASKFREE) {
            so_maskfree_bits(kv_pos, kb, lane, q_s, q_p, n_swa, keep_lo, keep_hi);
            if (skip_empty && (keep_lo | keep_hi) == 0) {
                kb = next_kb;
                continue;
            }
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int t0 = 0; t0 < SO_NB / 8; t0 += 2) {
                int hi[2][4] = {}, lo[2][4] = {};
                uint32_t k[4];
                so_ldmatrix<false>(k, tile.K + (8 * t0 + lane % 8 + 8 * (lane / 16)) * SO_STRIDE_K + 32 * b + 16 * ((lane / 8) % 2));
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    so_mma_s8(hi[t], q_hi[b], k + 2 * t);
                    so_mma_s8(lo[t], q_lo[b], k + 2 * t);
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float2 d = *(const float2 *) (tile.d[b] + 8 * (t0 + t) + 2 * (lane % 4));
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        c[t0 + t][e] += (e % 2 ? d.y : d.x) * (float) ((hi[t][e] << 8) + lo[t][e]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SO_NB / 8; ++t) {
            if constexpr (MASKFREE) {
                const int bit = 4 * t + (lane & 3);
                const float m0 = (keep_lo >> bit) & 1u ? 0.0f : -INFINITY;
                const float m1 = (keep_hi >> bit) & 1u ? 0.0f : -INFINITY;
                c[t][0] = c[t][0] * q_scale[0] + m0;
                c[t][1] = c[t][1] * q_scale[0] + m1;
                c[t][2] = c[t][2] * q_scale[1] + m0;
                c[t][3] = c[t][3] * q_scale[1] + m1;
            } else {
                const float2 mf = __half22float2(m[t]);
                c[t][0] = c[t][0] * q_scale[0] + SO_LOG2E * mf.x;
                c[t][1] = c[t][1] * q_scale[0] + SO_LOG2E * mf.y;
                c[t][2] = c[t][2] * q_scale[1] + SO_LOG2E * mf.x;
                c[t][3] = c[t][3] * q_scale[1] + SO_LOG2E * mf.y;
            }
        }
        if constexpr (!MASKFREE) {
            if (kb + 1 < k_end) {
                load_mask(kb + 1);
            }
        }

        float mx[2] = { vmax[0], vmax[1] };
#pragma unroll
        for (int t = 0; t < SO_NB / 8; ++t) {
            mx[0] = fmaxf(mx[0], fmaxf(c[t][0], c[t][1]));
            mx[1] = fmaxf(mx[1], fmaxf(c[t][2], c[t][3]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 2));
            const float s = vmax[i] > -INFINITY ? exp2f(vmax[i] - mx[i]) : 0.0f;
            vmax[i] = mx[i];
            mx[i]   = mx[i] > -INFINITY ? mx[i] - 4.0f : 0.0f;
            if (s != 1.0f) {
                vsum[i] *= s;
#pragma unroll
                for (int n = 0; n < SO_D / 8; ++n) {
                    acc[n][2 * i + 0] *= s;
                    acc[n][2 * i + 1] *= s;
                }
            }
        }

        uint32_t p[SO_NB / 16][4];
#pragma unroll
        for (int t = 0; t < SO_NB / 8; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float x = exp2f(c[t][2 * i + 0] - mx[i]);
                const float y = exp2f(c[t][2 * i + 1] - mx[i]);
                vsum[i] += x + y;
                p[t / 2][2 * (t % 2) + i] = so_pack(x, y);
            }
        }

#pragma unroll
        for (int n = 0; n < SO_D / 8; n += 2) {
            uint32_t s[2][2] = {};
#pragma unroll
            for (int k = 0; k < SO_NB / 16; ++k) {
                uint32_t v[4];
                so_ldmatrix<true>(v, tile.V + (16 * k + lane % 16) * SO_STRIDE_V + 8 * (n + lane / 16));
                so_mma_f16(s[0], p[k], v);
                so_mma_f16(s[1], p[k], v + 2);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 x = so_unpack(s[u][i]);
                    acc[n + u][2 * i + 0] += x.x;
                    acc[n + u][2 * i + 1] += x.y;
                }
            }
        }
        kb = next_kb;
    }

    if (!active) {
        return;
    }
    const int64_t i0 = ((int64_t) blockIdx.x * n_rows + row) * 2 * SO_HEADS + head * SO_HEADS + lane / 4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sum = vsum[i] + __shfl_xor_sync(0xFFFFFFFF, vsum[i], 1);
        const float all = sum     + __shfl_xor_sync(0xFFFFFFFF, sum,     2);
        if (lane % 4 == 0) {
            meta[i0 + 8 * i] = make_float2(vmax[i], all);
        }
#pragma unroll
        for (int n = 0; n < SO_D / 8; ++n) {
            *(float2 *) (parts + (i0 + 8 * i) * SO_D + 8 * n + 2 * (lane % 4)) = make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
        }
    }
}

template <int W>
__launch_bounds__(32 * W, 8 / W)
static __global__ void smallops_attn(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale) {
    so_attn_impl<W, false>(Q, K, V, mask, mask_stride, parts, meta, n_rows, n_batches, scale, nullptr, nullptr, 0, 0);
}

template <int W>
__launch_bounds__(32 * W, 8 / W)
static __global__ void smallops_attn_maskfree(
        const so_query * Q, const char * K, const char * V, const int32_t * kv_pos, const int32_t * q_pos, const int n_swa,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale, const int skip_empty) {
    so_attn_impl<W, true>(Q, K, V, nullptr, 0, parts, meta, n_rows, n_batches, scale, kv_pos, q_pos, n_swa, skip_empty);
}

template <bool gated>
static __device__ __forceinline__ void so_combine(
        const float4 * parts, const float2 * meta, const float4 * gate,
        const int i, const int n_heads, const int n_chunks, const int lane, float * r) {
    float4 g;
    if constexpr (gated) {
        g = gate[i * 32 + lane];
    }
    float mx = -INFINITY, sum = 0.0f;
    r[0] = r[1] = r[2] = r[3] = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float2 m = meta[(int64_t) k * n_heads + i];
        if (m.y == 0.0f) {
            continue;
        }
        const float4 x  = parts[((int64_t) k * n_heads + i) * 32 + lane];
        const float  n  = fmaxf(mx, m.x);
        const float  s0 = mx  > -INFINITY ? exp2f(mx  - n) : 0.0f;
        const float  s1 = m.x > -INFINITY ? exp2f(m.x - n) : 0.0f;
        mx  = n;
        sum = s0 * sum + s1 * m.y;
        r[0] = s0 * r[0] + s1 * x.x;
        r[1] = s0 * r[1] + s1 * x.y;
        r[2] = s0 * r[2] + s1 * x.z;
        r[3] = s0 * r[3] + s1 * x.w;
    }
    const float scale = 1.0f / (sum != 0.0f ? sum : 1.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        r[k] *= scale;
    }
    so_fwht<SO_ROT_V>(r, lane);
    if constexpr (gated) {
        r[0] *= 1.0f / (1.0f + expf(-g.x));
        r[1] *= 1.0f / (1.0f + expf(-g.y));
        r[2] *= 1.0f / (1.0f + expf(-g.z));
        r[3] *= 1.0f / (1.0f + expf(-g.w));
    }
}

template <bool gated>
__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine(
        const float4 * parts, const float2 * meta, const float4 * gate, float4 * dst, const int n_heads, const int n_chunks) {
    const int lane = threadIdx.x % 32;
    const int i    = blockIdx.x * 8 + threadIdx.x / 32;
    if (i < n_heads) {
        float r[4];
        so_combine<gated>(parts, meta, gate, i, n_heads, n_chunks, lane, r);
        dst[i * 32 + lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
}

// Dynamic SM-aware chunk splitting (128 SMs on RTX 4090 -> 128/256 target blocks).
static int so_attn_chunks(const int n_rows, const int n_batches, const int device_nsm) {
    if (n_batches <= 0) {
        return 1;
    }
    const int nsm        = device_nsm > 0 ? device_nsm : 128;
    const int ref_groups = 2 * ((n_rows + SO_W - 1) / SO_W);
    const int blocks     = ref_groups * n_batches >= 6 * nsm ? 2 * nsm : nsm;
    return std::max(1, std::min(n_batches, blocks / ref_groups));
}
