#pragma once

#include "smallops-fattn.cuh"

struct so_rope_params {
    const int32_t * pos; // nullptr: no rope
    float theta_scale;
    float freq_scale;
    float attn_factor;
};

// x -> one q8_0 head row of 4 blocks, thread l holds values 4*l .. 4*l + 3
static __device__ __forceinline__ void so_store_q8_0(const float * x, char * dst, const int lane) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int h = 1; h < 8; h *= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, h));
    }
    const float d  = amax / 127;
    const float id = d ? 1.0f / d : 0.0f;

    char * blk = dst + 34 * (lane / 8);
    const int j = lane % 8;
    uint32_t q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        q |= (uint32_t) ((int) roundf(x[k] * id) & 0xFF) << (8 * k);
    }
    ((uint16_t *) (blk + 2 + 4 * j))[0] = q;
    ((uint16_t *) (blk + 2 + 4 * j))[1] = q >> 16;
    if (j == 0) {
        *(half *) blk = __float2half(d);
    }
}

// x -> lossless 2-plane INT8 MMA fragments of one query head (16-bit precision)
static __device__ __forceinline__ void so_store_query(const float * x, so_query & q, const int head, const int lane) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    const float inv = amax > 0.0f ? 32512.0f / amax : 0.0f;
    uint32_t hi = 0, lo = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = __float2int_rn(x[e] * inv);
        const int h = (n + 128) >> 8;
        hi |= (uint32_t) (h & 0xFF) << (8 * e);
        lo |= (uint32_t) (n & 0xFF) << (8 * e);
    }
    const int k = lane / 4, thread = (head % 8) * 4 + lane % 4, word = 2 * (k % 2) + head / 8;
    ((uint32_t *) &q.q[0][k / 2][thread])[word] = hi;
    ((uint32_t *) &q.q[1][k / 2][thread])[word] = lo;
    if (lane == 0) {
        q.s[head] = amax * (1.0f / 32512.0f);
    }
}

// One warp per 128-elem head vector (36 per query row: 32 Q, 2 K, 2 V).
// Q: RMS norm * wq -> RoPE -> Hadamard -> 2-plane query; K: RMS norm * wk -> RoPE -> Hadamard -> q8_0; V: Hadamard -> q8_0.
__launch_bounds__(256, 1)
static __global__ void smallops_qkv(
        const float4 * q, const float4 * k, const float4 * v, const float4 * wq, const float4 * wk,
        so_query * q_out, char * k_cache, char * v_cache, const int64_t * k_idxs, const int64_t * v_idxs,
        const so_rope_params rope, const float eps, const int n_vec) {
    const int lane = threadIdx.x % 32;
    const int i    = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= n_vec) {
        return;
    }
    const int  row  = i / (2 * SO_HEADS + 4);
    const int  h    = i % (2 * SO_HEADS + 4);
    const bool is_v = h >= 2 * SO_HEADS + 2;
    const bool is_k = h >= 2 * SO_HEADS && !is_v;
    const int  head = is_v ? h - 2 * SO_HEADS - 2 : is_k ? h - 2 * SO_HEADS : h;

    const float4 * src = (is_v ? v : is_k ? k : q) + (row * (is_v || is_k ? 2 : 2 * SO_HEADS) + head) * 32 + lane;
    const float4  x4  = *src;
    const float4  w   = (is_k ? wk : wq)[lane];
    const int64_t idx = (is_v ? v_idxs : k_idxs)[row];
    const int32_t pos = rope.pos ? rope.pos[row] : 0;
    float x[4] = { x4.x, x4.y, x4.z, x4.w };

    if (is_v) {
        so_fwht<SO_ROT_V>(x, lane);
        so_store_q8_0(x, v_cache + idx * SO_ROW + head * (SO_ROW / 2), lane);
        return;
    }

    float sum = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
    }
    const float s = rsqrtf(sum / SO_D + eps);
    x[0] = s * x[0] * w.x;
    x[1] = s * x[1] * w.y;
    x[2] = s * x[2] * w.z;
    x[3] = s * x[3] * w.w;

    if (rope.pos) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float theta = rope.freq_scale * (pos * powf(rope.theta_scale, (float) (2 * lane + j / 2)));
            const float c  = cosf(theta) * rope.attn_factor;
            const float sn = sinf(theta) * rope.attn_factor;
            const float x0 = x[j], x1 = x[j + 1];
            x[j]     = x0 * c  - x1 * sn;
            x[j + 1] = x0 * sn + x1 * c;
        }
    }
    so_fwht<SO_ROT_K>(x, lane);
    if (is_k) {
        so_store_q8_0(x, k_cache + idx * SO_ROW + head * (SO_ROW / 2), lane);
    } else {
        so_store_query(x, q_out[row * 2 + head / SO_HEADS], head % SO_HEADS, lane);
    }
}

// dst = tanh(x * s1 * s2) * s3: logit scale + softcap
static __global__ void smallops_softcap(const float4 * x, float4 * dst, const float s1, const float s2, const float s3, const int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        dst[i] = make_float4(tanhf(v.x * s1 * s2) * s3, tanhf(v.y * s1 * s2) * s3, tanhf(v.z * s1 * s2) * s3, tanhf(v.w * s1 * s2) * s3);
    }
}

// sum = rms_norm(x)*w1 + res, out = rms_norm(sum)*w2, one block per row
__launch_bounds__(1024, 1)
static __global__ void smallops_norm_add_norm(
        const float4 * x, const float4 * w1, const float4 * res, const float4 * w2, float4 * sum, float4 * out,
        const float eps1, const float eps2, const int n4) {
    constexpr int vpt = 2;
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x * n4;
    __shared__ float s_sum[2][32];

    const auto sqr = [](const float4 & a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; };

    float4 a[vpt], r[vpt], f1[vpt], f2[vpt];
    float  t = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024 * k; i < n4) {
            a[k] = x[row + i];
            r[k] = res[row + i];
            f1[k] = w1[i];
            t += sqr(a[k]);
        }
    }
    t = block_reduce<block_reduce_method::SUM, 1024>(t, s_sum[0]);
    const float s1 = rsqrtf(t / (4 * n4) + eps1);

    t = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024 * k; i < n4) {
            const float4 w = f1[k];
            f2[k] = w2[i];
            a[k] = make_float4(s1 * a[k].x * w.x + r[k].x, s1 * a[k].y * w.y + r[k].y, s1 * a[k].z * w.z + r[k].z, s1 * a[k].w * w.w + r[k].w);
            sum[row + i] = a[k];
            t += sqr(a[k]);
        }
    }
    t = block_reduce<block_reduce_method::SUM, 1024>(t, s_sum[1]);
    const float s2 = rsqrtf(t / (4 * n4) + eps2);
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024 * k; i < n4) {
            const float4 w = f2[k];
            out[row + i] = make_float4(s2 * a[k].x * w.x, s2 * a[k].y * w.y, s2 * a[k].z * w.z, s2 * a[k].w * w.w);
        }
    }
}
