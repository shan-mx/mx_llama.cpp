#pragma once

// Standalone INT8-MMA (m16n8k32.s8.s8) per-256-unit activation quantization primitives (Ampere / Ada / Blackwell).
// Used by soa-repack.cu (SoA quantized decode/prefill, Q8_0 p2 Split-K, fused SwiGLU)
// and smallops fusion kernels (zero FP32 round-trips, optional fused Rank-1 LoRA A dot).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct __align__(16) u4_act_p2_q {
    uint4 q[4][32];
};

struct __align__(16) u4_act_p2_s {
    float4 s[4];   // [t=0..3]: {scale_2t, scale_2t+1, sum_2t, sum_2t+1}
    float2 la[4];  // [t=0..3]: {lora_a_dot_2t, lora_a_dot_2t+1}
};

static __device__ __forceinline__ int u4_offset(const int lane) {
    return (lane / 8) * 64 + ((lane / 4) % 2) * 16 + (lane % 4) * 4;
}

static __device__ __forceinline__ uint32_t u4_pack_s8x4(const int * q) {
    return ((uint32_t) (q[0] & 0xFF)) | ((uint32_t) (q[1] & 0xFF) << 8) |
           ((uint32_t) (q[2] & 0xFF) << 16) | ((uint32_t) (q[3] & 0xFF) << 24);
}

static __device__ __forceinline__ void u4_mma_s8(
        int (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Warp-level helper: quantize 256 values of one column (v[0..7] at u4_offset(lane) and +32, scaled by `scale`)
// directly into u4_act_p2_q + u4_act_p2_s (+ optional lora_a_u dot product).
static __device__ __forceinline__ void u4_quant_p2_warp(
        const float (&v)[8], const float scale, const float * __restrict__ lora_a_u,
        u4_act_p2_q & aq_out, u4_act_p2_s & as_out, const int n, const bool valid) {
    const int lane = threadIdx.x;
    const int j    = lane >> 3;
    const int word = (lane >> 2) & 1;
    const int t    = lane & 3;

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }

    const float s  = scale * (amax * (1.0f / 127.0f));
    const float is = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * is)));
        sum += q[i];
    }

    float la = 0.0f;
    if (lora_a_u && valid) {
        const float * lap = lora_a_u + u4_offset(lane);
        const float4 a0 = *(const float4 *) lap;
        const float4 a1 = *(const float4 *) (lap + 32);
        la = (v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w +
              v[4] * a1.x + v[5] * a1.y + v[6] * a1.z + v[7] * a1.w) * scale;
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
        if (lora_a_u) {
            la += __shfl_xor_sync(0xFFFFFFFF, la, o);
        }
    }

    const uint32_t q0 = u4_pack_s8x4(q);
    const uint32_t q1 = u4_pack_s8x4(q + 4);
    const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFF, q0, 4);
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFF, q1, 4);

    uint2 * yq = (uint2 *) &aq_out.q[j][n * 4 + t];
    if (word == 0) {
        yq[0] = make_uint2(q0, p0);
    } else {
        yq[1] = make_uint2(p1, q1);
    }

    if (lane == 0) {
        float * s01 = (float *) &as_out.s[n >> 1] + (n & 1);
        s01[0] = s;
        s01[2] = s * (float) sum;
        if (lora_a_u) {
            ((float *) as_out.la)[n] = la;
        }
    }
}

// Standalone quantizer: FP32 activations [ncol, nu*256] -> u4_act_p2_q + u4_act_p2_s (+ optional lora_a dot).
// When aligned == true (hot path), x and stride must be 16-byte aligned for float4 loads.
// When aligned == false, falls back to 4-byte scalar loads with zero extra scratch memory.
template <bool aligned = true>
static __global__ void __launch_bounds__(256) u4_quantize_p2(
        const float * __restrict__ x, const int64_t stride, const float * __restrict__ lora_a,
        u4_act_p2_q * __restrict__ aq, u4_act_p2_s * __restrict__ as,
        const int nu, const int ncg_total, const int ncol) {
    const int u    = blockIdx.x;
    const int cg   = blockIdx.y;
    const int n    = threadIdx.y;
    const int c    = cg * 8 + n;
    const int lane = threadIdx.x;

    float v[8] = {};
    if (c < ncol) {
        const float * xp = x + (int64_t) c * stride + (int64_t) u * 256 + u4_offset(lane);
        if constexpr (aligned) {
            ((float4 *) v)[0] = *(const float4 *) xp;
            ((float4 *) v)[1] = *(const float4 *) (xp + 32);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]     = xp[i];
                v[4 + i] = xp[32 + i];
            }
        }
    }
    const int64_t out_idx = (int64_t) u * ncg_total + cg;
    u4_quant_p2_warp(v, 1.0f, lora_a ? (lora_a + (int64_t) u * 256) : nullptr, aq[out_idx], as[out_idx], n, c < ncol);
}
