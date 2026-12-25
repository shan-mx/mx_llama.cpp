#pragma once

// Conversion of uniform Q4_K tensors to GGML_TYPE_Q4_U (layout: see ggml.h) while a model is loaded.

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

static constexpr size_t Q4K_BLOCK_SIZE = 144; // u16 d, u16 dmin, u8 scales[12], u8 q[128]

static inline void q4u_parallel_for(int64_t n, const std::function<void(int64_t)> & fn) {
    const int nth = std::min<int64_t>(n, std::clamp<int>(std::thread::hardware_concurrency()/2, 1, 12));
    std::atomic<int64_t> next{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < nth; ++i) {
        threads.emplace_back([&] {
            for (int64_t k = next++; k < n; k = next++) {
                fn(k);
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
}

// true if all 8 scales are equal (any sc in 0..63) and all 8 mins are equal in every block
static inline bool q4u_is_uniform(const uint8_t * data, int64_t n_blocks) {
    constexpr int64_t chunk = 1 << 15;
    std::atomic<bool> ok{true};
    q4u_parallel_for((n_blocks + chunk - 1)/chunk, [&](int64_t c) {
        for (int64_t i = c*chunk; ok && i < std::min(n_blocks, (c + 1)*chunk); ++i) {
            const uint8_t * s  = data + i*Q4K_BLOCK_SIZE + 4;
            const uint32_t  sc = s[0] & 63;
            const uint32_t  m  = s[4] & 63;
            uint32_t v[3];
            memcpy(v, s, sizeof(v));
            constexpr uint32_t all = 0x01010101u;
            if (v[0] != all*((sc >> 4) << 6 | sc) || v[1] != all*((m >> 4) << 6 | m) || v[2] != all*((m & 15) << 4 | (sc & 15))) {
                ok = false;
            }
        }
    });
    return ok;
}

// converts groups of 16 rows, data points to the first row, xq, xd and xm to the parts of the first group
// folds uniform sc != 1 (e.g. Unsloth UD-Q4_K_XL / DFlash Q4_K_M) directly into fp16 d without changing Q4_U layout
static inline bool q4u_from_q4k_checked(const uint8_t * data, int64_t nu, int64_t n_groups, uint32_t * xq, uint32_t * xd, uint8_t * xm) {
    std::atomic<bool> ok{true};
    q4u_parallel_for(n_groups, [&](int64_t ig) {
        for (int64_t i = 0; i < 16*nu; ++i) {
            const int64_t   r = i/nu, u = i%nu;
            const uint8_t * b  = data + (ig*16*nu + i)*Q4K_BLOCK_SIZE;
            const uint8_t * s  = b + 4;
            const uint32_t  sc = s[0] & 63;
            const uint32_t  m  = s[4] & 63;
            uint32_t v[3];
            memcpy(v, s, sizeof(v));
            constexpr uint32_t all = 0x01010101u;
            if (v[0] != all*((sc >> 4) << 6 | sc) || v[1] != all*((m >> 4) << 6 | m) || v[2] != all*((m & 15) << 4 | (sc & 15))) {
                ok.store(false, std::memory_order_relaxed);
            }
            if (sc == 1) {
                memcpy(&xd[(ig*nu + u)*16 + r], b, 4);
            } else {
                ggml_fp16_t dm[2];
                memcpy(dm, b, 4);
                dm[0] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(dm[0]) * (float) sc);
                memcpy(&xd[(ig*nu + u)*16 + r], dm, 4);
            }
            xm[(ig*nu + u)*16 + r] = b[8] & 63;
            for (int j = 0; j < 4; ++j) {
                uint32_t q[8];
                memcpy(q, b + 16 + 32*j, 32);
                for (int t = 0; t < 4; ++t) {
                    uint32_t * x = xq + ((ig*nu + u)*128 + j*32 + (r%8)*4 + t)*4 + r/8;
                    x[0] = q[t]     ^ 0x88888888u;
                    x[2] = q[t + 4] ^ 0x88888888u;
                }
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

static inline void q4u_from_q4k(const uint8_t * data, int64_t nu, int64_t n_groups, uint32_t * xq, uint32_t * xd, uint8_t * xm) {
    (void) q4u_from_q4k_checked(data, nu, n_groups, xq, xd, xm);
}

static inline float q4u_bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t) u << 16;
    float f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

// Quantize BF16 tensor [n_blocks32 * 32] into Q8_0 (34 bytes per 32-element block)
static inline void q8_0_from_bf16(const uint16_t * src, int64_t n_blocks32, uint8_t * dst) {
    constexpr int64_t chunk = 4096;
    q4u_parallel_for((n_blocks32 + chunk - 1)/chunk, [&](int64_t c) {
        const int64_t b0 = c*chunk;
        const int64_t b1 = std::min(n_blocks32, b0 + chunk);
        for (int64_t b = b0; b < b1; ++b) {
            const uint16_t * s = src + b*32;
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = q4u_bf16_to_f32(s[k]);
                amax = std::max(amax, std::fabs(vals[k]));
            }
            const float d  = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
            uint8_t * out = dst + b*34;
            memcpy(out, &d16, sizeof(d16));
            int8_t * qs = (int8_t *) (out + 2);
            for (int k = 0; k < 32; ++k) {
                int q = (int) lrintf(vals[k] * id);
                qs[k] = (int8_t) std::clamp(q, -127, 127);
            }
        }
    });
}

// Quantize BF16 matrix [nu*256, n_groups*16] into GGML_TYPE_Q4_U (asymmetric per-256 block, m=1)
static inline void q4u_from_bf16(const uint16_t * src, int64_t nu, int64_t n_groups, uint32_t * xq, uint32_t * xd, uint8_t * xm) {
    q4u_parallel_for(n_groups, [&](int64_t ig) {
        uint8_t qbytes[128];
        for (int64_t i = 0; i < 16*nu; ++i) {
            const int64_t r = i/nu, u = i%nu;
            const uint16_t * b = src + (ig*16*nu + i)*256;
            float vals[256];
            float mn = q4u_bf16_to_f32(b[0]);
            float mx = mn;
            vals[0] = mn;
            for (int k = 1; k < 256; ++k) {
                const float v = q4u_bf16_to_f32(b[k]);
                vals[k] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            const float d  = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
            const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
            const ggml_fp16_t d16    = ggml_fp32_to_fp16(d);
            const ggml_fp16_t dmin16 = ggml_fp32_to_fp16(-mn);
            const uint32_t dm = (uint32_t) d16 | ((uint32_t) dmin16 << 16);
            xd[(ig*nu + u)*16 + r] = dm;
            xm[(ig*nu + u)*16 + r] = 1;
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < 32; ++k) {
                    const int q0 = std::clamp((int) lrintf((vals[64*j + k]      - mn) * id), 0, 15);
                    const int q1 = std::clamp((int) lrintf((vals[64*j + 32 + k] - mn) * id), 0, 15);
                    qbytes[32*j + k] = (uint8_t) (q0 | (q1 << 4));
                }
                uint32_t q[8];
                memcpy(q, qbytes + 32*j, 32);
                for (int t = 0; t < 4; ++t) {
                    uint32_t * x = xq + ((ig*nu + u)*128 + j*32 + (r%8)*4 + t)*4 + r/8;
                    x[0] = q[t]     ^ 0x88888888u;
                    x[2] = q[t + 4] ^ 0x88888888u;
                }
            }
        }
    });
}
