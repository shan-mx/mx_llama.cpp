// Targeted regression tests for CUDA in-place Lane-SOA repacking safety & concurrency:
//   1. Alignment / layout consistency between prepare_graph, should_use_soa_repack, and mm.cu
//      (unaligned src1/dst views, non-16B strides, F16/BF16 activations, scaled MUL_MAT,
//       same-graph mixed consumers, cross-graph reuse, and CUDA graph replay).
//   2. Thread-safety of soa_repack_ensure under concurrent first-use across multiple CUDA
//      backend contexts (independent streams) sharing the same WEIGHTS buffer.

#include "ggml-backend.h"
#include "ggml.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

static const ggml_type k_all_soa_types[] = {
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_Q3_K,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q2_K,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ2_XXS,
    GGML_TYPE_IQ1_S,
    GGML_TYPE_IQ1_M,
};

struct simple_barrier {
    explicit simple_barrier(int count) : threshold(count), remaining(count), generation(0) {}

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        const int gen = generation;
        if (--remaining == 0) {
            generation++;
            remaining = threshold;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return gen != generation; });
        }
    }

    std::mutex mu;
    std::condition_variable cv;
    int threshold;
    int remaining;
    int generation;
};

static std::vector<float> make_random_f32(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

static std::vector<uint8_t> quantize_weights(ggml_type qtype, const std::vector<float> & src, int64_t rows, int64_t cols) {
    const size_t nbytes = ggml_row_size(qtype, cols) * (size_t) rows;
    std::vector<uint8_t> out(nbytes);
    std::vector<float> imatrix;
    const float * im_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(qtype)) {
        imatrix.assign((size_t) rows * (size_t) cols, 1.0f);
        im_ptr = imatrix.data();
    }
    ggml_quantize_chunk(qtype, src.data(), out.data(), 0, rows, cols, im_ptr);
    return out;
}

struct metrics_t {
    double nmse = 0.0;
    double max_abs = 0.0;
    bool has_nonfinite = false;
};

static metrics_t compare_f32(const std::vector<float> & ref, const std::vector<float> & got) {
    GGML_ASSERT(ref.size() == got.size());
    metrics_t m;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            m.has_nonfinite = true;
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
        m.max_abs = std::max(m.max_abs, std::fabs(d));
    }
    m.nmse = err2 / std::max(ref2, 1e-12);
    return m;
}

static std::vector<float> cpu_ref_mul_mat(
        ggml_backend_t cpu_backend,
        ggml_type wtype,
        const std::vector<uint8_t> & w_bytes,
        int64_t K, int64_t M,
        ggml_type xtype,
        const std::vector<float> & x_f32,
        int64_t N,
        const std::vector<float> * scale_a = nullptr) {
    ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    // ggml-cpu quantized mul_mat expects F32/BF16 src1; for F16 src1, round through F16 to F32 for exact reference.
    const ggml_type cpu_xtype = (xtype == GGML_TYPE_F16) ? GGML_TYPE_F32 : xtype;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, cpu_xtype, K, N);
    ggml_tensor * s = nullptr;
    ggml_tensor * y = nullptr;
    if (scale_a != nullptr) {
        s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) scale_a->size());
        y = ggml_mul_mat_ext(ctx, w, x, s, nullptr);
    } else {
        y = ggml_mul_mat(ctx, w, x);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    GGML_ASSERT(buf != nullptr);

    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    if (xtype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
    } else if (xtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> xf16(x_f32.size());
        std::vector<float> xf32_rt(x_f32.size());
        ggml_fp32_to_fp16_row(x_f32.data(), xf16.data(), (int64_t) x_f32.size());
        ggml_fp16_to_fp32_row(xf16.data(), xf32_rt.data(), (int64_t) x_f32.size());
        ggml_backend_tensor_set(x, xf32_rt.data(), 0, xf32_rt.size() * sizeof(float));
    } else if (xtype == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> xbf16(x_f32.size());
        ggml_fp32_to_bf16_row(x_f32.data(), xbf16.data(), (int64_t) x_f32.size());
        ggml_backend_tensor_set(x, xbf16.data(), 0, xbf16.size() * sizeof(ggml_bf16_t));
    } else {
        GGML_ABORT("unsupported xtype");
    }
    if (s != nullptr) {
        ggml_backend_tensor_set(s, scale_a->data(), 0, scale_a->size() * sizeof(float));
    }

    GGML_ASSERT(ggml_backend_graph_compute(cpu_backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> out((size_t) M * (size_t) N);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

struct gpu_weight_holder {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * w = nullptr;

    gpu_weight_holder(ggml_backend_t gpu_backend, ggml_type wtype, const std::vector<uint8_t> & w_bytes, int64_t K, int64_t M, const char * name = "blk.0.ffn_gate.weight") {
        ggml_init_params params = { ggml_tensor_overhead() * 4, nullptr, true };
        ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
        w = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_set_name(w, name);
        buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    }

    ~gpu_weight_holder() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

struct gpu_mul_mat_opts {
    ggml_type xtype = GGML_TYPE_F32;
    size_t x_byte_offset = 0;      // offset into backing buffer (e.g. 4 for misaligned)
    size_t x_extra_row_elems = 0;  // extra padding elements per column in src1 (changes nb[1])
    size_t y_byte_offset = 0;      // offset into dst buffer (e.g. 4 for misaligned)
    size_t y_extra_row_elems = 0;  // extra padding elements per column in dst (changes nb[1])
    const std::vector<float> * scale_a = nullptr;
    int repeat = 1;                // >1 exercises CUDA graph warmup / capture / replay
};

static std::vector<float> run_gpu_mul_mat(
        ggml_backend_t gpu_backend,
        ggml_tensor * w,
        const std::vector<float> & x_f32,
        int64_t N,
        const gpu_mul_mat_opts & opts) {
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    const size_t x_es = ggml_type_size(opts.xtype);
    const size_t x_stride_elems = (size_t) K + opts.x_extra_row_elems;
    const size_t x_stride_bytes = x_stride_elems * x_es;
    const size_t x_backing_bytes = opts.x_byte_offset + x_stride_bytes * (size_t) N + 64;

    const size_t y_stride_elems = (size_t) M + opts.y_extra_row_elems;
    const size_t y_stride_bytes = y_stride_elems * sizeof(float);
    const size_t y_backing_bytes = opts.y_byte_offset + y_stride_bytes * (size_t) N + 64;

    ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * x_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) x_backing_bytes);
    ggml_tensor * x = ggml_view_2d(ctx, x_raw, K, N, x_stride_bytes, opts.x_byte_offset);
    x->type = opts.xtype;
    x->nb[0] = x_es;
    x->nb[1] = x_stride_bytes;
    x->nb[2] = x_stride_bytes * (size_t) N;
    x->nb[3] = x->nb[2];

    ggml_tensor * s = nullptr;
    ggml_tensor * y = nullptr;
    if (opts.scale_a != nullptr) {
        s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) opts.scale_a->size());
        y = ggml_mul_mat_ext(ctx, w, x, s, nullptr);
    } else {
        y = ggml_mul_mat(ctx, w, x);
    }

    // Allocate x_raw and s in one context buffer; allocate y separately if custom offset/stride requested.
    ggml_backend_buffer_t buf_y = nullptr;
    ggml_backend_buffer_t buf_io = nullptr;
    if (opts.y_byte_offset != 0 || opts.y_extra_row_elems != 0) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu_backend);
        buf_y = ggml_backend_buft_alloc_buffer(buft, y_backing_bytes);
        GGML_ASSERT(buf_y != nullptr);
        y->buffer = buf_y;
        y->data = (char *) ggml_backend_buffer_get_base(buf_y) + opts.y_byte_offset;
        y->nb[0] = sizeof(float);
        y->nb[1] = y_stride_bytes;
        y->nb[2] = y_stride_bytes * (size_t) N;
        y->nb[3] = y->nb[2];
    }
    buf_io = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
    GGML_ASSERT(buf_io != nullptr);

    // Prepare host buffer for x_raw with requested byte offset and column stride.
    std::vector<uint8_t> x_host(x_backing_bytes, 0);
    for (int64_t col = 0; col < N; ++col) {
        uint8_t * dst_col = x_host.data() + opts.x_byte_offset + (size_t) col * x_stride_bytes;
        const float * src_col = x_f32.data() + (size_t) col * (size_t) K;
        if (opts.xtype == GGML_TYPE_F32) {
            std::memcpy(dst_col, src_col, (size_t) K * sizeof(float));
        } else if (opts.xtype == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(src_col, (ggml_fp16_t *) dst_col, K);
        } else if (opts.xtype == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(src_col, (ggml_bf16_t *) dst_col, K);
        } else {
            GGML_ABORT("unsupported xtype");
        }
    }
    ggml_backend_tensor_set(x_raw, x_host.data(), 0, x_host.size());
    if (s != nullptr) {
        ggml_backend_tensor_set(s, opts.scale_a->data(), 0, opts.scale_a->size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    for (int r = 0; r < opts.repeat; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(gpu_backend, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(gpu_backend);

    std::vector<float> out((size_t) M * (size_t) N, 0.0f);
    if (opts.y_extra_row_elems == 0) {
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    } else {
        for (int64_t col = 0; col < N; ++col) {
            ggml_backend_tensor_get(y, out.data() + (size_t) col * (size_t) M,
                (size_t) col * y_stride_bytes, (size_t) M * sizeof(float));
        }
    }

    if (buf_io) ggml_backend_buffer_free(buf_io);
    if (buf_y) ggml_backend_buffer_free(buf_y);
    ggml_free(ctx);
    return out;
}

static bool check_case(const char * label, const std::vector<float> & ref, const std::vector<float> & got, double max_nmse = 5e-3) {
    const metrics_t m = compare_f32(ref, got);
    const bool ok = !m.has_nonfinite && m.nmse <= max_nmse;
    std::printf("[%s] %-58s nmse=%.3e max_abs=%.3e%s\n",
        ok ? "PASS" : "FAIL", label, m.nmse, m.max_abs, m.has_nonfinite ? " (NON-FINITE!)" : "");
    return ok;
}

// Case 1: Single-graph mismatch between prepare_graph and should_use_soa_repack
// (unaligned src1, unaligned dst, non-16B stride, F16 src1).
static int run_single_graph_mismatch_tests(ggml_backend_t cpu_backend, ggml_backend_t gpu_backend) {
    int failures = 0;
    const int64_t K = 512;
    const int64_t M = 64;
    const std::vector<float> w_f32 = make_random_f32((size_t) K * (size_t) M, 101, 0.5f);
    const ggml_type test_types[] = { GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS };
    const int64_t test_ns[] = { 4, 40 }; // decode (N<=32) and prefill (N>=33)

    for (ggml_type wtype : test_types) {
        const std::vector<uint8_t> w_bytes = quantize_weights(wtype, w_f32, M, K);
        for (int64_t N : test_ns) {
            const std::vector<float> x_f32 = make_random_f32((size_t) K * (size_t) N, 200 + (uint32_t) N, 1.0f);
            const std::vector<float> ref_f32 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x_f32, N);
            const std::vector<float> ref_f16 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F16, x_f32, N);

            // 1a. Unaligned src1 (4B offset) on fresh weights (N<=8 hits upstream MMVQ fallback;
            // upstream MMQ for N>=33 requires 16B-aligned src1 in quantize_mmq_q8_1 even with SOA_REPACK=0).
            if (N <= 8) {
                gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);
                gpu_mul_mat_opts opts;
                opts.x_byte_offset = 4;
                auto got = run_gpu_mul_mat(gpu_backend, wh.w, x_f32, N, opts);
                char label[128];
                std::snprintf(label, sizeof(label), "single_unaligned_src1 %s N=%lld", ggml_type_name(wtype), (long long) N);
                if (!check_case(label, ref_f32, got)) failures++;
            }

            // 1b. Unaligned dst (4B offset) on fresh weights (both MMVQ N=4 and MMQ N=40 fallbacks).
            {
                gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);
                gpu_mul_mat_opts opts;
                opts.y_byte_offset = 4;
                auto got = run_gpu_mul_mat(gpu_backend, wh.w, x_f32, N, opts);
                char label[128];
                std::snprintf(label, sizeof(label), "single_unaligned_dst %s N=%lld", ggml_type_name(wtype), (long long) N);
                if (!check_case(label, ref_f32, got)) failures++;
            }

            // 1c. Non-16B stride on fresh weights (src1+dst for N<=8; dst-only for N=40 due to MMQ src1 alignment).
            {
                gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);
                gpu_mul_mat_opts opts;
                opts.x_extra_row_elems = (N <= 8) ? 1 : 0;
                opts.y_extra_row_elems = 1; // nb[1] = (M+1)*4, not 16B aligned
                auto got = run_gpu_mul_mat(gpu_backend, wh.w, x_f32, N, opts);
                char label[128];
                std::snprintf(label, sizeof(label), "single_unaligned_stride %s N=%lld", ggml_type_name(wtype), (long long) N);
                if (!check_case(label, ref_f32, got)) failures++;
            }

            // 1d. F16 src1 on fresh weights
            {
                gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);
                gpu_mul_mat_opts opts;
                opts.xtype = GGML_TYPE_F16;
                auto got = run_gpu_mul_mat(gpu_backend, wh.w, x_f32, N, opts);
                char label[128];
                std::snprintf(label, sizeof(label), "single_f16_src1 %s N=%lld", ggml_type_name(wtype), (long long) N);
                if (!check_case(label, ref_f16, got)) failures++;
            }
        }
    }
    return failures;
}

// Case 2: Cross-graph reuse of already-repacked weights across all 13 SoA quant types,
// including unaligned views, non-16B strides, F16/BF16 src1, scaled MUL_MAT, and CUDA graph replay.
static int run_cross_graph_reuse_tests(ggml_backend_t cpu_backend, ggml_backend_t gpu_backend) {
    int failures = 0;
    const int64_t K = 512;
    const int64_t M = 64;
    const std::vector<float> w_f32 = make_random_f32((size_t) K * (size_t) M, 303, 0.5f);
    const std::vector<float> x4    = make_random_f32((size_t) K * 4, 404, 1.0f);
    const std::vector<float> x40   = make_random_f32((size_t) K * 40, 405, 1.0f);
    const std::vector<float> scale_ch = make_random_f32((size_t) M, 505, 1.5f);

    for (ggml_type wtype : k_all_soa_types) {
        const std::vector<uint8_t> w_bytes = quantize_weights(wtype, w_f32, M, K);
        gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);

        const auto ref4_f32   = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32,  x4,  4);
        const auto ref40_f32  = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32,  x40, 40);
        const auto ref4_f16   = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F16,  x4,  4);
        const auto ref40_bf16 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_BF16, x40, 40);
        const auto ref4_sc    = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32,  x4,  4, &scale_ch);
        const auto ref40_sc   = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32,  x40, 40, &scale_ch);

        // Graph 1: aligned F32 -> triggers in-place SoA repack of wh.w
        {
            gpu_mul_mat_opts opts;
            auto got = run_gpu_mul_mat(gpu_backend, wh.w, x4, 4, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g1_aligned %s N=4", ggml_type_name(wtype));
            if (!check_case(label, ref4_f32, got)) failures++;
        }

        // Graph 2: unaligned src1 + unaligned dst (decode N=4, repeated 5x for CUDA graph capture+replay)
        {
            gpu_mul_mat_opts opts;
            opts.x_byte_offset = 4;
            opts.y_byte_offset = 4;
            opts.repeat = 5;
            auto got = run_gpu_mul_mat(gpu_backend, wh.w, x4, 4, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g2_unaligned_both %s N=4 (5x)", ggml_type_name(wtype));
            if (!check_case(label, ref4_f32, got)) failures++;
        }

        // Graph 3: unaligned src1 + unaligned dst + non-16B stride (prefill N=40, repeated 5x)
        {
            gpu_mul_mat_opts opts;
            opts.x_byte_offset = 4;
            opts.x_extra_row_elems = 1;
            opts.y_byte_offset = 4;
            opts.y_extra_row_elems = 1;
            opts.repeat = 5;
            auto got = run_gpu_mul_mat(gpu_backend, wh.w, x40, 40, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g3_unaligned_stride %s N=40 (5x)", ggml_type_name(wtype));
            if (!check_case(label, ref40_f32, got)) failures++;
        }

        // Graph 4: F16 src1 on already-repacked weight
        {
            gpu_mul_mat_opts opts;
            opts.xtype = GGML_TYPE_F16;
            opts.x_byte_offset = 2; // 2B-aligned F16, not 16B-aligned
            auto got = run_gpu_mul_mat(gpu_backend, wh.w, x4, 4, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g4_f16_src1 %s N=4", ggml_type_name(wtype));
            if (!check_case(label, ref4_f16, got)) failures++;
        }

        // Graph 5: BF16 unaligned src1 (prefill N=40)
        {
            gpu_mul_mat_opts opts;
            opts.xtype = GGML_TYPE_BF16;
            opts.x_byte_offset = 2;
            auto got = run_gpu_mul_mat(gpu_backend, wh.w, x40, 40, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g5_bf16_unaligned %s N=40", ggml_type_name(wtype));
            if (!check_case(label, ref40_bf16, got, 1e-2)) failures++;
        }

        // Graph 6: scaled MUL_MAT on already-repacked weight (decode N=4 & prefill N=40, 5x replay)
        {
            gpu_mul_mat_opts opts;
            opts.scale_a = &scale_ch;
            opts.repeat = 5;
            auto got4 = run_gpu_mul_mat(gpu_backend, wh.w, x4, 4, opts);
            char label[128];
            std::snprintf(label, sizeof(label), "xgraph_g6_scaled %s N=4 (5x)", ggml_type_name(wtype));
            if (!check_case(label, ref4_sc, got4)) failures++;

            auto got40 = run_gpu_mul_mat(gpu_backend, wh.w, x40, 40, opts);
            std::snprintf(label, sizeof(label), "xgraph_g6_scaled %s N=40 (5x)", ggml_type_name(wtype));
            if (!check_case(label, ref40_sc, got40)) failures++;
        }
    }

    // Same-graph mixed consumers (aligned + unaligned + F16 sharing the same W in one cgraph, 5x replay)
    {
        const ggml_type wtype = GGML_TYPE_IQ3_S;
        const std::vector<uint8_t> w_bytes = quantize_weights(wtype, w_f32, M, K);
        gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M);

        const auto ref4_f32 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, 4);
        const auto ref4_f16 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F16, x4, 4);

        ggml_init_params params = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x_al = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 4);
        ggml_tensor * x_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (4 + K * 4 * sizeof(float) + 64));
        ggml_tensor * x_un = ggml_view_2d(ctx, x_raw, K, 4, (size_t) K * sizeof(float), 4);
        x_un->type = GGML_TYPE_F32;
        x_un->nb[0] = sizeof(float);
        ggml_tensor * x_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, 4);

        ggml_tensor * y1 = ggml_mul_mat(ctx, wh.w, x_al);
        ggml_tensor * y2 = ggml_mul_mat(ctx, wh.w, x_un);
        ggml_tensor * y3 = ggml_mul_mat(ctx, wh.w, x_h);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
        GGML_ASSERT(buf != nullptr);

        ggml_backend_tensor_set(x_al, x4.data(), 0, x4.size() * sizeof(float));
        std::vector<uint8_t> raw_un(4 + x4.size() * sizeof(float) + 64, 0);
        std::memcpy(raw_un.data() + 4, x4.data(), x4.size() * sizeof(float));
        ggml_backend_tensor_set(x_raw, raw_un.data(), 0, raw_un.size());
        std::vector<ggml_fp16_t> xf16(x4.size());
        ggml_fp32_to_fp16_row(x4.data(), xf16.data(), (int64_t) x4.size());
        ggml_backend_tensor_set(x_h, xf16.data(), 0, xf16.size() * sizeof(ggml_fp16_t));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, y2);
        ggml_build_forward_expand(gf, y3);

        for (int r = 0; r < 5; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(gpu_backend, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(gpu_backend);

        std::vector<float> o1((size_t) M * 4), o2((size_t) M * 4), o3((size_t) M * 4);
        ggml_backend_tensor_get(y1, o1.data(), 0, o1.size() * sizeof(float));
        ggml_backend_tensor_get(y2, o2.data(), 0, o2.size() * sizeof(float));
        ggml_backend_tensor_get(y3, o3.data(), 0, o3.size() * sizeof(float));

        if (!check_case("same_graph_mixed_y1_aligned IQ3_S N=4 (5x)", ref4_f32, o1)) failures++;
        if (!check_case("same_graph_mixed_y2_unaligned IQ3_S N=4 (5x)", ref4_f32, o2)) failures++;
        if (!check_case("same_graph_mixed_y3_f16 IQ3_S N=4 (5x)", ref4_f16, o3)) failures++;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Same-graph raw consumer guard: a weight shared by MUL_MAT and GET_ROWS must not be repacked in-place.
    {
        const ggml_type wtype = GGML_TYPE_IQ3_S;
        const std::vector<uint8_t> w_bytes = quantize_weights(wtype, w_f32, M, K);
        gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M, "shared_custom.weight");
        const auto ref4_f32 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, 4);

        // CPU reference for GET_ROWS on rows {0, 7, 15, 63}
        const int32_t row_ids[4] = { 0, 7, 15, 63 };
        std::vector<float> ref_rows((size_t) K * 4);
        {
            ggml_init_params cp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * cctx = ggml_init(cp);
            ggml_tensor * cw = ggml_new_tensor_2d(cctx, wtype, K, M);
            ggml_tensor * ci = ggml_new_tensor_1d(cctx, GGML_TYPE_I32, 4);
            ggml_tensor * cr = ggml_get_rows(cctx, cw, ci);
            ggml_cgraph * cgf = ggml_new_graph(cctx);
            ggml_build_forward_expand(cgf, cr);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu_backend);
            ggml_backend_tensor_set(cw, w_bytes.data(), 0, w_bytes.size());
            ggml_backend_tensor_set(ci, row_ids, 0, sizeof(row_ids));
            GGML_ASSERT(ggml_backend_graph_compute(cpu_backend, cgf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(cr, ref_rows.data(), 0, ref_rows.size() * sizeof(float));
            ggml_backend_buffer_free(cbuf);
            ggml_free(cctx);
        }

        ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 4);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * y_mm = ggml_mul_mat(ctx, wh.w, x);
        ggml_tensor * y_gr = ggml_get_rows(ctx, wh.w, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
        ggml_backend_tensor_set(x, x4.data(), 0, x4.size() * sizeof(float));
        ggml_backend_tensor_set(ids, row_ids, 0, sizeof(row_ids));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y_mm);
        ggml_build_forward_expand(gf, y_gr);
        GGML_ASSERT(ggml_backend_graph_compute(gpu_backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu_backend);

        std::vector<float> got_mm((size_t) M * 4), got_gr((size_t) K * 4);
        ggml_backend_tensor_get(y_mm, got_mm.data(), 0, got_mm.size() * sizeof(float));
        ggml_backend_tensor_get(y_gr, got_gr.data(), 0, got_gr.size() * sizeof(float));

        if (!check_case("same_graph_get_rows_blocks_repack_mm IQ3_S", ref4_f32, got_mm)) failures++;
        if (!check_case("same_graph_get_rows_blocks_repack_gr IQ3_S", ref_rows, got_gr)) failures++;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Same-graph VIEW consumer guard: a weight accessed via both full MUL_MAT and VIEW MUL_MAT must not be repacked.
    {
        const ggml_type wtype = GGML_TYPE_Q4_K;
        const std::vector<uint8_t> w_bytes = quantize_weights(wtype, w_f32, M, K);
        gpu_weight_holder wh(gpu_backend, wtype, w_bytes, K, M, "shared_view.weight");
        const auto ref_full = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, 4);
        const std::vector<uint8_t> w_sub_bytes(w_bytes.begin(), w_bytes.begin() + ggml_row_size(wtype, K) * (M / 2));
        const auto ref_sub = cpu_ref_mul_mat(cpu_backend, wtype, w_sub_bytes, K, M / 2, GGML_TYPE_F32, x4, 4);

        ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 4);
        ggml_tensor * w_sub = ggml_view_2d(ctx, wh.w, K, M / 2, wh.w->nb[1], 0);
        ggml_tensor * y_full = ggml_mul_mat(ctx, wh.w, x);
        ggml_tensor * y_sub  = ggml_mul_mat(ctx, w_sub, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
        ggml_backend_tensor_set(x, x4.data(), 0, x4.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y_full);
        ggml_build_forward_expand(gf, y_sub);
        GGML_ASSERT(ggml_backend_graph_compute(gpu_backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu_backend);

        std::vector<float> got_full((size_t) M * 4), got_sub((size_t) (M / 2) * 4);
        ggml_backend_tensor_get(y_full, got_full.data(), 0, got_full.size() * sizeof(float));
        ggml_backend_tensor_get(y_sub,  got_sub.data(),  0, got_sub.size() * sizeof(float));

        if (!check_case("same_graph_view_blocks_repack_full Q4_K", ref_full, got_full)) failures++;
        if (!check_case("same_graph_view_blocks_repack_sub Q4_K",  ref_sub,  got_sub))  failures++;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    return failures;
}

// Case 3: Concurrent first-use of shared weights across multiple CUDA backend contexts (independent streams).
static int run_concurrent_first_repack_test(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu_backend) {
    int failures = 0;
    constexpr int n_threads = 8;
    constexpr int n_weights = 8;
    constexpr int n_rounds  = 10;
    const int64_t K = 2048;
    const int64_t M = 2048;
    const int64_t N = 4;

    const ggml_type wtypes[n_weights] = {
        GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K,
        GGML_TYPE_Q3_K,  GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K,
    };

    // Prepare quantized weights & CPU reference outputs once (same bytes uploaded fresh each round).
    std::vector<std::vector<uint8_t>> w_bytes(n_weights);
    std::vector<float> x_f32 = make_random_f32((size_t) K * (size_t) N, 777, 1.0f);
    std::vector<std::vector<float>> refs(n_weights);
    for (int wi = 0; wi < n_weights; ++wi) {
        auto wf = make_random_f32((size_t) K * (size_t) M, 1000 + wi, 0.25f);
        w_bytes[wi] = quantize_weights(wtypes[wi], wf, M, K);
        refs[wi] = cpu_ref_mul_mat(cpu_backend, wtypes[wi], w_bytes[wi], K, M, GGML_TYPE_F32, x_f32, N);
    }

    // Create independent CUDA backends (each owns its own ggml_backend_cuda_context & non-blocking cudaStream_t).
    std::vector<ggml_backend_t> backends(n_threads, nullptr);
    for (int t = 0; t < n_threads; ++t) {
        backends[t] = ggml_backend_dev_init(gpu_dev, nullptr);
        GGML_ASSERT(backends[t] != nullptr);
    }

    int round_failures = 0;
    double worst_nmse = 0.0;
    bool any_nonfinite = false;

    for (int round = 0; round < n_rounds; ++round) {
        // Fresh shared WEIGHTS buffer per round so every round triggers first-time repacking.
        ggml_init_params wparams = { ggml_tensor_overhead() * (n_weights + 4), nullptr, true };
        ggml_context * wctx = ggml_init(wparams);
        std::vector<ggml_tensor *> ws(n_weights);
        for (int wi = 0; wi < n_weights; ++wi) {
            ws[wi] = ggml_new_tensor_2d(wctx, wtypes[wi], K, M);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", wi);
            ggml_set_name(ws[wi], nm);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backends[0]);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int wi = 0; wi < n_weights; ++wi) {
            ggml_backend_tensor_set(ws[wi], w_bytes[wi].data(), 0, w_bytes[wi].size());
        }
        ggml_backend_synchronize(backends[0]);

        simple_barrier bar(n_threads);
        std::atomic<int> err_count{0};
        std::mutex stats_mu;

        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&, t]() {
                ggml_init_params gp = { ggml_tensor_overhead() * (n_weights * 2 + 8) + ggml_graph_overhead(), nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                std::vector<ggml_tensor *> ys(n_weights);
                for (int wi = 0; wi < n_weights; ++wi) {
                    ys[wi] = ggml_mul_mat(ctx, ws[wi], x);
                    ggml_build_forward_expand(gf, ys[wi]);
                }
                ggml_backend_buffer_t io_buf = ggml_backend_alloc_ctx_tensors(ctx, backends[t]);
                GGML_ASSERT(io_buf != nullptr);
                ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
                ggml_backend_synchronize(backends[t]);

                // Synchronized simultaneous first-use across all 8 contexts/streams!
                bar.wait();
                GGML_ASSERT(ggml_backend_graph_compute(backends[t], gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backends[t]);

                std::vector<float> got((size_t) M * (size_t) N);
                for (int wi = 0; wi < n_weights; ++wi) {
                    ggml_backend_tensor_get(ys[wi], got.data(), 0, got.size() * sizeof(float));
                    const metrics_t m = compare_f32(refs[wi], got);
                    {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        worst_nmse = std::max(worst_nmse, m.nmse);
                        any_nonfinite = any_nonfinite || m.has_nonfinite;
                    }
                    if (m.has_nonfinite || m.nmse > 5e-3) {
                        err_count.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                ggml_backend_buffer_free(io_buf);
                ggml_free(ctx);
            });
        }
        for (auto & th : threads) th.join();

        // Post-race sanity check on a single clean stream to verify weights weren't permanently corrupted.
        int post_errs = 0;
        for (int wi = 0; wi < n_weights; ++wi) {
            gpu_mul_mat_opts opts;
            auto got = run_gpu_mul_mat(backends[0], ws[wi], x_f32, N, opts);
            const metrics_t m = compare_f32(refs[wi], got);
            worst_nmse = std::max(worst_nmse, m.nmse);
            any_nonfinite = any_nonfinite || m.has_nonfinite;
            if (m.has_nonfinite || m.nmse > 5e-3) {
                post_errs++;
            }
        }

        if (err_count.load() > 0 || post_errs > 0) {
            std::printf("[FAIL] concurrent_first_repack round=%d thread_errs=%d post_errs=%d worst_nmse=%.3e%s\n",
                round, err_count.load(), post_errs, worst_nmse, any_nonfinite ? " (NON-FINITE!)" : "");
            round_failures++;
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    for (auto b : backends) {
        ggml_backend_free(b);
    }

    if (round_failures == 0) {
        std::printf("[PASS] concurrent_first_repack (%d rounds x %d threads x %d weights) worst_nmse=%.3e\n",
            n_rounds, n_threads, n_weights, worst_nmse);
    } else {
        failures += round_failures;
    }
    return failures;
}

// Persistent reusable GPU MUL_MAT graph (keeps ggml_cgraph + tensors alive across replays so CUDA graph capture & replay hit).
struct persistent_gpu_graph {
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * y = nullptr;
    int64_t M = 0;
    int64_t N = 0;

    persistent_gpu_graph(
            ggml_backend_t gpu_backend,
            ggml_tensor * w,
            const std::vector<float> & x_f32,
            int64_t n_cols,
            ggml_type xtype,
            size_t x_byte_offset,
            const std::vector<float> * scale_a) : backend(gpu_backend), M(w->ne[1]), N(n_cols) {
        const int64_t K = w->ne[0];
        const size_t x_es = ggml_type_size(xtype);
        const size_t x_stride_bytes = (size_t) K * x_es;
        const size_t x_backing_bytes = x_byte_offset + x_stride_bytes * (size_t) N + 64;

        ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * x_raw = nullptr;
        ggml_tensor * x = nullptr;
        if (x_byte_offset != 0) {
            x_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) x_backing_bytes);
            x = ggml_view_2d(ctx, x_raw, K, N, x_stride_bytes, x_byte_offset);
            x->type = xtype;
            x->nb[0] = x_es;
            x->nb[1] = x_stride_bytes;
            x->nb[2] = x_stride_bytes * (size_t) N;
            x->nb[3] = x->nb[2];
        } else {
            x = ggml_new_tensor_2d(ctx, xtype, K, N);
        }

        ggml_tensor * s = nullptr;
        if (scale_a != nullptr) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) scale_a->size());
            y = ggml_mul_mat_ext(ctx, w, x, s, nullptr);
        } else {
            y = ggml_mul_mat(ctx, w, x);
        }

        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);

        if (x_raw != nullptr) {
            std::vector<uint8_t> x_host(x_backing_bytes, 0);
            for (int64_t col = 0; col < N; ++col) {
                uint8_t * dst_col = x_host.data() + x_byte_offset + (size_t) col * x_stride_bytes;
                const float * src_col = x_f32.data() + (size_t) col * (size_t) K;
                if (xtype == GGML_TYPE_F32) {
                    std::memcpy(dst_col, src_col, (size_t) K * sizeof(float));
                } else if (xtype == GGML_TYPE_F16) {
                    ggml_fp32_to_fp16_row(src_col, (ggml_fp16_t *) dst_col, K);
                } else if (xtype == GGML_TYPE_BF16) {
                    ggml_fp32_to_bf16_row(src_col, (ggml_bf16_t *) dst_col, K);
                } else {
                    GGML_ABORT("unsupported xtype");
                }
            }
            ggml_backend_tensor_set(x_raw, x_host.data(), 0, x_host.size());
        } else {
            if (xtype == GGML_TYPE_F32) {
                ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
            } else if (xtype == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> xf16(x_f32.size());
                ggml_fp32_to_fp16_row(x_f32.data(), xf16.data(), (int64_t) x_f32.size());
                ggml_backend_tensor_set(x, xf16.data(), 0, xf16.size() * sizeof(ggml_fp16_t));
            } else if (xtype == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> xbf16(x_f32.size());
                ggml_fp32_to_bf16_row(x_f32.data(), xbf16.data(), (int64_t) x_f32.size());
                ggml_backend_tensor_set(x, xbf16.data(), 0, xbf16.size() * sizeof(ggml_bf16_t));
            } else {
                GGML_ABORT("unsupported xtype");
            }
        }
        if (s != nullptr) {
            ggml_backend_tensor_set(s, scale_a->data(), 0, scale_a->size() * sizeof(float));
        }

        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_synchronize(backend);
    }

    std::vector<float> run(int repeat = 1) {
        for (int r = 0; r < repeat; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        std::vector<float> out((size_t) M * (size_t) N, 0.0f);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

    ~persistent_gpu_graph() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

// Case 4: Reverse cross-graph reuse with captured CUDA Graph replay:
//   1) Fresh weight W is first used by Graph A (unaligned N=4 / scaled / F16 src1) on Context A,
//      repeated 5x to warm up, capture, and replay a raw-layout CUDA Graph A.
//   2) Context B runs aligned Graph B on the same W (must NOT repack W behind Graph A's back).
//   3) Context A replays the already-captured Graph A again (must still match CPU reference!).
static int run_reverse_cross_graph_tests(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu_backend) {
    int failures = 0;
    const int64_t K = 512;
    const int64_t M = 64;
    const int64_t N = 4;
    const std::vector<float> w_f32    = make_random_f32((size_t) K * (size_t) M, 611, 0.5f);
    const std::vector<float> x4       = make_random_f32((size_t) K * (size_t) N, 612, 1.0f);
    const std::vector<float> scale_ch = make_random_f32((size_t) M, 613, 1.25f);

    ggml_backend_t ctx_a = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_t ctx_b = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(ctx_a != nullptr && ctx_b != nullptr);

    const ggml_type types[] = { GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS };
    for (ggml_type wtype : types) {
        const auto w_bytes = quantize_weights(wtype, w_f32, M, K);
        const auto ref_f32 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, N);
        const auto ref_f16 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F16, x4, N);
        const auto ref_sc  = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, N, &scale_ch);

        // 4a. Reverse: Unaligned N=4 Graph A (5x -> captured) -> Aligned Graph B -> Replay Graph A
        {
            gpu_weight_holder wh(ctx_a, wtype, w_bytes, K, M);
            persistent_gpu_graph ga(ctx_a, wh.w, x4, N, GGML_TYPE_F32, /*x_byte_offset=*/4, nullptr);
            persistent_gpu_graph gb(ctx_b, wh.w, x4, N, GGML_TYPE_F32, /*x_byte_offset=*/0, nullptr);

            auto oa1 = ga.run(5); // warmup + capture + replay raw Graph A
            auto ob  = gb.run(3); // aligned Graph B on ctx_b
            auto oa2 = ga.run(3); // replay already-captured Graph A on ctx_a!

            char label[128];
            std::snprintf(label, sizeof(label), "rev_unaligned_gA_initial %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f32, oa1)) failures++;
            std::snprintf(label, sizeof(label), "rev_unaligned_gB_aligned %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f32, ob)) failures++;
            std::snprintf(label, sizeof(label), "rev_unaligned_gA_replay %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f32, oa2)) failures++;
        }

        // 4b. Reverse: Scaled N=4 Graph A (5x -> captured) -> Aligned Graph B -> Replay Graph A
        {
            gpu_weight_holder wh(ctx_a, wtype, w_bytes, K, M);
            persistent_gpu_graph ga(ctx_a, wh.w, x4, N, GGML_TYPE_F32, 0, &scale_ch);
            persistent_gpu_graph gb(ctx_b, wh.w, x4, N, GGML_TYPE_F32, 0, nullptr);

            auto oa1 = ga.run(5);
            auto ob  = gb.run(3);
            auto oa2 = ga.run(3);

            char label[128];
            std::snprintf(label, sizeof(label), "rev_scaled_gA_initial %s", ggml_type_name(wtype));
            if (!check_case(label, ref_sc, oa1)) failures++;
            std::snprintf(label, sizeof(label), "rev_scaled_gB_aligned %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f32, ob)) failures++;
            std::snprintf(label, sizeof(label), "rev_scaled_gA_replay %s", ggml_type_name(wtype));
            if (!check_case(label, ref_sc, oa2)) failures++;
        }

        // 4c. Reverse: F16 src1 N=4 Graph A (5x -> captured) -> Aligned F32 Graph B -> Replay Graph A
        {
            gpu_weight_holder wh(ctx_a, wtype, w_bytes, K, M);
            persistent_gpu_graph ga(ctx_a, wh.w, x4, N, GGML_TYPE_F16, 0, nullptr);
            persistent_gpu_graph gb(ctx_b, wh.w, x4, N, GGML_TYPE_F32, 0, nullptr);

            auto oa1 = ga.run(5);
            auto ob  = gb.run(3);
            auto oa2 = ga.run(3);

            char label[128];
            std::snprintf(label, sizeof(label), "rev_f16_gA_initial %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f16, oa1)) failures++;
            std::snprintf(label, sizeof(label), "rev_f16_gB_aligned %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f32, ob)) failures++;
            std::snprintf(label, sizeof(label), "rev_f16_gA_replay %s", ggml_type_name(wtype));
            if (!check_case(label, ref_f16, oa2)) failures++;
        }
    }

    // 4d. Same-graph reverse order: Node 0 unaligned MUL_MAT, Node 1 aligned MUL_MAT on fresh W (5x replay)
    {
        const ggml_type wtype = GGML_TYPE_IQ3_S;
        const auto w_bytes = quantize_weights(wtype, w_f32, M, K);
        const auto ref_f32 = cpu_ref_mul_mat(cpu_backend, wtype, w_bytes, K, M, GGML_TYPE_F32, x4, N);
        gpu_weight_holder wh(ctx_a, wtype, w_bytes, K, M);

        ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (4 + K * N * sizeof(float) + 64));
        ggml_tensor * x_un  = ggml_view_2d(ctx, x_raw, K, N, (size_t) K * sizeof(float), 4);
        x_un->type  = GGML_TYPE_F32;
        x_un->nb[0] = sizeof(float);
        ggml_tensor * x_al  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

        ggml_tensor * y_un = ggml_mul_mat(ctx, wh.w, x_un);
        ggml_tensor * y_al = ggml_mul_mat(ctx, wh.w, x_al);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, ctx_a);
        GGML_ASSERT(buf != nullptr);
        std::vector<uint8_t> raw_un(4 + x4.size() * sizeof(float) + 64, 0);
        std::memcpy(raw_un.data() + 4, x4.data(), x4.size() * sizeof(float));
        ggml_backend_tensor_set(x_raw, raw_un.data(), 0, raw_un.size());
        ggml_backend_tensor_set(x_al,  x4.data(), 0, x4.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y_un);
        ggml_build_forward_expand(gf, y_al);
        for (int r = 0; r < 5; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(ctx_a, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(ctx_a);

        std::vector<float> o_un((size_t) M * (size_t) N), o_al((size_t) M * (size_t) N);
        ggml_backend_tensor_get(y_un, o_un.data(), 0, o_un.size() * sizeof(float));
        ggml_backend_tensor_get(y_al, o_al.data(), 0, o_al.size() * sizeof(float));
        if (!check_case("same_graph_rev_y0_unaligned IQ3_S N=4 (5x)", ref_f32, o_un)) failures++;
        if (!check_case("same_graph_rev_y1_aligned IQ3_S N=4 (5x)",   ref_f32, o_al)) failures++;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(ctx_b);
    ggml_backend_free(ctx_a);
    return failures;
}

// Case 5: Concurrent mixed raw-layout reads (unaligned / scaled / F16) vs aligned repacking
// across 8 independent CUDA contexts sharing fresh large weights, with multi-step replay + post-race replay.
static int run_concurrent_mixed_tests(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu_backend) {
    int failures = 0;
    constexpr int n_threads = 8; // 4 aligned + 2 unaligned F32 + 1 scaled + 1 F16
    constexpr int n_weights = 8;
    constexpr int n_rounds  = 10;
    const int64_t K = 2048;
    const int64_t M = 2048;
    const int64_t N = 4;

    const ggml_type wtypes[n_weights] = {
        GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K,
        GGML_TYPE_Q3_K,  GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K,
    };

    std::vector<std::vector<uint8_t>> w_bytes(n_weights);
    const std::vector<float> x_f32    = make_random_f32((size_t) K * (size_t) N, 888, 1.0f);
    const std::vector<float> scale_ch = make_random_f32((size_t) M, 889, 1.25f);
    std::vector<std::vector<float>> ref_f32(n_weights), ref_f16(n_weights), ref_sc(n_weights);
    for (int wi = 0; wi < n_weights; ++wi) {
        auto wf = make_random_f32((size_t) K * (size_t) M, 2000 + wi, 0.25f);
        w_bytes[wi] = quantize_weights(wtypes[wi], wf, M, K);
        ref_f32[wi] = cpu_ref_mul_mat(cpu_backend, wtypes[wi], w_bytes[wi], K, M, GGML_TYPE_F32, x_f32, N);
        ref_f16[wi] = cpu_ref_mul_mat(cpu_backend, wtypes[wi], w_bytes[wi], K, M, GGML_TYPE_F16, x_f32, N);
        ref_sc [wi] = cpu_ref_mul_mat(cpu_backend, wtypes[wi], w_bytes[wi], K, M, GGML_TYPE_F32, x_f32, N, &scale_ch);
    }

    std::vector<ggml_backend_t> backends(n_threads, nullptr);
    for (int t = 0; t < n_threads; ++t) {
        backends[t] = ggml_backend_dev_init(gpu_dev, nullptr);
        GGML_ASSERT(backends[t] != nullptr);
    }

    int round_failures = 0;
    double worst_nmse = 0.0;
    bool any_nonfinite = false;

    for (int round = 0; round < n_rounds; ++round) {
        ggml_init_params wparams = { ggml_tensor_overhead() * (n_weights + 4), nullptr, true };
        ggml_context * wctx = ggml_init(wparams);
        std::vector<ggml_tensor *> ws(n_weights);
        for (int wi = 0; wi < n_weights; ++wi) {
            ws[wi] = ggml_new_tensor_2d(wctx, wtypes[wi], K, M);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", wi);
            ggml_set_name(ws[wi], nm);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backends[0]);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int wi = 0; wi < n_weights; ++wi) {
            ggml_backend_tensor_set(ws[wi], w_bytes[wi].data(), 0, w_bytes[wi].size());
        }
        ggml_backend_synchronize(backends[0]);

        simple_barrier bar_start(n_threads);
        simple_barrier bar_replay(n_threads);
        std::atomic<int> err_count{0};
        std::mutex stats_mu;

        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&, t]() {
                // Modes: 0..3 = aligned F32, 4..5 = unaligned F32 (4B offset), 6 = scaled F32, 7 = F16 src1.
                const bool is_unaligned = (t == 4 || t == 5);
                const bool is_scaled    = (t == 6);
                const bool is_f16       = (t == 7);
                const ggml_type xtype   = is_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
                const size_t x_off      = is_unaligned ? 4 : 0;
                const size_t x_es       = ggml_type_size(xtype);
                const size_t x_stride   = (size_t) K * x_es;
                const size_t x_backing  = x_off + x_stride * (size_t) N + 64;

                ggml_init_params gp = { ggml_tensor_overhead() * (n_weights * 2 + 12) + ggml_graph_overhead(), nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * x_raw = nullptr;
                ggml_tensor * x = nullptr;
                if (x_off != 0) {
                    x_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) x_backing);
                    x = ggml_view_2d(ctx, x_raw, K, N, x_stride, x_off);
                    x->type  = xtype;
                    x->nb[0] = x_es;
                    x->nb[1] = x_stride;
                    x->nb[2] = x_stride * (size_t) N;
                    x->nb[3] = x->nb[2];
                } else {
                    x = ggml_new_tensor_2d(ctx, xtype, K, N);
                }
                ggml_tensor * s = is_scaled ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M) : nullptr;
                ggml_cgraph * gf = ggml_new_graph(ctx);
                std::vector<ggml_tensor *> ys(n_weights);
                // Alternate traversal order across threads to maximize overlap on every weight.
                for (int step = 0; step < n_weights; ++step) {
                    const int wi = (t & 1) ? (n_weights - 1 - step) : step;
                    ys[wi] = is_scaled ? ggml_mul_mat_ext(ctx, ws[wi], x, s, nullptr) : ggml_mul_mat(ctx, ws[wi], x);
                    ggml_build_forward_expand(gf, ys[wi]);
                }

                ggml_backend_buffer_t io_buf = ggml_backend_alloc_ctx_tensors(ctx, backends[t]);
                GGML_ASSERT(io_buf != nullptr);
                if (x_raw != nullptr) {
                    std::vector<uint8_t> x_host(x_backing, 0);
                    std::memcpy(x_host.data() + x_off, x_f32.data(), x_f32.size() * sizeof(float));
                    ggml_backend_tensor_set(x_raw, x_host.data(), 0, x_host.size());
                } else if (is_f16) {
                    std::vector<ggml_fp16_t> xf16(x_f32.size());
                    ggml_fp32_to_fp16_row(x_f32.data(), xf16.data(), (int64_t) x_f32.size());
                    ggml_backend_tensor_set(x, xf16.data(), 0, xf16.size() * sizeof(ggml_fp16_t));
                } else {
                    ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
                }
                if (s != nullptr) {
                    ggml_backend_tensor_set(s, scale_ch.data(), 0, scale_ch.size() * sizeof(float));
                }
                ggml_backend_synchronize(backends[t]);

                auto verify_outputs = [&]() {
                    std::vector<float> got((size_t) M * (size_t) N);
                    for (int wi = 0; wi < n_weights; ++wi) {
                        ggml_backend_tensor_get(ys[wi], got.data(), 0, got.size() * sizeof(float));
                        const auto & ref = is_scaled ? ref_sc[wi] : (is_f16 ? ref_f16[wi] : ref_f32[wi]);
                        const metrics_t m = compare_f32(ref, got);
                        {
                            std::lock_guard<std::mutex> lk(stats_mu);
                            worst_nmse = std::max(worst_nmse, m.nmse);
                            any_nonfinite = any_nonfinite || m.has_nonfinite;
                        }
                        if (m.has_nonfinite || m.nmse > 5e-3) {
                            err_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                };

                // Phase 1: Simultaneous first use + 4 replays (captures per-context CUDA graphs).
                bar_start.wait();
                for (int r = 0; r < 5; ++r) {
                    GGML_ASSERT(ggml_backend_graph_compute(backends[t], gf) == GGML_STATUS_SUCCESS);
                }
                ggml_backend_synchronize(backends[t]);
                verify_outputs();

                // Phase 2: All contexts have finished; replay each captured CUDA graph again.
                bar_replay.wait();
                GGML_ASSERT(ggml_backend_graph_compute(backends[t], gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backends[t]);
                verify_outputs();

                ggml_backend_buffer_free(io_buf);
                ggml_free(ctx);
            });
        }
        for (auto & th : threads) th.join();

        if (err_count.load() > 0) {
            std::printf("[FAIL] concurrent_mixed round=%d errs=%d worst_nmse=%.3e%s\n",
                round, err_count.load(), worst_nmse, any_nonfinite ? " (NON-FINITE!)" : "");
            round_failures++;
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    for (auto b : backends) {
        ggml_backend_free(b);
    }

    if (round_failures == 0) {
        std::printf("[PASS] concurrent_mixed (%d rounds x %d mixed threads x %d weights + replay) worst_nmse=%.3e\n",
            n_rounds, n_threads, n_weights, worst_nmse);
    } else {
        failures += round_failures;
    }
    return failures;
}

} // namespace

int main(int argc, char ** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            filter = argv[++i];
        }
    }

    ggml_backend_load_all();

    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && std::strncmp(name, "CUDA", 4) == 0) {
                gpu_dev = dev;
                break;
            }
        }
    }
    if (!gpu_dev) {
        std::printf("SKIP: no CUDA device found\n");
        return 0;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev != nullptr);

    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
    ggml_backend_t gpu_backend = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(cpu_backend != nullptr && gpu_backend != nullptr);

    std::printf("Testing SoA repack on %s (%s)\n", ggml_backend_dev_name(gpu_dev), ggml_backend_dev_description(gpu_dev));

    int failures = 0;
    if (filter.empty() || filter == "single") {
        failures += run_single_graph_mismatch_tests(cpu_backend, gpu_backend);
    }
    if (filter.empty() || filter == "xgraph") {
        failures += run_cross_graph_reuse_tests(cpu_backend, gpu_backend);
    }
    if (filter.empty() || filter == "concurrent") {
        failures += run_concurrent_first_repack_test(gpu_dev, cpu_backend);
    }
    if (filter.empty() || filter == "reverse_xgraph") {
        failures += run_reverse_cross_graph_tests(gpu_dev, cpu_backend);
    }
    if (filter.empty() || filter == "concurrent_mixed") {
        failures += run_concurrent_mixed_tests(gpu_dev, cpu_backend);
    }

    ggml_backend_free(gpu_backend);
    ggml_backend_free(cpu_backend);

    if (failures > 0) {
        std::printf("FAILED: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
