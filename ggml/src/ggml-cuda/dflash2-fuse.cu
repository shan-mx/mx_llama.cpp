// Small operations between matmuls in DFlash2 draft layers, fused with each other and directly into INT8-MMA soa-repack p2 activations.

#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "dflash2.cuh"
#include "fusion.cuh"
#include "soa-repack.cuh"
#include "soa-p2.cuh"

#include <cstring>

struct d2_conv {
    const float * x, * dyn, * base, * res; // res: x if there is none
    int     n;
    int     group;
    int     block;
    int64_t stride_dyn;
};

static d2_conv d2_conv_args(const ggml_tensor * t) {
    const ggml_tensor * dyn  = t->src[1];
    const int side     = ggml_get_op_params_i32(t, 1);
    const int n_groups = dyn->ne[0]/4;
    return { (const float *) t->src[0]->data, (const float *) dyn->data + side*2*n_groups, (const float *) t->src[2]->data + side*2*t->ne[0],
        (const float *) (t->src[3] ? t->src[3] : t->src[0])->data, (int) t->ne[0], (int) t->ne[0]/n_groups, ggml_get_op_params_i32(t, 0), dyn->ne[0] };
}

static bool d2_conv_supported(const ggml_tensor * t) {
    return t->op == GGML_OP_DFLASH2_CONV && t->src[2]->ne[1] == 2 && t->ne[0] % 256 == 0 && 4*t->ne[0] % (4*t->src[1]->ne[0]) == 0;
}

struct d2_conv_in {
    float  c[2];
    float4 b[2], x[2], r;
};

static __device__ __forceinline__ void d2_conv_load(d2_conv_in & v, const d2_conv & a, const int t, const int i) {
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        v.c[tap] = a.dyn[t*a.stride_dyn + tap*(a.n/a.group) + i/a.group];
        v.b[tap] = *(const float4 *) (a.base + tap*a.n + i);
        v.x[tap] = *(const float4 *) (a.x + (int64_t) max(t - tap, 0)*a.n + i);
    }
    v.r = *(const float4 *) (a.res + (int64_t) t*a.n + i);
}

static __device__ __forceinline__ float4 d2_conv_eval(const d2_conv_in & v, const d2_conv & a, const int t, const bool res) {
    const bool two = t % a.block > 0;
    const auto eval = [&](const float b0, const float x0, const float b1, const float x1, const float r) {
        float sum = __fmul_rn(__fadd_rn(v.c[0], b0), x0);
        sum = two ? __fadd_rn(sum, __fmul_rn(__fadd_rn(v.c[1], b1), x1)) : sum;
        return res ? __fadd_rn(sum, r) : sum;
    };
    return make_float4(eval(v.b[0].x, v.x[0].x, v.b[1].x, v.x[1].x, v.r.x), eval(v.b[0].y, v.x[0].y, v.b[1].y, v.x[1].y, v.r.y),
        eval(v.b[0].z, v.x[0].z, v.b[1].z, v.x[1].z, v.r.z), eval(v.b[0].w, v.x[0].w, v.b[1].w, v.x[1].w, v.r.w));
}

// sum = conv(..) [+ res], out = rms_norm(sum)*w, one block per position
template <bool is_res>
static __global__ void __launch_bounds__(1024, 1) d2_conv_norm(
        const d2_conv a, const float4 * w, float4 * sum, float4 * out, const float eps, const int n4) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_sum[32];

    d2_conv_in in[2];
    float4 v[2], f[2];
    float  total = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            d2_conv_load(in[k], a, t, 4*i);
            f[k] = w[i];
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            v[k] = d2_conv_eval(in[k], a, t, is_res);
            if (sum) {
                sum[(int64_t) t*n4 + i] = v[k];
            }
            total += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
        }
    }
    total = block_reduce<block_reduce_method::SUM, 1024>(total, s_sum);
    const float s = rsqrtf(total/(4*n4) + eps);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            out[(int64_t) t*n4 + i] = make_float4(s*v[k].x*f[k].x, s*v[k].y*f[k].y, s*v[k].z*f[k].z, s*v[k].w*f[k].w);
        }
    }
}

// dst = conv(..) [+ res] AND quantize directly into INT8-MMA p2 activations for soa-repack matmul(s).
template <bool is_res>
static __global__ void __launch_bounds__(256) d2_conv_quantize_p2(
        const d2_conv a, float * __restrict__ dst,
        u4_act_p2_q * __restrict__ aq, u4_act_p2_s * __restrict__ as,
        const int ncg_total, const int ncol) {
    const int u  = blockIdx.x;
    const int cg = blockIdx.y;
    const int n  = threadIdx.y;
    const int c  = cg * 8 + n;

    float4 v[2] = {};
    if (c < ncol) {
        const int i = u*256 + u4_offset(threadIdx.x);
        d2_conv_in in[2];
        d2_conv_load(in[0], a, c, i);
        d2_conv_load(in[1], a, c, i + 32);
        dst += (int64_t) c*a.n + i;
        *(float4 *) dst        = v[0] = d2_conv_eval(in[0], a, c, is_res);
        *(float4 *) (dst + 32) = v[1] = d2_conv_eval(in[1], a, c, is_res);
    }
    const int64_t out_idx = (int64_t) u * ncg_total + cg;
    u4_quant_p2_warp(*(const float (*)[8]) v, 1.0f, nullptr, aq[out_idx], as[out_idx], n, c < ncol);
}

static constexpr int D2_LAYERS = 8;
static constexpr int D2_HEAD   = 128;

struct d2_kv_args {
    struct {
        const float4 * q, * k, * v, * wq, * wk;
        float4 * q_out;
        half   * k_cache, * v_cache;
    } layer[D2_LAYERS];
    const int64_t * k_idxs, * v_idxs;
    const int32_t * pos;
    float   eps, theta_scale, freq_scale, attn_factor;
    int     n_q, n_kv;
    int64_t stride;
};

// One warp per head vector of 128 values. Q: RMS norm*wq, rope -> F32; K: same with wk -> F16 cache; V -> F16 cache.
static __global__ void __launch_bounds__(256, 1) d2_kv(const __grid_constant__ d2_kv_args a, const int n_vec, const int n_vec_layer) {
    const int lane = threadIdx.x%32;
    const int i    = blockIdx.x*8 + threadIdx.x/32;
    if (i >= n_vec) {
        return;
    }
    const auto & l   = a.layer[i/n_vec_layer];
    const int n_row  = a.n_q + 2*a.n_kv;
    const int row    = i%n_vec_layer/n_row;
    const int h      = i%n_vec_layer%n_row;
    const bool is_q  = h < a.n_q, is_v = h >= a.n_q + a.n_kv;
    const int head   = is_q ? h : is_v ? h - a.n_q - a.n_kv : h - a.n_q;

    float4 x = (is_q ? l.q : is_v ? l.v : l.k)[(row*(is_q ? a.n_q : a.n_kv) + head)*32 + lane];
    if (!is_v) {
        const float4 w = (is_q ? l.wq : l.wk)[lane];
        const int  pos = a.pos[row];
        float sum = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
#pragma unroll
        for (int o = 16; o > 0; o /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, o);
        }
        const float s = rsqrtf(sum/D2_HEAD + a.eps);
        const float v[4] = { s*x.x*w.x, s*x.y*w.y, s*x.z*w.z, s*x.w*w.w };
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float theta = a.freq_scale*(pos*powf(a.theta_scale, (float) (lane%16*4 + j)));
            const float c  = cosf(theta)*a.attn_factor;
            const float sn = sinf(theta)*a.attn_factor;
            const float o  = __shfl_xor_sync(0xffffffff, v[j], 16);
            y[j] = lane < 16 ? v[j]*c - o*sn : o*sn + v[j]*c;
        }
        x = make_float4(y[0], y[1], y[2], y[3]);
    }
    if (is_q) {
        l.q_out[(row*a.n_q + head)*32 + lane] = x;
    } else {
        half2 * c = (half2 *) ((is_v ? l.v_cache : l.k_cache) + (is_v ? a.v_idxs : a.k_idxs)[row]*a.stride + head*D2_HEAD) + 2*lane;
        c[0] = __floats2half2_rn(x.x, x.y);
        c[1] = __floats2half2_rn(x.z, x.w);
    }
}

//
// matching
//

static int d2_next(const ggml_cgraph * g, int i) {
    do {
        ++i;
    } while (i < g->n_nodes && ggml_cuda_is_view_or_noop(g->nodes[i]));
    return i;
}

static bool d2_is(const ggml_cgraph * g, const int i, const ggml_op op) {
    return i < g->n_nodes && g->nodes[i]->op == op;
}

static const ggml_tensor * d2_root(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE || ((t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE) && t->view_offs == 0)) {
        t = t->src[0];
    }
    return t;
}

static bool d2_elidable(const ggml_cgraph * g, int i, const int user) {
    for (; i < user; ++i) {
        if ((g->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, i) != 1) {
            return false;
        }
    }
    return true;
}

static bool d2_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static const ggml_tensor * d2_norm_weight(const ggml_cgraph * g, const int i, const int64_t n) {
    if (!d2_is(g, i, GGML_OP_RMS_NORM) || !d2_is(g, i + 1, GGML_OP_MUL) || !d2_elidable(g, i, i + 1)) {
        return nullptr;
    }
    const ggml_tensor * norm = g->nodes[i], * mul = g->nodes[i + 1];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[1] == norm ? mul->src[0] : nullptr;
    return w && norm->ne[0] == n && d2_f32(norm->src[0]) && d2_f32(mul) && ggml_are_same_shape(mul, norm) && d2_f32(w) && ggml_nelements(w) == n ? w : nullptr;
}

// DFLASH2_CONV -> RMS_NORM -> MUL
static int d2_fuse_conv_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    const ggml_tensor * conv = g->nodes[i];
    if (!d2_conv_supported(conv)) {
        return 0;
    }
    const int in = i + 1;
    const int64_t n = conv->ne[0];
    const ggml_tensor * w = n % 64 == 0 && n >= 1024 && n <= 8192 && ggml_nrows(conv) <= 64 ? d2_norm_weight(g, in, n) : nullptr;
    if (!w || g->nodes[in]->src[0] != conv) {
        return 0;
    }
    ggml_tensor * out = g->nodes[in + 1];
    for (const ggml_tensor * s : { conv->src[0], conv->src[1], conv->src[3] }) {
        if (s && ggml_cuda_tensors_overlap(out, s)) {
            return 0;
        }
    }
    if (conv->data != out->data && ggml_cuda_tensors_overlap(conv, out)) {
        return 0;
    }
    const bool write_sum = out->data != conv->data;
    float eps;
    memcpy(&eps, g->nodes[in]->op_params, sizeof(float));

    const ggml_cuda_kernel_launch_params params(dim3(ggml_nrows(out), 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    const auto kernel = conv->src[3] ? d2_conv_norm<true> : d2_conv_norm<false>;
    ggml_cuda_kernel_launch(kernel, params, d2_conv_args(conv), (const float4 *) w->data,
        write_sum ? (float4 *) conv->data : (float4 *) nullptr, (float4 *) out->data, eps, (int) n/4);
    return (in + 1) - i;
}

// DFLASH2_CONV -> sibling soa-repack matmul(s)
static int d2_fuse_conv(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    const ggml_tensor * conv = g->nodes[i];
    if (!d2_conv_supported(conv) || conv->ne[2] != 1 || conv->ne[3] != 1) {
        return 0;
    }
    const int cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int ncol = (int) conv->ne[1];
    const int im   = d2_next(g, i);
    if (im >= g->n_nodes) {
        return 0;
    }

    const ggml_tensor * src0s[12];
    ggml_tensor       * dsts[12];
    int n_mats = 0;
    int last_j = i;

    for (int k = im; k < g->n_nodes && n_mats < 12; ++k) {
        ggml_tensor * nk = g->nodes[k];
        if (ggml_cuda_is_view_or_noop(nk)) {
            continue;
        }
        if (nk->op != GGML_OP_MUL_MAT || nk->src[1] != conv || ggml_is_empty(nk) ||
                ggml_get_src_scale(nk, 0) != nullptr || ggml_get_op_params_i32(nk, 1) != GGML_HINT_NONE ||
                ggml_get_op_params_i32(nk, 2) != 0 ||
                (ncol > 32 && nk->type != GGML_TYPE_F32) ||
                !ggml_cuda_soa_repack_prequant_supported(nk->src[0], conv, nk, cc)) {
            break;
        }
        bool overlap = false;
        for (int m = 0; m < n_mats; ++m) {
            if (ggml_cuda_tensors_overlap(dsts[m], nk)) {
                overlap = true;
                break;
            }
        }
        if (overlap) {
            break;
        }
        src0s[n_mats] = nk->src[0];
        dsts[n_mats]  = nk;
        n_mats++;
        last_j = k;
    }
    if (n_mats == 0) {
        return 0;
    }

    const int nu        = (int) (conv->ne[0] / QK_K);
    const int ncg_total = ggml_cuda_soa_repack_p2_ncg_total(ncol);
    ggml_cuda_pool_alloc<u4_act_p2_q> aq(ctx.pool(), (size_t) nu * ncg_total);
    ggml_cuda_pool_alloc<u4_act_p2_s> as(ctx.pool(), (size_t) nu * ncg_total);

    const auto kernel = conv->src[3] ? d2_conv_quantize_p2<true> : d2_conv_quantize_p2<false>;
    kernel<<<dim3(nu, ncg_total), dim3(32, 8), 0, ctx.stream()>>>(
        d2_conv_args(conv), (float *) conv->data, aq.get(), as.get(), ncg_total, ncol);
    ggml_cuda_mul_mat_soa_repack_prequant(ctx, src0s, dsts, n_mats, aq.get(), as.get(), ncol);
    return last_j - i;
}

// DFlash2 FLASH_ATTN_EXT -> soa-repack wo matmul
static int d2_fuse_attn(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    ggml_tensor * fa = g->nodes[i];
    const int im = d2_next(g, i);
    if (!ggml_cuda_dflash2_attn_supported(fa) || im >= g->n_nodes) {
        return 0;
    }
    ggml_tensor * mm = g->nodes[im];
    if (mm->op != GGML_OP_MUL_MAT || ggml_is_empty(mm) || ggml_get_src_scale(mm, 0) != nullptr ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(mm, 2) != 0) {
        return 0;
    }
    const ggml_tensor * x = mm->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (d2_root(x) != fa || x->data != fa->data || !ggml_is_contiguous(x) ||
            x->ne[0] != fa->ne[0]*fa->ne[1] || x->ne[0] % 256 != 0 ||
            !ggml_cuda_soa_repack_prequant_supported(mm->src[0], x, mm, cc)) {
        return 0;
    }
    ggml_cuda_dflash2_attn(ctx, fa, mm);
    return im - i;
}

// [RMS_NORM, MUL, ROPE (Q),] RMS_NORM, MUL, ROPE, SET_ROWS (K), SET_ROWS (V), also across multiple injection layers.
static int d2_fuse_kv(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    d2_kv_args a = {};
    const ggml_tensor * rope0 = nullptr, * k0 = nullptr, * v0 = nullptr;
    int n_layers = 0, last = i;

    const auto match_rope = [&](int & j, const ggml_tensor *& x, const ggml_tensor *& w) -> const ggml_tensor * {
        w = d2_norm_weight(g, j, D2_HEAD);
        const int ir = j + 2;
        if (!w || !d2_is(g, ir, GGML_OP_ROPE) || g->nodes[ir]->src[0] != g->nodes[j + 1] || !d2_elidable(g, j + 1, ir)) {
            return nullptr;
        }
        const ggml_tensor * rope = g->nodes[ir];
        const int32_t * p = (const int32_t *) rope->op_params;
        float ext_factor;
        memcpy(&ext_factor, p + 7, sizeof(float));
        if (p[1] != D2_HEAD || p[2] != GGML_ROPE_TYPE_NEOX || ext_factor != 0.0f || rope->src[2] || rope->ne[3] != 1 || !d2_f32(rope) ||
                (rope0 && (rope->src[1] != rope0->src[1] || memcmp(p, rope0->op_params, sizeof(rope->op_params)) != 0))) {
            return nullptr;
        }
        float eps;
        memcpy(&eps, g->nodes[j]->op_params, sizeof(float));
        if (rope0 && eps != a.eps) {
            return nullptr;
        }
        a.eps = eps;
        rope0 = rope;
        x     = g->nodes[j]->src[0];
        j     = ir;
        return rope;
    };
    const auto match_store = [&](const int j, const ggml_tensor * x) {
        const ggml_tensor * s = g->nodes[j];
        return d2_is(g, j, GGML_OP_SET_ROWS) && d2_root(s->src[0]) == x && s->type == GGML_TYPE_F16 && s->src[1]->type == GGML_TYPE_I64 &&
            s->ne[0] == x->ne[0]*x->ne[1] && s->ne[2]*s->ne[3] == 1 && s->src[1]->ne[0] == x->ne[2] && ggml_nrows(s->src[0]) == x->ne[2] && ggml_is_contiguous(s->src[0]);
    };

    for (int j = i; j < g->n_nodes && n_layers < D2_LAYERS; j = d2_next(g, last)) {
        auto & l = a.layer[n_layers];
        const ggml_tensor * q = nullptr, * q_rope = nullptr, * k, * wq = nullptr, * wk;
        const ggml_tensor * k_rope = match_rope(j, k, wk);
        if (!k_rope) {
            break;
        }
        int js = d2_next(g, j);
        if (n_layers == 0 && d2_is(g, js, GGML_OP_RMS_NORM)) {
            q = k, wq = wk, q_rope = k_rope;
            j = js;
            if (!(k_rope = match_rope(j, k, wk))) {
                break;
            }
            js = d2_next(g, j);
        }
        const int jv = d2_next(g, js);
        if (!match_store(js, k_rope) || !d2_elidable(g, j, js) || jv >= g->n_nodes || g->nodes[jv]->op != GGML_OP_SET_ROWS) {
            break;
        }
        const ggml_tensor * ks = g->nodes[js], * vs = g->nodes[jv], * v = d2_root(vs->src[0]);
        if (v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) || ggml_nelements(v) != ggml_nelements(k) || vs->type != GGML_TYPE_F16 || vs->ne[0] != ks->ne[0] ||
                vs->ne[2]*vs->ne[3] != 1 || vs->nb[1] != ks->nb[1] || vs->src[1]->type != GGML_TYPE_I64 || vs->src[1]->ne[0] != k->ne[2] ||
                ggml_nrows(vs->src[0]) != k->ne[2] || !ggml_is_contiguous(vs->src[0]) ||
                (k0 && (ks->src[1] != k0->src[1] || vs->src[1] != v0->src[1] || ks->nb[1] != k0->nb[1] || ks->ne[0] != k0->ne[0]))) {
            break;
        }
        if (q && ((q_rope->data != q->data && ggml_cuda_tensors_overlap(q_rope, q)) || ggml_cuda_tensors_overlap(q_rope, k) ||
                ggml_cuda_tensors_overlap(q_rope, v) || q->ne[2] != k->ne[2])) {
            break;
        }
        l = { q ? (const float4 *) q->data : nullptr, (const float4 *) k->data, (const float4 *) v->data, q ? (const float4 *) wq->data : nullptr,
            (const float4 *) wk->data, q ? (float4 *) q_rope->data : nullptr, (half *) ks->data, (half *) vs->data };
        a.n_q  = q ? q->ne[1] : 0;
        a.n_kv = k->ne[1];
        k0 = ks, v0 = vs;
        last = jv;
        n_layers++;
        if (q) {
            break;
        }
    }
    if (n_layers == 0) {
        return 0;
    }
    float freq_base;
    memcpy(&freq_base,     (const int32_t *) rope0->op_params + 5, sizeof(float));
    memcpy(&a.freq_scale,  (const int32_t *) rope0->op_params + 6, sizeof(float));
    memcpy(&a.attn_factor, (const int32_t *) rope0->op_params + 8, sizeof(float));
    a.theta_scale = powf(freq_base, -2.0f/D2_HEAD);
    a.pos    = (const int32_t *) rope0->src[1]->data;
    a.k_idxs = (const int64_t *) k0->src[1]->data;
    a.v_idxs = (const int64_t *) v0->src[1]->data;
    a.stride = k0->nb[1]/sizeof(half);

    const int n_vec_layer = (a.n_q + 2*a.n_kv)*k0->src[1]->ne[0];
    const int n_vec       = n_layers*n_vec_layer;
    d2_kv<<<(n_vec + 7)/8, 256, 0, ctx.stream()>>>(a, n_vec, n_vec_layer);
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

int ggml_cuda_dflash2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_DFLASH2_CONV:
            if (const int n = d2_fuse_conv_norm(ctx, cgraph, i)) {
                return n;
            }
            return d2_fuse_conv(ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return d2_fuse_kv(ctx, cgraph, i);
        case GGML_OP_FLASH_ATTN_EXT:
            return d2_fuse_attn(ctx, cgraph, i);
        default:
            return 0;
    }
}

void ggml_cuda_dflash2_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        ggml_tensor * conv = cgraph->nodes[i];
        if (conv->op == GGML_OP_DFLASH2_CONV && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 1]->src[0] == conv) {
            for (ggml_tensor * s : { conv->src[0], conv->src[1], conv->src[3] }) {
                if (s) {
                    params->add_alloc_dep(params->user_data, s, cgraph->nodes[i + 2]);
                }
            }
        }
    }
}
