#include "smallops.cuh"
#include "fusion.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "smallops-fattn.cuh"
#include "smallops-kernels.cuh"
#include "u4.cuh"
#include "u4-prefill.cuh"
#include "gsq-repack.cuh"

#include <algorithm>
#include <climits>
#include <cstring>
#include <type_traits>

static bool so_q8_attn_enabled(const bool kq4) {
    const char * e = getenv("GLIMMER_Q8_ATTN");
    if (!e || !e[0] || strcmp(e, "auto") == 0) {
        return kq4;
    }
    return atoi(e) != 0;
}

static int so_maskfree_skip_mode() { // -1: auto, 0: force off, 1: force on
    static const int mode = [] {
        const char * e = getenv("GLIMMER_MASKFREE_SKIP");
        if (e == nullptr || !e[0] || strcmp(e, "auto") == 0) {
            return -1;
        }
        const int v = atoi(e);
        if (v < 0) {
            return -1;
        }
        return v != 0 ? 1 : 0;
    }();
    return mode;
}

static bool so_w16_dbuf_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GLIMMER_W16_DBUF");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static bool so_s1_attn_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GLIMMER_S1_ATTN");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static int so_s1_batch() {
    static const int batch = [] {
        const char * e = getenv("GLIMMER_S1_BATCH");
        const int v = e && e[0] ? atoi(e) : 16;
        return v >= 32 ? 32 : 16;
    }();
    return batch;
}

template <bool KQ4, bool VQ4, int SNB>
static void so_s1_func_setup() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(smallops_attn_q8blk_s1_maskfree<KQ4, VQ4, SNB>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
}

static void so_s1_prep_launch(const int32_t * kv_pos, const int32_t * q_pos, const int n_swa, const int n_kv,
        const int n_rows, const int slot, const cudaStream_t stream) {
    const int n_words = n_kv/32;
    so_s1_prep_count<<<dim3(n_rows, SO_S1_PREP_P), 32, 0, stream>>>(kv_pos, q_pos, n_swa, n_words, slot);
    CUDA_CHECK(cudaGetLastError());
    so_s1_prep_offsets<<<1, 256, 0, stream>>>(n_rows, slot);
    CUDA_CHECK(cudaGetLastError());
    so_s1_prep_scatter<<<dim3(n_rows, SO_S1_PREP_P), 32, 0, stream>>>(kv_pos, q_pos, n_swa, n_words, slot);
    CUDA_CHECK(cudaGetLastError());
}

// defined in u4.cu
bool ggml_cuda_u4_s8_wants(const ggml_cuda_u4_plan & plan);
int  ggml_cuda_u4_s8_ncg  (int ncol);
void ggml_cuda_u4_set_act_format(bool is_s8);

int ggml_cuda_smallops_mode() {
    static const int mode = [] { const char * e = getenv("SMALLOPS"); return e ? atoi(e) : 15; }();
    return mode;
}

// Walks the nodes from i on, views and reshapes are skipped.
struct so_matcher {
    const ggml_cgraph * cgraph;
    int                 idx;  // next node
    int                 n = 0;
    ggml_tensor *       nodes[16] = {};
    int                 at[16]    = {};

    ggml_tensor * peek(int & j) const {
        for (j = idx; j < cgraph->n_nodes; ++j) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                return cgraph->nodes[j];
            }
        }
        return nullptr;
    }

    // src: required source (through views), optional
    ggml_tensor * next(const ggml_op op, const ggml_tensor * src = nullptr) {
        int j;
        ggml_tensor * t = peek(j);
        if (!t || t->op != op || n == 16 || (src && root(t->src[0]) != src && root(t->src[1]) != src)) {
            return nullptr;
        }
        nodes[n] = t;
        at[n++]  = j;
        idx = j + 1;
        return t;
    }

    // partial: also go through views that start inside of their source
    static const ggml_tensor * root(const ggml_tensor * t, const bool partial = false) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE) && (partial || t->view_offs == 0)) {
            t = t->src[0];
        }
        return t;
    }

    // true if nodes other than outs are only read inside of the group
    bool elidable(const int first, std::initializer_list<const ggml_tensor *> outs) const {
        for (int j = first; j < idx; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            const ggml_tensor * r = root(t, true);
            const bool inner = std::find(nodes, nodes + n, r) != nodes + n;
            if (!inner || std::find(outs.begin(), outs.end(), r) != outs.end() || t->op == GGML_OP_SET_ROWS) {
                continue;
            }
            int uses = 0;
            for (int k = j + 1; k < idx; ++k) {
                for (const ggml_tensor * s : cgraph->nodes[k]->src) {
                    uses += s == t;
                }
            }
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || uses != ggml_node_get_use_count(cgraph, j)) {
                return false;
            }
        }
        return true;
    }
};

// out may be exactly the memory of same, which the kernel reads before it writes there
static bool so_disjoint(const ggml_tensor * out, std::initializer_list<const ggml_tensor *> ins, const ggml_tensor * same = nullptr) {
    for (const ggml_tensor * in : ins) {
        if (in && ggml_cuda_tensors_overlap(out, in) && !(same && in->data == same->data && out->data == same->data)) {
            return false;
        }
    }
    return true;
}

static bool so_f32_cont(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool so_is_hadamard(const ggml_tensor * t, const int n) {
    return t && t->type == GGML_TYPE_F32 && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD && t->src[0]->ne[0] == n && so_f32_cont(t->src[1]);
}

static const ggml_tensor * so_other(const ggml_tensor * t, const ggml_tensor * a) {
    return t->src[0] == a ? t->src[1] : t->src[0];
}

//
// 1: attention inputs
//

struct so_qkv {
    const ggml_tensor * q, * k, * v;    // projections, F32
    const ggml_tensor * wq, * wk;       // norm weights
    const ggml_tensor * rope;           // or nullptr
    ggml_tensor       * q_out;
    const ggml_tensor * k_set, * v_set;
    float               eps;
    int64_t             n_rows;
    ggml_type           type_k, type_v;
    int                 last;
};

static bool so_match_qkv(const ggml_cgraph * cgraph, const int i, so_qkv & m) {
    so_matcher g{cgraph, i};

    // RMS_NORM -> MUL [-> ROPE] -> Hadamard
    const auto side = [&](const ggml_tensor *& x, const ggml_tensor *& w, ggml_tensor *& rope, ggml_tensor *& out) {
        const ggml_tensor * norm = g.next(GGML_OP_RMS_NORM);
        const ggml_tensor * mul  = norm ? g.next(GGML_OP_MUL, norm) : nullptr;
        if (!mul) {
            return false;
        }
        x    = norm->src[0];
        w    = so_other(mul, norm);
        rope = g.next(GGML_OP_ROPE, mul);
        out  = g.next(GGML_OP_MUL_MAT, rope ? rope : mul);
        return so_is_hadamard(out, SO_ROT_K) && x->ne[0] == SO_D && x->ne[3] == 1 && so_f32_cont(x) && so_f32_cont(w) &&
            w->ne[0] == SO_D && ggml_nelements(w) == SO_D && mul->type == GGML_TYPE_F32;
    };

    ggml_tensor * rope_q, * rope_k, * k_out;
    const ggml_tensor * norm_q = cgraph->nodes[i];
    if (norm_q->op != GGML_OP_RMS_NORM || norm_q->ne[0] != SO_D || !side(m.q, m.wq, rope_q, m.q_out)) {
        return false;
    }
    if (!side(m.k, m.wk, rope_k, k_out)) {
        return false;
    }
    const ggml_tensor * v_out = g.next(GGML_OP_MUL_MAT);
    if (!so_is_hadamard(v_out, SO_ROT_V)) {
        return false;
    }
    m.v      = so_matcher::root(v_out->src[1]);
    m.k_set  = g.next(GGML_OP_SET_ROWS, k_out);
    m.v_set  = m.k_set ? g.next(GGML_OP_SET_ROWS, v_out) : nullptr;
    m.n_rows = m.q->ne[2];
    m.rope   = rope_q;
    if (!m.v_set || m.q->ne[1] != 2*SO_HEADS || m.k->ne[1] != 2 || m.k->ne[2] != m.n_rows ||
            !so_f32_cont(m.v) || ggml_nelements(m.v) != 2*SO_D*m.n_rows || !g.elidable(i, { m.q_out })) {
        return false;
    }
    for (const ggml_tensor * s : { m.k_set, m.v_set }) {
        const bool q4 = s->type == GGML_TYPE_Q4_1;
        if ((s->type != GGML_TYPE_Q8_0 && !q4) || s->ne[0] != 2*SO_D || s->ne[2] != 1 ||
                s->nb[1] != (q4 ? SO_ROW_Q4_1 : SO_ROW) || s->src[0]->type != GGML_TYPE_F32 ||
                s->src[1]->type != GGML_TYPE_I64 || s->src[1]->ne[0] != m.n_rows || ggml_nrows(s->src[0]) != m.n_rows) {
            return false;
        }
    }
    m.type_k = m.k_set->type;
    m.type_v = m.v_set->type;
    if ((rope_q == nullptr) != (rope_k == nullptr)) {
        return false;
    }
    if (rope_q) {
        const int32_t * p = (const int32_t *) rope_q->op_params;
        float ext_factor;
        memcpy(&ext_factor, p + 7, sizeof(float));
        if (p[1] != SO_D || p[2] != GGML_ROPE_TYPE_NORMAL || ext_factor != 0.0f || rope_q->src[2] || rope_k->src[2] ||
                rope_q->src[1] != rope_k->src[1] || memcmp(rope_q->op_params, rope_k->op_params, sizeof(rope_q->op_params)) != 0) {
            return false;
        }
    }
    float eps_k;
    memcpy(&m.eps, norm_q->op_params, sizeof(float));
    for (int j = 0; j < g.n; ++j) {
        if (g.nodes[j]->op == GGML_OP_RMS_NORM) {
            memcpy(&eps_k, g.nodes[j]->op_params, sizeof(float));
            if (eps_k != m.eps) {
                return false;
            }
        }
    }
    m.last = g.at[g.n - 1];
    return true;
}

//
// 2: attention
//

struct so_attn {
    const ggml_tensor * fa;
    const ggml_tensor * gate; // input of the sigmoid or nullptr
    ggml_tensor       * out;
    int                 last;
};

static bool so_match_attn(const ggml_cgraph * cgraph, const int i, so_attn & m) {
    so_matcher g{cgraph, i};
    m.fa = g.next(GGML_OP_FLASH_ATTN_EXT);
    const ggml_tensor * Q = m.fa->src[0], * K = m.fa->src[1], * V = m.fa->src[2], * mask = m.fa->src[3];
    const ggml_tensor * kv_pos = m.fa->src[8], * q_pos = m.fa->src[9];
    const bool mask_free = kv_pos != nullptr;
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) m.fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) m.fa->op_params + 2, sizeof(float));
    bool mask_ok;
    if (mask_free) {
        mask_ok = mask == nullptr && q_pos != nullptr && ggml_get_op_params_i32(m.fa, 5) >= 0 &&
            kv_pos->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_pos) && kv_pos->ne[0] == K->ne[1] &&
            kv_pos->ne[1] == 1 && kv_pos->ne[2] == 1 && kv_pos->ne[3] == 1 &&
            q_pos->type == GGML_TYPE_I32 && ggml_is_contiguous(q_pos) && q_pos->ne[0] >= Q->ne[1] &&
            q_pos->ne[1] == 1 && q_pos->ne[2] == 1 && q_pos->ne[3] == 1;
    } else {
        mask_ok = mask && mask->type == GGML_TYPE_F16 && mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] &&
            mask->ne[2] == 1 && mask->ne[3] == 1;
    }
    if (!mask_ok || m.fa->src[4] || m.fa->src[5] || max_bias != 0.0f || softcap != 0.0f || ggml_flash_attn_ext_has_bias(m.fa) ||
            Q->type != GGML_TYPE_F32 || Q->ne[0] != SO_D || Q->ne[2] != 2*SO_HEADS || Q->ne[3] != 1 ||
            Q->nb[2] != SO_D*sizeof(float) || Q->nb[1] != 2*SO_HEADS*SO_D*sizeof(float) ||
            K->ne[1] % SO_NB != 0) {
        return false;
    }
    for (const ggml_tensor * t : { K, V }) {
        const bool q4 = t->type == GGML_TYPE_Q4_1;
        if ((t->type != GGML_TYPE_Q8_0 && !q4) || t->ne[0] != SO_D || t->ne[2] != 2 || t->ne[3] != 1 ||
                t->nb[1] != (q4 ? SO_ROW_Q4_1 : SO_ROW) || t->nb[2] != (q4 ? SO_RAW_Q4_1 : SO_ROW/2)) {
            return false;
        }
    }
    ggml_tensor * rot = g.next(GGML_OP_MUL_MAT, m.fa);
    if (!so_is_hadamard(rot, SO_ROT_V) || !g.elidable(i, { rot })) {
        return false;
    }
    m.out  = rot;
    m.gate = nullptr;
    m.last = g.at[g.n - 1];

    const ggml_tensor * sig = g.next(GGML_OP_UNARY);
    ggml_tensor *       mul = sig ? g.next(GGML_OP_MUL, sig) : nullptr;
    if (mul && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && so_matcher::root(so_other(mul, sig)) == rot &&
            so_f32_cont(sig->src[0]) && so_f32_cont(mul) && ggml_are_same_shape(mul, sig) && ggml_nelements(mul) == ggml_nelements(rot) &&
            g.elidable(i, { mul })) {
        m.out  = mul;
        m.gate = sig->src[0];
        m.last = g.at[g.n - 1];
    }
    return true;
}

//
// 4: norm -> add -> norm
//

struct so_norms {
    const ggml_tensor * x, * w1, * res, * w2;
    ggml_tensor       * sum, * out;
    float               eps1, eps2;
    int                 last;
};

static bool so_match_norms(const ggml_cgraph * cgraph, const int i, so_norms & m) {
    so_matcher g{cgraph, i};
    const ggml_tensor * n1 = g.next(GGML_OP_RMS_NORM);
    const ggml_tensor * m1 = g.next(GGML_OP_MUL, n1);
    m.sum                  = m1    ? g.next(GGML_OP_ADD, m1)         : nullptr;
    const ggml_tensor * n2 = m.sum ? g.next(GGML_OP_RMS_NORM, m.sum) : nullptr;
    m.out                  = n2    ? g.next(GGML_OP_MUL, n2)         : nullptr;
    if (!m.out) {
        return false;
    }
    m.x   = n1->src[0];
    m.w1  = so_other(m1, n1);
    m.res = so_other(m.sum, m1);
    m.w2  = so_other(m.out, n2);
    const int64_t n = m.x->ne[0];
    if (n % 4 != 0 || n > 8192 || n < 1024 || !so_f32_cont(m.x) || !so_f32_cont(m.sum) || !so_f32_cont(m.out) || n2->src[0] != m.sum ||
            !so_f32_cont(m.res) || !ggml_are_same_shape(m.res, m.x) || !ggml_are_same_shape(m.sum, m.x) || !ggml_are_same_shape(m.out, m.x) ||
            !so_f32_cont(m.w1) || ggml_nelements(m.w1) != n || !so_f32_cont(m.w2) || ggml_nelements(m.w2) != n || !g.elidable(i, { m.sum, m.out })) {
        return false;
    }
    memcpy(&m.eps1, n1->op_params, sizeof(float));
    memcpy(&m.eps2, n2->op_params, sizeof(float));
    m.last = g.at[g.n - 1];
    // the kernels read a row (or unit) completely before they write it, so outputs may replace inputs in place
    return so_disjoint(m.sum, { m.x, m.res }, m.sum) && so_disjoint(m.out, { m.x, m.res }, m.out) && !ggml_cuda_tensors_overlap(m.sum, m.out);
}

//
// Q4_U matmuls for up to 32 rows after these kernels
//

static bool so_u4_enabled() {
    static const bool enabled = [] { const char * e = getenv("SMALLOPS_U4"); return !e || atoi(e) != 0; }();
    return enabled;
}

static int so_next(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    return j;
}

// Plan for the Q4_U matmuls after node last if they are all that reads x: then x itself is not written, only its quantized form.
static bool so_plan_weights(const ggml_cgraph * cgraph, const int last, const ggml_tensor * x, ggml_cuda_u4_plan & plan) {
    const int j = so_next(cgraph, last + 1);
    if (!so_u4_enabled() || j == cgraph->n_nodes || !ggml_cuda_u4_make_plan(cgraph, j, plan) ||
            (plan.ncol > 64 && !ggml_cuda_u4_p2_wants(plan)) ||
            so_matcher::root(plan.x) != x || plan.x->data != x->data || !ggml_is_contiguous(plan.x) || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // The fused activation kernels write one column set; the P path needs ncg*8 >= ncol.
    if (!ggml_cuda_u4_p2_wants(plan) && !ggml_cuda_u4_s8_wants(plan) && plan.ncg*8 < plan.ncol) {
        return false;
    }
    int uses = 0;
    for (int k = last; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t == plan.x) {
            uses = ggml_node_get_use_count(cgraph, k);
        } else if (so_matcher::root(t, true) == x && ggml_node_get_use_count(cgraph, k) != 1) {
            return false;
        }
    }
    return uses == plan.n_reads;
}

// Plan for repacked GSQ-RCO matmuls (+ optional Rank-1 LoRA) immediately reading x from smallops_norm_add_norm_p2 / smallops_attn_combine_p2.
struct so_gsq_plan {
    const ggml_tensor * x      = nullptr;
    const ggml_tensor * src0[8] = {};
    ggml_tensor       * dst [8] = {};
    int                 n_mats  = 0;
    int                 n_reads = 0;
    int                 nu      = 0;
    int                 ncol    = 0;
    int                 last    = -1;
    const float       * lora_a  = nullptr;
    const float       * lora_b  = nullptr;
    float               lora_scale = 0.0f;
};

static bool so_plan_gsq_repack(const ggml_cgraph * cgraph, const int last, const ggml_tensor * x, const int cc, so_gsq_plan & plan) {
    const int j = so_next(cgraph, last + 1);
    if (!so_u4_enabled() || j == cgraph->n_nodes || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    ggml_tensor * mm = cgraph->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT || ggml_is_empty(mm) || ggml_get_src_scale(mm, 0) != nullptr ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(mm, 2) != 0) {
        return false;
    }
    const ggml_tensor * x_mm = mm->src[1];
    if (so_matcher::root(x_mm) != x || x_mm->data != x->data || !ggml_is_contiguous(x_mm) ||
            x_mm->type != GGML_TYPE_F32 || x_mm->ne[2] != 1 || x_mm->ne[3] != 1 ||
            !ggml_cuda_gsq_repack_prequant_supported(mm->src[0], x_mm, mm, cc)) {
        return false;
    }

    plan.x    = x_mm;
    plan.nu   = (int) (x_mm->ne[0] / QK_K);
    plan.ncol = (int) x_mm->ne[1];

    // Check Rank-1 LoRA epilogue: MUL_MAT(w, x) + MUL_MAT(a, x) + MUL_MAT(b, ax) + SCALE + ADD
    bool matched = false;
    if (!matched && ggml_cuda_should_use_gsq_repack(mm->src[0], x_mm, mm, cc) && j + 4 < cgraph->n_nodes) {
        const ggml_op ops_lora[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD };
        const int out_lora = j + 4;
        if (ggml_can_fuse_subgraph(cgraph, j, 5, ops_lora, &out_lora, 1)) {
            ggml_tensor * ax    = cgraph->nodes[j + 1];
            ggml_tensor * bax   = cgraph->nodes[j + 2];
            ggml_tensor * scale = cgraph->nodes[j + 3];
            ggml_tensor * add   = cgraph->nodes[j + 4];
            if (((add->src[0] == mm && add->src[1] == scale) || (add->src[1] == mm && add->src[0] == scale)) &&
                    scale->src[0] == bax && bax->src[1] == ax && ax->src[1] == x_mm &&
                    ggml_get_op_params_f32(scale, 1) == 0.0f &&
                    ggml_are_same_shape(add, mm) && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 &&
                    ax->src[0]->type == GGML_TYPE_F32 && ax->src[0]->ne[1] == 1 && ggml_is_contiguous(ax->src[0]) &&
                    bax->src[0]->type == GGML_TYPE_F32 && bax->src[0]->ne[0] == 1 && ggml_is_contiguous(bax->src[0]) &&
                    ggml_cuda_is_aligned(add, 16)) {
                plan.src0[0]    = mm->src[0];
                plan.dst[0]     = add;
                plan.n_mats     = 1;
                plan.n_reads    = 2;
                plan.last       = out_lora;
                plan.lora_a     = (const float *) ax->src[0]->data;
                plan.lora_b     = (const float *) bax->src[0]->data;
                plan.lora_scale = ggml_get_op_params_f32(scale, 0);
                matched         = true;
            }
        }
    }

    if (!matched) {
        int last_j = j;
        for (int k = j; k < cgraph->n_nodes && plan.n_mats < 8; ++k) {
            ggml_tensor * nk = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(nk)) {
                continue;
            }
            if (nk->op != GGML_OP_MUL_MAT || nk->src[1] != x_mm || ggml_is_empty(nk) ||
                    ggml_get_src_scale(nk, 0) != nullptr || ggml_get_op_params_i32(nk, 1) != GGML_HINT_NONE ||
                    ggml_get_op_params_i32(nk, 2) != 0 || nk->type != GGML_TYPE_F32 || !ggml_is_contiguous(nk) ||
                    !ggml_cuda_gsq_repack_prequant_supported(nk->src[0], x_mm, nk, cc)) {
                break;
            }
            bool overlap = false;
            for (int m = 0; m < plan.n_mats; ++m) {
                if (ggml_cuda_tensors_overlap(plan.dst[m], nk)) {
                    overlap = true;
                    break;
                }
            }
            if (overlap) {
                break;
            }
            plan.src0[plan.n_mats] = nk->src[0];
            plan.dst [plan.n_mats] = nk;
            plan.n_mats++;
            last_j = k;
        }
        plan.n_reads = plan.n_mats;
        plan.last    = last_j;
    }

    if (plan.n_mats == 0) {
        return false;
    }

    int uses = 0;
    for (int k = last; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t == plan.x) {
            uses = ggml_node_get_use_count(cgraph, k);
        } else if (so_matcher::root(t, true) == x && ggml_node_get_use_count(cgraph, k) != 1) {
            return false;
        }
    }
    return uses == plan.n_reads;
}

// S8 activations written directly by the fused norm and attention-combine kernels.
static __global__ void __launch_bounds__(1024) smallops_norm_add_norm_u4_s8(
        const float * x, const float * w1, const float * res, const float * w2, float * sum, u4_act_s8 * act,
        const float eps1, const float eps2, const int nu, const int ncg, const int n_rows, const __grid_constant__ u4_first first) {
    const int lane = threadIdx.x, u = threadIdx.y, row = blockIdx.x;
    if (row >= n_rows) {
        u4_prefetch(first, ((row - n_rows)*nu + u)*32 + lane);
        return;
    }
    const int off = u*256 + u4_offset(lane);
    __shared__ float s_sum[2][32];

    const auto scale = [&](const float (&v)[8], float * sh, const float eps) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            t += v[i]*v[i];
        }
        t = u4_lane_sum<1>(t);
        if (lane == 0) {
            sh[u] = t;
        }
        __syncthreads();
        return rsqrtf(u4_lane_sum<1>(lane < nu ? sh[lane] : 0.0f)/(nu*256) + eps);
    };
    float a[8], r[8], f1[8], f2[8];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = off + 32*k;
        ((float4 *) a) [k] = *(const float4 *) (x   + row*nu*256 + i);
        ((float4 *) r) [k] = *(const float4 *) (res + row*nu*256 + i);
        ((float4 *) f1)[k] = *(const float4 *) (w1 + i);
        ((float4 *) f2)[k] = *(const float4 *) (w2 + i);
    }
    const float s1 = scale(a, s_sum[0], eps1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = s1*a[i]*f1[i] + r[i];
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        *(float4 *) (sum + row*nu*256 + off + 32*k) = ((float4 *) a)[k];
    }
    const float s2 = scale(a, s_sum[1], eps2);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] *= f2[i];
    }
    u4_quant_s8(a, s2, act[u*ncg + row/8], row%8);
}

__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine_u4_s8(
        const float4 * parts, const float2 * meta, const float4 * gate, u4_act_s8 * act,
        const int n_rows, const int n_chunks, const int ncg) {
    const int lane = threadIdx.x, warp = threadIdx.y, head0 = blockIdx.x*8;
    __shared__ float4 x[8][32];
    if (head0 + warp < n_rows*2*SO_HEADS) {
        float r[4];
        so_combine<true>(parts, meta, gate, head0 + warp, n_rows*2*SO_HEADS, n_chunks, lane, r);
        x[warp][lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
    __syncthreads();
    const int row = (head0 + 2*warp)/(2*SO_HEADS), u = (head0 + 2*warp)/2 % SO_HEADS;
    if (warp < 4 && row < n_rows) {
        const float4 * y = x[2*warp] + u4_offset(lane)/4; // in the first or the second head
        float v[8];
        ((float4 *) v)[0] = y[0];
        ((float4 *) v)[1] = y[8];
        u4_quant_s8(v, 1.0f, act[u*ncg + row/8], row%8);
    }
}


// Direct prefill S8-LOP3 activations written by fused norm_add_norm (zero FP32 m.out write, zero u4_quantize_p2!).
static __global__ void __launch_bounds__(1024) smallops_norm_add_norm_p2(
        const float * __restrict__ x, const float * __restrict__ w1,
        const float * __restrict__ res, const float * __restrict__ w2,
        float * __restrict__ sum,
        u4_act_p2_q * __restrict__ aq, u4_act_p2_s * __restrict__ as,
        const float eps1, const float eps2, const int nu, const int ncg_total, const int n_rows) {
    const int lane = threadIdx.x, u = threadIdx.y, row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const int64_t row_off = (int64_t) row * nu * 256;
    const int off = u * 256 + u4_offset(lane);
    __shared__ float s_sum[2][32];

    const auto scale = [&](const float (&v)[8], float * sh, const float eps) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            t += v[i] * v[i];
        }
        t = u4_lane_sum<1>(t);
        if (lane == 0) {
            sh[u] = t;
        }
        __syncthreads();
        return rsqrtf(u4_lane_sum<1>(lane < nu ? sh[lane] : 0.0f) / (nu * 256) + eps);
    };
    float a[8], r[8], f1[8], f2[8];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = off + 32 * k;
        ((float4 *) a) [k] = *(const float4 *) (x   + row_off + i);
        ((float4 *) r) [k] = *(const float4 *) (res + row_off + i);
        ((float4 *) f1)[k] = *(const float4 *) (w1 + i);
        ((float4 *) f2)[k] = *(const float4 *) (w2 + i);
    }
    const float s1 = scale(a, s_sum[0], eps1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = s1 * a[i] * f1[i] + r[i];
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        *(float4 *) (sum + row_off + off + 32 * k) = ((float4 *) a)[k];
    }
    const float s2 = scale(a, s_sum[1], eps2);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] *= f2[i];
    }
    const int64_t out_idx = (int64_t) u * ncg_total + (row >> 3);
    u4_quant_p2_warp(a, s2, nullptr, aq[out_idx], as[out_idx], row & 7, true);
}

// Direct prefill S8-LOP3 activations (+ Rank-1 LoRA A dot) written by fused attn_combine (zero FP32 m.out write!).
__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine_p2(
        const float4 * __restrict__ parts, const float2 * __restrict__ meta,
        const float4 * __restrict__ gate, const float * __restrict__ lora_a,
        u4_act_p2_q * __restrict__ aq, u4_act_p2_s * __restrict__ as,
        const int n_rows, const int n_chunks, const int ncg_total) {
    const int lane = threadIdx.x, warp = threadIdx.y, head0 = blockIdx.x * 8;
    __shared__ float4 x[8][32];
    if (head0 + warp < n_rows * 2 * SO_HEADS) {
        float r[4];
        so_combine<true>(parts, meta, gate, head0 + warp, n_rows * 2 * SO_HEADS, n_chunks, lane, r);
        x[warp][lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
    __syncthreads();
    const int row = (head0 + 2 * warp) / (2 * SO_HEADS);
    const int u   = ((head0 + 2 * warp) / 2) % SO_HEADS;
    if (warp < 4 && row < n_rows) {
        const float4 * y = x[2 * warp] + u4_offset(lane) / 4;
        float v[8];
        ((float4 *) v)[0] = y[0];
        ((float4 *) v)[1] = y[8];
        const int64_t out_idx = (int64_t) u * ncg_total + (row >> 3);
        u4_quant_p2_warp(v, 1.0f, lora_a ? (lora_a + u * 256) : nullptr, aq[out_idx], as[out_idx], row & 7, true);
    }
}

//
// attention
//

// q/k norm -> ... -> attention -> gate (-> matmul of the output). Returns the last node or 0.
static int so_fuse_attn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_qkv qkv;
    so_attn m;
    if (!so_match_qkv(cgraph, i, qkv)) {
        return 0;
    }
    const int i_fa = so_next(cgraph, qkv.last + 1);
    if (i_fa == cgraph->n_nodes || cgraph->nodes[i_fa]->op != GGML_OP_FLASH_ATTN_EXT || !so_match_attn(cgraph, i_fa, m) ||
            so_matcher::root(m.fa->src[0]) != qkv.q_out || (m.gate && !so_disjoint(m.out, { m.gate }, m.gate))) {
        return 0;
    }
    for (int j = i; j < i_fa; ++j) { // only the attention reads Q
        if (so_matcher::root(cgraph->nodes[j], true) == qkv.q_out && ggml_node_get_use_count(cgraph, j) != 1) {
            return 0;
        }
    }
    const ggml_tensor * K = m.fa->src[1], * V = m.fa->src[2], * mask = m.fa->src[3];
    const ggml_tensor * kv_pos = m.fa->src[8], * q_pos = m.fa->src[9];
    const bool mask_free = kv_pos != nullptr;
    if (K->type != qkv.type_k || V->type != qkv.type_v ||
            (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0 ||
            (mask && ((uintptr_t) mask->data % 16 != 0 || mask->nb[1] % 16 != 0)) ||
            (mask_free && ((uintptr_t) kv_pos->data % 16 != 0 || (uintptr_t) q_pos->data % 16 != 0))) {
        return 0;
    }
    so_rope_params rope = { nullptr, 0.0f, 1.0f, 1.0f };
    if (qkv.rope) {
        float freq_base;
        memcpy(&freq_base,        (const int32_t *) qkv.rope->op_params + 5, sizeof(float));
        memcpy(&rope.freq_scale,  (const int32_t *) qkv.rope->op_params + 6, sizeof(float));
        memcpy(&rope.attn_factor, (const int32_t *) qkv.rope->op_params + 8, sizeof(float));
        rope.pos         = (const int32_t *) qkv.rope->src[1]->data;
        rope.theta_scale = powf(freq_base, -2.0f/SO_D);
    }
    const cudaStream_t stream = ctx.stream();
    const int n_rows    = qkv.n_rows;
    const int n_batches = K->ne[1]/SO_NB;
    // Long-context: 8 query rows per block halve K/V loads/unpack when the old schedule filled 160
    // blocks (per-row arithmetic unchanged -> bit-identical). Short and SWA regimes keep W=4 where
    // W=8 would use only half the SMs. n_chunks is derived from the launched attn_w below
    // (see so_attn_chunks), not from the W=4 ref_groups used only for the W=8 gate.
    const int  ref_groups = 2*((n_rows + SO_W - 1)/SO_W);
    const bool kq4 = K->type == GGML_TYPE_Q4_1;
    const bool vq4 = V->type == GGML_TYPE_Q4_1;
    const bool q8blk = so_q8_attn_enabled(kq4);
    const bool attn_w8 = n_rows % 8 == 0 && n_batches >= 120 && ref_groups*n_batches >= 480;
    const bool w16_enabled = [] { const char * e = getenv("GLIMMER_Q8_W16"); return !e || atoi(e) != 0; }();
    // GLIMMER_Q8_W16_MIN_ROWS (default 16): n_rows % 16 and n_batches gates below still apply.
    const int w16_min_rows = [] {
        const char * e = getenv("GLIMMER_Q8_W16_MIN_ROWS");
        const int v = e && e[0] ? atoi(e) : 16;
        return v > 0 ? v : 16;
    }();
    const bool q8blk_w16 = w16_enabled && q8blk &&
                           n_rows >= w16_min_rows && n_rows % 16 == 0 && n_batches >= 120;
    const int  attn_w  = q8blk_w16 ? 16 : attn_w8 ? 8 : SO_W;
    const int n_groups  = (n_rows + attn_w - 1)/attn_w;
    const int n_heads   = 2*SO_HEADS*n_rows;
    const int n_vec     = (2*SO_HEADS + 4)*n_rows;

    const int64_t mask_stride = mask_free ? 0 : mask->nb[1]/sizeof(half);
    const int32_t n_swa = mask_free ? ggml_get_op_params_i32(m.fa, 5) : 0;
    const int     n_kv  = (int) K->ne[1];
    // op_params[6]: n_seqs_unq packed by llama-graph.cpp for compact masks (0 if not set)
    const int     n_seqs_unq = mask_free ? ggml_get_op_params_i32(m.fa, 6) : 0;
    const int     skip_mode = so_maskfree_skip_mode();
    const bool    maskfree_skip = mask_free && (skip_mode >= 0 ? skip_mode != 0 :
        (n_seqs_unq > 1 || (n_swa > 0 && n_kv > n_swa + 512)));
    const bool    s1_attn = mask_free && q8blk && maskfree_skip && so_s1_attn_enabled() &&
                            n_seqs_unq >= 4 && n_rows == n_seqs_unq && n_batches > 0 &&
                            n_kv <= SO_S1_MAX_KV && n_rows <= SO_S1_MAX_ROWS;
    const int     s1_batch = so_s1_batch();
    const int     device_nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int     n_chunks = s1_attn ? so_s1_chunks(n_rows, n_batches, device_nsm) : so_attn_chunks(n_rows, n_batches, attn_w, device_nsm);
    const int     s1_slot = n_swa > 0 ? 1 : 0;
    static const ggml_cgraph * s1_last_cg = nullptr;
    static int s1_last_i = -1;
    static bool s1_prep_done[2] = { false, false };
    bool s1_first = false;
    if (s1_attn) {
        if (cgraph != s1_last_cg || i <= s1_last_i) {
            s1_last_cg = cgraph;
            s1_prep_done[0] = s1_prep_done[1] = false;
        }
        s1_last_i = i;
        if (!s1_prep_done[s1_slot]) {
            s1_first = true;
            s1_prep_done[s1_slot] = true;
        }
    }
    const half * mask_ptr = mask_free ? nullptr : (const half *) mask->data;
    const int32_t * kv_pos_ptr = mask_free ? (const int32_t *) kv_pos->data : nullptr;
    const int32_t * q_pos_ptr  = mask_free ? (const int32_t *) q_pos ->data : nullptr;
    float scale;
    memcpy(&scale, m.fa->op_params, sizeof(float));

    ggml_cuda_pool_alloc<so_query>   query(ctx.pool(), (size_t) 2*n_rows);
    ggml_cuda_pool_alloc<float>      parts(ctx.pool(), (size_t) n_chunks*n_heads*SO_D);
    ggml_cuda_pool_alloc<float2>     meta (ctx.pool(), (size_t) n_chunks*n_heads);

    const ggml_cuda_kernel_launch_params params(dim3((n_vec + 7)/8, 1, 1), dim3(256, 1, 1), 0, stream);
    const auto launch_qkv = [&](auto kc, auto vc, auto qc) {
        constexpr bool KQ = decltype(kc)::value;
        constexpr bool VQ = decltype(vc)::value;
        constexpr bool QB = decltype(qc)::value;
        ggml_cuda_kernel_launch(smallops_qkv<KQ, VQ, QB>, params,
            (const float4 *) qkv.q->data, (const float4 *) qkv.k->data, (const float4 *) qkv.v->data, (const float4 *) qkv.wq->data, (const float4 *) qkv.wk->data,
            query.ptr, (char *) qkv.k_set->data, (char *) qkv.v_set->data,
            (const int64_t *) qkv.k_set->src[1]->data, (const int64_t *) qkv.v_set->src[1]->data, rope, qkv.eps, n_vec);
    };
    const int qkv_key = (kq4 ? 1 : 0) | (vq4 ? 2 : 0) | (q8blk ? 4 : 0);
    switch (qkv_key) {
        case 0: launch_qkv(std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 1: launch_qkv(std::true_type{},  std::false_type{}, std::false_type{}); break;
        case 2: launch_qkv(std::false_type{}, std::true_type{},  std::false_type{}); break;
        case 3: launch_qkv(std::true_type{},  std::true_type{},  std::false_type{}); break;
        case 4: launch_qkv(std::false_type{}, std::false_type{}, std::true_type{});  break;
        case 5: launch_qkv(std::true_type{},  std::false_type{}, std::true_type{});  break;
        case 6: launch_qkv(std::false_type{}, std::true_type{},  std::true_type{});  break;
        default: launch_qkv(std::true_type{}, std::true_type{},  std::true_type{});  break;
    }

    const ggml_cuda_kernel_launch_params params_a(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), 0, stream);
    const auto launch_attn = [&](auto kc, auto vc) {
        constexpr bool KQ = decltype(kc)::value;
        constexpr bool VQ = decltype(vc)::value;
        if (mask_free) {
            if (s1_attn) {
                const ggml_cuda_kernel_launch_params ps(dim3(n_chunks, n_rows, 2), dim3(32, 1, 1), 0, stream);
                if (s1_batch >= 32) {
                    so_s1_func_setup<KQ, VQ, 32>();
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_s1_maskfree<KQ, VQ, 32>, ps,
                        query.ptr, (const char *) K->data, (const char *) V->data, s1_slot,
                        parts.ptr, meta.ptr, n_rows, scale);
                } else {
                    so_s1_func_setup<KQ, VQ, 16>();
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_s1_maskfree<KQ, VQ, 16>, ps,
                        query.ptr, (const char *) K->data, (const char *) V->data, s1_slot,
                        parts.ptr, meta.ptr, n_rows, scale);
                }
            } else if (q8blk_w16) {
                if constexpr (KQ && VQ) {
                    if (so_w16_dbuf_enabled()) {
                        constexpr size_t smem = so_w16_smem_bytes<true, true, true>();
                        const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                        CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16_maskfree<true, true, true>), (int) smem);
                        ggml_cuda_kernel_launch(smallops_attn_q8blk_w16_maskfree<true, true, true>, pa,
                            query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                            parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                    } else {
                        constexpr size_t smem = so_w16_smem_bytes<true, true, false>();
                        const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                        CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16_maskfree<true, true, false>), (int) smem);
                        ggml_cuda_kernel_launch(smallops_attn_q8blk_w16_maskfree<true, true, false>, pa,
                            query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                            parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                    }
                } else {
                    constexpr size_t smem = so_w16_smem_bytes<KQ, VQ, false>();
                    const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                    CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16_maskfree<KQ, VQ, false>), (int) smem);
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_w16_maskfree<KQ, VQ, false>, pa,
                        query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                        parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                }
            } else if (attn_w8) {
                if (q8blk) {
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_maskfree<8, KQ, VQ>, params_a,
                        query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                        parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                } else {
                    ggml_cuda_kernel_launch(smallops_attn_maskfree<8, KQ, VQ>, params_a,
                        query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                        parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                }
            } else {
                if (q8blk) {
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_maskfree<SO_W, KQ, VQ>, params_a,
                        query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                        parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                } else {
                    ggml_cuda_kernel_launch(smallops_attn_maskfree<SO_W, KQ, VQ>, params_a,
                        query.ptr, (const char *) K->data, (const char *) V->data, kv_pos_ptr, q_pos_ptr, n_swa,
                        parts.ptr, meta.ptr, n_rows, n_batches, scale, maskfree_skip ? 1 : 0);
                }
            }
        } else if (q8blk_w16) {
            if constexpr (KQ && VQ) {
                if (so_w16_dbuf_enabled()) {
                    constexpr size_t smem = so_w16_smem_bytes<true, true, true>();
                    const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                    CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16<true, true, true>), (int) smem);
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_w16<true, true, true>, pa,
                        query.ptr, (const char *) K->data, (const char *) V->data, (const half *) mask->data, mask_stride,
                        nullptr, nullptr, 0, parts.ptr, meta.ptr, n_rows, n_batches, scale);
                } else {
                    constexpr size_t smem = so_w16_smem_bytes<true, true, false>();
                    const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                    CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16<true, true, false>), (int) smem);
                    ggml_cuda_kernel_launch(smallops_attn_q8blk_w16<true, true, false>, pa,
                        query.ptr, (const char *) K->data, (const char *) V->data, (const half *) mask->data, mask_stride,
                        nullptr, nullptr, 0, parts.ptr, meta.ptr, n_rows, n_batches, scale);
                }
            } else {
                constexpr size_t smem = so_w16_smem_bytes<KQ, VQ, false>();
                const ggml_cuda_kernel_launch_params pa(dim3(n_chunks, n_groups, 2), dim3(32*attn_w, 1, 1), smem, stream);
                CUDA_SET_SHARED_MEMORY_LIMIT((smallops_attn_q8blk_w16<KQ, VQ, false>), (int) smem);
                ggml_cuda_kernel_launch(smallops_attn_q8blk_w16<KQ, VQ, false>, pa,
                    query.ptr, (const char *) K->data, (const char *) V->data, (const half *) mask->data, mask_stride,
                    nullptr, nullptr, 0, parts.ptr, meta.ptr, n_rows, n_batches, scale);
            }
        } else if (attn_w8) {
            if (q8blk) {
                ggml_cuda_kernel_launch(smallops_attn_q8blk<8, KQ, VQ>, params_a,
                    query.ptr, (const char *) K->data, (const char *) V->data, mask_ptr, mask_stride,
                    parts.ptr, meta.ptr, n_rows, n_batches, scale);
            } else {
                ggml_cuda_kernel_launch(smallops_attn<8, KQ, VQ>, params_a,
                    query.ptr, (const char *) K->data, (const char *) V->data, mask_ptr, mask_stride,
                    parts.ptr, meta.ptr, n_rows, n_batches, scale);
            }
        } else {
            if (q8blk) {
                ggml_cuda_kernel_launch(smallops_attn_q8blk<SO_W, KQ, VQ>, params_a,
                    query.ptr, (const char *) K->data, (const char *) V->data, mask_ptr, mask_stride,
                    parts.ptr, meta.ptr, n_rows, n_batches, scale);
            } else {
                ggml_cuda_kernel_launch(smallops_attn<SO_W, KQ, VQ>, params_a,
                    query.ptr, (const char *) K->data, (const char *) V->data, mask_ptr, mask_stride,
                    parts.ptr, meta.ptr, n_rows, n_batches, scale);
            }
        }
    };
    const int kv_key = (kq4 ? 1 : 0) | (vq4 ? 2 : 0);
    if (s1_first) {
        so_s1_prep_launch(kv_pos_ptr, q_pos_ptr, n_swa, n_kv, n_rows, s1_slot, stream);
    }
    switch (kv_key) {
        case 0: launch_attn(std::false_type{}, std::false_type{}); break;
        case 1: launch_attn(std::true_type{},  std::false_type{}); break;
        case 2: launch_attn(std::false_type{}, std::true_type{});  break;
        default: launch_attn(std::true_type{}, std::true_type{});  break;
    }

    ggml_cuda_u4_plan plan;
    if (m.gate && so_plan_weights(cgraph, m.last, m.out, plan) && plan.nu == SO_HEADS) {
        const ggml_cuda_kernel_launch_params params_c(dim3((n_heads + 7)/8, 1, 1), dim3(32, 8, 1), 0, stream);
        if (ggml_cuda_u4_p2_wants(plan)) {
            const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
            ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_p2_act_bytes(plan));
            u4_act_p2_q * aq = (u4_act_p2_q *) act.ptr;
            u4_act_p2_s * as = (u4_act_p2_s *) (act.ptr + ggml_cuda_u4_p2_aq_bytes(plan));
            ggml_cuda_kernel_launch(smallops_attn_combine_p2, params_c,
                (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, plan.lora_a,
                aq, as, n_rows, n_chunks, ncg_total);
            ggml_cuda_u4_p2_launch(ctx, plan, act.ptr);
            return plan.last;
        }
        ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
        if (ggml_cuda_u4_s8_wants(plan)) {
            const int ncg = ggml_cuda_u4_s8_ncg(plan.ncol);
            ggml_cuda_u4_set_act_format(true);
            ggml_cuda_kernel_launch(smallops_attn_combine_u4_s8, params_c,
                (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, (u4_act_s8 *) act.ptr, n_rows, n_chunks, ncg);
        } else {
            ggml_cuda_u4_set_act_format(false);
            ggml_cuda_u4_dispatch(act.ptr, [&](auto * a, auto planes) {
                ggml_cuda_kernel_launch(smallops_attn_combine_u4<planes()>, params_c,
                    (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, plan.lora_a, a, n_rows, n_chunks, plan.ncg);
            });
        }
        ggml_cuda_u4_launch(ctx, plan, act.ptr);
        return plan.last;
    }
    so_gsq_plan gplan;
    if (m.gate && so_plan_gsq_repack(cgraph, m.last, m.out, ggml_cuda_info().devices[ctx.device].cc, gplan) && gplan.nu == SO_HEADS) {
        const int ncg_total = ggml_cuda_gsq_repack_p2_ncg_total(gplan.ncol);
        ggml_cuda_pool_alloc<u4_act_p2_q> aq(ctx.pool(), (size_t) gplan.nu * ncg_total);
        ggml_cuda_pool_alloc<u4_act_p2_s> as(ctx.pool(), (size_t) gplan.nu * ncg_total);
        const ggml_cuda_kernel_launch_params params_c(dim3((n_heads + 7)/8, 1, 1), dim3(32, 8, 1), 0, stream);
        ggml_cuda_kernel_launch(smallops_attn_combine_p2, params_c,
            (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, gplan.lora_a,
            aq.get(), as.get(), n_rows, n_chunks, ncg_total);
        ggml_cuda_mul_mat_gsq_repack_prequant(ctx, gplan.src0, gplan.dst, gplan.n_mats,
            aq.get(), as.get(), gplan.ncol, gplan.lora_b, gplan.lora_scale);
        return gplan.last;
    }
    const ggml_cuda_kernel_launch_params params_c(dim3((n_heads + 7)/8, 1, 1), dim3(256, 1, 1), 0, stream);
    if (m.gate) {
        ggml_cuda_kernel_launch(smallops_attn_combine<true>,  params_c, (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, (float4 *) m.out->data, n_heads, n_chunks);
    } else {
        ggml_cuda_kernel_launch(smallops_attn_combine<false>, params_c, (const float4 *) parts.ptr, meta.ptr, (const float4 *) nullptr,      (float4 *) m.out->data, n_heads, n_chunks);
    }
    return m.last;
}

static int so_fuse_norms(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_norms m;
    if (!so_match_norms(cgraph, i, m)) {
        return 0;
    }
    ggml_cuda_u4_plan plan;
    if (so_plan_weights(cgraph, m.last, m.out, plan) && !plan.lora_a && plan.nu <= 32) {
        if (ggml_cuda_u4_p2_wants(plan)) {
            const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
            ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_p2_act_bytes(plan));
            u4_act_p2_q * aq = (u4_act_p2_q *) act.ptr;
            u4_act_p2_s * as = (u4_act_p2_s *) (act.ptr + ggml_cuda_u4_p2_aq_bytes(plan));
            const ggml_cuda_kernel_launch_params params(dim3(plan.ncol, 1, 1), dim3(32, plan.nu, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(smallops_norm_add_norm_p2, params,
                (const float *) m.x->data, (const float *) m.w1->data, (const float *) m.res->data, (const float *) m.w2->data,
                (float *) m.sum->data, aq, as, m.eps1, m.eps2, plan.nu, ncg_total, plan.ncol);
            return ggml_cuda_u4_p2_launch_chain(ctx, cgraph, plan, act.ptr) - i;
        }
        ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
        int lines;
        const u4_first first = ggml_cuda_u4_first(plan, lines);
        const ggml_cuda_kernel_launch_params params(dim3(plan.ncol + (lines + 32*plan.nu - 1)/(32*plan.nu), 1, 1), dim3(32, plan.nu, 1), 0, ctx.stream());
        if (ggml_cuda_u4_s8_wants(plan)) {
            const int ncg = ggml_cuda_u4_s8_ncg(plan.ncol);
            ggml_cuda_u4_set_act_format(true);
            ggml_cuda_kernel_launch(smallops_norm_add_norm_u4_s8, params,
                (const float *) m.x->data, (const float *) m.w1->data, (const float *) m.res->data, (const float *) m.w2->data,
                (float *) m.sum->data, (u4_act_s8 *) act.ptr, m.eps1, m.eps2, plan.nu, ncg, plan.ncol, first);
        } else {
            ggml_cuda_u4_set_act_format(false);
            ggml_cuda_u4_dispatch(act.ptr, [&](auto * a, auto planes) {
                ggml_cuda_kernel_launch(smallops_norm_add_norm_u4<planes()>, params,
                    (const float *) m.x->data, (const float *) m.w1->data, (const float *) m.res->data, (const float *) m.w2->data,
                    (float *) m.sum->data, a, m.eps1, m.eps2, plan.nu, plan.ncg, plan.ncol, first);
            });
        }
        ggml_cuda_u4_launch(ctx, plan, act.ptr);
        return plan.last - i;
    }
    so_gsq_plan gplan;
    if (so_plan_gsq_repack(cgraph, m.last, m.out, ggml_cuda_info().devices[ctx.device].cc, gplan) && !gplan.lora_a && gplan.nu <= 32) {
        const int ncg_total = ggml_cuda_gsq_repack_p2_ncg_total(gplan.ncol);
        ggml_cuda_pool_alloc<u4_act_p2_q> aq(ctx.pool(), (size_t) gplan.nu * ncg_total);
        ggml_cuda_pool_alloc<u4_act_p2_s> as(ctx.pool(), (size_t) gplan.nu * ncg_total);
        const ggml_cuda_kernel_launch_params params(dim3(gplan.ncol, 1, 1), dim3(32, gplan.nu, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(smallops_norm_add_norm_p2, params,
            (const float *) m.x->data, (const float *) m.w1->data, (const float *) m.res->data, (const float *) m.w2->data,
            (float *) m.sum->data, aq.get(), as.get(), m.eps1, m.eps2, gplan.nu, ncg_total, gplan.ncol);
        ggml_cuda_mul_mat_gsq_repack_prequant(ctx, gplan.src0, gplan.dst, gplan.n_mats,
            aq.get(), as.get(), gplan.ncol, nullptr, 0.0f);
        return gplan.last - i;
    }
    if (ggml_nrows(m.x) < 5) { // the matmuls use the q8_1 copy of the unfused norm
        return 0;
    }
    const ggml_cuda_kernel_launch_params params(dim3(ggml_nrows(m.x), 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(smallops_norm_add_norm, params,
        (const float4 *) m.x->data, (const float4 *) m.w1->data, (const float4 *) m.res->data, (const float4 *) m.w2->data,
        (float4 *) m.sum->data, (float4 *) m.out->data, m.eps1, m.eps2, (int) m.x->ne[0]/4);
    return m.last - i;
}

//
// 8: scale -> scale -> tanh -> scale
//

static int so_fuse_softcap(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_matcher g{cgraph, i};
    const ggml_tensor * s1  = g.next(GGML_OP_SCALE);
    const ggml_tensor * s2  = g.next(GGML_OP_SCALE, s1);
    const ggml_tensor * t   = s2 ? g.next(GGML_OP_UNARY, s2) : nullptr;
    const ggml_tensor * out = t && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH ? g.next(GGML_OP_SCALE, t) : nullptr;
    if (!out || !so_f32_cont(s1->src[0]) || !so_f32_cont(out) || ggml_nelements(out) % 4 != 0 || ggml_nelements(out) > INT_MAX ||
            ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f || ggml_get_op_params_f32(out, 1) != 0.0f ||
            !g.elidable(i, { out }) || !so_disjoint(out, { s1->src[0] }, out)) {
        return 0;
    }
    const int n4 = ggml_nelements(out)/4;
    smallops_softcap<<<(n4 + 255)/256, 256, 0, ctx.stream()>>>((const float4 *) s1->src[0]->data, (float4 *) out->data,
        ggml_get_op_params_f32(s1, 0), ggml_get_op_params_f32(s2, 0), ggml_get_op_params_f32(out, 0), n4);
    CUDA_CHECK(cudaGetLastError());
    return g.at[g.n - 1] - i;
}

static __global__ void smallops_tree_mask(const int * __restrict__ pos, half * __restrict__ out, const int64_t ld, const int n_kv, const int n_swa) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x, i = blockIdx.y, N = gridDim.y;
    if (c >= n_kv) {
        return;
    }
    const int4 * tok = (const int4 *) (pos + n_kv); // position, cell, ancestor bits
    const int4 t = tok[i];
    bool keep = pos[c] >= 0 && pos[c] <= t.x && (n_swa <= 0 || t.x - pos[c] < n_swa);
    for (int k = 0; keep && pos[c] >= tok[0].x && k < N; k++) { // the cells before the root belong to no token of the tree
        keep = tok[k].y != c || ((unsigned) (k < 32 ? t.z : t.w) >> (k & 31) & 1);
    }
    out[i*ld + c] = keep ? 0.0f : -INFINITY;
}

void ggml_cuda_op_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_kv = dst->ne[0];
    smallops_tree_mask<<<dim3((n_kv + 255)/256, dst->ne[1]), 256, 0, ctx.stream()>>>((const int *) dst->src[0]->data, (half *) dst->data,
        dst->nb[1]/sizeof(half), n_kv, ggml_get_op_params_i32(dst, 0));
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_try_fuse_smallops(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const int mode = ggml_cuda_smallops_mode();
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM:
            if ((mode & 3) == 3) {
                if (const int last = so_fuse_attn(ctx, cgraph, i)) {
                    return last - i;
                }
            }
            return mode & 4 ? so_fuse_norms(ctx, cgraph, i) : 0;
        case GGML_OP_SCALE:
            return mode & 8 ? so_fuse_softcap(ctx, cgraph, i) : 0;
        default:
            return 0;
    }
}
