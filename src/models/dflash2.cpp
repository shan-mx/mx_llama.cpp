#include "models.h"

#include "llama-impl.h"
#include "dflash2-shortlist.inc"

#include <algorithm>
#include <cstdlib>

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side,
        ggml_tensor * res) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    return ggml_dflash2_conv(ctx0, hidden, dynamic, base, res, (int) block_size, side);
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, bool partial) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;
    GGML_UNUSED(row_used);

    const float cap = hparams.dflash_softcap_post ? hparams.f_final_logit_softcapping : 0.0f;
    ggml_tensor * lattice = ggml_dflash2_lattice(ctx0, res->t_logits, g.build_lora_mm(model.dflash_selector_hidden, res->t_embd),
            model.dflash_selector_prev, model.dflash_selector_next, tokens, tokens_per_block, top_k, n_embd, cap);
    if (partial) {
        ggml_dflash2_lattice_set_partial(lattice, k_units, k_columns);
    }
    if (block_size < tokens_per_block) {
        lattice = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, lattice, n_embd, block_size, n_blocks, lattice->nb[1],
                tokens_per_block*lattice->nb[1], 0), n_embd, block_size*n_blocks);
    }
    g.cb(lattice, "dflash2_lattice", -1);
    res->t_h_nextn = lattice;
    ggml_build_forward_expand(g.gf, lattice);
}

// A draft block is the anchor followed by mask tokens: upload only these two token IDs once.
class llm_graph_input_block_rows : public llm_graph_input_i {
public:
    static bool fits(const llama_ubatch & ubatch) {
        const llama_token * t = ubatch.token;
        return t && ubatch.n_tokens > 2 && std::all_of(t, t + ubatch.n_tokens, [t](llama_token x) { return x == t[0] || x == t[1]; });
    }

    void set_input(const llama_ubatch * ubatch) override {
        std::vector<int32_t> idx(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            idx[i] = ubatch->token[i] != ubatch->token[0];
        }
        ggml_backend_tensor_set(ids,  ubatch->token, 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(rows, idx.data(),    0, ggml_nbytes(rows));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == rows->ne[0] && fits(params.ubatch);
    }

    ggml_tensor * ids  = nullptr;
    ggml_tensor * rows = nullptr;
};

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * inp_embd   = nullptr;
    if (llm_graph_input_block_rows::fits(ubatch)) {
        auto inp = std::make_unique<llm_graph_input_block_rows>();
        inp->ids  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2);
        inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->ids);
        ggml_set_input(inp->rows);
        inp_embd = ggml_get_rows(ctx0, ggml_get_rows(ctx0, get_tok_embd(*this, model), inp->ids), inp->rows);
        res->add_input(std::move(inp));
    }
    ggml_tensor * cur        = build_layers(inp_tokens, inp_embd);

    build_logits(cur);

    static const int64_t partial_max_tokens = [] {
        const char * e = getenv("GLIMMER_DFLASH_PARTIAL_MAX");
        return (e && e[0]) ? (int64_t) atoi(e) : 64;
    }();
    const ggml_tensor * w = get_lm_head(*this, model);
    const bool partial = (w->type == GGML_TYPE_IQ4_XS || w->type == GGML_TYPE_Q4_K) && w->ne[0] == 6656 &&
        n_tokens <= partial_max_tokens && n_outputs == 0 &&
        res->t_logits->op == GGML_OP_MUL_MAT && res->t_logits->src[0] == w;

    build_dflash2_selector(*this, model, inp_tokens, partial);
}
