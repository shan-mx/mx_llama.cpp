#pragma once

#include "llama.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// Draft tree for one verification batch, built from a DFlash2 lattice.
//
// Verification at a node is lossless for any tree and any q as long as
// - the decision to draw a child is made before its value is seen, and a drawn child is never dropped
// - the drawn child d is accepted with probability min(1, p(d)/q(d)), otherwise the token comes from norm(max(0, p - q))
// - the token (the residual draw, or the target's own draw at a node without a drawn child) only continues the step
//   when it equals one of the other children, which are fixed candidates
struct common_draft_tree {
    struct node {
        llama_token id     = LLAMA_TOKEN_NULL;
        int32_t     parent = -1; // lower index in nodes
        int32_t     depth  = 0;
        int32_t     drawn  = -1; // child drawn from q, -1: none
        std::vector<llama_token_data> q; // only if there is a drawn child
    };

    std::vector<node> nodes; // breadth-first, nodes[0] is the last sampled token

    bool empty() const { return nodes.empty(); }
    void clear() { nodes.clear(); }

    // child of v that holds the token, -1: none
    int32_t find(int32_t v, llama_token id) const;
};

// env SPEC_TREE_N: rows verified per step, the last sampled token included (0: linear drafts), the largest size with SPEC_TREE_GROW
int32_t common_draft_tree_n();

// Online hardware step-cost self-calibration and context-length scaling for 8-row MMA buckets {8, 16, 24, 32}
// (inspired by incoai/splash StepCosts, Apache-2.0). Enabled via SPEC_TREE_GROW=auto.
class common_draft_tree_step_costs {
public:
    static constexpr int32_t  kNumBuckets    = 4; // 8, 16, 24, 32
    static constexpr double   kContextDecay  = 1.0 - 1.0 / 64.0;
    static constexpr double   kBaseDecay     = 1.0 - 1.0 / 32.0;
    static constexpr double   kMostOverPrice = 1.5;
    static constexpr int32_t  kCalibSamples  = 3; // steady-state samples per bucket after 1 capture warmup
    static constexpr uint64_t kWarmupSteps   = 4; // initial clock-ramp steps ignored before calibrating

    common_draft_tree_step_costs();

    static int32_t bucket_of(int32_t n_nodes) noexcept;
    static int32_t nodes_of(int32_t bucket) noexcept { return (bucket + 1) * 8; }
    static int32_t passes_of(int32_t n_nodes) noexcept { return (n_nodes + 7) / 8; }

    // Returns a bucket size (8/16/24/32) during one-shot startup calibration, or 0 once calibrated.
    int32_t calibration_target(int32_t max_nodes, int32_t ctx_tokens = 0) const noexcept;

    // Predicted wall milliseconds for verifying `n_nodes` rows at `ctx_tokens` context length.
    double predict_ms(int32_t n_nodes, int32_t ctx_tokens) const noexcept;

    // Record measured wall time (ms) for a single-slot tree decode step.
    void observe(int32_t n_nodes, int32_t ctx_tokens, double step_ms);

    bool   calibrated(int32_t max_nodes) const noexcept;
    double base_ms(int32_t bucket) const noexcept;
    double context_ms_per_pass_1k() const noexcept { return per_pass_ms_; }

private:
    struct bucket_stat_t {
        bool   warmed  = false;
        int    samples = 0;
        double sum_ms  = 0.0;
        double weight  = 0.0;
        double ref_ctx = 0.0;
        double init_buf[kCalibSamples] = {};
    };

    double raw_base_ms(int32_t bucket) const noexcept;

    std::array<bucket_stat_t, kNumBuckets> stats_{};
    double   passes_times_excess_ = 0.0;
    double   passes_squared_      = 0.0;
    double   per_pass_ms_         = 0.0;
    uint64_t seen_calls_          = 0;
    uint64_t total_steps_         = 0;
    uint64_t bucket_picks_[kNumBuckets] = {};
    bool     log_enabled_         = false;
};

struct common_draft_tree_builder {
    static constexpr int K_MAX = 32; // candidates per lattice row

    struct options {
        int32_t n_nodes   = 16;
        // env SPEC_TREE_GROW=a,b,c (or "auto"): a tree of 8, 16, 24 nodes only grows by 8 more if its next node is reached with more than
        // this chance, or when "auto", by maximizing E[accepted tokens] / measured_step_ms(bucket, ctx_tokens).
        // The decision is made before that node is drawn, so it does not touch the losslessness
        float   grow[3]   = { 0.0f, 0.0f, 0.0f };
        bool    auto_grow = false;
        int32_t depth_max = 99;
        bool    draw      = true;  // false: fixed candidates only (greedy targets)
        bool    fitted    = true;  // env SPEC_TREE_FIT: fitted probabilities, false: lattice softmax and a small table
        bool    suffix    = true;  // env SPEC_TREE_SFX: candidate from the longest earlier match of the path (fitted only)
        float   temp      = 1.0f;
        float   entropy   = 0.3f;  // mean entropy of the target over the last 8 tokens

        static options from_env();
    };

    struct lattice {
        const float * data;   // row i: top_k ids, then top_k scores for each of the top_k predecessors
        size_t        stride; // floats between rows
        int32_t       n_rows;
        int32_t       top_k;

        const float * row(int32_t i) const { return data + (size_t) i * stride; }
    };

    // returns the index of the candidate drawn from q for node v of `nodes` (in expansion order)
    using draw_fn = std::function<int32_t(const std::vector<common_draft_tree::node> & nodes, int32_t v, const llama_token * ids, const float * q, int32_t n)>;

    common_draft_tree_builder();

    // tokens before id_last, only the part after the last call is indexed when the history grew
    void set_history(const std::vector<llama_token> & prompt, llama_token id_last);

    common_draft_tree build(const lattice & lat, const options & opt, const draw_fn & draw,
                            const common_draft_tree_step_costs * costs = nullptr, int32_t ctx_tokens = 0) const;

    bool load_model(const std::string & path);

private:
    struct row;
    struct match { int32_t end, len; };

    void fill_row(const lattice & lat, const options & opt, int32_t depth, int32_t pred, const std::vector<match> & hits, row & r) const;

    float p_accept  (const options & opt, const row & r, int32_t drawn) const;
    float p_residual(const options & opt, const row & r, int32_t drawn, int32_t cand, float acc) const;

    std::vector<match> match_root() const;
    std::vector<match> match_child(const std::vector<match> & hits, llama_token id) const;

    std::vector<llama_token> hist;
    std::vector<int32_t>     prev; // previous position with the same token
    std::vector<int32_t>     last; // last position of each token

    std::vector<float> model;
};
