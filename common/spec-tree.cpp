#include "spec-tree.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>

// small tanh networks fitted on recorded lattices and target distributions, see load_model() for the order
static const float k_model[] = {
#include "spec-tree-model.inc"
};

static constexpr int LEN_MAX = 32;   // longest match that is told apart
static constexpr int N_SCAN  = 4096; // earlier occurrences of the last token that are looked at

// networks: {inputs, hidden, outputs}
enum { NET_P, NET_Q, NET_ACCEPT, NET_RESIDUAL, NET_SUFFIX, NET_COUNT };
static constexpr int k_nets[NET_COUNT][3] = { {15, 24, 4}, {15, 24, 4}, {8, 16, 1}, {8, 16, 1}, {6, 16, 1} };

static constexpr int net_size(int i) {
    return (k_nets[i][0] + 1)*k_nets[i][1] + (k_nets[i][1] + 1)*k_nets[i][2];
}

static constexpr int net_offset(int i) {
    return i == 0 ? 0 : net_offset(i - 1) + net_size(i - 1);
}

static_assert(sizeof(k_model)/sizeof(float) == net_offset(NET_COUNT));

static void net_eval(const std::vector<float> & model, int net, const float * x, float * y) {
    const int ni = k_nets[net][0], nh = k_nets[net][1], no = k_nets[net][2];
    const float * w = model.data() + net_offset(net); // hidden weights, hidden bias, output weights, output bias
    float h[24];
    for (int j = 0; j < nh; ++j) {
        float s = w[ni*nh + j];
        for (int i = 0; i < ni; ++i) {
            s += w[j*ni + i]*x[i];
        }
        h[j] = s;
    }
    for (int j = 0; j < nh; ++j) { // tanh to about 1e-4, vectorised
        const float s = std::min(std::max(h[j], -4.97f), 4.97f), t = s*s;
        h[j] = s*(135135.0f + t*(17325.0f + t*(378.0f + t)))/(135135.0f + t*(62370.0f + t*(3150.0f + t*28.0f)));
    }
    w += (ni + 1)*nh;
    for (int j = 0; j < no; ++j) {
        y[j] = w[nh*no + j];
        for (int i = 0; i < nh; ++i) {
            y[j] += w[j*nh + i]*h[i];
        }
    }
}

static float sigmoid(float x) { return 1.0f/(1.0f + std::exp(-x)); }
static float lg(float x) { return std::log(std::max(x, 1e-4f))/3.0f; }

int32_t common_draft_tree::find(int32_t v, llama_token id) const {
    for (int32_t i = v + 1; i < (int32_t) nodes.size(); ++i) {
        if (nodes[i].parent == v && nodes[i].id == id) {
            return i;
        }
    }
    return -1;
}

static int env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

int32_t common_draft_tree_n() {
    static const int32_t n = std::min(std::max(env_int("SPEC_TREE_N", 0), 0), 64);
    return n > 1 ? n : 0;
}

// ============================================================================
// common_draft_tree_step_costs (SPEC_TREE_GROW=auto)
// ============================================================================

namespace {

constexpr double k_seed_ratio[common_draft_tree_step_costs::kNumBuckets] = { 0.94, 1.00, 1.04, 1.13 };

} // namespace

common_draft_tree_step_costs::common_draft_tree_step_costs()
    : log_enabled_(env_int("SPEC_TREE_GROW_LOG", 0) != 0) {}

int32_t common_draft_tree_step_costs::bucket_of(int32_t n_nodes) noexcept {
    if (n_nodes <= 8)  return 0;
    if (n_nodes <= 16) return 1;
    if (n_nodes <= 24) return 2;
    return 3;
}

int32_t common_draft_tree_step_costs::calibration_target(int32_t max_nodes, int32_t ctx_tokens) const noexcept {
    const int32_t max_b = bucket_of(max_nodes);
    if (seen_calls_ < kWarmupSteps) {
        return std::min(16, max_nodes);
    }
    if (ctx_tokens < 4096) {
        // One-shot startup calibration from largest to smallest (32 -> 24 -> 16 -> 8); zero periodic exploration tax.
        for (int32_t b = max_b; b >= 0; --b) {
            if (stats_[b].samples < kCalibSamples) {
                return std::min(nodes_of(b), max_nodes);
            }
        }
    }
    return 0;
}

bool common_draft_tree_step_costs::calibrated(int32_t max_nodes) const noexcept {
    const int32_t max_b = bucket_of(max_nodes);
    for (int32_t b = 0; b <= max_b; ++b) {
        if (stats_[b].samples < kCalibSamples) {
            return false;
        }
    }
    return true;
}

double common_draft_tree_step_costs::raw_base_ms(int32_t bucket) const noexcept {
    const auto & st = stats_[bucket];
    if (st.weight > 0.0) {
        return st.sum_ms / st.weight;
    }
    for (int32_t ref = 0; ref < kNumBuckets; ++ref) {
        if (stats_[ref].weight > 0.0) {
            return (stats_[ref].sum_ms / stats_[ref].weight) * (k_seed_ratio[bucket] / k_seed_ratio[ref]);
        }
    }
    return 16.5 * k_seed_ratio[bucket];
}

double common_draft_tree_step_costs::base_ms(int32_t bucket) const noexcept {
    // Weighted Pool-Adjacent-Violators (PAVA) isotonic projection enforces physical monotonicity across buckets.
    int32_t blk_start[kNumBuckets], blk_end[kNumBuckets];
    double  blk_val[kNumBuckets],   blk_w[kNumBuckets];
    int32_t nb = 0;
    for (int32_t b = 0; b < kNumBuckets; ++b) {
        blk_start[nb] = b;
        blk_end[nb]   = b;
        blk_val[nb]   = raw_base_ms(b);
        blk_w[nb]     = std::max(1.0, stats_[b].weight);
        ++nb;
        while (nb >= 2 && blk_val[nb - 2] > blk_val[nb - 1]) {
            const double nw = blk_w[nb - 2] + blk_w[nb - 1];
            blk_val[nb - 2] = (blk_val[nb - 2] * blk_w[nb - 2] + blk_val[nb - 1] * blk_w[nb - 1]) / nw;
            blk_w[nb - 2]   = nw;
            blk_end[nb - 2] = blk_end[nb - 1];
            --nb;
        }
    }
    for (int32_t i = 0; i < nb; ++i) {
        if (bucket >= blk_start[i] && bucket <= blk_end[i]) {
            return blk_val[i];
        }
    }
    return raw_base_ms(bucket);
}

double common_draft_tree_step_costs::predict_ms(int32_t n_nodes, int32_t ctx_tokens) const noexcept {
    const int32_t b = bucket_of(n_nodes);
    const double base = base_ms(b);
    const double ref_ctx = stats_[b].weight > 0.0 ? stats_[b].ref_ctx : 0.0;
    const double delta_ctx = std::max(0.0, double(ctx_tokens) / 1000.0 - ref_ctx);
    return base + per_pass_ms_ * passes_of(n_nodes) * delta_ctx;
}

void common_draft_tree_step_costs::observe(int32_t n_nodes, int32_t ctx_tokens, double step_ms) {
    if (!std::isfinite(step_ms) || step_ms <= 0.0 || step_ms > 5000.0) {
        return;
    }
    const int32_t b = bucket_of(n_nodes);
    ++total_steps_;
    bucket_picks_[b]++;

    auto & st = stats_[b];
    ++seen_calls_;
    if (seen_calls_ <= kWarmupSteps || !st.warmed) {
        if (seen_calls_ > kWarmupSteps) {
            st.warmed = true;
        }
        return;
    }

    const double ctx_1k = std::max(0.0, double(ctx_tokens) / 1000.0);
    if (ctx_tokens < 4096) {
        if (st.samples < kCalibSamples) {
            st.init_buf[st.samples++] = step_ms;
            if (st.samples == kCalibSamples) {
                double tmp[kCalibSamples];
                std::copy(st.init_buf, st.init_buf + kCalibSamples, tmp);
                std::sort(tmp, tmp + kCalibSamples);
                const double med = tmp[kCalibSamples / 2];
                st.sum_ms  = med * 3.0;
                st.weight  = 3.0;
                st.ref_ctx = ctx_1k;
            }
        } else {
            const double cur  = st.sum_ms / st.weight;
            const double wall = std::min(step_ms, kMostOverPrice * cur);
            const double prev_w = st.weight;
            st.sum_ms  = kBaseDecay * st.sum_ms + wall;
            st.weight  = kBaseDecay * st.weight + 1.0;
            st.ref_ctx = (kBaseDecay * prev_w * st.ref_ctx + ctx_1k) / st.weight;
            st.samples++;
        }
    } else if (st.weight > 0.0) {
        const double delta_ctx = std::max(0.0, ctx_1k - st.ref_ctx);
        if (delta_ctx >= 4.0) {
            const double passes = passes_of(n_nodes) * delta_ctx;
            const double base = st.sum_ms / st.weight;
            const double predicted = base + per_pass_ms_ * passes;
            const double wall = std::min(step_ms, kMostOverPrice * predicted);

            passes_times_excess_ = kContextDecay * passes_times_excess_ + passes * (wall - base);
            passes_squared_      = kContextDecay * passes_squared_ + passes * passes;
            per_pass_ms_ = passes_squared_ > 0.0 ? std::max(passes_times_excess_ / passes_squared_, 0.0) : 0.0;
        }
    }

    if (log_enabled_ && (total_steps_ % 64 == 0)) {
        fprintf(stderr,
            "[spec-tree-auto] steps=%llu buckets=[%llu,%llu,%llu,%llu] cost_ms=[%.2f,%.2f,%.2f,%.2f] ctx_ms/1k=%.4f\n",
            (unsigned long long) total_steps_,
            (unsigned long long) bucket_picks_[0], (unsigned long long) bucket_picks_[1],
            (unsigned long long) bucket_picks_[2], (unsigned long long) bucket_picks_[3],
            base_ms(0), base_ms(1), base_ms(2), base_ms(3), per_pass_ms_);
    }
}

common_draft_tree_builder::options common_draft_tree_builder::options::from_env() {
    options res;
    res.n_nodes = common_draft_tree_n();
    res.fitted  = env_int("SPEC_TREE_FIT", 1) != 0;
    res.suffix  = env_int("SPEC_TREE_SFX", 1) != 0;
    if (const char * e = getenv("SPEC_TREE_GROW")) {
        if (strcmp(e, "auto") == 0) {
            res.auto_grow = true;
        } else if (sscanf(e, "%f,%f,%f", &res.grow[0], &res.grow[1], &res.grow[2]) != 3) {
            fprintf(stderr, "%s: SPEC_TREE_GROW needs 'auto' or three numbers\n", __func__);
            exit(1);
        }
    }
    return res;
}

common_draft_tree_builder::common_draft_tree_builder() : model(std::begin(k_model), std::end(k_model)) {
    if (const char * path = getenv("SPEC_TREE_MODEL")) {
        if (!load_model(path)) {
            fprintf(stderr, "%s: cannot read the draft tree model '%s'\n", __func__, path);
            exit(1);
        }
    }
}

bool common_draft_tree_builder::load_model(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) {
        return false;
    }
    bool ok = true;
    for (auto & v : model) {
        ok = ok && fscanf(f, "%f", &v) == 1;
    }
    fclose(f);
    return ok;
}

void common_draft_tree_builder::set_history(const std::vector<llama_token> & prompt, llama_token id_last) {
    const size_t n = prompt.size();
    // the prompt grows by appending tokens between draft steps: check only the tail that can be new and reset on any other change
    bool reset = hist.size() > n + 1;
    if (!reset && !hist.empty()) {
        const size_t m = hist.size();
        if (n > 0) {
            reset = hist[0] != prompt[0];
        }
        if (!reset) {
            reset = hist[m - 1] != (m - 1 < n ? prompt[m - 1] : id_last);
        }
        if (!reset && m == n + 1) {
            reset = hist.back() != id_last;
        }
    }
    if (reset) {
        hist.clear();
        prev.clear();
        std::fill(last.begin(), last.end(), -1);
    }
    for (size_t i = hist.size(); i <= n; ++i) {
        const llama_token t = i < n ? prompt[i] : id_last;
        if ((size_t) t >= last.size()) {
            last.resize(t + 1, -1);
        }
        hist.push_back(t);
        prev.push_back(last[t]);
        last[t] = (int32_t) i;
    }
}

std::vector<common_draft_tree_builder::match> common_draft_tree_builder::match_root() const {
    std::vector<match> res;
    const int32_t i_last = (int32_t) hist.size() - 1;
    int n_scan = 0;
    for (int32_t e = prev[i_last]; e >= 0 && n_scan < N_SCAN; e = prev[e], ++n_scan) {
        int32_t len = 1;
        while (len < LEN_MAX && e - len >= 0 && hist[e - len] == hist[i_last - len]) {
            len++;
        }
        res.push_back({ e, len });
    }
    return res;
}

std::vector<common_draft_tree_builder::match> common_draft_tree_builder::match_child(const std::vector<match> & hits, llama_token id) const {
    std::vector<match> res;
    for (const auto & h : hits) {
        if (h.end + 2 < (int32_t) hist.size() && hist[h.end + 1] == id) {
            res.push_back({ h.end + 1, std::min(h.len + 1, LEN_MAX) });
        }
    }
    return res;
}

// what the builder believes about the children of one node
struct common_draft_tree_builder::row {
    int32_t     n = 0;
    int32_t     depth = 0;       // of the node
    llama_token ids[K_MAX + 1];  // lattice candidates, then the suffix candidate
    float       p  [K_MAX + 1];  // estimated target probability
    float       q  [K_MAX + 1];  // drafting distribution
    bool        used[K_MAX + 1] = {};
    float       rest  = 0;       // estimated target probability outside of the candidates
    float       entropy = 0;
    bool        draw  = false;   // the first child is drawn
    int32_t     drawn = -1;
    float       acc   = 0;       // estimated acceptance of the drawn child
};

void common_draft_tree_builder::fill_row(const lattice & lat, const options & opt, int32_t depth, int32_t pred, const std::vector<match> & hits, row & r) const {
    r.depth   = depth;
    r.entropy = opt.entropy;

    // the most recent of the longest matches predicts the next token
    int32_t     len = 0, n_hit = 0, n_agree = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    if (opt.fitted && opt.suffix) {
        for (const auto & h : hits) {
            if (h.len > len) {
                len  = h.len;
                next = hist[h.end + 1];
            }
        }
        if (len < 2) {
            len = 0;
        }
        for (const auto & h : hits) {
            if (len > 0 && h.len >= std::min(len, 4)) {
                n_hit++;
                n_agree += hist[h.end + 1] == next;
            }
        }
    }
    const float agree = n_hit ? (float) n_agree/n_hit : 0.0f;

    if (depth >= lat.n_rows) {
        if (len > 0) {
            const float x[6] = { std::log1p((float) len), (float) (len >= 8), (float) (len >= 32), agree, std::log1p((float) n_hit), opt.entropy };
            float y;
            net_eval(model, NET_SUFFIX, x, &y);
            r.n      = 1;
            r.ids[0] = next;
            r.p[0]   = sigmoid(y);
            r.q[0]   = 1.0f;
            r.rest   = 1.0f - r.p[0];
        }
        return;
    }

    const int     K    = lat.top_k;
    const float * data = lat.row(depth);

    // log-softmax of the scores, averaged over the predecessors if the own one is not in the lattice
    float ls[K_MAX];
    if (pred < 0 && !opt.fitted) {
        return;
    }
    for (int k = 0; k < K; ++k) {
        r.ids[k] = (llama_token) data[k];
        if (pred >= 0) {
            ls[k] = data[K + pred*K + k]/opt.temp;
        } else {
            ls[k] = 0.0f;
            for (int j = 0; j < K; ++j) {
                ls[k] += data[K + j*K + k]/(K*opt.temp);
            }
        }
    }
    const float ls_max = *std::max_element(ls, ls + K);
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += std::exp(ls[k] - ls_max);
    }
    for (int k = 0; k < K; ++k) {
        ls[k] -= ls_max + std::log(sum);
    }

    if (!opt.fitted) {
        r.n = K;
        for (int k = 0; k < K; ++k) {
            r.p[k] = r.q[k] = std::exp(ls[k]);
        }
        return;
    }

    float top1 = -99.0f, top2 = -99.0f, ent = 0.0f;
    int   i_next = -1;
    for (int k = 0; k < K; ++k) {
        ent -= ls[k]*std::exp(ls[k]);
        if (ls[k] > top1) {
            top2 = top1;
            top1 = ls[k];
        } else {
            top2 = std::max(top2, ls[k]);
        }
        if (len > 0 && r.ids[k] == next) {
            i_next = k;
        }
    }

    const float x[15] = {
        depth/15.0f, std::log1p((float) depth), (float) (depth == 0), (float) (pred >= 0),
        std::log1p((float) len), (float) (len >= 8), (float) (len >= 32), agree, std::log1p((float) n_hit),
        (float) (i_next >= 0), std::max(i_next >= 0 ? ls[i_next] : -10.0f, -10.0f)/5.0f, top1, top2/5.0f, ent, opt.entropy,
    };

    const bool extra = len > 0 && i_next < 0;
    r.n      = K + extra;
    r.ids[K] = next;

    // outputs: log scale of the scores, bonus of the suffix candidate in the lattice, logit of one outside, logit of the rest
    for (const int net : { NET_P, NET_Q }) {
        float y[4];
        net_eval(model, net, x, y);

        float * out = net == NET_P ? r.p : r.q;
        for (int k = 0; k < K; ++k) {
            out[k] = ls[k]*std::exp(y[0]) + (k == i_next ? y[1] : 0.0f);
        }
        if (extra) {
            out[K] = y[2] - 3.0f;
        }
        float rest = net == NET_P ? y[3] - 2.0f : -INFINITY;

        const float m = std::max(*std::max_element(out, out + r.n), rest);
        float z = rest = std::exp(rest - m);
        for (int k = 0; k < r.n; ++k) {
            z += out[k] = std::exp(out[k] - m);
        }
        for (int k = 0; k < r.n; ++k) {
            out[k] /= z;
        }
        if (net == NET_P) {
            r.rest = rest/z;
        } else {
            // cut the tail like the truncation samplers of the target do
            const float q_min = 0.02f*(*std::max_element(out, out + r.n));
            z = 0.0f;
            for (int k = 0; k < r.n; ++k) {
                z += out[k] = out[k] < q_min ? 0.0f : out[k];
            }
            for (int k = 0; k < r.n; ++k) {
                out[k] /= z;
            }
        }
    }
}

// P(the candidate is accepted when it is drawn)
float common_draft_tree_builder::p_accept(const options & opt, const row & r, int32_t k) const {
    if (!opt.fitted) {
        static const float q_edge[11] = { .02f, .05f, .1f, .2f, .35f, .5f, .65f, .8f, .9f, .96f, .99f };
        static const float acc[5][12] = { // depth 0, 1, 2-3, 4-7, 8+
            { .16f, .40f, .54f, .61f, .65f, .71f, .72f, .76f, .81f, .85f, .92f, .99f },
            { .13f, .29f, .38f, .45f, .50f, .54f, .59f, .64f, .69f, .78f, .86f, .99f },
            { .10f, .22f, .29f, .35f, .41f, .45f, .49f, .56f, .64f, .72f, .82f, .98f },
            { .07f, .17f, .23f, .28f, .33f, .41f, .45f, .50f, .61f, .69f, .79f, .98f },
            { .06f, .15f, .20f, .24f, .31f, .37f, .43f, .50f, .62f, .69f, .81f, .98f },
        };
        const int i = std::upper_bound(q_edge, q_edge + 11, r.q[k]) - q_edge;
        return acc[r.depth < 2 ? r.depth : r.depth < 4 ? 2 : r.depth < 8 ? 3 : 4][i];
    }
    const float p_max = *std::max_element(r.p, r.p + r.n);
    const float x[8] = { lg(r.q[k]), lg(r.p[k]), lg(p_max), lg(r.rest), r.depth/15.0f, (float) (r.depth == 0), r.entropy, 0.0f };
    float y;
    net_eval(model, NET_ACCEPT, x, &y);
    return sigmoid(y);
}

// P(the drawn candidate is rejected and the residual draw is cand)
float common_draft_tree_builder::p_residual(const options & opt, const row & r, int32_t d, int32_t c, float acc) const {
    if (!opt.fitted) {
        return (1.0f - acc)*r.p[c]/std::max(1.0f - r.p[d], 0.05f);
    }
    const float x[8] = { lg(1.0f - acc), lg(r.p[c]), lg(r.q[c]), lg(r.p[d]), lg(r.q[d]), lg(r.rest), r.depth/15.0f, 0.0f };
    float y;
    net_eval(model, NET_RESIDUAL, x, &y);
    return sigmoid(y);
}

common_draft_tree common_draft_tree_builder::build(const lattice & lat, const options & opt, const draw_fn & draw,
                                                   const common_draft_tree_step_costs * costs, int32_t ctx_tokens) const {
    const bool use_auto_grow = opt.auto_grow && costs != nullptr;
    int32_t N = opt.n_nodes;
    int32_t calib_n = 0;
    if (use_auto_grow) {
        calib_n = costs->calibration_target(opt.n_nodes, ctx_tokens);
        if (calib_n > 0) {
            N = std::min(opt.n_nodes, calib_n);
        }
    }

    float grow[3] = { opt.grow[0], opt.grow[1], opt.grow[2] };

    // in expansion order
    std::vector<common_draft_tree::node> nodes;
    std::vector<row>                rows;
    std::vector<std::vector<match>> hits;
    nodes.reserve(N);
    rows .reserve(N);
    hits .reserve(N);

    // possible next children by their chance of being reached; cand = -1: the draw, made when it is popped
    struct entry {
        float   value;
        int32_t node, cand;
        bool operator<(const entry & o) const { return value < o.value; }
    };
    std::priority_queue<entry> queue;
    std::vector<float> reach;

    const auto push_next_into = [&](int32_t v, const row & r, float r_val, std::priority_queue<entry> & q_out) {
        if (r.n == 0) {
            return;
        }
        if (r.draw && r.drawn < 0) {
            float acc = 0.0f;
            for (int k = 0; k < r.n; ++k) {
                if (r.q[k] > 0.0f) {
                    acc += r.q[k]*p_accept(opt, r, k);
                }
            }
            q_out.push({ r_val*acc, v, -1 });
            return;
        }
        int best = -1;
        for (int k = 0; k < r.n; ++k) {
            if (!r.used[k] && (best < 0 || r.p[k] > r.p[best])) {
                best = k;
            }
        }
        if (best >= 0 && r.p[best] > 0.0f) {
            q_out.push({ r_val*(r.drawn >= 0 ? p_residual(opt, r, r.drawn, best, r.acc) : r.p[best]), v, best });
        }
    };

    const auto push_next = [&](int32_t v) {
        push_next_into(v, rows[v], reach[v], queue);
    };

    const auto add = [&](llama_token id, int32_t parent, int32_t pred, float value) {
        common_draft_tree::node n;
        n.id     = id;
        n.parent = parent;
        n.depth  = parent < 0 ? 0 : nodes[parent].depth + 1;
        nodes.push_back(std::move(n));
        reach.push_back(value);
        rows .emplace_back();
        hits .push_back(!opt.fitted || !opt.suffix ? std::vector<match>() : parent < 0 ? match_root() : match_child(hits[parent], id));

        const int32_t v = (int32_t) nodes.size() - 1;
        if (nodes[v].depth < opt.depth_max) {
            row & r = rows[v];
            fill_row(lat, opt, nodes[v].depth, pred, hits[v], r);
            r.draw = opt.draw && r.n > 1 && std::count_if(r.q, r.q + r.n, [](float q) { return q > 0.0f; }) > 1;
            push_next(v);
        }
    };

    // Lossless non-peeking lookahead for sampled mode (opt.draw == true) under SPEC_TREE_GROW=auto:
    // decides at bucket boundary n in {8, 16, 24} before drawing node n whether any larger bucket beats E/T_pred.
    const auto should_grow_sampled = [&](int32_t cur_n) -> bool {
        double e_cur = 0.0;
        for (int32_t i = 0; i < cur_n; ++i) {
            e_cur += reach[i];
        }
        const double rate_cur = e_cur / std::max(costs->predict_ms(cur_n, ctx_tokens), 0.1);

        auto s_queue = queue;
        auto s_rows  = rows;
        auto s_reach = reach;
        std::vector<int32_t> s_depth(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            s_depth[i] = nodes[i].depth;
        }
        s_rows.reserve(N);
        s_reach.reserve(N);
        s_depth.reserve(N);
        double e_acc = e_cur;
        int32_t s_size = cur_n;

        while (s_size < N && !s_queue.empty()) {
            const entry e = s_queue.top();
            s_queue.pop();

            row & r = s_rows[e.node];
            float val = e.value;
            int k = e.cand;
            if (k < 0) {
                k = 0;
                for (int i = 1; i < r.n; ++i) {
                    if (r.p[i] > r.p[k]) {
                        k = i;
                    }
                }
                r.drawn = k;
                r.acc   = p_accept(opt, r, k);
                val     = s_reach[e.node] * r.acc;
            }
            r.used[k] = true;
            e_acc += val;

            const int32_t child_depth = s_depth[e.node] + 1;
            const int32_t child_v = s_size++;
            s_depth.push_back(child_depth);
            s_reach.push_back(val);
            s_rows.emplace_back();
            if (child_depth < opt.depth_max) {
                row & cr = s_rows[child_v];
                const int32_t pred = (s_depth[e.node] < lat.n_rows && k < lat.top_k) ? k : -1;
                fill_row(lat, opt, child_depth, pred, {}, cr);
                cr.draw = opt.draw && cr.n > 1 && std::count_if(cr.q, cr.q + cr.n, [](float q) { return q > 0.0f; }) > 1;
                push_next_into(child_v, cr, val, s_queue);
            }
            push_next_into(e.node, s_rows[e.node], s_reach[e.node], s_queue);

            if (s_size % 8 == 0 || s_size == N) {
                if (e_acc / std::max(costs->predict_ms(s_size, ctx_tokens), 0.1) > rate_cur) {
                    return true;
                }
            }
        }
        return false;
    };

    add(hist.back(), -1, 0, 1.0f);

    while ((int32_t) nodes.size() < N && !queue.empty()) {
        const entry e = queue.top();
        const size_t n = nodes.size();
        if (n % 8 == 0 && n <= 24) {
            if (use_auto_grow && calib_n == 0) {
                if (opt.draw && !should_grow_sampled((int32_t) n)) {
                    N = (int32_t) n;
                    break;
                }
            } else if (!use_auto_grow && e.value <= grow[n/8 - 1]) {
                N = (int32_t) n;
                break;
            }
        }
        queue.pop();

        row & r = rows[e.node];
        float value = e.value;
        int   k     = e.cand;
        if (k < 0) {
            k = draw(nodes, e.node, r.ids, r.q, r.n);
            r.drawn = k;
            r.acc   = p_accept(opt, r, k);
            value   = reach[e.node]*r.acc;

            auto & n = nodes[e.node];
            n.drawn = (int32_t) nodes.size();
            for (int i = 0; i < r.n; ++i) {
                if (r.q[i] > 0.0f) {
                    n.q.push_back({ r.ids[i], 0.0f, r.q[i] });
                }
            }
        }
        r.used[k] = true;
        // a token outside of the lattice has no scores for its successors
        add(r.ids[k], e.node, nodes[e.node].depth < lat.n_rows && k < lat.top_k ? k : -1, value);
        push_next(e.node);
    }

    // Global optimal bucket selection for greedy mode under SPEC_TREE_GROW=auto
    if (use_auto_grow && calib_n == 0 && !opt.draw && nodes.size() > 8) {
        const int32_t max_avail = std::min(N, ((int32_t) nodes.size() + 7) / 8 * 8);
        int32_t best_n = 8;
        double best_rate = -1.0;
        double cum_e = 0.0;
        for (int32_t cand_n = 8; cand_n <= max_avail; cand_n += 8) {
            const int32_t end_i = std::min<int32_t>(cand_n, (int32_t) nodes.size());
            for (int32_t i = cand_n - 8; i < end_i; ++i) {
                cum_e += reach[i];
            }
            const double rate = cum_e / std::max(costs->predict_ms(cand_n, ctx_tokens), 0.1);
            if (rate > best_rate) {
                best_rate = rate;
                best_n    = cand_n;
            }
        }
        N = best_n;
        if ((int32_t) nodes.size() > N) {
            nodes.resize(N);
        }
    }

    // the batch keeps its size: unlikely children of the root fill up a tree that ran out of candidates
    if (opt.grow[2] > 0.0f || (use_auto_grow && calib_n == 0)) {
        N = std::min(N, ((int32_t) nodes.size() + 7)/8*8);
    }
    while ((int32_t) nodes.size() < N) {
        common_draft_tree::node n;
        n.id     = 0;
        n.parent = 0;
        n.depth  = 1;
        nodes.push_back(n);
    }

    // breadth-first
    std::vector<int32_t> order(nodes.size()), inv(nodes.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = (int32_t) i;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return nodes[a].depth < nodes[b].depth; });
    for (size_t i = 0; i < order.size(); ++i) {
        inv[order[i]] = (int32_t) i;
    }

    common_draft_tree res;
    res.nodes.reserve(nodes.size());
    for (const int32_t i : order) {
        auto & n = nodes[i];
        n.parent = n.parent < 0 ? -1 : inv[n.parent];
        n.drawn  = n.drawn  < 0 ? -1 : inv[n.drawn];
        res.nodes.push_back(std::move(n));
    }
    return res;
}
