// Unit tests for SPEC_TREE_GROW=auto (common_draft_tree_step_costs)
#include "spec-tree.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static void check(bool cond, const char * msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

int main() {
    common_draft_tree_step_costs sc;
    check(!sc.calibrated(32), "initially uncalibrated");

    // 1. Warmup phase (4 steps target N=16)
    for (int w = 0; w < 4; ++w) {
        check(sc.calibration_target(32, 500) == 16, "warmup targets N=16");
        sc.observe(16, 500, 30.0);
    }

    // 2. One-shot 32->8 calibration: skip 1st capture spike, median of 3 steady samples
    const double true_ms[4] = { 15.6, 15.8, 15.9, 17.5 };
    for (int b = 3; b >= 0; --b) {
        const int32_t target = sc.calibration_target(32, 500);
        check(target == (b + 1) * 8, "calibration targets 32->8");
        sc.observe(target, 500, 48.0); // CUDA graph capture spike -> ignored
        check(sc.calibration_target(32, 500) == target, "capture call ignored");
        sc.observe(target, 500, true_ms[b] + 2.5); // outlier filtered by median
        sc.observe(target, 500, true_ms[b]);
        sc.observe(target, 500, true_ms[b]);
    }
    check(sc.calibrated(32), "calibrated after 3 steady samples per bucket");
    check(sc.calibration_target(32, 500) == 0, "zero post-calibration exploration");

    for (int b = 0; b < 4; ++b) {
        check(std::fabs(sc.base_ms(b) - true_ms[b]) < 0.05, "base_ms matches steady state");
    }

    // 3. Verify zero periodic re-probe after 500 steady steps
    for (int i = 0; i < 500; ++i) {
        sc.observe(24, 500, 15.9);
        check(sc.calibration_target(32, 500) == 0, "no periodic exploration tax");
    }

    // 4. Context-length scaling (0.04 ms / 1K tokens / 8-row pass)
    for (int i = 0; i < 40; ++i) {
        sc.observe(16, 100500, 15.8 + 2.0 * 100.0 * 0.04);
    }
    check(std::fabs(sc.context_ms_per_pass_1k() - 0.04) < 0.005, "context scaling learned");
    check(sc.predict_ms(32, 100500) > sc.predict_ms(16, 100500) + 9.0, "32-row cost scales at 100K ctx");

    // 5. PAVA monotonicity when a lower bucket has noisy high reading
    common_draft_tree_step_costs sc2;
    for (int w = 0; w < 4; ++w) sc2.observe(16, 200, 20.0);
    const double noisy[4] = { 19.0, 16.0, 16.5, 18.0 }; // N=8 noisy spike
    for (int b = 3; b >= 0; --b) {
        int32_t n = (b + 1) * 8;
        sc2.observe(n, 200, 40.0);
        sc2.observe(n, 200, noisy[b]);
        sc2.observe(n, 200, noisy[b]);
        sc2.observe(n, 200, noisy[b]);
    }
    check(sc2.base_ms(0) <= sc2.base_ms(1) && sc2.base_ms(1) <= sc2.base_ms(2) && sc2.base_ms(2) <= sc2.base_ms(3),
          "PAVA enforces monotonicity");
    check(sc2.base_ms(3) < 18.5, "noisy N=8 does not drag N=32 upward");

    printf("[PASS] test-spec-tree-auto (base=[%.2f,%.2f,%.2f,%.2f] ctx_ms/1k=%.4f)\n",
           sc.base_ms(0), sc.base_ms(1), sc.base_ms(2), sc.base_ms(3), sc.context_ms_per_pass_1k());
    return 0;
}
