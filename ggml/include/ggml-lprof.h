#pragma once
// Zero-overhead step profiler: LPROF=1 timers, 2 timers + syncs, 3 per-node CUDA events (disables CUDA graphs)
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif
GGML_API int          ggml_lprof_mode(void);
GGML_API bool         ggml_lprof_on(void);
GGML_API void         ggml_lprof_gen(bool on);
GGML_API void         ggml_lprof_phase(const char * p);
GGML_API const char * ggml_lprof_get_phase(void);
GGML_API void         ggml_lprof_add(const char * phase, const char * name, double us);
GGML_API void         ggml_lprof_report(void);
GGML_API void         ggml_lprof_mark(void);
GGML_API void         ggml_lprof_since(const char * name);
#ifdef __cplusplus
}
struct ggml_lprof_scope {
    const char * ph;
    const char * n;
    int64_t      t;
    ggml_lprof_scope(const char * ph_, const char * n_) : ph(ph_), n(n_), t(ggml_lprof_on() ? ggml_time_us() : 0) {}
    void end() {
        if (t) {
            ggml_lprof_add(ph, n, (double) (ggml_time_us() - t));
            t = 0;
        }
    }
    ~ggml_lprof_scope() { end(); }
};
#endif
