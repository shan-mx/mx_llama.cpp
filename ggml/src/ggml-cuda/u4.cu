#include "u4.cuh"
#include "u4-kernels.cuh"
#include "u4-prefill.cuh"

#include <algorithm>
#include <climits>
#include <cstring>

// Accuracy reference: FP32 products with compensated sums, one block per tile of 16 rows and column.
static __global__ void u4_mul_mat_ref(const char * w, const int tiles, const int nu, const float * x, const int64_t stride, float * dst) {
    const int tile = blockIdx.x, col = blockIdx.y, i = threadIdx.x;
    const int j = i/64, hi = (i/32)%2, k = i%32;
    const int64_t    size = (int64_t) tiles*nu*16;
    const uint8_t  * xq = (const uint8_t *) w + ((int64_t) tile*nu*128 + j*32 + (k%16)/4)*16 + (k/16)*8 + k%4;
    const half2    * xd = (const half2   *) (w + size*128) + (int64_t) tile*nu*16;
    const uint8_t  * xm = (const uint8_t *) (w + size*132) + (int64_t) tile*nu*16;

    float sum[16] = {}, comp[16] = {};
    for (int u = 0; u < nu; u++) {
        const float xi = x[col*stride + u*256 + i];
#pragma unroll
        for (int r = 0; r < 16; r++) {
            const int   q  = ((xq[(int64_t) u*2048 + (r%8)*64 + (r/8)*4] >> 4*hi) & 15) ^ 8;
            const half2 dm = xd[u*16 + r];
            const float y  = fmaf(__low2float(dm), (float) q, -__high2float(dm)*(float) xm[u*16 + r])*xi - comp[r];
            const float t  = sum[r] + y;
            comp[r] = (t - sum[r]) - y;
            sum[r]  = t;
        }
    }
    __shared__ double s[16][256];
    for (int r = 0; r < 16; r++) {
        s[r][i] = (double) sum[r] - (double) comp[r];
    }
    __syncthreads();
    if (i < 16) {
        double total = 0.0;
        for (int n = 0; n < 256; n++) {
            total += s[i][n];
        }
        dst[((int64_t) col*tiles + tile)*16 + i] = (float) total;
    }
}

int ggml_cuda_u4_planes() {
    static const int planes = [] {
        const char * env = getenv("GGML_CUDA_U4_BITS");
        return env != nullptr && atoi(env) == 16 ? 4 : 3;
    }();
    return planes;
}

template <int P>
struct u4_kernel {
    void (*fn)(u4_mats, const u4_act<P> *, const float *, float, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu, bool lora, bool part = false, bool cs = false>
static u4_kernel<P> u4_get_kernel() {
    static const u4_kernel<P> k = [] {
        u4_kernel<P> r = { u4_mul_mat<P, ncg, nt, nw, nv, clamp, swiglu, lora, part, cs>, ncg, (swiglu ? nt/2 : nt)*nv, nw*nv,
            std::max(1, (nw - 1)*nv*nt*ncg*4*32)*(int) sizeof(float) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

static int u4_ncg8_force() { // 0: off, 1: auto, 2: force on
    static const int force = [] {
        const char * e = getenv("GLIMMER_U4_NCG8");
        if (e == nullptr || !e[0]) {
            return 1;
        }
        const int v = atoi(e);
        if (v == 0) {
            return 0;
        }
        if (v == 2) {
            return 2;
        }
        return 1;
    }();
    return force;
}

// GLIMMER_U4_S8: 0 = P=3 exact, 1/auto/unset = S8 for ncol >= 64 (default), 2 = ncol >= 32, 3 = ncol >= 16.
static int u4_s8_threshold() {
    static const int threshold = [] {
        const char * e = getenv("GLIMMER_U4_S8");
        if (e == nullptr || !e[0] || strcmp(e, "auto") == 0) {
            return 64;
        }
        const int v = atoi(e);
        if (v == 0) {
            return INT_MAX;
        }
        if (v == 2) {
            return 32;
        }
        if (v == 3) {
            return 16;
        }
        return 64;
    }();
    return threshold;
}

static bool u4_s8_enabled_for(const int ncol) {
    return ncol >= u4_s8_threshold();
}

// GLIMMER_U4_S8_NCG: 0/auto = ncg=8 (64 cols/set) for ncol > 64, 4 = force ncg=4, 8 = force ncg=8.
static int u4_s8_ncg_pref() {
    static const int pref = [] {
        const char * e = getenv("GLIMMER_U4_S8_NCG");
        if (e == nullptr || !e[0]) {
            return 0;
        }
        const int v = atoi(e);
        return v == 4 || v == 8 ? v : 0;
    }();
    return pref;
}

// Up to 64 columns one set must hold them all: the fused smallops producers write set 0 only.
static int u4_s8_ncg(const int ncol) {
    if (ncol < 16) {
        return 0;
    }
    if (ncol <= 16) {
        return 2;
    }
    if (ncol <= 32) {
        return 4;
    }
    if (ncol <= 64) {
        return 8;
    }
    const int pref = u4_s8_ncg_pref();
    return pref == 4 ? 4 : 8;
}



static int u4_s8_groups(const int ncol, const int ncg) {
    return (ncol + 8*ncg - 1)/(8*ncg)*ncg;
}

static int u4_ncg(const int ncol, const bool swiglu, const bool lora = false) {
    if (ncol <= 32) {
        return (ncol + 7)/8;
    }
    if (ggml_cuda_u4_planes() == 3) {
        if (lora) {
            return 4;
        }
        const int force = u4_ncg8_force();
        if (force == 0) {
            return 4;
        }
        if (force == 2) {
            return 8;
        }
        if (ncol > 128) {
            return 4;
        }
        // ncg=8 only where it helps: S8 handles the larger column counts
        return u4_s8_enabled_for(ncol) ? 4 : 8;
    }
    return swiglu ? 4 : 8;
}

bool ggml_cuda_u4_s8_wants(const ggml_cuda_u4_plan & plan) {
    if (plan.lora_a || plan.mats.n_units || plan.ncol <= 0) {
        return false;
    }
    if (!u4_s8_enabled_for(plan.ncol)) {
        return false;
    }
    const int ncg = u4_s8_ncg(plan.ncol);
    if (ncg <= 0) {
        return false;
    }
    const size_t need = (size_t) plan.nu*u4_s8_groups(plan.ncol, ncg)*sizeof(u4_act_s8);
    return need <= ggml_cuda_u4_act_size(plan);
}

int ggml_cuda_u4_s8_ncg(const int ncol) {
    return u4_s8_ncg(ncol);
}

static thread_local bool g_u4_act_is_s8 = false;

void ggml_cuda_u4_set_act_format(const bool is_s8) {
    g_u4_act_is_s8 = is_s8;
}

struct u4_s8_kernel {
    void (*fn)(u4_mats, const u4_act_s8 *, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int ncg, int nt, int nv, bool swiglu, bool dbuf, int mb = 3>
static u4_s8_kernel u4_get_s8_kernel() {
    static const u4_s8_kernel k = [] {
        u4_s8_kernel r = { u4_mul_mat_s8<ncg, nt, nv, swiglu, dbuf, mb>, ncg, (swiglu ? nt/2 : nt)*nv, nv,
            ncg*(int) sizeof(u4_act_s8)*(dbuf ? 2 : 1) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

// ncg=4, nt=4: 128 threads, 256 rows/block (128 swiglu), double buffered 18,688 B
// ncg=8, nt=2: 128 threads, 128 rows/block (64 swiglu), single buffer 18,688 B
static u4_s8_kernel u4_select_s8(const int ncol, const bool swiglu, const int tiles = 0) {
    const int ncg = u4_s8_ncg(ncol);
    if (swiglu) {
        switch (ncg) {
            case 2:  return u4_get_s8_kernel<2, 4, 2, true, true>();
            case 4:  return u4_get_s8_kernel<4, 4, 4, true, true>();
            // 124 regs and single buffer fit 4 blocks/SM (16 warps), so the 312 blocks of a 64-column decode run in one wave
            default: return u4_get_s8_kernel<8, 2, 4, true, false, 4>();
        }
    }
    switch (ncg) {
        case 2:  return u4_get_s8_kernel<2, 4, 2, false, true>();
        case 4:
            if (ncol <= 32) {
                return u4_get_s8_kernel<4, 1, 4, false, false>();
            }
            return u4_get_s8_kernel<4, 4, 4, false, true>();
        default:
            if (ncol <= 64) {
                if (tiles > 4096) {
                    return u4_get_s8_kernel<8, 2, 4, false, false>(); // large output projections favor fewer blocks
                }
                return u4_get_s8_kernel<8, 1, 4, false, false>();
            }
            return u4_get_s8_kernel<8, 2, 4, false, false>();
    }
}

// fastest configurations on an RTX 3090
template <int P>
static u4_kernel<P> u4_select(const int ncol, const bool swiglu, const bool lora) {
    constexpr bool p3 = P == 3;
    if (swiglu) {
        switch (u4_ncg(ncol, swiglu)) {
            case 1:  return u4_get_kernel<P, 1, 2, p3 ? 2 : 4, 1, false, true, false>();
            case 2:  return u4_get_kernel<P, 2, 4, 2, 1, true,  true, false>();
            case 3:  return u4_get_kernel<P, 3, 4, 2, 1, true,  true, false>();
            case 8:
                if constexpr (p3) {
                    return u4_get_kernel<P, 8, 2, 2, 2, true, true, false>();
                } else {
                    return ncol > 32 ? u4_get_kernel<P, 4, 4, 1, 4, false, true, false>() :
                                       u4_get_kernel<P, 4, p3 ? 4 : 2, p3 ? 2 : 3, 1, p3, true, false>();
                }
            default: return ncol > 32 ? u4_get_kernel<P, 4, 4, 1, 4, false, true, false>() :
                                        u4_get_kernel<P, 4, p3 ? 4 : 2, p3 ? 2 : 3, 1, p3, true, false>();
        }
    }
    if (lora) {
        switch (u4_ncg(ncol, swiglu, lora)) {
            case 1:  return u4_get_kernel<P, 1, p3 ? 1 : 2, p3 ? 2 : 4, 1, false, false, true>();
            case 2:  return u4_get_kernel<P, 2, 2, p3 ? 3 : 4, 1, !p3,   false, true>();
            case 3:  return u4_get_kernel<P, 3, 2, 4, 1, true,  false, true>();
            case 4:
                if (ncol <= 32) {
                    return u4_get_kernel<P, 4, p3 ? 3 : 2, 4, 1, true, false, true>();
                }
                [[fallthrough]];
            default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, true>();
        }
    }
    switch (u4_ncg(ncol, swiglu)) {
        case 1:  return u4_get_kernel<P, 1, 1, 2, 1, false, false, false>();
        case 2:  return u4_get_kernel<P, 2, p3 ? 2 : 4, p3 ? 3 : 4, 1, !p3, false, false>();
        case 3:  return u4_get_kernel<P, 3, 4, 4, 1, true,  false, false>();
        case 4:
            if (ncol <= 32) {
                return u4_get_kernel<P, 4, p3 ? 2 : 4, p3 ? 3 : 4, 1, p3, false, false>();
            }
            return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, false>();
        case 8:
            if constexpr (p3) {
                return u4_get_kernel<P, 8, 2, 2, 2, true, false, false>();
            } else {
                return u4_get_kernel<P, 8, 2, 2, 2, false, false, false>();
            }
        default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, false>();
    }
}

static int u4_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e && e[0] ? atoi(e) : def;
}

static bool u4_sm89_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GLIMMER_SM89_U4");
        if (e && e[0]) {
            return atoi(e) != 0;
        }
        return ggml_cuda_info().devices[0].cc == GGML_CUDA_CC_ADA_LOVELACE;
    }();
    return enabled;
}

// Ada Lovelace / RTX 4090 (sm_89, 128 SMs, 72 MB L2) kernel selector with runtime tuning hooks.
// Autotuned RTX 4090 defaults: SWIGLU=4 (nt=2,nw=1,nv=2 zero-sync), LORA=2 (nt=1,nw=3),
// SMALL=2 (nt=1,nw=3), CS=1 (ld.global.cs evict-first to keep 43.4 MB SWA KV hot in 72 MB L2).
// GLIMMER_SM89_U4=0 or GLIMMER_U4_{SWIGLU,LORA,SMALL,CS} allow live A/B sweeps without recompiling.
static u4_kernel<3> u4_select_sm89_p3(const int ncol, const bool swiglu, const bool lora, const int total_tiles) {
    const int ncg = u4_ncg(ncol, swiglu, lora);
    static const int  cfg_swiglu = u4_env_int("GLIMMER_U4_SWIGLU", 4);
    static const int  cfg_lora   = u4_env_int("GLIMMER_U4_LORA",   2);
    static const int  cfg_small  = u4_env_int("GLIMMER_U4_SMALL",  2);
    static const bool use_cs     = u4_env_int("GLIMMER_U4_CS",     1) != 0;

    if (swiglu) {
        if (ncg == 2) {
            const int c = cfg_swiglu >= 0 ? cfg_swiglu : 0;
            if (use_cs) {
                switch (c) {
                    case 1:  return u4_get_kernel<3, 2, 2, 2, 1, true, true, false, false, true>();
                    case 4:  return u4_get_kernel<3, 2, 2, 1, 2, true, true, false, false, true>();
                    default: return u4_get_kernel<3, 2, 4, 2, 1, true, true, false, false, true>();
                }
            }
            switch (c) {
                case 1:  return u4_get_kernel<3, 2, 2, 2, 1, true, true, false>();
                case 2:  return u4_get_kernel<3, 2, 2, 4, 1, true, true, false>();
                case 3:  return u4_get_kernel<3, 2, 4, 4, 1, true, true, false>();
                case 4:  return u4_get_kernel<3, 2, 2, 1, 2, true, true, false>();
                case 5:  return u4_get_kernel<3, 2, 2, 1, 1, true, true, false>();
                default: return u4_get_kernel<3, 2, 4, 2, 1, true, true, false>();
            }
        }
        if (ncg == 4 && ncol <= 32) {
            const int c = cfg_swiglu >= 0 ? cfg_swiglu : 0;
            switch (c) {
                case 1:  return u4_get_kernel<3, 4, 2, 2, 1, true, true, false>();
                case 3:  return u4_get_kernel<3, 4, 4, 4, 1, true, true, false>();
                case 4:  return u4_get_kernel<3, 4, 2, 1, 2, true, true, false>();
                default: return u4_get_kernel<3, 4, 4, 2, 1, true, true, false>();
            }
        }
        return u4_select<3>(ncol, swiglu, lora);
    }

    if (lora) {
        if (ncg == 2) {
            const int c = cfg_lora >= 0 ? cfg_lora : 2; // nt=1, nw=3 -> 256/416 blocks on 128 SMs
            if (use_cs) {
                switch (c) {
                    case 2:  return u4_get_kernel<3, 2, 1, 3, 1, false, false, true, false, true>();
                    case 3:  return u4_get_kernel<3, 2, 1, 4, 1, false, false, true, false, true>();
                    default: return u4_get_kernel<3, 2, 2, 3, 1, false, false, true, false, true>();
                }
            }
            switch (c) {
                case 1:  return u4_get_kernel<3, 2, 1, 2, 1, false, false, true>();
                case 2:  return u4_get_kernel<3, 2, 1, 3, 1, false, false, true>();
                case 3:  return u4_get_kernel<3, 2, 1, 4, 1, false, false, true>();
                case 4:  return u4_get_kernel<3, 2, 1, 1, 1, false, false, true>();
                case 6:  return u4_get_kernel<3, 2, 2, 4, 1, false, false, true>();
                default: return u4_get_kernel<3, 2, 2, 3, 1, false, false, true>();
            }
        }
        if (ncg == 4 && ncol <= 32) {
            const int c = cfg_lora >= 0 ? cfg_lora : 3; // nt=1, nw=4 fixes 3090 nt=3 (86/139 blks on 128 SMs)
            switch (c) {
                case 2:  return u4_get_kernel<3, 4, 1, 3, 1, true, false, true>();
                case 3:  return u4_get_kernel<3, 4, 1, 4, 1, true, false, true>();
                case 5:  return u4_get_kernel<3, 4, 2, 2, 1, true, false, true>();
                case 6:  return u4_get_kernel<3, 4, 2, 4, 1, true, false, true>();
                default: return u4_get_kernel<3, 4, 3, 4, 1, true, false, true>();
            }
        }
        return u4_select<3>(ncol, swiglu, lora);
    }

    // Plain Q4_U matmuls: large output.weight (>=1024 tiles) already hits 905 GB/s; tune smaller projections (<1024 tiles)
    const bool is_small = total_tiles > 0 && total_tiles < 1024;
    if (ncg == 2) {
        const int c = is_small ? (cfg_small >= 0 ? cfg_small : 2) : 0;
        if (use_cs) {
            switch (c) {
                case 2:  return u4_get_kernel<3, 2, 1, 3, 1, false, false, false, false, true>();
                case 3:  return u4_get_kernel<3, 2, 1, 4, 1, false, false, false, false, true>();
                default: return u4_get_kernel<3, 2, 2, 3, 1, false, false, false, false, true>();
            }
        }
        switch (c) {
            case 1:  return u4_get_kernel<3, 2, 1, 2, 1, false, false, false>();
            case 2:  return u4_get_kernel<3, 2, 1, 3, 1, false, false, false>();
            case 3:  return u4_get_kernel<3, 2, 1, 4, 1, false, false, false>();
            case 4:  return u4_get_kernel<3, 2, 1, 1, 1, false, false, false>();
            case 6:  return u4_get_kernel<3, 2, 2, 4, 1, false, false, false>();
            default: return u4_get_kernel<3, 2, 2, 3, 1, false, false, false>();
        }
    }
    if (ncg == 3 && is_small) {
        const int c = cfg_small >= 0 ? cfg_small : 6;
        switch (c) {
            case 3:  return u4_get_kernel<3, 3, 1, 4, 1, true, false, false>();
            case 6:  return u4_get_kernel<3, 3, 2, 4, 1, true, false, false>();
            default: return u4_get_kernel<3, 3, 4, 4, 1, true, false, false>();
        }
    }
    if (ncg == 4 && ncol <= 32) {
        const int c = is_small ? (cfg_small >= 0 ? cfg_small : 3) : 0;
        switch (c) {
            case 2:  return u4_get_kernel<3, 4, 1, 3, 1, true, false, false>();
            case 3:  return u4_get_kernel<3, 4, 1, 4, 1, true, false, false>();
            case 6:  return u4_get_kernel<3, 4, 2, 4, 1, true, false, false>();
            default: return u4_get_kernel<3, 4, 2, 3, 1, true, false, false>();
        }
    }
    return u4_select<3>(ncol, swiglu, lora);
}

template <int P>
static u4_kernel<P> u4_select(const ggml_cuda_u4_plan & plan) {
    if (plan.mats.n_units) {
        if (plan.ncol > 16) {
            return u4_get_kernel<P, 4, 4, 4, 1, true, false, false, true>();
        }
        return u4_get_kernel<P, 2, 4, 4, 1, true, false, false, true>();
    }
    if constexpr (P == 3) {
        if (u4_sm89_enabled() && plan.ncol <= 32) {
            int total_tiles = 0;
            for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
                total_tiles += plan.mats.tiles[i];
            }
            return u4_select_sm89_p3(plan.ncol, plan.swiglu, plan.lora_a != nullptr, total_tiles);
        }
    }
    return u4_select<P>(plan.ncol, plan.swiglu, plan.lora_a != nullptr);
}

bool ggml_cuda_u4_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_Q4_U && w->view_src == nullptr && w->ne[1] % 16 == 0 && w->ne[2]*w->ne[3] == 1 &&
        op->src[2] == nullptr && op->src[3] == nullptr &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (x->ne[2]*x->ne[3] == 1 || ggml_is_contiguous(x)) &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

void ggml_cuda_u4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const void * act) {
    if (g_u4_act_is_s8 && ggml_cuda_u4_s8_wants(plan)) {
        int tiles = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            tiles += plan.mats.tiles[i];
        }
        const auto k = u4_select_s8(plan.ncol, plan.swiglu, tiles);
        const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
        int blocks = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
        }
        k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
            plan.mats, (const u4_act_s8 *) act, plan.nu, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(plan);
        const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
        int blocks = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
        }
        k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
            plan.mats, a, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
    });
}

u4_first ggml_cuda_u4_first(const ggml_cuda_u4_plan & plan, int & lines) {
    static const int limit = [] { const char * env = getenv("GGML_CUDA_U4_PREFETCH"); return env ? atoi(env) : 2048; }();
    u4_first f = { plan.mats, plan.swiglu, 0, 0, plan.nu };
    ggml_cuda_u4_dispatch(nullptr, [&](auto *, auto planes) {
        f.units = u4_select<planes()>(plan).warps; // they split the units
    });
    for (int i = 0; i < plan.mats.n; ++i) {
        f.tiles += plan.mats.tiles[i];
    }
    f.tiles = std::min(f.tiles, limit/(2*f.units));
    lines   = f.tiles*f.units*(2048/U4_LINE);
    return f;
}

static void u4_set_x(ggml_cuda_u4_plan & plan, const ggml_tensor * x) {
    plan.x    = x;
    plan.nu   = x->ne[0]/256;
    plan.ncol = ggml_nrows(x);
    plan.ncg  = plan.mats.n_units ? (plan.ncol > 16 ? 4 : 2) : u4_ncg(plan.ncol, plan.swiglu, plan.lora_a != nullptr);
}

static int u4_groups(const ggml_cuda_u4_plan & plan) { // groups of 8 columns in all sets
    return (plan.ncol + 8*plan.ncg - 1)/(8*plan.ncg)*plan.ncg;
}

size_t ggml_cuda_u4_act_size(const ggml_cuda_u4_plan & plan) {
    return (size_t) plan.nu*u4_groups(plan)*(ggml_cuda_u4_planes() == 3 ? sizeof(u4_act<3>) : sizeof(u4_act<4>));
}


// GLIMMER_U4_P2: 0 = off, 1/auto/unset = sm_89 W4A8 S8-LOP3 big-tile prefill for ncol > 64 (default), 2 = ncol >= 64, >2 = explicit min ncol.
static int u4_p2_min_ncol() {
    static const int min_ncol = [] {
        const char * e = getenv("GLIMMER_U4_P2");
        if (e == nullptr || !e[0] || strcmp(e, "1") == 0 || strcmp(e, "auto") == 0) {
            return 65;
        }
        const int v = atoi(e);
        if (v <= 0) {
            return INT_MAX;
        }
        return v == 2 ? 64 : v;
    }();
    return min_ncol;
}

static bool u4_p2_chain_enabled() {
    static const bool en = [] {
        const char * e = getenv("GLIMMER_U4_P2_CHAIN");
        return e == nullptr || !e[0] || atoi(e) != 0;
    }();
    return en;
}

bool ggml_cuda_u4_p2_wants(const ggml_cuda_u4_plan & plan) {
    return plan.mats.n_units == 0 && plan.nu > 0 && plan.ncol >= u4_p2_min_ncol();
}

static bool u4_p2_wants(const ggml_cuda_u4_plan & plan, const ggml_cuda_u4_source * source) {
    return source == nullptr && ggml_cuda_u4_p2_wants(plan);
}

int ggml_cuda_u4_p2_ncg_total(const int ncol) {
    constexpr int NCG_BLK = 8; // WN(2) * NCG_W(4) = 8 groups = 64 cols/block
    const int nsets = (ncol + 8 * NCG_BLK - 1) / (8 * NCG_BLK);
    return nsets * NCG_BLK;
}

size_t ggml_cuda_u4_p2_aq_bytes(const ggml_cuda_u4_plan & plan) {
    const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
    return (size_t) plan.nu * ncg_total * sizeof(u4_act_p2_q);
}

size_t ggml_cuda_u4_p2_act_bytes(const ggml_cuda_u4_plan & plan) {
    const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
    const size_t aq_bytes = (size_t) plan.nu * ncg_total * sizeof(u4_act_p2_q);
    const size_t as_bytes = (((size_t) plan.nu * ncg_total * sizeof(u4_act_p2_s)) + 255) & ~size_t(255);
    const size_t lt_bytes = plan.lora_a ? (((size_t) plan.ncol * sizeof(float) + 255) & ~size_t(255)) : 0;
    return aq_bytes + as_bytes + lt_bytes;
}

static void u4_p2_launch_gemm(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, void * act_buf, const bool swiglu_out_f16) {
    constexpr int WM = 2, WN = 2, NT = 4, NCG_W = 4, MB = 2;
    constexpr int NCG_BLK = WN * NCG_W; // 8 (64 cols/block)
    const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
    const int nsets     = ncg_total / NCG_BLK;
    const size_t aq_bytes = (size_t) plan.nu * ncg_total * sizeof(u4_act_p2_q);
    const size_t as_bytes = (((size_t) plan.nu * ncg_total * sizeof(u4_act_p2_s)) + 255) & ~size_t(255);

    char * base = (char *) act_buf;
    const u4_act_p2_q * aq = (const u4_act_p2_q *) base;
    const u4_act_p2_s * as = (const u4_act_p2_s *) (base + aq_bytes);
    float             * lt = plan.lora_a ? (float *) (base + aq_bytes + as_bytes) : nullptr;

    if (plan.lora_a) {
        u4_p2_reduce_lora<<<(plan.ncol + 255) / 256, 256, 0, ctx.stream()>>>(
            as, lt, plan.nu, ncg_total, plan.ncol, plan.lora_scale);
        CUDA_CHECK(cudaGetLastError());
    }

    constexpr int NR_SW = (NT / 2) * WM; // 4 tiles = 64 rows
    constexpr int NR_PL = NT * WM;       // 8 tiles = 128 rows
    constexpr int smem  = 4 * (WM * NT * 32 + NCG_BLK * 32) * 16; // 32,768 B (4-stage cp.async)

    if (plan.swiglu) {
        const int mblks = (plan.mats.tiles[0] + NR_SW - 1) / NR_SW;
        if (swiglu_out_f16) {
            u4_mul_mat_p2_s8_stg4<WM, WN, NT, NCG_W, MB, true, false, true>
                <<<dim3(nsets, mblks), dim3(32, WM * WN), smem, ctx.stream()>>>(
                    plan.mats, aq, as, nullptr, nullptr, plan.nu, plan.ncol, mblks, nsets);
        } else {
            u4_mul_mat_p2_s8_stg4<WM, WN, NT, NCG_W, MB, true, false, false>
                <<<dim3(nsets, mblks), dim3(32, WM * WN), smem, ctx.stream()>>>(
                    plan.mats, aq, as, nullptr, nullptr, plan.nu, plan.ncol, mblks, nsets);
        }
    } else {
        int mblks = 0;
        for (int i = 0; i < plan.mats.n; ++i) {
            mblks += (plan.mats.tiles[i] + NR_PL - 1) / NR_PL;
        }
        if (plan.lora_a) {
            u4_mul_mat_p2_s8_stg4<WM, WN, NT, NCG_W, MB, false, true, false>
                <<<dim3(nsets, mblks), dim3(32, WM * WN), smem, ctx.stream()>>>(
                    plan.mats, aq, as, plan.lora_b, lt, plan.nu, plan.ncol, mblks, nsets);
        } else {
            u4_mul_mat_p2_s8_stg4<WM, WN, NT, NCG_W, MB, false, false, false>
                <<<dim3(nsets, mblks), dim3(32, WM * WN), smem, ctx.stream()>>>(
                    plan.mats, aq, as, nullptr, nullptr, plan.nu, plan.ncol, mblks, nsets);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_u4_p2_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, void * act_buf) {
    u4_p2_launch_gemm(ctx, plan, act_buf, false);
}

static bool u4_p2_match_ffn_down(const ggml_cgraph * cgraph, const ggml_cuda_u4_plan & plan_sw, ggml_cuda_u4_plan & plan_down) {
    if (!u4_p2_chain_enabled() || !plan_sw.swiglu) {
        return false;
    }
    const ggml_tensor * glu = cgraph->nodes[plan_sw.last];
    if ((glu->flags & GGML_TENSOR_FLAG_OUTPUT) || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    int j = plan_sw.last + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes || !ggml_cuda_u4_make_plan(cgraph, j, plan_down)) {
        return false;
    }
    if (plan_down.swiglu || plan_down.mats.n != 1 || !ggml_cuda_u4_p2_wants(plan_down)) {
        return false;
    }
    if (plan_down.x != glu || plan_down.ncol != plan_sw.ncol || plan_down.nu * 256 != glu->ne[0]) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, plan_sw.last) != plan_down.n_reads) {
        return false;
    }
    return true;
}

int ggml_cuda_u4_p2_launch_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_u4_plan & plan, void * act_buf) {
    ggml_cuda_u4_plan plan_down;
    if (cgraph && u4_p2_match_ffn_down(cgraph, plan, plan_down)) {
        // SwiGLU writes half-bandwidth FP16 into glu->data -> u4_quantize_p2_f16 -> ffn_down (+ LoRA)!
        u4_p2_launch_gemm(ctx, plan, act_buf, true);

        const int ncg_dn = ggml_cuda_u4_p2_ncg_total(plan_down.ncol);
        ggml_cuda_pool_alloc<char> buf_dn(ctx.pool(), ggml_cuda_u4_p2_act_bytes(plan_down));
        u4_act_p2_q * aq_dn = (u4_act_p2_q *) buf_dn.get();
        u4_act_p2_s * as_dn = (u4_act_p2_s *) (buf_dn.get() + ggml_cuda_u4_p2_aq_bytes(plan_down));

        const ggml_tensor * glu = cgraph->nodes[plan.last];
        u4_quantize_p2_f16<<<dim3(plan_down.nu, ncg_dn), dim3(32, 8), 0, ctx.stream()>>>(
            (const half *) glu->data, glu->ne[0], plan_down.lora_a,
            aq_dn, as_dn, plan_down.nu, ncg_dn, plan_down.ncol);
        CUDA_CHECK(cudaGetLastError());

        u4_p2_launch_gemm(ctx, plan_down, buf_dn.get(), false);
        return plan_down.last;
    }
    u4_p2_launch_gemm(ctx, plan, act_buf, false);
    return plan.last;
}

static int u4_run_p2_prefill(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_u4_plan & plan) {
    const int ncg_total = ggml_cuda_u4_p2_ncg_total(plan.ncol);
    ggml_cuda_pool_alloc<char> buf(ctx.pool(), ggml_cuda_u4_p2_act_bytes(plan));
    u4_act_p2_q * aq = (u4_act_p2_q *) buf.get();
    u4_act_p2_s * as = (u4_act_p2_s *) (buf.get() + ggml_cuda_u4_p2_aq_bytes(plan));

    u4_quantize_p2<<<dim3(plan.nu, ncg_total), dim3(32, 8), 0, ctx.stream()>>>(
        (const float *) plan.x->data, plan.x->nb[1] / sizeof(float), plan.lora_a,
        aq, as, plan.nu, ncg_total, plan.ncol);
    CUDA_CHECK(cudaGetLastError());

    return ggml_cuda_u4_p2_launch_chain(ctx, cgraph, plan, buf.get());
}

// The activations are quantized before dst is written, so dst can overlap src1.
static void u4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const ggml_cuda_u4_source * source = nullptr) {
    if (u4_p2_wants(plan, source)) {
        u4_run_p2_prefill(ctx, nullptr, plan);
        return;
    }
    ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
    if (source) {
        (*source)(act.get(), plan.nu, plan.ncg, u4_groups(plan));
        g_u4_act_is_s8 = false;
    } else if (ggml_cuda_u4_s8_wants(plan)) {
        const int ncg    = u4_s8_ncg(plan.ncol);
        const int groups = u4_s8_groups(plan.ncol, ncg);
        u4_quantize_s8<<<dim3(plan.nu, groups), dim3(32, 8), 0, ctx.stream()>>>(
            (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), (u4_act_s8 *) act.get(), plan.nu, ncg, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = true;
    } else {
        ggml_cuda_u4_dispatch(act.get(), [&](auto * a, auto planes) {
            u4_quantize<planes()><<<dim3(plan.nu, u4_groups(plan)), dim3(32, 8), 0, ctx.stream()>>>(
                (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), plan.lora_a, a, plan.nu, plan.ncg, plan.ncol);
        });
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = false;
    }
    ggml_cuda_u4_launch(ctx, plan, act.get());
}

static void u4_add(u4_mats & mats, const ggml_tensor * mm, const ggml_tensor * dst) {
    mats.w    [mats.n] = (const char *) mm->src[0]->data;
    mats.dst  [mats.n] = (float *) dst->data;
    mats.tiles[mats.n] = mm->src[0]->ne[1]/16;
    mats.n++;
}

void ggml_cuda_u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_u4_source * source) {
    if (ggml_get_op_params_i32(dst, 2) != 0) {
        return; // done by the DFlash2 lattice op, see ggml_dflash2_lattice_set_partial
    }
    static const bool ref = getenv("GGML_CUDA_U4_REF") != nullptr; // accuracy checks, set GGML_CUDA_U4_FUSION=0 with it
    if (ref && !source) {
        const ggml_tensor * w = dst->src[0];
        const ggml_tensor * x = dst->src[1];
        u4_mul_mat_ref<<<dim3(w->ne[1]/16, ggml_nrows(x)), 256, 0, ctx.stream()>>>((const char *) w->data, w->ne[1]/16, w->ne[0]/256,
            (const float *) x->data, x->nb[1]/sizeof(float), (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan, source);
}

void ggml_cuda_u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y) {
    const int nu    = w->ne[0]/256;
    const int tiles = w->ne[1]/16;
    u4_mats mats{};
    mats.w    [0] = (const char *) w->data;
    mats.dst  [0] = y;
    mats.tiles[0] = tiles;
    mats.n = 1;

    char * act;
    CUDA_CHECK(cudaMalloc(&act, nu*sizeof(u4_act<4>)));
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(1, false, false);
        u4_quantize<planes()><<<dim3(nu, 1), dim3(32, 8), 0, stream>>>(x, w->ne[0], nullptr, a, nu, 1, 1);
        k.fn<<<dim3(1, (tiles + k.tiles - 1)/k.tiles), dim3(32, k.warps), k.nbytes_shared, stream>>>(mats, a, nullptr, 0.0f, nu, 1);
    });
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(act));
}

void ggml_cuda_u4_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima) {
    GGML_ASSERT(ggml_nrows(dst) <= 64);
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    plan.mats.maxima = maxima;
    plan.mats.rows   = rows;
    plan.mats.coef   = coef;
    for (int u = 0; u < dst->src[0]->ne[0]/256; ++u) {
        if (units >> u & 1) {
            plan.mats.units[plan.mats.n_units++] = u;
        }
    }
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan);
}

static bool u4_fusion_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_U4_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_u4_is_mm(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q4_U && ggml_get_op_params_i32(t, 2) == 0;
}

static bool u4_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (char *) a->data < (char *) b->data + ggml_nbytes(b) && (char *) b->data < (char *) a->data + ggml_nbytes(a);
}

bool ggml_cuda_u4_make_plan(const ggml_cgraph * cgraph, const int i, ggml_cuda_u4_plan & plan) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_u4_is_mm(mm) || !u4_fusion_enabled()) {
        return false;
    }
    u4_mats & mats = plan.mats;

    const ggml_op ops_glu[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int out_glu = i + 2;
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops_glu, &out_glu, 1)) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        if (up != nullptr && ggml_cuda_u4_is_mm(gate) && ggml_cuda_u4_is_mm(up) && gate != up && gate->src[1] == up->src[1] && ggml_are_same_shape(gate, up) &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu)) {
            u4_add(mats, gate, glu);
            u4_add(mats, up,   glu);
            plan.swiglu  = true;
            plan.n_reads = 2;
            plan.last    = out_glu;
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    // build_lora_mm: ADD(w*x, SCALE(b*(a*x)))
    const ggml_op ops_lora[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD };
    const int out_lora = i + 4;
    if (ggml_can_fuse_subgraph(cgraph, i, 5, ops_lora, &out_lora, 1)) {
        const ggml_tensor * ax    = cgraph->nodes[i + 1];
        const ggml_tensor * bax   = cgraph->nodes[i + 2];
        const ggml_tensor * scale = cgraph->nodes[i + 3];
        const ggml_tensor * add   = cgraph->nodes[i + 4];
        const ggml_tensor * a = ax->src[0];
        const ggml_tensor * b = bax->src[0];
        if (add->src[0] == mm && add->src[1] == scale && scale->src[0] == bax && bax->src[1] == ax && ax->src[1] == mm->src[1] &&
                ggml_get_op_params_f32(scale, 1) == 0.0f && ggml_are_same_shape(add, mm) && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 &&
                a->type == GGML_TYPE_F32 && a->ne[1] == 1 && ggml_is_contiguous(a) && b->type == GGML_TYPE_F32 && b->ne[0] == 1 && ggml_is_contiguous(b)) {
            plan.lora_a     = (const float *) a->data;
            plan.lora_b     = (const float *) b->data;
            plan.lora_scale = ggml_get_op_params_f32(scale, 0);
            plan.n_reads    = 2;
            plan.last       = out_lora;
            u4_add(mats, mm, add);
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    int last = i;
    const ggml_tensor * group[U4_MAX_MATS];
    for (int j = i; j < cgraph->n_nodes && mats.n < U4_MAX_MATS; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!ggml_cuda_u4_is_mm(node) || node->src[1] != mm->src[1] ||
                std::any_of(group, group + mats.n, [&](const ggml_tensor * t) { return u4_overlap(t, node); })) {
            break;
        }
        group[mats.n] = node;
        u4_add(mats, node, node);
        last = j;
    }
    plan.n_reads = mats.n;
    plan.last    = last;
    u4_set_x(plan, mm->src[1]);
    return true;
}

int ggml_cuda_u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_u4_source * source) {
    ggml_cuda_u4_plan plan;
    if (!ggml_cuda_u4_make_plan(cgraph, i, plan) || plan.last == i || (source && plan.lora_a)) {
        return 0;
    }
    if (u4_p2_wants(plan, source)) {
        return u4_run_p2_prefill(ctx, cgraph, plan) - i;
    }
    u4_run(ctx, plan, source);
    return plan.last - i;
}

void ggml_cuda_u4_gather(ggml_cgraph * cgraph) {
    if (!u4_fusion_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!ggml_cuda_u4_is_mm(mm)) {
            continue;
        }
        const ggml_tensor * x = mm->src[1];
        for (int j = i + 1, n = 1; j < std::min(cgraph->n_nodes, i + 64) && n < U4_MAX_MATS; ++j) {
            const ggml_tensor * node = cgraph->nodes[j];
            if (node->view_src != nullptr && (node->view_src == x || node->view_src == x->view_src) && !ggml_cuda_is_view_or_noop(node)) {
                break; // written in place
            }
            if (ggml_cuda_u4_is_mm(node) && node->src[1] == x) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                i++, n++;
            }
        }
    }
}
