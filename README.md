# llama.cpp-4090

An RTX 4090 (`sm_89`, 24 GB VRAM) specialized fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), built on top of [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo).

> **Scope:** Dedicated `sm_89` CUDA kernel & serving optimizations targeting single RTX 4090 24 GB deployments — currently focused on **Muse Glimmer 1.5 30B + DFlash-2** with **[ISTA-DASLab GSQ-RCO IQ3](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** non-uniform mixed-precision weights (and full `Q4_U` support for Unsloth DFlash-2 drafters & uniform INT4 models). All other models run through standard `llama.cpp`.

- **Upstream base:** `ggml-org/llama.cpp` @ `5090ef288` + `NevermindNilas/glimmer-turbo` (`GLIMMER_CHAT_CACHE`, long-context `SPEC_TREE_GROW` 4-arg 128K growth, prompt attention chunking, DFlash-2 device-buffer features)

## Highlights

- **Zero-VRAM In-Place Lane-SOA Repacking & Full-Chain Fusion (`gsq-repack.cu` + `smallops.cu` + `fusion.cu`)**:
  - **Zero-extra-VRAM in-place GPU repacking** (exact byte count per 16×256 tile, prepared prior to CUDA Graph capture and evicted on buffer free) for **9 GSQ-RCO quant types** (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q4_K`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` — covering **98.0%** of Muse 30B `GSQ-RCO IQ3_S`), plus **zero-repack `Q8_0` `p2` Split-K** (`ne01 <= 512, N <= 32`) for thin Attention K/V projections.
  - **Zero-SMEM `ld.global.cs` software-pipelined INT32 decode kernels (`N = 1..32`)**: unified per-256 INT8 activations (`u4_act_p2`), 1-unit-ahead prefetch, `__byte_perm` pre-scaling for `Q3_K`/`Q2_K`, and shape-adaptive `(nw, nv)` launch tuning (`2×2` for FFN gate/up/down, `2×1` @ 6 blocks/SM for Attention Q/gate/out, `4×1` for small layers).
  - **Full-chain fusion matching `Q4_U`**:
    - `smallops_norm_add_norm_p2 -> attn_q + attn_k(Q8_0) + attn_v(Q8_0) + attn_gate` (fuses 45/52 Attention norms) & `ffn_gate + ffn_up` (fuses 49/52 FFN norms);
    - `smallops_attn_combine_p2 -> attn_output + Rank-1 LoRA epilogue` (fuses 49/52 Attention outputs);
    - `gsq_swiglu_quantize_p2 -> ffn_down + Rank-1 LoRA epilogue` (fuses all 52/52 FFN down layers, **870 GB/s** effective bandwidth, eliminating 19968×N FP32 `ffn_swiglu` round-trips).
  - **Unified 64×128 `sm_89` INT8-MMA Prefill (`N >= 33`)**: cooperative repacked-tile decode to SMEM + `ldmatrix.x4` + `m16n8k32.s8.s8` with built-in Rank-1 LoRA epilogue (`Q2_K` **392.5 TOPS**, `Q3_K` **350.7 TOPS**, `Q4_K` **333.5 TOPS**, `IQ4_XS`/`IQ2_XXS`/`IQ3_S`/`IQ3_XXS` **294–320 TOPS**).
- **GSQ-RCO Fallback `mmq-few.cu` & `gsq-prefill.cuh`**:
  - Native few-row INT8 MMA decoders (`ncg=1..4`) for all 12 quant types (including `IQ1_S`/`IQ1_M`/`Q8_0` & unaligned tensors), plus `IQ4_XS` DFlash-2 shortlist partial LM-head (`dflash2.cu`, ~986 GB/s on `output.weight`, zero acceptance loss).
- **`Q4_U` / DFlash-2 & Long-Context Serving Suite**:
  - `GLIMMER_SM89_U4` & `GLIMMER_SM89_ATTN` 128-SM occupancy tuning + `ld.global.cs` L2 preservation for 39-layer SWA KV cache.
  - OPT2 CUDA Graph stability (stepped KV padding + load-time BF16→Q8_0 compression of DFlash-2 `conv_proj`).
  - OPT3-V2 `sm_89` W4A8 S8-LOP3 prefill (`u4-prefill.cuh`) for `Q4_U` models + Direct I/O (`--load-mode dio`) + `GLIMMER_CHAT_CACHE` shared system-prompt cache rules.

## Benchmarks (Single RTX 4090 24 GB, CUDA 13.5, 512K `q8_0` KV)

Measured warm-state on **Muse Glimmer 1.5 30B GSQ-RCO** + Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (auto `Q4_U`) + Rank-1 LoRA (`scale=1.1`) + `mmproj`, `-np 2 --kv-unified -c 524288 -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024`:

| Model | G5 Greedy | T5 Temp=1.0 | Burst (500 tok) | 12.9K Prefill | 27.5K Prefill (3/3 Needles) | 27.5K Decode | 2-Slot Concurrency | Peak VRAM (512K KV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSQ-RCO `IQ3_S` (Baseline)** | 220.7 tok/s (24.19 ms/step) | 200.0 tok/s (24.18 ms/step) | 757.8 tok/s | ~3,350 tok/s | 3,396 tok/s (3/3) | ~370 tok/s | — | 21.2 GiB |
| **GSQ-RCO `IQ3_S` (Milestone 1, `mmq-few`)** | 297.8 tok/s (19.35 ms/step) | 258.0 tok/s (19.59 ms/step) | 802.8 tok/s (21.44 ms/step) | 4,308 tok/s | 4,427 tok/s (3/3) | 492.4 tok/s | 231.7 tok/s | 20.8 GiB (2.8 GiB free) |
| **GSQ-RCO `IQ3_S` (`gsq-repack` + Full Fusion)** | **304.1 tok/s (16.72 ms/step)** | **321.1 tok/s (16.08 ms/step)** | **1,038.8 tok/s (16.57 ms/step)** | **4,914 tok/s** | **4,844 tok/s (3/3)** | **533.4 tok/s** | **290.0 tok/s** | **18.7 GiB** (**4.9 GiB free**) |
| **GSQ-RCO `IQ3_XXS` (`gsq-repack` + Full Fusion)** | **325.9 tok/s (16.08 ms/step)** | — | — | — | **4,441 tok/s (3/3)** | **498.0 tok/s** | — | **17.9 GiB** (**5.7 GiB free**) |

Verification: `verify_gsq_repack` **68/68 PASS** (all 9 repacked types × 7 batch sizes `N=1..192` + `Q8_0` `p2` Split-K `N=1..32`, `NMSE = 4.3e-5–9.8e-5`, CUDA Graph `run1_vs_2 = 0.0`), `test-backend-ops` **291/291 PASS**, `verify_gsq_prefill` **7/7 PASS**, and identical DFlash-2 acceptance (`T5 acc = 0.231`, `Burst mean_len = 17.21`).

## Quick Start

### Option 1: Prebuilt Binaries (GitHub Releases)

Download the latest `llama.cpp-4090-*-linux-x64-sm89-cu13.5.tar.gz` from [Releases](https://github.com/shan-mx/llama.cpp-4090/releases), extract, and run:

```bash
LD_LIBRARY_PATH=. \
SPEC_TREE_N=32 SPEC_TREE_GROW=0.01,0.03,0.06 \
GLIMMER_MASK_FREE=1 GLIMMER_SM89_U4=1 GLIMMER_SM89_ATTN=1 \
GLIMMER_U4_SWIGLU=4 GLIMMER_U4_LORA=2 GLIMMER_U4_SMALL=2 GLIMMER_U4_CS=1 \
GLIMMER_S1_TARGET=1024 \
./llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngl 999 -ngld 999 -fa on -np 2 --kv-unified -c 524288 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 --jinja \
  --load-mode dio --fit off --no-warmup \
  -b 2048 -ub 1024
```

*(Note: when running non-uniform GGUF quants such as `GSQ-RCO` or BF16 `Q4_K_M`, do **not** set `LLAMA_Q4U=force`; leaving `LLAMA_Q4U` unset auto-enables `Q4_U` on the DFlash-2 draft while running the main model on its native `sm_89` GSQ-RCO kernels.)*

### Option 2: Build from Source (CUDA 13.x, `sm_89`)

```bash
git clone --depth 1 https://github.com/shan-mx/llama.cpp-4090.git
cd llama.cpp-4090
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1;q4_0-q4_0" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j --target llama-server llama-bench
```

## Credits

- Upstream engine: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- DFlash-2 tree speculation, `Q4_U`, `smallops` & long-context architecture: [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo)
- Non-uniform mixed-precision GGUFs: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
