# mx_llama.cpp

A high-throughput CUDA fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (based on `525dba565`), verified and benchmarked on **RTX 4090 (`sm_89`, 24 GB VRAM)** with prebuilt binaries and source builds for **NVIDIA Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`)**.

This fork introduces **in-place SoA weight repacking (`soa-repack`, zero additional weight storage)** across **13 standard GGUF K-quant and IQ-quant types** (`IQ1_S`–`IQ4_XS` and `Q2_K`–`Q6_K`), full-chain operator fusion, and **DFlash-2 tree speculative decoding** — maximizing single-GPU decode speed and long-context capacity (up to native **1M context + Vision**) for **Muse Glimmer 1.5 30B** across community GGUF quantizations (Unsloth UD, Kaitchup `dondon`, ISTA-DASLab GSQ-RCO, Meta `INT4-Q4_K`, and standard `Q3_K`–`Q6_K`). Dense non-Muse models using supported GGUF quantizations also run through `soa-repack` automatically; all other models run through standard upstream `llama.cpp`.

## Key Optimizations

- **In-Place SoA Repacking (`soa-repack.cu` + `soa-p2.cuh`, Zero Additional Weight Storage)**
  - Repacks GGUF weights in-place on GPU before CUDA Graph capture into a warp/lane-aligned Structure-of-Arrays (SoA) layout for `m16n8k32.s8.s8` INT8 Tensor Core MMA using at most `16 MiB` of temporary scratch memory (exact byte count per `16×256` tile, evicted on buffer free, tied-embedding safe).
  - Supports **13 mixed-precision GGUF quant types** through one unified INT8-MMA activation format: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q2_K`, `IQ3_XXS`, `IQ3_S`, `Q3_K`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` — covering target models and `Q4_K_M` drafters on the same register-pipelined fast path (streaming weights directly into registers without SMEM weight staging).
  - Native exact-int8 encoding for `IQ1_S` / `IQ1_M` and dynamic SM-aware zero-repack `Q8_0` Split-K decode (`ne01 <= 512, N <= 32`) for thin Attention K/V projections.
- **Single-Launch Multi-Matrix Batched Decode (`soa_rp_mats`)**
  - Batches up to 12 homogeneous-type sibling projections sharing quantized activations (`ffn_gate + ffn_up`, `attn_q + attn_gate`, draft `attn_q/k/v`, and 10-way DFlash-2 injection `attn_k/v`) into a single CUDA kernel launch to saturate all GPU SMs.
- **Full-Chain Operator Fusion & Fast Sampling**
  - Fuses Attention norm (`smallops_norm_add_norm_p2`), Attention combine (`smallops_attn_combine_p2`), and SwiGLU (`soa_swiglu_quantize_p2`) directly into quantized `m16n8k32` activations, eliminating intermediate FP32 round-trips (with optional fused Rank-1 FP32 LoRA epilogue support).
  - Chunked in-place repacking of `output.weight`, repacked partial LM-Head shortlist kernel (`soa_repack_part_kernel`) for both `IQ4_XS` and `Q4_K` output heads, GPU Top-K logit extraction (`smallops-topk.cu`), and 2D DFlash-2 lattice D2H transfer.
- **Long-Context & Speculative Serving**
  - DFlash-2 tree speculation (`spec-tree.cpp`) with calibrated probability pruning (`SPEC_TREE_FIT`), suffix matching (`SPEC_TREE_SFX`), hardware step-cost self-calibration & context-aware bucket sizing (`SPEC_TREE_GROW=auto`), parallel draft trees (`--spec-draft-n-parallel 2`), and load-time `BF16 → Q8_0` compression of DFlash-2 `conv_proj`.
  - Mask-free `q8_0` FlashAttention (`smallops-fattn.cuh`) with empty-block skip, dynamic SM-aware head splitting, stepped KV padding for CUDA Graph reuse (`GLIMMER_KV_PAD`), SWA-aware shared system-prompt caching (`GLIMMER_CHAT_CACHE`), and Direct I/O loading (`--load-mode dio`).

## Benchmarks

All numbers below are measured **warm-state** on a **single RTX 4090 24 GB** (`sm_89`, active GDDR6X clock 11,501 MHz), CUDA 13.5, with **pure official models** (no LoRA):
- Target: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` / `IQ3_XXS.gguf`, `Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (paired with `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (the last three with `-ot token_embd.weight=CPU` for 512K headroom)
- Vision projector: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1.6 GB)
- Drafter: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- Serving setup: `-fa on -np 2 --kv-unified -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 --load-mode dio`

### 512K Context (`-c 524288 -np 2`, `q8_0` Unified KV + `mmproj`)

| Build / Model | Chat & Code `temp=0` (`tok/s` · `ms/step`) | Chat & Code `temp=1.0` (`tok/s` · `ms/step`) | Code Edits (`tok/s` · `ms/step`) | 12.9K Prefill | 27.5K PP / TG (Needles) | 98K PP / TG (Needles) | 2 Concurrent Users | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Upstream `llama.cpp` (`525dba565`)** (`IQ3_S`, Linear DFlash-2) | 128.7 (`30.32 ms`) | 125.5 (`30.44 ms`) | 304.4 (`32.19 ms`) | 3,448 tok/s | 3,382 / 208.6 (`3/3`) | 2,892 / 81.7 (`2/2`) | 133.0 tok/s | 20,248 MiB |
| **`mx_llama.cpp`** (`IQ3_S`, Linear DFlash-2 — kernels & fusion) | 256.2 (`16.87 ms`) | 228.5 (`16.90 ms`) | 589.9 (`17.29 ms`) | 4,638 tok/s | 4,549 / 351.0 (`3/3`) | — | — | 18,892 MiB |
| **`mx_llama.cpp`** (`IQ3_S`, Full Stack + Tree Spec) | **308.6 (`17.05 ms`)** | **273.9 (`16.86 ms`)** | **799.9 (`17.86 ms`)** | **4,628 tok/s** | **4,517 / 442.6 (`3/3`)** | **3,824 / 181.2 (`2/2`)** | **267.4 tok/s** | **18,946 MiB** |
| **`mx_llama.cpp`** (`IQ3_XXS`, Full Stack + Tree Spec) | **291.9 (`16.65 ms`)** | **281.2 (`16.57 ms`)** | **779.4 (`17.34 ms`)** | **4,438 tok/s** | **4,362 / 428.4 (`3/3`)** | **3,725 / 181.7 (`2/2`)** | **260.0 tok/s** | **18,170 MiB** |
| **`mx_llama.cpp`** (`dondon Q3_K_S`, Full Stack + Tree Spec) | **296.4 (`18.36 ms`)** | **251.9 (`17.13 ms`)** | **1,180.1 (`19.19 ms`)** | **4,606 tok/s** | **4,509 / 444.2 (`3/3`)** | **3,880 / 184.2 (`2/2`)** | **251.1 tok/s** | **21,796 MiB** |
| **`mx_llama.cpp`** (`Meta INT4-Q4_K`, Full Stack + Tree Spec) | **270.4 (`18.87 ms`)** | **245.4 (`19.03 ms`)** | **1,127.2 (`20.09 ms`)** | **4,859 tok/s** | — | — | — | **23,280 MiB** |
| **`mx_llama.cpp`** (`Unsloth UD-Q4_K_XL`, Full Stack + Tree Spec) | **268.0 (`19.61 ms`)** | **262.7 (`19.66 ms`)** | **1,101.9 (`20.55 ms`)** | **4,618 tok/s** | — | — | — | **23,280 MiB** |

Compared to upstream `llama.cpp` (`525dba565`) on `IQ3_S` at 512K: **2.40×** `temp=0` decode (`128.7 → 308.6 tok/s`), **2.18×** `temp=1.0` decode (`125.5 → 273.9 tok/s`), **2.63×** code-edit decode, **2.22×** 98K decode (`81.7 → 181.2 tok/s`), **2.01×** 2-user concurrency, **+34%** prompt prefill, and **1.30 GiB lower peak VRAM**. On the higher-fidelity mixed-precision **`dondon Q3_K_S`** (`IQ4_XS` / `IQ3_S` / `Q5_K` / `Q4_K` / `Q6_K`, 100% covered by `soa-repack`), stronger draft alignment lifts Code Edits to **1,180.1 tok/s** (`80%` draft acceptance, `mean_len = 22.6`) while keeping 98K decode at **184.2 tok/s** (`640K` fits comfortably on 24 GB with ~1.5 GiB free).

### Native 1M Context Highlight (`-c 1048576 -np 2`, `q8_0` Unified KV + `mmproj`)

Because Muse Glimmer 1.5 uses a 3:1 sliding-window (`window=2048`) to full-attention ratio (39 SWA layers + 13 full-attention layers, plus 5 SWA drafter layers), expanding `q8_0` KV cache from 512K to the model's full native **1M (`1,048,576`)** adds only `3.45 GiB` of VRAM and fits comfortably on a single 24 GB RTX 4090 **with full multimodal `mmproj` loaded and zero throughput regression**:

| Model (`-c 1048576 -np 2`) | Chat & Code `temp=0` (`tok/s` · `ms/step`) | Chat & Code `temp=1.0` (`tok/s` · `ms/step`) | Code Edits (`tok/s` · `ms/step`) | 12.9K Prefill | 27.5K PP / TG (Needles) | 98K PP / TG (Needles) | 2 Concurrent Users | Peak VRAM (Free of 24 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mx_llama.cpp` (`IQ3_S`)** | **308.9 (`17.04 ms`)** | **271.1 (`17.04 ms`)** | **789.4 (`18.10 ms`)** | **4,528 tok/s** | **4,467 / 434.8 (`3/3`)** | **3,795 / 180.5 (`2/2`)** | **267.9 tok/s** | **22,482 MiB (2.08 GiB free)** |
| **`mx_llama.cpp` (`IQ3_XXS`)** | **292.1 (`16.64 ms`)** | **281.1 (`16.58 ms`)** | **774.3 (`17.46 ms`)** | **4,417 tok/s** | **4,339 / 421.2 (`3/3`)** | **3,709 / 180.2 (`2/2`)** | **260.8 tok/s** | **21,706 MiB (2.86 GiB free)** |

### Multi-Session Prompt Cache (`GLIMMER_CHAT_CACHE`)

Alternating multi-turn conversations (6.4K shared system prompt + ~1.2K tokens per turn, single slot with disk/RAM cache):
- Recomputed prompt tokens on chat switch: `5,479 → 3,136` (**-42.8%**)
- Prompt switch TTFT: `1,923 ms → 1,240 ms` (**-35.5%**)

### Verification

- `test-backend-ops` `MUL_MAT` (CUDA Graphs enabled, `SOA_REPACK_ANY=1`) across all **13** repacked quant types (`iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `q2_K`, `iq3_xxs`, `iq3_s`, `q3_K`, `iq4_xs`, `q4_K`, `q5_K`, `q6_K`): **1,137 / 1,137 PASS**
- `test-tree`: **PASS** (`worst nmse = 3.93e-13`, `argmax diffs = 0`, `graphs reused = 199`)
- `test-tree-sampling`: **PASS** (`chi2 = 131.4 / 124`, `z = 0.47`, `outside = 0`)
- Long-context needle retrieval: **3/3** at 27.5K and **2/2** at 98K on `IQ3_S`, `IQ3_XXS` (at both 512K and 1M context), and `dondon Q3_K_S` (512K)

## Quick Start

### Option 1: Prebuilt Binaries (GitHub Releases)

Download the archive matching your GPU (`sm86` for RTX 30 series, `sm89` for RTX 40 series, `sm120` for RTX 50 series) from [Releases](https://github.com/shan-mx/mx_llama.cpp/releases), extract, and run:

```bash
LD_LIBRARY_PATH=. \
SPEC_TREE_N=32 SPEC_TREE_GROW=auto \
GLIMMER_MASK_FREE=1 GLIMMER_KV_PAD=1 \
SOA_REPACK_LMHEAD=1 GLIMMER_CHAT_CACHE=1 \
./llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-GGUF.gguf \
  --mmproj /path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  --spec-draft-n-parallel 2 --spec-busy-max 2 \
  -ngl 999 -ngld 999 -fa on -np 2 --kv-unified -c 524288 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 --jinja \
  --load-mode dio --fit off --no-warmup \
  -b 2048 -ub 1024
```

*(Change `-c 524288` to `-c 1048576` for native 1M context when at least ~23 GiB VRAM is available. For models with large BF16 embeddings such as Kaitchup `dondon Q3_K_S`, add `-ot token_embd.weight=CPU`. Omit `--mmproj` for text-only serving, which frees an additional ~1.6 GiB VRAM.)*

### Environment Variables

| Variable | Recommended | Description |
|---|---|---|
| `SPEC_TREE_N` | `32` | Maximum draft tree verification batch size (up to 64; `0` = linear drafting). |
| `SPEC_TREE_GROW` | `auto` | `auto` self-calibrates 8 / 16 / 24 / 32-row step latency at startup and scales with context length (lossless); also accepts manual thresholds `a,b,c` (e.g. `0.01,0.03,0.06`) or `0,0,0` (fixed `SPEC_TREE_N`). |
| `GLIMMER_MASK_FREE` | `1` | Enable mask-free `q8_0` FlashAttention with empty-block skipping. |
| `GLIMMER_KV_PAD` | `1` | Stepped KV cache length padding (up to 4096-token steps) to prevent CUDA Graph reallocations. |
| `SOA_REPACK_LMHEAD` | `1` | Enable chunked in-place SoA repacking for `output.weight` and repacked partial LM-Head shortlist (`IQ4_XS` / `Q4_K`). |
| `GLIMMER_CHAT_CACHE` | `1` | Enable SWA-aware shared system-prompt cache rules for multi-session switching. |

### Option 2: Build from Source (CUDA 13.x, `sm_86` / `sm_89` / `sm_120`)

```bash
git clone --depth 1 https://github.com/shan-mx/mx_llama.cpp.git
cd mx_llama.cpp
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1;q4_0-q4_0" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j --target llama-server llama-bench test-backend-ops test-tree test-tree-sampling
```

*(Set `-DCMAKE_CUDA_ARCHITECTURES=86` for RTX 30 series, `89` for RTX 40 series, or `120` for RTX 50 series.)*

## Credits

- Upstream inference engine: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- DFlash-2 tree speculation, `smallops`, GPU Top-K & SWA serving ideas: [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT)
- Non-uniform mixed-precision GGUF quantizations: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF), [The Kaitchup](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF)
