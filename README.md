# llama.cpp-4090

An RTX 4090 (`sm_89`, 24 GB VRAM) specialized fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (based on `525dba565`).

This fork focuses on maximizing single-GPU throughput and long-context capacity on NVIDIA Ada Lovelace (`sm_89`), specifically targeting **Muse Glimmer 1.5 30B** with **[ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** non-uniform mixed-precision GGUF quantizations (`IQ3_S`, `IQ3_XXS`, etc.), official multimodal vision projection (`mmproj`), and **DFlash-2** speculative decoding (`Q4_K_M` drafter). All other models run through standard upstream `llama.cpp`.

## Key Optimizations

- **Zero-VRAM In-Place Lane-SOA Repacking (`gsq-repack.cu` + `sm89-p2.cuh`)**
  - Repacks weights in-place on GPU before CUDA Graph capture using at most `16 MiB` of scratch memory (exact byte count per `16×256` tile, evicted on buffer free, tied-embedding safe).
  - Supports **11 mixed-precision GGUF quant types** through one unified `sm_89` INT8-MMA (`m16n8k32.s8.s8`) activation format: `IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q4_K`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, and `IQ1_M` — serving both the non-uniform GSQ-RCO target model and the `Q4_K_M` DFlash-2 draft model on the same fast path.
  - Native exact-int8 encoding for `IQ1_S` / `IQ1_M` (`8 × (grid − 1 ± 0.125) ∈ {−9, −7, −1, +1, +7, +9}`) and zero-repack `Q8_0` Split-K decode (`ne01 <= 512, N <= 32`) for thin Attention K/V projections.
- **Single-Launch Multi-Matrix Batched Decode (`gsq_rp_mats`)**
  - Batches up to 12 homogeneous-type sibling projections sharing quantized activations (`ffn_gate + ffn_up`, `attn_q + attn_gate`, draft `attn_q/k/v`, and 10-way DFlash-2 injection `attn_k/v`) into a single CUDA kernel launch to saturate all 128 RTX 4090 SMs.
- **Full-Chain Operator Fusion & Fast Sampling**
  - Fuses Attention norm (`smallops_norm_add_norm_p2`), Attention combine (`smallops_attn_combine_p2`), and SwiGLU (`gsq_swiglu_quantize_p2`) directly into quantized `m16n8k32` activations, avoiding intermediate FP32 round-trips (with optional fused Rank-1 FP32 LoRA epilogue support).
  - Chunked in-place repacking of `IQ4_XS` `output.weight`, repacked partial LM-Head shortlist kernel (`gsq_repack_iq4_xs_part_kernel`), GPU Top-K logit extraction (`smallops-topk.cu`), and 2D DFlash-2 lattice D2H transfer.
- **RTX 4090 Long-Context & Speculative Serving**
  - DFlash-2 tree speculation (`spec-tree.cpp`) with calibrated probability pruning (`SPEC_TREE_FIT`), suffix matching (`SPEC_TREE_SFX`), parallel draft trees (`--spec-draft-n-parallel 2`), and load-time `BF16 → Q8_0` compression of DFlash-2 `conv_proj`.
  - Mask-free `q8_0` FlashAttention (`smallops-fattn.cuh`) with empty-block skip, 128-SM head splitting, stepped KV padding for CUDA Graph reuse (`GLIMMER_KV_PAD`), SWA-aware shared system-prompt caching (`GLIMMER_CHAT_CACHE`), and Direct I/O loading (`--load-mode dio`).

## Benchmarks

All numbers below are measured **warm-state** on a **single RTX 4090 24 GB** (`sm_89`, active GDDR6X clock 11,501 MHz), CUDA 13.5, with **pure official models** (no LoRA):
- Target: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` / `IQ3_XXS.gguf`
- Vision projector: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1.6 GB)
- Drafter: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- Serving setup: `-fa on -np 2 --kv-unified -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 --load-mode dio`

### 512K Context (`-c 524288 -np 2`, `q8_0` Unified KV + `mmproj`)

| Build / Model | G5 Greedy (`tok/s` · `ms/step`) | T5 Temp=1.0 (`tok/s` · `ms/step`) | Burst 500 tok (`tok/s` · `ms/step`) | 12.9K PP | 27.5K PP / TG (Needles) | 98K PP / TG (Needles) | 2-Slot `-np 2` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Upstream `llama.cpp` (`525dba565`)** (`IQ3_S`, Linear DFlash-2) | 128.7 (`30.32 ms`) | 125.5 (`30.44 ms`) | 304.4 (`32.19 ms`) | 3,448 tok/s | 3,382 / 208.6 (`3/3`) | 2,892 / 81.7 (`2/2`) | 133.0 tok/s | 20,248 MiB |
| **`llama.cpp-4090`** (`IQ3_S`, Linear DFlash-2 — kernels & fusion) | 256.2 (`16.87 ms`) | 228.5 (`16.90 ms`) | 589.9 (`17.29 ms`) | 4,638 tok/s | 4,549 / 351.0 (`3/3`) | — | — | 18,892 MiB |
| **`llama.cpp-4090`** (`IQ3_S`, Full Stack + Tree Spec) | **308.6 (`17.05 ms`)** | **273.9 (`16.86 ms`)** | **799.9 (`17.86 ms`)** | **4,628 tok/s** | **4,517 / 442.6 (`3/3`)** | **3,824 / 181.2 (`2/2`)** | **267.4 tok/s** | **18,946 MiB** |
| **`llama.cpp-4090`** (`IQ3_XXS`, Full Stack + Tree Spec) | **291.9 (`16.65 ms`)** | **281.2 (`16.57 ms`)** | **779.4 (`17.34 ms`)** | **4,438 tok/s** | **4,362 / 428.4 (`3/3`)** | **3,725 / 181.7 (`2/2`)** | **260.0 tok/s** | **18,170 MiB** |

Compared to upstream `llama.cpp` (`525dba565`) on `IQ3_S` at 512K: **2.40×** greedy decode (`128.7 → 308.6 tok/s`), **2.63×** burst decode, **2.22×** 98K decode (`81.7 → 181.2 tok/s`), **2.01×** 2-slot concurrency, **+34%** prompt processing, and **1.30 GiB lower peak VRAM**.

### Native 1M Context Highlight (`-c 1048576 -np 2`, `q8_0` Unified KV + `mmproj`)

Because Muse Glimmer 1.5 uses a 3:1 sliding-window (`window=2048`) to full-attention ratio (39 SWA layers + 13 full-attention layers, plus 5 SWA drafter layers), expanding `q8_0` KV cache from 512K to the model's full native **1M (`1,048,576`)** adds only `3.45 GiB` of VRAM and fits comfortably on a single 24 GB RTX 4090 **with full multimodal `mmproj` loaded and zero throughput regression**:

| Model (`-c 1048576 -np 2`) | G5 Greedy (`tok/s` · `ms/step`) | T5 Temp=1.0 (`tok/s` · `ms/step`) | Burst 500 tok (`tok/s` · `ms/step`) | 12.9K PP | 27.5K PP / TG (Needles) | 98K PP / TG (Needles) | 2-Slot `-np 2` | Peak VRAM (Free of 24 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`llama.cpp-4090` (`IQ3_S`)** | **308.9 (`17.04 ms`)** | **271.1 (`17.04 ms`)** | **789.4 (`18.10 ms`)** | **4,528 tok/s** | **4,467 / 434.8 (`3/3`)** | **3,795 / 180.5 (`2/2`)** | **267.9 tok/s** | **22,482 MiB (2.08 GiB free)** |
| **`llama.cpp-4090` (`IQ3_XXS`)** | **292.1 (`16.64 ms`)** | **281.1 (`16.58 ms`)** | **774.3 (`17.46 ms`)** | **4,417 tok/s** | **4,339 / 421.2 (`3/3`)** | **3,709 / 180.2 (`2/2`)** | **260.8 tok/s** | **21,706 MiB (2.86 GiB free)** |

### Multi-Session Prompt Cache (`GLIMMER_CHAT_CACHE`)

Alternating multi-turn conversations (6.4K shared system prompt + ~1.2K tokens per turn, single slot with disk/RAM cache):
- Recomputed prompt tokens on chat switch: `5,479 → 3,136` (**-42.8%**)
- Prompt switch TTFT: `1,923 ms → 1,240 ms` (**-35.5%**)

### Verification

- `test-backend-ops` `MUL_MAT` (CUDA Graphs enabled, `GLIMMER_GSQ_REPACK_ANY=1`) across all **11** repacked quant types (`iq3_s`, `iq3_xxs`, `q3_K`, `iq4_xs`, `q4_K`, `q2_K`, `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_s`, `iq1_m`): **874 / 874 PASS**
- `test-tree`: **PASS** (`worst nmse = 3.93e-13`, `argmax diffs = 0`, `graphs reused = 199`)
- `test-tree-sampling`: **PASS** (`chi2 = 131.4 / 124`, `z = 0.47`, `outside = 0`)
- Long-context needle retrieval: **3/3** at 27.5K and **2/2** at 98K on both `IQ3_S` and `IQ3_XXS` (at both 512K and 1M context)

## Quick Start

### Option 1: Prebuilt Binaries (GitHub Releases)

Download the latest `llama.cpp-4090-*-linux-x64-sm89-cu13.5.tar.gz` from [Releases](https://github.com/shan-mx/llama.cpp-4090/releases), extract, and run:

```bash
LD_LIBRARY_PATH=. \
SPEC_TREE_N=32 SPEC_TREE_GROW=0.01,0.03,0.06 \
GLIMMER_MASK_FREE=1 GLIMMER_KV_PAD=1 \
GLIMMER_GSQ_REPACK_LMHEAD=1 GLIMMER_CHAT_CACHE=1 \
./llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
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

*(Change `-c 524288` to `-c 1048576` for native 1M context when at least ~23 GiB VRAM is available. Omit `--mmproj` for text-only serving, which frees an additional ~1.6 GiB VRAM.)*

### Environment Variables

| Variable | Recommended | Description |
|---|---|---|
| `SPEC_TREE_N` | `32` | Maximum draft tree verification batch size (up to 64; `0` = linear drafting). |
| `SPEC_TREE_GROW` | `0.01,0.03,0.06` | Probability thresholds to expand the draft tree at 8 / 16 / 24 nodes in 8-column MMA increments. |
| `GLIMMER_MASK_FREE` | `1` | Enable mask-free `q8_0` FlashAttention with empty-block skipping. |
| `GLIMMER_KV_PAD` | `1` | Stepped KV cache length padding (up to 4096-token steps) to prevent CUDA Graph reallocations. |
| `GLIMMER_GSQ_REPACK_LMHEAD` | `1` | Enable chunked in-place Lane-SOA repacking for `output.weight` and repacked partial LM-Head shortlist. |
| `GLIMMER_CHAT_CACHE` | `1` | Enable SWA-aware shared system-prompt cache rules for multi-session switching. |

### Option 2: Build from Source (CUDA 13.x, `sm_89`)

```bash
git clone --depth 1 https://github.com/shan-mx/llama.cpp-4090.git
cd llama.cpp-4090
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1;q4_0-q4_0" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j --target llama-server llama-bench test-backend-ops test-tree test-tree-sampling
```

## Credits

- Upstream inference engine: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- DFlash-2 tree speculation, `smallops`, GPU Top-K & SWA serving ideas: [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT)
- Non-uniform mixed-precision GGUF quantizations: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
