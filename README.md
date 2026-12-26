# llama.cpp-4090

An RTX 4090 (`sm_89`, 24 GB VRAM) specialized fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), rebuilt cleanly from upstream (`525dba565`) with every optimization stacked as an atomic, empirically verified commit.

> **Scope:** Pure `sm_89` CUDA kernel & serving optimizations targeting single RTX 4090 24 GB deployments — focused on **Muse Glimmer 1.5 30B + DFlash-2** with **[ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** non-uniform mixed-precision weights (`IQ3_S`, `IQ3_XXS`, etc.) and Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` drafters. Zero `Q4_U` / `bf16.cu` / RTX 3090 legacy code. All other models run through standard upstream `llama.cpp`.

## Architecture Highlights

- **Zero-VRAM In-Place Lane-SOA Repacking for All 11 GSQ-RCO Quant Types (`gsq-repack.cu` + `sm89-p2.cuh`)**:
  - Chunked (`<= 16 MiB` scratch) in-place GPU repacking (exact byte count per `16×256` tile, prepared before CUDA Graph capture, evicted on buffer free, tied-embedding safe) covering **11 quant types**: `IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q4_K`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, plus native exact-int8 `IQ1_S` & `IQ1_M` (`8*(grid - 1 ± 0.125) ∈ {-9,-7,-1,+1,+7,+9}` — zero `C_ones`/`dp4a` overhead).
  - Handles **both** the non-uniform GSQ-RCO target model **and** the Unsloth `Q4_K_M` DFlash-2 draft model natively through one unified `sm_89` INT8-MMA (`m16n8k32.s8.s8`) activation format (`u4_act_p2_q`/`u4_act_p2_s`) — eliminating `Q4_U` and `bf16.cu` completely.
  - Zero-repack `Q8_0` `p2` Split-K (`ne01 <= 512, N <= 32`) for thin Attention K/V projections so Attention norm + Q/K/V/Gate fuse in a single pass.
- **Single-Launch Multi-Matrix Batched Decode (`gsq_rp_mats`, up to 12 siblings)**:
  - Packs homogeneous-type sibling matmuls sharing quantized `p2` activations (`ffn_gate + ffn_up`, `attn_q + attn_gate`, draft `attn_q/k/v`, and 10-way DFlash-2 injection `attn_k/v`) into `__grid_constant__ gsq_rp_mats` for one single kernel launch, saturating all 128 RTX 4090 SMs with zero extra live registers across the inner MMA loop.
- **Full-Chain Fusion & Zero-Stack Partial LM-Head Shortlist**:
  - `smallops_norm_add_norm_p2` → batched Q/K/V/Gate & FFN gate/up; `smallops_attn_combine_p2` → `attn_output` + Rank-1 LoRA epilogue; `gsq_swiglu_quantize_p2` → `ffn_down` + Rank-1 LoRA epilogue.
  - Repacked `IQ4_XS` `output.weight` + zero-stack (`STACK: 0`, 12 warps/SM) partial LM-Head shortlist kernel (`gsq_repack_iq4_xs_part_kernel`) + GPU Top-K logit extraction (`smallops-topk.cu`) + 2D DFlash-2 lattice D2H copy.
- **RTX 4090 Long-Context & Serving Stack**:
  - Mask-free `q8_0` FlashAttention (`smallops-fattn.cuh`) with empty-block skip, `sm_89` 128-SM head splitting, and stepped KV padding for CUDA Graph stability (`GLIMMER_MASK_FREE=1`, `GLIMMER_KV_PAD=1`).
  - DFlash-2 tree speculation (`spec-tree.cpp` + fitted tree model + suffix matching) with parallel draft trees (`--spec-draft-n-parallel 2`) and load-time `BF16 → Q8_0` compression of DFlash-2 `conv_proj`.
  - SWA-aware shared system-prompt cache (`GLIMMER_CHAT_CACHE`) and Direct I/O model loading (`--load-mode dio`).

## Benchmarks (Single RTX 4090 24 GB, CUDA 13.5, 512K `q8_0` KV)

All measurements taken warm-state on a single RTX 4090 24 GB (`sm_89`, active GDDR6X clock 11,501 MHz), CUDA 13.5, **512K `q8_0` unified KV cache**, `-np 2`, Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, Rank-1 LoRA (`scale=1.1`), and `mmproj`:

### Production Summary (`IQ3_S` & `IQ3_XXS`)

| Model / Build | G5 Greedy | T5 Temp=1.0 | Burst (500 tok) | 12.9K PP | 27.5K PP / TG (Needles) | 98K PP / TG (Needles) | 2-Slot `-np 2` | Peak VRAM (512K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure Upstream `525dba565`** (`IQ3_S`, Linear DFlash-2) | 123.5 tok/s (`32.50 ms`) | 116.4 tok/s (`32.47 ms`) | 363.8 tok/s | 3,154 tok/s | 3,109 / 211.0 (`3/3`) | 2,686 / 86.6 (`2/2`) | 125.2 tok/s | 20,798 MiB |
| **`llama.cpp-4090` (`IQ3_S`)** | **305.0 tok/s (`17.36 ms`)** | **281.4 tok/s (`17.34 ms`)** | **843.7 tok/s (`17.43 ms`)** | **4,623 tok/s** | **4,509 / 509.3 (`3/3`)** | **3,784 / 203.9 (`2/2`)** | **275.3 tok/s** | **19,468 MiB** |
| **`llama.cpp-4090` (`IQ3_XXS`)** | **338.3 tok/s (`16.78 ms`)** | **281.3 tok/s (`16.83 ms`)** | **945.5 tok/s (`18.24 ms`)** | **4,376 tok/s** | **4,323 / 518.5 (`3/3`)** | **3,669 / 206.4 (`2/2`)** | **281.0 tok/s** | **18,692 MiB** |

### Commit-by-Commit Ablation Ladder (`IQ3_S`, 512K `q8_0` KV, `-np 2`)

| Layer | Commit Summary | G5 (`tok/s` · `ms/step`) | T5 (`ms/step`) | Burst (`ms/step`) | 12.9K PP | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| Base | Pure upstream `ggml-org/llama.cpp` (`525dba565`) | 123.5 (`32.50 ms`) | 32.47 ms | 363.8 tok/s | 3,154 | 20,798 MiB |
| 1 | Zero-VRAM Lane-SOA repack + INT8-MMA decode/prefill (`gsq-repack.cu`) | 154.2 (`27.32 ms`) | 27.27 ms | 30.42 ms | 3,824 | 20,868 MiB |
| 2 | Fused SwiGLU→`p2`, Rank-1 LoRA epilogue & sibling activation reuse | 165.8 (`26.09 ms`) | 25.98 ms | 28.37 ms | 4,086 | 20,850 MiB |
| 3 | Mask-free `q8_0` FlashAttention + 128-SM split + stepped KV padding | 169.9 (`24.19 ms`) | 24.14 ms | 27.74 ms | 4,381 | 19,988 MiB |
| 4 | DFlash-2 tree speculation + parallel draft trees | 248.4 (`21.81 ms`) | 21.70 ms | 24.82 ms | 4,482 | 20,042 MiB |
| 5 | Zero-`Q4_U` DFlash-2 kernels + `Q8_0 conv_proj` + `IQ4_XS` shortlist | 259.8 (`20.95 ms`) | 20.75 ms | 24.47 ms | 4,389 | 19,860 MiB |
| 6 | `smallops` full-chain fusion + GPU Top-K + 2D lattice D2H copy | 291.7 (`18.18 ms`) | 18.35 ms | 19.33 ms | 4,487 | 19,832 MiB |
| 7 | Chunked `IQ4_XS` `output.weight` repack + repacked partial LM-Head | 290.6 (`18.44 ms`) | 18.01 ms | 18.84 ms | 4,620 | 19,748 MiB |
| 8 | Native exact-int8 Lane-SOA `IQ1_S` / `IQ1_M` kernels | 300.4 (`17.35 ms`) | 17.39 ms | 18.62 ms | 4,534 | 19,452 MiB |
| 9 | Single-launch multi-matrix batched decode (`gsq_rp_mats`, up to 12) + `STACK:0` | **305.0 (`17.36 ms`)** | **17.34 ms** | **17.43 ms** | **4,623** | **19,468 MiB** |

*(Multi-session SWA prompt cache `GLIMMER_CHAT_CACHE=1` vs `0` on alternating 2-chat turns sharing a 6.4K system prompt: switch recomputed tokens `5,479 → 3,136` (**-42.8%**), switch TTFT `1,923 → 1,240 ms` (**-35.5%**). Rejected after A/B: `grow_128k`, `GLIMMER_Q8_ATTN` 1,000-line dormant kernels, and `Q4_K` sub-block `bsum`.)*

### Verification

- `test-backend-ops` `MUL_MAT` (CUDA graphs enabled, `GLIMMER_GSQ_REPACK_ANY=1`) across all **11** repacked quant types (`iq3_s`, `iq3_xxs`, `q3_K`, `iq4_xs`, `q4_K`, `q2_K`, `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_s`, `iq1_m`): **874 / 874 PASS**
- `test-tree`: **PASS** (`worst nmse = 3.93e-13`, `argmax diffs = 0`, `graphs reused = 199`)
- `test-tree-sampling`: **PASS** (`chi2 = 131.4 / 124`, `z = 0.47`, `outside = 0`)
- Long-context needle retrieval: **3/3** at 27.5K and **2/2** at 98K on both `IQ3_S` and `IQ3_XXS`

## Quick Start

### Option 1: Prebuilt Binaries (GitHub Releases)

Download the latest `llama.cpp-4090-*-linux-x64-sm89-cu13.5.tar.gz` from [Releases](https://github.com/shan-mx/llama.cpp-4090/releases), extract, and run:

```bash
LD_LIBRARY_PATH=. \
SPEC_TREE_N=32 SPEC_TREE_GROW=0.01,0.03,0.06 \
GLIMMER_MASK_FREE=1 GLIMMER_KV_PAD=1 GLIMMER_GSQ_REPACK_LMHEAD=1 \
./llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  --spec-draft-n-parallel 2 --spec-busy-max 2 \
  -ngl 999 -ngld 999 -fa on -np 2 --kv-unified -c 524288 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 --jinja \
  --load-mode dio --fit off --no-warmup \
  -b 2048 -ub 1024
```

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
- DFlash-2 tree speculation, `smallops`, GPU Top-K & SWA serving concepts: [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT)
- Non-uniform mixed-precision GGUF quantizations: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
