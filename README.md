# llama.cpp-4090

An RTX 4090 (`sm_89`, 24 GB VRAM) specialized fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), built on top of [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo).

> **Scope:** Dedicated `sm_89` CUDA kernel & serving optimizations targeting single RTX 4090 24 GB deployments — currently focused on **Muse Glimmer 1.5 30B + DFlash-2** (`Q4_U` / Meta INT4 & Unsloth, plus active work on **ISTA-DASLab GSQ-RCO IQ3** mixed-precision kernels). All other models run through standard `llama.cpp`.

## Highlights

- **RTX 4090 (`sm_89`, 128-SM, 72 MiB L2) tuned `Q4_U` decode & attention**:
  - `GLIMMER_SM89_U4` & `GLIMMER_SM89_ATTN` 128-SM occupancy tuning + `ld.global.cs` L2 preservation for 39-layer SWA KV cache.
  - Up to **314–351 tok/s** (Temp=1.0 / Greedy) single-stream decode (**92.6%** of measured DRAM bandwidth at 11,501 MHz) with 512K `q8_0` KV context.
- **OPT2 (CUDA Graph stability + DFlash-2 `conv_proj` Q8_0)**:
  - Stepped KV padding eliminates periodic CUDA Graph recaptures; load-time BF16→Q8_0 compression of DFlash-2 `conv_proj` saves 112 MiB VRAM and improves 2-slot concurrency & 60K long-context decode.
- **OPT3-V2 `sm_89` W4A8 S8-LOP3 Prefill (`u4-prefill.cuh`)**:
  - Zero-spill 4-stage `cp.async` pipeline + 1-op `LOP3` nibble unpack feeding `m16n8k32.s8.s8` Tensor Cores + fused `smallops_norm_add_norm_p2` / `smallops_attn_combine_p2` (zero FP32 round-trips) + split Rank-1 LoRA epilogue.
  - **~5.3K tok/s** 20K prefill (+30–36% over baseline, 3/3 needle recall at 20K & 60K).
- **Direct I/O (`--load-mode dio`) + Unsloth `Q4_U` support**:
  - Zero page-cache pollution on cold loads; supports uniform `sc != 1` blocks (Unsloth DFlash-2 drafter).
- **In Progress — GSQ-RCO IQ3 `sm_89` acceleration**:
  - Native `sm_89` mixed-precision kernels for [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (9.94–10.75 GB on GPU, BF16-quantized, avoiding Meta QAT INT4 KLD drift).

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
  -m /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngl 999 -ngld 999 -fa on -np 2 --kv-unified -c 524288 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 --jinja \
  --load-mode dio --fit off --no-warmup \
  -b 2048 -ub 1024
```

*(Note: when running non-uniform GGUF quants such as `GSQ-RCO` or BF16 `Q4_K_M`, do **not** set `LLAMA_Q4U=force`; leaving `LLAMA_Q4U` unset auto-enables `Q4_U` on the DFlash-2 draft while running the main model on its native path.)*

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
