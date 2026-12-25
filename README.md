# llama.cpp-4090

An RTX 4090 (`sm_89`, 24 GB VRAM) specialized fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), built on top of [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo).

> **Scope:** Dedicated `sm_89` CUDA kernel & serving optimizations targeting single RTX 4090 24 GB deployments — currently focused on **Muse Glimmer 1.5 30B + DFlash-2** with **[ISTA-DASLab GSQ-RCO IQ3](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** non-uniform mixed-precision weights (and full `Q4_U` support for Unsloth DFlash-2 drafters & uniform INT4 models). All other models run through standard `llama.cpp`.

- **Upstream base:** `ggml-org/llama.cpp` @ `5090ef288` + `NevermindNilas/glimmer-turbo` (`GLIMMER_CHAT_CACHE`, long-context `SPEC_TREE_GROW` 4-arg 128K growth, prompt attention chunking, DFlash-2 device-buffer features)

## Highlights

- **GSQ-RCO Mixed-Precision `sm_89` Decode (`mmq-few.cu` + `fusion.cu`)**:
  - Native few-row INT8 MMA decoders (`ncg=1..4`, up to 32 draft tokens) for all 12 GSQ-RCO quant types (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `Q4_K`, `Q8_0`) with SMEM-staged grid LUTs, streaming `y` (`__ldg`), 4-blocks/SM `__launch_bounds__` occupancy tuning + 100 KB SMEM carveout, and 16-byte `LDG.128` paired sub-block loads.
  - Thin `Q8_0` Split-K kernel (accelerates `attn_k`/`attn_v` `6656×256` across 128 SMs), sibling `mmq-few` activation quantization reuse (`attn_q+k+v+gate` and `ffn_gate+ffn_up`), universal fused Rank-1 LoRA (`k_lora_r1_dot` + `k_lora_r1_axpy_add`), and `IQ4_XS` DFlash-2 shortlist partial LM-head (`dflash2.cu`, zero acceptance degradation).
- **GSQ-RCO `sm_89` High-Throughput Prefill (`gsq-prefill.cuh`)**:
  - 64×128 (`128` threads, `2 blocks/SM`, 20–26 KB SMEM) cooperative decode-to-SMEM + `ldmatrix.x4` + `m16n8k32.s8.s8` prefill kernels for 7 GSQ-RCO types (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` — covering **90.1%** of Muse 30B `GSQ-RCO IQ3_S` FLOPs).
  - Reuses per-256-element INT8 activations (`u4_quantize_p2`) to cut per-sub-block FP32 scaling overhead by 8×; `Q3_K` hits **342 TOPS** (+52% over stock MMQ), `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XXS`/`IQ4_XS` hit **295–312 TOPS** (+29–35%).
- **`Q4_U` / DFlash-2 & Long-Context Serving Suite**:
  - `GLIMMER_SM89_U4` & `GLIMMER_SM89_ATTN` 128-SM occupancy tuning + `ld.global.cs` L2 preservation for 39-layer SWA KV cache.
  - OPT2 CUDA Graph stability (stepped KV padding + load-time BF16→Q8_0 compression of DFlash-2 `conv_proj`).
  - OPT3-V2 `sm_89` W4A8 S8-LOP3 prefill (`u4-prefill.cuh`) for `Q4_U` models + Direct I/O (`--load-mode dio`) + `GLIMMER_CHAT_CACHE` shared system-prompt cache rules.

## Benchmarks (Single RTX 4090 24 GB, CUDA 13.5, 512K `q8_0` KV)

Measured warm-state on **Muse Glimmer 1.5 30B GSQ-RCO** + Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (auto `Q4_U`) + Rank-1 LoRA (`scale=1.1`) + `mmproj`, `-np 2 --kv-unified -c 524288 -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024`:

| Model | G5 Greedy | T5 Temp=1.0 | Burst (500 tok) | 12.9K Prefill | 27.5K Prefill (3/3 Needles) | 27.5K Decode | 2-Slot Concurrency | Peak VRAM (512K KV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSQ-RCO `IQ3_S` (Baseline)** | 220.7 tok/s (24.19 ms/step) | 200.0 tok/s (24.18 ms/step) | 757.8 tok/s | ~3,350 tok/s | 3,396 tok/s (3/3) | ~370 tok/s | — | 21.2 GiB |
| **GSQ-RCO `IQ3_S` (`llama.cpp-4090`)** | **297.8 tok/s (19.35 ms/step)** | **258.0 tok/s (19.59 ms/step)** | **802.8 tok/s** | **4,308 tok/s** | **4,427 tok/s (3/3)** | **492.4 tok/s** | **231.7 tok/s** | **21.3 GiB** (2.8 GiB free) |
| **GSQ-RCO `IQ3_XXS` (`llama.cpp-4090`)** | **279.1 tok/s (19.39 ms/step)** | — | — | — | **4,200 tok/s (3/3)** | **438.4 tok/s** | — | **20.5 GiB** (3.6 GiB free) |

Cold-L2 single-op (`M=19968 × K=6656`, ≥160 MB ring): `Q3_K` **342.1 TOPS**, `IQ2_XXS` **312.0 TOPS**, `IQ4_XS` **310.2 TOPS**, `IQ3_XXS` **296.5 TOPS**, `IQ3_S` **295.9 TOPS**, `IQ2_S` **295.0 TOPS**, `IQ2_XS` **284.3 TOPS** at `N=1024`; `test-backend-ops` **291/291** passed + 7/7 CPU-vs-CUDA prefill NMSE verified (`4.7e-15`–`2.8e-5`).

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
