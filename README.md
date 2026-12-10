<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt RTX 5090" width="460"></picture></p>

# Basalt RTX 5090 (`sm_120`)

A custom fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`v0.7.2`, base commit `36ce9ad1`) engineered to maximize **single- and multi-agent local LLM throughput on a single NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)** with **strictly lossless serving (`--kv int8`, 0% PCIe spill)** and **stock hardware settings** (no GPU overclocking, no clock locking, no power-limit changes).

---

## Headline Results (Single RTX 5090 32 GB, Stock Clocks, `--kv int8`)

All measurements run inside Docker (`basalt-rtx5090:v0.7.2`) with `DFlash 2 + skip_df_commit + BASALT_SPEC_MAX_SLOTS=4 + AtomicChat/Qwen4-35B-A3B-Pi-LoRA` (load-time merged, 0% runtime overhead):

| Workload / Metric | `Qwen4-35B-A3B` (`GSQ-RCO IQ3_S`) | `ThinkingCap-Qwen4-35B-A3B` (`NVFP4`) | Gain (NVFP4 vs IQ3_S) |
|---|---:|---:|---:|
| **`SINGLE_CODE`** (512 tok) | `664.4 tok/s` (`0.77s`) | **`701.6 tok/s` (`0.73s`)** | **+5.6%** |
| **Peak single-agent coding** | `736.2 tok/s` (`dl=4.5`) | **`841.8 tok/s` (`dl=5.0`, `acc=81%`)** | **+14.3%** |
| **`CONC_1`** (1 agent) | `552.4 tok/s` (`0.93s`) | **`607.1 tok/s` (`0.84s`)** | **+9.9%** |
| **`CONC_4`** (4 agents) | `849.5 tok/s` (`212.4/ag`) | **`894.3 tok/s` (`223.6/ag`)** | **+5.3%** |
| **`CONC_8`** (8 agents) | **`1,092.9 tok/s`** (`136.6/ag`) | `1,065.6 tok/s` (`133.2/ag`) | `-2.5%` |
| **`CONC_16`** (16 agents) | `1,515.7 tok/s` (`94.7/ag`) | **`1,580.2 tok/s` (`98.8/ag`)** | **+4.3%** |
| **`CONC_24`** (24 agents) | `1,618.6 tok/s` (`67.4/ag`) | **`1,808.3 tok/s` (`75.3/ag`)** | **+11.7%** |
| **`NIAH 32K` Prefill** (36.2K tok) | **PASS** · `18,386 tok/s` (`1.97s`) | **PASS · `28,824 tok/s` (`1.26s`)** | **+56.8%** |
| **4× Parallel Coding Agents (E2E)** | 4/4 PASS · `4.26s` · `2,963` tok · `0` err | **4/4 PASS · `3.62s` · `2,323` tok · `0` err** | **-15% wall, -21.6% tok** |
| **VRAM weights / free KV (`int8`)** | `14.8 GiB` / `~15.5 GiB` KV | `19.2 GiB` / `~11.1 GiB` KV (`20.3 GiB` PLE RAM) | 0% PCIe spill |

> **Multi-agent KV budget (`--kv int8`, `512K` context window, auto-compaction at `256K`)**:
> With `~10.85 KB/token` in `int8` (~`2.72 GiB` per agent at `256K`), `ThinkingCap-Qwen4-35B-A3B-NVFP4` holds **4 agents simultaneously at full `256K` in VRAM** with zero swap, **8–10 agents** under typical mixed coding loads (`~100K–130K` avg), and up to **24 concurrent agents** (`1,808 tok/s` aggregate) on shorter tasks — backed by `16+ GiB` RAM `conversation-cache` for instant restore without prefill recomputation.

---

## Optimizations Implemented

### 1. Adaptive Speculative Concurrency Cutoff (`BASALT_SPEC_MAX_SLOTS`)
- **File**: `src/program/serve/batch_round.cpp`
- **Problem**: Upstream `v0.7.2` ran speculative drafting even at `8–24` concurrent slots, causing MoE verification to activate nearly all 256 experts per round and stalling multi-agent throughput.
- **Fix & Impact**: Enables speculative drafting for `1..BASALT_SPEC_MAX_SLOTS` (optimal: `4` on 32 GB RTX 5090) and disables it above that threshold, yielding **`+6%` to `+40%`** higher throughput across `8–24` concurrent agents (both with MTP and DFlash 2).

### 2. High-Concurrency DFlash 2 Commit Skip (`skip_df_commit`)
- **File**: `src/models/qwen4exp/serve/qfn_session.cpp`
- **Problem**: Even when drafting was turned off at `n > BASALT_SPEC_MAX_SLOTS`, the trunk still executed `dflash2.commit_window()` every round.
- **Fix & Impact**: Skips `dflash2.commit_window()` when `n > BASALT_SPEC_MAX_SLOTS` and safely advances the ring window via `forget_before(slot, pos + kept)` so dropping back to low concurrency remains 100% consistent. **Gain**: **`+2.5%` at `CONC_8`** and **`+5.4%` at `CONC_16`**.

### 3. Zero-Sync Parallel Batched MTP Drafting (`BASALT_BATCH_MTP_PAR=1`)
- **Files**: `src/models/qwen4exp/decode/mtp/batching.cpp`, `src/models/qwen4exp/serve/qfn_session.cpp`, `include/basalt/models/qwen4exp/decode/mtp.hpp`
- **Problem**: Sequential per-slot MTP drafting read the MTP expert weights once per slot, and per-step host synchronization introduced `n_steps` GPU-CPU pipeline stalls per round.
- **Fix & Impact**: Batches all active slots into a single forward pass per draft step, pre-stages step/pos metadata on device once, chains `out_ids_ -> tok_` D2D on GPU, and performs a single `cudaStreamSynchronize` after the loop — cutting draft latency by **`2.3×`** (`8.83 ms → 3.82 ms`).

### 4. Native `MXFP4` (`type=39`) & Exact `Q8_0` MTP Expert Loader (`BASALT_MTP_EXPERTS_PATH`)
- **Files**: `src/models/qwen4exp/decode/mtp/load.cpp`, `forward.cpp`, `batching.cpp`
- **Fix & Impact**: Auto-detects `MXFP4` (`408 MiB`, 4.25 bpw) or exact `Q8_0` (`816 MiB`) MTP expert blobs. `MXFP4` cuts MTP VRAM footprint in **half (`-408 MiB`)** while preserving `Q8_0` acceptance rates and zero quality loss (purely speculative).

### 5. Load-Time Dense LoRA Merge with 0% Inference Overhead (`BASALT_PI_LORA_DIR`)
- **Files**: `src/models/qwen4exp/decode/native_dense.cpp`, `src/kernels/cuda/iq_kernels.cu`
- **Fix & Impact**: Merges dense `q_proj`/`v_proj` LoRA adapters (e.g., `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`, `r=8, alpha=16, scale=2.0`) directly into `BF16`, `Q5_K`, or `Q8_0` weights as `Q8_0` at model load time (**0% runtime overhead**, `+6.3 MiB` VRAM). Includes `bf16_as_q8_0` native dense loading and an unrolled `Q8_0` (`kc == 256`) CUDA kernel path.

### 6. Compact Startup Batch CUDA Graph Pre-Capture
- **Files**: `src/models/qwen4exp/serve/qfn_engine.hpp`, `qfn_serve.cpp`, `qfn_session.cpp`
- **Fix & Impact**: Pre-captures key batch sizes (`1..16`, step 8 to 64, step 16 to 256) in `~0.4 s` at startup, eliminating cold graph captures during multi-agent bursts.

### 7. `compressed-tensors` NVFP4 Converter Support
- **Files**: `tools/convert/checkpoint.py`, `tools/convert/convert.py`, `tools/convert/model_sections.py`, `tools/convert/dmtp_attach.py`
- **Fix & Impact**: Adds native conversion support for HuggingFace `compressed-tensors` NVFP4 checkpoints (`weight_packed` + `weight_scale` + `weight_global_scale` with `scale_2 = 1.0 / weight_global_scale`), dynamic `ple_dim` from `config.json`, and `256`-expert MTP packing.

---

## Drafter Comparison (RTX 5090, `Qwen4-35B-A3B GSQ-RCO IQ3_S`, `--kv int8`)

| Drafter Mode | `SINGLE_CODE` | `CONC_4` | `CONC_8` | `CONC_16` | `CONC_24` | VRAM Used | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dflash2` + `skip_df_commit`** *(recommended)* | **`664.4`** | **`849.5`** | `1,092.9` | **`1,515.7`** | **`1,618.6`** | **`20.9 GiB`** | Best overall speed & VRAM |
| **`mtp` (`MXFP4` + Zero-Sync)** | `629.5` | `823.2` | **`1,099.6`** | `1,472.5` | `1,607.7` | `21.1 GiB` | Best when no DFlash 2 exists |
| **`dmtp` hybrid** | `419.0` | `542.4` | `875.0` | `1,243.0` | `1,421.3` | `31.7 GiB` | High `dl=5.2`, but spills to PCIe on 32 GB |

---

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `BASALT_SPEC_MAX_SLOTS` | `8` (use `4`) | Max concurrent active slots that run speculative drafting (`4` optimal on 32 GB MoE). |
| `BASALT_BATCH_MTP_PAR` | `0` (use `1`) | Enables zero-sync parallel batched MTP drafting across concurrent slots. |
| `BASALT_PI_LORA_DIR` | *(unset)* | Directory containing raw F32 LoRA matrices (`q_A.f32`, `q_B.f32`, `v_A.f32`, `v_B.f32`) merged at load time. |
| `BASALT_MTP_EXPERTS_PATH` | *(unset)* | Path to exact `MXFP4` (`408 MiB`) or `Q8_0` (`816 MiB`) MTP expert weights (for `--drafter mtp`). |
| `BASALT_PROMOTE_DENSE_Q8` | `0` | Optional: promote all `Q5_K` dense projections to `Q8_0` (leave `0` for best bandwidth). |

---

## Quick Start (Docker — RTX 5090 `sm_120`)

### 1. Convert an NVFP4 Checkpoint + Attach DFlash 2
```bash
python3 tools/convert/convert.py \
  --checkpoint ./ThinkingCap-Qwen4-35B-A3B-NVFP4 \
  --drafter ./Qwen4-35B-A3B-Dflash2 \
  --out ./models/ThinkingCap-Qwen4-35B-A3B-NVFP4.basalt \
  --dense-q8-0 \
  --no-vision \
  --workers 16 --force
```

### 2. Build & Run in Docker
```bash
cp config.example.json config.json
cp docker-compose.example.yml docker-compose.yml
# Place your .basalt pack under ./models/ and edit config.json if needed
docker compose up -d --build
```

The OpenAI- and Anthropic-compatible API listens on `http://0.0.0.0:8098/v1`.

For additional notes, see [RTX5090.md](RTX5090.md) and upstream Basalt documentation under [`docs/`](docs/).

---

## Upstream Credits & License

This repository is a performance fork of **[Basalt](https://github.com/jesdga95/basalt)** (`v0.7.2`, MIT License) by [`jesdga95`](https://github.com/jesdga95) and contributors. Upstream builds on [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [LICENSE](LICENSE).
