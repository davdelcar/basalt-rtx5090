# Basalt RTX 5090 (`sm_120`)

> **Language:** **English** | [Español](README.es.md)

A custom fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`v0.7.2`, base commit `36ce9ad1`) engineered to maximize **single- and multi-agent local LLM throughput on a single NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)** with **strictly lossless serving (`--kv int8`, 0% PCIe spill)** and **stock hardware settings** (no GPU overclocking, no clock locking, no power-limit changes).

---

## Headline Results (RTX 5090 32 GB, Stock Clocks, `--kv int8`)

All runs in Docker (`basalt-rtx5090:v0.7.2`, 0% PCIe spill, 0% LoRA runtime overhead).

### Engine: `Strata` vs `Basalt v0.7.2` (Upstream) vs This Fork (`RTX 5090`)

| Metric | `Strata 0.1.78` (original) | `Basalt v0.7.2` (upstream) | **This Fork (`RTX 5090`)** | Gain |
|---|---:|---:|---:|---:|
| **Context / agent (`--kv int8`)** | `24K` (static KV) | `1M` (elastic KV) | **`512K–1M`** (elastic KV) | **21×–42× vs Strata** |
| **32K Prefill (`NIAH`)** | `11.8K tok/s` | `18.4K tok/s` | **`28.8K tok/s`** (`NVFP4`) | **+144% vs Strata · +57% vs Basalt** |
| **Prefix Reuse TTFT (8×8.8K)** | `1.11s` | `0.33s` | **`0.33s`** *(min `0.10s`)* | **3.4× faster vs Strata** |
| **MTP Draft Latency (4 agents)** | — | `8.83 ms` (serial) | **`3.82 ms`** (zero-sync par) | **2.3× faster vs Basalt** |
| **1-Agent Code** | — | `575 tok/s` (`IQ3_S`) | **`702 tok/s`** *(peak `842`)* | **+22% vs Basalt** |
| **16 Agents** | — | `~950 tok/s` (`IQ3_S`) | **`1,516` → `1,580 tok/s`** | **+60% / +66% vs Basalt** |
| **24 Agents** | — | `~1,020 tok/s` (`IQ3_S`) | **`1,619` → `1,808 tok/s`** | **+59% / +77% vs Basalt** |
| **MTP Drafter VRAM** | — | `816 MiB` (`Q8_0`) | **`408 MiB`** (`MXFP4`) | **-50% VRAM vs Basalt** |

### Model: Original `Qwen4-35B-A3B` vs `ThinkingCap NVFP4` (Both on This Fork)

| Metric | `Qwen4-35B-A3B` (`IQ3_S`, base) | `Qwen4-35B-A3B` (`IQ3_S` + `DFlash2` + `Pi-LoRA`) | **`ThinkingCap NVFP4` + `DFlash2` + `Pi-LoRA`** | Gain vs Base |
|---|---:|---:|---:|---:|
| **1-Agent Code** | `575 tok/s` | `664 tok/s` | **`702 tok/s`** *(peak `842`)* | **+22.1%** |
| **4 Agents** | `791 tok/s` | `850 tok/s` | **`894 tok/s`** | **+13.0%** |
| **16 Agents** | `1,472 tok/s` | `1,516 tok/s` | **`1,580 tok/s`** | **+7.3%** |
| **24 Agents** | `1,580 tok/s` | `1,619 tok/s` | **`1,808 tok/s`** | **+14.4%** |
| **32K Prefill (`NIAH`)** | `18.3K tok/s` | `18.4K tok/s` | **`28.8K tok/s`** | **+57.4%** |
| **4× Agents E2E** | `4.24s` · `2,541 tok` | `4.26s` · `2,963 tok` | **`3.62s` · `2,323 tok`** | **-15% time · -9% tok** |

> **KV budget (`--kv int8`, `512K` window, compact at `256K`)**: **4 agents** at full `256K` in VRAM (0 swap), **8–10 agents** typical mixed load, up to **24 agents** on short tasks — plus `16+ GiB` RAM `conversation-cache`.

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

## Drafter Comparison (RTX 5090, `--kv int8`)

| Drafter | 1-Agent Code | 4 Agents | 16 Agents | VRAM | Verdict |
|---|---:|---:|---:|---:|---|
| **`dflash2` + `skip_df_commit`** | **`664 tok/s`** | **`850 tok/s`** | **`1,516 tok/s`** | **`20.9 GiB`** | **Best overall** |
| **`mtp` (`MXFP4` + Zero-Sync)** | `630 tok/s` | `823 tok/s` | `1,473 tok/s` | `21.1 GiB` | Best fallback |
| **`dmtp` hybrid** | `419 tok/s` | `542 tok/s` | `1,243 tok/s` | `31.7 GiB` | Spills to PCIe on 32 GB |

---

## Environment Variables

| Variable | Recommended | Effect |
|---|---:|---|
| `BASALT_SPEC_MAX_SLOTS` | `4` | Drafting cutoff (`+6%` to `+40%` at `8–24` agents) |
| `BASALT_BATCH_MTP_PAR` | `1` | Zero-sync parallel MTP drafting (`2.3×` faster draft) |
| `BASALT_PI_LORA_DIR` | `/pi-lora` | Load-time dense LoRA merge (`0%` runtime overhead) |
| `BASALT_MTP_EXPERTS_PATH` | `*.bin` | `MXFP4` (`408 MiB`, `-50%` VRAM) or `Q8_0` MTP experts |
| `BASALT_PROMOTE_DENSE_Q8` | `0` | Keep `0` (promoting all `Q5_K` costs `-3%` bandwidth) |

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
