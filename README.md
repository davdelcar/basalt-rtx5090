# Basalt RTX 5090 (`sm_120`)

> **Language:** **English** | [Español](README.es.md)

A custom fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (synced with upstream `main`, supporting **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano**, and **Muse Glimmer 1.5**) engineered to maximize **single- and multi-agent local LLM throughput on a single NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)** with **strictly lossless serving (`--kv int8`, 0% PCIe spill)** and **stock hardware settings** (no GPU overclocking, no clock locking, no power-limit changes).

---

## Headline Results (RTX 5090 32 GB, Stock Clocks, `--kv int8`)

Measured on `Qwen4-35B-A3B` in Docker (0% PCIe spill, 0% LoRA runtime overhead).

### Engine: `Strata` vs `Basalt v0.7.2` (Upstream) vs This Fork (`RTX 5090`)

| Metric | `Strata 0.1.78` (original) | `Basalt v0.7.2` (upstream) | **This Fork (`RTX 5090`)** | Gain |
|---|---:|---:|---:|---:|
| **Context / agent (`--kv int8`)** | `24K` (static KV) | `1M` (elastic KV) | **`512K–1M`** (elastic KV) | **21×–42× vs Strata** |
| **32K Prefill (`NIAH`)** | `11.8K tok/s` | `18.4K tok/s` | **`28.8K tok/s`** (`NVFP4`) | **+144% vs Strata · +57% vs Basalt** |
| **Prefix Reuse TTFT (8×8.8K)** | `1.11s` | `0.33s` | **`0.33s`** *(min `0.10s`)* | **3.4× faster vs Strata** |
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

## Fork-Specific Optimizations (on top of Upstream `main`)

Upstream `jesdga95/basalt` now includes native multi-slot parallel MTP (`MtpDrafter::draft_slots`), `DraftCost` adaptive draft pruning, and bucketed batch CUDA graph pre-capture. This fork preserves the following RTX 5090 additions on top of upstream:

### 1. Optional Speculative Concurrency Cutoff (`BASALT_SPEC_MAX_SLOTS`)
- **File**: `src/program/serve/batch_round.cpp`
- **Behavior**: Leaves upstream's `DraftCost` active by default, and allows setting `BASALT_SPEC_MAX_SLOTS=N` (e.g., `4`) to hard-cap speculative drafting above `N` concurrent slots.

### 2. Native `MXFP4` (`type=39`) & Exact `Q8_0` MTP Expert Loader (`BASALT_MTP_EXPERTS_PATH`)
- **Files**: `src/models/qwen4exp/decode/mtp/load.cpp`, `forward.cpp`, `slots.cpp`
- **Behavior**: Auto-detects `MXFP4` (`408 MiB`, 4.25 bpw) or exact `Q8_0` (`816 MiB`) MTP expert blobs for both single-slot and multi-slot (`draft_slots`) paths, cutting MTP VRAM footprint in **half (`-408 MiB`)** with zero quality loss.

### 3. Load-Time Dense LoRA Merge with 0% Inference Overhead (`BASALT_PI_LORA_DIR`)
- **Files**: `src/models/qwen4exp/decode/native_dense.cpp`, `src/kernels/cuda/iq_kernels_launch.cuh`
- **Behavior**: Merges dense `q_proj`/`v_proj` LoRA adapters (e.g., `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`) directly into `BF16`, `Q5_K`, or `Q8_0` weights as `Q8_0` at model load time (**0% runtime overhead**, `+6.3 MiB` VRAM), with an unrolled `Q8_0` (`n_embd=2048`, `kc=256`) CUDA kernel path and `kA3bShape` fused hyper-connection read in MTP.

### 4. `compressed-tensors` NVFP4 Converter Support
- **Files**: `tools/convert/checkpoint_experts.py`, `tools/convert/convert_sources.py`, `tools/convert/dmtp_attach.py`, `src/models/qwen4exp/decode/dmtp_load.cpp`
- **Behavior**: Adds native conversion support for HuggingFace `compressed-tensors` NVFP4 MoE checkpoints (`weight_packed` + `weight_scale` + `weight_global_scale` with `scale_2 = 1.0 / weight_global_scale`).

---

## Environment Variables

| Variable | Default / Recommended | Effect |
|---|---:|---|
| `BASALT_SPEC_MAX_SLOTS` | unset (`DraftCost`) / `4` | Optional hard cutoff for speculative drafting at high concurrency |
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

## Upstream Supported Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/precision/glm-5-3-flash.md#against-the-bf16-reference) |

---

## Upstream Credits & License

This repository is a performance fork of **[Basalt](https://github.com/jesdga95/basalt)** (MIT License) by [`jesdga95`](https://github.com/jesdga95) and contributors. Upstream builds on [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [LICENSE](LICENSE).
