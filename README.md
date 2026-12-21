# Basalt RTX 5090 (`sm_120`)

> **Language:** **English** | [Español](README.es.md)

A custom fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (synced with upstream `main` @ `962e8b4b9`, supporting **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano**, and **Muse Glimmer 1.5**) engineered to maximize **single- and multi-agent local LLM throughput on a single NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)** with **strictly lossless serving (`--kv int8`, 0% PCIe spill)** and **stock hardware settings** (no GPU overclocking, no clock locking, no power-limit changes).

---

## Headline Results (RTX 5090 32 GB, Stock Clocks, `--kv int8`)

Side-by-side A/B measured on `Qwen4-35B-A3B-NVFP4.basalt` in Docker (`dflash2`, `ctx=524288`, `max-running=24`, `10240/10240` resident experts, `0%` PCIe spill).

| Metric | Previous `v0.7.2` Fork | Upstream `962e8b4b9` | **Current RTX 5090 Fork** | vs Upstream | vs `v0.7.2` |
|---|---:|---:|---:|---:|---:|
| **Context / agent (`--kv int8`)** | `512K–1M` | `512K–1M` | **`512K–1M`** | — | — |
| **32K Prefill (`NIAH`)** | `28.8K tok/s` | `37.2K tok/s` | **`37.6K tok/s`** (`0.83s`) | **+0.9%** | **+30.4%** |
| **`SINGLE_CODE` (512 tok)** | `701.6 tok/s` | `767.7 tok/s` | **`765.9 tok/s`** (`0.67s`) | `-0.2%` | **+9.2%** |
| **`CONC_1`** | `607.0 tok/s` | `656.8 tok/s` | **`649.9 tok/s`** | `-1.0%` | **+7.1%** |
| **`CONC_4`** | `894.0 tok/s` | `1,431.6 tok/s` | **`1,437.1 tok/s`** (`359.3/ag`) | **+0.4%** | **+60.7%** |
| **`CONC_8`** | `1,066.0 tok/s` | `2,000.8 tok/s` | **`2,028.6 tok/s`** *(up to `2,047.5`)* | **+1.4%** | **+90.3%** |
| **`CONC_16`** | `1,580.0 tok/s` | `2,816.4 tok/s` | **`2,876.0 tok/s`** *(up to `2,883.9`)* | **+2.1%** | **+82.0%** |
| **`CONC_24`** | `1,808.0 tok/s` | `3,168.2 tok/s` | **`3,324.7 tok/s`** *(up to `3,357.2`)* | **+4.9%** | **+83.9%** |
| **MTP Drafter VRAM** | `408 MiB` (`MXFP4`) | `816 MiB` (`Q8_0`) | **`408 MiB`** (`MXFP4`, `-50%`) | **-50% VRAM** | — |

> **Note on `BASALT_SPEC_MAX_SLOTS`**: Upstream's new batched DFlash 2 + `DraftCost` achieves `55–66%` acceptance (`dl=2.4–2.9`) even at 24 concurrent slots, outperforming a `BASALT_SPEC_MAX_SLOTS=4` cutoff by **`+43%` to `+55%`** at `8–24` agents. Leave `BASALT_SPEC_MAX_SLOTS` unset to use `DraftCost` by default.

---

## Fork-Specific Additions (on top of Upstream `main`)

1. **Discrete Blackwell (`sm_120`) NVFP4 MoE TMA Kernel Tuning (`BASALT_MOE_TMA_OPT`)** — `src/kernels/cuda/moe_tile.cu`: raises producer warps (`PW=4`) on `GateUpMid`/`GateUp` and uses 3-stage hardware TMA `bulk_g2s` (`DownTma4S3` below 512 pairs) + 16-entry TMA tiles (`DownTma4W16` at `>= 512` pairs) for `down_tile` on discrete Blackwell GPUs.
2. **DFlash 2 Multi-Agent Lossless Pipeline Optimizations** — `src/models/qwen4exp/decode/{dflash2,dflash2_load}.cpp`, `src/kernels/cuda/window_gemm.cu`, `src/program/serve/batch_round.cpp`: GPU kept-row compaction in `commit_window()` (`wg::pack_indexed`), full greedy `BatchGraph` capture (+ 64-entry cache), causal `B=5` cap at `>= 20` concurrent slots (`BASALT_DF2_BLK24`), and async `draft_batch()` launched before IPC emission.
3. **Native `MXFP4` (`type=39`) & Exact `Q8_0` MTP Expert Loader (`BASALT_MTP_EXPERTS_PATH`)** — `src/models/qwen4exp/decode/mtp/{load,forward,slots}.cpp`: auto-detects `MXFP4` (`408 MiB`, `-50%` VRAM) or `Q8_0` (`816 MiB`) MTP expert blobs for both single-slot and multi-slot (`draft_slots`) paths.
4. **Load-Time Dense LoRA Merge with 0% Inference Overhead (`BASALT_PI_LORA_DIR`)** — `src/models/qwen4exp/decode/native_dense.cpp`, `src/kernels/cuda/iq_kernels_launch.cuh`: merges dense `q_proj`/`v_proj` LoRA adapters directly into `BF16`/`Q5_K`/`Q8_0` weights as `Q8_0` at load time, with an unrolled `Q8_0` (`n_embd=2048`, `kc=256`) CUDA path and `kA3bShape` fused hyper-connection read in MTP.
5. **`compressed-tensors` NVFP4 Converter Support** — `tools/convert/{checkpoint_experts,convert_sources,dmtp_attach}.py`, `src/models/qwen4exp/decode/dmtp_load.cpp`: converts HuggingFace `compressed-tensors` NVFP4 MoE checkpoints (`weight_packed` + `weight_scale` + `weight_global_scale` with `scale_2 = 1 / weight_global_scale`).
6. **Optional Speculative Concurrency Cap (`BASALT_SPEC_MAX_SLOTS`)** — `src/program/serve/batch_round.cpp`: disabled by default (uses upstream `DraftCost`), available as an optional env override.

---

## Environment Variables

| Variable | Default / Recommended | Effect |
|---|---:|---|
| `BASALT_MOE_TMA_OPT` | `1` (enabled) | Blackwell NVFP4 MoE TMA tuning (`PW=4`, `DownTma4S3` / `DownTma4W16`) |
| `BASALT_DFLASH2_COMPACT_COMMIT` | `1` (enabled) | Compact only kept tap rows in DFlash 2 `commit_window()` |
| `BASALT_DF2_BLK24` | `5` (causal `>=20` slots) | Causal DFlash 2 block cap at `>=20` concurrent agents (`8` disables) |
| `BASALT_PI_LORA_DIR` | unset / `/pi-lora` | Load-time dense LoRA merge (`0%` runtime overhead) |
| `BASALT_MTP_EXPERTS_PATH` | unset / `*.bin` | `MXFP4` (`408 MiB`, `-50%` VRAM) or `Q8_0` MTP experts |
| `BASALT_SPEC_MAX_SLOTS` | unset (`DraftCost`) | Optional hard cutoff for speculative drafting concurrency |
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
