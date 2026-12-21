# Basalt RTX 5090 (`sm_120`)

> **Idioma:** [English](README.md) | **Español**

Fork personalizado de [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (sincronizado con upstream `main` @ `962e8b4b9`, compatible con **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** y **Muse Glimmer 1.5**) optimizado para maximizar el rendimiento **single- y multi-agente en local sobre una sola NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)**, manteniendo **calidad 100% sin pérdidas (`--kv int8`, 0% spill a PCIe)** y **configuración de hardware de fábrica** (sin overclock de GPU, sin bloqueo de relojes ni cambios de power limit).

---

## Resultados Principales (RTX 5090 32 GB, Stock Clocks, `--kv int8`)

Medido con `Qwen4-35B-A3B-NVFP4.basalt` en Docker (`dflash2`, `ctx=524288`, `max-running=24`, `0%` spill a PCIe, `8.8 GiB` VRAM libre).

| Métrica | `Strata 0.1.78` | Fork anterior `v0.7.2` | **Fork actual (con upstream `962e8b4b9`)** | Mejora vs `v0.7.2` |
|---|---:|---:|---:|---:|
| **Contexto / agente (`--kv int8`)** | `24K` (KV estática) | `512K–1M` (KV elástica) | **`512K–1M`** (KV elástica) | — |
| **Prefill 32K (`NIAH`)** | `11.8K tok/s` | `28.8K tok/s` | **`37.8K tok/s`** *(motor `39.6K`)* | **+31.2%** |
| **`SINGLE_CODE` (512 tok)** | — | `701.6 tok/s` | **`769.1 tok/s`** (`0.67s`) | **+9.6%** |
| **`CONC_1`** | — | `607.0 tok/s` | **`650.4 tok/s`** | **+7.1%** |
| **`CONC_4`** | — | `894.0 tok/s` | **`1,432.2 tok/s`** (`358.1/ag`) | **+60.2%** |
| **`CONC_8`** | — | `1,066.0 tok/s` | **`2,014.8 tok/s`** (`251.8/ag`) | **+89.0%** |
| **`CONC_16`** | — | `1,580.0 tok/s` | **`2,770.3 tok/s`** (`173.1/ag`) | **+75.3%** |
| **`CONC_24`** | — | `1,808.0 tok/s` | **`3,223.1 tok/s`** (`134.3/ag`) | **+78.3%** |
| **VRAM drafter MTP** | — | `408 MiB` (`MXFP4`) | **`408 MiB`** (`MXFP4`, `-50%` vs `Q8_0`) | — |

> **Nota sobre `BASALT_SPEC_MAX_SLOTS`**: El nuevo DFlash 2 batcheado + `DraftCost` de upstream mantiene `55–66%` de aceptación (`dl=2.4–2.9`) incluso con 24 agentes simultáneos, superando en **`+43%` a `+55%`** al antiguo corte `BASALT_SPEC_MAX_SLOTS=4` en `8–24` agentes. Mantén `BASALT_SPEC_MAX_SLOTS` sin definir para usar `DraftCost` por defecto.

---

## Mejoras Propias del Fork (sobre Upstream `main`)

1. **Soporte nativo `MXFP4` (`type=39`) y `Q8_0` para expertos MTP (`BASALT_MTP_EXPERTS_PATH`)** — `src/models/qwen4exp/decode/mtp/{load,forward,slots}.cpp`: autodetecta blobs `MXFP4` (`408 MiB`, `-50%` VRAM) o `Q8_0` (`816 MiB`) tanto en modo mono-slot como multi-slot (`draft_slots`).
2. **Fusión de LoRA denso en tiempo de carga con 0% overhead (`BASALT_PI_LORA_DIR`)** — `src/models/qwen4exp/decode/native_dense.cpp`, `src/kernels/cuda/iq_kernels_launch.cuh`: fusiona adaptadores densos `q_proj`/`v_proj` directamente en `BF16`/`Q5_K`/`Q8_0` como `Q8_0` al cargar, incluyendo kernel `Q8_0` desenrollado (`n_embd=2048`, `kc=256`) y `kA3bShape` en el read hiper-conectado fusionado de MTP.
3. **Soporte `compressed-tensors` NVFP4 en el conversor** — `tools/convert/{checkpoint_experts,convert_sources,dmtp_attach}.py`, `src/models/qwen4exp/decode/dmtp_load.cpp`: convierte checkpoints HuggingFace `compressed-tensors` NVFP4 (`weight_packed` + `weight_scale` + `weight_global_scale` con `scale_2 = 1 / weight_global_scale`).
4. **Tope opcional de concurrencia especulativa (`BASALT_SPEC_MAX_SLOTS`)** — `src/program/serve/batch_round.cpp`: desactivado por defecto (usa `DraftCost` de upstream), disponible como override opcional por variable de entorno.

---

## Variables de Entorno

| Variable | Por defecto / Recomendado | Efecto |
|---|---:|---|
| `BASALT_PI_LORA_DIR` | sin definir / `/pi-lora` | Fusión de LoRA denso al cargar (`0%` overhead en runtime) |
| `BASALT_MTP_EXPERTS_PATH` | sin definir / `*.bin` | Expertos MTP en `MXFP4` (`408 MiB`, `-50%` VRAM) o `Q8_0` |
| `BASALT_SPEC_MAX_SLOTS` | sin definir (`DraftCost`) | Corte manual opcional de especulación por número de slots |
| `BASALT_PROMOTE_DENSE_Q8` | `0` | Mantener en `0` (promover todas las `Q5_K` cuesta `-3%`) |

---

## Inicio Rápido (Docker — RTX 5090 `sm_120`)

### 1. Convertir un checkpoint NVFP4 + adjuntar DFlash 2
```bash
python3 tools/convert/convert.py \
  --checkpoint ./ThinkingCap-Qwen4-35B-A3B-NVFP4 \
  --drafter ./Qwen4-35B-A3B-Dflash2 \
  --out ./models/ThinkingCap-Qwen4-35B-A3B-NVFP4.basalt \
  --dense-q8-0 \
  --no-vision \
  --workers 16 --force
```

### 2. Construir y levantar en Docker
```bash
cp config.example.json config.json
cp docker-compose.example.yml docker-compose.yml
# Coloca tu archivo .basalt dentro de ./models/ y ajusta config.json si es necesario
docker compose up -d --build
```

La API compatible con OpenAI y Anthropic escucha en `http://0.0.0.0:8098/v1`.

Para más notas técnicas, consulta [RTX5090.md](RTX5090.md) y la documentación original en [`docs/`](docs/).

---

## Créditos Upstream y Licencia

Este repositorio es un fork de rendimiento de **[Basalt](https://github.com/jesdga95/basalt)** (Licencia MIT) por [`jesdga95`](https://github.com/jesdga95) y colaboradores. El proyecto original se apoya en [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) y [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). Consulta [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) y [LICENSE](LICENSE).
