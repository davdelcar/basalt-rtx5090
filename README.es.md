# Basalt RTX 5090 (`sm_120`)

> **Idioma:** [English](README.md) | **Español**

Fork personalizado de [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`v0.7.2`, commit base `36ce9ad1`) optimizado para maximizar el rendimiento **single- y multi-agente en local sobre una sola NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`)**, manteniendo **calidad 100% sin pérdidas (`--kv int8`, 0% spill a PCIe)** y **configuración de hardware de fábrica** (sin overclock de GPU, sin bloqueo de relojes ni cambios de power limit).

---

## Resultados Principales (RTX 5090 32 GB, Stock Clocks, `--kv int8`)

Todas las pruebas se ejecutaron en Docker (`basalt-rtx5090:v0.7.2`, `0%` spill a PCIe, `0%` overhead de LoRA en inferencia).

### Motor: `Strata` vs `Basalt v0.7.2` (Original) vs Este Fork (`RTX 5090`)

| Métrica | `Strata 0.1.78` (original) | `Basalt v0.7.2` (original) | **Este Fork (`RTX 5090`)** | Mejora |
|---|---:|---:|---:|---:|
| **Contexto / agente (`--kv int8`)** | `24K` (KV estática) | `1M` (KV elástica) | **`512K–1M`** (KV elástica) | **21×–42× vs Strata** |
| **Prefill 32K (`NIAH`)** | `11.8K tok/s` | `18.4K tok/s` | **`28.8K tok/s`** (`NVFP4`) | **+144% vs Strata · +57% vs Basalt** |
| **TTFT reutilización prefijo (8×8.8K)** | `1.11s` | `0.33s` | **`0.33s`** *(mín `0.10s`)* | **3.4× más rápido vs Strata** |
| **Latencia draft MTP (4 agentes)** | — | `8.83 ms` (serie) | **`3.82 ms`** (paralelo zero-sync) | **2.3× más rápido vs Basalt** |
| **Código 1 agente** | — | `575 tok/s` (`IQ3_S`) | **`702 tok/s`** *(pico `842`)* | **+22% vs Basalt** |
| **16 Agentes** | — | `~950 tok/s` (`IQ3_S`) | **`1,516` → `1,580 tok/s`** | **+60% / +66% vs Basalt** |
| **24 Agentes** | — | `~1,020 tok/s` (`IQ3_S`) | **`1,619` → `1,808 tok/s`** | **+59% / +77% vs Basalt** |
| **VRAM drafter MTP** | — | `816 MiB` (`Q8_0`) | **`408 MiB`** (`MXFP4`) | **-50% VRAM vs Basalt** |

### Modelo: `Qwen4-35B-A3B` Original vs `ThinkingCap NVFP4` (Ambos en Este Fork)

| Métrica | `Qwen4-35B-A3B` (`IQ3_S`, base) | `Qwen4-35B-A3B` (`IQ3_S` + `DFlash2` + `Pi-LoRA`) | **`ThinkingCap NVFP4` + `DFlash2` + `Pi-LoRA`** | Mejora vs Base |
|---|---:|---:|---:|---:|
| **Código 1 agente** | `575 tok/s` | `664 tok/s` | **`702 tok/s`** *(pico `842`)* | **+22.1%** |
| **4 Agentes** | `791 tok/s` | `850 tok/s` | **`894 tok/s`** | **+13.0%** |
| **16 Agentes** | `1,472 tok/s` | `1,516 tok/s` | **`1,580 tok/s`** | **+7.3%** |
| **24 Agentes** | `1,580 tok/s` | `1,619 tok/s` | **`1,808 tok/s`** | **+14.4%** |
| **Prefill 32K (`NIAH`)** | `18.3K tok/s` | `18.4K tok/s` | **`28.8K tok/s`** | **+57.4%** |
| **4× Agentes Código E2E** | `4.24s` · `2,541 tok` | `4.26s` · `2,963 tok` | **`3.62s` · `2,323 tok`** | **-15% tiempo · -9% tok** |

> **Presupuesto KV (`--kv int8`, ventana `512K`, compactación a `256K`)**: **4 agentes** a tope de `256K` simultáneos en VRAM (0 swap), **8–10 agentes** en carga mixta típica, y hasta **24 agentes** en tareas cortas — respaldado por `16+ GiB` de `conversation-cache` en RAM.

---

## Optimizaciones Implementadas

1. **Corte adaptativo de especulación (`BASALT_SPEC_MAX_SLOTS`, `src/program/serve/batch_round.cpp`)**: activa speculative decoding en `1..4` slots y lo apaga en `≥5` slots, evitando saturar los 256 expertos en verificación MoE (**`+6%` a `+40%`** en `8–24` agentes).
2. **Skip de `commit_window()` de DFlash 2 en alta concurrencia (`src/models/qwen4exp/serve/qfn_session.cpp`)**: evita proyectar/escribir los anillos del drafter cuando `n > BASALT_SPEC_MAX_SLOTS` avanzando el puntero de forma segura con `forget_before(slot, pos + kept)` (**`+2.5%` a `+5.4%`** en `CONC_8..16`).
3. **MTP paralelo por lote sin syncs intermedios (`BASALT_BATCH_MTP_PAR=1`, `src/models/qwen4exp/decode/mtp/batching.cpp`)**: ejecuta todos los slots activos en un solo forward por paso de draft, encadena `out_ids_ -> tok_` D2D en GPU y hace un único `cudaStreamSynchronize` al final (**`2.3×`** menos latencia de draft).
4. **Soporte nativo `MXFP4` (`type=39`) y `Q8_0` para expertos MTP (`BASALT_MTP_EXPERTS_PATH`, `src/models/qwen4exp/decode/mtp/`)**: autodetecta blobs `MXFP4` (`408 MiB`, `-50%` VRAM) o `Q8_0` (`816 MiB`) sin pérdida de calidad.
5. **Fusión de LoRA denso en tiempo de carga (`BASALT_PI_LORA_DIR`, `src/models/qwen4exp/decode/native_dense.cpp`)**: fusiona adaptadores densos `q_proj`/`v_proj` (ej. `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`, `r=8, alpha=16`) en `BF16`, `Q5_K` o `Q8_0` al cargar el modelo con **0% overhead en inferencia**. Incluye `bf16_as_q8_0` y kernel `Q8_0` desenrollado (`src/kernels/cuda/iq_kernels.cu`).
6. **Pre-captura compacta de grafos CUDA al arrancar (`src/models/qwen4exp/serve/qfn_serve.cpp`)**: pre-captura tamaños clave (`1..16`, paso 8 a 64, paso 16 a 256) en `~0.4 s`, eliminando capturas en frío.
7. **Soporte `compressed-tensors` NVFP4 en el conversor (`tools/convert/checkpoint.py`, `convert.py`, `model_sections.py`)**: convierte checkpoints HuggingFace `compressed-tensors` NVFP4 (`weight_packed` + `weight_scale` + `weight_global_scale` con `scale_2 = 1 / weight_global_scale`) y lee `ple_dim` dinámicamente desde `config.json`.

---

## Comparativa de Drafters (RTX 5090, `--kv int8`)

| Drafter | Código 1 agente | 4 Agentes | 16 Agentes | VRAM | Veredicto |
|---|---:|---:|---:|---:|---|
| **`dflash2` + `skip_df_commit`** | **`664 tok/s`** | **`850 tok/s`** | **`1,516 tok/s`** | **`20.9 GiB`** | **Mejor opción global** |
| **`mtp` (`MXFP4` + Zero-Sync)** | `630 tok/s` | `823 tok/s` | `1,473 tok/s` | `21.1 GiB` | Mejor alternativa |
| **`dmtp` híbrido** | `419 tok/s` | `542 tok/s` | `1,243 tok/s` | `31.7 GiB` | Derrama a PCIe en 32 GB |

---

## Variables de Entorno

| Variable | Recomendado | Efecto |
|---|---:|---|
| `BASALT_SPEC_MAX_SLOTS` | `4` | Corte de especulación (`+6%` a `+40%` en `8–24` agentes) |
| `BASALT_BATCH_MTP_PAR` | `1` | MTP paralelo zero-sync (`2.3×` más rápido en draft) |
| `BASALT_PI_LORA_DIR` | `/pi-lora` | Fusión de LoRA denso al cargar (`0%` overhead en runtime) |
| `BASALT_MTP_EXPERTS_PATH` | `*.bin` | Expertos MTP en `MXFP4` (`408 MiB`, `-50%` VRAM) o `Q8_0` |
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

Este repositorio es un fork de rendimiento de **[Basalt](https://github.com/jesdga95/basalt)** (`v0.7.2`, Licencia MIT) por [`jesdga95`](https://github.com/jesdga95) y colaboradores. El proyecto original se apoya en [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) y [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). Consulta [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) y [LICENSE](LICENSE).
