# qwengine (Intel Arc Pro B70 Edition)

A C++20 / SYCL (Level Zero V2) inference engine for **Qwen4-35B-A3B-NVFP4** + **DFlash2**, tuned for single and dual (`--tp 2`) **Intel Arc Pro B70** (`intel_gpu_bmg_g31`, 32 GB GDDR6) GPUs and system RAM.

This is the **Intel Arc Pro B70 / Battlemage** port of [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (originally written for NVIDIA Blackwell / CUDA), ported to native Intel SYCL + Level Zero V2 (`intel-b70-opt`). Portable Intel Xe `SG16` + XMX DPAS optimizations are shared with the `intel-xpu` branch (staged for Intel Data Center GPU Max 1100 `intel_gpu_pvc`), while BMG-only PCIe P2P, workgroup schedules, and Level Zero dispatch defaults stay isolated here.

> **Guides:**
> - [docs/INSTALL_VARIANTS.md](docs/INSTALL_VARIANTS.md) — **canonical install guide per model variant** (default stock NVFP4, NVFP4 abliterated, FP8/FP8-abliterated, and offline quick-install)
> - [docs/MODELS_AND_CONFIG.md](docs/MODELS_AND_CONFIG.md) — pulling models with `hf-pull`, switching Qwen4 variants, and all config directives (`~/.config/qwengine-b70/env`)
> - [docs/B70_GUIDE.md](docs/B70_GUIDE.md) — tuning, context/VRAM sizing, benchmarks, and build details
> - [docs/results/](docs/results/) — optimization reports and raw measurement logs (`01`–`12`)
> - [config/qwengine-b70.env.example](config/qwengine-b70.env.example) — annotated configuration template

---

## Highlights

- **Direct Hugging Face safetensors loading (NVFP4 & block-128 FP8)**: Zero offline repack step; supports `RadixArk` / `Integral-Inference` / `satellitedown` NVFP4 checkpoints as well as block-128 FP8-E4M3 Qwen4 checkpoints (quantized FP8→NVFP4 on GPU at load). Keeps all 40 layers of NVFP4 routed experts, FP8-row dense weights, and optional 5-layer **DFlash2** drafter in VRAM (`~11.5 GiB/GPU` on dual B70 at 8K ctx, `~13.2 GiB/GPU` at 128K ctx), while `mmap`-ing the `19.07 GiB` FP8-E4M3 PLE n-gram table directly from host RAM via Level Zero external pointer import.
- **Intel Xe2 `SG16` + XMX DPAS kernels**:
  - Single-launch register-direct fused `gr_norm_down` (`T <= 3`), per-shape tuned `SG16` Split-K GEMV (`T <= 3`), and fused XMX DPAS `GrMix` epilogue (`T >= 3`) on `8×16×16` BF16→FP32 `joint_matrix`.
  - Fused `router + 32-bit moe_route_decode`, balanced `moe_up_shared_decode` + inline `moe_down_shared` (eliminating `160` aux-stream barriers/step), zero-SLM batch-2 `M=1`, and `c16_e1` O(1)-dedup `M=2..8` NVFP4 MoE decode kernels (`moe_sycl.cpp`).
  - Single-workgroup (`1024`-thread) head-fused GDN `gating + recurrence + out_norm` for decode (`T=1`) and verify (`T=1..16`, 2 total barriers, barrier-free token loop).
- **Dual-B70 Tensor Parallelism (`--tp 2 --devices 0,1`) over PCIe P2P**: Single-process, zero-MPI/zero-oneCCL P2P communicator using **PCIe posted-write Push-then-Signal** (`kArWg=1024`, eliminating PCIe non-posted reads across all 80 per-step all-reduces) with deterministic fixed-order `rank0 + rank1` summation. TP2 matches TP1 within kernel tolerance (MoE prefill relative error ~`2.9e-3` in `ctest`; P2P all-reduce `max_err` ~`2.4e-7`), not bit-identical.
- **Smart B70 SYCL graph policy**: Automatically uses fast Level Zero V2 eager dispatch on `--tp 1` (`+5–8%` faster) and dual-GPU SYCL command graphs on `--tp 2`, with `QW_SYCL_GRAPH=0|1` override.
- **Long context on dual B70**: Fits **128K–256K** comfortably in `~13–14 GiB/GPU` (`k8v8`), and up to full **1M native context** (`--ctx 1048576`) in `~18.3 GiB/GPU` (`k8v8`) or `~23.1 GiB/GPU` (`bf16`).
- **Offline-safe installers & variant switchers**: Includes `hf-pull` (generic HF downloader), variant switchers (`qwengine-b70-use-stock`, `qwengine-b70-use-abliterated`, `qwengine-b70-use-fp8`), `qwengine-b70-quick-install` (zero-rebuild, zero-network in-place updates), and `~/.config/qwengine-b70/env` configuration with zero hardcoded user paths.
- **Native Qwen4 Vision Transformer (`model.visual.*`)**: Automatically loads the 27-layer BF16 vision encoder (`333` tensors, `851.8 MiB` VRAM on Rank 0) when present in the checkpoint (stock NVFP4, NVFP4 abliterated, and FP8 abliterated), with CPU image decoding/bicubic preprocessing (`stb_image`), SYCL ViT kernels (`~135–170 ms` for a `512×512` image -> `256` visual tokens on B70), exact interleaved `[11, 11, 10]` 3D M-RoPE, image content-hash prefix-cache safety, CLI `--image PATH|URL`, and OpenAI `/v1/chat/completions` `image_url` (`data:` base64 or `file://`/local path). Pass `--no-vision` to skip loading the vision tower.
- **OpenAI-compatible HTTP server (`qwengine-serve`)**: Streaming `/v1/chat/completions` (text + `image_url`), `/v1/models`, `/health`, reasoning effort (`xhigh`/`high`/`low`/`off`), thinking-budget control, XML tool-call parsing, and multi-turn prefix snapshots.

---

## Measured Performance (2× Intel Arc Pro B70, PCIe P2P)

Measured on `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`--kv k8v8`, `--dense fp8`, `--ctx 8192`, `--prefill-chunk 4096`, **zero environment variables**):

### `qwengine-bench` (`pp512 + tg128`, 3 reps, `3043ed1`)
| Config | Prefill tok/s | Decode tok/s | Draft a/r | VRAM / GPU |
|---|---:|---:|---:|---:|
| **1× B70 (`--tp 1 --spec none`)** | `1,144.6 ± 152.3` | **`128.69 ± 0.10`** | — | `20.47 GiB` |
| **2× B70 (`--tp 2 --spec none`)** | `1,890.1 ± 0.7` | **`154.30 ± 0.01`** | — | `10.88 GiB` |
| **2× B70 (`--tp 2 --spec dflash`)** | `1,872.1 ± 6.3` | **`160.91 ± 0.14`** | `1.19` | `11.49 GiB` |

*(On realistic 1,200-token code and JSON generation in [docs/results/05_dflash2_structured.md](docs/results/05_dflash2_structured.md), TP2 DFlash2 measured **`314.7–335.9 tok/s`** at **`4.98–5.31 tokens/round`** — `2.34×–2.50×` faster than `--spec none` — and `196.4 tok/s` / `3.20 tok/round` on structured Markdown. On the Intel Battlemage server prompt, TP2 DFlash2 measured `162.9 tok/s` on stock NVFP4, `150.4 tok/s` on FP8-abliterated, and `147.5 tok/s` on NVFP4-abliterated.)*

### `qwengine-profile` (Steady-State Step Latency, `3043ed1`)
| Mode | Step Latency | Throughput |
|---|---:|---:|
| **1× B70 `T=1` decode (`--no-mtp`)** | `7.73 ms` | **`129.34 tok/s`** |
| **1× B70 `T=8` verify + DFlash2** | `16.76 ms` | **`59.68 steps/s`** |
| **2× B70 `T=1` decode (`--no-mtp`)** | `6.45 ms` | **`155.06 tok/s`** |
| **2× B70 `T=1` + DFlash2** | `7.78 ms` | **`128.59 steps/s`** |
| **2× B70 `T=8` verify + DFlash2** | `13.07 ms` | **`76.51 steps/s`** |

Greedy outputs are bit-exact across speculative modes within the same tensor-parallel setting (`TP1` `--spec none`/`mtp`/`dflash` and `QW_SYCL_GRAPH=1`; `TP2` `--spec none`/`dflash` and `QW_SYCL_GRAPH=1`; 48/48 tokens). `TP1` and `TP2` token streams are not identical (see [docs/results/04_reference_numerics.md](docs/results/04_reference_numerics.md) for per-layer divergence analysis). See [docs/results/](docs/results/) for full logs.

---

## Quick Start (One-Command B70 Bring-Up)

### Turnkey Install (Default: Stock `Qwen4-35B-A3B-NVFP4` + DFlash2)
```bash
# Check Intel GPUs, Level Zero V2, oneAPI, ocloc, and model readiness first
bash scripts/install.sh --check

# Full bring-up (defaults to stock Qwen4-35B-A3B-NVFP4 + DFlash2):
# builds build-bmg/ (intel_gpu_bmg_g31 AOT), pulls missing checkpoints only
# (offline-safe if already present), installs CLI commands in ~/.local/bin,
# and writes ~/.config/qwengine-b70/env
bash get.sh
```

Other variants & offline / no-rebuild options (see [docs/INSTALL_VARIANTS.md](docs/INSTALL_VARIANTS.md) for the canonical per-variant guide):
```bash
bash get.sh --variant abliterated          # pull & configure NVFP4 abliterated v2 + DFlash2
bash get.sh --variant fp8                  # pull & configure block-128 FP8 abliterated + DFlash2
bash get.sh --variant both                 # pull stock + NVFP4 abliterated + DFlash2
bash get.sh --variant all                  # pull stock + NVFP4 abliterated + FP8 + DFlash2
bash get.sh --skip-build --offline         # offline install using existing build-bmg/ and local models
bash scripts/quick-install.sh --restart    # fast offline in-place update (no rebuild, keeps config)
bash get.sh --build-only                   # build & install CLI commands without downloading models
bash get.sh --jit                          # build portable SYCL JIT if ocloc is not installed
bash get.sh --host 0.0.0.0 --ctx 262144    # pre-save LAN bind & 256K context in ~/.config/qwengine-b70/env
bash setup.sh                              # interactive menu (preflight, build, test, serve, bench)
```

### Start, Inspect, and Switch Variants
```bash
# Start, inspect, and stop the server
qwengine-b70 start    # background systemd user service (or nohup fallback)
qwengine-b70 status   # health, active model ID, and Level Zero GPU list
qwengine-b70 logs -f  # follow server logs
qwengine-b70 stop     # stop and release VRAM

# Switch between downloaded Qwen4 variants (preserves HOST/PORT/CTX)
qwengine-b70-use-stock --restart
qwengine-b70-use-abliterated --restart
qwengine-b70-use-fp8 --restart

# Fast offline update using an existing build-bmg/ (preserves active config)
qwengine-b70-quick-install --restart

# Smoke-test & compare installed variants (prewarms PLE, checks RAM residency, reports tok/s)
qwengine-b70-test-variants --variant all --show-output

# Pull any additional Hugging Face model, dataset, or file
hf-pull <owner/repo> [--qwengine] [--list] [--dry-run]
```

Or run directly in the foreground:
```bash
qwengine-b70 serve    # foreground OpenAI server on http://127.0.0.1:8002/v1
```

### Direct CLI & Benchmarks
When invoking binaries in `./build-bmg/apps/` directly, source Intel oneAPI first (`source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" --force`):

```bash
export QWENGINE_MODELS_ROOT="${QWENGINE_MODELS_ROOT:-$HOME/models/qwengine}"
export QWENGINE_MODEL_DIR="${QWENGINE_MODEL_DIR:-$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-nvfp4}"
export QWENGINE_DFLASH_DIR="${QWENGINE_DFLASH_DIR:-$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-dflash2}"

# One-shot CLI
./build-bmg/apps/qwengine \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --ctx 131072 --stats \
  --prompt "Explain how Gated DeltaNet differs from softmax attention."

# End-to-end benchmark (run from repo root so README.md is used as prompt corpus)
bash setup.sh --bench
```

---

## Building from Source (`intel_gpu_bmg_g31` AOT)

Requires Linux x86_64, Intel oneAPI (`icpx`, `oneMKL` SYCL BLAS, Level Zero V2 runtime), `ocloc`, CMake ≥ 3.28, and Ninja:

```bash
bash setup.sh --build
bash setup.sh --test
```

If Intel oneAPI or `ocloc` are installed in non-default locations, set `ONEAPI_ROOT` / `ONEAPI_SETVARS` / `OCLOC_ROOT`:

```bash
ONEAPI_ROOT=/opt/intel/oneapi OCLOC_ROOT=/path/to/ocloc bash setup.sh --build
```

Or manually via CMake presets (`intel-bmg-g31` for AOT, or `intel-sycl-jit` if `ocloc` is unavailable):

```bash
source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" --force >/dev/null 2>&1 || true
cmake --preset intel-bmg-g31
cmake --build --preset intel-bmg-g31 -j "$(nproc)"
ctest --preset intel-bmg-g31
```

---

## Requirements & Context Sizing

- **GPUs:** 1× or 2× Intel Arc Pro B70 (`bmg_g31`, 32 GB GDDR6, Level Zero V2; PCIe P2P supported).
- **System RAM:** ≥ 32 GB (64 GB+ recommended so the `19.07 GiB` `mmap`'d PLE table stays hot in page cache, plus `~0.7 GiB` per `--snapshots` slot at 128K ctx).
- **Recommended context on dual B70:** `--ctx 131072` to `262144` (`~13.2–13.9 GiB/GPU` with `k8v8`). Full 1M context (`--ctx 1048576`) fits in `~18.3 GiB/GPU` (`k8v8`) or `~23.1 GiB/GPU` (`bf16`).

---

## Credits & License

- **Direct parent:** [joeldeteves/qwengine](https://github.com/joeldeteves/qwengine) (Ampere `SM_80`/`SM_86` support and single-process TP2).
- **Upstream Engine:** [satellitedown/qwengine](https://github.com/satellitedown/qwengine)
- **Checkpoints:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated), [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated), [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4)
- **License:** Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
