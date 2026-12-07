# Canonical Model Variant Install Guide (`qwengine-b70`)

This is the canonical install and configuration reference for every **Qwen4-35B-A3B** checkpoint variant supported on **Intel Arc Pro B70 / Battlemage** (`intel_gpu_bmg_g31`).

By default, all `qwengine-b70` installers target the **regular stock `Qwen4-35B-A3B-NVFP4` model + DFlash2 drafter**. The **NVFP4 Abliterated** and **Block-128 FP8** variants are documented right below using the exact same tooling.

---

## Variant Summary (At a Glance)

All three variants share the same companion **DFlash2 drafter** (`RadixArk/Qwen4-35B-A3B-Dflash2`, `~754 MiB`), the same `19.07 GiB` `mmap`'d PLE n-gram table in host RAM, and the same `~11.5 GiB/GPU` VRAM footprint on dual B70 (`--tp 2`, 8K ctx; `~13.2 GiB/GPU` at 128K ctx).

| Variant | Default? | Hugging Face Repo | Disk Size | Expert Format | Install Flag | Switcher Command | Default PLE Prewarm | Measured Server Speed *(2× B70, DFlash2)* |
|---|:---:|---|---:|---|---|---|---|---:|
| **`stock`** | **Yes (default)** | `RadixArk/Qwen4-35B-A3B-NVFP4` | `~44 GiB` | Native NVFP4 | `--variant stock` *(default)* | `qwengine-b70-use-stock` | `auto` | **`162.9 tok/s`** |
| **`abliterated`** | Optional | `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` | `~43 GiB` | Native NVFP4 | `--variant abliterated` | `qwengine-b70-use-abliterated` | `sync` | **`147.5 tok/s`** |
| **`fp8`** | Optional | `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` *(or any Qwen4-35B-A3B FP8)* | `~57 GiB` | Block-128 FP8 → GPU NVFP4 on load | `--variant fp8` | `qwengine-b70-use-fp8` | `sync` | **`150.4 tok/s`** |
| **`dflash2`** | Included by default | `RadixArk/Qwen4-35B-A3B-Dflash2` | `~0.75 GiB` | FP8 + BF16 | *(pulled automatically unless `--no-dflash`)* | `--dflash <dir\|none>` | — | Shared drafter |

*(Server speeds measured one variant at a time via `qwengine-b70-test-variants` on dual Arc Pro B70, `TP=2`, `ctx=8192`, `QWENGINE_PREWARM_PLE=sync`, prompt `"tell me about the Intel Battlemage architecture as you know it"`, `--max-tokens 1024 --seed 42 --no-thinking`.)*

---

## Prerequisites (Once Per Machine)

Verify your Intel B70 GPUs, Level Zero V2 runtime, Intel oneAPI (`icpx`, `oneMKL`), `ocloc`, CMake ≥ 3.28, and Ninja before installing:

```bash
bash scripts/install.sh --check
```

- If `ocloc` is in a custom prefix, set `OCLOC_ROOT=/path/to/ocloc` (or pass `--jit` to build portable SYCL JIT instead of `intel_gpu_bmg_g31` AOT).
- **Offline safety:** Building (`cmake` + `ninja`) never accesses the network. Installing (`scripts/install.sh`) checks local checkpoint completeness first (`scripts/download_model.py --check-local`) and makes **zero network calls** (no `pip`/`uv`, no Hugging Face API) whenever the requested checkpoints are already complete on disk.

---

## 1. Default Install: Regular Stock `Qwen4-35B-A3B-NVFP4` + DFlash2

This is the default, recommended install path for `qwengine-b70`.

### Fresh Turnkey Install (Build + Pull + Configure)
```bash
# Default: builds build-bmg/ (intel_gpu_bmg_g31 AOT), pulls stock NVFP4 + DFlash2
# into ~/models/qwengine/, installs CLI commands into ~/.local/bin, and writes
# ~/.config/qwengine-b70/env pointing at stock.
bash get.sh
```

Common options you can append to `bash get.sh` (or `bash scripts/install.sh`):
```bash
bash get.sh --host 0.0.0.0 --port 8002 --ctx 131072 --start   # LAN bind, 128K ctx, start immediately
bash get.sh --test                                            # also run the 6-suite GPU ctest suite
bash get.sh --no-dflash                                       # skip DFlash2 (use built-in MTP instead)
bash get.sh --models-dir /data/qwengine-models                # custom checkpoint directory
```

### Pull Only / Switch Later / Verify
```bash
# Pull stock + DFlash2 only (skips automatically if already complete locally)
./scripts/download_model.py --variant stock

# Switch an existing install back to stock (preserves HOST/PORT/CTX)
qwengine-b70-use-stock --restart

# End-to-end smoke & throughput check
qwengine-b70-test-variants --variant stock --show-output
```

---

## 2. NVFP4 Abliterated v2 (`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`) + DFlash2

Native NVFP4 abliterated checkpoint. Because its `19.07 GiB` PLE n-gram table lives in a single dedicated shard (`model-fp8-mtp-ple.safetensors`), `qwengine-b70-use-abliterated` defaults `QWENGINE_PREWARM_PLE=sync` so the table is read sequentially into RAM before the first request instead of taking random 4 KB page faults.

### Fresh Turnkey Install
```bash
bash get.sh --variant abliterated
```

### Add Alongside Stock (No Rebuild)
```bash
# Pull abliterated v2 (+ DFlash2 if not already present)
./scripts/download_model.py --variant abliterated

# Switch active config (preserves HOST/PORT/CTX) and restart
qwengine-b70-use-abliterated --restart

# Verify end-to-end
qwengine-b70-test-variants --variant abliterated --show-output
```

---

## 3. Block-128 FP8 (`Qwen4-35B-A3B-FP8-Abliterated` / Official `Qwen4-35B-A3B-FP8`) + DFlash2

`qwengine-b70` natively loads standard Hugging Face **block-128 FP8 (`F8_E4M3` + `weight_scale_inv`)** Qwen4-35B-A3B checkpoints (`src/model/weights.cpp`) by quantizing the 40 layers' routed experts on GPU to NVFP4 during startup (`~12 s` warm load on dual B70, `~47 s` cold disk load). It runs on **both TP1 (`~20.5 GiB`) and TP2 (`~11.5 GiB/GPU`)** and plugs directly into the unmodified `qwen4-35b-a3b-dflash2` drafter (`2.15 tok/round` measured on prose, `150.4 tok/s` server end-to-end).

### Fresh Turnkey Install (Default FP8 Preset: `slugger2333/Qwen4-35B-A3B-FP8-Abliterated`)
```bash
bash get.sh --variant fp8
```

### Add Alongside Stock / Use an Already-Downloaded FP8 Checkpoint (No Rebuild)
`qwengine-b70-use-fp8` automatically checks both `$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated` and `~/models/models/Qwen4-35B-A3B-FP8-Abliterated` (the default `hf-pull` destination), so you do not need to move or copy a `57 GiB` folder:

```bash
# Optional: pull via manifest (skipped automatically if already complete locally)
./scripts/download_model.py --variant fp8

# Switch active config to the detected FP8 checkpoint (sets QWENGINE_PREWARM_PLE=sync) and restart
qwengine-b70-use-fp8 --restart

# Or point at ANY other block-128 Qwen4-35B-A3B FP8 checkpoint (e.g. official Qwen/Qwen4-35B-A3B-FP8)
qwengine-b70-use-fp8 \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --model-id qwen4-35b-a3b-fp8 \
  --restart

# Verify end-to-end
qwengine-b70-test-variants --variant fp8 --show-output
```

---

## 4. Installing Multiple Variants Together

```bash
# Stock + NVFP4 Abliterated + DFlash2
bash get.sh --variant both

# Stock + NVFP4 Abliterated + FP8 Abliterated + DFlash2
bash get.sh --variant all

# Compare installed variants side-by-side (one server at a time, post-load PLE prewarm)
qwengine-b70-test-variants --variant both          # stock + abliterated
qwengine-b70-test-variants --variant all           # stock + abliterated + fp8
```

---

## 5. Offline Install & Fast In-Place Updates (No Rebuild, No Network)

Use [`scripts/quick-install.sh`](../scripts/quick-install.sh) (`qwengine-b70-quick-install`) whenever `build-bmg/` is already built and you want to apply script/binary updates or set up a machine **completely offline**:

### Fast In-Place Update (Preserves Active Variant & Config)
```bash
# Verifies build-bmg/ exists, refreshes ~/.local/bin symlinks, keeps ~/.config/qwengine-b70/env untouched
bash scripts/quick-install.sh
# or from anywhere, restarting the service onto the updated build immediately:
qwengine-b70-quick-install --restart

# Optional: run the 6-suite GPU ctest against the existing build before restarting
qwengine-b70-quick-install --test --restart
```

### Offline Fresh Install or Reconfiguration (Skip Build + Strict Offline)
```bash
# Configure a specific variant offline from existing build-bmg/ + local models
bash scripts/quick-install.sh --variant stock --restart
bash scripts/quick-install.sh --variant abliterated --restart
bash scripts/quick-install.sh --variant fp8 --restart

# Equivalent direct install.sh invocation (fails cleanly if any required shard is missing)
bash scripts/install.sh --skip-build --offline --variant stock

# Offline local shard completeness audit across all manifest variants (pure Python stdlib)
python3 scripts/download_model.py --check-local --variant all

# Refresh ~/.local/bin symlinks only (no config changes)
bash setup.sh --install-cmd
```

To force an online re-verification against Hugging Face even when local checkpoints look complete, pass `--force-download` to `scripts/install.sh` (or `--force` to `scripts/download_model.py`).

---

## Related Docs

- [MODELS_AND_CONFIG.md](MODELS_AND_CONFIG.md) — `hf-pull` usage, variant switching flags, and full `~/.config/qwengine-b70/env` directive reference
- [B70_GUIDE.md](B70_GUIDE.md) — dual/single B70 tuning, KV/context VRAM table, rebuilding, and verified benchmarks
- [results/](results/) — raw measurement logs and optimization reports (`01`–`10`)
