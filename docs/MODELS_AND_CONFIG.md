# Pulling Models & Configuring `qwengine-b70`

This guide covers:
1. Turnkey, offline-safe, and quick-update installers (see also the canonical per-variant guide: [INSTALL_VARIANTS.md](INSTALL_VARIANTS.md)).
2. Pulling any Hugging Face repository, dataset, or file with [`scripts/hf-pull`](../scripts/hf-pull) (`hf-pull`).
3. Switching `qwengine-b70` between Qwen4 checkpoints (`stock`, `abliterated`, `fp8`) with the variant helper scripts.
4. Managing all paths and server defaults via `~/.config/qwengine-b70/env` instead of hardcoded paths.

---

## 1. Turnkey Bring-Up, Offline Quick-Install, & CLI Links

For a fresh Intel Arc Pro B70 / Battlemage machine, run the one-command bring-up installer (defaults to stock `Qwen4-35B-A3B-NVFP4` + `DFlash2`). It checks local checkpoint completeness **before** bootstrapping Python/HF or touching the network, so installs run offline whenever requested checkpoints are already complete on disk:

```bash
bash scripts/install.sh --check              # read-only preflight check
bash get.sh                                  # full bring-up (default: stock + DFlash2)
# other variants & offline modes:
bash get.sh --variant abliterated            # full bring-up (NVFP4 abliterated v2 + DFlash2)
bash get.sh --variant fp8                    # full bring-up (block-128 FP8 abliterated + DFlash2)
bash get.sh --variant both                   # pull stock + NVFP4 abliterated + DFlash2
bash get.sh --variant all                    # pull stock + NVFP4 abliterated + FP8 + DFlash2
bash get.sh --build-only                     # build + install CLI commands only (no downloads)
bash get.sh --skip-build --offline           # strict offline install from existing build-bmg/ + local models
bash get.sh --force-download                 # force online HF re-verification even if present locally
```

### Offline Quick-Install / In-Place Update (`scripts/quick-install.sh`)
If `build-bmg/` is already built and you want to apply an update **without rebuilding and without network access** (preserving your active `~/.config/qwengine-b70/env`):

```bash
bash scripts/quick-install.sh                # verifies build-bmg/, refreshes ~/.local/bin symlinks, keeps config
qwengine-b70-quick-install --restart         # same, and restarts the server onto the updated binaries
qwengine-b70-quick-install --variant fp8 --restart  # reconfigure offline to fp8 and restart
qwengine-b70-quick-install --test --restart  # run 6-suite GPU ctest against existing build first
```

Or check local checkpoint completeness offline / refresh CLI symlinks only:

```bash
python3 scripts/download_model.py --check-local --variant all  # offline shard audit (pure stdlib)
bash setup.sh --install-cmd                                    # symlinks only
```

This installs into `${QWENGINE_BIN_DIR:-${BIN_DIR:-~/.local/bin}}`:
- `qwengine-b70` → `scripts/qwengine` (server manager)
- `hf-pull` → `scripts/hf-pull` (generic Hugging Face downloader)
- `qwengine-b70-use-stock` → `scripts/use-qwen4-stock.sh`
- `qwengine-b70-use-abliterated` → `scripts/use-qwen4-abliterated.sh`
- `qwengine-b70-use-fp8` → `scripts/use-qwen4-fp8.sh`
- `qwengine-b70-test-variants` → `scripts/test-variants.sh` (end-to-end variant smoke & speed test)
- `qwengine-b70-quick-install` → `scripts/quick-install.sh` (offline skip-build update helper)

Ensure `~/.local/bin` is on your `$PATH`.

---

## 2. Pulling Models from Hugging Face (`hf-pull`)

`hf-pull` works for **any** Hugging Face model, dataset, space, or single file. It automatically locates a local Python environment with `huggingface_hub` installed (preferring `$HF_PULL_PYTHON`, active virtualenvs, or venvs under `$HOME`), checks free disk space before downloading, supports resumable transfers (with `hf_xet` if installed), and verifies file sizes and `model.safetensors.index.json` shards on completion.

> **Prerequisite:** A Python environment with `huggingface_hub` (and optionally `hf_xet` for faster chunked downloads):
> ```bash
> pip install huggingface_hub hf_xet
> ```
> If it lives in a non-standard location, point `HF_PULL_PYTHON=/path/to/python` at it.

### Pull the Qwen4 Checkpoints for `qwengine-b70`

Use `--qwengine` to place checkpoints under `$QWENGINE_MODELS_ROOT/<lowercase-repo-name>` (default: `~/models/qwengine/`):

```bash
# Companion DFlash2 drafter (~754 MiB, shared by all Qwen4-35B-A3B variants)
hf-pull RadixArk/Qwen4-35B-A3B-Dflash2 --qwengine

# Stock Qwen4-35B-A3B NVFP4 (~44 GiB, default)
hf-pull RadixArk/Qwen4-35B-A3B-NVFP4 --qwengine

# Abliterated v2 Qwen4-35B-A3B NVFP4 (~43 GiB)
hf-pull satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated --qwengine

# Block-128 FP8 Abliterated Qwen4-35B-A3B (~57 GiB, GPU-quantized FP8->NVFP4 at load)
hf-pull slugger2333/Qwen4-35B-A3B-FP8-Abliterated --qwengine
```

### Pull Anything Else from Hugging Face

```bash
# Inspect files and sizes without downloading
hf-pull owner/repo --list
hf-pull https://huggingface.co/owner/repo --dry-run

# Pull a full model repo (defaults to ~/models/models/<repo>)
hf-pull owner/repo

# Pull into a specific destination directory
hf-pull owner/repo /path/to/dest

# Pull a specific revision (branch, tag, or commit hash)
hf-pull owner/repo@v1.0
hf-pull owner/repo --revision main

# Pull only matching files (e.g. a single GGUF quant)
hf-pull owner/some-gguf-repo --include '*Q4_K_M*.gguf'
hf-pull owner/repo --exclude '*.bin' --exclude 'original/*'

# Pull a single file via --file or a full Hugging Face /blob/ URL
hf-pull owner/repo --file config.json
hf-pull https://huggingface.co/owner/repo/blob/main/model.gguf

# Pull a dataset or space (auto-detected from URL, or set --repo-type)
hf-pull https://huggingface.co/datasets/owner/my-dataset
hf-pull --repo-type dataset owner/my-dataset

# Private or gated repos
HF_TOKEN=hf_... hf-pull meta-llama/Some-Gated-Model
```

### `hf-pull` Environment Directives

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | *(cached HF login)* | Access token for gated/private repos (`--token` overrides) |
| `HF_PULL_DIR` | `~/models/<models\|datasets\|spaces>` | Default parent directory when no destination or `--qwengine` is given |
| `QWENGINE_MODELS_ROOT` | `~/models/qwengine` | Parent directory used by `--qwengine` (also read from `~/.config/qwengine-b70/env`) |
| `HF_PULL_PYTHON` | *(auto-discovered)* | Explicit Python binary that has `huggingface_hub` installed |
| `HF_PULL_VENV_SEARCH` | *(unset)* | Colon-separated extra venv directories to probe for `huggingface_hub` |

---

## 3. Configuring `qwengine-b70` for Each Qwen4 Variant

All `qwengine-b70` scripts read `~/.config/qwengine-b70/env` (or `$QWENGINE_CONFIG` if set). You can switch between installed Qwen4 variants without manually editing paths or losing your bind address, port, or context settings:

### Stock Checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`)
```bash
qwengine-b70-use-stock
# Sets QWENGINE_MODEL_DIR=$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-nvfp4
# Sets QWENGINE_MODEL_ID=qwen4-35b-a3b
```

### Abliterated Checkpoint (`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`)
```bash
qwengine-b70-use-abliterated
# Sets QWENGINE_MODEL_DIR=$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-nvfp4-abliterated
# Sets QWENGINE_MODEL_ID=qwen4-35b-a3b-abliterated
# Sets QWENGINE_PREWARM_PLE=sync (sequentially prewarms the 19.07 GiB PLE shard into RAM)
```

### Block-128 FP8 Checkpoint (`slugger2333/Qwen4-35B-A3B-FP8-Abliterated` or Any Qwen4 FP8)
```bash
qwengine-b70-use-fp8
# Auto-detects $QWENGINE_MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated or
# ~/models/models/Qwen4-35B-A3B-FP8-Abliterated (pass --model-dir / --model-id to override)
# Sets QWENGINE_MODEL_ID=qwen4-35b-a3b-fp8-abliterated
# Sets QWENGINE_PREWARM_PLE=sync (quantizes block-128 FP8 experts -> NVFP4 on GPU at load)
```

### Common Variant Script Options

Both scripts validate the target checkpoint directory, write `~/.config/qwengine-b70/env`, and **preserve** any existing `HOST`, `PORT`, `QWENGINE_CTX`, `QWENGINE_TP`, `QWENGINE_MODELS_ROOT`, etc. By default they only update configuration and do **not** start or restart the server.

```bash
# Set LAN bind and 256K context once while choosing stock
qwengine-b70-use-stock --host 0.0.0.0 --port 8002 --ctx 262144

# Switch to abliterated later (automatically keeps HOST, PORT, and CTX)
qwengine-b70-use-abliterated

# Switch and immediately restart the systemd/background server
qwengine-b70-use-abliterated --restart

# Disable DFlash2 (use built-in MTP instead)
qwengine-b70-use-abliterated --no-dflash

# Override PLE page-cache prewarm mode (auto, sync, bg, or off)
qwengine-b70-use-stock --prewarm-ple sync
qwengine-b70-use-abliterated --prewarm-ple bg

# Or prewarm the currently configured checkpoint's PLE table on demand
qwengine-b70 prewarm

# Preview the generated config without modifying ~/.config/qwengine-b70/env
qwengine-b70-use-abliterated --dry-run
```

### Comparing Installed Variants (`qwengine-b70-test-variants`)

Run an end-to-end smoke & throughput comparison across your installed Qwen4 variants (defaults to `server` mode on a dedicated temporary loopback unit `127.0.0.1:8019` with `QWENGINE_PREWARM_PLE=sync`, checks exact PLE RAM residency via `mincore`, prints tokens/sec, and stops its temporary server cleanly):

```bash
# Test all installed variants with the default Intel Battlemage prompt
qwengine-b70-test-variants --show-output

# Test a single variant, custom prompt, or enable reasoning output
qwengine-b70-test-variants --variant abliterated --prompt "Summarize SYCL sub-groups."
qwengine-b70-test-variants --variant both --thinking --thinking-budget 256 --show-output

# Use one-shot CLI mode or save raw responses/logs to a directory
qwengine-b70-test-variants --mode cli --save-dir /tmp/qwengine-eval

# Preview the test plan without touching GPUs
qwengine-b70-test-variants --dry-run
```

Key flags (`qwengine-b70-test-variants --help` for the full list):
- `--variant both|all|stock|abliterated|fp8` — which variant(s) to run (default: `both` = stock + NVFP4 abliterated; `all` includes `fp8`)
- `--mode server|cli` — temporary OpenAI server with post-load PLE prewarm (default) or direct CLI
- `--prompt "<text>"`, `--max-tokens N`, `--seed N`, `--thinking` / `--no-thinking`
- `--prewarm-ple sync|bg|auto|off`, `--ctx N`, `--tp 1|2`, `--no-dflash`
- `--show-output`, `--save-dir <dir>`, `--dry-run`

### Configuring Any Custom Qwen4 Variant

Use [`scripts/configure-variant.sh`](../scripts/configure-variant.sh) directly for any other compatible checkpoint directory:

```bash
./scripts/configure-variant.sh \
  --variant "My Custom Qwen4" \
  --model-dir /path/to/my-qwen4-nvfp4 \
  --model-id qwen4-35b-a3b-custom \
  --ctx 131072
```

---

## 4. Configuration Directive Reference

Copy [`config/qwengine-b70.env.example`](../config/qwengine-b70.env.example) to `~/.config/qwengine-b70/env` to manage everything declaratively. Any variable set in the calling shell overrides the config file, and CLI flags passed to `qwengine-b70 serve|start|restart` override both.

| Directive | Default | Description |
|---|---|---|
| `QWENGINE_CONFIG` | `~/.config/qwengine-b70/env` | Override path to the config file itself (`$XDG_CONFIG_HOME` honored) |
| `QWENGINE_MODELS_ROOT` | `~/models/qwengine` | Base folder for Qwen4 checkpoints and DFlash2 |
| `QWENGINE_MODEL_DIR` | `$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-nvfp4` | Active Qwen4-35B-A3B NVFP4 checkpoint folder |
| `QWENGINE_MODEL_ID` | `qwen4-35b-a3b` | Model ID returned by `/v1/models` |
| `QWENGINE_DFLASH_DIR` | `$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-dflash2` *(if present)* | DFlash2 draft checkpoint folder; set to `none` to disable |
| `HOST` / `PORT` | `127.0.0.1` / `8002` | Server bind address and port |
| `QWENGINE_CTX` | `131072` | Context length in tokens (`131072`–`262144` recommended on dual B70; max `1048576`) |
| `QWENGINE_PREFILL_CHUNK` | `4096` | Prefill chunk size in tokens |
| `QWENGINE_SNAPSHOTS` | `4` | Pinned host-RAM prefix snapshot slots (reduce to `1`–`2` at `512K`–`1M` ctx) |
| `QWENGINE_TP` | `2` if ≥2 Intel GPUs, else `1` | Tensor parallelism degree (`1` or `2`) |
| `QWENGINE_DEVICES` | `0,1` | Device pair for `--tp 2` |
| `QWENGINE_DEVICE` | `0` | Device index for `--tp 1` |
| `QWENGINE_EXTRA_ARGS` | *(empty)* | Additional `qwengine-serve` flags (e.g. `"--kv k8v4 --no-thinking"`) |
| `QWENGINE_START_TIMEOUT` | `180` | Seconds `qwengine-b70 start` waits for `/health` |
| `QWENGINE_PREWARM_PLE` | `auto` (`sync` for abliterated & fp8) | Sequentially prewarm the `19.07 GiB` PLE n-gram table into host RAM: `auto` (background if ≥36 GiB RAM), `sync` (before server starts), `bg`, or `off` |
| `QW_SYCL_GRAPH` | *(auto: eager TP1, graphs TP2)* | Force SYCL command graphs (`1`) or eager mode (`0`) |
| `ONEAPI_ROOT` | `/opt/intel/oneapi` | Intel oneAPI installation prefix |
| `ONEAPI_SETVARS` | `$ONEAPI_ROOT/setvars.sh` | Intel oneAPI environment script |
| `OCLOC_ROOT` | *(auto: `ocloc` on `PATH`)* | Optional prefix containing `bin/ocloc` and `lib/` for AOT builds |
| `QWENGINE_BUILD_DIR` | `<repo>/build-bmg` | CMake build directory used by `setup.sh` |
| `QWENGINE_SYCL_AOT` | `intel_gpu_bmg_g31` | SYCL AOT device target passed to `cmake` in `setup.sh --build` |
| `QWENGINE_BIN_DIR` / `BIN_DIR` | `~/.local/bin` | Symlink target directory for `setup.sh --install-cmd` / `quick-install.sh` |
