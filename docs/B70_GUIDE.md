# Running `qwengine` on Intel Arc Pro B70 (`bmg_g31`)

This branch (`intel-b70-opt`) is the Battlemage / Arc Pro B70–tuned build of `qwengine` for `Qwen4-35B-A3B-NVFP4` + `DFlash2`.

It is intentionally separated from `intel-xpu`, which stays clean for portable Intel Xe / Intel Data Center GPU Max 1100 (`intel_gpu_pvc`).

> For the canonical per-variant install guide (default stock NVFP4, NVFP4 abliterated, FP8, and offline quick-install), see [INSTALL_VARIANTS.md](INSTALL_VARIANTS.md). For `hf-pull` usage and the full `~/.config/qwengine-b70/env` directive reference, see [MODELS_AND_CONFIG.md](MODELS_AND_CONFIG.md).

---

## Quick-Start Commands

The easiest way to run is via `qwengine-b70` (`./scripts/qwengine`), which reads `~/.config/qwengine-b70/env` and automatically configures Intel oneAPI runtime paths (including under `systemd --user`).

```bash
# 1. Configure your preferred Qwen4 variant (preserves existing HOST/PORT/CTX)
qwengine-b70-use-stock --ctx 131072
# or:
qwengine-b70-use-abliterated --ctx 262144
# or (block-128 FP8 checkpoint, quantized FP8->NVFP4 on GPU at load):
qwengine-b70-use-fp8 --ctx 262144

# 2. Start in the background or foreground
qwengine-b70 start
# or:
qwengine-b70 serve

# 3. Apply script/binary updates offline without rebuilding (preserves active config)
qwengine-b70-quick-install --restart
```

If invoking binaries in `./build-bmg/apps/` directly, source Intel oneAPI first (`source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" --force`) and set your checkpoint paths:

```bash
export QWENGINE_MODELS_ROOT="${QWENGINE_MODELS_ROOT:-$HOME/models/qwengine}"
export QWENGINE_MODEL_DIR="${QWENGINE_MODEL_DIR:-$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-nvfp4}"
export QWENGINE_DFLASH_DIR="${QWENGINE_DFLASH_DIR:-$QWENGINE_MODELS_ROOT/qwen4-35b-a3b-dflash2}"
```

No `QW_SYCL_GRAPH` or other engine environment variables are required at runtime.

### 1. Recommended Daily Driver: Dual-B70 OpenAI Server (`--tp 2` + DFlash2)
Serves `/v1/chat/completions`, `/v1/models`, and `/health` on `http://127.0.0.1:8002`:

```bash
./build-bmg/apps/qwengine-serve \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --devices 0,1 \
  --ctx 131072 --kv k8v8 --snapshots 4 \
  --host 127.0.0.1 --port 8002
```

- Uses **`~13.2 GiB` VRAM per GPU** (out of `31.89 GiB`).
- Automatically enables dual-GPU SYCL command graphs + PCIe posted-write Push-then-Signal P2P.
- For coding/agentic workloads with high prefix reuse, `--snapshots 4` caches prompt-prefix checkpoints in pinned host RAM (`~0.7 GiB` RAM per snapshot at 128K).

### 2. Dual-B70 One-Shot CLI (`--tp 2`)
```bash
./build-bmg/apps/qwengine \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --ctx 131072 --stats \
  --prompt "Explain Intel Xe2 XMX DPAS in three bullet points."
```

Add `--no-thinking` to skip reasoning tokens, `--greedy` for exact argmax, `--image PATH` (repeatable) for multimodal image inputs, or `--no-vision` to skip loading the `851.8 MiB` BF16 vision encoder.

### 2b. Vision / Multimodal Inputs (CLI & OpenAI Server)
All Qwen4-35B-A3B checkpoints (`stock`, `abliterated`, `fp8`) include the 27-layer BF16 vision tower (`333` tensors, `851.8 MiB` VRAM on Rank 0, loaded automatically in `~1.0–1.6 s`).

- **CLI (`--image`):**
  ```bash
  ./build-bmg/apps/qwengine \
    --model-dir "$QWENGINE_MODEL_DIR" \
    --dflash-dir "$QWENGINE_DFLASH_DIR" \
    --tp 2 --ctx 8192 --no-thinking \
    --image /path/to/photo.png \
    --prompt "Describe this image concisely."
  ```
- **OpenAI `/v1/chat/completions` (`image_url`):** Send standard OpenAI content arrays with `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` (or `file://`/local paths; remote `http://`/`https://` URLs are rejected offline). Multi-turn follow-ups on the same image reuse its KV cache prefix, while different images with identical dimensions are separated by pixel `content_hash`.
- **Disable vision weights:** Pass `--no-vision` to `qwengine` or `qwengine-serve` (or set `QWENGINE_EXTRA_ARGS="--no-vision"` in `~/.config/qwengine-b70/env`) to reclaim `~0.83 GiB` VRAM on Rank 0.

### 3. Single-B70 Mode (`--tp 1`)
Use this when you want to keep the second B70 free for another workload:

```bash
./build-bmg/apps/qwengine-serve \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 1 --device 0 \
  --ctx 65536 --kv k8v8 --snapshots 2 \
  --host 127.0.0.1 --port 8002
```

- Uses **`~21.5 GiB` VRAM** on the selected GPU.
- Automatically selects Level Zero V2 eager dispatch on TP1 (`~750 us/step` faster than single-GPU command graphs on B70).

### 4. Ultra-Long Context (256K–1M on Dual B70)
```bash
./build-bmg/apps/qwengine-serve \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --ctx 262144 --kv k8v8 --snapshots 2 \
  --host 127.0.0.1 --port 8002
```

For `--ctx 524288` or `--ctx 1048576` (full 1M native context), lower `--snapshots 1` (or `0`) to avoid allocating multiple multi-GiB pinned host-RAM snapshot buffers.

---

## Tuning Guide for Arc Pro B70

### SYCL Command Graph Policy (Automatic on B70)
This branch auto-selects the fastest Level Zero V2 dispatch mode per TP degree:
- **`--tp 1`**: eager in-order queue by default (`+5–8%` faster than single-GPU SYCL graphs).
- **`--tp 2`**: dual-GPU SYCL command graphs ON by default (eliminates cross-GPU host submission jitter across the 80 P2P all-reduces/step).

You can explicitly override either with an environment variable (or in `~/.config/qwengine-b70/env`):
- `QW_SYCL_GRAPH=1` — force SYCL command graphs ON
- `QW_SYCL_GRAPH=0` — force eager execution (CLI equivalent: `--no-cuda-graph`)

### Speculative Decoding (`--spec`)
- **`--spec dflash` (default when `--dflash-dir` is passed):** Best all-around choice on `--tp 2`. On realistic 1,200-token code and JSON generation ([results/05_dflash2_structured.md](results/05_dflash2_structured.md)), TP2 DFlash2 measured **`4.98–5.31` tokens/round** and **`314.7–335.9 tok/s`** (**`2.34×–2.50×`** faster than `--spec none`), and `196.4 tok/s` (`3.20 tok/round`) on structured Markdown. On short README continuation (`qwengine-bench` `pp512+tg128`), acceptance is much lower (`0.79–1.12 tok/round`).
- **`--spec none`:** Best for low-acceptance prose or single-GPU `--tp 1` (`128.69 tok/s` TP1, `154.30 tok/s` TP2 on `qwengine-bench`), and saves `~0.6 GiB` VRAM.
- **`--dflash-full-head`:** Uses the full 248K `lm_head` instead of the 32K draft head + 512 supplement; slower, only needed for diagnostics.

### KV Cache & Context Budget (Dual B70, `--tp 2`)
Qwen4-35B-A3B only caches KV on **10 sparse-attention (QSA) layers** (the other 30 GDN layers are constant-size recurrent state `~0.09 GiB`), and TP2 splits the 2 KV heads to **1 KV head per GPU**.

Fixed VRAM on Rank 0 (with DFlash2 + `--prefill-chunk 4096`): **`~12.5 GiB`** (`~11.9 GiB` without DFlash2).

| `--ctx` | `k8v4` / GPU | `k8v8` (default) / GPU | `bf16` / GPU | Cold Prefill Est. | Practical Notes |
|---:|---:|---:|---:|---:|---|
| **65,536 (64K)** | `~12.8 GiB` | `~12.9 GiB` | `~13.2 GiB` | ~35–45 s | Fast interactive default |
| **131,072 (128K)** | `~13.1 GiB` | `~13.2 GiB` | `~13.8 GiB` | ~1.2–1.5 min | **Recommended daily sweet spot** |
| **262,144 (256K)** | `~13.7 GiB` | `~13.9 GiB` | `~15.2 GiB` | ~3–4 min | Great for large repos/docs |
| **524,288 (512K)** | `~14.8 GiB` | `~15.4 GiB` | `~17.8 GiB` | ~8–10 min | Keep `--snapshots 1` or `2` |
| **1,048,576 (1M)** | `~17.2 GiB` | `~18.3 GiB` | `~23.1 GiB` | ~20+ min | Full native max fits in VRAM |

- **Keep `--kv k8v8` (default):** High accuracy and negligible VRAM savings from `k8v4` on dual B70.
- **Keep `--dense fp8` (default):** `bf16` is a slow validation mode.
- **Keep `--prefill-chunk 4096` (default):** Best prefill throughput (`~1,850 tok/s` TP2). Drop to `2048` only if you need ~`0.5 GiB` less workspace VRAM.
- **Decode speed vs. context:** QSA attends to at most 512 top blocks (`2,048` KV tokens) regardless of context length; only the lightweight 4-head indexer scans linearly (`640 B/tok`), so decode remains fast (`~90–125+ tok/s`) even at very long contexts.

### Host RAM & PLE Prewarm Note
- The PLE n-gram table (`19.07 GiB`) is `mmap`'d from the checkpoint shards (`MADV_RANDOM`) and is read only by the CPU (`PleStore::gather_tokens`); it is **not** registered with Level Zero. Only the embedding table goes through `zexDriverImportExternalPointer` (`src/model/weights.cpp`, `HostRegion::register_with_cuda`).
- `--ple-residency mmap|anon` (default `mmap`): `anon` copies the table at startup into one 2 MiB-aligned anonymous region (`MADV_HUGEPAGE`, best-effort `mlock2`), so page-cache reclaim cannot evict it. Run the service with `MemorySwapMax=0` (`QWENGINE_PLE_RESIDENCY=anon qwengine start` adds it) so the anonymous pages are not swapped out.
- If checkpoints live on slower/encrypted/USB storage or in a dedicated PLE shard (`model-fp8-mtp-ple.safetensors` in the abliterated checkpoint), cold random 4 KB page faults can throttle first-turn decode speed.
- Control sequential PLE prewarming with `QWENGINE_PREWARM_PLE=auto|sync|bg|off` (or run `qwengine-b70 prewarm`). `qwengine-b70-use-abliterated` and `qwengine-b70-use-fp8` default to `sync` so the first prompt runs at full RAM speed; `qwengine-b70-use-stock` defaults to `auto` (background prewarm when host RAM ≥ 36 GiB).
- Each `--snapshots` slot stores a pinned host-RAM copy of `ModelState` (`~0.7 GiB` at 128K, `~5.8 GiB` at 1M with `k8v8`).

---

## Verified Performance on Dual Arc Pro B70 (PCIe P2P)

Measured on `Qwen4-35B-A3B-NVFP4` (`k8v8`, dense `fp8`, `--ctx 8192`, zero env vars, `3043ed1` — full logs in [results/](results/)):

### `qwengine-bench` (`pp512 + tg128`, 3 reps)
| Config | Prefill tok/s | Decode tok/s | Draft a/r | VRAM / GPU |
|---|---:|---:|---:|---:|
| **1× B70 (`--tp 1 --spec none`)** | `1,144.6` | **`128.69 tok/s`** | — | `20.47 GiB` |
| **2× B70 (`--tp 2 --spec none`)** | `1,890.1` | **`154.30 tok/s`** | — | `10.88 GiB` |
| **2× B70 (`--tp 2 --spec dflash`)** | `1,872.1` | **`160.91 tok/s`** | `1.19` | `11.49 GiB` |

### `qwengine-profile` (Steady-State Step Latency)
- **TP1 `T=1` decode (`--no-mtp`):** `7.73 ms/step` (**`129.34 tok/s`**)
- **TP1 `T=8` verify + DFlash2:** `16.76 ms/step` (**`59.68 steps/s`**)
- **TP2 `T=1` decode (`--no-mtp`):** `6.45 ms/step` (**`155.06 tok/s`**)
- **TP2 `T=1` + DFlash2:** `7.78 ms/step` (**`128.59 steps/s`**)
- **TP2 `T=8` verify + DFlash2:** `13.07 ms/step` (**`76.51 steps/s`**)

### Code & Structured Generation (`TP=2`, 1,200 tokens, [results/05_dflash2_structured.md](results/05_dflash2_structured.md))
- **C++20 / Python / JSON (`--spec dflash`):** **`314.7–335.9 tok/s`** (`4.98–5.31 tok/round`, `2.34×–2.50×` over `--spec none`)
- **Structured Markdown spec (`--spec dflash`):** **`196.4 tok/s`** (`3.20 tok/round`, `1.46×` over `--spec none`)

---

## Benchmarking, Profiling, and Verification

Run `qwengine-bench` from the repository root so it finds `README.md` as its prompt corpus:

```bash
# Uses configured QWENGINE_MODEL_DIR / QWENGINE_DFLASH_DIR automatically
bash setup.sh --bench

# Or invoke directly
./build-bmg/apps/qwengine-bench \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --spec dflash --ctx 8192 --n-prompt 512 --n-gen 128
```

Run the micro-profiler:

```bash
./build-bmg/apps/qwengine-profile \
  --model-dir "$QWENGINE_MODEL_DIR" \
  --dflash-dir "$QWENGINE_DFLASH_DIR" \
  --tp 2 --ctx 8192 --pos 256 --iters 5 --no-mtp
```

Run all 7 GPU unit tests (`sycl_core`, `nvfp4_moe`, `ple_and_kernels`, `text_and_spec`, `dflash2`, `tp2`, `vision`):

```bash
bash setup.sh --test
# or:
ctest --test-dir ./build-bmg --output-on-failure
```

Run an end-to-end smoke & throughput comparison across installed Qwen4 variants (verifies post-load PLE prewarm, RAM residency, and server decode tok/s):

```bash
qwengine-b70-test-variants --show-output
```

---

## Rebuilding on B70 (`intel_gpu_bmg_g31` AOT)

Use `bash scripts/install.sh --check` to verify Intel GPUs, oneAPI, and `ocloc`, and `bash setup.sh --build` to rebuild (auto-discovers `$ONEAPI_ROOT` and `ocloc` from `PATH` or `$OCLOC_ROOT`; pass `QWENGINE_SYCL_AOT=""` or use `cmake --preset intel-sycl-jit` if `ocloc` is unavailable):

```bash
bash setup.sh --build
```

Or run CMake directly (always source `setvars.sh` **before** enabling `set -e` / `set -u`):

```bash
source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" --force >/dev/null 2>&1 || true
# If ocloc is not already on PATH, set OCLOC_ROOT:
if [[ -n "${OCLOC_ROOT:-}" ]]; then
  export PATH="$OCLOC_ROOT/bin:$PATH"
  export LD_LIBRARY_PATH="$OCLOC_ROOT/lib:${LD_LIBRARY_PATH:-}"
fi

cmake -S . -B ./build-bmg \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DQWENGINE_BACKEND=SYCL \
  -DQWENGINE_SYCL_AOT=intel_gpu_bmg_g31 \
  -DQWENGINE_BUILD_TESTS=ON \
  -DQWENGINE_BUILD_BENCH=ON

ninja -C ./build-bmg -j "$(nproc)"
```

For fast kernel iteration, build a single target (linking is serialized via `qwengine_link=1`):

```bash
ninja -C ./build-bmg -j "$(nproc)" qwengine-profile
```

---

## Branch & Optimization Structure

- **`intel-xpu`:** Portable Intel Xe (`SG16` + XMX `joint_matrix`) optimizations only (Bucket 1), verified against `intel_gpu_pvc` AOT with 0 IGC warnings/retries/spills.
- **`intel-b70-opt`:** Adds BMG/PCIe-specific Bucket 2 tuning on top of Bucket 1:
  - PCIe posted-write Push-then-Signal TP2 P2P all-reduce (`kArWg=1024`, `p2p_comm_sycl.cpp`)
  - Fused register-direct `gr_norm_down` (`T<=3`), fused XMX DPAS `GrMix` (`T>=3`), and per-shape XMX/Split-K thresholds (`gr_sycl.cpp`, `linear_sycl.cpp`)
  - Fused `router + 32-bit moe_route_decode`, balanced `moe_up_shared_decode` + inline `moe_down_shared`, zero-SLM batch-2 `M=1`, and `c16_e1` O(1)-dedup `M=2..8` NVFP4 MoE decode (`moe_sycl.cpp`)
  - Single-WG (`1024`-thread) head-fused GDN decode & verify (`gdn_sycl.cpp`)
  - Auto-selected eager TP1 / command-graph TP2 dispatch policy (`sycl_runtime.cpp`, `step_graph.cpp`)

Keep BMG-specific changes on `intel-b70-opt`; only cherry-pick portable `SG16`/XMX improvements back to `intel-xpu` after passing the `intel_gpu_pvc` AOT 0-spill gate.
