# Port 3 (Item 15): Unified Paged KV Pool, `--parallel N` Batched Decode, and Prefix Page Sharing

Ported from `joeldeteves/qwengine@c100c07` (design docs `joeldeteves/qwengine@0ae5c7d`).

## Summary of Changes

### SYCL / Level Zero Kernels
- **QSA (`src/kernels/qsa/qsa.h`, `src/kernels/qsa/sycl/qsa_sycl.cpp`):**
  - Added `PageTableView` (`tables`, `slot_ids`, `single_slot`, `stride`) and 64-token page translation helpers (`paged_kv_slot`, `paged_kv_slot_row`, `paged_kv_resolve_row`, `paged_kv_resolve`).
  - Updated `qsa_qk_norm_rope`, `qsa_kv_append` (`K8V4`/`K8V8`/`BF16`), `qsa_qk_norm_rope_kv_append`, `indexer_prepare`, `indexer_score_topk`, and `qsa_attention` to resolve logical pages through `PageTableView` and index per-slot `mrope_delta[slot]` / `ring[slot]` / `mrope_ring[slot]`.
  - Added `indexer_prepare_batched` (5 SG16s/WG per token: 4 query heads + 1 completed 4-token block-key writer with per-slot ring and M-RoPE ring update).
- **GDN (`src/kernels/gdn/gdn.h`, `src/kernels/gdn/sycl/gdn_sycl.cpp`):**
  - Added `gdn_conv_decode_batched`, `gdn_recurrent_decode_batched`, and B70's head-fused `gdn_recurrent_norm_decode_batched` (single 1024-thread WG per `(tok, vh)`, bit-exact with sequential `gdn_recurrent_norm_decode`).
- **PLE (`src/kernels/ple/ple.h`, `src/kernels/ple/sycl/ple_sycl.cpp`):**
  - Added `single_slot` offset support to `ple_mix` and `ple_fold`, factored `launch_ple_gate`, and added `ple_mix_batched` (fused conv + in-place 9-step state shift per `slot_ids[b]`).
- **DFlash2 (`src/kernels/dflash/dflash.h`, `src/kernels/dflash/sycl/dflash_sycl.cpp`):**
  - Added `single_slot` and `slot_stride_elems` to `dflash_context_kv_write` and `dflash_swa_attention`, plus `dflash_context_kv_write_batched` to keep per-slot DFlash2 KV rings current during batched decode.
- **Head Sampling (`src/kernels/head/head.h`, `src/kernels/head/sycl/head_sycl.cpp`):**
  - Added `sample_batched` supporting heterogeneous per-slot `SamplingConfig` (temperature, top-k/top-p/min-p, presence/frequency penalties, per-slot `token_counts`).
- **Step Kernels (`src/model/step_kernels.h`, `src/model/sycl/step_kernels_sycl.cpp`):**
  - Extended `StepInDev` with `slot`, added `BatchedStepInDev`/`BatchedStepOutDev`, and implemented `step_prepare_single_slot` and `step_save_slot_dists`.

### Model State, Forward, Runtime, StepRunner, Engine & Serve
- **`src/model/state.{h,cpp}`:** Unified paged QSA KV + indexer `block_keys` pool sized by `--ctx` (shared across all slots), compact per-slot recurrent/ring buffers (GDN pool, PLE conv, QSA raw-key + M-RoPE rings, per-slot `mrope_delta`, DFlash2 KV rings, device `page_table[max_parallel][num_pages]`), `reset_slot(slot)`, `set_page_table()`, and per-slot `snapshot_regions(slot)`.
- **`src/model/forward.{h,cpp}`:** Added `Pass::BatchedDecode`, slot-aware `StepIo`, wired batched kernels (including B70 head-fused `gdn_recurrent_norm_decode_batched` and fused `moe_up_shared_decode`/`moe_down_shared_*_decode`), and preserved 3D M-RoPE/vision support.
- **`src/model/runtime.{h,cpp}` & `src/model/step_graph.{h,cpp}`:** Per-slot `position`, `ngram_history`, `mrope_delta`, `dflash_supp`, `prefill_one_chunk`, `set_slot_page_table`, `step_batched`, slot-indexed `B=1` speculative graphs (`[rank][raw_greedy][T]`) and `B=2..max_parallel` batched decode graphs (preserving B70's TP1 eager / TP2 graph policy).
- **`src/engine/page_pool.{h,cpp}` & `src/engine/engine.cpp`:** Refcounted 64-token `PagePool` + hash-keyed prefix cache (APC) with exact token verification, LRU eviction, and coupled pinned-host recurrent checkpoints; Sarathi-style chunked-prefill + continuous-batching scheduler (`run_parallel`), preserving vision `image_spans` safety and `a8857b8` `Timing`-before-`Delta` event ordering.
- **`include/qwengine/types.h`, `src/serve/*`, `apps/serve/main.cpp`:** Added `--parallel N` (`1..8`) and `--batch-min N` (`0` or `2..8`), scaled HTTP/admission capacity, and updated startup/stats logging.
- **`tests/test_paged_parallel.cu` & `tests/CMakeLists.txt`:** Ported unit + kernel parity suite (PagePool/APC, paged+batched QSA K8V8/K8V4/BF16 TP1/TP2, batched GDN + head-fused `gdn_recurrent_norm_decode_batched` TP1/TP2, batched PLE, batched DFlash2, heterogeneous `sample_batched`).

## Verification Gate

- **AOT `intel_gpu_bmg_g31` full build:** PASS, **zero register spills**.
- **`ctest`:** **8/8 PASS** (`47.10 s`, including `paged_parallel` and `vision`; `docs/results/logs/port15_ctest.log`).
- **`--parallel 1` 48-token greedy parity vs baseline (`opt10_greedy48_*.err`):**
  - TP1 `--spec none`: **EXACT** (`docs/results/logs/port15_greedy48_tp1.{out,err}`)
  - TP2 `--spec none`: **EXACT** (`docs/results/logs/port15_greedy48_tp2.{out,err}`)
  - TP2 `--spec dflash`: **EXACT** (`docs/results/logs/port15_greedy48_tp2_df2.{out,err}`)
- **`--parallel 4` concurrent greedy parity vs `--parallel 1` (TP2 `--spec none`):**
  - 4 distinct prompts concurrently (`B=2..4` batched decode): **4/4 EXACT** (`docs/results/logs/port15_parity_p{1,4}.log`).
  - 4 shared-prefix prompts (`256`-token shared prefix, `4/4` prefix cache reuse hits): **4/4 EXACT**.
  - Note: on prompts with a near-tie logit right at the existing `T=1` FP32 GEMV vs `T>=3` Xe2 XMX DPAS kernel boundary in `linear_sycl.cpp` (e.g., `"Write a concise C++20 function to compute the greatest common divisor..."`), batched `B>=3` decode produces the identical tie-break as `--parallel 1 --spec dflash` (`T=8` XMX DPAS), while `--parallel 4 --batch-min 8` (4-slot paged single-slot decode) stays 4/4 bit-identical to `T=1` GEMV.

## Performance & Memory Benchmarks (Dual Intel Arc Pro B70)

### 1. `--parallel 1` Regression Check (`qwengine-profile --ctx 8192 --pos 256 --iters 5 --no-mtp`)

| Config | Before (`3043ed1`) | After Item 3 (`--parallel 1`) | Delta | Log |
|---|---:|---:|---:|---|
| TP1 `--no-mtp` `T=1` | `7,731.53 us` (`129.34 tok/s`) | **`7,731.41 us` (`129.34 tok/s`)** | **`-0.002%`** (PASS, `< 1%`) | `docs/results/logs/port15_profile_tp1_nomtp.log` |
| TP2 `--no-mtp` `T=1` | `6,448.93 us` (`155.06 tok/s`) | **`6,441.92 us` (`155.23 tok/s`)** | **`-0.11%`** (PASS, `< 1%`) | `docs/results/logs/port15_profile_tp2_nomtp.log` |

### 2. TP2 Throughput Scaling (`qwengine-serve --tp 2 --ctx 8192 --no-vision`, 128 output tokens/slot, warm PLE page cache)

| Mode | `--parallel` | Wall (s) | Total Tokens | Aggregate tok/s | Per-Slot Avg tok/s | Scaling vs P=1 | Log |
|---|---:|---:|---:|---:|---:|---:|---|
| TP2 `--spec none` | `1` | `0.857` | `128` | **`149.29`** | `149.54` | `1.00×` | `port15_scale_tp2_none_p1.log` |
| TP2 `--spec none` | `2` | `1.057` | `256` | **`242.26`** | `121.76` | `1.62×` | `port15_scale_tp2_none_p2.log` |
| TP2 `--spec none` | `4` | `1.476` | `512` | **`346.98`** | `87.55` | `2.32×` | `port15_scale_tp2_none_p4.log` |
| TP2 `--spec none` | `8` | `2.729` | `1024` | **`375.17`** | `47.88` | `2.51×` | `port15_scale_tp2_none_p8.log` |
| TP2 `--spec dflash` | `1` | `0.626` | `128` | **`204.61`** | `205.02` | `1.00×` | `port15_scale_tp2_dflash_p1.log` |
| TP2 `--spec dflash` | `2` | `1.185` | `256` | **`216.03`** | `112.04` | `1.06×` | `port15_scale_tp2_dflash_p2.log` |
| TP2 `--spec dflash` | `4` | `2.074` | `512` | **`246.82`** | `63.27` | `1.21×` | `port15_scale_tp2_dflash_p4.log` |
| TP2 `--spec dflash` | `8` | `2.698` | `1024` | **`379.59`** | `48.75` | `1.86×` | `port15_scale_tp2_dflash_p8.log` |

*Note: end-to-end wall time includes HTTP + prefill + 128 decode tokens per slot. With `--spec dflash`, `B=1` runs full DFlash2 speculation (`204.6 tok/s`) while `B>=2` enters true batched decode and keeps per-slot DFlash2 KV rings materialized via `dflash_context_materialize_batched`; `--batch-min` can raise the batched crossover when `B=1` DFlash2 is preferred at low concurrency.*

### 3. VRAM per GPU (`--kv k8v8 --no-vision --spec none`) & Per-Slot Overhead

| Config | `--ctx` | `--parallel` | Weights / GPU | State / GPU | Workspace / GPU | Total Allocated / GPU | Per-Slot Overhead / GPU | Log |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TP2 | `131,072` | `1` | `9.74 GiB` | `0.74 GiB` | `1.13 GiB` | **`11.61 GiB`** | — | `port15_vram_tp2_ctx131072_p1.log` |
| TP2 | `131,072` | `4` | `9.74 GiB` | `0.84 GiB` | `1.13 GiB` | **`11.70 GiB`** | `~31 MiB/slot` | `port15_vram_tp2_ctx131072_p4.log` |
| TP2 | `131,072` | `8` | `9.74 GiB` | `0.96 GiB` | `1.13 GiB` | **`11.83 GiB`** | **`~31.4 MiB/slot`** | `port15_vram_tp2_ctx131072_p8.log` |
| TP2 | `1,048,576` | `1` | `9.74 GiB` | `5.70 GiB` | `1.35 GiB` | **`16.79 GiB`** | — | `port15_vram_tp2_ctx1048576_p1.log` |
| TP2 | `1,048,576` | `8` | `9.74 GiB` | `5.91 GiB` | `1.35 GiB` | **`17.00 GiB`** | **`~30.7 MiB/slot`** | `port15_vram_tp2_ctx1048576_p8.log` |
| TP1 | `131,072` | `1` | `19.08 GiB` | `1.41 GiB` | `1.35 GiB` | **`21.84 GiB`** | — | `port15_vram_tp1_ctx131072_p1.log` |
| TP1 | `131,072` | `8` | `19.08 GiB` | `1.83 GiB` | `1.35 GiB` | **`22.26 GiB`** | **`~61.4 MiB/slot`** | `port15_vram_tp1_ctx131072_p8.log` |
