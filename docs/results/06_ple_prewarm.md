# Item 6: PLE Prewarm Value (`QWENGINE_PREWARM_PLE=off` vs `sync`)

Measured on `qwengine-b70` (`intel-b70-opt` @ `862eeeb`), dual Intel Arc Pro B70 (`--tp 2`), `--spec none` (1 token / SSE chunk per decode step so each step latency is measured directly), `--ctx 8192`, greedy (`temperature=0.0`), `--no-thinking`, `512` generated tokens per run on a fixed 54-token prompt.

## Cache-Drop Methodology

Between every run, all `.safetensors` files under the model directories were evicted from Linux page cache **without `sudo`** using `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` and verified to **`0.0%` resident** via `mincore(2)` before starting `qwengine-serve`. Models reside on a LUKS-encrypted USB SSD (`CT1000X8SSD9`, sequential prewarm read rate measured at `670–671 MiB/s`). System RAM: `61 GiB` (`~56 GiB` available).

- Benchmark logs:
  - Clean `abliterated` (`off` & `sync`, all models evicted): `scratch/perf_logs/item6/abliterated_clean_{off,sync}_{start.log,stream.json}` (`task-2733.log`)
  - Clean `stock` (`off` & `sync`, all models evicted) + cross-model RAM-pressure `abliterated` run: `scratch/perf_logs/item6/{stock,abliterated}_{off,sync}_{start.log,stream.json}` (`task-2690.log`)

---

## 1. Clean Cold-Cache Results (`off` vs `sync`)

Both checkpoints have identical PLE tables (`19.07 GiB` = `20.48 GB` of `F8_E4M3` n-gram embeddings mapped with `MADV_RANDOM` in `PleStore`): `stock` spans 5 shards (`model-00001..00005-of-00011.safetensors`), while `abliterated` stores all 128 PLE shards contiguously inside `model-fp8-mtp-ple.safetensors` (`21.29 GB` total, `20.48 GB` PLE + `0.81 GB` unused MTP).

| Variant | Mode | Engine Load | Prewarm (`19.07 GiB`) | Total Ready | PLE Residency (`mincore`) | TTFT (client / server) | Steps 1..32 Mean / p50 / Max | Steps 33..511 Mean | Server Decode | 512-tok Wall (`eff tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `abliterated` | `off` | `57 s` | `0 s` | `57 s` | `0.01%` (`0.00 GB`) | `382.4 ms` / `374 ms` | `15.66 / 16.65 / 18.13 ms` | `15.31 ms` | `65.2 tok/s` | `8.22 s` (`62.3 tok/s`) |
| `abliterated` | `sync` | `57 s` | `29.09 s` (`671 MiB/s`) | `87 s` | `96.24%` (`20.48 GB` = 100% PLE) | `125.5 ms` / `117 ms` | `7.39 / 7.36 / 7.96 ms` | `7.34 ms` | `136.1 tok/s` | `3.88 s` (`132.0 tok/s`) |
| `stock` | `off` | `57 s` | `0 s` | `57 s` | `0.00%` (pre-start) | `286.6 ms` / `279 ms` | `11.80 / 11.75 / 24.97 ms` | `15.17 ms` | `66.9 tok/s` | `7.93 s` (`64.6 tok/s`) |
| `stock` | `sync` | `56 s` | `29.17 s` (`670 MiB/s`) | `87 s` | `100.00%` (`20.48 GB`) | `250.3 ms` / `242 ms` | `7.31 / 7.30 / 7.63 ms` | `7.36 ms` | `136.0 tok/s` | `4.01 s` (`127.8 tok/s`) |

### First 32 Decode-Step Latencies (ms, client SSE inter-token)

- **`abliterated` (`off`):**
  `17.52, 16.62, 16.36, 16.50, 17.06, 17.40, 15.22, 15.81, 12.51, 7.38, 17.87, 18.13, 12.25, 17.59, 15.67, 16.74, 17.40, 16.65, 16.77, 12.13, 7.33, 18.02, 15.24, 14.92, 15.50, 16.03, 17.60, 16.84, 16.94, 16.84, 15.63, 16.77`
- **`abliterated` (`sync`):**
  `7.96, 7.59, 7.54, 7.46, 7.47, 7.49, 7.48, 7.39, 7.45, 7.38, 7.40, 7.36, 7.37, 7.40, 7.36, 7.42, 7.30, 7.32, 7.31, 7.31, 7.29, 7.31, 7.28, 7.35, 7.37, 7.28, 7.28, 7.29, 7.30, 7.32, 7.33, 7.23`
- **`stock` (`off`):**
  `12.63, 11.75, 11.73, 11.75, 11.74, 12.12, 12.11, 11.58, 9.57, 6.84, 12.42, 11.51, 9.73, 12.18, 11.72, 11.84, 12.19, 11.68, 11.88, 9.80, 6.83, 12.24, 11.38, 24.97, 12.69, 11.59, 11.76, 11.72, 11.91, 11.95, 11.51, 12.15`
- **`stock` (`sync`):**
  `7.63, 7.31, 7.30, 7.27, 7.29, 7.29, 7.32, 7.27, 7.25, 7.30, 7.38, 7.26, 7.30, 7.32, 7.29, 7.36, 7.30, 7.30, 7.29, 7.31, 7.31, 7.27, 7.31, 7.35, 7.27, 7.33, 7.31, 7.30, 7.27, 7.35, 7.30, 7.30`

### Why `off` Does Not Self-Warm Quickly

Each decoded token performs `16` random 128-byte n-gram row lookups (`2 KiB`) uniformly hashed across `19.07 GiB` (`~5.0M` 4 KiB pages) mapped with `MADV_RANDOM` (no OS readahead):
- On a cold table (`off`), nearly every novel n-gram triggers up to 16 major 4 KiB page faults from the USB SSD (`+7.8 to +10.5 ms/step`, dropping decode from `136.0 tok/s` to `65.2–66.9 tok/s`).
- Only occasional repeated n-grams (e.g., steps 10 and 21 above, which hit `6.83–7.38 ms`) avoid disk faults.
- After `512` tokens, at most `512 × 16 = 8,192` pages (`~32 MiB`, or **`0.16%`** of the table) have been faulted in — which is why steps `33..511` remain cold (`15.17–15.31 ms/step`, still **2.07× slower** than `sync`).

---

## 2. Secondary Measured Finding: Cross-Model Page-Cache Pressure on 61 GiB RAM

During the initial `task-2690` run, `abliterated` was started while `stock`'s `19.07 GiB` PLE shards from Item 5 were still cached in host RAM (only `abliterated` had been evicted). That produced measurable memory pressure (`64K` swap peak, `rank=1` re-reading shards from USB SSD instead of page cache):

| Condition (`abliterated`) | Engine Load | Prewarm | TTFT | Steps 1..32 Mean | Steps 33..511 Mean | Server Decode | 512-tok Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stale `stock` PLE in RAM — `off` | `79 s` | `0 s` | `432.9 ms` | `16.48 ms` | `16.28 ms` | `61.4 tok/s` | `8.76 s` |
| Stale `stock` PLE in RAM — `sync` | `76 s` | `30.66 s` | `195.0 ms` | `8.69 ms` | `8.44 ms` | `118.3 tok/s` | `4.52 s` |
| Clean (all models evicted) — `sync` | `57 s` | `29.09 s` | `125.5 ms` | `7.39 ms` | `7.34 ms` | `136.1 tok/s` | `3.88 s` |

When switching between two Qwen4-35B-A3B checkpoints on a 61 GiB host, evicting the previous checkpoint's PLE shards (or dropping caches) prevents both the `+19 s` load penalty and the `136 → 118 tok/s` partial-eviction decode drop.

---

## 3. Break-Even Analysis & Recommendation

Using measured steady-state per-token savings (`off` vs `sync` steps `33..511`, `--spec none`):

| Variant | Prewarm Time (`sync`) | Cold Step (`off`) | Warm Step (`sync`) | Savings / Token | Saved on First 512 Tokens | Break-Even Generated Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `abliterated` | `29.09 s` | `15.31 ms` | `7.34 ms` | `7.96 ms/tok` | `4.34 s` (`8.22 -> 3.88 s`) | **`~3,653 tokens`** (`~7.1 × 512-tok` reqs) |
| `stock` | `29.17 s` | `15.17 ms` | `7.36 ms` | `7.81 ms/tok` | `3.92 s` (`7.93 -> 4.01 s`) | **`~3,734 tokens`** (`~7.3 × 512-tok` reqs) |

### When Prewarm Pays Off (Measured Conditions)

- **Pays off strongly (`bg` or `sync`):**
  - **Persistent server / multi-turn interactive sessions** generating **> ~3,700 tokens** per server start (on this USB SSD): total wall time breaks even by ~7 medium responses and every token thereafter runs **~2.08× faster** (`136 tok/s` vs `65–67 tok/s`), with TTFT reduced by `36–257 ms` and zero `12–25 ms` I/O stalls.
  - **`bg` (default `auto` on ≥36 GiB RAM)** is strictly preferable to `sync` for interactive startup: `/health` is ready at `57 s` (no `29 s` startup delay) and the sequential prewarm finishes in the background within `~29 s`. Use `sync` only for reproducible cold-start benchmarks or when the very first request must hit `136 tok/s` immediately.
  - *(Note/expectation, not measured here: with `--spec dflash`, each `T=8` verify step performs `128` PLE lookups instead of `16`, which should increase cold-PLE stall time per step and lower the break-even token count; on faster internal NVMe, prewarm time drops proportionally while random 4 KiB IOPS latency also drops.)*
- **Does NOT pay off (`off`):**
  - **One-shot CLI / short batch runs** producing **< ~3,700 tokens** before process exit: e.g., for a single 512-token query from a cold cache, `off` completes in `57 + 8.2 = 65.2 s` vs `87 + 3.9 = 90.9 s` for `sync`.
  - **Hosts with < ~36 GiB RAM** (where `19.07 GiB` PLE + server RSS cannot stay resident without eviction/swapping).
