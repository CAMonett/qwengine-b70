# Item 2: TP2 All-Reduce Ceiling (`src/kernels/comm/sycl/p2p_comm_sycl.cpp`)

**Branch:** `intel-b70-opt`
**Hardware:** 2× Intel Arc Pro B70 (`intel_gpu_bmg_g31`, PCIe P2P)
**Logs:**
- Microbenchmark CTA/WG/BF16 sweep: `item2_p2p_ar_wg_sweep.log`
- Baseline profiles: `baseline_profile_tp2_nomtp.log`, `baseline_profile_tp2_df2.log`
- Item 2a (FP32 `kArWg=1024`, tuned `choose_ar_ctas`, relaxed poll): `item2a_ctest.log`, `item2a_greedy48_tp{1,2}.err`, `item2a_profile_tp2_{nomtp,df2}.log`, `item2_bench_tp2_{none,dflash}.log`
- Item 2b (BF16 partials experiment — reverted): `item2b_test_tp2.log`, `item2b_greedy48_tp2.err`, `item2b_profile_tp2_{nomtp,df2}.log`

---

## 1. Per-Step All-Reduce Time Share (80× AR Microbenchmark, SYCL Command Graph)

Standalone dual-GPU SYCL graph benchmark running 80 consecutive `allreduce_gr_write` kernels (= 1 full decode/verify step, averaged over 30 reps after 5 warmup reps):

| `T` (FP32 / BF16 payload) | Barrier Floor (`0 B`) | Baseline FP32 (`wg=256`, old `ctas`) | **Tuned FP32 (`clean_f32`)** | Best BF16 Wire (`bf16_wire`) | 80× AR Share of TP2 Step (Before → After) |
|---|---:|---:|---:|---:|---|
| **`T=1`** (`8 KB` / `4 KB`) | `323.3 us` (`4.04 us/AR`) | `574.9 us` (`ctas=1`) | **`374.9 us`** (`ctas=1, wg=1024`, `-34.8%`) | `422.6 us` (`ctas=1, wg=1024`) | `7.7%` → **`5.1%`** *(of TP2 `--no-mtp`)* |
| **`T=2`** (`16 KB` / `8 KB`) | `250.9 us` (`3.14 us/AR`) | `578.2 us` (`ctas=1`) | **`441.0 us`** (`ctas=1, wg=1024`, `-23.7%`) | `465.5 us` (`ctas=1, wg=512`) | `5.5%` → **`4.4%`** *(of TP2 DF2)* |
| **`T=4`** (`32 KB` / `16 KB`) | `249.8 us` (`3.12 us/AR`) | `774.9 us` (`ctas=2`) | **`575.3 us`** (`ctas=1, wg=1024`, `-25.8%`) | `629.1 us` (`ctas=2, wg=512`) | `6.3%` → **`4.8%`** *(of TP2 DF2)* |
| **`T=8`** (`64 KB` / `32 KB`) | `250.5 us` (`3.13 us/AR`) | `1,139.3 us` (`ctas=2`) | **`848.1 us`** (`ctas=1, wg=1024`, `-25.6%`) | `824.2 us` (`ctas=2, wg=512`) | `7.4%` → **`5.7%`** *(of TP2 DF2)* |
| **`T=16`** (`128 KB` / `64 KB`) | `250.0 us` (`3.12 us/AR`) | `1,973.8 us` (`ctas=8`) | **`1,264.6 us`** (`ctas=2, wg=1024`, `-35.9%`) | `1,228.4 us` (`ctas=4, wg=512`) | — |

### Why `ctas=1, wg=1024` Won
- Every additional CTA adds another PCIe system-scope flag store + spin-poll + L1 invalidation across the PCIe root complex (at `T=1`, `ctas=8` took `1,255 us` vs `375 us` for `ctas=1`).
- Increasing workgroup size from `256` to `1024` threads (`64` subgroups per WG) doubles/quadruples in-flight PCIe posted writes within a **single** CTA barrier.
- Removing the redundant `atomic_fence(release, system)` inside `st_release_sys` (already issued by all threads before `group_barrier`) and replacing per-spin-iteration `ld_acquire_sys` (which invalidated L1 on every poll loop iteration) with `ld_relaxed_sys` + a single post-barrier `atomic_fence(acquire, system)` saved ~`130 us/step` at `T=1`.

---

## 2. BF16 Partial Payloads vs FP32 Partials (Item 2b — Tested & Reverted)

Tested switching `gdn`, `qsa`, and `moe` TP2 decode partials in `src/model/forward.cpp` from `partial_f32` + `allreduce_gr_write_f32` to `partial_bf16` + `allreduce_gr_write_bf16` (with FP32 accumulation in `launch_ar_gr_write<__nv_bfloat16>`):

- **Numerics impact (synthetic single-AR, `N = 1,310,720`, `N(0,1)`):** `max_abs_err = 0.019243`, `rel_l2 = 0.001662` vs FP32 partials (zero error on FP32 path).
- **TP2 `test_tp2` & 48-token greedy parity:** Passed `test_tp2` and matched 48-token greedy TP2 output on the test prompt.
- **Measured speed (Item 2a FP32 vs Item 2b BF16):**
  - TP2 `T=1` (`--no-mtp`): `7,410.06 us` (FP32) vs `7,502.95 us` (BF16) — **BF16 was `+92.9 us` slower**.
  - TP2 `T=1` (DF2): `8,733.47 us` (FP32) vs `8,822.19 us` (BF16) — **BF16 was `+88.7 us` slower**.
  - TP2 `T=8` (DF2): `14,865.10 us` (FP32) vs `14,928.97 us` (BF16) — **BF16 was `+63.9 us` slower**.
- **Decision:** Reverted BF16 partials; kept bit-identical FP32 partials (`Item 2a`), which is both faster across all decode/verify widths and introduces zero quantization error.

---

## 3. All-Reduce Fusion / Removal Analysis (Item 2c)

All 80 per-step all-reduces in `src/model/forward.cpp` (30 GDN `out_proj` + 10 QSA `o_proj` + 40 MoE `down_proj`) are separated by nonlinear `gr_norm` (`RMSNorm` over all `4 × 2048` residual stream channels) before the immediately following sub-layer (or `final_mixer` after layer 39). None of the 80 reduction barriers can be algebraically eliminated without changing model mathematics. In `gather_logits_hi_f32`, halving PCIe barrier CTAs from `kCopyCtas=8, kWg=256` to `kCopyCtas=4, kWg=512` (same 2048 threads) with cleaned system fences reduced final logit-gather sync overhead.

---

## 4. End-to-End Before → After (`qwengine-profile` & `qwengine-bench`, Item 2a Committed)

| Benchmark / Command | Before (`2c62b2b`) | After (Item 2a) | Delta |
|---|---:|---:|---:|
| `qwengine-profile --tp 2 --no-mtp` (`T=1`) | `7,507.97 us` (`133.19 tok/s`) | **`7,410.06 us` (`134.95 tok/s`)** | **`-97.9 us` (`+1.3%`)** |
| `qwengine-profile --tp 2 --dflash-dir` (`T=1`) | `8,840.41 us` (`113.12 tok/s`) | **`8,733.47 us` (`114.50 tok/s`)** | **`-106.9 us` (`+1.2%`)** |
| `qwengine-profile --tp 2 --dflash-dir` (`T=2`) | `10,421.29 us` (`95.96 steps/s`) | **`10,136.89 us` (`98.65 steps/s`)** | **`-284.4 us` (`+2.8%`)** |
| `qwengine-profile --tp 2 --dflash-dir` (`T=4`) | `12,304.70 us` (`81.27 steps/s`) | **`11,903.82 us` (`84.01 steps/s`)** | **`-400.9 us` (`+3.4%`)** |
| `qwengine-profile --tp 2 --dflash-dir` (`T=8`) | `15,349.14 us` (`65.15 steps/s`) | **`14,865.10 us` (`67.27 steps/s`)** | **`-484.0 us` (`+3.3%`)** |
| `qwengine-bench --tp 2 --spec none` (`pp512+tg128`) | `132.1 tok/s` (`1,846.1 pp`) | **`134.59 tok/s` (`1,870.3 pp`)** | **`+2.5 tok/s` (`+1.9%`)** |

**Verification gates:** `ctest` **6/6 passed** (`4.04 s`); greedy 48-token TP1 and TP2 parity **EXACT MATCH** vs baseline.
