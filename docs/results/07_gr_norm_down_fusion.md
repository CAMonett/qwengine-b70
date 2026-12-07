# Optimization 1 (Item 7): Fused `gr_norm_down` Kernel (`src/kernels/gr/sycl/gr_sycl.cpp`)

Driven by Item 1's bandwidth-vs-peak ranking (#2 gap to peak: `gr_down` × 80 calls/token, completely unsharded in TP2, reading `178 MB/tok` at `~129 GB/s` / `21%` of the B70's `608 GB/s` peak).

## Root Cause

Previously `gr_norm_down` in `src/kernels/gr/sycl/gr_sycl.cpp` was unfused, dispatching `gr_norm` (1 WG of 256 threads per token) followed by `linear_fp8(256, 8192, SiluQuarter)` (`ks16_r1` Split-K + reduction) — 240 separate kernel launches per decode token across the 80 attention/MLP GR gates.

## Change (`src/kernels/gr/sycl/gr_sycl.cpp`)

Added `launch_gr_norm_down_fused<RowsPerWg, Inject>` for `1 <= tokens <= 3`:
- **Single kernel launch** replacing `gr_norm` + `linear_fp8` (eliminates 80+ kernel launches and the global `Xn` write->read round-trip for the down-projection).
- **Zero `Xn` SLM:** Down WGs (`64` WGs × `4` rows at `T=1`; `32` WGs × `8` rows at `T=2,3`, `256` threads = 16 SG16s/WG) compute RMSNorm `rs[0..3]` in Pass 1 and materialize BF16-rounded `Xn` directly in registers in Pass 2.
- **Bit-exact `ks16_r1` K-partitioning (`uint4` 16B loads):** Subgroup `sg_id` (`0..15`) handles `c = half * 4096 + sg_id * 256 + lane * 16` (`half = 0, 1`), using `acc16_fp8_f32_exact` and sequential 16-SG SLM reduction — matching unfused `gr_norm + linear_fp8(ks16_r1)` FP32 accumulation order bit-for-bit.
- **4 balanced helper WGs (`Inject=true`):** Each helper WG writes 1 stream (`4 KB`) of global `Xn` and computes 1 row (`16 KB`) of `inject`, eliminating the single-WG `64 KB` straggler.
- **`tokens >= 4`:** Keeps `gr_norm + linear_fp8` (XMX DPAS wins on cold GDDR6 at `T >= 4`: `14,343 us` vs `14,521 us` at TP1 DF2 `T=4`).

## Cold-GDDR6 Microbenchmark Sweep (`32 MB` rotating banks, `opt7_gr_norm_down_v3_sweep.log`)

| `T` | Baseline Unfused (`us/call`, `×80`) | Best Fused Register-Direct (`us/call`, `×80`) | Achieved BW | `rel_err` vs Unfused |
|---:|---:|---:|---:|---:|
| 1 | `18.06 us` (`1,444.6 us`) | `r4 (64w)`: **`10.79 us`** (`863.4 us`) | `206.2 GB/s` | `0.00e+00` |
| 2 | `20.59 us` (`1,647.5 us`) | `r8 (32w)`: **`12.91 us`** (`1,032.9 us`) | `172.3 GB/s` | `0.00e+00` |
| 3 | `16.13 us` (`1,290.5 us`) | `r8 (32w)`: **`8.52 us`** (`681.9 us`) | `261.0 GB/s` | `0.00e+00` |
| 4 | `11.75 us` (`939.8 us`) | `r16 (16w)`: `11.11 us` (`888.9 us`) *(XMX won end-to-end)* | `200.3 GB/s` | `0.00e+00` |
| 8 | `16.49 us` (`1,319.2 us`) | `r16 (16w)`: `19.84 us` (`1,586.8 us`) *(XMX wins)* | `112.2 GB/s` | `0.00e+00` |

*(SLM-`Xn` variants were also tested in `opt7_gr_norm_down_v2_sweep.log` and rejected: `16–64 KB` SLM per WG severely reduced Xe2 occupancy, slowing `T=1` to `31.7–45.6 us/call`.)*

## End-to-End Before (`862eeeb`) -> After (Same CLI)

| Benchmark | Before (`862eeeb`) | After (fused `gr_norm_down`) | Delta | Log |
|---|---:|---:|---:|---|
| `qwengine-profile` TP1 `--no-mtp` `T=1` | `8,477.38 us` (`117.96 tok/s`) | **`8,184.97 us` (`122.18 tok/s`)** | **`-292.4 us` (`+3.6%`)** | `docs/results/logs/opt7c_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 `03a+10a` `T=1` | `1,374.7 us` (`683.0 + 691.7`) | **`1,056.5 us` (`522.7 + 533.8`)** | **`-318.2 us` (`-23.1%`)** | `docs/results/logs/opt7c_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 DF2 `T=1 / 2 / 3 / 4` | `9,736 / 11,609 / 13,171 / 14,364 us` | **`9,420 / 11,451 / 12,998 / 14,343 us`** | **`-316 / -158 / -173 / -21 us`** | `docs/results/logs/opt7c_profile_tp1_df2.log` |
| `qwengine-profile` TP2 `--no-mtp` `T=1` | `7,354.70 us` (`135.97 tok/s`) | **`6,947.82 us` (`143.93 tok/s`)** | **`-406.9 us` (`+5.9%`)** | `docs/results/logs/opt7c_profile_tp2_nomtp.log` |
| `qwengine-profile` TP2 DF2 `T=1 / 2 / 3` | `8,672 / 10,014 / 11,454 us` | **`8,281 / 9,655 / 11,233 us`** | **`-391 / -359 / -221 us`** | `docs/results/logs/opt7c_profile_tp2_df2.log` |
| `qwengine-bench` TP1 `--spec none` `pp512+tg128` | `114.95 ± 0.13 tok/s` | **`118.54 ± 5.14 tok/s`** | **`+3.59 tok/s`** | `docs/results/logs/opt7c_bench_tp1_none.log` |
| `qwengine-bench` TP2 `--spec none` `pp512+tg128` | `134.89 ± 0.05 tok/s` | **`143.01 ± 0.22 tok/s`** | **`+8.12 tok/s` (`+6.0%`)** | `docs/results/logs/opt7c_bench_tp2_none.log` |

## Verification Gate

- `ctest 6/6`: **PASS** (`32.48 s`, `docs/results/logs/opt7c_ctest.log`)
- Greedy 48-token parity TP1 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt7c_greedy48_tp1.err`)
- Greedy 48-token parity TP2 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt7c_greedy48_tp2.err`)
