# Optimization 2 (Item 8): NVFP4 MoE Decode Kernels (`src/kernels/moe/sycl/moe_sycl.cpp`)

Driven by Item 1's bandwidth-vs-peak ranking (#1 worst gap to peak: `14_moe_down_x40` at `174 GB/s` / `28.7%` of peak; #3: `13_moe_up_x40` at `281 GB/s` / `46.2%` of peak; together `32.5%` of total TP1 `T=8` DFlash2 verify time).

## Root Causes

1. **`launch_moe_down_decode` at `M=1`:** Launched `512` WGs (`kChPerWg=4`, `kExpPar=2`, `128` threads) with `ybuf` SLM and two `group_barrier`s; each SG16 processed 4 sequential dependent experts (`u += 2`) issuing one `uint4`/`uint2` load at a time with zero cross-expert memory ILP.
2. **`launch_moe_down_decode` at `M=2..8`:** Every one of the `512` WGs ran a serial `while (rem != 0)` deduplication loop in `sg_id == 0` (`25–48` sequential `sg16_bit_or` reductions per WG), used dynamic `acc[MaxM]` array indexing causing Xe2 GRF spills, and ran a cross-SG combine barrier.
3. **`launch_moe_up_decode` at TP1 `M=1`:** Launched `1` output channel per SG16 (`1,024` WGs × `64` threads), loading `x` (`4 KiB`) independently for every 2 rows (`gate`, `up`) instead of reusing `x` across 2 channels (4 rows).

## Changes (`src/kernels/moe/sycl/moe_sycl.cpp`)

- **`launch_moe_down_decode` (`MaxM == 1`):** Replaced the SLM/2-barrier `ExpPar=2` loop with a **zero-SLM, zero-barrier** kernel (`kChPerWg=8`, `256` WGs × `128` threads) that batches `2` expert weight/scale loads in flight per SG16 and accumulates `wts[u] * val` directly in registers in exact `u = 0..7` order.
- **`launch_moe_down_decode` (`MaxM > 1`, `M=2..8`):**
  - Switched geometry to **`kChPerWg=16, ExpPar=1`** (`128` WGs × `256` threads = `16` SG16s/WG; 4× fewer dedup workgroups).
  - Replaced the serial `while`-loop dedup with an **O(1) parallel 64-thread SLM + `sycl::popcount` dedup** across the first 4 SG16s.
  - Added scalar-register **`dot32_nvfp4_bf16_2tok` / `dot16_nvfp4_bf16_2tok`** and zero-spill weight-reusing `3+`-slot loops (exact 1-token FP32 FMA order).
  - Because `ExpPar=1` gives each SG16 a private `ybuf` slice, replaced the final workgroup barrier with a subgroup-only `sycl::group_barrier(sg)` and parallel `lane < M` combine in exact `k = 0..7` order.
- **`launch_moe_up_decode` (`MaxM == 1`, TP1 `Inter == 512`):** Specialized to `kChPerSg=2, kChPerWg=8` (`64` threads/WG, `512` WGs), sharing one `x` load across 4 NVFP4 rows (`gate0, up0, gate1, up1`). *(Note: an experimental 3+-slot weight-caching array in `M=2..8` `moe_up_decode` caused AOT `bmg_g31` register spills on real `T=3..8` routing and was reverted to the spill-free `dot32_nvfp4_gate_up_mtok` loop.)*

## Cold-GDDR6 Microbenchmark Sweep (`opt8_moe_decode_sweep.log`, `opt8_moe_down_fine_sweep.log`)

| Kernel & Shape | Baseline (`us/layer`, `×40`) | Selected Kernel (`us/layer`, `×40`) | Speedup | `rel_err` |
|---|---:|---:|---:|---:|
| `moe_down` TP1 `M=1` | `28.48 us` (`1,139.3 us`) | `noslm_c8_b2`: **`19.44 us`** (`777.7 us`) | **`1.46×`** | `0.00e+00` |
| `moe_down` TP1 `M=8` | `96.66 us` (`3,866.2 us`) | `c16_e1`: **`58.63 us`** (`2,345.3 us`) | **`1.65×`** | `0.00e+00` |
| `moe_down` TP2 `M=1` | `9.73 us` (`389.0 us`) | `noslm_c8_b2`: **`6.91 us`** (`276.5 us`) | **`1.41×`** | `0.00e+00` |
| `moe_down` TP2 `M=4` | `34.64 us` (`1,385.6 us`) | `c16_e1`: **`21.17 us`** (`846.7 us`) | **`1.64×`** | `0.00e+00` |
| `moe_down` TP2 `M=8` | `65.40 us` (`2,615.9 us`) | `c16_e1`: **`37.41 us`** (`1,496.5 us`) | **`1.75×`** | `0.00e+00` |
| `moe_up` TP1 `M=1` | `39.09 us` (`1,563.7 us`) | `ch8_sg2`: **`38.04 us`** (`1,521.8 us`) | `1.03×` | `0.00e+00` |

## End-to-End Before (`3bddd3e`) -> After (Same CLI)

| Benchmark | Before (`3bddd3e`) | After (Opt 2 MoE) | Delta (vs `3bddd3e`) | Cumulative vs `2c62b2b` | Log |
|---|---:|---:|---:|---:|---|
| `qwengine-profile` TP1 `--no-mtp` `T=1` | `8,184.97 us` (`122.18 tok/s`) | **`8,071.86 us` (`123.89 tok/s`)** | **`-113.1 us` (`+1.4%`)** | **`-518.1 us` (`+6.4%`)** | `docs/results/logs/opt8b_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 `14_moe_down` `T=1 / 4 / 8` | `927.0 / 1,989.1 / 3,360.8 us` | **`754.9 / 1,523.7 / 2,402.6 us`** | **`-172 / -465 / -958 us`** | **`-18.6% / -23.4% / -28.5%`** | `opt8b_profile_tp1_{nomtp,df2}.log` |
| `qwengine-profile` TP1 `13_moe_up` `T=1` | `1,174.6 us` | **`1,130.4 us`** | **`-44.2 us` (`-3.8%`)** | — | `docs/results/logs/opt8b_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 DF2 `T=1 / 2 / 4 / 8` | `9,420 / 11,451 / 14,343 / 18,583 us` | **`9,299 / 11,147 / 13,838 / 17,535 us`** | **`-121 / -304 / -505 / -1,048 us`** | **`-1,090 us` at `T=8` (`53.7 -> 57.0 steps/s`)** | `docs/results/logs/opt8b_profile_tp1_df2.log` |
| `qwengine-profile` TP2 `--no-mtp` `T=1` | `6,947.82 us` (`143.93 tok/s`) | **`6,877.85 us` (`145.39 tok/s`)** | **`-70.0 us` (`+1.0%`)** | **`-630.1 us` (`+9.2%`)** | `docs/results/logs/opt8b_profile_tp2_nomtp.log` |
| `qwengine-profile` TP2 DF2 `T=1 / 2 / 4 / 8` | `8,281 / 9,655 / 11,871 / 14,812 us` | **`8,207 / 9,390 / 11,418 / 14,091 us`** | **`-74 / -265 / -453 / -721 us`** | **`-1,258 us` at `T=8` (`65.15 -> 70.97 steps/s`, `+8.9%`)** | `docs/results/logs/opt8b_profile_tp2_df2.log` |
| `qwengine-bench` TP2 `--spec none` `pp512+tg128` | `143.01 ± 0.22 tok/s` | **`145.10 ± 0.01 tok/s`** | **`+2.09 tok/s`** | **`+13.0 tok/s` (`+9.8%` vs `132.1`)** | `docs/results/logs/opt8b_bench_tp2_none.log` |

## Verification Gate

- `ctest 6/6`: **PASS** (`32.65 s`, `docs/results/logs/opt8b_ctest.log`)
- Greedy 48-token parity TP1 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt8b_greedy48_tp1.err`)
- Greedy 48-token parity TP2 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt8b_greedy48_tp2.err`)
