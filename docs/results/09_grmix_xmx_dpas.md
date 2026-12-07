# Optimization 3 (Item 9): Fused XMX DPAS `GrMix` Epilogue (`src/kernels/linear/sycl/linear_sycl.cpp`)

Targets `03b_attn_gr_up_x40 + 10b_mlp_gr_up_x40` (`N=8192, K=256` FP8, 80 calls/step, completely unsharded in TP2 — `1,575 us` at `T=8`, `11.2%` of the entire TP2 `T=8` DFlash2 verify step).

## Root Cause

`launch_sg16_gemv` excluded `LinearEpilogue::GrMix` from the XMX DPAS path (`ep.kind != LinearEpilogue::GrMix`), forcing `T=3..16` through scalar `launch_grmix_gemv`, which re-decoded all 64 FP8 weights per lane `T` times inside the token loop (`126 GB/s` at `T=8`).

## Change (`src/kernels/linear/sycl/linear_sycl.cpp`)

Added `LinearEpilogue::GrMix` directly inside `launch_xmx_rowwise_n16_k128<IsFp8, MBlocks>` and enabled it for `T >= 3` (`(n % 16) == 0 && (k % 128) == 0`):
- Each `16`-column XMX tile naturally holds `4` output `d`-channels × all `4` consecutive streams (`s = lane & 3`).
- After the existing 8-way K-split reduction in `sC`, each lane computes `sigmoid_f(val) * xn[t, s, d]` and reduces the 4 streams inside the same SG16 via two `permute_group_by_xor(sg, contrib, 1/2)` shuffles — **zero extra barriers, zero extra SLM, zero extra kernel launches**.
- Only 2 K-tile iterations (`K=256 / 128`) per `8×16` DPAS tile. `T=1..2` stay on `launch_grmix_gemv`.

## Cold-GDDR6 Microbenchmark Sweep (`opt9_grmix_xmx_sweep.log`, `32 MB` rotating banks)

| `T` | `baseline_grmix` (`us/call`, `×80`) | `xmx_grmix_n16_k128` (`us/call`, `×80`) | Achieved BW | `rel_err` |
|---:|---:|---:|---:|---:|
| 1 | **`10.15 us`** (`811.9 us`) | `14.56 us` (`1,164.4 us`) | `144.1 GB/s` | `0.00e+00` |
| 2 | **`11.87 us`** (`949.2 us`) | `14.86 us` (`1,188.5 us`) | `141.2 GB/s` | `0.00e+00` |
| 3 | `14.72 us` (`1,177.7 us`) | **`14.43 us`** (`1,154.2 us`) | `145.4 GB/s` | `0.00e+00` |
| 4 | `14.73 us` (`1,178.6 us`) | **`12.85 us`** (`1,028.1 us`) | `163.2 GB/s` | `5.25e-14` |
| 6 | `17.76 us` (`1,420.9 us`) | **`13.36 us`** (`1,069.0 us`) | `156.9 GB/s` | `4.55e-14` |
| 8 | `16.64 us` (`1,331.3 us`) | **`6.82 us`** (`545.5 us`, **`2.44×`**) | **`307.5 GB/s`** | `1.14e-07` |

## End-to-End Before (`1de446c`) -> After (Same CLI)

| Benchmark | Before (`1de446c`) | After (XMX `GrMix`) | Delta (vs `1de446c`) | Cumulative vs `2c62b2b` | Log |
|---|---:|---:|---:|---:|---|
| `qwengine-profile` TP1 `03b+10b` `T=8` | `1,575.0 us` (`787.5 + 787.5`) | **`1,231.2 us` (`635.6 + 595.6`)** | **`-343.8 us` (`-21.8%`)** | — | `docs/results/logs/opt9_profile_tp1_df2.log` |
| `qwengine-profile` TP1 DF2 `T=4 / 6 / 7 / 8` | `13,838 / 15,745 / 16,715 / 17,535 us` | **`13,647 / 15,369 / 16,273 / 17,176 us`** | **`-191 / -377 / -442 / -359 us`** | **`-1,449 us` at `T=8` (`53.7 -> 58.2 steps/s`)** | `docs/results/logs/opt9_profile_tp1_df2.log` |
| `qwengine-profile` TP2 DF2 `T=4 / 5 / 6 / 7 / 8` | `11,418 / 12,150 / 12,735 / 13,543 / 14,091 us` | **`11,224 / 11,923 / 12,400 / 13,090 / 13,615 us`** | **`-194 / -227 / -335 / -453 / -476 us`** | **`-1,735 us` at `T=8` (`65.15 -> 73.45 steps/s`, `+12.7%`)** | `docs/results/logs/opt9_profile_tp2_df2.log` |
| `qwengine-profile` TP2 `--no-mtp` `T=1` | `6,877.9 us` (`145.39 tok/s`) | `6,873.7 us` (`145.48 tok/s`) | unchanged (`T=1` path untouched) | `-634 us` (`+9.2%`) | `docs/results/logs/opt9_profile_tp2_nomtp.log` |

## Verification Gate

- `ctest 6/6`: **PASS** (`33.84 s`, `docs/results/logs/opt9_ctest.log`)
- Greedy 48-token parity TP1 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt9_greedy48_tp1.err`)
- Greedy 48-token parity TP2 vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt9_greedy48_tp2.err`)
