# Optimization 4 (Item 10): Fused GDN Decode & Verify Kernels (`src/kernels/gdn/sycl/gdn_sycl.cpp`)

Targets `05_gdn_conv_rec_norm_x30` (30 GDN layers/step: previously 4 kernel launches per layer = 120 launches/step: `gdn_conv_{decode,record}` -> `gdn_gating` -> `gdn_recurrent_{decode,record}` -> `gdn_out_norm`).

## Root Cause

1. **Launch & synchronization overhead:** Every GDN layer dispatched `gdn_gating` (32/16 tiny scalar outputs), `gdn_recurrent_{decode,record}` (8 state-tile WGs per value head), and `gdn_out_norm` as 3 separate kernels, writing and re-reading `g`, `beta`, and `core` (`[T][4096/tp]`) through global memory (`60` extra launches/step across 30 layers).
2. **Redundant `q`/`k` L2-norm work:** Splitting each value head across 8 state tiles (`kStateTiles = 8`) forced all 8 WGs × 8 subgroups = `64` SG16s per head to redundantly load and L2-normalize the same `q` and `k` vectors on every token.
3. **Scalar verify record writes:** `launch_rec_record` copied `key_rec` and `val_rec` one BF16 element at a time.

## Changes

- **`src/kernels/gdn/gdn.h` / `src/kernels/gdn/recurrent.cu`:** Added backend-agnostic `gdn_recurrent_norm_decode` and `gdn_recurrent_norm_record` declarations (CUDA path delegates to the existing staged `gdn_gating` + `gdn_recurrent_*` + `gdn_out_norm` using caller-provided scratch buffers).
- **`src/kernels/gdn/sycl/gdn_sycl.cpp`:** Implemented single-workgroup head-fused `launch_rec_norm_decode<TP>` (`T=1`) and `launch_rec_norm_record<TP>` (`1 <= T <= 16`):
  - **1 WG of 64 SG16s (`1,024` threads) per value head:** Each SG owns `2` `dv` rows and each lane owns `8` key columns, reusing `load_state_2x8`, `step_state_2x8`, `query_state_2x8`, and `store_state_2x8` for bit-exact FP32 recurrence.
  - **Decode (`T=1`):** SG 0 and SG 1 L2-normalize `k` and `q` into SLM once per head while gating (`g`, `alpha`, `beta`) runs inline and state loads hide latency; recurrence writes BF16 `core` to SLM (`256 B`); SG 0 runs exact `gdn_out_norm` directly from SLM and writes `out` via `uint4`.
  - **Verify (`1 <= T <= 16`):** Only **2 workgroup barriers total** regardless of `T` (zero barriers inside the token loop):
    - *Phase 1 (parallel across `2*T` SGs):* SGs `0..T-1` vectorized-copy (`uint4`) `key_rec`/`val_rec` and L2-normalize `k[t]` into SLM (`s_k`); SGs `T..2T-1` L2-normalize `q[t]` into SLM (`s_q`); lanes `0..T-1` compute `g[t], alpha[t], beta[t]` and write `gate_rec`.
    - *Phase 2 (barrier-free loop `t = 0..T-1`):* All 64 SGs step their register-resident `state[2][8]` and store BF16 `s_core[t][dv]`.
    - *Phase 3 (parallel across `T` SGs):* SGs `0..T-1` execute exact gated RMSNorm (`gdn_out_norm`) from `s_core` and write `out[t]` via `uint4`.
  - *(An experimental 1-kernel fusion pulling `conv_record` into 3 SG16s with per-token barriers was tested in `opt10_gdn_fused_v2_sweep.log` and rejected: serializing conv+norm across barriers slowed TP2 `T=8` from `410 us` to `905 us`.)*
- **`src/model/forward.cpp` (`Forward::gdn`) & `apps/profile/qwengine_profile.cpp`:** Wired `Pass::Decode` and `Pass::Verify` to `gdn_recurrent_norm_decode` / `gdn_recurrent_norm_record`, removing `gdn_gating` from both `aux` and main streams and removing the separate `gdn_out_norm` launch on decode/verify (`Pass::Prefill` unchanged).

## Cold-GDDR6 Microbenchmark Sweep (`opt10_gdn_fused_v3_sweep.log`, 30 layers = 60 MB TP1 / 30 MB TP2)

| Config | `T` | Baseline 4-kernel (`×30`) | `conv + fused_wg1024` 2-kernel (`×30`) | Delta | `rel_err` |
|---|---:|---:|---:|---:|---:|
| TP1 | 1 | `607.0 us` (`20.23 us/L`) | **`574.2 us`** (`19.14 us/L`) | **`-32.8 us` (`-5.4%`)** | `0.00e+00` |
| TP1 | 4 | `827.1 us` (`27.57 us/L`) | **`505.6 us`** (`16.85 us/L`) | **`-321.5 us` (`-38.9%`)** | `0.00e+00` |
| TP1 | 8 | `946.0 us` (`31.53 us/L`) | **`511.5 us`** (`17.05 us/L`) | **`-434.5 us` (`-45.9%`)** | `0.00e+00` |
| TP2 | 1 | `292.0 us` (`9.73 us/L`) | **`214.7 us`** (`7.16 us/L`) | **`-77.3 us` (`-26.5%`)** | `0.00e+00` |
| TP2 | 4 | `310.2 us` (`10.34 us/L`) | **`254.4 us`** (`8.48 us/L`) | **`-55.8 us` (`-18.0%`)** | `0.00e+00` |
| TP2 | 8 | `409.5 us` (`13.65 us/L`) | **`349.8 us`** (`11.66 us/L`) | **`-59.7 us` (`-14.6%`)** | `0.00e+00` |

## End-to-End Before (`4ce96ae`) -> After (Same CLI)

| Benchmark | Before (`4ce96ae`) | After (Opt 4 GDN) | Delta (vs `4ce96ae`) | Cumulative vs `2c62b2b` | Log |
|---|---:|---:|---:|---:|---|
| `qwengine-profile` TP1 `--no-mtp` `T=1` | `8,075.78 us` (`123.83 tok/s`) | **`7,971.91 us` (`125.44 tok/s`)** | **`-103.9 us` (`+1.3%`)** | **`-618.1 us` (`+7.8%` vs `116.4`)** | `docs/results/logs/opt10_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 `05_gdn` `T=1 / 4 / 8` | `576.6 / 772.7 / 943.8 us` | **`524.0 / 554.2 / 648.4 us`** | **`-52.6 / -218.5 / -295.4 us`** | **`-9.1% / -28.3% / -31.3%`** | `opt10_profile_tp1_{nomtp,df2}.log` |
| `qwengine-profile` TP1 DF2 `T=2 / 4 / 8` | `11,144 / 13,647 / 17,176 us` | **`10,995 / 13,530 / 16,899 us`** | **`-149 / -117 / -277 us`** | **`-1,726 us` at `T=8` (`53.7 -> 59.2 steps/s`)** | `docs/results/logs/opt10_profile_tp1_df2.log` |
| `qwengine-profile` TP2 `--no-mtp` `T=1` | `6,873.66 us` (`145.48 tok/s`) | **`6,779.09 us` (`147.51 tok/s`)** | **`-94.6 us` (`+1.4%`)** | **`-728.9 us` (`+10.7%` vs `7,508 us`)** | `docs/results/logs/opt10_profile_tp2_nomtp.log` |
| `qwengine-profile` TP2 DF2 `T=1 / 2 / 4 / 8` | `8,204 / 9,390 / 11,224 / 13,615 us` | **`8,107 / 9,142 / 11,013 / 13,295 us`** | **`-97 / -248 / -211 / -320 us`** | **`-2,054 us` at `T=8` (`65.15 -> 75.22 steps/s`, `+15.5%`)** | `docs/results/logs/opt10_profile_tp2_df2.log` |
| `qwengine-bench` TP1 `--spec none` `pp512+tg128` | `118.54 ± 5.14 tok/s` *(at `3bddd3e`)* | **`125.09 ± 0.09 tok/s`** | — | **`+12.3 tok/s` (`+10.9%` vs `112.8`)** | `docs/results/logs/opt10_bench_tp1_none.log` |
| `qwengine-bench` TP2 `--spec none` `pp512+tg128` | `145.10 ± 0.01 tok/s` *(at `1de446c`)* | **`147.40 ± 0.13 tok/s`** | **`+2.30 tok/s` (`+1.6%`)** | **`+15.3 tok/s` (`+11.6%` vs `132.1`)** | `docs/results/logs/opt10_bench_tp2_none.log` |
| `qwengine-bench` TP2 `--spec dflash` `pp512+tg128` | `128.09 ± 0.02 tok/s` (`0.79` a/r) | **`129.80 ± 0.28 tok/s` (`0.79` a/r)** | **`+1.71 tok/s` (`+1.3%`)** | — | `docs/results/logs/opt10_bench_tp2_dflash.log` |

## Verification Gate

- `ctest 6/6`: **PASS** (`33.17 s`, `docs/results/logs/opt10_ctest.log`)
- Greedy 48-token parity TP1 (`--spec none`) vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt10_greedy48_tp1.err`)
- Greedy 48-token parity TP2 (`--spec none`) vs `2c62b2b`: **EXACT MATCH** (`docs/results/logs/opt10_greedy48_tp2.err`)
- Greedy 48-token parity TP2 (`--spec dflash`) vs `2c62b2b` TP2 `--spec none`: **EXACT MATCH** (`docs/results/logs/opt10_greedy48_tp2_df2.err`)
