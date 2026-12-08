# Optimization 6 (Item 12): Fused `moe_shared` (`moe_up_shared` + `moe_down_shared`) & `gr_up` Ceiling Analysis

Targets the remaining two items in the near-peer Battlemage decode/verify pass:
1. **`12_moe_shared_x40`** (`shared_gate_up` + `shared_down` across 40 MoE layers/step: `711.5 us` at `T=1`, `842.2 us` at `T=4`, `957.4 us` at `T=8` serialized; already TP2-sharded in `src/model/weights.cpp`).
2. **`03b_attn_gr_up_x40 + 10b_mlp_gr_up_x40`** (`80×` `8192×256` FP8 `GrMix` GEMV/GEMM across 40 layers/step).

## 1. `moe_shared` Fusion (`src/kernels/moe/sycl/moe_sycl.cpp`, `src/model/forward.cpp`)

### Root Causes
1. **Aux-stream barrier and launch overhead:** `Forward::moe` previously forked `aux_stream`, launched `shared_gate_up` (`SwiGlu`) and `shared_down` (`SharedScale`), launched `moe_up_decode` on the main stream, joined `aux_stream`, and launched `moe_down_{combine,partial}_decode` (`4` kernel launches + `4` stream fork/join events per layer = `160` launches + `160` barriers/step).
2. **`y_shared` global round-trip:** `shared_down` materialized `y_shared[T][2048]` FP32 to GDDR6 (`40×` write + read), only for `moe_down_decode` to immediately add `y_shared[ch]` into the routed expert sum.
3. **Balanced WG sizing for heterogeneous fusion:** On TP1 `M=1`, each routed NVFP4 workgroup (`4` SG16s × `2` channels = `8` channels/WG) reads `4 KB` of NVFP4 weights/WG. Naively placing `shared_gate_up` on a single `grp0 == 0` slice (`2` FP8 channels/SG16 = `8 KB`/WG) created a `2×` slower heterogeneous wave (`13_moe_up_shared_x40 = 1,576 us`, regressing TP1 `T=1` by `+65 us`). Splitting `shared_gate_up` across `grp0 ∈ {0, 1}` (`10 × 64` WGs, `1` FP8 channel/SG16 = `4 KB`/WG, identical to NVFP4 WGs) eliminated the heterogeneous tail (`1,576 -> 1,399 us`, `-177 us`) and turned TP1 `T=1` into a `-102 us` net win.

### Changes
- **`src/kernels/moe/moe.h` & `src/kernels/moe/sycl/moe_sycl.cpp`:**
  - Templated `launch_moe_up_decode<Inter, MaxM, FuseShared>` and implemented **`moe_up_shared_decode`**: fuses FP8 `shared_gate_up` + SwiGLU into the same launch as routed NVFP4 `moe_up` (`10 × 64` balanced `4 KB/WG` grid for TP1 `M=1`; `9 × 64` grid for TP2 `M=1` and `M=2..8`). Uses `KSplit=2` even/odd reduction and reverse-order FMA (`fma_e4m3x4_bf16x4_rev`) at `M=1` to match `launch_swiglu_gemv<true, 1, 2, 4>` bit-for-bit (`sh_bit_diffs=0`).
  - Templated `launch_moe_down_decode<Inter, MaxM, PartialOut, TPartial, FuseShared>` and implemented **`moe_down_shared_combine_decode`** (TP1) and **`moe_down_shared_partial_decode_f32`** (TP2): computes FP8 `shared_down` (`SharedScale`) inline per channel `ch`, eliminating both the `shared_down` launch and the `y_shared` global write/read. Uses `#pragma clang fp contract(off)` on the `M=1` `sum = sum + sigmoid(gate) * sv` accumulation so FP32 rounding matches the unfused path bit-for-bit (`rel_rmse=0`).
- **`src/model/forward.cpp` & `apps/profile/qwengine_profile.cpp`:** Wired SYCL decode/verify MoE (`!ctx_.dense_bf16 && ctx_.fp8_path != A8`) to `moe_up_shared_decode` + `moe_down_shared_{partial,combine}_decode` (removing `fork_aux`/`join_aux` barriers from all 40 MoE layers) and updated the SYCL breakdown labels to `13_moe_up_shared_x40` and `14_moe_down_shared_x40`.
- **`tests/test_nvfp4_moe.cu`:** Added `test_moe_shared_fused` checking TP1 and TP2 across `M ∈ {1, 4, 8}` against the unfused path (`sh_bit_diffs=0`, `rel_rmse=0` at `M=1`, `<= 8.3e-8` at `M=4, 8`).

## 2. `gr_up` (`80× 8192×256` FP8 `GrMix`) Ceiling & TP2 Sharding Evaluation (No Code Change)

Microbenchmarked on dual Intel Arc Pro B70 (`bmg_g31`, cold GDDR6, SYCL graph, `80` projections = `167.8 MB` FP8 weights):
- **Pure GDDR6 bandwidth ceiling:**
  - Full unsharded (`N=8192`, `167.8 MB`): **`407.4 us`** (`411.8 GB/s`).
  - Half sharded (`N=4096`, `83.9 MB`): **`256.1 us`**.
- **Existing unsharded kernel (`launch_grmix_gemv` / `launch_xmx_rowwise_n16_k128`):**
  - `T=1`: **`425 us`** (**`95.8%`** of pure GDDR6 ceiling).
  - `T=2 / 4 / 8`: **`486 / 540 / 591 us`**.
- **TP2 sharding rejected on PCIe P2P:**
  - `80×` dual-B70 PCIe P2P AllGather (`2 KB/rank` at `T=1`, `8 KB/rank` at `T=4`, `16 KB/rank` at `T=8`) measured **`320.4 / 306.2 / 330.3 us`** (`3.8–4.1 us/call`).
  - Total sharded cost (`259–296 us` compute + `306–330 us` P2P AllGather = **`580–627 us`**) is **`+155 us` slower at `T=1`** and **`+36 us` slower at `T=8`** than keeping `gr_up` replicated.
- **Lower-WG `T=1` kernel variant (`launch_grmix_fp8_t1_c2`, `64` WGs × `256` threads) rejected:**
  - Measured `-7 us` in isolated microbenchmark, passed all gates with `0` spills and exact parity, but regressed end-to-end `qwengine-profile` TP1 `T=1` by `+80 us` (`7,834 -> 7,914 us`, flat `-1 us` on TP2) due to reduced latency hiding on cold GDDR6 with `64` vs `256` WGs. Reverted; existing `launch_grmix_gemv` remains optimal.

## 3. End-to-End Results

### `qwengine-profile` (`--ctx 8192 --pos 256 --iters 5`)

| Benchmark | Baseline (`166e4a6`) | After Opt 5 (`a1d151b`) | After Opt 6 (`moe_shared`) | Opt 6 Delta | Cumulative vs `166e4a6` | Log |
|---|---:|---:|---:|---:|---:|---|
| TP2 `--no-mtp` `T=1` | `6,779.09 us` (`147.51 tok/s`) | `6,558.01 us` (`152.49 tok/s`) | **`6,448.93 us` (`155.06 tok/s`)** | **`-109.1 us` (`+2.57 tok/s`)** | **`-330.2 us` (`+7.55 tok/s`, `+5.1%`)** | `docs/results/logs/opt12_profile_tp2_nomtp.log` |
| TP2 DF2 `T=1` | `8,107.02 us` (`123.35 tok/s`) | `7,876.34 us` (`126.96 tok/s`) | **`7,776.73 us` (`128.59 tok/s`)** | **`-99.6 us`** | **`-330.3 us` (`+4.2%`)** | `docs/results/logs/opt12_profile_tp2_df2.log` |
| TP2 DF2 `T=2` | `9,142.38 us` (`109.38 st/s`) | `8,910.95 us` (`112.22 st/s`) | **`8,722.47 us` (`114.65 st/s`)** | **`-188.5 us`** | **`-419.9 us` (`+4.8%`)** | `docs/results/logs/opt12_profile_tp2_df2.log` |
| TP2 DF2 `T=4` | `11,013.30 us` (`90.80 st/s`) | `10,798.43 us` (`92.61 st/s`) | **`10,707.13 us` (`93.40 st/s`)** | **`-91.3 us`** | **`-306.2 us` (`+2.9%`)** | `docs/results/logs/opt12_profile_tp2_df2.log` |
| TP2 DF2 `T=8` | `13,295.08 us` (`75.22 st/s`) | `13,117.57 us` (`76.23 st/s`) | **`13,069.83 us` (`76.51 st/s`)** | **`-47.7 us`** | **`-225.3 us` (`+1.7%`)** | `docs/results/logs/opt12_profile_tp2_df2.log` |
| TP1 `--no-mtp` `T=1` | `7,971.91 us` (`125.44 tok/s`) | `7,833.56 us` (`127.66 tok/s`) | **`7,731.53 us` (`129.34 tok/s`)** | **`-102.0 us` (`+1.68 tok/s`)** | **`-240.4 us` (`+3.90 tok/s`, `+3.1%`)** | `docs/results/logs/opt12_profile_tp1_nomtp.log` |
| TP1 DF2 `T=1` | `9,828.39 us` (`101.75 tok/s`) | `9,395.01 us` (`106.44 tok/s`) | **`8,988.25 us` (`111.26 tok/s`)** | **`-406.8 us`** | **`-840.1 us` (`+9.3%`)** | `docs/results/logs/opt12_profile_tp1_df2.log` |
| TP1 DF2 `T=2 / 4 / 8` | `10,995 / 13,530 / 16,899 us` | `10,844 / 13,384 / 16,710 us` | **`10,655 / 13,316 / 16,757 us`** | **`-189 / -68 / +47 us`** | **`-339 / -214 / -142 us`** | `docs/results/logs/opt12_profile_tp1_df2.log` |
| TP1 serialized MoE (`12+13+14`) `T=1 / 4 / 8` | `2,604.7 / 4,623.1 / 7,007.8 us` | `2,604.7 / 4,623.1 / 7,007.8 us` | **`2,239.2 / 4,192.5 / 6,664.0 us`** | **`-365.5 / -430.6 / -343.8 us`** | **`-14.0% / -9.3% / -4.9%`** | `opt12_profile_tp1_{nomtp,df2}.log` |

### `qwengine-bench` (`pp512+tg128`, 3 reps + 1 warmup, `--no-vision`)

| Config | Baseline (`166e4a6` / `opt10`) | After Opt 5+6 (`opt12`) | Delta | Log |
|---|---:|---:|---:|---|
| TP1 `--spec none` | `125.09 ± 0.09 tok/s` | **`128.69 ± 0.10 tok/s`** | **`+3.60 tok/s` (`+2.9%`)** | `docs/results/logs/opt12_bench_tp1_none.log` |
| TP2 `--spec none` | `147.40 ± 0.13 tok/s` | **`154.30 ± 0.01 tok/s`** | **`+6.90 tok/s` (`+4.7%`)** | `docs/results/logs/opt12_bench_tp2_none.log` |
| TP2 `--spec dflash` | `129.80 ± 0.28 tok/s` (`a/r 0.79`) | `160.91 ± 0.14 tok/s` (`a/r 1.19`)* | *(different default corpus text; compare step latency above)* | `docs/results/logs/opt12_bench_tp2_dflash.log` |

*\*Default `--corpus-root .` reads repository text, which grew with `docs/results/11_router_route_fusion.md`, changing DFlash2 acceptance rate (`0.79 -> 1.19`). Use `qwengine-profile` step latencies above for exact DFlash2 speedup.*

## 4. Verification Gate
- **AOT `intel_gpu_bmg_g31` full build:** PASS, **zero register spills** (`grep -i spill` empty across all targets).
- **`ctest`:** **7/7 PASS** (`42.71 s`; `docs/results/logs/opt12_ctest.log`), including `test_moe_shared_fused` (`tp=1,2`, `M=1,4,8`; `sh_bit_diffs=0`, `rel_rmse=0` at `M=1`).
- **48-token greedy parity vs baseline (`opt10_greedy48_*.err`):**
  - TP1 `--spec none`: **EXACT** (`docs/results/logs/opt12_greedy48_tp1.{out,err}`)
  - TP2 `--spec none`: **EXACT** (`docs/results/logs/opt12_greedy48_tp2.{out,err}`)
  - TP2 `--spec dflash`: **EXACT** (`docs/results/logs/opt12_greedy48_tp2_df2.{out,err}`)
