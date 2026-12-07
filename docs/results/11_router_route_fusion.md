# Optimization 5 (Item 11): Fused 32-Bit `router + moe_route` (`src/kernels/moe/sycl/moe_sycl.cpp`)

Targets `11a_router_gemv_x40 + 11b_moe_route_x40` (`257×2048` BF16 router GEMV + top-8 softmax routing across 40 MoE layers/step: `942.5 us` serialized at `T=1`, `1,017.3 us` at `T=8`, replicated on both GPUs in TP2).

## Root Causes & TP2 Sharding Evaluation

1. **64-bit `reduce_over_group` bottleneck in `moe_route_decode`:** `moe_route_decode` packed `(ordered_score_bits, ~id)` into `uint64_t` and ran 8 sequential `sycl::reduce_over_group(sg, uint64_t, maximum)` reductions per token. In cold-GDDR6 microbenchmarks (`40` layers), `moe_route_decode` alone consumed `221–276 us` (`5.5–6.9 us/layer`) for just `256` floats, whereas the entire `257×2048` BF16 router GEMV (`42.11 MB`) took only `140–165 us`.
2. **Extra launch & pipeline drain:** Dispatching `linear_bf16` (`257` WGs × `128` threads) and `moe_route_decode` (`T` tiny 16-thread WGs) as 2 separate kernels added 40 extra launches/step and a full GPU barrier before `moe_up_decode`.
3. **TP2 sharding rejected on PCIe P2P:** Measuring `129×2048` half-router GEMV (`91 us` at `T=1`, `115 us` at `T=8`) plus the mandatory `40×` dual-B70 P2P AllGather (`512 B/rank` at `T=1` = `175.8 us`, `4 KB/rank` at `T=8` = `176.8 us`) totals `267–292 us` vs `153–165 us` unsharded (`+102` to `+138 us` slower). Keeping router replicated on TP2 and eliminating the routing + launch overhead beats TP2 sharding by `>100 us`.

## Changes

- **`src/kernels/moe/moe.h` & `src/model/workspace.cpp`:** Added `route_done` (`uint32_t*`) to `MoeDecodeWorkspace` (zeroed at workspace init, auto-reset to 0 by the kernel for SYCL-graph safety) and declared `moe_router_route_decode` under `QWENGINE_SYCL`.
- **`src/kernels/moe/sycl/moe_sycl.cpp`:**
  - Replaced `uint64_t` `reduce_over_group` in `moe_route_decode` and `moe_prefill` Stage 1 with **`route_one_token_fast32`**: pure 32-bit XOR-shuffle `sg16_max(float)` + `sg16_min_i32(int)` tie-breaking (exact lowest-ID tie order, zero 64-bit reductions, bit-exact `0.00e+00` vs original `moe_route_decode`).
  - Implemented single-launch **`moe_router_route_decode`** (`kKSplit=8, kRowsPerWg=4` -> `65` WGs × `512` threads = `32` SG16s/WG): matches `linear_bf16` (`ks8_r1`) FP32 accumulation and reduction order bit-for-bit (`max_lerr=0`, `max_werr=0` in `test_nvfp4_moe`), writes full `router_logits[T][257]` (including shared expert gate at col `256`), and uses a device-scope atomic completion counter so the last finishing WG auto-resets the counter to `0` and routes all `M <= 8` tokens in parallel across subgroups `0..M-1`.
- **`src/model/forward.cpp` & `apps/profile/qwengine_profile.cpp`:** Wired `Forward::moe` (decode/verify) and `qwengine-profile` (`11_router_route_x40`) to `moe_router_route_decode`.
- **`tests/test_nvfp4_moe.cu`:** Added `test_moe_router_route_fused` verifying bit-exact logits, `idx`, `wts`, and back-to-back counter auto-reset across `M ∈ {1, 4, 8}`.

## End-to-End Before (`166e4a6`) -> After (Opt 5 Router+Route)

| Benchmark | Before (`166e4a6`) | After (Opt 5) | Delta | Log |
|---|---:|---:|---:|---|
| `qwengine-profile` TP2 `--no-mtp` `T=1` | `6,779.09 us` (`147.51 tok/s`) | **`6,558.01 us` (`152.49 tok/s`)** | **`-221.1 us` (`+4.98 tok/s`, `+3.4%`)** | `docs/results/logs/opt11_profile_tp2_nomtp.log` |
| `qwengine-profile` TP2 DF2 `T=1 / 2 / 4 / 8` | `8,107 / 9,142 / 11,013 / 13,295 us` | **`7,876 / 8,911 / 10,798 / 13,118 us`** | **`-231 / -231 / -215 / -178 us`** (`75.22 -> 76.23 steps/s` at `T=8`) | `docs/results/logs/opt11_profile_tp2_df2.log` |
| `qwengine-profile` TP1 `--no-mtp` `T=1` | `7,971.91 us` (`125.44 tok/s`) | **`7,833.56 us` (`127.66 tok/s`)** | **`-138.4 us` (`+2.22 tok/s`, `+1.8%`)** | `docs/results/logs/opt11_profile_tp1_nomtp.log` |
| `qwengine-profile` TP1 `11_router_route` `T=1 / 4 / 8` | `942.5 / 933.1 / 1,017.3 us` | **`571.9 / 610.3 / 689.5 us`** | **`-370.6 / -322.8 / -327.8 us` (`-39% / -35% / -32%`)** | `opt11_profile_tp1_{nomtp,df2}.log` |
| `qwengine-profile` TP1 DF2 `T=2 / 4 / 8` | `10,995 / 13,530 / 16,899 us` | **`10,844 / 13,384 / 16,710 us`** | **`-150 / -146 / -189 us`** (`59.18 -> 59.84 steps/s` at `T=8`) | `docs/results/logs/opt11_profile_tp1_df2.log` |

## Verification Gate

- AOT `intel_gpu_bmg_g31` full build: **PASS, 0 register spills**
- `ctest 7/7`: **PASS** (`38.45 s`, `docs/results/logs/opt11_ctest.log`; `test_nvfp4_moe` fused router+route `max_lerr=0`, `max_werr=0`)
- Greedy 48-token parity TP1 (`--spec none`) vs `166e4a6`: **EXACT MATCH** (`docs/results/logs/opt11_greedy48_tp1.err`)
- Greedy 48-token parity TP2 (`--spec none`) vs `166e4a6`: **EXACT MATCH** (`docs/results/logs/opt11_greedy48_tp2.err`)
- Greedy 48-token parity TP2 (`--spec dflash`) vs `166e4a6`: **EXACT MATCH** (`docs/results/logs/opt11_greedy48_tp2_df2.err`)
