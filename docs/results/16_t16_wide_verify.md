# Port 16: T=16 Wide Speculative Verify

Ported from `joeldeteves/qwengine@4836787` (T=16 wide speculative verify parts only; all Loop4-HC, `--tp2-ar`, and DFlash2 TP2 sharding hunks excluded).

## Summary of Changes

- **Decoupled step width from max parallel slots (`src/core/model_dims.h`, `src/model/step_kernels.h`, `src/model/state.cpp`, `src/model/runtime.{h,cpp}`, `src/model/step_graph.{h,cpp}`, `src/engine/engine.cpp`):**
  - Added `dims::kMaxParallel = 8` (`kStepMaxParallel = 8`) for batched-decode slot arrays (`BatchedStepInDev`, `BatchedStepOutDev`, `BatchedStepResult`, `slot_raw_greedy_`, `last_mtp_`, `batched_graphs_`, and `ModelRuntime` per-slot arrays).
  - Widened `dims::kMaxStepTokens` and `dims::kMaxGraphWidth` from `8` to `16`, capturing single-slot verify SYCL graphs for `T = 1..16`.
- **SYCL MoE decode kernels widened to `M = 1..16` with zero register spills (`src/kernels/moe/moe.h`, `src/kernels/moe/sycl/moe_sycl.cpp`):**
  - Kept existing `MaxM = 1` and `MaxM = 8` paths untouched for `M <= 8` (zero regression on `T <= 8`).
  - Added `launch_moe_router_route_decode_wide` (`M = 9..16`) using two 8-token tiles (`t0 = 0, 8`) to keep GRF pressure identical to `TM = 8` while routing all `M <= 16` tokens in parallel across SG `0..M-1`.
  - Added `MaxM = 16` paths in `launch_moe_up_decode` (both routed and fused-shared) using 128-bit `(mask_lo, mask_hi)` slot deduplication (`sg16_expert_slot_mask_128`) and 8-token chunked accumulation.
  - Added `MaxM = 16` path in `launch_moe_down_decode` (TP1 combine, TP2 FP32/BF16 partial, and fused-shared) using O(1) 128-thread SLM dedup (`first_bits_lo/hi`, `umask_lo/hi`), 1-slot/2-slot register weight reuse, and SG16 subgroup-private combine (`lane < M` covers `M <= 16`).
- **Register-cached `T <= 16` push AllReduce (`src/kernels/comm/sycl/p2p_comm_sycl.cpp`):**
  - In `launch_ar_gr_write<float>`, work-items for `T <= 16` (`1 CTA` for `T <= 8`, `2 CTAs` for `T = 9..16`) own at most 4 `float4` vectors and cache `local_src` in registers during Phase 1 push, eliminating the Phase 3 local GDDR6 re-read while preserving exact `rank0 + rank1` summation order.
- **Wide speculation controller & optional 2-hop DFlash2 (`src/engine/speculation.{h,cpp}`, `src/kernels/dflash/{dflash.h,sycl/dflash_sycl.cpp}`, `src/model/forward.{h,cpp}`, `src/model/step_graph.cpp`, `include/qwengine/types.h`, `src/serve/cli_common.cpp`, `apps/profile/qwengine_profile.cpp`):**
  - Widened `SpeculationController` to `kMaxWidth = 16`, `kMaxLookupDrafts = 15`, `kMaxDflashHopDrafts = 7`, `kMaxDflashDrafts = 14`, with the `kWideTileThreshold = 8` / `kWideTilePenalty = 0.18` latency step model.
  - Added `hop_offset = 0` to `dflash_qk_norm_rope`, `dflash_swa_attention`, `dflash_select_candidates`, and `Forward::dflash_draft_block`, plus `--dflash-hops 1|2` (default `1`, rank-0-only DFlash2 chaining).
  - Extended `qwengine-profile` to measure `T = 12, 15, 16` verify widths and accept `--dflash-hops`.
- **Extended unit tests (`tests/test_nvfp4_moe.cu`, `tests/test_text_and_spec.cpp`):**
  - Added `T = 9, 12, 15, 16` CPU-oracle checks in `test_nvfp4_moe_decode_and_prefill`, added `test_nvfp4_moe_tp2_wide` (`T = 9, 15, 16`), and extended SYCL `test_moe_router_route_fused` (`M = 1..16`) and `test_moe_shared_fused` (`M = 1, 4, 8, 9, 12, 16`, TP1 & TP2).
  - Updated `test_text_and_spec` for `kMaxWidth == 16`, `kMaxLookupDrafts == 15`, `kMaxDflashDrafts == 14`, high-confidence wide lookup (`T = 9..16`), 2-hop DFlash2 selection, and `--dflash-hops 2` CLI parsing.

## Mixed-File Hunk Audit (Upstream `4836787`)

| File | Hunks Taken | Hunks Skipped (Out of Scope) |
|---|---|---|
| `include/qwengine/types.h` | `SpeculativeOptions` comment; `EngineOptions::dflash_hops` | `loop4hc_sidecar`, `loop4hc_passes`, `loop4hc_prompt_split`, `loop4hc_thinking_only`, `loop4hc_dflash_tap_pass0`, `loop4hc_cd_omega`, `tp2_ar_bf16` |
| `src/serve/cli_common.cpp` | `--dflash-hops 1\|2` parse, validation, usage | `--loop4hc-*`, `--tp2-ar`, `--allow-remote-media` validation |
| `src/model/state.cpp` | `validate_parallel` using `dims::kMaxParallel` | `CoreCounts`, virtual Loop4-HC layers/taps/state |
| `src/model/runtime.{h,cpp}` | `dflash_hops`, `dims::kMaxParallel` slot arrays & validation | `loop4hc_*`, `tp2_ar_bf16`, `sync_loop4hc_extra_passes`, `mrope_pos_delta` |
| `src/model/forward.{h,cpp}` | `hop_offset` on `dflash_draft_block` & `dflash_*` calls | `loop4hc_weights.h`, `run_all_layers`, `loop_passes`, `tp2_ar_bf16`, `mtp_cache_index()`, DFlash2 TP2 sharding |
| `src/model/step_graph.{h,cpp}` | `kStepMaxParallel` on batched/per-slot structs & `batched_graphs_`; 2-hop DFlash2 chaining on rank 0; `max_d` scaling | Dual-mode `[lm]` graph arrays, `loop4hc_active`, `run_all_layers`, `fold_layers`, `gdn_fold` extra arg, rank-1 DFlash2 sharding |
| `src/engine/engine.cpp` | `ro.dflash_hops`, `source_cap` with `kMaxDflashHopDrafts`, `kStepMaxParallel` in `step_decode_batched` | All `loop4hc_*`, `tp2_ar_bf16`, `in_reasoning()` checks, `sync_loop4hc_extra_passes` |
| `apps/profile/qwengine_profile.cpp` | `--dflash-hops`, `measure_width(11/14/15)` | `--loop4hc-*`, `--tp2-ar` |
| `tests/test_text_and_spec.cpp` | `--dflash-hops 2`, `kMaxWidth == 16`, `kMaxLookupDrafts == 15`, `kMaxDflashDrafts == 14`, wide lookup & 2-hop DFlash2 tests | `--loop4hc-*`, `--tp2-ar`, `OutputSession::in_reasoning()` assertions |
| Entirely skipped files | — | `src/kernels/loop4hc/*`, `src/model/loop4hc_weights.*`, `tests/test_loop4hc.cu`, `src/model/workspace.{h,cpp}` (already `kMaxStepTokens`-sized; upstream diff was Loop4-HC only), `src/model/state.h`, `src/text/output_session.*`, `src/kernels/gdn/*` |

## Gate Results

1. **AOT `bmg_g31` Build & Register Spills:**
   - Full `ninja -C ./build-bmg` succeeded cleanly with **0 register spills** (`grep -i spill` empty).
2. **`ctest` (`docs/results/logs/port16_ctest.log`):**
   - **8/8 PASS** (`48.00 s`).
   - `nvfp4_moe`: `T = 9/12/15/16` decode rel RMSE `1.13e-7 .. 7.97e-7`; TP2 `T = 9/15/16` `f32_vs_pre` `1.66e-3 .. 1.68e-3`; `moe_router_route_decode` `M = 1..16` bit-exact (`max_lerr = 0`, `max_werr = 0`); `moe_shared_fused` TP1 & TP2 `M = 1, 4, 8, 9, 12, 16` rel RMSE `0 .. 4.96e-7`.
   - `text_and_spec`: PASS (`kMaxWidth == 16`, wide lookup, 2-hop DFlash2, `--dflash-hops 2`).
3. **Greedy Parity Gates:**
   - Canonical 48-token greedy parity vs `opt10_greedy48_*.err`:
     - TP1 (`--spec none`): **EXACT** (`port16_greedy48_tp1.err`)
     - TP2 (`--spec none`): **EXACT** (`port16_greedy48_tp2.err`)
     - TP2 + DFlash2 (`--spec dflash`): **EXACT** (`port16_greedy48_tp2_df2.err`)
   - Wide speculative verify parity (`T = 1` vs `T = 8` vs `T = 15` / `T = 16`):
     - TP2 48-token chat (`--spec none` vs `--spec dflash --dflash-hops 1` vs `--spec dflash --dflash-hops 2`): **EXACT (48/48)** across `T = 1`, `T = 8`, and `T = 15`.
     - TP1 48-token chat (`T = 8` vs `T = 15`): **EXACT (48/48)** (both match TP2's token 46 `5129` vs TP1 `T=1` GEMV tie `11088`).
     - 256-token verbatim code-edit prompt (`--spec none` vs `--spec lookup` at `T = 16`): **EXACT (256/256)** on **both TP1 and TP2** (`port16_code_tp1_*.err`, `port16_code_tp2_*.err`).

## Performance Results

### 1. `qwengine-profile` Verify Width Scaling (`pos=128`, AOT `bmg_g31`)

| Config | `T=1` | `T=8` | `T=12` | `T=15` | `T=16` |
|---|---|---|---|---|---|
| TP1 `--no-mtp` | `7.71 ms` (`129.63 tok/s`) | — | — | — | — |
| TP2 `--no-mtp` | `6.52 ms` (`153.29 tok/s`) | — | — | — | — |
| TP1 + DFlash2 (`hops=1`) | `8.89 ms` (`112.54`) | `16.91 ms` (`59.13 steps/s`) | `23.28 ms` (`42.95 steps/s`) | `25.97 ms` (`38.51 steps/s`) | `26.79 ms` (`37.33 steps/s`) |
| TP2 + DFlash2 (`hops=1`) | `7.84 ms` (`127.55`) | **`13.17 ms` (`75.91 steps/s`)** | `18.03 ms` (`55.46 steps/s`) | `19.93 ms` (`50.18 steps/s`) | **`20.44 ms` (`48.93 steps/s`)** |
| TP2 + DFlash2 (`hops=2`) | `9.04 ms` (`110.58`) | `14.43 ms` (`69.29 steps/s`) | `19.30 ms` (`51.82 steps/s`) | `21.19 ms` (`47.19 steps/s`) | `21.72 ms` (`46.04 steps/s`) |

Crossing `T = 8 -> T = 16` doubles verified tokens per step for `1.58x` step time on TP1 and `1.55x` step time on TP2. The second DFlash2 hop adds `~1.26 ms/step` on rank 0.

### 2. End-to-End Throughput (TP2, 256 generated tokens, greedy, warm PLE page cache)

**(a) Normal Chat** (`"Explain how Gated DeltaNet differs from softmax attention, including the recurrent state update and why it scales linearly with sequence length."`)

| Mode | Verify Width | Rounds (DF2/Lookup) | Avg tok/round | Decode Speed |
|---|---|---|---|---|
| `--spec none` | `T=1` | `0 / 0` | `1.00` | `152.0 tok/s` |
| `--spec auto --dflash-hops 1` (default) | `T=8` | `103 / 0` | `2.48` | **`171.9 tok/s`** |
| `--spec auto --dflash-hops 2` | adaptive (`T=8` chosen) | `103 / 0` | `2.48` | `157.2 tok/s` |
| `--spec dflash --dflash-hops 2` (forced) | `T=15` | `83 / 0` | `3.07` | `133.1 tok/s` |

**(b) Verbatim Code-Edit Prompt** (345-token C++ `RetryPolicy` single-constant edit, 256 generated tokens)

| Config / Mode | Verify Width | Rounds (DF2/Lookup) | Accepted / Drafted | Avg tok/round | Decode Speed |
|---|---|---|---|---|---|
| TP2 `--spec none` | `T=1` | `0 / 0` | `0 / 0` | `1.00` | `144.5 tok/s` |
| TP2 `--spec dflash --dflash-hops 1` | `T=8` | `32 / 0` | `222 / 224` | `7.73` | `508.6 tok/s` |
| TP2 `--spec lookup` | `T=16` (15 drafts) | `0 / 24` | `230 / 252` | `10.20` | `514.3 tok/s` |
| TP2 `--spec auto --dflash-hops 1` | `T=8` DF2 + `T=16` Lookup | `3 / 18` | `233 / 267` | **`11.59`** | **`521.7 tok/s`** (`3.61x` vs `T=1`) |
| TP1 `--spec lookup` | `T=16` (15 drafts) | `0 / 22` | `232 / 254` | `11.09` | `471.3 tok/s` |

*(Note: CLI decode speed above includes one-time SYCL graph capture on the first step at each width inside the ~0.49 s decode window.)*

## Logs

- `docs/results/logs/port16_ctest.log`
- `docs/results/logs/port16_greedy48_{tp1,tp2,tp2_df2,tp1_df2_h1,tp1_df2_h2,tp2_df2_h2}.err`
- `docs/results/logs/port16_code_{tp1,tp2}_{none,lookup}.err`
- `docs/results/logs/port16_profile_{tp1_h1,tp2_h1,tp2_h2,tp1_nomtp,tp2_nomtp}.log`
- `docs/results/logs/port16_e2e_{chat_tp2_none,chat_tp2_auto_h1,chat_tp2_auto_h2,chat_tp2_dflash_h2,code_tp2_none,code_tp2_dflash_h1,code_tp2_lookup,code_tp2_auto_h1,code_tp1_lookup}.err`
