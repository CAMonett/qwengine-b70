# Port 2 (Item 14): Emit `Timing` Event Before `Delta` When `timings_per_token` Is Enabled

Ported from `joeldeteves/qwengine@a8857b8`.

## Audit & Fix
Audited `src/engine/engine.cpp` and `src/serve/openai_chat_response.cpp`:
- `OpenAIChatStream::live_timings_json()` (`src/serve/openai_chat_response.cpp:321-326`) throws `"OpenAI Chat output has no committed timing observation"` if a streaming `Delta` arrives before any `Timing` event when `timings_per_token=true`.
- In `src/engine/engine.cpp`, both `feed()` and control-token emission called `publish(session.commit_preview())` *before* `generated.insert(...)` and `push_timing()`, and `push_timing()` lacked a `generated.empty()` guard.

### Changes
- **`src/engine/engine.cpp`:**
  - Guard `push_timing` with `|| generated.empty()`.
  - In `feed()` and control-token emission, append accepted tokens to `generated` and call `push_timing()` *before* `publish(session.commit_preview())`.
  - *(The parallel multi-slot equivalents `push_slot_timing` / `feed_slot` / `apply_slot_control` will be ported with the same fixed ordering in Item 3 / `c100c07`.)*

## Verification Gate
- **AOT `intel_gpu_bmg_g31` full build:** PASS, **zero register spills**.
- **`ctest`:** **7/7 PASS** (`38.91 s`; `docs/results/logs/port14_ctest.log`).
- **48-token greedy parity vs baseline (`opt10_greedy48_*.err`):**
  - TP1 `--spec none`: **EXACT** (`docs/results/logs/port14_greedy48_tp1.{out,err}`)
  - TP2 `--spec none`: **EXACT** (`docs/results/logs/port14_greedy48_tp2.{out,err}`)
  - TP2 `--spec dflash`: **EXACT** (`docs/results/logs/port14_greedy48_tp2_df2.{out,err}`)
