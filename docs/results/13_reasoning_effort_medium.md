# Port 1 (Item 13): Rewrite `reasoning_effort="medium"` to `"low"`

Ported from `joeldeteves/qwengine@adbf7f7`.

## Summary
The Qwen4 chat template accepts `{xhigh, high, low, off}` (with `none -> off`), while OpenAI-compatible clients frequently send `reasoning_effort: "medium"`. This port accepts `"medium"` across the chat template, OpenAI request translator, and CLI, normalizing it to `"low"` before template rendering and conflict checks.

## Changes
- **`apps/cli/options.cpp`:** Accept `--reasoning-effort medium` (mapped to `ReasoningEffort::Low`) and update usage/error text.
- **`include/qwengine/types.h`:** Document `ReasoningEffort::Medium -> Low` normalization.
- **`src/serve/translate.cpp`:** Normalize `ReasoningEffort::Medium -> Low` for both typed `request.reasoning_effort` and `chat_template_kwargs["reasoning_effort"]` in `resolve_prompt_semantics`.
- **`src/text/chat_template.cpp`:** Rewrite `"none" -> "off"` and `"medium" -> "low"` for `chat_template_kwargs` and typed `options.reasoning_effort` before validation so typed `medium` + kwargs `low` do not conflict.
- **`tests/test_text_and_spec.cpp`:** Added unit tests covering `parse_reasoning_effort("medium")`, typed and kwargs template rendering (`medium -> low`), non-conflicting typed `medium` + kwargs `low`, and `serve::resolve_prompt_semantics`.

## Verification Gate
- **AOT `intel_gpu_bmg_g31` full build:** PASS, **zero register spills**.
- **`ctest`:** **7/7 PASS** (`38.88 s`; `docs/results/logs/port13_ctest.log`).
- **48-token greedy parity vs baseline (`opt10_greedy48_*.err`):**
  - TP1 `--spec none`: **EXACT** (`docs/results/logs/port13_greedy48_tp1.{out,err}`)
  - TP2 `--spec none`: **EXACT** (`docs/results/logs/port13_greedy48_tp2.{out,err}`)
  - TP2 `--spec dflash`: **EXACT** (`docs/results/logs/port13_greedy48_tp2_df2.{out,err}`)
