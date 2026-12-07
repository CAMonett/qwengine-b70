# Item 4: Reference Numerics & TP1 vs TP2 Divergence Analysis

**Branch / Commit:** `intel-b70-opt` @ `862eeeb` (measurement-only, zero code changes)
**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`--kv k8v8 --ctx 4096 --no-mtp`)
**Logs & Artifacts:**
- Official HF `transformers 5.26.0` CPU reference: `item4_hf_ref.log`, `scratch/item4/hf_ref_results.json`
- `qwengine` TP1/TP2 FP8 & BF16 traces: `scratch/item4/{p0_gdn,p1_code,p2_fact,p3_math}_{tp1_fp8,tp2_fp8,tp1_bf16}.json`
- Per-layer activation dumps (`p1_code`, step 8): `scratch/item4/dump_p1_code_s8_{tp1,tp2,tp1_bf16,tp2_bf16}/`

---

## Part A: `qwengine` vs Official Hugging Face `transformers 5.26.0` CPU Reference

Compared greedy outputs and step-0 top-5 logits across 4 fixed prompts (tokenized identically via `tokenizer-compat` with `enable_thinking=False`, 8 tokens each = 32 tokens total) against unmodified `transformers.models.qwen4_moe.Qwen4MoeForCausalLM` running on CPU with native BF16 dense weights, on-the-fly NVFP4 dequantization of active top-8 experts, and on-the-fly FP8 PLE lookup:

- `p0_gdn` (35 tok): *"Explain how Gated DeltaNet differs from softmax attention."*
- `p1_code` (39 tok): *"Write a Python function to merge two sorted linked lists in O(n) time."*
- `p2_fact` (39 tok): *"What is the capital of France, and why is the Eiffel Tower famous?"*
- `p3_math` (44 tok): *"Compute 17 * 23 + 19 step by step and give the final integer."*

### 1. `qwengine --dense-bf16` (TP1) vs HF CPU Reference

| Prompt | Greedy Match (first 8 tok) | First Divergence | Step-0 Top-5 Overlap | Step-0 Top-1 Logit Diff | Step-0 Top-5 Max Diff | Notes |
|---|---:|---:|---:|---:|---:|---|
| `p0_gdn` | **8 / 8** | None | `5 / 5` | `0.886` | `0.908` | Exact match |
| `p1_code` | **8 / 8** | None | `5 / 5` | `1.115` | `1.118` | Exact match |
| `p2_fact` | **8 / 8** | None | `4 / 5` | `0.221` | `2.647` | Exact match |
| `p3_math` | **6 / 8** | step 6 | `3 / 5` | `0.597` | `0.915` | **HF itself had an exact `0.000` BF16 tie** (`23.75` vs `23.75`, tok `25` vs `283`); `qwengine` FP32 logits gave `23.856` vs `23.674` |
| **Total** | **30 / 32 (93.8%)** | — | **`4.25 / 5`** | — | — | **100% match on every non-tied HF step** |

### 2. `qwengine --dense fp8` (TP1 & TP2, production default) vs HF CPU Reference

| Prompt | TP1 FP8 Match | TP2 FP8 Match | Step-0 Top-5 Overlap (TP1 / TP2) | Step-0 Top-1 Logit Diff (TP1 / TP2) | Notes |
|---|---:|---:|---:|---:|---|
| `p0_gdn` | **8 / 8** | **8 / 8** | `5 / 5` / `5 / 5` | `0.932` / `0.361` | Exact match on both TP1 & TP2 |
| `p1_code` | **8 / 8** | **8 / 8** | `5 / 5` / `4 / 5` | `0.114` / `1.206` | Exact match on both TP1 & TP2 |
| `p2_fact` | **8 / 8** | **8 / 8** | `4 / 5` / `4 / 5` | `0.697` / `0.520` | Exact match on both TP1 & TP2 |
| `p3_math` | `1 / 8` *(div @ 1)* | `1 / 8` *(div @ 1)* | `4 / 5` / `4 / 5` | `1.675` / `1.262` | Tight `0.125` HF BF16 margin (`23.875` vs `23.75`, `"17"` vs `"1."` formatting) flipped by FP8 dense quant |
| **Total** | **25 / 32 (78.1%)** | **25 / 32 (78.1%)** | **`4.5 / 5` / `4.25 / 5`** | — | Both TP1 and TP2 FP8 match HF identically |

*(Note: HF's `Qwen4MoeForCausalLM` outputs BF16 logits — step size `0.125` around magnitude `24` — and uses BF16 attention/GDN intermediates vs `qwengine`'s FP32 residual streams and `k8v8` KV cache, explaining the `~0.2–1.1` absolute logit offset despite identical top-k rankings.)*

---

## Part B: Where and Why TP1 vs TP2 Diverge

### 1. First TP1 vs TP2 Divergence Across 48 Greedy Tokens (`--dense fp8`)

| Prompt | First TP1 vs TP2 Div (of 48 tok) | TP1 Top-2 Logits & Margin at Divergence | TP2 Top-2 Logits & Margin at Divergence |
|---|---:|---|---|
| `p0_gdn` | **None (48 / 48 match)** | — | — |
| `p1_code` | **step 8** | `496` (`26.6702`) vs `12654` (`26.6697`), **margin `0.00054`** | `12654` (`26.8703`) vs `496` (`26.8490`), margin `0.0213` |
| `p2_fact` | **step 14** | `369` (`27.7126`) vs `332` (`27.4683`), margin `0.2443` | `332` (`28.1869`) vs `369` (`27.4674`), margin `0.7195` |
| `p3_math` | **step 22** | `15` (`22.6890`) vs `18` (`22.6422`), margin `0.0469` | `18` (`22.6879`) vs `15` (`22.3477`), margin `0.3402` |

### 2. Per-Layer Activation Dump at Earliest Divergence (`p1_code`, Step 8)

Comparing `ws.X` (`[4][2048]` FP32) between TP1 and TP2 at step 8 in **both `--dense fp8` and `--dense-bf16`**:

| Stage | FP8 `max_abs` | FP8 `rel_l2` | BF16 `max_abs` | BF16 `rel_l2` | What Happens Here |
|---|---:|---:|---:|---:|---|
| `00_embed` | `0.0` | `0.0` | `0.0` | `0.0` | Bit-identical input |
| **`L00_attn`** | **`2.08e-3`** | **`1.75e-2`** *(1.75%!)* | **`2.98e-8`** | **`1.53e-7`** | **Cause #1:** Per-shard FP8 row scaling on `gdn.out` (`4096` cols vs `2×2048` cols) causes a `114,000×` jump vs BF16 |
| `L00_moe` | `7.29e-3` | `1.61e-2` | `8.94e-8` | `9.24e-8` | BF16 TP1/TP2 decode matches to `9.2e-8`! |
| **`L01_attn`** | `7.29e-3` | `1.59e-2` | **`7.50e-4`** | **`2.31e-4`** | **Cause #2:** Even in BF16, `L01`'s GDN state was populated during prefill (`T=39`) from `L00_moe`'s `moe_prefill` BF16 `ws.down` partial rounding (`rel=0.29%` in `test_tp2`) |
| `L03_attn` | `7.38e-3` | `1.77e-2` | `7.92e-4` | `1.62e-3` | First QSA layer |
| `L05_moe` | `8.03e-3` | `2.30e-2` | `4.31e-3` | `1.30e-2` | Sparse MoE top-8 expert swap amplifies diff |
| `L09_moe` | `1.07e-2` | `4.04e-2` | `2.07e-2` | `3.94e-2` | MoE top-8 swap |
| `L11_moe` | `2.27e-2` | `6.28e-2` | `2.94e-2` | `6.69e-2` | MoE top-8 swap |
| `L13_moe` | `7.17e-2` | `1.47e-1` | `7.46e-2` | `1.35e-1` | MoE top-8 swap (`rel_l2` peaks at ~14%) |
| `L39_moe` | `1.57` | `8.64e-2` | `1.12` | `6.22e-2` | Final residual stream |
| `99_logits` | `1.07` | `5.57e-2` | `0.734` | `3.79e-2` | At `p1_code` step 8, BF16 still agrees (`496`), while FP8 flips across the `0.00054` tie |

### 3. Diagnosis: Bug or Expected Behavior?

- **Not a correctness/indexing/P2P bug:** At `L00_attn` and `L00_moe` under `--dense-bf16`, TP2 matches TP1 to **`rel_l2 = 1.53e-7`** and **`9.24e-8`** (exact FP32 reduction-order tolerance).
- **Root causes are two deliberate quantization design choices between TP1 and TP2:**
  1. **Per-shard FP8 row scaling (`src/model/weights.cpp:311, 341, 404`):** Col-sharded weights (`gdn.out`, `qsa.o`, `shared_down`) compute 1 FP8 row scale across `K` columns at TP1 vs 2 finer FP8 row scales across `K/2` columns at TP2, introducing `~1.75%` `rel_l2` immediately at `L00_attn` (which is technically *higher* FP8 precision at TP2, not an error).
  2. **BF16 intermediate `ws.down` in `moe_prefill` (`src/kernels/moe/sycl/moe_sycl.cpp:985, 1146`):** Unlike `moe_decode` (which accumulates FP32 partials and matches TP1 to `1.5e-7`), `moe_prefill` rounds each GPU's half-expert output to BF16 before the TP2 all-reduce (`rel = 2.9e-3` in `test_tp2`), seeding `~2.3e-4` diff into `L01`'s GDN prefill state even in `--dense-bf16`.
- Across 40 MoE layers, `~1e-3` activation deltas occasionally swap the 8th routed expert when router scores are nearly tied (`L05`, `L09`, `L11`, `L13`), which eventually flips greedy argmax at tokens with tight logit margins (e.g. `0.00054` at `p1_code` step 8). Both TP1 and TP2 remain equally faithful (`25/32` exact match, `4.25–4.5/5` top-5 overlap) to the official HF Transformers CPU reference.
