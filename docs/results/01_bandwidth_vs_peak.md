# Item 1: Decode Bandwidth vs Peak (Intel Arc Pro B70 — 608 GB/s)

**Branch / Commit:** `intel-b70-opt` @ `2c62b2b` (measurement-only, zero code changes)
**Hardware:** 2× Intel Arc Pro B70 (`intel_gpu_bmg_g31`, 608 GB/s GDDR6 peak per GPU)
**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`--kv k8v8 --dense fp8 --ctx 8192 --pos 256 --no-mtp`)
**Logs:**
- TP1 baseline: `baseline_profile_tp1_nomtp.log` (`8,589.94 us/step`, `116.42 tok/s`)
- TP2 baseline: `baseline_profile_tp2_nomtp.log` (`7,507.97 us/step`, `133.19 tok/s`)

---

## 1. Whole-Step Bandwidth Summary (`T=1`, `pos=256`, `--no-mtp`)

Exact byte counts computed from `src/core/model_dims.h` and `src/model/weights.cpp`:
- FP8-row weight: `1 B/elem + 2 B/row` scale
- BF16 weight: `2 B/elem`
- NVFP4 routed expert (top-8 of 256): `0.5 B/elem` E2M1 codes + `1/16 B/elem` E4M3 block-16 scales = `0.5625 B/elem`
- GDN recurrent state (30 layers): `32 heads × 128 × 128 × 2 B BF16 × 2 (R+W)` at TP1 (`16 heads` per GPU at TP2)
- QSA KV cache (10 layers, `pos=256`, `k8v8`): `2 KV heads × 256 × 256 × 2 B` at TP1 (`1 KV head` per GPU at TP2)

| Configuration | Bytes / Token (per GPU) | Measured Wall Time | Achieved BW / GPU | % of 608 GB/s Peak | Roofline Min Time (@ 608 GB/s) |
|---|---:|---:|---:|---:|---:|
| **TP1 (`T=1`, `--no-mtp`)** | **`2,997.90 MB`** (`3.00 GB`) | **`8,589.94 us`** (`116.42 tok/s`) | **`349.0 GB/s`** | **`57.4%`** | `4,930.8 us` (`202.8 tok/s`) |
| **TP2 (`T=1`, `--no-mtp`)** | **`1,718.45 MB`** (`1.72 GB`) | **`7,507.97 us`** (`133.19 tok/s`) | **`228.9 GB/s`** (`457.8 GB/s` agg) | **`37.6%`** | `2,826.4 us` (`353.8 tok/s`) |

**Key observation:** TP2 cuts per-GPU memory traffic by **`1.745×`** (`3.00 GB → 1.72 GB`), yet measured wall-clock speeds up by only **`1.144×`** (`8.59 ms → 7.51 ms`), dropping per-GPU bandwidth efficiency from **`57.4%`** to **`37.6%`**. This directly confirms a large non-bandwidth floor on TP2 (80 PCIe P2P all-reduces/step + replicated small-N layers).

---

## 2. Byte Breakdown by Weight / Memory Category (`T=1`, `pos=256`)

| Category | TP1 MB / tok | TP1 Share | TP2 MB / GPU / tok | TP2 Share | TP2 Scaling |
|---|---:|---:|---:|---:|---:|
| **FP8 dense** (GDN qkvz/out, QSA qkv/o, GR down/up, shared MoE, final mixer) | `1,765.91 MB` | `58.9%` | `1,062.87 MB` | `61.9%` | `1.66×` *(GR is replicated)* |
| **NVFP4 routed experts** (40 layers × top-8 × gate+up+down) | `566.23 MB` | `18.9%` | `283.12 MB` | `16.5%` | `2.00×` |
| **`lm_head`** (FP8 `248,320 × 2,048` → TP2 `124,160 × 2,048`) | `509.06 MB` | `17.0%` | `254.53 MB` | `14.8%` | `2.00×` |
| **BF16 dense** (router ×40, QSA idx_qk ×10, GDN ab ×30) | `65.70 MB` | `2.2%` | `61.77 MB` | `3.6%` | `1.06×` *(router + idx replicated)* |
| **GDN recurrent + conv state** (30 layers, R+W) | `66.85 MB` | `2.2%` | `33.42 MB` | `1.9%` | `2.00×` |
| **PLE** (host mmap 2 KB + L1 key/val FP8 + mix) | `21.13 MB` | `0.7%` | `21.13 MB` | `1.2%` | `1.00×` *(replicated)* |
| **QSA KV + indexer** (10 layers, `pos=256`, `k8v8`) | `2.98 MB` | `0.1%` | `1.58 MB` | `0.1%` | `1.89×` |
| **MoE routing + embed** | `0.04 MB` | `<0.1%` | `0.04 MB` | `<0.1%` | `1.00×` |
| **Total** | **`2,997.90 MB`** | **`100.0%`** | **`1,718.45 MB`** | **`100.0%`** | **`1.745×`** |

*(Note: Replicated weights across GR down/up ×80, router ×40, QSA idx_qk ×10, PLE ×1, and final mixer total `439.0 MB/GPU`, or `25.5%` of TP2 per-GPU bytes.)*

---

## 3. Per-Stage Achieved Bandwidth vs 608 GB/s Peak (TP1 `T=1`, Ranked by Gap to Roofline)

> **Measurement caveat:** `qwengine-profile` measures each stage with per-call `cudaEventSynchronize` (`SUM = 11,760.6 us` vs actual uninstrumented wall time `8,589.94 us` across `524` timed regions → `~6.05 us/region` average host-sync overhead). Thus, `×40` stages include roughly `~240 us` of event-sync overhead in `Serialized us`. Both raw measured serialized bandwidth and gap-to-peak are shown below; `16_lm_head` (1 call, negligible sync overhead) hits **`584.2 GB/s` (`96.1%` of peak)**, validating the 608 GB/s roofline.

| Rank | Stage | Calls | TP1 MB | TP2 MB/GPU | Serialized `us` | Ideal `us` (@608 GB/s) | Gap to Roofline (`us`) | Achieved BW (Ser) | % of 608 GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `14_moe_down_x40` | 40 | `188.74` | `94.37` | `936.4` | `310.4` | `626.0` | `201.6 GB/s` | `33.2%` |
| 2 | `10a_mlp_gr_down_x40` | 40 | `87.84` | `87.84` | `738.4` | `144.5` | `593.9` | `119.0 GB/s` | `19.6%` |
| 3 | `03a_attn_gr_down_x40` | 40 | `87.84` | `87.84` | `731.1` | `144.5` | `586.6` | `120.1 GB/s` | `19.8%` |
| 4 | `13_moe_up_x40` | 40 | `377.49` | `188.74` | `1,176.7` | `620.9` | `555.8` | `320.8 GB/s` | `52.8%` |
| 5 | `12_moe_shared_x40` | 40 | `126.07` | `63.12` | `739.9` | `207.4` | `532.5` | `170.4 GB/s` | `28.0%` |
| 6 | `11b_moe_route_x40` | 40 | `0.04` | `0.04` | `521.7` | `0.1` | `521.6` | `0.1 GB/s` | `0.0%` *(launch/compute)* |
| 7 | `05_gdn_conv_rec_norm_x30` | 30 | `66.85` | `33.42` | `577.9` | `109.9` | `468.0` | `115.7 GB/s` | `19.0%` |
| 8 | `04a_gdn_qkvz_x30` | 30 | `755.71` | `377.86` | `1,628.4` | `1,242.9` | `385.5` | `464.1 GB/s` | `76.3%` |
| 9 | `10b_mlp_gr_up_x40` | 40 | `84.54` | `84.54` | `499.7` | `139.0` | `360.7` | `169.2 GB/s` | `27.8%` |
| 10 | `03b_attn_gr_up_x40` | 40 | `84.54` | `84.54` | `485.5` | `139.0` | `346.5` | `174.1 GB/s` | `28.6%` |
| 11 | `11a_router_gemv_x40` | 40 | `42.11` | `42.11` | `410.9` | `69.3` | `341.6` | `102.5 GB/s` | `16.9%` |
| 12 | `08_qsa_score_attn_x10` | 10 | `2.79` | `1.47` | `343.5` | `4.6` | `338.9` | `8.1 GB/s` | `1.3%` *(latency/compute)* |
| 13 | `05b_gdn_outproj_x30` | 30 | `251.78` | `125.95` | `727.6` | `414.1` | `313.5` | `346.0 GB/s` | `56.9%` |
| 14 | `04b_gdn_ab_x30` | 30 | `7.86` | `3.93` | `272.0` | `12.9` | `259.1` | `28.9 GB/s` | `4.8%` |
| 15 | `07_qsa_rope_kv_idxprep_x10` | 10 | `0.20` | `0.10` | `239.3` | `0.3` | `239.0` | `0.8 GB/s` | `0.1%` |
| 16 | `06_qsa_qkv_idx_x10` | 10 | `215.14` | `120.68` | `511.4` | `353.9` | `157.5` | `420.7 GB/s` | `69.2%` |
| 17 | `09_qsa_oproj_x10` | 10 | `83.93` | `41.98` | `243.7` | `138.0` | `105.7` | `344.4 GB/s` | `56.6%` |
| 18 | `02_ple_L1` | 1 | `21.13` | `21.13` | `72.1` | `34.7` | `37.4` | `293.0 GB/s` | `48.2%` |
| 19 | `16_lm_head` | 1 | `509.06` | `254.53` | `871.3` | `837.3` | `34.0` | **`584.2 GB/s`** | **`96.1%`** |
| 20 | `15_final_mixer` | 1 | `4.24` | `4.24` | `23.1` | `7.0` | `16.1` | `183.7 GB/s` | `30.2%` |
| 21 | `01_embed` | 1 | `0.004` | `0.004` | `9.9` | `0.0` | `9.9` | `0.4 GB/s` | `0.1%` |

---

## 4. Prioritization for Items 2 & 3

1. **Item 2 (TP2 all-reduce ceiling) is the #1 TP2 bottleneck:** Per-GPU bytes drop `1.745×` at TP2, yet TP2 `T=1` only gains `1.144×` (`8,590 us → 7,508 us`, `228.9 GB/s` per GPU). Even accounting for the `25.5%` replicated weights, the remaining gap (`~2.0–2.5 ms/step`) is dominated by the 80 PCIe P2P all-reduces/step.
2. **Item 3 (XMX / Split-K crossover for `T=1..16`):** The largest linear gaps to peak are the medium/small-N dense projections (`gr_down` `256×8192`, `moe_shared` `1024×2048` + `2048×512`, `gdn_outproj` `2048×4096`/`2048×2048`, `qsa_oproj`, `router` `257×2048`, `gdn_qkvz` `12288×2048`/`6144×2048`), plus `T=2..3` vs `T=4..16` XMX crossover where currently `T=2,3` fall back to scalar-accumulated GEMV and `N < 2048` never uses XMX.
