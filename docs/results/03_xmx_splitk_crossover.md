# Item 3: XMX / Split-K Crossover Sweep (`T = 1..16`, `src/kernels/linear/sycl/linear_sycl.cpp`)

**Branch:** `intel-b70-opt`
**Hardware:** 2× Intel Arc Pro B70 (`intel_gpu_bmg_g31`)
**Logs:**
- Full `T = 1..16` microbenchmark sweep (18 hot shapes): `item3_xmx_splitk_full_T1_16.log`
- Before (Item 2a): `baseline_profile_tp1_{nomtp,df2}.log`, `item2a_profile_tp2_{nomtp,df2}.log`
- After (Item 3b): `item3b_ctest.log`, `item3b_greedy48_tp{1,2}.err`, `item3b_profile_tp{1,2}_{nomtp,df2}.log`, `item3b_bench_tp{1,2}_none.log`

---

## 1. Per-Shape `T = 1..16` Microbenchmark Sweep (Hot L2) & Cold-GDDR6 Validation

Each hot Qwen4-35B-A3B linear shape was swept across `ks1_r8`, `ks2_r4`, `ks4_r2`, `ks8_r1`, `ks16_r1`, `t1_2row` (`T=1`), and `xmx_n16` (`8×16×16` BF16→FP32 DPAS) for `T ∈ {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}` (40 reps after 6 warmup reps).

| Stage / Shape | Dtype | `T=1` best (`us`) | `T=2` best (`us`) | `T=3` best (`us`) | `T=4` GEMV vs XMX (`us`) | `T=6` GEMV vs XMX (`us`) | `T=8` GEMV vs XMX (`us`) | `T=16` GEMV vs XMX (`us`) | Chosen Rule (Micro + Cold-GDDR6 Validated) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gdn_qkvz_tp1` (`12288×2048`) | FP8 | `t1_2row` `28.8` | `ks1_r8` `41.7` | `ks2_r4` `43.6` | `48.7` vs **`47.6`** | `64.5` vs **`48.5`** | `105.1` vs **`49.4`** | `225.4` vs **`79.2`** | `t1_2row` (`T=1`), `ks1_r8` (`T=2..3`), **XMX `T>=4`** |
| `gdn_qkvz_tp2` (`6144×2048`) | FP8 | `t1_2row` `14.4` | `ks1_r8` `18.4` | `ks1_r8` `22.7` | `26.2` vs `31.6` *(cold: XMX)* | `33.8` vs **`32.0`** | `54.3` vs **`32.5`** | `117.2` vs **`46.1`** | `t1_2row` (`T=1`), `ks1_r8`/`ks2_r4` (`T=2..3`), **XMX `T>=4`** *(cold GDDR6 validated)* |
| `qsa_qkv_tp1` (`9216×2048`) | FP8 | `t1_2row` `21.1` | `ks2_r4` `28.2` | `ks2_r4` `33.1` | **`38.0`** vs `45.7` | `49.1` vs **`46.9`** | `79.5` vs **`47.8`** | `186.2` vs **`62.8`** | `t1_2row` (`T=1`), `ks2_r4` (`T=3..5`), **XMX `T>=6`** |
| `qsa_qkv_tp2` (`4608×2048`) | FP8 | `t1_2row` `12.4` | `ks2_r4` `15.4` | `ks2_r4` `18.2` | `20.8` vs `30.7` *(cold: XMX)* | `27.1` vs `31.2` | `41.6` vs **`32.1`** | `102.9` vs **`45.5`** | `t1_2row` (`T=1`), `ks2_r4` (`T=3`), **XMX `T>=4`** *(cold GDDR6 validated)* |
| `gdn_qsa_out_tp1` (`2048×4096`) | FP8 | **`t1_2row` `9.8`** *(was `ks2_r4` `11.0`)* | **`ks1_r8` `12.6`** | **`ks1_r8` `14.8`** | **`17.0`** vs `21.7` | `22.5` vs **`22.0`** | `35.1` vs **`22.1`** | `89.1` vs **`28.2`** | `t1_2row` (`T=1`), **`ks1_r8` (`T=2..5`)**, **XMX `T>=6`** *(validated `-59 us` at `T=4`)* |
| `gdn_qsa_out_tp2` (`2048×2048`) | FP8 | **`t1_2row` `5.4`** *(was `ks2_r4` `6.2`)* | **`ks1_r8` `7.0`** | `ks2_r4` `8.6` | `9.7` vs `11.1` *(cold: XMX)* | `12.4` vs **`11.2`** | `19.8` vs **`11.2`** | `43.8` vs **`14.4`** | `t1_2row` (`T=1`), `ks1_r8` (`T=2`), `ks2_r4` (`T=3`), **XMX `T>=4`** |
| `gr_down` (`256×8192`, ×80/step) | FP8 | **`ks16_r1` `4.2`** *(was `ks8_r1` `4.7`)* | **`ks16_r1` `4.8`** | **`ks16_r1` `5.6`** | **`ks16_r1` `6.5`** vs `32.0` | **`ks16_r1` `8.0`** vs `31.9` | **`ks4_r2` `10.6`** vs `31.9` | **`ks8_r1` `27.4`** vs `42.3` | **`ks16_r1` (`T<=6`), `ks4_r2` (`T=7..8`), `ks8_r1` (`T>8`)**; never XMX |
| `moe_shared_dn_tp1` (`2048×512`) | FP8 | **`t1_2row` `2.7`** | `ks1_r8` `3.3` | `ks1_r8` `3.7` | `4.1` vs **`3.9`** | `5.1` vs **`4.0`** | `8.4` vs **`4.0`** | `18.1` vs **`5.2`** | `t1_2row` (`T=1`), `ks1_r8` (`T=2..3`), **XMX `T>=4`** |
| `moe_shared_dn_tp2` (`2048×256`) | FP8 | **`t1_2row` `2.5`** | `ks1_r8` `2.7` | `ks1_r8` `3.0` | `3.2` vs `3.4` | `3.8` vs **`3.4`** | `4.9` vs **`3.4`** | `10.5` vs **`3.5`** | `t1_2row` (`T=1`), `ks1_r8` (`T=2..3`), **XMX `T>=4`** |
| `moe_shared_up_tp1` (`1024×2048` SwiGlu) | FP8 | **`ks2_r4` `4.0`** *(was `ks4_r2` `4.3`)* | **`ks2_r4` `4.3`** | **`ks2_r4` `4.9`** | **`6.1`** vs `19.5` | **`7.3`** vs `19.9` | **`9.0`** vs `19.4` | **`21.5`** vs `24.7` | **`ks2_r4` (`T<=8`), `ks4_r2` (`T>8`)**; never XMX |
| `moe_shared_up_tp2` (`512×2048` SwiGlu) | FP8 | `ks4_r2` `3.2` / `ks2_r4` `3.3` | `ks2_r4` `3.7` | **`ks2_r4` `4.0`** | **`4.4`** vs `19.2` | **`5.2`** vs `19.3` | **`ks4_r2` `5.9`** vs `19.3` | **`ks8_r1` `17.3`** vs `24.5` | **`ks2_r4` (`T<=6`), `ks4_r2` (`T=7..8`), `ks8_r1` (`T>8`)**; never XMX |
| `dflash_mlp_up` (`12288×2048` SwiGlu) | FP8 | `ks1_r8` `23.8` | `ks1_r8` `27.9` | `ks1_r8` `33.3` | **`ks2_r4` `42.9`** vs `59.7` | **`ks2_r4` `54.6`** vs `61.2` | `70.7` vs **`65.3`** | `160.4` vs **`81.3`** | `ks1_r8` (`T<=3`), **`ks2_r4` (`T=4..7`)**, **XMX `T>=8`** |
| `qsa_idx_qk` (`640×2048`) | BF16 | **`ks2_r4` `3.0`** *(was `ks4_r2` `3.5`)* | **`ks2_r4` `3.2`** | **`ks2_r4` `3.7`** | **`4.2`** vs `8.7` | **`4.5`** vs `8.7` | **`5.0`** vs `8.8` | `17.2` vs **`10.4`** | **`ks2_r4` (`T<=8`)**, **XMX `T>=12`** |
| `router` (`257×2048`) | BF16 | `ks4_r2`/`ks8_r1` `2.9` | `2.9` | `2.9` | `2.9` | `2.9` | `3.2` | `11.4` | `ks8_r1` (no XMX; `N=257` not mult of 16) |
| `gdn_ab` (`64/32×2048`) | BF16 | `ks16_r1` `2.9` | `2.9` | `2.9` | `2.9` | `2.9` | `2.9` | `6.8`–`7.0` | `ks16_r1`; never XMX |
| `lm_head` (`248320/124160×2048`) | FP8 | `t1_2row` `856`/`431` | `ks1_r8` `873`/`438` | `ks1_r8` `889`/`447` | `958` vs `984` *(cold: XMX `963` vs `1104`)* | `1292` vs **`1010`** | `2079` vs **`984`** | `4488` vs **`1479`** | `t1_2row` (`T=1`), `ks1_r8` (`T=2..3`), **XMX `T>=4`** *(cold GDDR6 validated)* |

### Important L2-Hot vs Cold-GDDR6 Finding
Raising `lm_head` and TP2 `gdn_qkvz`/`gdn_out` XMX crossovers from `T=4` to `T=5/6` won in the isolated L2-hot microbenchmark, **but regressed real end-to-end `T=4`** (`16_lm_head` `962.7 → 1,103.9 us`, TP2 `T=4` `11,903 → 12,572 us`) because streaming cold GDDR6 weights across 40 layers favors XMX's higher arithmetic hiding already at `T=4`. Validating against `qwengine-profile` kept `T>=4` XMX for `lm_head`/TP2 large shapes while keeping the verified `T>=6` crossover for `gdn_out`/`qsa_o` TP1 (`-59 us` at `T=4`) and `qsa_qkv` TP1, `T>=8` for large SwiGLU, `T>=12` for `qsa_idx_qk`, and all Split-K/`t1_2row` wins.

---

## 2. End-to-End Before → After (`qwengine-profile` & `qwengine-bench`)

| Metric | Before Item 3 (after Item 2 `eeeee5f`) | After Item 3b | Delta (Item 3 alone) | Cumulative vs `2c62b2b` |
|---|---:|---:|---:|---:|
| **TP1 `T=1` (`--no-mtp`)** | `8,589.94 us` (`116.42 tok/s`) | **`8,477.38 us` (`117.96 tok/s`)** | **`-112.6 us` (`+1.3%`)** | **`-112.6 us`** |
| **TP1 `T=4` serialized SUM** | `15,662.2 us` | **`15,323.8 us`** | **`-338.4 us` (`+2.2%`)** | **`-338.4 us`** |
| **TP1 DF2 `T=1` / `T=2` / `T=3`** | `9,833` / `11,844` / `13,415 us` | **`9,736` / `11,609` / `13,171 us`** | **`-97` / `-235` / `-245 us`** | **`-97` / `-235` / `-245 us`** |
| **TP1 DF2 `T=4` / `T=8`** | `14,411` / `18,625 us` (`53.69`) | **`14,364` / `18,588 us` (`53.80`)** | `-47` / `-37 us` | `-47` / `-37 us` |
| **TP2 `T=1` (`--no-mtp`)** | `7,410.06 us` (`134.95 tok/s`) | **`7,354.70 us` (`135.97 tok/s`)** | **`-55.4 us` (`+0.8%`)** | **`-153.3 us` (`+2.1%`)** |
| **TP2 DF2 `T=1` / `T=2` / `T=4`** | `8,733` / `10,137` / `11,904 us` | **`8,672` / `10,014` / `11,839 us`** | **`-62` / `-123` / `-65 us`** | **`-169` / `-407` / `-466 us`** |
| **TP2 DF2 `T=8`** | `14,865.10 us` (`67.27 steps/s`) | **`14,831.23 us` (`67.43 steps/s`)** | `-33.9 us` | **`-517.9 us` (`+3.5%`)** |
| **`qwengine-bench` TP2 `--spec none`** | `134.59 tok/s` | **`134.89 ± 0.05 tok/s`** | `+0.30 tok/s` | **`+2.8 tok/s`** |

**Verification gates:** `ctest` **6/6 passed** (`4.41 s`); greedy 48-token TP1 and TP2 parity **EXACT MATCH** vs baseline.
