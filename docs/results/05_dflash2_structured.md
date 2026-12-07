# Item 5: DFlash2 Acceptance & Throughput on Code, JSON, and Structured Prompts (TP2)

**Branch / Commit:** `intel-b70-opt` @ `862eeeb` (measurement-only, zero code changes)
**Hardware:** 2× Intel Arc Pro B70 (`intel_gpu_bmg_g31`, PCIe P2P)
**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`
**Command (same for all 4 prompts, after PLE prewarm):**
```bash
./build-bmg/apps/qwengine \
  --model-dir "$MODEL" [--dflash-dir "$DFLASH" --spec dflash | --spec none] \
  --tp 2 --devices 0,1 --ctx 8192 --prefill-chunk 4096 --kv k8v8 --dense fp8 \
  --no-thinking --greedy --max-new 1200 --stats \
  --prompt "$(cat docs/results/prompts/<prompt>.txt)"
```
**Prompts saved in:** `docs/results/prompts/` (`01_cpp_code.txt`, `02_python_code.txt`, `03_json_schema.txt`, `04_structured_spec.txt`)
**Logs:** `scratch/perf_logs/item5/{01_cpp_code,02_python_code,03_json_schema,04_structured_spec}_{dflash,none}.{out,err}`

---

## Results (1,200 Generated Tokens Each, TP2 `--greedy --no-thinking`)

| Prompt | Workload Type | `--spec none` (`tok/s`) | `--spec dflash` (`tok/s`) | Speedup vs `none` | Tokens / Round | Accepted / Drafted | Acceptance by Draft Pos (1..7) |
|---|---|---:|---:|---:|---:|---:|---|
| [`01_cpp_code.txt`](prompts/01_cpp_code.txt) | C++20 thread-safe LRU cache + tests | `134.5` (`8.91 s`) | **`314.7`** (`3.81 s`) | **`2.34×`** | **`4.98`** | `958 / 1680` (`57.0%`) | `216, 182, 155, 129, 103, 92, 81` |
| [`02_python_code.txt`](prompts/02_python_code.txt) | Python 3.12 SQL parser + AST + tests | `134.4` (`8.92 s`) | **`320.0`** (`3.75 s`) | **`2.38×`** | **`5.06`** | `962 / 1650` (`58.3%`) | `206, 190, 173, 149, 110, 75, 59` |
| [`03_json_schema.txt`](prompts/03_json_schema.txt) | 12-service cloud microservice JSON | `134.3` (`8.93 s`) | **`335.9`** (`3.57 s`) | **`2.50×`** | **`5.31`** | `973 / 1582` (`61.5%`) | `194, 172, 150, 138, 121, 105, 93` |
| [`04_structured_spec.txt`](prompts/04_structured_spec.txt) | Markdown binary RPC protocol spec | `134.3` (`8.93 s`) | **`196.4`** (`6.10 s`) | **`1.46×`** | **`3.20`** | `824 / 2615` (`31.5%`) | `245, 178, 125, 93, 75, 62, 46` |
| **Mean (4 prompts)** | — | **`134.4 tok/s`** | **`291.8 tok/s`** | **`2.17×`** | **`4.64`** | — | — |

### Observations
- On realistic code and JSON generation, DFlash2 sustains **`4.98–5.31 tokens/round`** (`~63.2–63.3 verify+draft steps/s`), delivering **`314.7–335.9 tok/s`** (**`2.34×–2.50×`** faster than `--spec none` at `134.4 tok/s`).
- Even on prose-heavy structured Markdown tables (`04_structured_spec.txt`), DFlash2 averages **`3.20 tokens/round`** and **`196.4 tok/s`** (**`1.46×`** faster than `--spec none`).
- Contrast with `qwengine-bench` (`1.12 tok/round` on short README continuation): structured/code/JSON generation exhibits 3–5× higher draft acceptance because syntax, boilerplate, schemas, and identifiers are highly predictable to the 5-layer DFlash2 drafter.
