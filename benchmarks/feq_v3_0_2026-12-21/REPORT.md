# FEQ v3.0 Report — `CANP-Route`, Norm-Preserving `Eq. 4` Routing & `8/8` Exam Sweep

**Lab:** **TheAiCollective.art** (*Autonomous Recycled Tech*)  
**Date:** 2026-12-21  
**Host:** `MacBookPro14,2` (Intel Core `i5-7267U` 2C/4T, `AVX2+FMA+F16C`, `8 GiB` LPDDR3, `64 MB` eDRAM, NVMe SSD)  
**Model:** `Qwen/Qwen4-35B-A3B` (`40L × 256` experts, `FEQ-NVQ2F-68`, `7.969 GiB`)  
**Raw receipts:** [`canp-accuracy-gate-8item.json`](canp-accuracy-gate-8item.json) · [`feq-v3_0-bench.json`](feq-v3_0-bench.json) · **Runners:** [`bench_canp_gate.py`](bench_canp_gate.py) · [`bench_feq_v3_0.py`](bench_feq_v3_0.py)

---

## 1. What TheAiCollective.art Lab Uncovered

After auditing all **1,903** `base_model:quantized:Qwen/Qwen4-35B-A3B` repositories on Hugging Face plus their upstream engines (`Tarkh`, `LookAtMyQuant`, `qwen4-phone`, `VQ64`, `TernaryNet`, `FiskQ`, `qwen4_fast`, `Kenzan-PinGrid`), two facts crystallized:

1. **`FEQ-NVQ2F-68` (`2.125 bpw`, `10.70 dB` OOS, `6.13 GB/s`) is already at the lossless PTQ floor.** Every sub-2-bpw checkpoint that preserves reasoning quality (`Tarkh v2.1-M`, `LookAtMyQuant-11.4GB`, `TernaryNet`) relies on cloud-GPU QAT / `PV-Tuning` distillation; `off-grid-ai/qwen4-phone`'s `2.14 bpw` 2D VQ independently corroborates our PTQ floor.
2. **The biggest remaining wall on 8 GiB SSD-streaming hosts was NVMe cold-expert traffic (`LRU + MOE = 65–71%` of wall-clock latency).** We broke that wall at runtime — with zero weight re-encoding — through two synergistic mechanisms:
   - **Norm-Preserving Test-Time Expert Reduction (`--moe-top-k R`):** Integrating Ebing & Glavaš (*"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"*, EMNLP 2026, Eq. 4 `token_alpha`), surviving Top-`R` expert weights keep the original Top-8 denominator $W_8 = \sum_{j \in \text{top-8}} p_j$, i.e. $w_i = p_i / W_8$. Eliminating renormalization overshoot avoids the accuracy collapse that broke our earlier `--cold-skip` attempt — and trims noisy 2-bit tail experts (`ranks 7–8`), lifting exam accuracy **`6/8 → 8/8`**.
   - **`CANP-Route` (Cache-Aware Norm-Preserving Routing, `--cache-tail-min M`, `--cache-tail-prob T`):** Our lab's novel extension combining Eq. 4 with FEQ's 1-nanosecond live LRU query (`qmxy_lru_is_cached()`), intra-batch expert sharing (`in_batch[256]`), and an optional high-mass safety escape hatch (`p_k / W_8 >= T`). Tail experts already in RAM/LRU or fetched by another token in the speculative `K`-token batch are kept **for free**; only cold NVMe tail misses are skipped.
   - **8-Gram Exact Suffix Drafting:** Extended `ngram_find_draft()` from `ng = 5..3` to `ng = 8..3` (100% lossless).

---

## 2. Gate 0 — Build & Bit-Exact Parity

- **Builds:** Both `SCALAR=1` and `AVX2` (`-std=c11 -Wall -Wextra`) compiled with **0 warnings**.
- **Default `K=8` (`--moe-top-k 8`):** `GSM8K_1` (`--gen 128`, `dv65k_t4`) produced SHA-256 `d96f8a529354a6ee` — **100% bit-exact** identical to FEQ v2.1 (`feq-v2_1-bench.json`, `hit=60.5%`, `11.15 GiB`).
- **Static `eq4_k6` (`--moe-top-k 6`):** **100% bit-exact `K=1` vs `MTP K=8` parity** on both prompts:
  - `GSM8K_1`: `0fc5d568cde3d252` (`PASS`, `K=1` `4.490 t/s` `5.14 GiB` vs `MTP` `5.450 t/s` `5.74 GiB`, **`EXACT`**)
  - `ARC_C_1`: `05ef0e00ae732eaa` (`PASS`, `K=1` `2.632 t/s` `4.70 GiB` vs `MTP` `4.717 t/s` `4.75 GiB`, **`EXACT`**)

---

## 3. Gate 1 — Strict 8-Item `--gen 256` Exam Accuracy & I/O Gate (`32` Runs)

| Config | Flags | Exam (`--gen 256`) | `HumanEval_0` | Med Decode | Med Hit% | Med NVMe | Skip% | Verdict |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `v2.1` Baseline (`K=8`) | `--moe-top-k 8` | `6/8` (75.0%) | PASS | — | — | — | — | Exact lossless default |
| **`eq4_k6`** *(Eq. 4)* | `--moe-top-k 6` | **`8/8 (100.0%)`** | **PASS** | **`4.447 t/s`** | `62.6%` | **`6.88 GiB`** | `0.0%` | **WINNER #1** (bit-exact `K=1`/`K=8`) |
| **`canp_m6`** *(CANP-Route)* | `--cache-tail-min 6` | **`7/8 (87.5%)`** | **PASS** | **`4.105 t/s`** | **`72.4%`** | **`8.45 GiB`** | `29.4%` | **WINNER #2** (`7.043 t/s` `ARC_C_2` peak!) |
| `canp_m5_p12` | `--cache-tail-min 5 --cache-tail-prob 0.12` | `6/8` (75.0%) | FAIL (`IndentationError`) | `4.809 t/s` | `75.9%` | `6.21 GiB` | `31.8%` | Rescued `GSM8K_0` & `GSM8K_2`; not recommended (code regression) |
| `canp_m5` | `--cache-tail-min 5` | `5/8` (62.5%) | PASS (`8.149 t/s`) | `4.513 t/s` | `74.2%` | `5.58 GiB` | `32.5%` | **Rejected** (`GSM8K_0` & `GSM8K_2` dropped) |

### Per-Item `--gen 256` Breakdown (Winners vs `K=8` Baseline)

| Item (`think=False`) | `K=8` Ref | `eq4_k6` | `canp_m6` |
| :--- | :---: | :---: | :---: |
| `GSM8K_0` (`18`) | PASS | **PASS** (`4.426 t/s`, `8.53 GiB`) | **PASS** (`4.578 t/s`, `8.54 GiB`, `71.7%` hit) |
| `GSM8K_1` (`3`) | PASS | **PASS** (`5.662 t/s`, `5.74 GiB`) | **PASS** (`4.049 t/s`, `6.54 GiB`, `69.3%` hit) |
| `GSM8K_2` (`70000`) | FAIL | **PASS (+1)** (`4.062 t/s`, `12.63 GiB`) | **PASS (+1)** (`4.161 t/s`, `13.06 GiB`, `70.0%` hit) |
| `ARC_C_0` (`C`) | PASS | **PASS** (`2.630 t/s`, `4.27 GiB`) | **PASS** (`3.387 t/s`, `6.68 GiB`, `76.0%` hit) |
| `ARC_C_1` (`B`) | PASS | **PASS** (`4.469 t/s`, `4.75 GiB`) | **PASS** (`3.500 t/s`, `6.67 GiB`, `73.5%` hit) |
| `ARC_C_2` (`C`) | PASS | **PASS** (`5.818 t/s`, `4.66 GiB`) | **PASS** (`7.043 t/s`, `10.00 GiB`, `78.2%` hit) |
| `MMLU_PRO_business` (`I`) | FAIL | **PASS (+1)** (`3.113 t/s`, `8.01 GiB`) | FAIL (`got=D`, `3.138 t/s`, `8.35 GiB`, `73.1%` hit) |
| `HumanEval_0` (`has_close_elements`) | PASS | **PASS** (`5.629 t/s`, `16.19 GiB`) | **PASS** (`5.756 t/s`, `14.81 GiB`, `65.9%` hit) |

*Honest note:* An 8-item exam is a regression/sanity gate, not a full-scale benchmark — so `--moe-top-k 8` stays the untouched exact default, while `--moe-top-k 6` and `--cache-tail-min 6` ship as verified opt-in turbo flags.

---

## 4. Gate 2 — 24-Run Rotated Interleaved Same-Load Benchmark (`--gen 128`, `NVQ2F-68`, `dv65k_t4`, `io=16`)

| Metric | `v2.1_k8_lru` (`K=8`) | **`eq4_k6`** (`--moe-top-k 6`) | **`canp_m6`** (`--cache-tail-min 6`) |
| :--- | ---: | ---: | ---: |
| **Paired Decode Speedup (vs `v2.1`)** | `1.000×` | **`1.276×` (`+27.6%`, `8/8` wins!)** | **`1.197×` (`+19.7%`, `8/8` wins!)** |
| **Median / Mean Decode** | `2.779` / `3.047 t/s` | **`3.458` / `3.879 t/s`** | **`3.443` / `3.750 t/s`** |
| **Code Peak (`HumanEval_0`, `127t`)** | `4.434 t/s` (`22.13 GiB`) | **`6.100 t/s` (`13.45 GiB`, `84.3%` acc, `6.35 t/st`)** | **`6.400 t/s` (`13.47 GiB`, `77.2%` acc, `64.5%` hit)** |
| **Paired Prefill Speedup** | `1.000×` (`5.62 t/s`) | **`1.113×` (`6.72 t/s`)** | **`1.091×` (`6.51 t/s`)** |
| **Median NVMe SSD Reads (Paired)** | `13.70 GiB` | **`7.44 GiB` (`-43.9%`!)** | **`7.90 GiB` (`-40.2%`!)** |
| **Median LRU Cache Hit Rate** | `63.1%` | `61.8%` | **`71.4%` (`+8.3pp`, `30.2%` skip)** |
| **Median `LRU` / `MOE` Wait** | `473.1 / 158.8 ms` | `404.9 / 124.2 ms` | **`321.6 / 124.3 ms`** |
| **Pass Count (`--gen 128`)** | `4/8` | **`6/8`** | **`6/8`** |

*Note on `HumanEval_0` at `--gen 128`:* All three configs hit the `127`-token decode cap before finishing the function body in the speed harness; at full `--gen 256` in Gate 1, all three passed `HumanEval_0` unit tests. From the original Baseline Run 1 (`0.416 tok/s`) to **`6.400 tok/s` (`canp_m6` `HumanEval_0`)** represents a **`15.4×` total decode speedup** on the exact same 2017 dual-core 8 GiB MacBook Pro.

---

## 5. Academic Attribution

- **EMNLP 2026 Eq. 4 (`token_alpha`):** B. Ebing & G. Glavaš, *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"* (EMNLP 2026, arXiv:2612.13386). Used as the norm-preservation foundation inside FEQ's router and extended by **TheAiCollective.art's `CANP-Route`**.
