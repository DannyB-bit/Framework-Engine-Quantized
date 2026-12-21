# FEQ v2.0 Benchmark Report — 2026-12-21

**Host:** `MacBookPro14,2` (Intel Core `i5-7267U` 2C/4T, `AVX2+FMA+F16C`, `8 GiB` LPDDR3, `64 MB` eDRAM, NVMe SSD)  
**Model tier:** `Qwen/Qwen4-35B-A3B` (`40L × 256` experts, `FEQ-NVQ2F-68`, `7.969 GiB`, `2.125 bpw`)  
**Settings:** `--lru-mb 1600 --threads 2 --gpu off --main-bhdr-k 0 --gen 128`, `think=False`  
**Raw receipts:** [`feq-v2-bench.json`](feq-v2-bench.json) · **Runner:** [`bench_feq_v2.py`](bench_feq_v2.py)

---

## Summary Verdict

**`v2_dv65k_t4` wins cleanly and is now the FEQ v2.0 default** in `feq/chat_qwen4.py`:

- **`3.978 tok/s` median decode** (`3.773 tok/s` mean) vs `2.946 tok/s` (`v1_old_base`) and `2.420 tok/s` (`v2_nospec`).
- **`+35.8%` paired median decode vs `v1_old_base`** (`1.358×`, `6/8` wins, range `0.804×–1.491×`).
- **`+31.2%` paired median decode vs `v2_nospec`** (`1.312×`, **`8/8` clean sweep**, range `1.060×–2.628×`).
- **`32/32` (`100%`) bit-exact SHA-256 parity** across all 4 configs, 4 prompts, and 2 rotated cycles — zero greedy drift vs exact `v2_nospec`.
- Median MTP acceptance rose **`49.9% → 63.4%` (`+13.5pp`)** and `avg_toks/step` rose **`2.42 → 2.75`**.

---

## What Changed in FEQ v2.0

1. **eDRAM BPE-Prefix Draft Head (`--draft-vocab 65536`, `--bhdr-k 0`):**  
   Scans the first `65,536` contiguous rows of `lm_head` (`98.90%` vocab coverage vs `BHDR-8`'s `18.75%`; `49,152` rows = `51.1 MB` fits inside `64 MB` eDRAM at `97.92%` coverage) while always scoring EOS `{248044, 248046}` and rare prompt/generated tokens `>= N`. The main verifier (`forward_k`) remains **exact full `248,320` vocab** (`--main-bhdr-k 0`).
2. **Pre-Append Exact-Softmax Adaptive MTP (`--adaptive-mtp --mtp-p-stop 0.50 --mtp-p-cum 0.25`):**  
   Computes exact softmax `p_top1` over the draft head, drops low-confidence drafts *before* appending to `vtoks[]` (avoiding wasted cold SSD reads on doomed tokens), dynamically adapts draft depth via EMA, and applies a 3-reject skip cooldown.
3. **Zero-Cost N-Gram Prompt/Output Drafter (`--ngram-draft`):**  
   3–5-gram match over prompt+output history with `want_l=0` MTP KV catch-up. Used **`136` times (`40` accepted)** across the 8 `v2_dv65k_t4` runs, peaking at **`63` uses / `18` accepted** on `HumanEval_0` (`4.70 tok/step`).
4. **Bit-Exact `K=1..8` Determinism:**  
   - Fixed-rank MoE reduction (`slot_out[MAX_K][8][Q4_HIDDEN]`), eliminating NVMe completion-order FP drift and saving `1.5 MiB` static RAM.
   - Unified `K=1` vs `K=2..8` scale multiplication order (`(wsc * lsc) * xs[b]`) across `nvq2f68`, `vq4_u32`, and `vq4_u45`.
   - Unified `f16_slice_fn` (`K=1`) to match `f16_batch_slice_fn` (`K>=2`, single 8-wide accumulator `a0`).
   - Result: **`32/32` identical SHA-256 outputs** across `v1_old_base`, `v2_nospec`, `v2_dv49k_t2`, and `v2_dv65k_t4`.
5. **64-Slot Pipelined Async I/O + Segmented LRU (`--lru-policy slru|lru`, `IO_MAX_REQS 128`):**  
   Doubles single-batch cold expert queue capacity (`32 → 64`), removing the serial overflow stall on wide MTP batches, and adds SLRU probation (`use_count`: `0`=speculative/prefetch, `1`=real miss probation, `>=2`=protected working set up to 75% of cache).

---

## 32-Run Rotated Interleaved Summary (`n=8` per config, load avg `5.22–11.57`)

| Config | `pass` | `exact` | Med `dec t/s` | Mean `dec t/s` | Med `pf t/s` | Med `LRU hit` | Med `NVMe GiB` | Med `LRU ms` | Med `MOE ms` | Med `SUM ms` | Med `acc%` | Med `t/st` | `ng` used/acc | Paired vs `v1` | Paired vs `nospec` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_old_base` (`lru, q12, bhdr=8, t2`) | `4/8` | `8/8` | `2.946` | `3.216` | `6.40` | `64.3%` | `14.95` | `267.3` | `163.2` | `840.9` | `49.9%` | `2.42` | `0/0` | `1.000×` | — |
| `v2_nospec` (`slru, q16, no MTP`) | `4/8` | `8/8` | `2.420` | `2.699` | `5.42` | `60.4%` | `18.21` | `181.4` | `56.2` | `411.5` | — | — | `0/0` | `0.905×` (`2/8`) | `1.000×` |
| `v2_dv49k_t2` (`slru, q16, dv49k, t2`) | `4/8` | `8/8` | `3.180` | `3.243` | `5.14` | `52.3%` | `21.20` | `358.4` | `151.3` | `888.3` | `55.4%` | `2.59` | `140/44` | `1.017×` (`4/8`) | `1.121×` (`5/8`) |
| **`v2_dv65k_t4`** (`slru, q16, dv65k, t4`) | **`4/8`** | **`8/8`** | **`3.978`** | **`3.773`** | `5.40` | `52.0%` | `20.91` | `306.3` | `146.4` | `726.8` | **`63.4%`** | **`2.75`** | `136/40` | **`1.358×` (`6/8`)** | **`1.312×` (`8/8`)** |

---

## Per-Prompt Results (Cycle 0 / Cycle 1)

| Prompt | Grade (`nospec` ref) | `v1_old_base` (t/s, acc%) | `v2_nospec` (t/s) | `v2_dv49k_t2` (t/s, acc%) | **`v2_dv65k_t4`** (t/s, acc%, `ng`) | `v2_dv65k_t4 / v1` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `ARC_C_1` (`92t`) | `PASS` (`got=B`) | `1.802 / 2.785` (`39.4%`) | `1.758 / 3.170` | `2.995 / 3.632` (`54.4%`) | **`2.687 / 3.912`** (`60.5%`, `2/1`) | **`1.491× / 1.405×`** |
| `GSM8K_1` (`100t`) | `PASS` (`got=3`) | `3.396 / 3.106` (`60.4%`) | `1.619 / 1.983` | `2.893 / 3.365` (`66.7%`) | **`4.255 / 4.473`** (`66.3%`, `3/1`) | **`1.253× / 1.440×`** |
| `MMLU_PRO_biology` (`64t`) | `FAIL` (`got=F`, `--no-think`) | `2.322 / 2.103` (`34.7%`) | `2.189 / 2.650` | `2.072 / 2.412` (`53.2%`) | **`3.044 / 3.053`** (`66.7%`, `0/0`) | **`1.311× / 1.452×`** |
| `HumanEval_0` (`127t`) | `FAIL` (cap hit, identical) | `4.344 / 5.866` (`72.6%`) | `3.770 / 4.451` | `4.133 / 4.445` (`56.3%`) | `4.043 / 4.718` (`59.5%`, `63/18`) | `0.931× / 0.804×` |

---

## Honest Notes & Follow-Up Observations

1. **Grading parity (no regressions):** `MMLU_PRO_biology` (`got=F gold=J` in `--no-think` mode) and `HumanEval_0` (syntax error from hitting `--gen 128` cap mid-function) failed identically across all 4 configs including exact `v2_nospec`, with **32/32 identical SHA-256 outputs**. Keep `<think>` ON for reasoning accuracy.
2. **SLRU protected-cap trade-off:** Notice on long-prompt `MMLU_PRO_biology` and `HumanEval_0`, `slru` dropped median LRU hit rate (`68.3% → 40.5%` and `53.7% → 46.1%`), which explains `v2_dv65k_t4` trailing `v1_old_base` on `HumanEval_0` (`0.804–0.931×`) while winning `6/6` pairs on the other 3 prompts. `--lru-policy lru` remains available on the CLI; tuning the SLRU protected cap (or combining `lru` with `dv65k_t4`) is a clean follow-up experiment.
3. **Host load caveat:** All 32 runs ran under active desktop load (`load_avg_1m` `5.22–11.57`). Because config order was rotated across both prompts and cycles, paired relative gains are reliable; idle-host absolute tok/s will typically be higher.
4. **Tested & rejected during v2.0:**
   - `--cold-skip` (speculative expert drop): degraded `GSM8K_1` accuracy — **removed completely** to keep FEQ lossless.
   - `--mnorm-prefetch` on MTP `K>1`: serialized prefetch wait in `qmxy_lru_finish_batch()`, nearly doubling `LRU` wait (`363 → 691 ms`) — **kept off by default (`0`)**.
   - Prior Dec 20–21 studies (static hot-expert pinning, `xh`-average prefetch, lookahead oracle, `m-norm` prefetch under CPU load): all negative under this host's achievable regime.
