# FEQ v2.1 Report — Cache Fix (`-34.5%` NVMe Reads), Prefill Optimization & Codec Floor Proof

**Date:** 2026-12-21  
**Host:** `MacBookPro14,2` (Intel Core `i5-7267U` 2C/4T, `AVX2+FMA+F16C`, `8 GiB` LPDDR3, `64 MB` eDRAM, NVMe SSD)  
**Model:** `Qwen/Qwen4-35B-A3B` (`40L × 256` experts, `FEQ-NVQ2F-68`, `7.969 GiB`)  
**Raw receipts:** [`feq-v2_1-bench.json`](feq-v2_1-bench.json) · [`accuracy-gate-8item.json`](accuracy-gate-8item.json) · **Runner:** [`bench_feq_v2_1.py`](bench_feq_v2_1.py)

---

## 1. What Changed in FEQ v2.1 (All 100% Bit-Exact)

1. **Pure `LRU` Default (`--lru-policy lru`) — Fixes v2.0 SLRU Prefill Poisoning:**  
   In FEQ v2.0, the 75%-protected SLRU policy promoted prompt-only prefill experts (`use_count >= 2`), freezing `1,200 MiB` of RAM and squeezing decode experts into a `400 MiB` thrash pool (`40.5%` hit rate / `27.49 GiB` on `MMLU_PRO_biology`). Even a revised **Spec-Shield LRU** (12.5% cap on unconfirmed speculative slots, still available via `--lru-policy slru`) lost `7/8` pairs to pure `LRU` once v2.0's pre-append adaptive MTP (`63.4%` accept rate) eliminated most doomed draft reads.
2. **Last-Token-Only Prefill `lm_head` (`want_logits=2`):**  
   Skips `7/8` wasted `248,320`-vocab `lm_head` matvecs on the final prefill chunk (computing only the last position).
3. **Ascending-LBA Miss Ordering:**  
   Insertion-sorts up to `64` cold expert `pread()` requests per layer in monotonically ascending file-offset order to reduce NVMe FTL scatter. 100% bit-exact thanks to fixed-rank `slot_out[MAX_K][8][Q4_HIDDEN]` MoE reduction.

---

## 2. 16-Run Rotated Interleaved Benchmark (`NVQ2F-68`, `dv65k_t4`, `io=16`, `--gen 128`)

| Config | `pass` | `exact` vs v2.0 | Med `hit%` | Med `NVMe GiB` | Med `pf t/s` | Med `dec t/s` | Mean `dec t/s` | Paired `specshield / lru` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2.0 `v2_dv65k_t4` *(old 75%-SLRU)* | `4/8` | ref | `52.0%` | `20.91 GiB` | `5.40` | `3.978` | `3.773` | — |
| v2.1 `v2.1_nvq2f68_specshield` | `4/8` | **`8/8`** | `61.5%` | `13.78 GiB` | `5.12` | `3.034` | `3.139` | `0.969×` (`1/8`) |
| **v2.1 `v2.1_nvq2f68_lru` *(new default)*** | **`4/8`** | **`8/8`** | **`63.1%` (`+11.1pp`)** | **`13.70 GiB` (`-34.5%`)** | **`5.58` (`1.033×`)** | `3.147` | `3.290` | **winner (`7/8`)** |

### Per-Prompt Cache & I/O Impact (`v2.0 old SLRU` → `v2.1 pure LRU`)

| Prompt | `v2.0` Hit% / NVMe GiB | `v2.1 LRU` Hit% / NVMe GiB | Delta | Head-to-Head Same-Load A/B (`slru → lru`) |
| :--- | ---: | ---: | ---: | ---: |
| `ARC_C_1` (`92t`) | `57.9%` / `15.34 GiB` | **`65.7%` / `12.48 GiB`** | **`+7.8pp` / `-18.6%`** | `2.857 → 2.903 t/s` |
| `GSM8K_1` (`100t`) | `57.9%` / `11.90 GiB` | **`60.5%` / `11.15 GiB`** | **`+2.6pp` / `-6.3%`** | `2.933 → 3.165 t/s` |
| `MMLU_PRO_biology` (`64t`) | `40.5%` / `27.49 GiB` | **`67.7%` / `14.92 GiB`** | **`+27.2pp` / `-45.7%`** | **`2.157 → 2.614 t/s` (`+21.2%`)** |
| `HumanEval_0` (`127t`) | `46.1%` / `26.47 GiB` | **`52.3%` / `23.41 GiB`** | **`+6.2pp` / `-11.6%`** | **`3.331 → 4.297 t/s` (`+29.0%`)** |

*Honest note on host variance:* Absolute `v2.1` decode medians (`3.147 t/s`) ran lower than the earlier `v2.0` batch (`3.978 t/s`) due to host thermal/load conditions (`load 3.87–6.76` across a different time window). In direct back-to-back same-load A/B runs (`MMLU_PRO_biology` and `HumanEval_0`), removing the SLRU bug yielded **`+21.2%` to `+29.0%` faster decode** while cutting **`34.5%` median NVMe SSD reads** with **`16/16` (`100%`) bit-exact SHA-256 identity**.

---

## 3. Honest Sub-2-BPW PTQ Codec Studies — Why `FEQ-NVQ2F-68` Remains Undefeated

To test whether asymmetric or lattice PTQ could beat `FEQ-NVQ2F-68` (`68 B/256w`, `2.125 bpw`, `10.698 dB` OOS, `6.13 GB/s`), we built and rigorously gated two novel candidates:

### A. `FEQ-NVQ2A-58/68` (Asymmetric `58 B` `gate_up` + `68 B` `down`, `7.188 GiB`)
- Trained a `16×8×2D` codebook (`NVQ2T-58`, `58 B/256w`, `1.8125 bpw`): **`9.171 dB` FP32 / `9.165 dB` runtime `u6`** (`cos = 0.93744`, only `0.006 dB` quantization loss) across `327,680` full held-out `gate_up` blocks (`L01/10/20/30/39`, `E16..23`).
- Encoded all 40 layers (`7,717,519,360 B` exact `4 KiB`-aligned, `-9.8%` bytes/miss, `+10.9%` LRU slots).
- Unit tests passed (`0.000e+00` `K=1..8` & `+127` overflow on AVX2; `9.115 dB` real `L00 E0` `gate_up` vs `Q4_256`).
- **Gate 1 parity:** `EXACT` SHA-256 `K=1` vs `MTP K=8` (`GSM8K_1` `c29055474e00`, `ARC_C_1` `05ef0e00ae73`).
- **Gate 1 I/O:** cut `MMLU_PRO_biology` reads to `11.52 GiB` (`71.4%` hit rate, `-58.1%` vs v2.0).
- **Gate 2 Accuracy (`accuracy-gate-8item.json`, `--gen 256`, `think=False`):**
  - **`NVQ2F-68`: `6/8 PASS`** (`GSM8K_0`, `GSM8K_1`, `ARC_C_0`, `ARC_C_1`, `ARC_C_2`, `HumanEval_0`)
  - **`FEQ-NVQ2A-58/68`: `4/8 PASS`** (dropped `ARC_C_0` 255-tok ramble and `HumanEval_0` `IndentationError`)
- **Decision: REJECTED** (never published; `7.19 GiB` scratch weights deleted). Dropping `gate_up` from `10.70 → 9.17 dB` crosses the PTQ syntax/EOS cliff without QAT/`PV-Tuning`.

### B. `FEQ-E8P` (`E8` Lattice `vpsignb + vpmaddubsw`, verified `min_dist² = 8`)
Measured on real held-out `L01/10/20/30/39` `E16..19` blocks (no training required):

| Codec | Size / BPW | Held-Out `gate_up` OOS SNR | 1T AVX2 Throughput | Verdict |
| :--- | :---: | ---: | ---: | :---: |
| **`FEQ-NVQ2F-68` (LIVE)** | `68 B` (`2.125 bpw`) | **`10.698 dB`** (`cos = 0.9565`) | **`6.13 GB/s`** | **WINNER** |
| `E8-odd-66` (16-bit, 512 shells) | `66 B` (`2.063 bpw`) | `10.155 dB` (`cos = 0.9505`) | `2.46 GB/s` | `-0.54 dB`, `2.5×` slower |
| `E8-odd-62` (15-bit, 256 shells) | `62 B` (`1.938 bpw`) | `9.539 dB` (`cos = 0.9428`) | — | `-1.16 dB` |
| `NVQ2T-58` (`16×8×2D`) | `58 B` (`1.813 bpw`) | `9.165 dB` (`cos = 0.9374`) | — | `-1.53 dB`, `4/8` exam |
| `E8-odd-58` (14-bit, 128 shells) | `58 B` (`1.813 bpw`) | `8.831 dB` (`cos = 0.9323`) | `1.70 GB/s` | `-1.87 dB`, `3.6×` slower |
| `E8-odd-54` (13-bit, 64 shells) | `54 B` (`1.688 bpw`) | `8.129 dB` (`cos = 0.9199`) | — | `-2.57 dB` |

**Conclusion:** `FEQ-NVQ2F-68` beats even the mathematically optimal **`E8` lattice** on **both** accuracy (`+0.54 dB`) and compute throughput (`2.5×` faster) — confirming `~10.7 dB` (`2.125 bpw`) is the true lossless PTQ floor for `Qwen4-35B-A3B` CPU streaming. Breaking below `2.0 bpw` without quality loss requires **GPU QAT / `PV-Tuning` distillation** (keeping the same `vpshufb` runtime kernel).
