# FEQ-NVQ2F-68 (`68 B/256w`, `2.125 bpw`) — Implementation & 40-Run Benchmark Report

**Date:** 2026-12-20  
**Host:** `MacBookPro14,2` — Intel Core `i5-7267U` (2C/4T, `AVX2+FMA+F16C`), `8 GiB` LPDDR3, `64 MB` eDRAM, NVMe SSD  
**Model:** `Qwen/Qwen4-35B-A3B` (`40` layers × `256` routed experts = `10,240` experts, zero dropped layers/experts)  
**Binary / Flags:** `feq/qmxy_qwen4_256` (`--lru-mb 1600 --threads 2 --gpu off --main-bhdr-k 0`; MTP runs use `--mtp-k 8 --bhdr-k 8 --mtp-top-k 2 --mtp-min-margin 1.5`)  
**Raw receipt:** [`feq-nvq2f68-bench.json`](feq-nvq2f68-bench.json) (`40/40` rows, rotated config order, 2 cycles × 4 prompts × 5 configs, exit 0)

---

## 1. What `FEQ-NVQ2F-68` Changes

`VQ4_256` (`66 B/256w`, `2.062 bpw`) decodes every byte via scalar L1d table loads (`g_vq4_u32[p[0..7]]`), stalling at `2.05 GB/s` 1T on AVX2.

`FEQ-NVQ2F-68` (`68 B/256w`, `2.125 bpw`) stores **16 specialized 2D 16-entry codebooks** selected per 64-weight group in `FWHT-256` space. Each codebook fits in a single `xmm` register and executes directly via `vpshufb` (`AVX2`) / `vqtbl1q_u8` (`ARM64 NEON`) + `maddubs` `u6` (`bias = 32`, worst-case `int16` sum `32,004 ≤ 32,767`, zero activation shuffling). Exact `4 KiB`-aligned single-`pread()` expert layout: `gate_up = 136` pages, `down = 68` pages, `pair = 204` pages (`835,584 B/expert`, `213,909,504 B/layer`, **`7.969 GiB`** total vs `7.734 GiB` for `VQ4_256`).

- **Codebook:** `feq/codebooks/nvq2f68_cb_16x16x2_f32.bin` (`2,048 B`, SHA-256: `88eb12f2707009daab4270e70e05348eef48a87e77ce9e8c3570b937abd0ff7f`)
- **Held-out OOS fidelity** (`L01/L10/L20/L30/L39`, train `0..15`, OOS `16..23`, [`../nvq2f68_oos_receipt.json`](../nvq2f68_oos_receipt.json)): **`10.725 dB` FP32 cb / `10.718 dB` `u7` / `10.698 dB` `u6` (`cos = 0.95648`)** — **`+0.536 dB`** over `VQ4_256` (`10.162 dB`, `cos = 0.95061`).
- **Kernel microbenchmark (`i5-7267U` 1T GU, 173–179 MB):** `84.51 ms` (`2.05 GB/s`, `VQ4_256`) → **`29.10 ms` (`6.13 GB/s`, `2.86×` faster)**.
- **Parity test (`tests/test_nvq2f68.c`, AVX2 & `SCALAR=1`):** `K=1` max err `2.384e-07`, `K=2..8` `0.000e+00`, `+127` overflow `0.000e+00`, real `L00 E0` matvec vs `Q4_256`: **`11.120 dB` (`cos = 0.96059`)**.

---

## 2. Full 40-Run Interleaved Results (`8 GiB` NVMe Streaming)

| Config | Pass | `dec` med (mean) `[min-max]` t/s | `pf` med (mean) t/s | `MOE` med (ms) | `LRU` wait med (ms) | `M+L` med (ms) | `COMP` med (ms) | `SUM` med (ms) | Est. RAM-res t/s\* |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vq4_mtp8_q8` (old default) | `6/8` | `2.588` (`2.501`) `[1.927-3.104]` | `4.43` (`4.85`) | `292.0` | `413.5` | `701.1` | `601.2` | `993.8` | `4.09` (`4.35`) |
| `vq4_mtp8_q12` | `6/8` | `2.592` (`2.703`) `[1.710-3.860]` | `5.01` (`4.94`) | `278.4` | `427.9` | `737.3` | `567.1` | `1024.4` | `4.34` (`4.62`) |
| `vq4_nospec` | `6/8` | `2.213` (`2.429`) `[1.794-3.337]` | `4.70` (`4.92`) | `119.3` | `199.8` | `320.5` | `248.5` | `448.3` | `4.03` (`4.03`) |
| **`nvq_mtp8_q12`** | `6/8` | **`2.651`** (`2.657`) `[1.868-3.818]` | **`5.32`** (`5.36`) | **`139.1`** | `463.1` | **`608.0`** | **`481.8`** | **`948.2`** | **`5.16`** (`5.29`) |
| **`nvq_nospec`** | `6/8` | `2.214` (`2.282`) `[1.572-3.323]` | **`6.11`** (`6.04`) | **`56.7`** | `244.9` | **`301.8`** | **`203.1`** | `448.4` | **`4.93`** (`4.99`) |

\* *Derived estimate for `LRU = 0` (16 GiB+ RAM-resident host with the same 2C CPU): `avg_toks_per_step / ((SUM - LRU + avg_mtp_ms) / 1000)`. Not yet measured on a physical 16 GiB machine.*

- **MTP stats (median):** `vq4_mtp8_q8` `acc=46.9%`, `2.58 tok/step`, `4.5 ms` draft; `vq4_mtp8_q12` `acc=51.0%`, `2.40 tok/step`, `4.4 ms`; `nvq_mtp8_q12` `acc=49.5%`, `2.30 tok/step`, `5.6 ms`.
- **LRU stats (median):** `hit_rate` `56.8%` (`vq4_mtp8_q8`), `62.1%` (`vq4_mtp8_q12`), `67.7%` (`vq4_nospec`), `63.2%` (`nvq_mtp8_q12`), `69.4%` (`nvq_nospec`); `nvme_read` `12.27 / 12.91 / 11.24 / 14.34 / 12.59 GiB`.
- **Peak RSS / swap:** `maxrss` `3,136.5–3,146.7 MiB` (MTP), `2,844.7–2,844.8 MiB` (`nospec`). Swap delta was `0.0 MiB` on `38/40` runs; `2` `c2 nvq_mtp8_q12` rows (`ARC_C_1`: `278.0 MiB`, `MMLU_PRO_biology`: `178.2 MiB`) logged transient swap despite identical RSS (`3,081 / 3,130 MiB`).
- **Task pass rate:** `ARC_C_1`, `GSM8K_1`, and `MMLU_PRO_biology` passed **`100%`** (`30/30`) across every config. All `HumanEval_0` runs hit the `160`-token cap (`VQ4`: `SyntaxError` on line 3; `NVQ2F-68`: `IndentationError` on line 13).

### Paired Ratios (Median Over All 8 `(cycle, item)` Pairs)

| Comparison | `dec` ratio (wins) | `pf` ratio (wins) | `MOE` speedup | `Δ(M+L)` savings | `COMP` (`SUM-LRU`) speedup |
| :--- | :---: | :---: | :---: | ---: | :---: |
| `nvq_mtp8_q12` vs `vq4_mtp8_q8` | `0.987×` (`4/8`) | **`1.224×`** (`6/8`) | **`2.11×`** | **`+77.8 ms`** | **`1.33×`** |
| `nvq_mtp8_q12` vs `vq4_mtp8_q12` | `0.972×` (`2/8`) | **`1.097×`** (`6/8`) | **`2.01×`** | **`+131.4 ms`** | **`1.30×`** |
| `vq4_mtp8_q12` vs `vq4_mtp8_q8` | `1.033×` (`6/8`) | `1.041×` (`4/8`) | `1.05×` | `+32.2 ms` | `1.04×` |
| `nvq_nospec` vs `vq4_nospec` | `0.951×` (`3/8`) | **`1.152×`** (`7/8`) | **`2.08×`** | `-9.3 ms` | **`1.23×`** |

---

## 3. Why `LRU` Rose on `nvq_nospec` (Verified Diagnosis)

1. **`LRU` measures *exposed* wait time, not total SSD read time:** in `feq/qmxy_qwen4_256.c`, `lru_w` wraps `qmxy_lru_wait_item()` *after* Phase-0 hits finish computing. Halving `MOE` (`119.3 → 56.7 ms` on `nospec`) causes the CPU to arrive at the wait barrier `~63 ms` earlier, exposing NVMe latency previously hidden behind `MOE`.
2. **Raw `pread()` check (`qmxy_tune --vq4-file` back-to-back):**
   - `layer_00.vq4`: `1,497.3 MiB/s` (`QD=16`) vs `layer_00.nvq2f68`: `1,340.2 MiB/s` (`QD=16`)
   - `layer_20.vq4`: `942.4 MiB/s` (`QD=12`) vs `layer_20.nvq2f68`: `1,415.8 MiB/s` (`QD=16`)
   No filesystem/fragmentation penalty on `.nvq2f68`. (`QD=16` won `3/4` sweeps.)

---

## 4. Honest Bottom Line

- **What improved unequivocally:** **`2.0–2.1×` faster end-to-end `MOE`** (`2.86×` kernel), **`1.10–1.22×` faster prefill** (`6/8` to `7/8` paired wins; `nospec` `4.70 → 6.11 t/s`), **`1.23–1.33×` faster non-I/O compute (`COMP`)**, **`+78 to +131 ms` lower `M+L` on `MTP K=8`**, and **`+0.536 dB` higher OOS expert SNR** in only `+3.0%` bytes.
- **On `8 GiB` NVMe streaming:** decode is **NVMe-bound (~parity)**: `2.651` vs `2.588 t/s` unpaired median (`0.987×` paired median due to divergent generation lengths/`nvme_read`), ~`2.0 words/sec` typical.
- **On `16 GiB+` RAM-resident hosts (`LRU = 0`):** projected **`~5.16 t/s`** (`+26%` vs `vq4_mtp8_q8`'s `4.09 t/s`, `+19%` vs `vq4_mtp8_q12`'s `4.34 t/s`) on `MTP K=8` and **`4.93 t/s`** (`+22%`) on `nospec` even on a 2017 dual-core CPU.
- **Next high-leverage tier:** `FEQ-AVQ3-98` (`98 B/256w`, `3.06 bpw`, `vpshufb`, **`14.304 dB`** in codec lab vs `RVQ92_sym10`'s `13.721 dB` — future work, not yet encoded).
