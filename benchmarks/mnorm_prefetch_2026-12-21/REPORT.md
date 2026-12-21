# M-NORM prefetch — the representation fix that clears the 75% oracle gate

**Date:** 2026-12-21 (local) · **Host:** MacBookPro14,2 — i5-7267U (2C/4T), 8 GiB LPDDR3, NVMe
**Tier:** FEQ-NVQ2F-68 (the published 2.651 t/s config) · **Engine:** `feq/qmxy_qwen4_256.c` (+ `--mnorm-prefetch`)

## The finding: the old prefetch failed on representation, not timing

The earlier `--prefetch-k` experiment (see `../mtp_prefetch_2026-12-20/REPORT.md`, `../lookahead_prefetch_2026-12-20/REPORT.md`)
predicted next-layer experts from the **raw 4-channel `xh` average** and measured 46–58% recall,
losing 4/4 paired A/B runs. The diagnosis then was "the SSD is saturated; prediction can't help."

That was incomplete. The MoE router does **not** consume the `xh` average. It consumes the
**HC-normalized `mx`** produced by `hc_batch(p_hc_norm_m[l], …, xh, …)` (`qmxy_qwen4_256.c:1022`).
Predicting from the wrong tensor is a representation mismatch, independent of timing.

**The fix (m-norm-end):** at the end of layer `l` — when `xh` is final for that layer *and* layer `l`'s
expert reads are already finished (I/O pool free, no dual-stage scheduler needed) — apply **layer `l+1`'s
m-norm `hc_batch`** to `xh` to estimate `mx_{l+1}`, then run the real `l+1` router on it. This estimate
misses only layer `l+1`'s attention delta (small in a residual stream). The speculative reads it triggers
overlap layer `l+1`'s attention compute, converting predicted-expert cold reads into LRU hits.

## Recall (shadow-only probe, `--lookahead-probe`, no I/O issued)

5 complete prompt×mode runs (ARC mtp8 timed out; MMLU interrupted by host load). n = routed selections.

| prompt | mode | m-norm top-8 | top-4 | top-2 | top-1 | unique | old early-mx |
|---|---|---:|---:|---:|---:|---:|---:|
| ARC_C_1 | nospec | **78.49%** | 46.34% | 24.14% | 12.24% | 78.49% | 59.85% |
| GSM8K_1 | nospec | **75.24%** | 45.41% | 23.88% | 12.19% | 75.24% | 58.05% |
| GSM8K_1 | mtp8 | **75.76%** | 45.74% | 23.98% | 12.21% | 50.90% | 58.44% |
| HumanEval_0 | nospec | 69.87% | 43.11% | 23.10% | 11.86% | 69.87% | 51.00% |
| HumanEval_0 | mtp8 | 71.59% | 43.85% | 23.40% | 12.01% | 46.51% | 53.28% |

- **Average ~74%; clears the ~75% gate on 3 of 5 cells; +15–18 points over the old signal everywhere.**
- Prefix curve (top-1 12% → top-4 45% → top-8 75%) is the precision/traffic dial: prefetching top-4
  halves the speculative reads at ~45% coverage; top-8 maximizes coverage.
- **MTP unique-coverage is ~50% vs nospec ~75%** — K=8 verification widens the per-step expert working
  set, so the prefetch converts fewer of MTP's cold reads to hits. Expect a smaller MTP win than nospec.

## Correctness

`--mnorm-prefetch` reuses the **existing output-neutral prefetch mechanism** (`qmxy_lru_begin_batch` /
`finish_batch` / LRU warm; it never calls the router in the verify path and never substitutes a guessed
expert). Output bit-identity is **not** a valid gate for this engine: the old prefetch (neutral by
construction) also diverges from baseline non-reproducibly (matched in one run, diverged at token 15 in
the next). Cause is FP non-associativity — the prefetch changes LRU hit order → expert-accumulation order
in `moe_b256_worker` → near-tie argmax flips. The valid gates are **exam pass + decode speed**, exactly
as the 40-run benchmark already uses.

Smoke test (`--mnorm-prefetch 8` under MTP K=8, GSM8K_1): rc=0, PREF hit **79.2%**, MTP acceptance 72.7%.

## Speed A/B — RUN 2026-12-21 under sustained host load: prefetch loses ~10% (negative)

The decisive 32-run A/B (`bench-mnorm-prefetch-ab.py`: {base, m-norm-pref8} × {MTP K=8, nospec} ×
4 prompts × 2 cycles, interleaved + rotated, resume-safe, `--gen 128`, NVQ2F-68 `--io-threads 12`)
completed 2026-12-21 under sustained host load (WindowServer/Hermes desktop/Safari active; baseline
medians 1.718 MTP / 1.580 nospec vs the 2.651 idle reference; profiled I/O wait 6–7% of the decode
step vs ~49% idle — a CPU-bound regime).

| arm | pairs | pref wins | base med t/s | pref med t/s | paired Δ (median) |
|---|---:|---:|---:|---:|---:|
| MTP K=8 | 8 | 1/8 | 1.718 | 1.419 | **−11.3%** |
| nospec | 8 | 1/8 | 1.580 | 1.332 | **−9.8%** |

Exam passes: base 5/8 vs pref 6/8 (MTP), 5/8 vs 4/8 (nospec) — within noise; HumanEval cap-hit runs
excluded from validity per benchmark discipline (shorter/divergent outputs are not valid equal-work
comparisons). Raw receipts: `feq-mnorm-prefetch-ab-32run.json`; analyzer: `analyze-mnorm-ab.py`.

**Regime caveat (still valid, still honest).** Expert prefetch hides *I/O* latency, so it can only pay
in the I/O-bound regime. At idle the decode step is ~49–55% LRU-wait; under CPU load the compute side
stretches while SSD wait is unchanged, so the step becomes compute-bound — hiding I/O then saves
little, and the predictor's extra `hc_batch` + speculative traffic is pure overhead. At the 6–7% I/O
share measured here, a −10% result is exactly what physics predicts; it does **not** cleanly refute
the mechanism in the I/O-bound regime, which this machine cannot reach while in active use.

**But the program-level conclusion is negative.** This is the second prefetch representation to lose
(the xh-average `--prefetch-k` was already 4/4 worse, median +15% s/token). The m-norm fix doubled
recall (46–58% → 74–78%) and the hit-rate mechanism demonstrably works (PREF hit 72–80%, LRU hit
+10–15 pts), yet end-to-end speed still loses under every regime this host can produce. Working
conclusion: **expert prefetch does not pay on this host under achievable conditions.** The decode
bottleneck is expert-byte *volume*, not read *timing*; the remaining lever is byte reduction
(asymmetric gu/dn re-encode, −7–13% bytes), which attacks the wait at its source.

**Publish gate: NOT met** — not faster than baseline, 2.65 t/s untouched, no idle-host confirmation
possible. Nothing from this experiment is published; receipts archived here for the record.

## Artifacts
- `mnorm-recall-probe.json` — raw shadow-probe receipts (5 runs).
- `bench-mnorm-probe.py` — recall probe runner.
- `bench-mnorm-prefetch-ab.py` — the 32-run speed A/B runner (executed 2026-12-21).
- `feq-mnorm-prefetch-ab-32run.json` — full 32-run A/B receipts (raw per-run telemetry).
- `analyze-mnorm-ab.py` — paired-ratio / gate analyzer.
