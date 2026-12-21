# MTP re-tune + predictor-prefetch matrix — 24-run interleaved A/B (2026-12-20)

Host: MacBookPro14,2 (i5-7267U 2C/4T, 8 GiB LPDDR3, NVMe). Engine: qmxy_qwen4_hotprobe (release build of Framework-Engine-Quantized working tree; default path == a55ebee). Tier: VQ4_256 u5, LRU 1600 MiB, threads 2, io-threads 8, --gen 128.

## Design
6 configs x 2 held-out prompts (ARC_C_1, GSM8K_1) x 2 cycles, config order rotated per cycle, resume-safe. base == exact exam COMMON (--mtp-k 8 --bhdr-k 8 --mtp-top-k 2 --mtp-min-margin 1.5). run_one_ext = frozen copy of run_exam.run_one plus PROFILE + PREF line capture. Receipts: feq-mtp-prefetch-bench.json (24/24 rc=0, all EOS, all graded PASS: ARC got=B, GSM8K got=3).

## Configs
| config | change vs base |
|---|---|
| base | exam config (K=8, bhdr-k 8, gate 1.5) |
| nospec | no --mtp-dir (MTP fully off) |
| b32 | --bhdr-k 32 (draft shortlist recall 18.75% -> 37.7% per BHDR manifest) |
| k3 | --mtp-k 3 (narrow verify) |
| gate0 | --mtp-min-margin 0 (gate removed) |
| pref8 | --prefetch-k 8 (built-in next-layer router-guided prefetch) |

## Per-config summary (n=4 each)
| config | dec tok/s med [min-max] | s/tok med | paired delta vs base (median) | swap med/max MiB | verdict |
|---|---|---|---|---|---|
| nospec | 2.582 [2.057-3.094] | 0.399 | **-14.5%** (wins 3/4 pairs) | +0/+0 | **WINNER** |
| k3 | 2.355 [1.642-2.553] | 0.427 | -6.7% (noisy, one +59.6% pair) | +0/+133 | marginal |
| base | 2.200 [1.840-2.620] | 0.455 | reference | +0/+386 | reference |
| b32 | 1.844 [1.077-3.125] | 0.573 | -4.4% (clean runs; c1-ARC collapse excluded) | +0/+0 | draft fix real, net neutral |
| pref8 | 1.858 [1.712-2.214] | 0.541 | **+15.3% (loses 4/4 pairs)** | +0/+0 | DEAD |
| gate0 | 1.670 [0.945-1.910] | 0.605 | **+30.5% (loses 4/4 pairs)** | -16/+0 | DEAD |

## Full run table
| cyc | item | cfg | gen | dec | s/tok | tok/st | acc% | es | LRU% | nvme GiB | LRU ms | MOE ms | SUM ms | swap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ARC_C_1 | base | 58 | 2.620 | 0.382 | 1.90 | 43.5 | 29 | 64.3 | 10.41 | 90.2 | 262.8 | 670.2 | +386 |
| 1 | ARC_C_1 | nospec | 69 | 3.094 | 0.323 | - | - | - | 68.5 | 9.53 | 45.1 | 115.3 | 319.4 | +0 |
| 1 | ARC_C_1 | b32 | 2 | 1.077 | 0.930 | 1.00 | 0.0 | 1 | 56.3 | 6.31 | 131.8 | 320.2 | 839.6 | +0 |
| 1 | ARC_C_1 | k3 | 83 | 1.642 | 0.609 | 2.00 | 59.4 | 13 | 66.6 | 11.20 | 192.0 | 404.5 | 1163.7 | +133 |
| 1 | ARC_C_1 | gate0 | 82 | 0.945 | 1.058 | 1.93 | 13.3 | 0 | 66.7 | 18.44 | 139.6 | 771.2 | 1872.7 | -96 |
| 1 | ARC_C_1 | pref8 | 62 | 2.214 | 0.452 | 2.03 | 42.5 | 29 | 70.5 | 17.24 | 107.7 | 290.9 | 847.2 | +0 |
| 1 | GSM8K_1 | base | 15 | 1.840 | 0.544 | 2.00 | 25.9 | 4 | 54.1 | 5.46 | 152.4 | 395.5 | 1026.0 | +0 |
| 1 | GSM8K_1 | nospec | 15 | 2.135 | 0.469 | - | - | - | 55.5 | 4.78 | 130.3 | 145.8 | 462.8 | +0 |
| 1 | GSM8K_1 | b32 | 13 | 1.422 | 0.703 | 2.00 | 28.6 | 4 | 51.8 | 5.38 | 420.8 | 407.9 | 1339.2 | +0 |
| 1 | GSM8K_1 | k3 | 48 | 2.525 | 0.396 | 2.14 | 65.8 | 6 | 63.6 | 6.62 | 195.2 | 274.7 | 814.2 | +0 |
| 1 | GSM8K_1 | gate0 | 44 | 1.838 | 0.544 | 3.07 | 29.6 | 0 | 60.8 | 8.29 | 295.0 | 600.5 | 1563.4 | +0 |
| 1 | GSM8K_1 | pref8 | 13 | 1.723 | 0.580 | 2.00 | 33.3 | 5 | 65.7 | 6.98 | 275.7 | 331.6 | 1077.9 | +0 |
| 2 | ARC_C_1 | base | 113 | 2.164 | 0.462 | 2.04 | 36.5 | 53 | 64.7 | 16.55 | 140.1 | 346.5 | 887.7 | +0 |
| 2 | ARC_C_1 | nospec | 58 | 2.057 | 0.486 | - | - | - | 68.5 | 8.71 | 151.1 | 145.1 | 480.7 | +0 |
| 2 | ARC_C_1 | b32 | 13 | 2.266 | 0.442 | 3.00 | 38.1 | 2 | 56.5 | 7.46 | 135.9 | 508.0 | 1212.5 | +0 |
| 2 | ARC_C_1 | k3 | 58 | 2.185 | 0.458 | 1.68 | 43.4 | 15 | 65.0 | 10.30 | 123.8 | 264.6 | 730.9 | +0 |
| 2 | ARC_C_1 | gate0 | 69 | 1.502 | 0.666 | 2.34 | 19.2 | 0 | 64.9 | 15.09 | 200.1 | 609.8 | 1457.1 | +0 |
| 2 | ARC_C_1 | pref8 | 13 | 1.712 | 0.584 | 2.40 | 43.8 | 5 | 65.3 | 11.13 | 393.1 | 390.8 | 1309.9 | +0 |
| 2 | GSM8K_1 | base | 34 | 2.236 | 0.447 | 2.20 | 40.0 | 13 | 59.2 | 6.67 | 80.1 | 378.1 | 920.3 | +0 |
| 2 | GSM8K_1 | nospec | 41 | 3.029 | 0.330 | - | - | - | 64.6 | 6.03 | 19.6 | 130.6 | 324.4 | +0 |
| 2 | GSM8K_1 | b32 | 48 | 3.125 | 0.320 | 3.13 | 54.2 | 11 | 58.6 | 7.44 | 60.5 | 403.7 | 922.0 | +0 |
| 2 | GSM8K_1 | k3 | 14 | 2.553 | 0.392 | 1.86 | 54.5 | 3 | 53.3 | 4.91 | 103.7 | 276.0 | 701.0 | +0 |
| 2 | GSM8K_1 | gate0 | 56 | 1.910 | 0.523 | 3.24 | 31.9 | 0 | 58.5 | 9.88 | 160.3 | 663.3 | 1558.3 | -32 |
| 2 | GSM8K_1 | pref8 | 55 | 1.993 | 0.502 | 2.45 | 55.2 | 21 | 68.9 | 11.90 | 143.3 | 389.0 | 1132.9 | +0 |

## PREF economics (pref8)
Predictor quality is decent but the economics are negative on I/O-saturated NVMe:
| run | pref hit% | issued | nvme GiB (vs nospec med 7.37 / base med 8.54) | dec |
|---|---|---|---|---|
| c1 ARC_C_1 | 54.7% (21299/38929) | 37070 | 17.24 | 2.214 |
| c1 GSM8K_1 | 56.1% (7725/13773) | 12688 | 6.98 | 1.723 |
| c2 ARC_C_1 | 53.2% (11714/21999) | 19706 | 11.13 | 1.712 |
| c2 GSM8K_1 | 54.6% (13930/25519) | 24260 | 11.90 | 1.993 |

## TTFT / RSS
nospec TTFT med 15.3 s (prefill 5.30 tok/s) vs base 17.9 s (4.65 tok/s) — nospec skips the per-position MTP prefill pass. RSS: nospec ~2838 MiB vs base ~3037-3115 MiB (no MTP weights/KV/snapshots). base had one +386 MiB swap spike; nospec zero across all 4 runs.

## Nondeterminism audit
24/24 runs produced distinct text hashes (all configs) — engine nondeterminism at study time (subsequently resolved in FEQ v2.0; see `../feq_v2_2026-12-21/REPORT.md`, 32/32 bit-exact SHA-256) made exact-text A/B impossible on that build. One b32 run (c1 ARC) collapsed to 2 tokens ("B"+EOS); the degenerate part is the prefill argmax, on a code path identical across configs -> attributed to the engine bug, not bhdr-k (b32 ran clean in c2 on both prompts). All 24 runs rc=0, natural EOS, graded PASS.

## Verdicts
1. **MTP is net-negative at the exam config on this machine** (nospec -14.5% s/token median, 3/4 pairs; mechanism: verify width doubles expert streaming — LRU wait 45-151 vs 80-192 ms/batch, MOE 115-146 vs 262-405 — while 43.5% acceptance buys only ~1.9 tok/step).
2. **The 1.5 margin gate is load-bearing** (gate0: +30.5% median, accept collapses to 13-30%, MOE 600-771 ms/batch). Do not remove it; if MTP stays at all, it stays gated.
3. **bhdr-k 32 recall fix is real at the draft level** (tok/step 3.0-3.13, accept 38-54%, early-stops 2-11 vs base 13-53) but net-neutral — the wider verify tax cancels the recall gain.
4. **Built-in prefetch is DEAD here** (predictor hits 53-56% of needed cold experts, but NVMe traffic +35-65% and decode worse in 4/4 pairs). The vanDaniel/Strata predictor pattern does not transfer to an I/O-saturated 8 GiB Intel Mac.
5. **Remaining untested lever: mixed-rate expert codec** (GSQ/RCO + VeloQ + STQ consensus: down_proj > gate/up, sensitivity-allocated rates). It is the only mechanism that directly shrinks expert bytes — attacking BOTH the LRU-wait and MOE-compute slices. RVQ92-scale re-encode; revisit b32/MTP after it lands (a narrower expert footprint may flip MTP net-positive).

## Recommendation
- Immediate, zero-quality-cost: default decode config for this machine = **MTP off** (drop --mtp-dir/--mtp-k flags). Expected ~+14-18% decode and ~-2.6 s TTFT vs exam config; greedy text is unchanged by MTP by construction (verification commits the main model argmax).
- Do NOT enable: --prefetch-k (keep 0), margin 0, K=3.
- b32: keep as experimental option; re-test after any codec re-encode.

## Artifacts
- feq-mtp-prefetch-bench.json — 24 per-run receipts (full result dicts incl. PROFILE/PREF)
- bench-mtp-prefetch.py — runner (frozen run_one_ext, resume-safe, rotating order)
- Source JSON: `./feq-mtp-prefetch-bench.json`
