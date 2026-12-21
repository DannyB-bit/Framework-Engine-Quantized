# Hot-expert experiment — 2026-12-20

**Local experiment; not published. No change to default launcher/tier.**

## Method

- Hardware: 8 GiB Intel Mac (`MacBookPro14,2`). Same engine/model paths and no-think prompts as the 45-run exam. Engine source modified locally for router telemetry and optional VQ4 pinning; Q4 pinning was pre-existing.
- Calibration set: GSM8K_0, ARC_C_0, HumanEval_0, MMLU_PRO_business, at a 32-output-token cap. CSV counts top-8 router selections per layer and token **including prefill and main-model MTP verification candidates**, not just committed generation tokens.
- Top-8 experts **per layer** selected from those four calibration runs; held-out prompts GSM8K_1, ARC_C_1, MMLU_PRO_biology were not used to select the hot set.
- Fixed total nominal expert RAM: baseline 1600 MiB VQ4 LRU; VQ4-pinned 320 experts (247.5 MiB) + 1352 MiB LRU; Q4_256-pinned 320 experts (487.5 MiB) + 1112 MiB VQ4 LRU. All use VQ4 u5 for non-pinned experts.
- A/B/C interleaved with order rotation over 3 cycles on **two** held-out prompts, gen cap 64, exact `--main-bhdr-k 0`, MTP K=8, 2 compute threads, 8 I/O threads. 18 runs total. Per-run values and verbatim text below.
- The baseline engine already showed variable text on repeated identical greedy prompts. Here ARC baseline generated identical text 3/3; other cases varied. Report descriptive measurements, not significance or universal fidelity claims.

## Router skew

| Item | Selections | Hot-set share |
|---|---:|---:|
| GSM8K_0 | 47,360 | 23.03% |
| ARC_C_0 | 48,000 | 21.60% |
| HumanEval_0 | 66,560 | 20.80% |
| MMLU_PRO_business | 76,800 | 23.38% |
| GSM8K_1 | 29,440 | 26.43% |
| ARC_C_1 | 51,840 | 18.80% |
| MMLU_PRO_biology | 100,160 | 18.52% |
| **Weighted holdout** | **181,440** | **19.88%** |

The top-320 assumption of 60–70% coverage was not borne out: 22.23% in calibration and 19.88% in three held-out prompts. This is routing frequency, **not** a predicted reduction in LRU misses.

## Interleaved benchmark medians (3 runs per cell)

| Held-out item | Mode | Decode tok/s (range) | TTFT s | Prefill tok/s | TPOT ms | ITL p50/p95 ms | MTP accept % | LRU miss median | RSS MiB | EOS / 3; strict passes / 3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ARC_C_1 | baseline | 2.419 (2.247–2.505) | 20.97 | 5.28 | 413.5 | 475.7/1114.8 | 35.3 | 14192 | 3083.1 | 3/3; 3/3 |
| ARC_C_1 | vq4_pin | 2.535 (2.228–2.687) | 17.82 | 6.33 | 394.5 | 469.4/1081.8 | 36.6 | 14859 | 3086.1 | 3/3; 3/3 |
| ARC_C_1 | q4_pin | 2.131 (1.985–2.640) | 21.76 | 5.23 | 469.2 | 551.1/1189.0 | 32.1 | 17639 | 3077.6 | 0/3; 0/3 |
| GSM8K_1 | baseline | 2.101 (2.015–3.214) | 11.14 | 5.64 | 476.0 | 17.2/1623.1 | 25.9 | 7202 | 3032.3 | 3/3; 3/3 |
| GSM8K_1 | vq4_pin | 2.374 (2.258–2.587) | 11.18 | 5.78 | 421.3 | 4.9/1361.5 | 31.6 | 6814 | 3035.2 | 3/3; 3/3 |
| GSM8K_1 | q4_pin | 2.820 (2.543–3.138) | 10.96 | 6.03 | 354.6 | 0.1/1334.0 | 60.0 | 10064 | 3041.4 | 3/3; 3/3 |

**Outcome:** No reproducible speed win for either pinning option. On ARC_C_1, VQ4 pinning kept 58 EOS tokens and the answer B in all three runs, but median decode 2.535 versus 2.419 tok/s lies inside the observed baseline/candidate run-to-run spread; median LRU misses rose 14,192→14,859. Q4 pinning’s ARC_C_1 runs all hit the 64-token cap, so the 0/3 strict short-cap result is **not** evidence of wrong answers. A follow-up at cap 256 reached natural EOS at 66 tokens, answered B correctly, and decoded at 2.360 tok/s. GSM8K_1 passed across all modes, but generated 13–57 tokens; throughput medians are not a same-output comparison. Q4 pinning raised ARC median LRU misses 14,192→17,639. One Q4 run coincided with +468.2 MiB system swap delta; causation cannot be assigned from one run.

## Per-run receipts

| Cycle | Item | Mode | gen | EOS | Grade | TTFT s | Decode tok/s | ITL p50/p95 ms | MTP accept % | LRU hit % | NVMe GiB | RSS MiB | Swap Δ MiB | SHA256(text) prefix |
|---:|---|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | ARC_C_1 | baseline | 58 | Y | got=B gold=B | 21.93 | 2.419 | 475.7/1062.9 | 39.7 | 65.0 | 10.49 | 3080.4 | 0.0 | `da1a9dad0f1c` |
| 1 | ARC_C_1 | vq4_pin | 58 | Y | got=B gold=B | 21.32 | 2.228 | 501.0/1240.8 | 32.9 | 59.2 | 11.53 | 3086.1 | 0.0 | `da1a9dad0f1c` |
| 1 | ARC_C_1 | q4_pin | 64 | N | no_letter gold=B | 25.39 | 2.131 | 551.1/1270.4 | 32.1 | 55.7 | 13.32 | 3077.6 | 468.2 | `7d5b26b43138` |
| 1 | GSM8K_1 | baseline | 15 | Y | got=3 gold=3 | 11.97 | 2.101 | 17.2/1635.2 | 25.9 | 54.3 | 5.44 | 3030.7 | 0.0 | `83e688fab44f` |
| 1 | GSM8K_1 | vq4_pin | 57 | Y | got=3 gold=3 | 11.70 | 2.587 | 0.0/1512.5 | 55.4 | 53.8 | 7.82 | 3053.0 | -64.0 | `26d399dfbf1d` |
| 1 | GSM8K_1 | q4_pin | 42 | Y | got=3 gold=3 | 10.93 | 3.138 | 0.0/1334.0 | 60.0 | 45.5 | 7.60 | 3041.4 | 0.0 | `ee0e350361bb` |
| 2 | ARC_C_1 | vq4_pin | 58 | Y | got=B gold=B | 17.73 | 2.535 | 469.4/1081.8 | 36.6 | 58.7 | 11.21 | 3081.6 | -64.0 | `da1a9dad0f1c` |
| 2 | ARC_C_1 | q4_pin | 64 | N | no_letter gold=B | 21.76 | 1.985 | 582.3/1189.0 | 31.2 | 55.3 | 13.67 | 3080.0 | 0.0 | `14cc5058bb22` |
| 2 | ARC_C_1 | baseline | 58 | Y | got=B gold=B | 20.97 | 2.247 | 521.9/1190.2 | 35.3 | 64.8 | 10.82 | 3083.1 | 0.0 | `da1a9dad0f1c` |
| 2 | GSM8K_1 | vq4_pin | 13 | Y | got=3 gold=3 | 10.63 | 2.374 | 20.2/1347.6 | 31.6 | 45.4 | 5.01 | 3033.7 | 0.0 | `be2eb1be9d89` |
| 2 | GSM8K_1 | q4_pin | 51 | Y | got=3 gold=3 | 10.96 | 2.820 | 0.1/1239.6 | 49.2 | 51.1 | 8.38 | 3041.6 | 0.0 | `8e676361729c` |
| 2 | GSM8K_1 | baseline | 44 | Y | got=3 gold=3 | 10.96 | 3.214 | 0.1/981.8 | 54.3 | 59.3 | 7.16 | 3046.7 | 0.0 | `0706735bc092` |
| 3 | ARC_C_1 | q4_pin | 64 | N | no_letter gold=B | 19.26 | 2.640 | 481.7/989.6 | 42.9 | 54.6 | 12.61 | 3069.7 | 0.0 | `29f55ac88f5e` |
| 3 | ARC_C_1 | baseline | 58 | Y | got=B gold=B | 17.55 | 2.505 | 460.4/1114.8 | 33.8 | 65.3 | 10.72 | 3086.1 | 0.0 | `da1a9dad0f1c` |
| 3 | ARC_C_1 | vq4_pin | 58 | Y | got=B gold=B | 17.82 | 2.687 | 459.9/988.4 | 40.9 | 57.7 | 11.22 | 3087.6 | 0.0 | `6338fff2bd7c` |
| 3 | GSM8K_1 | q4_pin | 44 | Y | got=3 gold=3 | 15.89 | 2.543 | 0.1/1380.0 | 62.5 | 50.8 | 7.20 | 3039.8 | 0.0 | `10b60215526d` |
| 3 | GSM8K_1 | baseline | 13 | Y | got=3 gold=3 | 11.14 | 2.015 | 19.9/1623.1 | 22.2 | 53.4 | 5.38 | 3032.3 | 0.0 | `8517dadf8d3d` |
| 3 | GSM8K_1 | vq4_pin | 14 | Y | got=3 gold=3 | 11.18 | 2.258 | 4.9/1361.5 | 28.6 | 46.9 | 5.15 | 3035.2 | 0.0 | `e1994c24419b` |

## Verbatim model outputs

### 1 / ARC_C_1 / baseline — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic events. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 1 / ARC_C_1 / vq4_pin — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic events. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 1 / ARC_C_1 / q4_pin — no_letter gold=B (EOS=False)

```text
The purpose of testing models against earthquake conditions is to determine which designs withstand seismic forces best. The outcome of such testing would inform engineers about which designs are strongest and most resilient, leading to safer construction. The other options (speed of construction, aesthetics, cost of materials) are not directly related to earthquake-resistance testing.
```

### 1 / GSM8K_1 / baseline — got=3 gold=3 (EOS=True)

```text
2 + 1 = 3 bolts.

FINAL: 3
```

### 1 / GSM8K_1 / vq4_pin — got=3 gold=3 (EOS=True)

```text
A robe takes 2 bolts of blue fiber. The white fiber is half that amount, so it takes 2 ÷ 2 = 1 bolt of white fiber. Adding them together: 2 + 1 = 3 bolts in total.

FINAL: 3
```

### 1 / GSM8K_1 / q4_pin — got=3 gold=3 (EOS=True)

```text
The robe needs:

- 2 bolts of blue fiber
- Half of that = 1 bolt of white fiber

Total = 2 + 1 = 3 bolts

FINAL: 3
```

### 2 / ARC_C_1 / vq4_pin — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic events. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 2 / ARC_C_1 / q4_pin — no_letter gold=B (EOS=False)

```text
The purpose of testing models against earthquake conditions is to determine which designs withstand seismic forces best. The direct outcome of such testing is improved safety of structures — engineers would use the findings to build safer buildings. The other options (speed of construction, aesthetics, cost of materials) aren't what earthquake-resistance testing would produce.
```

### 2 / ARC_C_1 / baseline — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic events. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 2 / GSM8K_1 / vq4_pin — got=3 gold=3 (EOS=True)

```text
2 + 1 = 3

FINAL: 3
```

### 2 / GSM8K_1 / q4_pin — got=3 gold=3 (EOS=True)

```text
The robe needs:

- Blue fiber: 2 bolts
- White fiber: half of the blue fiber = 2 ÷ 2 = 1 bolt

Total: 2 + 1 = 3 bolts

FINAL: 3
```

### 2 / GSM8K_1 / baseline — got=3 gold=3 (EOS=True)

```text
A robe takes 2 bolts of blue fiber. Half that much white fiber means 1 bolt of white fiber. Adding them together: 2 + 1 = 3 bolts total.

FINAL: 3
```

### 3 / ARC_C_1 / q4_pin — no_letter gold=B (EOS=False)

```text
The purpose of testing models under earthquake conditions is to determine which designs best withstand seismic forces. The findings from such tests would inform construction practices, leading to structures that are more resilient and secure during earthquakes. The other options (speed of construction, aesthetics, or cost of materials) are not directly related to the outcome of earthquake
```

### 3 / ARC_C_1 / baseline — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic events. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 3 / ARC_C_1 / vq4_pin — got=B gold=B (EOS=True)

```text
The engineers are testing building models for their ability to withstand earthquake conditions. The purpose of such testing is to determine which designs are most resilient to seismic forces. The most likely outcome would be that buildings built using the best-performing designs would be safer during earthquakes.

ANSWER: B
```

### 3 / GSM8K_1 / q4_pin — got=3 gold=3 (EOS=True)

```text
The robe needs:

- 2 bolts of blue fiber
- half that much white fiber = 1 bolt of white fiber

Total = 2 + 1 = 3 bolts

FINAL: 3
```

### 3 / GSM8K_1 / baseline — got=3 gold=3 (EOS=True)

```text
2 + 1 = 3
FINAL: 3
```

### 3 / GSM8K_1 / vq4_pin — got=3 gold=3 (EOS=True)

```text
2 + 1 = 3.

FINAL: 3
```

### ARC_C_1 / q4_pin / follow-up --gen 256

Natural EOS: True; grade: got=B gold=B; gen: 66; decode: 2.360 tok/s.

```text
The purpose of testing models under earthquake conditions is to determine which designs withstand seismic forces best. The outcome of such testing is improved safety of structures — engineers would use the findings to build safer buildings. The other options (speed of construction, aesthetics, cheaper materials) aren't what earthquake testing would produce.

ANSWER: B
```

## Verification and limits

- Real-weight integration tests: 3/3 pass under both release and ASan+UBSan builds (`FEQ_MODEL_DIR=... FEQ_ENGINE=... python3 -m unittest discover -s tests -p test_router_hot.py -v`). The router test confirms 40×8 counts for one token; the VQ pin test checks 40 VQ4 experts load and first-token parity against unpinned. ASan/UBSan cleanliness does **not** establish determinism.
- No full 15-item accuracy regression or statistical speed improvement was established for the new modes. Q4_256 is a different quantization of the selected experts, not BF16. Do not make it the default or publish these experimental changes on this evidence.
- On-disk data: `feq-hot-bench.json` (all parsed metrics, hashes, grading, verbatim outputs), `feq-hot-q4-arc-full.json`, and `feq-hot-k8.csv`. *(Per-layer raw CSV histograms omitted for repo size; summary counts preserved above. Note: engine nondeterminism observed at study time was subsequently resolved in FEQ v2.0 — see `../feq_v2_2026-12-21/REPORT.md`.)*
