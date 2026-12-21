# Next-layer router lookahead gate — FEQ-NVQ2F-68 / 8 GiB Intel Mac

Date: December 20, 2026 (local). **Decision: STOP at the user's pre-implementation gate. No lookahead prefetch was built or published.**

## Hypothesis and exact measurement

Proposal: run layer `l+1`'s **real** router on a hidden state available **before** layer `l`'s expert execution; if ≥75% of next-layer expert selections match actual routes, attempt I/O overlap. External 80–90% figures are not a measurement of this model, host, or signal.

The existing `--prefetch-k` already calls the real next-layer router **after** layer `l`'s MoE, on the average of four `xh` channels (`feq/qmxy_qwen4_256.c`, `forward_k`). Its prior four-pair experiment found 53–56% coverage of cold-needed experts but slowed decode in all four pairs (see `../mtp_prefetch_2026-12-20/REPORT.md`). This experiment tested the *earlier* prediction instead, without scheduling any speculative reads.

`--lookahead-probe` is shadow-only: before `moe_batch(l)`, it evaluates router `l+1` on the actual `mx_l` MoE input and records top-8 IDs; after the current MoE it computes the existing average-state prediction; `moe_batch(l+1)` compares both to its actual top-8 IDs. Cold-needed overlap uses the real LRU hit flags **without altering the cache**. A follow-up tested a second *pre-MoE* signal: the average of four `xh` channels *before* `moe_batch(l)`. All counters are decode-only (prefill excluded). `K=1` and gated `K=8` were measured; the verifier and native routing were unchanged.

## Eight real-weight runs, four prompts × two modes

Engine: freshly compiled `clang -O3 -march=native -mavx2 -mfma -mf16c` with `qmxy_gpu_stub.c`; tier: NVQ2F-68; LRU 1600 MiB, CPU threads 2, I/O threads 12, exact main head, GPU off, generation cap 80. `mtp8`: K=8, BHDR=8, top-k=2, margin=1.5. Items: `ARC_C_1`, `GSM8K_1`, `HumanEval_0`, `MMLU_PRO_biology` with the shared exam's exact prompt/tokenization. All 8 runs exited 0 and emitted all 39 next-layer measurements. EOS lengths varied markedly due to the known engine nondeterminism; this test counts real per-layer routed selections, not quality or throughput.

| Mode | Actual top-8 selections | Early `router(l+1, mx_l)` matches | Existing late avg matches | Actual cold-needed *unique* experts covered by early guesses | Unique actual experts covered |
|---|---:|---:|---:|---:|---:|
| No spec, 4 runs | 84,552 | 47,912 (**56.67%**) | 39,546 (46.77%) | 8,326 / 18,471 (**45.08%**) | 47,912 / 84,552 (56.67%) |
| MTP K=8, 4 runs | 109,512 | 62,248 (**56.84%**) | 51,210 (46.76%) | 11,948 / 23,677 (**50.46%**) | 40,113 / 66,911 (59.95%) |
| Combined | 194,064 | 110,160 (**56.76%**) | 90,756 (46.77%) | 20,274 / 42,148 (**48.10%**) | 88,025 / 151,463 (58.12%) |

The union metric accounts for MTP K>1 duplicates across verification positions; it is **not** a per-token hit rate. LRU-cold recall is measured against the *actual needed* misses (without prefetch); it is the important I/O denominator. Among 39 next layers, only **1** reaches 75% top-8 recall in the combined data. The early approach is better than the late one, but far below the proposed ≥75% gate.

## Independent pre-MoE input check (four more no-spec runs)

The early `mx_l` might be the wrong representation for the next-layer router. Therefore a second probe evaluated `router(l+1, mean(xh_l))` **before** the current MoE, as well as rerunning `mx_l` and the late average. Same four prompts and flags; all four exited 0 and sampled all 39 next layers.

| Signal | Matched actual top-8 / total | Recall |
|---|---:|---:|
| Early current-layer MoE input `mx_l` | 53,358 / 93,912 | **56.82%** |
| Early four-channel `xh_l` mean | 42,754 / 93,912 | **45.53%** |
| Existing late four-channel mean | 44,068 / 93,912 | **46.92%** |
| Early `mx_l` versus actual cold-needed unique experts | 9,069 / 20,150 | **45.01%** |

The second input check does not rescue the threshold.

## Residual-plus-shared-expert check (four additional no-spec runs)

Because published work uses a quasi-hidden state that includes a default expert contribution, a third shadow-only signal was measured: the four-channel residual plus FEQ's **actual shared-expert output**, before routed-expert computation completes. That is the closest directly available FEQ analogue; it is not the exact input to next layer's router because next-layer HC/attention has not run. Four more runs of the same prompts sampled every next-layer route. **41,903 / 90,168 (45.36%)** actual top-8 selections were predicted; only **7,522 / 19,918 (37.76%)** actual cold-needed unique experts were covered. In those same runs the early `mx_l` signal achieved **51,220 / 90,168 (56.81%)**. The shared contribution did not rescue the 75% threshold.

Fractions here are descriptive of these prompts and trajectories; routed choices within runs are correlated, not independent trials. There was no statistically controlled speed A/B because the prerequisite failed.

**Published-paper distinction:** Madan et al., *Speculating Experts Accelerates Inference for Mixture-of-Experts* (arXiv:2603.19289) report ~90% **raw-router recall beyond the first two layers** on **Qwen3-30B-A3B** using that architecture's normalized residual/quasi-hidden-state signal; they also report ~90% average after training a separate estimator on 4M tokens, which chiefly helps weak early layers. Neither result is on FEQ's four-channel Qwen4 variant or this Mac's NVMe↔CPU path (their system overlaps CPU↔GPU transfers). Their main speed path can **execute predicted experts instead of reloading the actual selection**, which is incompatible with this experiment's exact-routing requirement. Kong et al., *SpecPrefetch* (arXiv:2607.24787) instead use a **trained lightweight adapter plus a bandwidth-aware scheduler**, leaving the native router authoritative. Those papers motivate future research, not a 75% guarantee on this FEQ implementation. The measured 56–57% rejects the three specific no-training early signals tested here, not all possible architecture-aware or learned predictors.

## Architectural warning beyond the recall failure

The current `qmxy_lru_begin_batch` uses **one global** I/O pool (`g_iop.in_flight`) and returns `-5` if a batch is already active (`qmxy_kernels.c:1910–1916`). `moe_batch(l)` starts its own cold-expert batch before computing hits/shared work, and finishes it before returning (`qmxy_qwen4_256.c`). Thus moving `begin_batch(l+1)` to the earlier prediction point is not a one-line timing shift; it would conflict with the in-flight layer-`l` batch. Safe implementation would require independently staged queues/slots and careful eviction/pinning, then a controlled A/B. With <75% recall and only 45–50% coverage of needed cold loads, that work is not justified under the user's go/no-go criterion. The earlier, later-timed prefetch already increased NVMe traffic and lost every A/B pair on this host.

## Second-pass analysis: why the premise inverts on this host (2026-12-20, after "think harder")

The oracle failure (56.76%) is decisive on its own, but the per-step time budget from the 40-run report shows the idea's premise has **inverted** since the NVQ2F-68 release:

| Config (ms/step medians) | SUM | LRU wait | COMP | perfect-hide ceiling |
|---|---:|---:|---:|---:|
| `vq4_mtp8_q8`  | 993.8 | 413.5 (41.6%) | 601.2 | 1.71× |
| `vq4_mtp8_q12` | 1024.4 | 427.9 (41.8%) | 567.1 | 1.72× |
| `vq4_nospec`   | 448.3 | 199.8 (44.6%) | 248.5 | 1.80× |
| `nvq_mtp8_q12` | 948.2 | 463.1 (48.8%) | 481.8 | 1.95× |
| `nvq_nospec`   | 448.4 | 244.9 (54.6%) | 203.1 | 2.20× |

NVQ2F-68 **halved** routed-expert compute (`mtp8_q12`: 278.4 → 139.1 ms, −50%; `nospec`: 119.3 → 56.7 ms, −52%) while exposed LRU wait **rose** (+8% / +23%). The compute window available to hide SSD reads shrank even as the wait it must hide grew. The plan's premise — "the SSD sits idle during the ~200–480 ms of computing per step" — is backwards on the current tier: on `nvq_nospec` there is 203 ms of compute against 245 ms of exposed wait. Even a **perfect** predictor at 100% recall with zero added traffic caps at the "ceiling" column; at the measured 48.1% cold coverage on a near-peak SSD, the late-prefetch variant (53–56% coverage) already lost 4/4 pairs with +35–65% NVMe traffic.

Per-layer mining (16 runs, 624 layer traces): only **1 of 39** next layers reaches 75% (L8, 75.2%); 2 reach 70%; 10 fall below 50%. Depth-vs-recall correlation is negligible (r = 0.124). The 8 most-predictable layers aggregate to 69.5% recall but cover only **20.5%** of routed loads — a per-layer adaptive prefetch subset cannot rescue the aggregate. Cold-needed volume is small (0.22 cold experts per routed position), so any speculative scheme issuing guesses at comparable rate multiplies traffic on an already-saturated bus: cap-1-per-layer ≈ 40 speculative reads/step vs ~14 real cold reads/step (>2.5× amplification) before any hit benefit.

**Verdict unchanged and strengthened:** the no-training early-router signal does not hold on Qwen4-35B-A3B / this host. The lever that actually attacks the budget is **fewer expert bytes** (asymmetric gu/dn re-encode: −7 to −13% bytes directly shrinks the wait), not better prediction of the same bytes. A trained predictor (SpecPrefetch-style) or a host with I/O headroom would be different experiments.

## Verification, artifacts, and publication gate

- TDD smoke test first failed on missing `LOOKAHEAD`, then passed with real weights. Two further test-first cycles added the pre-MoE average and the residual-plus-shared-expert signals.
- `FEQ_MODEL_DIR=... FEQ_ENGINE=... FEQ_PROBE_BIN=... python3 -m unittest tests.test_lookahead_probe tests.test_router_hot -v`: **4/4 real-weight tests pass** (final run 32.082 s); all 16/16 probe runs exited 0 and yielded 624/624 expected layer traces.
- `git diff --check`: pass. Engine binary was built in Hermes scratch; published binary and model files were not changed. The engine source and test are **uncommitted**. Existing unrelated worktree modifications remain untouched.
- Raw data: `lookahead-probe-8runs.json` (8 runs), `lookahead-preavg-4runs.json` (4 runs), `lookahead-shared-4runs.json` (4 runs), `bench-lookahead-probe.py` (runner; `--all-modes` for both no-spec and gated MTP; default no-spec). The initial eight-run runner preceded addition of the latter two shadow signals; all use the same tier, prompts, flags, and top-8 comparison.
- **No build of speculative prefetch, no 40-run speed benchmark, no publication**: the stipulated ≥75% oracle gate failed (56.76% token-level, 48.10% cold unique in the eight-run pass; 45.53% for pre-MoE average, 45.36% for residual-plus-shared-expert).

## Next useful direction (not implemented)

If a future learned predictor or no-extra-I/O selection policy clears the *cold-needed* recall and byte-budget gate on this host, first design a dual-stage I/O scheduler and verify exact routing/weight parity under evictions, then do interleaved full-suite A/B. The existing real-router shortcut is not that predictor.
