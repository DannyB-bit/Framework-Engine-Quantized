# FEQ-V3 Frontier Lab Architecture — `Qwen4-35b-a3b-Anywhere-V3` & `Muse-Glimmer-1.5-30B-Anywhere-V3`

**Author:** TheAiCollective.art · **Release Order:** (1) `TheAiCollectiveART/Qwen4-35b-a3b-Anywhere-V3` (first, full silicon vetting) -> (2) `TheAiCollectiveART/Muse-Glimmer-1.5-30B-Anywhere-V3` (second).

## 1. Forensic Competitor Matrix (`Qwen/Qwen4-35B-A3B` HF Ecosystem)

| Category | Top Derivative | Key Method / Claim | Exact Structural Gap Beaten by FEQ-V3 |
| :--- | :--- | :--- | :--- |
| **Finetune** | `banyohavlusu23/Fable-5-Coding-Distilled` (1.07M dl) | Off-policy SFT coding distill | No on-policy RLVR, `<think>` shift, no QAT or C11 edge pack |
| **Finetune** | `bottlecapai/ThinkingCap-Qwen4-35B-A3B` | -29% tokens (`GPQA 84.22%` vs base `86.99%`) | -2.77pp GPQA drop from unconditional verbosity penalty; V3 gates conciseness strictly on *verified-correct* rollouts |
| **Quantized** | `StillDeadcode/qwen4-35b-a3b-iqr-v4` | Static PTQ + 32 BF16 super-outlier experts (L36) + GPTQ | Static PTQ (no QAT-RLVR); V3 combines **FEQ-QAT-STE** + **64 super-outlier `Q4_256` experts** (`--cca-hot`) |
| **Quantized** | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (8.38M dl) | Non-uniform sensitivity bit allocation | Static PTQ of V1 base; zero RLVR gain or consumer-CPU `CANP-Route` |
| **Adapter** | `joshuaswarren/SelfForge-35B` (2.27M dl, Gen-8.2) | Rank-32 LoRA, **40** `self_attn` proj, INT8 experts (`142/157` OptBench) | Misses DeltaNet (`90`) + `shared_expert` (`120`) + math/BFS/cal/multilingual + no QAT or co-trained drafter; **V3 trains all `250` dense modules across `L0..L39`** |
| **Adapter** | `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (742 likes) | Rank-37 LoRA fixing Hanzi/English cross-script leak | Separate adapter only; V3 embeds a native cross-script leakage penalty directly into RLVR |
| **Merge** | `Yanyun233/Pi-Agent-v5-Mixed-GGUF` (141K dl) | `Swift + Pi-LoRA` (`LCB v6: 53.14% Q6 / 50.86% Q4`, `GPQA: 85.86%`) | Off-policy merge drift without RLVR re-alignment or V3 drafter |
| **Merge** | `inclusionAI/Uni-Merge-General-10in1` | CalibFlow 10-in-1 static MoE merge | Static merge, zero QAT or speculative co-distillation |
| **Drafter** | `RadixArk` / `incoai` / `DBlaze` `DFlash2` (`395M`) | 5L block-diffusion, taps `[19,23,27,31,35]`, `win=2048` | All trained on **base V1** -> acceptance drops on RLVR finetunes; **V3 co-distills `DFlash2-V3` (`FEQDFL3`) directly on V3 taps & rollouts** |
| **Drafter** | `tencent/DSpine2-b8` / `mrretslav/veltra-eagle3-v5` | Dual-path / 37.3 MB EAGLE-3 for base V1 | Base-V1 aligned only; `FEQDFL3` runs natively in `qmxy_qwen4_256.c` |

## 2. 40/40 All-GPU `INT8-MoE + CPU-PLE + Full-250 Dense LoRA` Memory Map

| Component | Precision / Placement | Size |
| :--- | :--- | ---: |
| `ple.ple_embedding.ngram_embedding` (`20.48B`) | BF16 pinned strictly on **CPU RAM** | `0.0 GiB` VRAM |
| `visual` + `mtp` | CPU RAM | `0.0 GiB` VRAM |
| 40x `mlp.experts` (`256` experts/layer) | Per-row symmetric **INT8 + BF16 scale** on **GPU 0** (active top-8 dequantized on the fly) | `~29.5 GiB` VRAM |
| Dense backbone (`embed`, `lm_head`, `40` `self_attn`, `90` `linear_attn`, `120` `shared_expert`, PLE conv/proj) | **BF16** on **GPU 0** | `~5.5 GiB` VRAM |
| LoRA (`250` modules, `r=32, alpha=64`) + AdamW states + chunked CE scratch | FP32 / BF16 on **GPU 0** | `~1.5 GiB` VRAM |
| **Total Steady-State GPU VRAM** | **40/40 layers resident on GPU 0** (vs V2's 34/40 @ `62.7 GiB`) | **`~36.5 GiB`** |

## 3. Unified Frontier RLVR Objective (`GSPO + CISPO + DAPO + SSOPD + k3-KL + FEQ-QAT-STE`)

1. **Sequence-Level MoE-Stable Ratio (GSPO):**
   $$s_i(\theta) = \exp\!\left(\mathrm{clamp}\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \big(\log \pi_\theta(y_{i,t}\mid x,y_{i,<t}) - \log \pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})\big),\,-10,\,10\right)\right)$$
2. **Detached Asymmetric Importance Weight (CISPO + DAPO Clip-Higher):**
   $$\hat{w}_i = \mathrm{sg}\!\left(\mathrm{clamp}(s_i(\theta),\, 1 - 0.20,\, 1 + 0.28)\right)$$
3. **Smoothed Group Advantage + DAPO Dynamic Sampling:**
   Drop any prompt group with $\mathrm{std}(R) < 10^{-4}$. For active groups:
   $$\hat{A}_i = \frac{R_i - \bar{R}}{\sqrt{\mathrm{Var}(R) + 0.05}}$$
4. **Accuracy-Gated Conciseness Shaping:**
   Only on verified-correct, loop-free, leak-free completions ($R_{\mathrm{verify}} \ge 0.9$):
   $$R_i^{\mathrm{final}} = R_i + 0.10 \cdot \mathrm{clamp}\!\left(\frac{\mathrm{med}(L_+) - L_i}{\max(1, \mathrm{med}(L_+))},\,-0.5,\,1.0\right)$$
5. **Total Token-Normalized Objective (256-token chunked completion-only CE):**
   $$\mathcal{L}(\theta) = -\frac{1}{\sum_i |y_i|}\sum_i \hat{w}_i \hat{A}_i \sum_t \log \pi_\theta(y_{i,t}) + \alpha_{\mathrm{opd}}\,\mathcal{L}_{\mathrm{NLL}}(y^*_{\mathrm{short}}) + \beta_{\mathrm{KL}}\,\mathbb{E}\!\left[e^{\delta} - \delta - 1\right]$$
   where $\delta = \log\pi_{\mathrm{ref}} - \log\pi_\theta$ (Schulman $k_3$ KL anchored to V2 `π_ref`), $\alpha_{\mathrm{opd}} = 0.15$ (gated on mixed groups with $\ge 1$ verified-correct rollout $y^*_{\mathrm{short}}$), and $\beta_{\mathrm{KL}} = 0.02$.
6. **FEQ-QAT-STE Annealing (Rounds 9–12):**
   `W_eff = W + (Q4_256_FWHT_deq(W) - W).detach()`, cached once per optimizer step across gradient-accumulation micro-batches.

## 4. 12-Round Resumable Curriculum (`3,000–5,000` Total Optimizer Steps)

| Rounds | Focus | Active Domains & Features | QAT-STE |
| :--- | :--- | :--- | :---: |
| **1–3** | Reasoning & Math Core | `ml_math`, `terminal_code`, `long_context` BFS, `loop_guard`, `script_leak` | Off |
| **4–6** | Live CUDA/Triton Kernels & SWE | Adds live subprocess `ModelNew` compile+`allclose`+speedup (`kernel`), `engineering_swe` | Off |
| **7–8** | Calibration, Safety & Mixed Hard | Full 7-domain mix incl. `omniscience_cal`, `low_refusal_aligned`, hard dynamic-sampling | Off |
| **9–12** | FEQ-QAT-STE Annealing | Full 7-domain mix + `FEQQ4256LinearSTE` matching `dense_q4_256.bin` | **On** |

Post-RLVR: (a) `cca_hot_v3.csv` top-64 super-outlier expert profiling (`97.5 MiB` RAM in C11 `--cca-hot`), (b) `DFlash2-V3` (`FEQDFL3`) co-distillation on V3 `[19,23,27,31,35]` `hc_mix` taps, (c) byte-exact V3 `dense_q4_256.bin` export (`250` tensors), (d) live C11 + BF16 Arena vetting, (e) public HF release of `TheAiCollectiveART/Qwen4-35b-a3b-Anywhere-V3`, then repeat for **`TheAiCollectiveART/Muse-Glimmer-1.5-30B-Anywhere-V3`**.

## 5. FEQ-V3.2 Polyglot Systems, Blood v0.0.28, WebGL2/WGSL & Clean-Room Inventions

- **Live-Compiled Polyglot Verifier Suite (`tools/feq_v3_polyglot.py`):**
  - `verifiable_rust` (`14%`): `rustc -O --edition 2021 -D warnings` + hidden tests / `#[test]` (incl. GF(2^8), modpow, CRC-16, lock-free SPSC)
  - `verifiable_cpp` (`14%`): `g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined` / `gcc -std=c11` (incl. FWHT-256, Q4 pack, RAII ring)
  - `kernel` (`12%`): Live CUDA/Triton subprocess compile + 3-seed `allclose` + speedup (`1,418` tasks)
  - `verifiable_blood` (`10%`): Official MIT **`blood v0.0.28`** (`blood check` + `blood lint` + `blood test`/`run`) with 2-stage spec-dropout (`100%` R1–5 -> `50%` R6–8 -> `0%` R9–12)
  - `verifiable_js` (`9%`): `node` ES2024+ / TS / `SharedArrayBuffer` / `Atomics` / WASM
  - `verifiable_webgl` (`8%`): `glslangValidator` (GLSL ES 3.00) / `naga` (WGSL) + JS↔GLSL uniform/attrib contract check
  - `verifiable_zig` (`5%`) & `verifiable_go` (`4%`): `zig -OReleaseFast` / `zig test` + `go test -race`
  - `olympiad_math` + `ml_math` (`10%`), `verifiable_code` Python (`6%`), 32K `long_context` BFS (`4%`), `omniscience_cal` / `trinity_grounding` / `low_refusal_aligned` (`4%`)
  - Optional 1-turn compiler-diagnostic self-repair (`--compiler-repair`) feeding exact compiler stderr back for rapid systems convergence.
- **Clean-Room Mathematical Fusion (`tools/feq_v3_inventions.py`, zero private repo dumps):**
  1. Census Law (`in_features % 256 == 0`) & octonionic $S^7$ 8D sub-block norm-variance regularizer (`--s7-reg-beta 1e-4`).
  2. Cognitive-Core-Atlas first-order Taylor necessity CCA profiler + random-control certification (`--profile-cca-taylor` -> `cca_hot_v3.csv` + `cca_hot_v3_cert.json`).
  3. 48-bit associative address sidecar (`CCLookup48BitSidecar`) with bounded Hamming fallback and strict `NULL` abstention.

## V3.4 Release Naming, Zero-Leak `FEQ-CanonFact/v1` Corpus & Multi-Pass RSI Addendum

### Official Release Handles
1. **Model 1 (FIRST):** `TheAiCollectiveART/Qwen4-35b-a3b-TheAiCollective.art` (`--arch qwen4_moe`, `tools/FEQ_V3_Lab_Colab.ipynb`)
2. **Model 2 (SECOND):** `TheAiCollectiveART/Muse-Glimmer-1.5-30B-TheAiCollective.art` (`--arch muse_glimmer`, `tools/FEQ_V3_MuseGlimmer_Colab.ipynb`)

### Full 21,646-URL Harvest -> Zero-Leak `FEQ-CanonFact/v1` Knowledge Base
- **Source Harvester (`tools/harvest_roadmap_urls.py`):** Resumable, zero-CAPTCHA/paywall-bypass harvester covering all `21,646 / 21,646` unique URLs across `98` developer roadmaps (`18,813` OK pages, `16,079` SHA-256 deduplicated docs, `13,104,604` raw words, `28,617` code blocks).
- **Canonical Stripper & Modernizer (`tools/clean_modernize_corpus.py`):** Preserves all `26,925` engineering concepts while stripping all URLs, `©®™℠` glyphs, copyright/license/logo/badge tags, creator bylines, and publisher/vendor identifiers (`zero_leak_audit.ok == true`, `0` leaks). Compacts prose into AI-native `@TRACK / @CONCEPT / @OUTLINE / @FACTS / @CODE` format (`3.55x` token density reduction: `13.10M -> 3.69M` words, `17,207` cleaned code blocks).
- **Privacy Invariant:** Personal KB SQLite/JSONL artifacts live strictly in `~/.cache/feq_roadmap_kb/` and private Google Drive (`FEQ_Personal_KB/`), never in public GitHub or public Hugging Face.

### Phased RLVR Weight Schedule & `98,970`-Prompt Bank (`70.7% / 29.3%`)
- **Inside Canonical Bank (`--max-canon-prompts 99000`, `98,970` emitted):** `35.4%` `@CODE`-block grounding (`canon_code`), `17.7%` `@FACTS` multi-doc grounding (`canon_hit`), `17.6%` 4-option verification (`canon_mcq`), `29.3%` active RSI epistemic gap audit (`canon_gap` -> `\boxed{GAP_DETECTED}`).
- **Global RLVR Phase Schedule (`domain_weights_for_round`):**
  - **Rounds 1–6:** `70.0%` canonical knowledge (`trinity_grounding: 0.490`, `roadmap_mcq: 0.210`) / `30.0%` live-compiled Rust, C++, Blood, JS, WebGL, Zig, Go, SQL, CUDA, Python, Math, and 32K BFS.
  - **Rounds 7–12:** `49.0%` canonical knowledge (`trinity_grounding: 0.343`, `roadmap_mcq: 0.147`) / `51.0%` live-compiled systems, CUDA, Math, 32K BFS & `FEQ-QAT-STE`.

### Universal Multi-Pass RSI Brain-Restructuring Loop
- **Progressive `RSI_SYSTEM_PROMPT` Distillation:** `100%` (R1–6) -> `50%` (R7–9) -> `0%` (R10–12), baking internal reasoning audit, gap detection, and first-principles derivation directly into model weights.
- **Multi-Pass Self-Optimization (`--rsi-passes 2`):** Runs across ALL domains with non-leaking epistemic diagnostics; winning breakthroughs re-anchor to the original bare prompt with a `+0.15` bonus and feed `DFlash2-V3` co-distillation traces.
- **Zero Passive Surrender:** `omniscience_cal` wrong-abstention reward is `0.0`; bare passive `\boxed{NULL}` is capped at `0.65` vs `1.0` for explicit gap diagnosis + `\boxed{GAP_DETECTED}`.
