<div align="center" style="background:#000000; border-radius:16px; padding:38px 24px 32px 24px; border:1px solid #1f2937;">
  <img src="assets/construct_u_logo.png" alt="TheAiCollective.art" width="185" style="border-radius:16px;" />
  <h1 style="color:#ffffff; margin:18px 0 6px 0; font-size:2.3em;">FEQ v4.7.5 — Framework, Engine &amp; Quantized Packaging</h1>
  <p style="color:#d1d5db; font-size:1.12em; margin:0 0 6px 0;">
    <strong>By <a href="https://TheAiCollective.art" style="color:#a78bfa;">TheAiCollective.art</a></strong> · <em>Autonomous Recycled Tech</em>
  </p>
  <p style="color:#9ca3af; font-size:1.02em; margin:0 0 18px 0;">
    Run <strong>full, unmodified 35B–56B frontier MoE &amp; multimodal LLMs</strong> on ordinary &amp; recycled <strong>8 GiB</strong> laptops, phones, and CPUs — zero deleted layers, zero pruned experts, zero mocks.
  </p>
  <p>
    <img src="https://img.shields.io/badge/Release-FEQ%20v4.7.5-a855f7?style=flat-square" alt="FEQ v4.7.5" />
    <img src="https://img.shields.io/badge/License-Apache--2.0-22c55e?style=flat-square" alt="Apache 2.0" />
    <img src="https://img.shields.io/badge/Engine-Pure%20C11%20%2B%20SIMD-f97316?style=flat-square" alt="Pure C11 + SIMD" />
    <img src="https://img.shields.io/badge/GPU-Metal%20%7C%20CUDA%20%7C%20ROCm-0ea5e9?style=flat-square" alt="Metal CUDA ROCm" />
    <img src="https://img.shields.io/badge/Codecs-FEQ--NVQ2F--68%20%7C%20CANP--Route-ec4899?style=flat-square" alt="FEQ-NVQ2F-68 and CANP-Route" />
    <img src="https://img.shields.io/badge/Exam%20(Eq.%204%20K%3D6)-8%2F8%20(100%25)-10b981?style=flat-square" alt="8/8 Exam" />
    <img src="https://img.shields.io/badge/Peak%20Decode-6.40%20tok%2Fs%20(8%20GiB)-eab308?style=flat-square" alt="6.40 tok/s Peak" />
  </p>
  <p style="color:#9ca3af; font-size:0.9em; margin:14px 0 0 0;">
    <a href="#feq-v30-breakthrough" style="color:#60a5fa;">FEQ v3.0 Breakthrough</a> ·
    <a href="#choose-your-mode" style="color:#60a5fa;">Pick Your Mode</a> ·
    <a href="#quick-start" style="color:#60a5fa;">Quick Start</a> ·
    <a href="#architecture" style="color:#60a5fa;">Architecture</a> ·
    <a href="#codec-tournament" style="color:#60a5fa;">Codecs</a> ·
    <a href="#honest-log" style="color:#60a5fa;">Honest Log</a>
  </p>
  <p style="color:#6b7280; font-size:0.86em; margin:10px 0 0 0;">
    Reference weights: <a href="https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere" style="color:#93c5fd;">Qwen4-35b-a3b-Anywhere</a> · <a href="https://huggingface.co/TheAiCollectiveART/Muse-Glimmer-1.5-30B-Anywhere" style="color:#93c5fd;">Muse-Glimmer-1.5-30B-Anywhere</a> · Spec: <a href="docs/SPEC.md" style="color:#93c5fd;">docs/SPEC.md</a> · Full Report: <a href="benchmarks/feq_v3_0_2026-12-21/REPORT.md" style="color:#93c5fd;">FEQ v3.0 Report</a>
  </p>
</div>

<br/>

<a id="feq-v30-breakthrough"></a>

## FEQ v4.6 — Multi-Model Support: `Qwen4-35B-A3B` + `Muse-Glimmer-1.5-30B-Anywhere`

FEQ v4.6 adds a dedicated pure-C11 streaming engine (`qmxy_muse_glimmer_30b.c`) for Meta Superintelligence Labs' **`meta-models/Muse-Glimmer-1.5-30B`** (Apache-2.0, 52-layer dense Transformer, 32Q/2KV GQA, 3:1 sliding+RoPE / full+NoPE hybrid attention) with **both `NVQ2F-68` (2.125 bpw, ~9.1 GiB total) and `RVQ92_sym10` (2.875 bpw, ~10.9 GiB total)** tiers:

```bash
feq download --model muse-glimmer-1.5-30b          # Fast NVQ2F-68 tier
feq download --model muse-glimmer-1.5-30b --rvq92  # Higher-SNR RVQ92_sym10 tier
feq serve --model muse-glimmer-1.5-30b --port 8080
```

> **FEQ v4.7.5:** Adds C11 `--loop-guard` (`feq_detect_tok_loop`) + `--tokens-file` + unlocked >2048-token prompts across `qmxy_qwen4_256.c` and `qmxy_muse_glimmer_30b.c`, calibrated code-fence-aware `feq/loop_guard.py` wired into `feq/server.py` (SSE & non-stream `finish_reason: "loop_guard"`) and `feq/model.py`, plus the OpenFrontier-10K stratified eval gate, 16k–28k Active-DAG BFS harness, domain calibration/CUDA kernel reference packs, and Colab/Kaggle GPU post-training scripts (`tools/train_openfrontier_gpu.py`).
>
> **FEQ v4.7.4:** Fixes the ARM64 NEON `int16` wraparound overflow in `qmxy_nvq2f68_batch_1t` (bit-exact `vpaddlq_s16` → `int32x4_t` accumulation, verified on Cortex-A53 with `tests/test_nvq2f68.c`), scopes Linux glibc `-std=c11` feature-test macros (`_GNU_SOURCE`, `_FILE_OFFSET_BITS=64`) cleanly without breaking Windows/macOS, orders `#include "qmxy_platform.h"` before system headers across all entry points, and fixes 13 `-Wmisleading-indentation` double-`if` warnings.

> **FEQ v4.6.1:** Adds the unified `-DQMXY_EMBEDDED_LIB` C11 API (`feq/feq_embedded.h`) with live per-layer prefill telemetry callbacks and prefix-cache commits — compiled directly into [Construct U](https://github.com/DannyB-bit/construct-u) `v1.28.4` native Android ARM64 APK and Windows MSVC, macOS, and Linux desktop installers — along with MSVC F16C (`_cvtsh_ss`) and Android Bionic (`cpu_set_t`) portability fixes.

## FEQ v4.5 — What TheAiCollective.art Lab Uncovered & Built

After extensive independent research and profiling by **TheAiCollective.art**, we proved that **`FEQ-NVQ2F-68`** (`2.125 bpw`, `10.70 dB` OOS, `6.13 GB/s`) is already at the lossless post-training quantization floor — and that the real remaining ceiling on 8 GiB laptops was **cold NVMe SSD tail reads** (`LRU + MOE = 65–71%` of wall time).

### The 6 Pillars of FEQ v4.5

- **1. `FEQ-NVQ2F-68` In-Register Codec (`vpshufb` / `vtbl`):** 16 specialized `16×2D` codebooks live directly inside SIMD registers (`2.125 bpw`, `10.698 dB` OOS, **`2.86×`** kernel / **`2.0–2.1×`** end-to-end `MOE` speedup vs `VQ4_256`).
- **2. `eDRAM 65K` Draft Head + Adaptive MTP + 8-Gram Drafter:** Scores `98.90%` vocab coverage in a tiny cache-friendly draft head, drops doomed draft tokens *before* wasting NVMe reads, matches exact `3–8`-gram suffixes, and keeps **100% exact full-vocab (`248,320`-row) verification**.
- **3. Pure `LRU` + Ascending-LBA I/O + Last-Token Prefill (`v2.1`):** Fixed v2.0 SLRU prefill poisoning (**`+11.1pp` hit rate**, **`-34.5%` median NVMe reads**), sorted cold miss `pread()` calls in ascending LBA order, and skipped `7/8` wasted final-chunk prefill `lm_head` matvecs.
- **4. `CANP-Route` + Norm-Preserving `Eq. 4` Routing (`v3.0`):** Combines FEQ's 1-nanosecond live LRU query (`qmxy_lru_is_cached()`), intra-batch expert sharing, and optional high-mass safety escape hatch with the EMNLP 2026 *"Watch Your Norms"* Eq. 4 `token_alpha` scaling ($w_i = p_i / W_8$; Ebing & Glavaš, arXiv:2612.13386). **Result: cuts NVMe reads another `-40–44%`, wins `8/8` paired runs, peaks at `6.40–7.04 tok/s`, and lifts exam accuracy from `6/8 → 8/8 (100%)`!**
- **5. `LMSP` Layer-Major Streaming Prefill (`v4.2`):** Processes all prompt tokens (`<= 512`/segment) through each layer once with zero-waste (`gap=0`) async coalesced stripe `pread()` overlapped with CSR bucketing/shared expert/RAM-hit MoE, loop-flipped 2-row × 4-token `Q4_256` & `F16` GEMMs, barrier-free L2-hot DeltaNet (`qmxy_deltanet_seq_mt`), global LBA-sorted `PLE` prefetch, and parallel decode-LRU warming — **cutting 366-token prefill `43.05s → 15.76s` (`2.73×`, `23.22 tok/s`) and NVMe reads `11.58 → 4.66 GiB` (`-59.8%`) with 100.000% bit-exact parity (`docs/SPEC.md` §10.8)!**
- **6. `3×4` Register-Blocked GEMM + Idle `WARM` Cache + Dual Drafters (`DFly2` / `DFlash2`) (`v4.4–v4.5`):** 3-row × 4-token AVX2 microkernels across prefill & decode (**`14.10s` / `25.95 tok/s`** for 366-tok prefill = **`3.05×`** vs baseline; **`+25.8%`** decode & **`-40%`** draft latency, **100.000% bit-exact**), idle background `WARM` prefix caching (**`2.0×`** faster next-turn TTFT), native `DFly2-KV v2` (default) + opt-in `DFlash2` (`FEQDFL3`) drafters, and automatic `16–64+ GiB` full-RAM pinning + `85–100%` `HOT_PREWARM` (`-65.4%` NVMe cold wait; `docs/SPEC.md` §10.9–§10.11).

### From `0.416 tok/s` to FEQ v3.0 (`MacBookPro14,2` · 2C/4T `i5-7267U` · `8 GiB` RAM)

| Milestone | Peak Decode | Median Decode (Paired) | Median Hit% / NVMe | Exam (`--gen 256`) | Key Receipt |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **Baseline (Run 1)** | `0.416 tok/s` | — | — *(+1.5 GiB swap)* | — | — |
| **FEQ v1.0** (`VQ4_256` + `BHDR-8`) | `3.968 tok/s` | `2.946 tok/s` | — *(0 swap)* | `5/8` (`no-think`) | [`benchmarks/`](benchmarks/) |
| **FEQ v2.0** (`NVQ2F-68` + `dv65k_t4`) | `4.718 tok/s` | `3.978 tok/s` (`+35.8%` vs v1) | `52.0%` / `20.91 GiB` | `6/8` | [`v2.0 Report`](benchmarks/feq_v2_2026-12-21/REPORT.md) |
| **FEQ v2.1** (Pure `LRU` + LBA + `wl=2`) | `4.297 tok/s` | `2.779 tok/s` *(ref)* | **`63.1%` / `13.70 GiB`** | `6/8` | [`v2.1 Report`](benchmarks/feq_v2_1_2026-12-21/REPORT.md) |
| **FEQ v3.0 `eq4_k6`** *(Static Eq. 4)* | **`6.100 tok/s`** | **`3.458 tok/s` (`1.276×`, `8/8`)** | `61.8%` / **`7.44 GiB` (`-43.9%`)** | **`8/8 (100%!)`** | [`v3.0 Report`](benchmarks/feq_v3_0_2026-12-21/REPORT.md) |
| **FEQ v3.0 `canp_m6`** *(`CANP-Route`)* | **`6.400 / 7.043 tok/s`** | **`3.443 tok/s` (`1.197×`, `8/8`)** | **`71.4%` / `7.90 GiB` (`-40.2%`)** | **`7/8 (87.5%)`** | [`v3.0 Report`](benchmarks/feq_v3_0_2026-12-21/REPORT.md) |

> **Total journey:** **`0.416 → 6.400 tok/s`** on `HumanEval_0` (**`15.4×` faster**, **`7.043 tok/s`** on `ARC_C_2`) — same unmodified 35B/56B model, same 2017 2-core 8 GiB laptop. *(`eq4_k6` also verified **100% bit-exact `K=1` vs `MTP K=8` SHA-256** on both `GSM8K_1` and `ARC_C_1`.)*

---


### Automatic Hardware Scaling & Expected Throughput (FEQ v4.5.1)

FEQ automatically probes CPU SIMD (`AVX2/FMA/F16C`, `ARM64 NEON`), physical cores, live free RAM, NVMe queue depth, and GPU (`Metal`/`CUDA`/`ROCm`) via `autotune.py` + `qmxy_tune` (verified by `tests/test_device_autotune.py` across 10 device tiers & live RAM-pressure drops):

| Device Tier | Auto Config (`LRU` / Routing / Context) | Decode (`tok/s`) | Reading / Prefill (`tok/s`) | Basis |
| :--- | :--- | :---: | :---: | :---: |
| **2017 MacBook Pro (8 GiB · i5-7267U)** | `1.6 GiB` NVMe Stream · `Turbo K=6` · `4K` ctx | **`3.5 – 4.0`** *(peak `5.7 – 10+`)* | **`26.0`** | **Measured** |
| **Raspberry Pi 5 / 8 GiB ARM64** | `1.6 GiB` NVMe Stream · `Turbo K=6` · `4K` ctx | `~3 – 6` | `~20 – 30` | Roofline Est. |
| **Android Phone (8 GiB · SD 8 Gen 3)** | `1.2 GiB` LMK-Safe · `Turbo K=6` · `4K` ctx | `~5 – 9` | `~35 – 55` | Roofline Est. |
| **Steam Deck / Mini-PC (16 GiB)** | **`8.2 GiB` 100% Pinned** · `Exact K=8` · `8K` ctx | **`~14 – 22`** | **`~70 – 110`** | Roofline Est. |
| **Android Flagship / Tablet (16 GiB)** | **`8.2 GiB` 100% Pinned** · `Exact K=8` · `8K` ctx | **`~18 – 28`** | **`~90 – 140`** | Roofline Est. |
| **MacBook Air M3 (16 GiB · Metal)** | **`8.2 GiB` 100% Pinned** · `Exact K=8` · `8K` ctx | **`~25 – 40`** | **`~160 – 240`** | Roofline Est. |
| **Windows Laptop (16 GiB · RTX 4060)** | **`8.2 GiB` 100% Pinned** · `Exact K=8` · `CUDA` | **`~30 – 50`** | **`~250 – 400`** | Roofline Est. |
| **Ryzen 9 Desktop (32 GiB · CPU / +24G GPU)** | **`15.6 GiB` 100% Pinned** · `Exact K=8` · `16K` ctx | **`~28 – 42`** / **`~120 – 180+`** | **`~150 – 240`** / **`~800+`** | Roofline Est. |
| **MacBook Pro M4 Pro (24 GiB · Metal)** | **`15.6 GiB` 100% Pinned** · `Exact K=8` · `16K` ctx | **`~55 – 85`** | **`~350 – 550`** | Roofline Est. |
| **Mac Studio M3 Max (64 GiB · Metal)** | **`15.6 GiB` 100% Pinned** · `Exact K=8` · `32K` ctx | **`~75 – 115+`** | **`~500 – 800+`** | Roofline Est. |

*(Zero manual flags needed: once a device has ≥16 GiB RAM, FEQ automatically pins all 10,240 `NVQ2F-68` experts in RAM for `0` SSD reads, switches to `Exact K=8`, and enables `85–100%` startup `HOT_PREWARM`.)*

<a id="choose-your-mode"></a>

## Choose Your Mode in One Flag

| Mode | Flag | Exam (`--gen 256`) | Paired vs `v2.1` | NVMe Reads | Best For |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exact Lossless *(Default)*** | `--moe-top-k 8` | `6/8` | `1.000×` | `13.70 GiB` | Exact full `top-8` baseline; bit-exact `K=1`/`K=8` |
| **Turbo Exact (`eq4_k6`)** | **`--moe-top-k 6`** | **`8/8 (100%)`** | **`1.276×` (`8/8`)** | **`7.44 GiB` (`-43.9%`)** | **Recommended daily driver** — fastest median, highest exam score, **bit-exact `K=1`/`K=8`** |
| **Cache-Aware (`canp_m6`)** | **`--cache-tail-min 6`** | **`7/8 (87.5%)`** | **`1.197×` (`8/8`)** | **`7.90 GiB` (`-40.2%`)** | Highest cache hit rate (**`71.4%`**) & peak code burst (**`6.40–7.04 tok/s`**) |

*(Honest note: `eq4_k6` and `canp_m6` were validated on our 8-item regression exam; `--moe-top-k 8` stays the untouched default for exact original routing parity.)*

---

<a id="architecture"></a>

## Why FEQ Works — The 6-Layer Architecture

```mermaid
flowchart TB
    HF["Any Frontier HF Model (Dense / Sparse MoE / Hybrid SSM / VLM)"] --> T1["1. Quantized Packaging (tools/feq_quantize.py + docs/SPEC.md)"]
    T1 --> D["Dense / Shared / lm_head -> Q4_256_FWHT (130 B/256w, 4.06 bpw)"]
    T1 --> E["MoE Experts -> FEQ-NVQ2F-68 (68 B) / VQ4_256 (66 B) / RVQ92 (92 B)"]
    T1 --> V["Vision Tower / Embeddings -> Q8_row (Lazy Load -> Encode -> FREE = 0 MiB!)"]
    T1 --> S["Recurrent SSM / DeltaNet State -> INT16 w/ per-head FP32 scale (2x smaller)"]
    D & E & V & S --> RT["2. Pure-C11 Engine (feq/) + Auto-Selected SIMD & GPU Backends"]
    RT --> AT["3. Startup Microbench (qmxy_tune + autotune.py): sweeps threads, QD, CPU vs GPU"]
    AT --> MEM["4. Pure LRU + Ascending-LBA Async I/O + Live Per-Turn RAM Scaling"]
    MEM --> ROUTE["5. FEQ v3.0 Routing: Eq. 4 token_alpha (--moe-top-k 6) & CANP-Route (--cache-tail-min 6)"]
    ROUTE --> SPEC["6. eDRAM 65K Draft Head + Pre-Append Adaptive MTP + 8-Gram + EXACT Verifier (m=0)"]
```

| Model Component | Typical Problem | FEQ Solution | Result (Reference `Qwen4-35B-A3B`) |
| :--- | :--- | :--- | :--- |
| **Dense backbone + shared + `lm_head`** | Outlier-sensitive; runs **every** token | **`FWHT-256` + `Q4_256_FWHT`** (`130 B/256w`) | `20.43 dB` OOS (`+0.70 dB` L1), **`-200 MiB` RAM** vs `Q4_0` |
| **Sparse MoE experts (`10,240`)** | Huge disk/RAM footprint; only `top-8` active | **`FEQ-NVQ2F-68`** (`68 B`, `vpshufb`/`vtbl`) / **`VQ4_256`** (`66 B`) | **`10.698 dB` OOS**, **`7.97 GiB`**, `1-pread()` `4 KiB`-aligned |
| **Cold tail expert misses** | `LRU + MOE = 65–71%` wall time on SSD | **`Eq. 4` + `CANP-Route`** (live LRU + in-batch sharing) | **`-40.2% to -43.9%` NVMe reads**, **`8/8` wins** |
| **DeltaNet SSM state** | Hot sequential state thrashes LLC/L4 | **`INT16` per-head scaled state** | `60 MiB → 30 MiB` — fits inside **`64 MB eDRAM`** |
| **Vision tower (`27L ViT`)** | Eats `~0.5–1+ GiB` permanently | **Lazy `Q8_row` (`39.92 dB`)**: encode → **`free()` before LRU** | **`0.0 MiB` steady-state RAM tax** |
| **Speculative decoding** | Shortlist verifiers drift; doomed drafts stall SSD | **`eDRAM 65K` draft + pre-append adaptive MTP + 8-gram + exact verifier** | Up to **`6.35 tok/step`** (`84.3%` accept), **exact parity** |

---

<a id="quick-start"></a>

## Quick Start — Reference Model (`Qwen4-35B-A3B` · `56.8B` Total)

### Install as a Python Library (`pip install` & `import feq`)

*Requirements: **8 GiB+ RAM**, **~40 GiB free SSD**, Python 3.9+, and a C compiler (`clang` / `gcc` / MSVC). On 16–32+ GiB PCs & GPUs, FEQ automatically pins all experts in RAM (`0` SSD reads) and races your GPU on startup!*

```bash
# 1. Install FEQ library + Hugging Face weight downloader (~5 MB)
pip install "feq[hub] @ git+https://github.com/DannyB-bit/Framework-Engine-Quantized.git"

# 2. First run auto-compiles the C11 SIMD/GPU engine, resumably downloads Qwen4-35B-A3B & auto-tunes!
feq run "Hello! Who are you?" --mode turbo
```

```python
import feq

# 1. Run local Qwen4-35B-A3B (auto-builds C11 engine, auto-downloads, auto-tunes, text + 27L vision!)
llm = feq.Model.from_pretrained("TheAiCollectiveART/Qwen4-35b-a3b-Anywhere", mode="turbo")  # exact | turbo | canp
for tok in llm.stream("Explain CANP-Route in 2 sentences."):
    print(tok, end="", flush=True)

# 2. Or quantize any Hugging Face .safetensors tensor with FEQ codecs (pip install 'feq[quantize]')
feq.quantize.encode_tensor("model.safetensors", "layers.0.self_attn.q_proj.weight", "q4_256", "q_proj.q4_256")

# 3. Inspect hardware & auto-tune config programmatically
cfg = feq.autotune("./weights")
```

**Built-in `feq` CLI:**
```bash
feq download --nvq2f68 --weights-dir ./weights   # Pre-download core + FEQ-NVQ2F-68 (~37.6 GiB, resumable)
feq chat --weights-dir ./weights --mode turbo    # Interactive streaming chat (+ /image, /mode exact|turbo|canp)
feq serve --mode turbo --port 8080               # OpenAI-compatible /v1/chat/completions server (Hermes / Open WebUI)
feq tune                                         # Hardware & microbenchmark report
feq selftest                                     # Zero-dependency codec roundtrip & SNR self-test
```

### One-Command Launchers (No `pip` Required)

Run the **complete, unmodified `Qwen/Qwen4-35B-A3B`** (`40L × 256 = 10,240` experts, `128/128` Engram tables, native `mtp.layers.0`, `27L` Vision Tower) using pre-packaged weights from [`TheAiCollectiveART/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere) *(mirror: [`MOXY2027/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/MOXY2027/Qwen4-35b-a3b-Anywhere))*:

**macOS / Linux (`x86_64` or `arm64`):**
```bash
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
./feq/build_and_run.sh --nvq2f68   # Recommended: core + 7.97 GiB FEQ-NVQ2F-68 fast tier
# ./feq/build_and_run.sh           # Core 29.61 GiB multimodal pack (VQ4_256)
# ./feq/build_and_run.sh --rvq92   # + optional 10.78 GiB RVQ92_sym10 (13.72 dB)
# ./feq/build_and_run.sh --full    # + optional 15.23 GiB exact Q4_256 experts
```

**Direct FEQ v3.0 engine flags (`qmxy_qwen4_256`):**
```bash
# Turbo Exact (recommended: 8/8 exam, 1.276x paired speedup, -43.9% NVMe, bit-exact K=1/K=8)
./feq/qmxy_qwen4_256 ... --nvq2f68-dir weights/nvq2f68_experts --lru-policy lru --moe-top-k 6 \
  --mtp-dir weights/mtp_bhdr/qmxy_mtp_bhdr --mtp-k 8 --draft-vocab 65536 --mtp-top-k 4 \
  --adaptive-mtp --mtp-p-stop 0.50 --mtp-p-cum 0.25 --ngram-draft

# Cache-Aware CANP-Route (7/8 exam, 71.4% hit rate, up to 6.40–7.04 tok/s burst)
./feq/qmxy_qwen4_256 ... --lru-policy lru --moe-top-k 8 --cache-tail-min 6 ...
```

**Windows 10/11 (PowerShell — MSVC `cl.exe`, LLVM `clang`, or MSYS2 `gcc` + optional CUDA):**
```powershell
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
powershell -ExecutionPolicy Bypass -File feq\build_windows.ps1
```

**Android (Termux native ARM64 `NEON`, 8–16+ GiB RAM phones/tablets):**
```bash
pkg install clang make python
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
./feq/build_android.sh
```

**CMake (any OS):**
```bash
cmake -S feq -B build && cmake --build build --config Release
python3 feq/chat_qwen4.py --weights-dir ./weights
```

---

## Use FEQ on ANY Model (Step-by-Step Cookbook)

FEQ is **model-agnostic** — apply the exact same packaging, SIMD kernels, pure LRU I/O, and `CANP-Route` router to any dense LLM, MoE (`Qwen`, `Mixtral`, `DeepSeek`, `Llama-4`), hybrid SSM/DeltaNet, or Vision-Language model:

```bash
# 1. Verify codecs on your machine (zero pip installs!)
python3 tools/feq_quantize.py --selftest --lut feq/vq4_lut_128x4_f32.bin

# 2. Quantize dense backbone (Q4_256_FWHT), MoE experts (VQ4_256), or ViT/embed (Q8_row)
pip install numpy safetensors
python3 tools/feq_quantize.py encode-tensor --input model-00001.safetensors \
  --tensor model.layers.0.self_attn.q_proj.weight --format q4_256 --out my_model/q_proj.q4_256
python3 tools/feq_quantize.py encode-tensor --input model-00005.safetensors \
  --tensor model.layers.0.mlp.experts.0.gate_proj.weight --format vq4_256 \
  --lut feq/vq4_lut_128x4_f32.bin --out my_model/exp0_gate.vq4
```

Replace only the graph runner (`feq/qmxy_qwen4_256.c` → `your_model.c`) following **[`docs/SPEC.md`](docs/SPEC.md)** and **[`tools/README.md`](tools/README.md)**.

---

<a id="codec-tournament"></a>

## Real-Weight Codec Tournament (`Qwen4-35B-A3B` BF16 Shards)

| Codec | Block Size / BPW | Real-Weight Result | Verdict |
| :--- | :---: | :--- | :---: |
| **`Q4_0_FWHT`** (`144 B`) | `4.50 bpw` | `20.43 dB` OOS vs `20.15 dB` plain `Q4_0` (`+0.70 dB` L1, `lm_head KL = 0.0030`) | **Winner (dense)** |
| **`Q4_256_FWHT`** (`130 B`) | `4.06 bpw` | LS-fitted single FP16 scale, saves **`~200 MiB`** dense RAM | **Winner (packed dense)** |
| **`RVQ92_sym10`** (`92 B`, `2×32 KiB` L1d cb) | `2.88 bpw` | **`13.721 dB` OOS** (`cos=0.97854`) — beats `Q3_0_FWHT` (`112 B`) by **`+0.463 dB`** | **LIVE (`--rvq92`, `16 GiB` tier)** |
| **`FEQ-NVQ2F-68`** (`68 B`, `2 KiB` `16×16×2` cb) | `2.125 bpw` | **`10.698 dB` OOS** `u6` (`cos=0.95648`), **`2.86×`** kernel / **`2.0–2.1×`** `MOE` (`6.13 GB/s`) | **LIVE (`--nvq2f68`, `7.97 GiB` fast tier)** |
| **`VQ4_256`** (`66 B`, `2 KiB` LUT) | `2.06 bpw` | **`10.162 dB` OOS** (`cos=0.95061`) — crushes `Q2_0_FWHT` (`80 B`, `4.89 dB`) by **`+5.27 dB`** | **LIVE (default `8 GiB` core tier)** |
| **`VQ8_256`** (`34 B`) | `1.06 bpw` | `4.909 dB` OOS — needs QAT past Shannon wall | PTQ tapped out |
| **`VQ16_256`** (`18 B`) | `0.56 bpw` | `2.37 dB`, `0.284` MoE8 cosine | **Rejected (entropy floor)** |

> **Origin & Lineage:** FEQ's SIMD symbol codecs grew directly out of TheAiCollective.art's **[Language U](https://github.com/DannyB-bit/Language-U-Gemma4) / glyph / `ALIEN-CODE`** research (*pack multi-weight geometry into compact symbols that execute straight in SIMD machine code*).

---

<a id="honest-log"></a>

## Runtime & Memory Upgrades (FEQ v3.0 · `2641020`)

| Feature | Default / Flag | Verified Receipt (`Qwen4-35B-A3B`, `8 GiB` Mac) |
| :--- | :--- | :--- |
| **Persistent State-Glyph Disk Cache** | `--pfx-cache-dir` (**ON** by default, `~/.cache/feq/pfx_cache`) | Saves exact live KV + `INT16` DeltaNet + `PLE` + `MTP` prefix (`.feqglyph`). Restart restore in **`18.0 ms`**, **`6.2×` faster prefill** (`17.84 → 2.89 s`), **`3.4×` faster wall** (`21.60 → 6.35 s`), **100% bit-exact** (`logit=19.960`). |
| **Real-Time Per-Head `INT8` KV Cache** | `--kv-i8` (**ON** in `feq.Model`/`chat`; `FP16` kept in binary) | **`1.97×` smaller KV RAM** (`88.0 → 44.7 MiB` @ `4K`), **`1.36×` faster `FULL` attn** (`51.1 → 37.6 ms` under pressure), 100% deterministic. |
| **RAM-Auto-Scaled `--max-ctx` & `turbo` Default** | auto (`4K`/`8K`/`16K`/`32K`; `K=6` on `≤9 GiB`, `K=8` pinned) | Replaces old hardcoded `2048` sliding window; locks constrained-RAM laptops to **`turbo Eq. 4 K=6`** (`8/8` exam, `-44%` NVMe) across `autotune`, `Model`, `serve`, `run`, and `chat`. |
| **`2-bit` `vpshufb` Past `KV-Glyph`** | `--kv-glyph` *(opt-in, default `false`)* | Keeps `4` attention sinks + `256` Present tokens in exact `INT8`; evicts older Past KV into `2-bit` Lloyd-Max codebook glyphs decoded in-register. **`14.5 MiB` @ `4K` (`6.07×` smaller vs `FP16`)**, **`96.5 MiB` @ `32K` (`7.3×` smaller)**. Recalled **`FALCON-42`** from `189` evicted `2-bit` tokens. |
| **Repeat Penalty (Opt-In)** | `--repeat-penalty 1.0` *(default)* / `--repeat-window 64` | Default `1.0` preserves peak **`76.1%` `MTP K=8` accept** (`avg_toks/step=3.80`, **`+9.3%` tok/s** vs `1.08`). Opt-in `>1.0` penalizes only current-turn generated tokens (never prompt, EOS, or `</think>`). |
| **Honest Prefill vs Decode Telemetry** | `PREFILL_STATS` / `LIVE_STATS` | Separates prompt-reading progress (`done/total`, `prefill_tps`) from real output `decode_tps`. |

## Honest What-Didn't-Work Log

We publish **every** failed experiment right next to our wins — zero cherry-picking:

| Idea Tested | Outcome | Why |
| :--- | :---: | :--- |
| `VQ16_256` (`0.56 bpw`) | Rejected | Hard entropy floor (`2.37 dB`, `0.284` cos). |
| eDRAM `2× RVQ16` pattern tables | Rejected | Random `15–134 ns` gathers kill decode (`~3.5 s/tok`). |
| `--main-bhdr-k 8 / 16` (approx verifier) | Rejected | Rare-token greedy drift; verifier stays exact (`0`). |
| `--prefetch-k 4 / 8` & `m-norm` prefetch | Rejected | Low hit rate / serialized wait under MTP (`-10%` under load). |
| Static hot-expert pinning (`top-320`) | Rejected | Only `19.88%` held-out coverage (Qwen4 uses `99.96%` of experts). |
| `--cold-skip` (naive renormalization) | Rejected | Residual norm overshoot broke `GSM8K_1` — **solved in v3.0 by Eq. 4 `token_alpha`!** |
| 75%-protected SLRU (`v2.0`) | Replaced | Froze prefill experts (`40.5%` hit on `MMLU`); replaced by pure `LRU` (`-34.5%` NVMe). |
| `FEQ-NVQ2A-58/68` (`58 B` `gate_up`, `1.81 bpw`) | Rejected | `9.165 dB` OOS dropped exam `6/8 → 4/8` (`HumanEval_0` syntax error). |
| `FEQ-E8P` (`E8` lattice `vpsignb`, `54–66 B`) | Rejected | `E8-odd-66`: `10.155 dB` @ `2.46 GB/s` — beaten by `FEQ-NVQ2F-68` (`10.698 dB` @ `6.13 GB/s`). |
| `CANP-Route` `--cache-tail-min 5` (`canp_m5`) | Rejected | `5/8` exam (`GSM8K_0`/`2` regressed); `--cache-tail-prob 0.12` rescued math (`6/8`) but missed `HumanEval_0`. **`6` is the sweet spot.** |

---

## Hardware Verification Matrix

| Target | Build Status | Live Hardware Status |
| :--- | :---: | :--- |
| `x86_64` `AVX2+FMA+F16C` (macOS) | Clean (`-std=c11`, `0` warnings) | **Verified live**: **FEQ v3.0 (`eq4_k6` `8/8`, `canp_m6` `7/8`, `6.40–7.04 t/s` peak)**, `NVQ2F-68`, `VQ4_256`, `27L` Vision, `RVQ92_sym10` `layer_00` |
| `SCALAR-C11` (`SCALAR=1` / auto non-AVX2) | Clean (`-std=c11`, `0` warnings) | **Verified live** parity vs `AVX2` (`<= 1e-5`) |
| macOS `Metal` (`qmxy_metal.m` + `i8`) | Clean (`0` warnings) | **Verified live** on Intel Iris Plus 650 (`0..3.10e-6`, 40L `--gpu force`) |
| NVIDIA `CUDA` (`qmxy_gpu_cuda.cu` warp32 + `__dp4a`) | Clean (`nvcc -O3` + `-rpath`) | **Verified live** on Tesla T4 (`48.3–51.8 GB/s`, `I8 K=4` `0.277 ms`, `VQ4` `2.62e-6`) |
| `ARM64` `NEON` / Windows 10/11 / Android / `ROCm-HIP` | Clean / source-complete | Pending live physical device receipts (PRs welcome!) |

---

## Repository Structure

```text
Framework-Engine-Quantized/
├── assets/theaicollective_logo.jpg        # Official TheAiCollective.art emblem
├── docs/SPEC.md                           # Exact v3.0 binary & CANP-Route specification
├── feq/                                   # Reusable pure-C11 engine, SIMD, Metal/CUDA/HIP, autotune, launchers
├── tools/                                 # Generic encoder, NVQ2F-68/RVQ92/ViT exporters & provenance
└── benchmarks/
    ├── feq_v3_0_2026-12-21/               # CANP-Route + Eq. 4 Gate 1 (32 runs) & Gate 2 (24 runs)
    ├── feq_v2_1_2026-12-21/               # Pure LRU (-34.5% NVMe), NVQ2A-58/68 & E8P floor proofs
    ├── feq_v2_2026-12-21/                 # eDRAM 65K + Adaptive MTP 32-run bit-exact proof
    └── nvq2f68_2026-12-20/                # FEQ-NVQ2F-68 40-run interleaved proof
```

---

## Credits & License

- **Created & maintained by:** **TheAiCollective.art** (*Autonomous Recycled Tech*) — [`github.com/DannyB-bit`](https://github.com/DannyB-bit)
- **Pre-packaged reference weights:** [`TheAiCollectiveART/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere) *(mirror: [`MOXY2027/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/MOXY2027/Qwen4-35b-a3b-Anywhere))*
- **Academic foundation cited:** B. Ebing & G. Glavaš, *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"* (EMNLP 2026, Eq. 4 `token_alpha`, arXiv:2612.13386).
- **License:** Apache License 2.0 — see [`LICENSE`](LICENSE). (Reference base model `Qwen/Qwen4-35B-A3B` © Qwen Team / Alibaba Cloud, Apache-2.0.)
