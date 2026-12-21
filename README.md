<div align="center" style="background:#000000; border-radius:16px; padding:36px 24px 30px 24px; border:1px solid #1f2937;">
  <img src="assets/theaicollective_logo.jpg" alt="TheAiCollective.art" width="190" style="border-radius:14px;" />
  <h1 style="color:#ffffff; margin:18px 0 6px 0; font-size:2.25em;">FEQ — Framework, Engine &amp; Quantized Packaging</h1>
  <p style="color:#9ca3af; font-size:1.1em; margin:0 0 18px 0;">
    Run <strong>full, unmodified frontier MoE &amp; multimodal LLMs</strong> on ordinary consumer CPUs, laptops, phones, and GPUs — zero deleted layers, zero pruned experts, zero mocks.
  </p>
  <p>
    <img src="https://img.shields.io/badge/License-Apache--2.0-22c55e?style=flat-square" alt="Apache 2.0" />
    <img src="https://img.shields.io/badge/Engine-Pure%20C11%20%2B%20SIMD-f97316?style=flat-square" alt="Pure C11 + SIMD" />
    <img src="https://img.shields.io/badge/GPU-Metal%20%7C%20CUDA%20%7C%20ROCm-0ea5e9?style=flat-square" alt="Metal CUDA ROCm" />
    <img src="https://img.shields.io/badge/Codecs-Q4__256__FWHT%20%7C%20VQ4__256%20%7C%20Q8__row-a855f7?style=flat-square" alt="FEQ Codecs" />
    <img src="https://img.shields.io/badge/Reference%20Model-Qwen4--35B--A3B%20(56.8B)-ec4899?style=flat-square" alt="Qwen4-35B-A3B" />
    <img src="https://img.shields.io/badge/Min%20RAM-8%20GiB-10b981?style=flat-square" alt="8 GiB Min RAM" />
  </p>
  <p style="color:#9ca3af; font-size:0.92em; margin:12px 0 0 0;">
    <strong>By <a href="https://github.com/DannyB-bit" style="color:#e5e7eb;">TheAiCollective.art</a></strong> · Reference weights: <a href="https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere" style="color:#60a5fa;">Qwen4-35b-a3b-Anywhere (Hugging Face)</a> · Spec: <a href="docs/SPEC.md" style="color:#60a5fa;">docs/SPEC.md</a>
  </p>
</div>

<br/>

> **What is FEQ?** Most "run a huge model locally" repos shrink intelligence by deleting layers, dropping experts, or forcing everyone into one rigid quantization format. **FEQ** takes the opposite engineering approach: it splits every model into **precision tiers matched to memory physics**, packs tensors for **1-read NVMe DMA & on-package cache residency**, runs on a **zero-dependency pure-C11 cross-platform engine** (`AVX2`, `ARM64 NEON` + `Accelerate`/AMX, `SCALAR-C11`, `Metal`, `CUDA`, `ROCm/HIP`), and **benchmarks your hardware on startup** so it scales automatically from an **8 GiB 2017 laptop** to a **multi-core desktop or GPU server**.

---

## Why FEQ Works — The 6-Layer Architecture

```mermaid
flowchart TB
    HF["Any Frontier HF Model (Dense / Sparse MoE / Hybrid SSM / VLM)"] --> T1["1. Quantized Packaging (tools/feq_quantize.py + docs/SPEC.md)"]
    T1 --> D["Dense / Shared / lm_head -> Q4_256_FWHT (130 B/256w, 4.06 bpw)"]
    T1 --> E["Cold / Streaming MoE Experts -> VQ4_256 (66 B/256w, 2.06 bpw, 4 KiB-aligned pairs)"]
    T1 --> V["Vision Tower / Embeddings -> Q8_row (Lazy Load -> Encode -> FREE = 0 MiB!)"]
    T1 --> S["Recurrent SSM / DeltaNet State -> INT16 w/ per-head FP32 scale (2x smaller)"]
    D & E & V & S --> RT["2. Pure-C11 Engine (feq/) + Auto-Selected SIMD & GPU Backends"]
    RT --> AT["3. Startup Microbench (qmxy_tune + autotune.py): sweeps threads, QD, CPU vs GPU"]
    AT --> MEM["4. Live Per-Turn RAM Scaling: re-probes free RAM every turn, clamps unsafe LRU"]
    MEM --> SPEC["5. Draft-Only Speculative Head (BHDR-256) + EXACT Full-Vocab Verifier (k=0)"]
    SPEC --> OUT["6. Streaming Tokens, Vision M-RoPE, Live Telemetry & Zero Swap Thrash"]
```

### The Core Insight: Match Every Tensor to Its Real Physics

| Model Component | Typical Problem | FEQ Solution | Result (Reference `Qwen4-35B-A3B`) |
| :--- | :--- | :--- | :--- |
| **Dense backbone + shared expert + `lm_head`** | High sensitivity to outliers; runs **every** token | **`FWHT-256` + `Q4_256_FWHT`** (`130 B/256w`, 1 LS-fitted FP16 scale) | `20.43 dB` OOS (`+0.70 dB` on L1), **`-200 MiB` RAM** vs `Q4_0` |
| **Sparse MoE experts (`10,240` matrices)** | Massive disk/RAM footprint; only `top-8` active/token | **`VQ4_256`** (`66 B/256w`) packed as **`4 KiB`-aligned single-`pread()` pairs** + `1 KiB` `u4/u5/u7` `maddubs` LUTs | **`+5.27 dB` vs `Q2_0_FWHT`** in `17.5%` fewer bytes; **`7.734 GiB`** total |
| **Linear-attn / DeltaNet SSM state** | Large hot sequential state thrashes LLC/L4 | **`INT16` per-head scaled state** | `60 MiB → 30 MiB` — fits inside **`64 MB eDRAM`** victim cache |
| **Vision tower (`27L ViT`)** | Eats `~0.5–1+ GiB` permanently even during text turns | **Lazy `Q8_row` (`39.92 dB` SNR)**: load → encode → **`free()` before LLM LRU** | **`0.0 MiB` steady-state RAM tax** |
| **NVMe cold misses** | OS double-buffering + `QD=1` stalls kill MoE speed | **`F_NOCACHE=1` / `F_RDAHEAD=0`** + blocking I/O pool + **Phase-1 miss draining** | `QD=1: 63.7` → **`QD=8: 1,368.7 MiB/s` (`6.53×` over `QD=4`)** |
| **Speculative decoding** | Approx shortlist verifiers silently corrupt rare tokens | **Draft-only `BHDR-256` (`d=8`)** + **exact full-vocab verifier (`m=0`)** | Up to **`4.71 tok/step`** (`78.8%` accept) with **exact greedy parity** |

---

## Use FEQ on ANY Model (Step-by-Step Cookbook)

FEQ is **model-agnostic**. You can apply the exact same packaging, kernels, and runtime strategy to **any** dense LLM, MoE (`Qwen`, `Mixtral`, `DeepSeek`, `Llama-4`), hybrid SSM/DeltaNet, or Vision-Language model:

### Step 1 — Run the Zero-Dependency Codec Self-Test

Verify `FWHT-256`, `Q4_256_FWHT`, `VQ4_256`, and `Q8_row` on your machine right now (**zero `pip` installs needed**):

```bash
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
python3 tools/feq_quantize.py --selftest --lut feq/vq4_lut_128x4_f32.bin
```

Real measured output:
```text
FWHT-256 roundtrip max_err : 5.551e-17
Q4_256_FWHT ( 520 B, 4.06 bpw): SNR= 19.27 dB  cos=0.994061  max_err=1.0329e-02
Q8_row      (1028 B, 8.03 bpw): SNR= 28.78 dB  cos=0.999340  max_err=1.7700e-03
VQ4_256     ( 264 B, 2.06 bpw): SNR=  3.06 dB  cos=0.710957  max_err=4.1913e-01
FEQ_QUANTIZE_SELFTEST_PASS
```
> *Notice the honest physics right in the self-test:* that test row contains two extreme `22×` single-coordinate outliers (`0.45`, `-0.38`). **`FWHT-256`** spreads those spikes across all 256 lanes so `Q4_256_FWHT` still hits **`19.27 dB` (`0.994` cos)**, whereas unrotated `VQ4_256` drops to `3.06 dB` on spiked channels — yet hits **`10.16 dB`** on smooth real MoE expert weights (`Qwen4-35B-A3B`)! That's exactly why FEQ keeps dense/outlier-prone layers in `Q4_256_FWHT` and cold routed experts in `VQ4_256`.

### Step 2 — Quantize Any `.safetensors` Model Layer

```bash
pip install numpy safetensors

# 1. Dense / attention / shared-expert / lm_head -> Q4_256_FWHT (130 B / 256w)
python3 tools/feq_quantize.py encode-tensor \
  --input model-00001.safetensors \
  --tensor model.layers.0.self_attn.q_proj.weight \
  --format q4_256 \
  --out my_model/q_proj.q4_256

# 2. Sparse MoE expert -> VQ4_256 (66 B / 256w, antipodal 128x4 LUT)
python3 tools/feq_quantize.py encode-tensor \
  --input model-00005.safetensors \
  --tensor model.layers.0.mlp.experts.0.gate_proj.weight \
  --format vq4_256 \
  --lut feq/vq4_lut_128x4_f32.bin \
  --out my_model/exp0_gate.vq4

# 3. Vision tower / embeddings -> Q8_row
python3 tools/feq_quantize.py encode-tensor \
  --input model-00001.safetensors \
  --tensor model.embed_tokens.weight \
  --format q8_row \
  --out my_model/embed.q8row
```

> **Bulk cloud export:** For multi-shard 30B–100B+ models, stream tensors via HTTP Range reads (`tools/export_vision_q8row.py` shows the exact pattern) and repack existing `Q4_0_FWHT` blocks (`144 B`) to **`Q4_256_FWHT` (`130 B`)** in seconds with `tools/feq_repack_q4_256.c`.

### Step 3 — Plug Your Model Into the Reusable FEQ Engine (`feq/`)

Keep **all** hardware layers unchanged:
- **OS & concurrency:** `feq/qmxy_platform.h` (`macOS`, `Linux`, `Android/Bionic`, `BSD`, `Windows _WIN32` native overlapped `ReadFile` + Win32 sync)
- **SIMD & quantized math:** `feq/qmxy_kernels.h/.c` (`AVX2+FMA+F16C`), `feq/qmxy_kernels_portable.c` (`ARM64 NEON` + Apple `Accelerate`/AMX + `SCALAR-C11`), `feq/qmxy_f16_compat.h`
- **Unified GPU offload:** `feq/qmxy_gpu.h`, `feq/qmxy_gpu_compat.h`, `feq/qmxy_metal.m` (runtime-compiled MSL), `feq/qmxy_gpu_cuda.cu` (warp-per-row coalesced `CUDA` / `ROCm-HIP` w/ `__dp4a` on `sm_61+`), `feq/qmxy_gpu_stub.c`
- **Auto-tuner & dynamic RAM safety:** `feq/qmxy_tune.c` + `feq/autotune.py`
- **Lazy Vision pattern:** `feq/qmxy_vision.c`

Replace only the graph file (`feq/qmxy_qwen4_256.c` → `your_model.c`) following **[`docs/SPEC.md`](docs/SPEC.md)** and **[`tools/README.md`](tools/README.md)** — route dense matvecs through `q4_256_batch_dispatch`, pack MoE experts into `4 KiB`-aligned `layer_XX.vq4` files, and keep your verifier exact (`main-bhdr-k=0`).

### Decision Guide — Which FEQ Tier Should Each Layer Get?

| Architecture Type | Backbone / Attn / `lm_head` | MLP / Experts | State / Cache | Vision Tower |
| :--- | :--- | :--- | :--- | :--- |
| **Dense LLM (3B–32B)** | `Q4_256_FWHT` | `Q4_256_FWHT` (or `VQ4_256 u7` on ultra-tight RAM) | Standard KV cache | — |
| **Sparse MoE (30B–100B+)** | `Q4_256_FWHT` | `VQ4_256` (`u5` tight / `u7` roomy) or optional `Q4_256` (`--full`) | Standard KV cache | — |
| **Hybrid SSM / DeltaNet** | `Q4_256_FWHT` | `VQ4_256` (`u5`/`u7`) | **`INT16` per-head scaled SSM** | — |
| **Multimodal VLM** | Same as above | Same as above | Same as above + **3D M-RoPE** | **Lazy `Q8_row` (free before LLM!)** |

---

## Quick Start — Reference Model (`Qwen4-35B-A3B` · `56.8B` Total)

Run the **complete, unmodified `Qwen/Qwen4-35B-A3B`** (`40L × 256 = 10,240` experts, `128/128` Engram tables, native `mtp.layers.0`, `27L` Vision Tower) right out of the box using pre-packaged weights from [`TheAiCollectiveART/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere):

**macOS / Linux (`x86_64` or `arm64`):**
```bash
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
./feq/build_and_run.sh            # Core 29.61 GiB multimodal pack
# ./feq/build_and_run.sh --nvq2f68 # + optional 7.97 GiB FEQ-NVQ2F-68 vpshufb experts (+0.54 dB, 2.0-2.1x MoE!)
# ./feq/build_and_run.sh --rvq92   # + optional 10.78 GiB RVQ92_sym10 middle-tier experts (13.72 dB)
# ./feq/build_and_run.sh --full    # + optional 15.23 GiB exact Q4_256 experts
```

**Windows 10/11 (PowerShell — MSVC `cl.exe`, LLVM `clang`, or MSYS2 `gcc` + optional CUDA):**
```powershell
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
powershell -ExecutionPolicy Bypass -File feq\build_windows.ps1
```
*(With `-UseCuda`, run from a Visual Studio Developer PowerShell with `cl.exe` so `nvcc` `.obj` links cleanly.)*

**Android (Termux native ARM64 `NEON`, 8–16+ GiB RAM phones/tablets):**
```bash
pkg install clang make python
git clone https://github.com/DannyB-bit/Framework-Engine-Quantized.git
cd Framework-Engine-Quantized
./feq/build_android.sh
```
*(NDK cross-compile: `ANDROID_NDK_HOME=/path/to/ndk ./feq/build_android.sh --cross-arm64`.)*

**CMake (any OS — outputs binaries directly into `feq/`):**
```bash
cmake -S feq -B build && cmake --build build --config Release
python3 feq/chat_qwen4.py --weights-dir ./weights
```

> **Note:** `feq/build_and_run.sh`, `build_windows.ps1`, and `build_android.sh` auto-detect your ISA (falling back automatically to `SCALAR-C11` on pre-AVX2 CPUs!), compile `qmxy_qwen4_256` + `qmxy_tune`, install `huggingface_hub` safely (including PEP 668 `--break-system-packages` fallback), run resumable downloads via `feq/download_weights.py`, sweep hardware via `qmxy_tune`, and launch streaming multimodal chat with **live per-turn RAM scaling**.

---

## New: FEQ v2.0 — Bit-Exact Speculative Breakthrough (`+35.8%` Paired Decode, `32/32 EXACT`)

FEQ v2.0 replaces the old `BHDR-8` draft shortlist (`18.75%` recall) with an **eDRAM BPE-Prefix Draft Head (`--draft-vocab 65536`, `98.90%` coverage)**, **pre-append exact-softmax adaptive MTP**, a **zero-cost 3–5-gram drafter**, **64-slot pipelined async I/O + SLRU probation**, and **deterministic fixed-rank `K=1..8` reduction** (fixing the last 1-ULP FP16/scale-order/MoE-completion drift):

| 32-Run Rotated Interleaved (`i5-7267U`, `8 GiB`, `NVQ2F-68`, load `5.2–11.6`) | `v1_old_base` (`bhdr=8`) | `v2_nospec` | **`FEQ v2.0` (`dv65k_t4`)** |
| :--- | ---: | ---: | ---: |
| **Median Decode Speed** | `2.946 tok/s` | `2.420 tok/s` | **`3.978 tok/s`** |
| **Paired Median vs `v1_old_base` / `v2_nospec`** | `1.000×` | `0.905×` (`2/8`) | **`+35.8%` (`6/8`) / `+31.2%` (`8/8`)** |
| **MTP Acceptance / `avg tok/step`** | `49.9%` / `2.42` | — | **`63.4%` (`+13.5pp`) / `2.75`** |
| **Prompt Peaks (`GSM8K_1` / `HumanEval_0`)** | `3.396 / 5.866 t/s` | `1.983 / 4.451 t/s` | **`4.473 / 4.718 t/s`** (`4.70 tok/step`) |
| **Exact SHA-256 Parity vs `nospec`** | `8/8` | `8/8` | **`8/8` (`32/32` overall!)** |

*Honest notes:* `feq/chat_qwen4.py` now defaults to `FEQ v2.0` (`--draft-vocab 65536 --mtp-top-k 4 --adaptive-mtp --ngram-draft`; pass `--no-adaptive` for legacy behavior). On long prompts (`HumanEval_0`), SLRU's `75%` protected cap dipped hit rate (`53.7% → 46.1%`, `0.80–0.93×` vs `v1`), while winning `6/6` on `ARC_C_1`, `GSM8K_1`, and `MMLU_PRO_biology`; `--lru-policy lru` stays available. Full 32-run receipts: [`benchmarks/feq_v2_2026-12-21/REPORT.md`](benchmarks/feq_v2_2026-12-21/REPORT.md).

---

## Measured Proof (Zero Mocks — `Qwen4-35B-A3B` on a `2017 MacBook Pro`)

Tested on **`MacBookPro14,2`** (`i5-7267U` **2C/4T**, **8 GiB LPDDR3**, `64 MB eDRAM`, NVMe SSD, `105.84 GiB` BF16 → `29.61 GiB` core multimodal):

| Metric | Baseline (Run 1) | FEQ Tuned Engine | Gain |
| :--- | ---: | ---: | ---: |
| **Peak Decode Speed** | `0.416 tok/s` (`2,403 ms/tok`) | **`3.968 tok/s`** (`252 ms/tok`, `L2000`) | **`9.54×` faster** |
| **Zero-Swap Decode Peak** | `+1,513 MiB` swap | **`3.778 tok/s`** (`Stage H`) / **`3.792 tok/s`** (`JSON_EXTRACT`) | **0 swap thrash** |
| **Peak Prefill Speed** | `0.31 tok/s` (`62.2 s`) | **`4.36 tok/s`** (`Stage E`) / **`5.48 tok/s`** (`JSON_EXTRACT`) | **`14.1–17.7×` faster** |
| **Vision Steady-State RAM** | — | **`0.0 MiB`** *(27L ViT encodes in `5.41 s`, frees before LLM LRU!)* | **Zero tax** |
| **Disk Footprint** | `105.84 GiB` BF16 | **`29.61 GiB`** core (`44.84 GiB` w/ optional exact `Q4_256`) | **`3.58×` smaller** |
| **Exactness** | Full BF16 | `main-bhdr-k=0` exact verifier · `39.92 dB` Vision SNR | **0 deleted layers** |

> **Raw receipts:** [`benchmarks/`](benchmarks/) (Stage E–H JSONs + full 8-prompt live Gen-AI benchmark: `5/8` auto-PASS in `no-think` mode, `CODE_MERGE` `5/5` unit tests, `JSON_EXTRACT` exact, `CRT_WIDGETS` correct; `MATH_PROFIT` hit `128`-tok cap, `LOGIC_SISTERS` & `COMP_CRATES` missed under `--no-think` — keep `<think>` ON for reasoning!).
> **27L Vision live check:** encoded `14×14` patches (`49` tokens) in `5.41 s`, accurately named all 4 colors (`Red`, `Green`, `Blue`, `White`), read **`"391 OK"`**, and placed `"391"` in blue and `"OK"` in white.

### Real-Weight Codec Tournament (`Qwen4-35B-A3B` BF16 Shards)

| Codec | Block Size / BPW | Real-Weight Result | Verdict |
| :--- | :---: | :--- | :---: |
| **`Q4_0_FWHT`** (`144 B`) | `4.50 bpw` | `20.43 dB` OOS vs `20.15 dB` plain `Q4_0` (`+0.70 dB` L1, `lm_head KL = 0.0030`) | **Winner (dense)** |
| **`Q4_256_FWHT`** (`130 B`) | `4.06 bpw` | LS-fitted single FP16 scale, saves **`~200 MiB`** dense RAM | **Winner (packed dense)** |
| **`RVQ92_sym10`** (`92 B`, `2×32 KiB` L1d cb) | `2.88 bpw` | **`13.721 dB` OOS** (`cos=0.97854`) — beats `Q3_0_FWHT` (`112 B`, `13.258 dB`) by **`+0.463 dB`** in `18%` fewer bytes & `VQ4_256` by **`+3.559 dB`** | **LIVE (`--rvq92`, `16 GiB` tier)** |
| **`FEQ-NVQ2F-68`** (`68 B`, `2 KiB` `16×16×2` cb) | `2.125 bpw` | **`10.698 dB` OOS** `u6` (`cos=0.95648`, `+0.536 dB` vs `VQ4_256`), **`2.86×`** kernel / **`2.0–2.1×`** end-to-end `MOE` (`1.10–1.22×` prefill; `vpshufb`/`vtbl`) | **LIVE (`--nvq2f68`, `7.97 GiB` fast tier)** |
| **`VQ4_256`** (`66 B`, `2 KiB` LUT) | `2.06 bpw` | **`10.162 dB` OOS** (`cos=0.95061`) — crushes `Q2_0_FWHT` (`80 B`, `4.89 dB`) by **`+5.27 dB`** | **LIVE (default `8 GiB` core tier)** |
| **`VQ8_256`** (`34 B`) | `1.06 bpw` | `4.909 dB` OOS (`cos=0.82286`, `anti128` vs `free256` flat within `0.003 dB`) — beats `Q2_0_FWHT` in `2.35×` fewer bytes; needs QAT past Shannon wall | Codec win / PTQ tapped out |
| **`VQ16_256`** (`18 B`) | `0.56 bpw` | `2.37 dB`, `0.284` MoE8 cosine (`>92%` noise/layer) | **Rejected (entropy floor)** |

> **Origin & Lineage (Language U / Glyphs / `ALIEN-CODE`):** FEQ's compact symbol codecs grew out of TheAiCollective.art's **Language U / glyph / `ALIEN-CODE`** research (*pack multi-weight geometry into compact symbols that execute straight in SIMD machine code*):
> - **Live in runtime:** `VQ4_256` (`1 B` = `4` weights → `1 KiB` `u4/u5/u7` `maddubs` table), **`FEQ-NVQ2F-68`** (`16` in-register `16×2D` codebooks per 64w group via `vpshufb`/`vqtbl1q_u8`, **`2.0–2.1×` faster end-to-end `MOE`**, **`1.10–1.22×` faster prefill**; 40-run receipt in [`benchmarks/nvq2f68_2026-12-20/REPORT.md`](benchmarks/nvq2f68_2026-12-20/REPORT.md) — **note honestly:** decode on 8 GiB NVMe streaming stays ~parity `2.651` vs `2.588 t/s` unpaired med / `0.987×` paired med because SSD wait dominates; projected `~5.16 t/s` RAM-resident on 16 GiB+ hosts), and **`RVQ92_sym10`** (`11-bit` antipodal dual-codebook + `peel4` coordinate-descent peeling + joint `2×2` LS, `32 KiB × 2` L1d-resident tables, `1.044 ms/exp` K=1 / `4.269 ms/exp` K=8 1T AVX2 on real `layer_00.rvq92`).
> - **Tournament-proven / not ready for raw PTQ chat:** `VQ8_256` (`4.909 dB` ceiling without QAT distillation).
> - **Rejected honestly:** sub-1-bpw `VQ16_256` (`2.37 dB`), eDRAM `2× RVQ16` pointer gathers, and symbolic prompt/token compression (prompts stay on exact BPE + `main-bhdr-k=0` verifier).

### Honest What-Didn't-Work Log

| Idea Tested | Outcome | Why |
| :--- | :---: | :--- |
| `VQ16_256` (`0.56 bpw`) | Rejected | Hard entropy floor (`2.37 dB`, `0.284` cos). |
| eDRAM `2× RVQ16` pattern tables | Rejected | Random `15–134 ns` gathers kill decode (`~3.5 s/tok`). |
| `--main-bhdr-k 8 / 16` (approx verifier) | Rejected | Rare-token greedy drift; default stays `0` (exact!). |
| `--prefetch-k 4 / 8` | Rejected | `mean(xh)` router predictor hit only `35–51%`, added thrash. |
| `--strict-hot` / `top_k < 8` | Rejected | Visibly degraded reasoning accuracy. |
| Intel Iris Plus 650 OpenCL / Metal decode | Rejected | Slower than `AVX2` (`autotune.py` disables automatically). |
| `2 MiB` superpages on `8 GiB` macOS | Rejected | `ENOMEM` under fragmentation; contiguous `4 KiB` wins. |
| `--cold-skip` (drop cold experts) | Rejected | Degraded `GSM8K_1` accuracy — removed to stay lossless. |
| Static hot-expert pinning (`top-320`) | Rejected | Only `19.88%` held-out coverage; no reproducible A/B win. |
| `m-norm` prefetch on MTP `K>1` / CPU load | Rejected | Serialized wait on MTP (`+90%` LRU wait); `-10%` under load. |

---

## Honest Hardware Verification Matrix

| Target | Build Status | Live Hardware Status |
| :--- | :---: | :--- |
| `x86_64` `AVX2+FMA+F16C` (macOS) | Clean (`-std=c11`, `0` warnings) | **Verified live**: `VQ4_256` (`40L` + `MTP K=4` `100%` accept `2/2`, `2.962 tok/s` post-refactor, `3.968 tok/s` peak, `27L` Vision) + **`RVQ92_sym10`** real `layer_00.rvq92` (`1.044 ms/exp` K=1, `4.269 ms/exp` K=8 1T, `10.5×` vs scalar; `40L` smoke test pending full `10.78 GiB` transfer) |
| `SCALAR-C11` (`SCALAR=1` / auto non-AVX2) | Clean (`-std=c11`, `0` warnings) | **Verified live** parity vs `AVX2` (`<= 1e-5` on `Q4_256`, `VQ4_256`, and real `layer_00.rvq92`) |
| macOS `Metal` (`qmxy_metal.m` + `i8`) | Clean (`0` warnings) | **Verified live** on Intel Iris Plus 650 (`0..3.10e-6` across `C=256/2048/8192, K=1/4/8`, 40L `--gpu force`) |
| NVIDIA `CUDA` (`qmxy_gpu_cuda.cu` warp32 + `__dp4a`) | Clean (`nvcc -O3` + `-rpath`) | **Verified live** on Kaggle **Tesla T4** (`14.9 GiB`): **`FP32` `0.0882 ms` (`48.3 GB/s`, `7.85×` vs naive v2, `max_err=1.79e-6`)**, **`16384×2048` `51.8 GB/s`**, **`I8 K=4 __dp4a` `0.277 ms` incl. H2D+D2H (`2.38e-7`)**, `VQ4` `2.62e-6` (`CUDA_V3_VERIFY_PASS`) |
| `ARM64` `NEON` + `Accelerate`/AMX + `Metal` | Clean cross-compile (`Mach-O arm64`) | Not yet tested on physical M-series Mac |
| **Windows 10/11** (`build_windows.ps1` / `CMakeLists.txt`) | Source-complete (`_WIN32` native Win32) | Not yet compiled/run on physical Windows PC |
| **Android / Termux / NDK** (`build_android.sh`) | Source-complete (`ARM64 NEON`, LMK-aware) | Not yet compiled/run on physical Android device |
| AMD `ROCm/HIP` (`-DQMXY_USE_HIP`) | Source ready (`wave64`-safe 32-lane shuffles) | Not yet tested on physical AMD GPU |

---

## Repository Structure

```text
Framework-Engine-Quantized/
├── assets/theaicollective_logo.jpg   # Official TheAiCollective.art emblem
├── docs/SPEC.md                      # Exact binary specs (FWHT-256, Q4_256, VQ4_256, Q8_row, INT16 SSM, .q4img)
├── feq/                              # Reusable C11 engine, SIMD, Metal/CUDA/HIP, autotune, chat, launchers
│   ├── qmxy_platform.h               # Cross-platform OS layer (macOS/Linux/Android/BSD/Windows)
│   ├── qmxy_f16_compat.h             # Portable IEEE-754 F16 <-> F32 + pause intrinsic
│   ├── qmxy_kernels.{h,c}            # AVX2+FMA+F16C kernels + lazy 32-thread pool + LRU I/O
│   ├── qmxy_kernels_portable.c       # ARM64 NEON + Apple Accelerate/AMX + SCALAR-C11 fallback
│   ├── qmxy_ops.{h,c}                # RMSNorm, RoPE, M-RoPE, INT16 DeltaNet, SwiGLU
│   ├── qmxy_vision.{h,c}             # Lazy 27L ViT encoder (frees all RAM after encode)
│   ├── qmxy_gpu*.{h,c,m,cu}          # Metal + single-source warp32 CUDA/ROCm-HIP + stub
│   ├── qmxy_qwen4_256.c              # Reference 40L multimodal + MTP graph runner
│   ├── qmxy_tune.c / autotune.py     # Cached startup microbenchmark sweep + live per-turn RAM scaling
│   ├── Makefile / CMakeLists.txt     # Auto-ISA (AVX2/NEON/SCALAR) + rpath + auto-GPU builds
│   ├── build_and_run.sh / build_windows.ps1 / build_android.sh / download_weights.py
│   ├── chat_qwen4.py / qwen4_bpe.py / prep_image_patches.py
│   ├── codebooks/rvq92_cb{1,2}_sym10_1024x8_f32.bin # L1d-resident dual antipodal codebooks (32 KiB x 2)
│   ├── codebooks/nvq2f68_cb_16x16x2_f32.bin         # 16x16x2 in-register vpshufb codebook (2 KiB)
│   └── vq4_lut_128x4_f32.bin         # Reference 128x4 antipodal codebook (SHA-256 in docs/SPEC.md)
├── tools/
│   ├── feq_quantize.py               # Generic ANY-model encoder/decoder + zero-dep --selftest
│   ├── feq_repack_q4_256.c           # Fast C/AVX2 Q4_0_FWHT (144 B) -> Q4_256_FWHT (130 B) repacker
│   ├── export_nvq2f68.c              # AVX2 16x16x2 trainer + 40L FEQ-NVQ2F-68 encoder (10.70 dB OOS)
│   ├── export_rvq92_sym10.py         # Dual-GPU FP16-TC RVQ92_sym10 40L exporter (13.72 dB OOS)
│   ├── export_vision_q8row.py        # HTTP Range-streaming ViT BF16 -> Q8_row exporter
│   ├── QWEN4_EXPORT_PROVENANCE.md    # Exact export recipes & checksums for Qwen4-35B-A3B
│   └── README.md                     # Porting guide for new LLM / MoE / VLM architectures
└── benchmarks/                       # Sanitized Stage E-H JSONs + NVQ2F-68 40-run + RVQ92/VQ8 OOS + live Gen-AI bench
```

---

## Contributing & License

- **Maintained by:** **TheAiCollective.art** ([`github.com/DannyB-bit`](https://github.com/DannyB-bit))
- **Pre-packaged reference weights:** [`TheAiCollectiveART/Qwen4-35b-a3b-Anywhere`](https://huggingface.co/TheAiCollectiveART/Qwen4-35b-a3b-Anywhere)
- **License:** Apache License 2.0 — see [`LICENSE`](LICENSE). (Reference base model `Qwen/Qwen4-35B-A3B` © Qwen Team / Alibaba Cloud, Apache-2.0.)
- PRs adding **Windows/Android/Apple Silicon/ROCm live receipts**, new model graph runners (`Llama`, `Mixtral`, `DeepSeek`, `Gemma`), or faster `CUDA`/`HIP` kernels are warmly welcome!
