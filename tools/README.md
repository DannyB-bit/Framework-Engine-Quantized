# FEQ Generic Quantization & Porting Tools

This folder turns **any** open-weight model into the **FEQ (Framework, Engine & Quantized Packaging)** format.

## Files

| Tool | Works On | Purpose |
| :--- | :--- | :--- |
| [`feq_quantize.py`](feq_quantize.py) | **Any model** (zero-dep pure Python self-test + `numpy`/`safetensors` CLI) | Encodes & decodes `FWHT-256`, **`Q4_256_FWHT`** (`130 B/256w`, LS-fitted FP16 scale), **`VQ4_256`** (`66 B/256w` + `128×4` LUT), and **`Q8_row`**, printing exact **SNR (dB)**, **cosine similarity**, and **max abs error**. |
| [`export_rvq92_sym10.py`](export_rvq92_sym10.py) | Any MoE (`2× GPU` FP16 Tensor Cores) | Exports **`RVQ92_sym10`** (`92 B/256w`, `2.875 bpw`, `13.721 dB` OOS on `Qwen4-35B-A3B`) using dual `32 KiB` L1d-resident antipodal `1024×8D` codebooks (`feq/codebooks/`), `peel4`, and joint `2×2` LS. |
| [`export_nvq2f68.c`](export_nvq2f68.c) | Any MoE (`Q4_256_FWHT` → `NVQ2F-68`, pure C/AVX2 CPU) | Trains the `16×16×2` 2D multi-codebook (`feq/codebooks/nvq2f68_cb_16x16x2_f32.bin`, `2 KiB`) and encodes **`FEQ-NVQ2F-68`** (`68 B/256w`, `2.125 bpw`, `10.698 dB` OOS `u6`, `vpshufb` in-register decode, `4 KiB`-aligned `layer_XX.nvq2f68`). |
| [`feq_repack_q4_256.c`](feq_repack_q4_256.c) | Any `Q4_0_FWHT` pack | High-speed AVX2/C repacker converting `144 B/256w` (`8` scales) → **`130 B/256w`** (`1` LS-fitted FP16 scale, saves `~200 MiB` on dense backbones). |
| [`export_vision_q8row.py`](export_vision_q8row.py) | ViT / multimodal towers (HTTP Range streaming) | Streams only `model.visual.*` BF16 tensors from Hugging Face without downloading the full checkpoint and emits a `Q8_row` vision pack (`39.92 dB` SNR on `Qwen4-35B-A3B`). |
| [`QWEN4_EXPORT_PROVENANCE.md`](QWEN4_EXPORT_PROVENANCE.md) | Reference model | Full Kaggle export recipes and SHA-256 checksums for the `Qwen4-35B-A3B` reference build. |

---

## Quick Test (`feq_quantize.py`, Zero Dependencies)

```bash
python3 tools/feq_quantize.py --selftest --lut feq/vq4_lut_128x4_f32.bin
```

## Quantizing Any `.safetensors` Tensor (Requires `numpy` + `safetensors`)

```bash
pip install numpy safetensors

# Dense / attention / lm_head layer -> Q4_256_FWHT (130 B / 256w)
python3 tools/feq_quantize.py encode-tensor \
  --input model-00001.safetensors \
  --tensor model.layers.0.self_attn.q_proj.weight \
  --format q4_256 \
  --out q_proj.q4_256

# Sparse MoE expert -> VQ4_256 (66 B / 256w) using reference antipodal codebook
python3 tools/feq_quantize.py encode-tensor \
  --input model-00005.safetensors \
  --tensor model.layers.0.mlp.experts.0.gate_proj.weight \
  --format vq4_256 \
  --lut feq/vq4_lut_128x4_f32.bin \
  --out exp0_gate.vq4

# Vision / embedding layer -> Q8_row
python3 tools/feq_quantize.py encode-tensor \
  --input model-00001.safetensors \
  --tensor model.embed_tokens.weight \
  --format q8_row \
  --out embed.q8row
```

---

## Adapting the FEQ C11 Engine (`feq/`) to a New Model Architecture

1. **Reuse directly (zero changes):**
   - `feq/qmxy_platform.h` (macOS/Linux/Android/BSD/Windows OS abstraction + concurrent positional reads + Win32 sync)
   - `feq/qmxy_f16_compat.h` (IEEE-754 F16↔F32 + `QMXY_PAUSE()`)
   - `feq/qmxy_kernels.h`, `feq/qmxy_kernels.c`, `feq/qmxy_kernels_portable.c` (`AVX2+FMA+F16C`, `ARM64 NEON` + `Accelerate`/AMX, `SCALAR-C11`, `FWHT-256`, `Q4_256`, `VQ4_256 u4/u5/u7`, `Q8_row`, `INT16` DeltaNet, lazy 32-thread pool)
   - `feq/qmxy_gpu.h`, `feq/qmxy_gpu_compat.h`, `feq/qmxy_metal.m`, `feq/qmxy_gpu_cuda.cu`, `feq/qmxy_gpu_stub.c` (runtime-compiled Metal + warp32 coalesced CUDA/ROCm-HIP with `__dp4a`)
   - `feq/autotune.py` + `feq/qmxy_tune.c` (hardware probing, cached startup sweep, live per-turn RAM scaling)
2. **Swap only the graph runner (`feq/qmxy_qwen4_256.c` → `your_model.c`):**
   - Point tensor dimensions (`HIDDEN`, `N_LAYERS`, `VOCAB`, `N_EXPERTS`, `TOP_K`) and tensor name lookups to your model's `config.json` / manifest.
   - Route **dense layers** through `q4_256_batch_dispatch` (automatically accelerates via Metal/CUDA/HIP when faster than CPU).
   - Pack **MoE experts** into `4,096`-byte-aligned `layer_XX.vq4` pairs and plug them into `qmxy_lru_*` for single-`pread()` cold misses + RAM-pinned zero-NVMe mode on roomy machines.
   - Keep **vision towers** lazy (`qmxy_vision.c` pattern): load → encode → `free()` before allocating the LLM expert LRU.
   - Keep the **verifier exact** (`main-bhdr-k=0`) if attaching a draft/MTP head.
