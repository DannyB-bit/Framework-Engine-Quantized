# Weight Export Provenance & Reproduction

Every weight file in **Qwen4-35b-a3b-Anywhere** is converted directly from the authentic, unmodified **`Qwen/Qwen4-35B-A3B`** (`56.823B` parameters, Apache-2.0, `105.84 GiB` BF16) — **zero synthetic weights, zero deleted layers, zero pruned experts**.

## Export Pipeline Summary

| Pack | Source Tool / Kaggle Kernel | Output Size | Contents |
| :--- | :--- | ---: | :--- |
| `weights/kernel_a/` | `devs01/qwen4-35b-qmxy-q4-fwht-full40l` (GPU, `550.4 s`) | `0.581 GiB` (core used) | `embed_q8_rows.bin`, `embed_q8_scales.bin`, `exact_routers_norms.bin`, `config.json`, `manifest.json` |
| `weights/engram_a/` | `devs01/qwen4-35b-engram-q8-part-a` (CPU, `183.4 s`) | `9.081 GiB` | Layer-1 PLE/Engram `Q8_0` shards `0..59` |
| `weights/engram_b/` | `devs01/qwen4-35b-engram-q8-part-b` (CPU, `240.1 s`) | `10.292 GiB` | Layer-1 PLE/Engram `Q8_0` shards `60..127` (`128/128` verified union) |
| `weights/vq4_experts/` | `devs01/qwen4-35b-experts-vq4-256-full40l` (GPU, `626.1 s`) | `7.734 GiB` | `40 × 256 = 10,240` contiguous `layer_XX.vq4` (`811,008 B` = `198 × 4096 B` single-`pread` pairs) + `vq4_lut_128x4_f32.bin` |
| `weights/mtp_bhdr/` | `devs01/qwen4-35b-mtp-bhdr256-cpu` (CPU, `111.75 s`) | `0.003 GiB` (core used) | `mtp_exact.bin`, `bhdr_centroids_f16.bin`, `bhdr_order_i32.bin`, `bhdr_ranges_i32.bin`, `manifest.json` |
| `weights/q4_256/` (core) | [`repack_qwen4_q4_256.c`](repack_qwen4_q4_256.c) (local AVX2) | `1.475 GiB` | `dense_q4_256.bin`, `mtp_dense_q4_256.bin`, `mtp_exp_gu_q4_256.bin`, `mtp_exp_dn_q4_256.bin` + manifests |
| `weights/q4_256/experts/` (optional) | [`repack_qwen4_q4_256.c`](repack_qwen4_q4_256.c) (local AVX2) | `15.234 GiB` | All `10,240` exact `Q4_256` experts for `--exact-q4` mode |
| `weights/vision/` | [`export_vision_q8row.py`](export_vision_q8row.py) / `devs01/qwen4-35b-vision-q8row-cpu` (`101.4 s`) | `0.430 GiB` | All `333/333` authentic `model.visual.*` tensors (`Q8_row` linear + exact `FP32` `patch_embed`, `pos_embed`, norms, biases; `39.92 dB` SNR vs BF16) + `golden_image.png` |

## Integrity Checksum

- **`vq4_lut_128x4_f32.bin` SHA-256:**
  `50080d3739d8a8f81a97424d568aa8e2b4d2f16a204c8e8597e3fbfa96e0642a`

## Rebuilding `q4_256` or `vision` From Scratch

```bash
# Vision tower (streams only model.visual.* BF16 tensors via HTTP Range reads — ~100s on cloud CPU)
python3 exporters/export_vision_q8row.py

# Repack Q4_0_FWHT blocks (144 B, 8 scales/256w) -> Q4_256_FWHT (130 B, 1 LS-fitted FP16 scale/256w)
clang -O3 -march=native -mavx2 -mfma -mf16c -pthread exporters/repack_qwen4_q4_256.c -lm -o repack_qwen4_q4_256
```

## Notes on Vision Alignment

- `export_vision_q8row.py` checks all `333/333` `model.visual.*` tensors and packs `Q8_row` linear layers plus exact `FP32` embeddings, biases, and norms (`440.76 MiB`, `39.92 dB` SNR vs BF16).
- In `engine/qmxy_vision.c`, bilinear `pos_embed` interpolation uses `align_corners=True`, axial 2D RoPE uses `default_theta=10000.0`, and LLM M-RoPE splits match `[11, 11, 10]` per `Qwen4-35B-A3B`'s official reference implementation.
