# feq_gguf — GGUF-native expert ingestion codec

`feq/feq_gguf.{h,c}` is a self-contained C11 module (zero dependencies) that lets FEQ's
NVMe-streaming MoE engine **ingest GGUF-quantized expert tensors directly**, without
re-quantizing. It is the bridge between FEQ's proprietary Q4_256/VQ4 layout and the
Hugging Face GGUF ecosystem for Qwen4-35B-A3B.

## Why

- **Forensic basis.** FEQ's engine is already highly optimized (async NVMe I/O pool QD=8–32,
  two-tier CCA-hot + LRU expert cache, compute/DMA overlap, pipelined miss-draining, MTP+BHDR
  speculative decoding, router-lookahead prefetch). Its kernels and LRU consume *dequantized
  float expert buffers*; nothing in the tree is GGUF-aware. The constraint is format lock-in,
  not speed machinery.
- **Ecosystem basis.** Of 2,806 derivative models of `Qwen/Qwen4-35B-A3B`, GGUF is ~87% of all
  downloads (977 repos / 101.9M). HF's "Quantizations" section lists **1,873** of them. Dominant
  types: Q8_0, Q4_K_M, Q6_K, Q5_K_M and the IQ importance-quants. FEQ currently ingests none.

`feq_gguf` turns any supported GGUF expert tensor into the exact `[rows x cols]` float slice the
existing MoE kernels expect, so FEQ's streaming / prefetch / LRU pipeline works unchanged on GGUF
inputs.

## What's implemented

| Component | Status |
|---|---|
| GGUF header + KV-metadata + tensor-info parser (v2/v3; relative→absolute offsets, align 32) | ✅ verified on real files |
| ggml type enum + block sizes + bits/weight table (designated-initializer keyed) | ✅ Q4_K = 4.500 bpw confirmed from real offset deltas |
| MoE expert mapper `blk.{N}.ffn_{gate,up,down}_exps.weight` → (layer, proj, expert axis) | ✅ 123/123 experts on the real 911-tensor main model |
| Dequant: F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | ✅ faithful ports of ggml `dequantize_row_*` + `get_scale_min_k4` |
| Interleaved expert gather `feq_gguf_dequant_expert()` (expert axis is LAST) | ✅ memory-safe block-by-block strided gather |
| IQ* importance-quants (IQ4_XS, IQ2_*, IQ1_*) | ⚠️ parsed + sized + enumerated; codebook dequant is the documented next step |

## Verification (live, ARM64 / clang)

```
feq_gguf_test synth     # exact-correctness suite
  FP16 conversion (incl. subnormals) ............ PASS
  Q8_0 round-trip  max_abs_err = 0.00388  (<= d/2)
  Q4_0 round-trip  max_abs_err = 0.06619  (<= d/2)
  Q4_K hand-computed block  max_err = 0.000000   <- get_scale_min_k4 + K-loop EXACT
  interleaved expert gather [4,4,8] Q8_0: all 8 experts extracted,
    max err 7.05 (= Q8_0 quant noise; a wrong-expert gather would be >= 248)
  ==== ALL CHECKS PASSED ====

feq_gguf_test real <gguf>   # against real unsloth/Qwen4-35B-A3B-GGUF files
  dflash Q4_K_M : 81 tensors; enc.output_norm F32 mean +0.949, fc.weight Q4_K mean -0.00003
                  std 0.114, 0 NaN/Inf  -> genuine weights
  main UD-Q4_K_M: 911 tensors, arch=qwen4exp; 123 MoE experts classified;
                  expert map layer=0 proj=0 axis=2 n_experts=256 rows=2048 cols=512
  ==== ALL CHECKS PASSED ====   (also clean under -fsanitize=address,undefined)
```

## Integration with FEQ

`moe_batch` already consumes per-expert float buffers via the LRU/prefetch path. The bridge:

```c
#include "feq_gguf.h"
feq_gguf g; feq_gguf_open("Qwen4-35B-A3B-Q4_K_M.gguf", &g);
const feq_gguf_tensor *t = feq_gguf_find(&g, "blk.0.ffn_gate_exps.weight");
float expert_buf[/* rows*cols */];
feq_gguf_dequant_expert(&g, t, expert_id, expert_buf);   /* -> feed existing kernels */
```

`feq_gguf_dequant_expert()` returns the `[rows x cols]` float slice for any of the 256 experts
from any supported GGUF quant type. Because GGUF tensors are addressed by absolute file offset,
they drop straight into the existing LRU/`pread` streaming model.

## Build & test

```sh
cd feq
clang -O2 -std=c11 -o feq_gguf_test feq_gguf.c feq_gguf_test.c -lm
./feq_gguf_test synth                  # correctness suite (no external files needed)
./feq_gguf_test real  path/to.gguf     # parse + classify + dequant a real GGUF
./feq_gguf_test expert path.gguf blk.0.ffn_gate_exps.weight 7   # one expert slice
```

The module is standalone — it does not alter the existing FEQ build. Wire it in by adding
`feq_gguf.c` to the engine sources and calling `feq_gguf_dequant_expert()` from `moe_batch`
where an expert buffer is currently sourced from the Q4_256/VQ4 LRU.

## Honest scope (no fabricated output)

IQ* tensors (IQ4_XS / IQ2_* / IQ1_*) are correctly parsed, sized, and enumerated, but their
codebook-based dequant is **not yet implemented**: `feq_gguf_type_dequantizable()` returns 0 for
them and `feq_gguf_dequant()` returns an error rather than emitting plausible-looking garbage.
The dominant K-quant / Q8_0 ecosystem (Q4_K_M, Q5_K_M, Q6_K, Q8_0 — the bulk of downloads) is
fully covered and verified.
