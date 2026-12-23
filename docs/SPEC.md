# FEQ Binary Format & Runtime Specification (v3.0)

This specification defines the exact on-disk byte layouts for **FEQ (Framework, Engine & Quantized Packaging)** so anyone can write exporters or runtime kernels for **any** dense LLM, sparse MoE, hybrid SSM/DeltaNet, or Vision-Language model in any language.

All multi-byte integers and IEEE-754 floats are **little-endian**. Matrix dimensions use row-major order `(out_rows, cols)`, where `cols` is a multiple of `256` for `Q4_256_FWHT` and `VQ4_256`.

---

## 1. Orthogonal Pre-Rotation: `FWHT-256`

Before quantizing weights (or activations) into `Q4_256_FWHT`, apply the normalized 256-point Fast Walsh–Hadamard Transform independently to each contiguous 256-element block:

```text
for step = 1, 2, 4, 8, 16, 32, 64, 128:
    for each pair (a, b) at stride step:
        x[a], x[b] = x[a] + x[b], x[a] - x[b]
x *= 1.0 / 16.0   // 1 / sqrt(256)
```

Because `FWHT-256` is **symmetric and self-inverse orthogonal** ($H^T H = I$), rotating both $W$ (offline) and $x$ (online in `< 0.5 µs`) preserves every inner product $(Hx)^T (HW) = x^T W$ while spreading outlier channels uniformly across all 256 lanes. On real `Qwen4-35B-A3B` weights, `FWHT-256` lifted `Q4_0` from `20.15 → 20.43 dB` OOS avg (`+0.70 dB` on Layer 1).

---

## 2. `Q4_256_FWHT` (`130 bytes / 256 weights`, `4.0625 bpw`)

Used for **dense backbones, routers' companion dense projections, shared experts, `lm_head`, MTP heads**, and optional **exact MoE experts**.

Each row of `cols` weights consists of `n_blk = cols / 256` blocks back-to-back (`row_bytes = n_blk * 130`).

| Offset | Size | Type | Meaning |
| ---: | ---: | :--- | :--- |
| `0..127` | `128 B` | `uint8[8][16]` | 8 groups of 16 packed bytes (32 weights/group). For group `g` (`0..7`) and lane `j` (`0..15`): **low nibble** `(b & 0x0F) - 8` is weight `g*32 + j`; **high nibble** `(b >> 4) - 8` is weight `g*32 + 16 + j`. Unsigned stored range `0..15` represents signed `q ∈ [-8, +7]`. |
| `128..129` | `2 B` | `fp16` | One **least-squares-fitted** block scale $s$: initialize $s_0 = \max|w| / 7$, then 2 iterations of $q = \text{clip}(\text{round}(w/s), -8, 7)$, $s = \frac{\sum w \cdot q}{\sum q^2}$. |

**Fast `int8` Dot Product (`maddubs` / `__dp4a` / Metal `i8`):**
Quantize the `FWHT-256`-rotated activation block to `int8 x_q[256]` with scale `x_sc = max|x|/127` and precomputed sum `x_sum = Σ x_q[i]`:

$$\langle w, x \rangle \approx s \cdot x_{\text{sc}} \cdot \left(\sum_{i=0}^{255} u_i x_{q,i} - 8 \cdot x_{\text{sum}}\right), \quad u_i \in [0, 15].$$

Subtracting `8 * x_sum` once per 256-weight block replaces signed-signed multiplies with unsigned×signed hardware dot products (`_mm256_maddubs_epi16`, CUDA `__dp4a`, ARM64 `vmlal_s8`).

---

## 3. `VQ4_256` (`66 bytes / 256 weights`, `2.0625 bpw`)

Used for **cold/streaming or RAM-pinned sparse MoE experts**. On real `Qwen4-35B-A3B` weights, `VQ4_256` beat `Q2_0_FWHT` (`80 B`, `2.50 bpw`) by **`+5.27 dB`** (`10.16` vs `4.89 dB`) in `17.5%` fewer bytes.

Each 256-weight block holds `64` 4D antipodal codebook indices plus one `fp16` block scale:

| Offset | Size | Type | Meaning |
| ---: | ---: | :--- | :--- |
| `0..63` | `64 B` | `uint8[64]` | Each byte `c` encodes 4 consecutive weights: bit `7` is sign (`1 → -1`, `0 → +1`), bits `0..6` index a `128 × 4` `float32` codebook (`lut[c & 0x7F]`). |
| `64..65` | `2 B` | `fp16` | Least-squares-fitted block scale $s$. |

- **Reference codebook:** `feq/vq4_lut_128x4_f32.bin` (`2,048 B`, `float32[128][4]`, SHA-256: `50080d3739d8a8f81a97424d568aa8e2b4d2f16a204c8e8597e3fbfa96e0642a`).
- **Integer-table `maddubs` tiers (`u4`, `u5`, `u7`):** At load time, each signed 4D LUT vector is quantized to unsigned bytes inside a `1 KiB` (`256 × uint32`) table (so `int16` lanes never overflow):
  - `u7` (`36.8–37.0 dB` vs FP32 LUT — sharpest, best when pinned in RAM)
  - `u5` (`24.8–25.2 dB` — balanced default on tight 8 GiB laptops)
  - `u4` (`18.7–19.0 dB` — fastest unpack on memory-bound hosts)

### Contiguous Single-`pread()` Expert File Layout (`layer_XX.vq4`)

To turn every cold MoE expert miss into **1 single DMA/NVMe read** instead of 2–3 separate seeks, FEQ packs each expert's `gate_up` and `down` matrices back-to-back and pads each pair to a `4,096`-byte page boundary:

- Example (`Qwen4-35B-A3B`, `H=2048`, `I=512`):
  - `gate_up = 1024 × 2048` → `8,192` blocks × `66 B` = **`540,672 B`** (`132 × 4,096 B` exact)
  - `down    = 2048 × 512`  → `4,096` blocks × `66 B` = **`270,336 B`** (`66 × 4,096 B` exact)
  - `pair_bytes = 540,672 + 270,336 = 811,008 B` (`198 × 4,096 B` exact) × `256` experts = **`207,618,048 B`** per `layer_XX.vq4` (`40` layers = **`7.734 GiB`**)
- General rule: `pair_bytes = ceil((gu_bytes + dn_bytes) / 4096) * 4096`; `offset(expert e) = e * pair_bytes`.

---

## 3b. `RVQ92_sym10` (`92 bytes / 256 weights`, `2.875 bpw`) — Middle Tier

2-stage residual vector quantization with **antipodal dual `1024 × 8D` codebooks** (`cb1` coarse + `cb2` residual, each `32 KiB` = L1d-cache resident), norm²-weighted k-means, coordinate-descent **`peel4`**, and joint closed-form `2×2` least-squares `(s1, s2)`. On strict held-out `Qwen4-35B-A3B` experts (`40` experts × `5` layers `L01/L10/L20/L30/L39`): **`13.721 dB` OOS** (`cos = 0.97854`), beating `Q3_0_FWHT` (`112 B`, `13.258 dB`) by **`+0.463 dB`** in `18%` fewer bytes and `VQ4_256` (`66 B`, `10.162 dB`) by **`+3.559 dB`**.

| Offset | Size | Type | Meaning |
| ---: | ---: | :--- | :--- |
| `0..1` | `2 B` | `fp16` | Stage-1 scale $s_1$ (joint `2×2` LS-fitted). |
| `2..3` | `2 B` | `fp16` | Stage-2 residual scale $s_2$ (joint `2×2` LS-fitted). |
| `4..47` | `44 B` | `uint8[4][11]` | `32` packed `11`-bit indices (4 groups of 8 indices in 11 bytes, LSB-first). Each code `c`: bit `10` is sign (`1 → -1`, `0 → +1`), bits `0..9` index `cb1[c & 0x3FF]` (`1024 × 8` `float32`). |
| `48..91` | `44 B` | `uint8[4][11]` | Same `32 × 11`-bit packing indexing residual codebook `cb2[c & 0x3FF]`. |

- **Reference codebooks (`feq/codebooks/`):**
  - `rvq92_cb1_sym10_1024x8_f32.bin` (`32,768 B`, SHA-256: `e2bd6b5a7c5481aff73b2678463f1a0ce4081473ac9318931463b15b3c69d60d`)
  - `rvq92_cb2_sym10_1024x8_f32.bin` (`32,768 B`, SHA-256: `60343f80e3b2a8e6bd066ec727d45322d2fa45a0b9f90de9590bb0b685bb8cd0`)
- **Contiguous single-`pread()` expert layout (`layer_XX.rvq92`):**
  - `gate_up = 8,192 × 92 = 753,664 B` (`184 × 4,096 B` exact)
  - `down    = 4,096 × 92 = 376,832 B` (`92 × 4,096 B` exact)
  - `pair    = 1,130,496 B` (`276 × 4,096 B` exact) × `256` experts = `289,406,976 B` per file (`40` layers = **`10.781 GiB`**)

---

## 3c. `FEQ-NVQ2F-68` (`68 bytes / 256 weights`, `2.125 bpw`) — In-Register `vpshufb`/`vtbl` Tier

Replaces `VQ4_256`'s scalar L1d table loads (`g_vq4_u32[p[0..7]]`, `~2.05 GB/s` 1T on AVX2) with **16 specialized 2D 16-entry codebooks** selected per 64-weight group in `FWHT-256` space. Every 16-entry codebook fits directly in one `xmm` register (`vpshufb` on x86 AVX2 / `vqtbl1q_u8` on ARM64 NEON), eliminating per-weight memory lookups and activation reordering completely.

On strict held-out `Qwen4-35B-A3B` experts (`L01/L10/L20/L30/L39`, train `0..15`, OOS `16..23`): **`10.725 dB` FP32 cb / `10.718 dB` `u7` / `10.698 dB` `u6` (`cos = 0.95648`)** — beating `VQ4_256` (`10.162 dB`, `cos = 0.95061`) by **`+0.536 dB`** at **`2.86×` faster** 1T GU compute (`6.13` vs `2.05 GB/s` on `i5-7267U`) in only `+3.0%` bytes.

| Offset | Size | Type | Meaning |
| ---: | ---: | :--- | :--- |
| `0..1` | `2 B` | `fp16` | Least-squares-fitted block scale $s_0$. |
| `2..3` | `2 B` | `uint16` | `cbm`: 4 packed 4-bit codebook IDs (`(cbm >> (4*g)) & 0xF` selects codebook `c ∈ [0..15]` for 64-weight group `g ∈ {0,1,2,3}`). |
| `4..67` | `64 B` | `uint8[4][16]` | Per 64-weight group `g`, 16 packed bytes `cd[0..15]`. For lane `j ∈ [0..15]`: low nibble `cd[j] & 0xF` encodes `(w[g*64+j], w[g*64+32+j])`; high nibble `cd[j] >> 4` encodes `(w[g*64+16+j], w[g*64+48+j])`. Matches contiguous `x_q[g*64..g*64+63]` directly with zero activation shuffling. |

- **Integer `maddubs` quantization (`u6`, `bias = 32`):** Each codebook component is quantized once at load time into `[0..63]`. Worst-case pair-sum inside `int16`: `2 × (2 × 63 × 127) = 32,004 ≤ 32,767` (zero overflow). Subtract `(xsum_256 << 5)` once per 256-weight block.
- **Reference codebook:** `feq/codebooks/nvq2f68_cb_16x16x2_f32.bin` (`2,048 B`, `float32[16][16][2]`, SHA-256: `88eb12f2707009daab4270e70e05348eef48a87e77ce9e8c3570b937abd0ff7f`).
- **Contiguous single-`pread()` expert layout (`layer_XX.nvq2f68`):**
  - `gate_up = 8,192 × 68 = 557,056 B` (`136 × 4,096 B` exact)
  - `down    = 4,096 × 68 = 278,528 B` (`68 × 4,096 B` exact)
  - `pair    = 835,584 B` (`204 × 4,096 B` exact) × `256` experts = `213,909,504 B` per file (`40` layers = **`7.969 GiB`**)

---

## 4. `Q8_row` (Embeddings & Lazy Vision Tower)

Used where quantization noise hurts small vocab/patch manifolds (e.g., ViT linear layers, token embeddings):

- **Payload:** `int8[out_rows, cols]` (signed symmetric per-row quantization, `q ∈ [-127, 127]`).
- **Scales:** `float32[out_rows]` (`row_scale = max(|row|) / 127.0`).
- **Norms, biases, `patch_embed`, `pos_embed`:** stored as exact `float32`.

---

## 5. `INT16` Recurrent SSM / DeltaNet State

For linear-attention / DeltaNet layers storing a per-head state matrix $S_h \in \mathbb{R}^{d \times d}$ (e.g. `32 × 128 × 128`), FEQ stores:

- `int16 data[heads][d][d]`
- `float32 head_sc[heads]` (updated dynamically per head each step)

This cuts `30L` DeltaNet state in half (`60 MiB → 30 MiB`), allowing hot recurrent state + routers to stay resident inside small on-package caches (such as Intel Iris Plus `64 MB eDRAM` L4 victim cache or desktop L3 cache).

---

## 6. `.q4img` Multimodal Image Patch Format

Produced identically on macOS (`sips`, zero deps) and Linux/Windows (`Pillow`) by `feq/prep_image_patches.py`:

| Offset | Size | Type | Meaning |
| ---: | ---: | :--- | :--- |
| `0..15` | `16 B` | `uint32[4]` | `(grid_h, grid_w, 0, 0)` where `grid_h`, `grid_w` are even patch counts (`patch=16`, merged `2×2`). |
| `16..` | `grid_h * grid_w * 1536 * 4 B` | `float32` | Normalized patches shaped `[grid_h * grid_w, 3 * 2 * 16 * 16]` ready for the lazy `Q8_row` ViT. |

---

## 7. Speculative Verification Contract (`main-bhdr-k=0`)

FEQ enforces a hard separation between **drafting** and **verification**:
- Draft models / native MTP heads may use fast approximate shortlist search (`BHDR-256`, `d_bhdr=8`) or the FEQ v2.0 eDRAM BPE-prefix draft head (`--draft-vocab 65536`, `--bhdr-k 0`).
- The **verifier** MUST score the **exact full vocabulary** (`main-bhdr-k=0`) so greedy decoding never drifts on rare tokens.

---

## 8. FEQ v2.0 Runtime & Speculative Architecture

FEQ v2.0 upgrades the speculative drafting, I/O queuing, cache policy, and FP reduction path while preserving **100% bit-exact parity** with exact `K=1` greedy decoding (`32/32` identical SHA-256 across 4 prompts × 4 configs × 2 cycles in `benchmarks/feq_v2_2026-12-21/REPORT.md`):

- **eDRAM BPE-Prefix Draft Head (`--draft-vocab N`, default `65536`):** Scores the first `N` contiguous `lm_head` rows (`98.90%` vocab coverage at `65K`; `97.92%` at `49K` = `51.1 MB` inside `64 MB` eDRAM) plus EOS `{248044, 248046}` and any rare prompt/generated tokens `>= N`. Main verifier (`forward_k`) always stays exact full `248,320` vocab.
- **Pre-Append Exact-Softmax Adaptive MTP (`--adaptive-mtp --mtp-p-stop 0.50 --mtp-p-cum 0.25`):** Computes exact softmax `p_top1` on the draft head, drops low-confidence drafts *before* appending to `vtoks[]` (avoiding wasted cold SSD reads), adapts draft depth via EMA, and enforces a 3-reject skip cooldown.
- **Zero-Cost N-Gram Drafter (`--ngram-draft`):** Matches 3–5-grams from prompt+output history with `want_l=0` MTP KV catch-up.
- **64-Slot Pipelined Async I/O + Pure `LRU` Default (`--lru-policy lru|slru`, `IO_MAX_REQS 128`):** Expands cold expert batch queue from `32 → 64` and insertion-sorts miss `pread()` calls in ascending LBA offset order. FEQ v2.1 defaults to pure `LRU` (eliminating v2.0 SLRU prefill poisoning: median NVMe reads `-34.5%`, hit rate `52.0% → 63.1%`, `16/16` bit-exact SHA-256 vs v2.0; see `benchmarks/feq_v2_1_2026-12-21/REPORT.md`). Optional `--lru-policy slru` enables Spec-Shield LRU (`12.5%` cap on unconfirmed speculative-only slots).
- **Last-Token-Only Prefill `lm_head` (`want_logits=2`):** Skips `7/8` wasted `248,320`-vocab `lm_head` matvecs on the final prefill chunk.
- **Deterministic `K=1..8` Parity:** Fixed-rank MoE reduction (`slot_out[MAX_K][8][Q4_HIDDEN]`), unified `(wsc * lsc) * xs[b]` scale order across `nvq2f68` / `vq4_u32` / `vq4_u45`, and unified single-accumulator `f16_slice_fn` (`K=1`) with `f16_batch_slice_fn` (`K>=2`).

---

## 9. FEQ v3.0 Norm-Preserving & Cache-Aware Routing (`Eq. 4` + `CANP-Route`)

Designed by **TheAiCollective.art** to eliminate cold NVMe tail misses in SSD-streaming MoE inference **without** re-encoding weights or triggering residual norm overshoot:

1. **Norm-Preserving Test-Time Expert Reduction (`--moe-top-k R`, default `8`, range `4..8`):**
   - Computes full softmax probabilities `p = softmax(router_logits)` over all `256` experts and captures exact Top-8 `(raw_i[0..7], raw_p[0..7])` along with the **original Top-8 probability mass** $W_8 = \sum_{j=0}^{7} p_{\text{raw}[j]}$.
   - Following Ebing & Glavaš (*"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"*, EMNLP 2026, Eq. 4 `token_alpha`), surviving Top-`R` weights are scaled by $\alpha_{\text{token}} = W_R / W_8$, which reduces algebraically to dividing each kept probability by $W_8$:
     $$w_i = \frac{p_i}{W_8}$$
   - For `R = 8`, behavior is 100% bit-exact identical to FEQ v2.1. For `R = 6`, routing is cache-independent and preserves **100% bit-exact `K=1` vs `MTP K=8` SHA-256 parity** via fixed-rank MoE reduction.

2. **`CANP-Route` — Cache-Aware Norm-Preserving Routing (`--cache-tail-min M`, `--cache-tail-prob T`):**
   - Always keeps the core Top-`M` experts (`k < M`) unconditionally for every token in the batch.
   - Builds an intra-batch presence bitmap `in_batch[256]` marking all core Top-`M` experts (plus any tail expert meeting `p_k / W_8 >= T` when `T > 0`).
   - For each tail rank `M <= k < R`, keeps expert `eid` **for free** if it is:
     1. Pinned in `cca_hot`, OR
     2. Already resident in the live LRU (`qmxy_lru_is_cached(e->lru, l, eid)`), OR
     3. Already marked in `in_batch[eid]` (fetched by another token in the same speculative `K`-token batch), OR
     4. Above the high-mass safety escape hatch (`T > 0 && p_k / W_8 >= T`).
   - Otherwise skips the cold NVMe miss and leaves surviving weights scaled by $1 / W_8$ (exact Eq. 4 norm preservation).

3. **Extended 8-Gram Suffix Drafter (`ngram_find_draft`):**
   - Scans longest exact suffix match from `ng = 8` down to `3` across prompt + generated history (100% lossless; verified by exact full-vocab target model).

---

## 10. Runtime State Persistence, Quantized KV & Telemetry (`2641020`)

1. **Persistent State-Glyph Disk Cache (`--pfx-cache-dir DIR`, `.feqglyph`):**
   - File format `FEQGLYP1` (`feq_<fnv1a64>.feqglyph`, written atomically via `.tmp` + `rename()`).
   - Hash binds `(moe_top_k, cache_tail_min, kv_mode, expert_mode, len, tok_ids[0..len-1])`.
   - Stores exact `ple_ctx`, `ple_conv`, `30L` `lin_conv`/`lconv_head`, `30L` `INT16` DeltaNet SSM state, `mtp.prev_h`, and `10L+MTP` KV slices up to `len` (`~34–35 MiB` for a ~90–200 tok system prefix).
   - Restores across complete daemon restarts in **`~18 ms`** with **100% bit-exact** parity (`PREFIX_CACHE_DISK_HIT`).

2. **Real-Time Per-Head `INT8` KV Cache (`--kv-i8`, `1,040 B/tok/layer`):**
   - Symmetric per-head, per-token quantization (`sc = max|v| / 127.0f`, `int8_t[512]` + `float[2]` scales for K and V).
   - **`1.97×` smaller** than `FP16` (`88.0 → 44.7 MiB` @ `max_ctx=4096`, `10L+MTP`), AVX2 `_mm256_cvtepi8_epi32` + `_mm256_fmadd_ps` read path, dynamic `scores` up to full `max_ctx`.

3. **Tiered TurboQuant `2-bit + 1-bit QJL` Past `KV-Glyph` (`--kv-glyph`, opt-in; `--kv-i8` remains default):**
   - Keeps first `KV_SINK=4` tokens + rolling `KV_RING=256` Present tokens in exact `INT8` (rollback-safe under `MTP K=8`).
   - Evicts older Past tokens (`pos >= 260`) via per-`(layer, kv_head)` SplitMix64 Rademacher signs (`D1`/`D2`) + unitary **`FWHT-256`** + exact 4-level Gaussian Lloyd-Max centroids (`{-1.51041761, -0.45278004, +0.45278004, +1.51041761}`, `64 B/head`) plus **`1-bit` QJL residual signs** on Keys (`32 B/head`, `||r||_2 * sqrt(pi/2) / 16`), unpacked with AVX2 `_mm256_permutevar8x32_ps` (`vpermps`).
   - Standalone synthetic unit test: outlier KV relRMSE drops **`0.8832 → 0.0309` (`28.6×` lower)** vs unrotated 2-bit LM (`0.3319 → 0.2542` Gaussian). Diverse 500-token needle recall (`240` evicted tokens) matches `--kv-i8` verbatim (`"The secret code word is FALCON-42."`); `--kv-i8` stays default for adversarial/degenerate contexts.

4. **Generated-Only Repeat Penalty (`--repeat-penalty`, default `1.0`):**
   - Optional multiplicative penalty over last `--repeat-window` (default `64`) generated tokens only (skips prompt tokens, EOS `{248044, 248046}`, and `</think>` `248069`). Default stays **`1.0`** to preserve peak `MTP K=8` speculative acceptance (`76.1%`, `avg_toks/step=3.80`).

5. **Separated Prefill vs Decode Telemetry (`PREFILL_STATS` / `LIVE_STATS`):**
   - `PREFILL_STATS <tps> <hit_pct> <nvme_gib> <done> <total>` emitted during prefill chunks only.
   - `LIVE_STATS <tps> <hit_pct> <nvme_gib> <gen_tokens>` emitted strictly during output decoding.

6. **FEQ v3.1 Runtime Upgrade (Zero Weight Changes, 100% Bit-Exact Default Parity):**
   - **Persistent Condvar-Sleeping PLE Pool + 2-Way `Q8` Dynamic Cache + Layer-0 Async Prefetch:** Replaces per-token `pthread_create`/`join`×16 in `qmxy_q8_pread_batch128` with persistent epoch/atomic-work-stealing worker pool (`g_q8p`, up to 16 workers, 0% idle CPU), upgrades the dynamic PLE cache to **`65,536` `Q8` rows** (`32,768 × 2`, `~8.91 MiB`, 4× old `16,384` FP32 rows), deduplicates & ascending-LBA-sorts cold PLE reads, and overlaps Layer-0 PLE I/O before Layer 0 starts. Measured on `MacBookPro14,2` (`i5-7267U`, 8 GiB): **`PLE` `18.7 → 5.5 ms/batch` (`3.4×` faster)**, warm prefill `7.63s → 6.80s` (`-10.9%`), interleaved `--kv-i8` parity **bit-exact** (`logit 17.646 == 17.646`).
   - **Loom `FEQGLYP2` Persistent Prefix Cache (`--pfx-cache-dir`, `--pfx-cache-max-mb 512`):** Adds payload FNV-1a integrity checksum (`payload_bytes` + `payload_hash`), TurboQuant `gqjl`/`gqjl_sc` save/load, prompt-end prefix frontier fallback (`n_prompt - 64` for `n_prompt >= 1088`), superseded-tail cleanup, and disk LRU eviction. Verified: `35.1 MB` save `71.5 ms`, restart bit-exact hit `83.8 ms` (`PREFILL 16.92s → 2.60s`), corrupt-file rejection, and `--pfx-cache-max-mb 1` LRU eviction.

7. **FEQ v4.0 Zero-KV Dense Drafter (`DFly2-KV v2`, `FEQDFL2`, Zero Base-Model Changes):**
   - Pure-C11 implementation of the Apache-2.0 `DFly2-KV v2` drafter (`R2-Lean-445M`, `447.34M` dense params, **`0 B/tok` draft KV cache**, zero MoE SSD reads) into pure C11 (`qmxy_qwen4_256.c`) with standalone zero-dependency POSIX exporter `feq/export_dfly2_q4_256.c`.
   - Packs `99` BF16 tensors into a single mmap'd `FEQDFL2` file (**`232.63 MiB`**: `50` `Q4_256` with `FWHT-256`, `21` `F16`, `28` `F32`, `max_sample_relRMSE=0.1344`) — saving `~228 MiB` dense + `1 KiB/tok` draft KV vs native `MTP-1207` (`461 MiB`).
   - Taps target post-RoPE KV directly from QSA layers `[23, 27, 31, 35]` (Stage B, `4L` native `HC3`, `I=8192`) + `L39` (hoisted Stage C `AttentiveCorrection`, `I_hc=4096`, gated causal intra-block `[0..k]`). Uses `BHDR-256` (`2.0 MiB` cluster index) + confidence early-stop (`--dfly2-bhdr-k 24 --dfly2-p-stop 0.68`) to prune low-confidence drafts before cold NVMe reads.
   - Flags: `--dfly2-path <dfly2_r2_feq.bin>`, `--dfly2-gamma 1..7`, `--dfly2-bhdr-k <K>`, `--dfly2-draft-vocab <N>`, `--dfly2-p-stop <f>`, `--dfly2-p-cum <f>`, `--dfly2-disable-mtp`. Auto-enabled in `feq/model.py` when `<weights_dir>/dfly2_r2_feq.bin` exists (override via `FEQ_DRAFTER=mtp`).
   - Verified on `MacBookPro14,2` (`i5-7267U`, `8 GiB`, `--kv-i8`, `turbo K=6`): **100% bit-exact parity across 12/12 runs** (`PROSE`, `CODE`, `MATH`) + multi-turn `--serve-stdio`/`FEQGLYP2` hit + `--kv-glyph` `FALCON-42` needle recall. Beat `MTP-1207` on wall time across all 3 workloads: `PROSE` `31.38s → 28.15s` (`-10.3%`, `3.389 tok/s`), `CODE` `39.00s → 37.62s` (`-3.5%`; `5.655 tok/s` / `21.43s` @ `dv=32k, p_stop=0.35`, `AL=3.76`), `MATH` `35.18s → 28.51s` (`-19.0%`, **`4.165 tok/s`**, **`+26.2%`**, `-10.5%` NVMe).

8. **FEQ v4.2 Layer-Major Streaming Prefill (`LMSP`, Zero Weight Changes, 100% Bit-Exact Default Parity):**
   - Processes all `T` tokens (`<= 512`/segment, `T >= 24`, single-file expert packs, `--kv-i8` or `FP16`, `cache_tail_min=0`, `mtp=off`; safe automatic fallback to `ch=8/4` otherwise, e.g., `--kv-glyph` or `FEQ_NO_LMSP=1`) through each layer `l = 0..39` **exactly once**, dropping SSD prefill reads from `2×–4×` thrash to a hard **`<= 1×`** model ceiling.
   - **Coalesced Ascending-LBA Async Stripe I/O (`qmxy_pread_stripes_begin/wait`):** Zero-waste default `gap=0` (configurable `FEQ_LMSP_GAP`) in `<= 4 MiB` `4 KiB`-aligned stripes (`FEQ_LMSP_STRIPE_MB`), launched **before** CSR bucketing, shared expert, and RAM-hit MoE compute to overlap NVMe streaming with CPU work; 100% honest byte accounting via `qmxy_lru_record_io()`.
   - **Loop-Flipped 2-Row × 4-Token `Q4_256` & `F16` GEMMs (`qmxy_q4_256_gemm_group_mt`, `qmxy_f16_gemm_mt`):** Unpacks each weight row once into L1d with `t_tile=64` L2 blocking and identical `b`-order `fmadd` rounding (`100.000%` bit-exact with `K=8` batch); portable fallback in `qmxy_kernels_portable.c`.
   - **L2-Hot Barrier-Free DeltaNet Sequence (`qmxy_deltanet_seq_mt`):** Runs all `T` tokens in one parallel pass across 32 heads (eliminates `10,950` barriers per 366-tok prefill), preserving exact per-step `int16` rounding by default (`FEQ_DN_F32=1` optional).
   - **Global LBA-Sorted `PLE` Prefetch + CSR MoE + Parallel Decode-LRU Warming (`qmxy_lru_inject_batch`):** Sorts and deduplicates all `T × 16` Engram lookups globally in one monotonic sweep (`l==1`), groups MoE tokens by expert in CSR buckets with deterministic fixed-rank reduction, and warms up to `max(16, slot_count/40)` recent/frequent cold experts per layer from the reusable layer slab with zero extra SSD reads.
   - Verified on `MacBookPro14,2` (`i5-7267U`, `8 GiB`, `NVQ2F-68`, `DFly2-KV v2`, `--kv-i8`, `turbo K=6`):
     - Real `366`-tok prompt: **`43.05s → 15.76s` (`2.73×`, `23.22 tok/s`)**, NVMe **`11.58 → 4.66 GiB` (`-59.8%`)**, `io_wait=0.84s` (`2.16 GB/s`), peak RSS `3111.4 → 3149.3 MiB`, **bit-exact** (`first_tok=198`, `logit=14.696 == 14.696`).
     - `374`-tok (`gen=32`): **`34.68s → 15.64s` (`2.22×`, `23.92 tok/s`)**, decode `12.273 → 12.343 tok/s`, **32/32 `GEN_IDS` bit-exact** (`13012`, `logit=15.285`).
     - `700`-tok multi-segment (`512+188`) + `FEQGLYP2` save/cold-restart hit: **`56.04s → 28.74s` (`1.95×`)**, exact checkpoint sizes (`36610828 B` & `40564348 B`), restart `PREFIX_CACHE_DISK_HIT reused=560 ms=70.4` (`7.85s` total for `716` tokens, **`7.1×`** vs cold `56.04s`).
     - `46`-tok (`gen=40`): **`5.03s → 3.81s` (`1.32×`)**, **40/40 `GEN_IDS` bit-exact** (`82`, `logit=12.999`); `--kv-glyph` safe fallback PASS.

9. **FEQ v4.3 Native Sampling & Cross-Turn Assistant Repeat Penalty (Exact Greedy Parity Preserved):**
   - Adds native `xorshift64*` sampling (`--temp`, `--top-p`, `--top-k`, `--seed`, `select_token_from_logits`) and assistant-history repeat penalty (`seed_assistant_repeat_hist`, last 96 non-thinking assistant tokens) to `qmxy_qwen4_256.c`, plus backwards-compatible per-turn `RUN` daemon options (`temp=`, `top_p=`, `top_k=`, `rp=`, `seed=`).
   - Preserves **100.000% exact greedy** decoding whenever `temperature == 0` and `repeat_penalty == 1.0`.
   - `feq/server.py` defaults to `temperature=0.6`, `top_p=0.9`, `top_k=20`, `repeat_penalty=1.06` to eliminate greedy multi-turn greeting loops in `Think OFF` mode while keeping `DFly2` speculative verification exact against `P_target`.

10. **FEQ v4.4 `3×4` Register-Blocked `Q4_256` GEMM, Branchless `NVQ2F-68 K=8`, & Idle `WARM` Prefix Cache (Zero Weight Changes, 100% Bit-Exact):**
    - **`3×4` Register-Blocked `Q4_256` GEMM (`q4_256_gemm_rows` in `qmxy_kernels.c`):** Accumulates 3 output rows × 4 tokens simultaneously across 12 YMM accumulators (`acc00..acc23`, zero register spills on x86-64 AVX2/FMA), cutting `xq` input-vector loads by 33% while preserving exact `b`-order `fmadd` rounding (`100.000%` bit-exact).
    - **Branchless `NVQ2F-68 K=8` Fastpath (`qmxy_nvq2f68_batch_1t`):** Specialized `K == 8` inner loop for `LMSP` MoE batches (`t_tile` / CSR buckets), cutting per-token decode overhead inside `NVQ2F-68` expert GEMMs.
    - **Idle Background `WARM` Prefix Cache (`WARM <top_k> <tail_min> <csv_tokens>` + `_schedule_bg_warm()` in `feq/model.py`):** After a turn finishes generating, `feq/model.py` schedules a non-blocking daemon `WARM` command (0.12s debounce, skips immediately if the lock is busy or `FEQ_NO_BG_WARM=1`). `WARM` prefills the completed conversation transcript, skips `lm_head`, and saves the updated `FEQGLYP2` prefix snapshot to RAM + disk so the next user turn only prefills the new user message.
    - **Honest Note on `DFly2` Sampled Rejection Sampling:** Evaluated sampling `DFly2` proposals from `BHDR-256` top-`k` (`bhdr_k=24`) with exact Leviathan-Chen rejection sampling vs greedy `DFly2` proposal verified against exact `P_target(temp=0.6, top_p=0.9, top_k=20)`. Because `bhdr_k=24` scans ~10% of the 248K vocabulary, `DFly2`'s top-1 argmax is sharper (`59.3%` acceptance, `2.25 tok/step`, `2.783 tok/s`) than sampling its partial BHDR tail (`46.9%` acceptance, `1.88 tok/step`, `2.319 tok/s`). Kept the faster greedy `DFly2` proposal while retaining exact `P_target` sampling in `forward_k`.
    - Verified on `MacBookPro14,2` (`i5-7267U`, `8 GiB`, `NVQ2F-68`, `DFly2-KV v2`, `--kv-i8`, `turbo K=6`):
      - Real `366`-tok prompt (greedy `temp=0`, uncontended): **`16.92s → 14.10s` (`-16.7%`, `25.95 tok/s`, `3.05×` vs `43.05s` pre-LMSP baseline)**; `lin.gm` `3.46s → 2.75s` (`-20.5%`), `moe` `3.98s → 2.88s` (`-27.6%`); **100.000% bit-exact** (`first_tok=198`, `logit=14.696`).
      - Multi-turn `WARM` TTFT (`reused 32/106 → 87/106`): Turn 2 prefill **`4.09s (74 tok) → 2.09s (19 tok)` (`2.0×` faster TTFT)**, **100% bit-exact `GEN_IDS`**.

11. **FEQ v4.5 `3×4` Decode-Batch `Q4_256` GEMM, Native `DFlash2` (`FEQDFL3`) Drafter, Persistent `HOT_PREWARM`, & Speculative Sampling Tuning (Zero Weight Changes, 100% Bit-Exact):**
    - **`3×4` Register-Blocked `q4_256_batch_rows` for Decode (`qmxy_kernels.c`):** Extends 3-row register blocking (`r += 3`, 33% fewer `xq` L1 loads, exact `b`-order accumulation) to `K == 8` decode/drafter batches (`forward_k`, `DFly2`, `DFlash2`) and bumps per-row quant buffers to 64 blocks (`16,384` cols).
      - Verified on `MacBookPro14,2` (`i5-7267U`, 8 GiB, `gen=80`, greedy `temp=0`): **`avg_dfly2` `104.85 → 62.88 ms` (`-40.0%`)**, `HC` `-20.4%`, `LIN` `-23.0%`, `SH` `-30.9%`, **`DECODE` `41.73s (1.893 tok/s) → 33.16s (2.382 tok/s)` (`+25.8%`)**, **80/80 `GEN_IDS` 100.000% bit-exact**.
    - **Native Pure-C11 `DFlash2` Drafter (`feq/qmxy_dflash2.h` + `feq/export_dflash2_q4_256.c`, opt-in `--dflash2-path`):** Pure-C11 implementation of the Apache-2.0 `DFlash2` block-diffusion drafter (`5L` GQA + dynamic 2-tap `DFlashGroupedConv` + `R=256, K=16` `CandidateSelector`, `FEQDFL3`: `124.4 MiB` `Q4_256` + `21.0 MiB` `F16` + `123.1 MiB` mmap'd `Q8` codebooks), tapping target `attn_input` (`mx`) at layers `[19, 23, 27, 31, 35]`.
      - Verified **100.000% bit-exact parity** vs `DFly2` (`CODE` & `MATH`), **`45–57 ms`** draft call latency; `DFly2` remains default on `NVQ2F-68` `turbo K=6` (`3.289` vs `2.880 tok/s` on `CODE`, `3.036` vs `2.927 tok/s` on `MATH` with `0 B` draft KV).
    - **Persistent Hot-Expert Frequency Tracker & Startup Bulk-Prewarm (`qmxy_lru_save_hot_freq` / `qmxy_lru_prewarm_hot`):** Persists `40 KiB` `hot_experts.bin` (`FQH1`) per session and bulk-streams hottest experts in ascending LBA order (`-65.4%` NVMe `LRU` wait: `456.1 → 158.0 ms/batch`!). Auto-enabled on `16+ GiB` hosts (`lru_mb >= 3200`) or via `FEQ_HOT_PREWARM=1` (skipped by default on 8 GiB laptops where wiring anonymous LRU slots evicts mmap'd dense weights).
    - **Speculative-Friendly Live Chat Default (`feq/server.py`):** Tunes default chat temperature `0.6 → 0.35` (`top_p=0.9, top_k=20, rp=1.06`), lifting live `DFly2` acceptance `43.4% → 50.5%` and decode throughput **`3.473 → 3.959 tok/s` (`+14.0%`)** on `CODE` while keeping multi-turn `Think OFF` replies natural and loop-free.
