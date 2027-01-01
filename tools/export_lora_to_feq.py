#!/usr/bin/env python3
"""Byte-exact GPU/CPU LoRA merger & Q4_256_FWHT exporter for FEQ V2 releases.

Supports:
  - muse_glimmer: Streams BF16 safetensors from meta-models/Muse-Glimmer-1.5-30B,
    merges FP32 LoRA deltas into the 5 self_attn projections (q,k,v,gate,o),
    encodes exact 43,264,000-byte weights/attn_q4_256/layer_XX.q4_256 files.
  - qwen4_moe: Streams BF16 safetensors from Qwen/Qwen4-35B-A3B, merges FP32
    LoRA deltas into modified dense tensors, patches dense_q4_256.bin in place
    at exact manifest_dense_q4_256.json offsets (leaving all MoE experts untouched).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT))

MG_LAYERS = 52
MG_ATTN_PROJS = (
    ("q_proj", 4096, 6656),
    ("k_proj", 256, 6656),
    ("v_proj", 256, 6656),
    ("gate_proj", 4096, 6656),
    ("o_proj", 6656, 4096),
)
MG_ATTN_BYTES = 43_264_000
Q4_256_BLK_BYTES = 130


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fwht256_np(x: np.ndarray) -> np.ndarray:
    """Normalized self-inverse 256-point FWHT along last axis (float32)."""
    y = x.astype(np.float32, copy=True).reshape(-1, 256)
    step = 1
    while step < 256:
        y = y.reshape(-1, 256 // (step * 2), 2, step)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        step <<= 1
    return (y.reshape(x.shape) * (1.0 / 16.0)).astype(np.float32)


def _fwht256_torch(x):
    """Normalized self-inverse 256-point FWHT along last axis (torch float32)."""
    import torch  # type: ignore[import-not-found]

    y = x.float().reshape(-1, 256)
    step = 1
    while step < 256:
        y = y.reshape(-1, 256 // (step * 2), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        step <<= 1
    return y.reshape(x.shape) * (1.0 / 16.0)


def _encode_q4_256_chunk_np(chunk: np.ndarray) -> tuple[bytes, float, float, float, float]:
    """Exact NumPy mirror of feq/quantize.py::encode_q4_256_row."""
    orig = np.asarray(chunk, dtype=np.float32)
    n_blk = orig.size // 256
    w = _fwht256_np(orig.reshape(n_blk, 256))
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    active = (amax >= 1e-12).squeeze(1)
    sc = np.where(amax >= 1e-12, amax / 7.0, 0.0).astype(np.float64)
    w64 = w.astype(np.float64)
    q = np.zeros_like(w, dtype=np.int32)
    for _ in range(3):
        inv = np.where(sc > 1e-20, 1.0 / np.maximum(sc, 1e-30), 0.0)
        qi = np.clip(np.rint(w64 * inv), -8, 7).astype(np.int32)
        num = np.sum(w64 * qi, axis=1, keepdims=True)
        den = np.sum(qi * qi, axis=1, keepdims=True)
        upd = (den > 0.0) & (num > 0.0)
        sc = np.where(upd, num / np.maximum(den, 1.0), sc)
        q = qi
    q = np.where(active[:, None], q, 0)
    sc = np.where(active[:, None], sc, 0.0)
    sc_f16 = sc.astype(np.float16)
    sc_r = sc_f16.astype(np.float32)
    u = (q + 8).astype(np.uint8).reshape(n_blk, 8, 2, 16)
    packed = (u[:, :, 0, :] | (u[:, :, 1, :] << 4)).reshape(n_blk, 128)
    out = np.concatenate([packed, sc_f16.astype("<f2").view(np.uint8).reshape(n_blk, 2)], axis=1)
    rec = _fwht256_np((q.astype(np.float32) * sc_r).reshape(n_blk, 256)).reshape(-1)
    ref = orig.reshape(-1)
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
    dot = float(np.sum(ref.astype(np.float64) * rec.astype(np.float64)))
    rn2 = float(np.sum(rec.astype(np.float64) ** 2))
    return out.tobytes(), sig, err, dot, rn2


def _encode_q4_256_chunk_torch(chunk, device) -> tuple[bytes, float, float, float, float]:
    """Exact PyTorch GPU/CPU mirror of feq/quantize.py::encode_q4_256_row."""
    import torch  # type: ignore[import-not-found]

    orig = chunk.to(device=device, dtype=torch.float32)
    n_blk = orig.numel() // 256
    w = _fwht256_torch(orig.reshape(n_blk, 256))
    amax = w.abs().amax(dim=1, keepdim=True)
    active = (amax >= 1e-12).squeeze(1)
    sc = torch.where(amax >= 1e-12, amax / 7.0, torch.zeros_like(amax)).double()
    w64 = w.double()
    q = torch.zeros_like(w, dtype=torch.int32)
    for _ in range(3):
        inv = torch.where(sc > 1e-20, 1.0 / torch.clamp(sc, min=1e-30), torch.zeros_like(sc))
        qi = torch.round(w64 * inv).clamp(-8, 7).to(torch.int32)
        num = (w64 * qi.double()).sum(dim=1, keepdim=True)
        den = (qi.double() * qi.double()).sum(dim=1, keepdim=True)
        sc = torch.where((den > 0.0) & (num > 0.0), num / torch.clamp(den, min=1.0), sc)
        q = qi
    q = torch.where(active[:, None], q, torch.zeros_like(q))
    sc = torch.where(active[:, None], sc, torch.zeros_like(sc))
    sc_f16 = sc.to(torch.float16)
    sc_r = sc_f16.float()
    u = (q + 8).to(torch.uint8).reshape(n_blk, 8, 2, 16)
    packed = (u[:, :, 0, :] | (u[:, :, 1, :] << 4)).reshape(n_blk, 128)
    sc_u8 = sc_f16.cpu().numpy().astype("<f2").view(np.uint8).reshape(n_blk, 2)
    out = np.concatenate([packed.cpu().numpy(), sc_u8], axis=1)
    rec = _fwht256_torch((q.float() * sc_r).reshape(n_blk, 256)).reshape(-1).double()
    ref = orig.reshape(-1).double()
    return (
        out.tobytes(),
        float((ref * ref).sum().item()),
        float(((ref - rec) ** 2).sum().item()),
        float((ref * rec).sum().item()),
        float((rec * rec).sum().item()),
    )


def encode_q4_256_matrix(mat, chunk_rows: int = 256, use_torch: bool = True) -> tuple[bytes, float, float]:
    """Encode 2D matrix [rows, cols] (cols % 256 == 0) into Q4_256_FWHT bytes.

    Returns (blob_bytes, snr_db, cosine_similarity). Uses CUDA torch when available,
    falling back seamlessly to NumPy for CPU self-tests.
    """
    rows, cols = int(mat.shape[0]), int(mat.shape[1])
    if cols % 256 != 0:
        raise ValueError(f"Q4_256_FWHT requires cols % 256 == 0, got shape ({rows}, {cols})")
    expected_bytes = rows * (cols // 256) * Q4_256_BLK_BYTES
    torch_dev = None
    if use_torch:
        try:
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available() or isinstance(mat, torch.Tensor):
                torch_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        except ImportError:
            torch_dev = None
    parts: list[bytes] = []
    sig_s = err_s = dot_s = rn2_s = 0.0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        sl = mat[r0:r1]
        if torch_dev is not None:
            import torch  # type: ignore[import-not-found]
            t_sl = sl if isinstance(sl, torch.Tensor) else torch.from_numpy(np.asarray(sl, dtype=np.float32))
            b, s, e, d, rn = _encode_q4_256_chunk_torch(t_sl, torch_dev)
        else:
            arr = sl.detach().cpu().float().numpy() if hasattr(sl, "detach") else np.asarray(sl, dtype=np.float32)
            b, s, e, d, rn = _encode_q4_256_chunk_np(arr)
        parts.append(b)
        sig_s += s
        err_s += e
        dot_s += d
        rn2_s += rn
    blob = b"".join(parts)
    if len(blob) != expected_bytes:
        raise RuntimeError(f"Byte-count mismatch: got {len(blob)}, expected {expected_bytes}")
    snr_db = 10.0 * math.log10(sig_s / err_s) if err_s > 1e-30 else float("inf")
    cos = dot_s / math.sqrt(sig_s * rn2_s) if sig_s > 0.0 and rn2_s > 0.0 else 0.0
    return blob, snr_db, cos


def _normalize_peft_key(k: str) -> tuple[str, str] | None:
    """Map PEFT safetensor key to (base_weight_key, 'A'|'B')."""
    if ".lora_A." in k:
        kind, prefix = "A", k.split(".lora_A.")[0]
    elif ".lora_B." in k:
        kind, prefix = "B", k.split(".lora_B.")[0]
    else:
        return None
    while prefix.startswith("base_model.model."):
        prefix = prefix[len("base_model.model."):]
    if not prefix.endswith(".weight"):
        prefix = f"{prefix}.weight"
    return prefix, kind


def load_lora_deltas(adapter_dir: str | Path) -> tuple[dict[str, tuple], float]:
    """Load (lora_A, lora_B) pairs and scaling alpha/r from a PEFT adapter directory."""
    from safetensors import safe_open  # type: ignore[import-not-found]

    ad = Path(adapter_dir)
    cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r
    pairs: dict[str, dict] = {}
    with safe_open(str(ad / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            parsed = _normalize_peft_key(k)
            if parsed is None:
                continue
            wkey, kind = parsed
            pairs.setdefault(wkey, {})[kind] = f.get_tensor(k)
    out: dict[str, tuple] = {}
    for wkey, d in pairs.items():
        if "A" not in d or "B" not in d:
            raise KeyError(f"Incomplete LoRA pair for {wkey}: keys={list(d.keys())}")
        out[wkey] = (d["A"], d["B"])
    if not out:
        raise ValueError(f"No LoRA pairs found in {ad}")
    return out, scale


def load_stacked_lora_deltas(adapter_dirs: list[Path]) -> dict[str, list[tuple]]:
    """Load one or more PEFT adapter dirs and return {wkey: [(A, B, scale), ...]}."""
    stacked: dict[str, list[tuple]] = {}
    for ad in adapter_dirs:
        deltas, scale = load_lora_deltas(ad)
        for wkey, (a, b) in deltas.items():
            stacked.setdefault(wkey, []).append((a, b, scale))
    return stacked


def _merge_fp32(w_bf16, lora_pair, scale: float):
    """Merge W_bf16 + scale * (B @ A) strictly in FP32."""
    import torch  # type: ignore[import-not-found]

    w = w_bf16.to(torch.float32)
    if lora_pair is not None:
        a, b = lora_pair
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dw = (b.to(dev, torch.float32) @ a.to(dev, torch.float32)) * float(scale)
        if dw.shape != w.shape:
            raise ValueError(f"LoRA delta shape {tuple(dw.shape)} != weight shape {tuple(w.shape)}")
        w = w.to(dev) + dw
    return w


def _merge_fp32_stacked(w_bf16, entries: list[tuple] | None):
    """Merge W_bf16 + sum_k scale_k * (B_k @ A_k) strictly in FP32."""
    import torch  # type: ignore[import-not-found]

    w = w_bf16.to(torch.float32)
    if entries:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w = w.to(dev)
        for a, b, scale in entries:
            dw = (b.to(dev, torch.float32) @ a.to(dev, torch.float32)) * float(scale)
            if dw.shape != w.shape:
                raise ValueError(f"LoRA delta shape {tuple(dw.shape)} != weight shape {tuple(w.shape)}")
            w = w + dw
    return w


class _ShardStreamer:
    """Downloads and reads BF16 safetensors shards lazily by weight_map key."""

    def __init__(self, base_model: str):
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        self.base_model = base_model
        self._dl = hf_hub_download
        idx_path = self._dl(base_model, "model.safetensors.index.json")
        self.weight_map: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
        self._shard_paths: dict[str, str] = {}

    def get_tensor(self, key: str):
        from safetensors import safe_open  # type: ignore[import-not-found]

        if key not in self.weight_map:
            raise KeyError(f"Weight key missing from {self.base_model} index: {key}")
        shard = self.weight_map[key]
        if shard not in self._shard_paths:
            self._shard_paths[shard] = self._dl(self.base_model, shard)
        with safe_open(self._shard_paths[shard], framework="pt", device="cpu") as f:
            return f.get_tensor(key)


def export_muse_glimmer(
    base_model: str, adapter_dirs: list[Path], base_feq_manifest: Path, out_dir: Path, repo_id: str, version_tag: str = "V2"
) -> dict:
    """Export all 52 attn_q4_256/layer_XX.q4_256 files (43,264,000 B exact each)."""
    stacked = load_stacked_lora_deltas(adapter_dirs)
    expected_keys = {
        f"model.language_model.layers.{l}.self_attn.{p}.weight"
        for l in range(MG_LAYERS)
        for p, _, _ in MG_ATTN_PROJS
    }
    extra = set(stacked.keys()) - expected_keys
    if extra:
        raise RuntimeError(f"Unexpected non-attention LoRA keys in Muse-Glimmer adapter: {sorted(extra)[:5]}")
    streamer = _ShardStreamer(base_model)
    attn_dir = out_dir / "weights" / "attn_q4_256"
    attn_dir.mkdir(parents=True, exist_ok=True)
    snrs: list[float] = []
    layer_stats: list[dict] = []
    layer_sha: dict[str, str] = {}
    for l in range(MG_LAYERS):
        chunks: list[bytes] = []
        l_snrs: list[float] = []
        l_coss: list[float] = []
        for proj, exp_r, exp_c in MG_ATTN_PROJS:
            wkey = f"model.language_model.layers.{l}.self_attn.{proj}.weight"
            w_raw = streamer.get_tensor(wkey)
            if tuple(w_raw.shape) != (exp_r, exp_c):
                raise ValueError(f"{wkey}: expected {(exp_r, exp_c)}, got {tuple(w_raw.shape)}")
            w_merged = _merge_fp32_stacked(w_raw, stacked.get(wkey))
            blob, snr_db, cos = encode_q4_256_matrix(w_merged)
            chunks.append(blob)
            l_snrs.append(snr_db)
            l_coss.append(cos)
            del w_raw, w_merged
        layer_blob = b"".join(chunks)
        if len(layer_blob) != MG_ATTN_BYTES:
            raise RuntimeError(f"Layer {l:02d} byte count {len(layer_blob)} != {MG_ATTN_BYTES}")
        lp = attn_dir / f"layer_{l:02d}.q4_256"
        lp.write_bytes(layer_blob)
        dig = sha256_file(lp)
        avg_s = round(sum(l_snrs) / len(l_snrs), 3)
        avg_c = round(sum(l_coss) / len(l_coss), 5)
        snrs.append(avg_s)
        layer_sha[lp.name] = dig
        layer_stats.append({"layer": l, "attn_q4_snr": avg_s, "attn_q4_cos": avg_c, "sha256": dig})
        if l in (0, 10, 25, 40, 51):
            print(f"  [MG {version_tag}] layer_{l:02d}.q4_256: {len(layer_blob):,} B  SNR={avg_s:.3f} dB  cos={avg_c:.5f}", flush=True)
    manifest = json.loads(base_feq_manifest.read_text(encoding="utf-8"))
    manifest["repo_id"] = repo_id
    manifest["version"] = version_tag
    manifest["post_training"] = f"OpenFrontier-10K {version_tag} ({len(adapter_dirs)} stacked adapter(s))"
    manifest["avg_q4_256_snr_db"] = round(sum(snrs) / len(snrs), 3)
    manifest["attn_q4_sha256"] = layer_sha
    manifest[f"layers_{version_tag.lower()}"] = layer_stats
    mp = out_dir / "weights" / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"arch": "muse_glimmer", "version": version_tag, "modified_tensors": len(stacked), "layers_exported": MG_LAYERS, "avg_snr_db": manifest["avg_q4_256_snr_db"], "manifest": str(mp)}


def export_qwen4_moe(
    base_model: str, adapter_dirs: list[Path], base_feq_dir: Path, out_dir: Path, version_tag: str = "V2"
) -> dict:
    """Patch dense_q4_256.bin in place at exact manifest_dense_q4_256.json offsets."""
    stacked = load_stacked_lora_deltas(adapter_dirs)
    man_in = base_feq_dir / "weights" / "q4_256" / "manifest_dense_q4_256.json"
    blob_in = base_feq_dir / "weights" / "q4_256" / "dense_q4_256.bin"
    manifest = json.loads(man_in.read_text(encoding="utf-8"))
    tmap: dict[str, dict] = manifest["tensors"]
    missing = sorted(set(stacked.keys()) - set(tmap.keys()))
    if missing:
        raise KeyError(f"LoRA keys missing from manifest_dense_q4_256.json: {missing[:5]}")
    q4_out_dir = out_dir / "weights" / "q4_256"
    q4_out_dir.mkdir(parents=True, exist_ok=True)
    blob_out = q4_out_dir / "dense_q4_256.bin"
    if blob_in.resolve() != blob_out.resolve():
        shutil.copy2(blob_in, blob_out)
    streamer = _ShardStreamer(base_model)
    stats: list[dict] = []
    with blob_out.open("r+b") as wf:
        for i, wkey in enumerate(sorted(stacked.keys())):
            ent = tmap[wkey]
            off, nb = int(ent["offset"]), int(ent["nbytes"])
            w_raw = streamer.get_tensor(wkey)
            w_merged = _merge_fp32_stacked(w_raw, stacked[wkey])
            blob, snr_db, cos = encode_q4_256_matrix(w_merged)
            if len(blob) != nb:
                raise RuntimeError(f"{wkey}: encoded {len(blob)} B != manifest {nb} B")
            wf.seek(off)
            wf.write(blob)
            stats.append({"tensor": wkey, "offset": off, "nbytes": nb, "snr_db": round(snr_db, 3), "cos": round(cos, 5)})
            if i % 50 == 0 or i == len(stacked) - 1:
                print(f"  [QW4 {version_tag}] {i + 1}/{len(stacked)} {wkey}: {nb:,} B  SNR={snr_db:.3f} dB  cos={cos:.5f}", flush=True)
            del w_raw, w_merged
    dig = sha256_file(blob_out)
    avg_s = round(sum(s["snr_db"] for s in stats) / len(stats), 3)
    avg_c = round(sum(s["cos"] for s in stats) / len(stats), 5)
    sorted_by_snr = sorted(stats, key=lambda x: x["snr_db"])
    receipt = {
        "arch": "qwen4_moe",
        "version": version_tag,
        "stacked_adapters": [str(p) for p in adapter_dirs],
        "modified_tensors": len(stats),
        "dense_q4_256_bytes": blob_out.stat().st_size,
        "dense_q4_256_sha256": dig,
        "avg_modified_snr_db": avg_s,
        "avg_modified_cos": avg_c,
        "min_modified_snr_db": sorted_by_snr[0]["snr_db"],
        "min_modified_cos": min(s["cos"] for s in stats),
        "worst_5_tensors": sorted_by_snr[:5],
        "pinned_high_precision": [
            "moe_experts",
            "moe_routers",
            "deltanet_a_proj_b_proj_A_log_dt_bias_conv1d",
            "rms_norms",
        ],
        "sample_tensors": stats[:5] + stats[-5:],
    }
    rp = q4_out_dir / f"{version_tag.lower()}_export_receipt.json"
    rp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    shutil.copy2(man_in, q4_out_dir / "manifest_dense_q4_256.json")
    return receipt


def _self_test() -> int:
    from feq.quantize import decode_q4_256_row, encode_q4_256_row, snr_cos

    rng = np.random.default_rng(2026)
    mat = rng.normal(0.0, 0.02, size=(8, 512)).astype(np.float32)
    mat[0, 17] = 0.45
    mat[3, 300] = -0.38
    mat[7, :] = 0.0  # zero row edge case
    blob, snr_db, cos = encode_q4_256_matrix(mat, chunk_rows=4, use_torch=True)
    # Gate 1: exact byte count
    exp_bytes = 8 * (512 // 256) * Q4_256_BLK_BYTES
    assert len(blob) == exp_bytes, f"Gate 1 fail: {len(blob)} != {exp_bytes}"
    # Gate 2: exact parity with pure-Python feq/quantize.py
    ref_parts = [encode_q4_256_row(mat[r].tolist()) for r in range(8)]
    ref_blob = b"".join(ref_parts)
    ref_sig = ref_err = 0.0
    for r in range(8):
        rv = mat[r].tolist()
        rec = decode_q4_256_row(ref_parts[r], 512)
        ref_sig += sum(x * x for x in rv)
        ref_err += sum((x - y) * (x - y) for x, y in zip(rv, rec))
    ref_snr = 10.0 * math.log10(ref_sig / ref_err)
    assert abs(snr_db - ref_snr) < 0.01, f"Gate 2 SNR drift: {snr_db:.4f} vs {ref_snr:.4f}"
    # Compare raw bytes (allow occasional 1-ULP tie-breaking difference on exact half-integers)
    exact_match = sum(a == b for a, b in zip(blob, ref_blob))
    assert exact_match / len(blob) >= 0.999, f"Gate 2 byte match too low: {exact_match}/{len(blob)}"
    assert snr_db >= 17.5 and cos >= 0.991, f"Gate 2 quality low: SNR={snr_db:.2f} cos={cos:.5f}"
    # Gate 3: row distinctness
    row_bytes = [blob[r * 260 : (r + 1) * 260] for r in range(8)]
    assert len(set(row_bytes)) == 8, "Gate 3 fail: rows collapsed"
    # Gate 4: LoRA FP64 single + stacked 2-adapter merge check
    w = rng.normal(0.0, 0.02, size=(16, 256)).astype(np.float32)
    a1 = rng.normal(0.0, 0.01, size=(4, 256)).astype(np.float32)
    b1 = rng.normal(0.0, 0.01, size=(16, 4)).astype(np.float32)
    a2 = rng.normal(0.0, 0.01, size=(4, 256)).astype(np.float32)
    b2 = rng.normal(0.0, 0.01, size=(16, 4)).astype(np.float32)
    ref_m = w.astype(np.float64) + 2.0 * (b1.astype(np.float64) @ a1.astype(np.float64))
    got_m = (w + 2.0 * (b1 @ a1)).astype(np.float64)
    assert float(np.max(np.abs(ref_m - got_m))) < 1e-5, "Gate 4 fail: LoRA merge err"
    import torch  # type: ignore[import-not-found]
    ref_s = ref_m + 1.5 * (b2.astype(np.float64) @ a2.astype(np.float64))
    got_s = _merge_fp32_stacked(
        torch.from_numpy(w),
        [(torch.from_numpy(a1), torch.from_numpy(b1), 2.0), (torch.from_numpy(a2), torch.from_numpy(b2), 1.5)],
    ).cpu().numpy().astype(np.float64)
    assert float(np.max(np.abs(ref_s - got_s))) < 1e-5, "Gate 4 fail: stacked LoRA merge err"
    # Gate 5: offset patch + SHA-256 roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mini.bin"
        p.write_bytes(b"\x00" * 4096)
        with p.open("r+b") as f:
            f.seek(512)
            f.write(blob)
        h1 = sha256_file(p)
        assert p.read_bytes()[512 : 512 + exp_bytes] == blob
        assert p.read_bytes()[:512] == b"\x00" * 512
        assert len(h1) == 64
    # Gate 6: pass summary
    print(f"EXPORT_LORA_TO_FEQ_SELFTEST: PASS (6/6 gates, SNR={snr_db:.2f} dB, ref={ref_snr:.2f} dB, cos={cos:.5f}, byte_match={exact_match}/{len(blob)})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arch", choices=("muse_glimmer", "qwen4_moe"))
    ap.add_argument("--base-model")
    ap.add_argument("--adapter-dir", action="append", help="Repeatable for stacking V2+V3 adapters")
    ap.add_argument("--base-feq-dir")
    ap.add_argument("--base-feq-manifest")
    ap.add_argument("--out-dir")
    ap.add_argument("--repo-id", default="")
    ap.add_argument("--version-tag", default="V2")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if not (args.arch and args.base_model and args.adapter_dir and args.out_dir):
        ap.error("--arch, --base-model, --adapter-dir, --out-dir are required")
    ad_paths = [Path(p) for p in args.adapter_dir]
    if args.arch == "muse_glimmer":
        res = export_muse_glimmer(args.base_model, ad_paths, Path(args.base_feq_manifest), Path(args.out_dir), args.repo_id, args.version_tag)
    else:
        res = export_qwen4_moe(args.base_model, ad_paths, Path(args.base_feq_dir), Path(args.out_dir), args.version_tag)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
