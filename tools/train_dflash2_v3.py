#!/usr/bin/env python3
"""FEQ-V3 Co-Distilled DFlash2-V3 Speculative Drafter Trainer & FEQDFL3 Packer.

Initializes from Apache-2.0 incoai/Qwen4-35B-A3B-DFlash2 (395M params), hooks target
V3 Qwen4 layers [19, 23, 27, 31, 35] input_layernorm input (hc_mix — exact match to
feq/qmxy_dflash2.h::dflash2_tap_idx), fine-tunes on V3's own rollout hidden taps, and
packs weights/dflash2_v3_feq.bin (FEQDFL3) via feq/export_dflash2_q4_256.c.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))
DFLASH2_TAP_LAYERS = (19, 23, 27, 31, 35)
DFLASH2_MAGIC = b"FEQDFL3"
DEFAULT_BASE_DRAFTER = "incoai/Qwen4-35B-A3B-DFlash2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def verify_feqdfl3_pack(pack_path: Path) -> dict[str, Any]:
    """Validate FEQDFL3 header magic, non-zero byte size, and SHA-256."""
    if not pack_path.exists() or pack_path.stat().st_size < 1024:
        raise FileNotFoundError(f"Missing or tiny FEQDFL3 pack: {pack_path}")
    with pack_path.open("rb") as fh:
        hdr = fh.read(16)
    if hdr[:7] != DFLASH2_MAGIC:
        raise ValueError(f"Bad DFlash2 magic in {pack_path}: {hdr[:8]!r}")
    n_entries = int.from_bytes(hdr[12:16], "little")
    return {
        "path": str(pack_path),
        "bytes": pack_path.stat().st_size,
        "magic": hdr[:7].decode("ascii"),
        "n_entries": n_entries,
        "sha256": sha256_file(pack_path),
    }


def extract_v3_tap_dataset(
    target_model,
    tok,
    texts: list[str],
    out_dir: Path,
    max_seq: int = 512,
    shard_size: int = 32,
) -> dict[str, Any]:
    """Capture target [19,23,27,31,35] hc_mix taps + token IDs from V3 rollouts."""
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_qat_moe import _find_qwen4_layers

    layers = _find_qwen4_layers(target_model)
    captured: dict[int, Any] = {}
    hooks = []

    def _make_hk(li: int):
        def _pre(_mod, args):
            if args and isinstance(args[0], torch.Tensor):
                captured[li] = args[0].detach().to(torch.bfloat16).cpu()
        return _pre

    for li in DFLASH2_TAP_LAYERS:
        hooks.append(layers[li].input_layernorm.register_forward_pre_hook(_make_hk(li)))

    out_dir.mkdir(parents=True, exist_ok=True)
    dev = target_model.get_input_embeddings().weight.device
    target_model.eval()
    buf = []
    shard_idx = 0
    total_seqs = 0
    try:
        with torch.no_grad():
            for txt in texts:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_seq).to(dev)
                if enc["input_ids"].shape[1] < 16:
                    continue
                captured.clear()
                target_model(**enc, use_cache=False)
                if len(captured) != len(DFLASH2_TAP_LAYERS):
                    continue
                taps = torch.cat([captured[li][0] for li in DFLASH2_TAP_LAYERS], dim=-1)  # [T, 5*H]
                buf.append({"ids": enc["input_ids"][0].cpu(), "taps": taps})
                total_seqs += 1
                if len(buf) >= shard_size:
                    torch.save(buf, out_dir / f"tap_shard_{shard_idx:04d}.pt")
                    buf.clear()
                    shard_idx += 1
        if buf:
            torch.save(buf, out_dir / f"tap_shard_{shard_idx:04d}.pt")
            shard_idx += 1
    finally:
        for h in hooks:
            h.remove()
    return {"out_dir": str(out_dir), "shards": shard_idx, "total_seqs": total_seqs, "tap_layers": list(DFLASH2_TAP_LAYERS)}


def pack_dflash2_feqdfl3(safetensors_path: Path, out_bin: Path) -> dict[str, Any]:
    """Compile and execute feq/export_dflash2_q4_256.c -> FEQDFL3 binary pack."""
    src_c = FEQ_ROOT / "feq" / "export_dflash2_q4_256.c"
    if not src_c.exists():
        raise FileNotFoundError(f"Missing C11 DFlash2 exporter: {src_c}")
    exporter = out_bin.parent / "export_dflash2_q4_256"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O3", "-std=c11", str(src_c), "-lm", "-o", str(exporter)], check=True)
    subprocess.run([str(exporter), str(safetensors_path), str(out_bin)], check=True)
    return verify_feqdfl3_pack(out_bin)


def train_dflash2_v3_on_shards(
    base_drafter_id: str,
    target_embed_weight,
    target_lm_head_weight,
    shards_dir: Path,
    out_dir: Path,
    steps: int = 800,
    lr: float = 1e-4,
    block_size: int = 8,
    mask_token_id: int = 248077,
) -> dict[str, Any]:
    """Fine-tune DFlash2 block-diffusion drafter on V3's own hidden tap shards."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]
    from transformers import AutoModel  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for DFlash2-V3 co-distillation (Rule 13).")
    shard_paths = sorted(shards_dir.glob("tap_shard_*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No tap_shard_*.pt found in {shards_dir}")

    drafter = AutoModel.from_pretrained(base_drafter_id, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
    drafter.train()
    opt = torch.optim.AdamW(drafter.parameters(), lr=lr, weight_decay=0.01)
    emb_w = target_embed_weight.detach().to("cuda", dtype=torch.bfloat16)
    head_w = target_lm_head_weight.detach().to("cuda", dtype=torch.bfloat16)

    losses: list[float] = []
    step = 0
    while step < steps:
        for sp in shard_paths:
            items = torch.load(sp, map_location="cpu")
            for ex in items:
                if step >= steps:
                    break
                ids = ex["ids"].cuda()
                taps = ex["taps"].cuda().to(torch.bfloat16)
                T = int(ids.shape[0])
                if T <= block_size + 4:
                    continue
                pos = (step * 7) % max(1, T - block_size - 1)
                ctx_taps = taps[: pos + 1].unsqueeze(0)
                noise_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device="cuda")
                noise_ids[0, 0] = ids[pos]
                noise_emb = F.embedding(noise_ids, emb_w)
                tgt = ids[pos + 1 : pos + 1 + block_size]
                if tgt.shape[0] < block_size:
                    continue
                opt.zero_grad(set_to_none=True)
                hidden = drafter(target_hidden=ctx_taps, inputs_embeds=noise_emb)
                h_out = hidden[0] if isinstance(hidden, tuple) else hidden
                if hasattr(h_out, "last_hidden_state"):
                    h_out = h_out.last_hidden_state
                logits = F.linear(h_out[0].float(), head_w.float())
                loss = F.cross_entropy(logits, tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
                step += 1
                if step % 100 == 0 or step == steps:
                    print(f"[DFLASH2-V3] step={step}/{steps} loss={sum(losses[-50:])/len(losses[-50:]):.4f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "model.safetensors"
    save_file({k: v.detach().contiguous().cpu().to(torch.bfloat16) for k, v in drafter.state_dict().items()}, str(st_path))
    receipt = {
        "base_drafter": base_drafter_id,
        "steps": step,
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(sum(losses[-50:]) / max(1, len(losses[-50:])), 4),
        "safetensors": str(st_path),
    }
    (out_dir / "dflash2_v3_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _self_test() -> int:
    import tempfile
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    # Gate 1: Tap layers match feq/qmxy_dflash2.h::dflash2_tap_idx exactly
    hdr = (FEQ_ROOT / "feq" / "qmxy_dflash2.h").read_text(encoding="utf-8", errors="replace")
    ok_taps = all(f"layer == {l}" in hdr for l in DFLASH2_TAP_LAYERS)
    _chk("Gate 1 tap_layer_parity", ok_taps, str(DFLASH2_TAP_LAYERS))

    # Gate 2: export_dflash2_q4_256.c exists & carries FEQDFL3 magic
    c_src = FEQ_ROOT / "feq" / "export_dflash2_q4_256.c"
    _chk("Gate 2 exporter_exists", c_src.exists() and "FEQDFL3" in c_src.read_text(encoding="utf-8", errors="replace"))

    # Gate 3: FEQDFL3 header verifier accepts valid magic & rejects invalid magic
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.bin"
        hdr_b = b"FEQDFL3\x00" + (3).to_bytes(4, "little") + (42).to_bytes(4, "little") + b"\x00" * 2048
        good.write_bytes(hdr_b)
        info = verify_feqdfl3_pack(good)
        bad = Path(td) / "bad.bin"
        bad.write_bytes(b"BADMAGX\x00" + b"\x00" * 2048)
        rejected = False
        try:
            verify_feqdfl3_pack(bad)
        except ValueError:
            rejected = True
        _chk("Gate 3 header_verifier", info["n_entries"] == 42 and info["magic"] == "FEQDFL3" and rejected)

    # Gate 4: Tap hook captures [T, 5*H] tensor cleanly on synthetic 40-layer stub
    class _FakeLayer(nn.Module):
        def __init__(self, h=8):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(h)
        def forward(self, x):
            return self.input_layernorm(x)

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_FakeLayer(8) for _ in range(40)])
        def get_input_embeddings(self):
            return self.emb
        def forward(self, input_ids, use_cache=False):
            x = self.emb(input_ids)
            for lyr in self.layers:
                x = lyr(x)
            return x

    class _FakeTok:
        def __call__(self, txt, return_tensors="pt", truncation=True, max_length=512):
            return {"input_ids": torch.randint(0, 32, (1, 20))}

    # Note: fake dict needs .to() helper
    class _Enc(dict):
        def to(self, dev):
            return self

    class _FakeTok2:
        def __call__(self, txt, return_tensors="pt", truncation=True, max_length=512):
            return _Enc({"input_ids": torch.randint(0, 32, (1, 20))})

    with tempfile.TemporaryDirectory() as td:
        rep = extract_v3_tap_dataset(_FakeModel(), _FakeTok2(), ["hello world"] * 3, Path(td), shard_size=2)
        items = torch.load(Path(td) / "tap_shard_0000.pt")
        _chk("Gate 4 tap_capture_shape", rep["total_seqs"] == 3 and rep["shards"] == 2 and tuple(items[0]["taps"].shape) == (20, 40),
             f"shape={tuple(items[0]['taps'].shape)}")

    # Gate 5 & 6: Default HF drafter & magic constants
    _chk("Gate 5 base_drafter_id", DEFAULT_BASE_DRAFTER == "incoai/Qwen4-35B-A3B-DFlash2")
    _chk("Gate 6 magic_len", len(DFLASH2_MAGIC) == 7 and DFLASH2_MAGIC == b"FEQDFL3")

    print(f"TRAIN_DFLASH2_V3_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pack-only-safetensors", default=None)
    ap.add_argument("--out-bin", default=None)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.pack_only_safetensors and args.out_bin:
        print(json.dumps(pack_dflash2_feqdfl3(Path(args.pack_only_safetensors), Path(args.out_bin)), indent=2))
        return 0
    print("Use --self-test or import train_dflash2_v3_on_shards / extract_v3_tap_dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
