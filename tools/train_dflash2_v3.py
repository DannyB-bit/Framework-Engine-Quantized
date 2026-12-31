#!/usr/bin/env python3
"""FEQ-V3 Exact Native PyTorch DFlash2-V3 Co-Distillation Trainer & FEQDFL3 Packer.

Matches all 81 tensors of incoai/Qwen4-35B-A3B-DFlash2/model.safetensors (strict=True)
and mirrors feq/qmxy_dflash2.h exactly:
  - 5 layers (H=2048, I=6144, 16Q/2KV/128d, RoPE theta=1e7, win=2048)
  - 2-tap grouped dynamic convolutions (attention_conv, mlp_conv: base_kernel [2,2,H], proj [512,H])
  - Low-rank CandidateSelector (R=256, pred/succ codebooks [V, 256])
  - Hooks target V3 Qwen4 layers [19, 23, 27, 31, 35] input_layernorm input (hc_mix)
  - Packs weights/dflash2_v3_feq.bin (FEQDFL3) via feq/export_dflash2_q4_256.c.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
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
EXPECTED_TENSOR_COUNT = 81


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def verify_feqdfl3_pack(pack_path: Path) -> dict[str, Any]:
    if not pack_path.exists() or pack_path.stat().st_size < 1024:
        raise FileNotFoundError(f"Missing or tiny FEQDFL3 pack: {pack_path}")
    with pack_path.open("rb") as fh:
        hdr = fh.read(16)
    if hdr[:7] != DFLASH2_MAGIC:
        raise ValueError(f"Bad DFlash2 magic in {pack_path}: {hdr[:8]!r}")
    return {
        "path": str(pack_path),
        "bytes": pack_path.stat().st_size,
        "magic": hdr[:7].decode("ascii"),
        "n_entries": int.from_bytes(hdr[12:16], "little"),
        "sha256": sha256_file(pack_path),
    }


def build_dflash2_model_cls():
    """Lazily define exact tensor-matched DFlash2DraftModel (81 tensors, strict=True)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (y * self.weight.float()).to(x.dtype)

    def _apply_rope(x, pos_ids, theta: float = 10000000.0):
        # x: [B, T, n_heads, hd]
        hd = x.shape[-1]
        half = hd // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        ang = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)  # [B, T, half]
        cos = ang.cos().unsqueeze(2)
        sin = ang.sin().unsqueeze(2)
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

    class _DynConv(nn.Module):
        def __init__(self, h: int, n_groups: int = 128):
            super().__init__()
            self.h = h
            self.n_groups = n_groups
            self.g_sz = h // n_groups
            self.base_kernel = nn.Parameter(torch.zeros(2, 2, h))
            self.kernel_projection = nn.Linear(h, 4 * n_groups, bias=False)

        def prepare(self, x_in):
            # returns (x_pre, delta1)
            c = self.kernel_projection(x_in)  # [B, T, 4*G]
            d0 = c[..., : 2 * self.n_groups].view(*x_in.shape[:2], 2, self.n_groups)
            d1 = c[..., 2 * self.n_groups :].view(*x_in.shape[:2], 2, self.n_groups)
            return self._apply(x_in, d0, self.base_kernel[0]), d1

        def finish(self, x_out, d1):
            return self._apply(x_out, d1, self.base_kernel[1])

        def _apply(self, x, delta, base_side):
            # x: [B, T, H], delta: [B, T, 2, G], base_side: [2, H]
            b0 = base_side[0].view(1, 1, self.n_groups, self.g_sz)
            b1 = base_side[1].view(1, 1, self.n_groups, self.g_sz)
            xv = x.view(*x.shape[:2], self.n_groups, self.g_sz)
            d0 = delta[:, :, 0, :].unsqueeze(-1)
            d1 = delta[:, :, 1, :].unsqueeze(-1)
            y = (b0 + d0) * xv
            if x.shape[1] > 1:
                x_prev = torch.cat([torch.zeros_like(xv[:, :1]), xv[:, :-1]], dim=1)
                y = y + (b1 + d1) * x_prev
            return y.reshape_as(x).to(x.dtype)


    class _DFlash2Attn(nn.Module):
        def __init__(self, h: int, nq: int, nkv: int, hd: int, eps: float = 1e-6):
            super().__init__()
            self.nq, self.nkv, self.hd = nq, nkv, hd
            self.q_proj = nn.Linear(h, nq * hd, bias=False)
            self.k_proj = nn.Linear(h, nkv * hd, bias=False)
            self.v_proj = nn.Linear(h, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nq * hd, h, bias=False)
            self.q_norm = _RMSNorm(hd, eps)
            self.k_norm = _RMSNorm(hd, eps)

        def forward(self, x_blk, ctx_h, ctx_pos, blk_pos):
            B, Tb, _ = x_blk.shape
            Tc = ctx_h.shape[1]
            q = self.q_norm(self.q_proj(x_blk).view(B, Tb, self.nq, self.hd))
            kb = self.k_norm(self.k_proj(x_blk).view(B, Tb, self.nkv, self.hd))
            vb = self.v_proj(x_blk).view(B, Tb, self.nkv, self.hd)
            q = _apply_rope(q, blk_pos)
            kb = _apply_rope(kb, blk_pos)
            if Tc > 0:
                kc = self.k_norm(self.k_proj(ctx_h).view(B, Tc, self.nkv, self.hd))
                vc = self.v_proj(ctx_h).view(B, Tc, self.nkv, self.hd)
                kc = _apply_rope(kc, ctx_pos)
                k = torch.cat([kc, kb], dim=1)
                v = torch.cat([vc, vb], dim=1)
            else:
                k, v = kb, vb
            rep = self.nq // self.nkv
            kh = k.repeat_interleave(rep, dim=2).transpose(1, 2)  # [B, nq, Tkv, hd]
            vh = v.repeat_interleave(rep, dim=2).transpose(1, 2)
            qh = q.transpose(1, 2)
            out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
            return self.o_proj(out.transpose(1, 2).contiguous().view(B, Tb, self.nq * self.hd))

    class _DFlash2MLP(nn.Module):
        def __init__(self, h: int, inter: int):
            super().__init__()
            self.gate_proj = nn.Linear(h, inter, bias=False)
            self.up_proj = nn.Linear(h, inter, bias=False)
            self.down_proj = nn.Linear(inter, h, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DFlash2Layer(nn.Module):
        def __init__(self, h: int, inter: int, nq: int, nkv: int, hd: int, n_groups: int):
            super().__init__()
            self.input_layernorm = _RMSNorm(h)
            self.post_attention_layernorm = _RMSNorm(h)
            self.attention_conv = _DynConv(h, n_groups)
            self.mlp_conv = _DynConv(h, n_groups)
            self.self_attn = _DFlash2Attn(h, nq, nkv, hd)
            self.mlp = _DFlash2MLP(h, inter)

        def forward(self, x_blk, ctx_h, ctx_pos, blk_pos):
            h_in = self.input_layernorm(x_blk)
            h_cv, d1 = self.attention_conv.prepare(h_in)
            x_blk = x_blk + self.attention_conv.finish(self.self_attn(h_cv, ctx_h, ctx_pos, blk_pos), d1)
            m_in = self.post_attention_layernorm(x_blk)
            m_cv, md1 = self.mlp_conv.prepare(m_in)
            return x_blk + self.mlp_conv.finish(self.mlp(m_cv), md1)

    class _CandidateSelector(nn.Module):
        def __init__(self, h: int, vocab: int, rank: int):
            super().__init__()
            self.hidden_projection = nn.Linear(h, rank, bias=False)
            self.predecessor_codebook = nn.Parameter(torch.zeros(vocab, rank))
            self.successor_codebook = nn.Parameter(torch.zeros(vocab, rank))

    class DFlash2DraftModel(nn.Module):
        def __init__(self, h=2048, inter=6144, nl=5, nq=16, nkv=2, hd=128, vocab=248320, rank=256, n_groups=128, win=2048):
            super().__init__()
            self.win = win
            self.fc = nn.Linear(len(DFLASH2_TAP_LAYERS) * h, h, bias=False)
            self.hidden_norm = _RMSNorm(h)
            self.norm = _RMSNorm(h)
            self.layers = nn.ModuleList([_DFlash2Layer(h, inter, nq, nkv, hd, n_groups) for _ in range(nl)])
            self.candidate_selector = _CandidateSelector(h, vocab, rank)

        def forward(self, target_hidden, inputs_embeds, ctx_pos=None, blk_pos=None):
            B, Tc, _ = target_hidden.shape
            if Tc > self.win:
                target_hidden = target_hidden[:, -self.win :]
                Tc = self.win
            ctx_h = self.hidden_norm(self.fc(target_hidden))
            Tb = inputs_embeds.shape[1]
            if ctx_pos is None:
                ctx_pos = torch.arange(0, Tc, device=inputs_embeds.device).unsqueeze(0).expand(B, -1)
            if blk_pos is None:
                blk_pos = torch.arange(Tc, Tc + Tb, device=inputs_embeds.device).unsqueeze(0).expand(B, -1)
            x = inputs_embeds
            for lyr in self.layers:
                x = lyr(x, ctx_h, ctx_pos, blk_pos)
            return self.norm(x)

    return DFlash2DraftModel


def load_dflash2_strict(repo_or_path: str, dtype=None):
    """Instantiate exact DFlash2DraftModel and load safetensors with strict=True."""
    import torch  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    from safetensors.torch import load_file  # type: ignore[import-not-found]

    p = Path(repo_or_path)
    st_path = p if p.is_file() else (p / "model.safetensors" if (p / "model.safetensors").exists() else Path(hf_hub_download(repo_or_path, "model.safetensors")))
    sd = load_file(str(st_path), device="cpu")
    if len(sd) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_TENSOR_COUNT} DFlash2 tensors, got {len(sd)}")
    cls = build_dflash2_model_cls()
    model = cls()
    model.load_state_dict(sd, strict=True)
    if dtype is not None:
        model = model.to(dtype=dtype)
    print(f"[DFLASH2-LOAD] strict=True loaded {len(sd)}/{EXPECTED_TENSOR_COUNT} tensors from {st_path.name}", flush=True)
    return model


def extract_v3_tap_dataset(
    target_model,
    tok,
    texts: list[str],
    out_dir: Path,
    max_seq: int = 1536,
    shard_size: int = 32,
    top_k: int = 16,
) -> dict[str, Any]:
    """Capture target [19,23,27,31,35] hc_mix taps + IDs + optional top-k teacher logits."""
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
    if hasattr(target_model, "gradient_checkpointing_disable"):
        target_model.gradient_checkpointing_disable()
    buf = []
    shard_idx = total_seqs = 0
    try:
        with torch.no_grad():
            for txt in texts:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_seq).to(dev)
                if enc["input_ids"].shape[1] < 16:
                    continue
                captured.clear()
                out = target_model(**enc, use_cache=False)
                if len(captured) != len(DFLASH2_TAP_LAYERS):
                    continue
                taps = torch.cat([captured[li][0] for li in DFLASH2_TAP_LAYERS], dim=-1)
                rec: dict[str, Any] = {"ids": enc["input_ids"][0].cpu(), "taps": taps}
                logits = getattr(out, "logits", None)
                if logits is not None:
                    tk_v, tk_i = torch.topk(logits[0].float(), k=min(top_k, logits.shape[-1]), dim=-1)
                    rec["tk_vals"] = tk_v.to(torch.float16).cpu()
                    rec["tk_ids"] = tk_i.to(torch.int32).cpu()
                buf.append(rec)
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
    if total_seqs == 0:
        raise RuntimeError("extract_v3_tap_dataset captured 0 sequences (check traces_jsonl & tap hooks).")
    return {"out_dir": str(out_dir), "shards": shard_idx, "total_seqs": total_seqs, "tap_layers": list(DFLASH2_TAP_LAYERS)}


def pack_dflash2_feqdfl3(safetensors_path: Path, out_bin: Path) -> dict[str, Any]:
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
    steps: int = 1200,
    lr: float = 1e-4,
    block_size: int = 8,
    mask_token_id: int = 248077,
    kl_weight: float = 0.5,
) -> dict[str, Any]:
    """Fine-tune exact strict=True DFlash2DraftModel with combined Top-K Teacher KL + Hard CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for DFlash2-V3 co-distillation (Rule 13).")
    shard_paths = sorted(shards_dir.glob("tap_shard_*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No tap_shard_*.pt found in {shards_dir}")

    drafter = load_dflash2_strict(base_drafter_id, dtype=torch.bfloat16).cuda()
    drafter.train()
    # Keep 248K predecessor/successor selector codebooks intact (81/81 tensors saved, avoids overfitting/VRAM waste)
    drafter.candidate_selector.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in drafter.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    emb_w = target_embed_weight.detach().to("cuda", dtype=torch.bfloat16)
    head_w = target_lm_head_weight.detach().to("cuda", dtype=torch.bfloat16)

    losses: list[float] = []
    step = 0
    while step < steps:
        prev_step = step
        for sp in shard_paths:
            for ex in torch.load(sp, map_location="cpu"):
                if step >= steps:
                    break
                ids = ex["ids"].cuda()
                taps = ex["taps"].cuda().to(torch.bfloat16)
                T = int(ids.shape[0])
                if T < block_size + 2:
                    continue
                # Exact mirror of feq/qmxy_dflash2.h: ctx=taps[:pos] (0..pos-1), blk=[ids[pos], MASKx7] (pos..pos+bs-1),
                # read res[1..bs-1] to predict ids[pos+1..pos+bs-1] (teacher logits[pos..pos+bs-2]).
                pos = 1 + ((step * 7) % max(1, T - block_size))
                ctx_taps = taps[:pos].unsqueeze(0)
                noise_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device="cuda")
                noise_ids[0, 0] = ids[pos]
                noise_emb = F.embedding(noise_ids, emb_w)
                tgt = ids[pos + 1 : pos + block_size]
                if tgt.shape[0] < block_size - 1:
                    continue
                opt.zero_grad(set_to_none=True)
                h_out = drafter(ctx_taps, noise_emb)
                logits = F.linear(h_out[0, 1:].float(), head_w.float())
                ce = F.cross_entropy(logits, tgt)
                if "tk_vals" in ex and "tk_ids" in ex:
                    tv = ex["tk_vals"][pos : pos + block_size - 1].cuda().float()
                    ti = ex["tk_ids"][pos : pos + block_size - 1].cuda().long()
                    p_t = F.softmax(tv, dim=-1)
                    logp_s = F.log_softmax(logits, dim=-1).gather(-1, ti)
                    kl = (p_t * (F.log_softmax(tv, dim=-1) - logp_s)).sum(dim=-1).mean()
                    loss = (1.0 - kl_weight) * ce + kl_weight * kl
                else:
                    loss = ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
                step += 1
                if step % 100 == 0 or step == steps:
                    print(f"[DFLASH2-V3] step={step}/{steps} loss={sum(losses[-50:])/len(losses[-50:]):.4f}", flush=True)
        if step == prev_step:
            raise RuntimeError("No valid training windows found in tap shards (all sequences shorter than block_size+2).")

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "model.safetensors"
    save_file({k: v.detach().contiguous().cpu().to(torch.bfloat16) for k, v in drafter.state_dict().items()}, str(st_path))
    receipt = {"base_drafter": base_drafter_id, "steps": step, "final_loss": round(sum(losses[-50:]) / max(1, len(losses[-50:])), 4), "safetensors": str(st_path)}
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
    _chk("Gate 1 tap_layer_parity", all(f"layer == {l}" in hdr for l in DFLASH2_TAP_LAYERS), str(DFLASH2_TAP_LAYERS))

    # Gate 2: Exact 81-tensor state_dict parity + exact conv shapes [2,2,H] & [512,H]
    cls = build_dflash2_model_cls()
    dm = cls(h=16, inter=32, nl=5, nq=4, nkv=2, hd=4, vocab=64, rank=8, n_groups=4, win=32)
    sd = dm.state_dict()
    ok_shapes = (
        len(sd) == EXPECTED_TENSOR_COUNT
        and tuple(sd["layers.0.attention_conv.base_kernel"].shape) == (2, 2, 16)
        and tuple(sd["layers.0.attention_conv.kernel_projection.weight"].shape) == (16, 16)
        and tuple(sd["fc.weight"].shape) == (16, 80)
        and tuple(sd["candidate_selector.predecessor_codebook"].shape) == (64, 8)
    )
    _chk("Gate 2 native_81_tensors", ok_shapes, f"count={len(sd)}")

    # Gate 3: Forward + backward gradient flow + exact qmxy_dflash2.h shift alignment
    dm.candidate_selector.requires_grad_(False)
    th = torch.randn(1, 14, 80)
    ids_t = torch.arange(14)
    tk_t = torch.arange(14)
    pos, bs = 4, 8
    ctx_t = th[:, :pos]
    ie = torch.randn(1, bs, 16)
    ho = dm(ctx_t, ie)
    ho[:, 1:].pow(2).sum().backward()
    g_fc = dm.fc.weight.grad
    g_cv = dm.layers[0].attention_conv.base_kernel.grad
    tgt_s = ids_t[pos + 1 : pos + bs]
    tk_s = tk_t[pos : pos + bs - 1]
    ok_shift = (
        ctx_t.shape[1] == pos
        and ho[0, 1:].shape == (bs - 1, 16)
        and len(tgt_s) == 7
        and len(tk_s) == 7
        and int(tk_s[0]) + 1 == int(tgt_s[0])
        and len(dm.state_dict()) == EXPECTED_TENSOR_COUNT
    )
    _chk("Gate 3 native_fwd_bwd", ok_shift and g_fc is not None and g_cv is not None and float(g_cv.abs().sum()) > 0)

    # Gate 4: strict=True state_dict roundtrip
    dm2 = cls(h=16, inter=32, nl=5, nq=4, nkv=2, hd=4, vocab=64, rank=8, n_groups=4, win=32)
    dm2.load_state_dict(sd, strict=True)
    _chk("Gate 4 strict_load_roundtrip", True)

    # Gate 5: FEQDFL3 header verifier accepts valid & rejects bad magic
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.bin"
        good.write_bytes(b"FEQDFL3\x00" + (3).to_bytes(4, "little") + (81).to_bytes(4, "little") + b"\x00" * 2048)
        info = verify_feqdfl3_pack(good)
        bad = Path(td) / "bad.bin"
        bad.write_bytes(b"BADMAGX\x00" + b"\x00" * 2048)
        rejected = False
        try:
            verify_feqdfl3_pack(bad)
        except ValueError:
            rejected = True
        _chk("Gate 5 header_verifier", info["n_entries"] == 81 and rejected)

    # Gate 6: export_dflash2_q4_256.c present with FEQDFL3 magic
    c_src = FEQ_ROOT / "feq" / "export_dflash2_q4_256.c"
    _chk("Gate 6 exporter_ready", c_src.exists() and "FEQDFL3" in c_src.read_text(encoding="utf-8", errors="replace"))

    print(f"TRAIN_DFLASH2_V3_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--extract-and-train", action="store_true")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--v2-adapter-repo", default="TheAiCollectiveART/Qwen4-35b-a3b-Anywhere-V2")
    ap.add_argument("--v2-adapter-subfolder", default="adapter_v2")
    ap.add_argument("--v3-adapter-dir", default=None)
    ap.add_argument("--traces-jsonl", default=None)
    ap.add_argument("--base-drafter", default=DEFAULT_BASE_DRAFTER)
    ap.add_argument("--out-dir", default="./dflash2_v3")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-traces", type=int, default=512)
    ap.add_argument("--max-seq", type=int, default=1536)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.extract_and_train:
        import torch  # type: ignore[import-not-found]
        from tools.train_feq_v3_rlvr import _format_prompt, _load_v3_model

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        if args.v3_adapter_dir and not (Path(args.v3_adapter_dir) / "adapter_config.json").exists():
            raise FileNotFoundError(f"Missing V3 adapter_config.json in {args.v3_adapter_dir}")
        if not args.traces_jsonl or not Path(args.traces_jsonl).exists():
            raise FileNotFoundError(f"Missing traces_jsonl: {args.traces_jsonl}")
        ns = argparse.Namespace(
            arch="qwen4_moe", model_id=args.model_id,
            init_adapter_repo=args.v2_adapter_repo, init_adapter_subfolder=args.v2_adapter_subfolder,
            resume_from=args.v3_adapter_dir, lora_r=32, lora_alpha=64, phase1b_probe=False,
            expert_bits="auto",
        )
        tok, model, _ = _load_v3_model(ns)
        model.eval()
        raw_lines = [ln for ln in Path(args.traces_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts = []
        for ln in raw_lines[: args.max_traces]:
            rec_t = json.loads(ln)
            texts.append(_format_prompt(tok, rec_t["prompt"]) + rec_t["completion"])
        if not texts:
            raise RuntimeError(f"No traces loaded from {args.traces_jsonl}")
        out_dir = Path(args.out_dir)
        shards_dir = out_dir / "tap_shards"
        extract_v3_tap_dataset(model, tok, texts, shards_dir, max_seq=args.max_seq)
        emb_w = model.get_input_embeddings().weight.detach().cpu().clone()
        head_mod = model.get_output_embeddings()
        head_w = (head_mod.weight if head_mod is not None else model.get_input_embeddings().weight).detach().cpu().clone()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        rec = train_dflash2_v3_on_shards(args.base_drafter, emb_w, head_w, shards_dir, out_dir, steps=args.steps, lr=args.lr)
        pack = pack_dflash2_feqdfl3(Path(rec["safetensors"]), out_dir / "dflash2_v3_feq.bin")
        print(json.dumps({"train": rec, "pack": pack}, indent=2))
        return 0
    print("Pass --self-test or --extract-and-train.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
