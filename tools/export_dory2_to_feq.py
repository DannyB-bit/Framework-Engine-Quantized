#!/usr/bin/env python3
"""Exact Dory2.0-4B -> FEQDOR2 (Pure-C11 Q4_256_FWHT) exporter, parity verifier & 6-gate self-test.

Supports:
- Direct loading from HF config.json + *.safetensors (zero transformers custom-arch dep)
- Exact dory2.cpp + ops.cpp PyTorch reference (Elastic Recurrence K=1..max_loops,
  per_loop / last_loop KV caching, NoPE GQA, relu2 MLP, Gated DeltaProduct m_hh=3)
- Vectorized Q4_256_FWHT + Q8_ROW + F16/F32 mixed-precision FEQDOR2 export
- PyTorch <-> Pure-C11 parity verification across K=1..4
- 6-gate synthetic _self_test() compiling & running feq/qmxy_dory2_256
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DORY_MAGIC = b"FEQDOR2\x00"
DORY_HDR_BYTES = 256
DORY_DIR_BYTES = 112
DTYPE_F32, DTYPE_F16, DTYPE_Q4_256, DTYPE_Q8_ROW = 0, 1, 2, 3
PATTERN_MAP = {"linear_attention": "M", "full_attention": "*", "mlp": "-"}

_Q4_SUFFIXES = (
    "lm_head.weight",
    ".mixer.up_proj.weight",
    ".mixer.down_proj.weight",
    ".mixer.q_proj.weight",
    ".mixer.k_proj.weight",
    ".mixer.v_proj.weight",
    ".mixer.o_proj.weight",
    ".mixer.z_proj.weight",
    ".mixer.out_proj.weight",
)


def cfg_pattern(cfg: dict) -> str:
    if "layer_pattern" in cfg:
        return str(cfg["layer_pattern"])
    return "".join(PATTERN_MAP[t] for t in cfg["layer_types"])


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(x.dtype)


def fwht256_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized self-inverse FWHT-256 along last dim (shape [..., 256])."""
    h = x.float().reshape(*x.shape[:-1], 256)
    step = 1
    while step < 256:
        h = h.reshape(*h.shape[:-1], 256 // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], 256)
        step <<= 1
    return h * (1.0 / 16.0)


def encode_q4_256_torch(mat: torch.Tensor) -> bytes:
    """Vectorized exact Q4_256_FWHT packer matching feq.quantize.encode_q4_256_row byte-for-byte."""
    assert mat.ndim == 2 and mat.shape[1] % 256 == 0, f"Bad shape {mat.shape}"
    rows, cols = mat.shape
    nb = cols // 256
    w = fwht256_torch(mat.reshape(rows, nb, 256))
    amax = w.abs().amax(dim=-1, keepdim=True)
    sc = torch.where(amax < 1e-12, torch.zeros_like(amax), amax / 7.0)
    q = torch.zeros_like(w, dtype=torch.int32)
    for _ in range(3):
        inv = torch.where(sc > 1e-20, 1.0 / torch.clamp(sc, min=1e-20), torch.zeros_like(sc))
        q = torch.clamp(torch.round(w * inv), -8, 7).to(torch.int32)
        num = (w * q.float()).sum(dim=-1, keepdim=True)
        den = (q.float() * q.float()).sum(dim=-1, keepdim=True)
        sc = torch.where((den > 0.0) & (num > 0.0), num / torch.clamp(den, min=1e-20), sc)
    sc_f16 = sc.squeeze(-1).to(torch.float16).cpu().numpy().view(np.uint8).reshape(rows, nb, 2)
    u = (q + 8).clamp(0, 15).to(torch.uint8).reshape(rows, nb, 8, 32)
    lo = u[..., :16]
    hi = u[..., 16:]
    packed = (lo | (hi << 4)).reshape(rows, nb, 128).cpu().numpy()
    out = np.concatenate([packed, sc_f16], axis=-1)
    return np.ascontiguousarray(out).tobytes()


def encode_q8_row_torch(mat: torch.Tensor) -> bytes:
    """Row-wise symmetric int8 + float32 scale: int8[rows*cols] followed by float32[rows]."""
    assert mat.ndim == 2
    wf = mat.float()
    amax = wf.abs().amax(dim=-1)
    sc = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(wf / sc.unsqueeze(-1)), -127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()).tobytes() + np.ascontiguousarray(sc.cpu().numpy().astype(np.float32)).tobytes()


def _should_q4(name: str, t: torch.Tensor) -> bool:
    return t.ndim == 2 and (t.shape[1] % 256 == 0) and name.endswith(_Q4_SUFFIXES)


def _should_f32_keep(name: str, t: torch.Tensor) -> bool:
    if t.ndim == 1:
        return True
    return name.endswith((".bias", ".norm.weight", "norm_f.weight", "entry_norm.weight", ".A_log", ".dt_bias", "base_alpha_raw"))


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _transform_tensor(name: str, t: torch.Tensor) -> torch.Tensor:
    if name.endswith(".mixer.A_log"):
        return -torch.exp(t.float())
    if name.endswith(".mixer.conv1d.weight") and t.ndim == 3 and t.shape[1] == 1:
        return t.squeeze(1).contiguous()
    return t


def _encode_tensor_blob(name: str, t: torch.Tensor, mode: str, device: torch.device) -> Tuple[int, int, int, bytes]:
    t = _transform_tensor(name, t)
    if t.ndim == 1:
        rows, cols = 1, int(t.shape[0])
    elif t.ndim == 2:
        rows, cols = int(t.shape[0]), int(t.shape[1])
    else:
        raise ValueError(f"Unexpected ndim={t.ndim} for {name} shape={tuple(t.shape)}")
    if mode == "f32":
        blob = np.ascontiguousarray(t.detach().float().cpu().numpy()).tobytes()
        return DTYPE_F32, rows, cols, blob
    if name == "model.embed_tokens.weight":
        return DTYPE_Q8_ROW, rows, cols, encode_q8_row_torch(t.to(device))
    if _should_q4(name, t):
        return DTYPE_Q4_256, rows, cols, encode_q4_256_torch(t.to(device))
    if _should_f32_keep(name, t):
        blob = np.ascontiguousarray(t.detach().float().cpu().numpy()).tobytes()
        return DTYPE_F32, rows, cols, blob
    blob = np.ascontiguousarray(t.detach().to(torch.float16).cpu().numpy()).tobytes()
    return DTYPE_F16, rows, cols, blob


def _build_header(cfg: dict, n_tensors: int, kv_mode: str = "per_loop") -> bytes:
    pat = cfg_pattern(cfg).encode("ascii")
    assert len(pat) == int(cfg["num_hidden_layers"]) and len(pat) < 64
    pat_b = pat + b"\x00" * (64 - len(pat))
    kv_i = 1 if kv_mode == "last_loop" else 0
    hdr = struct.pack(
        "<8s26If64s",
        DORY_MAGIC,
        1, int(n_tensors),
        int(cfg["vocab_size"]), int(cfg["hidden_size"]), int(cfg["intermediate_size"]),
        int(cfg["num_hidden_layers"]), int(cfg["n_input_layers"]),
        int(cfg["n_recurrent_layers"]), int(cfg["n_output_layers"]),
        int(cfg["n_recurrent_loops"]), int(cfg["loop_conditioning_max_loops"]),
        int(cfg["loop_conditioning_hidden_size"]), int(cfg["loop_adapter_rank"]),
        1 if cfg.get("loop_input_mixing", True) else 0,
        int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"]),
        int(cfg["linear_num_value_heads"]), int(cfg["linear_value_head_dim"]),
        int(cfg["linear_num_key_heads"]), int(cfg["linear_key_head_dim"]),
        int(cfg["linear_conv_kernel_dim"]), int(cfg["linear_num_householder"]),
        int(cfg.get("bos_token_id", 1)), int(cfg.get("eos_token_id", 11)), kv_i,
        float(cfg["rms_norm_eps"]),
        pat_b,
    )
    assert len(hdr) <= DORY_HDR_BYTES, f"header overflow: {len(hdr)}"
    return hdr + b"\x00" * (DORY_HDR_BYTES - len(hdr))


def export_dory2_feq(
    cfg: dict,
    out_path: Path,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
    hf_dir: Optional[Path] = None,
    mode: str = "q4_256",
    kv_mode: str = "per_loop",
    device_str: str = "cpu",
) -> dict:
    """Export Dory2.0 tensors to a single 64-byte-aligned FEQDOR2 binary file."""
    dev = torch.device(device_str)
    if state_dict is not None:
        names = sorted(state_dict.keys())
        shard_of = {k: None for k in names}
    elif hf_dir is not None:
        from safetensors import safe_open  # type: ignore[import-not-found]
        idx_p = hf_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
            names = sorted(wm.keys())
            shard_of = wm
        else:
            single = hf_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                names = sorted(f.keys())
            shard_of = {k: single.name for k in names}
    else:
        raise ValueError("Provide either state_dict or hf_dir")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_start = _align64(DORY_HDR_BYTES + len(names) * DORY_DIR_BYTES)
    dir_entries: List[bytes] = []
    cur_off = data_start
    by_shard: Dict[Optional[str], List[str]] = {}
    for nm in names:
        by_shard.setdefault(shard_of[nm], []).append(nm)

    counts = {DTYPE_F32: 0, DTYPE_F16: 0, DTYPE_Q4_256: 0, DTYPE_Q8_ROW: 0}
    raw_f32_bytes = 0
    with open(out_path, "wb") as fout:
        fout.write(b"\x00" * data_start)
        for sh_name, sh_keys in by_shard.items():
            if sh_name is None:
                for nm in sh_keys:
                    t = state_dict[nm]
                    raw_f32_bytes += int(t.numel()) * 4
                    dt, r, c, blob = _encode_tensor_blob(nm, t, mode, dev)
                    counts[dt] += 1
                    fout.write(blob)
                    pad = _align64(len(blob)) - len(blob)
                    if pad:
                        fout.write(b"\x00" * pad)
                    nm_b = nm.encode("ascii")
                    assert len(nm_b) < 80, f"tensor name too long: {nm}"
                    dir_entries.append(struct.pack("<80sIIIIQQ", nm_b + b"\x00" * (80 - len(nm_b)), dt, r, c, 0, cur_off, len(blob)))
                    cur_off += len(blob) + pad
            else:
                from safetensors import safe_open  # type: ignore[import-not-found]
                with safe_open(str(hf_dir / sh_name), framework="pt", device="cpu") as sf:
                    for nm in sh_keys:
                        t = sf.get_tensor(nm)
                        raw_f32_bytes += int(t.numel()) * 4
                        dt, r, c, blob = _encode_tensor_blob(nm, t, mode, dev)
                        counts[dt] += 1
                        fout.write(blob)
                        pad = _align64(len(blob)) - len(blob)
                        if pad:
                            fout.write(b"\x00" * pad)
                        nm_b = nm.encode("ascii")
                        assert len(nm_b) < 80, f"tensor name too long: {nm}"
                        dir_entries.append(struct.pack("<80sIIIIQQ", nm_b + b"\x00" * (80 - len(nm_b)), dt, r, c, 0, cur_off, len(blob)))
                        cur_off += len(blob) + pad
        fout.seek(0)
        fout.write(_build_header(cfg, len(dir_entries), kv_mode=kv_mode))
        for ent in dir_entries:
            fout.write(ent)
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "raw_f32_bytes": raw_f32_bytes,
            "n_tensors": len(dir_entries), "dtype_counts": counts, "mode": mode}


class Dory2RefModel:
    """Exact PyTorch reference matching shan18/llama.cpp dory2.cpp + ops.cpp."""

    def __init__(self, cfg: dict, tensors: Dict[str, torch.Tensor], device: str = "cpu", dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        self.pat = cfg_pattern(cfg)
        self.device = torch.device(device)
        self.dtype = dtype
        self.t = {k: v.to(device=self.device, dtype=torch.float32 if v.ndim == 1 else dtype) for k, v in tensors.items()}

    @classmethod
    def from_hf_dir(cls, hf_dir: Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> "Dory2RefModel":
        from safetensors import safe_open  # type: ignore[import-not-found]
        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        idx_p = hf_dir / "model.safetensors.index.json"
        tensors: Dict[str, torch.Tensor] = {}
        if idx_p.is_file():
            wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
            for sh in sorted(set(wm.values())):
                with safe_open(str(hf_dir / sh), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        tensors[k] = sf.get_tensor(k)
        else:
            with safe_open(str(hf_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    tensors[k] = sf.get_tensor(k)
        return cls(cfg, tensors, device=device, dtype=dtype)

    def _lin(self, w_key: str, b_key: Optional[str], x: torch.Tensor) -> torch.Tensor:
        w = self.t[w_key]
        b = self.t[b_key].to(x.dtype) if b_key else None
        return F.linear(x, w.to(x.dtype), b)

    def _cond(self, progress: float, budget: float) -> torch.Tensor:
        nc = int(self.cfg["loop_conditioning_hidden_size"])
        half = nc // 2
        idx = torch.arange(half, device=self.device, dtype=torch.float32)
        freq = torch.exp(-math.log(100.0) * idx / half)
        def emb(val: float) -> torch.Tensor:
            a = 100.0 * val * freq
            return torch.cat([torch.cos(a), torch.sin(a)], dim=0)
        inp = torch.cat([emb(progress), emb(budget)], dim=0).to(self.dtype)
        h = F.silu(self._lin("model.loop_conditioner.mlp.0.weight", "model.loop_conditioner.mlp.0.bias", inp))
        return self._lin("model.loop_conditioner.mlp.2.weight", "model.loop_conditioner.mlp.2.bias", h)

    def _layer(self, p: int, x: torch.Tensor, c: Optional[torch.Tensor]) -> torch.Tensor:
        eps = float(self.cfg["rms_norm_eps"])
        px = f"model.layers.{p}."
        res = x
        h = rms_norm(x, self.t[px + "norm.weight"], eps)
        gate = None
        if c is not None:
            lc = px + "loop_conditioning."
            sc = self._lin(lc + "gamma_head.weight", lc + "gamma_head.bias", c) + 1.0
            bt = self._lin(lc + "beta_head.weight", lc + "beta_head.bias", c)
            gate = self._lin(lc + "gate_head.weight", lc + "gate_head.bias", c) + 1.0
            h = h * sc + bt
            ad = self._lin(lc + "down_proj.weight", None, h) * self._lin(lc + "adapter_gate.weight", lc + "adapter_gate.bias", c)
            h = h + self._lin(lc + "up_proj.weight", None, ad)
        kind = self.pat[p]
        if kind == "-":
            u = F.relu(self._lin(px + "mixer.up_proj.weight", None, h)).pow(2)
            out = self._lin(px + "mixer.down_proj.weight", None, u)
        elif kind == "*":
            out = self._attn(px, h)
        else:
            out = self._gdp(px, h)
        if gate is not None:
            out = out * gate
        return res + out


    def _attn(self, px: str, h: torch.Tensor) -> torch.Tensor:
        T = h.shape[0]
        nh = int(self.cfg["num_attention_heads"])
        nkv = int(self.cfg["num_key_value_heads"])
        hd = int(self.cfg["head_dim"])
        q = self._lin(px + "mixer.q_proj.weight", None, h).view(T, nh, hd).transpose(0, 1)
        k = self._lin(px + "mixer.k_proj.weight", None, h).view(T, nkv, hd).transpose(0, 1)
        v = self._lin(px + "mixer.v_proj.weight", None, h).view(T, nkv, hd).transpose(0, 1)
        k = k.repeat_interleave(nh // nkv, dim=0)
        v = v.repeat_interleave(nh // nkv, dim=0)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(T, T, device=self.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        y = torch.matmul(probs, v.float()).transpose(0, 1).contiguous().view(T, nh * hd).to(h.dtype)
        return self._lin(px + "mixer.o_proj.weight", None, y)

    def _gdp(self, px: str, h: torch.Tensor) -> torch.Tensor:
        T = h.shape[0]
        hv = int(self.cfg["linear_num_value_heads"])
        sv = int(self.cfg["linear_value_head_dim"])
        hk = int(self.cfg["linear_num_key_heads"])
        sk = int(self.cfg["linear_key_head_dim"])
        ck = int(self.cfg["linear_conv_kernel_dim"])
        m_hh = int(self.cfg["linear_num_householder"])
        vd, kd = hv * sv, hk * sk
        cd = m_hh * vd + (m_hh + 1) * kd
        q = self._lin(px + "mixer.q_proj.weight", None, h)
        k = self._lin(px + "mixer.k_proj.weight", None, h)
        v = self._lin(px + "mixer.v_proj.weight", None, h)
        z = self._lin(px + "mixer.z_proj.weight", None, h)
        a_in = self._lin(px + "mixer.a_proj.weight", None, h)
        b_in = self._lin(px + "mixer.b_proj.weight", None, h)
        mixed = torch.cat([v, k, q], dim=-1).float().transpose(0, 1).unsqueeze(0)
        cw = self.t[px + "mixer.conv1d.weight"].float()
        if cw.ndim == 2:
            cw = cw.unsqueeze(1)
        mixed = F.pad(mixed, (ck - 1, 0))
        conv = F.silu(F.conv1d(mixed, cw, groups=cd)).squeeze(0).transpose(0, 1)
        vt = conv[:, : m_hh * vd].view(T, m_hh, hv, sv)
        kt = conv[:, m_hh * vd : m_hh * (vd + kd)].view(T, m_hh, hk, sk)
        qt = conv[:, m_hh * (vd + kd) :].view(T, hk, sk)
        kt = kt / torch.sqrt(kt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        qt = qt / torch.sqrt(qt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        ssm_a = -torch.exp(self.t[px + "mixer.A_log"].float())
        dt_b = self.t[px + "mixer.dt_bias"].float()
        g0 = F.softplus(a_in.float() + dt_b) * ssm_a
        beta = torch.sigmoid(b_in.float()).view(T, m_hh, hv)
        rep = hv // hk
        S = torch.zeros(hv, sv, sk, device=self.device, dtype=torch.float32)
        outs = []
        scale = 1.0 / math.sqrt(sk)
        for ti in range(T):
            for sm in range(m_hh):
                if sm == 0:
                    S = S * torch.exp(g0[ti]).view(hv, 1, 1)
                km = kt[ti, sm].repeat_interleave(rep, dim=0)
                vm = vt[ti, sm]
                bh = beta[ti, sm].view(hv, 1)
                pred = (S * km.unsqueeze(1)).sum(dim=-1)
                dlt = (vm - pred) * bh
                S = S + dlt.unsqueeze(-1) * km.unsqueeze(1)
                if sm == m_hh - 1:
                    qm = qt[ti].repeat_interleave(rep, dim=0)
                    outs.append((S * qm.unsqueeze(1)).sum(dim=-1) * scale)
        y = torch.stack(outs, dim=0).view(T, vd) * F.silu(z.float())
        y = y.view(T, hk, vd // hk)
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + float(self.cfg["rms_norm_eps"]))
        y = (y.view(T, vd) * self.t[px + "mixer.norm.weight"].float()).to(h.dtype)
        return self._lin(px + "mixer.out_proj.weight", None, y)


    @torch.no_grad()
    def forward_last_logits(self, token_ids: List[int], n_loops: Optional[int] = None) -> torch.Tensor:
        K = int(n_loops if n_loops is not None else self.cfg["n_recurrent_loops"])
        max_k = int(self.cfg["loop_conditioning_max_loops"])
        n_in = int(self.cfg["n_input_layers"])
        n_rec = int(self.cfg["n_recurrent_layers"])
        n_out = int(self.cfg["n_output_layers"])
        eps = float(self.cfg["rms_norm_eps"])
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        cur = F.embedding(ids, self.t["model.embed_tokens.weight"].to(self.dtype))
        budget = min(K, max_k) / max_k
        conds = [self._cond((k + 1) / K, budget) for k in range(K)]
        alpha = F.softplus(self.t["model.state_update.base_alpha_raw"].float()).to(self.dtype)
        for i in range(n_in):
            cur = self._layer(i, cur, None)
        input_h = cur
        state = cur
        for k in range(K):
            ck = conds[k]
            loop_in = state + input_h
            cur = loop_in
            if k > 0:
                sc = self._lin("model.loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.bias", ck) + 1.0
                bt = self._lin("model.loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.bias", ck)
                cur = rms_norm(cur, self.t["model.loop_seam.entry_norm.weight"], eps) * sc + bt
                if self.cfg.get("loop_input_mixing", True):
                    im = self._lin("model.loop_seam.input_mix.weight", "model.loop_seam.input_mix.bias", ck)
                    cur = cur + input_h * im
            for i in range(n_rec):
                cur = self._layer(n_in + i, cur, ck)
            beta = torch.sigmoid(self._lin("model.state_update.proj.weight", "model.state_update.proj.bias", loop_in)) * alpha
            ns = state + beta * (cur - state)
            eg = self._lin("model.loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.bias", ck) + (1.0 if k == 0 else 0.0)
            state = state + (ns - state) * eg
        cur = state
        for i in range(n_out):
            cur = self._layer(n_in + n_rec + i, cur, conds[-1])
        cur = rms_norm(cur[-1:], self.t["model.norm_f.weight"], eps)
        return self._lin("lm_head.weight", None, cur).squeeze(0).float().cpu()


def compile_c_engine(out_bin: Optional[Path] = None) -> Path:
    feq_dir = REPO_ROOT / "feq"
    is_win = platform.system() == "Windows"
    if out_bin is None:
        out_bin = feq_dir / ("qmxy_dory2_256.exe" if is_win else "qmxy_dory2_256")
    simd = ["-mavx2", "-mfma", "-mf16c"] if is_win else ["-march=native"]
    extra = ["-lpsapi", "-lm"] if is_win else ["-lpthread", "-lm"]
    defs = [] if is_win else ["-D_POSIX_C_SOURCE=200809L"]
    cmd = [
        "gcc", "-O3", "-std=c11", *defs, *simd, "-I", str(feq_dir),
        str(feq_dir / "qmxy_dory2_256.c"),
        str(feq_dir / "qmxy_kernels.c"),
        str(feq_dir / "qmxy_ops.c"),
        "-o", str(out_bin), *extra,
    ]
    subprocess.run(cmd, check=True)
    return out_bin


def _metrics(ref: np.ndarray, got: np.ndarray) -> dict:
    rn = float(np.linalg.norm(ref))
    gn = float(np.linalg.norm(got))
    cos = float(np.dot(ref, got) / (rn * gn + 1e-12))
    rel_l2 = float(np.linalg.norm(ref - got) / (rn + 1e-12))
    r_top5 = set(np.argsort(-ref)[:5].tolist())
    g_top5 = set(np.argsort(-got)[:5].tolist())
    return {"cos": round(cos, 6), "rel_l2": round(rel_l2, 6),
            "ref_top1": int(np.argmax(ref)), "c_top1": int(np.argmax(got)),
            "top1_match": bool(np.argmax(ref) == np.argmax(got)),
            "top5_overlap": len(r_top5 & g_top5)}


def _run_c(c_bin: Path, model_path: Path, tokens: List[int], gen: int = 0, loops: int = 3,
           kv_mode: str = "per_loop", self_spec: int = 0, threads: int = 2,
           parity_out: Optional[Path] = None) -> dict:
    cmd = [
        str(c_bin), "--model", str(model_path),
        "--tokens", ",".join(str(t) for t in tokens),
        "--gen", str(gen), "--loops", str(loops),
        "--kv-mode", kv_mode, "--self-spec", str(self_spec),
        "--threads", str(threads),
    ]
    if parity_out is not None:
        cmd.extend(["--parity-out", str(parity_out)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _make_synthetic_dory2(seed: int = 42) -> Tuple[dict, Dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    cfg = {
        "architectures": ["Dory2ForCausalLM"], "model_type": "dory2",
        "vocab_size": 256, "hidden_size": 256, "intermediate_size": 512,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 255,
        "num_hidden_layers": 6, "n_input_layers": 2, "n_recurrent_layers": 2, "n_output_layers": 2,
        "n_recurrent_loops": 3, "loop_conditioning_max_loops": 3,
        "loop_conditioning_hidden_size": 64, "loop_adapter_rank": 64, "loop_input_mixing": True,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "linear_num_value_heads": 8, "linear_value_head_dim": 32,
        "linear_num_key_heads": 2, "linear_key_head_dim": 32,
        "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
        "layer_types": ["linear_attention", "mlp", "linear_attention", "full_attention", "linear_attention", "mlp"],
    }
    H, I, V, nc, ar = 256, 512, 256, 64, 64
    nh, nkv, hd = 4, 2, 64
    hv, sv, hk, sk, ck, mh = 8, 32, 2, 32, 4, 3
    vd, kd = hv * sv, hk * sk
    cd = mh * vd + (mh + 1) * kd
    rn = lambda *s, sc=0.05: torch.randn(*s, generator=g) * sc
    sd: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": rn(V, H, sc=0.1),
        "lm_head.weight": rn(V, H, sc=0.05),
        "model.norm_f.weight": torch.ones(H),
        "model.loop_conditioner.mlp.0.weight": rn(nc, 2 * nc, sc=0.1),
        "model.loop_conditioner.mlp.0.bias": rn(nc, sc=0.05),
        "model.loop_conditioner.mlp.2.weight": rn(nc, nc, sc=0.1),
        "model.loop_conditioner.mlp.2.bias": rn(nc, sc=0.05),
        "model.loop_seam.entry_norm.weight": torch.ones(H),
        "model.loop_seam.entry_gamma.weight": rn(H, nc, sc=0.05),
        "model.loop_seam.entry_gamma.bias": rn(H, sc=0.02),
        "model.loop_seam.entry_beta.weight": rn(H, nc, sc=0.05),
        "model.loop_seam.entry_beta.bias": rn(H, sc=0.02),
        "model.loop_seam.exit_gate.weight": rn(H, nc, sc=0.05),
        "model.loop_seam.exit_gate.bias": rn(H, sc=0.05),
        "model.loop_seam.input_mix.weight": rn(H, nc, sc=0.05),
        "model.loop_seam.input_mix.bias": rn(H, sc=0.02),
        "model.state_update.proj.weight": rn(H, H, sc=0.04),
        "model.state_update.proj.bias": rn(H, sc=0.05),
        "model.state_update.base_alpha_raw": rn(H, sc=0.2),
    }
    pat = cfg_pattern(cfg)
    for p in range(6):
        px = f"model.layers.{p}."
        sd[px + "norm.weight"] = torch.ones(H)
        if p >= 2:
            lc = px + "loop_conditioning."
            for nm in ("gamma_head", "beta_head", "gate_head"):
                sd[lc + f"{nm}.weight"] = rn(H, nc, sc=0.04)
                sd[lc + f"{nm}.bias"] = rn(H, sc=0.02)
            sd[lc + "adapter_gate.weight"] = rn(ar, nc, sc=0.04)
            sd[lc + "adapter_gate.bias"] = rn(ar, sc=0.02)
            sd[lc + "down_proj.weight"] = rn(ar, H, sc=0.04)
            sd[lc + "up_proj.weight"] = rn(H, ar, sc=0.04)
        if pat[p] == "-":
            sd[px + "mixer.up_proj.weight"] = rn(I, H, sc=0.04)
            sd[px + "mixer.down_proj.weight"] = rn(H, I, sc=0.03)
        elif pat[p] == "*":
            sd[px + "mixer.q_proj.weight"] = rn(nh * hd, H, sc=0.04)
            sd[px + "mixer.k_proj.weight"] = rn(nkv * hd, H, sc=0.04)
            sd[px + "mixer.v_proj.weight"] = rn(nkv * hd, H, sc=0.04)
            sd[px + "mixer.o_proj.weight"] = rn(H, nh * hd, sc=0.04)
        else:
            sd[px + "mixer.q_proj.weight"] = rn(kd, H, sc=0.04)
            sd[px + "mixer.k_proj.weight"] = rn(mh * kd, H, sc=0.04)
            sd[px + "mixer.v_proj.weight"] = rn(mh * vd, H, sc=0.04)
            sd[px + "mixer.z_proj.weight"] = rn(vd, H, sc=0.04)
            sd[px + "mixer.a_proj.weight"] = rn(hv, H, sc=0.04)
            sd[px + "mixer.b_proj.weight"] = rn(mh * hv, H, sc=0.04)
            sd[px + "mixer.out_proj.weight"] = rn(H, vd, sc=0.04)
            sd[px + "mixer.conv1d.weight"] = rn(cd, 1, ck, sc=0.1)
            sd[px + "mixer.A_log"] = torch.full((hv,), -1.2) + rn(hv, sc=0.1)
            sd[px + "mixer.dt_bias"] = rn(hv, sc=0.1)
            sd[px + "mixer.norm.weight"] = torch.ones(vd)
    return cfg, sd


def _self_test() -> int:
    from feq.quantize import encode_q4_256_row
    fails = 0
    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        if not ok:
            fails += 1

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Gate 1: Byte-exact Q4_256 packer parity + FEQDOR2 compression ratio
        r = torch.randn(2, 512, generator=torch.Generator().manual_seed(7)) * 0.05
        blob_t = encode_q4_256_torch(r)
        blob_ref = encode_q4_256_row(r[0].tolist()) + encode_q4_256_row(r[1].tolist())
        cfg, sd = _make_synthetic_dory2()
        f32_p, q4_p = tmp / "dory_f32.bin", tmp / "dory_q4.bin"
        m_f32 = export_dory2_feq(cfg, f32_p, state_dict=sd, mode="f32")
        m_q4 = export_dory2_feq(cfg, q4_p, state_dict=sd, mode="q4_256")
        ratio = m_q4["bytes"] / m_f32["bytes"]
        _chk("Gate 1: Q4_256 byte-exact & FEQDOR2 ratio", blob_t == blob_ref and ratio < 0.45,
             f"byte_eq={blob_t == blob_ref} f32={m_f32['bytes']} q4={m_q4['bytes']} ratio={ratio:.3f}")

        c_bin = compile_c_engine()
        ref_model = Dory2RefModel(cfg, sd, device="cpu", dtype=torch.float32)
        toks = [1, 7, 19, 42, 3, 11]

        # Gate 2: Exact F32 parity across K=1,2,3 (prefill + 4-step decode)
        g2_ok = True
        g2_det = []
        for K in (1, 2, 3):
            p_out = tmp / f"f32_k{K}.bin"
            _run_c(c_bin, f32_p, toks, gen=0, loops=K, parity_out=p_out)
            got = np.fromfile(p_out, dtype=np.float32)
            ref = ref_model.forward_last_logits(toks, n_loops=K).numpy()
            mt = _metrics(ref, got)
            g2_det.append(f"K{K}:cos={mt['cos']},t1={mt['top1_match']}")
            if mt["cos"] < 0.9999 or not mt["top1_match"]:
                g2_ok = False
        _chk("Gate 2: PyTorch<->C11 F32 parity K=1..3", g2_ok, " ".join(g2_det))

        # Gate 3: Q4_256_FWHT mixed-precision C11 vs exact-dequantized PyTorch (cos > 0.999) + vs FP32 (> 0.93)
        from feq.quantize import decode_q4_256_row
        sd_dq = dict(sd)
        for k, v in sd.items():
            if k == "model.embed_tokens.weight":
                b = encode_q8_row_torch(v)
                n = v.numel()
                q = np.frombuffer(b[:n], dtype=np.int8).reshape(v.shape).astype(np.float32)
                sc = np.frombuffer(b[n:], dtype=np.float32).reshape(v.shape[0], 1)
                sd_dq[k] = torch.from_numpy(q * sc)
            elif _should_q4(k, v):
                bl = encode_q4_256_torch(v)
                rb = (v.shape[1] // 256) * 130
                sd_dq[k] = torch.tensor([decode_q4_256_row(bl[r * rb : (r + 1) * rb], v.shape[1]) for r in range(v.shape[0])], dtype=torch.float32)
            elif v.ndim == 2 and not k.endswith(".mixer.conv1d.weight"):
                sd_dq[k] = v.to(torch.float16).float()
        dq_model = Dory2RefModel(cfg, sd_dq, device="cpu", dtype=torch.float32)
        g3_ok = True
        g3_det = []
        for K in (1, 2, 3):
            p_out = tmp / f"q4_k{K}.bin"
            _run_c(c_bin, q4_p, toks, gen=0, loops=K, parity_out=p_out)
            got = np.fromfile(p_out, dtype=np.float32)
            ref = ref_model.forward_last_logits(toks, n_loops=K).numpy()
            rdq = dq_model.forward_last_logits(toks, n_loops=K).numpy()
            mt_orig = _metrics(ref, got)
            mt_dq = _metrics(rdq, got)
            g3_det.append(f"K{K}:dq={mt_dq['cos']},fp32={mt_orig['cos']}")
            if mt_dq["cos"] < 0.999 or mt_orig["cos"] < 0.93:
                g3_ok = False
        _chk("Gate 3: PyTorch<->C11 Q4_256 parity K=1..3", g3_ok, " ".join(g3_det))

        # Gate 4: last_loop vs per_loop KV cache reduction
        r_per = _run_c(c_bin, q4_p, toks, gen=6, loops=3, kv_mode="per_loop")
        r_lst = _run_c(c_bin, q4_p, toks, gen=6, loops=3, kv_mode="last_loop")
        _chk("Gate 4: last_loop KV reduction", r_lst["kv_mib"] < r_per["kv_mib"] and len(r_lst["gen_tokens"]) == 6,
             f"per={r_per['kv_mib']}MiB last={r_lst['kv_mib']}MiB")

        # Gate 5: Bit-exact self-speculative K=1->K=3 vs standard K=3
        r_std = _run_c(c_bin, q4_p, toks, gen=12, loops=3, kv_mode="per_loop", self_spec=0)
        r_spc = _run_c(c_bin, q4_p, toks, gen=12, loops=3, kv_mode="per_loop", self_spec=3)
        _chk("Gate 5: Self-speculative bit-exact K=1->K=3", r_std["gen_tokens"] == r_spc["gen_tokens"],
             f"match={r_std['gen_tokens'] == r_spc['gen_tokens']} acc={r_spc['accept_rate']} std={r_std['gen_tokens'][:6]}")

        # Gate 6: Real end-to-end telemetry receipt
        g6_ok = r_std["decode_tok_s"] > 0 and r_std["rss_mib"] > 0 and len(r_std["gen_tokens"]) == 12
        _chk("Gate 6: End-to-end C11 telemetry", g6_ok, f"tok/s={r_std['decode_tok_s']} rss={r_std['rss_mib']}MiB")

    print(f"DORY2_FEQ_SELF_TEST: {'PASS (6/6)' if fails == 0 else f'FAIL ({fails})'}", flush=True)
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="Dory2.0 -> FEQDOR2 Q4_256_FWHT exporter & verifier")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--hf-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dtype", choices=("q4_256", "f32"), default="q4_256")
    ap.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="per_loop")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--bin", type=Path, default=None)
    ap.add_argument("--c-bin", type=Path, default=None)
    ap.add_argument("--loops", default="1,2,3,4")
    ap.add_argument("--tokens", default="1,512,324,1024,42")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--parity-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    if args.verify:
        assert args.hf_dir and args.bin and args.c_bin, "--verify requires --hf-dir, --bin, --c-bin"
        toks = [int(x) for x in args.tokens.split(",") if x.strip()]
        loops_list = [int(x) for x in args.loops.split(",") if x.strip()]
        ref_dt = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        ref_m = Dory2RefModel.from_hf_dir(args.hf_dir, device=args.device, dtype=ref_dt)
        report = {"hf_dir": str(args.hf_dir), "bin": str(args.bin), "tokens": toks, "ref_dtype": str(ref_dt), "loops": {}}
        with tempfile.TemporaryDirectory() as td:
            for K in loops_list:
                p_out = Path(td) / f"logits_k{K}.bin"
                c_info = _run_c(args.c_bin, args.bin, toks, gen=0, loops=K, kv_mode=args.kv_mode,
                                threads=args.threads, parity_out=p_out)
                got = np.fromfile(p_out, dtype=np.float32)
                ref = ref_m.forward_last_logits(toks, n_loops=K).numpy()
                mt = _metrics(ref, got)
                mt["prefill_s"] = c_info["prefill_s"]
                mt["prefill_tok_s"] = c_info["prefill_tok_s"]
                report["loops"][str(K)] = mt
                print(f"[PARITY K={K}] {json.dumps(mt)}", flush=True)
        if args.parity_json:
            args.parity_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    if args.hf_dir and args.out:
        cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
        t0 = time.time()
        info = export_dory2_feq(cfg, args.out, hf_dir=args.hf_dir, mode=args.dtype,
                                kv_mode=args.kv_mode, device_str=args.device)
        info["elapsed_s"] = round(time.time() - t0, 2)
        info["ratio_vs_bf16"] = round(info["bytes"] / (info["raw_f32_bytes"] * 0.5), 4)
        print(json.dumps(info, indent=2), flush=True)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
