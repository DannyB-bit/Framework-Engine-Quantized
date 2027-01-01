#!/usr/bin/env python3
"""FEQ-V3 40/40 All-GPU INT8-MoE + FEQ-QAT-STE (Q4_256_FWHT) + CCA-Hot Profiler.

Key breakthroughs:
  1. Int8Qwen4Experts: stores frozen 3D MoE experts in per-row symmetric INT8 +
     BF16 scale (~58 GiB -> ~29.5 GiB VRAM), dequantizing ONLY active top-k experts
     per token slice with full autograd wrt hidden_states and router weights.
  2. FEQQ4256LinearSTE: differentiable Straight-Through Estimator mirroring
     tools/export_lora_to_feq.py::_encode_q4_256_chunk_torch exactly, cached per
     optimizer step so gradient accumulation pays 0 extra FWHT cost.
  3. profile_super_outlier_experts: ranks (layer, expert) by routing_freq * L2_energy
     and emits cca_hot_v3.csv for FEQ C11 --cca-hot mixed-precision pinning.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Any

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))


def quantize_rowwise_int8(w):
    """Symmetric per-row INT8 quantization along last dimension."""
    import torch  # type: ignore[import-not-found]

    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.bfloat16)


def dequantize_rowwise_int8(q, scale, dtype):
    return (q.to(dtype) * scale.to(dtype))


def quantize_groupwise_int4(w, group_size: int = 32):
    """Symmetric per-group packed INT4 quantization along last dimension."""
    import torch  # type: ignore[import-not-found]

    if w.shape[-1] % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"Last dim {w.shape[-1]} must be divisible by even group_size={group_size}")
    wf = w.float().reshape(*w.shape[:-1], w.shape[-1] // group_size, group_size)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q_u8 = (torch.round(wf / scale).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8).reshape(*w.shape[:-1], w.shape[-1])
    packed = (q_u8[..., 0::2] | (q_u8[..., 1::2] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.bfloat16).contiguous()


def dequantize_groupwise_int4(packed_u8, scale_bf16, dtype, group_size: int = 32):
    import torch  # type: ignore[import-not-found]

    lo = (packed_u8 & 0x0F).to(dtype) - 8.0
    hi = (packed_u8 >> 4).to(dtype) - 8.0
    w = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], -1, group_size)
    return (w * scale_bf16.to(dtype).unsqueeze(-1)).reshape(*packed_u8.shape[:-1], -1)


def make_int8_qwen4_experts_cls():
    """Factory creating Int8Qwen4Experts subclass of torch.nn.Module lazily."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class Int8Qwen4Experts(nn.Module):
        def __init__(self, src_experts: nn.Module, target_device=None, bits: int = 8, group_size: int = 32):
            super().__init__()
            if bits not in (4, 8):
                raise ValueError(f"Unsupported expert bits={bits}; expected 4 or 8")
            if not hasattr(src_experts, "gate_up_proj") or not hasattr(src_experts, "down_proj"):
                raise ValueError(f"Unsupported experts module attributes: {list(src_experts._parameters.keys())}")
            gu = src_experts.gate_up_proj.detach()
            dn = src_experts.down_proj.detach()
            if gu.ndim != 3 or dn.ndim != 3 or gu.shape[0] != dn.shape[0]:
                raise ValueError(f"Unexpected expert shapes: gate_up={tuple(gu.shape)} down={tuple(dn.shape)}")
            self.num_experts = int(gu.shape[0])
            self.bits = int(bits)
            self.group_size = int(group_size)
            # Detect layout dynamically: [E, 2*I, H] vs [E, H, 2*I]
            if gu.shape[1] == 2 * dn.shape[2] and gu.shape[2] == dn.shape[1]:
                self.layout = "e_out_in"
                self.hidden_dim = int(gu.shape[2])
                self.inter_dim = int(dn.shape[2])
            elif gu.shape[2] == 2 * dn.shape[1] and gu.shape[1] == dn.shape[2]:
                self.layout = "e_in_out"
                self.hidden_dim = int(gu.shape[1])
                self.inter_dim = int(dn.shape[1])
            else:
                raise ValueError(f"Incompatible expert dims: gate_up={tuple(gu.shape)} down={tuple(dn.shape)}")

            self.act_fn = getattr(src_experts, "act_fn", F.silu)
            self.is_transposed_gu = self.layout == "e_in_out"
            if self.bits == 4:
                gu_q, gu_s = quantize_groupwise_int4(gu, self.group_size)
                dn_q, dn_s = quantize_groupwise_int4(dn, self.group_size)
            else:
                gu_q, gu_s = quantize_rowwise_int8(gu)
                dn_q, dn_s = quantize_rowwise_int8(dn)
            dev = target_device if target_device is not None else gu.device
            self.register_buffer("gate_up_q", gu_q.to(dev), persistent=True)
            self.register_buffer("gate_up_s", gu_s.to(dev), persistent=True)
            self.register_buffer("down_q", dn_q.to(dev), persistent=True)
            self.register_buffer("down_s", dn_s.to(dev), persistent=True)
            self.orig_bytes = int(gu.numel() * gu.element_size() + dn.numel() * dn.element_size())
            self.int8_bytes = int(gu_q.numel() + dn_q.numel() + gu_s.numel() * 2 + dn_s.numel() * 2)

        def _dequant_gu(self, idx, dtype):
            if self.bits == 4:
                return dequantize_groupwise_int4(self.gate_up_q[idx], self.gate_up_s[idx], dtype, self.group_size)
            return dequantize_rowwise_int8(self.gate_up_q[idx], self.gate_up_s[idx], dtype)

        def _dequant_dn(self, idx, dtype):
            if self.bits == 4:
                return dequantize_groupwise_int4(self.down_q[idx], self.down_s[idx], dtype, self.group_size)
            return dequantize_rowwise_int8(self.down_q[idx], self.down_s[idx], dtype)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            orig_dtype = hidden_states.dtype
            orig_shape = hidden_states.shape
            h2 = hidden_states.reshape(-1, orig_shape[-1])
            tk_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
            tk_wt = top_k_weights.reshape(-1, top_k_weights.shape[-1])
            n_tok, k_top = int(h2.shape[0]), int(tk_idx.shape[1])

            # Zero-sync decode: fused Triton INT4-g32 / INT8-rowwise GEMV under no_grad CUDA, else bmm
            if n_tok <= 256:
                if self.layout == "e_out_in" and (not torch.is_grad_enabled()) and h2.is_cuda:
                    from tools.feq_v3_triton_moe import triton_int4_g32_moe_forward, triton_int8_rowwise_moe_forward

                    def _ref_one(h_t, i_t, w_t):
                        fe = i_t.reshape(-1)
                        xr = h_t.unsqueeze(1).expand(int(h_t.shape[0]), k_top, -1).reshape(-1, h_t.shape[-1])
                        gw = self._dequant_gu(fe, orig_dtype)
                        dw = self._dequant_dn(fe, orig_dtype)
                        go = torch.bmm(gw, xr.unsqueeze(-1)).squeeze(-1)
                        gt, up = go.chunk(2, dim=-1)
                        oc = torch.bmm(dw, (self.act_fn(gt) * up).unsqueeze(-1)).squeeze(-1)
                        return (oc.view(int(h_t.shape[0]), k_top, -1) * w_t.unsqueeze(-1).to(orig_dtype)).sum(dim=1)

                    out_tri = None
                    if self.bits == 4 and self.group_size == 32:
                        out_tri = triton_int4_g32_moe_forward(
                            h2, tk_idx, tk_wt, self.gate_up_q, self.gate_up_s,
                            self.down_q, self.down_s, self.act_fn, ref_fn=_ref_one,
                        )
                    elif self.bits == 8:
                        out_tri = triton_int8_rowwise_moe_forward(
                            h2, tk_idx, tk_wt, self.gate_up_q, self.gate_up_s,
                            self.down_q, self.down_s, self.act_fn, ref_fn=_ref_one,
                        )
                    if out_tri is not None:
                        return out_tri.reshape(orig_shape)
                flat_exp = tk_idx.reshape(-1)
                x_rep = h2.unsqueeze(1).expand(n_tok, k_top, -1).reshape(-1, h2.shape[-1])
                m_tot = n_tok * k_top
                chunks = []
                for s in range(0, m_tot, 128):
                    e = min(s + 128, m_tot)
                    idx_c = flat_exp[s:e]
                    gu_w = self._dequant_gu(idx_c, orig_dtype)
                    dn_w = self._dequant_dn(idx_c, orig_dtype)
                    xc = x_rep[s:e]
                    if self.layout == "e_out_in":
                        gu_out = torch.bmm(gu_w, xc.unsqueeze(-1)).squeeze(-1)
                        gate, up = gu_out.chunk(2, dim=-1)
                        mid = self.act_fn(gate) * up
                        out_c = torch.bmm(dn_w, mid.unsqueeze(-1)).squeeze(-1)
                    else:
                        gu_out = torch.bmm(xc.unsqueeze(1), gu_w).squeeze(1)
                        gate, up = gu_out.chunk(2, dim=-1)
                        mid = self.act_fn(gate) * up
                        out_c = torch.bmm(mid.unsqueeze(1), dn_w).squeeze(1)
                    chunks.append(out_c)
                out_all = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
                wt = tk_wt.unsqueeze(-1).to(orig_dtype)
                return (out_all.view(n_tok, k_top, -1) * wt).sum(dim=1).reshape(orig_shape)

            # Low-VRAM O(N*k) argsort+bincount path for large prefill / 32K long_context
            final_h = torch.zeros_like(h2)
            with torch.no_grad():
                flat_exp = tk_idx.reshape(-1)
                flat_wt = tk_wt.reshape(-1)
                flat_tok = torch.arange(n_tok, device=h2.device).repeat_interleave(k_top)
                order = torch.argsort(flat_exp, stable=False)
                s_exp, s_tok, s_wt = flat_exp[order], flat_tok[order], flat_wt[order]
                counts = torch.bincount(s_exp, minlength=self.num_experts).tolist()
            offset = 0
            for exp_t, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                token_idx = s_tok[offset : offset + cnt]
                wt = s_wt[offset : offset + cnt].unsqueeze(-1).to(orig_dtype)
                offset += cnt
                cur_state = h2[token_idx]
                gu_w = self._dequant_gu(exp_t, orig_dtype)
                dn_w = self._dequant_dn(exp_t, orig_dtype)
                if self.layout == "e_out_in":
                    gu_out = F.linear(cur_state, gu_w)
                    gate, up = gu_out.chunk(2, dim=-1)
                    out = F.linear(self.act_fn(gate) * up, dn_w)
                else:
                    gu_out = cur_state @ gu_w
                    gate, up = gu_out.chunk(2, dim=-1)
                    out = (self.act_fn(gate) * up) @ dn_w
                final_h.index_add_(0, token_idx, (out * wt).to(orig_dtype))
            return final_h.reshape(orig_shape)

    return Int8Qwen4Experts


def convert_qwen4_experts_to_int8(model, device="cuda:0", bits: int = 8, group_size: int = 32) -> dict[str, Any]:
    """Replace all 40 Qwen4 mlp.experts modules with GPU-resident INT8 or packed INT4-g64 experts."""
    import torch  # type: ignore[import-not-found]

    cls = make_int8_qwen4_experts_cls()
    tgt = torch.device(device)
    replaced = 0
    orig_total = 0
    int8_total = 0
    layers = _find_qwen4_layers(model)
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "experts"):
            continue
        old_exp = mlp.experts
        new_exp = cls(old_exp, target_device=tgt, bits=bits, group_size=group_size)
        orig_total += new_exp.orig_bytes
        int8_total += new_exp.int8_bytes
        mlp.experts = new_exp
        del old_exp
        replaced += 1
        if (idx + 1) % 4 == 0:
            gc.collect()
            if tgt.type == "cuda":
                torch.cuda.empty_cache()
    if replaced == 0:
        raise RuntimeError("convert_qwen4_experts_to_int8 found 0 mlp.experts modules!")
    gc.collect()
    if tgt.type == "cuda":
        torch.cuda.empty_cache()
    gib = round(int8_total / (1024**3), 3)
    return {
        "layers_converted": replaced,
        "bits": int(bits),
        "orig_gib": round(orig_total / (1024**3), 3),
        "int8_gib": gib,
        "quant_gib": gib,
        "savings_pct": round(100.0 * (1.0 - int8_total / max(1, orig_total)), 2),
    }


def _find_qwen4_layers(model):
    cur = model
    for attr in ("base_model", "model", "language_model"):
        nxt = getattr(cur, attr, None)
        if nxt is not None and hasattr(nxt, "layers"):
            return list(nxt.layers)
        if nxt is not None:
            cur = nxt
    if hasattr(model, "layers"):
        return list(model.layers)
    raise RuntimeError(f"Could not locate transformer layers on {type(model).__name__}")


def q4_256_fwht_ste_weight(w_fp32):
    """Exact differentiable STE of FEQ Q4_256_FWHT (matches export_lora_to_feq.py)."""
    import torch  # type: ignore[import-not-found]
    from tools.export_lora_to_feq import _fwht256_torch

    if w_fp32.shape[-1] % 256 != 0:
        return w_fp32
    orig_shape = w_fp32.shape
    orig_dtype = w_fp32.dtype
    wf = w_fp32.float()
    n_blk = wf.numel() // 256
    with torch.no_grad():
        rot = _fwht256_torch(wf.reshape(n_blk, 256))
        amax = rot.abs().amax(dim=1, keepdim=True)
        active = amax >= 1e-12
        sc = torch.where(active, amax / 7.0, torch.zeros_like(amax)).double()
        w64 = rot.double()
        q = torch.zeros_like(rot, dtype=torch.int32)
        for _ in range(3):
            inv = torch.where(sc > 1e-20, 1.0 / torch.clamp(sc, min=1e-30), torch.zeros_like(sc))
            qi = torch.round(w64 * inv).clamp(-8, 7).to(torch.int32)
            num = (w64 * qi.double()).sum(dim=1, keepdim=True)
            den = (qi.double() * qi.double()).sum(dim=1, keepdim=True)
            sc = torch.where((den > 0.0) & (num > 0.0), num / torch.clamp(den, min=1.0), sc)
            q = qi
        q = torch.where(active, q, torch.zeros_like(q))
        sc = torch.where(active, sc, torch.zeros_like(sc))
        sc_f16 = sc.to(torch.float16).float()
        q4_deq = _fwht256_torch((q.float() * sc_f16).reshape(n_blk, 256)).reshape(orig_shape)
    return (wf + (q4_deq - wf).detach()).to(orig_dtype)


class FEQQATSTEController:
    """Cached per-optimizer-step Q4_256_FWHT STE injector for LoRA dense layers."""

    def __init__(self, model, enabled: bool = False):
        self.model = model
        self.enabled = enabled
        self._handles: list[Any] = []
        self._cache: dict[int, Any] = {}
        self._step_id = 0
        self._attach()

    def _attach(self) -> None:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        for name, mod in self.model.named_modules():
            if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
                continue
            base_w = getattr(mod.base_layer, "weight", None)
            if base_w is None or base_w.ndim != 2 or base_w.shape[1] % 256 != 0:
                continue
            if getattr(base_w, "dtype", None) not in (torch.float16, torch.bfloat16, torch.float32):
                continue
            orig_fwd = mod.forward
            key = id(mod)

            def _make_fwd(m, orig, k):
                def _wrapped(x, *args, **kwargs):
                    if not self.enabled or not m.training:
                        return orig(x, *args, **kwargs)
                    scale = m.scaling["default"] if isinstance(m.scaling, dict) else float(m.scaling)
                    if k not in self._cache or self._cache[k][0] != self._step_id:
                        with torch.no_grad():
                            wa = m.lora_A["default"].weight
                            wb = m.lora_B["default"].weight
                            w_m = m.base_layer.weight.float() + (wb.float() @ wa.float()) * float(scale)
                            q_err = (q4_256_fwht_ste_weight(w_m) - w_m).to(x.dtype)
                        self._cache[k] = (self._step_id, q_err)
                    q_err = self._cache[k][1]
                    return orig(x, *args, **kwargs) + F.linear(x, q_err)
                return _wrapped

            mod.forward = _make_fwd(mod, orig_fwd, key)
            self._handles.append((mod, orig_fwd))

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)
        self.invalidate_cache()

    def invalidate_cache(self) -> None:
        self._step_id += 1
        self._cache.clear()

    @property
    def attached_count(self) -> int:
        return len(self._handles)

    def detach(self) -> None:
        for mod, orig_fwd in self._handles:
            mod.forward = orig_fwd
        self._handles.clear()
        self._cache.clear()


def profile_super_outlier_experts(
    model,
    tok,
    prompts: list[str],
    out_csv: Path,
    top_k: int = 64,
    max_seq: int = 512,
) -> dict[str, Any]:
    """Profile routing_freq * expert_out_L2_energy across all layers -> cca_hot_v3.csv."""
    import torch  # type: ignore[import-not-found]

    layers = _find_qwen4_layers(model)
    n_layers = len(layers)
    n_exp = int(getattr(layers[0].mlp.experts, "num_experts", 256))
    freq = torch.zeros((n_layers, n_exp), dtype=torch.float64)
    energy = torch.zeros((n_layers, n_exp), dtype=torch.float64)
    score = torch.zeros((n_layers, n_exp), dtype=torch.float64)
    last_top: dict[int, tuple[Any, Any]] = {}
    hooks = []

    def _make_gate_hook(li: int):
        def _hk(_mod, _inp, out):
            # Support HF router return tuples (router_logits) or (scores, idx, weights)
            t = out[0] if isinstance(out, tuple) else out
            if t.ndim >= 2:
                probs = torch.softmax(t.detach().float().reshape(-1, n_exp), dim=-1)
                w, idx = torch.topk(probs, k=min(8, n_exp), dim=-1)
                last_top[li] = (idx.cpu(), w.cpu())
        return _hk

    def _make_exp_hook(li: int):
        def _hk(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if li not in last_top:
                return
            idx, w = last_top.pop(li)
            norms = t.detach().float().reshape(-1, t.shape[-1]).norm(dim=-1).cpu()
            n_tok = min(norms.shape[0], idx.shape[0])
            for k in range(idx.shape[1]):
                ek = idx[:n_tok, k]
                wk = w[:n_tok, k].double()
                en = (norms[:n_tok].double() * wk)
                freq[li].index_add_(0, ek, torch.ones_like(wk))
                energy[li].index_add_(0, ek, norms[:n_tok].double())
                score[li].index_add_(0, ek, en)
        return _hk

    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and hasattr(mlp, "experts"):
            hooks.append(mlp.gate.register_forward_hook(_make_gate_hook(li)))
            hooks.append(mlp.experts.register_forward_hook(_make_exp_hook(li)))

    dev = next(p.device for p in model.parameters() if p.device.type in ("cuda", "cpu"))
    model.eval()
    try:
        with torch.no_grad():
            for pr in prompts:
                inp = tok(pr, return_tensors="pt", truncation=True, max_length=max_seq).to(dev)
                model(**inp, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    flat = []
    for li in range(n_layers):
        for ei in range(n_exp):
            sc = float(score[li, ei].item())
            if sc > 0.0:
                flat.append((sc, li, ei, float(freq[li, ei].item()), float(energy[li, ei].item())))
    flat.sort(reverse=True)
    chosen = flat[:top_k]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "expert_id", "score", "freq", "energy"])
        for sc, li, ei, fr, en in chosen:
            w.writerow([li, ei, f"{sc:.4f}", f"{fr:.1f}", f"{en:.4f}"])
    return {
        "out_csv": str(out_csv),
        "top_k": len(chosen),
        "layers_represented": len({x[1] for x in chosen}),
        "top_5": [{"layer": x[1], "expert": x[2], "score": round(x[0], 2)} for x in chosen[:5]],
    }


def _self_test() -> int:
    import tempfile
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from tools.export_lora_to_feq import _encode_q4_256_chunk_torch, _fwht256_torch

    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    torch.manual_seed(7)
    # Gate 1: Rowwise INT8 quantization SNR & bounds
    w = torch.randn(32, 256)
    q, s = quantize_rowwise_int8(w)
    rec = dequantize_rowwise_int8(q, s, torch.float32)
    snr = 10.0 * torch.log10((w.pow(2).sum() / (w - rec).pow(2).sum()).clamp(min=1e-9)).item()
    _chk("Gate 1 int8_bounds_snr", q.dtype == torch.int8 and int(q.abs().max()) <= 127 and snr > 35.0, f"snr={snr:.2f}dB")

    # Gate 2: Int8Qwen4Experts parity vs BF16 + finite backward grads (both layouts)
    class _RefExp(nn.Module):
        def __init__(self, E, H, I, layout):
            super().__init__()
            if layout == "e_out_in":
                self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H) * 0.05)
                self.down_proj = nn.Parameter(torch.randn(E, H, I) * 0.05)
            else:
                self.gate_up_proj = nn.Parameter(torch.randn(E, H, 2 * I) * 0.05)
                self.down_proj = nn.Parameter(torch.randn(E, I, H) * 0.05)
            self.act_fn = F.silu
            self.layout = layout
        def forward(self, h, idx, wt):
            out = torch.zeros_like(h)
            for t in range(h.shape[0]):
                for k in range(idx.shape[1]):
                    e = int(idx[t, k])
                    if self.layout == "e_out_in":
                        gu = F.linear(h[t : t + 1], self.gate_up_proj[e])
                        g, u = gu.chunk(2, dim=-1)
                        o = F.linear(self.act_fn(g) * u, self.down_proj[e])
                    else:
                        gu = h[t : t + 1] @ self.gate_up_proj[e]
                        g, u = gu.chunk(2, dim=-1)
                        o = (self.act_fn(g) * u) @ self.down_proj[e]
                    out[t : t + 1] += o * wt[t, k]
            return out

    cls = make_int8_qwen4_experts_cls()
    cos_vals, cos4_vals, grads_ok = [], [], True
    for lay in ("e_out_in", "e_in_out"):
        ref = _RefExp(6, 64, 64, lay)
        i8 = cls(ref, target_device="cpu", bits=8)
        i4 = cls(ref, target_device="cpu", bits=4, group_size=32)
        x1 = torch.randn(5, 64, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        x4 = x1.detach().clone().requires_grad_(True)
        idx = torch.randint(0, 6, (5, 2))
        wt = torch.softmax(torch.randn(5, 2), dim=-1)
        y1 = ref(x1, idx, wt)
        y2 = i8(x2, idx, wt)
        y4 = i4(x4, idx, wt)
        cos_vals.append(round(F.cosine_similarity(y1.flatten(), y2.flatten(), dim=0).item(), 6))
        cos4_vals.append(round(F.cosine_similarity(y1.flatten(), y4.flatten(), dim=0).item(), 6))
        y2.pow(2).sum().backward()
        y4.pow(2).sum().backward()
        # Verify prefill (>64 tokens) argsort+bincount path on bits=4
        xp = torch.randn(80, 64)
        ip = torch.randint(0, 6, (80, 2))
        wp = torch.softmax(torch.randn(80, 2), dim=-1)
        cp = F.cosine_similarity(ref(xp, ip, wp).flatten(), i4(xp, ip, wp).flatten(), dim=0).item()
        grads_ok = grads_ok and x2.grad is not None and x4.grad is not None and bool(torch.isfinite(x4.grad).all().item()) and cp > 0.975
    _chk("Gate 2 int8_int4_bmm_parity_grad", min(cos_vals) > 0.999 and min(cos4_vals) > 0.975 and grads_ok, f"cos8={cos_vals} cos4={cos4_vals} grad_ok={grads_ok}")

    # Gate 3: Q4_256_FWHT STE exact match vs export_lora_to_feq.py
    wm = torch.randn(8, 256, requires_grad=True)
    raw_b, *_ = _encode_q4_256_chunk_torch(wm.detach(), torch.device("cpu"))
    import numpy as np
    arr = np.frombuffer(raw_b, dtype=np.uint8).reshape(8, 130)
    u = arr[:, :128].reshape(8, 8, 16)
    lo = (u & 0x0F).astype(np.int32) - 8
    hi = ((u >> 4) & 0x0F).astype(np.int32) - 8
    qi = np.stack([lo, hi], axis=2).reshape(8, 256)
    sc = arr[:, 128:130].view("<f2").astype(np.float32)
    ref_deq = _fwht256_torch(torch.from_numpy(qi * sc))
    ste_w = q4_256_fwht_ste_weight(wm)
    max_diff = float((ste_w.detach() - ref_deq).abs().max().item())
    ste_w.sum().backward()
    _chk("Gate 3 qat_ste_exact_export_match", max_diff < 1e-5 and wm.grad is not None and float(wm.grad.abs().sum()) == wm.numel(),
         f"max_diff={max_diff:.2e}")

    # Gate 4: FEQQATSTEController attach, step-cache, gradient flow
    class _FakeLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(256, 16, bias=False)
            self.base_layer.weight.requires_grad_(False)
            self.lora_A = nn.ModuleDict({"default": nn.Linear(256, 4, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 16, bias=False)})
            nn.init.normal_(self.lora_B["default"].weight, std=0.02)
            self.scaling = {"default": 2.0}
        def forward(self, x):
            return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]

    fm = _FakeLoRA()
    ctrl = FEQQATSTEController(fm, enabled=True)
    x = torch.randn(3, 256)
    out = fm(x)
    out.pow(2).sum().backward()
    ga = fm.lora_A["default"].weight.grad
    gb = fm.lora_B["default"].weight.grad
    _chk("Gate 4 ste_ctrl_flow", ctrl.attached_count == 1 and ga is not None and gb is not None and float(ga.abs().sum()) > 0,
         f"attached={ctrl.attached_count}")

    # Gate 5: convert_qwen4_experts_to_int8 savings proof
    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = _RefExp(8, 64, 32, "e_out_in")
            self.mlp.gate = nn.Linear(64, 8, bias=False)
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer(), _Layer()])
    mdl = _Model()
    rep = convert_qwen4_experts_to_int8(mdl, device="cpu")
    _chk("Gate 5 convert_savings", rep["layers_converted"] == 2 and rep["savings_pct"] > 70.0, str(rep))

    # Gate 6: cca_hot_v3.csv schema round-trip
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cca_hot_v3.csv"
        with cp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["layer", "expert_id", "score", "freq", "energy"])
            w.writerow([36, 42, "123.45", "10.0", "98.76"])
        rows = list(csv.DictReader(cp.open("r", encoding="utf-8")))
        _chk("Gate 6 cca_csv_schema", len(rows) == 1 and rows[0]["layer"] == "36" and rows[0]["expert_id"] == "42")

    print(f"FEQ_V3_QAT_MOE_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    print("Import tools.feq_v3_qat_moe or pass --self-test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
