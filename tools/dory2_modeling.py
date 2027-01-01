#!/usr/bin/env python3
"""Trainable PyTorch Dory2ForCausalLM with INT8 frozen base, LoRA, FEQ-QAT-STE,
incremental KV+GDP+conv1d caching, chunked LM-head log-probs, and lossless FEQDOR2 export.

Mirrors shan18/llama.cpp dory2.cpp + ops.cpp and tools/export_dory2_to_feq.py byte-for-byte.
"""
from __future__ import annotations

import contextlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.export_dory2_to_feq import (
    Dory2RefModel,
    _metrics,
    _run_c,
    cfg_pattern,
    compile_c_engine,
    export_dory2_feq,
)
from tools.feq_v3_qat_moe import (
    dequantize_groupwise_int4,
    dequantize_rowwise_int8,
    q4_256_fwht_ste_weight,
    quantize_groupwise_int4,
    quantize_rowwise_int8,
)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(x.dtype)


class Dory2LoRALinear(nn.Module):
    """Linear layer with frozen INT4/INT8/FP16/FP32 base, optional LoRA, and cached Q4_256 FEQ-QAT-STE."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        base_bits: int = 16,
        compute_dtype: torch.dtype = torch.float16,
        lora_r: int = 0,
        lora_alpha: int = 64,
        name: str = "",
    ):
        super().__init__()
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        self.in_features = in_f
        self.out_features = out_f
        self.name = name
        self.base_bits = int(base_bits)
        if self.base_bits == 4 and (in_f % 32 != 0):
            self.base_bits = 8
        self.compute_dtype = compute_dtype
        self.use_adapter = False
        self.qat_ste = False
        self.cache_ste = False
        self._ste_step_id = 0
        self._ste_cache: Tuple[int, int, torch.Tensor, torch.Tensor] | None = None
        if self.base_bits == 4:
            q, sc = quantize_groupwise_int4(weight.detach(), 32)
            self.register_buffer("w_q4", q)
            self.register_buffer("w_sc4", sc.to(compute_dtype))
        elif self.base_bits == 8:
            q, sc = quantize_rowwise_int8(weight.detach())
            self.register_buffer("w_q8", q)
            self.register_buffer("w_sc", sc.to(compute_dtype))
        else:
            self.register_buffer("w_fp", weight.detach().to(compute_dtype).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.bias = None
        if lora_r > 0:
            self.lora_r = int(lora_r)
            self.scaling = float(lora_alpha) / float(lora_r)
            self.lora_A = nn.Parameter(torch.empty(lora_r, in_f, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(out_f, lora_r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.use_adapter = True
        else:
            self.lora_r = 0
            self.scaling = 0.0
            self.lora_A = None
            self.lora_B = None

    def _base_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.base_bits == 4:
            return dequantize_groupwise_int4(self.w_q4, self.w_sc4, dtype, 32)
        if self.base_bits == 8:
            return dequantize_rowwise_int8(self.w_q8, self.w_sc, dtype)
        return self.w_fp.to(dtype)

    def merged_delta_fp32(self) -> Optional[torch.Tensor]:
        if self.lora_A is None or self.lora_B is None:
            return None
        return (self.lora_B.float() @ self.lora_A.float()) * self.scaling

    def invalidate_ste_cache(self, step_id: int) -> None:
        self._ste_step_id = int(step_id)
        self._ste_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._base_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        if self.use_adapter and self.lora_A is not None and self.lora_B is not None:
            if self.qat_ste and (self.in_features % 256 == 0):
                with torch.no_grad():
                    if self._ste_cache is not None and self._ste_cache[0] == self._ste_step_id:
                        cbits, cq, csc = self._ste_cache[1], self._ste_cache[2], self._ste_cache[3]
                        w_q_deq = dequantize_groupwise_int4(cq, csc, x.dtype, 32) if cbits == 4 else dequantize_rowwise_int8(cq, csc, x.dtype)
                    else:
                        w_m = w.float() + (self.lora_B.float() @ self.lora_A.float()) * self.scaling
                        w_q_deq = q4_256_fwht_ste_weight(w_m).to(x.dtype)
                        if self.cache_ste:
                            if self.base_bits == 4 and (self.in_features % 32 == 0):
                                cq, csc = quantize_groupwise_int4(w_q_deq, 32)
                                self._ste_cache = (self._ste_step_id, 4, cq, csc.to(x.dtype))
                            else:
                                cq, csc = quantize_rowwise_int8(w_q_deq)
                                self._ste_cache = (self._ste_step_id, 8, cq, csc.to(x.dtype))
                y_q = F.linear(x, w_q_deq, b)
                y_ab = (F.linear(F.linear(x.detach().float(), self.lora_A), self.lora_B) * self.scaling).to(x.dtype)
                return y_q + (y_ab - y_ab.detach())
            y = F.linear(x, w, b)
            xa = F.linear(x.float(), self.lora_A)
            return y + (F.linear(xa, self.lora_B) * self.scaling).to(x.dtype)
        return F.linear(x, w, b)


class Dory2Cache:
    """Incremental KV + GDP + Conv1d cache supporting per_loop & last_loop KV modes."""

    def __init__(self, kv_mode: str = "per_loop"):
        self.kv_mode = kv_mode
        self.kv_k: Dict[int, torch.Tensor] = {}
        self.kv_v: Dict[int, torch.Tensor] = {}
        self.gdp_s: Dict[int, torch.Tensor] = {}
        self.conv_s: Dict[int, torch.Tensor] = {}
        self.seq_len: int = 0


class Dory2Layer(nn.Module):
    """Single physical Dory2.0 layer (MLP relu2, NoPE GQA, or Gated DeltaProduct m_hh=3)."""

    def __init__(self, p: int, cfg: dict, pat_char: str, get_t, base_bits: int, compute_dtype: torch.dtype, lora_r: int, lora_alpha: int):
        super().__init__()
        self.p = p
        self.kind = pat_char
        self.eps = float(cfg["rms_norm_eps"])
        self.n_input = int(cfg["n_input_layers"])
        self.has_cond = p >= self.n_input
        self.nh = int(cfg["num_attention_heads"])
        self.nkv = int(cfg["num_key_value_heads"])
        self.hd = int(cfg["head_dim"])
        self.hv = int(cfg["linear_num_value_heads"])
        self.sv = int(cfg["linear_value_head_dim"])
        self.hk = int(cfg["linear_num_key_heads"])
        self.sk = int(cfg["linear_key_head_dim"])
        self.ck = int(cfg["linear_conv_kernel_dim"])
        self.m_hh = int(cfg["linear_num_householder"])
        px = f"model.layers.{p}."
        mk = lambda suf, r=lora_r, b=None, bits=base_bits: Dory2LoRALinear(
            get_t(px + suf), bias=get_t(px + b) if b else None,
            base_bits=bits, compute_dtype=compute_dtype, lora_r=r, lora_alpha=lora_alpha, name=px + suf,
        )
        self.register_buffer("norm_w", get_t(px + "norm.weight").detach().to(torch.float32))
        if self.has_cond:
            lc = "loop_conditioning."
            self.gamma_head = mk(lc + "gamma_head.weight", r=0, b=lc + "gamma_head.bias", bits=16)
            self.beta_head = mk(lc + "beta_head.weight", r=0, b=lc + "beta_head.bias", bits=16)
            self.gate_head = mk(lc + "gate_head.weight", r=0, b=lc + "gate_head.bias", bits=16)
            self.adapter_gate = mk(lc + "adapter_gate.weight", r=0, b=lc + "adapter_gate.bias", bits=16)
            ad_r = min(lora_r, 16) if lora_r > 0 else 0
            self.ad_down = mk(lc + "down_proj.weight", r=ad_r, bits=16)
            self.ad_up = mk(lc + "up_proj.weight", r=ad_r, bits=16)
        if pat_char == "-":
            self.ffn_up = mk("mixer.up_proj.weight")
            self.ffn_down = mk("mixer.down_proj.weight")
        elif pat_char == "*":
            self.q_proj = mk("mixer.q_proj.weight")
            self.k_proj = mk("mixer.k_proj.weight")
            self.v_proj = mk("mixer.v_proj.weight")
            self.o_proj = mk("mixer.o_proj.weight")
        elif pat_char == "M":
            self.q_proj = mk("mixer.q_proj.weight")
            self.k_proj = mk("mixer.k_proj.weight")
            self.v_proj = mk("mixer.v_proj.weight")
            self.z_proj = mk("mixer.z_proj.weight")
            self.a_proj = mk("mixer.a_proj.weight", r=0, bits=16)
            self.b_proj = mk("mixer.b_proj.weight", r=0, bits=16)
            self.out_proj = mk("mixer.out_proj.weight")
            cw = get_t(px + "mixer.conv1d.weight").detach().to(torch.float32)
            if cw.ndim == 2:
                cw = cw.unsqueeze(1)
            self.register_buffer("conv1d_w", cw.contiguous())
            self.register_buffer("ssm_a", (-torch.exp(get_t(px + "mixer.A_log").detach().to(torch.float32))).contiguous())
            self.register_buffer("dt_bias", get_t(px + "mixer.dt_bias").detach().to(torch.float32).contiguous())
            self.register_buffer("mixer_norm", get_t(px + "mixer.norm.weight").detach().to(torch.float32).contiguous())
        else:
            raise ValueError(f"Unknown Dory2 layer kind: {pat_char}")


    def _attn(
        self,
        h: torch.Tensor,
        attn_slot: int,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Dory2Cache],
        use_cache: bool,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        q = self.q_proj(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        if cache is not None and attn_slot in cache.kv_k:
            k_all = torch.cat([cache.kv_k[attn_slot], k], dim=2)
            v_all = torch.cat([cache.kv_v[attn_slot], v], dim=2)
        else:
            k_all, v_all = k, v
        if use_cache and cache is not None:
            cache.kv_k[attn_slot] = k_all.detach()
            cache.kv_v[attn_slot] = v_all.detach()
        rep = self.nh // self.nkv
        k_exp = k_all.repeat_interleave(rep, dim=1)
        v_exp = v_all.repeat_interleave(rep, dim=1)
        S = int(k_all.shape[2])
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
        if T > 1:
            q_pos = torch.arange(S - T, S, device=h.device).unsqueeze(1)
            k_pos = torch.arange(S, device=h.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        if attention_mask is not None:
            keep = attention_mask.to(torch.bool).view(B, 1, 1, S)
            if T > 1:
                self_m = torch.eye(T, device=h.device, dtype=torch.bool)
                pad_m = ~keep
                pad_m_sq = pad_m.expand(B, 1, T, S).clone()
                pad_m_sq[:, :, :, S - T :] = pad_m_sq[:, :, :, S - T :] & (~self_m.view(1, 1, T, T))
                scores = scores.masked_fill(pad_m_sq, float("-inf"))
            else:
                scores = scores.masked_fill(~keep, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        y = torch.matmul(probs, v_exp.float()).transpose(1, 2).contiguous().view(B, T, self.nh * self.hd).to(h.dtype)
        return self.o_proj(y)

    def _gdp(
        self,
        h: torch.Tensor,
        gdp_slot: int,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Dory2Cache],
        use_cache: bool,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        hv, sv, hk, sk, ck, m_hh = self.hv, self.sv, self.hk, self.sk, self.ck, self.m_hh
        vd, kd = hv * sv, hk * sk
        cd = m_hh * vd + (m_hh + 1) * kd
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        z = self.z_proj(h)
        a_in = self.a_proj(h)
        b_in = self.b_proj(h)
        mixed = torch.cat([v, k, q], dim=-1).float()
        cur_mask = attention_mask[:, -T:].float() if attention_mask is not None else None
        if cur_mask is not None:
            mixed = mixed * cur_mask.unsqueeze(-1)
        mixed_t = mixed.transpose(1, 2)  # [B, cd, T]
        if cache is not None and gdp_slot in cache.conv_s:
            hist = cache.conv_s[gdp_slot].float()
        else:
            hist = torch.zeros(B, cd, ck - 1, device=h.device, dtype=torch.float32)
        conv_in = torch.cat([hist, mixed_t], dim=2)
        if use_cache and cache is not None:
            cache.conv_s[gdp_slot] = conv_in[:, :, -(ck - 1) :].detach()
        conv = F.silu(F.conv1d(conv_in, self.conv1d_w, groups=cd)).transpose(1, 2)  # [B, T, cd]
        vt = conv[:, :, : m_hh * vd].view(B, T, m_hh, hv, sv)
        kt = conv[:, :, m_hh * vd : m_hh * (vd + kd)].view(B, T, m_hh, hk, sk)
        qt = conv[:, :, m_hh * (vd + kd) :].view(B, T, hk, sk)
        kt = kt * torch.rsqrt(kt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        qt = qt * torch.rsqrt(qt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        g0 = F.softplus(a_in.float() + self.dt_bias) * self.ssm_a  # [B, T, hv]
        beta = torch.sigmoid(b_in.float()).view(B, T, m_hh, hv)
        rep = hv // hk
        if cache is not None and gdp_slot in cache.gdp_s:
            S = cache.gdp_s[gdp_slot].float()
        else:
            S = torch.zeros(B, hv, sv, sk, device=h.device, dtype=torch.float32)
        outs: List[torch.Tensor] = []
        scale = 1.0 / math.sqrt(sk)
        for ti in range(T):
            S_prev = S
            for sm in range(m_hh):
                if sm == 0:
                    S = S * torch.exp(g0[:, ti]).view(B, hv, 1, 1)
                km = kt[:, ti, sm].repeat_interleave(rep, dim=1)  # [B, hv, sk]
                vm = vt[:, ti, sm]  # [B, hv, sv]
                bh = beta[:, ti, sm].view(B, hv, 1)
                pred = (S * km.unsqueeze(2)).sum(dim=-1)
                dlt = (vm - pred) * bh
                S = S + dlt.unsqueeze(-1) * km.unsqueeze(2)
                if sm == m_hh - 1:
                    qm = qt[:, ti].repeat_interleave(rep, dim=1)
                    outs.append((S * qm.unsqueeze(2)).sum(dim=-1) * scale)
            if cur_mask is not None:
                m_ti = cur_mask[:, ti].view(B, 1, 1, 1) > 0.5
                S = torch.where(m_ti, S, S_prev)
        if use_cache and cache is not None:
            cache.gdp_s[gdp_slot] = S.detach()
        y = torch.stack(outs, dim=1).view(B, T, vd) * F.silu(z.float())
        y = y.view(B, T, hk, vd // hk)
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = (y.view(B, T, vd) * self.mixer_norm).to(h.dtype)
        return self.out_proj(y)

    def forward(
        self,
        x: torch.Tensor,
        c: Optional[torch.Tensor],
        attn_slot: int,
        gdp_slot: int,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Dory2Cache],
        use_cache: bool,
    ) -> torch.Tensor:
        res = x
        h = _rms_norm(x, self.norm_w, self.eps)
        gate = None
        if c is not None and self.has_cond:
            cf = c.to(h.dtype)
            sc = self.gamma_head(cf) + 1.0
            bt = self.beta_head(cf)
            gate = self.gate_head(cf) + 1.0
            h = h * sc + bt
            ad = self.ad_down(h) * self.adapter_gate(cf)
            h = h + self.ad_up(ad)
        if self.kind == "-":
            out = self.ffn_down(F.relu(self.ffn_up(h)).pow(2))
        elif self.kind == "*":
            out = self._attn(h, attn_slot, attention_mask, cache, use_cache)
        else:
            out = self._gdp(h, gdp_slot, attention_mask, cache, use_cache)
        if gate is not None:
            out = out * gate
        return res + out


class Dory2ForCausalLM(nn.Module):
    """Trainable Dory2.0 with INT8/FP16 frozen base, LoRA, FEQ-QAT-STE & incremental cache."""

    def __init__(
        self,
        cfg: dict,
        tensors: Dict[str, torch.Tensor],
        base_bits: int = 8,
        compute_dtype: torch.dtype = torch.float16,
        lora_r: int = 32,
        lora_alpha: int = 64,
    ):
        super().__init__()
        self.cfg = dict(cfg)
        self.pat = cfg_pattern(cfg)
        self.compute_dtype = compute_dtype
        self.base_bits = int(base_bits)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.eps = float(cfg["rms_norm_eps"])
        self.n_in = int(cfg["n_input_layers"])
        self.n_rec = int(cfg["n_recurrent_layers"])
        self.n_out = int(cfg["n_output_layers"])
        self.n_loops_def = int(cfg["n_recurrent_loops"])
        self.max_loops = int(cfg["loop_conditioning_max_loops"])
        self.n_cond = int(cfg["loop_conditioning_hidden_size"])
        self.input_mixing = bool(cfg.get("loop_input_mixing", True))
        get_t = lambda k: tensors[k]

        self.register_buffer("embed_w", get_t("model.embed_tokens.weight").detach().to(compute_dtype).contiguous())
        self.lm_head = Dory2LoRALinear(get_t("lm_head.weight"), base_bits=base_bits, compute_dtype=compute_dtype, lora_r=0, name="lm_head.weight")
        self.register_buffer("norm_f", get_t("model.norm_f.weight").detach().to(torch.float32).contiguous())
        mk_g = lambda wk, bk: Dory2LoRALinear(get_t(wk), bias=get_t(bk) if bk else None, base_bits=16, compute_dtype=compute_dtype, lora_r=0, name=wk)
        self.cond_up = mk_g("model.loop_conditioner.mlp.0.weight", "model.loop_conditioner.mlp.0.bias")
        self.cond_down = mk_g("model.loop_conditioner.mlp.2.weight", "model.loop_conditioner.mlp.2.bias")
        self.register_buffer("entry_norm", get_t("model.loop_seam.entry_norm.weight").detach().to(torch.float32).contiguous())
        self.entry_gamma = mk_g("model.loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.bias")
        self.entry_beta = mk_g("model.loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.bias")
        self.exit_gate = mk_g("model.loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.bias")
        if self.input_mixing:
            self.input_mix = mk_g("model.loop_seam.input_mix.weight", "model.loop_seam.input_mix.bias")
        self.su_proj = mk_g("model.state_update.proj.weight", "model.state_update.proj.bias")
        self.register_buffer("su_alpha_raw", get_t("model.state_update.base_alpha_raw").detach().to(torch.float32).contiguous())
        self.layers = nn.ModuleList([
            Dory2Layer(p, cfg, self.pat[p], get_t, base_bits, compute_dtype, lora_r, lora_alpha)
            for p in range(int(cfg["num_hidden_layers"]))
        ])
        self._ste_step = 0
        self._adapted_modules: List[Dory2LoRALinear] = [m for m in self.modules() if isinstance(m, Dory2LoRALinear) and m.lora_A is not None]
        for p in range(self.n_in, self.n_in + self.n_rec):
            for m in self.layers[p].modules():
                if isinstance(m, Dory2LoRALinear) and m.lora_A is not None:
                    m.cache_ste = True

    @classmethod
    def from_hf_dir(cls, hf_dir: Path, device: str = "cuda", base_bits: int = 8, compute_dtype: torch.dtype = torch.float16, lora_r: int = 32, lora_alpha: int = 64) -> "Dory2ForCausalLM":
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
        m = cls(cfg, tensors, base_bits=base_bits, compute_dtype=compute_dtype, lora_r=lora_r, lora_alpha=lora_alpha)
        tensors.clear()
        return m.to(device)


    @contextlib.contextmanager
    def disable_adapter(self):
        prev = [(m.use_adapter, m.qat_ste) for m in self._adapted_modules]
        for m in self._adapted_modules:
            m.use_adapter = False
            m.qat_ste = False
        try:
            yield
        finally:
            for m, (ua, qs) in zip(self._adapted_modules, prev):
                m.use_adapter = ua
                m.qat_ste = qs

    def set_qat_ste(self, enabled: bool) -> int:
        cnt = 0
        for m in self._adapted_modules:
            ok = bool(enabled) and (m.in_features % 256 == 0)
            m.qat_ste = ok
            if ok:
                cnt += 1
        return cnt

    def bump_qat_step(self) -> None:
        self._ste_step += 1
        for m in self._adapted_modules:
            m.invalidate_ste_cache(self._ste_step)

    def _build_cond(self, progress: float, budget: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = self.n_cond // 2
        idx = torch.arange(half, device=device, dtype=torch.float32)
        freq = torch.exp(-math.log(100.0) * idx / half)
        def emb(v: float) -> torch.Tensor:
            a = 100.0 * v * freq
            return torch.cat([torch.cos(a), torch.sin(a)], dim=0)
        inp = torch.cat([emb(progress), emb(budget)], dim=0).to(dtype)
        h = F.silu(self.cond_up(inp))
        return self.cond_down(h)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Dory2Cache] = None,
        use_cache: bool = False,
        grad_ckpt: bool = False,
    ) -> torch.Tensor:
        K = int(n_loops if n_loops is not None else self.n_loops_def)
        kv_mode = cache.kv_mode if cache is not None else "per_loop"
        dev = self.embed_w.device
        dtype = self.compute_dtype
        cur = F.embedding(input_ids.to(dev), self.embed_w).to(dtype)
        if grad_ckpt and self.training and not cur.requires_grad:
            cur = cur.detach().requires_grad_(True)
        budget = min(K, self.max_loops) / self.max_loops
        conds = [self._build_cond((k + 1) / K, budget, dev, dtype) for k in range(K)]
        alpha = F.softplus(self.su_alpha_raw).to(dtype)

        def _run_lyr(lyr: Dory2Layer, x: torch.Tensor, c: Optional[torch.Tensor], a_sl: int, g_sl: int) -> torch.Tensor:
            if grad_ckpt and self.training and x.requires_grad:
                return checkpoint(lambda _x: lyr(_x, c, a_sl, g_sl, attention_mask, cache, use_cache), x, use_reentrant=False)
            return lyr(x, c, a_sl, g_sl, attention_mask, cache, use_cache)

        il = 0
        for i in range(self.n_in):
            cur = _run_lyr(self.layers[i], cur, None, i, i)
            il += 1
        input_h = cur
        state = cur
        for k in range(K):
            ck = conds[k]
            loop_in = state + input_h
            cur = loop_in
            if k > 0:
                sc = self.entry_gamma(ck) + 1.0
                bt = self.entry_beta(ck)
                cur = _rms_norm(cur, self.entry_norm, self.eps) * sc + bt
                if self.input_mixing:
                    cur = cur + input_h * self.input_mix(ck)
            for i in range(self.n_rec):
                p = self.n_in + i
                a_sl = p if kv_mode == "last_loop" else il
                cur = _run_lyr(self.layers[p], cur, ck, a_sl, il)
                il += 1
            beta = torch.sigmoid(self.su_proj(loop_in).float()).to(dtype) * alpha
            ns = state + beta * (cur - state)
            eg = self.exit_gate(ck) + (1.0 if k == 0 else 0.0)
            state = state + (ns - state) * eg
        cur = state
        for i in range(self.n_out):
            p = self.n_in + self.n_rec + i
            cur = _run_lyr(self.layers[p], cur, conds[-1], il, il)
            il += 1
        if use_cache and cache is not None:
            cache.seq_len += int(input_ids.shape[1])
        return _rms_norm(cur, self.norm_f, self.eps)


    def forward_logits(self, input_ids: torch.Tensor, n_loops: Optional[int] = None, attention_mask: Optional[torch.Tensor] = None, cache: Optional[Dory2Cache] = None, use_cache: bool = False, last_only: bool = False) -> torch.Tensor:
        h = self.forward_hidden(input_ids, n_loops=n_loops, attention_mask=attention_mask, cache=cache, use_cache=use_cache)
        if last_only:
            h = h[:, -1:, :]
        return self.lm_head(h).float()

    def seq_logprob_chunked(
        self,
        seqs: List[List[int]],
        prompt_lens: List[int],
        pad_id: int,
        n_loops: Optional[int] = None,
        lm_chunk: int = 256,
        grad_ckpt: bool = False,
    ) -> Tuple[List[torch.Tensor], List[int]]:
        dev = self.embed_w.device
        B = len(seqs)
        max_l = max(len(s) for s in seqs)
        ids = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        h = self.forward_hidden(ids, n_loops=n_loops, grad_ckpt=grad_ckpt)
        w_lm = self.lm_head._base_weight(self.compute_dtype).detach()
        b_lm = self.lm_head.bias.to(w_lm.dtype).detach() if self.lm_head.bias is not None else None
        def _lm_lp_chunk(_h: torch.Tensor, _t: torch.Tensor) -> torch.Tensor:
            lg = F.linear(_h.to(w_lm.dtype), w_lm, b_lm).float()
            return F.log_softmax(lg, dim=-1).gather(-1, _t.unsqueeze(-1)).squeeze(-1).sum()
        lps: List[torch.Tensor] = []
        nts: List[int] = []
        for bi, s in enumerate(seqs):
            start = max(0, int(prompt_lens[bi]) - 1)
            n_tok = max(0, len(s) - 1 - start)
            if n_tok == 0:
                lps.append(torch.zeros((), device=dev, dtype=torch.float32))
                nts.append(0)
                continue
            hb = h[bi, start : start + n_tok, :]
            tb = ids[bi, start + 1 : start + 1 + n_tok]
            tot = torch.zeros((), device=dev, dtype=torch.float32)
            for s0 in range(0, n_tok, lm_chunk):
                e0 = min(s0 + lm_chunk, n_tok)
                hc, tc = hb[s0:e0], tb[s0:e0]
                if grad_ckpt and hb.requires_grad:
                    tot = tot + checkpoint(_lm_lp_chunk, hc, tc, use_reentrant=False)
                else:
                    tot = tot + _lm_lp_chunk(hc, tc)
            lps.append(tot)
            nts.append(n_tok)
        return lps, nts

    @torch.no_grad()
    def generate_batched(
        self,
        prompt_id_lists: List[List[int]],
        max_new: int = 128,
        eos_ids: Optional[set[int]] = None,
        pad_id: int = 0,
        n_loops: Optional[int] = None,
        temp: float = 0.75,
        top_p: float = 0.95,
    ) -> List[List[int]]:
        dev = self.embed_w.device
        eos_s = set(eos_ids or {int(self.cfg.get("eos_token_id", 11))})
        B = len(prompt_id_lists)
        max_p = max(len(x) for x in prompt_id_lists)
        inp = torch.full((B, max_p), int(pad_id), dtype=torch.long, device=dev)
        msk = torch.zeros((B, max_p), dtype=torch.long, device=dev)
        for bi, seq in enumerate(prompt_id_lists):
            ln = len(seq)
            if ln > 0:
                inp[bi, max_p - ln :] = torch.tensor(seq, dtype=torch.long, device=dev)
                msk[bi, max_p - ln :] = 1
        cache = Dory2Cache(kv_mode="per_loop")
        done = [False] * B
        out: List[List[int]] = [[] for _ in range(B)]
        logits = self.forward_logits(inp, n_loops=n_loops, attention_mask=msk, cache=cache, use_cache=True, last_only=True)[:, 0, :]
        for _ in range(max_new):
            if temp <= 0.0:
                nxt = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits / float(temp), dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True, dim=-1)
                    cs = torch.cumsum(sp, dim=-1)
                    drop = cs - sp > top_p
                    sp = sp.masked_fill(drop, 0.0)
                    sp = sp / torch.clamp(sp.sum(dim=-1, keepdim=True), min=1e-12)
                    pick = torch.multinomial(sp, 1)
                    nxt = si.gather(-1, pick).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, 1).squeeze(-1)
            nxt_list = nxt.tolist()
            all_done = True
            for bi, tok_id in enumerate(nxt_list):
                if not done[bi]:
                    out[bi].append(int(tok_id))
                    if int(tok_id) in eos_s:
                        done[bi] = True
                if not done[bi]:
                    all_done = False
            if all_done:
                break
            msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
            logits = self.forward_logits(nxt.unsqueeze(1), n_loops=n_loops, attention_mask=msk, cache=cache, use_cache=True, last_only=True)[:, 0, :]
        return out

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for m in self._adapted_modules:
            if m.lora_A is not None and m.lora_B is not None:
                sd[m.name + "::A"] = m.lora_A.detach().cpu().float()
                sd[m.name + "::B"] = m.lora_B.detach().cpu().float()
        return sd

    def save_lora(self, path: Path, extra: Optional[dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"lora_r": self.lora_r, "lora_alpha": self.lora_alpha, "tensors": self.lora_state_dict(), "meta": extra or {}}
        torch.save(payload, path)

    def load_lora(self, path: Path) -> dict:
        payload = torch.load(path, map_location="cpu")
        ts = payload["tensors"]
        loaded = 0
        for m in self._adapted_modules:
            ka, kb = m.name + "::A", m.name + "::B"
            if ka in ts and kb in ts and m.lora_A is not None and m.lora_B is not None:
                m.lora_A.data.copy_(ts[ka].to(m.lora_A.device, dtype=torch.float32))
                m.lora_B.data.copy_(ts[kb].to(m.lora_B.device, dtype=torch.float32))
                loaded += 1
        assert loaded > 0, f"No matching LoRA tensors loaded from {path}"
        return {"loaded": loaded, "meta": payload.get("meta", {})}


def export_merged_feqdor2(hf_dir: Path, lora_path: Path, out_bin: Path, device: str = "cuda", state_dict_in: Optional[Dict[str, torch.Tensor]] = None, cfg_in: Optional[dict] = None) -> dict:
    """Losslessly merge FP32 LoRA deltas into original BF16 safetensors and export FEQDOR2 Q4_256_FWHT."""
    payload = torch.load(lora_path, map_location="cpu")
    scale = float(payload["lora_alpha"]) / float(payload["lora_r"])
    ts = payload["tensors"]
    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k in ts:
        if k.endswith("::A"):
            nm = k[:-3]
            deltas[nm] = (ts[nm + "::A"], ts[nm + "::B"])
    dev = torch.device(device)
    if state_dict_in is not None and cfg_in is not None:
        merged = dict(state_dict_in)
        for nm, (a, b) in deltas.items():
            merged[nm] = (merged[nm].to(dev, torch.float32) + (b.to(dev, torch.float32) @ a.to(dev, torch.float32)) * scale).cpu()
        return export_dory2_feq(cfg_in, out_bin, state_dict=merged, mode="q4_256", device_str=device)
    from safetensors import safe_open  # type: ignore[import-not-found]
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    idx_p = hf_dir / "model.safetensors.index.json"
    merged_sd: Dict[str, torch.Tensor] = {}
    shards = sorted(set(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"].values())) if idx_p.is_file() else ["model.safetensors"]
    for sh in shards:
        with safe_open(str(hf_dir / sh), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k in deltas:
                    a, b = deltas[k]
                    t = (t.to(dev, torch.float32) + (b.to(dev, torch.float32) @ a.to(dev, torch.float32)) * scale).to(torch.bfloat16).cpu()
                merged_sd[k] = t
    return export_dory2_feq(cfg, out_bin, state_dict=merged_sd, mode="q4_256", device_str=device)


def _self_test() -> int:
    from tools.export_dory2_to_feq import _make_synthetic_dory2
    fails = 0
    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        if not ok:
            fails += 1

    torch.manual_seed(2027)
    cfg, sd = _make_synthetic_dory2()
    ref_m = Dory2RefModel(cfg, sd, device="cpu", dtype=torch.float32)
    m32 = Dory2ForCausalLM(cfg, sd, base_bits=32, compute_dtype=torch.float32, lora_r=0).eval()
    toks = [1, 7, 19, 42, 3, 11]
    ids = torch.tensor([toks], dtype=torch.long)

    # Gate 1: Exact FP32 parity vs Dory2RefModel across K=1..3
    g1_ok, g1_det = True, []
    for K in (1, 2, 3):
        r = ref_m.forward_last_logits(toks, K).numpy()
        g = m32.forward_logits(ids, n_loops=K, last_only=True)[0, 0].detach().numpy()
        c = _metrics(r, g)["cos"]
        g1_det.append(f"K{K}:{c}")
        if c < 0.99999:
            g1_ok = False
    _chk("Gate 1: FP32 parity vs Dory2RefModel", g1_ok, " ".join(g1_det))

    # Gate 2: Incremental cached decode (prefill + 1-by-1) vs full prefill
    g2_ok, g2_det = True, []
    for K in (1, 2, 3):
        full = m32.forward_logits(ids, n_loops=K, last_only=True)[0, 0].detach().numpy()
        ca = Dory2Cache(kv_mode="per_loop")
        _ = m32.forward_logits(ids[:, :4], n_loops=K, cache=ca, use_cache=True, last_only=True)
        _ = m32.forward_logits(ids[:, 4:5], n_loops=K, cache=ca, use_cache=True, last_only=True)
        inc = m32.forward_logits(ids[:, 5:6], n_loops=K, cache=ca, use_cache=True, last_only=True)[0, 0].detach().numpy()
        c = _metrics(full, inc)["cos"]
        g2_det.append(f"K{K}:{c}")
        if c < 0.99999:
            g2_ok = False
    _chk("Gate 2: Incremental KV+GDP+conv cache parity", g2_ok, " ".join(g2_det))

    # Gate 3: INT4-g32 frozen base + LoRA + FEQ-QAT-STE + checkpointed seq_logprob bwd & disable_adapter()
    mq = Dory2ForCausalLM(cfg, sd, base_bits=4, compute_dtype=torch.float32, lora_r=8, lora_alpha=16).train()
    mq.set_qat_ste(True)
    with torch.no_grad(), mq.disable_adapter():
        l_base = mq.forward_logits(ids, n_loops=2, last_only=True).clone()
    opt = torch.optim.AdamW([p for p in mq.parameters() if p.requires_grad], lr=5e-3)
    lps0, nts0 = mq.seq_logprob_chunked([toks], [1], pad_id=0, n_loops=2, lm_chunk=2, grad_ckpt=True)
    loss0 = -lps0[0] / max(1, nts0[0])
    loss0.backward()
    grad_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in mq.parameters() if p.requires_grad)
    opt.step()
    mq.bump_qat_step()
    opt.zero_grad(set_to_none=True)
    lps1, nts1 = mq.seq_logprob_chunked([toks], [1], pad_id=0, n_loops=2, lm_chunk=2, grad_ckpt=True)
    loss1 = -lps1[0] / max(1, nts1[0])
    with torch.no_grad(), mq.disable_adapter():
        l_anc = mq.forward_logits(ids, n_loops=2, last_only=True)
    anc_err = float((l_base - l_anc).abs().max().item())
    _chk("Gate 3: INT4+LoRA+QAT-STE ckpt bwd & anchor", grad_ok and float(loss1) < float(loss0) and anc_err < 1e-6,
         f"l0={float(loss0):.4f}->l1={float(loss1):.4f} anc_err={anc_err:.2e}")

    # Gate 4: Left-padded batched generate_batched(B=2, K=2) vs unbatched B=1
    p1, p2 = [1, 7, 19], [1, 42, 3, 11, 5, 9]
    g_b = m32.generate_batched([p1, p2], max_new=6, eos_ids={255}, pad_id=0, n_loops=2, temp=0.0)
    g_1 = m32.generate_batched([p1], max_new=6, eos_ids={255}, pad_id=0, n_loops=2, temp=0.0)[0]
    g_2 = m32.generate_batched([p2], max_new=6, eos_ids={255}, pad_id=0, n_loops=2, temp=0.0)[0]
    _chk("Gate 4: Left-padded batched greedy exact", g_b[0] == g_1 and g_b[1] == g_2, f"b0={g_b[0]} b1={g_b[1]}")

    # Gate 5: seq_logprob_chunked vs dense log_softmax
    seqs, plens = [[1, 7, 19, 42, 3], [1, 5, 9, 11]], [2, 2]
    lps, nts = m32.seq_logprob_chunked(seqs, plens, pad_id=0, n_loops=2, lm_chunk=2)
    d0 = F.log_softmax(m32.forward_logits(torch.tensor([seqs[0]]), n_loops=2)[0], dim=-1)
    ref0 = sum(float(d0[t, seqs[0][t + 1]]) for t in range(1, len(seqs[0]) - 1))
    err5 = abs(float(lps[0].item()) - ref0)
    _chk("Gate 5: Chunked log-prob parity", err5 < 1e-4 and nts == [3, 2], f"err={err5:.2e} nts={nts}")

    # Gate 6: save_lora -> export_merged_feqdor2 -> live C11 execution
    with tempfile.TemporaryDirectory() as td:
        lp, ob = Path(td) / "lora.pt", Path(td) / "merged.bin"
        mq.save_lora(lp, extra={"step": 1})
        info = export_merged_feqdor2(Path("."), lp, ob, device="cpu", state_dict_in=sd, cfg_in=cfg)
        c_bin = compile_c_engine()
        rc = _run_c(c_bin, ob, toks, gen=4, loops=2, threads=2)
        _chk("Gate 6: Merged FEQDOR2 -> C11 run", info["bytes"] > 100000 and len(rc["gen_tokens"]) == 4, f"bytes={info['bytes']} toks={rc['gen_tokens']}")

    print(f"DORY2_MODELING_SELF_TEST: {'PASS (6/6)' if fails == 0 else f'FAIL ({fails})'}", flush=True)
    return fails


if __name__ == "__main__":
    raise SystemExit(_self_test())
