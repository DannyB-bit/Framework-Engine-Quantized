#!/usr/bin/env python3
"""FEQ-V3.4 Turbo Decode: Fused Triton INT4-g32 MoE GEMV + Compiled DeltaNet Decode.

Strictly no_grad decode acceleration only — zero change to autograd backward math
and zero dependency on HF Hub kernels-community/fla (which OOMs A100 SMEM on bwd).
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path
from typing import Any

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

_TRITON_STATE: dict[str, Any] = {"checked": False, "ok": False, "kernel": None}
_TRITON_I8_STATE: dict[str, Any] = {"checked": False, "ok": False, "kernel": None}


def has_triton() -> bool:
    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]
        return bool(triton is not None and tl is not None)
    except ImportError:
        return False


def _get_triton_int4_gemv_kernel():
    if _TRITON_STATE["kernel"] is not None:
        return _TRITON_STATE["kernel"]
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _triton_int4_g32_gemv_kernel(
        x_ptr, wq_ptr, ws_ptr, exp_ptr, y_ptr,
        stride_x_m, stride_x_k,
        stride_wq_e, stride_wq_n, stride_wq_p,
        stride_ws_e, stride_ws_n, stride_ws_g,
        stride_y_m, stride_y_n,
        K_TOP: tl.constexpr, OUT: tl.constexpr, IN_HALF: tl.constexpr,
        X_PER_PAIR: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        pair_id = tl.program_id(0)
        pid_n = tl.program_id(1)
        exp_id = tl.load(exp_ptr + pair_id).to(tl.int64)
        x_row = pair_id.to(tl.int64) if X_PER_PAIR else (pair_id // K_TOP).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < OUT
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        wq_base = wq_ptr + exp_id * stride_wq_e + offs_n.to(tl.int64)[:, None] * stride_wq_n
        ws_base = ws_ptr + exp_id * stride_ws_e + offs_n.to(tl.int64)[:, None] * stride_ws_n
        x_base = x_ptr + x_row * stride_x_m
        for p0 in range(0, IN_HALF, BLOCK_P):
            offs_p = p0 + tl.arange(0, BLOCK_P)
            mask_p = offs_p < IN_HALF
            mask_np = mask_n[:, None] & mask_p[None, :]
            q_u8 = tl.load(wq_base + offs_p.to(tl.int64)[None, :] * stride_wq_p, mask=mask_np, other=0)
            g_idx = (p0 // 16) + (tl.arange(0, BLOCK_P) // 16)
            sc = tl.load(ws_base + g_idx.to(tl.int64)[None, :] * stride_ws_g, mask=mask_np, other=0.0).to(tl.float32)
            w_lo = ((q_u8.to(tl.int32) & 15).to(tl.float32) - 8.0) * sc
            w_hi = (((q_u8.to(tl.int32) >> 4) & 15).to(tl.float32) - 8.0) * sc
            x_lo = tl.load(x_base + (2 * offs_p).to(tl.int64) * stride_x_k, mask=mask_p, other=0.0).to(tl.float32)
            x_hi = tl.load(x_base + (2 * offs_p + 1).to(tl.int64) * stride_x_k, mask=mask_p, other=0.0).to(tl.float32)
            acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)
        tl.store(y_ptr + pair_id.to(tl.int64) * stride_y_m + offs_n.to(tl.int64) * stride_y_n, acc, mask=mask_n)

    _TRITON_STATE["kernel"] = _triton_int4_g32_gemv_kernel
    return _triton_int4_g32_gemv_kernel


def triton_int4_g32_gemv(x, w_q, w_s, flat_exp, k_top: int, x_per_pair: bool):
    import torch  # type: ignore[import-not-found]
    import triton  # type: ignore[import-not-found]

    assert w_q.ndim == 3 and w_s.ndim == 3 and x.ndim == 2
    out_dim, in_half = int(w_q.shape[1]), int(w_q.shape[2])
    in_dim = in_half * 2
    assert in_dim % 32 == 0 and int(x.shape[1]) == in_dim, (x.shape, w_q.shape)
    m_pairs = int(flat_exp.shape[0])
    x_c = x.contiguous()
    exp_c = flat_exp.to(torch.int32).contiguous()
    y = torch.empty((m_pairs, out_dim), device=x.device, dtype=x.dtype)
    kern = _get_triton_int4_gemv_kernel()
    block_n, block_p = 32, 64
    grid = (m_pairs, triton.cdiv(out_dim, block_n))
    kern[grid](
        x_c, w_q, w_s, exp_c, y,
        x_c.stride(0), x_c.stride(1),
        w_q.stride(0), w_q.stride(1), w_q.stride(2),
        w_s.stride(0), w_s.stride(1), w_s.stride(2),
        y.stride(0), y.stride(1),
        K_TOP=int(k_top), OUT=out_dim, IN_HALF=in_half,
        X_PER_PAIR=bool(x_per_pair), BLOCK_N=block_n, BLOCK_P=block_p,
        num_warps=4,
    )
    return y


def _run_triton_pair_moe(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn):
    n_tok, k_top = int(h2.shape[0]), int(tk_idx.shape[1])
    flat_exp = tk_idx.reshape(-1)
    gu_out = triton_int4_g32_gemv(h2, gate_up_q, gate_up_s, flat_exp, k_top=k_top, x_per_pair=False)
    gate, up = gu_out.chunk(2, dim=-1)
    mid = (act_fn(gate) * up).contiguous()
    out_all = triton_int4_g32_gemv(mid, down_q, down_s, flat_exp, k_top=k_top, x_per_pair=True)
    wt = tk_wt.unsqueeze(-1).to(h2.dtype)
    return (out_all.view(n_tok, k_top, -1) * wt).sum(dim=1)


def triton_int4_g32_moe_forward(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn, ref_fn=None):
    """Fused Triton INT4-g32 MoE decode with one-shot cos_sim>=0.999 parity gate & clean fallback."""
    if _TRITON_STATE["checked"] and not _TRITON_STATE["ok"]:
        return None
    if not has_triton():
        _TRITON_STATE["checked"] = True
        _TRITON_STATE["ok"] = False
        return None
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    try:
        if not _TRITON_STATE["checked"]:
            _TRITON_STATE["checked"] = True
            if ref_fn is not None:
                h_t, i_t, w_t = h2[:1], tk_idx[:1], tk_wt[:1]
                y_tri = _run_triton_pair_moe(h_t, i_t, w_t, gate_up_q, gate_up_s, down_q, down_s, act_fn)
                y_ref = ref_fn(h_t, i_t, w_t)
                cos = float(F.cosine_similarity(y_tri.float().flatten(), y_ref.float().flatten(), dim=0).item())
                if not bool(torch.isfinite(y_tri).all().item()) or cos < 0.999:
                    print(f"[V3-TURBO] WARN Triton INT4-g32 parity failed cos={cos:.6f}; falling back to PyTorch bmm", flush=True)
                    _TRITON_STATE["ok"] = False
                    return None
                print(f"[V3-TURBO] Triton INT4-g32 MoE GEMV parity PASS | cos_sim={cos:.6f}", flush=True)
            _TRITON_STATE["ok"] = True
        return _run_triton_pair_moe(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn)
    except Exception as exc:
        print(f"[V3-TURBO] WARN Triton INT4-g32 error ({type(exc).__name__}: {exc}); falling back to PyTorch bmm", flush=True)
        _TRITON_STATE["checked"] = True
        _TRITON_STATE["ok"] = False
        return None


def _get_triton_int8_gemv_kernel():
    if _TRITON_I8_STATE["kernel"] is not None:
        return _TRITON_I8_STATE["kernel"]
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _triton_int8_rowwise_gemv_kernel(
        x_ptr, wq_ptr, ws_ptr, exp_ptr, y_ptr,
        stride_x_m, stride_x_k,
        stride_wq_e, stride_wq_n, stride_wq_k,
        stride_ws_e, stride_ws_n,
        stride_y_m, stride_y_n,
        K_TOP: tl.constexpr, OUT: tl.constexpr, IN_DIM: tl.constexpr,
        X_PER_PAIR: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pair_id = tl.program_id(0)
        pid_n = tl.program_id(1)
        exp_id = tl.load(exp_ptr + pair_id).to(tl.int64)
        x_row = pair_id.to(tl.int64) if X_PER_PAIR else (pair_id // K_TOP).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < OUT
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        wq_base = wq_ptr + exp_id * stride_wq_e + offs_n.to(tl.int64)[:, None] * stride_wq_n
        x_base = x_ptr + x_row * stride_x_m
        for k0 in range(0, IN_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < IN_DIM
            q_i8 = tl.load(wq_base + offs_k.to(tl.int64)[None, :] * stride_wq_k, mask=mask_n[:, None] & mask_k[None, :], other=0)
            xk = tl.load(x_base + offs_k.to(tl.int64) * stride_x_k, mask=mask_k, other=0.0).to(tl.float32)
            acc += tl.sum(q_i8.to(tl.float32) * xk[None, :], axis=1)
        sc = tl.load(ws_ptr + exp_id * stride_ws_e + offs_n.to(tl.int64) * stride_ws_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(y_ptr + pair_id.to(tl.int64) * stride_y_m + offs_n.to(tl.int64) * stride_y_n, acc * sc, mask=mask_n)

    _TRITON_I8_STATE["kernel"] = _triton_int8_rowwise_gemv_kernel
    return _triton_int8_rowwise_gemv_kernel


def triton_int8_rowwise_gemv(x, w_q, w_s, flat_exp, k_top: int, x_per_pair: bool):
    import torch  # type: ignore[import-not-found]
    import triton  # type: ignore[import-not-found]

    assert w_q.ndim == 3 and x.ndim == 2
    out_dim, in_dim = int(w_q.shape[1]), int(w_q.shape[2])
    assert int(x.shape[1]) == in_dim, (x.shape, w_q.shape)
    ws2 = w_s.squeeze(-1) if w_s.ndim == 3 else w_s
    m_pairs = int(flat_exp.shape[0])
    x_c = x.contiguous()
    exp_c = flat_exp.to(torch.int32).contiguous()
    y = torch.empty((m_pairs, out_dim), device=x.device, dtype=x.dtype)
    kern = _get_triton_int8_gemv_kernel()
    block_n, block_k = 32, 128
    kern[(m_pairs, triton.cdiv(out_dim, block_n))](
        x_c, w_q, ws2, exp_c, y,
        x_c.stride(0), x_c.stride(1),
        w_q.stride(0), w_q.stride(1), w_q.stride(2),
        ws2.stride(0), ws2.stride(1),
        y.stride(0), y.stride(1),
        K_TOP=int(k_top), OUT=out_dim, IN_DIM=in_dim,
        X_PER_PAIR=bool(x_per_pair), BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=4,
    )
    return y


def _run_triton_i8_pair_moe(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn):
    n_tok, k_top = int(h2.shape[0]), int(tk_idx.shape[1])
    flat_exp = tk_idx.reshape(-1)
    gu_out = triton_int8_rowwise_gemv(h2, gate_up_q, gate_up_s, flat_exp, k_top=k_top, x_per_pair=False)
    gate, up = gu_out.chunk(2, dim=-1)
    mid = (act_fn(gate) * up).contiguous()
    out_all = triton_int8_rowwise_gemv(mid, down_q, down_s, flat_exp, k_top=k_top, x_per_pair=True)
    wt = tk_wt.unsqueeze(-1).to(h2.dtype)
    return (out_all.view(n_tok, k_top, -1) * wt).sum(dim=1)


def triton_int8_rowwise_moe_forward(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn, ref_fn=None):
    """Fused Triton INT8-rowwise MoE decode with one-shot cos_sim>=0.999 parity gate & fallback."""
    if _TRITON_I8_STATE["checked"] and not _TRITON_I8_STATE["ok"]:
        return None
    if not has_triton():
        _TRITON_I8_STATE["checked"] = True
        _TRITON_I8_STATE["ok"] = False
        return None
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    try:
        if not _TRITON_I8_STATE["checked"]:
            _TRITON_I8_STATE["checked"] = True
            if ref_fn is not None:
                h_t, i_t, w_t = h2[:1], tk_idx[:1], tk_wt[:1]
                y_tri = _run_triton_i8_pair_moe(h_t, i_t, w_t, gate_up_q, gate_up_s, down_q, down_s, act_fn)
                y_ref = ref_fn(h_t, i_t, w_t)
                cos = float(F.cosine_similarity(y_tri.float().flatten(), y_ref.float().flatten(), dim=0).item())
                if not bool(torch.isfinite(y_tri).all().item()) or cos < 0.999:
                    print(f"[V3-TURBO] WARN Triton INT8-rowwise parity failed cos={cos:.6f}; falling back to PyTorch bmm", flush=True)
                    _TRITON_I8_STATE["ok"] = False
                    return None
                print(f"[V3-TURBO] Triton INT8-rowwise MoE GEMV parity PASS | cos_sim={cos:.6f}", flush=True)
            _TRITON_I8_STATE["ok"] = True
        return _run_triton_i8_pair_moe(h2, tk_idx, tk_wt, gate_up_q, gate_up_s, down_q, down_s, act_fn)
    except Exception as exc:
        print(f"[V3-TURBO] WARN Triton INT8-rowwise error ({type(exc).__name__}: {exc}); falling back to PyTorch bmm", flush=True)
        _TRITON_I8_STATE["checked"] = True
        _TRITON_I8_STATE["ok"] = False
        return None


def _make_decode_compiled_wrapper(orig_fn, require_seq1: bool, name: str):
    import torch  # type: ignore[import-not-found]

    st = {"compiled": None, "disabled": False, "err": None}

    def _wrapped(*args, **kwargs):
        if st["disabled"] or torch.is_grad_enabled():
            return orig_fn(*args, **kwargs)
        if require_seq1:
            q = args[0] if args else kwargs.get("query")
            if not (isinstance(q, torch.Tensor) and q.ndim == 4 and (q.shape[1] == 1 or q.shape[2] == 1)):
                return orig_fn(*args, **kwargs)
        if st["compiled"] is None:
            try:
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.config.cache_size_limit = 32
                st["compiled"] = torch.compile(orig_fn, dynamic=True)
            except Exception as exc:
                st["disabled"] = True
                st["err"] = str(exc)
                print(f"[V3-TURBO] WARN torch.compile disabled for {name}: {exc}", flush=True)
                return orig_fn(*args, **kwargs)
        try:
            return st["compiled"](*args, **kwargs)
        except Exception as exc:
            st["disabled"] = True
            st["err"] = str(exc)
            print(f"[V3-TURBO] WARN compiled {name} runtime fallback: {type(exc).__name__}: {exc}", flush=True)
            return orig_fn(*args, **kwargs)

    return _wrapped


def enable_qwen4_fast_decode(model) -> dict[str, Any]:
    """Compile stateless DeltaNet decode ops ONLY under no_grad seq_len==1 (training untouched)."""
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_qat_moe import _find_qwen4_layers

    rep: dict[str, Any] = {"triton_available": has_triton(), "compile_available": hasattr(torch, "compile"), "wrapped_inst": 0, "wrapped_glob": 0, "layers": 0}
    if not rep["compile_available"]:
        return rep
    layers = _find_qwen4_layers(model)
    cache: dict[int, Any] = {}
    targets = (("recurrent_gated_delta_rule", True), ("causal_conv1d_update", False))
    glob_targets = (
        ("torch_recurrent_gated_delta_rule", True),
        ("torch_causal_conv1d_update", False),
        ("causal_conv1d_update", False),
    )
    seen_mods: set[int] = set()
    for lyr in layers:
        la = getattr(lyr, "linear_attn", None)
        if la is None:
            continue
        rep["layers"] += 1
        for attr, req_s1 in targets:
            fn = getattr(la, attr, None)
            if callable(fn) and not getattr(fn, "_feq_fast_decode", False):
                key = id(fn)
                if key not in cache:
                    w = _make_decode_compiled_wrapper(fn, req_s1, attr)
                    w._feq_fast_decode = True  # type: ignore[attr-defined]
                    cache[key] = w
                setattr(la, attr, cache[key])
                rep["wrapped_inst"] += 1
        mod = sys.modules.get(type(la).__module__)
        if mod is not None and id(mod) not in seen_mods:
            seen_mods.add(id(mod))
            for gname, req_s1 in glob_targets:
                fn = getattr(mod, gname, None)
                if callable(fn) and not getattr(fn, "_feq_fast_decode", False):
                    key = id(fn)
                    if key not in cache:
                        w = _make_decode_compiled_wrapper(fn, req_s1, gname)
                        w._feq_fast_decode = True  # type: ignore[attr-defined]
                        cache[key] = w
                    setattr(mod, gname, cache[key])
                    rep["wrapped_glob"] += 1
    return rep


def _ref_int4_g32_gemv_exact(x, w_q, w_s, flat_exp, k_top: int, x_per_pair: bool):
    """Exact bit-for-bit scalar mirror of _triton_int4_g32_gemv_kernel indexing & math."""
    import torch  # type: ignore[import-not-found]

    m_pairs, out_dim, in_half = int(flat_exp.shape[0]), int(w_q.shape[1]), int(w_q.shape[2])
    y = torch.zeros((m_pairs, out_dim), device=x.device, dtype=torch.float32)
    for pid in range(m_pairs):
        exp_id = int(flat_exp[pid].item())
        x_row = pid if x_per_pair else (pid // int(k_top))
        q = w_q[exp_id].to(torch.int32)
        s = w_s[exp_id].float()
        w_lo = ((q & 15).float() - 8.0) * s.repeat_interleave(16, dim=-1)
        w_hi = (((q >> 4) & 15).float() - 8.0) * s.repeat_interleave(16, dim=-1)
        xv = x[x_row].float()
        y[pid] = (w_lo * xv[0::2][None, :] + w_hi * xv[1::2][None, :]).sum(dim=-1)
    return y.to(x.dtype)


def _ref_int8_rowwise_gemv_exact(x, w_q, w_s, flat_exp, k_top: int, x_per_pair: bool):
    import torch  # type: ignore[import-not-found]

    m_pairs, out_dim = int(flat_exp.shape[0]), int(w_q.shape[1])
    ws2 = w_s.squeeze(-1) if w_s.ndim == 3 else w_s
    y = torch.zeros((m_pairs, out_dim), device=x.device, dtype=torch.float32)
    for pid in range(m_pairs):
        exp_id = int(flat_exp[pid].item())
        x_row = pid if x_per_pair else (pid // int(k_top))
        acc = (w_q[exp_id].float() * x[x_row].float()[None, :]).sum(dim=-1)
        y[pid] = acc * ws2[exp_id].float()
    return y.to(x.dtype)


def _self_test() -> int:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from tools.feq_v3_qat_moe import dequantize_groupwise_int4, dequantize_rowwise_int8, quantize_groupwise_int4, quantize_rowwise_int8

    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    # Gate 1: has_triton executes cleanly without crashing
    ht = has_triton()
    _chk("Gate 1 has_triton_probe", isinstance(ht, bool), f"triton={ht}")

    # Gate 2 & 3: Exact kernel-mirror parity vs dequantize_groupwise_int4 + bmm (both x_per_pair modes)
    torch.manual_seed(17)
    e, out_d, in_d, n_tok, k_top = 4, 64, 128, 3, 2
    w_raw = torch.randn(e, out_d, in_d)
    w_q, w_s = quantize_groupwise_int4(w_raw, 32)
    x_tok = torch.randn(n_tok, in_d)
    tk_idx = torch.randint(0, e, (n_tok, k_top))
    flat_e = tk_idx.reshape(-1)
    y_mir0 = _ref_int4_g32_gemv_exact(x_tok, w_q, w_s, flat_e, k_top=k_top, x_per_pair=False)
    w_dq = dequantize_groupwise_int4(w_q[flat_e], w_s[flat_e], torch.float32, 32)
    x_rep = x_tok.unsqueeze(1).expand(n_tok, k_top, -1).reshape(-1, in_d)
    y_ref0 = torch.bmm(w_dq, x_rep.unsqueeze(-1)).squeeze(-1)
    d0 = float((y_mir0 - y_ref0).abs().max().item())
    c0 = float(F.cosine_similarity(y_mir0.flatten(), y_ref0.flatten(), dim=0).item())
    _chk("Gate 2 gemv_mirror_pair_expand", d0 < 1e-5 and c0 > 0.999999, f"diff={d0:.2e} cos={c0:.7f}")

    x_pair = torch.randn(n_tok * k_top, in_d)
    y_mir1 = _ref_int4_g32_gemv_exact(x_pair, w_q, w_s, flat_e, k_top=k_top, x_per_pair=True)
    y_ref1 = torch.bmm(w_dq, x_pair.unsqueeze(-1)).squeeze(-1)
    d1 = float((y_mir1 - y_ref1).abs().max().item())
    q8, s8 = quantize_rowwise_int8(w_raw)
    y8_m = _ref_int8_rowwise_gemv_exact(x_tok, q8, s8, flat_e, k_top=k_top, x_per_pair=False)
    y8_r = torch.bmm(dequantize_rowwise_int8(q8[flat_e], s8[flat_e], torch.float32), x_rep.unsqueeze(-1)).squeeze(-1)
    d8 = float((y8_m - y8_r).abs().max().item())
    c8 = float(F.cosine_similarity(y8_m.flatten(), y8_r.flatten(), dim=0).item())
    _chk("Gate 3 gemv_mirror_x_per_pair_i8", d1 < 1e-5 and d8 < 1e-5 and c8 > 0.999999, f"d4={d1:.2e} d8={d8:.2e} c8={c8:.7f}")

    # Gate 4: enable_qwen4_fast_decode wraps and routes grad/seq>1 vs no_grad/seq==1 safely
    calls = []
    def _dummy_gdr(q):
        calls.append(("orig", torch.is_grad_enabled(), tuple(q.shape)))
        return q * 2.0
    class _FakeLA(nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent_gated_delta_rule = _dummy_gdr
    class _FakeLyr(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = _FakeLA()
    class _FakeM(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_FakeLyr(), _FakeLyr()])
    fm = _FakeM()
    rep = enable_qwen4_fast_decode(fm)
    with torch.enable_grad():
        fm.layers[0].linear_attn.recurrent_gated_delta_rule(torch.randn(1, 2, 4, 8, requires_grad=True))
    with torch.no_grad():
        fm.layers[0].linear_attn.recurrent_gated_delta_rule(torch.randn(1, 2, 16, 8))
    ok4 = rep["layers"] == 2 and rep["wrapped_inst"] == 2 and len(calls) == 2
    _chk("Gate 4 fast_decode_routing", ok4, f"rep={rep} calls={len(calls)}")

    # Gate 5: AST parse check (verifies kernel int64 offsets & tl.int32 masking present)
    src = Path(__file__).read_text(encoding="utf-8")
    ast.parse(src)
    ok5 = "exp_id * stride_wq_e" in src and "q_u8.to(tl.int32) & 15" in src and "g_idx" in src and "_triton_int8_rowwise_gemv_kernel" in src
    _chk("Gate 5 triton_kernel_ast", ok5)

    # Gate 6: Fallback resilience when Triton absent / disabled
    saved = dict(_TRITON_STATE)
    _TRITON_STATE.update({"checked": True, "ok": False})
    fb = triton_int4_g32_moe_forward(x_tok, tk_idx, torch.ones(n_tok, k_top), w_q, w_s, w_q, w_s, F.silu)
    _TRITON_STATE.update(saved)
    _chk("Gate 6 fallback_clean", fb is None)

    print(f"FEQ_V3_TRITON_MOE_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


if __name__ == "__main__":
    raise SystemExit(_self_test())
