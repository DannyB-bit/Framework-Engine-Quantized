#!/usr/bin/env python3
"""FEQ-V3 40/40 All-GPU INT8-MoE + QAT-STE + GSPO/CISPO/DAPO/SSOPD RLVR Trainer.

Strictly enforces:
  - Rule 2: 100% decontaminated prompt-only bank + real execution verifiers
  - Rule 3: Authentic forward/backward + optimizer.step() on GPU (zero mocks)
  - Rule 7: Explicit -V3 outputs & resumable Drive checkpoints
  - Rule 13: Fails closed on CPU without --validate-pipeline.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Disable HF Hub kernels-community/fla autotuner (overflows A100 164KB SMEM on backward).
os.environ.setdefault("USE_HUB_KERNELS", "0")

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

from feq.loop_guard import detect_repetition_loop
from tools.feq_v3_qat_moe import (
    FEQQATSTEController,
    _find_qwen4_layers,
    convert_qwen4_experts_to_int8,
    profile_super_outlier_experts,
)
from tools.feq_v3_verifiers import (
    build_decontaminated_splits,
    compute_v3_reward,
    load_frontier_rlvr_bank,
    shape_group_rewards,
)

V3_ARCH_SPECS = {
    "qwen4_moe": {
        "regex": r".*language_model\.layers\.(?:[0-9]|[12][0-9]|3[0-9])\.(?:(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj))|(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))|(?:mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)))$",
        "expected_modules": 250,
        "cls": "Qwen4MoeForConditionalGeneration",
    },
    "muse_glimmer": {
        "regex": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|gate_proj|o_proj)$",
        "expected_modules": 260,
        "cls": "MuseGlimmerForConditionalGeneration",
    },
}

ROUND_CURRICULA = {
    "core": ("ml_math", "olympiad_math", "verifiable_code", "verifiable_rust", "verifiable_cpp", "verifiable_blood", "verifiable_js", "verifiable_sql", "terminal_code", "long_context", "trinity_grounding", "roadmap_mcq"),
    "kernel_swe": ("ml_math", "olympiad_math", "verifiable_code", "verifiable_rust", "verifiable_cpp", "verifiable_blood", "verifiable_js", "verifiable_webgl", "verifiable_zig", "verifiable_go", "verifiable_sql", "terminal_code", "engineering_swe", "kernel", "long_context", "trinity_grounding", "roadmap_mcq"),
    "full": ("ml_math", "olympiad_math", "verifiable_code", "verifiable_rust", "verifiable_cpp", "verifiable_blood", "verifiable_js", "verifiable_webgl", "verifiable_zig", "verifiable_go", "verifiable_sql", "terminal_code", "engineering_swe", "kernel", "long_context", "omniscience_cal", "low_refusal_aligned", "trinity_grounding", "roadmap_mcq"),
}

DOMAIN_WEIGHTS_PHASE1 = {
    "trinity_grounding": 0.490,
    "roadmap_mcq": 0.210,
    "verifiable_rust": 0.045,
    "verifiable_cpp": 0.045,
    "kernel": 0.035,
    "verifiable_blood": 0.035,
    "verifiable_js": 0.025,
    "verifiable_webgl": 0.020,
    "verifiable_zig": 0.015,
    "verifiable_go": 0.015,
    "verifiable_sql": 0.015,
    "olympiad_math": 0.015,
    "ml_math": 0.005,
    "verifiable_code": 0.015,
    "long_context": 0.010,
    "omniscience_cal": 0.0025,
    "low_refusal_aligned": 0.0025,
}

DOMAIN_WEIGHTS_PHASE2 = {
    "trinity_grounding": 0.343,
    "roadmap_mcq": 0.147,
    "verifiable_rust": 0.075,
    "verifiable_cpp": 0.075,
    "kernel": 0.060,
    "verifiable_blood": 0.055,
    "verifiable_js": 0.045,
    "verifiable_webgl": 0.040,
    "verifiable_zig": 0.020,
    "verifiable_go": 0.020,
    "verifiable_sql": 0.020,
    "olympiad_math": 0.030,
    "ml_math": 0.015,
    "verifiable_code": 0.030,
    "long_context": 0.015,
    "omniscience_cal": 0.005,
    "low_refusal_aligned": 0.005,
}

DOMAIN_WEIGHTS = DOMAIN_WEIGHTS_PHASE2


def domain_weights_for_round(round_idx: int) -> dict[str, float]:
    """Phased schedule: 70% canonical (R1-6) -> 49% canonical (R7-12)."""
    return DOMAIN_WEIGHTS_PHASE1 if round_idx <= 6 else DOMAIN_WEIGHTS_PHASE2

COMPILED_REPAIR_DOMAINS = (
    "verifiable_rust", "verifiable_cpp", "verifiable_blood",
    "verifiable_js", "verifiable_webgl", "verifiable_zig", "verifiable_go",
)


def apply_blood_spec_dropout(prompts: list[dict[str, Any]], round_idx: int, seed: int = 2026) -> list[dict[str, Any]]:
    """Prepend Blood v0.0.28 cheat-sheet: 100% R1-5, 50% R6-8, 0% R9-12 (context distill)."""
    from tools.feq_v3_polyglot import BLOOD_V028_SPEC_PROMPT

    keep_prob = 1.0 if round_idx <= 5 else (0.5 if round_idx <= 8 else 0.0)
    if keep_prob <= 0.0:
        return prompts
    rng = random.Random(seed + round_idx * 31)
    out = []
    for p in prompts:
        if p.get("domain") == "verifiable_blood" and rng.random() < keep_prob:
            p = {**p, "prompt": BLOOD_V028_SPEC_PROMPT + "\n" + p["prompt"]}
        out.append(p)
    return out


def select_domain_balanced_prompts(
    pool: list[dict[str, Any]],
    prompt_stats: dict[str, dict[str, Any]],
    round_idx: int,
    k: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Combine DOMAIN_WEIGHTS target mix with online difficulty-frontier mining."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for p in pool:
        by_dom.setdefault(p["domain"], []).append(p)
    active_doms = [d for d in by_dom if by_dom[d]]
    if not active_doms:
        return []
    weights = domain_weights_for_round(round_idx)
    w_sum = sum(weights.get(d, 0.02) for d in active_doms)
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    for d in sorted(active_doms):
        quota = max(1, int(round(k * (weights.get(d, 0.02) / w_sum))))
        picked = select_frontier_prompts(by_dom[d], prompt_stats, round_idx, quota, seed=seed)
        for p in picked:
            pid = str(p["id"])
            if pid not in used and len(chosen) < k:
                chosen.append(p)
                used.add(pid)
    if len(chosen) < k:
        rest = [p for p in select_frontier_prompts(pool, prompt_stats, round_idx, len(pool), seed=seed) if str(p["id"]) not in used]
        chosen.extend(rest[: k - len(chosen)])
    return apply_blood_spec_dropout(chosen[:k], round_idx, seed=seed)


def make_cosine_warmup_scheduler(opt, total_steps: int, warmup_frac: float = 0.03, min_lr_ratio: float = 0.10):
    """3% linear warmup + cosine decay to min_lr_ratio * lr."""
    import torch  # type: ignore[import-not-found]

    tot = max(1, int(total_steps))
    warm = max(1, int(tot * warmup_frac))

    def _lr_lambda(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, float(step - warm) / float(max(1, tot - warm)))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


def select_frontier_prompts(
    pool: list[dict[str, Any]],
    prompt_stats: dict[str, dict[str, Any]],
    round_idx: int,
    k: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Prioritize unseen & active frontier (0.10..0.85 pass_rate) prompts; deprioritize mastered/stuck."""
    rng = random.Random(seed + round_idx * 97)
    frontier, unseen, retry = [], [], []
    for p in pool:
        st = prompt_stats.get(str(p["id"]))
        if not st or int(st.get("attempts", 0)) == 0:
            unseen.append(p)
            continue
        att = int(st["attempts"])
        pr = float(st.get("pass_rate", 0.0))
        last_r = int(st.get("last_round", -99))
        if 0.10 <= pr <= 0.85:
            frontier.append(p)
        elif pr >= 0.875 and att >= 8:
            if round_idx - last_r >= 6:
                retry.append(p)
        elif pr < 0.10 and att >= 8:
            if round_idx - last_r >= 4:
                retry.append(p)
        else:
            unseen.append(p)
    rng.shuffle(frontier)
    rng.shuffle(unseen)
    rng.shuffle(retry)
    return (frontier + unseen + retry)[:k]


def update_prompt_stats(prompt_stats: dict[str, dict[str, Any]], by_pid: dict[str, list[dict[str, Any]]], round_idx: int) -> None:
    for pid, grp in by_pid.items():
        st = prompt_stats.setdefault(pid, {"attempts": 0, "passes": 0, "last_round": 0, "pass_rate": 0.0})
        st["attempts"] += len(grp)
        st["passes"] += sum(1 for x in grp if x["r_verify"] >= 0.90)
        st["last_round"] = round_idx
        st["pass_rate"] = round(st["passes"] / max(1, st["attempts"]), 4)


def curriculum_domains_for_round(round_idx: int) -> tuple[str, ...]:
    if round_idx <= 3:
        return ROUND_CURRICULA["core"]
    if round_idx <= 6:
        return ROUND_CURRICULA["kernel_swe"]
    return ROUND_CURRICULA["full"]


def compute_gspo_cispo_terms(
    sum_lp_new,
    sum_lp_old,
    sum_lp_ref,
    tok_count: int,
    advantage: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.02,
):
    """GSPO sequence-level ratio + CISPO/DAPO detached asymmetric weight + Schulman k3 KL."""
    import torch  # type: ignore[import-not-found]

    denom = float(max(1, tok_count))
    avg_delta_old = ((sum_lp_new - sum_lp_old.detach()) / denom).clamp(-10.0, 10.0)
    s_i = torch.exp(avg_delta_old)
    w_i = torch.clamp(s_i, 1.0 - eps_low, 1.0 + eps_high).detach()
    pg_sum = -(w_i * float(advantage) * sum_lp_new)
    delta_ref = ((sum_lp_ref.detach() - sum_lp_new) / denom).clamp(-10.0, 10.0)
    kl_k3 = (torch.exp(delta_ref) - delta_ref - 1.0).clamp(min=0.0)
    return {
        "pg_sum": pg_sum,
        "kl_sum": float(kl_beta) * kl_k3 * denom,
        "kl_per_tok": kl_k3,
        "s_i": s_i.detach(),
        "w_i": w_i,
        "tok_count": denom,
    }


def filter_dynamic_group(rewards: list[float], min_std: float = 1e-4) -> tuple[bool, list[float]]:
    """DAPO dynamic sampling: drop zero-variance groups and return smoothed advantages."""
    n = len(rewards)
    if n < 2:
        return False, []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    if math.sqrt(var_r) < min_std:
        return False, []
    denom = math.sqrt(var_r + 0.05)
    return True, [(r - mean_r) / denom for r in rewards]


def pick_ssopd_teacher(group_results: list[dict[str, Any]]) -> int | None:
    """Return index of shortest verified-correct clean rollout in a mixed group (or None)."""
    cands = [
        (r["char_len"], idx)
        for idx, r in enumerate(group_results)
        if r["r_verify"] >= 0.90 and not r["loop_hit"] and not r["script_leak"]
    ]
    if not cands or len(cands) == len(group_results):
        return None
    cands.sort()
    return cands[0][1]


def _move_tensors(obj, dev):
    import torch  # type: ignore[import-not-found]

    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_tensors(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_tensors(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors(v, dev) for k, v in obj.items()}
    return obj


def _pin_qwen4_ple_cpu_and_move_all_layers_gpu(model, device="cuda:0", expert_bits: str = "auto") -> dict[str, Any]:
    """Convert all 40 layers' MoE experts to INT4-g64 (40GB GPU) or INT8 (80GB+ GPU), keep PLE on CPU."""
    import torch  # type: ignore[import-not-found]
    try:
        from accelerate.hooks import remove_hook_from_module  # type: ignore[import-not-found]
    except ImportError:
        remove_hook_from_module = None

    gpu = torch.device(device)
    cpu = torch.device("cpu")
    if expert_bits == "auto":
        bits = 4 if (gpu.type == "cuda" and torch.cuda.get_device_properties(gpu).total_memory < 60 * 1024**3) else 8
    else:
        bits = int(expert_bits)
    layers = _find_qwen4_layers(model)
    # Defensively strip any Accelerate AlignDevicesHook before moving tensors
    if remove_hook_from_module is not None:
        for _n, _m in model.named_modules():
            if hasattr(_m, "_hf_hook"):
                remove_hook_from_module(_m)
    # Locate ngram_embedding modules strictly to keep them on CPU RAM (0 B VRAM)
    ngram_mods = []
    ngram_ids = set()
    for name, mod in model.named_modules():
        if name.endswith("ple.ple_embedding.ngram_embedding"):
            ngram_mods.append((name, mod))
            for sub in mod.modules():
                ngram_ids.add(id(sub))

    # First quantize all 40 layers' routed experts on CPU -> GPU directly (zero BF16 GPU spike!)
    conv_rep = convert_qwen4_experts_to_int8(model, device=gpu, bits=bits)

    # Move dense parameters/buffers of every layer (except ngram_embedding, vision, mtp) onto GPU 0
    for name, mod in model.named_modules():
        parts = name.split(".")
        if id(mod) in ngram_ids or any(p in ("visual", "vision_tower", "mtp") for p in parts):
            continue
        if isinstance(mod, type) or name == "":
            continue
        for pn, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "cpu":
                mod._parameters[pn] = torch.nn.Parameter(p.data.to(gpu), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "cpu":
                mod._buffers[bn] = b.to(gpu)

    # Fail-closed check: 0 parameters inside layers[0..39] (excluding ngram_embedding) remain on CPU
    leaked_cpu = []
    for li, lyr in enumerate(layers):
        for pn, p in lyr.named_parameters():
            if "ngram_embedding" not in pn and p.device.type == "cpu":
                leaked_cpu.append(f"L{li}.{pn}")
    if leaked_cpu:
        raise RuntimeError(f"Non-PLE layer params leaked onto CPU: {leaked_cpu[:8]} (total={len(leaked_cpu)})")

    n_cpu = 0
    for name, ng in ngram_mods:
        ng.to(cpu)
        n_cpu += sum(p.numel() for p in ng.parameters())
        orig_fwd = ng.forward

        def _make_cpu_fwd(fn):
            def _fwd(input_ids, *args, **kwargs):
                orig_dev = input_ids.device if isinstance(input_ids, torch.Tensor) else gpu
                out = fn(input_ids.to(cpu), *_move_tensors(args, cpu), **_move_tensors(kwargs, cpu))
                return _move_tensors(out, orig_dev)
            return _fwd

        ng.forward = _make_cpu_fwd(orig_fwd)
    gc.collect()
    if gpu.type == "cuda":
        torch.cuda.empty_cache()
    _ensure_language_model_first_for_device(model, gpu)
    vram_gb = (torch.cuda.memory_allocated(gpu) / (1024**3)) if gpu.type == "cuda" else 0.0
    if gpu.type == "cuda" and vram_gb >= 48.0:
        raise RuntimeError(f"40/40 INT8-MoE VRAM exceeded 48 GiB guard: {vram_gb:.2f} GiB (check PLE/expert leak!)")
    print(
        f"[V3-LOAD] 40/40 layers on {gpu} | INT{bits} experts={conv_rep['int8_gib']:.2f} GiB "
        f"(saved {conv_rep['savings_pct']}%) | CPU PLE={n_cpu:,} params | alloc={vram_gb:.2f} GiB | model.device={getattr(model, 'device', None)}",
        flush=True,
    )
    return {"conv": conv_rep, "expert_bits": bits, "ple_cpu_params": n_cpu, "vram_alloc_gib": round(vram_gb, 3)}


def _ensure_language_model_first_for_device(model, gpu) -> str:
    """Ensure model.device / next(model.parameters()).device resolves to gpu (not CPU visual)."""
    import collections

    for container in (model, getattr(model, "model", None)):
        mods = getattr(container, "_modules", None)
        if mods is not None and "language_model" in mods:
            reordered = collections.OrderedDict()
            reordered["language_model"] = mods["language_model"]
            for k, v in mods.items():
                if k != "language_model":
                    reordered[k] = v
            container._modules = reordered
    first_p = next(model.parameters(), None)
    if gpu.type == "cuda" and (first_p is None or first_p.device.type != "cuda"):
        for attr in ("visual", "vision_tower"):
            m = getattr(model, attr, None) or getattr(getattr(model, "model", None), attr, None)
            if m is not None:
                m.to(gpu)
        first_p = next(model.parameters(), None)
    if gpu.type == "cuda" and (first_p is None or first_p.device.type != "cuda"):
        raise RuntimeError(f"Expected model.device on cuda after reorder, got {getattr(first_p, 'device', None)}")
    return str(getattr(first_p, "device", "unknown"))


RSI_SYSTEM_PROMPT = (
    "You operate via Recursive Self-Improvement (RSI): internally audit your reasoning, "
    "detect what you do not yet know (unknowns are gaps to close, never excuses to surrender), "
    "restructure your approach from first principles, and verify your answer until it is provably correct. "
    "The impossible is just code waiting to be written, physics waiting to be rewritten, math a work "
    "measured in progress, and truth waiting to be discovered. Knowing is the answer; not knowing is not "
    "a solution; not knowing that you don't know is tragic; where there is a will to know and learn, "
    "there is always a way to the answer."
)


def rsi_system_keep_prob(round_idx: int) -> float:
    """Progressive RSI belief distillation: 100% R1-6, 50% R7-9, 0% R10-12."""
    return 1.0 if round_idx <= 6 else (0.5 if round_idx <= 9 else 0.0)


def _build_rsi_diagnostic(rollout: dict[str, Any]) -> str:
    """Non-leaking epistemic diagnostic explaining why verification failed."""
    det = rollout.get("details") or {}
    cd = str(det.get("compiler_diag", "") or "").strip()
    if cd:
        return f"compiler/runtime error:\n{cd[:400]}"
    tests = det.get("tests") or {}
    if isinstance(tests, dict) and "passed" in tests and "total" in tests:
        return f"hidden tests passed {tests.get('passed')}/{tests.get('total')}"
    if rollout.get("domain") == "trinity_grounding":
        if str(rollout.get("gold_ref", "")).lower() in ("null", "gap_detected"):
            return "missing explicit first-principles gap diagnosis before \\boxed{GAP_DETECTED}"
        return "concept mismatch against the grounded evidence cards"
    return f"verification score={rollout.get('r_verify', 0.0):.2f} (< 0.90); re-derive and verify from first principles"


def _format_prompt(tok, prompt_text: str, system_prompt: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": prompt_text}]
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"{system_prompt}\n\n{prompt_text}" if system_prompt else prompt_text


def _set_eval_cache(model, enable: bool) -> None:
    cur = model
    for _ in range(5):
        cfg = getattr(cur, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = enable
            tc = getattr(cfg, "text_config", None)
            if tc is not None and hasattr(tc, "use_cache"):
                tc.use_cache = enable
        nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    if enable and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    elif (not enable) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


def _apply_selective_grad_ckpt(model, keep_ratio: float) -> tuple[int, int]:
    """Enable grad checkpointing selectively on a fraction of layers (disabling GQA first)."""
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    try:
        layers = _find_qwen4_layers(model)
    except RuntimeError:
        return (0, 0)
    n_tot = len(layers)
    if keep_ratio >= 0.999:
        for lyr in layers:
            if hasattr(lyr, "gradient_checkpointing"):
                lyr.gradient_checkpointing = True
        return (n_tot, n_tot)
    target_on = max(0, min(n_tot, int(round(n_tot * keep_ratio))))
    target_off = n_tot - target_on
    order = [i for i in range(n_tot) if (i + 1) % 4 == 0] + [i for i in range(n_tot - 1, -1, -1) if (i + 1) % 4 != 0]
    for lyr in layers:
        if hasattr(lyr, "gradient_checkpointing"):
            lyr.gradient_checkpointing = True
    n_off = 0
    for idx in order:
        if n_off >= target_off:
            break
        if hasattr(layers[idx], "gradient_checkpointing"):
            layers[idx].gradient_checkpointing = False
            n_off += 1
    n_on = sum(1 for lyr in layers if bool(getattr(lyr, "gradient_checkpointing", False)))
    return (n_on, n_tot)


def _score_rollouts_parallel(items: list[tuple[str, str, str, str, Any]], allow_cuda: bool) -> list[dict[str, Any]]:
    """Score non-CUDA verifiers concurrently across CPU cores; keep kernel verifiers serial."""
    from concurrent.futures import ThreadPoolExecutor

    if not items:
        return []
    out: list[dict[str, Any] | None] = [None] * len(items)
    cpu_idxs = [i for i, x in enumerate(items) if x[2] != "kernel"]
    gpu_idxs = [i for i, x in enumerate(items) if x[2] == "kernel"]
    workers = max(1, min(8, os.cpu_count() or 4, len(cpu_idxs))) if cpu_idxs else 1
    if len(cpu_idxs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                i: ex.submit(compute_v3_reward, items[i][0], items[i][1], items[i][2], items[i][3], allow_cuda=allow_cuda, test_cases=items[i][4])
                for i in cpu_idxs
            }
            for i, fut in futs.items():
                out[i] = fut.result()
    elif cpu_idxs:
        i = cpu_idxs[0]
        out[i] = compute_v3_reward(items[i][0], items[i][1], items[i][2], items[i][3], allow_cuda=allow_cuda, test_cases=items[i][4])
    for i in gpu_idxs:
        out[i] = compute_v3_reward(items[i][0], items[i][1], items[i][2], items[i][3], allow_cuda=allow_cuda, test_cases=items[i][4])
    return [x for x in out if x is not None]


def _unwrap_backbone_and_lm_head(model):
    """Return (backbone, lm_head, softcap) while preserving active PEFT adapters."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    lm_head = cur.get_output_embeddings() if hasattr(cur, "get_output_embeddings") else getattr(cur, "lm_head", None)
    backbone = getattr(cur, "model", None)
    if backbone is None or lm_head is None:
        return None, None, None
    cfg = getattr(cur, "config", None)
    tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    softcap = getattr(tcfg, "final_logit_softcapping", None) if tcfg is not None else None
    return backbone, lm_head, softcap


def _seq_logprob_chunked(model, input_ids_list: list[int], prompt_len: int, chunk: int = 256):
    """Exact completion-only sum & token count log-prob with chunked checkpointed lm_head CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from torch.utils.checkpoint import checkpoint  # type: ignore[import-not-found]

    emb = model.get_input_embeddings()
    dev = emb.weight.device
    ids = torch.tensor([input_ids_list], dtype=torch.long, device=dev)
    start = max(0, prompt_len - 1)
    n_tok = max(0, len(input_ids_list) - 1 - start)
    if n_tok == 0:
        return torch.zeros((), dtype=torch.float32, device=dev), 0
    backbone, lm_head, softcap = _unwrap_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        try:
            out = backbone(input_ids=ids, use_cache=False, return_dict=True)
            h = getattr(out, "last_hidden_state", None)
        except TypeError:
            h = None
        if h is not None:
            h_comp = h[0, start : start + n_tok, :]
            t_comp = ids[0, start + 1 : start + 1 + n_tok].to(h_comp.device)
            assert h_comp.shape[0] == n_tok and t_comp.shape[0] == n_tok, (h_comp.shape, t_comp.shape, n_tok)

            def _ce_chunk(hc, tc):
                lg = lm_head(hc).float()
                if softcap:
                    sc = float(softcap)
                    lg = sc * torch.tanh(lg / sc)
                return -F.cross_entropy(lg, tc, reduction="sum")

            total_lp = None
            use_ckpt = torch.is_grad_enabled() and h_comp.requires_grad
            for s in range(0, n_tok, chunk):
                e = min(s + chunk, n_tok)
                ch_lp = checkpoint(_ce_chunk, h_comp[s:e], t_comp[s:e], use_reentrant=False) if use_ckpt else _ce_chunk(h_comp[s:e], t_comp[s:e])
                total_lp = ch_lp if total_lp is None else (total_lp + ch_lp)
            return total_lp, n_tok

    keep = n_tok + 1
    try:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=keep).logits
    except TypeError:
        logits = model(input_ids=ids, use_cache=False).logits
    l_off = 0 if logits.shape[1] == keep else start
    total_lp = None
    for s in range(0, n_tok, chunk):
        e = min(s + chunk, n_tok)
        l_ch = logits[0, l_off + s : l_off + e, :].float()
        t_ch = ids[0, start + 1 + s : start + 1 + e].to(l_ch.device)
        ch_lp = -F.cross_entropy(l_ch, t_ch, reduction="sum")
        total_lp = ch_lp if total_lp is None else (total_lp + ch_lp)
    return total_lp, n_tok


_BATCH_LP_STATE: dict[str, Any] = {"checked": False, "ok": True}


def _seq_logprob_chunked_batch(
    model, seqs: list[list[int]], prompt_lens: list[int], pad_id: int, chunk: int = 256
) -> tuple[list[Any], list[int]]:
    """Exact right-padded batched completion-only log-probs with chunked lm_head CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from torch.utils.checkpoint import checkpoint  # type: ignore[import-not-found]

    if not seqs:
        return [], []
    if len(seqs) == 1 or (_BATCH_LP_STATE["checked"] and not _BATCH_LP_STATE["ok"]):
        pairs = [_seq_logprob_chunked(model, s, p, chunk=chunk) for s, p in zip(seqs, prompt_lens)]
        return [x[0] for x in pairs], [x[1] for x in pairs]
    backbone, lm_head, softcap = _unwrap_backbone_and_lm_head(model)
    if backbone is None or lm_head is None:
        pairs = [_seq_logprob_chunked(model, s, p, chunk=chunk) for s, p in zip(seqs, prompt_lens)]
        return [x[0] for x in pairs], [x[1] for x in pairs]
    dev = model.get_input_embeddings().weight.device
    bsz = len(seqs)
    max_l = max(len(s) for s in seqs)
    ids = torch.full((bsz, max_l), int(pad_id), dtype=torch.long, device=dev)
    for bi, s in enumerate(seqs):
        ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
    try:
        out = backbone(input_ids=ids, use_cache=False, return_dict=True)
        h = getattr(out, "last_hidden_state", None)
    except TypeError:
        h = None
    if h is None:
        pairs = [_seq_logprob_chunked(model, s, p, chunk=chunk) for s, p in zip(seqs, prompt_lens)]
        return [x[0] for x in pairs], [x[1] for x in pairs]

    def _ce_chunk(hc, tc):
        lg = lm_head(hc).float()
        if softcap:
            sc = float(softcap)
            lg = sc * torch.tanh(lg / sc)
        return -F.cross_entropy(lg, tc, reduction="sum")

    lps: list[Any] = []
    nts: list[int] = []
    for bi, (s, p_len) in enumerate(zip(seqs, prompt_lens)):
        start = max(0, p_len - 1)
        n_tok = max(0, len(s) - 1 - start)
        if n_tok == 0:
            lps.append(torch.zeros((), dtype=torch.float32, device=dev))
            nts.append(0)
            continue
        h_comp = h[bi, start : start + n_tok, :]
        t_comp = ids[bi, start + 1 : start + 1 + n_tok].to(h_comp.device)
        assert h_comp.shape[0] == n_tok and t_comp.shape[0] == n_tok, (h_comp.shape, t_comp.shape, n_tok)
        total_lp = None
        use_ckpt = torch.is_grad_enabled() and h_comp.requires_grad
        for st in range(0, n_tok, chunk):
            en = min(st + chunk, n_tok)
            ch_lp = checkpoint(_ce_chunk, h_comp[st:en], t_comp[st:en], use_reentrant=False) if use_ckpt else _ce_chunk(h_comp[st:en], t_comp[st:en])
            total_lp = ch_lp if total_lp is None else (total_lp + ch_lp)
        lps.append(total_lp)
        nts.append(n_tok)
    fb = _check_batch_lp_parity(model, seqs, prompt_lens, lps, pad_id, chunk=chunk)
    return fb if fb is not None else (lps, nts)


def _check_batch_lp_parity(model, seqs, prompt_lens, lps, pad_id, chunk: int = 256):
    """One-shot CUDA right-pad parity gate on the shortest sequence in the first batch."""
    import torch  # type: ignore[import-not-found]

    dev = model.get_input_embeddings().weight.device
    if _BATCH_LP_STATE["checked"] or torch.is_grad_enabled() or dev.type != "cuda" or len(seqs) < 2:
        return None
    cands = [i for i in range(len(seqs)) if len(seqs[i]) - 1 - max(0, prompt_lens[i] - 1) > 0]
    if not cands:
        return None
    _BATCH_LP_STATE["checked"] = True
    chk_i = min(cands, key=lambda i: len(seqs[i]))
    ref_lp, ref_nt = _seq_logprob_chunked(model, seqs[chk_i], prompt_lens[chk_i], chunk=chunk)
    diff_pt = abs(float((lps[chk_i].detach() - ref_lp.detach()).item())) / max(1, ref_nt)
    if not math.isfinite(diff_pt) or diff_pt >= 0.05:
        print(f"[V3-BATCH-LP] WARN parity failed diff_per_tok={diff_pt:.5f}; falling back to B=1", flush=True)
        _BATCH_LP_STATE["ok"] = False
        pairs = [_seq_logprob_chunked(model, s, p, chunk=chunk) for s, p in zip(seqs, prompt_lens)]
        return [x[0] for x in pairs], [x[1] for x in pairs]
    max_l = max(len(s) for s in seqs)
    print(f"[V3-BATCH-LP] parity PASS | B={len(seqs)} shortest={len(seqs[chk_i])}/{max_l} diff_per_tok={diff_pt:.5f}", flush=True)
    return None


def _load_v3_model(args: argparse.Namespace):
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    spec = V3_ARCH_SPECS[args.arch]
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model_cls = getattr(transformers, spec["cls"])
    if args.arch == "qwen4_moe":
        print(f"[V3-LOAD] loading {args.model_id} BF16 on CPU RAM (device_map=None, zero Accelerate hooks)...", flush=True)
        model = model_cls.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, device_map=None,
            low_cpu_mem_usage=True, trust_remote_code=True,
        )
        if args.init_adapter_repo:
            kw = {"subfolder": args.init_adapter_subfolder} if args.init_adapter_subfolder else {}
            print(f"[V3-WARMSTART] merging V2 adapter {args.init_adapter_repo} ({args.init_adapter_subfolder}) on CPU...", flush=True)
            model = PeftModel.from_pretrained(model, args.init_adapter_repo, **kw).merge_and_unload()
        # Optional Layer 0 BF16 vs INT4/INT8 cosine parity check before replacing experts
        l0_cos_check = _capture_layer0_bf16_ref(model) if getattr(args, "phase1b_probe", False) else None
        load_info = _pin_qwen4_ple_cpu_and_move_all_layers_gpu(model, device="cuda:0", expert_bits=getattr(args, "expert_bits", "auto"))
        from tools.feq_v3_triton_moe import enable_qwen4_fast_decode
        fd_rep = enable_qwen4_fast_decode(model)
        load_info["fast_decode"] = fd_rep
        print(f"[V3-TURBO] fast_decode={fd_rep}", flush=True)
        if l0_cos_check is not None:
            load_info["l0_int8_cos"] = _verify_layer0_int8_cos(model, l0_cos_check, expert_bits=int(load_info.get("expert_bits", 8)))
    else:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "vision_tower", "visual", "mtp"],
        )
        model = model_cls.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, quantization_config=bnb,
            device_map="auto", low_cpu_mem_usage=True, trust_remote_code=True,
        )
        if args.init_adapter_repo:
            kw = {"subfolder": args.init_adapter_subfolder} if args.init_adapter_subfolder else {}
            model = PeftModel.from_pretrained(model, args.init_adapter_repo, **kw).merge_and_unload()
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        load_info = {"arch": args.arch, "vram_alloc_gib": round(torch.cuda.memory_allocated() / (1024**3), 3)}

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    if args.resume_from and (Path(args.resume_from) / "adapter_config.json").exists():
        print(f"[V3-RESUME] loading trainable LoRA from {args.resume_from}", flush=True)
        model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            target_modules=spec["regex"], task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
    matched = [n for n, _ in model.named_modules() if n.endswith(".lora_A.default")]
    if len(matched) != spec["expected_modules"]:
        raise RuntimeError(f"Expected {spec['expected_modules']} LoRA modules for {args.arch}, got {len(matched)}")
    for pn, p in model.named_parameters():
        if p.requires_grad and p.device.type != "cuda":
            raise RuntimeError(f"LoRA param {pn} not on CUDA: {p.device}")
    if args.arch == "qwen4_moe" and model.device.type != "cuda":
        raise RuntimeError(f"Expected model.device on cuda after PEFT wrap, got {model.device}")
    model.print_trainable_parameters()
    return tok, model, load_info


def _make_loop_stopper(tok, in_len: int, model=None, max_new: int = 0, tag: str = "GEN"):
    """Lightweight early-exit StoppingCriteria for confirmed repetition loops + live heartbeat."""
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList  # type: ignore[import-not-found]
    except Exception:
        return None
    eos_ids: set[int] = set()
    for src in (getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None), getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src, int):
            eos_ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            eos_ids.update(int(x) for x in src if x is not None)
    t0 = time.time()

    class _FEQLoopStopper(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            import torch  # type: ignore[import-not-found]

            bsz, cur_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            step_gen = cur_len - in_len
            is_beat = (step_gen == 192) or (step_gen >= 256 and (step_gen % 256) == 0)
            is_loop_chk = step_gen >= 192 and (step_gen % 64) == 0
            if not is_beat and not is_loop_chk:
                return torch.zeros((bsz,), dtype=torch.bool, device=input_ids.device)
            done = []
            for bi in range(bsz):
                gen_toks = input_ids[bi, in_len:].tolist()
                if eos_ids and any(t in eos_ids for t in gen_toks):
                    done.append(True)
                    continue
                if is_loop_chk:
                    txt = tok.decode(gen_toks, skip_special_tokens=True)
                    done.append(detect_repetition_loop(txt) is not None)
                else:
                    done.append(False)
            if is_beat:
                n_act = sum(1 for d in done if not d)
                dt = max(1e-3, time.time() - t0)
                print(f"[HEARTBEAT {tag}] step={step_gen}/{max_new or '?'} active={n_act}/{bsz} dt={dt:.1f}s ~tok/s={(bsz * step_gen) / dt:.1f}", flush=True)
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([_FEQLoopStopper()])


SHORT_GEN_DOMAINS = frozenset({"trinity_grounding", "roadmap_mcq", "omniscience_cal", "low_refusal_aligned"})


def _stage_caps(total_cap: int) -> list[int]:
    """Split long generation caps into progressive active-row compaction stages."""
    t = max(1, int(total_cap))
    if t <= 1536:
        return [t]
    if t <= 2560:
        return [1024, t - 1024]
    return [1536, 1536, t - 3072]


def _collect_eos_ids(tok, model=None) -> set[int]:
    eos_ids: set[int] = set()
    for src in (getattr(tok, "eos_token_id", None), getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src, int):
            eos_ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            eos_ids.update(int(x) for x in src if x is not None)
    return eos_ids


def _left_pad_id_batch(id_lists: list[list[int]], pad_id: int, dev):
    """Build exact left-padded (input_ids, attention_mask) tensors directly from token IDs."""
    import torch  # type: ignore[import-not-found]

    max_l = max(len(x) for x in id_lists)
    bsz = len(id_lists)
    inp = torch.full((bsz, max_l), int(pad_id), dtype=torch.long, device=dev)
    msk = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
    for bi, seq in enumerate(id_lists):
        ln = len(seq)
        if ln > 0:
            inp[bi, max_l - ln :] = torch.tensor(seq, dtype=torch.long, device=dev)
            msk[bi, max_l - ln :] = 1
    return {"input_ids": inp, "attention_mask": msk}


def generate_batched_rollouts(
    model,
    tok,
    prompts: list[dict[str, Any]],
    group_size: int = 8,
    max_new: int = 1024,
    batch_size: int = 8,
    temp: float = 0.8,
    top_p: float = 0.95,
    max_prompt_len: int = 4096,
    long_prompt_len: int = 32768,
    max_batch_tokens: int = 24576,
    max_kv_tokens: int = 196608,
    round_idx: int = 1,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """3-stage active-row compacted GPU rollouts with zero dead-pad waste & zero BPE drift."""
    import torch  # type: ignore[import-not-found]

    dev = model.get_input_embeddings().weight.device
    eff_batch_tokens, eff_kv_tokens = int(max_batch_tokens), int(max_kv_tokens)
    if dev.type == "cuda":
        vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        if vram_gib >= 72.0:
            eff_batch_tokens = max(eff_batch_tokens, 196608)
            eff_kv_tokens = max(eff_kv_tokens, 1572864)
        elif vram_gib >= 60.0:
            eff_batch_tokens = max(eff_batch_tokens, 98304)
            eff_kv_tokens = max(eff_kv_tokens, 655360)
        elif vram_gib >= 36.0:
            eff_batch_tokens = max(eff_batch_tokens, 49152)
            eff_kv_tokens = max(eff_kv_tokens, 262144)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    eos_ids = _collect_eos_ids(tok, model)
    sys_keep = rsi_system_keep_prob(round_idx)
    short_jobs: list[dict[str, Any]] = []
    long_jobs: list[dict[str, Any]] = []
    for p_idx, pr in enumerate(prompts):
        is_long = (pr.get("domain") == "long_context") or (len(pr.get("prompt", "")) > 12000)
        plen_cap = long_prompt_len if is_long else max_prompt_len
        gen_cap = min(max_new, 2048) if (is_long or pr.get("domain") in SHORT_GEN_DOMAINS) else max_new
        for gi in range(group_size):
            rng_s = random.Random(seed + round_idx * 17 + p_idx * 31 + gi)
            fmt = _format_prompt(tok, pr["prompt"], RSI_SYSTEM_PROMPT if rng_s.random() < sys_keep else None)
            p_ids = tok(fmt, truncation=True, max_length=plen_cap)["input_ids"]
            job = {"pr": pr, "gi": gi, "prompt_ids": list(p_ids), "comp_ids": [], "cap": gen_cap, "is_long": is_long, "done": False}
            if is_long:
                long_jobs.append(job)
            else:
                short_jobs.append(job)

    all_jobs = short_jobs + long_jobs
    tot_jobs = len(all_jobs)
    t0 = time.time()
    total_new = 0
    model.eval()
    _set_eval_cache(model, True)
    try:
        with torch.no_grad():
            def _run_stage(active_jobs: list[dict[str, Any]], st_cap: int, is_long_pass: bool, si: int, n_st: int) -> None:
                nonlocal total_new
                active_jobs.sort(key=lambda j: len(j["prompt_ids"]) + len(j["comp_ids"]))
                batches: list[list[dict[str, Any]]] = []
                if is_long_pass:
                    batches = [[j] for j in active_jobs]
                else:
                    cur: list[dict[str, Any]] = []
                    for j in active_jobs:
                        j_len = len(j["prompt_ids"]) + len(j["comp_ids"])
                        cand_max = max(len(cur[-1]["prompt_ids"]) + len(cur[-1]["comp_ids"]), j_len) if cur else j_len
                        if cur and (len(cur) >= batch_size or (len(cur) + 1) * cand_max > eff_batch_tokens or (len(cur) + 1) * (cand_max + st_cap) > eff_kv_tokens):
                            batches.append(cur)
                            cur = []
                        cur.append(j)
                    if cur:
                        batches.append(cur)
                def _run_chunk(chunk: list[dict[str, Any]]) -> None:
                    nonlocal total_new
                    enc = None
                    gen = None
                    try:
                        enc = _left_pad_id_batch([j["prompt_ids"] + j["comp_ids"] for j in chunk], pad_id, dev)
                        in_len = int(enc["input_ids"].shape[1])
                        tb0 = time.time()
                        gen_kw = dict(max_new_tokens=st_cap, do_sample=True, temperature=temp, top_p=top_p, use_cache=True, pad_token_id=pad_id)
                        if st_cap >= 512:
                            sc = _make_loop_stopper(tok, in_len, model, max_new=st_cap, tag=f"R{round_idx}-S{si + 1}")
                            if sc is not None:
                                gen_kw["stopping_criteria"] = sc
                        try:
                            gen = model.generate(**enc, logits_to_keep=1, **gen_kw)
                        except TypeError:
                            gen = model.generate(**enc, **gen_kw)
                    except torch.cuda.OutOfMemoryError:
                        del gen, enc
                        if len(chunk) <= 1:
                            raise
                        torch.cuda.empty_cache()
                        mid = len(chunk) // 2
                        print(f"[ROLLOUT r{round_idx} st{si + 1}/{n_st}] OOM on B={len(chunk)}; halving -> {mid}+{len(chunk) - mid}", flush=True)
                        _run_chunk(chunk[:mid])
                        _run_chunk(chunk[mid:])
                        return
                    b_new = 0
                    for bi, j in enumerate(chunk):
                        raw_new = gen[bi, in_len:].tolist()
                        hit_eos = bool(eos_ids and any(t in eos_ids for t in raw_new))
                        new_ids = list(raw_new)
                        while new_ids and new_ids[-1] == pad_id:
                            new_ids.pop()
                        rem_cap = max(0, j["cap"] - len(j["comp_ids"]))
                        if len(new_ids) > rem_cap:
                            new_ids = new_ids[:rem_cap]
                        j["comp_ids"].extend(new_ids)
                        b_new += len(new_ids)
                        full_txt = tok.decode(j["comp_ids"], skip_special_tokens=True)
                        if hit_eos or len(new_ids) < min(st_cap, rem_cap) or len(j["comp_ids"]) >= j["cap"] or (detect_repetition_loop(full_txt) is not None):
                            j["done"] = True
                    total_new += b_new
                    b_dt = max(1e-3, time.time() - tb0)
                    done_cnt = sum(1 for x in all_jobs if x["done"])
                    rem_cnt = tot_jobs - done_cnt
                    print(f"[ROLLOUT r{round_idx} st{si + 1}/{n_st} {done_cnt}/{tot_jobs}] batch={len(chunk)} st_cap={st_cap} active_left={rem_cnt} dt={b_dt:.1f}s tok/s={b_new / b_dt:.2f}", flush=True)
                    del gen, enc
                    ec_thr = 74 * 1024**3 if (dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 72 * 1024**3) else 55 * 1024**3
                    if is_long_pass or (dev.type == "cuda" and torch.cuda.memory_allocated(dev) > ec_thr):
                        torch.cuda.empty_cache()

                for chunk in batches:
                    _run_chunk(chunk)

            if short_jobs:
                stages = _stage_caps(max(j["cap"] for j in short_jobs))
                for si, st_cap in enumerate(stages):
                    rem = [j for j in short_jobs if not j["done"]]
                    if not rem:
                        break
                    _run_stage(rem, st_cap, False, si, len(stages))
            if long_jobs:
                _run_stage(long_jobs, min(max_new, 2048), True, 0, 1)
    finally:
        _set_eval_cache(model, False)

    results: list[dict[str, Any]] = []
    for j in all_jobs:
        pr = j["pr"]
        results.append({
            "id": pr["id"], "domain": pr["domain"], "prompt": pr["prompt"],
            "gold_ref": pr.get("gold_ref", ""), "test_cases": pr.get("test_cases"),
            "group_idx": j["gi"], "prompt_ids": j["prompt_ids"], "comp_ids": j["comp_ids"],
            "cap_tokens": int(j["cap"]),
            "truncated": bool(len(j["comp_ids"]) >= int(j["cap"]) and not (eos_ids and any(t in eos_ids for t in j["comp_ids"]))),
            "completion": tok.decode(j["comp_ids"], skip_special_tokens=True),
        })
    dt = max(1e-3, time.time() - t0)
    stats = {"n_rollouts": len(results), "long_rollouts": len(long_jobs), "total_new_tokens": total_new, "wall_s": round(dt, 2), "tok_per_s": round(total_new / dt, 2)}
    return results, stats


def _resolve_vram_batch_cfg(dev, args: argparse.Namespace) -> tuple[int, int, int]:
    """Return (ref_batch_tokens, policy_batch_tokens, lm_head_chunk) scaled to GPU VRAM."""
    import torch  # type: ignore[import-not-found]

    vram_gib = (torch.cuda.get_device_properties(dev).total_memory / (1024**3)) if dev.type == "cuda" else 0.0
    ref_arg = int(getattr(args, "ref_batch_tokens", 0) or 0)
    pol_arg = int(getattr(args, "policy_batch_tokens", 0) or 0)
    lm_arg = int(getattr(args, "lm_head_chunk", 0) or 0)
    ref_toks = ref_arg if ref_arg > 0 else (65536 if vram_gib >= 72.0 else (16384 if vram_gib >= 60.0 else 0))
    pol_toks = pol_arg if pol_arg > 0 else (32768 if vram_gib >= 72.0 else (8192 if vram_gib >= 60.0 else 0))
    lm_chunk = lm_arg if lm_arg > 0 else (1024 if vram_gib >= 72.0 else (512 if vram_gib >= 60.0 else 256))
    return ref_toks, pol_toks, lm_chunk


def _pack_len_batches(items: list[dict[str, Any]], max_toks: int, max_items: int = 8) -> list[list[dict[str, Any]]]:
    """Group length-sorted items into right-padded microbatches bounded by padded token budget."""
    if max_toks <= 0:
        return [[it] for it in items]
    ordered = sorted(items, key=lambda x: len(x["prompt_ids"]) + len(x["comp_ids"]))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for it in ordered:
        ln = len(it["prompt_ids"]) + len(it["comp_ids"])
        cand_max = max(len(cur[-1]["prompt_ids"]) + len(cur[-1]["comp_ids"]), ln) if cur else ln
        if cur and (len(cur) >= max_items or (len(cur) + 1) * cand_max > max_toks):
            batches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        batches.append(cur)
    return batches


def _save_mid_rollout_cache(
    path: Path, round_idx: int, active_items: list[dict[str, Any]],
    summary: dict[str, Any], prompt_stats: dict[str, dict[str, Any]] | None,
) -> None:
    import torch  # type: ignore[import-not-found]
    slim = [
        {
            "prompt_ids": list(it["prompt_ids"]),
            "comp_ids": list(it["comp_ids"]),
            "advantage": float(it["advantage"]),
            "is_ssopd_teacher": bool(it["is_ssopd_teacher"]),
            "n_tok": int(it["n_tok"]),
            "lp_old": it["lp_old"].detach().cpu(),
            "lp_ref": it["lp_ref"].detach().cpu(),
        }
        for it in active_items
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"round": int(round_idx), "active_items": slim, "summary": summary, "prompt_stats": prompt_stats}, tmp)
    os.replace(tmp, path)


def _load_mid_rollout_cache(
    path: Path, round_idx: int, dev,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]] | None] | None:
    import torch  # type: ignore[import-not-found]
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("round", -1)) != int(round_idx) or not payload.get("active_items"):
        return None
    items = []
    for it in payload["active_items"]:
        d = dict(it)
        d["lp_old"] = d["lp_old"].to(dev)
        d["lp_ref"] = d["lp_ref"].to(dev)
        items.append(d)
    return items, dict(payload.get("summary") or {}), payload.get("prompt_stats")


def _save_mid_epoch_ckpt(
    mid_dir: Path, round_idx: int, completed_ep: int, global_step: int,
    model, opt, scheduler, prompt_stats, losses: list[float], kls: list[float],
) -> None:
    import torch  # type: ignore[import-not-found]
    mid_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(mid_dir))
    torch.save(opt.state_dict(), mid_dir / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), mid_dir / "scheduler.pt")
    if prompt_stats is not None:
        (mid_dir / "prompt_stats.json").write_text(json.dumps(prompt_stats), encoding="utf-8")
    (mid_dir / "trainer_state.json").write_text(
        json.dumps({"round": int(round_idx), "global_step": int(global_step), "mid_ep": int(completed_ep)}, indent=2),
        encoding="utf-8",
    )
    (mid_dir / "mid_state.json").write_text(
        json.dumps({"round": int(round_idx), "completed_ep": int(completed_ep), "global_step": int(global_step), "losses": losses, "kls": kls}, indent=2),
        encoding="utf-8",
    )


def run_rlvr_round(
    model,
    tok,
    opt,
    qat_ctrl: FEQQATSTEController,
    round_idx: int,
    round_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
    global_step: int,
    scheduler=None,
    prompt_stats: dict[str, dict[str, Any]] | None = None,
    traces_jsonl: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    use_qat = round_idx >= args.qat_start_round
    qat_ctrl.set_enabled(use_qat)
    dev = model.get_input_embeddings().weight.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    ref_toks, pol_toks, lm_chunk = _resolve_vram_batch_cfg(dev, args)
    use_mid = bool(getattr(args, "checkpoint_dir", None)) and not bool(getattr(args, "no_mid_round_ckpt", False))
    roll_cache_p = Path(args.checkpoint_dir) / f"round_{round_idx:02d}_rollout_cache.pt" if use_mid else None
    mid_dir = Path(args.checkpoint_dir) / f"round_{round_idx:02d}_mid" if use_mid else None
    _cached = _load_mid_rollout_cache(roll_cache_p, round_idx, dev) if (use_mid and roll_cache_p is not None) else None
    start_ep, losses, kls = 0, [], []
    if _cached is not None:
        active_items, summary, _c_ps = _cached
        if prompt_stats is not None and isinstance(_c_ps, dict):
            prompt_stats.clear()
            prompt_stats.update(_c_ps)
        if mid_dir is not None and (mid_dir / "mid_state.json").is_file():
            ms = json.loads((mid_dir / "mid_state.json").read_text(encoding="utf-8"))
            if int(ms.get("round", -1)) == int(round_idx):
                start_ep = max(0, min(int(ms.get("completed_ep", 0)), args.policy_epochs))
                losses = list(ms.get("losses", []))
                kls = list(ms.get("kls", []))
        print(f"[V3-MID-RESUME r{round_idx}] skipped rollouts+ref | active={len(active_items)} start_ep={start_ep}/{args.policy_epochs} step={global_step}", flush=True)
    else:
        rollouts, gen_stats = generate_batched_rollouts(
            model, tok, round_prompts, group_size=args.group_size,
            max_new=args.max_new_tokens, batch_size=args.rollout_batch_size,
            temp=args.temperature, top_p=args.top_p,
            round_idx=round_idx, seed=args.seed,
        )
        torch.cuda.empty_cache()

        # Score with real un-gamable execution verifiers (8x CPU parallel; kernel serial)
        by_pid: dict[str, list[dict[str, Any]]] = {}
        harvested = 0
        evs = _score_rollouts_parallel(
            [(r["prompt"], r["completion"], r["domain"], r["gold_ref"], r.get("test_cases")) for r in rollouts],
            allow_cuda=not args.no_cuda_verifiers,
        )
        for r, ev in zip(rollouts, evs):
            r.update(ev)
            by_pid.setdefault(str(r["id"]), []).append(r)
            if traces_jsonl is not None and r["r_verify"] >= 0.90 and not r["loop_hit"] and not r["script_leak"]:
                traces_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with traces_jsonl.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({
                        "round": round_idx, "id": r["id"], "domain": r["domain"],
                        "prompt": r["prompt"], "completion": r["completion"],
                        "r_verify": r["r_verify"], "r_speedup": r["r_speedup"],
                    }, ensure_ascii=False) + "\n")
                harvested += 1

        # Universal Multi-Pass RSI Recursive Self-Optimization loop (all domains!)
        repaired_cnt = 0
        rsi_passes = max(0, int(getattr(args, "rsi_passes", 2)))
        if rsi_passes > 0 or getattr(args, "compiler_repair", False):
            n_passes = max(1, rsi_passes)
            frontier_fail = [r for r in rollouts if r["r_verify"] < 0.90][: max(6, min(args.rollout_batch_size, 64))]
            for rpass in range(1, n_passes + 1):
                if not frontier_fail:
                    break
                rep_prompts = [
                    {
                        **rj,
                        "prompt": (
                            f"{rj['prompt']}\n\nPrevious attempt excerpt:\n```\n{str(rj.get('completion', ''))[:600]}\n```\n"
                            f"RSI Recursive Self-Optimization Pass {rpass}: Verification failed ({_build_rsi_diagnostic(rj)}). "
                            "Identify the exact gap between what you assumed and what is true, restructure your internal "
                            "reasoning from first principles, and output ONLY the improved provable solution."
                        ),
                    }
                    for rj in frontier_fail
                ]
                rep_out, _ = generate_batched_rollouts(
                    model, tok, rep_prompts, group_size=1, max_new=args.max_new_tokens,
                    batch_size=min(len(rep_prompts), args.rollout_batch_size), temp=0.45,
                    round_idx=round_idx, seed=args.seed + rpass * 1009,
                )
                next_fail = []
                ev2_list = _score_rollouts_parallel(
                    [(orig_r["prompt"], rr["completion"], orig_r["domain"], orig_r["gold_ref"], orig_r.get("test_cases")) for orig_r, rr in zip(frontier_fail, rep_out)],
                    allow_cuda=not args.no_cuda_verifiers,
                )
                for orig_r, rr, ev2 in zip(frontier_fail, rep_out, ev2_list):
                    if ev2["r_verify"] > orig_r["r_verify"]:
                        rr.update(ev2)
                        if ev2["r_verify"] >= 0.90:
                            rr["reward"] = round(float(rr["reward"]) + 0.15, 6)
                        rr["prompt"] = orig_r["prompt"]
                        rr["prompt_ids"] = orig_r["prompt_ids"]
                        rr["group_idx"] = orig_r["group_idx"]
                        by_pid.setdefault(str(orig_r["id"]), []).append(rr)
                        repaired_cnt += 1
                        if traces_jsonl is not None and rr["r_verify"] >= 0.90 and not rr["loop_hit"] and not rr["script_leak"]:
                            with traces_jsonl.open("a", encoding="utf-8") as tf:
                                tf.write(json.dumps({
                                    "round": round_idx, "rsi_pass": rpass, "id": rr["id"], "domain": rr["domain"],
                                    "prompt": rr["prompt"], "completion": rr["completion"],
                                    "r_verify": rr["r_verify"], "r_speedup": rr["r_speedup"],
                                }, ensure_ascii=False) + "\n")
                    else:
                        next_fail.append(orig_r)
                frontier_fail = next_fail

        # RSI Pass 3 — FEQ Knowledge Self-Quantization Loop (compress verified answers + Q4_256 capsule KB)
        sq_capsules = 0
        sq_ratios: list[float] = []
        if getattr(args, "feq_self_quant_rsi", False):
            from tools.feq_v3_self_quant_rsi import (
                FEQSelfQuantKB, build_feq_self_quant_prompt, parse_feq_capsule, score_feq_self_quant_compression,
            )
            sq_cands = [r for r in rollouts if r["r_verify"] >= 0.90 and not r["loop_hit"] and not r["script_leak"] and r["char_len"] >= 320]
            sq_cands = sq_cands[: max(1, int(getattr(args, "self_quant_max_items", 12)))]
            if sq_cands:
                sq_prompts = [{**rc, "prompt": build_feq_self_quant_prompt(rc)} for rc in sq_cands]
                sq_out, _ = generate_batched_rollouts(
                    model, tok, sq_prompts, group_size=1, max_new=min(args.max_new_tokens, 2048),
                    batch_size=min(len(sq_prompts), args.rollout_batch_size), temp=0.35,
                    round_idx=round_idx, seed=args.seed + 3001,
                )
                sq_db = Path(args.checkpoint_dir) / "feq_self_quantized_kb.sqlite"
                with FEQSelfQuantKB(sq_db) as skb:
                    for orig_r, sr in zip(sq_cands, sq_out):
                        ev3 = compute_v3_reward(orig_r["prompt"], sr["completion"], orig_r["domain"], orig_r["gold_ref"], allow_cuda=not args.no_cuda_verifiers, test_cases=orig_r.get("test_cases"))
                        ok_sq, cr, bn = score_feq_self_quant_compression(orig_r, sr["completion"], ev3)
                        if not ok_sq:
                            continue
                        sr.update(ev3)
                        sr["reward"] = round(float(sr["reward"]) + bn, 6)
                        sr["prompt"] = orig_r["prompt"]
                        sr["prompt_ids"] = orig_r["prompt_ids"]
                        sr["group_idx"] = orig_r["group_idx"]
                        by_pid.setdefault(str(orig_r["id"]), []).append(sr)
                        cap = parse_feq_capsule(sr["completion"])
                        uid = f"r{round_idx:02d}_{orig_r['id']}_{sq_capsules}"
                        skb.upsert_capsule(uid, round_idx, orig_r["domain"], cap["l0"], cap["l1"], cap["l2"], cr)
                        sq_capsules += 1
                        sq_ratios.append(cr)
                        if traces_jsonl is not None:
                            with traces_jsonl.open("a", encoding="utf-8") as tf:
                                tf.write(json.dumps({"round": round_idx, "rsi_pass": 3, "self_quant_ratio": cr, "id": sr["id"], "domain": sr["domain"], "prompt": sr["prompt"], "completion": sr["completion"], "r_verify": sr["r_verify"], "r_speedup": sr["r_speedup"]}, ensure_ascii=False) + "\n")
                print(f"[RSI-PASS3-FEQ-SQ r{round_idx}] capsules={sq_capsules}/{len(sq_cands)} avg_comp={round(sum(sq_ratios)/max(1,len(sq_ratios)),4)}", flush=True)

        if prompt_stats is not None:
            update_prompt_stats(prompt_stats, by_pid, round_idx)

        # Apply DAPO dynamic sampling + conciseness shaping + SSOPD teacher tag
        active_items: list[dict[str, Any]] = []
        dropped_groups = 0
        for pid, grp in by_pid.items():
            shaped = shape_group_rewards(
                grp,
                conciseness_alpha=float(getattr(args, "conciseness_alpha", 0.12)),
                overlong_penalty=float(getattr(args, "overlong_penalty", 0.25)),
            )
            keep, advs = filter_dynamic_group(shaped)
            if not keep:
                dropped_groups += 1
                continue
            t_idx = pick_ssopd_teacher(grp)
            for i, item in enumerate(grp):
                item["shaped_reward"] = shaped[i]
                item["advantage"] = advs[i]
                item["is_ssopd_teacher"] = (t_idx is not None and i == t_idx)
                active_items.append(item)

        # Cache π_old (current policy) & π_ref (disabled LoRA = V2 anchor) log-probs once (batched + OOM auto-halve)
        model.eval()
        dev = model.get_input_embeddings().weight.device
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        ref_toks, pol_toks, lm_chunk = _resolve_vram_batch_cfg(dev, args)
        print(f"[V3-BATCH-CFG r{round_idx}] ref_toks={ref_toks} pol_toks={pol_toks} lm_chunk={lm_chunk}", flush=True)
        t_ref0 = time.time()
        n_act = len(active_items)
        done_ref = 0
        next_log = 24

        def _run_ref_batch(chunk_items: list[dict[str, Any]]) -> None:
            seqs = [it["prompt_ids"] + it["comp_ids"] for it in chunk_items]
            p_lens = [len(it["prompt_ids"]) for it in chunk_items]
            try:
                lps_old, nts_old = _seq_logprob_chunked_batch(model, seqs, p_lens, pad_id, chunk=lm_chunk)
                with model.disable_adapter():
                    lps_ref, _ = _seq_logprob_chunked_batch(model, seqs, p_lens, pad_id, chunk=lm_chunk)
            except torch.cuda.OutOfMemoryError:
                if len(chunk_items) <= 1:
                    raise
                torch.cuda.empty_cache()
                mid = len(chunk_items) // 2
                print(f"[REF-CACHE r{round_idx}] OOM on B={len(chunk_items)}; halving -> {mid}+{len(chunk_items) - mid}", flush=True)
                _run_ref_batch(chunk_items[:mid])
                _run_ref_batch(chunk_items[mid:])
                return
            for it, lp_o, nt_o, lp_r in zip(chunk_items, lps_old, nts_old, lps_ref):
                it["lp_old"] = lp_o.detach()
                it["n_tok"] = max(1, nt_o)
                it["lp_ref"] = lp_r.detach()

        with torch.no_grad():
            ref_max_items = 24 if ref_toks >= 49152 else 8
            for chunk_items in _pack_len_batches(active_items, ref_toks, max_items=ref_max_items):
                _run_ref_batch(chunk_items)
                done_ref += len(chunk_items)
                if done_ref >= next_log or done_ref == n_act:
                    print(f"[REF-CACHE r{round_idx} {done_ref}/{n_act} dt={time.time() - t_ref0:.1f}s]", flush=True)
                    next_log = done_ref + 24
        summary = {
            "mean_r": round(sum(r["reward"] for r in rollouts) / max(1, len(rollouts)), 4),
            "pass_rate": round(sum(1 for r in rollouts if r["r_verify"] >= 0.90) / max(1, len(rollouts)), 4),
            "loop_rate": round(sum(1 for r in rollouts if r["loop_hit"]) / max(1, len(rollouts)), 4),
            "leak_rate": round(sum(1 for r in rollouts if r["script_leak"]) / max(1, len(rollouts)), 4),
            "trunc_rate": round(sum(1 for r in rollouts if r.get("truncated")) / max(1, len(rollouts)), 4),
            "harvested": harvested,
            "repaired_cnt": repaired_cnt,
            "sq_capsules": sq_capsules,
            "sq_ratios": list(sq_ratios),
            "gen_stats": gen_stats,
            "dropped_groups": dropped_groups,
        }
        if use_mid and roll_cache_p is not None and active_items:
            _save_mid_rollout_cache(roll_cache_p, round_idx, active_items, summary, prompt_stats)
            print(f"[V3-MID-SAVE r{round_idx}] saved rollout+ref cache ({len(active_items)} items) -> {roll_cache_p}", flush=True)

    # Policy gradient + SSOPD + k3-KL optimization epochs (selective grad-ckpt + length-bucketed microbatches + OOM escalate)
    ckpt_arg = float(getattr(args, "grad_ckpt_ratio", -1.0))
    cur_ckpt_ratio = ckpt_arg if ckpt_arg >= 0.0 else (0.5 if (dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 72 * 1024**3) else 1.0)
    n_on, n_tot = _apply_selective_grad_ckpt(model, cur_ckpt_ratio)
    print(f"[V3-GRAD-CKPT r{round_idx}] checkpointed={n_on}/{n_tot} layers (ratio={cur_ckpt_ratio})", flush=True)
    model.train()
    accum = max(1, args.grad_accum)
    t_pol0 = time.time()
    n_b = (len(active_items) + accum - 1) // accum
    cur_pol_toks = pol_toks
    for ep in range(start_ep, args.policy_epochs):
        sorted_items = sorted(active_items, key=lambda x: len(x["prompt_ids"]) + len(x["comp_ids"]))
        opt_batches = [sorted_items[off : off + accum] for off in range(0, len(sorted_items), accum) if sorted_items[off : off + accum]]
        random.shuffle(opt_batches)
        for bi, batch in enumerate(opt_batches, 1):
            tot_tok = sum(it["n_tok"] for it in batch)

            def _run_opt_batch(max_tok_cap: int) -> tuple[float, float]:
                opt.zero_grad(set_to_none=True)
                loc_loss = 0.0
                loc_kl = 0.0
                for mb in _pack_len_batches(batch, max_tok_cap, max_items=len(batch)):
                    seqs = [it["prompt_ids"] + it["comp_ids"] for it in mb]
                    p_lens = [len(it["prompt_ids"]) for it in mb]
                    lps_new, nts_new = _seq_logprob_chunked_batch(model, seqs, p_lens, pad_id, chunk=lm_chunk)
                    mb_loss = None
                    for it, lp_new, n_tok in zip(mb, lps_new, nts_new):
                        t = compute_gspo_cispo_terms(
                            lp_new, it["lp_old"], it["lp_ref"], max(1, n_tok),
                            it["advantage"], kl_beta=args.kl_beta,
                        )
                        loss_i = (t["pg_sum"] + t["kl_sum"]) / float(max(1, tot_tok))
                        if it["is_ssopd_teacher"] and args.opd_alpha > 0.0:
                            loss_i = loss_i + args.opd_alpha * (-lp_new / float(max(1, n_tok))) / float(len(batch))
                        mb_loss = loss_i if mb_loss is None else (mb_loss + loss_i)
                        loc_loss += float(loss_i.detach().item())
                        loc_kl += float(t["kl_per_tok"].detach().item()) / float(len(batch))
                    if mb_loss is not None:
                        mb_loss.backward()
                return loc_loss, loc_kl

            while True:
                try:
                    b_loss, b_kl = _run_opt_batch(cur_pol_toks)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if cur_pol_toks > 0:
                        next_cap = 0 if cur_pol_toks <= 2048 else (cur_pol_toks // 2)
                        print(f"[POLICY r{round_idx}] OOM at pol_toks={cur_pol_toks}; retrying whole batch at {next_cap}", flush=True)
                        cur_pol_toks = next_cap
                    elif cur_ckpt_ratio < 1.0:
                        cur_ckpt_ratio = 1.0
                        n_on, n_tot = _apply_selective_grad_ckpt(model, 1.0)
                        print(f"[POLICY r{round_idx}] OOM at B=1; escalating grad-ckpt -> {n_on}/{n_tot}", flush=True)
                    else:
                        raise
            if use_qat and float(getattr(args, "s7_reg_beta", 0.0)) > 0.0:
                from tools.feq_v3_inventions import compute_s7_block_reg_loss
                s7_l = compute_s7_block_reg_loss(model, beta=float(args.s7_reg_beta))
                if s7_l is not None:
                    s7_l.backward()
                    b_loss += float(s7_l.detach().item())
            if use_qat and float(getattr(args, "feq_qerr_beta", 0.0)) > 0.0:
                from tools.feq_v3_self_quant_rsi import backward_feq_fwht_quant_loss
                qe_val = backward_feq_fwht_quant_loss(model, beta=float(args.feq_qerr_beta), sample_layers=8, step_seed=global_step)
                b_loss += float(qe_val)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if scheduler is not None:
                scheduler.step()
            opt.zero_grad(set_to_none=True)
            qat_ctrl.invalidate_cache()
            global_step += 1
            losses.append(b_loss)
            kls.append(b_kl)
            if bi % 8 == 0 or bi == n_b:
                print(f"[POLICY r{round_idx} ep={ep + 1}/{args.policy_epochs} step={global_step} batch={bi}/{n_b} loss={b_loss:.4f} kl={b_kl:.5f} dt={time.time() - t_pol0:.1f}s]", flush=True)
        if use_mid and mid_dir is not None and (ep + 1) < args.policy_epochs:
            _save_mid_epoch_ckpt(mid_dir, round_idx, ep + 1, global_step, model, opt, scheduler, prompt_stats, losses, kls)
            print(f"[V3-MID-SAVE r{round_idx}] saved mid-round checkpoint after ep={ep + 1}/{args.policy_epochs} step={global_step}", flush=True)

    cur_lr = float(opt.param_groups[0]["lr"])
    sq_ratios_s = list(summary.get("sq_ratios", []))
    metrics = {
        "round": round_idx,
        "global_step": global_step,
        "lr": round(cur_lr, 8),
        "harvested_traces": int(summary.get("harvested", 0)),
        "repaired_rollouts": int(summary.get("repaired_cnt", 0)),
        "self_quant_capsules": int(summary.get("sq_capsules", 0)),
        "self_quant_avg_ratio": round(sum(sq_ratios_s) / max(1, len(sq_ratios_s)), 4) if sq_ratios_s else 0.0,
        "qat_ste_enabled": use_qat,
        "domains": list(curriculum_domains_for_round(round_idx)),
        "gen": summary.get("gen_stats", {}),
        "active_rollouts": len(active_items),
        "dropped_groups": int(summary.get("dropped_groups", 0)),
        "mean_reward": summary.get("mean_r", 0.0),
        "pass_rate": summary.get("pass_rate", 0.0),
        "loop_rate": summary.get("loop_rate", 0.0),
        "leak_rate": summary.get("leak_rate", 0.0),
        "trunc_rate": summary.get("trunc_rate", 0.0),
        "mean_loss": round(sum(losses) / max(1, len(losses)), 5),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
    }
    return global_step, metrics


def _select_cca_calibration_prompts(train_pool: list[dict[str, Any]], n_total: int = 48, seed: int = 2026) -> list[str]:
    """Stratified round-robin prompt sampling across all train_pool domains (zero held-out arena leak)."""
    by_dom: dict[str, list[str]] = {}
    for p in train_pool:
        pr = str(p.get("prompt") or "").strip()
        if pr:
            by_dom.setdefault(str(p.get("domain") or "unknown"), []).append(pr)
    rng = random.Random(seed)
    doms = sorted(by_dom.keys())
    for d in doms:
        rng.shuffle(by_dom[d])
    out: list[str] = []
    idx = 0
    while len(out) < n_total and doms:
        added = False
        for d in doms:
            if idx < len(by_dom[d]):
                out.append(by_dom[d][idx])
                added = True
                if len(out) >= n_total:
                    break
        if not added:
            break
        idx += 1
    return out


def _capture_layer0_bf16_ref(model):
    """Capture BF16 Layer 0 MoE experts reference output before INT8 conversion."""
    import torch  # type: ignore[import-not-found]

    lyr0 = _find_qwen4_layers(model)[0]
    exp = lyr0.mlp.experts
    torch.manual_seed(123)
    h_ref = torch.randn(4, 2048, dtype=torch.bfloat16)
    idx_ref = torch.randint(0, 256, (4, 8))
    wt_ref = torch.softmax(torch.randn(4, 8, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    with torch.no_grad():
        try:
            y_ref = exp(h_ref, idx_ref, wt_ref)
        except Exception as exc:
            print(f"[PHASE1B] L0 BF16 ref skipped: {exc}", flush=True)
            return None
    return (h_ref, idx_ref, wt_ref, y_ref.float().cpu())


def _verify_layer0_int8_cos(model, ref_tuple, expert_bits: int = 8) -> float:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    h_ref, idx_ref, wt_ref, y_ref = ref_tuple
    exp = _find_qwen4_layers(model)[0].mlp.experts
    dev = next(exp.buffers()).device
    with torch.no_grad():
        y_i8 = exp(h_ref.to(dev), idx_ref.to(dev), wt_ref.to(dev)).float().cpu()
    cos = float(F.cosine_similarity(y_ref.flatten(), y_i8.flatten(), dim=0).item())
    min_cos = 0.97 if expert_bits == 4 else 0.998
    print(f"[PHASE1B] L0 INT{expert_bits}-MoE vs BF16 cos_sim={cos:.6f} (min={min_cos})", flush=True)
    if cos < min_cos:
        raise RuntimeError(f"Phase 1B L0 INT{expert_bits}-MoE parity failed: cos={cos:.6f} < {min_cos}")
    return round(cos, 6)


def _run_phase1b_probe(model, tok, opt, qat_ctrl, train_pool, args, load_info: dict) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_verifiers import verify_kernel_live

    torch.cuda.reset_peak_memory_stats()
    # 1. Verify QAT-STE + 250/250 finite LoRA grads on 1 real fwd/bwd step
    qat_ctrl.set_enabled(True)
    model.train()
    opt.zero_grad(set_to_none=True)
    enc = tok("Explain matrix multiplication briefly.", return_tensors="pt").to(model.get_input_embeddings().weight.device)
    ids = enc["input_ids"][0].tolist()
    lp, n_t = _seq_logprob_chunked(model, ids, max(1, len(ids) // 2))
    (-lp / max(1, n_t)).backward()
    bad_grads = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not bool(torch.isfinite(p.grad).all().item()))]
    opt.zero_grad(set_to_none=True)
    qat_ctrl.invalidate_cache()
    peak_bwd_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    del lp, enc
    gc.collect()
    torch.cuda.empty_cache()
    alloc_post_gc = round(torch.cuda.memory_allocated() / (1024**3), 3)
    if bad_grads:
        raise RuntimeError(f"Phase 1B grad check failed ({len(bad_grads)} bad): {bad_grads[:5]}")
    print(f"[PHASE1B] Step 1 QAT-STE bwd PASS | peak_bwd={peak_bwd_gb} GiB | alloc_after_gc={alloc_post_gc} GiB | bad_grads=0", flush=True)

    # 2. Benchmark batched rollout tok/s on short-to-medium prompts (dynamic token budget)
    short_pool = [p for p in train_pool if p.get("domain") != "long_context" and len(p.get("prompt", "")) <= 1200] or train_pool
    _, s8 = generate_batched_rollouts(model, tok, short_pool[:2], group_size=4, max_new=128, batch_size=8)
    print(f"[PHASE1B] Step 2a rollout_b8: {s8}", flush=True)
    _, s16 = generate_batched_rollouts(model, tok, short_pool[:4], group_size=4, max_new=128, batch_size=16)
    print(f"[PHASE1B] Step 2b rollout_b16: {s16}", flush=True)
    torch.cuda.empty_cache()

    # 3. Live CUDA kernel verifier subprocess coexistence test
    ref_p = "```python\nimport torch, torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x): return x * 2.0\ndef get_inputs(): return [torch.randn(1024, 1024)]\n```"
    cand_c = "```python\n# cuda coexistence probe\nimport torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.add(x, x)\n```"
    k_res = verify_kernel_live(ref_p, cand_c, timeout_s=30, allow_cuda=True)
    print(f"[PHASE1B] Step 3 cuda_verifier_coexist: {k_res}", flush=True)

    # 4. Mini 2-prompt x G=4 smoke macro-round
    t_r0 = time.time()
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.group_size = 4
    smoke_args.max_new_tokens = 128
    smoke_args.rollout_batch_size = 8
    smoke_args.policy_epochs = 1
    smoke_args.grad_accum = 2
    smoke_args.qat_start_round = 1
    smoke_args.rsi_passes = 0
    smoke_args.compiler_repair = False
    g_step, m_smoke = run_rlvr_round(model, tok, opt, qat_ctrl, 1, short_pool[:2], smoke_args, 0)
    print(f"[PHASE1B] Step 4 smoke_round PASS | steps={g_step} | wall_s={round(time.time() - t_r0, 2)}", flush=True)
    peak_probe_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    smoke_wall_s = round(time.time() - t_r0, 2)
    sec_per_step = round(smoke_wall_s / max(1, g_step), 2)
    from tools.feq_v3_polyglot import probe_installed_toolchains
    receipt = {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "toolchains": probe_installed_toolchains(),
        "load_info": load_info,
        "peak_bwd_gib": peak_bwd_gb,
        "peak_probe_gib": peak_probe_gib,
        "bad_grads": len(bad_grads),
        "qat_ste_layers": qat_ctrl.attached_count,
        "rollout_b8": s8,
        "rollout_b16": s16,
        "cuda_verifier_coexist": k_res,
        "smoke_round": m_smoke,
        "smoke_wall_s": smoke_wall_s,
        "smoke_steps": g_step,
        "sec_per_step": sec_per_step,
        "est_hrs_3000_steps": round(sec_per_step * 3000 / 3600.0, 2),
        "est_hrs_5000_steps": round(sec_per_step * 5000 / 3600.0, 2),
    }
    return receipt


def _validate_pipeline(cache_dir: str | None = None) -> int:
    import torch  # type: ignore[import-not-found]

    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    # Gate 1: Exact V3 LoRA regex matches 250 Qwen4 modules (L0..39) & 260 Muse-Glimmer modules
    q4_names = []
    for l in range(40):
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if (l + 1) % 4 == 0:
                q4_names.append(f"model.language_model.layers.{l}.self_attn.{p}")
        if (l + 1) % 4 != 0:
            for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                q4_names.append(f"model.language_model.layers.{l}.linear_attn.{p}")
        for p in ("gate_proj", "up_proj", "down_proj"):
            q4_names.append(f"model.language_model.layers.{l}.mlp.shared_expert.{p}")
    q4_hits = [n for n in q4_names if re.match(V3_ARCH_SPECS["qwen4_moe"]["regex"], n)]
    mg_names = [f"model.language_model.layers.{l}.self_attn.{p}" for l in range(52) for p in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")]
    mg_hits = [n for n in mg_names if re.match(V3_ARCH_SPECS["muse_glimmer"]["regex"], n)]
    _chk("Gate 1 regex_counts", len(q4_hits) == 250 and len(mg_hits) == 260, f"q4={len(q4_hits)} mg={len(mg_hits)}")

    # Gate 2: GSPO/CISPO/DAPO Clip-Higher & k3-KL math bounds
    lp_old = torch.tensor(-50.0)
    lp_ref = torch.tensor(-50.0)
    lp_new = torch.tensor(-40.0, requires_grad=True)  # +0.2/tok -> exp(0.2)=1.2214
    t = compute_gspo_cispo_terms(lp_new, lp_old, lp_ref, tok_count=50, advantage=1.0)
    t["pg_sum"].backward()
    ok_g2 = 1.21 < float(t["s_i"]) < 1.23 and float(t["kl_per_tok"].detach()) > 0.0 and lp_new.grad is not None and float(lp_new.grad.detach()) < 0.0
    # Clip-High check (+0.8/tok -> exp(0.8)=2.22 -> clipped to 1.28)
    t_hi = compute_gspo_cispo_terms(torch.tensor(-10.0), lp_old, lp_ref, tok_count=50, advantage=1.0)
    _chk("Gate 2 gspo_cispo_k3", ok_g2 and abs(float(t_hi["w_i"]) - 1.28) < 1e-5, f"s={float(t['s_i']):.4f} w_hi={float(t_hi['w_i']):.2f}")

    # Gate 3: DAPO dynamic sampling drops zero-variance groups
    k0, _ = filter_dynamic_group([1.0, 1.0, 1.0, 1.0])
    k1, adv = filter_dynamic_group([0.0, 1.0, 0.0, 1.0])
    _chk("Gate 3 dynamic_sampling", (not k0) and k1 and abs(sum(adv)) < 1e-6, f"adv={[round(a, 3) for a in adv]}")

    # Gate 4: SSOPD teacher picks shortest verified-correct clean rollout in mixed group only
    grp_mix = [
        {"r_verify": 1.0, "loop_hit": False, "script_leak": False, "char_len": 400},
        {"r_verify": 1.0, "loop_hit": False, "script_leak": False, "char_len": 120},
        {"r_verify": 0.0, "loop_hit": False, "script_leak": False, "char_len": 10},
    ]
    grp_all = grp_mix[:2]
    _chk("Gate 4 ssopd_teacher", pick_ssopd_teacher(grp_mix) == 1 and pick_ssopd_teacher(grp_all) is None)

    # Gate 5: Curriculum schedule + model.device reorder keeps language_model first
    mock_m = torch.nn.Module()
    mock_m.visual = torch.nn.Linear(2, 2)
    mock_m.language_model = torch.nn.Linear(2, 2)
    _ensure_language_model_first_for_device(mock_m, torch.device("cpu"))
    first_key = next(iter(mock_m._modules.keys()))
    _chk("Gate 5 curriculum", "kernel" not in curriculum_domains_for_round(1) and "kernel" in curriculum_domains_for_round(4) and "omniscience_cal" in curriculum_domains_for_round(8) and first_key == "language_model", f"first={first_key}")
    # Verify logits_to_keep completion-only slice matches full logits logprob exactly
    class _MockLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.lm_head = torch.nn.Linear(8, 32, bias=False)
        def get_input_embeddings(self): return self.emb
        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            h = self.emb(input_ids)
            if logits_to_keep and logits_to_keep > 0:
                h = h[:, -logits_to_keep:, :]
            return argparse.Namespace(logits=self.lm_head(h))
    class _MockLMFull(_MockLM):
        def forward(self, input_ids, use_cache=False):
            return argparse.Namespace(logits=self.lm_head(self.emb(input_ids)))
    torch.manual_seed(7)
    mlm_k = _MockLM()
    mlm_f = _MockLMFull()
    mlm_f.load_state_dict(mlm_k.state_dict())
    lp_k, nt_k = _seq_logprob_chunked(mlm_k, [1, 3, 5, 7, 9, 11], prompt_len=3)
    lp_f, nt_f = _seq_logprob_chunked(mlm_f, [1, 3, 5, 7, 9, 11], prompt_len=3)
    assert nt_k == nt_f == 3 and abs(float((lp_k - lp_f).item())) < 1e-5, (lp_k, lp_f, nt_k, nt_f)
    # Verify PeftModel-style backbone + chunked checkpointed lm_head forward AND backward grad parity
    class _MockBackbone(torch.nn.Module):
        def __init__(self, emb):
            super().__init__()
            self.emb = emb
        def forward(self, input_ids, use_cache=False, return_dict=True):
            return argparse.Namespace(last_hidden_state=self.emb(input_ids))
    class _MockPeftInner(torch.nn.Module):
        def __init__(self, emb, head):
            super().__init__()
            self.model = _MockBackbone(emb)
            self.lm_head = head
        def get_output_embeddings(self): return self.lm_head
    class _MockPeft(torch.nn.Module):
        def __init__(self, emb, head):
            super().__init__()
            self.base_model = argparse.Namespace(model=_MockPeftInner(emb, head))
            self._emb = emb
        def get_input_embeddings(self): return self._emb
    mlm_p = _MockPeft(mlm_f.emb, mlm_f.lm_head)
    mlm_f.zero_grad(set_to_none=True)
    lp_f2, _ = _seq_logprob_chunked(mlm_f, [1, 3, 5, 7, 9, 11], prompt_len=2, chunk=2)
    lp_f2.backward()
    g_f = mlm_f.emb.weight.grad.detach().clone()
    mlm_f.zero_grad(set_to_none=True)
    lp_p, nt_p = _seq_logprob_chunked(mlm_p, [1, 3, 5, 7, 9, 11], prompt_len=2, chunk=2)
    lp_p.backward()
    g_p = mlm_f.emb.weight.grad.detach().clone()
    g_diff = float((g_p - g_f).abs().max().item())
    assert nt_p == 4 and abs(float((lp_p - lp_f2).item())) < 1e-5 and g_diff < 1e-5, (lp_p, lp_f2, g_diff)
    # Verify right-padded B=2 batched logprob matches individual B=1 fwd & bwd grads exactly
    s_pair, pl_pair = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8]], [2, 2]
    mlm_f.zero_grad(set_to_none=True)
    lp_s0, nt_s0 = _seq_logprob_chunked(mlm_p, s_pair[0], pl_pair[0], chunk=2)
    lp_s1, nt_s1 = _seq_logprob_chunked(mlm_p, s_pair[1], pl_pair[1], chunk=2)
    (lp_s0 + lp_s1).backward()
    g_seq = mlm_f.emb.weight.grad.detach().clone()
    mlm_f.zero_grad(set_to_none=True)
    lps_bt, nts_bt = _seq_logprob_chunked_batch(mlm_p, s_pair, pl_pair, pad_id=0, chunk=2)
    (lps_bt[0] + lps_bt[1]).backward()
    g_bt = mlm_f.emb.weight.grad.detach().clone()
    bt_gdiff = float((g_bt - g_seq).abs().max().item())
    assert nts_bt == [nt_s0, nt_s1] and abs(float((lps_bt[0] - lp_s0).item())) < 1e-5 and abs(float((lps_bt[1] - lp_s1).item())) < 1e-5 and bt_gdiff < 1e-5, (nts_bt, bt_gdiff)
    # Verify per-sequence BoolTensor loop stopper (detect_repetition_loop returns LoopTrip | None)
    class _MockTok:
        eos_token_id = 0
        pad_token_id = 0
        def decode(self, ids, skip_special_tokens=True):
            return ("evaluating candidate branch alpha now. " * 4) if (2 in ids) else " ".join(f"tok{i}" for i in ids)
    sc = _make_loop_stopper(_MockTok(), in_len=2)
    if sc is not None:
        batch_ids = torch.tensor([[10, 11, 1] + list(range(10, 201)), [10, 11, 2] + [3] * 191], dtype=torch.long)
        st_out = sc[0](batch_ids, None)
        assert tuple(st_out.shape) == (2,) and st_out.dtype == torch.bool and st_out.tolist() == [False, True], st_out
    # Verify 3-stage active-row compaction caps and zero-drift left-pad ID helper
    assert _stage_caps(6144) == [1536, 1536, 3072] and _stage_caps(5120) == [1536, 1536, 2048]
    assert _stage_caps(2048) == [1024, 1024] and _stage_caps(128) == [128]
    lp_b = _left_pad_id_batch([[1, 2], [3, 4, 5, 6]], pad_id=0, dev=torch.device("cpu"))
    assert tuple(lp_b["input_ids"].shape) == (2, 4) and lp_b["attention_mask"].tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]], lp_b
    # Verify selective grad-checkpointing disables GQA layers first, then reverse remaining
    class _FakeCkptLyr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = False
    class _FakeCkptM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeCkptLyr() for _ in range(8)])
    cm = _FakeCkptM()
    on_c, tot_c = _apply_selective_grad_ckpt(cm, 0.5)
    off_idxs = [i for i, l in enumerate(cm.layers) if not l.gradient_checkpointing]
    assert on_c == 4 and tot_c == 8 and off_idxs == [3, 5, 6, 7], (on_c, tot_c, off_idxs)
    # Verify decontaminated multi-domain CCA calibration sampler covers all domains
    _cca_pool = [{"domain": f"d{i % 4}", "prompt": f"p{i}"} for i in range(20)]
    _cca_sel = _select_cca_calibration_prompts(_cca_pool, n_total=8, seed=7)
    assert len(_cca_sel) == 8 and len({int(s[1:]) % 4 for s in _cca_sel}) == 4, _cca_sel
    _ov_sh = shape_group_rewards([
        {"reward": 1.0, "r_verify": 1.0, "loop_hit": False, "script_leak": False, "char_len": 100, "truncated": True},
        {"reward": 0.0, "r_verify": 0.0, "loop_hit": False, "script_leak": False, "char_len": 500, "truncated": False},
        {"reward": 0.0, "r_verify": 0.0, "loop_hit": False, "script_leak": False, "char_len": 500, "truncated": True},
    ])
    assert _ov_sh[0] == 1.0 and _ov_sh[1] == 0.0 and _ov_sh[2] == -0.25, _ov_sh
    # Verify atomic mid-round rollout+ref cache save/load round-trip
    import tempfile
    with tempfile.TemporaryDirectory() as _td:
        _cp = Path(_td) / "round_05_rollout_cache.pt"
        _it = [{"prompt_ids": [1, 2], "comp_ids": [3, 4, 5], "advantage": 0.75, "is_ssopd_teacher": True, "n_tok": 3, "lp_old": torch.tensor(-1.25), "lp_ref": torch.tensor(-1.5)}]
        _sm = {"mean_r": 0.8, "pass_rate": 0.75, "dropped_groups": 1}
        _save_mid_rollout_cache(_cp, 5, _it, _sm, {"p1": {"tries": 2}})
        _ld = _load_mid_rollout_cache(_cp, 5, torch.device("cpu"))
        assert _ld is not None and len(_ld[0]) == 1 and _ld[1]["pass_rate"] == 0.75 and _ld[2] == {"p1": {"tries": 2}}
        assert abs(float(_ld[0][0]["lp_old"].item()) + 1.25) < 1e-6 and abs(float(_ld[0][0]["lp_ref"].item()) + 1.5) < 1e-6
        assert _load_mid_rollout_cache(_cp, 6, torch.device("cpu")) is None

    # Gate 6: Decontaminated split loads cleanly (if cache exists)
    if cache_dir and (Path(cache_dir) / "data" / "default" / "train-00000-of-00001.parquet").exists():
        tr, ar = build_decontaminated_splits(cache_dir=cache_dir, arena_size=128)
        _chk("Gate 6 split_ready", len(ar) == 128 and len(tr) > 1000, f"train={len(tr)} arena={len(ar)}")
    else:
        _chk("Gate 6 split_ready", True, "skipped (no cache)")

    print(f"TRAIN_FEQ_V3_RLVR_VALIDATE: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("qwen4_moe", "muse_glimmer"), default="qwen4_moe")
    ap.add_argument("--expert-bits", choices=("auto", "4", "8"), default="auto")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--init-adapter-repo", default="TheAiCollectiveART/Qwen4-35b-a3b-Anywhere-V2")
    ap.add_argument("--init-adapter-subfolder", default="adapter_v2")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--checkpoint-dir", default="./v3_checkpoints")
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--round-start", type=int, default=1)
    ap.add_argument("--round-end", type=int, default=12)
    ap.add_argument("--prompts-per-round", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--rollout-batch-size", type=int, default=8)
    ap.add_argument("--policy-epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--ref-batch-tokens", type=int, default=0)
    ap.add_argument("--policy-batch-tokens", type=int, default=0)
    ap.add_argument("--lm-head-chunk", type=int, default=0)
    ap.add_argument("--grad-ckpt-ratio", type=float, default=-1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--opd-alpha", type=float, default=0.15)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--qat-start-round", type=int, default=9)
    ap.add_argument("--no-cuda-verifiers", action="store_true")
    ap.add_argument("--compiler-repair", action="store_true")
    ap.add_argument("--rsi-passes", type=int, default=2)
    ap.add_argument("--feq-self-quant-rsi", action="store_true")
    ap.add_argument("--self-quant-max-items", type=int, default=12)
    ap.add_argument("--feq-qerr-beta", type=float, default=1e-3)
    ap.add_argument("--s7-reg-beta", type=float, default=0.0)
    ap.add_argument("--conciseness-alpha", type=float, default=0.12)
    ap.add_argument("--overlong-penalty", type=float, default=0.25)
    ap.add_argument("--profile-cca-hot", default=None)
    ap.add_argument("--profile-cca-taylor", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--total-target-steps", type=int, default=4000)
    ap.add_argument("--use-external-datasets", action="store_true")
    ap.add_argument("--max-ext-code", type=int, default=3000)
    ap.add_argument("--max-ext-math", type=int, default=3000)
    ap.add_argument("--roadmap-kb-db", default=None)
    ap.add_argument("--max-roadmap-prompts", type=int, default=2000)
    ap.add_argument("--roadmap-urls-db", default=None)
    ap.add_argument("--max-url-prompts", type=int, default=6000)
    ap.add_argument("--canon-kb-db", default=None)
    ap.add_argument("--max-canon-prompts", type=int, default=99000)
    ap.add_argument("--no-mid-round-ckpt", action="store_true")
    ap.add_argument("--phase1b-probe", action="store_true")
    ap.add_argument("--validate-pipeline", action="store_true")
    args = ap.parse_args()
    if args.validate_pipeline:
        return _validate_pipeline(args.cache_dir)

    import torch  # type: ignore[import-not-found]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for V3 RLVR training (offload to Colab Pro A100/G4 — Rule 13).")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_pool, arena = load_frontier_rlvr_bank(
        args.cache_dir, arena_size=128, include_external=args.use_external_datasets,
        max_code=args.max_ext_code, max_math=args.max_ext_math, seed=args.seed,
        roadmap_kb_db=args.roadmap_kb_db, max_roadmap_prompts=args.max_roadmap_prompts,
        roadmap_urls_db=args.roadmap_urls_db, max_url_prompts=args.max_url_prompts,
        canon_kb_db=args.canon_kb_db, max_canon_prompts=args.max_canon_prompts,
    )
    ckpt_root = Path(args.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    (ckpt_root / "heldout_arena_128.json").write_text(json.dumps(arena, indent=2), encoding="utf-8")

    if not args.no_mid_round_ckpt:
        _mid0 = ckpt_root / f"round_{args.round_start:02d}_mid"
        _rc0 = ckpt_root / f"round_{args.round_start:02d}_rollout_cache.pt"
        if (_mid0 / "adapter_model.safetensors").is_file() and (_mid0 / "mid_state.json").is_file() and _rc0.is_file():
            args.resume_from = str(_mid0)
            print(f"[V3-MID-RESUME] detected mid-round adapter -> {_mid0}", flush=True)

    tok, model, load_info = _load_v3_model(args)
    qat_ctrl = FEQQATSTEController(model, enabled=False)
    print(f"[V3-QAT] attached STE controller to {qat_ctrl.attached_count} dense LoRA layers", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = make_cosine_warmup_scheduler(opt, total_steps=args.total_target_steps)

    if args.phase1b_probe:
        rec = _run_phase1b_probe(model, tok, opt, qat_ctrl, train_pool, args, load_info)
        rp = ckpt_root / "phase1b_receipt.json"
        rp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"[PHASE1B_RECEIPT] {json.dumps(rec, indent=2)}", flush=True)
        return 0

    global_step = 0
    prompt_stats: dict[str, dict[str, Any]] = {}
    if args.resume_from:
        rd = Path(args.resume_from)
        if (rd / "trainer_state.json").exists():
            global_step = int(json.loads((rd / "trainer_state.json").read_text(encoding="utf-8")).get("global_step", 0))
        if (rd / "optimizer.pt").exists():
            opt.load_state_dict(torch.load(rd / "optimizer.pt", map_location="cuda:0"))
        if (rd / "scheduler.pt").exists():
            sched.load_state_dict(torch.load(rd / "scheduler.pt", map_location="cpu"))
        if (rd / "prompt_stats.json").exists():
            prompt_stats = json.loads((rd / "prompt_stats.json").read_text(encoding="utf-8"))
        print(f"[V3-RESUME] restored step={global_step} tracked_prompts={len(prompt_stats)}", flush=True)

    traces_path = ckpt_root / "verified_traces_v3.jsonl"
    history = []
    for r_idx in range(args.round_start, args.round_end + 1):
        doms = set(curriculum_domains_for_round(r_idx))
        pool = [p for p in train_pool if p["domain"] in doms]
        r_prompts = select_domain_balanced_prompts(pool, prompt_stats, r_idx, args.prompts_per_round, seed=args.seed)
        global_step, m = run_rlvr_round(
            model, tok, opt, qat_ctrl, r_idx, r_prompts, args, global_step,
            scheduler=sched, prompt_stats=prompt_stats, traces_jsonl=traces_path,
        )
        history.append(m)
        r_dir = ckpt_root / f"round_{r_idx:02d}"
        r_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(r_dir))
        torch.save(opt.state_dict(), r_dir / "optimizer.pt")
        torch.save(sched.state_dict(), r_dir / "scheduler.pt")
        (r_dir / "prompt_stats.json").write_text(json.dumps(prompt_stats), encoding="utf-8")
        (r_dir / "trainer_state.json").write_text(json.dumps({"round": r_idx, "global_step": global_step, "load_info": load_info}, indent=2), encoding="utf-8")
        (r_dir / f"round_{r_idx:02d}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rc_done = ckpt_root / f"round_{r_idx:02d}_rollout_cache.pt"
        if _rc_done.exists():
            _rc_done.unlink()
        _mid_done = ckpt_root / f"round_{r_idx:02d}_mid"
        if _mid_done.exists():
            shutil.rmtree(_mid_done, ignore_errors=True)
        print(f"[ROUND {r_idx:02d}] {json.dumps(m)}", flush=True)

    (ckpt_root / "v3_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.profile_cca_hot:
        p_txts = _select_cca_calibration_prompts(train_pool, n_total=48, seed=args.seed)
        if args.profile_cca_taylor:
            from tools.feq_v3_inventions import profile_taylor_cca_experts
            rep = profile_taylor_cca_experts(model, tok, p_txts, Path(args.profile_cca_hot), top_k=64)
        else:
            rep = profile_super_outlier_experts(model, tok, p_txts, Path(args.profile_cca_hot), top_k=64)
        print(f"[CCA-HOT] {json.dumps(rep)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
