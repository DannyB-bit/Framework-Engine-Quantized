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
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

from tools.feq_v3_qat_moe import (
    FEQQATSTEController,
    _find_qwen4_layers,
    convert_qwen4_experts_to_int8,
    profile_super_outlier_experts,
)
from tools.feq_v3_verifiers import (
    build_decontaminated_splits,
    compute_v3_reward,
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
    "core": ("ml_math", "terminal_code", "long_context"),
    "kernel_swe": ("ml_math", "terminal_code", "engineering_swe", "kernel", "long_context"),
    "full": ("ml_math", "terminal_code", "engineering_swe", "kernel", "long_context", "omniscience_cal", "low_refusal_aligned"),
}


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


def _pin_qwen4_ple_cpu_and_move_all_layers_gpu(model, device="cuda:0") -> dict[str, Any]:
    """Convert all 40 layers' MoE experts to INT8, move ALL 40 layers to GPU, keep 20.48B PLE on CPU."""
    import torch  # type: ignore[import-not-found]
    try:
        from accelerate.hooks import remove_hook_from_module  # type: ignore[import-not-found]
    except ImportError:
        remove_hook_from_module = None

    gpu = torch.device(device)
    cpu = torch.device("cpu")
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
    conv_rep = convert_qwen4_experts_to_int8(model, device=gpu)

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
    vram_gb = (torch.cuda.memory_allocated(gpu) / (1024**3)) if gpu.type == "cuda" else 0.0
    if gpu.type == "cuda" and vram_gb >= 48.0:
        raise RuntimeError(f"40/40 INT8-MoE VRAM exceeded 48 GiB guard: {vram_gb:.2f} GiB (check PLE/expert leak!)")
    print(
        f"[V3-LOAD] 40/40 layers on {gpu} | INT8 experts={conv_rep['int8_gib']:.2f} GiB "
        f"(saved {conv_rep['savings_pct']}%) | CPU PLE={n_cpu:,} params | alloc={vram_gb:.2f} GiB",
        flush=True,
    )
    return {"conv": conv_rep, "ple_cpu_params": n_cpu, "vram_alloc_gib": round(vram_gb, 3)}


def _format_prompt(tok, prompt_text: str) -> str:
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt_text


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


def _seq_logprob_chunked(model, input_ids_list: list[int], prompt_len: int, chunk: int = 256):
    """Exact completion-only sum & token count log-prob with 256-token chunked CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    emb = model.get_input_embeddings()
    dev = emb.weight.device
    ids = torch.tensor([input_ids_list], dtype=torch.long, device=dev)
    logits = model(input_ids=ids, use_cache=False).logits
    start = max(0, prompt_len - 1)
    n_tok = max(0, len(input_ids_list) - 1 - start)
    total_lp = None
    for s in range(0, n_tok, chunk):
        e = min(s + chunk, n_tok)
        l_ch = logits[0, start + s : start + e, :].float()
        t_ch = ids[0, start + 1 + s : start + 1 + e].to(l_ch.device)
        ch_lp = -F.cross_entropy(l_ch, t_ch, reduction="sum")
        total_lp = ch_lp if total_lp is None else (total_lp + ch_lp)
    if total_lp is None:
        return logits[0, 0, 0].float() * 0.0, 0
    return total_lp, n_tok


def _load_v3_model(args: argparse.Namespace):
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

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
        # Optional Layer 0 BF16 vs INT8 cosine parity check before replacing experts
        l0_cos_check = _capture_layer0_bf16_ref(model) if getattr(args, "phase1b_probe", False) else None
        load_info = _pin_qwen4_ple_cpu_and_move_all_layers_gpu(model, device="cuda:0")
        if l0_cos_check is not None:
            load_info["l0_int8_cos"] = _verify_layer0_int8_cos(model, l0_cos_check)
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
    model.print_trainable_parameters()
    return tok, model, load_info


def generate_batched_rollouts(
    model,
    tok,
    prompts: list[dict[str, Any]],
    group_size: int = 8,
    max_new: int = 1024,
    batch_size: int = 8,
    temp: float = 0.8,
    top_p: float = 0.95,
    max_prompt_len: int = 2048,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Left-padded batched GPU rollout generation across G copies per prompt."""
    import torch  # type: ignore[import-not-found]

    dev = model.get_input_embeddings().weight.device
    jobs: list[tuple[dict[str, Any], int]] = []
    for pr in prompts:
        for gi in range(group_size):
            jobs.append((pr, gi))
    t0 = time.time()
    total_new = 0
    results: list[dict[str, Any]] = []
    model.eval()
    _set_eval_cache(model, True)
    try:
        with torch.no_grad():
            for off in range(0, len(jobs), batch_size):
                chunk = jobs[off : off + batch_size]
                txts = [_format_prompt(tok, p["prompt"]) for p, _ in chunk]
                enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len).to(dev)
                in_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                )
                for bi, (pr, gi) in enumerate(chunk):
                    p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                    c_ids = gen[bi, in_len:].tolist()
                    # Trim trailing pad/eos tokens cleanly
                    while c_ids and c_ids[-1] == tok.pad_token_id:
                        c_ids.pop()
                    comp_txt = tok.decode(c_ids, skip_special_tokens=True)
                    total_new += len(c_ids)
                    results.append({
                        "id": pr["id"],
                        "domain": pr["domain"],
                        "prompt": pr["prompt"],
                        "gold_ref": pr.get("gold_ref", ""),
                        "group_idx": gi,
                        "prompt_ids": p_ids,
                        "comp_ids": c_ids,
                        "completion": comp_txt,
                    })
    finally:
        _set_eval_cache(model, False)
    dt = max(1e-3, time.time() - t0)
    stats = {"n_rollouts": len(results), "total_new_tokens": total_new, "wall_s": round(dt, 2), "tok_per_s": round(total_new / dt, 2)}
    return results, stats


def run_rlvr_round(
    model,
    tok,
    opt,
    qat_ctrl: FEQQATSTEController,
    round_idx: int,
    round_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
    global_step: int,
) -> tuple[int, dict[str, Any]]:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    use_qat = round_idx >= args.qat_start_round
    qat_ctrl.set_enabled(use_qat)
    rollouts, gen_stats = generate_batched_rollouts(
        model, tok, round_prompts, group_size=args.group_size,
        max_new=args.max_new_tokens, batch_size=args.rollout_batch_size,
        temp=args.temperature, top_p=args.top_p,
    )
    torch.cuda.empty_cache()

    # Score with real 7-domain execution verifiers (GPU subprocess safe after empty_cache)
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        ev = compute_v3_reward(r["prompt"], r["completion"], r["domain"], r["gold_ref"], allow_cuda=not args.no_cuda_verifiers)
        r.update(ev)
        by_pid.setdefault(str(r["id"]), []).append(r)

    # Apply DAPO dynamic sampling + conciseness shaping + SSOPD teacher tag
    active_items: list[dict[str, Any]] = []
    dropped_groups = 0
    for pid, grp in by_pid.items():
        shaped = shape_group_rewards(grp)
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

    # Cache π_old (current policy) & π_ref (disabled LoRA = V2 anchor) log-probs once
    model.eval()
    with torch.no_grad():
        for it in active_items:
            seq = it["prompt_ids"] + it["comp_ids"]
            p_len = len(it["prompt_ids"])
            lp_old, n_tok = _seq_logprob_chunked(model, seq, p_len)
            it["lp_old"] = lp_old.detach()
            it["n_tok"] = max(1, n_tok)
            with model.disable_adapter():
                lp_ref, _ = _seq_logprob_chunked(model, seq, p_len)
            it["lp_ref"] = lp_ref.detach()

    # Policy gradient + SSOPD + k3-KL optimization epochs
    model.train()
    losses, kls = [], []
    accum = max(1, args.grad_accum)
    for ep in range(args.policy_epochs):
        random.shuffle(active_items)
        opt.zero_grad(set_to_none=True)
        for off in range(0, len(active_items), accum):
            batch = active_items[off : off + accum]
            if not batch:
                continue
            tot_tok = sum(it["n_tok"] for it in batch)
            b_loss = 0.0
            b_kl = 0.0
            for it in batch:
                seq = it["prompt_ids"] + it["comp_ids"]
                lp_new, n_tok = _seq_logprob_chunked(model, seq, len(it["prompt_ids"]))
                t = compute_gspo_cispo_terms(
                    lp_new, it["lp_old"], it["lp_ref"], max(1, n_tok),
                    it["advantage"], kl_beta=args.kl_beta,
                )
                loss_i = (t["pg_sum"] + t["kl_sum"]) / float(max(1, tot_tok))
                if it["is_ssopd_teacher"] and args.opd_alpha > 0.0:
                    loss_i = loss_i + args.opd_alpha * (-lp_new / float(max(1, n_tok))) / float(len(batch))
                loss_i.backward()
                b_loss += float(loss_i.item())
                b_kl += float(t["kl_per_tok"].item()) / float(len(batch))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            qat_ctrl.invalidate_cache()
            global_step += 1
            losses.append(b_loss)
            kls.append(b_kl)

    mean_r = sum(r["reward"] for r in rollouts) / max(1, len(rollouts))
    pass_rate = sum(1 for r in rollouts if r["r_verify"] >= 0.90) / max(1, len(rollouts))
    loop_rate = sum(1 for r in rollouts if r["loop_hit"]) / max(1, len(rollouts))
    leak_rate = sum(1 for r in rollouts if r["script_leak"]) / max(1, len(rollouts))
    metrics = {
        "round": round_idx,
        "global_step": global_step,
        "qat_ste_enabled": use_qat,
        "domains": list(curriculum_domains_for_round(round_idx)),
        "gen": gen_stats,
        "active_rollouts": len(active_items),
        "dropped_groups": dropped_groups,
        "mean_reward": round(mean_r, 4),
        "pass_rate": round(pass_rate, 4),
        "loop_rate": round(loop_rate, 4),
        "leak_rate": round(leak_rate, 4),
        "mean_loss": round(sum(losses) / max(1, len(losses)), 5),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
    }
    return global_step, metrics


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


def _verify_layer0_int8_cos(model, ref_tuple) -> float:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    h_ref, idx_ref, wt_ref, y_ref = ref_tuple
    exp = _find_qwen4_layers(model)[0].mlp.experts
    dev = next(exp.buffers()).device
    with torch.no_grad():
        y_i8 = exp(h_ref.to(dev), idx_ref.to(dev), wt_ref.to(dev)).float().cpu()
    cos = float(F.cosine_similarity(y_ref.flatten(), y_i8.flatten(), dim=0).item())
    print(f"[PHASE1B] L0 INT8-MoE vs BF16 cos_sim={cos:.6f}", flush=True)
    if cos < 0.998:
        raise RuntimeError(f"Phase 1B L0 INT8-MoE parity failed: cos={cos:.6f} < 0.998")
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
    if bad_grads:
        raise RuntimeError(f"Phase 1B grad check failed ({len(bad_grads)} bad): {bad_grads[:5]}")

    # 2. Benchmark batched rollout tok/s at B=8 and B=16
    bench_prompts = train_pool[:2]
    _, s8 = generate_batched_rollouts(model, tok, bench_prompts, group_size=4, max_new=128, batch_size=8)
    _, s16 = generate_batched_rollouts(model, tok, train_pool[:4], group_size=4, max_new=128, batch_size=16)
    torch.cuda.empty_cache()

    # 3. Live CUDA kernel verifier subprocess coexistence test
    ref_p = "```python\nimport torch, torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x): return x * 2.0\ndef get_inputs(): return [torch.randn(1024, 1024)]\n```"
    cand_c = "```python\nimport torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return x + x\n```"
    k_res = verify_kernel_live(ref_p, cand_c, timeout_s=30, allow_cuda=True)

    # 4. Mini 2-prompt x G=4 smoke macro-round
    t_r0 = time.time()
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.group_size = 4
    smoke_args.max_new_tokens = 128
    smoke_args.rollout_batch_size = 8
    smoke_args.policy_epochs = 1
    smoke_args.grad_accum = 2
    smoke_args.qat_start_round = 1
    g_step, m_smoke = run_rlvr_round(model, tok, opt, qat_ctrl, 1, train_pool[:2], smoke_args, 0)
    smoke_wall_s = round(time.time() - t_r0, 2)
    sec_per_step = round(smoke_wall_s / max(1, g_step), 2)
    receipt = {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "load_info": load_info,
        "peak_bwd_gib": peak_bwd_gb,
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

    # Gate 5: Curriculum schedule covers core -> kernel_swe -> full
    _chk("Gate 5 curriculum", "kernel" not in curriculum_domains_for_round(1) and "kernel" in curriculum_domains_for_round(4) and "omniscience_cal" in curriculum_domains_for_round(8))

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
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--opd-alpha", type=float, default=0.15)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--qat-start-round", type=int, default=9)
    ap.add_argument("--no-cuda-verifiers", action="store_true")
    ap.add_argument("--profile-cca-hot", default=None)
    ap.add_argument("--seed", type=int, default=2026)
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
    train_pool, arena = build_decontaminated_splits(args.cache_dir, arena_size=128, seed=args.seed)
    ckpt_root = Path(args.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    (ckpt_root / "heldout_arena_128.json").write_text(json.dumps(arena, indent=2), encoding="utf-8")

    tok, model, load_info = _load_v3_model(args)
    qat_ctrl = FEQQATSTEController(model, enabled=False)
    print(f"[V3-QAT] attached STE controller to {qat_ctrl.attached_count} dense LoRA layers", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    if args.phase1b_probe:
        rec = _run_phase1b_probe(model, tok, opt, qat_ctrl, train_pool, args, load_info)
        rp = ckpt_root / "phase1b_receipt.json"
        rp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"[PHASE1B_RECEIPT] {json.dumps(rec, indent=2)}", flush=True)
        return 0

    global_step = 0
    if args.resume_from and (Path(args.resume_from) / "trainer_state.json").exists():
        st = json.loads((Path(args.resume_from) / "trainer_state.json").read_text(encoding="utf-8"))
        global_step = int(st.get("global_step", 0))

    history = []
    for r_idx in range(args.round_start, args.round_end + 1):
        doms = set(curriculum_domains_for_round(r_idx))
        pool = [p for p in train_pool if p["domain"] in doms]
        rng = random.Random(args.seed + r_idx * 97)
        rng.shuffle(pool)
        r_prompts = pool[: args.prompts_per_round]
        global_step, m = run_rlvr_round(model, tok, opt, qat_ctrl, r_idx, r_prompts, args, global_step)
        history.append(m)
        r_dir = ckpt_root / f"round_{r_idx:02d}"
        r_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(r_dir))
        (r_dir / "trainer_state.json").write_text(json.dumps({"round": r_idx, "global_step": global_step, "load_info": load_info}, indent=2), encoding="utf-8")
        (r_dir / f"round_{r_idx:02d}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"[ROUND {r_idx:02d}] {json.dumps(m)}", flush=True)

    (ckpt_root / "v3_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.profile_cca_hot:
        p_txts = [p["prompt"] for p in arena[:32]]
        rep = profile_super_outlier_experts(model, tok, p_txts, Path(args.profile_cca_hot), top_k=64)
        print(f"[CCA-HOT] {json.dumps(rep)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
