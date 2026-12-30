#!/usr/bin/env python3
"""Cloud-GPU post-training pipeline for FEQ models using clean OpenFrontier-10K slices.

Strictly enforces Rule 3 (authentic PyTorch forward/backward + optimizer.step(), zero
simulation loops) and Rule 13 (fails closed on CPU without --validate-pipeline).
Supports Muse-Glimmer-1.5-30B (260 self_attn LoRA modules) and Qwen4-35B-A3B
(250 dense attention + shared_expert LoRA modules) with 0 MoE/MLP/vision leakage.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT))
sys.path.insert(0, str(FEQ_ROOT / "benchmarks"))

from feq.loop_guard import detect_repetition_loop
from openfrontier_verifiers import (
    ensure_parquet,
    extract_boxed,
    load_clean_anti_loop_dpo,
    load_fast_mode_sft_rows,
    strip_think,
    verify_kernel_ast,
    verify_long_context_bfs,
    verify_low_refusal,
    verify_math_equivalence,
)

ARCH_SPECS = {
    "muse_glimmer": {
        "regex": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|gate_proj|o_proj)$",
        "expected_modules": 260,
        "cls": "MuseGlimmerForConditionalGeneration",
    },
    "qwen4_moe": {
        "regex": r".*language_model\.layers\.\d+\.(?:(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj))|(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))|(?:mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)))$",
        "expected_modules": 250,
        "cls": "Qwen4MoeForConditionalGeneration",
    },
}


def _assistant_text(val) -> str:
    """Extract final assistant text from an OpenFrontier chat message list or raw string."""
    if isinstance(val, list) and val:
        last = val[-1]
        return str(last.get("content", "") if isinstance(last, dict) else last)
    return str(val or "")


def build_anti_loop_dpo_rows(cache_dir: str | None = None) -> list[dict]:
    rows = load_clean_anti_loop_dpo(cache_dir)
    assert len(rows) == 240, f"Expected 240 pure loop pairs, got {len(rows)}"
    out: list[dict] = []
    for r in rows:
        reason = r["rejected_reason"]
        assert reason.startswith("loop_detected:"), reason
        assert "math_mismatch" not in reason and "numeric_mismatch" not in reason
        out.append({
            **r,
            "prompt": _assistant_text(r["prompt"]) if isinstance(r["prompt"], list) else str(r["prompt"] or ""),
            "chosen": _assistant_text(r["chosen"]),
            "rejected": _assistant_text(r["rejected"]),
        })
    return out


def window_loop_rejected(text: str, pre_chars: int = 2500, post_chars: int = 2000) -> str:
    """Slice rejected completion around real loop onset so DPO penalizes the loop transition."""
    max_len = pre_chars + post_chars
    if len(text) <= max_len or detect_repetition_loop(text) is None:
        return text[:max_len]
    lo, hi = 0, len(text)
    while hi - lo > 256:
        mid = (lo + hi) // 2
        if detect_repetition_loop(text[:mid]) is not None:
            hi = mid
        else:
            lo = mid
    start = max(0, hi - pre_chars)
    end = min(len(text), hi + post_chars)
    return text[start:end]


def split_dpo_rows(rows: list[dict], val_count: int = 24, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Deterministic shuffled train/val split (default 216 train / 24 held-out val)."""
    idxs = list(range(len(rows)))
    random.Random(seed).shuffle(idxs)
    val_set = set(idxs[:val_count])
    train_rows = [rows[i] for i in range(len(rows)) if i not in val_set]
    val_rows = [rows[i] for i in idxs[:val_count]]
    return train_rows, val_rows


def build_on_policy_grpo_prompts(cache_dir: str | None = None, limit: int = 2000) -> list[dict]:
    """Prompt-only loader: ZERO closed-API completions retained for clean licensing provenance."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(ensure_parquet("default", cache_dir), columns=["id", "domain", "prompt", "solution"])
    out: list[dict] = []
    for i in range(tbl.num_rows):
        dom = str(tbl["domain"][i].as_py() or "")
        if dom not in ("ml_math", "long_context", "kernel", "low_refusal_aligned", "terminal_code"):
            continue
        sol = strip_think(tbl["solution"][i].as_py() or "")
        gold_ref = extract_boxed(sol) or "" if dom in ("ml_math", "long_context") else ""
        out.append({"id": tbl["id"][i].as_py(), "domain": dom, "prompt": tbl["prompt"][i].as_py() or "", "gold_ref": gold_ref})
        if len(out) >= limit:
            break
    return out


def build_eval_gen_prompts(val_dpo: list[dict], cache_dir: str | None = None) -> tuple[list[dict], list[dict]]:
    """12 held-out loop-inducing prompts + 8 held-out ml_math / low_refusal_aligned prompts."""
    loop_eval = [{"id": r.get("id", f"val_{i}"), "prompt": r["prompt"], "domain": "loop_val"} for i, r in enumerate(val_dpo[:12])]
    all_p = build_on_policy_grpo_prompts(cache_dir, limit=600)
    math_p = [p for p in all_p if p["domain"] == "ml_math" and p["gold_ref"]][:4]
    refusal_p = [p for p in all_p if p["domain"] == "low_refusal_aligned"][:4]
    return loop_eval, math_p + refusal_p


def grpo_reward_fn(prompt: str, completion: str, domain: str, gold_ref: str = "") -> float:
    """Clean 3-valued reward matching fixed verifiers: +1.0 pass, 0.0 wrong, -0.5 loop."""
    if detect_repetition_loop(completion) is not None:
        return -0.5
    if domain == "long_context":
        return 1.0 if verify_long_context_bfs(prompt, completion).get("ok") else 0.0
    if domain == "kernel":
        return 1.0 if verify_kernel_ast(completion).get("ok") else 0.0
    if domain == "low_refusal_aligned":
        return 1.0 if verify_low_refusal(completion) else 0.0
    if domain == "ml_math" and gold_ref:
        bp = extract_boxed(completion)
        return 1.0 if (bp and verify_math_equivalence(bp, gold_ref)) else 0.0
    return 1.0 if len(strip_think(completion)) >= 40 else 0.0


def build_fast_mode_sft(cache_dir: str | None = None) -> list[dict]:
    rows = load_fast_mode_sft_rows(cache_dir)
    for r in rows:
        sol = r["solution"]
        assert "<think>" not in sol.lower() and "</think>" not in sol.lower(), r["id"]
    return rows


def require_gpu(min_vram_gb: float = 16.0) -> float:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(f"GPU training requires torch/peft/bitsandbytes (run on Colab Pro A100): {exc}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Offload training to Colab Pro (L4/A100) or Kaggle GPU (Rule 13).")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < min_vram_gb:
        raise SystemExit(f"Detected {vram_gb:.1f} GiB VRAM (< {min_vram_gb:.1f} GiB required).")
    return vram_gb


def _format_prompt(tok, prompt: str) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"User: {prompt}\nAssistant: "


def _load_model_and_peft(args: argparse.Namespace, vram_gb: float):
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    arch = args.arch if args.arch != "auto" else str(getattr(cfg, "model_type", "")).lower()
    spec = ARCH_SPECS.get(arch)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "max_memory": {0: f"{max(8, int(vram_gb * 0.85))}GiB", "cpu": "120GiB"},
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "vision_tower", "visual", "mtp"],
        )
    cls_name = spec["cls"] if spec else None
    model_cls = getattr(transformers, cls_name, None) if cls_name else None
    if model_cls is None:
        model_cls = getattr(transformers, "AutoModelForImageTextToText", AutoModelForCausalLM) if spec else AutoModelForCausalLM
    print(f"[LOAD] arch={arch} cls={model_cls.__name__} 4bit={args.load_in_4bit} vram={vram_gb:.1f} GiB", flush=True)
    model = model_cls.from_pretrained(args.model_id, **kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    target = spec["regex"] if spec else "all-linear"
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=target, task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    matched = [n for n, _ in model.named_modules() if n.endswith(".lora_A.default")]
    print(f"[PEFT] matched {len(matched)} LoRA modules (sample: {matched[:3]})", flush=True)
    if spec and len(matched) != spec["expected_modules"]:
        lin_sample = [n for n, m in model.named_modules() if "layers.0." in n and "proj" in n][:15]
        raise RuntimeError(f"Expected {spec['expected_modules']} LoRA modules for {arch}, got {len(matched)}. Sample: {lin_sample}")
    model.print_trainable_parameters()
    return tok, model, arch


def _seq_logprob(model, input_ids_list: list[int], prompt_len: int):
    """Exact sum & mean completion log-probability from live forward pass."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
    ids = torch.tensor([input_ids_list], dtype=torch.long, device=dev)
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = ids[:, 1:]
    logp_all = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    start = max(0, prompt_len - 1)
    comp_logp = logp_all[0, start:]
    return comp_logp.sum(), comp_logp.mean()


def _eval_dpo_pairs(model, pairs: list[dict], beta: float) -> dict:
    import torch  # type: ignore[import-not-found]

    model.eval()
    wins = 0
    margins: list[float] = []
    c_lps: list[float] = []
    r_lps: list[float] = []
    with torch.no_grad():
        for ex in pairs:
            c_lp, _ = _seq_logprob(model, ex["c_ids"], ex["p_len"])
            r_lp, _ = _seq_logprob(model, ex["r_ids"], ex["p_len"])
            m = beta * ((float(c_lp.item()) - ex["ref_c"]) - (float(r_lp.item()) - ex["ref_r"]))
            if m > 0.0:
                wins += 1
            margins.append(m)
            c_lps.append(float(c_lp.item()))
            r_lps.append(float(r_lp.item()))
    n = max(1, len(pairs))
    return {
        "n": len(pairs),
        "pref_acc": round(wins / n, 4),
        "mean_margin": round(sum(margins) / n, 4),
        "mean_chosen_logp": round(sum(c_lps) / n, 2),
        "mean_rejected_logp": round(sum(r_lps) / n, 2),
    }


def _eval_generate_gate(model, tok, loop_prompts: list[dict], ret_prompts: list[dict], max_new: int = 512) -> dict:
    import torch  # type: ignore[import-not-found]

    model.eval()
    model.config.use_cache = True
    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
    loops_hit = 0
    ret_pass = 0
    samples: list[dict] = []
    with torch.no_grad():
        for group, items in (("loop", loop_prompts), ("retention", ret_prompts)):
            for it in items:
                p_txt = _format_prompt(tok, it["prompt"])
                inp = tok(p_txt, return_tensors="pt", truncation=True, max_length=2048).to(dev)
                gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                new_ids = gen[0, inp["input_ids"].shape[-1] :]
                out_txt = tok.decode(new_ids, skip_special_tokens=True)
                hit = detect_repetition_loop(out_txt) is not None
                if group == "loop" and hit:
                    loops_hit += 1
                elif group == "retention":
                    ok = grpo_reward_fn(it["prompt"], out_txt, it["domain"], it.get("gold_ref", "")) > 0.5
                    if ok:
                        ret_pass += 1
                if len(samples) < 4:
                    samples.append({"group": group, "id": it["id"], "loop": hit, "text_head": out_txt[:220]})
    model.config.use_cache = False
    return {
        "loop_eval_n": len(loop_prompts),
        "loop_eval_trips": loops_hit,
        "retention_n": len(ret_prompts),
        "retention_pass": ret_pass,
        "samples": samples,
    }


def _tokenize_dpo_pair(tok, prompt: str, chosen: str, rejected: str, max_length: int) -> dict:
    """Shared prompt prefix for chosen and rejected so DPO cancels prompt log-prob exactly."""
    p_ids = tok(_format_prompt(tok, prompt), add_special_tokens=False)["input_ids"]
    c_ids = tok(chosen, add_special_tokens=False)["input_ids"]
    r_ids = tok(rejected, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id
    if eos is not None:
        if not c_ids or c_ids[-1] != eos:
            c_ids = c_ids + [eos]
        if not r_ids or r_ids[-1] != eos:
            r_ids = r_ids + [eos]
    max_p = max(128, max_length - 512)
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    c_keep = max(1, max_length - len(p_ids))
    return {"p_len": len(p_ids), "c_ids": p_ids + c_ids[:c_keep], "r_ids": p_ids + r_ids[:c_keep]}


def _run_anti_loop_dpo(args: argparse.Namespace, model, tok, arch: str) -> None:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    rows = build_anti_loop_dpo_rows(args.cache_dir)
    train_raw, val_raw = split_dpo_rows(rows, val_count=24, seed=42)
    train_ex = [
        {**_tokenize_dpo_pair(tok, r["prompt"], r["chosen"], window_loop_rejected(r["rejected"]), args.max_length), "id": r["id"]}
        for r in train_raw
    ]
    val_ex = [
        {**_tokenize_dpo_pair(tok, r["prompt"], r["chosen"], window_loop_rejected(r["rejected"]), args.max_length), "id": r["id"]}
        for r in val_raw
    ]
    print(f"[REF] precomputing frozen reference log-probs for {len(train_ex)} train + {len(val_ex)} val pairs...", flush=True)
    t0 = time.time()
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for ex in train_ex + val_ex:
            rc, _ = _seq_logprob(model, ex["c_ids"], ex["p_len"])
            rr, _ = _seq_logprob(model, ex["r_ids"], ex["p_len"])
            ex["ref_c"] = float(rc.item())
            ex["ref_r"] = float(rr.item())
    print(f"[REF] done in {time.time() - t0:.1f}s", flush=True)
    loop_eval_p, ret_eval_p = build_eval_gen_prompts(val_raw, args.cache_dir)
    before_dpo = _eval_dpo_pairs(model, val_ex, args.beta)
    before_gen = {} if args.skip_gen_eval else _eval_generate_gate(model, tok, loop_eval_p, ret_eval_p, args.eval_max_new)
    print(f"[EVAL BEFORE] dpo={before_dpo} gen={{'trips': {before_gen.get('loop_eval_trips')}, 'ret': {before_gen.get('retention_pass')}}}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]
        opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.01)
    except Exception:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_ex) * args.epochs / args.grad_accum))
    warmup = max(1, int(total_steps * 0.1))
    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    history: list[dict] = []
    step = 0
    model.train()
    opt.zero_grad(set_to_none=True)
    rng = random.Random(42)
    t_start = time.time()
    for ep in range(args.epochs):
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        acc_loss = acc_dpo = acc_nll = acc_m = 0.0
        acc_cnt = 0
        for idx_i, k in enumerate(order):
            ex = train_ex[k]
            c_lp, c_mean = _seq_logprob(model, ex["c_ids"], ex["p_len"])
            r_lp, _ = _seq_logprob(model, ex["r_ids"], ex["p_len"])
            logits_dpo = args.beta * ((c_lp - ex["ref_c"]) - (r_lp - ex["ref_r"]))
            dpo_loss = -F.logsigmoid(logits_dpo)
            nll_loss = -c_mean
            loss = (dpo_loss + args.nll_alpha * nll_loss) / args.grad_accum
            loss.backward()
            acc_loss += float(loss.item()) * args.grad_accum
            acc_dpo += float(dpo_loss.item())
            acc_nll += float(nll_loss.item())
            acc_m += float(logits_dpo.item())
            acc_cnt += 1
            if (idx_i + 1) % args.grad_accum == 0 or idx_i == len(order) - 1:
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {
                    "step": step,
                    "epoch": ep + 1,
                    "loss": round(acc_loss / acc_cnt, 4),
                    "dpo_loss": round(acc_dpo / acc_cnt, 4),
                    "nll_loss": round(acc_nll / acc_cnt, 4),
                    "margin": round(acc_m / acc_cnt, 4),
                    "grad_norm": round(gnorm, 4),
                    "lr": round(float(sched.get_last_lr()[0]), 8),
                    "elapsed_s": round(time.time() - t_start, 1),
                }
                history.append(rec)
                print(f"  [STEP {step:02d}/{total_steps}] ep={ep+1} loss={rec['loss']:.4f} dpo={rec['dpo_loss']:.4f} nll={rec['nll_loss']:.4f} margin={rec['margin']:+.4f} gn={rec['grad_norm']:.3f} t={rec['elapsed_s']}s", flush=True)
                acc_loss = acc_dpo = acc_nll = acc_m = 0.0
                acc_cnt = 0
    after_dpo = _eval_dpo_pairs(model, val_ex, args.beta)
    after_gen = {} if args.skip_gen_eval else _eval_generate_gate(model, tok, loop_eval_p, ret_eval_p, args.eval_max_new)
    print(f"[EVAL AFTER ] dpo={after_dpo} gen={{'trips': {after_gen.get('loop_eval_trips')}, 'ret': {after_gen.get('retention_pass')}}}", flush=True)
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_p))
    tok.save_pretrained(str(out_p))
    receipt = {
        "model_id": args.model_id,
        "arch": arch,
        "mode": "anti_loop_dpo",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "nll_alpha": args.nll_alpha,
        "grad_accum": args.grad_accum,
        "train_pairs": len(train_ex),
        "val_pairs": len(val_ex),
        "before_dpo": before_dpo,
        "after_dpo": after_dpo,
        "before_gen": before_gen,
        "after_gen": after_gen,
        "history": history,
    }
    (out_p / "eval_v2_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} + eval_v2_receipt.json", flush=True)


def run_training(args: argparse.Namespace) -> None:
    vram_gb = require_gpu(args.min_vram_gb)
    tok, model, arch = _load_model_and_peft(args, vram_gb)
    if args.mode == "anti_loop_dpo":
        _run_anti_loop_dpo(args, model, tok, arch)
        return
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if args.mode == "fast_mode_sft":
        raw = [{"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["solution"]}]} for r in build_fast_mode_sft(args.cache_dir)]
        cfg = SFTConfig(output_dir=args.out_dir, learning_rate=args.lr, num_train_epochs=args.epochs, bf16=True, max_seq_length=args.max_length)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(raw), processing_class=tok)
    else:
        ds = Dataset.from_list(build_on_policy_grpo_prompts(args.cache_dir, limit=args.grpo_limit))
        def _rew(prompts, completions, domain, gold_ref, **kw):
            return [grpo_reward_fn(p, c, d, g) for p, c, d, g in zip(prompts, completions, domain, gold_ref)]
        cfg = GRPOConfig(output_dir=args.out_dir, learning_rate=args.lr, num_train_epochs=args.epochs, bf16=True, num_generations=4)
        trainer = GRPOTrainer(model=model, reward_funcs=_rew, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)


def _validate_pipeline(cache_dir: str | None = None) -> int:
    dpo = build_anti_loop_dpo_rows(cache_dir)
    tr, va = split_dpo_rows(dpo, val_count=24, seed=42)
    assert len(tr) == 216 and len(va) == 24
    # Verify loop-onset windowing preserves a detectable loop
    w_hit = sum(1 for r in dpo if detect_repetition_loop(window_loop_rejected(r["rejected"])) is not None)
    assert w_hit >= 165, f"Loop-windowing dropped too many loops: {w_hit}/{len(dpo)}"
    # Verify PEFT regex precision on synthetic Muse-Glimmer and Qwen4 module names
    mg_re = re.compile(ARCH_SPECS["muse_glimmer"]["regex"])
    assert mg_re.match("base_model.model.model.language_model.layers.0.self_attn.gate_proj")
    assert not mg_re.match("base_model.model.model.language_model.layers.0.mlp.gate_proj")
    qw_re = re.compile(ARCH_SPECS["qwen4_moe"]["regex"])
    assert qw_re.match("base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv")
    assert qw_re.match("base_model.model.model.language_model.layers.3.self_attn.o_proj")
    assert qw_re.match("base_model.model.model.language_model.layers.0.mlp.shared_expert.up_proj")
    assert not qw_re.match("base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj")
    grpo = build_on_policy_grpo_prompts(cache_dir, limit=200)
    sft = build_fast_mode_sft(cache_dir)
    assert len(grpo) == 200 and all("solution" not in r and "completion" not in r for r in grpo)
    assert len(sft) >= 1000 and all("<think>" not in r["solution"].lower() for r in sft)
    print(f"TRAIN_OPENFRONTIER_PIPELINE_VALIDATE: PASS (dpo=216+24, loop_window_hits={w_hit}/240, grpo={len(grpo)}, fast_sft={len(sft)}, 0 regex leaks)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("anti_loop_dpo", "on_policy_grpo", "fast_mode_sft"), default="anti_loop_dpo")
    ap.add_argument("--arch", choices=("auto", "muse_glimmer", "qwen4_moe"), default="auto")
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", default="./out_feq_lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-alpha", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2560)
    ap.add_argument("--eval-max-new", type=int, default=512)
    ap.add_argument("--skip-gen-eval", action="store_true")
    ap.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    ap.set_defaults(load_in_4bit=True)
    ap.add_argument("--grpo-limit", type=int, default=2000)
    ap.add_argument("--min-vram-gb", type=float, default=16.0)
    ap.add_argument("--validate-pipeline", action="store_true")
    args = ap.parse_args()
    if args.validate_pipeline:
        return _validate_pipeline(args.cache_dir)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
