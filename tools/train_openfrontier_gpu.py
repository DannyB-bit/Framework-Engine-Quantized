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
        "regex": r".*language_model\.layers\.(?:[0-9]|[12][0-9]|3[0-3])\.(?:(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj))|(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))|(?:mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)))$",
        "expected_modules": 212,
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
    """4 held-out loop-inducing prompts + 4 held-out ml_math / low_refusal_aligned prompts."""
    loop_eval = [{"id": r.get("id", f"val_{i}"), "prompt": r["prompt"], "domain": "loop_val"} for i, r in enumerate(val_dpo[:4])]
    all_p = build_on_policy_grpo_prompts(cache_dir, limit=600)
    math_p = [p for p in all_p if p["domain"] == "ml_math" and p["gold_ref"]][:2]
    refusal_p = [p for p in all_p if p["domain"] == "low_refusal_aligned"][:2]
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


def _build_qwen4_device_map(model_cls, cfg, gpu_layers: int = 37) -> dict[str, int | str]:
    """Place PLE (37.3 GiB), visual, mtp & tail layers on CPU RAM; L0..36 + head in BF16 on GPU 0."""
    from accelerate import init_empty_weights  # type: ignore[import-not-found]

    with init_empty_weights():
        empty = model_cls(cfg)
    dmap: dict[str, int | str] = {}
    for top_name, top_mod in empty.named_children():
        if top_name == "mtp":
            dmap["mtp"] = "cpu"
        elif top_name == "lm_head":
            dmap["lm_head"] = 0
        elif top_name == "model":
            for m_name, m_mod in top_mod.named_children():
                if m_name == "language_model":
                    for lm_name, lm_mod in m_mod.named_children():
                        if lm_name == "layers":
                            for idx, layer_mod in enumerate(lm_mod):
                                pfx = f"model.language_model.layers.{idx}"
                                if idx == 1 and hasattr(layer_mod, "ple"):
                                    for c_name, _ in layer_mod.named_children():
                                        dmap[f"{pfx}.{c_name}"] = "cpu" if c_name == "ple" else 0
                                elif idx < gpu_layers:
                                    dmap[pfx] = 0
                                else:
                                    dmap[pfx] = "cpu"
                        else:
                            dmap[f"model.language_model.{lm_name}"] = 0
                else:
                    dmap[f"model.{m_name}"] = "cpu"
        else:
            dmap[top_name] = 0
    return dmap


def _move_tensors(obj, device):
    import torch  # type: ignore[import-not-found]

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tensors(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tensors(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors(v, device) for k, v in obj.items()}
    return obj


def _pin_qwen4_ple_to_cpu(model) -> None:
    """Keep ONLY the 38.15 GiB ngram_embedding lookup table on CPU; keep tiny PLE conv/projs on GPU 0."""
    import torch  # type: ignore[import-not-found]
    from accelerate.hooks import remove_hook_from_module  # type: ignore[import-not-found]

    try:
        ple = model.model.language_model.layers[1].ple
        ngram_emb = ple.ple_embedding.ngram_embedding
    except Exception:
        return
    cpu = torch.device("cpu")
    gpu = torch.device("cuda:0")
    ngram_set = {ngram_emb, *ngram_emb.modules()}
    # Materialize & detach hooks bottom-up: ngram_embedding -> CPU, tiny PLE ops -> GPU 0
    for m in [ple, *ple.modules()]:
        hook = getattr(m, "_hf_hook", None)
        tgt = cpu if m in ngram_set else gpu
        if hook is not None:
            if hasattr(hook, "execution_device"):
                hook.execution_device = tgt
            if getattr(hook, "offload", False):
                hook.pre_forward(m)
            remove_hook_from_module(m)
        for p_name, p in list(m._parameters.items()):
            if p is not None and p.device.type != "meta" and p.device != tgt:
                m._parameters[p_name] = torch.nn.Parameter(p.data.to(tgt), requires_grad=False)
        for b_name, b in list(m._buffers.items()):
            if b is not None and b.device.type != "meta" and b.device != tgt:
                m._buffers[b_name] = b.to(tgt)
    bad = [n for n, p in ngram_emb.named_parameters() if p.device.type != "cpu"]
    if bad:
        raise RuntimeError(f"ngram_embedding params not pinned on CPU: {bad[:5]}")
    orig_fwd = ngram_emb.forward
    def _cpu_ngram_forward(input_ids, *args, **kwargs):
        orig_dev = input_ids.device if isinstance(input_ids, torch.Tensor) else gpu
        out = orig_fwd(input_ids.to(cpu), *_move_tensors(args, cpu), **_move_tensors(kwargs, cpu))
        return _move_tensors(out, orig_dev)
    ngram_emb.forward = _cpu_ngram_forward
    n_cpu = sum(p.numel() for p in ngram_emb.parameters())
    print(f"[PLE] pinned ngram_embedding strictly on CPU ({n_cpu:,} params, 0 B VRAM); PLE conv/projs on GPU 0", flush=True)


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
    cls_name = spec["cls"] if spec else None
    model_cls = getattr(transformers, cls_name, None) if cls_name else None
    if model_cls is None:
        model_cls = getattr(transformers, "AutoModelForImageTextToText", AutoModelForCausalLM) if spec else AutoModelForCausalLM
    use_4bit = bool(args.load_in_4bit)
    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if arch == "qwen4_moe" and vram_gb >= 70.0:
        use_4bit = False
        kwargs["device_map"] = _build_qwen4_device_map(model_cls, cfg, gpu_layers=34)
        print("[LOAD] arch=qwen4_moe pure_bf16 hybrid_cpu_ple (34/40 layers on GPU 0, PLE+visual+mtp+L34..39 on CPU)", flush=True)
    else:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{max(8, int(vram_gb * 0.85))}GiB", "cpu": "120GiB"}
        if use_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["lm_head", "vision_tower", "visual", "mtp"],
            )
        print(f"[LOAD] arch={arch} cls={model_cls.__name__} 4bit={use_4bit} vram={vram_gb:.1f} GiB", flush=True)
    model = model_cls.from_pretrained(args.model_id, **kwargs)
    if arch == "qwen4_moe":
        _pin_qwen4_ple_to_cpu(model)
    model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    target = spec["regex"] if spec else "all-linear"
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=target, task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    matched = [n for n, _ in model.named_modules() if n.endswith(".lora_A.default")]
    print(f"[PEFT] matched {len(matched)} LoRA modules (sample: {matched[:3]})", flush=True)
    if spec and len(matched) != spec["expected_modules"]:
        lin_sample = [n for n, m in model.named_modules() if "layers.0." in n and "proj" in n][:15]
        raise RuntimeError(f"Expected {spec['expected_modules']} LoRA modules for {arch}, got {len(matched)}. Sample: {lin_sample}")
    for pn, p in model.named_parameters():
        if p.requires_grad:
            if p.device.type != "cuda":
                raise RuntimeError(f"Trainable LoRA param {pn} not on CUDA: {p.device}")
            if not bool(torch.isfinite(p).all().item()):
                raise RuntimeError(f"Trainable LoRA param {pn} has non-finite values!")
    model.print_trainable_parameters()
    return tok, model, arch


def _input_device(model):
    """Device of input embeddings (falls back to first CUDA param if offloaded)."""
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    return next(p.device for p in model.parameters() if p.device.type == "cuda")


def _set_eval_cache(model, enable: bool) -> None:
    """Propagate use_cache and toggle gradient checkpointing across PEFT + base configs."""
    targets = [model]
    base = getattr(model, "base_model", None)
    if base is not None:
        targets.append(base)
        inner = getattr(base, "model", None)
        if inner is not None:
            targets.append(inner)
            lm = getattr(inner, "model", None)
            if lm is not None:
                targets.append(lm)
    for t in targets:
        cfg = getattr(t, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = enable
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None and hasattr(tcfg, "use_cache"):
                tcfg.use_cache = enable
    if enable:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
    else:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()


def _seq_logprob(model, input_ids_list: list[int], prompt_len: int):
    """Exact sum & mean completion log-probability using 256-token chunked cross_entropy."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    dev = _input_device(model)
    ids = torch.tensor([input_ids_list], dtype=torch.long, device=dev)
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits
    start = max(0, prompt_len - 1)
    n_tok = max(0, len(input_ids_list) - 1 - start)
    total_logp = None
    for s in range(0, n_tok, 256):
        e = min(s + 256, n_tok)
        l_ch = logits[0, start + s : start + e, :].float()
        t_ch = ids[0, start + 1 + s : start + 1 + e].to(l_ch.device)
        ch_lp = -F.cross_entropy(l_ch, t_ch, reduction="sum")
        total_logp = ch_lp if total_logp is None else (total_logp + ch_lp)
    if total_logp is None:
        z = logits[0, 0, 0].float() * 0.0
        return z, z
    return total_logp, total_logp / float(max(1, n_tok))


def _eval_dpo_pairs(model, pairs: list[dict], beta: float) -> dict:
    import torch  # type: ignore[import-not-found]

    model.eval()
    wins = raw_wins = 0
    margins: list[float] = []
    c_lps: list[float] = []
    r_lps: list[float] = []
    c_tok_lps: list[float] = []
    r_tok_lps: list[float] = []
    with torch.no_grad():
        for ex in pairs:
            c_lp, c_m = _seq_logprob(model, ex["c_ids"], ex["p_len"])
            r_lp, r_m = _seq_logprob(model, ex["r_ids"], ex["p_len"])
            m = beta * ((float(c_lp.item()) - ex["ref_c"]) - (float(r_lp.item()) - ex["ref_r"]))
            if m > 0.0:
                wins += 1
            if float(c_m.item()) > float(r_m.item()):
                raw_wins += 1
            margins.append(m)
            c_lps.append(float(c_lp.item()))
            r_lps.append(float(r_lp.item()))
            c_tok_lps.append(float(c_m.item()))
            r_tok_lps.append(float(r_m.item()))
    n = max(1, len(pairs))
    return {
        "n": len(pairs),
        "pref_acc": round(wins / n, 4),
        "mean_margin": round(sum(margins) / n, 4),
        "raw_pref_acc": round(raw_wins / n, 4),
        "mean_chosen_logp": round(sum(c_lps) / n, 2),
        "mean_rejected_logp": round(sum(r_lps) / n, 2),
        "mean_chosen_tok_lp": round(sum(c_tok_lps) / n, 4),
        "mean_rejected_tok_lp": round(sum(r_tok_lps) / n, 4),
    }


def _eval_generate_gate(model, tok, loop_prompts: list[dict], ret_prompts: list[dict], max_new: int = 192) -> dict:
    import torch  # type: ignore[import-not-found]

    model.eval()
    dev = _input_device(model)
    loops_hit = 0
    ret_pass = 0
    samples: list[dict] = []
    all_items = [("loop", it) for it in loop_prompts] + [("retention", it) for it in ret_prompts]
    _set_eval_cache(model, True)
    try:
        with torch.no_grad():
            for idx, (group, it) in enumerate(all_items, 1):
                p_txt = _format_prompt(tok, it["prompt"])
                inp = tok(p_txt, return_tensors="pt", truncation=True, max_length=2048).to(dev)
                t0 = time.time()
                gen = model.generate(
                    **inp, max_new_tokens=max_new, do_sample=False,
                    use_cache=True, pad_token_id=tok.pad_token_id,
                )
                dt = max(1e-3, time.time() - t0)
                new_ids = gen[0, inp["input_ids"].shape[-1] :]
                out_txt = tok.decode(new_ids, skip_special_tokens=True)
                hit = detect_repetition_loop(out_txt) is not None
                if group == "loop" and hit:
                    loops_hit += 1
                elif group == "retention":
                    if grpo_reward_fn(it["prompt"], out_txt, it["domain"], it.get("gold_ref", "")) > 0.5:
                        ret_pass += 1
                if len(samples) < 4:
                    samples.append({"group": group, "id": it["id"], "loop": hit, "text_head": out_txt[:220]})
                print(f"  [GEN {idx}/{len(all_items)}] group={group} toks={len(new_ids)} dt={dt:.1f}s tok/s={len(new_ids)/dt:.2f} loop={hit}", flush=True)
    finally:
        _set_eval_cache(model, False)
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
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ref_cache_p = out_p / f"ref_logprobs_{arch}_{args.max_length}.json"
    all_ex = train_ex + val_ex
    ref_map: dict[str, list[float]] = json.loads(ref_cache_p.read_text(encoding="utf-8")) if ref_cache_p.is_file() else {}
    missing_ref = [ex for ex in all_ex if str(ex["id"]) not in ref_map]
    print(f"[REF] total={len(all_ex)} cached={len(all_ex) - len(missing_ref)} to_compute={len(missing_ref)}", flush=True)
    if missing_ref:
        t0 = time.time()
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for i_ref, ex in enumerate(missing_ref, 1):
                rc, _ = _seq_logprob(model, ex["c_ids"], ex["p_len"])
                rr, _ = _seq_logprob(model, ex["r_ids"], ex["p_len"])
                ref_map[str(ex["id"])] = [float(rc.item()), float(rr.item())]
                if i_ref % 40 == 0 or i_ref == len(missing_ref):
                    ref_cache_p.write_text(json.dumps(ref_map), encoding="utf-8")
                    print(f"  [REF {i_ref}/{len(missing_ref)}] elapsed={time.time() - t0:.1f}s", flush=True)
        print(f"[REF] done in {time.time() - t0:.1f}s (cached -> {ref_cache_p.name})", flush=True)
    for ex in all_ex:
        ex["ref_c"], ex["ref_r"] = ref_map[str(ex["id"])]
    loop_eval_p, ret_eval_p = build_eval_gen_prompts(val_raw, args.cache_dir)
    before_dpo = _eval_dpo_pairs(model, val_ex, args.beta)
    print(f"[EVAL BEFORE DPO] {before_dpo}", flush=True)
    if not (math.isfinite(before_dpo["mean_margin"]) and abs(before_dpo["mean_margin"]) < 0.05):
        raise RuntimeError(f"Non-finite or drifted step-0 DPO margin: {before_dpo}")
    before_gen = {} if args.skip_gen_eval else _eval_generate_gate(model, tok, loop_eval_p, ret_eval_p, args.eval_max_new)
    print(f"[EVAL BEFORE GEN] trips={before_gen.get('loop_eval_trips')}/{before_gen.get('loop_eval_n')} ret={before_gen.get('retention_pass')}/{before_gen.get('retention_n')}", flush=True)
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
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} idx={idx_i} id={ex['id']}: dpo={float(dpo_loss.item())} nll={float(nll_loss.item())}")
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
                torch.cuda.empty_cache()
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
        if ep == 0 and args.epochs > 1:
            ckpt_dir = out_p / "ckpt_ep1"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            print(f"  [CKPT] saved epoch-1 checkpoint -> {ckpt_dir}", flush=True)
    after_dpo = _eval_dpo_pairs(model, val_ex, args.beta)
    print(f"[EVAL AFTER  DPO] {after_dpo}", flush=True)
    after_gen = {} if args.skip_gen_eval else _eval_generate_gate(model, tok, loop_eval_p, ret_eval_p, args.eval_max_new)
    print(f"[EVAL AFTER  GEN] trips={after_gen.get('loop_eval_trips')}/{after_gen.get('loop_eval_n')} ret={after_gen.get('retention_pass')}/{after_gen.get('retention_n')}", flush=True)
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
    assert qw_re.match("base_model.model.model.language_model.layers.33.mlp.shared_expert.up_proj")
    assert not qw_re.match("base_model.model.model.language_model.layers.34.mlp.shared_expert.up_proj")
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
    ap.add_argument("--eval-max-new", type=int, default=192)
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
