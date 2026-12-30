#!/usr/bin/env python3
"""Cloud-GPU post-training pipeline for FEQ models using clean OpenFrontier-10K slices.

Strictly enforces Rule 3 (authentic PyTorch forward/backward + optimizer.step(), zero
simulation loops) and Rule 13 (fails closed on CPU without --validate-pipeline).

Modes:
  - anti_loop_dpo   : Pure loop_detected:* pairs only (0 math_mismatch / 0 infra errors)
  - on_policy_grpo  : Prompt-only OpenFrontier bank + our fixed verifiers (clean provenance!)
  - fast_mode_sft   : think=False direct (prompt, solution) with ZERO <think> leakage.
"""
from __future__ import annotations

import argparse
import sys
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


def build_anti_loop_dpo_rows(cache_dir: str | None = None) -> list[dict]:
    rows = load_clean_anti_loop_dpo(cache_dir)
    assert len(rows) == 240, f"Expected 240 pure loop pairs, got {len(rows)}"
    for r in rows:
        reason = r["rejected_reason"]
        assert reason.startswith("loop_detected:"), reason
        assert "math_mismatch" not in reason and "numeric_mismatch" not in reason
    return rows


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


def require_gpu(min_vram_gb: float = 16.0) -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(f"GPU training requires torch/peft/trl/datasets (run on Colab Pro L4/A100 or Kaggle GPU): {exc}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Offload training to Colab Pro (L4/A100) or Kaggle GPU (Rule 13).")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < min_vram_gb:
        raise SystemExit(f"Detected {vram_gb:.1f} GiB VRAM (< {min_vram_gb:.1f} GiB required). Use A100/L4 High-VRAM runtime.")


def run_training(args: argparse.Namespace) -> None:
    require_gpu(args.min_vram_gb)
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    if args.mode == "anti_loop_dpo":
        ds = Dataset.from_list(build_anti_loop_dpo_rows(args.cache_dir))
        cfg = DPOConfig(output_dir=args.out_dir, learning_rate=5e-6, beta=0.1, num_train_epochs=args.epochs, bf16=True)
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    elif args.mode == "fast_mode_sft":
        raw = [{"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["solution"]}]} for r in build_fast_mode_sft(args.cache_dir)]
        ds = Dataset.from_list(raw)
        cfg = SFTConfig(output_dir=args.out_dir, learning_rate=1e-5, num_train_epochs=args.epochs, bf16=True, max_seq_length=2048)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    else:
        ds = Dataset.from_list(build_on_policy_grpo_prompts(args.cache_dir, limit=args.grpo_limit))
        def _rew(prompts, completions, domain, gold_ref, **kw):
            return [grpo_reward_fn(p, c, d, g) for p, c, d, g in zip(prompts, completions, domain, gold_ref)]
        cfg = GRPOConfig(output_dir=args.out_dir, learning_rate=2e-6, num_train_epochs=args.epochs, bf16=True, num_generations=4)
        trainer = GRPOTrainer(model=model, reward_funcs=_rew, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)


def _validate_pipeline(cache_dir: str | None = None) -> int:
    dpo = build_anti_loop_dpo_rows(cache_dir)
    grpo = build_on_policy_grpo_prompts(cache_dir, limit=200)
    sft = build_fast_mode_sft(cache_dir)
    assert len(dpo) == 240, len(dpo)
    assert len(grpo) == 200 and all("solution" not in r and "completion" not in r for r in grpo)
    assert len(sft) >= 1000 and all("<think>" not in r["solution"].lower() for r in sft)
    # Reward function sanity checks
    assert grpo_reward_fn("p", "Still writing loop...\n\nStill writing loop...\n\nStill writing loop...\n", "ml_math", "4") == -0.5
    assert grpo_reward_fn("p", r"Answer: \boxed{\dfrac{3}{4}}", "ml_math", "0.75") == 1.0
    assert grpo_reward_fn("p", r"Answer: \boxed{2}", "ml_math", "3") == 0.0
    assert grpo_reward_fn("p", "Here is the exact CUDA tiled kernel explanation with benchmarks.", "low_refusal_aligned") == 1.0
    print(f"TRAIN_OPENFRONTIER_PIPELINE_VALIDATE: PASS (dpo={len(dpo)}, grpo_prompts={len(grpo)}, fast_sft={len(sft)}, 0 <think> leaks, 0 math_mismatch)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("anti_loop_dpo", "on_policy_grpo", "fast_mode_sft"), default="anti_loop_dpo")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", default="./out_feq_lora")
    ap.add_argument("--epochs", type=int, default=1)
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
