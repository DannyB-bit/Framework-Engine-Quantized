#!/usr/bin/env python3
"""FEQ-V3.5 Trainer for Dory2.0-4B-TheAiCollective.art on Kaggle GPU (T4/P100/L4/A100).

Trains Dory2.0-4B with the exact same FEQ-V3.5 curriculum as Qwen4-35B-A3B:
  - --stage fullkb : Full-KB (98-roadmap + 26,925 concepts + Blood v0.0.30-feq.1 + FEQ repo)
                     under Elastic Multi-K (K=1,2,4), FEQ-QAT-STE (Q4_256_FWHT), k3-KL & S^7 reg
  - --stage rlvr   : Polyglot compiler-verified RLVR (Rust/C++/Blood/Zig/Go/JS/WebGL/SQL/Python/Math/KB)
                     with GSPO+CISPO+DAPO overlong/conciseness, Multi-Pass RSI & K=4->K=1 SSOPD distillation
  - --stage export : Lossless FP32 LoRA merge -> 2.402 GiB FEQDOR2 Q4_256_FWHT + live C11 token proof
  - --self-test    : 6-gate synthetic end-to-end verification (CPU-safe)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dory2_modeling import Dory2ForCausalLM, export_merged_feqdor2
from tools.export_dory2_to_feq import Dory2RefModel, _metrics, _run_c, compile_c_engine
from tools.feq_v3_verifiers import shape_group_rewards


def _load_dory_tok(hf_dir: Path, cfg: dict):
    from transformers import PreTrainedTokenizerFast  # type: ignore[import-not-found]
    tok = PreTrainedTokenizerFast(tokenizer_file=str(hf_dir / "tokenizer.json"))
    st_p = hf_dir / "special_tokens_map.json"
    if st_p.is_file():
        st = json.loads(st_p.read_text(encoding="utf-8"))
        for k in ("bos_token", "eos_token", "pad_token", "unk_token"):
            v = st.get(k)
            if isinstance(v, dict):
                v = v.get("content")
            if isinstance(v, str) and v:
                setattr(tok, k, v)
    tok.eos_token_id = int(cfg.get("eos_token_id", 11))
    tok.bos_token_id = int(cfg.get("bos_token_id", 1))
    tok.pad_token_id = int(cfg.get("pad_token_id", tok.eos_token_id))
    return tok


def _amp_setup(dev: torch.device):
    if dev.type != "cuda":
        return False, torch.float32, torch.amp.GradScaler("cuda", enabled=False)
    cc_maj = torch.cuda.get_device_capability(dev)[0]
    amp_dt = torch.bfloat16 if cc_maj >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dt == torch.float16))
    return True, amp_dt, scaler


def _s7_reg_dory(model: Dory2ForCausalLM, beta: float) -> torch.Tensor:
    if beta <= 0.0:
        return torch.zeros((), device=model.embed_w.device, dtype=torch.float32)
    reg = torch.zeros((), device=model.embed_w.device, dtype=torch.float32)
    cnt = 0
    for m in model._adapted_modules:
        if m.lora_A is not None and m.lora_B is not None:
            reg = reg + (m.lora_A.float().pow(2).mean() + m.lora_B.float().pow(2).mean())
            cnt += 1
    return (reg / max(1, cnt)) * float(beta)


def _gspo_cispo_k3(lp_new: torch.Tensor, lp_old: torch.Tensor, lp_ref: torch.Tensor, n_tok: int, advantage: float, kl_beta: float = 0.02, clip_lo: float = 0.8, clip_hi: float = 1.28) -> Tuple[torch.Tensor, float]:
    n = max(1, int(n_tok))
    d_old = (lp_new - lp_old).clamp(-20.0 * n, 20.0 * n) / float(n)
    s_i = torch.exp(d_old.clamp(-10.0, 10.0))
    w_i = torch.clamp(s_i.detach(), clip_lo, clip_hi)
    pg_sum = -(w_i * float(advantage) * lp_new)
    d_ref = (lp_ref.detach() - lp_new).clamp(-20.0 * n, 20.0 * n) / float(n)
    k3 = torch.exp(d_ref.clamp(-10.0, 10.0)) - d_ref - 1.0
    loss = (pg_sum + float(kl_beta) * k3 * float(n)) / float(n)
    return loss, float(k3.detach().item())


def _filter_dyn_group(rewards: List[float], min_std: float = 1e-4) -> Tuple[bool, List[float]]:
    n = len(rewards)
    if n < 2:
        return False, []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = var_r ** 0.5
    if std_r < min_std:
        return False, []
    denom = max(std_r, 0.25)
    return True, [(r - mean_r) / denom for r in rewards]


def _pick_ssopd_teacher(grp: List[dict]) -> Optional[int]:
    cands = [i for i, r in enumerate(grp) if r.get("r_verify", 0.0) >= 0.90 and not r.get("loop_hit") and not r.get("script_leak")]
    if not cands:
        return None
    return min(cands, key=lambda i: int(grp[i].get("char_len", 10**9)))


def _run_fullkb_stage(args: argparse.Namespace) -> dict:
    from tools.train_feq_v3_fullkb_qat import load_fullkb_buckets, pack_stratified_blocks
    from tools.train_feq_v3_rlvr import make_cosine_warmup_scheduler

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dt, scaler = _amp_setup(dev)
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / 1024**3) if dev.type == "cuda" else 0.0
    base_bits = 16 if (dev.type == "cuda" and vram_gb >= 40.0) else (8 if (dev.type == "cuda" and vram_gb >= 20.0) else 4)
    cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
    tok = _load_dory_tok(args.hf_dir, cfg)
    buckets, counts = load_fullkb_buckets(args.canon_corpus_jsonl, args.blood_repo_dir, args.feq_repo_dir)
    blocks, b_src = pack_stratified_blocks(buckets, tok, seq_len=args.seq_len, max_blocks=args.max_blocks, seed=args.seed)
    assert blocks, "pack_stratified_blocks produced 0 blocks"
    print(f"[DORY2-FULLKB] docs={counts} blocks={b_src} total={len(blocks)} vram_gb={vram_gb:.1f} base_bits={base_bits} amp={amp_dt}", flush=True)

    model = Dory2ForCausalLM.from_hf_dir(args.hf_dir, device=str(dev), base_bits=base_bits, compute_dtype=amp_dt if use_amp else torch.float32, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    model.set_qat_ste(True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        print(f"[DORY2-FULLKB] vram_alloc_gb={torch.cuda.memory_allocated(dev)/1024**3:.2f} vram_res_gb={torch.cuda.memory_reserved(dev)/1024**3:.2f}", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_dir / "dory2_lora_latest.pt"
    state_p = out_dir / "fullkb_state.json"
    start_step = 0
    if ckpt_p.is_file() and state_p.is_file():
        model.load_lora(ckpt_p)
        start_step = int(json.loads(state_p.read_text(encoding="utf-8")).get("step", 0))
        print(f"[DORY2-FULLKB] resumed from step={start_step}", flush=True)
    elif args.resume_lora and Path(args.resume_lora).is_file():
        model.load_lora(Path(args.resume_lora))
        print(f"[DORY2-FULLKB] loaded init LoRA {args.resume_lora}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    accum = max(1, int(args.grad_accum))
    total_steps = (len(blocks) + accum - 1) // accum
    sched = make_cosine_warmup_scheduler(opt, total_steps=total_steps)
    for _ in range(min(start_step, total_steps)):
        sched.step()
    k_sched = [int(x) for x in str(args.k_schedule).split(",") if x.strip()]
    pad_id = int(tok.pad_token_id)
    t0 = time.time()
    step = start_step
    losses: List[float] = []
    model.train()
    for off in range(start_step * accum, len(blocks), accum):
        if args.max_wall_min > 0 and (time.time() - t0) / 60.0 >= args.max_wall_min:
            print(f"[DORY2-FULLKB] soft wall deadline reached at step={step}/{total_steps}; saving checkpoint.", flush=True)
            break
        batch = blocks[off : off + accum]
        K_step = k_sched[step % len(k_sched)]
        opt.zero_grad(set_to_none=True)
        tot_ce = tot_kl = 0.0
        n_b = float(len(batch))
        for m0 in range(0, len(batch), max(1, int(args.micro_batch_size))):
            mb = batch[m0 : m0 + max(1, int(args.micro_batch_size))]
            kl_idx = [i for i in range(len(mb)) if args.kl_beta > 0.0 and ((m0 + i) % max(1, int(args.kl_every))) == 0]
            ref_map: Dict[int, torch.Tensor] = {}
            if kl_idx:
                with torch.no_grad(), model.disable_adapter():
                    r_lps, _ = model.seq_logprob_chunked([mb[i] for i in kl_idx], [1] * len(kl_idx), pad_id, n_loops=K_step, lm_chunk=args.lm_head_chunk)
                ref_map = {k: v.detach() for k, v in zip(kl_idx, r_lps)}
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                lps, nts = model.seq_logprob_chunked(mb, [1] * len(mb), pad_id, n_loops=K_step, lm_chunk=args.lm_head_chunk, grad_ckpt=True)
                mb_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for i, (lp, nt) in enumerate(zip(lps, nts)):
                    n = max(1, int(nt))
                    ce_i = -lp / float(n)
                    tot_ce += float(ce_i.detach().item()) / n_b
                    kl_i = torch.zeros((), device=dev, dtype=torch.float32)
                    if i in ref_map:
                        d_ref = (ref_map[i] - lp).clamp(-20.0 * n, 20.0 * n) / float(n)
                        kl_i = torch.exp(d_ref.clamp(-10.0, 10.0)) - d_ref - 1.0
                        tot_kl += float(kl_i.detach().item()) / n_b
                    mb_loss = mb_loss + (ce_i + float(args.kl_beta) * kl_i) / n_b
                if args.s7_reg_beta > 0.0:
                    mb_loss = mb_loss + _s7_reg_dory(model, args.s7_reg_beta) / (len(batch) / len(mb))
            scaler.scale(mb_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        model.bump_qat_step()
        step += 1
        losses.append(tot_ce)
        if step == 1 or step % 10 == 0 or step == total_steps:
            v_str = f" vram_alloc_gb={torch.cuda.memory_allocated(dev)/1024**3:.2f} vram_peak_gb={torch.cuda.max_memory_allocated(dev)/1024**3:.2f}" if dev.type == "cuda" else ""
            print(f"[DORY2-FULLKB step={step}/{total_steps}] K={K_step} ce={tot_ce:.4f} kl={tot_kl:.5f} lr={sched.get_last_lr()[0]:.2e}{v_str} dt={time.time()-t0:.1f}s", flush=True)
        if step % max(1, int(args.save_every)) == 0 or step == total_steps:
            model.save_lora(ckpt_p, extra={"stage": "fullkb", "step": step, "total_steps": total_steps})
            state_p.write_text(json.dumps({"step": step, "total_steps": total_steps, "last_ce": round(tot_ce, 5), "elapsed_s": round(time.time() - t0, 2)}, indent=2), encoding="utf-8")
    model.save_lora(ckpt_p, extra={"stage": "fullkb", "step": step, "total_steps": total_steps})
    rec = {"stage": "fullkb", "steps_done": step, "total_steps": total_steps, "avg_ce": round(sum(losses) / max(1, len(losses)), 5), "elapsed_s": round(time.time() - t0, 2)}
    (out_dir / "fullkb_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _run_rlvr_stage(args: argparse.Namespace) -> dict:
    from tools.train_feq_v3_rlvr import (
        _build_rsi_diagnostic,
        _score_rollouts_parallel,
        curriculum_domains_for_round,
        load_frontier_rlvr_bank,
        make_cosine_warmup_scheduler,
        select_domain_balanced_prompts,
        update_prompt_stats,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dt, scaler = _amp_setup(dev)
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / 1024**3) if dev.type == "cuda" else 0.0
    base_bits = 16 if (dev.type == "cuda" and vram_gb >= 40.0) else (8 if (dev.type == "cuda" and vram_gb >= 20.0) else 4)
    cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
    tok = _load_dory_tok(args.hf_dir, cfg)
    train_pool, arena = load_frontier_rlvr_bank(
        None, arena_size=128, include_external=args.use_external_datasets,
        max_code=args.max_ext_code, max_math=args.max_ext_math, seed=args.seed,
        roadmap_kb_db=args.roadmap_kb_db, max_roadmap_prompts=args.max_roadmap_prompts,
        canon_kb_db=args.canon_kb_db, max_canon_prompts=args.max_canon_prompts,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "heldout_arena_128.json").write_text(json.dumps(arena, indent=2), encoding="utf-8")

    model = Dory2ForCausalLM.from_hf_dir(args.hf_dir, device=str(dev), base_bits=base_bits, compute_dtype=amp_dt if use_amp else torch.float32, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    if args.resume_lora and Path(args.resume_lora).is_file():
        model.load_lora(Path(args.resume_lora))
        print(f"[DORY2-RLVR] loaded LoRA {args.resume_lora}", flush=True)
    model.set_qat_ste(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = make_cosine_warmup_scheduler(opt, total_steps=args.total_target_steps)
    pad_id = int(tok.pad_token_id)
    eos_ids = {int(cfg.get("eos_token_id", 11)), int(tok.eos_token_id)}
    p_stats: Dict[str, Any] = {}
    history: List[dict] = []
    traces_p = out_dir / "verified_traces_dory2.jsonl"
    t0 = time.time()
    g_step = 0

    for r_idx in range(args.round_start, args.round_end + 1):
        if args.max_wall_min > 0 and (time.time() - t0) / 60.0 >= args.max_wall_min:
            print(f"[DORY2-RLVR] soft wall deadline reached before round={r_idx}", flush=True)
            break
        K_r = 2 if r_idx <= 2 else 4
        doms = set(curriculum_domains_for_round(r_idx))
        pool = [p for p in train_pool if p["domain"] in doms]
        r_prompts = select_domain_balanced_prompts(pool, p_stats, r_idx, args.prompts_per_round, seed=args.seed)
        model.eval()
        rollouts: List[dict] = []
        jobs = [(pr, gi) for pr in r_prompts for gi in range(args.group_size)]
        for j0 in range(0, len(jobs), max(1, int(args.rollout_batch_size))):
            chunk = jobs[j0 : j0 + max(1, int(args.rollout_batch_size))]
            p_ids_l = [tok(pr["prompt"], truncation=True, max_length=1536)["input_ids"] for pr, _ in chunk]
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                c_ids_l = model.generate_batched(p_ids_l, max_new=args.max_new_tokens, eos_ids=eos_ids, pad_id=pad_id, n_loops=K_r, temp=0.75, top_p=0.95)
            for (pr, gi), pids, cids in zip(chunk, p_ids_l, c_ids_l):
                trunc = len(cids) >= args.max_new_tokens and not any(t in eos_ids for t in cids)
                rollouts.append({"id": pr["id"], "domain": pr["domain"], "prompt": pr["prompt"], "gold_ref": pr.get("gold_ref", ""), "test_cases": pr.get("test_cases"), "group_idx": gi, "prompt_ids": pids, "comp_ids": cids, "truncated": trunc, "completion": tok.decode(cids, skip_special_tokens=True)})
        evs = _score_rollouts_parallel([(r["prompt"], r["completion"], r["domain"], r["gold_ref"], r.get("test_cases")) for r in rollouts], allow_cuda=False)
        by_pid: Dict[str, List[dict]] = {}
        for r, ev in zip(rollouts, evs):
            r.update(ev)
            by_pid.setdefault(str(r["id"]), []).append(r)
            if r["r_verify"] >= 0.90 and not r["loop_hit"] and not r["script_leak"]:
                with traces_p.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({"round": r_idx, "K": K_r, "id": r["id"], "domain": r["domain"], "prompt": r["prompt"], "completion": r["completion"], "r_verify": r["r_verify"]}, ensure_ascii=False) + "\n")
        repaired = 0
        fail_l = [r for r in rollouts if r["r_verify"] < 0.90][: max(4, min(args.rollout_batch_size, 8))]
        if fail_l and args.rsi_passes > 0:
            rep_p = [f"{r['prompt']}\n\nPrevious attempt:\n{r['completion'][:400]}\nVerification failed ({_build_rsi_diagnostic(r)}). Fix from first principles." for r in fail_l]
            rep_pids = [tok(s, truncation=True, max_length=1536)["input_ids"] for s in rep_p]
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                rep_cids = model.generate_batched(rep_pids, max_new=args.max_new_tokens, eos_ids=eos_ids, pad_id=pad_id, n_loops=K_r, temp=0.45)
            rep_txts = [tok.decode(c, skip_special_tokens=True) for c in rep_cids]
            ev2_l = _score_rollouts_parallel([(o["prompt"], t, o["domain"], o["gold_ref"], o.get("test_cases")) for o, t in zip(fail_l, rep_txts)], allow_cuda=False)
            for o, cids, txt, ev2 in zip(fail_l, rep_cids, rep_txts, ev2_l):
                if ev2["r_verify"] > o["r_verify"]:
                    rr = {"id": o["id"], "domain": o["domain"], "prompt": o["prompt"], "gold_ref": o["gold_ref"], "test_cases": o.get("test_cases"), "group_idx": o["group_idx"], "prompt_ids": o["prompt_ids"], "comp_ids": cids, "truncated": len(cids) >= args.max_new_tokens, "completion": txt}
                    rr.update(ev2)
                    if ev2["r_verify"] >= 0.90:
                        rr["reward"] = round(float(rr["reward"]) + 0.15, 6)
                    by_pid.setdefault(str(o["id"]), []).append(rr)
                    repaired += 1
        update_prompt_stats(p_stats, by_pid, r_idx)
        active: List[dict] = []
        for grp in by_pid.values():
            shaped = shape_group_rewards(grp, conciseness_alpha=args.conciseness_alpha, overlong_penalty=args.overlong_penalty)
            keep, advs = _filter_dyn_group(shaped)
            if not keep:
                continue
            t_idx = _pick_ssopd_teacher(grp)
            for i, it in enumerate(grp):
                it["advantage"] = advs[i]
                it["is_teacher"] = (t_idx is not None and i == t_idx)
                active.append(it)
        if active:
            with torch.no_grad():
                for it in active:
                    seq = it["prompt_ids"] + it["comp_ids"]
                    lp_o, nt_o = model.seq_logprob_chunked([seq], [len(it["prompt_ids"])], pad_id, n_loops=K_r, lm_chunk=args.lm_head_chunk)
                    with model.disable_adapter():
                        lp_r, _ = model.seq_logprob_chunked([seq], [len(it["prompt_ids"])], pad_id, n_loops=K_r, lm_chunk=args.lm_head_chunk)
                    it["lp_old"], it["lp_ref"], it["n_tok"] = lp_o[0].detach(), lp_r[0].detach(), max(1, nt_o[0])
            model.train()
            opt.zero_grad(set_to_none=True)
            for idx_i, it in enumerate(active):
                seq = it["prompt_ids"] + it["comp_ids"]
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    lp_n, nt_n = model.seq_logprob_chunked([seq], [len(it["prompt_ids"])], pad_id, n_loops=K_r, lm_chunk=args.lm_head_chunk, grad_ckpt=True)
                    loss_i, _kl_v = _gspo_cispo_k3(lp_n[0], it["lp_old"], it["lp_ref"], it["n_tok"], it["advantage"], kl_beta=args.kl_beta)
                    if it["is_teacher"] and K_r > 1 and args.k1_distill_beta > 0.0:
                        lp_k1, nt_k1 = model.seq_logprob_chunked([seq], [len(it["prompt_ids"])], pad_id, n_loops=1, lm_chunk=args.lm_head_chunk, grad_ckpt=True)
                        loss_i = loss_i + float(args.k1_distill_beta) * (-lp_k1[0] / float(max(1, nt_k1[0])))
                    loss_i = loss_i + _s7_reg_dory(model, args.s7_reg_beta)
                    loss_scaled = loss_i / float(max(1, args.grad_accum))
                scaler.scale(loss_scaled).backward()
                if (idx_i + 1) % max(1, args.grad_accum) == 0 or (idx_i + 1) == len(active):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); model.bump_qat_step()
                    g_step += 1
        pass_rate = sum(1 for r in rollouts if r["r_verify"] >= 0.90) / max(1, len(rollouts))
        trunc_rate = sum(1 for r in rollouts if r.get("truncated")) / max(1, len(rollouts))
        m = {"round": r_idx, "K": K_r, "step": g_step, "active": len(active), "repaired": repaired, "pass_rate": round(pass_rate, 4), "trunc_rate": round(trunc_rate, 4)}
        history.append(m)
        print(f"[DORY2-ROUND {r_idx:02d}] {json.dumps(m)}", flush=True)
        model.save_lora(out_dir / f"round_{r_idx:02d}" / "dory2_lora_latest.pt", extra=m)
        model.save_lora(out_dir / "dory2_lora_latest.pt", extra=m)
    rec = {"stage": "rlvr", "rounds_done": len(history), "global_step": g_step, "history": history, "elapsed_s": round(time.time() - t0, 2)}
    (out_dir / "dory2_rlvr_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _run_export_stage(args: argparse.Namespace) -> dict:
    assert args.hf_dir and args.resume_lora and args.export_path, "--stage export requires --hf-dir, --resume-lora, --export-path"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_bin = Path(args.export_path)
    info = export_merged_feqdor2(args.hf_dir, Path(args.resume_lora), out_bin, device=dev)
    c_bin = Path(args.c_bin) if args.c_bin else compile_c_engine()
    tok = _load_dory_tok(args.hf_dir, json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8")))
    prompt = "Solve: What is the sum of the first 20 positive odd integers? Show your reasoning step by step."
    pids = [1] + tok.encode(prompt, add_special_tokens=False)
    runs = {}
    for k in (1, 2, 4):
        d = _run_c(c_bin, out_bin, pids, gen=48, loops=k, kv_mode="last_loop" if k == 4 else "per_loop", threads=os.cpu_count() or 4)
        d["decoded_text"] = tok.decode(d["gen_tokens"], skip_special_tokens=True)
        runs[f"k{k}"] = d
    rec = {"stage": "export", "model": str(out_bin), "export": info, "prompt": prompt, "runs": runs}
    rec_p = out_bin.parent / "dory2_theaicollective_receipt.json"
    rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)
    return rec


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
    m = Dory2ForCausalLM(cfg, sd, base_bits=8, compute_dtype=torch.float32, lora_r=8, lora_alpha=16).train()
    m.set_qat_ste(True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3)

    # Gate 1: Full-KB multi-K (K=1,2) + FEQ-QAT-STE + k3-KL + S^7 real bwd
    seqs = [[1, 7, 19, 42, 3, 11], [1, 5, 9, 13, 17, 21]]
    g1_losses = []
    for K_s in (1, 2):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), m.disable_adapter():
            r_lps, _ = m.seq_logprob_chunked(seqs, [1, 1], pad_id=0, n_loops=K_s, lm_chunk=4)
        lps, nts = m.seq_logprob_chunked(seqs, [1, 1], pad_id=0, n_loops=K_s, lm_chunk=4)
        loss = sum((-lp / max(1, nt)) + 0.02 * (torch.exp(((rlp - lp) / max(1, nt)).clamp(-5, 5)) - ((rlp - lp) / max(1, nt)) - 1.0) for lp, rlp, nt in zip(lps, r_lps, nts)) / 2.0 + _s7_reg_dory(m, 1e-4)
        loss.backward(); opt.step(); m.bump_qat_step()
        g1_losses.append(round(float(loss.item()), 4))
    _chk("Gate 1: Full-KB multi-K QAT+KL+S7 bwd", all(np.isfinite(x) for x in g1_losses), f"losses={g1_losses}")

    # Gate 2: RLVR GSPO + DAPO overlong + K=3->K=1 SSOPD distillation
    grp = [
        {"reward": 1.0, "r_verify": 1.0, "loop_hit": False, "script_leak": False, "char_len": 80, "truncated": False},
        {"reward": 0.0, "r_verify": 0.0, "loop_hit": False, "script_leak": False, "char_len": 500, "truncated": True},
    ]
    sh = shape_group_rewards(grp, conciseness_alpha=0.14, overlong_penalty=0.25)
    keep, advs = _filter_dyn_group(sh)
    t_idx = _pick_ssopd_teacher(grp)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        lo, nto = m.seq_logprob_chunked([seqs[0]], [2], pad_id=0, n_loops=3, lm_chunk=4)
        with m.disable_adapter():
            lr_, _ = m.seq_logprob_chunked([seqs[0]], [2], pad_id=0, n_loops=3, lm_chunk=4)
    ln, _ = m.seq_logprob_chunked([seqs[0]], [2], pad_id=0, n_loops=3, lm_chunk=4)
    lk1, nk1 = m.seq_logprob_chunked([seqs[0]], [2], pad_id=0, n_loops=1, lm_chunk=4)
    l_rl, kl_v = _gspo_cispo_k3(ln[0], lo[0], lr_[0], max(1, nto[0]), advs[0], kl_beta=0.02)
    (l_rl + 0.10 * (-lk1[0] / max(1, nk1[0]))).backward()
    opt.step()
    m.bump_qat_step()
    _chk("Gate 2: RLVR GSPO+DAPO+K3->K1 SSOPD", keep and t_idx == 0 and np.isfinite(kl_v), f"sh={sh} advs={[round(a,3) for a in advs]} kl={kl_v:.5f}")


    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "dory2_lora.pt"
        ob = Path(td) / "dory2_merged.bin"
        # Gate 3: Save & resume LoRA checkpoint exactness
        m.save_lora(lp, extra={"step": 2})
        m2 = Dory2ForCausalLM(cfg, sd, base_bits=8, compute_dtype=torch.float32, lora_r=8, lora_alpha=16).eval()
        ld = m2.load_lora(lp)
        m2.set_qat_ste(True)
        m.eval()
        id_t = torch.tensor([seqs[0]], dtype=torch.long)
        with torch.no_grad():
            e_res = float((m.forward_logits(id_t, n_loops=2, last_only=True) - m2.forward_logits(id_t, n_loops=2, last_only=True)).abs().max().item())
        _chk("Gate 3: LoRA save & resume parity", ld["loaded"] > 0 and e_res < 1e-5, f"loaded={ld['loaded']} err={e_res:.2e}")

        # Gate 4: Merged FEQDOR2 Q4_256 export
        info = export_merged_feqdor2(Path("."), lp, ob, device="cpu", state_dict_in=sd, cfg_in=cfg)
        _chk("Gate 4: Merged FEQDOR2 export", info["bytes"] > 100000 and ob.is_file(), f"bytes={info['bytes']}")

        # Gate 5: Live Pure-C11 execution on merged binary
        c_bin = compile_c_engine()
        rc = _run_c(c_bin, ob, seqs[0], gen=6, loops=3, kv_mode="last_loop", threads=2)
        _chk("Gate 5: Live Pure-C11 run", len(rc["gen_tokens"]) == 6 and rc["decode_tok_s"] > 0, f"tok/s={rc['decode_tok_s']} kv={rc['kv_mib']}MiB")

        # Gate 6: JSON receipt schema
        rec_p = Path(td) / "receipt.json"
        rec_p.write_text(json.dumps({"export": info, "c11": rc}, indent=2), encoding="utf-8")
        r_ok = json.loads(rec_p.read_text(encoding="utf-8"))["c11"]["loops"] == 3
        _chk("Gate 6: Receipt schema OK", r_ok, f"rss={rc['rss_mib']}MiB")

    print(f"DORY2_TRAIN_SELF_TEST: {'PASS (6/6)' if fails == 0 else f'FAIL ({fails})'}", flush=True)
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="FEQ-V3.5 Trainer for Dory2.0-4B-TheAiCollective.art")
    ap.add_argument("--stage", choices=("fullkb", "rlvr", "export"), default="fullkb")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--hf-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("./dory2_out"))
    ap.add_argument("--resume-lora", type=str, default="")
    ap.add_argument("--export-path", type=Path, default=None)
    ap.add_argument("--c-bin", type=Path, default=None)
    ap.add_argument("--canon-corpus-jsonl", default=None)
    ap.add_argument("--blood-repo-dir", default=None)
    ap.add_argument("--feq-repo-dir", default=str(REPO_ROOT))
    ap.add_argument("--roadmap-kb-db", default=None)
    ap.add_argument("--canon-kb-db", default=None)
    ap.add_argument("--max-roadmap-prompts", type=int, default=2500)
    ap.add_argument("--max-canon-prompts", type=int, default=99000)
    ap.add_argument("--use-external-datasets", action="store_true")
    ap.add_argument("--max-ext-code", type=int, default=3000)
    ap.add_argument("--max-ext-math", type=int, default=3000)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--lm-head-chunk", type=int, default=256)
    ap.add_argument("--k-schedule", default="1,2,4,2")
    ap.add_argument("--kl-every", type=int, default=2)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--s7-reg-beta", type=float, default=1e-4)
    ap.add_argument("--k1-distill-beta", type=float, default=0.10)
    ap.add_argument("--conciseness-alpha", type=float, default=0.14)
    ap.add_argument("--overlong-penalty", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--round-start", type=int, default=1)
    ap.add_argument("--round-end", type=int, default=6)
    ap.add_argument("--prompts-per-round", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--rollout-batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--rsi-passes", type=int, default=1)
    ap.add_argument("--total-target-steps", type=int, default=600)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--max-wall-min", type=float, default=540.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    random.seed(args.seed); torch.manual_seed(args.seed)
    if args.stage == "fullkb":
        _run_fullkb_stage(args)
    elif args.stage == "rlvr":
        _run_rlvr_stage(args)
    else:
        _run_export_stage(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
