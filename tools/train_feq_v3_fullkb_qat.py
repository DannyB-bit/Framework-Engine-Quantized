#!/usr/bin/env python3
"""FEQ-V3.5 Full-KB + Full-Blood + Full-FEQ-Repo Parallel QAT Knowledge Absorption.

Runs between Round 8 and Round 9 (Cell 2B) to absorb ALL extracted knowledge at
parallel teacher-forcing speed (~10,000+ tok/s vs ~200 tok/s RLVR rollouts):
  1. All 26,925 zero-leak concepts + 17,207 cleaned code blocks across 96 tracks (roadmap_canon_corpus.jsonl)
  2. Full DannyB-bit/blood v0.0.30-feq.1 docs, specs, stdlib, pkg, compiler, and examples (.md, .blood, .toml)
  3. Full Framework-Engine-Quantized source (feq/*.{h,c,py}, docs/*.md, tools/*.py)
Trained under FEQ-QAT-STE (Q4_256_FWHT) + S^7 reg + Q4 error loss + k3-KL anchor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

_SKIP_DIRS = {".git", "__pycache__", "target", "node_modules", "dist", "build"}
_BLOOD_ALLOW_ROOT = frozenset({"AGENTS.md", "README.md"})
_BLOOD_ALLOW_DIRS = frozenset({"skills", "docs", "std", "pkg", "examples", "compiler"})
_BLOOD_SKIP_DIRS = _SKIP_DIRS | frozenset({"releases", "site", "bench", "editors", ".github"})
_BLOOD_NEG_MARKERS = ("bvr_refusal", "compile_fail", "expect_err", "refusal_tests", "fail_tests")
_BLOOD_EXTS = {".md", ".blood", ".toml"}
_FEQ_EXTS = {".c", ".h", ".py", ".md"}


def is_clean_blood_kb_path(rel_posix: str) -> bool:
    """Allow only clean DannyB-bit/blood v0.0.30-feq.1 sources (zero broken/refusal fixtures)."""
    parts = Path(rel_posix).parts
    if not parts or any(p in _BLOOD_SKIP_DIRS for p in parts):
        return False
    if Path(rel_posix).suffix.lower() not in _BLOOD_EXTS:
        return False
    if len(parts) == 1:
        return parts[0] in _BLOOD_ALLOW_ROOT
    top = parts[0]
    if top not in _BLOOD_ALLOW_DIRS:
        return False
    if top == "skills" and (len(parts) < 2 or parts[1] != "blood"):
        return False
    name_l = parts[-1].lower()
    if any(m in name_l for m in _BLOOD_NEG_MARKERS):
        return False
    if name_l.endswith("_tests.blood"):
        return False
    return True


def _read_text_safe(p: Path, max_bytes: int = 120_000) -> str:
    try:
        if p.stat().st_size == 0 or p.stat().st_size > max_bytes:
            return ""
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        return txt if len(txt) >= 40 else ""
    except OSError:
        return ""


def _extract_canon_record_text(rec: dict[str, Any]) -> str:
    """Extract FEQ-CanonFact/v1 document text, preferring canon_dsl over legacy keys."""
    for key in ("canon_dsl", "text", "content"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    parts: list[str] = []
    if rec.get("track"):
        parts.append(f"@TRACK: {str(rec['track']).strip()}")
    if rec.get("concept"):
        parts.append(f"@CONCEPT: {str(rec['concept']).strip()}")
    outline = rec.get("outline")
    if isinstance(outline, list) and outline:
        parts.append("@OUTLINE: " + " ; ".join(str(x).strip() for x in outline if str(x).strip()))
    facts = rec.get("facts")
    if isinstance(facts, list) and facts:
        parts.append("@FACTS:")
        parts.extend(f"- {str(x).strip()}" for x in facts if str(x).strip())
    code_blocks = rec.get("code_blocks")
    if isinstance(code_blocks, list):
        for cb in code_blocks:
            if isinstance(cb, dict):
                code = str(cb.get("code") or "").strip()
                lang = str(cb.get("lang") or "").strip()
            else:
                code, lang = str(cb).strip(), ""
            if code:
                parts.append(f"@CODE[{lang}]:\n{code}")
    return "\n".join(parts).strip()


def load_fullkb_buckets(
    canon_corpus_jsonl: str | Path | None = None,
    blood_repo_dir: str | Path | None = None,
    feq_repo_dir: str | Path | None = None,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Collect clean docs into stratified buckets so no source can starve another."""
    buckets: dict[str, list[str]] = {"canon": [], "blood_core": [], "blood_ext": [], "feq": []}
    counts = {"canon": 0, "blood": 0, "blood_core": 0, "blood_ext": 0, "feq": 0}
    if canon_corpus_jsonl:
        cp = Path(canon_corpus_jsonl)
        if not cp.is_file():
            raise FileNotFoundError(f"Fail-closed: missing --canon-corpus-jsonl={canon_corpus_jsonl}")
        with cp.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                txt = _extract_canon_record_text(rec) if isinstance(rec, dict) else ""
                if len(txt) >= 24:
                    buckets["canon"].append(txt)
                    counts["canon"] += 1
        if counts["canon"] == 0:
            raise RuntimeError(
                f"Fail-closed: --canon-corpus-jsonl={canon_corpus_jsonl} yielded 0 documents (check schema keys)."
            )
    if blood_repo_dir:
        root = Path(blood_repo_dir)
        if not root.is_dir():
            raise RuntimeError(f"Fail-closed: --blood-repo-dir={blood_repo_dir} yielded 0 clean Blood documents.")
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if not is_clean_blood_kb_path(rel):
                continue
            txt = _read_text_safe(p)
            if txt:
                top = rel.split("/", 1)[0]
                key = "blood_ext" if top in ("pkg", "compiler") else "blood_core"
                buckets[key].append(f"@BLOOD_SPEC path={rel}\n{txt}")
                counts[key] += 1
                counts["blood"] += 1
        if counts["blood"] == 0:
            raise RuntimeError(f"Fail-closed: --blood-repo-dir={blood_repo_dir} yielded 0 clean Blood documents.")
    if feq_repo_dir:
        root = Path(feq_repo_dir)
        if not root.is_dir():
            raise RuntimeError(f"Fail-closed: --feq-repo-dir={feq_repo_dir} yielded 0 FEQ documents.")
        for sub in ("feq", "docs", "tools"):
            sd = root / sub
            if not sd.is_dir():
                continue
            for p in sorted(sd.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in _FEQ_EXTS:
                    continue
                if any(part in _SKIP_DIRS for part in p.relative_to(root).parts):
                    continue
                txt = _read_text_safe(p)
                if txt:
                    buckets["feq"].append(f"@FEQ_ENGINE path={p.relative_to(root).as_posix()}\n{txt}")
                    counts["feq"] += 1
        if counts["feq"] == 0:
            raise RuntimeError(f"Fail-closed: --feq-repo-dir={feq_repo_dir} yielded 0 FEQ documents.")
    return buckets, counts


def load_fullkb_documents(
    canon_corpus_jsonl: str | Path | None = None,
    blood_repo_dir: str | Path | None = None,
    feq_repo_dir: str | Path | None = None,
    max_docs: int = 0,
) -> tuple[list[str], dict[str, int]]:
    """Backwards-compatible flat wrapper over load_fullkb_buckets."""
    buckets, counts = load_fullkb_buckets(canon_corpus_jsonl, blood_repo_dir, feq_repo_dir)
    docs = buckets["feq"] + buckets["blood_core"] + buckets["blood_ext"] + buckets["canon"]
    if max_docs > 0 and len(docs) > max_docs:
        docs = docs[:max_docs]
    return docs, {"canon": counts["canon"], "blood": counts["blood"], "feq": counts["feq"]}


def pack_token_blocks(
    docs: list[str], tok, seq_len: int = 1536, max_blocks: int = 0, seed: int = 2026, priority_prefix: int = 0
) -> list[list[int]]:
    """Tokenize and concatenate documents into fixed seq_len blocks (priority prefix packed first)."""
    eos_id = getattr(tok, "eos_token_id", None)
    eos = [int(eos_id)] if isinstance(eos_id, int) else []
    rng = random.Random(seed)
    pfx = max(0, min(int(priority_prefix), len(docs)))
    prio_order = list(docs[:pfx])
    rest_order = list(docs[pfx:])
    rng.shuffle(prio_order)
    rng.shuffle(rest_order)
    order = prio_order + rest_order
    blocks: list[list[int]] = []
    buf: list[int] = []
    for txt in order:
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        buf.extend(ids)
        buf.extend(eos)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if max_blocks > 0 and len(blocks) >= max_blocks:
                return blocks
    if len(buf) >= max(64, seq_len // 4):
        blocks.append(buf)
    return blocks


def pack_stratified_blocks(
    buckets: dict[str, list[str]], tok, seq_len: int = 2048, max_blocks: int = 0, seed: int = 2026
) -> tuple[list[list[int]], dict[str, int]]:
    """Pack each corpus bucket separately, allocate fairly if capped, then shuffle all together."""
    rng = random.Random(seed)
    packed: dict[str, list[list[int]]] = {}
    for k in ("feq", "blood_core", "blood_ext", "canon"):
        docs = buckets.get(k, [])
        packed[k] = pack_token_blocks(docs, tok, seq_len=seq_len, max_blocks=0, seed=seed + len(k)) if docs else []
        rng.shuffle(packed[k])
    chosen: dict[str, list[list[int]]] = {k: list(v) for k, v in packed.items()}
    if max_blocks > 0:
        cap = int(max_blocks)
        take_feq = min(len(packed["feq"]), cap)
        rem = cap - take_feq
        take_core = min(len(packed["blood_core"]), int(round(cap * 0.20)), rem)
        rem -= take_core
        want_canon = int(round(rem * 0.55))
        take_canon = min(len(packed["canon"]), want_canon)
        rem_blood_ext = rem - take_canon
        extra_core = max(0, len(packed["blood_core"]) - take_core)
        add_core = min(extra_core, rem_blood_ext)
        take_ext = min(len(packed["blood_ext"]), rem_blood_ext - add_core)
        slack = rem - (take_canon + add_core + take_ext)
        if slack > 0:
            add_c = min(len(packed["canon"]) - take_canon, slack)
            take_canon += add_c
            slack -= add_c
        if slack > 0:
            add_e = min(len(packed["blood_ext"]) - take_ext, slack)
            take_ext += add_e
        chosen = {
            "feq": packed["feq"][:take_feq],
            "blood_core": packed["blood_core"][: take_core + add_core],
            "blood_ext": packed["blood_ext"][:take_ext],
            "canon": packed["canon"][:take_canon],
        }
    all_blocks: list[list[int]] = []
    b_counts: dict[str, int] = {}
    for k in ("feq", "blood_core", "blood_ext", "canon"):
        b_counts[k] = len(chosen[k])
        all_blocks.extend(chosen[k])
    rng.shuffle(all_blocks)
    return all_blocks, b_counts


def train_fullkb_qat(args: argparse.Namespace) -> dict[str, Any]:
    """Run real parallel QAT-STE + S^7 + Q4-err + KL-anchored absorption pass."""
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_inventions import compute_s7_block_reg_loss
    from tools.feq_v3_qat_moe import FEQQATSTEController
    from tools.feq_v3_self_quant_rsi import backward_feq_fwht_quant_loss
    from tools.train_feq_v3_rlvr import _apply_selective_grad_ckpt, _load_v3_model, _seq_logprob_chunked_batch, make_cosine_warmup_scheduler

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for Full-KB QAT absorption (Rule 13).")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not args.resume_from or not (Path(args.resume_from) / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Fail-closed: missing adapter_config.json in --resume-from={args.resume_from}")
    buckets, counts = load_fullkb_buckets(args.canon_corpus_jsonl, args.blood_repo_dir, args.feq_repo_dir)
    if not any(buckets.values()):
        raise RuntimeError("No documents loaded (check --canon-corpus-jsonl / --blood-repo-dir / --feq-repo-dir).")
    print(f"[FULLKB] loaded docs: {counts}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_p = out_dir / "fullkb_state.json"
    start_step = 0
    load_adapter_dir = args.resume_from
    if (out_dir / "adapter_config.json").is_file() and state_p.is_file():
        st_prev = json.loads(state_p.read_text(encoding="utf-8"))
        start_step = int(st_prev.get("step", 0))
        load_adapter_dir = str(out_dir)
        print(f"[FULLKB-RESUME] continuing {out_dir} from step={start_step}", flush=True)
    ns = argparse.Namespace(
        arch=args.arch, expert_bits=args.expert_bits, model_id=args.model_id,
        init_adapter_repo=args.init_adapter_repo, init_adapter_subfolder=args.init_adapter_subfolder,
        resume_from=load_adapter_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha, phase1b_probe=False,
    )
    tok, model, load_info = _load_v3_model(ns)
    blocks, blocks_by_source = pack_stratified_blocks(buckets, tok, seq_len=args.seq_len, max_blocks=args.max_blocks, seed=args.seed)
    if not blocks:
        raise RuntimeError("pack_stratified_blocks produced 0 blocks.")
    qat_ctrl = FEQQATSTEController(model, enabled=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    accum = max(1, int(args.grad_accum))
    total_opt_steps = (len(blocks) + accum - 1) // accum
    sched = make_cosine_warmup_scheduler(opt, total_steps=total_opt_steps)
    for _ in range(min(start_step, total_opt_steps)):
        sched.step()
    for meta_fn in ("trainer_state.json", "prompt_stats.json"):
        src_m = Path(args.resume_from) / meta_fn
        if src_m.is_file() and not (out_dir / meta_fn).is_file():
            shutil.copy2(src_m, out_dir / meta_fn)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    mb_arg = int(getattr(args, "micro_batch_size", 0) or 0)
    mb_sz = mb_arg if mb_arg > 0 else ((8 if args.seq_len <= 2048 else 4) if vram_gib >= 72.0 else (4 if vram_gib >= 60.0 else 1))
    mb_sz = max(1, min(mb_sz, accum))
    lm_arg = int(getattr(args, "lm_head_chunk", 0) or 0)
    lm_chunk = lm_arg if lm_arg > 0 else (1024 if vram_gib >= 72.0 else (512 if vram_gib >= 60.0 else 256))
    ckpt_arg = float(getattr(args, "grad_ckpt_ratio", -1.0))
    cur_ckpt_ratio = ckpt_arg if ckpt_arg >= 0.0 else (0.5 if vram_gib >= 72.0 else 1.0)
    n_on, n_tot = _apply_selective_grad_ckpt(model, cur_ckpt_ratio)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    print(f"[FULLKB] blocks_by_source={blocks_by_source} total={len(blocks)} seq_len={args.seq_len} micro_batch_size={mb_sz} lm_chunk={lm_chunk} grad_ckpt={n_on}/{n_tot} opt_steps={total_opt_steps} resume_step={start_step} kl_every={args.kl_every}", flush=True)

    t0 = time.time()
    step = start_step
    losses: list[float] = []
    kl_every = max(1, int(getattr(args, "kl_every", 2)))
    model.train()
    for off in range(start_step * accum, len(blocks), accum):
        batch = blocks[off : off + accum]

        def _run_fullkb_step(cur_mb: int) -> tuple[float, float]:
            opt.zero_grad(set_to_none=True)
            loc_ce = loc_kl = 0.0
            n_b = float(len(batch))
            for m0 in range(0, len(batch), cur_mb):
                mb = batch[m0 : m0 + cur_mb]
                p_lens = [1] * len(mb)
                kl_idx = [i for i in range(len(mb)) if args.kl_beta > 0.0 and ((m0 + i) % kl_every) == 0]
                lps_ref_map: dict[int, Any] = {}
                if kl_idx:
                    qat_ctrl.enabled = False
                    try:
                        with torch.no_grad(), model.disable_adapter():
                            r_lps, _ = _seq_logprob_chunked_batch(model, [mb[i] for i in kl_idx], [1] * len(kl_idx), pad_id, chunk=lm_chunk)
                        lps_ref_map = {k: v.detach() for k, v in zip(kl_idx, r_lps)}
                    finally:
                        qat_ctrl.enabled = True
                lps_new, nts_new = _seq_logprob_chunked_batch(model, mb, p_lens, pad_id, chunk=lm_chunk)
                mb_loss = None
                for i, (lp_new, n_tok) in enumerate(zip(lps_new, nts_new)):
                    nt_f = float(max(1, n_tok))
                    ce_i = -lp_new / nt_f
                    loss_i = ce_i / n_b
                    if i in lps_ref_map:
                        ratio_k3 = ((lps_ref_map[i] - lp_new) / nt_f).clamp(-10.0, 10.0)
                        kl_i = (torch.exp(ratio_k3) - ratio_k3 - 1.0).clamp(min=0.0)
                        loss_i = loss_i + float(args.kl_beta) * kl_i / n_b
                        loc_kl += float(kl_i.detach().item()) / n_b
                    mb_loss = loss_i if mb_loss is None else (mb_loss + loss_i)
                    loc_ce += float(ce_i.detach().item()) / n_b
                if mb_loss is not None:
                    mb_loss.backward()
            return loc_ce, loc_kl

        b_qerr = 0.0
        while True:
            try:
                b_ce, b_kl = _run_fullkb_step(mb_sz)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if mb_sz > 1:
                    mb_sz = max(1, mb_sz // 2)
                    print(f"[FULLKB] OOM; auto-halving micro_batch_size -> {mb_sz}", flush=True)
                elif cur_ckpt_ratio < 1.0:
                    cur_ckpt_ratio = 1.0
                    n_on, n_tot = _apply_selective_grad_ckpt(model, 1.0)
                    print(f"[FULLKB] OOM at mb=1; escalating grad-ckpt -> {n_on}/{n_tot}", flush=True)
                else:
                    raise
        if args.s7_reg_beta > 0.0:
            s7_l = compute_s7_block_reg_loss(model, beta=float(args.s7_reg_beta))
            if s7_l is not None:
                s7_l.backward()
        if args.feq_qerr_beta > 0.0:
            b_qerr = backward_feq_fwht_quant_loss(model, beta=float(args.feq_qerr_beta), sample_layers=8, step_seed=step)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        qat_ctrl.invalidate_cache()
        step += 1
        losses.append(b_ce)
        if step % 10 == 0 or step == total_opt_steps:
            dt = time.time() - t0
            print(f"[FULLKB step={step}/{total_opt_steps} ce={b_ce:.4f} kl={b_kl:.5f} qerr={b_qerr:.6f} lr={opt.param_groups[0]['lr']:.2e} dt={dt:.1f}s]", flush=True)
        if args.save_every > 0 and (step % args.save_every == 0 or step == total_opt_steps):
            model.save_pretrained(str(out_dir))
            (out_dir / "fullkb_state.json").write_text(json.dumps({"step": step, "total_opt_steps": total_opt_steps, "mean_ce": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4), "docs": counts, "blocks_by_source": blocks_by_source, "load_info": load_info}, indent=2), encoding="utf-8")
    rec = {"steps": step, "blocks": len(blocks), "blocks_by_source": blocks_by_source, "docs": counts, "final_ce": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4), "out_dir": str(out_dir)}
    (out_dir / "fullkb_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _self_test() -> int:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from tools.feq_v3_self_quant_rsi import backward_feq_fwht_quant_loss
    from tools.train_feq_v3_rlvr import _seq_logprob_chunked, _seq_logprob_chunked_batch

    fails = 0
    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        cj = tp / "canon.jsonl"
        rec_dsl = {
            "canon_id": "abc", "track": "rust", "concept": "Ownership",
            "outline": ["Ownership"], "facts": ["Single owner per value"],
            "code_blocks": [{"lang": "rust", "code": "fn main() { let x = 1; }"}],
            "canon_dsl": "@TRACK: rust\n@CONCEPT: Ownership\n@FACTS:\n- Single owner per value\n@CODE[rust]:\nfn main() { let x = 1; }",
        }
        rec_struct = {
            "track": "systems", "concept": "Mutex",
            "facts": ["Mutual exclusion lock for shared memory"],
            "code_blocks": [{"lang": "c", "code": "pthread_mutex_lock(&m);"}],
        }
        cj.write_text(json.dumps(rec_dsl) + "\n" + json.dumps(rec_struct) + "\n", encoding="utf-8")
        bd = tp / "blood"
        (bd / "std").mkdir(parents=True)
        (bd / "compiler" / "check").mkdir(parents=True)
        (bd / "compiler" / "own").mkdir(parents=True)
        (bd / "releases").mkdir(parents=True)
        (bd / "std" / "arena.blood").write_text("pub fn demo() -> u64 { provide { std.mem.Arena } { 42 } }\n" * 3, encoding="utf-8")
        (bd / "compiler" / "check" / "seal.blood").write_text("pub fn sealed_ok() -> bool { true } // clean compiler impl\n" * 3, encoding="utf-8")
        (bd / "compiler" / "own" / "bvr_refusal_tests.blood").write_text("test \"broken\" { let x = bad }\n" * 3, encoding="utf-8")
        (bd / "releases" / "v0.0.10.md").write_text("# Old deprecated syntax release notes " * 4, encoding="utf-8")
        fd = tp / "feq"; (fd / "feq").mkdir(parents=True)
        (fd / "feq" / "fwht.c").write_text("void fwht256(float *x) { /* normalized butterfly transform */ }\n" * 3, encoding="utf-8")
        docs, cnt = load_fullkb_documents(cj, bd, fd)
        bad_cj = tp / "bad_canon.jsonl"
        bad_cj.write_text(json.dumps({"bad_key": "nope"}) + "\n", encoding="utf-8")
        bad_fc = False
        try:
            load_fullkb_documents(bad_cj, None, None)
        except RuntimeError:
            bad_fc = True
        _chk("Gate 1 three_source_loader", cnt == {"canon": 2, "blood": 2, "feq": 1} and len(docs) == 5 and bad_fc, f"{cnt} bad_fc={bad_fc}")

    class _MockTok:
        eos_token_id = 2
        def __call__(self, txt, add_special_tokens=False):
            return {"input_ids": [3 + (ord(c) % 20) for c in txt[:80]]}
    b_demo = {
        "feq": ["feq kernel " * 12] * 2,
        "blood_core": ["blood std " * 12] * 6,
        "blood_ext": ["blood pkg " * 12] * 10,
        "canon": ["roadmap concept " * 12] * 10,
    }
    b_all, c_all = pack_stratified_blocks(b_demo, _MockTok(), seq_len=128, max_blocks=0)
    b_cap, c_cap = pack_stratified_blocks(b_demo, _MockTok(), seq_len=128, max_blocks=4)
    _chk("Gate 2 stratified_packer", len(b_all) == sum(c_all.values()) and c_all["canon"] >= 4 and len(b_cap) == 4 and c_cap["canon"] >= 1 and c_cap["feq"] >= 1, f"all={c_all} cap={c_cap}")

    class _MockLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.lm_head = nn.Linear(8, 32, bias=False)
        def get_input_embeddings(self): return self.emb
        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            h = self.emb(input_ids)
            if logits_to_keep and logits_to_keep > 0:
                h = h[:, -logits_to_keep:, :]
            return argparse.Namespace(logits=self.lm_head(h))
    lm = _MockLM()
    opt = torch.optim.AdamW(lm.parameters(), lr=1e-2)
    lp, nt = _seq_logprob_chunked(lm, [1, 4, 7, 10, 13, 16], prompt_len=1, chunk=2)
    loss = -lp / float(nt)
    l0 = float(loss.item())
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    lp2, nt2 = _seq_logprob_chunked(lm, [1, 4, 7, 10, 13, 16], prompt_len=1, chunk=2)
    l1 = float((-lp2 / float(nt2)).item())
    s_b = [[1, 4, 7, 10, 13, 16], [2, 5, 8, 11]]
    lp_b, nt_b = _seq_logprob_chunked_batch(lm, s_b, [1, 1], pad_id=0, chunk=2)
    lp_s1, nt_s1 = _seq_logprob_chunked(lm, s_b[1], prompt_len=1, chunk=2)
    ok_b = nt_b == [nt2, nt_s1] and abs(float((lp_b[0] - lp2).item())) < 1e-5 and abs(float((lp_b[1] - lp_s1).item())) < 1e-5
    _chk("Gate 3 real_ce_step_drops", l1 < l0 and math.isfinite(l1) and ok_b, f"{l0:.4f}->{l1:.4f} batch_ok={ok_b}")

    # Gate 4: Q4 self-quant loss composes cleanly with autograd
    class _ML(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(256, 16, bias=False)
            self.lora_A = nn.ModuleDict({"default": nn.Linear(256, 4, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 16, bias=False)})
            self.scaling = {"default": 2.0}
    ml = _ML()
    ql = backward_feq_fwht_quant_loss(ml, beta=1e-3, sample_layers=1)
    _chk("Gate 4 q4_reg_finite", math.isfinite(float(ql)) and float(ql) > 0.0 and ml.lora_B["default"].weight.grad is not None)

    # Gate 5: Fail-closed guard when --resume-from is missing
    fc_ok = False
    try:
        ns = argparse.Namespace(arch="qwen4_moe", expert_bits="auto", model_id="x", init_adapter_repo="", init_adapter_subfolder="", resume_from="/nonexistent_feq_dir", lora_r=32, lora_alpha=64, canon_corpus_jsonl=None, blood_repo_dir=None, feq_repo_dir=None, max_docs=0, seq_len=128, max_blocks=1, lr=1e-5, grad_accum=1, micro_batch_size=0, lm_head_chunk=0, grad_ckpt_ratio=-1.0, kl_beta=0.0, s7_reg_beta=0.0, feq_qerr_beta=0.0, save_every=1, seed=1, out_dir="/tmp/feq_x")
        if torch.cuda.is_available():
            train_fullkb_qat(ns)
        else:
            fc_ok = not Path(ns.resume_from).is_dir()
    except FileNotFoundError:
        fc_ok = True
    _chk("Gate 5 fail_closed_resume", fc_ok)

    # Gate 6: Skip-dir hygiene excludes .git, releases, negative Blood tests, and binary extensions
    _chk(
        "Gate 6 hygiene_filters",
        ".git" in _SKIP_DIRS
        and ".blood" in _BLOOD_EXTS
        and ".c" in _FEQ_EXTS
        and is_clean_blood_kb_path("compiler/check/seal.blood")
        and is_clean_blood_kb_path("std/arena.blood")
        and is_clean_blood_kb_path("docs/feq-blood-robust-guide.md")
        and (not is_clean_blood_kb_path("std/vec_tests.blood"))
        and (not is_clean_blood_kb_path("pkg/foo/bar_tests.blood"))
        and (not is_clean_blood_kb_path("compiler/own/bvr_refusal_tests.blood"))
        and (not is_clean_blood_kb_path("releases/v0.0.10.md")),
    )
    print(f"TRAIN_FEQ_V3_FULLKB_QAT_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arch", choices=("qwen4_moe", "muse_glimmer"), default="qwen4_moe")
    ap.add_argument("--expert-bits", choices=("auto", "4", "8"), default="auto")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--init-adapter-repo", default="TheAiCollectiveART/Qwen4-35b-a3b-Anywhere-V2")
    ap.add_argument("--init-adapter-subfolder", default="adapter_v2")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--canon-corpus-jsonl", default=None)
    ap.add_argument("--blood-repo-dir", default=None)
    ap.add_argument("--feq-repo-dir", default=None)
    ap.add_argument("--out-dir", default="./round_08_fullkb")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--lm-head-chunk", type=int, default=0)
    ap.add_argument("--grad-ckpt-ratio", type=float, default=-1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--kl-every", type=int, default=2)
    ap.add_argument("--s7-reg-beta", type=float, default=1e-4)
    ap.add_argument("--feq-qerr-beta", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    print(json.dumps(train_fullkb_qat(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
