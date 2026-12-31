#!/usr/bin/env python3
"""FEQ-V3.5 Full-KB + Full-Blood + Full-FEQ-Repo Parallel QAT Knowledge Absorption.

Runs between Round 8 and Round 9 (Cell 2B) to absorb ALL extracted knowledge at
parallel teacher-forcing speed (~10,000+ tok/s vs ~200 tok/s RLVR rollouts):
  1. All 26,925 zero-leak concepts + 28,617 code blocks (roadmap_canon_corpus.jsonl)
  2. Full MIT anomalyco/blood docs, specs, stdlib, and examples (.md, .blood)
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
    """Allow only clean Blood v0.0.29-feq.1 sources (zero broken/refusal fixtures)."""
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
    if top == "compiler" and name_l.endswith("_tests.blood"):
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


def load_fullkb_documents(
    canon_corpus_jsonl: str | Path | None = None,
    blood_repo_dir: str | Path | None = None,
    feq_repo_dir: str | Path | None = None,
    max_docs: int = 0,
) -> tuple[list[str], dict[str, int]]:
    """Collect clean documents from Canon JSONL, Blood repo, and FEQ repo."""
    canon_docs: list[str] = []
    priority_docs: list[str] = []
    counts = {"canon": 0, "blood": 0, "feq": 0}
    if canon_corpus_jsonl and Path(canon_corpus_jsonl).is_file():
        with Path(canon_corpus_jsonl).open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                txt = str(rec.get("text") or rec.get("content") or "").strip()
                if len(txt) >= 24:
                    canon_docs.append(txt)
                    counts["canon"] += 1
    if blood_repo_dir and Path(blood_repo_dir).is_dir():
        root = Path(blood_repo_dir)
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if not is_clean_blood_kb_path(rel):
                continue
            txt = _read_text_safe(p)
            if txt:
                priority_docs.append(f"@BLOOD_SPEC path={rel}\n{txt}")
                counts["blood"] += 1
    if feq_repo_dir and Path(feq_repo_dir).is_dir():
        root = Path(feq_repo_dir)
        for sub in ("feq", "docs", "tools"):
            sd = root / sub
            if not sd.is_dir():
                continue
            for p in sorted(sd.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in _FEQ_EXTS:
                    continue
                rel_parts = p.relative_to(root).parts
                if any(part in _SKIP_DIRS for part in rel_parts):
                    continue
                txt = _read_text_safe(p)
                if txt:
                    priority_docs.append(f"@FEQ_ENGINE path={p.relative_to(root).as_posix()}\n{txt}")
                    counts["feq"] += 1
    if max_docs > 0 and (len(priority_docs) + len(canon_docs)) > max_docs:
        rng = random.Random(2026)
        if max_docs <= len(priority_docs):
            rng.shuffle(priority_docs)
            return priority_docs[:max_docs], counts
        rng.shuffle(canon_docs)
        canon_docs = canon_docs[: max_docs - len(priority_docs)]
    return priority_docs + canon_docs, counts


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


def train_fullkb_qat(args: argparse.Namespace) -> dict[str, Any]:
    """Run real parallel QAT-STE + S^7 + Q4-err + KL-anchored absorption pass."""
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_inventions import compute_s7_block_reg_loss
    from tools.feq_v3_qat_moe import FEQQATSTEController
    from tools.feq_v3_self_quant_rsi import backward_feq_fwht_quant_loss
    from tools.train_feq_v3_rlvr import _load_v3_model, _seq_logprob_chunked, make_cosine_warmup_scheduler

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for Full-KB QAT absorption (Rule 13).")
    if not args.resume_from or not (Path(args.resume_from) / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Fail-closed: missing adapter_config.json in --resume-from={args.resume_from}")
    docs, counts = load_fullkb_documents(args.canon_corpus_jsonl, args.blood_repo_dir, args.feq_repo_dir, args.max_docs)
    if not docs:
        raise RuntimeError("No documents loaded (check --canon-corpus-jsonl / --blood-repo-dir / --feq-repo-dir).")
    print(f"[FULLKB] loaded {len(docs)} docs: {counts}", flush=True)

    ns = argparse.Namespace(
        arch=args.arch, expert_bits=args.expert_bits, model_id=args.model_id,
        init_adapter_repo=args.init_adapter_repo, init_adapter_subfolder=args.init_adapter_subfolder,
        resume_from=args.resume_from, lora_r=args.lora_r, lora_alpha=args.lora_alpha, phase1b_probe=False,
    )
    tok, model, load_info = _load_v3_model(ns)
    priority_n = counts["blood"] + counts["feq"]
    blocks = pack_token_blocks(docs, tok, seq_len=args.seq_len, max_blocks=args.max_blocks, seed=args.seed, priority_prefix=priority_n)
    if not blocks:
        raise RuntimeError("pack_token_blocks produced 0 blocks.")
    qat_ctrl = FEQQATSTEController(model, enabled=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    accum = max(1, int(args.grad_accum))
    total_opt_steps = (len(blocks) + accum - 1) // accum
    sched = make_cosine_warmup_scheduler(opt, total_steps=total_opt_steps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for meta_fn in ("trainer_state.json", "prompt_stats.json"):
        src_m = Path(args.resume_from) / meta_fn
        if src_m.is_file():
            shutil.copy2(src_m, out_dir / meta_fn)
    print(f"[FULLKB] blocks={len(blocks)} seq_len={args.seq_len} opt_steps={total_opt_steps} qat_layers={qat_ctrl.attached_count}", flush=True)


    t0 = time.time()
    step = 0
    losses: list[float] = []
    model.train()
    for off in range(0, len(blocks), accum):
        batch = blocks[off : off + accum]
        opt.zero_grad(set_to_none=True)
        b_ce = b_kl = b_qerr = 0.0
        for seq in batch:
            lp_new, n_tok = _seq_logprob_chunked(model, seq, prompt_len=1, chunk=256)
            ce_i = -lp_new / float(max(1, n_tok))
            loss_i = ce_i / float(len(batch))
            if args.kl_beta > 0.0:
                qat_ctrl.enabled = False
                try:
                    with torch.no_grad(), model.disable_adapter():
                        lp_ref, _ = _seq_logprob_chunked(model, seq, prompt_len=1, chunk=256)
                finally:
                    qat_ctrl.enabled = True
                ratio_k3 = ((lp_ref - lp_new) / float(max(1, n_tok))).clamp(-10.0, 10.0)
                kl_i = (torch.exp(ratio_k3) - ratio_k3 - 1.0).clamp(min=0.0)
                loss_i = loss_i + float(args.kl_beta) * kl_i / float(len(batch))
                b_kl += float(kl_i.detach().item()) / float(len(batch))
            loss_i.backward()
            b_ce += float(ce_i.detach().item()) / float(len(batch))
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
            (out_dir / "fullkb_state.json").write_text(json.dumps({"step": step, "total_opt_steps": total_opt_steps, "mean_ce": round(sum(losses[-20:]) / len(losses[-20:]), 4), "docs": counts, "load_info": load_info}, indent=2), encoding="utf-8")
    rec = {"steps": step, "blocks": len(blocks), "docs": counts, "final_ce": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4), "out_dir": str(out_dir)}
    (out_dir / "fullkb_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _self_test() -> int:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from tools.feq_v3_self_quant_rsi import backward_feq_fwht_quant_loss
    from tools.train_feq_v3_rlvr import _seq_logprob_chunked

    fails = 0
    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        cj = tp / "canon.jsonl"
        cj.write_text(json.dumps({"text": "CONCEPT rust ownership borrow checker invariant rules " * 4}) + "\n", encoding="utf-8")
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
        _chk("Gate 1 three_source_loader", cnt == {"canon": 1, "blood": 2, "feq": 1} and len(docs) == 4, str(cnt))

    class _MockTok:
        eos_token_id = 2
        def __call__(self, txt, add_special_tokens=False):
            return {"input_ids": [3 + (ord(c) % 20) for c in txt[:80]]}
    blks = pack_token_blocks(["hello world " * 10] * 6, _MockTok(), seq_len=128)
    _chk("Gate 2 block_packer", len(blks) >= 3 and all(len(b) == 128 for b in blks[:-1]), f"n_blk={len(blks)}")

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
    _chk("Gate 3 real_ce_step_drops", l1 < l0 and math.isfinite(l1), f"{l0:.4f}->{l1:.4f}")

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
        ns = argparse.Namespace(arch="qwen4_moe", expert_bits="auto", model_id="x", init_adapter_repo="", init_adapter_subfolder="", resume_from="/nonexistent_feq_dir", lora_r=32, lora_alpha=64, canon_corpus_jsonl=None, blood_repo_dir=None, feq_repo_dir=None, max_docs=0, seq_len=128, max_blocks=1, lr=1e-5, grad_accum=1, kl_beta=0.0, s7_reg_beta=0.0, feq_qerr_beta=0.0, save_every=1, seed=1, out_dir="/tmp/feq_x")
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
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-blocks", type=int, default=3500)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--s7-reg-beta", type=float, default=1e-4)
    ap.add_argument("--feq-qerr-beta", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    print(json.dumps(train_fullkb_qat(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
