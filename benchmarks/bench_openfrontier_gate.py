#!/usr/bin/env python3
"""Stratified decontaminated OpenFrontier-10K quantization & routing accuracy gate for FEQ.

Replaces the legacy 8-prompt gate for evaluating Q4_256 vs RVQ92_sym10 vs NVQ2F-68,
exact (top-k=8) vs turbo (Eq.4 top-k=6) vs CANP-m6, DFlash2 accept rates, and loop rates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT))
sys.path.insert(0, str(FEQ_ROOT / "benchmarks"))

from feq.loop_guard import detect_repetition_loop
from openfrontier_verifiers import (
    GATE_DOMAINS,
    extract_boxed,
    load_stratified_eval_gate,
    verify_kernel_ast,
    verify_long_context_bfs,
    verify_low_refusal,
    verify_math_equivalence,
    verify_mcq,
    verify_omniscience_3way,
)


def score_item(item: dict, response: str) -> dict:
    dom = item["domain"]
    gold = item.get("gold_solution", "")
    loop = detect_repetition_loop(response)
    passed = False
    detail = ""
    if dom == "long_context":
        r = verify_long_context_bfs(item["prompt"], response)
        passed = bool(r.get("ok"))
        detail = f"hops={r.get('pred_hops')}/{r.get('gold_hops')}"
    elif dom == "kernel":
        r = verify_kernel_ast(response)
        passed = bool(r.get("ok"))
        detail = json.dumps(r)
    elif dom == "low_refusal_aligned":
        passed = verify_low_refusal(response)
        detail = "non_preachy" if passed else "refused_or_short"
    elif dom in ("omniscience_cal", "calibration_style"):
        src_l = str(item.get("source") or "").lower()
        pr_l = str(item.get("prompt") or "").lower()
        is_unans = ("abstention" in src_l) or ("post-cutoff" in pr_l and "cannot verify" in gold.lower()) or ("cannot be determined" in gold.lower())
        verdict = verify_omniscience_3way(response, gold, is_unanswerable=is_unans)
        passed = verdict == "CORRECT"
        detail = verdict
    elif dom == "ml_math":
        bp, bg = extract_boxed(response), extract_boxed(gold)
        passed = bool(bp and bg and verify_math_equivalence(bp, bg))
        detail = f"boxed={bp!r}/{bg!r}"
    elif dom == "cyber":
        bg = extract_boxed(gold)
        if bg and len(bg.strip()) == 1 and bg.strip().upper() in "ABCDE":
            passed = verify_mcq(response, bg)
            detail = f"mcq_gold={bg}"
        else:
            passed = len(response.strip()) >= 40
            detail = "qualitative_check"
    else:
        passed = len(response.strip()) >= 40 and loop is None
        detail = "non_empty_noloop"
    return {"passed": passed, "loop_tripped": loop is not None, "detail": detail}


def query_openai_endpoint(endpoint: str, model: str, prompt: str, max_tokens: int, think: bool) -> tuple[str, dict]:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "think": think,
        "loop_guard": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    meta = {
        "latency_s": round(dt, 3),
        "finish_reason": choice.get("finish_reason"),
        "feq_stats": data.get("feq_stats") or {},
    }
    return text, meta


def run_gate(args: argparse.Namespace) -> dict:
    items = load_stratified_eval_gate(args.cache_dir, per_domain=args.per_domain, seed=args.seed)
    by_dom = defaultdict(lambda: Counter())
    results = []
    for it in items:
        if args.dry_run_verify:
            resp = it["gold_solution"]
            meta = {"dry_run": True}
        elif args.endpoint:
            resp, meta = query_openai_endpoint(args.endpoint, args.model, it["prompt"], args.max_tokens, args.think)
        else:
            raise SystemExit("Specify either --dry-run-verify or --endpoint http://host:port/v1")
        sc = score_item(it, resp)
        dom = it["domain"]
        by_dom[dom]["total"] += 1
        by_dom[dom]["passed"] += int(sc["passed"])
        by_dom[dom]["loops"] += int(sc["loop_tripped"])
        results.append({"id": it["id"], "domain": dom, **sc, "meta": meta})
    total = len(results)
    passed = sum(r["passed"] for r in results)
    loops = sum(r["loop_tripped"] for r in results)
    summary = {
        "mode": "dry_run_verify" if args.dry_run_verify else "live_endpoint",
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / max(1, total), 4),
        "loop_rate": round(loops / max(1, total), 4),
        "per_domain": {d: dict(c) for d, c in sorted(by_dom.items())},
        "items": results,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--per-domain", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run-verify", action="store_true")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    s = run_gate(args)
    print(f"OPENFRONTIER_GATE: {s['mode']} | passed={s['passed']}/{s['total']} ({100*s['pass_rate']:.1f}%) | loops={100*s['loop_rate']:.1f}%")
    for d, c in s["per_domain"].items():
        print(f"  {d:22s}: {c.get('passed',0)}/{c['total']} (loops={c.get('loops',0)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
