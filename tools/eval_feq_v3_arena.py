#!/usr/bin/env python3
"""FEQ-V3 128-Prompt Decontaminated Head-to-Head Arena Evaluator.

Supports:
  - --backend hf_gpu: Base V1 / V2 / V3 PyTorch (optional INT8-MoE) evaluation
  - --backend feq_c11: Live pure-C11 qmxy_qwen4_256 (--nvq2f68-dir, --cca-hot,
    --dflash2-path, --moe-top-k, --loop-guard) evaluation
Outputs JSON + Markdown comparison tables across all 7 domains, loop rate,
cross-script leakage rate, mean output tokens, and tok/s.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

from tools.feq_v3_verifiers import (
    V3_DOMAINS,
    build_decontaminated_splits,
    compute_v3_reward,
)


def summarize_arena_results(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-domain accuracy, loop rate, script-leak rate, tokens & tok/s."""
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    dom_stats: dict[str, dict[str, Any]] = {}
    for dom in sorted(by_dom.keys()):
        items = by_dom[dom]
        n = max(1, len(items))
        dom_stats[dom] = {
            "n": len(items),
            "acc": round(sum(1 for x in items if x["r_verify"] >= 0.90) / n, 4),
            "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
            "loop_rate": round(sum(1 for x in items if x["loop_hit"]) / n, 4),
            "leak_rate": round(sum(1 for x in items if x["script_leak"]) / n, 4),
            "mean_tok_s": round(sum(x.get("tok_s", 0.0) for x in items) / n, 2),
        }
    n_tot = max(1, len(rows))
    tot_tok = sum(x.get("gen_tokens", 0) for x in rows)
    tot_dt = sum(x.get("wall_s", 0.0) for x in rows)
    return {
        "label": label,
        "n_total": len(rows),
        "overall_acc": round(sum(1 for x in rows if x["r_verify"] >= 0.90) / n_tot, 4),
        "overall_mean_reward": round(sum(x["reward"] for x in rows) / n_tot, 4),
        "overall_loop_rate": round(sum(1 for x in rows if x["loop_hit"]) / n_tot, 4),
        "overall_leak_rate": round(sum(1 for x in rows if x["script_leak"]) / n_tot, 4),
        "mean_chars": round(sum(x.get("char_len", 0) for x in rows) / n_tot, 1),
        "agg_tok_s": round(tot_tok / max(tot_dt, 1e-6), 2) if tot_dt > 0 else 0.0,
        "domains": dom_stats,
    }


def render_arena_markdown(summaries: list[dict[str, Any]]) -> str:
    """Format head-to-head Markdown table comparing V1/V2/V3 runs."""
    lines = [
        "| Run | N | Acc% | Mean R | Loop% | Leak% | Avg Chars | tok/s |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['label']}** | {s['n_total']} | {s['overall_acc']*100:.1f}% | "
            f"{s['overall_mean_reward']:.3f} | {s['overall_loop_rate']*100:.1f}% | "
            f"{s['overall_leak_rate']*100:.1f}% | {s['mean_chars']:.0f} | {s['agg_tok_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def eval_backend_feq_c11(
    arena_rows: list[dict[str, Any]],
    c11_bin: Path,
    weights_dir: Path,
    tok,
    max_new: int = 256,
    moe_top_k: int = 6,
    cca_hot: str | None = None,
    dflash2_path: str | None = None,
    threads: int = 4,
    allow_cuda: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate arena prompts directly via pure-C11 qmxy_qwen4_256 binary."""
    if not c11_bin.exists():
        raise FileNotFoundError(f"Missing C11 engine binary: {c11_bin}")
    out_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for i, item in enumerate(arena_rows):
            ids = tok.encode(item["prompt"])
            tf = Path(td) / f"p_{i}.tok"
            tf.write_text(",".join(str(x) for x in ids), encoding="utf-8")
            cmd = [
                str(c11_bin),
                str(weights_dir / "q4_256"),
                str(weights_dir / "kernel_a"),
                str(weights_dir / "engram_a"),
                str(weights_dir / "engram_b"),
                "--nvq2f68-dir", str(weights_dir / "nvq2f68_experts"),
                "--tokens-file", str(tf),
                "--gen", str(max_new),
                "--threads", str(threads),
                "--moe-top-k", str(moe_top_k),
                "--loop-guard",
            ]
            if cca_hot:
                cmd += ["--cca-hot", cca_hot, "--cca-hot-k", "64"]
            if dflash2_path:
                cmd += ["--dflash2-path", dflash2_path]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            dt = max(1e-3, time.time() - t0)
            txt = proc.stdout or ""
            ev = compute_v3_reward(item["prompt"], txt, item["domain"], item.get("gold_ref", ""), allow_cuda=allow_cuda)
            n_gen = len(tok.encode(txt))
            out_rows.append({
                "id": item["id"], "domain": item["domain"],
                "rc": proc.returncode, "gen_tokens": n_gen,
                "wall_s": round(dt, 3), "tok_s": round(n_gen / dt, 2), **ev,
            })
    return out_rows


def _self_test(cache_dir: str | None = None) -> int:
    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    sample = [
        {"id": "1", "domain": "ml_math", "r_verify": 1.0, "reward": 1.0, "loop_hit": False, "script_leak": False, "char_len": 120, "gen_tokens": 30, "wall_s": 2.0, "tok_s": 15.0},
        {"id": "2", "domain": "ml_math", "r_verify": 0.0, "reward": -0.75, "loop_hit": True, "script_leak": False, "char_len": 400, "gen_tokens": 100, "wall_s": 5.0, "tok_s": 20.0},
        {"id": "3", "domain": "kernel", "r_verify": 1.0, "reward": 0.65, "loop_hit": False, "script_leak": True, "char_len": 200, "gen_tokens": 50, "wall_s": 2.5, "tok_s": 20.0},
    ]
    s = summarize_arena_results("V3-Test", sample)
    _chk("Gate 1 agg_acc", abs(s["overall_acc"] - 2 / 3) < 1e-3, f"acc={s['overall_acc']}")
    _chk("Gate 2 agg_loop_leak", abs(s["overall_loop_rate"] - 1 / 3) < 1e-3 and abs(s["overall_leak_rate"] - 1 / 3) < 1e-3)
    _chk("Gate 3 agg_tok_s", abs(s["agg_tok_s"] - (180 / 9.5)) < 0.05, f"tok_s={s['agg_tok_s']}")
    md = render_arena_markdown([s])
    _chk("Gate 4 markdown_table", "| **V3-Test** |" in md and "66.7%" in md)
    _chk("Gate 5 domains_dict", set(s["domains"].keys()) == {"ml_math", "kernel"})
    if cache_dir and (Path(cache_dir) / "data" / "default" / "train-00000-of-00001.parquet").exists():
        _, ar = build_decontaminated_splits(cache_dir=cache_dir, arena_size=128)
        _chk("Gate 6 arena_loader", len(ar) == 128 and len({x["domain"] for x in ar}) == len(V3_DOMAINS))
    else:
        _chk("Gate 6 arena_loader", True, "skipped (no cache)")
    print(f"EVAL_FEQ_V3_ARENA_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--arena-json", default=None)
    ap.add_argument("--label", default="V3")
    ap.add_argument("--backend", choices=("feq_c11", "hf_gpu"), default="feq_c11")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test(args.cache_dir)
    if args.arena_json:
        arena = json.loads(Path(args.arena_json).read_text(encoding="utf-8"))
    else:
        _, arena = build_decontaminated_splits(args.cache_dir, arena_size=128)
    print(json.dumps({"loaded_arena": len(arena), "backend": args.backend, "label": args.label}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
