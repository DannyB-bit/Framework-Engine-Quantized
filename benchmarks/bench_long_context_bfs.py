#!/usr/bin/env python3
"""16k-28k Long-Context Active-DAG BFS Stress Harness for FEQ.

Tests KV-cache precision (--kv-i8 / --kv-glyph), MoE --lru-mb thrashing,
and DFlash2/ngram stability on exact-ground-truth directed service graphs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT))
sys.path.insert(0, str(FEQ_ROOT / "benchmarks"))

from openfrontier_verifiers import ensure_parquet, solve_active_dag_bfs, verify_long_context_bfs


def load_long_context_rows(cache_dir: str | None = None, limit: int = 10) -> list[dict]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(ensure_parquet("default", cache_dir), columns=["id", "domain", "prompt", "solution"])
    rows: list[dict] = []
    for i in range(tbl.num_rows):
        if tbl["domain"][i].as_py() != "long_context":
            continue
        rows.append({
            "id": tbl["id"][i].as_py(),
            "prompt": tbl["prompt"][i].as_py() or "",
            "solution": tbl["solution"][i].as_py() or "",
        })
        if len(rows) >= limit:
            break
    return rows


def run_cli_bfs(args: argparse.Namespace, row: dict) -> dict:
    from feq.chat_qwen4 import build_prompt_ids
    from feq.qwen4_bpe import SimpleBPE

    tok = SimpleBPE(str(FEQ_ROOT / "feq" / "tokenizer.json"))
    ids = build_prompt_ids(tok, [("user", row["prompt"])], think=False)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tf:
        tf.write(",".join(str(x) for x in ids))
        tok_path = Path(tf.name)
    try:
        cmd = [
            args.bin, args.q4_dir, args.kernel_a_dir, args.engram_a, args.engram_b,
            "--max-ctx", str(args.max_ctx), "--lru-mb", str(args.lru_mb),
            "--tokens-file", str(tok_path), "--gen", str(args.gen), "--loop-guard",
        ]
        if args.kv_mode == 1:
            cmd.append("--kv-i8")
        elif args.kv_mode == 2:
            cmd.append("--kv-glyph")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0
        gen_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("GEN_IDS: ")), "")
        gen_ids = [int(x) for x in gen_line[9:].split(",") if x.strip().isdigit()] if gen_line else []
        text = tok.decode(gen_ids) if gen_ids else ""
        ver = verify_long_context_bfs(row["prompt"], text)
        return {"id": row["id"], "prompt_toks": len(ids), "rc": proc.returncode, "wall_s": round(dt, 2), **ver}
    finally:
        tok_path.unlink(missing_ok=True)


def _self_test(cache_dir: str | None = None) -> int:
    rows = load_long_context_rows(cache_dir, limit=10)
    assert len(rows) == 10, len(rows)
    sizes = []
    for row in rows:
        hops, path, s, g = solve_active_dag_bfs(row["prompt"])
        assert hops is not None and hops > 0 and path[0] == s and path[-1] == g
        ver = verify_long_context_bfs(row["prompt"], row["solution"])
        assert ver["ok"] and ver["path_nodes_present"], (row["id"], ver)
        sizes.append(len(row["prompt"]))
    print(f"BENCH_LONG_CONTEXT_BFS_SELF_TEST: PASS (10/10 exact BFS + path parity | avg_chars={sum(sizes)//len(sizes):,})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--bin", default=str(FEQ_ROOT / "feq" / "qmxy_qwen4_256"))
    ap.add_argument("--q4-dir", default="")
    ap.add_argument("--kernel-a-dir", default="")
    ap.add_argument("--engram-a", default="")
    ap.add_argument("--engram-b", default="")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--lru-mb", type=int, default=1600)
    ap.add_argument("--kv-mode", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.self_test:
        return _self_test(args.cache_dir)
    if not (args.q4_dir and args.kernel_a_dir and args.engram_a and args.engram_b):
        raise SystemExit("Pass --self-test or all four weight directories for live FEQ BFS benchmarking.")
    rows = load_long_context_rows(args.cache_dir, limit=args.limit)
    res = [run_cli_bfs(args, r) for r in rows]
    passed = sum(1 for r in res if r.get("ok"))
    print(json.dumps({"passed": passed, "total": len(res), "items": res}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if passed == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
