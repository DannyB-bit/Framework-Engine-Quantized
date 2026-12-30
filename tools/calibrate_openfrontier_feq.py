#!/usr/bin/env python3
"""Domain-realistic FEQ calibration pack generator from OpenFrontier-10K.

Produces deterministic tokenized JSONL packs across kernel, terminal_code,
ml_math, ai_research, cyber, and long_context for:
  1. RVQ92_sym10 / NVQ2F-68 activation & Hessian codebook calibration
  2. MoE hot_experts per-domain router frequency CSV profiling
  3. DFlash2 / --ngram-draft acceptance rate benchmarking.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT))
sys.path.insert(0, str(FEQ_ROOT / "benchmarks"))

from openfrontier_verifiers import ensure_parquet, strip_think

CALIB_DOMAINS = ("kernel", "terminal_code", "ml_math", "ai_research", "cyber", "long_context")


def build_calibration_pack(
    out_dir: Path,
    cache_dir: str | None = None,
    per_domain: int = 8,
    max_prompt_chars: int = 4096,
    seed: int = 2026,
) -> dict:
    import pyarrow.parquet as pq
    from feq.qwen4_bpe import SimpleBPE

    tok_path = FEQ_ROOT / "feq" / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing FEQ tokenizer at {tok_path}")
    tok = SimpleBPE(str(tok_path))
    tbl = pq.read_table(ensure_parquet("default", cache_dir), columns=["id", "domain", "source", "prompt", "solution"])
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for i in range(tbl.num_rows):
        dom = str(tbl["domain"][i].as_py() or "")
        if dom not in CALIB_DOMAINS:
            continue
        pr = str(tbl["prompt"][i].as_py() or "")
        if dom != "long_context" and len(pr) > max_prompt_chars:
            continue
        by_dom[dom].append({
            "id": tbl["id"][i].as_py(),
            "domain": dom,
            "source": tbl["source"][i].as_py(),
            "prompt": pr[:max_prompt_chars] if dom == "long_context" else pr,
            "solution": strip_think(tbl["solution"][i].as_py() or "")[:2048],
        })
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "openfrontier_feq_calib.jsonl"
    counts: dict[str, int] = {}
    total_toks = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for dom in CALIB_DOMAINS:
            rows = by_dom.get(dom, [])
            rng.shuffle(rows)
            chosen = rows[:per_domain]
            counts[dom] = len(chosen)
            for row in chosen:
                ids = tok.encode(row["prompt"])
                total_toks += len(ids)
                row["token_count"] = len(ids)
                row["token_ids"] = ids
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "feq-openfrontier-calibration/v1",
        "jsonl": str(jsonl_path),
        "domains": counts,
        "total_rows": sum(counts.values()),
        "total_prompt_tokens": total_toks,
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _self_test(cache_dir: str | None = None) -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        m = build_calibration_pack(Path(td), cache_dir=cache_dir, per_domain=2, seed=7)
        assert m["total_rows"] == 2 * len(CALIB_DOMAINS), m
        assert m["total_prompt_tokens"] > 200, m
        lines = Path(m["jsonl"]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == m["total_rows"]
        for ln in lines:
            obj = json.loads(ln)
            assert obj["token_count"] == len(obj["token_ids"]) and obj["token_count"] > 0
    print(f"CALIBRATE_OPENFRONTIER_FEQ_SELF_TEST: PASS ({m['total_rows']} rows, {m['total_prompt_tokens']} tokens)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", default=str(FEQ_ROOT / "scratch_calib"))
    ap.add_argument("--per-domain", type=int, default=8)
    ap.add_argument("--max-prompt-chars", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test(args.cache_dir)
    m = build_calibration_pack(Path(args.out_dir), args.cache_dir, args.per_domain, args.max_prompt_chars, args.seed)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
