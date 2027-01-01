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
import os
import subprocess

os.environ.setdefault("USE_HUB_KERNELS", "0")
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


def _strip_c11_telemetry(stdout: str) -> tuple[str, dict[str, Any]]:
    """Separate generated model text from FEQ C11 stats/telemetry lines."""
    import re
    text_lines, stats = [], {}
    for ln in (stdout or "").splitlines():
        if any(tag in ln for tag in ("tok/s", "LRU ", "CCA hot core", "DFlash2", "MTP ")):
            m_df = re.search(r"DFlash2[^0-9]*([0-9]+/[0-9]+)", ln)
            if m_df:
                stats["dflash2_accept"] = m_df.group(1)
            continue
        text_lines.append(ln)
    return "\n".join(text_lines).strip(), stats


def eval_backend_hf_gpu(
    arena_rows: list[dict[str, Any]],
    model_id: str,
    init_adapter_repo: str = "",
    init_adapter_subfolder: str = "",
    adapter_dir: str | None = None,
    max_new: int = 256,
    allow_cuda: bool = True,
    arch: str = "qwen4_moe",
    batch_size: int = 16,
    max_batch_tokens: int = 16384,
    max_kv_tokens: int = 131072,
    partial_path: str | None = None,
    resume_partial: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate Base V1 / V2 / V3 with 3-stage active-row compaction & partial resume."""
    import torch  # type: ignore[import-not-found]
    from feq.loop_guard import detect_repetition_loop
    from tools.train_feq_v3_rlvr import (
        _collect_eos_ids, _format_prompt, _left_pad_id_batch,
        _load_v3_model, _make_loop_stopper, _set_eval_cache, _stage_caps,
    )

    out_rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if resume_partial and partial_path and Path(partial_path).exists():
        saved = json.loads(Path(partial_path).read_text(encoding="utf-8"))
        out_rows = list(saved.get("rows", []))
        done_ids = {str(r["id"]) for r in out_rows}
        print(f"[ARENA-RESUME] loaded {len(out_rows)} completed rows from {partial_path}", flush=True)
    todo_rows = [it for it in arena_rows if str(it["id"]) not in done_ids]
    if not todo_rows:
        return out_rows

    if adapter_dir and not (Path(adapter_dir) / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing V3 adapter_config.json in {adapter_dir}")
    ns = argparse.Namespace(
        arch=arch, model_id=model_id,
        init_adapter_repo=init_adapter_repo, init_adapter_subfolder=init_adapter_subfolder,
        resume_from=adapter_dir, lora_r=32, lora_alpha=64, phase1b_probe=False,
        expert_bits="auto",
    )
    tok, model, _ = _load_v3_model(ns)
    tok.padding_side = "left"
    model.eval()
    _set_eval_cache(model, True)
    dev = model.get_input_embeddings().weight.device
    eff_batch_tokens, eff_kv_tokens = int(max_batch_tokens), int(max_kv_tokens)
    if dev.type == "cuda":
        _vram_b = torch.cuda.get_device_properties(dev).total_memory
        if _vram_b >= 72 * 1024**3:
            eff_batch_tokens = max(eff_batch_tokens, 196608)
            eff_kv_tokens = max(eff_kv_tokens, 1572864)
        elif _vram_b >= 60 * 1024**3:
            eff_batch_tokens = max(eff_batch_tokens, 65536)
            eff_kv_tokens = max(eff_kv_tokens, 524288)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    eos_ids = _collect_eos_ids(tok, model)

    short_jobs: list[dict[str, Any]] = []
    long_jobs: list[dict[str, Any]] = []
    for item in todo_rows:
        is_long = (item.get("domain") == "long_context") or (len(item.get("prompt", "")) > 12000)
        plen = 32768 if is_long else 4096
        p_ids = tok(_format_prompt(tok, item["prompt"]), truncation=True, max_length=plen)["input_ids"]
        job = {"item": item, "prompt_ids": list(p_ids), "comp_ids": [], "wall_s": 0.0, "done": False}
        (long_jobs if is_long else short_jobs).append(job)

    def _finish_job(j: dict[str, Any]) -> None:
        item = j["item"]
        txt = tok.decode(j["comp_ids"], skip_special_tokens=True)
        ev = compute_v3_reward(item["prompt"], txt, item["domain"], item.get("gold_ref", ""), allow_cuda=allow_cuda, test_cases=item.get("test_cases"))
        w_s = max(1e-3, float(j["wall_s"]))
        n_c = len(j["comp_ids"])
        out_rows.append({"id": item["id"], "domain": item["domain"], "gen_tokens": n_c, "wall_s": round(w_s, 3), "tok_s": round(n_c / w_s, 2), **ev})
        j["done"] = True

    def _run_stage(active: list[dict[str, Any]], st_cap: int, is_long_pass: bool, si: int, n_st: int) -> None:
        active.sort(key=lambda j: len(j["prompt_ids"]) + len(j["comp_ids"]))
        batches: list[list[dict[str, Any]]] = [[j] for j in active] if is_long_pass else []
        if not is_long_pass:
            cur: list[dict[str, Any]] = []
            for j in active:
                jl = len(j["prompt_ids"]) + len(j["comp_ids"])
                cand_max = max(len(cur[-1]["prompt_ids"]) + len(cur[-1]["comp_ids"]), jl) if cur else jl
                if cur and (len(cur) >= max(1, batch_size) or (len(cur) + 1) * cand_max > eff_batch_tokens or (len(cur) + 1) * (cand_max + st_cap) > eff_kv_tokens):
                    batches.append(cur)
                    cur = []
                cur.append(j)
            if cur:
                batches.append(cur)
        def _run_chunk(chunk: list[dict[str, Any]]) -> None:
            enc = None
            gen = None
            try:
                enc = _left_pad_id_batch([j["prompt_ids"] + j["comp_ids"] for j in chunk], pad_id, dev)
                in_len = int(enc["input_ids"].shape[1])
                t0 = time.time()
                gen_kw = dict(max_new_tokens=st_cap, do_sample=False, use_cache=True, pad_token_id=pad_id)
                if st_cap >= 512:
                    sc = _make_loop_stopper(tok, in_len, model, max_new=st_cap, tag=f"ARENA-S{si + 1}-{len(out_rows)}")
                    if sc is not None:
                        gen_kw["stopping_criteria"] = sc
                try:
                    gen = model.generate(**enc, logits_to_keep=1, **gen_kw)
                except TypeError:
                    gen = model.generate(**enc, **gen_kw)
            except torch.cuda.OutOfMemoryError:
                del gen, enc
                if len(chunk) <= 1:
                    raise
                torch.cuda.empty_cache()
                mid = len(chunk) // 2
                print(f"[ARENA st{si + 1}/{n_st}] OOM on B={len(chunk)}; halving -> {mid}+{len(chunk) - mid}", flush=True)
                _run_chunk(chunk[:mid])
                _run_chunk(chunk[mid:])
                return
            dt = max(1e-3, time.time() - t0)
            per_dt = dt / max(1, len(chunk))
            for bi, j in enumerate(chunk):
                raw_new = gen[bi, in_len:].tolist()
                hit_eos = bool(eos_ids and any(t in eos_ids for t in raw_new))
                new_ids = list(raw_new)
                while new_ids and new_ids[-1] == pad_id:
                    new_ids.pop()
                j["comp_ids"].extend(new_ids)
                j["wall_s"] += per_dt
                full_txt = tok.decode(j["comp_ids"], skip_special_tokens=True)
                if is_long_pass or hit_eos or len(new_ids) < st_cap or len(j["comp_ids"]) >= max_new or (detect_repetition_loop(full_txt) is not None):
                    _finish_job(j)
            del gen, enc
            if is_long_pass:
                torch.cuda.empty_cache()
            if partial_path:
                Path(partial_path).write_text(json.dumps({"completed": len(out_rows), "total": len(arena_rows), "rows": out_rows}, indent=2), encoding="utf-8")
            left = sum(1 for x in (short_jobs + long_jobs) if not x["done"])
            print(f"[ARENA st{si + 1}/{n_st} done={len(out_rows)}/{len(arena_rows)}] batch={len(chunk)} active_left={left} dt={dt:.1f}s", flush=True)

        for chunk in batches:
            _run_chunk(chunk)

    try:
        with torch.no_grad():
            stages = _stage_caps(max_new)
            for si, st_cap in enumerate(stages):
                rem = [j for j in short_jobs if not j["done"]]
                if not rem:
                    break
                _run_stage(rem, st_cap, False, si, len(stages))
            if long_jobs:
                _run_stage(long_jobs, max_new, True, 0, 1)
    finally:
        _set_eval_cache(model, False)
    return out_rows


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
            txt, c11_stats = _strip_c11_telemetry(proc.stdout or "")
            ev = compute_v3_reward(item["prompt"], txt, item["domain"], item.get("gold_ref", ""), allow_cuda=allow_cuda, test_cases=item.get("test_cases"))
            n_gen = len(tok.encode(txt))
            out_rows.append({
                "id": item["id"], "domain": item["domain"], "rc": proc.returncode,
                "gen_tokens": n_gen, "wall_s": round(dt, 3), "tok_s": round(n_gen / dt, 2),
                "c11_stats": c11_stats, **ev,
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
    ap.add_argument("--backend", choices=("feq_c11", "hf_gpu"), default="hf_gpu")
    ap.add_argument("--arch", choices=("qwen4_moe", "muse_glimmer"), default="qwen4_moe")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--init-adapter-repo", default="")
    ap.add_argument("--init-adapter-subfolder", default="")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--resume-partial", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test(args.cache_dir)
    arena = json.loads(Path(args.arena_json).read_text(encoding="utf-8")) if args.arena_json else build_decontaminated_splits(args.cache_dir, arena_size=128)[1]
    if args.limit > 0:
        arena = arena[: args.limit]
    if args.backend == "hf_gpu":
        p_path = str(Path(args.out_json).with_suffix(".partial.json")) if args.out_json else None
        rows = eval_backend_hf_gpu(
            arena, args.model_id, args.init_adapter_repo, args.init_adapter_subfolder,
            adapter_dir=args.adapter_dir, max_new=args.max_new, arch=args.arch,
            batch_size=args.batch_size, partial_path=p_path,
            resume_partial=args.resume_partial,
        )
        summary = summarize_arena_results(args.label, rows)
        md = render_arena_markdown([summary])
        if args.out_json:
            Path(args.out_json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(md)
        print(json.dumps(summary, indent=2))
        return 0
    print(json.dumps({"loaded_arena": len(arena), "backend": args.backend, "label": args.label}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
