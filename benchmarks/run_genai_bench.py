#!/usr/bin/env python3
"""Portable 8-prompt live Gen-AI benchmark suite for Qwen4-35b-a3b-Anywhere.

Runs exact `main-bhdr-k=0` verification across math, logic, CRT, coding, JSON,
factual tech, reading comprehension, and creative analogy, writing Markdown + JSON receipts.
"""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / ("feq" if (HERE.parent / "feq").exists() else "engine")
sys.path.insert(0, str(ENGINE))
from qwen4_bpe import SimpleBPE
from autotune import recommend_config

PROMPTS = [
    ("MATH_PROFIT", "Multi-step Math",
     "A store buys 15 jackets at $42 each. It sells 12 of them at $65 each and the remaining 3 at a 20% discount off $65. What is the total profit? Show the steps briefly.",
     "$306 (cost=$630, rev=$780+$156=$936)"),
    ("LOGIC_SISTERS", "Logic Reasoning",
     "Alice has 3 brothers. Each brother has 2 sisters. How many sisters does Alice have? Explain in one or two sentences.",
     "1 sister"),
    ("CRT_WIDGETS", "CRT Trap",
     "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain briefly.",
     "5 minutes"),
    ("CODE_MERGE", "Python Coding",
     "Write a concise Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns the sorted merged list. Return only the code.",
     "Working merge_intervals passing 5 unit tests"),
    ("JSON_EXTRACT", "Structured JSON",
     'Return ONLY valid JSON with keys "name", "role", "salary_usd" (integer), and "remote" (boolean) extracted from: "Maya Patel joined as a Staff Engineer earning $185,000 per year, working fully remote from Austin."',
     '{"name":"Maya Patel","role":"Staff Engineer","salary_usd":185000,"remote":true}'),
    ("FACT_TCP_UDP", "Factual Tech",
     "In exactly 3 concise sentences, explain the difference between TCP and UDP and name one real-world use case for each.",
     "3 accurate sentences covering reliability/ordering + 1 use case each"),
    ("COMP_CRATES", "Reading Comp",
     "Read carefully: 'Northwind shipped 40 crates on Monday, canceled 6 on Tuesday, and doubled Monday's original shipment on Wednesday.' How many total crates were shipped net of cancellation? Give the number and one-sentence proof.",
     "114 crates (40 - 6 + 80)"),
    ("WRITE_RECURSION", "Writing / Analogy",
     "Explain recursion to a 12-year-old using one concrete everyday analogy in 2 to 4 sentences.",
     "Clear everyday analogy + base case / self-reference, 2-4 sentences"),
]

def _resolve(base: Path, *cands: str) -> Path:
    for c in cands:
        p = base / c
        if p.exists():
            return p
    return base / cands[0]

def auto_grade(tid: str, text: str) -> tuple[str, str]:
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if tid == "MATH_PROFIT":
        return ("PASS", "Found 306") if re.search(r"\b306\b", clean) else ("FAIL", "Missing 306")
    if tid == "LOGIC_SISTERS":
        if re.search(r"\b1\s+sister\b|\bone\s+sister\b", clean, re.I):
            return "PASS", "Found 1 sister"
        return "CHECK", "Needs manual check"
    if tid == "CRT_WIDGETS":
        return ("PASS", "Found 5 minutes") if re.search(r"\b5\s*min", clean, re.I) else ("FAIL", "Missing 5 minutes")
    if tid == "CODE_MERGE":
        m = re.search(r"```(?:python)?\s*(.*?)```", clean, re.S)
        code = m.group(1) if m else clean
        ns: dict = {}
        try:
            exec(code, ns)
            fn = ns["merge_intervals"]
            tests = [
                ([], []),
                ([[1, 3], [2, 6], [8, 10]], [[1, 6], [8, 10]]),
                ([[5, 7], [1, 3], [2, 4]], [[1, 4], [5, 7]]),
                ([[1, 4], [4, 5]], [[1, 5]]),
                ([[1, 10], [2, 3], [4, 8]], [[1, 10]]),
            ]
            for inp, exp in tests:
                got = fn([list(x) for x in inp])
                if got != exp:
                    return "FAIL", f"{inp} -> {got} != {exp}"
            return "PASS", "All 5 merge_intervals unit tests passed"
        except Exception as e:
            return "FAIL", f"Exec error: {e}"
    if tid == "JSON_EXTRACT":
        m = re.search(r"\{.*\}", clean, re.S)
        if not m:
            return "FAIL", "No JSON object"
        try:
            obj = json.loads(m.group(0))
            exp = {"name": "Maya Patel", "role": "Staff Engineer", "salary_usd": 185000, "remote": True}
            return ("PASS" if obj == exp else "CHECK"), f"Parsed JSON exact={obj == exp}: {obj}"
        except Exception as e:
            return "FAIL", f"JSON parse error: {e}"
    if tid == "FACT_TCP_UDP":
        ok = ("TCP" in clean and "UDP" in clean)
        return ("PASS" if ok else "FAIL"), f"TCP+UDP={ok}"
    if tid == "COMP_CRATES":
        return ("PASS", "Found 114") if re.search(r"\b114\b", clean) else ("FAIL", "Missing 114")
    if tid == "WRITE_RECURSION":
        sents = [s for s in re.split(r"[.!?]+", clean) if s.strip()]
        return ("PASS" if 2 <= len(sents) <= 5 else "CHECK"), f"{len(sents)} sentences"
    return "CHECK", ""

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=str, default=str(Path(os.environ.get("QWEN4_ANYWHERE_DIR", HERE.parent / "weights"))))
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--think", action="store_true", help="Enable <think> mode (slower, stronger reasoning)")
    ap.add_argument("--out", type=str, default=str(HERE / "bench_result.json"))
    ap.add_argument("--lru-mb", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--io-threads", type=int, default=None)
    ap.add_argument("--bits", type=int, choices=[4, 5, 7], default=None)
    ap.add_argument("--exact-q4", action="store_true")
    args = ap.parse_args()

    wd = Path(args.weights_dir).expanduser().resolve()
    rec = recommend_config(wd)["recommended"]
    lru_mb = args.lru_mb if args.lru_mb is not None else rec["lru_mb"]
    threads = args.threads if args.threads is not None else rec["threads"]
    io_threads = args.io_threads if args.io_threads is not None else rec["io_threads"]
    bits = args.bits if args.bits is not None else rec["bits"]
    exact_q4 = args.exact_q4 or rec["exact_q4"]

    bin_p = ENGINE / "qmxy_qwen4_256"
    d256 = _resolve(wd, "q4_256")
    da   = _resolve(wd, "kernel_a", "kernel_a/qmxy_q4fwht_full40l")
    dea  = _resolve(wd, "engram_a", "engram_a/engram_q8_part_a")
    deb  = _resolve(wd, "engram_b", "engram_b/engram_q8_part_b")
    mtp  = _resolve(wd, "mtp_bhdr", "mtp_bhdr/qmxy_mtp_bhdr")
    vq4  = _resolve(wd, "vq4_experts", "vq4_experts/qmxy_vq4_256_experts")

    tok = SimpleBPE()
    results = []
    tot_tok = 0
    tot_s = 0.0
    for tid, cat, prompt, exp in PROMPTS:
        txt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        pids = tok.encode(txt)
        if not args.think:
            pids += [248068, 271, 248069, 271]
        cmd = [
            str(bin_p), str(d256), str(da), str(dea), str(deb),
            "--tokens", ",".join(str(x) for x in pids),
            "--gen", str(args.gen), "--lru-mb", str(lru_mb),
            "--threads", str(threads), "--io-threads", str(io_threads),
            "--mtp-dir", str(mtp), "--mtp-k", "8",
            "--bhdr-k", "8", "--main-bhdr-k", "0",
            "--mtp-top-k", "2", "--mtp-min-margin", "1.5",
        ]
        if not exact_q4:
            cmd += ["--vq4-dir", str(vq4), "--vq4-bits", str(bits)]
        t0 = time.time()
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        m_ids = re.search(r"GEN_IDS:\s*([0-9,]+)", out)
        gids = [int(x) for x in m_ids.group(1).split(",") if x] if m_ids else []
        gtxt = tok.decode(gids)
        m_dec = re.search(r"DECODE\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+->\s+([\d.]+)\s+tok/s", out)
        nt = int(m_dec.group(1)) if m_dec else 0
        ds = float(m_dec.group(2)) if m_dec else 0.0
        dtps = float(m_dec.group(3)) if m_dec else 0.0
        tot_tok += nt
        tot_s += ds
        grade, note = auto_grade(tid, gtxt)
        print(f"[{grade:5s}] {tid:16s} {dtps:5.3f} tok/s  ({nt} tok, {wall:.1f}s) — {note}", flush=True)
        results.append({"id": tid, "category": cat, "grade": grade, "note": note, "decode_tps": dtps, "tokens": nt, "decode_s": ds, "text": gtxt})

    payload = {
        "timestamp": datetime.now().isoformat(),
        "config": {"exact_q4": exact_q4, "bits": bits, "lru_mb": lru_mb, "threads": threads, "io_threads": io_threads, "think": args.think},
        "weighted_decode_tps": round(tot_tok / tot_s, 3) if tot_s > 0 else 0.0,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Weighted decode: {payload['weighted_decode_tps']:.3f} tok/s | Saved: {args.out}")

if __name__ == "__main__":
    main()
