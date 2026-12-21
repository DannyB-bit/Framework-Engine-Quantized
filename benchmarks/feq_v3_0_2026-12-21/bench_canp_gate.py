#!/usr/bin/env python3
"""Gate 1: 8-item accuracy & I/O gate for EMNLP 2026 Eq. 4 & CANP-Route (--gen 256, think=False).

Portable via FEQ_MODEL_DIR and FEQ_EXAM_DIR env vars. Resume-safe.
"""
from __future__ import annotations
import hashlib, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

FEQ = Path(__file__).resolve().parents[2]
M = Path(os.environ.get("FEQ_MODEL_DIR", FEQ / "weights"))
EXAM = Path(os.environ.get("FEQ_EXAM_DIR", FEQ / "exam"))
BIN = FEQ / "feq" / "qmxy_qwen4_256"
OUT_JSON = Path(__file__).resolve().parent / "canp-accuracy-gate-8item.json"
V21_GATE_JSON = FEQ / "benchmarks" / "feq_v2_1_2026-12-21" / "accuracy-gate-8item.json"

sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item

ITEMS = [
    "GSM8K_0", "GSM8K_1", "GSM8K_2",
    "ARC_C_0", "ARC_C_1", "ARC_C_2",
    "MMLU_PRO_business", "HumanEval_0",
]
GEN_TOKS = 256

COMMON = [
    str(BIN),
    str(M / "q4_256"),
    str(M / "kernel_a" / "qmxy_q4fwht_full40l"),
    str(M / "engram_a" / "engram_q8_part_a"),
    str(M / "engram_b" / "engram_q8_part_b"),
    "--nvq2f68-dir", str(M / "nvq2f68_experts"),
    "--lru-mb", "1600", "--threads", "2", "--io-threads", "16",
    "--lru-policy", "lru", "--gpu", "off", "--main-bhdr-k", "0",
    "--mtp-dir", str(M / "mtp_bhdr" / "qmxy_mtp_bhdr"),
    "--mtp-k", "8", "--bhdr-k", "0",
    "--draft-vocab", "65536", "--mtp-top-k", "4",
    "--adaptive-mtp", "--mtp-p-stop", "0.50", "--mtp-p-cum", "0.25",
    "--ngram-draft",
]

DEFAULT_CFGS = [
    ("eq4_k6",      ["--moe-top-k", "6"]),
    ("canp_m6",     ["--moe-top-k", "8", "--cache-tail-min", "6"]),
    ("canp_m5",     ["--moe-top-k", "8", "--cache-tail-min", "5"]),
    ("canp_m5_p12", ["--moe-top-k", "8", "--cache-tail-min", "5", "--cache-tail-prob", "0.12"]),
]


def load_avg_1m() -> float:
    try:
        return round(os.getloadavg()[0], 2)
    except Exception:
        return -1.0


def parse_run(out: str, item: dict, tok: SimpleBPE) -> dict:
    m_dec = re.search(r"DECODE\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+->\s+([\d.]+)\s+tok/s", out)
    m_pf  = re.search(r"PREFILL\s+\d+\s+tokens\s+in\s+[\d.]+\s+s\s+\(([\d.]+)\s+tok/s\)", out)
    m_lru = re.search(r"hit_rate=([\d.]+)%\)\s+nvme_read=([\d.]+)\s+GiB", out)
    m_pr  = re.search(r"LRU=([\d.]+)\s+MOE=([\d.]+)\s+LM=([\d.]+)\s+\|\s+SUM=([\d.]+)", out)
    m_mtp = re.search(
        r"steps=(\d+)\s+drafted=(\d+)\s+accepted=(\d+)\s+\(([\d.]+)%\)\s+"
        r"avg_toks/step=([\d.]+)\s+early_stops=(\d+)\s+\|\s+"
        r"avg_mtp=([\d.]+)\s+ms\s+\(\d+\s+calls\)\s+\|\s+ngram=(\d+)/(\d+)", out
    )
    m_canp = re.search(r"tail_kept=(\d+)\s+tail_skipped=(\d+)\s+\(skip_rate=([\d.]+)%\)", out)
    m_ids = re.search(r"GEN_IDS:\s+([-\d,]+)", out)
    if not (m_dec and m_pf and m_lru and m_pr and m_ids):
        raise RuntimeError(f"Failed to parse output:\n{out[-1200:]}")
    raw_ids = m_ids.group(1)
    sha = hashlib.sha256(raw_ids.encode()).hexdigest()[:16]
    ids = [int(x) for x in raw_ids.split(",") if int(x) not in (248044, 248046)]
    ok, note = grade_item(item, tok.decode(ids))
    return {
        "grade_pass": bool(ok),
        "grade_note": str(note),
        "gen_toks": int(m_dec.group(1)),
        "decode_s": float(m_dec.group(2)),
        "decode_tps": float(m_dec.group(3)),
        "prefill_tps": float(m_pf.group(1)),
        "lru_hit_pct": float(m_lru.group(1)),
        "nvme_gib": float(m_lru.group(2)),
        "lru_ms": float(m_pr.group(1)),
        "moe_ms": float(m_pr.group(2)),
        "lm_ms": float(m_pr.group(3)),
        "sum_ms": float(m_pr.group(4)),
        "mtp_acc_pct": float(m_mtp.group(4)) if m_mtp else None,
        "avg_toks_per_step": float(m_mtp.group(5)) if m_mtp else None,
        "canp_tail_kept": int(m_canp.group(1)) if m_canp else 0,
        "canp_tail_skipped": int(m_canp.group(2)) if m_canp else 0,
        "canp_skip_pct": float(m_canp.group(3)) if m_canp else 0.0,
        "gen_sha256": sha,
    }


def save(data: dict) -> None:
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUT_JSON)


def main() -> None:
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    cfgs = [c for c in DEFAULT_CFGS if (only is None or c[0] in only)]
    if only and "eq4_k7" in only:
        cfgs.append(("eq4_k7", ["--moe-top-k", "7"]))
    if only and "canp_m7" in only:
        cfgs.append(("canp_m7", ["--moe-top-k", "8", "--cache-tail-min", "7"]))
    if only and "canp_m6_p12" in only:
        cfgs.append(("canp_m6_p12", ["--moe-top-k", "8", "--cache-tail-min", "6", "--cache-tail-prob", "0.12"]))

    tok = SimpleBPE()
    items = {it["id"]: it for it in json.loads((EXAM / "exam_items.json").read_text())}
    k8_ref = {}
    if V21_GATE_JSON.exists():
        vd = json.loads(V21_GATE_JSON.read_text())
        for r in vd.get("runs", []):
            if r.get("tier") == "nvq2f68":
                k8_ref[r["item_id"]] = r

    data = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {
        "meta": {
            "date": "2026-12-21",
            "binary": "feq/qmxy_qwen4_256",
            "tier": "nvq2f68",
            "lru_mb": 1600,
            "lru_policy": "lru",
            "threads": 2,
            "io_threads": 16,
            "gen_toks": GEN_TOKS,
            "think": False,
            "items": ITEMS,
            "k8_baseline_ref": {k: {"pass": v["grade_pass"], "note": v["grade_note"]} for k, v in k8_ref.items()},
            "configs": {},
        },
        "runs": [],
    }
    for k, v in cfgs:
        data["meta"]["configs"][k] = v

    done = {(r["item_id"], r["config"]) for r in data["runs"]}
    for cname, cflags in cfgs:
        print(f"\n=== CONFIG: {cname} ({' '.join(cflags)}) ===", flush=True)
        for item_id in ITEMS:
            if (item_id, cname) in done:
                print(f"  [skip] {item_id}", flush=True)
                continue
            it = items[item_id]
            up, _ = format_prompt(it)
            pids = build_prompt_ids(tok, [("user", up)], think=False, system=None)
            tstr = ",".join(str(x) for x in pids)
            l1 = load_avg_1m()
            t0 = time.monotonic()
            out = subprocess.check_output(COMMON + cflags + ["--tokens", tstr, "--gen", str(GEN_TOKS)],
                                          text=True, stderr=subprocess.STDOUT)
            wall = round(time.monotonic() - t0, 2)
            rec = parse_run(out, it, tok)
            rec.update({"item_id": item_id, "config": cname, "load_avg_1m": l1, "wall_s": wall})
            data["runs"].append(rec)
            done.add((item_id, cname))
            save(data)
            ref_s = "ref=P" if k8_ref.get(item_id, {}).get("grade_pass") else "ref=F"
            canp_s = f" skip={rec['canp_skip_pct']:.1f}%" if rec["canp_tail_kept"] + rec["canp_tail_skipped"] > 0 else ""
            print(
                f"  {item_id:18s} | {'PASS' if rec['grade_pass'] else 'FAIL'} ({ref_s}) | "
                f"dec={rec['decode_tps']:.3f} ({rec['gen_toks']:3d}t) pf={rec['prefill_tps']:.2f} | "
                f"hit={rec['lru_hit_pct']:.1f}% {rec['nvme_gib']:.2f}GiB{canp_s} | "
                f"LRU={rec['lru_ms']:.1f} MOE={rec['moe_ms']:.1f} | load={l1:.2f} | {rec['grade_note']}",
                flush=True,
            )

    summary = {}
    print("\n================ GATE 1 SUMMARY ================", flush=True)
    all_cfgs = sorted({r["config"] for r in data["runs"]})
    for cname in all_cfgs:
        rs = [r for r in data["runs"] if r["config"] == cname]
        s = {
            "pass": sum(1 for r in rs if r["grade_pass"]),
            "n": len(rs),
            "median_decode_tps": round(statistics.median(r["decode_tps"] for r in rs), 4),
            "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs), 4),
            "median_lru_hit_pct": round(statistics.median(r["lru_hit_pct"] for r in rs), 2),
            "median_nvme_gib": round(statistics.median(r["nvme_gib"] for r in rs), 3),
            "median_canp_skip_pct": round(statistics.median(r["canp_skip_pct"] for r in rs), 2),
            "median_lru_ms": round(statistics.median(r["lru_ms"] for r in rs), 2),
            "median_moe_ms": round(statistics.median(r["moe_ms"] for r in rs), 2),
        }
        summary[cname] = s
        print(
            f"  {cname:14s} | pass={s['pass']}/{s['n']} | dec_med={s['median_decode_tps']:.3f} t/s | "
            f"hit={s['median_lru_hit_pct']:.1f}% nvme={s['median_nvme_gib']:.2f}GiB skip={s['median_canp_skip_pct']:.1f}% | "
            f"LRU={s['median_lru_ms']:.1f}ms MOE={s['median_moe_ms']:.1f}ms",
            flush=True,
        )
    data["summary"] = summary
    save(data)


if __name__ == "__main__":
    main()
