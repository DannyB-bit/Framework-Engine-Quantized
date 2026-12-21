#!/usr/bin/env python3
"""Gate 2: Head-to-head rotated interleaved FEQ v3.0 benchmark vs v2.1 K=8 baseline.

Usage:
  FEQ_MODEL_DIR=... FEQ_EXAM_DIR=... python3 bench_feq_v3_0.py eq4_k6 canp_m5
Portable via FEQ_MODEL_DIR and FEQ_EXAM_DIR env vars. Resume-safe.
"""
from __future__ import annotations
import hashlib, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

FEQ = Path(__file__).resolve().parents[2]
M = Path(os.environ.get("FEQ_MODEL_DIR", FEQ / "weights"))
EXAM = Path(os.environ.get("FEQ_EXAM_DIR", FEQ / "exam"))
BIN = FEQ / "feq" / "qmxy_qwen4_256"
OUT_JSON = Path(__file__).resolve().parent / "feq-v3_0-bench.json"

sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item

PROMPTS = ["ARC_C_1", "GSM8K_1", "MMLU_PRO_biology", "HumanEval_0"]
CYCLES = 2
GEN_TOKS = 128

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

FLAG_REGISTRY = {
    "v2.1_k8_lru": ["--moe-top-k", "8"],
    "eq4_k7":      ["--moe-top-k", "7"],
    "eq4_k6":      ["--moe-top-k", "6"],
    "canp_m7":     ["--moe-top-k", "8", "--cache-tail-min", "7"],
    "canp_m6":     ["--moe-top-k", "8", "--cache-tail-min", "6"],
    "canp_m6_p12": ["--moe-top-k", "8", "--cache-tail-min", "6", "--cache-tail-prob", "0.12"],
    "canp_m5":     ["--moe-top-k", "8", "--cache-tail-min", "5"],
    "canp_m5_p12": ["--moe-top-k", "8", "--cache-tail-min", "5", "--cache-tail-prob", "0.12"],
}


def load_avg_1m() -> float:
    try:
        return round(os.getloadavg()[0], 2)
    except Exception:
        return -1.0


def parse_run(out: str, item: dict, tok: SimpleBPE) -> dict:
    m_dec = re.search(r"DECODE\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+->\s+([\d.]+)\s+tok/s", out)
    m_pf  = re.search(r"PREFILL\s+\d+\s+tokens\s+in\s+[\d.]+\s+s\s+\(([\d.]+)\s+tok/s\)", out)
    m_mtp = re.search(
        r"steps=(\d+)\s+drafted=(\d+)\s+accepted=(\d+)\s+\(([\d.]+)%\)\s+"
        r"avg_toks/step=([\d.]+)\s+early_stops=(\d+)\s+\|\s+"
        r"avg_mtp=([\d.]+)\s+ms\s+\(\d+\s+calls\)\s+\|\s+ngram=(\d+)/(\d+)", out
    )
    m_lru = re.search(r"hit_rate=([\d.]+)%\)\s+nvme_read=([\d.]+)\s+GiB", out)
    m_pr  = re.search(r"LRU=([\d.]+)\s+MOE=([\d.]+)\s+LM=([\d.]+)\s+\|\s+SUM=([\d.]+)", out)
    m_canp = re.search(r"tail_kept=(\d+)\s+tail_skipped=(\d+)\s+\(skip_rate=([\d.]+)%\)", out)
    m_ids = re.search(r"GEN_IDS:\s+([-\d,]+)", out)
    if not (m_dec and m_pf and m_lru and m_pr and m_ids):
        raise RuntimeError(f"Failed to parse output:\n{out[-1200:]}")
    raw_ids = m_ids.group(1)
    sha = hashlib.sha256(raw_ids.encode()).hexdigest()[:16]
    ids = [int(x) for x in raw_ids.split(",") if int(x) not in (248044, 248046)]
    ok, note = grade_item(item, tok.decode(ids))
    return {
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
        "mtp_steps": int(m_mtp.group(1)) if m_mtp else 0,
        "mtp_drafted": int(m_mtp.group(2)) if m_mtp else 0,
        "mtp_accepted": int(m_mtp.group(3)) if m_mtp else 0,
        "mtp_acc_pct": float(m_mtp.group(4)) if m_mtp else None,
        "avg_toks_per_step": float(m_mtp.group(5)) if m_mtp else None,
        "early_stops": int(m_mtp.group(6)) if m_mtp else 0,
        "avg_mtp_ms": float(m_mtp.group(7)) if m_mtp else None,
        "ngram_used": int(m_mtp.group(8)) if m_mtp else 0,
        "ngram_accepted": int(m_mtp.group(9)) if m_mtp else 0,
        "canp_tail_kept": int(m_canp.group(1)) if m_canp else 0,
        "canp_tail_skipped": int(m_canp.group(2)) if m_canp else 0,
        "canp_skip_pct": float(m_canp.group(3)) if m_canp else 0.0,
        "gen_sha256": sha,
        "grade_pass": bool(ok),
        "grade_note": str(note),
    }


def save(data: dict) -> None:
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUT_JSON)


def main() -> None:
    extra_names = sys.argv[1:]
    cfg_names = ["v2.1_k8_lru"] + [n for n in extra_names if n != "v2.1_k8_lru"]
    for n in cfg_names:
        if n not in FLAG_REGISTRY:
            raise ValueError(f"Unknown config: {n}")

    tok = SimpleBPE()
    items = {it["id"]: it for it in json.loads((EXAM / "exam_items.json").read_text())}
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
            "prompts": PROMPTS,
            "cycles": CYCLES,
            "configs": {n: FLAG_REGISTRY[n] for n in cfg_names},
        },
        "runs": [],
    }
    for n in cfg_names:
        data["meta"]["configs"][n] = FLAG_REGISTRY[n]

    done = {(r["item_id"], r["cycle"], r["config"]) for r in data["runs"]}
    for cycle in range(CYCLES):
        for p_idx, item_id in enumerate(PROMPTS):
            it = items[item_id]
            up, _ = format_prompt(it)
            pids = build_prompt_ids(tok, [("user", up)], think=False, system=None)
            tstr = ",".join(str(x) for x in pids)
            rot = (cycle + p_idx) % len(cfg_names)
            order = cfg_names[rot:] + cfg_names[:rot]
            print(f"\n=== cycle={cycle} prompt={item_id} order={order} ===", flush=True)
            for cname in order:
                if (item_id, cycle, cname) in done:
                    print(f"  [skip] {cname}", flush=True)
                    continue
                l1 = load_avg_1m()
                t0 = time.monotonic()
                out = subprocess.check_output(
                    COMMON + FLAG_REGISTRY[cname] + ["--tokens", tstr, "--gen", str(GEN_TOKS)],
                    text=True, stderr=subprocess.STDOUT,
                )
                wall = round(time.monotonic() - t0, 2)
                rec = parse_run(out, it, tok)
                rec.update({
                    "item_id": item_id, "cycle": cycle, "config": cname,
                    "load_avg_1m": l1, "wall_s": wall,
                })
                data["runs"].append(rec)
                done.add((item_id, cycle, cname))
                save(data)
                canp_s = f" skip={rec['canp_skip_pct']:.1f}%" if rec["canp_tail_kept"] + rec["canp_tail_skipped"] > 0 else ""
                print(
                    f"  {cname:14s} | {'PASS' if rec['grade_pass'] else 'FAIL'} | "
                    f"dec={rec['decode_tps']:.3f} ({rec['gen_toks']:3d}t) pf={rec['prefill_tps']:.2f} | "
                    f"hit={rec['lru_hit_pct']:.1f}% {rec['nvme_gib']:.2f}GiB{canp_s} | "
                    f"LRU={rec['lru_ms']:.1f} MOE={rec['moe_ms']:.1f} SUM={rec['sum_ms']:.1f} | "
                    f"acc={rec['mtp_acc_pct']:.1f}% t/st={rec['avg_toks_per_step']:.2f} load={l1:.2f} wall={wall:.1f}s",
                    flush=True,
                )

    summary = {"by_config": {}, "paired_vs_v2_1_k8_lru": {}}
    print("\n================ GATE 2 SUMMARY ================", flush=True)
    for cname in cfg_names:
        rs = [r for r in data["runs"] if r["config"] == cname]
        s = {
            "n": len(rs),
            "pass": sum(1 for r in rs if r["grade_pass"]),
            "median_decode_tps": round(statistics.median(r["decode_tps"] for r in rs), 4),
            "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs), 4),
            "median_prefill_tps": round(statistics.median(r["prefill_tps"] for r in rs), 4),
            "median_lru_hit_pct": round(statistics.median(r["lru_hit_pct"] for r in rs), 2),
            "median_nvme_gib": round(statistics.median(r["nvme_gib"] for r in rs), 3),
            "median_lru_ms": round(statistics.median(r["lru_ms"] for r in rs), 2),
            "median_moe_ms": round(statistics.median(r["moe_ms"] for r in rs), 2),
            "median_sum_ms": round(statistics.median(r["sum_ms"] for r in rs), 2),
            "median_mtp_acc_pct": round(statistics.median(r["mtp_acc_pct"] for r in rs if r["mtp_acc_pct"] is not None), 2),
            "median_avg_toks_per_step": round(statistics.median(r["avg_toks_per_step"] for r in rs if r["avg_toks_per_step"] is not None), 3),
            "median_canp_skip_pct": round(statistics.median(r["canp_skip_pct"] for r in rs), 2),
        }
        summary["by_config"][cname] = s
        print(
            f"  {cname:14s} | pass={s['pass']}/{s['n']} | dec_med={s['median_decode_tps']:.3f} mean={s['mean_decode_tps']:.3f} | "
            f"pf={s['median_prefill_tps']:.2f} | hit={s['median_lru_hit_pct']:.1f}% nvme={s['median_nvme_gib']:.2f}GiB "
            f"skip={s['median_canp_skip_pct']:.1f}% | LRU={s['median_lru_ms']:.1f} MOE={s['median_moe_ms']:.1f} "
            f"acc={s['median_mtp_acc_pct']:.1f}%",
            flush=True,
        )

    base = {(r["item_id"], r["cycle"]): r for r in data["runs"] if r["config"] == "v2.1_k8_lru"}
    for cname in cfg_names:
        if cname == "v2.1_k8_lru":
            continue
        ratios_dec, ratios_nvme, ratios_pf, wins = [], [], [], 0
        for r in data["runs"]:
            if r["config"] != cname:
                continue
            b = base.get((r["item_id"], r["cycle"]))
            if not b:
                continue
            rd = r["decode_tps"] / b["decode_tps"]
            rn = r["nvme_gib"] / b["nvme_gib"] if b["nvme_gib"] > 0 else 1.0
            rp = r["prefill_tps"] / b["prefill_tps"] if b["prefill_tps"] > 0 else 1.0
            ratios_dec.append(rd)
            ratios_nvme.append(rn)
            ratios_pf.append(rp)
            if rd > 1.0:
                wins += 1
        ps = {
            "n_pairs": len(ratios_dec),
            "wins": wins,
            "median_decode_speedup": round(statistics.median(ratios_dec), 4),
            "mean_decode_speedup": round(statistics.mean(ratios_dec), 4),
            "median_nvme_ratio": round(statistics.median(ratios_nvme), 4),
            "median_prefill_speedup": round(statistics.median(ratios_pf), 4),
        }
        summary["paired_vs_v2_1_k8_lru"][cname] = ps
        print(
            f"  PAIRED {cname:12s} vs v2.1_k8_lru: dec={ps['median_decode_speedup']:.3f}x (wins={ps['wins']}/{ps['n_pairs']}) | "
            f"nvme={ps['median_nvme_ratio']:.3f}x ({(ps['median_nvme_ratio']-1)*100:+.1f}%) | "
            f"pf={ps['median_prefill_speedup']:.3f}x",
            flush=True,
        )

    data["summary"] = summary
    save(data)


if __name__ == "__main__":
    main()
