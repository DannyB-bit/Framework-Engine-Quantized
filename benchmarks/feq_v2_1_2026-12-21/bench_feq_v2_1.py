#!/usr/bin/env python3
"""16-run rotated interleaved FEQ v2.1 benchmark (Spec-Shield LRU + prefill want_logits=2).

Compares on FEQ-NVQ2F-68 (dv65k_t4, adaptive MTP, ngram, io=16, --gen 128):
  - v2.1_nvq2f68_lru:        pure LRU
  - v2.1_nvq2f68_specshield: Spec-Shield LRU (12.5% unconfirmed spec-only cap; pure LRU for real tokens)

Also cross-checks exact SHA-256 parity & paired speed vs saved v2.0 `v2_dv65k_t4` runs.
Resume-safe: flushes JSON after every run.
"""
from __future__ import annotations
import hashlib, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

FEQ = Path(__file__).resolve().parents[2]
M = Path(os.environ.get("FEQ_MODEL_DIR", FEQ / "weights"))
EXAM = Path(os.environ.get("FEQ_EXAM_DIR", FEQ / "exam"))
BIN = FEQ / "feq" / "qmxy_qwen4_256"
OUT_JSON = Path(__file__).resolve().parent / "feq-v2_1-bench.json"
V2_JSON = FEQ / "benchmarks" / "feq_v2_2026-12-21" / "feq-v2-bench.json"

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
    "--gpu", "off", "--main-bhdr-k", "0",
    "--mtp-dir", str(M / "mtp_bhdr" / "qmxy_mtp_bhdr"),
    "--mtp-k", "8", "--bhdr-k", "0",
    "--draft-vocab", "65536", "--mtp-top-k", "4",
    "--adaptive-mtp", "--mtp-p-stop", "0.50", "--mtp-p-cum", "0.25",
    "--ngram-draft",
]

CFGS = [
    ("v2.1_nvq2f68_lru",        ["--lru-policy", "lru"]),
    ("v2.1_nvq2f68_specshield", ["--lru-policy", "slru"]),
]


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
    m_ids = re.search(r"GEN_IDS:\s+([-\d,]+)", out)
    if not (m_dec and m_pf and m_lru and m_pr and m_ids):
        raise RuntimeError(f"Failed to parse engine output:\n{out[-1200:]}")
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
        "gen_sha256": sha,
        "grade_pass": bool(ok),
        "grade_note": str(note),
    }


def save(data: dict) -> None:
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUT_JSON)


def main() -> None:
    tok = SimpleBPE()
    items = {it["id"]: it for it in json.loads((EXAM / "exam_items.json").read_text())}
    cfg_map = dict(CFGS)
    cfg_names = [c[0] for c in CFGS]

    v2_refs = {}
    if V2_JSON.exists():
        v2d = json.loads(V2_JSON.read_text())
        for r in v2d.get("runs", []):
            if r["config"] == "v2_dv65k_t4":
                v2_refs[(r["item_id"], r["cycle"])] = r

    if OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text())
    else:
        data = {
            "meta": {
                "date": "2026-12-21",
                "binary": "feq/qmxy_qwen4_256",
                "tier": "nvq2f68",
                "lru_mb": 1600,
                "threads": 2,
                "io_threads": 16,
                "gen_toks": GEN_TOKS,
                "think": False,
                "prompts": PROMPTS,
                "cycles": CYCLES,
                "configs": {k: v for k, v in CFGS},
            },
            "runs": [],
        }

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
                out = subprocess.check_output(COMMON + cfg_map[cname] + ["--tokens", tstr, "--gen", str(GEN_TOKS)],
                                              text=True, stderr=subprocess.STDOUT)
                wall = round(time.monotonic() - t0, 2)
                rec = parse_run(out, it, tok)
                ref = v2_refs.get((item_id, cycle))
                rec["exact_vs_v2_0"] = (rec["gen_sha256"] == ref["gen_sha256"]) if ref else None
                rec.update({
                    "item_id": item_id, "cycle": cycle, "config": cname,
                    "load_avg_1m": l1, "wall_s": wall,
                })
                data["runs"].append(rec)
                done.add((item_id, cycle, cname))
                save(data)
                gp = "PASS" if rec["grade_pass"] else "FAIL"
                ex = "EXACT" if rec["exact_vs_v2_0"] else ("DIFF" if rec["exact_vs_v2_0"] is False else "?")
                print(
                    f"  {cname:25s} | {gp} {ex:5s} | dec={rec['decode_tps']:.3f} ({rec['gen_toks']:3d}t) "
                    f"pf={rec['prefill_tps']:.2f} | hit={rec['lru_hit_pct']:.1f}% {rec['nvme_gib']:.2f}GiB | "
                    f"LRU={rec['lru_ms']:.1f} MOE={rec['moe_ms']:.1f} SUM={rec['sum_ms']:.1f} | "
                    f"acc={rec['mtp_acc_pct']:.1f}% t/st={rec['avg_toks_per_step']:.2f} load={l1:.2f} wall={wall:.1f}s",
                    flush=True,
                )

    summary = {"by_config": {}, "paired_specshield_vs_lru": {}, "paired_vs_v2_0": {}}
    print("\n================ SUMMARY ================", flush=True)
    for cname in cfg_names:
        rs = [r for r in data["runs"] if r["config"] == cname]
        s = {
            "n": len(rs),
            "pass": sum(1 for r in rs if r["grade_pass"]),
            "exact_vs_v2_0": sum(1 for r in rs if r.get("exact_vs_v2_0") is True),
            "median_decode_tps": round(statistics.median(r["decode_tps"] for r in rs), 4),
            "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs), 4),
            "median_prefill_tps": round(statistics.median(r["prefill_tps"] for r in rs), 4),
            "median_lru_hit_pct": round(statistics.median(r["lru_hit_pct"] for r in rs), 2),
            "median_nvme_gib": round(statistics.median(r["nvme_gib"] for r in rs), 3),
            "median_lru_ms": round(statistics.median(r["lru_ms"] for r in rs), 2),
            "median_moe_ms": round(statistics.median(r["moe_ms"] for r in rs), 2),
            "median_sum_ms": round(statistics.median(r["sum_ms"] for r in rs), 2),
            "median_mtp_acc_pct": round(statistics.median(r["mtp_acc_pct"] for r in rs), 2),
            "median_avg_toks_per_step": round(statistics.median(r["avg_toks_per_step"] for r in rs), 3),
        }
        summary["by_config"][cname] = s
        print(
            f"  {cname:25s} | pass={s['pass']}/{s['n']} exact_v2={s['exact_vs_v2_0']}/{s['n']} | "
            f"med_dec={s['median_decode_tps']:.3f} mean={s['mean_decode_tps']:.3f} "
            f"med_pf={s['median_prefill_tps']:.2f} | med_hit={s['median_lru_hit_pct']:.1f}% {s['median_nvme_gib']:.2f}GiB | "
            f"LRU={s['median_lru_ms']:.1f} MOE={s['median_moe_ms']:.1f} SUM={s['median_sum_ms']:.1f}",
            flush=True,
        )

    idx = {(r["item_id"], r["cycle"], r["config"]): r for r in data["runs"]}
    ratios_ss = [
        idx[(p, c, "v2.1_nvq2f68_specshield")]["decode_tps"] / idx[(p, c, "v2.1_nvq2f68_lru")]["decode_tps"]
        for c in range(CYCLES) for p in PROMPTS
        if (p, c, "v2.1_nvq2f68_specshield") in idx and (p, c, "v2.1_nvq2f68_lru") in idx
    ]
    summary["paired_specshield_vs_lru"] = {
        "n": len(ratios_ss),
        "median_ratio": round(statistics.median(ratios_ss), 4),
        "mean_ratio": round(statistics.mean(ratios_ss), 4),
        "min_ratio": round(min(ratios_ss), 4),
        "max_ratio": round(max(ratios_ss), 4),
        "wins": sum(1 for x in ratios_ss if x > 1.0),
    }
    print(f"  paired specshield / lru: med={summary['paired_specshield_vs_lru']['median_ratio']:.3f}x "
          f"wins={summary['paired_specshield_vs_lru']['wins']}/{len(ratios_ss)}", flush=True)

    for cname in cfg_names:
        rvs = [
            idx[(p, c, cname)]["decode_tps"] / v2_refs[(p, c)]["decode_tps"]
            for c in range(CYCLES) for p in PROMPTS
            if (p, c, cname) in idx and (p, c) in v2_refs
        ]
        pvs = [
            idx[(p, c, cname)]["prefill_tps"] / v2_refs[(p, c)]["prefill_tps"]
            for c in range(CYCLES) for p in PROMPTS
            if (p, c, cname) in idx and (p, c) in v2_refs
        ]
        if rvs:
            summary["paired_vs_v2_0"][cname] = {
                "n": len(rvs),
                "decode_median_ratio": round(statistics.median(rvs), 4),
                "decode_wins": sum(1 for x in rvs if x > 1.0),
                "prefill_median_ratio": round(statistics.median(pvs), 4),
                "prefill_wins": sum(1 for x in pvs if x > 1.0),
            }
            pv = summary["paired_vs_v2_0"][cname]
            print(f"  vs v2.0 ({cname}): dec_med={pv['decode_median_ratio']:.3f}x ({pv['decode_wins']}/{pv['n']}) "
                  f"| pf_med={pv['prefill_median_ratio']:.3f}x ({pv['prefill_wins']}/{pv['n']})", flush=True)

    data["summary"] = summary
    save(data)
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
