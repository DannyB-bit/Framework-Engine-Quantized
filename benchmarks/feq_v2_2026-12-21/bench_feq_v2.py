#!/usr/bin/env python3
"""Full 4-prompt x 2-cycle rotated interleaved FEQ v2.0 benchmark.

Compares:
  - v1_old_base:  LRU, io=12, MTP K=8, bhdr=8, top-k=2, min-margin=1.5
  - v2_nospec:    SLRU, io=16, no MTP (exact reference)
  - v2_dv49k_t2:  SLRU, io=16, MTP K=8, bhdr=0, draft-vocab=49152, top-k=2, adaptive, ngram
  - v2_dv65k_t4:  SLRU, io=16, MTP K=8, bhdr=0, draft-vocab=65536, top-k=4, adaptive, ngram

Resume-safe: flushes JSON after every run.
"""
from __future__ import annotations
import hashlib, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

FEQ = Path(__file__).resolve().parents[2]
M = Path(os.environ.get("FEQ_MODEL_DIR", FEQ / "weights"))
EXAM = Path(os.environ.get("FEQ_EXAM_DIR", FEQ / "exam"))
BIN = FEQ / "feq" / "qmxy_qwen4_256"
OUT_JSON = Path(__file__).resolve().parent / "feq-v2-bench.json"

sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item

PROMPTS = ["ARC_C_1", "GSM8K_1", "MMLU_PRO_biology", "HumanEval_0"]
CYCLES = 2
GEN_TOKS = 128

BASE = [
    str(BIN),
    str(M / "q4_256"),
    str(M / "kernel_a" / "qmxy_q4fwht_full40l"),
    str(M / "engram_a" / "engram_q8_part_a"),
    str(M / "engram_b" / "engram_q8_part_b"),
    "--nvq2f68-dir", str(M / "nvq2f68_experts"),
    "--lru-mb", "1600", "--threads", "2", "--gpu", "off", "--main-bhdr-k", "0",
]
MTP = ["--mtp-dir", str(M / "mtp_bhdr" / "qmxy_mtp_bhdr")]

CFGS = [
    ("v1_old_base", ["--lru-policy", "lru",  "--io-threads", "12"] + MTP + [
        "--mtp-k", "8", "--bhdr-k", "8", "--mtp-top-k", "2", "--mtp-min-margin", "1.5"
    ]),
    ("v2_nospec",   ["--lru-policy", "slru", "--io-threads", "16"]),
    ("v2_dv49k_t2", ["--lru-policy", "slru", "--io-threads", "16"] + MTP + [
        "--mtp-k", "8", "--bhdr-k", "0", "--draft-vocab", "49152", "--mtp-top-k", "2",
        "--adaptive-mtp", "--mtp-p-stop", "0.50", "--mtp-p-cum", "0.25", "--ngram-draft"
    ]),
    ("v2_dv65k_t4", ["--lru-policy", "slru", "--io-threads", "16"] + MTP + [
        "--mtp-k", "8", "--bhdr-k", "0", "--draft-vocab", "65536", "--mtp-top-k", "4",
        "--adaptive-mtp", "--mtp-p-stop", "0.50", "--mtp-p-cum", "0.25", "--ngram-draft"
    ]),
]


def load_avg_1m() -> float:
    try:
        return round(os.getloadavg()[0], 2)
    except Exception:
        return -1.0


def parse_run(out: str, item: dict, tok: SimpleBPE, ref_sha: str | None, ref_ids: list[str] | None) -> dict:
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
    ids_str = raw_ids.split(",")
    ids = [int(x) for x in ids_str if int(x) not in (248044, 248046)]
    ok, note = grade_item(item, tok.decode(ids))
    exact = None
    diff_at = None
    if ref_sha is not None:
        exact = (sha == ref_sha)
        if not exact and ref_ids is not None:
            diff_at = next(
                (i for i, (a, b) in enumerate(zip(ref_ids, ids_str)) if a != b),
                min(len(ref_ids), len(ids_str)),
            )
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
        "exact_vs_nospec": exact,
        "diff_at": diff_at,
        "grade_pass": bool(ok),
        "grade_note": str(note),
        "_raw_ids": raw_ids,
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

    if OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text())
    else:
        data = {
            "meta": {
                "date": "2026-12-21",
                "binary": str(BIN),
                "model_tier": "nvq2f68",
                "lru_mb": 1600,
                "threads": 2,
                "gen_toks": GEN_TOKS,
                "think": False,
                "prompts": PROMPTS,
                "cycles": CYCLES,
                "configs": {k: v for k, v in CFGS},
            },
            "refs": {},
            "runs": [],
        }

    done = {(r["item_id"], r["cycle"], r["config"]) for r in data["runs"]}
    refs: dict[str, tuple[str, list[str]]] = {
        k: (v["sha256"], v["raw_ids"].split(",")) for k, v in data.get("refs", {}).items()
    }

    for cycle in range(CYCLES):
        for p_idx, item_id in enumerate(PROMPTS):
            it = items[item_id]
            up, _ = format_prompt(it)
            pids = build_prompt_ids(tok, [("user", up)], think=False, system=None)
            tstr = ",".join(str(x) for x in pids)
            rot = (cycle * 2 + p_idx) % len(cfg_names)
            order = cfg_names[rot:] + cfg_names[:rot]
            print(f"\n=== cycle={cycle} prompt={item_id} order={order} ===", flush=True)
            for cname in order:
                if (item_id, cycle, cname) in done:
                    print(f"  [skip] {cname}", flush=True)
                    continue
                l1 = load_avg_1m()
                t0 = time.monotonic()
                cmd = BASE + cfg_map[cname] + ["--tokens", tstr, "--gen", str(GEN_TOKS)]
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
                wall = round(time.monotonic() - t0, 2)
                ref_sha, ref_ids = refs.get(item_id, (None, None))
                rec = parse_run(out, it, tok, ref_sha, ref_ids)
                raw_ids = rec.pop("_raw_ids")
                if cname == "v2_nospec" and item_id not in refs:
                    refs[item_id] = (rec["gen_sha256"], raw_ids.split(","))
                    data["refs"][item_id] = {"sha256": rec["gen_sha256"], "raw_ids": raw_ids}
                    rec["exact_vs_nospec"] = True
                    rec["diff_at"] = None
                    # Retroactively fill exactness for earlier runs of this prompt
                    for prev in data["runs"]:
                        if prev["item_id"] == item_id and prev["exact_vs_nospec"] is None:
                            prev["exact_vs_nospec"] = (prev["gen_sha256"] == rec["gen_sha256"])
                rec.update({
                    "item_id": item_id,
                    "cycle": cycle,
                    "config": cname,
                    "load_avg_1m": l1,
                    "wall_s": wall,
                })
                data["runs"].append(rec)
                done.add((item_id, cycle, cname))
                save(data)
                ex_s = "EXACT" if rec["exact_vs_nospec"] else (
                    f"diff@{rec['diff_at']}" if rec["exact_vs_nospec"] is False else "pending"
                )
                acc_s = f"{rec['mtp_acc_pct']:.1f}%" if rec["mtp_acc_pct"] is not None else "-"
                tps_step_s = f"{rec['avg_toks_per_step']:.2f}" if rec["avg_toks_per_step"] is not None else "-"
                print(
                    f"  {cname:12s} | {'PASS' if rec['grade_pass'] else 'FAIL'} ({ex_s:8s}) | "
                    f"dec={rec['decode_tps']:.3f} t/s ({rec['gen_toks']}t) pf={rec['prefill_tps']:.2f} | "
                    f"hit={rec['lru_hit_pct']:.1f}% {rec['nvme_gib']:.2f}GiB | "
                    f"LRU={rec['lru_ms']:.1f} MOE={rec['moe_ms']:.1f} SUM={rec['sum_ms']:.1f} | "
                    f"acc={acc_s} t/st={tps_step_s} ng={rec['ngram_used']}/{rec['ngram_accepted']} "
                    f"load={l1:.2f} wall={wall:.1f}s",
                    flush=True,
                )

    # Final retroactive exactness pass (in case v2_nospec ran after others)
    for r in data["runs"]:
        if r["item_id"] in refs and r["exact_vs_nospec"] is None:
            r["exact_vs_nospec"] = (r["gen_sha256"] == refs[r["item_id"]][0])

    # Summarize
    summary = {"by_config": {}, "paired_vs_v1": {}, "paired_vs_nospec": {}}
    print("\n================ SUMMARY ================", flush=True)
    for cname in cfg_names:
        rs = [r for r in data["runs"] if r["config"] == cname]
        if not rs:
            continue
        acc_vals = [r["mtp_acc_pct"] for r in rs if r["mtp_acc_pct"] is not None]
        tst_vals = [r["avg_toks_per_step"] for r in rs if r["avg_toks_per_step"] is not None]
        mtp_vals = [r["avg_mtp_ms"] for r in rs if r["avg_mtp_ms"] is not None]
        s = {
            "n": len(rs),
            "pass": sum(1 for r in rs if r["grade_pass"]),
            "exact_vs_nospec": sum(1 for r in rs if r["exact_vs_nospec"] is True),
            "median_decode_tps": round(statistics.median(r["decode_tps"] for r in rs), 4),
            "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs), 4),
            "median_prefill_tps": round(statistics.median(r["prefill_tps"] for r in rs), 4),
            "median_lru_ms": round(statistics.median(r["lru_ms"] for r in rs), 2),
            "median_moe_ms": round(statistics.median(r["moe_ms"] for r in rs), 2),
            "median_sum_ms": round(statistics.median(r["sum_ms"] for r in rs), 2),
            "median_lru_hit_pct": round(statistics.median(r["lru_hit_pct"] for r in rs), 2),
            "median_nvme_gib": round(statistics.median(r["nvme_gib"] for r in rs), 3),
            "median_mtp_acc_pct": round(statistics.median(acc_vals), 2) if acc_vals else None,
            "median_avg_toks_per_step": round(statistics.median(tst_vals), 3) if tst_vals else None,
            "median_avg_mtp_ms": round(statistics.median(mtp_vals), 2) if mtp_vals else None,
            "total_ngram_used": sum(r["ngram_used"] for r in rs),
            "total_ngram_accepted": sum(r["ngram_accepted"] for r in rs),
        }
        summary["by_config"][cname] = s
        print(
            f"  {cname:12s} | n={s['n']} pass={s['pass']}/{s['n']} exact={s['exact_vs_nospec']}/{s['n']} | "
            f"med_dec={s['median_decode_tps']:.3f} mean_dec={s['mean_decode_tps']:.3f} "
            f"med_pf={s['median_prefill_tps']:.2f} | med_hit={s['median_lru_hit_pct']:.1f}% "
            f"med_acc={s['median_mtp_acc_pct']} med_t/st={s['median_avg_toks_per_step']} "
            f"med_mtp={s['median_avg_mtp_ms']}ms ng={s['total_ngram_used']}/{s['total_ngram_accepted']}",
            flush=True,
        )

    idx = {(r["item_id"], r["cycle"], r["config"]): r for r in data["runs"]}
    for cname in cfg_names:
        if cname == "v1_old_base":
            continue
        ratios_v1 = []
        ratios_ns = []
        for c in range(CYCLES):
            for p in PROMPTS:
                rc = idx.get((p, c, cname))
                r1 = idx.get((p, c, "v1_old_base"))
                rn = idx.get((p, c, "v2_nospec"))
                if rc and r1:
                    ratios_v1.append(rc["decode_tps"] / r1["decode_tps"])
                if rc and rn and cname != "v2_nospec":
                    ratios_ns.append(rc["decode_tps"] / rn["decode_tps"])
        if ratios_v1:
            summary["paired_vs_v1"][cname] = {
                "n": len(ratios_v1),
                "median_ratio": round(statistics.median(ratios_v1), 4),
                "mean_ratio": round(statistics.mean(ratios_v1), 4),
                "min_ratio": round(min(ratios_v1), 4),
                "max_ratio": round(max(ratios_v1), 4),
                "wins": sum(1 for x in ratios_v1 if x > 1.0),
                "ratios": [round(x, 4) for x in ratios_v1],
            }
            pv = summary["paired_vs_v1"][cname]
            print(
                f"  paired {cname:12s} / v1_old_base: med={pv['median_ratio']:.3f}x "
                f"mean={pv['mean_ratio']:.3f}x min={pv['min_ratio']:.3f}x max={pv['max_ratio']:.3f}x "
                f"wins={pv['wins']}/{pv['n']}",
                flush=True,
            )
        if ratios_ns:
            summary["paired_vs_nospec"][cname] = {
                "n": len(ratios_ns),
                "median_ratio": round(statistics.median(ratios_ns), 4),
                "mean_ratio": round(statistics.mean(ratios_ns), 4),
                "min_ratio": round(min(ratios_ns), 4),
                "max_ratio": round(max(ratios_ns), 4),
                "wins": sum(1 for x in ratios_ns if x > 1.0),
            }
            pn = summary["paired_vs_nospec"][cname]
            print(
                f"  paired {cname:12s} / v2_nospec  : med={pn['median_ratio']:.3f}x "
                f"mean={pn['mean_ratio']:.3f}x min={pn['min_ratio']:.3f}x max={pn['max_ratio']:.3f}x "
                f"wins={pn['wins']}/{pn['n']}",
                flush=True,
            )

    data["summary"] = summary
    save(data)
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
