#!/usr/bin/env python3
"""Standalone interleaved A/B benchmark + accuracy check:
VQ4_256 u5 vs FEQ-NVQ2F-68 (both MTP K=8 and nospec).

Uses exact run_exam.py prompt formatting, SimpleBPE tokenizer, and grading.
Resume-safe: skips completed (cycle, item, config) tuples.
"""
import json, re, statistics, subprocess, sys, time
from pathlib import Path

FEQ = Path("/Users/dannybouldiez/.gemini/antigravity/scratch/Framework-Engine-Quantized")
EXAM = Path("/Users/dannybouldiez/.gemini/antigravity/brain/bf51ed4d-56aa-48de-86e6-cb9dbe59c299/scratch/qwen4_exam")
M = Path("/Users/dannybouldiez/.gemini/antigravity/scratch/qwen4-model")
BIN = FEQ / "feq" / "qmxy_qwen4_256"
OUT_DIR = FEQ / "benchmarks" / "nvq2f68_2026-12-20"
OUT_JSON = OUT_DIR / "feq-nvq2f68-bench.json"

sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item, swap_used_mib, percentile

BASE_ARGS = [
    str(BIN),
    str(M / "q4_256"),
    str(M / "kernel_a" / "qmxy_q4fwht_full40l"),
    str(M / "engram_a" / "engram_q8_part_a"),
    str(M / "engram_b" / "engram_q8_part_b"),
    "--lru-mb", "1600",
    "--threads", "2",
    "--gpu", "off",
    "--main-bhdr-k", "0",
]
MTP_ARGS = ["--mtp-dir", str(M / "mtp_bhdr" / "qmxy_mtp_bhdr"), "--mtp-k", "8", "--bhdr-k", "8", "--mtp-top-k", "2", "--mtp-min-margin", "1.5"]

CONFIGS = [
    ("vq4_mtp8_q8",  ["--vq4-dir", str(M / "vq4_experts" / "qmxy_vq4_256_experts"), "--vq4-bits", "5", "--io-threads", "8"] + MTP_ARGS),
    ("vq4_mtp8_q12", ["--vq4-dir", str(M / "vq4_experts" / "qmxy_vq4_256_experts"), "--vq4-bits", "5", "--io-threads", "12"] + MTP_ARGS),
    ("vq4_nospec",   ["--vq4-dir", str(M / "vq4_experts" / "qmxy_vq4_256_experts"), "--vq4-bits", "5", "--io-threads", "8"]),
    ("nvq_mtp8_q12", ["--nvq2f68-dir", str(M / "nvq2f68_experts"), "--io-threads", "12"] + MTP_ARGS),
    ("nvq_nospec",   ["--nvq2f68-dir", str(M / "nvq2f68_experts"), "--io-threads", "12"]),
]

ITEM_IDS = ["ARC_C_1", "GSM8K_1", "HumanEval_0", "MMLU_PRO_biology"]
CYCLES = (1, 2)
GEN_CAP = "160"


def run_one_ext(cmd, tok):
    sw0 = swap_used_mib()
    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, bufsize=0)
    assert proc.stdout is not None and proc.stderr is not None
    buf = b""
    in_gen = False
    num_buf = ""
    raw_lines = []
    gen_ids = []
    tok_times = []
    t_gen_start = None
    step_times = []
    while True:
        ch = proc.stdout.read(1)
        if not ch:
            break
        if not in_gen:
            buf += ch
            if buf.endswith(b"GEN_IDS: "):
                in_gen = True
                t_gen_start = time.monotonic() - t_start
                buf = b""
            elif ch == b"\n":
                raw_lines.append(buf.decode("utf-8", errors="replace").strip())
                buf = b""
        else:
            c = ch.decode("ascii", errors="ignore")
            if c.isdigit() or c == "-":
                num_buf += c
            elif c == ",":
                if num_buf:
                    now_t = time.monotonic() - t_start
                    gen_ids.append(int(num_buf))
                    tok_times.append(t_gen_start if (len(gen_ids) == 1 and t_gen_start is not None) else now_t)
                    if len(gen_ids) > 1 and (not step_times or (now_t - step_times[-1]) >= 0.005):
                        step_times.append(now_t)
                    num_buf = ""
            elif c == "\n":
                if num_buf:
                    now_t = time.monotonic() - t_start
                    gen_ids.append(int(num_buf))
                    tok_times.append(t_gen_start if (len(gen_ids) == 1 and t_gen_start is not None) else now_t)
                    if len(gen_ids) > 1 and (not step_times or (now_t - step_times[-1]) >= 0.005):
                        step_times.append(now_t)
                    num_buf = ""
                in_gen = False
                buf = b""
    if in_gen and num_buf:
        gen_ids.append(int(num_buf))
        tok_times.append(time.monotonic() - t_start)
    rest_err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    total_s = time.monotonic() - t_start
    sw1 = swap_used_mib()
    full_out = "\n".join(raw_lines)

    m_pre = re.search(r"PREFILL\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+\(([\d.]+)\s+tok/s\)\s+->\s+first_tok=(-?\d+)\s+\(logit=([-\d.]+)\)", full_out)
    n_prompt = int(m_pre.group(1)) if m_pre else 0
    prefill_s = float(m_pre.group(2)) if m_pre else 0.0
    prefill_tps = float(m_pre.group(3)) if m_pre else 0.0

    m_dec = re.search(r"DECODE\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+->\s+([\d.]+)\s+tok/s\s+\(avg\s+([\d.]+)\s+ms/tok\)", full_out)
    dec_toks = int(m_dec.group(1)) if m_dec else 0
    dec_s = float(m_dec.group(2)) if m_dec else 0.0
    dec_tps = float(m_dec.group(3)) if m_dec else 0.0
    tpot_ms = float(m_dec.group(4)) if m_dec else 0.0

    m_mtp = re.search(r"steps=(\d+)\s+drafted=(\d+)\s+accepted=(\d+)\s+\(([\d.]+)%\)\s+avg_toks/step=([\d.]+)\s+early_stops=(\d+)\s+\|\s+avg_mtp=([\d.]+)\s+ms", full_out)
    mtp = {
        "steps": int(m_mtp.group(1)), "drafted": int(m_mtp.group(2)), "accepted": int(m_mtp.group(3)),
        "accept_pct": float(m_mtp.group(4)), "avg_toks_per_step": float(m_mtp.group(5)),
        "early_stops": int(m_mtp.group(6)), "avg_mtp_ms": float(m_mtp.group(7)),
    } if m_mtp else {}

    m_lru = re.search(r"hits=(\d+)\s+misses=(\d+)\s+\(hit_rate=([\d.]+)%\)\s+nvme_read=([\d.]+)\s+GiB\s+cap=([\d.]+)\s+MiB", full_out)
    lru = {
        "hits": int(m_lru.group(1)), "misses": int(m_lru.group(2)),
        "hit_rate_pct": float(m_lru.group(3)), "nvme_read_gib": float(m_lru.group(4)), "cap_mib": float(m_lru.group(5)),
    } if m_lru else {}

    m_prof = re.search(
        r"PROFILE \(ms/batch over (\d+)\): PLE=([\d.]+) HC=([\d.]+) LIN=([\d.]+)\(in=([\d.]+),cv=([\d.]+),dn=([\d.]+),out=([\d.]+)\) "
        r"FULL=([\d.]+) SH=([\d.]+) RT=([\d.]+) LRU=([\d.]+) MOE=([\d.]+) LM=([\d.]+) \| SUM=([\d.]+) ms", full_out)
    profile = {
        "batches": int(m_prof.group(1)), "ple": float(m_prof.group(2)), "hc": float(m_prof.group(3)),
        "lin": float(m_prof.group(4)), "lin_in": float(m_prof.group(5)), "lin_cv": float(m_prof.group(6)),
        "lin_dn": float(m_prof.group(7)), "lin_out": float(m_prof.group(8)),
        "full": float(m_prof.group(9)), "sh": float(m_prof.group(10)),
        "rt": float(m_prof.group(11)), "lru": float(m_prof.group(12)), "moe": float(m_prof.group(13)),
        "lm": float(m_prof.group(14)), "sum": float(m_prof.group(15)),
    } if m_prof else {}

    m_rss = re.search(r"maxrss\s*=\s*([\d.]+)\s+MiB", full_out)
    maxrss_mib = float(m_rss.group(1)) if m_rss else 0.0
    m_slots = re.search(r"\((\d+)\s+LRU slots", full_out)
    slots = int(m_slots.group(1)) if m_slots else 0

    wall_ttft_s = t_gen_start if t_gen_start is not None else (tok_times[0] if tok_times else total_s)
    load_s = max(0.0, wall_ttft_s - prefill_s)
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    burst_steps_ms = [g for g in itls_ms if g >= 5.0]
    clean_ids = [x for x in gen_ids if x not in (248046, 248044)]
    text = tok.decode(clean_ids)
    return {
        "rc": rc,
        "stderr_tail": rest_err[-300:] if rc != 0 else "",
        "n_prompt": n_prompt, "n_gen": len(gen_ids), "decode_toks": dec_toks,
        "total_s": round(total_s, 3), "load_s": round(load_s, 3), "wall_ttft_s": round(wall_ttft_s, 3),
        "prefill_s": round(prefill_s, 3), "prefill_tps": round(prefill_tps, 3),
        "decode_s": round(dec_s, 3), "decode_tps": round(dec_tps, 3), "tpot_ms": round(tpot_ms, 2),
        "itl_mean_ms": round(sum(itls_ms) / len(itls_ms), 2) if itls_ms else 0.0,
        "itl_p50_ms": round(percentile(itls_ms, 50), 2),
        "itl_p95_ms": round(percentile(itls_ms, 95), 2),
        "step_lat_p50_ms": round(percentile(burst_steps_ms, 50), 2),
        "step_lat_p95_ms": round(percentile(burst_steps_ms, 95), 2),
        "mtp": mtp, "lru": lru, "profile": profile, "slots": slots,
        "maxrss_mib": round(maxrss_mib, 1), "swap_delta_mib": round(sw1 - sw0, 1),
        "text": text, "raw_gen_ids_count": len(gen_ids),
        "ended_eos": bool(gen_ids and gen_ids[-1] in (248046, 248044)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = SimpleBPE()
    items_all = {it["id"]: it for it in json.loads((EXAM / "exam_items.json").read_text(encoding="utf-8"))}
    items = [items_all[i] for i in ITEM_IDS]
    rows = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else []
    done = {(r["cycle"], r["item"], r["config"]) for r in rows}

    for cyc in CYCLES:
        rot = CONFIGS[(cyc - 1) % len(CONFIGS):] + CONFIGS[:(cyc - 1) % len(CONFIGS)]
        for it in items:
            user_prompt, _ = format_prompt(it)
            pids = build_prompt_ids(tok, [("user", user_prompt)], think=False, system=None)
            tok_str = ",".join(str(x) for x in pids)
            for cname, cflags in rot:
                key = (cyc, it["id"], cname)
                if key in done:
                    continue
                cmd = BASE_ARGS + cflags + ["--tokens", tok_str, "--gen", GEN_CAP]
                res = run_one_ext(cmd, tok)
                ok, gnote = grade_item(it, res["text"]) if res["rc"] == 0 else (False, f"EXIT_{res['rc']}")
                rec = {"cycle": cyc, "item": it["id"], "config": cname, "passed": ok, "grade": gnote, "result": res}
                rows.append(rec)
                done.add(key)
                OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                prof = res.get("profile") or {}
                print(
                    f"c{cyc} {it['id']:16s} {cname:10s} | {'PASS' if ok else 'FAIL'} ({gnote:16s}) | "
                    f"dec={res['decode_tps']:5.3f} t/s | pf={res['prefill_tps']:4.2f} | "
                    f"MOE={prof.get('moe', -1):5.1f} LRU={prof.get('lru', -1):5.1f} SUM={prof.get('sum', -1):5.1f} | "
                    f"gen={res['n_gen']} eos={res['ended_eos']}",
                    flush=True,
                )

    print("\n=== SUMMARY ===")
    for cname, _ in CONFIGS:
        sub = [r for r in rows if r["config"] == cname]
        if not sub:
            continue
        tps = [r["result"]["decode_tps"] for r in sub]
        moes = [r["result"]["profile"]["moe"] for r in sub if r["result"].get("profile")]
        lrus = [r["result"]["profile"]["lru"] for r in sub if r["result"].get("profile")]
        sums = [r["result"]["profile"]["sum"] for r in sub if r["result"].get("profile")]
        pfs = [r["result"]["prefill_tps"] for r in sub]
        passed = sum(1 for r in sub if r["passed"])
        print(
            f"{cname:10s}: pass={passed}/{len(sub)} | dec_med={statistics.median(tps):.3f} mean={statistics.mean(tps):.3f} "
            f"[{min(tps):.3f}-{max(tps):.3f}] | pf_med={statistics.median(pfs):.2f} | "
            f"MOE_med={statistics.median(moes):.1f} LRU_med={statistics.median(lrus):.1f} SUM_med={statistics.median(sums):.1f}"
        )


if __name__ == "__main__":
    main()
