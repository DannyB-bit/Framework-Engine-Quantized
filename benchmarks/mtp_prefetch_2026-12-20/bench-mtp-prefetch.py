#!/usr/bin/env python3
"""Lever-1 + Lever-2 matrix on the 8 GiB VQ4_u5 default.

Lever 1 (MTP re-tune): bhdr-k 8->32 (draft shortlist recall), mtp-k 8->3
  (verify width), min-margin 1.5->0 (gate inverse test), nospec (MTP off).
Lever 2 (predictor prefetch): --prefetch-k 8 (next-layer router-guided
  async NVMe prefetch; lossless -- never alters routing).

base == exact exam COMMON: --mtp-k 8 --bhdr-k 8 --mtp-top-k 2
  --mtp-min-margin 1.5 --lru-mb 1600 --threads 2 --io-threads 8.

Design: 6 configs x 2 held-out prompts (ARC_C_1, GSM8K_1) x 2 cycles,
config order rotated per cycle, --gen 128, resume-safe (skips completed
(cycle,item,config)). run_one_ext is a FROZEN copy of run_exam.run_one
(2026-12-20) plus PROFILE + PREF line capture.
"""
import hashlib
import json
import os
import math
import re
import subprocess
import sys
import time
from pathlib import Path

F = Path(__file__).resolve().parents[2]
S = Path(__file__).resolve().parent
EXAM = Path(os.environ.get('FEQ_EXAM_DIR', F / 'exam'))
M = Path(os.environ.get('FEQ_MODEL_DIR', F / 'weights'))
ENGINE = Path(os.environ.get('FEQ_ENGINE_BIN', F / 'feq' / 'qmxy_qwen4_256'))
OUT = S / 'feq-mtp-prefetch-bench.json'
GEN_CAP = '128'
CYCLES = (1, 2)
assert ENGINE.exists(), f'missing engine binary {ENGINE}'
sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item, swap_used_mib, percentile


def run_one_ext(cmd, tok):
    """Frozen copy of run_exam.run_one + PROFILE/PREF capture."""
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

    # NEW: full PROFILE breakdown (ms/batch)
    m_prof = re.search(
        r"PROFILE \(ms/batch over (\d+)\): PLE=([\d.]+) HC=([\d.]+) LIN=([\d.]+)\(in=([\d.]+),cv=([\d.]+),dn=([\d.]+),out=([\d.]+)\) "
        r"FULL=([\d.]+) SH=([\d.]+) RT=([\d.]+) LRU=([\d.]+) MOE=([\d.]+) LM=([\d.]+) \| SUM=([\d.]+) ms", full_out)
    profile = {
        "batches": int(m_prof.group(1)), "ple": float(m_prof.group(2)), "hc": float(m_prof.group(3)),
        "lin": float(m_prof.group(4)), "full": float(m_prof.group(9)), "sh": float(m_prof.group(10)),
        "rt": float(m_prof.group(11)), "lru": float(m_prof.group(12)), "moe": float(m_prof.group(13)),
        "lm": float(m_prof.group(14)), "sum": float(m_prof.group(15)),
    } if m_prof else {}

    # NEW: prefetch predictor stats (only printed when --prefetch-k > 0)
    m_pref = re.search(r"PREF: hit=(\d+)/(\d+) \(([\d.]+)%\) issued=(\d+)", full_out)
    pref = {
        "hits": int(m_pref.group(1)), "cold_needed": int(m_pref.group(2)),
        "hit_pct": float(m_pref.group(3)), "issued": int(m_pref.group(4)),
    } if m_pref else {}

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
        "mtp": mtp, "lru": lru, "profile": profile, "pref": pref, "slots": slots,
        "maxrss_mib": round(maxrss_mib, 1), "swap_delta_mib": round(sw1 - sw0, 1),
        "text": text, "raw_gen_ids_count": len(gen_ids),
        "ended_eos": bool(gen_ids and gen_ids[-1] in (248046, 248044)),
    }


BASE5 = [str(ENGINE), str(M / 'q4_256'), str(M / 'kernel_a/qmxy_q4fwht_full40l'),
         str(M / 'engram_a/engram_q8_part_a'), str(M / 'engram_b/engram_q8_part_b')]
MTP_COMMON = ['--mtp-dir', str(M / 'mtp_bhdr/qmxy_mtp_bhdr'), '--mtp-k', '8', '--bhdr-k', '8',
              '--main-bhdr-k', '0', '--mtp-top-k', '2', '--mtp-min-margin', '1.5', '--gpu', 'off']
VQ4 = ['--vq4-dir', str(M / 'vq4_experts/qmxy_vq4_256_experts'), '--vq4-bits', '5']
# config name -> (use_mtp, extra_flags)
CONFIGS = {
    'base':  (True,  []),
    'nospec': (False, []),
    'b32':   (True,  ['--bhdr-k', '32']),
    'k3':    (True,  ['--mtp-k', '3']),
    'gate0': (True,  ['--mtp-min-margin', '0']),
    'pref8': (True,  ['--prefetch-k', '8']),
}
names = list(CONFIGS)
items = {i['id']: i for i in json.loads((EXAM / 'exam_items.json').read_text())}
rows = json.loads(OUT.read_text()) if OUT.exists() else []
done = {(r['cycle'], r['item'], r['config']) for r in rows}
for cycle in CYCLES:
    order = names[(cycle - 1) % len(names):] + names[:(cycle - 1) % len(names)]
    for item_id in ('ARC_C_1', 'GSM8K_1'):
        item = items[item_id]
        prompt, _ = format_prompt(item)
        tok = SimpleBPE()
        ids = build_prompt_ids(tok, [('user', prompt)], think=False, system=None)
        for mode in order:
            if (cycle, item_id, mode) in done:
                print('SKIP completed', cycle, item_id, mode, flush=True)
                continue
            use_mtp, extra = CONFIGS[mode]
            cmd = BASE5 + ['--tokens', ','.join(map(str, ids)), '--gen', GEN_CAP,
                           '--lru-mb', '1600', '--threads', '2', '--io-threads', '8']
            if use_mtp:
                cmd += MTP_COMMON
            cmd += VQ4 + extra
            print('RUN', cycle, item_id, mode, ' '.join(cmd[6:]), flush=True)
            result = run_one_ext(cmd, tok)
            passed, grade = grade_item(item, result['text']) if result['rc'] == 0 else (False, f"ENGINE_EXIT_{result['rc']}")
            rec = {'cycle': cycle, 'item': item_id, 'config': mode, 'gen_cap': int(GEN_CAP),
                   'flags': extra,
                   'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                   'text_sha256': hashlib.sha256(result['text'].encode()).hexdigest(),
                   'grade': grade, 'passed': passed, 'result': result}
            rows.append(rec)
            tmp = OUT.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=2))
            tmp.replace(OUT)
            r = result
            mtp_acc = r['mtp'].get('accept_pct', -1)
            prof = r['profile']
            print('DONE', cycle, item_id, mode, 'rc', r['rc'], 'dec', r['decode_tps'], 'tok', r['n_gen'],
                  'eos', r['ended_eos'], 'lru%', r['lru'].get('hit_rate_pct', -1), 'mtp%', mtp_acc,
                  'profLRU', prof.get('lru', -1), 'profMOE', prof.get('moe', -1), 'profSUM', prof.get('sum', -1),
                  'pref', r['pref'] or '-', 'rss', r['maxrss_mib'], 'swap', r['swap_delta_mib'], flush=True)
print('SAVED', OUT, len(rows), 'runs', flush=True)
