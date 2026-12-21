#!/usr/bin/env python3
"""M-NORM prefetch A/B on the FEQ-NVQ2F-68 tier (the published 2.651 t/s config).

Hypothesis: predicting next-layer experts from the HC-NORMalized mx (the representation
the router actually consumes), measured at 75-78% recall, lets async NVMe prefetch hide
enough expert-load latency to beat the 2.65 t/s decode baseline on the 8 GiB Intel Mac.

Design: 4 configs x 4 held-out prompts x 2 cycles, config order rotated per cycle,
--gen 128, resume-safe on (cycle,item,config). run_one_ext is a FROZEN copy of the
mtp_prefetch bench runner (full stdout capture + PROFILE/PREF/MTP/LRU telemetry).

Configs (all NVQ2F-68, --io-threads 12, --threads 2, --lru-mb 1600, --gpu off):
  base_mtp8   : MTP K=8 (published baseline, no prefetch)
  pref_mtp8   : MTP K=8 + --mnorm-prefetch 8
  base_nospec : no MTP, no prefetch
  pref_nospec : no MTP + --mnorm-prefetch 8
"""
import hashlib
import json
import os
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
OUT = S / 'feq-mnorm-prefetch-ab-32run.json'
GEN_CAP = '128'
CYCLES = (1, 2)
assert ENGINE.exists(), f'missing engine binary {ENGINE}'
sys.path.insert(0, str(EXAM))
from run_exam import format_prompt, SimpleBPE, build_prompt_ids, grade_item, swap_used_mib, percentile


def run_one_ext(cmd, tok):
    """Frozen copy of the mtp_prefetch bench runner: full stdout capture + telemetry."""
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
            elif b"\n" in buf:
                lines = buf.split(b"\n")
                buf = lines[-1]
                for ln in lines[:-1]:
                    raw_lines.append(ln.decode('utf-8', 'replace'))
        else:
            if ch == b',':
                if num_buf:
                    gen_ids.append(int(num_buf)); num_buf = ""
                    tok_times.append(time.monotonic() - t_start)
            elif ch.isdigit() or ch == b'-':
                num_buf += ch.decode()
            else:
                if num_buf:
                    gen_ids.append(int(num_buf)); num_buf = ""
                if ch == b'\n':
                    step_times.append(time.monotonic() - t_start)
    if num_buf:
        gen_ids.append(int(num_buf))
    rest = buf.decode('utf-8', 'replace')
    if rest.strip():
        raw_lines.append(rest)
    rc = proc.wait()
    rest_err = proc.stderr.read().decode('utf-8', 'replace') if proc.stderr else ""
    proc.stderr.close()
    total_s = time.monotonic() - t_start
    full_out = "\n".join(raw_lines)
    m_pre = re.search(r"PREFILL (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", full_out)
    n_prompt = int(m_pre.group(1)) if m_pre else 0
    prefill_s = float(m_pre.group(2)) if m_pre else 0.0
    prefill_tps = float(m_pre.group(3)) if m_pre else 0.0
    dec_toks = len([x for x in gen_ids if x not in (248046, 248044)])
    dec_s = (tok_times[-1] - tok_times[0]) if len(tok_times) >= 2 else 0.0
    decode_tps = dec_toks / dec_s if dec_s > 0 else 0.0
    tpot_ms = (dec_s / dec_toks * 1000.0) if dec_toks else 0.0
    m_mtp = re.search(r"MTP STATS:.*?acc=([\d.]+)%.*?tok/step=([\d.]+).*?draft=([\d.]+)ms", full_out)
    mtp = {"accept_pct": float(m_mtp.group(1)), "tok_per_step": float(m_mtp.group(2)),
           "draft_ms": float(m_mtp.group(3))} if m_mtp else {}
    m_lru = re.search(r"LRU STATS: hits=(\d+) misses=(\d+) \(hit_rate=([\d.]+)%\) nvme_read=([\d.]+) GiB", full_out)
    lru = {"hits": int(m_lru.group(1)), "misses": int(m_lru.group(2)),
           "hit_rate_pct": float(m_lru.group(3)), "nvme_gib": float(m_lru.group(4))} if m_lru else {}
    m_prof = re.search(
        r"PROFILE \(ms/batch over (\d+)\): PLE=([\d.]+) HC=([\d.]+) LIN=([\d.]+)\(in=([\d.]+),cv=([\d.]+),dn=([\d.]+),out=([\d.]+)\) "
        r"FULL=([\d.]+) SH=([\d.]+) RT=([\d.]+) LRU=([\d.]+) MOE=([\d.]+) LM=([\d.]+) \| SUM=([\d.]+) ms", full_out)
    profile = {
        "batches": int(m_prof.group(1)), "ple": float(m_prof.group(2)), "hc": float(m_prof.group(3)),
        "lin": float(m_prof.group(4)), "full": float(m_prof.group(9)), "sh": float(m_prof.group(10)),
        "rt": float(m_prof.group(11)), "lru": float(m_prof.group(12)), "moe": float(m_prof.group(13)),
        "lm": float(m_prof.group(14)), "sum": float(m_prof.group(15)),
    } if m_prof else {}
    m_pref = re.search(r"PREF: hit=(\d+)/(\d+) \(([\d.]+)%\) issued=(\d+)", full_out)
    pref = {"hits": int(m_pref.group(1)), "cold_needed": int(m_pref.group(2)),
            "hit_pct": float(m_pref.group(3)), "issued": int(m_pref.group(4))} if m_pref else {}
    m_rss = re.search(r"maxrss\s*=\s*([\d.]+)\s+MiB", full_out)
    maxrss_mib = float(m_rss.group(1)) if m_rss else 0.0
    m_slots = re.search(r"\((\d+)\s+LRU slots", full_out)
    slots = int(m_slots.group(1)) if m_slots else 0
    sw1 = swap_used_mib()
    wall_ttft_s = t_gen_start if t_gen_start is not None else (tok_times[0] if tok_times else total_s)
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    burst_steps_ms = [g for g in itls_ms if g >= 5.0]
    clean_ids = [x for x in gen_ids if x not in (248046, 248044)]
    text = tok.decode(clean_ids)
    return {
        "rc": rc, "stderr_tail": rest_err[-300:] if rc != 0 else "",
        "n_prompt": n_prompt, "n_gen": len(gen_ids), "decode_toks": dec_toks,
        "total_s": round(total_s, 3), "wall_ttft_s": round(wall_ttft_s, 3),
        "prefill_s": round(prefill_s, 3), "prefill_tps": round(prefill_tps, 3),
        "decode_s": round(dec_s, 3), "decode_tps": round(decode_tps, 3), "tpot_ms": round(tpot_ms, 2),
        "itl_p50_ms": round(percentile(itls_ms, 50), 2) if itls_ms else 0.0,
        "itl_p95_ms": round(percentile(itls_ms, 95), 2) if itls_ms else 0.0,
        "step_lat_p50_ms": round(percentile(burst_steps_ms, 50), 2) if burst_steps_ms else 0.0,
        "mtp": mtp, "lru": lru, "profile": profile, "pref": pref, "slots": slots,
        "maxrss_mib": round(maxrss_mib, 1), "swap_delta_mib": round(sw1 - sw0, 1),
        "text": text, "raw_gen_ids_count": len(gen_ids),
        "ended_eos": bool(gen_ids and gen_ids[-1] in (248046, 248044)),
    }


BASE5 = [str(ENGINE), str(M / 'q4_256'), str(M / 'kernel_a/qmxy_q4fwht_full40l'),
         str(M / 'engram_a/engram_q8_part_a'), str(M / 'engram_b/engram_q8_part_b')]
NVQ = ['--nvq2f68-dir', str(M / 'nvq2f68_experts')]
COMMON = ['--gpu', 'off', '--threads', '2', '--io-threads', '12', '--lru-mb', '1600', '--main-bhdr-k', '0']
MTP_COMMON = ['--mtp-dir', str(M / 'mtp_bhdr/qmxy_mtp_bhdr'), '--mtp-k', '8', '--bhdr-k', '8',
              '--mtp-top-k', '2', '--mtp-min-margin', '1.5']
# config name -> (use_mtp, extra_flags)
CONFIGS = {
    'base_mtp8':   (True,  []),
    'pref_mtp8':   (True,  ['--mnorm-prefetch', '8']),
    'base_nospec': (False, []),
    'pref_nospec': (False, ['--mnorm-prefetch', '8']),
}
names = list(CONFIGS)
items = {i['id']: i for i in json.loads((EXAM / 'exam_items.json').read_text())}
rows = json.loads(OUT.read_text()) if OUT.exists() else []
done = {(r['cycle'], r['item'], r['config']) for r in rows}
PROMPTS = ('ARC_C_1', 'GSM8K_1', 'HumanEval_0', 'MMLU_PRO_biology')
for cycle in CYCLES:
    order = names[(cycle - 1) % len(names):] + names[:(cycle - 1) % len(names)]
    for item_id in PROMPTS:
        item = items[item_id]
        prompt, _ = format_prompt(item)
        tok = SimpleBPE()
        ids = build_prompt_ids(tok, [('user', prompt)], think=False, system=None)
        for mode in order:
            if (cycle, item_id, mode) in done:
                print('SKIP completed', cycle, item_id, mode, flush=True)
                continue
            use_mtp, extra = CONFIGS[mode]
            cmd = BASE5 + ['--tokens', ','.join(map(str, ids)), '--gen', GEN_CAP] + COMMON + NVQ
            if use_mtp:
                cmd += MTP_COMMON
            cmd += extra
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
            prof = r['profile']
            print('DONE', cycle, item_id, mode, 'rc', r['rc'], 'dec', r['decode_tps'], 'tok', r['n_gen'],
                  'eos', r['ended_eos'], 'pass', passed, 'lru%', r['lru'].get('hit_rate_pct', -1),
                  'pref', r['pref'] or '-', 'profLRU', prof.get('lru', -1), 'profMOE', prof.get('moe', -1),
                  'profSUM', prof.get('sum', -1), 'rss', r['maxrss_mib'], 'swap', r['swap_delta_mib'], flush=True)
print('SAVED', OUT, len(rows), 'runs', flush=True)
