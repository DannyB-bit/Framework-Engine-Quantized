#!/usr/bin/env python3
"""Shadow-only early next-router recall on the *real* FEQ-NVQ2F-68 weights.
No prefetch flag. Results persist per run; the original binary/weights are untouched.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

F = Path(__file__).resolve().parents[2]
M = Path(os.environ.get('FEQ_MODEL_DIR', F / 'weights'))
E = Path(os.environ.get('FEQ_EXAM_DIR', F / 'exam'))
BIN = Path(os.environ.get('FEQ_PROBE_BIN', F / 'feq' / 'qmxy_qwen4_256'))
sys.path.insert(0, str(E))
from run_exam import SimpleBPE, format_prompt, build_prompt_ids
ITEMS = ['ARC_C_1', 'GSM8K_1', 'HumanEval_0', 'MMLU_PRO_biology']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-modes', action='store_true', help='Run both no-spec and gated MTP K=8')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'lookahead-shared-2026-12-20.json')
    args = parser.parse_args()
    out = args.out
    all_items = {r['id']:r for r in json.loads((E/'exam_items.json').read_text())}
    tok = SimpleBPE()
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r['item'], r['mode']) for r in rows}
    for item in ITEMS:
        question, _ = format_prompt(all_items[item])
        ids = build_prompt_ids(tok, [('user', question)], think=False, system=None)
        for mode in (('nospec', 'mtp8') if args.all_modes else ('nospec',)):
            if (item, mode) in done:
                continue
            cmd = [str(BIN), str(M/'q4_256'), str(M/'kernel_a/qmxy_q4fwht_full40l'),
                   str(M/'engram_a/engram_q8_part_a'), str(M/'engram_b/engram_q8_part_b'),
                   '--nvq2f68-dir', str(M/'nvq2f68_experts'), '--gpu', 'off',
                   '--threads', '2', '--io-threads', '12', '--lru-mb', '1600',
                   '--tokens', ','.join(map(str, ids)), '--gen', '80', '--lookahead-probe']
            if mode == 'mtp8':
                cmd += ['--mtp-dir', str(M/'mtp_bhdr/qmxy_mtp_bhdr'), '--mtp-k', '8',
                        '--bhdr-k', '8', '--mtp-top-k', '2', '--mtp-min-margin', '1.5']
            start = time.monotonic()
            print('RUN',item,mode,'prompt_tokens',len(ids),flush=True)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            except subprocess.TimeoutExpired:
                print('TIMEOUT',item,mode,flush=True)
                continue
            m = re.search(r'LOOKAHEAD decode: routes=(\d+) early_mx=(\d+) late_avg=(\d+) '
                          r'early_cold=(\d+)/(\d+) unique_early=(\d+)/(\d+)',p.stdout)
            alt = re.search(r'LOOKAHEAD_PREAVG decode: routes=(\d+) hits=(\d+)',p.stdout)
            shared = re.search(r'LOOKAHEAD_SHARED decode: routes=(\d+) hits=(\d+) cold=(\d+)/(\d+)',p.stdout)
            layers = [(int(a),int(b),int(c)) for a,b,c in re.findall(r'LOOKAHEAD L(\d+): (\d+)/(\d+)',p.stdout)]
            rec = {'item':item,'mode':mode,'rc':p.returncode,'wall_s':round(time.monotonic()-start,2),
                   'prompt_tokens':len(ids), 'probe':list(map(int,m.groups())) if m else None,
                   'preavg':list(map(int,alt.groups())) if alt else None,
                   'shared':list(map(int,shared.groups())) if shared else None,
                   'layers':layers, 'stderr_tail':p.stderr[-700:] if p.returncode else '',
                   'decode':re.search(r'DECODE .*',p.stdout).group(0) if 'DECODE ' in p.stdout else None,
                   'lru':re.search(r'LRU STATS: .*',p.stdout).group(0) if 'LRU STATS:' in p.stdout else None}
            rows.append(rec)
            out.write_text(json.dumps(rows,indent=2))
            if m:
                n,h,late,cold,ct,uniq,ut=rec['probe']
                print('DONE',item,mode,'rc',p.returncode,'early',round(100*h/n,2),'preavg',round(100*rec['preavg'][1]/n,2) if rec['preavg'] else None,'late',round(100*late/n,2),
                      'shared',round(100*rec['shared'][1]/n,2) if rec['shared'] else None,
                      'cold',round(100*cold/ct,2) if ct else '-',
                      'shared_cold',round(100*rec['shared'][2]/ct,2) if ct and rec['shared'] else None,
                      'unique',round(100*uniq/ut,2),
                      'n',n,'wall',rec['wall_s'],flush=True)
            else:
                print('ERR',item,mode,'rc',p.returncode,'tail',p.stderr[-250:],flush=True)
    print('SAVED',out,'rows',len(rows),flush=True)

if __name__=='__main__': main()
