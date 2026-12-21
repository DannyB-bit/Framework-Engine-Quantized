#!/usr/bin/env python3
"""M-NORM-END router-prediction recall — the HC-normalized representation the router actually consumes.
Shadow-only; no I/O issued. Reports top-1/2/4/8 + unique recall vs actual next-layer top-8."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
F = Path(__file__).resolve().parents[2]
E = Path(os.environ.get('FEQ_EXAM_DIR', F / 'exam'))
M = Path(os.environ.get('FEQ_MODEL_DIR', F / 'weights'))
BIN = Path(os.environ.get('FEQ_PROBE_BIN', F / 'feq' / 'qmxy_qwen4_256'))
sys.path.insert(0, str(E))
from run_exam import SimpleBPE, format_prompt, build_prompt_ids
ITEMS = ['ARC_C_1', 'GSM8K_1', 'HumanEval_0', 'MMLU_PRO_biology']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all-modes', action='store_true')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'mnorm-probe-2026-12-21.json')
    args = ap.parse_args()
    all_items = {r['id']: r for r in json.loads((E / 'exam_items.json').read_text())}
    tok = SimpleBPE()
    rows = json.loads(args.out.read_text()) if args.out.exists() else []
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
            t0 = time.monotonic()
            print('RUN', item, mode, 'prompt_tokens', len(ids), flush=True)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            except subprocess.TimeoutExpired:
                print('TIMEOUT', item, mode, flush=True); continue
            mn = re.search(r'LOOKAHEAD_MNORM decode: routes=(\d+) top8=(\d+) top1=(\d+) top2=(\d+) top4=(\d+) unique=(\d+)', p.stdout)
            er = re.search(r'LOOKAHEAD decode: routes=(\d+) early_mx=(\d+)', p.stdout)
            rec = {'item': item, 'mode': mode, 'rc': p.returncode, 'wall_s': round(time.monotonic()-t0, 2),
                   'prompt_tokens': len(ids),
                   'mnorm': list(map(int, mn.groups())) if mn else None,
                   'early': int(er.group(2)) if er else None,
                   'routes': int(er.group(1)) if er else None,
                   'decode': re.search(r'DECODE .*', p.stdout).group(0) if 'DECODE ' in p.stdout else None,
                   'lru': re.search(r'LRU STATS: .*', p.stdout).group(0) if 'LRU STATS:' in p.stdout else None,
                   'stderr_tail': p.stderr[-500:] if p.returncode else ''}
            rows.append(rec); args.out.write_text(json.dumps(rows, indent=2))
            if mn:
                n, t8, t1, t2, t4, uq = rec['mnorm']
                print('DONE', item, mode, 'rc', p.returncode,
                      'MNORM top8=%.2f%% top1=%.2f%% top2=%.2f%% top4=%.2f%% uniq=%.2f%% (n=%d)' % (
                          100*t8/n, 100*t1/n, 100*t2/n, 100*t4/n, 100*uq/n, n),
                      '| early=%.2f%%' % (100*rec['early']/rec['routes']) if rec['routes'] else '',
                      'wall', rec['wall_s'], flush=True)
            else:
                print('ERR', item, mode, 'rc', p.returncode, p.stderr[-200:], flush=True)
    # aggregate
    print('\n== AGGREGATE ==', flush=True)
    for mode in (('nospec', 'mtp8') if args.all_modes else ('nospec',)):
        sub = [r for r in rows if r['mode'] == mode and r['mnorm']]
        if not sub: continue
        N = sum(r['mnorm'][0] for r in sub)
        t8 = sum(r['mnorm'][1] for r in sub); t1 = sum(r['mnorm'][2] for r in sub)
        t2 = sum(r['mnorm'][3] for r in sub); t4 = sum(r['mnorm'][4] for r in sub)
        uq = sum(r['mnorm'][5] for r in sub)
        er = sum(r['early'] for r in sub if r['early'] is not None)
        rt = sum(r['routes'] for r in sub if r['routes'])
        print('%s (%d runs): MNORM top8=%.2f%% top4=%.2f%% top2=%.2f%% top1=%.2f%% uniq=%.2f%% | early-mx=%.2f%% (n=%d)' % (
            mode, len(sub), 100*t8/N, 100*t4/N, 100*t2/N, 100*t1/N, 100*uq/N, 100*er/rt if rt else 0, N), flush=True)
    print('SAVED', args.out, flush=True)


if __name__ == '__main__':
    main()
