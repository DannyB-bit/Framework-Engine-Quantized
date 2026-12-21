#!/usr/bin/env python3
"""Verdict analysis for the m-norm prefetch A/B (feq-mnorm-prefetch-ab.json).

Pairs base vs prefetch within each (cycle, item), computes paired decode t/s ratios +
medians + win counts for MTP and nospec arms, pass rates, and the absolute check against
the 2.65 t/s publish target. Run after the benchmark completes.
"""
import json
import sys
import statistics as st
from collections import defaultdict
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'feq-mnorm-prefetch-ab-32run.json'
TARGET = 2.65  # published nvq_mtp8_q12 decode t/s (idle host)
PROMPTS = ('ARC_C_1', 'GSM8K_1', 'HumanEval_0', 'MMLU_PRO_biology')


def med(xs):
    return st.median(xs) if xs else float('nan')


def main():
    if not OUT.exists():
        print('NO DATA yet at', OUT)
        return
    rows = json.loads(OUT.read_text())
    print('loaded %d runs' % len(rows))
    # index: (config, cycle, item) -> result
    idx = {}
    for r in rows:
        idx[(r['config'], r['cycle'], r['item'])] = r

    arms = {
        'MTP': ('base_mtp8', 'pref_mtp8'),
        'nospec': ('base_nospec', 'pref_nospec'),
    }
    verdict = {}
    for arm, (base_cfg, pref_cfg) in arms.items():
        print('\n===== %s arm: %s vs %s =====' % (arm, base_cfg, pref_cfg))
        ratios, base_tps, pref_tps, wins = [], [], [], 0
        per_item = defaultdict(list)
        pass_b = pass_p = n_b = n_p = 0
        for item in PROMPTS:
            for cyc in (1, 2):
                b = idx.get((base_cfg, cyc, item))
                p = idx.get((pref_cfg, cyc, item))
                if not b or not p:
                    continue
                bt, pt = b['result']['decode_tps'], p['result']['decode_tps']
                if bt <= 0 or pt <= 0:
                    continue
                ratio = pt / bt  # >1 means prefetch faster
                ratios.append(ratio)
                base_tps.append(bt)
                pref_tps.append(pt)
                per_item[item].append((cyc, bt, pt, ratio))
                if pt > bt:
                    wins += 1
                n_b += 1
                pass_b += int(b['passed'])
                n_p += 1
                pass_p += int(p['passed'])
        n = len(ratios)
        print('pairs=%d  prefetch wins=%d/%d' % (n, wins, n))
        if n:
            print('decode t/s  base med=%.3f [%.3f-%.3f]   pref med=%.3f [%.3f-%.3f]' % (
                med(base_tps), min(base_tps), max(base_tps), med(pref_tps), min(pref_tps), max(pref_tps)))
            print('paired t/s ratio (pref/base) med=%.4f  mean=%.4f  [%.3f-%.3f]' % (
                med(ratios), st.mean(ratios), min(ratios), max(ratios)))
            print('  -> prefetch speed change: %+.1f%% (median paired)' % (100 * (med(ratios) - 1)))
        print('exam pass: base %d/%d   pref %d/%d' % (pass_b, n_b, pass_p, n_p))
        for item in PROMPTS:
            if item in per_item:
                rs = [x[3] for x in per_item[item]]
                print('  %-18s ratio med=%.3f  %s' % (item, med(rs),
                      ' '.join('c%d:%.2f/%.2f' % (c, bt, pt) for c, bt, pt, _ in per_item[item])))
        verdict[arm] = {
            'n': n, 'wins': wins, 'ratio_med': med(ratios) if ratios else None,
            'pref_med_tps': med(pref_tps) if pref_tps else None,
            'pass_base': '%d/%d' % (pass_b, n_b), 'pass_pref': '%d/%d' % (pass_p, n_p),
        }

    print('\n===== PUBLISH GATE CHECK (target %.2f t/s, idle host) =====' % TARGET)
    for arm, v in verdict.items():
        if v['pref_med_tps'] is None:
            print('%-8s NO DATA' % arm)
            continue
        beats = v['pref_med_tps'] > TARGET
        faster = (v['ratio_med'] or 0) > 1.0
        print('%-8s pref med=%.3f t/s | beats %.2f: %s | faster than base: %s (ratio %.3f, %d/%d wins) | pass %s' % (
            arm, v['pref_med_tps'], TARGET, 'YES' if beats else 'no',
            'YES' if faster else 'no', v['ratio_med'] or float('nan'), v['wins'], v['n'], v['pass_pref']))
    print('\nNote: absolute "beats %.2f" is only meaningful if the host was idle during the run' % TARGET)
    print('(check swap_delta + that base med is near %.2f). Relative ratio is valid under stable load.' % TARGET)


if __name__ == '__main__':
    main()
