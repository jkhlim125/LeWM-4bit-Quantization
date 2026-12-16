"""Pair v2 runs with the original runs by name and compare.

For each name: success rate (orig / v2 / diff), episode-level agreement
k/N, discordant counts (orig-only successes, v2-only successes) with an exact
two-sided sign-test p-value on the discordant pairs, and config fields that
must match (env, seed, episodes, n_steps, weight_mb).

usage: python -I compare_v2.py [--v2 results_v2.jsonl] [--orig results.jsonl] [names...]
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ORIG = HERE.parent / 'lewm-quant' / 'results' / 'results.jsonl'
TARGETS = [
    'fp_n10',
    'rb_enc_w4a4_s42',
    'rb_enc_w4a4_s43',
    'rb_enc_w4a4_s44',
    'pusht_fp',
    'pusht_pred_w4a4_ro_s42',
    'pusht_pcal4_c7_s42',
    'pusht_pred_negzero_s42',
]


def load_last(path):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[r['name']] = r  # last record per name wins
    return out


def sign_test_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def as01(seq):
    return [int(bool(x)) for x in seq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2', default=str(HERE / 'results_v2.jsonl'))
    ap.add_argument('--orig', default=str(DEFAULT_ORIG))
    ap.add_argument('names', nargs='*')
    args = ap.parse_args()

    orig = load_last(args.orig)
    v2 = load_last(args.v2)
    names = args.names or TARGETS + [n for n in v2 if n not in TARGETS]

    hdr = (f'{"name":<26} {"seed":>4} {"orig%":>6} {"v2%":>6} {"diff":>6} '
           f'{"agree":>7} {"o1v0":>4} {"o0v1":>4} {"p":>6}  notes')
    print(hdr)
    print('-' * len(hdr))
    agg_agree = agg_n = 0
    for name in names:
        # "<orig name>__rep<k>" = repeat of a v2 run, paired with the same original
        base = name.split('__rep')[0]
        o, v = orig.get(base), v2.get(name)
        if base != name and v is not None and base in v2:
            r1, r2 = as01(v2[base]['successes']), as01(v['successes'])
            same = sum(a == b for a, b in zip(r1, r2))
            print(f'{name:<26} v2 repeat vs v2 {base}: {same}/{min(len(r1), len(r2))} episodes identical')
        if v is None:
            print(f'{name:<26} {"":>4} {o["success_rate"] if o else float("nan"):>6.1f} '
                  f'{"-":>6}  (v2 not run yet)')
            continue
        if o is None:
            print(f'{name:<26} {v["seed"]:>4} {"-":>6} {v["success_rate"]:>6.1f}  (no original with this name)')
            continue
        so, sv = as01(o['successes']), as01(v['successes'])
        n = min(len(so), len(sv))
        agree = sum(a == b for a, b in zip(so[:n], sv[:n]))
        b = sum(a == 1 and c == 0 for a, c in zip(so[:n], sv[:n]))
        c = sum(a == 0 and c2 == 1 for a, c2 in zip(so[:n], sv[:n]))
        notes = []
        for key in ('env', 'seed', 'episodes', 'n_steps'):
            if key in o and key in v and o[key] != v[key]:
                notes.append(f'{key} {o[key]}!={v[key]}')
        if len(so) != len(sv):
            notes.append(f'len {len(so)}!={len(sv)}')
        if 'weight_mb' in o and 'weight_mb' in v and abs(o['weight_mb'] - v['weight_mb']) > 1e-3:
            notes.append(f'weight_mb {o["weight_mb"]}!={v["weight_mb"]}')
        diff = v['success_rate'] - o['success_rate']
        print(f'{name:<26} {v["seed"]:>4} {o["success_rate"]:>6.1f} {v["success_rate"]:>6.1f} '
              f'{diff:>+6.1f} {agree:>3}/{n:<3} {b:>4} {c:>4} {sign_test_p(b, c):>6.3f}  '
              + ('; '.join(notes) if notes else 'config ok'))
        print(f'{"":<26} orig {"".join(map(str, so))}')
        print(f'{"":<26} v2   {"".join(map(str, sv))}')
        agg_agree += agree
        agg_n += n
    if agg_n:
        print(f'\nepisode agreement over compared runs: {agg_agree}/{agg_n} '
              f'({100 * agg_agree / agg_n:.1f}%)')
    print('o1v0 = success only in original, o0v1 = success only in v2, '
          'p = exact two-sided sign test on those discordant episodes')


if __name__ == '__main__':
    main()
