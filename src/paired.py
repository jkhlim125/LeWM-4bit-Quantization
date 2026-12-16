"""Report per-config seed-mean success rates and paired McNemar exact tests from results.jsonl.

The same seed uses the same 50 start points, so episodes can be paired (eval_q.py sampling depends only on the seed).
Usage: python src/paired.py <name prefix>... --pairs a:b c:d
  A name prefix is the run name without the seed suffix (_s42 etc.). If results.jsonl has several lines with the same name, the last one is used.
"""
import argparse, json, math
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('groups', nargs='*')
ap.add_argument('--pairs', nargs='*', default=[])
ap.add_argument('--file', default='results/results.jsonl')
a = ap.parse_args()

rows = {}
for line in open(a.file):
    r = json.loads(line)
    rows[r['name']] = r


def runs(prefix):
    """Group runs named prefix, prefix_s43, prefix_s44 ... or prefix_s42 by seed"""
    out = {}
    for n, r in rows.items():
        if n == prefix or (n.startswith(prefix + '_s') and n[len(prefix) + 2:].isdigit()):
            out[r['seed']] = r
    return out


def mcnemar(x, y):
    b = sum(1 for p, q in zip(x, y) if p and not q)
    c = sum(1 for p, q in zip(x, y) if q and not p)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return b, c, min(1.0, p)


names = list(dict.fromkeys(a.groups + [x for pr in a.pairs for x in pr.split(':')]))
for g in names:
    R = runs(g)
    if not R:
        print(f'{g:28s} (missing)'); continue
    s = sorted(R)
    srs = [R[k]['success_rate'] for k in s]
    print(f'{g:28s} seeds={s} mean={sum(srs)/len(srs):.1f} per_seed={srs} weight_mb={R[s[0]].get("weight_mb")}')
for pr in a.pairs:
    x, y = pr.split(':')
    RX, RY = runs(x), runs(y)
    common = sorted(set(RX) & set(RY))
    ex, ey = [], []
    for k in common:
        ex += RX[k]['successes']; ey += RY[k]['successes']
    b, c, p = mcnemar(ex, ey)
    print(f'{x} vs {y}: seeds={common} n={len(ex)} {x} only={b} {y} only={c} p={p:.4g}')
