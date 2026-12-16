"""Build range files per calibration method from a stats file (quant.save_stats) (2026-11-29 night batch 3, computation only, no evaluation).
Methods:
  minmax    min/max from the stats file as is (to check it matches the range file)
  p9999     0.01% percentile at each end (lo = 0.0001 quantile, hi = 0.9999 quantile)
  p999      0.1% percentile at each end
  mse       [a_lo*lo, a_hi*hi] with the lowest quantization MSE on the histogram (grid of 5 a_lo x 91 a_hi, same bits)
  sym       lo = -M, hi = M (M = max|x|). In the same asymmetric formula this equals signed 4-bit with the zero point at the center (8)
  perch_ada per-channel min/max (192) for adaLN input hooks only, minmax for the other hooks
Usage: python src/make_ranges.py <stats.pt> <out_prefix>   -> <out_prefix>_<method>.pt and <out_prefix>_methods.json
"""
import json
import sys

import numpy as np
import torch


def hist_of(d):
    HR, HW = float(d['HR']), float(d['HW'])
    idx = d['hist_idx'].long().numpy()
    cnt = d['hist_cnt'].double().numpy()
    c = -HR + (idx + 0.5) * HW
    return np.clip(c, float(d['lo']), float(d['hi'])), cnt   # values piled in the end bins (out of range) are placed at the actual min/max


def pct(c, cnt, q):
    cs = np.cumsum(cnt)
    return float(c[min(np.searchsorted(cs, q * cs[-1]), len(c) - 1)])


def fq_err(c, cnt, lo, hi, bits):
    n = 2 ** bits - 1
    s = max((hi - lo) / n, 1e-8)
    zp = np.round(-lo / s)
    q = (np.clip(np.round(c / s) + zp, 0, n) - zp) * s
    return float((cnt * (q - c) ** 2).sum() / cnt.sum())


def mse_range(c, cnt, lo, hi, bits):
    best = None
    for al in (1.0, 0.9, 0.75, 0.5, 0.25):
        for ah in np.linspace(0.1, 1.0, 91):
            e = fq_err(c, cnt, al * lo, ah * hi, bits)
            if best is None or e < best[0]:
                best = (e, al * lo, ah * hi)
    return best[1], best[2]


def step_zp(lo, hi, bits):
    s = (hi - lo) / (2 ** bits - 1)
    return s, int(round(-lo / s))


def main(stats_path, prefix):
    st = torch.load(stats_path, map_location='cpu')
    out = {m: {} for m in ('minmax', 'p9999', 'p999', 'mse', 'sym', 'perch_ada')}
    info = {}
    for n, d in st.items():
        b = int(d['bits'])
        lo, hi = float(d['lo']), float(d['hi'])
        c, cnt = hist_of(d)
        T = lambda v: torch.tensor(float(v))
        out['minmax'][n] = (T(lo), T(hi), b)
        out['p9999'][n] = (T(pct(c, cnt, 1e-4)), T(pct(c, cnt, 1 - 1e-4)), b)
        out['p999'][n] = (T(pct(c, cnt, 1e-3)), T(pct(c, cnt, 1 - 1e-3)), b)
        ml, mh = mse_range(c, cnt, lo, hi, b)
        out['mse'][n] = (T(ml), T(mh), b)
        M = max(abs(lo), abs(hi))
        out['sym'][n] = (T(-M), T(M), b)
        if 'adaLN' in n:
            out['perch_ada'][n] = (d['ch_lo'].float(), d['ch_hi'].float(), b)
        else:
            out['perch_ada'][n] = (T(lo), T(hi), b)
        if n.endswith('layers.0.adaLN_modulation.1'):
            for m in out:
                l, h, _ = out[m][n]
                if l.numel() == 1:
                    s, zp = step_zp(float(l), float(h), b)
                    info[m] = dict(lo=round(float(l), 4), hi=round(float(h), 3), step=round(s, 4), zp=zp)
                else:
                    s = (h - l) / (2 ** b - 1)
                    zp = torch.round(-l / s)
                    info[m] = dict(ch_step_median=round(float(s.median()), 4), ch_step_max=round(float(s.max()), 4),
                                   ch_zp0=int((zp == 0).sum()), channels=int(l.numel()))
    for m, r in out.items():
        torch.save(r, f'{prefix}_{m}.pt')
    with open(f'{prefix}_methods.json', 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
