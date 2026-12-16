"""Build vectors for batch 4 (direction specificity of the mean error) (2026-11-29 night, computation only).
Input: bc_out file (per-channel E[q(x)-x] measured by a shift-mode calibration pass with the FP model + c4_7 ranges; same vector as the FP+mean-error 17.3 run),
      samples file (adaLN input rows sampled at random in the same pass), range file (c4_7)
Output (results/vecs/): v_x025, v_x05 (scaled), v_neg, v_pos (negative- and positive-element parts, split by the sample ratio and scaled to the norm of v),
      const (same value on all channels, same norm), rand0..5 (Gaussian directions, same norm), perm0..2 (v with channels permuted)
Also writes a per-Δ mean error table computed from samples (for interpreting batch 2) to delta_table.json.
"""
import json
import sys

import torch

bc_path, samp_path, rng_path, out = sys.argv[1:5]
K = 'predictor.transformer.layers.0.adaLN_modulation.1'
v = torch.load(bc_path)[K].float()
X = torch.load(samp_path)[K].float()
lo, hi, b = torch.load(rng_path)[K]
lo, hi = float(lo), float(hi)


def fq(x, lo, hi, bits):
    n = 2 ** bits - 1
    s = (hi - lo) / n
    zp = round(-lo / s)
    return (torch.clamp(torch.round(x / s) + zp, 0, n) - zp) * s


e = fq(X, lo, hi, b) - X
vs = e.mean(0)
vn = (e * (X < 0)).mean(0)
vp = (e * (X >= 0)).mean(0)
cos = float(torch.nn.functional.cosine_similarity(vs, v, dim=0))
r = float(v.norm() / vs.norm())
info = dict(rows=int(X.shape[0]), v_norm=float(v.norm()), v_mean=float(v.mean()), v_min=float(v.min()), v_max=float(v.max()),
            samp_norm=float(vs.norm()), cos_samp_v=cos, neg_norm=float(vn.norm() * r), pos_norm=float(vp.norm() * r),
            neg_mean=float(vn.mean() * r), pos_mean=float(vp.mean() * r), c4_7=dict(lo=lo, hi=hi))
vec = {'v_x025': 0.25 * v, 'v_x05': 0.5 * v, 'v_x1': v, 'v_neg': vn * r, 'v_pos': vp * r,
       'const': torch.full_like(v, float(v.norm()) / v.numel() ** 0.5) * (1 if float(v.mean()) >= 0 else -1)}
for i in range(6):
    g = torch.randn(v.shape, generator=torch.Generator().manual_seed(100 + i))
    vec[f'rand{i}'] = g / g.norm() * v.norm()
for i in range(3):
    vec[f'perm{i}'] = v[torch.randperm(v.numel(), generator=torch.Generator().manual_seed(200 + i))]
for k, t in vec.items():
    torch.save(t, f'{out}/{k}.pt')
# mean error per Δ (from samples). lo stays at the SiLU minimum, upper bound = Δ(2^b-1)+lo
tab = []
for d in (0.35, 0.45, 0.49, 0.52, 0.55, 0.58, 0.62, 0.70, 0.85, 1.00):
    for bits in (4, 6):
        h = d * (2 ** bits - 1) + lo
        ee = fq(X, lo, h, bits) - X
        m = ee.mean(0)
        tab.append(dict(step=d, bits=bits, hi=round(h, 3), zp=round(-lo / d), mean_err_norm=round(float(m.norm()), 4),
                        mean_err_mean=round(float(m.mean()), 4), neg_part_mean=round(float((ee * (X < 0)).mean(0).mean()), 4),
                        pos_part_mean=round(float((ee * (X >= 0)).mean(0).mean()), 4), clipped_frac=float((X > h).float().mean())))
info['delta_table'] = tab
json.dump(info, open(f'{out}/vecs_info.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in info.items() if k != 'delta_table'}, indent=1))
for t in tab:
    print(t)
