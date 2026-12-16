"""Per-path decision fidelity and amplification of observation-side encoder error (2026-11-27).

Question: why the encoder W4A4 loss enters only through the goal path in TwoRoom but through both paths in PushT.
Eq. 4.7 of concurrent submission 3VSa1Kx7HD splits the terminal error bound into observation-side encoder error δ0 (multiplied by the predictor's local gain to the power T),
goal-side encoder error δg (no multiplier), and predictor error. If the predictor shrinks δ0 during rollout, only the goal side remains.
Measure that equation's decision metrics (candidate rank inversions, elite overlap) separately for the observation and goal paths.

n start points from eval episodes (held out from training). For each start point
- 3 context frames (frame skip 5), goal = frame 25 steps after the last context (eval goal_offset 25)
- K candidates: N(0,1) in normalized space (the first CEM distribution) or the real action sequence + sigma·N(0,1) (a narrow distribution like later CEM iterations)
- cost: squared distance between the final embedding of a 5-block predictor rollout and the goal embedding (LeWM planning cost)
Conditions: observation (fp/q) × goal (fp/q), original predictor (or --policy). Reference is observation fp, goal fp
Metrics (vs. reference, averaged over start points)
- inv: fraction of candidate pairs with a defined FP order that are flipped
- elite: fraction of the FP top 30 that remain in the quantized condition's top 30
- regret_n: FP cost of the candidate chosen by the quantized condition minus the FP minimum cost, divided by the FP cost IQR
- serr_n: RMS of the mean-subtracted score error, divided by the FP cost IQR
Observation-side error propagation (goal-independent, observation q vs. fp rollout)
- d0: norm of the last context embedding difference, dT: norm of the last predicted embedding difference (candidate mean)
- gain = dT/d0, dT_common: norm of the candidate-mean difference, dT_diff: RMS of the candidate-specific part, spread: RMS spread of the FP final predictions across candidates
- dg: norm of the goal embedding difference
Usage: python src/path_fidelity.py <name> --env tworoom --ranges results/ranges/enc_w4a4_tworoom.pt --n 128 --k 300
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
import hdf5plugin  # noqa: F401  dataset pixels are blosc-compressed and need the filter plugin
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--env', default='tworoom'); ap.add_argument('--ranges', required=True)
ap.add_argument('--policy', default=''); ap.add_argument('--enc_policy', default='')   # empty means the environment's default checkpoint
ap.add_argument('--wbits', type=int, default=4); ap.add_argument('--abits', type=int, default=4)
ap.add_argument('--n', type=int, default=128); ap.add_argument('--k', type=int, default=300)
ap.add_argument('--elite', type=int, default=30); ap.add_argument('--sigma', type=float, default=0.0)
ap.add_argument('--device', default='mps'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
DEV, H, T, SKIP = a.device, 3, 5, 5
L = H + T
torch.manual_seed(a.seed)
base = {'tworoom': ('tworoom.h5', 'lewm_tworoom'), 'pusht': ('pusht_expert_train.h5', 'lewm_pusht'),
        'reacher': ('reacher.h5', 'lewm_reacher')}[a.env]
POL = a.policy or base[1]
ENC = a.enc_policy or base[1]

f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', base[0]), 'r')
act_all = f['action'][:]
mu, sd = np.nanmean(act_all, 0), np.nanstd(act_all, 0)
ep_idx = f['ep_idx'][:] if 'ep_idx' in f else f['episode_idx'][:]
assert f['pixels'].shape[1:] == (224, 224, 3), f"pixels {f['pixels'].shape}: not 224×224, would differ from the eval input"
step_idx = f['step_idx'][:]
N = len(act_all)
nan_cum = np.concatenate([[0], np.cumsum(np.isnan(act_all).any(1))])
eplen = np.zeros(ep_idx.max() + 1, dtype=np.int64); np.maximum.at(eplen, ep_idx, step_idx + 1)
valid = np.nonzero(step_idx <= eplen[ep_idx] - 25 - 1)[0]
held = set()
for s in [42, 43, 44, 45, 46]:
    g = np.random.default_rng(s)
    held |= set(ep_idx[np.sort(valid[g.choice(len(valid), size=50, replace=False)])].tolist())
g2 = np.random.default_rng(1234)
held |= set(ep_idx[valid[g2.choice(len(valid), size=4, replace=False)]].tolist())
held_mask = np.zeros(ep_idx.max() + 1, dtype=bool); held_mask[list(held)] = True
span = SKIP * (L - 1)
r = np.arange(N - span)
ok = held_mask[ep_idx[r]] & (ep_idx[r] == ep_idx[r + span]) & ((nan_cum[r + span] - nan_cum[r]) == 0)
rows = np.sort(np.random.default_rng(a.seed).choice(r[ok], size=a.n, replace=False))

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def load(name):
    m = swm.wm.utils.load_pretrained(name).to(DEV).eval(); m.requires_grad_(False); return m


@torch.no_grad()
def encode(m, px):
    x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float() / 255.
    out = m.encoder((x - MEAN) / STD, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out)


fpm = load(base[1])                       # the FP encoder always uses the original checkpoint
qm = load(ENC)                            # quantized encoder (--enc_policy can supply a calibrated encoder)
hooks, _ = Q.apply(qm, a.wbits or None, a.abits, ['encoder'])
assert Q.load_ranges(hooks, a.ranges, DEV) == len(hooks)
for _, h in hooks: h.mode = 'quant'

ctx_frames = [x + SKIP * np.arange(H) for x in rows]
goal_frames = rows + SKIP * (L - 1)
Z = {}
for key, m in [('fp', fpm), ('q', qm)]:
    zc, zg = [], []
    for i in range(0, a.n, 32):
        px = np.stack([f['pixels'][list(c)] for c in ctx_frames[i:i + 32]]).reshape(-1, 224, 224, 3)
        zc.append(encode(m, px).view(-1, H, 192))
        zg.append(encode(m, np.stack([f['pixels'][int(g)] for g in goal_frames[i:i + 32]])))
    Z[key] = (torch.cat(zc), torch.cat(zg))
del qm
pm = fpm if POL == base[1] else load(POL)

blocks = np.stack([[act_all[x + SKIP * k: x + SKIP * k + SKIP] for k in range(L - 1)] for x in rows])
blocks = torch.from_numpy(((blocks - mu) / sd).reshape(a.n, L - 1, SKIP * 2)).float().to(DEV)
past, true_fut = blocks[:, :H - 1], blocks[:, H - 1:]
gen = torch.Generator(device='cpu').manual_seed(a.seed)
cand = torch.randn(a.n, a.k, T, SKIP * 2, generator=gen).to(DEV)
if a.sigma > 0:
    cand = true_fut[:, None] + a.sigma * cand
C = cand.shape[1]


@torch.no_grad()
def terminal(zc):
    out = []
    for i in range(0, a.n, 4):
        b = min(4, a.n - i)
        e = zc[i:i + b, None].expand(-1, C, -1, -1).reshape(b * C, H, -1)
        act = torch.cat([past[i:i + b, None].expand(-1, C, -1, -1), cand[i:i + b]], 2).reshape(b * C, H - 1 + T, -1)
        ae = pm.action_encoder(act)
        embs = list(e.unbind(1))
        for t in range(T):
            embs.append(pm.predict(torch.stack(embs[t:], 1), ae[:, t:H + t])[:, -1])
        out.append(embs[-1].view(b, C, -1))
    return torch.cat(out)                     # (n, C, 192)


ZT = {k: terminal(Z[k][0]) for k in ('fp', 'q')}
J = {(o, g_): ((ZT[o] - Z[g_][1][:, None]) ** 2).sum(-1) for o in ('fp', 'q') for g_ in ('fp', 'q')}
ref = J[('fp', 'fp')]
iqr = (ref.quantile(0.75, dim=1) - ref.quantile(0.25, dim=1)).clamp(min=1e-8)
top_ref = ref.topk(a.elite, dim=1, largest=False).indices


def fidelity(c):
    inv = []
    for i in range(a.n):                      # C×C sign comparison per start point
        dr = ref[i][:, None] - ref[i][None, :]
        dc = c[i][:, None] - c[i][None, :]
        strict = dr != 0
        inv.append(((torch.sign(dr) != torch.sign(dc)) & strict).sum().item() / strict.sum().item())
    top_c = c.topk(a.elite, dim=1, largest=False).indices
    elite = np.mean([len(set(top_ref[i].tolist()) & set(top_c[i].tolist())) / a.elite for i in range(a.n)])
    sel = c.argmin(1)
    regret = (ref.gather(1, sel[:, None])[:, 0] - ref.min(1).values) / iqr
    e = ref - c
    serr = (e - e.mean(1, keepdim=True)).pow(2).mean(1).sqrt() / iqr
    return dict(inv=round(float(np.mean(inv)), 4), elite=round(float(elite), 4),
                regret_n=round(regret.mean().item(), 4), serr_n=round(serr.mean().item(), 4))


res = dict(name=a.name, env=a.env, policy=POL, enc_policy=ENC, ranges=a.ranges, wbits=a.wbits, abits=a.abits,
           n=a.n, k=a.k, sigma=a.sigma, elite=a.elite)
for o in ('fp', 'q'):
    for g_ in ('fp', 'q'):
        if (o, g_) == ('fp', 'fp'):
            continue
        res[f'obs_{o}_goal_{g_}'] = fidelity(J[(o, g_)])
        print('[path_fidelity]', f'obs_{o}_goal_{g_}', res[f'obs_{o}_goal_{g_}'], flush=True)

d0 = (Z['fp'][0][:, -1] - Z['q'][0][:, -1]).norm(dim=-1)                 # (n,)
dT_all = ZT['fp'] - ZT['q']                                             # (n, C, 192)
dT = dT_all.norm(dim=-1).mean(1)
common = dT_all.mean(1)
dT_diff = (dT_all - common[:, None]).pow(2).sum(-1).mean(1).sqrt()
spread = (ZT['fp'] - ZT['fp'].mean(1, keepdim=True)).pow(2).sum(-1).mean(1).sqrt()
dg = (Z['fp'][1] - Z['q'][1]).norm(dim=-1)
zn = Z['fp'][1].norm(dim=-1)
med = lambda x: round(x.median().item(), 4)
res['prop'] = dict(d0=med(d0), dT=med(dT), gain=med(dT / d0), dT_common=med(common.norm(dim=-1)),
                   dT_diff=med(dT_diff), spread=med(spread), diff_over_spread=med(dT_diff / spread),
                   dg=med(dg), dg_over_spread=med(dg / spread), goal_norm=med(zn))
print('[path_fidelity] prop', res['prop'], flush=True)
res['time'] = time.strftime('%Y-%m-%d %H:%M')
with open('results/path_fidelity.jsonl', 'a') as fo:
    fo.write(json.dumps(res) + '\n')
