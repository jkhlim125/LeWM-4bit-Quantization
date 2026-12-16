"""[D, 2026-11-28] Compare the modulation (shift/scale/gate) change caused by zeroing negative adaLN inputs with the modulation spread across action candidates (FP model, no planning).
Checks whether this ratio differs between PushT and TwoRoom. Original header: zp_fidelity.py

Question: when the upper bound of the adaLN input (SiLU(action embedding), lower bound fixed at -0.2785) exceeds 8.08, the 4-bit asymmetric quantizer's
zero point changes from round(0.2785/step)=1 to 0, and the whole negative SiLU range collapses to a single 0.
Is the collapse (26-30% success) driven by the step size or by the zero point?
Method: on the same eval-episode start points and N(0,1) candidates as path_fidelity.py, roll out with only the predictor at W4A4 on FP encoder embeddings.
inv/elite/regret against the FP predictor's candidate ranking (same definitions as path_fidelity).
Conditions: the 17 range files as is (16 calibrations + fixed seed 42) / force adaLN zero point 1 on collapsed files (step unchanged) /
force zero point 0 on safe files. Also the FP adaLN input distribution (negative fraction, fraction below -0.2465 that survives at zp 1).
Usage: python src/zp_fidelity.py --n 64 --k 128
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
import hdf5plugin  # noqa: F401
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('--env', default='pusht'); ap.add_argument('--policy', default=''); ap.add_argument('--enc_policy', default='')
ap.add_argument('--n', type=int, default=64); ap.add_argument('--k', type=int, default=128)
ap.add_argument('--elite', type=int, default=16); ap.add_argument('--sigma', type=float, default=0.0)
ap.add_argument('--device', default='mps'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='results/zp_fidelity.jsonl')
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


fpm = load(base[1])
ctx_frames = [x + SKIP * np.arange(H) for x in rows]
goal_frames = rows + SKIP * (L - 1)
zc, zg = [], []
with torch.no_grad():
    for i in range(0, a.n, 32):
        px = np.stack([f['pixels'][list(c)] for c in ctx_frames[i:i + 32]]).reshape(-1, 224, 224, 3)
        zc.append(encode(fpm, px).view(-1, H, 192))
        zg.append(encode(fpm, np.stack([f['pixels'][int(g)] for g in goal_frames[i:i + 32]])))
zc, zg = torch.cat(zc), torch.cat(zg)
blocks = np.stack([[act_all[x + SKIP * k: x + SKIP * k + SKIP] for k in range(L - 1)] for x in rows])
blocks = torch.from_numpy(((blocks - mu) / sd).reshape(a.n, L - 1, SKIP * 2)).float().to(DEV)
past, true_fut = blocks[:, :H - 1], blocks[:, H - 1:]
gen = torch.Generator(device='cpu').manual_seed(a.seed)
cand = torch.randn(a.n, a.k, T, SKIP * 2, generator=gen).to(DEV)
if a.sigma > 0:
    cand = true_fut[:, None] + a.sigma * cand
C = cand.shape[1]


@torch.no_grad()
def mod_stats(pm):
    ada = [m for n_, m in pm.predictor.named_modules() if n_.endswith('adaLN_modulation')]
    acc = []
    for i in range(0, a.n, 4):
        b = min(4, a.n - i)
        act = torch.cat([past[i:i + b, None].expand(-1, C, -1, -1), cand[i:i + b]], 2).reshape(b * C, H - 1 + T, -1)
        ae = pm.action_encoder(act)
        x = torch.nn.functional.silu(ae)
        x0 = torch.where(x < 0, torch.zeros_like(x), x)
        for seq in ada:
            lin = seq[1]
            m = lin(x).view(b, C, -1, lin.out_features)
            m0 = lin(x0).view(b, C, -1, lin.out_features)
            sig = (m - m.mean(1, keepdim=True)).pow(2).mean((1, 2, 3)).sqrt()      # modulation spread across candidates (per start point)
            d = m0 - m
            common = d.mean(1).pow(2).mean((1, 2)).sqrt()                         # shift common to all candidates
            spec = (d - d.mean(1, keepdim=True)).pow(2).mean((1, 2, 3)).sqrt()     # candidate-specific shift
            mag = m.pow(2).mean((1, 2, 3)).sqrt()
            acc.append(torch.stack([sig, common, spec, mag], 1).cpu())
    R = torch.cat(acc)
    med = R.median(0).values
    rat = (R[:, 1] / R[:, 0]).median().item(), (R[:, 2] / R[:, 0]).median().item()
    neg = (torch.nn.functional.silu(pm.action_encoder(torch.cat([past[:4, None].expand(-1, C, -1, -1), cand[:4]], 2).reshape(4 * C, H - 1 + T, -1))) < 0).float().mean().item()
    return dict(env=a.env, sig=round(med[0].item(), 4), common=round(med[1].item(), 4), spec=round(med[2].item(), 4), mag=round(med[3].item(), 4),
                common_over_sig=round(rat[0], 4), spec_over_sig=round(rat[1], 4), neg_frac=round(neg, 4))


r = mod_stats(fpm)
print('[mod_shift]', r, flush=True)
with open('results/mod_shift.jsonl', 'a') as fo:
    fo.write(json.dumps(dict(r, n=a.n, k=a.k, time=time.strftime('%Y-%m-%d %H:%M'))) + '\n')
