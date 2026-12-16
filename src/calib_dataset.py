"""Dataset-trajectory calibration (2026-11-29). Sets predictor W4A4 activation ranges from real action windows in the training data
instead of planner calibration episodes (CEM candidate actions). Tests whether the collapse is tied to calibrating on planner candidates.
Samples n windows from training episodes, excluding eval episodes (seed 42-46) and calibration seed 1234 episodes, and rolls the predictor
5 steps on FP encoder embeddings and real actions while hooks collect min/max. Ranges are saved to --out.
Usage: python src/calib_dataset.py --env pusht --n 256 --out results/ranges/pred_w4a4_pusht_dataset.pt
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
import hdf5plugin  # noqa: F401
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('--env', default='pusht'); ap.add_argument('--policy', default=''); ap.add_argument('--enc_policy', default='')
ap.add_argument('--n', type=int, default=256); ap.add_argument('--out', required=True)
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
ok = (~held_mask[ep_idx[r]]) & (ep_idx[r] == ep_idx[r + span]) & ((nan_cum[r + span] - nan_cum[r]) == 0)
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


m = load(base[1])
hooks, nq = Q.apply(m, 4, 4, ['predictor'])
ctx_frames = [x + SKIP * np.arange(H) for x in rows]
blocks = np.stack([[act_all[x + SKIP * k: x + SKIP * k + SKIP] for k in range(L - 1)] for x in rows])
blocks = torch.from_numpy(((blocks - mu) / sd).reshape(a.n, L - 1, SKIP * 2)).float().to(DEV)
with torch.no_grad():
    for i in range(0, a.n, 32):
        px = np.stack([f['pixels'][list(c)] for c in ctx_frames[i:i + 32]]).reshape(-1, 224, 224, 3)
        zc = encode(m, px).view(-1, H, 192)
        act = blocks[i:i + 32]
        ae = m.action_encoder(act)
        embs = list(zc.unbind(1))
        for t in range(T):
            embs.append(m.predict(torch.stack(embs[t:], 1), ae[:, t:H + t])[:, -1])
Q.save_ranges(hooks, a.out)
ada = [(n_, float(h.lo), float(h.hi)) for n_, h in hooks if 'adaLN_modulation' in n_]
print('[calib_dataset] saved', len(hooks), 'hooks to', a.out, flush=True)
print('[calib_dataset] adaLN (lo, hi):', [(round(lo, 4), round(hi, 3)) for _, lo, hi in ada], flush=True)
with open('results/calib_dataset.jsonl', 'a') as fo:
    fo.write(json.dumps(dict(env=a.env, n=a.n, out=a.out, ada=[(n_, lo, hi) for n_, lo, hi in ada], time=time.strftime('%Y-%m-%d %H:%M'))) + '\n')
