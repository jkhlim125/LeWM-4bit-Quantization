"""Re-measure realigned predictor error on episodes held out from training (eval and calibration episodes) (2026-11-24).

realign.py validation windows come from blocks other than the training blocks, but eval episodes are fully excluded from training, so they are the cleanest held-out set.
Also reports the error of a copy-the-previous-embedding prediction (identity) as a baseline. If the scene barely changes,
this baseline is low, which shows whether a low error reflects real predictive skill.
Usage: python src/val_check.py <name> --ranges results/ranges/enc_w4a4_tworoom.pt --policies lewm_tworoom,lewm_tworoom_realign_q,lewm_tworoom_realign_fp
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--ranges', required=True)
ap.add_argument('--policies', default='lewm_tworoom,lewm_tworoom_realign_q,lewm_tworoom_realign_fp')
ap.add_argument('--n', type=int, default=512); ap.add_argument('--device', default='mps')
a = ap.parse_args()
DEV, H, T, SKIP = a.device, 3, 5, 5
L = H + T

f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', 'tworoom.h5'), 'r')
act_all = f['action'][:]
mu, sd = np.nanmean(act_all, 0), np.nanstd(act_all, 0)
ep_idx, step_idx = f['ep_idx'][:], f['step_idx'][:]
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
span = SKIP * (L - 1)
r = np.arange(N - span)
ok = np.isin(ep_idx[r], list(held)) & (ep_idx[r] == ep_idx[r + span]) & ((nan_cum[r + span] - nan_cum[r]) == 0)
cand = r[ok]
rows = np.sort(np.random.default_rng(0).choice(cand, size=min(a.n, len(cand)), replace=False))
print(f'[val_check] held-out episodes {len(held)}, candidate windows {len(cand)}, using {len(rows)}')

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def load(name):
    m = swm.wm.utils.load_pretrained(name).to(DEV).eval(); m.requires_grad_(False); return m


@torch.no_grad()
def encode(m, px):
    x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float() / 255.
    out = m.encoder((x - MEAN) / STD, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out)


fp = load('lewm_tworoom')
qm = load('lewm_tworoom')
hooks, _ = Q.apply(qm, 4, 4, ['encoder'])
assert Q.load_ranges(hooks, a.ranges, DEV) == len(hooks)
for _, h in hooks: h.mode = 'quant'

Zf, Zq, A = [], [], []
for i in range(0, len(rows), 32):
    rr = rows[i:i + 32]
    fr = np.stack([x + SKIP * np.arange(L) for x in rr])
    px = np.stack([f['pixels'][list(y)] for y in fr]).reshape(-1, 224, 224, 3)
    Zf.append(encode(fp, px).view(len(rr), L, -1)); Zq.append(encode(qm, px).view(len(rr), L, -1))
    ac = np.stack([[act_all[x + SKIP * k: x + SKIP * k + SKIP] for k in range(L)] for x in rr])
    A.append(torch.from_numpy(((ac - mu) / sd).reshape(len(rr), L, SKIP * 2)).float().to(DEV))
Zf, Zq, A = torch.cat(Zf), torch.cat(Zq), torch.cat(A)
del qm


def rel(p, t):
    return (((p - t) ** 2).sum(-1) / (t ** 2).sum(-1)).median(0).values


out = dict(name=a.name, n=len(rows), held_episodes=len(held))
for sp, Z in [('fp', Zf), ('q', Zq)]:
    ident = Z[:, H - 1:H].expand(-1, T, -1)
    out[f'identity_{sp}'] = [round(x, 5) for x in rel(ident, Z[:, H:]).tolist()]
    out[f'emb_step_change_{sp}'] = round(rel(Z[:, H - 1:H], Z[:, H:H + 1])[0].item(), 5)
for pol in a.policies.split(','):
    m = load(pol)
    with torch.no_grad():
        ae = m.action_encoder(A)
        for key, cs, ts in [('qq', Zq, Zq), ('ff', Zf, Zf), ('qf', Zq, Zf)]:
            embs = list(cs[:, :H].unbind(1))
            for t in range(T):
                embs.append(m.predict(torch.stack(embs[t:], 1), ae[:, t:H + t])[:, -1])
            out[f'{pol}_{key}'] = [round(x, 5) for x in rel(torch.stack(embs[H:], 1), ts[:, H:]).tolist()]
    del m
out['time'] = time.strftime('%Y-%m-%d %H:%M')
with open('results/val_check.jsonl', 'a') as fo:
    fo.write(json.dumps(out) + '\n')
for k, v in out.items():
    print('[val_check]', k, v)
