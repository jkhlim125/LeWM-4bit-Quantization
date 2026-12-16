"""Candidate action ranking metrics (2026-11-24). Planning uses only the cost ranking, so ranks are measured instead of error size.

Sample start points from eval episodes (251 held out from training). For each start point
- 3 context frames (frame skip 5), goal = frame 25 steps after the last context (same as eval goal_offset 25)
- candidates: 1 action sequence from the data that actually reached the goal + K random action sequences (N(0,1) in normalized space, same as the first CEM distribution)
- cost: squared distance between the final embedding of a 5-block predictor rollout and the goal embedding (same as the LeWM planning cost)
Metrics
- true_top1: fraction where the real action sequence has the lowest cost
- true_pct: mean fraction of random candidates with lower cost than the real sequence (0 is best)
- spearman_vs_ref: mean rank correlation with the reference setting (FP encoder + original predictor) cost on the same candidates
Settings are given as encoder (fp/q) × predictor checkpoint × goal encoder (same encoder / fp).
Usage: python src/rank_check.py <name> --ranges results/ranges/enc_w4a4_tworoom.pt --n 256 --k 64
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--ranges', required=True)
ap.add_argument('--n', type=int, default=256); ap.add_argument('--k', type=int, default=64)
ap.add_argument('--device', default='mps'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--sigma', type=float, default=0.0)   # 0 = random candidates N(0,1). >0 = real sequence + sigma·N(0,1) (hard negatives near the goal)
ap.add_argument('--configs', default='fp:lewm_tworoom:same,q:lewm_tworoom:same,q:lewm_tworoom_realign_fp:same,'
                'q:lewm_tworoom_realign_q:same,fp:lewm_tworoom_realign_fp:same,fp:lewm_tworoom_realign_q:same,'
                'q:lewm_tworoom:fp,fp:lewm_tworoom:q,q:lewm_tworoom_realign_q:fp,q:lewm_tworoom_realign_fp:fp')
a = ap.parse_args()
DEV, H, T, SKIP = a.device, 3, 5, 5
L = H + T                                   # 3 context frames + goal frame after 5 blocks
torch.manual_seed(a.seed)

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


fpm = load('lewm_tworoom')
qm = load('lewm_tworoom')
hooks, _ = Q.apply(qm, 4, 4, ['encoder'])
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

# actions: context blocks 0-2 (executed) + 5 future blocks. Real sequence from data, random sequences from N(0,1)
blocks = np.stack([[act_all[x + SKIP * k: x + SKIP * k + SKIP] for k in range(L - 1)] for x in rows])  # (n, 7, 5, 2)
blocks = torch.from_numpy(((blocks - mu) / sd).reshape(a.n, L - 1, SKIP * 2)).float().to(DEV)
past = blocks[:, :H - 1]                                    # blocks leaving context frames 0 and 1
true_fut = blocks[:, H - 1:]                                # 5 blocks starting with the one leaving frame 2
g = torch.Generator(device='cpu').manual_seed(a.seed)
rand_fut = torch.randn(a.n, a.k, T, SKIP * 2, generator=g).to(DEV)
if a.sigma > 0:
    rand_fut = true_fut[:, None] + a.sigma * rand_fut
cand = torch.cat([true_fut[:, None], rand_fut], 1)          # (n, 1+K, 5, 10), index 0 is the real sequence
C = cand.shape[1]


@torch.no_grad()
def costs(m, zc, zg):
    out = []
    for i in range(0, a.n, 16):
        b = min(16, a.n - i)
        e = zc[i:i + b, None].expand(-1, C, -1, -1).reshape(b * C, H, -1)
        act = torch.cat([past[i:i + b, None].expand(-1, C, -1, -1), cand[i:i + b]], 2).reshape(b * C, H - 1 + T, -1)
        ae = m.action_encoder(act)
        embs = list(e.unbind(1))
        for t in range(T):
            embs.append(m.predict(torch.stack(embs[t:], 1), ae[:, t:H + t])[:, -1])
        zf = embs[-1].view(b, C, -1)
        out.append(((zf - zg[i:i + b, None]) ** 2).sum(-1))
    return torch.cat(out)                                   # (n, C)


def spearman(x, y):
    rx = x.argsort(1).argsort(1).float(); ry = y.argsort(1).argsort(1).float()
    rx -= rx.mean(1, keepdim=True); ry -= ry.mean(1, keepdim=True)
    return ((rx * ry).sum(1) / (rx.norm(dim=1) * ry.norm(dim=1))).mean().item()


models = {}
ref = None
res = dict(name=a.name, n=a.n, k=a.k, sigma=a.sigma, held_episodes=len(held))
for cfg in a.configs.split(','):
    enc, pol, goal = cfg.split(':')
    if pol not in models:
        models[pol] = load(pol)
    zc = Z[enc][0]
    zg = Z[goal][1] if goal in ('fp', 'q') else Z[enc][1]
    c = costs(models[pol], zc, zg)
    if ref is None:
        ref = c
    top1 = (c.argmin(1) == 0).float().mean().item()
    pct = (c[:, 1:] < c[:, :1]).float().mean().item()
    res[cfg] = dict(true_top1=round(top1, 4), true_pct=round(pct, 4), spearman_vs_ref=round(spearman(c, ref), 4))
    print('[rank_check]', cfg, res[cfg], flush=True)
res['time'] = time.strftime('%Y-%m-%d %H:%M')
with open('results/rank_check.jsonl', 'a') as fo:
    fo.write(json.dumps(res) + '\n')
