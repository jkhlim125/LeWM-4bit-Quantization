"""How much position information remains in quantized encoder embeddings (linear probe, 2026-11-24).

In the goal/observation split, the loss came from the goal path in TwoRoom and from the observation path in PushT. To test directly the reading that
"quantized PushT observations lose object information", decode the state from embeddings with linear (ridge) regression.
- TwoRoom targets: agent position (x, y). Success criterion is within 16 pixels of the goal
- PushT targets: agent position, T object position, object angle (cos, sin). Success criterion is position difference below 20 and angle difference below 20 degrees
- Data: 1 in every 5 frames within 1000-frame blocks. Train and test blocks are split so episodes do not overlap
- Three measurements: train/test on FP embeddings (fp), train/test on quantized embeddings (q, remaining information),
  FP-trained probe applied to quantized embeddings (fp_on_q, how far the space shifted)
Usage: python src/probe.py <name> --env tworoom --ranges results/ranges/enc_w4a4_tworoom.pt
"""
import argparse, json, os, sys, time
import numpy as np, h5py, torch
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--env', required=True, choices=['tworoom', 'pusht'])
ap.add_argument('--ranges', required=True)
ap.add_argument('--blocks', type=int, default=40); ap.add_argument('--test_blocks', type=int, default=10)
ap.add_argument('--stride', type=int, default=5); ap.add_argument('--lam', type=float, default=1e-2)
ap.add_argument('--device', default='mps'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--abits', type=int, default=4)
a = ap.parse_args()
DEV = a.device
cfg = {'tworoom': ('tworoom.h5', 'lewm_tworoom'), 'pusht': ('pusht_expert_train.h5', 'lewm_pusht')}[a.env]
f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', cfg[0]), 'r')
N = f['pixels'].shape[0]
rng = np.random.default_rng(a.seed)
pick = rng.choice(N // 1000, size=a.blocks + a.test_blocks, replace=False)
rows = [s * 1000 + np.arange(0, 1000, a.stride) for s in pick]

if a.env == 'tworoom':
    st = f['pos_agent'][:]
    def targets(r):
        return {'agent_xy': st[r][:, :2]}
else:
    st = f['state'][:]
    def targets(r):
        s = st[r]
        return {'agent_xy': s[:, 0:2], 'block_xy': s[:, 2:4], 'block_angle': np.stack([np.cos(s[:, 4]), np.sin(s[:, 4])], 1)}

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def load():
    m = swm.wm.utils.load_pretrained(cfg[1]).to(DEV).eval(); m.requires_grad_(False); return m


@torch.no_grad()
def encode(m, px):
    x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float() / 255.
    out = m.encoder((x - MEAN) / STD, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out).cpu()


fp = load(); qm = load()
hooks, _ = Q.apply(qm, 4, a.abits, ['encoder'])
assert Q.load_ranges(hooks, a.ranges, DEV) == len(hooks)
for _, h in hooks: h.mode = 'quant'

t0 = time.time()
Ef, Eq = [], []
for s, r in zip(pick, rows):
    px = f['pixels'][s * 1000:(s + 1) * 1000][::a.stride]
    ef, eq = [], []
    for i in range(0, len(px), 64):
        ef.append(encode(fp, px[i:i + 64])); eq.append(encode(qm, px[i:i + 64]))
    Ef.append(torch.cat(ef)); Eq.append(torch.cat(eq))
print(f'[probe] encoded {sum(len(r) for r in rows)} frames in {time.time() - t0:.0f}s', flush=True)
ntr = a.blocks
Xf_tr, Xf_te = torch.cat(Ef[:ntr]).double(), torch.cat(Ef[ntr:]).double()
Xq_tr, Xq_te = torch.cat(Eq[:ntr]).double(), torch.cat(Eq[ntr:]).double()
r_tr, r_te = np.concatenate(rows[:ntr]), np.concatenate(rows[ntr:])
T_tr, T_te = targets(r_tr), targets(r_te)


def fit(X, Y):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Z = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, dtype=X.dtype)], 1)
    W = torch.linalg.solve(Z.T @ Z + a.lam * len(X) * torch.eye(Z.shape[1], dtype=X.dtype), Z.T @ Y)
    return lambda Xn: torch.cat([(Xn - mu) / sd, torch.ones(len(Xn), 1, dtype=Xn.dtype)], 1) @ W


def score(pred, Y, key):
    pred, Y = pred.numpy(), Y.numpy()
    r2 = 1 - ((pred - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    out = {'r2': [round(float(x), 4) for x in r2]}
    if key == 'block_angle':
        err = np.abs((np.arctan2(pred[:, 1], pred[:, 0]) - np.arctan2(Y[:, 1], Y[:, 0]) + np.pi) % (2 * np.pi) - np.pi)
        out['median_err_deg'] = round(float(np.degrees(np.median(err))), 2)
    else:
        out['median_err_px'] = round(float(np.median(np.linalg.norm(pred - Y, axis=1))), 2)
    return out


res = dict(name=a.name, env=a.env, train_frames=len(r_tr), test_frames=len(r_te), lam=a.lam)
for key in T_tr:
    Ytr, Yte = torch.from_numpy(T_tr[key]).double(), torch.from_numpy(T_te[key]).double()
    pf, pq = fit(Xf_tr, Ytr), fit(Xq_tr, Ytr)
    res[key] = {'fp': score(pf(Xf_te), Yte, key), 'q': score(pq(Xq_te), Yte, key), 'fp_on_q': score(pf(Xq_te), Yte, key)}
    print('[probe]', key, json.dumps(res[key]), flush=True)
res['time'] = time.strftime('%Y-%m-%d %H:%M')
with open('results/probe.jsonl', 'a') as fo:
    fo.write(json.dumps(res) + '\n')
