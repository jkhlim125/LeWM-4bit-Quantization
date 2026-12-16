"""Zero-point hypothesis for the PushT predictor W4A4 calibration collapse (2026-11-28; not a planning evaluation, measures start points and candidate rankings only).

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
ap.add_argument('--files', default='results/ranges/pcal/pusht_pred_c4_7.pt,results/ranges/pcal/pusht_pred_c16_1.pt')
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
def cost(pm):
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
    zt = torch.cat(out)
    return ((zt - zg[:, None]) ** 2).sum(-1)


# FP adaLN input distribution (all six layers share the input, so only layer 0 is counted)
stat = dict(n=0, neg=0, low=0, max=-1e9, negsum=0.0)
def grab(mod, args):
    x = args[0].detach()
    stat['n'] += x.numel(); stat['neg'] += (x < 0).sum().item(); stat['low'] += (x < -0.2465).sum().item()
    stat["max"] = max(stat["max"], x.max().item()); stat["negsum"] += x[x < 0].sum().item()
ada0 = [m for n_, m in fpm.predictor.named_modules() if n_.endswith('adaLN_modulation.1')][0]
hk = ada0.register_forward_pre_hook(grab)
ref = cost(fpm)
hk.remove()
iqr = (ref.quantile(0.75, dim=1) - ref.quantile(0.25, dim=1)).clamp(min=1e-8)
top_ref = ref.topk(a.elite, dim=1, largest=False).indices
dist = dict(neg_frac=round(stat['neg'] / stat['n'], 4), below_m02465_frac=round(stat['low'] / stat['n'], 4), max=round(stat['max'], 3))
print('[zp] FP adaLN input', dist, flush=True)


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


NEG_MEAN = stat['negsum'] / stat['neg']
print('[zp2] FP adaLN negative mean', round(NEG_MEAN, 4), flush=True)


class Variant(Q.ActQuant):
    """adaLN input only: positives use 4-bit with the range file as is; negatives depend on how:
    keep = FP values, zero = 0, mean = constant FP negative mean (keeps the mean, erases the information)"""
    def __call__(self, module, args):
        x = args[0]
        n = 2 ** self.bits - 1
        scale = ((self.hi - self.lo) / n).clamp(min=1e-8)
        zp = torch.round(-self.lo / scale)
        y = (torch.clamp(torch.round(x / scale) + zp, 0, n) - zp) * scale
        neg = x < 0
        if self.how == 'keep':
            y = torch.where(neg, x, y)
        elif self.how == 'zero':
            y = torch.where(neg, torch.zeros_like(x), y)
        elif self.how == 'mean':
            y = torch.where(neg, torch.full_like(x, NEG_MEAN), y)
        return (y,) + tuple(args[1:])


def run(path, how):
    pm = load(base[1])
    hooks, _ = Q.apply(pm, 4, 4, ['predictor'])
    assert Q.load_ranges(hooks, path, DEV) == len(hooks), path
    for _, h in hooks:
        h.mode = 'quant'
    ada = [h for n_, h in hooks if 'adaLN_modulation' in n_]
    hi = max(float(h.hi) for h in ada)
    for h in ada:
        h.__class__ = Variant; h.how = how
    r = dict(file=os.path.basename(path), hi=round(hi, 3), how=how, **fidelity(cost(pm)))
    del pm
    if DEV == 'mps':
        torch.mps.empty_cache()
    print('[zp2]', r, flush=True)
    return r


def run_clip(path, hv):
    pm = load(base[1])
    hooks, _ = Q.apply(pm, 4, 4, ['predictor'])
    assert Q.load_ranges(hooks, path, DEV) == len(hooks), path
    for _, h in hooks:
        h.mode = 'quant'
    ada = [h for n_, h in hooks if 'adaLN_modulation' in n_]
    for h in ada:
        h.hi = torch.minimum(h.hi, torch.tensor(float(hv), device=h.hi.device))
    hi = max(float(h.hi) for h in ada)
    r = dict(file=os.path.basename(path), clip_hi=hv, hi=round(hi, 3), step=round((hi + 0.2785) / 15, 4), **fidelity(cost(pm)))
    del pm
    if DEV == 'mps':
        torch.mps.empty_cache()
    print('[zp3]', r, flush=True)
    return r


out = []
for p in a.files.split(','):
    for hv in [7.12, 7.33, 7.6, 7.8, 7.9, 8.0, 8.05, 8.2, 99.0]:
        out.append(run_clip(p, hv))
res = dict(name='zp_fidelity3_clip', env=a.env, n=a.n, k=a.k, sigma=a.sigma, elite=a.elite, seed=a.seed, fp_adaln=dist,
           rows=out, time=time.strftime('%Y-%m-%d %H:%M'))
with open(a.out, 'a') as fo:
    fo.write(json.dumps(res) + '\n')
