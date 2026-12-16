"""Measure prediction error accumulation and the embedding distribution of quantized LeWM.

Sample N fixed sequences from the dataset. Each sequence has 8 frames at frame skip 5 (3 context + 5 future) and
8 action blocks. The FP model's encoding of the 8 frames is the reference (z_true).
- 1-5 step relative prediction error: the quantized model encodes the 3 context frames and rolls out 5 steps autoregressively with real actions;
  ||z_hat - z_true||^2 / ||z_true||^2 (same definition as WM-Quant Fig. 3)
- encoder error: relative error and cosine between quantized and FP encoder outputs on the same frames
- embedding distribution: per-dimension mean/std, kurtosis, fraction with |z|>4 (outliers relative to the SIGReg target N(0,1))
Activation quantization is applied after collecting min/max on 64 sequences from a different seed (not the eval calibration).
Usage: python src/measure.py <name> [--wbits 4] [--abits 4] [--parts encoder,predictor] [--n 512]
"""
import argparse, copy, json, os, sys, time
import numpy as np, h5py, torch
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--wbits', type=int); ap.add_argument('--abits', type=int)
ap.add_argument('--parts', default=','.join(Q.PARTS)); ap.add_argument('--n', type=int, default=512)
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--device', default='mps'); ap.add_argument('--check_order', action='store_true')
a = ap.parse_args()
DEV, H, T, SKIP = a.device, 3, 5, 5
L = H + T
torch.manual_seed(0)

f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', 'tworoom.h5'), 'r')
act_all = f['action'][:]
mu, sd = np.nanmean(act_all, 0), np.nanstd(act_all, 0)   # exclude NaN actions at episode-end rows (same handling as eval_wm.py)
ep_idx, step_idx = f['ep_idx'][:], f['step_idx'][:]
ep_len = f['ep_len'][:]
nan_cum = np.concatenate([[0], np.cumsum(np.isnan(act_all).any(1))])
N = len(act_all)
ok = step_idx + SKIP * L <= ep_len[ep_idx] - 1
r = np.arange(N); end = np.minimum(r + SKIP * L, N)
ok &= (nan_cum[end] - nan_cum[r]) == 0                    # only start points with no NaN action in the window
cand = np.nonzero(ok)[0]


def pick(n, seed):
    return np.sort(np.random.default_rng(seed).choice(cand, size=n, replace=False))


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_batch(rows):
    fr = np.stack([r + SKIP * np.arange(L) for r in rows])          # (B, L) frame rows
    px = np.stack([f['pixels'][list(x)] for x in fr])               # (B, L, 224, 224, 3)
    px = torch.from_numpy(px).permute(0, 1, 4, 2, 3).float() / 255.
    px = (px - MEAN.unsqueeze(0)) / STD.unsqueeze(0)
    ac = np.stack([[act_all[r + SKIP * k: r + SKIP * k + SKIP] for k in range(L)] for r in rows])  # (B,L,5,2)
    ac = (ac - mu) / sd
    ac = torch.from_numpy(ac.reshape(len(rows), L, SKIP * 2)).float()
    return px.to(DEV), ac.to(DEV)


@torch.no_grad()
def encode(m, px):
    B = px.shape[0]
    out = m.encoder(px.flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out).view(B, L, -1)


@torch.no_grad()
def roll(m, z_ctx, ac):
    act_emb = m.action_encoder(ac)               # (B, L, A)
    embs = list(z_ctx.unbind(1))
    for t in range(T):
        lo = H + t - H
        e = torch.stack(embs[lo:], 1); u = act_emb[:, lo:H + t]
        embs.append(m.predict(e, u)[:, -1])
    return torch.stack(embs[H:], 1)              # (B, T, D)


def load_model():
    m = swm.wm.utils.load_pretrained('lewm_tworoom').to(DEV).eval()
    m.requires_grad_(False)
    return m


fp = load_model()
qm = load_model()
parts = a.parts.split(',')
hooks, nq = Q.apply(qm, a.wbits, a.abits, parts) if (a.wbits or a.abits) else ([], 0)
t0 = time.time()
if hooks:
    for i in range(0, 64, a.bs):
        px, ac = load_batch(pick(64, a.seed + 1000)[i:i + a.bs])
        z = encode(qm, px); roll(qm, z[:, :H], ac)
    for _, h in hooks: h.mode = 'quant'

rows = pick(a.n, a.seed)
rel_step, rel_step_fp, rel_self, enc_rel, enc_cos, Z = [], [], [], [], [], []
for i in range(0, a.n, a.bs):
    px, ac = load_batch(rows[i:i + a.bs])
    zt = encode(fp, px)                                   # FP reference
    zq = encode(qm, px) if hooks or a.wbits else zt
    if a.check_order and i == 0:
        acs = ac.view(*ac.shape[:2], SKIP, 2).transpose(2, 3).reshape(ac.shape)
        e1 = ((roll(fp, zt[:, :H], ac)[:, 0] - zt[:, H]) ** 2).sum(-1) / (zt[:, H] ** 2).sum(-1)
        e2 = ((roll(fp, zt[:, :H], acs)[:, 0] - zt[:, H]) ** 2).sum(-1) / (zt[:, H] ** 2).sum(-1)
        print('[order check] 1-step rel err  row-major', e1.mean().item(), ' transposed', e2.mean().item())
    pq = roll(qm, zq[:, :H], ac)
    pf = roll(fp, zt[:, :H], ac)
    tgt = zt[:, H:]
    den = (tgt ** 2).sum(-1)
    rel_step.append((((pq - tgt) ** 2).sum(-1) / den).cpu())
    rel_step_fp.append((((pf - tgt) ** 2).sum(-1) / den).cpu())
    tq = zq[:, H:]                                        # future targets from the quantized encoder (what planning actually compares against)
    rel_self.append((((pq - tq) ** 2).sum(-1) / (tq ** 2).sum(-1)).cpu())
    enc_rel.append((((zq - zt) ** 2).sum(-1) / (zt ** 2).sum(-1)).flatten().cpu())
    enc_cos.append(torch.nn.functional.cosine_similarity(zq, zt, dim=-1).flatten().cpu())
    Z.append(zq.flatten(0, 1).cpu())

rs, rf, rsf = torch.cat(rel_step), torch.cat(rel_step_fp), torch.cat(rel_self)
Zc = torch.cat(Z)
zc = (Zc - Zc.mean(0)) / Zc.std(0).clamp(min=1e-8)
row = dict(name=a.name, wbits=a.wbits, abits=a.abits, parts=parts, n=a.n, seed=a.seed,
           rel_err_median=[round(x, 5) for x in rs.median(0).values.tolist()],
           rel_err_q25=[round(x, 5) for x in rs.quantile(0.25, 0).tolist()],
           rel_err_q75=[round(x, 5) for x in rs.quantile(0.75, 0).tolist()],
           rel_err_self_median=[round(x, 5) for x in rsf.median(0).values.tolist()],
           rel_err_fp_median=[round(x, 5) for x in rf.median(0).values.tolist()],
           enc_rel_median=round(torch.cat(enc_rel).median().item(), 6),
           enc_cos_mean=round(torch.cat(enc_cos).mean().item(), 6),
           emb_mean_abs=round(Zc.mean(0).abs().mean().item(), 4), emb_std_mean=round(Zc.std(0).mean().item(), 4),
           emb_std_min=round(Zc.std(0).min().item(), 4), emb_std_max=round(Zc.std(0).max().item(), 4),
           emb_kurtosis=round(((zc ** 4).mean(0)).mean().item(), 3),
           emb_outlier_frac=round((Zc.abs() > 4).float().mean().item(), 6),
           secs=round(time.time() - t0, 1), time=time.strftime('%Y-%m-%d %H:%M'))
os.makedirs('results', exist_ok=True)
with open('results/measure.jsonl', 'a') as fo:
    fo.write(json.dumps(row) + '\n')
print('[measure]', json.dumps(row))
