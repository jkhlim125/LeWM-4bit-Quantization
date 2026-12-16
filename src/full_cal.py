"""FP-matching calibration for whole-model W4A4 (2026-11-27).

Question: with the whole model (encoder, projector, predictor, action_encoder, pred_proj), not just the encoder, at static W4A4,
and each component output matched to the FP output (Module-MSE principle of concurrent submission 3VSa1Kx7HD; here activation ranges are also learned),
how far does the 9.33MB full W4A4 model recover? TwoRoom references: QAT-style realignment 90.0, uniform W4A4 66.7, FP 83.3.

- Learned: rounding offset V of every Linear/Conv weight (4-bit grid kept), activation range lo/hi of every layer input
- Loss: sum of two terms
  · encoder term: MSE between the frame → encoder+projector output and the FP output (same as enc_cal.py)
  · predictor term: feed 3 context embeddings from the FP encoder and real actions, and take the MSE between the output of the quantized action_encoder/predictor/pred_proj
    and the same FP model output (FP history as input, like the predictor term of 3VSa1Kx7HD Eq. 4.3)
- Range init: min/max collected on the same data with RTN weights (no range file needed; runs directly per environment)
- Output: data/checkpoints/<out>/ (weights with V frozen), results/ranges/<out>.pt (ranges for all layers), results/full_cal.jsonl
  Evaluate with +quant.abits=4 +quant.ranges_in=<range file> (whole model, no part selection), without wbits
Usage: python src/full_cal.py <name> --env tworoom --out lewm_tworoom_fullcal
"""
import argparse, json, os, shutil, sys, time
import numpy as np, h5py, torch
import hdf5plugin  # noqa: F401  dataset pixels are blosc-compressed and need the filter plugin
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm
from torch.nn.utils import parametrize

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--env', default='tworoom'); ap.add_argument('--out', required=True)
ap.add_argument('--wbits', type=int, default=4); ap.add_argument('--abits', type=int, default=4)
ap.add_argument('--steps', type=int, default=800); ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--pbs', type=int, default=64)
ap.add_argument('--blocks', type=int, default=16); ap.add_argument('--val_blocks', type=int, default=4)
ap.add_argument('--stride', type=int, default=8)
ap.add_argument('--pblocks', type=int, default=30); ap.add_argument('--pval_blocks', type=int, default=4)
ap.add_argument('--obs_batches', type=int, default=16)
ap.add_argument('--seq', type=int, default=0)   # 1 = sequential: fit the encoder side first, then fit the predictor side to FP outputs using embeddings from that quantized encoder
ap.add_argument('--psteps', type=int, default=0)  # predictor-stage steps in sequential mode (0 means --steps)
ap.add_argument('--attn_bits', type=int, default=0)   # if nonzero, also quantize attention matmul inputs (Q, K, softmax, V) (fully integer setting)
ap.add_argument('--lr', type=float, default=0.0)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device', default='mps')
a = ap.parse_args()
DEV, H, SKIP, BL = a.device, 3, 5, 1000
LR = a.lr or 1.0 / a.steps
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
base = {'tworoom': ('tworoom.h5', 'lewm_tworoom'), 'pusht': ('pusht_expert_train.h5', 'lewm_pusht'),
        'reacher': ('reacher.h5', 'lewm_reacher')}[a.env]
t_start = time.time()

f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', base[0]), 'r')
assert f['pixels'].shape[1:] == (224, 224, 3), f"pixels {f['pixels'].shape}"
ep_idx = f['ep_idx'][:] if 'ep_idx' in f else f['episode_idx'][:]
step_idx = f['step_idx'][:]
act_all = f['action'][:]
mu, sd = np.nanmean(act_all, 0), np.nanstd(act_all, 0)
nan_cum = np.concatenate([[0], np.cumsum(np.isnan(act_all).any(1))])
N = len(ep_idx)
eplen = np.zeros(ep_idx.max() + 1, dtype=np.int64); np.maximum.at(eplen, ep_idx, step_idx + 1)
valid = np.nonzero(step_idx <= eplen[ep_idx] - 25 - 1)[0]
held = set()
for s in [42, 43, 44, 45, 46]:
    g = np.random.default_rng(s)
    held |= set(ep_idx[np.sort(valid[g.choice(len(valid), size=50, replace=False)])].tolist())
g2 = np.random.default_rng(1234)
held |= set(ep_idx[valid[g2.choice(len(valid), size=4, replace=False)]].tolist())
held_mask = np.zeros(ep_idx.max() + 1, dtype=bool); held_mask[list(held)] = True
nb = N // BL
pick = rng.choice(nb, size=a.blocks + a.val_blocks + a.pblocks + a.pval_blocks, replace=False) * BL
fb, fvb = pick[:a.blocks], pick[a.blocks:a.blocks + a.val_blocks]
pb = pick[a.blocks + a.val_blocks:a.blocks + a.val_blocks + a.pblocks]
pvb = pick[a.blocks + a.val_blocks + a.pblocks:]

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def enc(m, px):
    x = px.to(DEV).permute(0, 3, 1, 2).float() / 255.
    out = m.encoder((x - MEAN) / STD, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out)


def load(name):
    m = swm.wm.utils.load_pretrained(name).to(DEV).eval(); m.requires_grad_(False); return m


def load_frames(starts):
    out = []
    for s in np.sort(starts):
        ph = int(rng.integers(0, a.stride))
        rows = np.arange(s + ph, s + BL, a.stride)
        px = f['pixels'][s:s + BL][ph::a.stride]
        out.append(px[~held_mask[ep_idx[rows]][:len(px)]])
    return torch.from_numpy(np.concatenate(out))


fp = load(base[1])
t0 = time.time()
X_tr, X_va = load_frames(fb), load_frames(fvb)
with torch.no_grad():
    Y_tr = torch.cat([enc(fp, X_tr[i:i + 64]) for i in range(0, len(X_tr), 64)])
    Y_va = torch.cat([enc(fp, X_va[i:i + 64]) for i in range(0, len(X_va), 64)])


def windows(starts):
    """Per block: FP embeddings encoded at frame skip 5, action blocks, and windows where 3 context frames + 1 next frame lie in one episode"""
    Z, A, W = [], [], []
    off = 0
    for s in np.sort(starts):
        rows = s + SKIP * np.arange(BL // SKIP)
        with torch.no_grad():
            px = torch.from_numpy(f['pixels'][s:s + BL][::SKIP])
            Z.append(torch.cat([enc(fp, px[i:i + 64]) for i in range(0, len(px), 64)]))
        blk = np.zeros((len(rows), SKIP * 2), dtype=np.float32)
        for i, g in enumerate(rows):
            b = act_all[g:g + SKIP]
            if len(b) == SKIP:
                blk[i] = ((b - mu) / sd).reshape(-1)
        A.append(torch.from_numpy(np.nan_to_num(blk)))
        span = SKIP * H
        r = rows[:len(rows) - H]
        ok = (ep_idx[r] == ep_idx[r + span]) & ~held_mask[ep_idx[r]] & ((nan_cum[r + span] - nan_cum[r]) == 0)
        W.append(off + np.nonzero(ok)[0]); off += len(rows)
    return torch.cat(Z), torch.cat(A).to(DEV), torch.from_numpy(np.concatenate(W))


Zp, Ap, Wp = windows(pb)
Zpv, Apv, Wpv = windows(pvb)
OFF = torch.arange(H + 1)
print(f'[full_cal] frames {len(X_tr)}/{len(X_va)}, predictor windows {len(Wp)}/{len(Wpv)}, held-out {len(held)}, data {time.time() - t0:.0f}s', flush=True)


def ste_round(x):
    return x + (torch.round(x) - x).detach()


class RoundW(torch.nn.Module):
    def __init__(self, w, bits):
        super().__init__()
        self.qmax = 2 ** (bits - 1) - 1
        flat = w.detach().reshape(w.shape[0], -1)
        self.register_buffer('s', flat.abs().amax(1, keepdim=True).clamp(min=1e-8) / self.qmax)
        self.V = torch.nn.Parameter(torch.zeros_like(flat))

    def forward(self, w):
        flat = w.reshape(w.shape[0], -1)
        return (torch.clamp(ste_round(flat / self.s + self.V), -self.qmax, self.qmax) * self.s).reshape_as(w)


class LAQ(torch.nn.Module):
    """activation static per-tensor fake quant (same formula as quant.ActQuant). observe mode only collects min/max"""
    def __init__(self, bits):
        super().__init__()
        self.n, self.mode = 2 ** bits - 1, 'observe'
        self.register_buffer('lo0', torch.tensor(float('inf'))); self.register_buffer('hi0', torch.tensor(float('-inf')))
        self.u = torch.nn.Parameter(torch.zeros(())); self.v = torch.nn.Parameter(torch.zeros(()))

    def lohi(self):
        w0 = self.hi0 - self.lo0
        return self.lo0 + self.u * w0, self.hi0 + self.v * w0

    def __call__(self, mod, args):
        x = args[0]
        if self.mode == 'observe':
            self.lo0 = torch.minimum(self.lo0, x.detach().min()); self.hi0 = torch.maximum(self.hi0, x.detach().max())
            return None
        lo, hi = self.lohi()
        scale = ((hi - lo) / self.n).clamp(min=1e-8)
        zp = ste_round(-lo / scale)
        q = torch.clamp(ste_round(x / scale) + zp, 0, self.n)
        return ((q - zp) * scale,) + tuple(args[1:])


qm = load(base[1])
rws, laqs, names = [], [], []
for name, mod in Q.qlayers(qm, Q.PARTS):
    rw = RoundW(mod.weight, a.wbits).to(DEV)
    parametrize.register_parametrization(mod, 'weight', rw)
    lq = LAQ(a.abits).to(DEV); mod.register_forward_pre_hook(lq)
    rws.append(rw); laqs.append(lq); names.append(name)
if a.attn_bits:
    import transformers.models.vit.modeling_vit as mv
    from stable_worldmodel.wm.lewm import module as lm
    Q._install_attn_patches()
    for p_ in ('encoder', 'predictor'):
        root = getattr(qm, p_)
        if p_ == 'encoder':
            root.config._attn_implementation = 'eager'
        for name, m_ in root.named_modules():
            if isinstance(m_, (mv.ViTAttention, lm.Attention)):
                m_._aq = {k: LAQ(a.attn_bits).to(DEV) for k in ('q', 'k', 'p', 'v')}
                for k, lq in m_._aq.items():
                    laqs.append(lq); names.append(f'{p_}.{name}.attn_{k}')
g = torch.Generator(device='cpu').manual_seed(a.seed)


def pred_batch(Z, A, W, idx):
    fr = W[idx][:, None] + OFF            # (B, 4) local index, neighbors spaced by frame skip 5
    z = Z[fr.to(DEV)]
    act = A[fr[:, :H].to(DEV)]
    return z[:, :H], act


def pred_loss(m_q, z, act, tgt=None):
    out = m_q.predict(z, m_q.action_encoder(act))
    if tgt is None:
        with torch.no_grad():
            tgt = fp.predict(z, fp.action_encoder(act))
    return ((out - tgt) ** 2).mean()


with torch.no_grad():                      # range init: min/max with RTN weights
    for _ in range(a.obs_batches):
        enc(qm, X_tr[torch.randint(len(X_tr), (32,), generator=g)])
        z, act = pred_batch(Zp, Ap, Wp, torch.randint(len(Wp), (a.pbs,), generator=g))
        qm.predict(z, qm.action_encoder(act))
for lq in laqs:
    lq.mode = 'quant'
print(f'[full_cal] {len(rws)} layers + {len(laqs) - len(rws)} attention inputs (A{a.attn_bits}) in {Q.PARTS}, ranges from {a.obs_batches} observe batches, steps {a.steps}, lr {LR:.2e}', flush=True)


QIN = {}


@torch.no_grad()
def qwindows(starts, m):
    """Rebuild only the quantized encoder embeddings with the same blocks and order as windows()"""
    Z = []
    for s in np.sort(starts):
        px = torch.from_numpy(f['pixels'][s:s + BL][::SKIP])
        Z.append(torch.cat([enc(m, px[i:i + 64]) for i in range(0, len(px), 64)]))
    return torch.cat(Z)


@torch.no_grad()
def val(m):
    e = torch.cat([((enc(m, X_va[i:i + 64]) - Y_va[i:i + 64]) ** 2).mean(1) for i in range(0, len(X_va), 64)]).mean().item()
    ps = []
    for i in range(0, min(len(Wpv), 2048), 256):
        idx = torch.arange(i, min(i + 256, len(Wpv)))
        z, act = pred_batch(Zpv, Apv, Wpv, idx)
        ps.append(pred_loss(m, z, act).item() * len(idx))
    out = dict(enc_mse=round(e, 6), pred_mse=round(sum(ps) / min(len(Wpv), 2048), 6))
    if QIN.get('v') is not None:                # sequential: difference from the FP output when fed quantized encoder embeddings
        qs = []
        for i in range(0, min(len(Wpv), 2048), 256):
            idx = torch.arange(i, min(i + 256, len(Wpv)))
            zq, act = pred_batch(QIN['v'], Apv, Wpv, idx)
            zf, _ = pred_batch(Zpv, Apv, Wpv, idx)
            with torch.no_grad():
                tgt = fp.predict(zf, fp.action_encoder(act))
            qs.append(pred_loss(m, zq, act, tgt).item() * len(idx))
        out['pred_mse_qin'] = round(sum(qs) / min(len(Wpv), 2048), 6)
    return out


v_before = val(qm)
print('[full_cal] val before (RTN + observed ranges)', v_before, flush=True)
params = [p for m_ in rws + laqs for p in m_.parameters()]
curve, t1 = [], time.time()


def sign_step(ps, lr_t):
    with torch.no_grad():
        for p in ps:
            if p.grad is not None:
                p.sub_(lr_t * p.grad.sign()).clamp_(-0.5, 0.5)


if not a.seq:
    for step in range(a.steps):
        xi = torch.randint(len(X_tr), (a.bs,), generator=g)
        le = ((enc(qm, X_tr[xi]) - Y_tr[xi.to(DEV)]) ** 2).mean()
        z, act = pred_batch(Zp, Ap, Wp, torch.randint(len(Wp), (a.pbs,), generator=g))
        lp = pred_loss(qm, z, act)
        loss = le + lp
        for p in params:
            p.grad = None
        loss.backward()
        sign_step(params, LR * (1 - step / a.steps))
        if step % 100 == 0 or step == a.steps - 1:
            curve.append((step, round(le.item(), 6), round(lp.item(), 6)))
            print(f'[full_cal] step {step} enc {le.item():.6f} pred {lp.item():.6f} {time.time() - t1:.0f}s', flush=True)
else:
    side = lambda n: n.startswith('encoder.') or n.startswith('projector.')
    pe = [p for n, m_ in zip(names[:len(rws)], rws) if side(n) for p in m_.parameters()] + \
         [p for n, m_ in zip(names, laqs) if side(n) for p in m_.parameters()]
    pp = [p for n, m_ in zip(names[:len(rws)], rws) if not side(n) for p in m_.parameters()] + \
         [p for n, m_ in zip(names, laqs) if not side(n) for p in m_.parameters()]
    print(f'[full_cal] sequential: encoder-side params {len(pe)}, predictor-side params {len(pp)}', flush=True)
    for step in range(a.steps):                 # stage 1: encoder, projector
        xi = torch.randint(len(X_tr), (a.bs,), generator=g)
        le = ((enc(qm, X_tr[xi]) - Y_tr[xi.to(DEV)]) ** 2).mean()
        for p in params:
            p.grad = None
        le.backward()
        sign_step(pe, LR * (1 - step / a.steps))
        if step % 100 == 0 or step == a.steps - 1:
            curve.append((step, round(le.item(), 6), None))
            print(f'[full_cal] enc step {step} enc {le.item():.6f} {time.time() - t1:.0f}s', flush=True)
    tq = time.time()
    QIN['tr'] = qwindows(pb, qm); QIN['v'] = qwindows(pvb, qm)
    print(f'[full_cal] quantized-encoder window embeddings {len(QIN["tr"])}/{len(QIN["v"])} in {time.time() - tq:.0f}s', flush=True)
    PS = a.psteps or a.steps
    LRP = 1.0 / PS
    for step in range(PS):                      # stage 2: feed quantized encoder embeddings and fit to FP predictor outputs
        idx = torch.randint(len(Wp), (a.pbs,), generator=g)
        zq, act = pred_batch(QIN['tr'], Ap, Wp, idx)
        zf, _ = pred_batch(Zp, Ap, Wp, idx)
        with torch.no_grad():
            tgt = fp.predict(zf, fp.action_encoder(act))
        lp = pred_loss(qm, zq, act, tgt)
        for p in params:
            p.grad = None
        lp.backward()
        sign_step(pp, LRP * (1 - step / PS))
        if step % 100 == 0 or step == PS - 1:
            curve.append((a.steps + step, None, round(lp.item(), 6)))
            print(f'[full_cal] pred step {step} pred(qin) {lp.item():.6f} {time.time() - t1:.0f}s', flush=True)
train_s = time.time() - t1
v_after = val(qm)
print('[full_cal] val after', v_after, flush=True)

ranges_out = {}
for name, lq in zip(names, laqs):
    lo, hi = lq.lohi()
    ranges_out[name] = (lo.detach().cpu(), hi.detach().cpu(), a.abits)
for name, mod in Q.qlayers(qm, Q.PARTS):
    parametrize.remove_parametrizations(mod, 'weight', leave_parametrized=True)
out_dir = os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', a.out)
os.makedirs(out_dir, exist_ok=True)
torch.save({k: v_.detach().cpu() for k, v_ in qm.state_dict().items()}, os.path.join(out_dir, 'weights.pt'))
shutil.copy(os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', base[1], 'config.json'), os.path.join(out_dir, 'config.json'))
rpath = os.path.join('results', 'ranges', f'{a.out}.pt')
torch.save(ranges_out, rpath)
del qm
chk = load(a.out)
hooks, _ = Q.apply(chk, None, a.abits, Q.PARTS)
if a.attn_bits:
    hooks += Q.apply_attn(chk, a.attn_bits, ['encoder', 'predictor'])
assert Q.load_ranges(hooks, rpath, DEV) == len(hooks)
for _, h in hooks:
    h.mode = 'quant'
v_eval = val(chk)
print(f'[full_cal] saved {out_dir}, {rpath} ({len(ranges_out)} ranges). eval-path check {v_eval} (end of training {v_after})', flush=True)
row = dict(name=a.name, env=a.env, out=a.out, wbits=a.wbits, abits=a.abits, attn_bits=a.attn_bits, seq=a.seq, steps=a.steps, bs=a.bs, pbs=a.pbs, lr=LR,
           seed=a.seed, frames_train=len(X_tr), windows_train=int(len(Wp)), val_before=v_before, val_after=v_after,
           val_eval_path=v_eval, curve=curve, train_s=round(train_s, 1), total_s=round(time.time() - t_start, 1),
           time=time.strftime('%Y-%m-%d %H:%M'))
with open('results/full_cal.jsonl', 'a') as fo:
    fo.write(json.dumps(row) + '\n')
print(f'[full_cal] done {time.time() - t_start:.0f}s')
