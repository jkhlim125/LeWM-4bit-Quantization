"""Encoder calibration baseline that matches FP outputs (2026-11-27).

Question: if the principle of concurrent submission 3VSa1Kx7HD (match each module output to the FP model output, Module-MSE) is applied to this setup
(encoder W4A4, static per-tensor activations), how does it compare with predictor realignment (fitting to the quantized encoder space)?
What happens when the two are combined?

- Target: encoder (ViT) Linear/Conv. Same quantization granularity as evaluation (weight symmetric per-channel W4, activation static per-tensor A4)
- Learned (AutoRound style): per-weight rounding offset V∈[-0.5, 0.5] (scale fixed to RTN max-abs to keep the 4-bit grid),
  activation range lo/hi (initialized from the range file, within ±50% of the width). Both use straight-through, signSGD, linear lr decay
- Loss: MSE between the encoder output (192-dim embedding after the projector) and the FP output (encoder term of Module-MSE)
- Data: frames from training episodes excluding eval/calibration episodes. One frame per stride within 1000-frame blocks
- Output: data/checkpoints/<out>/ (weights with V applied, frozen to the 4-bit grid), results/ranges/<out>.pt (learned ranges),
  results/enc_cal.jsonl. Evaluate with +quant.abits=4 '+quant.parts=[encoder]' +quant.ranges_in=<range file>
  and no wbits (weights are already on the 4-bit grid; applying RTN again could erase V)
Usage: python src/enc_cal.py <name> --env tworoom --ranges results/ranges/enc_w4a4_tworoom.pt --out lewm_tworoom_enccal
"""
import argparse, json, os, shutil, sys, time
import numpy as np, h5py, torch
import hdf5plugin  # noqa: F401  dataset pixels are blosc-compressed and need the filter plugin
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm
from torch.nn.utils import parametrize

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--env', default='tworoom'); ap.add_argument('--ranges', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--wbits', type=int, default=4); ap.add_argument('--abits', type=int, default=4)
ap.add_argument('--steps', type=int, default=800); ap.add_argument('--bs', type=int, default=8)   # 32 takes about 10 s per step on M1 (memory pressure)
ap.add_argument('--blocks', type=int, default=16); ap.add_argument('--val_blocks', type=int, default=4)
ap.add_argument('--stride', type=int, default=8); ap.add_argument('--block_len', type=int, default=1000)
ap.add_argument('--lr', type=float, default=0.0)          # 0 means 1/steps (AutoRound default)
ap.add_argument('--learn_v', type=int, default=1); ap.add_argument('--learn_ranges', type=int, default=1)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device', default='mps')
a = ap.parse_args()
DEV = a.device
LR = a.lr or 1.0 / a.steps
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
base = {'tworoom': ('tworoom.h5', 'lewm_tworoom'), 'pusht': ('pusht_expert_train.h5', 'lewm_pusht'),
        'reacher': ('reacher.h5', 'lewm_reacher')}[a.env]
t_start = time.time()

# --- data: frames excluding eval/calibration episodes ---
f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', base[0]), 'r')
ep_idx = f['ep_idx'][:] if 'ep_idx' in f else f['episode_idx'][:]
assert f['pixels'].shape[1:] == (224, 224, 3), f"pixels {f['pixels'].shape}: not 224×224, would differ from the eval input"
step_idx = f['step_idx'][:]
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
pick = rng.choice(N // a.block_len, size=a.blocks + a.val_blocks, replace=False) * a.block_len


def load_frames(starts):
    out = []
    for s in starts:
        ph = int(rng.integers(0, a.stride))
        rows = np.arange(s + ph, s + a.block_len, a.stride)
        keep = ~held_mask[ep_idx[rows]]
        px = f['pixels'][s:s + a.block_len][ph::a.stride]
        out.append(px[keep[:len(px)]])
    return torch.from_numpy(np.concatenate(out))             # uint8 (n, 224, 224, 3), CPU


t0 = time.time()
X_tr, X_va = load_frames(np.sort(pick[:a.blocks])), load_frames(np.sort(pick[a.blocks:]))
print(f'[enc_cal] frames train {len(X_tr)}, val {len(X_va)}, held-out episodes {len(held)}, load {time.time() - t0:.0f}s', flush=True)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def enc(m, px):
    x = px.to(DEV).permute(0, 3, 1, 2).float() / 255.
    out = m.encoder((x - MEAN) / STD, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out)


def load(name):
    m = swm.wm.utils.load_pretrained(name).to(DEV).eval(); m.requires_grad_(False); return m


fp = load(base[1])
with torch.no_grad():
    Y_tr = torch.cat([enc(fp, X_tr[i:i + 64]) for i in range(0, len(X_tr), 64)])
    Y_va = torch.cat([enc(fp, X_va[i:i + 64]) for i in range(0, len(X_va), 64)])
del fp


def ste_round(x):
    return x + (torch.round(x) - x).detach()


class RoundW(torch.nn.Module):
    """w -> s·clamp(round(w/s + V)). s is fixed to the original weight's per-output-channel max-abs/qmax"""
    def __init__(self, w, bits):
        super().__init__()
        self.qmax = 2 ** (bits - 1) - 1
        flat = w.detach().reshape(w.shape[0], -1)
        self.register_buffer('s', (flat.abs().amax(1, keepdim=True).clamp(min=1e-8) / self.qmax))
        self.V = torch.nn.Parameter(torch.zeros_like(flat), requires_grad=bool(a.learn_v))

    def forward(self, w):
        flat = w.reshape(w.shape[0], -1)
        q = torch.clamp(ste_round(flat / self.s + self.V), -self.qmax, self.qmax) * self.s
        return q.reshape_as(w)


class LAQ(torch.nn.Module):
    """activation static per-tensor fake quant with a learned range. Same formula as quant.ActQuant (scale, zero point)"""
    def __init__(self, lo, hi, bits):
        super().__init__()
        self.n = 2 ** bits - 1
        self.register_buffer('lo0', lo.detach().clone()); self.register_buffer('w0', (hi - lo).detach().clone())
        self.u = torch.nn.Parameter(torch.zeros(()), requires_grad=bool(a.learn_ranges))
        self.v = torch.nn.Parameter(torch.zeros(()), requires_grad=bool(a.learn_ranges))

    def lohi(self):
        return self.lo0 + self.u * self.w0, self.lo0 + self.w0 + self.v * self.w0

    def __call__(self, mod, args):
        x = args[0]
        lo, hi = self.lohi()
        scale = ((hi - lo) / self.n).clamp(min=1e-8)
        zp = ste_round(-lo / scale)
        q = torch.clamp(ste_round(x / scale) + zp, 0, self.n)
        return ((q - zp) * scale,) + tuple(args[1:])


qm = load(base[1])
R = torch.load(a.ranges, map_location='cpu')
rws, laqs, names = [], [], []
for name, mod in Q.qlayers(qm, ['encoder']):
    rw = RoundW(mod.weight, a.wbits).to(DEV)
    parametrize.register_parametrization(mod, 'weight', rw)
    lo, hi, bits = R[name]
    assert bits == a.abits, (name, bits)
    lq = LAQ(lo.to(DEV), hi.to(DEV), a.abits).to(DEV)
    mod.register_forward_pre_hook(lq)
    rws.append(rw); laqs.append(lq); names.append(name)
print(f'[enc_cal] {len(rws)} encoder layers, steps {a.steps}, bs {a.bs}, lr {LR:.2e}, learn_v {a.learn_v}, learn_ranges {a.learn_ranges}', flush=True)


@torch.no_grad()
def val(m):
    err, rel = [], []
    for i in range(0, len(X_va), 64):
        z = enc(m, X_va[i:i + 64]); y = Y_va[i:i + 64]
        err.append(((z - y) ** 2).mean(1)); rel.append(((z - y) ** 2).sum(1) / (y ** 2).sum(1))
    return dict(mse=round(torch.cat(err).mean().item(), 6), rel_med=round(torch.cat(rel).median().item(), 5))


v_before = val(qm)
print('[enc_cal] val before (RTN + range file)', v_before, flush=True)
params = [p for m_ in rws + laqs for p in m_.parameters() if p.requires_grad]
g = torch.Generator(device='cpu').manual_seed(a.seed)
curve, t1 = [], time.time()
for step in range(a.steps):
    idx = torch.randint(len(X_tr), (a.bs,), generator=g)
    loss = ((enc(qm, X_tr[idx]) - Y_tr[idx.to(DEV)]) ** 2).mean()
    for p in params:
        p.grad = None
    loss.backward()
    lr_t = LR * (1 - step / a.steps)
    with torch.no_grad():
        for rw in rws:
            if rw.V.grad is not None:
                rw.V.sub_(lr_t * rw.V.grad.sign()).clamp_(-0.5, 0.5)
        for lq in laqs:
            for p in (lq.u, lq.v):
                if p.grad is not None:
                    p.sub_(lr_t * p.grad.sign()).clamp_(-0.5, 0.5)
    if step % 100 == 0 or step == a.steps - 1:
        curve.append((step, round(loss.item(), 6)))
        print(f'[enc_cal] step {step} loss {loss.item():.6f} {time.time() - t1:.0f}s', flush=True)
train_s = time.time() - t1
v_after = val(qm)
print('[enc_cal] val after', v_after, flush=True)
flips = 0
with torch.no_grad():                                     # number of integer codes that differ from RTN
    for name, mod in Q.qlayers(qm, ['encoder']):
        rw = mod.parametrizations.weight[0]
        w0 = mod.parametrizations.weight.original.reshape(rw.V.shape)
        flips += (torch.round(w0 / rw.s + rw.V) != torch.round(w0 / rw.s)).sum().item()

# --- freeze: save weights with V applied and check that the eval path (quant.ActQuant) gives the same value ---
ranges_out = {}
for name, lq in zip(names, laqs):
    lo, hi = lq.lohi()
    ranges_out[name] = (lo.detach().cpu(), hi.detach().cpu(), a.abits)
for name, mod in Q.qlayers(qm, ['encoder']):
    parametrize.remove_parametrizations(mod, 'weight', leave_parametrized=True)
out_dir = os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', a.out)
os.makedirs(out_dir, exist_ok=True)
torch.save({k: v_.detach().cpu() for k, v_ in qm.state_dict().items()}, os.path.join(out_dir, 'weights.pt'))
shutil.copy(os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', base[1], 'config.json'), os.path.join(out_dir, 'config.json'))
rpath = os.path.join('results', 'ranges', f'{a.out}.pt')
torch.save(ranges_out, rpath)
del qm
chk = load(a.out)
hooks, _ = Q.apply(chk, None, a.abits, ['encoder'])
assert Q.load_ranges(hooks, rpath, DEV) == len(hooks)
for _, h in hooks:
    h.mode = 'quant'
v_eval = val(chk)
print(f'[enc_cal] saved {out_dir}, {rpath}. eval-path check {v_eval} (end of training {v_after})', flush=True)
row = dict(name=a.name, env=a.env, out=a.out, ranges_in=a.ranges, wbits=a.wbits, abits=a.abits, steps=a.steps, bs=a.bs,
           lr=LR, learn_v=a.learn_v, learn_ranges=a.learn_ranges, seed=a.seed, frames_train=len(X_tr), frames_val=len(X_va),
           val_before=v_before, val_after=v_after, val_eval_path=v_eval, code_flips=int(flips), curve=curve,
           train_s=round(train_s, 1), total_s=round(time.time() - t_start, 1), time=time.strftime('%Y-%m-%d %H:%M'))
with open('results/enc_cal.jsonl', 'a') as fo:
    fo.write(json.dumps(row) + '\n')
print(f'[enc_cal] done {time.time() - t_start:.0f}s')
