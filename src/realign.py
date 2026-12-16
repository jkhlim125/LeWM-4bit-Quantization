"""After quantizing the encoder, realign the predictor to the quantized encoder's embeddings (experiment 2, 2026-11-24).

Question: does encoder W4A4 hurt planning because "the encoder output space drifts away from the space the predictor learned"?
If so, keeping the encoder fixed and realigning only the predictor to the quantized encoder outputs should restore the success rate.

- The encoder (+projector) is frozen. Frame embeddings are precomputed once with the quantized encoder (activation ranges fixed from file, same as evaluation)
  and once with the FP encoder
- Only predictor, action_encoder, pred_proj are briefly trained with the original LeWM loss: 3-frame context teacher forcing,
  MSE to the 1-step-ahead embedding (pred_loss in le-wm train.py lejepa_forward). The SIGReg term is dropped because the encoder is frozen
- Control (target fp): train on FP encoder embeddings with the same data, steps and settings, to isolate the effect of extra training itself
- Episodes containing the eval episodes (seed 42-46, 50 each) and calibration episodes (seed 1234, 4) are excluded from training and validation
- Output: data/checkpoints/<out>_<target>/ (weights.pt, config.json), one line per run in results/realign.jsonl
Usage: python src/realign.py <name> --ranges results/ranges/enc_w4a4_tworoom.pt --targets q,fp --steps 4000
"""
import argparse, json, math, os, shutil, sys, time
import numpy as np, h5py, torch
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import stable_worldmodel as swm

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--ranges', required=True)
ap.add_argument('--wbits', type=int, default=4); ap.add_argument('--abits', type=int, default=4)
ap.add_argument('--parts', default='encoder')
ap.add_argument('--targets', default='q,fp')
ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--wd', type=float, default=1e-3)
ap.add_argument('--warmup', type=int, default=100)
ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--val_blocks', type=int, default=10)
ap.add_argument('--block_len', type=int, default=1000); ap.add_argument('--enc_bs', type=int, default=64)
ap.add_argument('--stride', type=int, default=5)   # encode one frame per stride within a block. Windows use frame skip 5, so stride 5 still builds the same windows
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device', default='mps')
ap.add_argument('--out', default='lewm_tworoom_realign'); ap.add_argument('--policy', default='lewm_tworoom')
ap.add_argument('--dataset', default='tworoom.h5')
ap.add_argument('--qat', default='')   # e.g. '4,4'. Train with weight/activation fake quant (STE) on predictor, action_encoder, pred_proj
ap.add_argument('--qat_parts', default='predictor,action_encoder,pred_proj')
a = ap.parse_args()
from torch.nn.utils import parametrize


class WQ(torch.nn.Module):
    """Apply weight symmetric per-channel RTN in forward and pass gradients through (straight-through). Same formula as quant.quantize_weight_"""
    def __init__(self, bits):
        super().__init__(); self.qmax = 2 ** (bits - 1) - 1

    def forward(self, w):
        flat = w.reshape(w.shape[0], -1)
        scale = flat.abs().amax(1, keepdim=True).clamp(min=1e-8) / self.qmax
        q = (torch.clamp(torch.round(flat / scale), -self.qmax, self.qmax) * scale).reshape_as(w)
        return w + (q - w).detach()


class AQ:
    """activation asymmetric static per-tensor fake quant. Collect min/max in observe, then apply with STE in quant"""
    def __init__(self, bits):
        self.bits, self.n, self.lo, self.hi, self.mode = bits, 2 ** bits - 1, None, None, 'observe'

    def __call__(self, mod, args):
        x = args[0]
        if self.mode == 'observe':
            lo, hi = x.detach().min(), x.detach().max()
            self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
            self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)
            return None
        scale = ((self.hi - self.lo) / self.n).clamp(min=1e-8)
        zp = torch.round(-self.lo / scale)
        q = (torch.clamp(torch.round(x / scale) + zp, 0, self.n) - zp) * scale
        return (x + (q - x).detach(),) + tuple(args[1:])
DEV, H, T, SKIP = a.device, 3, 5, 5
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
t_start = time.time()

f = h5py.File(os.path.join(os.environ['STABLEWM_HOME'], 'datasets', a.dataset), 'r')
act_all = f['action'][:]
mu, sd = np.nanmean(act_all, 0), np.nanstd(act_all, 0)
ep_idx = f['ep_idx'][:] if 'ep_idx' in f else f['episode_idx'][:]   # TwoRoom uses ep_idx, PushT uses episode_idx
assert f['pixels'].shape[1:] == (224, 224, 3), f"pixels {f['pixels'].shape}: not 224×224, would differ from the eval input"
step_idx = f['step_idx'][:]
N = len(act_all)
isnan = np.isnan(act_all).any(1)
nan_cum = np.concatenate([[0], np.cumsum(isnan)])

# --- exclude eval/calibration episodes (reproduces eval_q.py sampling exactly) ---
eplen = np.zeros(ep_idx.max() + 1, dtype=np.int64)
np.maximum.at(eplen, ep_idx, step_idx + 1)
valid = np.nonzero(step_idx <= eplen[ep_idx] - 25 - 1)[0]
excl = set()
eval_rows = {}
for s in [42, 43, 44, 45, 46]:
    g = np.random.default_rng(s)
    rows = np.sort(valid[g.choice(len(valid), size=50, replace=False)])
    eval_rows[s] = rows
    excl |= set(ep_idx[rows].tolist())
g2 = np.random.default_rng(1234)
excl |= set(ep_idx[valid[g2.choice(len(valid), size=4, replace=False)]].tolist())
print(f'[realign] valid starts {len(valid)}, excluded episodes {len(excl)}, seed42 first rows {eval_rows[42][:5].tolist()}')
excl_mask = np.zeros(ep_idx.max() + 1, dtype=bool); excl_mask[list(excl)] = True

# --- data blocks: 1000-frame chunks aligned to chunk (100 frame) boundaries ---
nb_all = N // a.block_len
pick = rng.choice(nb_all, size=a.blocks + a.val_blocks, replace=False)
starts = np.sort(pick[:a.blocks]) * a.block_len
vstarts = np.sort(pick[a.blocks:]) * a.block_len
all_starts = np.concatenate([starts, vstarts])
assert SKIP % a.stride == 0
STEP = SKIP // a.stride                                    # local index gap between neighboring frames in a window
M = a.block_len // a.stride                                # frames encoded per block
phases = rng.integers(0, a.stride, size=len(all_starts))  # different start phase per block
G = [s + ph + a.stride * np.arange(M) for s, ph in zip(all_starts, phases)]
glob = np.concatenate(G)                                   # local -> global row (block bi starts at local bi*M)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def load_model():
    m = swm.wm.utils.load_pretrained(a.policy).to(DEV).eval()
    m.requires_grad_(False)
    return m


fp = load_model()
qm = load_model()
hooks, nq = Q.apply(qm, a.wbits, a.abits, a.parts.split(','))
nl = Q.load_ranges(hooks, a.ranges, DEV)
assert nl == len(hooks), f'ranges cover {nl}/{len(hooks)} hooks'
for _, h in hooks:
    h.mode = 'quant'
print(f'[realign] quantized {nq} layers in {a.parts}, fixed ranges {nl}/{len(hooks)}')


@torch.no_grad()
def encode(m, px):
    x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float() / 255.
    x = (x - MEAN) / STD
    out = m.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return m.projector(out)


t0 = time.time()
E = {'fp': torch.empty(len(glob), 192, device=DEV), 'q': torch.empty(len(glob), 192, device=DEV)}
for bi, s in enumerate(all_starts):
    px = f['pixels'][s:s + a.block_len][phases[bi]::a.stride][:M]
    lo = bi * M
    for i in range(0, M, a.enc_bs):
        j = min(i + a.enc_bs, M)                            # batch is shorter at the block end
        E['fp'][lo + i: lo + j] = encode(fp, px[i:j])
        E['q'][lo + i: lo + j] = encode(qm, px[i:j])
    if bi % 10 == 0:
        print(f'[realign] encoded block {bi + 1}/{len(all_starts)}  {time.time() - t0:.0f}s', flush=True)
enc_secs = time.time() - t0
if 'fpnoise' in a.targets.split(','):
    # noise control: FP embedding + quantization residual (E_q - E_fp) with its mean (systematic shift) removed, shuffled across frames.
    # noise size and distribution match quantization, but there is no content correspondence and no systematic shift
    resid = E['q'] - E['fp']
    resid = resid - resid.mean(0, keepdim=True)
    perm = torch.randperm(len(resid), generator=torch.Generator(device='cpu').manual_seed(a.seed + 7)).to(DEV)
    E['fpnoise'] = E['fp'] + resid[perm]
    print(f"[realign] fpnoise: residual rel norm {(resid.norm(dim=1) / E['fp'].norm(dim=1)).median().item():.3f}", flush=True)
del qm
torch.mps.empty_cache() if DEV == 'mps' else None

# action block (the 5 steps following each frame, normalized, row-major 10-dim). Frames past the block end are zero-filled and filtered by the window condition
A = np.zeros((len(glob), SKIP * 2), dtype=np.float32)
for i, g in enumerate(glob):
    blk = act_all[g:g + SKIP]
    if len(blk) == SKIP:
        A[i] = ((blk - mu) / sd).reshape(-1)
A = torch.from_numpy(np.nan_to_num(A)).to(DEV)


def windows(block_ids, n_frames):
    """Local indices of start points whose n_frames window (frame skip 5) lies in one episode within the block, whose used actions have no NaN,
    and whose episode is not excluded"""
    span = SKIP * (n_frames - 1)
    out = []
    for bi in block_ids:
        r = G[bi][:M - STEP * (n_frames - 1)]
        ok = ep_idx[r] == ep_idx[r + span]
        ok &= ~excl_mask[ep_idx[r]]
        ok &= (nan_cum[r + span] - nan_cum[r]) == 0          # actions of the context frames (the last frame's action is unused)
        out.append(bi * M + np.nonzero(ok)[0])
    return np.concatenate(out)


W_tr = windows(range(a.blocks), H + 1)
W_va = windows(range(a.blocks, a.blocks + a.val_blocks), H + T)
print(f'[realign] train windows {len(W_tr)}, val windows {len(W_va)}, encode {enc_secs:.0f}s')
off_tr = torch.arange(H + 1, device=DEV) * STEP
off_va = torch.arange(H + T, device=DEV) * STEP


@torch.no_grad()
def val_metrics(m, n_max=2048):
    """Median 1-5 step autoregressive relative error on validation windows. Three pairings:
    qq = quantized context → quantized target (what planning with a quantized encoder compares)
    ff = FP context → FP target, qf = quantized context → FP target"""
    m.eval()
    idx = torch.from_numpy(W_va[:n_max]).to(DEV)
    fr = idx[:, None] + off_va                              # (B, 8)
    ae = m.action_encoder(A[fr])                           # (B, 8, 192)
    res = {}
    for key, cs, ts in [('qq', 'q', 'q'), ('ff', 'fp', 'fp'), ('qf', 'q', 'fp')]:
        z = E[cs][fr]; tg = E[ts][fr][:, H:]
        embs = list(z[:, :H].unbind(1))
        for t in range(T):
            lo = t
            e = torch.stack(embs[lo:], 1)
            embs.append(m.predict(e, ae[:, lo:H + t])[:, -1])
        p = torch.stack(embs[H:], 1)
        rel = ((p - tg) ** 2).sum(-1) / (tg ** 2).sum(-1)
        res[key] = [round(x, 5) for x in rel.median(0).values.tolist()]
    return res


base_val = val_metrics(fp)
print('[realign] original predictor val', json.dumps(base_val), flush=True)
rows_out = []
cfg_src = os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', a.policy, 'config.json')

for tgt in a.targets.split(','):
    torch.manual_seed(a.seed)
    m = load_model()
    train_parts = [m.predictor, m.action_encoder, m.pred_proj]
    qat_hooks, qat_mods = [], []
    if a.qat:
        wb, ab = [int(x) for x in a.qat.split(',')]
        for qn, qmod in Q.qlayers(m, a.qat_parts.split(',')):
            parametrize.register_parametrization(qmod, 'weight', WQ(wb))
            h = AQ(ab); qmod.register_forward_pre_hook(h)
            qat_hooks.append((qn, h)); qat_mods.append(qmod)
        with torch.no_grad():                               # set and freeze activation ranges on 16 training batches
            gcal = torch.Generator(device='cpu').manual_seed(a.seed + 1)
            Wc = torch.from_numpy(W_tr)
            for _ in range(16):
                idx = Wc[torch.randint(len(Wc), (a.bs,), generator=gcal)].to(DEV)
                fr = idx[:, None] + off_tr
                m.predict(E[tgt][fr][:, :H], m.action_encoder(A[fr[:, :H]]))
        for _, h in qat_hooks:
            h.mode = 'quant'
        print(f'[realign] QAT on {len(qat_mods)} layers in {a.qat_parts} (W{wb}A{ab}), ranges fixed after 16 batches', flush=True)
    params = [p for mod in train_parts for p in mod.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    for mod in train_parts:
        mod.train()
    g = torch.Generator(device='cpu').manual_seed(a.seed)
    Wt = torch.from_numpy(W_tr)
    curve, t1 = [], time.time()
    for step in range(a.steps):
        idx = Wt[torch.randint(len(Wt), (a.bs,), generator=g)].to(DEV)
        fr = idx[:, None] + off_tr                          # (B, 4)
        z = E[tgt][fr]
        ae = m.action_encoder(A[fr[:, :H]])
        pred = m.predict(z[:, :H], ae)
        loss = (pred - z[:, 1:H + 1]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 200 == 0 or step == a.steps - 1:
            curve.append((step, round(loss.item(), 5)))
            print(f'[realign] target={tgt} step {step} loss {loss.item():.5f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t1:.0f}s', flush=True)
    train_secs = time.time() - t1
    v = val_metrics(m)
    print(f'[realign] target={tgt} val', json.dumps(v), flush=True)
    out_dir = os.path.join(os.environ['STABLEWM_HOME'], 'checkpoints', f'{a.out}_{tgt}')
    os.makedirs(out_dir, exist_ok=True)
    if a.qat:
        # range file for evaluation: input range file (encoder etc.) + predictor-side ranges fixed during training. Evaluation runs from this file without calibration
        allr = torch.load(a.ranges, map_location='cpu')
        allr.update({n: (h.lo.detach().cpu(), h.hi.detach().cpu(), h.bits) for n, h in qat_hooks})
        rpath = os.path.join('results', 'ranges', f'{a.out}_{tgt}_all.pt')
        torch.save(allr, rpath)
        print(f'[realign] saved {len(allr)} ranges to {rpath}', flush=True)
        for qmod in qat_mods:                               # keep the trained FP weights and remove fake quant (evaluation re-applies the same RTN)
            parametrize.remove_parametrizations(qmod, 'weight', leave_parametrized=False)
    m.requires_grad_(False)
    torch.save({k: v_.detach().cpu() for k, v_ in m.state_dict().items()}, os.path.join(out_dir, 'weights.pt'))
    shutil.copy(cfg_src, os.path.join(out_dir, 'config.json'))
    row = dict(name=a.name, target=tgt, ckpt=f'{a.out}_{tgt}', quant=dict(wbits=a.wbits, abits=a.abits, parts=a.parts),
               ranges=a.ranges, qat=a.qat, blocks=a.blocks, val_blocks=a.val_blocks, stride=a.stride, steps=a.steps, bs=a.bs, lr=a.lr, wd=a.wd, seed=a.seed,
               train_windows=int(len(W_tr)), val_windows=int(min(len(W_va), 2048)), excluded_episodes=len(excl),
               val_before=base_val, val_after=v, curve=curve, encode_s=round(enc_secs, 1),
               train_s=round(train_secs, 1), time=time.strftime('%Y-%m-%d %H:%M'))
    rows_out.append(row)
    with open('results/realign.jsonl', 'a') as fo:
        fo.write(json.dumps(row) + '\n')
    del m, opt
print(f'[realign] done {time.time() - t_start:.0f}s')
