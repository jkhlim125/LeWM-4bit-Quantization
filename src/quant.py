"""LeWM fake quantization (same granularity as the WM-Quant base setting).

- weight: symmetric per-channel (one scale per output channel), round-to-nearest
- activation: asymmetric static per-tensor, min/max calibration
- targets: nn.Linear, nn.Conv2d inside the selected top-level components (encoder, predictor, action_encoder, projector, pred_proj)
Computation is in float (fake quant), so results speak to success-rate changes only, not speed.
"""
import torch
import torch.nn as nn

PARTS = ['encoder', 'predictor', 'action_encoder', 'projector', 'pred_proj']


def qlayers(model, parts):
    for p in parts:
        for name, m in getattr(model, p).named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                yield f'{p}.{name}', m


@torch.no_grad()
def quantize_weight_(w, bits):
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(flat / scale), -qmax, qmax)
    w.copy_((q * scale).reshape_as(w))


HR, HW = 32.0, 0.001          # stats histogram: range [-HR, HR), bin width HW. Out-of-range values go to the end bins; min/max are tracked exactly
HB = int(round(2 * HR / HW))


class ActQuant:
    """forward pre-hook. mode='observe' collects min/max only; 'quant' applies fake quant."""

    def __init__(self, bits):
        self.bits, self.mode = bits, 'observe'
        self.lo, self.hi = None, None
        self.frozen = False          # True if ranges came from load_ranges. During observe, pass through without changing the range
        # 2026-11-28 adaLN input experiment: neg_mode='zero' sets FP negative elements to 0; 'bc' subtracts the per-channel
        # mean shift E[q(x)-x] collected during calibration, which acts as bias correction. None leaves the original computation
        self.neg_mode = None
        self.bc_sum, self.bc_n = None, 0
        # 2026-11-29 night batch: stats=True collects a histogram (width HW, range ±HR) and per-channel min/max during calibration (percentile, MSE and per-channel ranges are computed later).
        # sample_p>0 randomly collects that fraction of rows during observe (dedicated generator, so the CEM random stream is untouched). vec is the fixed vector added in neg_mode='shiftvec'
        self.stats, self.hist, self.ch_lo, self.ch_hi = False, None, None, None
        self.sample_p, self.samples, self.gen = 0.0, [], None
        self.vec = None

    def reset_obs(self):
        """Clear collected values before the next draw in repeated calibration sampling (calib_sweep)."""
        self.lo, self.hi, self.hist, self.ch_lo, self.ch_hi, self.samples = None, None, None, None, None, []

    def __call__(self, module, args):
        x = args[0]
        if self.mode == 'observe':
            if self.sample_p > 0:
                rows = x.detach().reshape(-1, x.shape[-1])
                k = max(1, int(rows.shape[0] * self.sample_p))
                if self.gen is None:
                    self.gen = torch.Generator().manual_seed(0)
                idx = torch.randint(rows.shape[0], (k,), generator=self.gen).to(rows.device)
                self.samples.append(rows[idx].float())   # moved at save time to avoid a .cpu() sync on every call
            if self.frozen:
                if self.neg_mode in ('bc', 'shift') and self.lo is not None:
                    xd = x.detach().float()
                    d = (self._fq(xd) - xd).reshape(-1, xd.shape[-1])
                    self.bc_sum = d.sum(0) if self.bc_sum is None else self.bc_sum + d.sum(0)
                    self.bc_n += d.shape[0]
                return None
            lo, hi = x.detach().min(), x.detach().max()
            self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
            self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)
            if self.stats:
                xf = x.detach().float()
                hc = torch.histc(xf.clamp(-HR, HR - HW / 2), bins=HB, min=-HR, max=HR).to(torch.int64)  # 12x faster than bincount (MPS)
                self.hist = hc if self.hist is None else self.hist + hc
                r = xf.reshape(-1, xf.shape[-1])
                cl, ch = r.amin(0), r.amax(0)
                self.ch_lo = cl if self.ch_lo is None else torch.minimum(self.ch_lo, cl)
                self.ch_hi = ch if self.ch_hi is None else torch.maximum(self.ch_hi, ch)
            return None
        if self.neg_mode == 'shiftvec':
            # 2026-11-29 night: add a fixed vector loaded from file, without quantization (tests direction specificity and size of the mean error)
            return (x + self.vec.to(x.dtype),) + tuple(args[1:])
        if self.neg_mode == 'shift':
            # 2026-11-29: add only the mean quantization error measured during calibration to the FP input, without quantization (is the mean bias sufficient?)
            d = (self.bc_sum / self.bc_n).to(x.dtype) if self.bc_n > 0 else 0.0
            return (x + d,) + tuple(args[1:])
        y = self._fq(x)
        if self.neg_mode == 'zero':
            y = torch.where(x < 0, torch.zeros_like(y), y)
        elif self.neg_mode == 'fpneg':
            # 2026-11-29: keep negative elements at FP; quantize positives with the range file
            y = torch.where(x < 0, x, y)
        elif self.neg_mode == 'bc' and self.bc_n > 0:
            y = y - (self.bc_sum / self.bc_n).to(y.dtype)
        return (y,) + tuple(args[1:])

    def _fq(self, x):
        n = 2 ** self.bits - 1
        scale = ((self.hi - self.lo) / n).clamp(min=1e-8)
        zp = torch.round(-self.lo / scale)
        q = torch.clamp(torch.round(x / scale) + zp, 0, n)
        return (q - zp) * scale


def apply(model, wbits=None, abits=None, parts=PARTS, include=None, exclude=None, wskip_prefix=None):
    """Quantize weights in place and return the activation hooks (switched to quant mode after calibration).
    If include is given, quantize only layers whose name contains one of its strings (for encoder layer-range experiments).
    If exclude is given, layers whose name contains one of its strings keep FP weights and activations (control path FP experiment, 2026-11-28)."""
    hooks, n = [], 0
    for name, m in qlayers(model, parts):
        if include and not any(k in name for k in include):
            continue
        if exclude and any(k in name for k in exclude):
            continue
        n += 1
        # wskip_prefix: layers starting with this prefix are not re-quantized (when adding other components to an encoder checkpoint already calibrated to 4-bit, 2026-11-28)
        if wbits and not (wskip_prefix and any(name.startswith(p) for p in wskip_prefix)):
            quantize_weight_(m.weight, wbits)
        if abits:
            h = ActQuant(abits)
            m.register_forward_pre_hook(h)
            hooks.append((name, h))
    return hooks, n


def weight_mb(model, wbits=None, parts=PARTS, base_bits=16, include=None, exclude=None):
    """Weight memory (MB). Quantized Linear/Conv weights count at wbits, other parameters at base_bits (fp16).
    Per-channel scales (fp16, one per output channel) are included."""
    qnames = {id(m.weight): m for n_, m in qlayers(model, parts)
              if (not include or any(k in n_ for k in include)) and not (exclude and any(k in n_ for k in exclude))} if wbits else {}
    bits = 0
    for p in model.parameters():
        if id(p) in qnames:
            bits += p.numel() * wbits + p.shape[0] * 16
        else:
            bits += p.numel() * base_bits
    return bits / 8 / 1e6


GROUPS = {'encoder': ['encoder'], 'predictor': ['predictor'], 'rest': ['action_encoder', 'projector', 'pred_proj']}


def apply_mixed(model, spec):
    """spec: {'encoder': [wbits, abits], 'predictor': [w, a], 'rest': [w, a]}. Missing or None values stay FP."""
    hooks, n = [], 0
    for g, ba in spec.items():
        if not ba:
            continue
        w, a = (list(ba) + [None])[:2]
        h, k = apply(model, w, a, GROUPS[g])
        hooks += h; n += k
    return hooks, n


def weight_mb_mixed(model, spec, base_bits=16):
    qbits = {}
    for g, ba in spec.items():
        if ba and ba[0]:
            for _, m in qlayers(model, GROUPS[g]):
                qbits[id(m.weight)] = ba[0]
    bits = 0
    for p in model.parameters():
        b = qbits.get(id(p))
        bits += p.numel() * b + p.shape[0] * 16 if b else p.numel() * base_bits
    return bits / 8 / 1e6


def save_ranges(hooks, path):
    """Save activation min/max from calibration to a file, so training (realign) and evaluation use the same quantized encoder."""
    torch.save({n: (h.lo.detach().cpu(), h.hi.detach().cpu(), h.bits) for n, h in hooks if h.lo is not None}, path)


def save_stats(hooks, path):
    """Save the histogram (nonzero bins only) and per-channel min/max of stats=True hooks. src/make_ranges.py computes ranges (percentile, MSE, per-channel) from this file."""
    out = {}
    for n, h in hooks:
        if h.lo is None or h.hist is None:
            continue
        hc = h.hist.detach().cpu()
        nz = torch.nonzero(hc).squeeze(1)
        out[n] = dict(lo=h.lo.detach().cpu(), hi=h.hi.detach().cpu(), bits=h.bits, hist_idx=nz.int(), hist_cnt=hc[nz],
                      ch_lo=h.ch_lo.detach().cpu(), ch_hi=h.ch_hi.detach().cpu(), HR=HR, HW=HW)
    torch.save(out, path)


def save_samples(hooks, path):
    """Save rows collected by sample_p>0 hooks."""
    torch.save({n: torch.cat(h.samples).cpu() for n, h in hooks if h.samples}, path)


def load_ranges(hooks, path, device):
    """Only hooks named in the file get ranges and are frozen. Other hooks calibrate as usual."""
    d = torch.load(path, map_location='cpu')
    n = 0
    for name, h in hooks:
        if name in d:
            lo, hi, bits = d[name]
            assert bits == h.bits, (name, bits, h.bits)
            h.lo, h.hi, h.frozen = lo.to(device), hi.to(device), True
            n += 1
    return n


# ---------------------------------------------------------------------------
# Attention matmul input quantization (added 2026-11-24). The default setting (above) quantizes only nn.Linear/Conv2d inputs and
# keeps the inputs of the QK^T and softmax·V matmuls in FP. This is a candidate cause of the gap to WM-Quant numbers, so this option applies
# the same asymmetric static per-tensor fake quant to these four tensors (Q, K, softmax output P, V) as well.
# Active only when the module has an _aq dict; otherwise the computation is unchanged.
import math
import torch.nn.functional as F


def _aq(module, key, x):
    h = module._aq[key]
    r = h(None, (x,))
    return x if r is None else r[0]


def _install_attn_patches():
    import transformers.models.vit.modeling_vit as mv
    from stable_worldmodel.wm.lewm import module as lm
    if getattr(mv, '_lewmq_patched', False):
        return
    orig_eager = mv.eager_attention_forward

    def eager_q(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        if not hasattr(module, '_aq'):
            return orig_eager(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
        if scaling is None:
            scaling = query.size(-1) ** -0.5
        query, key = _aq(module, 'q', query), _aq(module, 'k', key)
        w = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        w, value = _aq(module, 'p', w), _aq(module, 'v', value)
        out = torch.matmul(w, value).transpose(1, 2).contiguous()
        return out, w

    mv.eager_attention_forward = eager_q
    orig_fwd = lm.Attention.forward

    def attn_fwd(self, x, causal=True):
        if not hasattr(self, '_aq'):
            return orig_fwd(self, x, causal)
        from einops import rearrange
        x = self.norm(x)
        q, k, v = (rearrange(t, 'b t (h d) -> b h t d', h=self.heads) for t in self.to_qkv(x).chunk(3, dim=-1))
        q, k = _aq(self, 'q', q), _aq(self, 'k', k)
        w = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if causal:
            T = w.shape[-1]
            w = w.masked_fill(torch.ones(T, T, dtype=torch.bool, device=w.device).triu(1), float('-inf'))
        w = F.softmax(w, dim=-1)
        w, v = _aq(self, 'p', w), _aq(self, 'v', v)
        out = rearrange(torch.matmul(w, v), 'b h t d -> b t (h d)')
        return self.to_out(out)

    lm.Attention.forward = attn_fwd
    mv._lewmq_patched = True


def apply_attn(model, bits, parts=('encoder', 'predictor')):
    """Attach four Q/K/P/V quantizers to each attention module of the selected components and return them as a hook list."""
    import transformers.models.vit.modeling_vit as mv
    from stable_worldmodel.wm.lewm import module as lm
    _install_attn_patches()
    hooks = []
    for p in parts:
        if p not in ('encoder', 'predictor'):
            continue
        root = getattr(model, p)
        if p == 'encoder':
            root.config._attn_implementation = 'eager'
        for name, m in root.named_modules():
            if isinstance(m, (mv.ViTAttention, lm.Attention)):
                m._aq = {k: ActQuant(bits) for k in ('q', 'k', 'p', 'v')}
                hooks += [(f'{p}.{name}.attn_{k}', h) for k, h in m._aq.items()]
    return hooks
