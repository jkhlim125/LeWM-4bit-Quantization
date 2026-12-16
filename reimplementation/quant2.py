"""Clean-room fake quantization for LeWM (v2).

Spec (only source used):
- targets: nn.Linear and nn.Conv2d inside the chosen top-level parts
  (encoder, predictor, action_encoder, projector, pred_proj).
- weight: symmetric per-output-channel RTN, applied once before evaluation.
    qmax = 2^(b-1) - 1, scale_c = max|w_c| / qmax (min 1e-8),
    q = clamp(round(w / scale), -qmax, qmax), w <- q * scale.
- activation: static per-tensor asymmetric fake quant on the INPUT of each
  target layer, range (lo, hi) looked up by layer name in a range file.
    n = 2^b - 1, scale = (hi - lo) / n (min 1e-8), zp = round(-lo / scale),
    q = clamp(round(x / scale) + zp, 0, n), x <- (q - zp) * scale.
- variant "neg zero": for layers whose name contains a given substring
  (adaLN_modulation), quantized elements whose FP input was negative are set
  to 0.

Mechanism: each target layer is swapped for a subclass (QLinear / QConv2d)
whose forward quantizes its own input. No forward hooks are used.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PARTS = ('encoder', 'predictor', 'action_encoder', 'projector', 'pred_proj')


# --------------------------------------------------------------------------
# primitive ops
# --------------------------------------------------------------------------

def rtn_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-channel round-to-nearest. Channel axis = dim 0."""
    qmax = 2 ** (bits - 1) - 1
    w = w.detach()
    absmax = w.reshape(w.shape[0], -1).abs().amax(dim=1)
    scale = torch.clamp(absmax / qmax, min=1e-8)
    scale = scale.reshape(-1, *([1] * (w.dim() - 1)))
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


def act_qparams(lo, hi, bits: int):
    """(scale, zp, n) for static per-tensor asymmetric quant, float32 tensors."""
    n = 2 ** bits - 1
    lo = torch.as_tensor(lo, dtype=torch.float32).detach().reshape(())
    hi = torch.as_tensor(hi, dtype=torch.float32).detach().reshape(())
    scale = torch.clamp((hi - lo) / n, min=1e-8)
    zp = torch.round(-lo / scale)
    return scale, zp, n


def fake_quant_act(x, scale, zp, n: int, neg_zero: bool = False):
    q = torch.clamp(torch.round(x / scale) + zp, 0, n)
    xq = (q - zp) * scale
    if neg_zero:
        xq = torch.where(x < 0, torch.zeros_like(xq), xq)
    return xq


# --------------------------------------------------------------------------
# swapped-in layer classes
# --------------------------------------------------------------------------

class _ActQuant:
    """Shared input-side logic for QLinear / QConv2d."""

    def _setup_act(self, act, neg_zero: bool):
        # act: None (no activation quant) or (scale, zp, n)
        if act is None:
            self.register_buffer('act_scale', None)
            self.register_buffer('act_zp', None)
            self.act_n = None
        else:
            scale, zp, n = act
            self.register_buffer('act_scale', scale.clone())
            self.register_buffer('act_zp', zp.clone())
            self.act_n = int(n)
        self.neg_zero = bool(neg_zero)
        self.act_enabled = True
        # diagnostics
        self.calls = 0
        self.record = False
        self.obs_min = None
        self.obs_max = None
        self.clip_lo = 0
        self.clip_hi = 0
        self.numel_seen = 0

    def _quant_input(self, x):
        self.calls += 1
        if self.record:
            mn, mx = x.detach().min().item(), x.detach().max().item()
            self.obs_min = mn if self.obs_min is None else min(self.obs_min, mn)
            self.obs_max = mx if self.obs_max is None else max(self.obs_max, mx)
            if self.act_scale is not None:
                lo = (-self.act_zp * self.act_scale).item()
                hi = ((self.act_n - self.act_zp) * self.act_scale).item()
                self.clip_lo += int((x < lo).sum().item())
                self.clip_hi += int((x > hi).sum().item())
            self.numel_seen += x.numel()
        if self.act_scale is None or not self.act_enabled:
            return x
        return fake_quant_act(
            x, self.act_scale, self.act_zp, self.act_n, self.neg_zero
        )


class QLinear(nn.Linear, _ActQuant):
    wbits = None

    @classmethod
    def from_float(cls, m: nn.Linear, wbits, act, neg_zero=False):
        q = cls(
            m.in_features,
            m.out_features,
            bias=m.bias is not None,
            device=m.weight.device,
            dtype=m.weight.dtype,
        )
        with torch.no_grad():
            q.weight.copy_(rtn_weight(m.weight, wbits) if wbits else m.weight)
            if m.bias is not None:
                q.bias.copy_(m.bias)
        q.wbits = wbits
        q._setup_act(act, neg_zero)
        q.train(m.training)
        q.weight.requires_grad_(m.weight.requires_grad)
        if q.bias is not None:
            q.bias.requires_grad_(m.bias.requires_grad)
        return q

    def forward(self, x):
        return F.linear(self._quant_input(x), self.weight, self.bias)


class QConv2d(nn.Conv2d, _ActQuant):
    wbits = None

    @classmethod
    def from_float(cls, m: nn.Conv2d, wbits, act, neg_zero=False):
        q = cls(
            m.in_channels,
            m.out_channels,
            m.kernel_size,
            stride=m.stride,
            padding=m.padding,
            dilation=m.dilation,
            groups=m.groups,
            bias=m.bias is not None,
            padding_mode=m.padding_mode,
            device=m.weight.device,
            dtype=m.weight.dtype,
        )
        with torch.no_grad():
            q.weight.copy_(rtn_weight(m.weight, wbits) if wbits else m.weight)
            if m.bias is not None:
                q.bias.copy_(m.bias)
        q.wbits = wbits
        q._setup_act(act, neg_zero)
        q.train(m.training)
        q.weight.requires_grad_(m.weight.requires_grad)
        if q.bias is not None:
            q.bias.requires_grad_(m.bias.requires_grad)
        return q

    def forward(self, x):
        return self._conv_forward(self._quant_input(x), self.weight, self.bias)


QTYPES = (QLinear, QConv2d)


# --------------------------------------------------------------------------
# model-level application
# --------------------------------------------------------------------------

def find_targets(model: nn.Module, parts):
    """[(name, module)] of nn.Linear / nn.Conv2d inside the given parts."""
    parts = tuple(parts)
    for p in parts:
        if p not in PARTS:
            raise ValueError(f'unknown part {p!r}; choose from {PARTS}')
    out = []
    for name, mod in model.named_modules():
        if not name or name.split('.')[0] not in parts:
            continue
        if isinstance(mod, QTYPES):
            raise RuntimeError(f'{name} is already quantized')
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            out.append((name, mod))
    return out


def load_ranges(path):
    d = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(d, dict):
        raise TypeError(f'range file {path} is {type(d)}, expected dict')
    return d


def apply_quant(
    model: nn.Module,
    parts,
    wbits=None,
    abits=None,
    ranges: dict | None = None,
    neg_zero_substr: str | None = None,
    strict: bool = True,
):
    """Swap target layers in place. Returns a report dict."""
    targets = find_targets(model, parts)
    target_names = [n for n, _ in targets]
    report = {
        'parts': list(parts),
        'wbits': wbits,
        'abits': abits,
        'n_targets': len(targets),
        'per_part': {},
        'missing_range': [],
        'unused_range': [],
        'bits_mismatch': [],
        'neg_zero_layers': [],
        'n_replaced': 0,
    }
    for n in target_names:
        p = n.split('.')[0]
        report['per_part'][p] = report['per_part'].get(p, 0) + 1

    if abits is not None:
        if ranges is None:
            raise ValueError('abits given but no ranges')
        report['missing_range'] = [n for n in target_names if n not in ranges]
        report['unused_range'] = sorted(set(ranges) - set(target_names))
        report['bits_mismatch'] = [
            (n, int(ranges[n][2]))
            for n in target_names
            if n in ranges and int(ranges[n][2]) != int(abits)
        ]
        if strict and (
            report['missing_range']
            or report['unused_range']
            or report['bits_mismatch']
        ):
            raise ValueError(
                'range file does not match targets: '
                f"missing={report['missing_range'][:5]} "
                f"unused={report['unused_range'][:5]} "
                f"bits_mismatch={report['bits_mismatch'][:5]}"
            )

    for name, mod in targets:
        act = None
        if abits is not None and name in ranges:
            lo, hi, _b = ranges[name]
            act = act_qparams(lo, hi, abits)
        nz = bool(neg_zero_substr) and (neg_zero_substr in name)
        if nz:
            report['neg_zero_layers'].append(name)
        cls = QConv2d if isinstance(mod, nn.Conv2d) else QLinear
        new = cls.from_float(mod, wbits, act, neg_zero=nz)
        parent_name, _, child = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, new)
        report['n_replaced'] += 1

    # independent recount by type
    report['n_qmodules'] = sum(isinstance(m, QTYPES) for m in model.modules())
    return report


def qmodules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, QTYPES)]


def weight_mb(model: nn.Module) -> float:
    """Storage estimate: params at 2 bytes, quantized weights at b/8 bytes
    plus one 2-byte scale per output channel."""
    qweights = {}
    for _, m in model.named_modules():
        if isinstance(m, QTYPES) and m.wbits:
            qweights[id(m.weight)] = (m.wbits, m.weight.shape[0])
    total = 0.0
    for p in model.parameters():
        if id(p) in qweights:
            b, oc = qweights[id(p)]
            total += p.numel() * b / 8 + oc * 2
        else:
            total += p.numel() * 2
    return round(total / 1e6, 3)
