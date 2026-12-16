"""Generality of A (robot foundation models): for the conditioning path of π0.5 and GR00T (SiLU output → Linear → scale/shift),
compute the range of inputs actually seen at inference and check whether static per-tensor 4-bit/8-bit gives zero point 0 (all negatives erased).

Both models' conditioning inputs depend only on the flow timestep, so no simulator or data is needed. From public checkpoints (no login, not gated),
read the safetensors header and fetch only the needed tensors with HTTP range requests (the full 7-15GB files are not downloaded).

- π0.5(LeRobot pi05): t = 1.0, 0.9, …, 0.1(num_inference_steps 10). sinusoid(width, min_period 4e-3, max_period 4.0)
  → time_mlp_in → SiLU → time_mlp_out → SiLU = adaRMS Dense input (openpi path, checked against the original code)
- GR00T(N1.5·N1.6): t_cont = k/N(k = 0..N−1) × 1000 buckets → diffusers Timesteps(256, flip_sin_to_cos, shift 1)
  → linear_1 → SiLU → linear_2 = temb, AdaLayerNorm input of each block = SiLU(temb) (checked in the LeRobot groot code)

SiLU minimum is −0.27846, so the b-bit threshold (upper bound) is 0.557·(2^b − 1) − 0.2785 (4-bit 8.08, 8-bit 141.8).
"""
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import HfFileSystem, hf_hub_download  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
fs = HfFileSystem()
DT = {"BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4), "F16": (torch.float16, 2)}


def header(path):
    with fs.open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensors(path, names):
    h, off = header(path)
    out = {}
    with fs.open(path, "rb") as f:
        for nm in names:
            meta = h[nm]
            s, e = meta["data_offsets"]
            f.seek(off + s)
            buf = f.read(e - s)
            dt, _ = DT[meta["dtype"]]
            if dt is torch.bfloat16:
                t = torch.frombuffer(bytearray(buf), dtype=torch.int16).view(torch.bfloat16)
            else:
                t = torch.frombuffer(bytearray(buf), dtype=dt)
            out[nm] = t.reshape(meta["shape"]).float()
    return out


def find(repo, files, pats):
    """Find tensors matching name patterns across shards; return {pattern: (file, name)}."""
    hit = {}
    for fn in files:
        h, _ = header(f"{repo}/{fn}")
        for nm in h:
            for p in pats:
                if p not in hit and nm.endswith(p):
                    hit[p] = (fn, nm)
    return hit


def zp(lo, hi, b):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    n = 2 ** b - 1
    d = (hi - lo) / n
    return int(min(max(round(-lo / d), 0), n)), d


def report(name, x, steps):
    lo, hi = float(x.min()), float(x.max())
    per_t = [float(v) for v in x.max(dim=1).values]
    z4, d4 = zp(lo, hi, 4)
    z8, d8 = zp(lo, hi, 8)
    r = {"model": name, "steps": steps, "min": lo, "max": hi, "max_per_step": per_t,
         "zp4": z4, "delta4": d4, "collapse4": z4 == 0, "zp8": z8, "collapse8": z8 == 0,
         "threshold4": 0.557 * 15 - 0.2785}
    print(f"{name}: conditioning input min {lo:.4f} max {hi:.2f} | 4-bit Δ {d4:.3f} zero point {z4} "
          f"→ {'all negatives erased (collapse condition)' if z4 == 0 else 'negatives kept'} | 8-bit zero point {z8}", flush=True)
    return r


def pi05(repo):
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    n_steps = cfg.get("num_inference_steps", 10)
    lo_p, hi_p = cfg.get("min_period", 4e-3), cfg.get("max_period", 4.0)
    files = [p.split("/", 2)[-1] for p in fs.glob(f"{repo}/*.safetensors")]
    pats = ["time_mlp_in.weight", "time_mlp_in.bias", "time_mlp_out.weight", "time_mlp_out.bias"]
    hit = find(repo, files, pats)
    W = {}
    for p, (fn, nm) in hit.items():
        W[p] = read_tensors(f"{repo}/{fn}", [nm])[nm]
    width = W["time_mlp_in.weight"].shape[1]
    t = torch.tensor([1.0 - k / n_steps for k in range(n_steps)], dtype=torch.float64)
    frac = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64)
    period = lo_p * (hi_p / lo_p) ** frac
    inp = (1.0 / period * 2 * math.pi)[None, :] * t[:, None]
    emb = torch.cat([torch.sin(inp), torch.cos(inp)], dim=1).float()
    x = F.silu(emb @ W["time_mlp_in.weight"].T + W["time_mlp_in.bias"])
    x = F.silu(x @ W["time_mlp_out.weight"].T + W["time_mlp_out.bias"])
    return report(f"π0.5 ({repo})", x, [round(float(v), 3) for v in t])


def groot(repo):
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    ah = cfg.get("action_head_cfg", cfg)
    n_steps = ah.get("num_inference_timesteps") or 4
    buckets = ah.get("num_timestep_buckets", 1000)
    files = [p.split("/", 2)[-1] for p in fs.glob(f"{repo}/*.safetensors")]
    pats = ["timestep_embedder.linear_1.weight", "timestep_embedder.linear_1.bias",
            "timestep_embedder.linear_2.weight", "timestep_embedder.linear_2.bias"]
    hit = find(repo, files, pats)
    W = {p: read_tensors(f"{repo}/{fn}", [nm])[nm] for p, (fn, nm) in hit.items()}
    ts = torch.tensor([int(k / n_steps * buckets) for k in range(n_steps)], dtype=torch.float32)
    half = 128  # Timesteps(num_channels=256)
    expo = -math.log(10000) * torch.arange(half, dtype=torch.float32) / (half - 1)  # downscale_freq_shift=1
    e = ts[:, None] * torch.exp(expo)[None, :]
    e = torch.cat([torch.sin(e), torch.cos(e)], dim=-1)
    e = torch.cat([e[:, half:], e[:, :half]], dim=-1)  # flip_sin_to_cos
    h = F.silu(e @ W["timestep_embedder.linear_1.weight"].T + W["timestep_embedder.linear_1.bias"])
    temb = h @ W["timestep_embedder.linear_2.weight"].T + W["timestep_embedder.linear_2.bias"]
    return report(f"GR00T ({repo})", F.silu(temb), [int(v) for v in ts]) | {"n_inference_steps": n_steps,
                                                                               "found": {k: v[1] for k, v in hit.items()}}


if __name__ == "__main__":
    rows = []
    for repo in ("lerobot/pi05_base", "lerobot/pi05_libero_finetuned"):
        try:
            rows.append(pi05(repo))
        except Exception as ex:
            print(repo, "failed", type(ex).__name__, ex)
    for repo in ("nvidia/GR00T-N1.5-3B", "nvidia/GR00T-N1.6-3B"):
        try:
            rows.append(groot(repo))
        except Exception as ex:
            print(repo, "failed", type(ex).__name__, ex)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "cond_range.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
