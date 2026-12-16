"""Generality test: does the 4-bit collapse found in LeWM (negative-tail activation → Linear input zero point becomes 0 and negatives are erased)
also occur in the FiLM conditioning path of Diffusion Policy (LeRobot `lerobot/diffusion_pusht`, PushT)?

Diffusion Policy conditioning path: cond = cat(timestep embedding, observation features) → Mish → Linear → FiLM scale/bias (15 UNet residual blocks).
Mish minimum ≈ −0.30884, so at 4-bit an upper bound > 8.957 (Δ > 0.6177) gives zero point 0 [own calculation].

Steps:
1. calibration: run calibration episodes (seeds distinct from evaluation) with the FP policy and record min/max of every Linear/Conv input
   (same as the planner-episode calibration in the main study). results/calib_<seed>_<n>.json
2. evaluation: attach fakequant (../lewm-hwcost/src) with those ranges and run 50 episodes with LeRobot eval_policy
3. one line in results/results.jsonl (success rate, per-episode success, conditioning-path range and zero point)

Configs (added to precision_configs.CONFIGS in this file; only the UNet is quantized and the observation encoder (ResNet18) stays FP,
matching LeWM's "predictor-only W4A4"):
- dp_fp               : no quantization
- dp_unet_w4a4        : UNet Linear·Conv W4A4
- dp_unet_w4a4_cond_a8: + only the FiLM conditioning Linear (cond_encoder.1) input at 8-bit (same spot as the LeWM A8 fix)
- dp_unet_w4a4_zpguard: after calibration, only layers whose 4-bit zero point is 0 go to 8-bit
- dp_unet_w8a8        : reference
- dp_unet_w4a8, dp_unet_w8a4, dp_unet_w4a4_wide_a8, dp_unet_w4a4_final_a8: 12/1 per-layer diagnosis (activations only 8-bit, weights only 8-bit, A8 only on the six layers with range above 100, A8 only on final_conv)

WANDB_MODE=disabled python -I src/dp_eval.py --name dp_fp_s1000 --quant dp_fp --seed 1000
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT.parent / "lewm-hwcost" / "src"
sys.path.insert(0, str(HW))
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import precision_configs as pc  # noqa: E402
import fakequant  # noqa: E402

UNET = r"^diffusion\.unet\."
COND = r"^diffusion\.unet\..*cond_encoder\.1$"
FP16, W4A4, W4A8, W8A8, ANY = pc.FP16, pc.W4A4, pc.W4A8, pc.W8A8, pc.ANY
W8A4 = (8, 4, False)
# 12/1 per-layer diagnosis: isolate why UNet W4A4 drops to 0%. The six layers whose input range exceeds 100 in calib_9000_25.json
WIDE = (r"^diffusion\.unet\.(final_conv\.0\.block\.0|up_modules\.1\.1\.conv1\.block\.0|down_modules\.1\.1\.conv1\.block\.0"
        r"|down_modules\.1\.2|up_modules\.1\.0\.conv1\.block\.0|up_modules\.1\.0\.residual_conv)$")
FINAL = r"^diffusion\.unet\.final_conv\.0\.block\.0$"
FINAL1 = r"^diffusion\.unet\.final_conv\.1$"  # UNet output Conv1d. Preceded by Conv1d → GroupNorm → Mish
DP_CONFIGS = {
    "dp_unet_w4a8": {"rules": [(UNET, W4A8), (ANY, FP16)]},
    "dp_unet_w8a4": {"rules": [(UNET, W8A4), (ANY, FP16)]},
    "dp_unet_w4a4_wide_a8": {"rules": [(WIDE, W4A8), (UNET, W4A4), (ANY, FP16)]},
    "dp_unet_w4a4_final_a8": {"rules": [(FINAL, W4A8), (UNET, W4A4), (ANY, FP16)]},
    "dp_unet_w4a4": {"rules": [(UNET, W4A4), (ANY, FP16)]},
    "dp_unet_w4a4_cond_a8": {"rules": [(COND, W4A8), (UNET, W4A4), (ANY, FP16)]},
    "dp_unet_w4a4_zpguard": {"rules": [(UNET, W4A4), (ANY, FP16)], "zp_guard": True},
    "dp_unet_w8a8": {"rules": [(UNET, W8A8), (ANY, FP16)]},
    # 12/2 mechanism test (M1): 8-bit activations with only the FiLM conditioning input (cond_encoder.1) at 4-bit. Set the upper bound with --cond-max
    "dp_a8_cond_a4": {"rules": [(COND, W4A4), (UNET, W4A8), (ANY, FP16)]},
    # Same setup, but negative elements of the conditioning input stay FP (positives 4-bit). Separates negative loss from positive resolution at upper bound 10
    "dp_a8_cond_a4_negfp": {"rules": [(COND, W4A4), (UNET, W4A8), (ANY, FP16)], "neg_fp": COND},
    # 12/3 follow-up: keep the upper bound (1.97) and raise only the conditioning-input bits to find the Δ this model tolerates (A5 Δ 0.073, A6 Δ 0.036)
    "dp_a8_cond_a5": {"rules": [(COND, (4, 5, False)), (UNET, W4A8), (ANY, FP16)]},
    "dp_a8_cond_a6": {"rules": [(COND, (4, 6, False)), (UNET, W4A8), (ANY, FP16)]},
    # 12/3 output-conv test: only final_conv.1 at 4-bit (its input is a Mish output with calibration upper bound 9.04, so 4-bit zero point 0); other activations 8-bit
    "dp_a8_final1_a4": {"rules": [(FINAL1, W4A4), (UNET, W4A8), (ANY, FP16)]},
    "dp_a8_final1_a4_negfp": {"rules": [(FINAL1, W4A4), (UNET, W4A8), (ANY, FP16)], "neg_fp": FINAL1},
}
for k, v in DP_CONFIGS.items():
    pc.CONFIGS[k] = {"desc": k, "success_pusht": None, "upper_bound": None, "needs_tuning": False, **v}
MISH_MIN = -0.30884


def build(device, n_envs):
    from lerobot.envs.configs import PushtEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    path = str(ROOT / "data" / "diffusion_pusht")
    policy = DiffusionPolicy.from_pretrained(path)
    policy.config.device = device
    policy.to(device).eval()
    env_cfg = PushtEnv()
    envs = make_env(env_cfg, n_envs=n_envs, use_async_envs=False)
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    return policy, envs, pre, post, env_pre, env_post


def first_env(envs):
    # make_env returns {suite: {task_id: VectorEnv}} (0.4.x)
    if isinstance(envs, dict):
        v = next(iter(envs.values()))
        return next(iter(v.values())) if isinstance(v, dict) else v
    return envs


def run(policy, envs, pre, post, env_pre, env_post, n, seed):
    from lerobot.scripts.lerobot_eval import eval_policy
    with torch.no_grad():
        return eval_policy(first_env(envs), policy, env_pre, env_post, pre, post,
                           n_episodes=n, start_seed=seed)


def record_ranges(policy):
    rng = {}

    def mk(name):
        def hook(mod, inp):
            x = inp[0]
            r = rng.setdefault(name, {"min": float("inf"), "max": float("-inf"), "calls": 0})
            r["min"] = min(r["min"], x.min().item())
            r["max"] = max(r["max"], x.max().item())
            r["calls"] += 1
        return hook
    hs = [m.register_forward_pre_hook(mk(n)) for n, m in policy.named_modules()
          if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d))]
    return rng, hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--quant", default="dp_fp")
    ap.add_argument("--seed", type=int, default=1000, help="seed of the first eval episode (then +1 per episode)")
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--n-envs", type=int, default=50)
    ap.add_argument("--calib-seed", type=int, default=9000)
    ap.add_argument("--calib-episodes", type=int, default=10)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cond-max", type=float, default=None,
                    help="override the calibration upper bound of the FiLM conditioning input (cond_encoder.1) with this value (intervention that pushes the range above the threshold)")
    a = ap.parse_args()

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    policy, envs, pre, post, env_pre, env_post = build(a.device, min(a.n_envs, a.n_episodes))
    t0 = time.time()
    qsum, cond = None, None
    if a.quant != "dp_fp":
        cal = out / f"calib_{a.calib_seed}_{a.calib_episodes}.json"
        if not cal.exists():
            rng, hs = record_ranges(policy)
            m = run(policy, envs, pre, post, env_pre, env_post, a.calib_episodes, a.calib_seed)
            for h in hs:
                h.remove()
            cal.write_text(json.dumps({"ranges": rng, "calib_success": m["aggregated"]["pc_success"]}, indent=1))
        ranges = json.loads(cal.read_text())["ranges"]
        if a.cond_max is not None:
            for k in ranges:
                if k.endswith("cond_encoder.1"):
                    ranges[k]["max"] = a.cond_max
        st = fakequant.attach(policy, a.quant, calib_fn=None, ranges=ranges)
        cond = {k: {"min": v["min"], "max": v["max"], "zero_point": v["zero_point"], "a": v["a"]}
                for k, v in st.items() if k.endswith("cond_encoder.1")}
        qsum = {"n_quant": len(st), "n_a8": sum(v["a"] == 8 for v in st.values()),
                "guarded": [k for k, v in st.items() if v.get("guarded")],
                "cond_max": max(v["max"] for v in cond.values()),
                "cond_zero_point_min": min(v["zero_point"] for v in cond.values()),
                "cond_zero_point_0": sum(v["zero_point"] == 0 for v in cond.values()),
                "mish_4bit_threshold": round(0.6177 * 15 + MISH_MIN, 3)}
        print("[quant]", a.quant, qsum, flush=True)
    m = run(policy, envs, pre, post, env_pre, env_post, a.n_episodes, a.seed)
    secs = time.time() - t0
    agg = m["aggregated"]
    succ = [bool(e["success"]) for e in m["per_episode"]]
    row = {"name": a.name, "model": "lerobot/diffusion_pusht", "quant": a.quant, "seed": a.seed,
           "n_episodes": a.n_episodes, "success_rate": agg["pc_success"], "avg_max_reward": agg.get("avg_max_reward"),
           "episode_successes": succ, "quant_summary": qsum, "cond_ranges": cond,
           "calib": {"seed": a.calib_seed, "episodes": a.calib_episodes, "cond_max_override": a.cond_max} if qsum else None,
           "device": a.device, "eval_seconds": round(secs, 1), "date": dt.datetime.now().isoformat(timespec="seconds")}
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[dp] {a.name} success={agg['pc_success']:.1f} time={secs:.0f}s", flush=True)


if __name__ == "__main__":
    main()
