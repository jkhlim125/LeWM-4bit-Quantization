"""Clean-room evaluation of (fake-)quantized LeWM (v2).

Follows le-wm/eval.py step by step. Differences forced by the installed
stable_worldmodel version (planning API moved):
- CEMSolver takes a `cost` (ShootingCostEvaluator(model, GoalMSE())) instead
  of `model`; GoalMSE is the library's extraction of LeWM.criterion.
- device 'cuda' -> --device (mps by default).
Quantization (quant2.apply_quant) is applied after load_pretrained and before
.to(device) / .eval().

Example:
  python -I eval2.py --name fp_n10 --env tworoom --seed 42 --n-steps 10
  python -I eval2.py --name rb_enc_w4a4_s42 --env tworoom --seed 42 \
      --n-steps 10 --parts encoder --wbits 4 --abits 4 \
      --ranges ../lewm-quant/results/ranges/enc_w4a4_tworoom.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if sys.platform != 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'egl')

HERE = Path(__file__).resolve().parent
LEWM = Path(os.environ.get('LEWM_ROOT', HERE.parent / 'lewm-quant'))
CONFIG_DIR = LEWM / 'le-wm' / 'config' / 'eval'
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

CKPT = {'tworoom': 'lewm_tworoom', 'pusht': 'lewm_pusht'}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--env', choices=['tworoom', 'pusht'], required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-steps', type=int, default=None,
                    help='CEM iterations (default: config value, 30)')
    ap.add_argument('--num-eval', type=int, default=None,
                    help='episodes (default: config value, 50)')
    ap.add_argument('--num-samples', type=int, default=None)
    ap.add_argument('--topk', type=int, default=None)
    ap.add_argument('--device', default=None,
                    help='mps if available else cpu')
    ap.add_argument('--policy', default=None,
                    help='checkpoint name (default by env)')
    ap.add_argument('--parts', default='',
                    help='comma list, e.g. encoder or predictor')
    ap.add_argument('--wbits', type=int, default=None)
    ap.add_argument('--abits', type=int, default=None)
    ap.add_argument('--ranges', default=None)
    ap.add_argument('--neg-zero', default=None,
                    help='substring of layer names for the neg-zero variant')
    ap.add_argument('--pop', choices=['minus1', 'full'], default='minus1',
                    help="start sampling population: le-wm eval.py uses "
                         "len(valid)-1 (minus1); library eval_wm.py uses full")
    ap.add_argument('--out', default=str(HERE / 'results_v2.jsonl'))
    ap.add_argument('--no-write', action='store_true')
    ap.add_argument('--video', default=None,
                    help='directory for episode videos (off by default)')
    return ap.parse_args(argv)


def load_cfg(args):
    from hydra import compose, initialize_config_dir

    overrides = [f'seed={args.seed}']
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=args.env, overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.policy = args.policy or CKPT[args.env]
    if args.n_steps is not None:
        cfg.solver.n_steps = args.n_steps
    if args.num_eval is not None:
        cfg.eval.num_eval = args.num_eval
    if args.num_samples is not None:
        cfg.solver.num_samples = args.num_samples
    if args.topk is not None:
        cfg.solver.topk = args.topk
    return cfg


def img_transform(cfg):
    import stable_pretraining as spt
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )


def get_episodes_length(dataset, episodes):
    col_name = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data('step_idx')
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    import stable_worldmodel as swm

    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=list(cfg.dataset.keys_to_cache),
        cache_dir=dataset_path,
    )


def build_model(cfg, args, device):
    import stable_worldmodel as swm
    import quant2

    model = swm.wm.utils.load_pretrained(cfg.policy)
    qinfo = None
    parts = [p for p in args.parts.split(',') if p]
    if parts and (args.wbits or args.abits):
        ranges = quant2.load_ranges(args.ranges) if args.abits else None
        rep = quant2.apply_quant(
            model,
            parts,
            wbits=args.wbits,
            abits=args.abits,
            ranges=ranges,
            neg_zero_substr=args.neg_zero,
            strict=True,
        )
        print('[quant]', {k: v for k, v in rep.items()
                          if k not in ('neg_zero_layers',)})
        print('[quant] neg_zero layers:', rep['neg_zero_layers'])
        qinfo = {
            'wbits': args.wbits,
            'abits': args.abits,
            'parts': parts,
            'ranges': args.ranges,
            'neg_zero': args.neg_zero,
            'n_replaced': rep['n_replaced'],
            'n_neg_zero': len(rep['neg_zero_layers']),
        }
    wmb = quant2.weight_mb(model)
    model = model.to(device)
    model = model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model, qinfo, wmb


def run(args):
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
    from stable_worldmodel.planning.solver import CEMSolver

    device = args.device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    cfg = load_cfg(args)

    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {'pixels': img_transform(cfg), 'goal': img_transform(cfg)}

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset
    col_name = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != 'action':
            process[f'goal_{col}'] = process[col]

    model, qinfo, wmb = build_model(cfg, args, device)
    config = swm.PlanConfig(**cfg.plan_config)
    cost = ShootingCostEvaluator(model, GoalMSE())
    s = cfg.solver
    solver = CEMSolver(
        cost=cost,
        batch_size=s.batch_size,
        num_samples=s.num_samples,
        var_scale=s.var_scale,
        n_steps=s.n_steps,
        topk=s.topk,
        device=device,
        seed=s.seed,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform
    )

    # sample the episodes and the starting indices (as in le-wm/eval.py)
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )
    valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), 'valid starting points found for evaluation.')

    g = np.random.default_rng(cfg.seed)
    pop = len(valid_indices) - 1 if args.pop == 'minus1' else len(valid_indices)
    random_episode_indices = g.choice(pop, size=cfg.eval.num_eval, replace=False)
    random_episode_indices = np.sort(valid_indices[random_episode_indices])
    print(random_episode_indices)

    rows = dataset.get_row_data(random_episode_indices)
    eval_episodes = rows[col_name]
    eval_start_idx = rows['step_idx']
    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError('Not enough episodes with sufficient length for evaluation.')

    world.set_policy(policy)

    print(f'[eval2] name={args.name} env={args.env} seed={cfg.seed} '
          f'device={device} n_steps={s.n_steps} num_samples={s.num_samples} '
          f'topk={s.topk} num_eval={cfg.eval.num_eval} weight_mb={wmb}')
    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get('callables'), resolve=True),
        video=Path(args.video) if args.video else None,
    )
    eval_time = time.time() - start_time
    world.close()

    succ = [int(bool(x)) for x in np.asarray(metrics['episode_successes']).reshape(-1)]
    rate = float(metrics['success_rate'])
    print('[eval2] success_rate', rate, 'successes', ''.join(map(str, succ)))

    rec = {
        'name': args.name,
        'seed': int(cfg.seed),
        'successes': succ,
        'success_rate': rate,
        'env': cfg.world.env_name,
        'episodes': int(cfg.eval.num_eval),
        'n_steps': int(s.n_steps),
        'num_samples': int(s.num_samples),
        'topk': int(s.topk),
        'device': device,
        'pop': args.pop,
        'quant': qinfo,
        'weight_mb': wmb,
        'start_rows': [int(x) for x in random_episode_indices],
        'eval_time_s': round(eval_time, 1),
        'time': time.strftime('%Y-%m-%d %H:%M'),
        'impl': 'v2',
    }
    if not args.no_write:
        with open(args.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('[eval2] appended to', args.out)
    return rec


if __name__ == '__main__':
    run(parse_args())
