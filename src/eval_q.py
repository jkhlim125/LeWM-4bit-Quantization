"""Script to evaluate a World Model using MPC on a dataset of episodes."""

import os

# The original eval_wm.py hard-codes EGL (Linux only). macOS has no EGL, so DMC (Reacher) rendering fails; use GLFW on macOS
import sys  # noqa: E402
os.environ.setdefault('MUJOCO_GL', 'glfw' if sys.platform == 'darwin' else 'egl')

import time
from contextlib import nullcontext
from pathlib import Path

import hydra
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import quant as Q
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm
from showcase_capture import StepRecorder, select_starts, write_json


def img_transform(cfg, dtype=torch.float32):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(dtype, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def episode_col(dataset):
    """Name of the episode-index column, robust across dataset formats.

    HDF5 lists every column (including index columns) in ``column_names``,
    but the Lance reader deliberately excludes its index columns
    (``episode_idx``/``step_idx``) from ``column_names`` and only exposes
    them via ``_schema_names``. Consult both so ``episode_idx`` is found
    regardless of format.
    """
    names = set(dataset.column_names)
    names |= set(getattr(dataset, '_schema_names', ()))
    return 'episode_idx' if 'episode_idx' in names else 'ep_idx'


def get_episodes_length(dataset, episodes):
    col_name = episode_col(dataset)

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data('step_idx')
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    if cfg.get('showcase_dataset_manifest'):
        if not cfg.get('showcase_dir') or cfg.world.env_name != 'swm/ReacherDMControl-v0':
            raise ValueError('partial dataset is restricted to Reacher showcase capture')
        from selective_hdf5 import SelectiveHDF5Dataset
        return SelectiveHDF5Dataset(cfg.showcase_dataset_manifest,
                                   keys_to_cache=list(cfg.dataset.keys_to_cache))
    dataset = swm.data.load_dataset(
        dataset_name,
        cache_dir=cfg.get('cache_dir', None),
        keys_to_cache=list(cfg.dataset.keys_to_cache),
    )
    return dataset


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    showcase_dir = cfg.get('showcase_dir')
    if showcase_dir:
        if cfg.get('compile', False):
            raise ValueError('showcase capture does not support compile/warmup')
        if int(cfg.eval.num_eval) != 50:
            raise ValueError('showcase keeps eval.num_eval=50; select showcase_indices instead')
        if cfg.get('calib_sweep', 0) or cfg.get('calib_only', False):
            raise ValueError('showcase requires final evaluation, not a calibration-only run')
        showcase_dir = Path(showcase_dir).expanduser().resolve()
        showcase_dir.mkdir(parents=True, exist_ok=False)
        # Do not permit capture options to overwrite shared calibration artifacts.
        for key in ('ranges_out', 'stats_out', 'samples_out', 'bc_out'):
            value = (cfg.get('quant') or {}).get(key)
            if value:
                target = Path(value).expanduser().resolve()
                if not target.is_relative_to(showcase_dir) or target.exists():
                    raise ValueError(f'showcase quant.{key} must be a new path inside showcase_dir')

    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    # The normal path creates exactly the original world. Showcase defers only
    # this creation until its explicit subset has been validated.
    world = None if showcase_dir else swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    img_dtype = torch.bfloat16 if cfg.get('bf16', False) else torch.float32
    transform = {
        'pixels': img_transform(cfg, img_dtype),
        'goal': img_transform(cfg, img_dtype),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = episode_col(dataset)
    ep_indices, _ = np.unique(
        stats_dataset.get_col_data(col_name), return_index=True
    )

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

    # -- run evaluation
    policy = cfg.get('policy', 'random')
    policy_obj, hooks, wmb = None, [], None

    if policy != 'random':
        model = swm.wm.utils.load_pretrained(cfg.policy)
        if cfg.get('bf16', False):
            model = model.to(torch.bfloat16)
        DEV = cfg.get('device', 'mps')
        model = model.to(DEV)
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        qcfg = cfg.get('quant', None)
        hooks, nq = [], 0
        wmb = Q.weight_mb(model)
        if qcfg and qcfg.get('mixed'):
            spec = {k: (list(v) if v else None) for k, v in OmegaConf.to_container(qcfg.mixed).items()}
            hooks, nq = Q.apply_mixed(model, spec)
            wmb = Q.weight_mb_mixed(model, spec)
            print(f'[quant] mixed {spec} layers={nq} weight_mb={wmb:.2f}')
        elif qcfg:
            parts = list(qcfg.get('parts', Q.PARTS))
            include = None
            if qcfg.get('enc_blocks') is not None or qcfg.get('enc_embed'):
                # quantize only a range of encoder layers: enc_blocks=[0,1,2] means encoder.layers.0-2, enc_embed=true means the patch embedding
                include = [f'encoder.layers.{int(i)}.' for i in (qcfg.get('enc_blocks') or [])]
                if qcfg.get('enc_embed'):
                    include.append('encoder.embeddings.')
            if qcfg.get('include_names'):
                include = (include or []) + list(qcfg.get('include_names'))  # quantize only layers whose name contains one of these strings (2026-11-29)
            exclude = list(qcfg.get('fp_names') or []) or None  # layers whose name contains one of these strings stay FP (control path FP, 2026-11-28)
            hooks, nq = Q.apply(model, qcfg.get('wbits'), qcfg.get('abits'), parts, include, exclude, list(qcfg.get('wskip_prefix') or []) or None)
            wmb = Q.weight_mb(model, qcfg.get('wbits'), parts, include=include, exclude=exclude)
            print(f'[quant] {qcfg} layers={nq} weight_mb={wmb:.2f}')
        if qcfg and qcfg.get('attn_bits'):
            ap = ['encoder', 'predictor'] if qcfg.get('mixed') else list(qcfg.get('parts', Q.PARTS))
            ah = Q.apply_attn(model, int(qcfg.attn_bits), ap)
            hooks += ah
            print(f'[quant] attention matmul inputs quantized: {len(ah)} hooks, A{int(qcfg.attn_bits)}, parts {ap}')
        if qcfg and qcfg.get('ranges_in'):
            nl = Q.load_ranges(hooks, qcfg.ranges_in, DEV)
            print(f'[quant] loaded fixed ranges for {nl}/{len(hooks)} hooks from {qcfg.ranges_in}')
            # isolate the cause by raising bits (a8_names) or clipping the upper bound (clip_hi) on specific layer inputs only (PushT action conditioning input experiment, 2026-11-27)
            for sub in (qcfg.get('a8_names') or []):
                hit = [n for n, h in hooks if sub in n]
                for n, h in hooks:
                    if sub in n:
                        h.bits = 8
                print(f'[quant] A8 override for {len(hit)} hooks matching {sub!r}')
            for sub, hv in dict(qcfg.get('clip_hi') or {}).items():
                hit = 0
                for n, h in hooks:
                    if sub in n and h.hi is not None:
                        h.hi = torch.minimum(h.hi, torch.tensor(float(hv), device=h.hi.device)); hit += 1
                print(f'[quant] clip_hi {hv} for {hit} hooks matching {sub!r}')
            # 2026-11-29 night Δ-law test: set the upper bound to exactly this value (set_hi, may also widen it) or change bits (bits_names). lo stays at the range-file value
            for sub, hv in dict(qcfg.get('set_hi') or {}).items():
                hit = 0
                for n, h in hooks:
                    if sub in n and h.hi is not None:
                        h.hi = torch.tensor(float(hv), device=h.hi.device, dtype=h.hi.dtype); hit += 1
                print(f'[quant] set_hi {hv} for {hit} hooks matching {sub!r}')
            for sub, bv in dict(qcfg.get('bits_names') or {}).items():
                hit = 0
                for n, h in hooks:
                    if sub in n:
                        h.bits = int(bv); hit += 1
                print(f'[quant] bits {int(bv)} for {hit} hooks matching {sub!r}')
            for n, h in hooks:
                if 'adaLN' in n and h.lo is not None and h.lo.numel() == 1:
                    dl = float((h.hi - h.lo) / (2 ** h.bits - 1)); zp = round(-float(h.lo) / dl)
                    print(f'[quant] adaLN input {n}: bits {h.bits} lo {float(h.lo):.4f} hi {float(h.hi):.3f} step {dl:.4f} zp {zp}')
                    break
            if qcfg.get('seq_calib', False):
                # hooks given ranges (encoder) quantize from calibration onward, so the other hooks calibrate on quantized encoder outputs
                for _, h in hooks:
                    if h.frozen:
                        h.mode = 'quant'
                print('[quant] sequential calibration: fixed-range hooks quantize during calibration')
        if qcfg:
            # adaLN input experiment (2026-11-28): set FP negative elements to 0 in matching hooks (neg_zero_names), or
            # apply bias correction that subtracts the per-channel mean shift collected on calibration episodes (bc_names). bc is used only on hooks with fixed ranges
            for key, mode in (('neg_zero_names', 'zero'), ('bc_names', 'bc'), ('neg_fp_names', 'fpneg'), ('shift_names', 'shift')):
                for sub in (qcfg.get(key) or []):
                    hit = 0
                    for n, h in hooks:
                        if sub in n:
                            h.neg_mode = mode; hit += 1
                    print(f'[quant] neg_mode={mode} for {hit} hooks matching {sub!r}')
            sc = float(qcfg.get('shift_scale', 1.0))
            for sub, vp in dict(qcfg.get('shiftvec') or {}).items():
                v = torch.load(vp, map_location='cpu').float().reshape(-1)
                hit = 0
                for n, h in hooks:
                    if sub in n:
                        h.neg_mode, h.vec = 'shiftvec', (sc * v).to(DEV); hit += 1
                print(f'[quant] shiftvec {vp} x{sc} (norm {float(sc * v.norm()):.4f}, mean {float(sc * v.mean()):.4f}) for {hit} hooks matching {sub!r}')
            if qcfg.get('stats', False):
                for _, h in hooks:
                    h.stats = True
                print('[quant] stats observer on (histogram + per-channel min/max during calibration)')
            for sub in (qcfg.get('sample_names') or []):
                hit = 0
                for n, h in hooks:
                    if sub in n:
                        h.sample_p = float(qcfg.get('sample_p', 0.01)); hit += 1
                print(f'[quant] sampling rows p={float(qcfg.get("sample_p", 0.01))} for {hit} hooks matching {sub!r}')
        if cfg.get('compile', False):
            encoder_attr = (
                'backbone' if hasattr(model, 'backbone') else 'encoder'
            )
            setattr(
                model,
                encoder_attr,
                torch.compile(getattr(model, encoder_attr)),
            )
            model.predictor = torch.compile(model.predictor)
        config = swm.PlanConfig(**cfg.plan_config)
        objective = hydra.utils.instantiate(cfg.objective)
        enc_goal = swm.planning.default_goal_encode
        if cfg.get('goal_fp', False):
            # encode only the goal with the unquantized FP encoder (the observation encoder stays quantized). Control experiment to separate interpretations of the error reference
            fp_model = swm.wm.utils.load_pretrained(cfg.policy).to(DEV).eval()
            fp_model.requires_grad_(False)
            fp_model.interpolate_pos_encoding = True
            enc_goal = lambda _m, d: swm.planning.flat_goal_encode(fp_model, d)
            print('[quant] goal encoded with FP copy of the model')
        if cfg.get('goal_q', False):
            # opposite cell: the observation side uses the current model; only the goal uses an encoder W4A4 copy (fixed range file)
            gq_model = swm.wm.utils.load_pretrained(cfg.policy).to(DEV).eval()
            gq_model.requires_grad_(False)
            gq_model.interpolate_pos_encoding = True
            gq_hooks, _ = Q.apply(gq_model, int(cfg.get('goal_q_wbits', 4)), int(cfg.get('goal_q_abits', 4)), ['encoder'])
            ng = Q.load_ranges(gq_hooks, cfg.goal_q_ranges, DEV)
            assert ng == len(gq_hooks), (ng, len(gq_hooks))
            for _, h in gq_hooks:
                h.mode = 'quant'
            enc_goal = lambda _m, d: swm.planning.flat_goal_encode(gq_model, d)
            print(f'[quant] goal encoded with encoder-W4A4 copy (fixed ranges {ng} hooks)')
        cost = swm.planning.ShootingCostEvaluator(model, objective, encode_goal=enc_goal)
        if float(cfg.get('cost_noise', 0.0)) > 0:
            # 2026-11-29 night task-tolerance test: add Gaussian noise of size (std across candidates x sigma) to candidate costs to blur the ranking. Dedicated CPU generator
            sig = float(cfg.cost_noise)
            gnoise = torch.Generator().manual_seed(int(cfg.seed) + 777)
            base_get_cost = cost.get_cost

            def noisy_get_cost(info_dict, action_candidates, _b=base_get_cost):
                c = _b(info_dict, action_candidates)
                z = torch.randn(c.shape, generator=gnoise).to(device=c.device, dtype=c.dtype)
                return c + sig * c.std(dim=-1, keepdim=True) * z

            cost.get_cost = noisy_get_cost
            print(f'[plan] cost noise sigma={sig} x per-step std over candidates')
        solver = hydra.utils.instantiate(cfg.solver, cost=cost)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )
        policy_obj = policy

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(
            swm.data.utils.get_cache_dir(sub_folder='checkpoints'), cfg.policy
        ).parent
        if cfg.policy != 'random'
        else Path(__file__).parent
    )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {
        ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)
    }
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = episode_col(dataset)
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), 'valid starting points found for evaluation.')

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices), size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    # Index the full index columns directly: the Lance reader excludes
    # index columns (episode_idx/step_idx) from get_row_data, but get_col_data
    # exposes them (and both are already cached from the checks above).
    eval_episodes = dataset.get_col_data(col_name)[random_episode_indices]
    eval_start_idx = dataset.get_col_data('step_idx')[random_episode_indices]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError(
            'Not enough episodes with sufficient length for evaluation.'
        )

    selected_starts = None
    if showcase_dir:
        starts, selected = select_starts(
            random_episode_indices, eval_episodes, eval_start_idx,
            seed=cfg.seed, num_eval=cfg.eval.num_eval,
            goal_offset=cfg.eval.goal_offset_steps,
            indices=cfg.get('showcase_indices'),
            manifest_path=cfg.get('showcase_manifest'),
        )
        selected_starts = [starts['starts'][i] for i in selected]
        write_json(showcase_dir / 'starts.json', starts)
        eval_episodes, eval_start_idx = eval_episodes[selected], eval_start_idx[selected]
        world = swm.World(**{**cfg.world, 'num_envs': len(selected)}, image_shape=(224, 224))
        results_path = showcase_dir
        (showcase_dir / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
        write_json(showcase_dir / 'calibration.json', dict(
            performed=False, reason='no activation hooks',
        ))

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)
    if cfg.get('save_video', False):
        print(f'[eval] recording to {results_path.resolve()} '
              + ('(streamed raw PNG frames; encode offline)' if showcase_dir
                 else '(one env_{i}.mp4 per env)'))
    else:
        print('[eval] video recording disabled')

    autocast_ctx = torch.autocast(
        device_type=('cpu' if cfg.get('device','mps')=='cpu' else 'mps'),
        dtype=torch.bfloat16,
        enabled=cfg.get('bf16', False),
    )

    if cfg.get('compile', False):
        print('Warming up compiled model...')
        warmup_autocast_ctx = torch.autocast(
            device_type=('cpu' if cfg.get('device','mps')=='cpu' else 'mps'),
            dtype=torch.bfloat16,
            enabled=cfg.get('bf16', False),
        )
        with warmup_autocast_ctx:
            n = world.num_envs
            world.evaluate(
                dataset=dataset,
                start_steps=eval_start_idx.tolist()[:n],
                goal_offset=cfg.eval.goal_offset_steps,
                eval_budget=cfg.eval.eval_budget,
                episodes_idx=eval_episodes.tolist()[:n],
                callables=OmegaConf.to_container(
                    cfg.eval.get('callables'), resolve=True
                ),
                video=(results_path if cfg.get('save_video', False) else None),
            )
        print('Warmup done.')

    need_bc = any(getattr(h, 'neg_mode', None) in ('bc', 'shift') for _, h in hooks)
    if policy != 'random' and hooks and all(h.frozen for _, h in hooks) and not need_bc:
        for _, h in hooks:
            h.mode = 'quant'
        print('[quant] all hooks have fixed ranges, calibration skipped')
        if showcase_dir:
            write_json(showcase_dir / 'calibration.json', dict(
                performed=False, reason='all hooks have fixed ranges',
            ))
    elif policy != 'random' and hooks and int(cfg.get('calib_sweep', 0)) > 0:
        # 2026-11-29 night calibration-lottery test: draw calibration K times in a row without evaluation. Draw i picks episodes with calib_seed+i;
        # if n_cal exceeds calib_chunk, run in chunks of calib_chunk envs and accumulate min/max (chunking does not change min/max). Each draw writes a range (and stats) file
        n_cal, K = int(cfg.get('calib_episodes', 4)), int(cfg.calib_sweep)
        m = min(n_cal, int(cfg.get('calib_chunk', 16)))
        assert n_cal % m == 0, (n_cal, m)
        out_dir = Path(cfg.sweep_out); out_dir.mkdir(parents=True, exist_ok=True)
        tag = cfg.get('sweep_tag', 'draw')
        cal_world = swm.World(**{**cfg.world, 'num_envs': m}, image_shape=(224, 224))
        cal_world.set_policy(policy_obj)
        summ = []
        for i in range(K):
            s0 = int(cfg.get('calib_seed', 1234)) + i
            g2 = np.random.default_rng(s0)
            cal_idx = np.sort(valid_indices[g2.choice(len(valid_indices), size=n_cal, replace=False)])
            for _, h in hooks:
                h.reset_obs()
            t0 = time.time()
            for j in range(0, n_cal, m):
                ci = cal_idx[j:j + m]
                cal_world.evaluate(
                    dataset=dataset,
                    start_steps=dataset.get_col_data('step_idx')[ci].tolist(),
                    goal_offset=cfg.eval.goal_offset_steps,
                    eval_budget=cfg.eval.eval_budget,
                    episodes_idx=dataset.get_col_data(col_name)[ci].tolist(),
                    callables=OmegaConf.to_container(cfg.eval.get('callables'), resolve=True),
                    video=None,
                )
            Q.save_ranges(hooks, out_dir / f'{tag}_{s0}.pt')
            if qcfg.get('stats', False):
                Q.save_stats(hooks, out_dir / f'{tag}_{s0}_stats.pt')
            if any(h.samples for _, h in hooks):
                Q.save_samples(hooks, out_dir / f'{tag}_{s0}_samples.pt')
            ada = [float(h.hi) for n, h in hooks if 'adaLN' in n and h.hi is not None]
            summ.append(dict(draw=i, calib_seed=s0, n_cal=n_cal, chunk=m, rows=cal_idx.tolist(),
                             ada_hi=ada[0] if ada else None, secs=round(time.time() - t0, 1)))
            print(f'[sweep] {tag} draw {i} calib_seed {s0} n_cal {n_cal} adaLN hi {summ[-1]["ada_hi"]} ({summ[-1]["secs"]}s)', flush=True)
            with open(out_dir / f'{tag}_summary.json', 'w') as f:
                json.dump(summ, f)
        print(f'[sweep] done {K} draws -> {out_dir}')
        return
    elif policy != 'random' and hooks:
        n_cal = int(cfg.get('calib_episodes', 4))
        g2 = np.random.default_rng(int(cfg.get('calib_seed', 1234)))
        cal_idx = np.sort(valid_indices[g2.choice(len(valid_indices), size=n_cal, replace=False)])
        if showcase_dir:
            write_json(showcase_dir / 'calibration.json', dict(
                performed=True, seed=int(cfg.get('calib_seed', 1234)),
                num_episodes=n_cal, row_indices=cal_idx,
                episode_ids=dataset.get_col_data(col_name)[cal_idx],
                start_steps=dataset.get_col_data('step_idx')[cal_idx],
            ))
        cal_world = swm.World(**{**cfg.world, 'num_envs': n_cal}, image_shape=(224, 224))
        cal_world.set_policy(policy_obj)
        t0 = time.time()
        cal_world.evaluate(
            dataset=dataset,
            start_steps=dataset.get_col_data('step_idx')[cal_idx].tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=dataset.get_col_data(col_name)[cal_idx].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get('callables'), resolve=True),
            video=None,
        )
        for _, h in hooks:
            h.mode = 'quant'
        if need_bc:
            for n, h in hooks:
                if getattr(h, 'neg_mode', None) in ('bc', 'shift') and h.bc_n:
                    d = h.bc_sum / h.bc_n
                    print(f'[quant] bias correction {n}: n={h.bc_n} mean shift {float(d.mean()):.4f} max |shift| {float(d.abs().max()):.4f}')
            if cfg.quant.get('bc_out'):
                torch.save({n: (h.bc_sum / h.bc_n).cpu() for n, h in hooks if getattr(h, 'neg_mode', None) in ('bc', 'shift') and h.bc_n}, cfg.quant.bc_out)
                print(f'[quant] saved mean shift vectors to {cfg.quant.bc_out}')
        world.set_policy(policy_obj)
        print(f'[quant] calibrated on {n_cal} planner episodes (seed {cfg.get("calib_seed", 1234)}) in {time.time()-t0:.1f}s')
        if cfg.quant.get('ranges_out'):
            Q.save_ranges(hooks, cfg.quant.ranges_out)
            print(f'[quant] saved ranges to {cfg.quant.ranges_out}')
        if cfg.quant.get('stats_out'):
            Q.save_stats(hooks, cfg.quant.stats_out)
            print(f'[quant] saved stats to {cfg.quant.stats_out}')
        if cfg.quant.get('samples_out'):
            Q.save_samples(hooks, cfg.quant.samples_out)
            print(f'[quant] saved sampled rows to {cfg.quant.samples_out}')
        if cfg.get('calib_only', False):
            # save calibration ranges only and skip evaluation (to compare ranges on the same eval seeds)
            print('[quant] calib_only: ranges saved, evaluation skipped')
            return

    start_time = time.time()
    recorder = (StepRecorder(world, showcase_dir, selected_starts,
                             save_frames=cfg.get('save_video', False),
                             reset_seed=cfg.get('showcase_reset_seed'))
                if showcase_dir else nullcontext())
    with autocast_ctx, recorder:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx.tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=eval_episodes.tolist(),
            callables=OmegaConf.to_container(
                cfg.eval.get('callables'), resolve=True
            ),
            video=(results_path if cfg.get('save_video', False) and not showcase_dir else None),
        )
    end_time = time.time()

    print(metrics)
    sr = metrics.get('success_rate') if isinstance(metrics, dict) else None
    row = dict(name=cfg.get('name', 'unnamed'), env=cfg.world.env_name, episodes=len(eval_episodes),
               seed=int(cfg.seed), n_steps=int(cfg.solver.n_steps), device=cfg.get('device', 'mps'),
               quant=OmegaConf.to_container(cfg.get('quant')) if cfg.get('quant') else None,
               goal_fp=bool(cfg.get('goal_fp', False)),
               goal_q=bool(cfg.get('goal_q', False)),
               success_rate=float(sr) if sr is not None else None,
               successes=[bool(x) for x in metrics.get('episode_successes', [])],
               weight_mb=round(wmb, 3) if policy_obj is not None else None,
               eval_time_s=round(end_time - start_time, 1), time=time.strftime('%Y-%m-%d %H:%M'))
    if showcase_dir:
        row['full_evaluation_episodes'] = int(cfg.eval.num_eval)
        row['evaluation_indices'] = [s['evaluation_index'] for s in selected_starts]
        row['showcase_dir'] = str(showcase_dir)
        row['save_video'] = bool(cfg.get('save_video', False))
        write_json(showcase_dir / 'metrics.json', metrics)
        write_json(showcase_dir / 'result.json', row)
    out = Path(os.environ.get('RESULTS_JSONL',
               str(showcase_dir / 'results.jsonl') if showcase_dir else 'results/results.jsonl'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print('[result]', json.dumps(row))
    video_files = (list(results_path.glob('episode_*/frames/*.png')) if showcase_dir
                   else list(results_path.glob('*.mp4')))
    if cfg.get('save_video', False):
        print(f'[eval] verified {len(video_files)} '
              + ('raw PNG frames' if showcase_dir else 'video files')
              + f' in {results_path.resolve()}')

    results_path = results_path / ('evaluation.txt' if showcase_dir else cfg.output.filename)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open('a') as f:
        f.write('\n')  # separate from previous runs

        f.write('==== CONFIG ====\n')
        f.write(OmegaConf.to_yaml(cfg))
        f.write('\n')

        f.write('==== RESULTS ====\n')
        f.write(f'metrics: {metrics}\n')
        f.write(f'evaluation_time: {end_time - start_time} seconds\n')


if __name__ == '__main__':
    run()
