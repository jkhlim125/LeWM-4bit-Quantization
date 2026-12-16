"""Opt-in fixed-start capture; no model/environment imports or RNG calls.

The caller owns reset/calibration/evaluate. This recorder only observes the
arguments and return value of EnvPool.step during the final evaluation.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2) + '\n')


def select_starts(rows, episodes, steps, *, seed, num_eval, goal_offset,
                  indices=None, manifest_path=None):
    """Validate selectors against the unchanged complete sampled start list."""
    starts = [dict(evaluation_index=i, row_index=int(row), episode_id=int(ep),
                   start_step=int(step), goal_step=int(step) + int(goal_offset))
              for i, (row, ep, step) in enumerate(zip(rows, episodes, steps))]
    full = dict(seed=int(seed), num_eval=int(num_eval),
                goal_offset_steps=int(goal_offset), starts=starts)
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text())
        for key in ('seed', 'num_eval', 'goal_offset_steps', 'starts'):
            if manifest.get(key) != full[key]:
                raise ValueError(f'showcase manifest {key} differs from sampled starts')
        if indices is None:
            indices = manifest.get('selected_indices')
    if indices is None:
        raise ValueError('showcase requires showcase_indices or manifest selected_indices')
    chosen = list(indices)
    if not chosen or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                         or i < 0 or i >= len(starts) for i in chosen):
        raise ValueError('showcase_indices must contain valid zero-based evaluation indices')
    if len(set(chosen)) != len(chosen):
        raise ValueError('showcase_indices must be unique')
    full['selected_indices'] = [int(i) for i in chosen]
    return full, np.asarray(chosen, dtype=np.int64)


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _frame(value):
    value = _array(value)
    while value.ndim > 3:
        value = value[-1]
    return value.copy()


def _digest(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode()
                          + a.tobytes()).hexdigest()


class StepRecorder:
    """Stream per-step states and optionally PNGs, retaining only the last image.

    Both recording modes use the same interception. save_frames=False still
    retains initial/goal/final pixels and hashes every observed pixel frame.
    EnvPool.step is restored even if evaluate raises.
    """
    def __init__(self, world, directory, selected_starts, *, save_frames=False,
                 reset_seed=None):
        self.world = world
        self.directory = Path(directory)
        self.starts = selected_starts
        self.save_frames = bool(save_frames)
        self.step_counts = [0] * len(selected_starts)
        self.actions = [[] for _ in selected_starts]
        self.last = {}
        self.goals = {}
        self.begun = False
        self.t0 = None
        self.ended = {}
        self.frame_count = 0
        self.control_hz = []
        self.reset_seed = int(reset_seed) if reset_seed is not None else None
        self.reset_events = []
        self.physical_snapshots = []

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.original = self.world.envs.step
        self.had_instance_step = 'step' in vars(self.world.envs)
        self.previous_instance_step = vars(self.world.envs).get('step')
        self.original_reset = None
        if self.reset_seed is not None:
            self.original_reset = self.world.reset
            self.had_instance_reset = 'reset' in vars(self.world)
            self.previous_instance_reset = vars(self.world).get('reset')
        self.trace = (self.directory / 'trace.jsonl').open('x')
        envs = getattr(self.world.envs, 'envs', [])
        for i in range(len(self.starts)):
            env = getattr(envs[i], 'unwrapped', envs[i]) if i < len(envs) else None
            hz = getattr(env, 'control_hz', None)
            if not hz:
                timestep = getattr(getattr(env, 'env', None), 'control_timestep', None)
                if callable(timestep):
                    dt = float(timestep())
                    hz = 1. / dt if dt > 0 else None
            self.control_hz.append(float(hz) if hz and float(hz) > 0 else None)
        for start in self.starts:
            d = self.directory / f'episode_{start["evaluation_index"]:03d}'
            d.mkdir()
            (d / 'observations').mkdir()
            if self.save_frames:
                (d / 'frames').mkdir()
        self.world.envs.step = self._step
        if self.original_reset is not None:
            self.world.reset = self._reset
        return self

    def _reset(self, seed=None, options=None):
        applied = seed is None
        effective = ([self.reset_seed + start['evaluation_index'] for start in self.starts]
                     if applied else seed)
        self.reset_events.append(dict(original_seed=jsonable(seed),
                                      effective_seed=jsonable(effective), applied=applied))
        return self.original_reset(seed=effective, options=options)

    def _physical_snapshot(self, i):
        """Read callback-restored physics; never reset, step or edit the env."""
        envs = getattr(self.world.envs, 'envs', [])
        if i >= len(envs):
            return
        env = getattr(envs[i], 'unwrapped', envs[i])
        values = {}
        dm_env = getattr(env, 'env', None)
        physics = getattr(dm_env, 'physics', None)
        if physics is not None:
            values['physics_state'] = np.asarray(physics.get_state()).copy()
            values['physics_qpos'] = np.asarray(physics.data.qpos).copy()
            values['physics_qvel'] = np.asarray(physics.data.qvel).copy()
            target = getattr(getattr(dm_env, 'task', None), 'target_qpos', None)
            if target is not None:
                values['target_qpos'] = np.asarray(target).copy()
        obs = getattr(env, '_get_obs', None)
        if callable(obs):
            value = _array(obs())
            if value.dtype.kind in 'biufc':
                values['env_observation'] = value.copy()
        for name in ('agent', 'block'):
            body = getattr(env, name, None)
            for attr in ('position', 'velocity', 'angle', 'angular_velocity', 'force', 'torque'):
                value = getattr(body, attr, None)
                if value is not None:
                    a = _array(value)
                    if a.dtype.kind in 'biufc':
                        values[f'{name}_{attr}'] = a.copy()
        contacts = getattr(env, 'n_contact_points', None)
        if contacts is not None:
            values['n_contact_points'] = np.asarray(contacts)
        if values:
            path = self._episode_dir(i) / 'initial_physical.npz'
            np.savez_compressed(path, **values)
            self.physical_snapshots.append(dict(
                evaluation_index=self.starts[i]['evaluation_index'],
                path=str(path.relative_to(self.directory)),
                arrays_sha256={k: _digest(v) for k, v in values.items()},
                note='Read after dataset callbacks and before first EnvPool.step; separate from dataset-injected policy infos'))

    def _episode_dir(self, i):
        return self.directory / f'episode_{self.starts[i]["evaluation_index"]:03d}'

    def _observation(self, infos, i):
        values = {}
        for key, value in infos.items():
            if key.startswith('_'):
                continue
            try:
                a = _array(value)
            except (TypeError, ValueError):
                continue
            if a.dtype.kind not in 'biufc' or a.ndim == 0 or len(a) != len(self.starts):
                continue
            values[key] = np.array(a[i], copy=True)
        # Dataset evaluation restores the goal snapshot in its on_step callback,
        # after EnvPool.step returns. Observe that same fixed goal here.
        values.update(self.goals.get(i, {}))
        return values

    def _save_observation(self, i, values, step, event, **extra):
        directory = self._episode_dir(i)
        state = {k: v for k, v in values.items() if k not in ('pixels', 'goal')}
        state_rel = directory.relative_to(self.directory) / 'observations' / f'{step:05d}.npz'
        np.savez_compressed(self.directory / state_rel, **state)
        row = dict(evaluation_index=self.starts[i]['evaluation_index'], env_index=i,
                   environment_step=step, event=event,
                   control_elapsed_s=step / self.control_hz[i] if self.control_hz[i] else None,
                   wall_elapsed_s=time.perf_counter() - self.t0,
                   state_path=str(state_rel), **extra)
        if 'pixels' in values:
            frame = _frame(values['pixels'])
            row['pixels_sha256'] = _digest(frame)
            row['pixels_shape'] = list(frame.shape)
            if self.save_frames:
                from PIL import Image
                rel = directory.relative_to(self.directory) / 'frames' / f'{step:05d}.png'
                Image.fromarray(frame).save(self.directory / rel)
                row['frame_path'] = str(rel)
                self.frame_count += 1
        if 'goal' in values:
            row['goal_sha256'] = _digest(_frame(values['goal']))
        self.last[i] = values
        self.trace.write(json.dumps(jsonable(row)) + '\n')
        self.trace.flush()

    def _step(self, actions, *args, **kwargs):
        if not self.begun:
            self.begun = True
            for i in range(len(self.starts)):
                self._physical_snapshot(i)
                values = self._observation(self.world.infos, i)
                self.goals[i] = {k: v.copy() for k, v in values.items() if k.startswith('goal')}
                np.savez_compressed(self._episode_dir(i) / 'initial.npz', **values)
                np.savez_compressed(self._episode_dir(i) / 'goal.npz', **self.goals[i])
                self._save_observation(i, values, 0, 'initial_policy_observation')
        copied_actions = _array(actions).copy()
        mask = kwargs.get('mask', args[0] if args else None)
        active = np.ones(len(self.starts), dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
        before = time.perf_counter()
        result = self.original(actions, *args, **kwargs)
        step_wall = time.perf_counter() - before
        _, rewards, terminateds, truncateds, infos = result
        for i in np.flatnonzero(active):
            self.step_counts[i] += 1
            self.actions[i].append(copied_actions[i].copy())
            values = self._observation(infos, i)
            term, trunc = bool(terminateds[i]), bool(truncateds[i])
            self._save_observation(i, values, self.step_counts[i], 'step',
                                   action=copied_actions[i].tolist(), reward=float(rewards[i]),
                                   terminated=term, truncated=trunc,
                                   env_step_wall_s=step_wall)
            if term or trunc:
                self.ended[int(i)] = 'terminated' if term else 'truncated'
        return result

    def __exit__(self, exc_type, exc, tb):
        if self.had_instance_step:
            self.world.envs.step = self.previous_instance_step
        else:
            del self.world.envs.step
        if self.original_reset is not None:
            if self.had_instance_reset:
                self.world.reset = self.previous_instance_reset
            else:
                del self.world.reset
        self.trace.close()
        episodes = []
        for i, start in enumerate(self.starts):
            directory = self._episode_dir(i)
            if i in self.last:
                np.savez_compressed(directory / 'final.npz', **self.last[i])
            np.savez_compressed(directory / 'actions.npz', actions=np.asarray(self.actions[i]))
            episodes.append(dict(**start, environment_steps=self.step_counts[i],
                                 control_hz=self.control_hz[i],
                                 termination_reason=self.ended.get(i, 'evaluation_budget' if exc is None else 'error')))
        write_json(self.directory / 'capture.json', dict(
            schema_version=1, save_video=self.save_frames, raw_png_files=self.frame_count,
            trace='trace.jsonl', episodes=episodes, completed=exc is None,
            error=None if exc is None else f'{type(exc).__name__}: {exc}',
            reset_control=dict(base_seed=self.reset_seed, events=self.reset_events,
                               note='Only final-evaluation World.reset(seed=None) is replaced. Existing dataset seeds are respected. Calibration is unchanged. Seeded reset controls a new run; it does not recreate historical hidden physics.'),
            initial_physical_snapshots=self.physical_snapshots,
            video_encoding='offline_only',
            time_units='environment_step counts EnvPool.step calls per active env; control_elapsed_s=step/control_hz when env exposes control_hz; wall times include recorder overhead',
            candidate_rng_note='subset evaluation changes CEM batch shape; this is a new fixed-start run, not a replay of old action candidates'))
        return False
