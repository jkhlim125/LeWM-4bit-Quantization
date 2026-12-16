"""Pure tests: fake pool only; no model loading, gym or simulation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from showcase_capture import StepRecorder, select_starts


class FakePool:
    def __init__(self):
        self.envs = [SimpleNamespace(control_hz=10)]
        self.info = dict(pixels=np.zeros((1, 1, 4, 4, 3), dtype=np.uint8),
                         goal=np.full((1, 1, 4, 4, 3), 9, dtype=np.uint8),
                         state=np.zeros((1, 1, 2)))
        self.calls = []

    def step(self, actions, mask=None):
        self.calls.append((actions, mask))
        active = mask is None or mask[0]
        if active:
            self.info['pixels'] += 1
            self.info['state'] += actions[0]
        # Simulate goal overwritten in step before World's on_step restores it.
        self.info['goal'][:] = 0
        return None, np.array([1.]), np.array([len(self.calls) == 2]), np.array([False]), self.info


class FakeWorld:
    def __init__(self):
        self.envs = FakePool()
        self.infos = self.envs.info
        self.reset_calls = []

    def reset(self, seed=None, options=None):
        self.reset_calls.append((seed, options))


class CaptureTests(unittest.TestCase):
    def test_complete_list_sampling_and_manifest_validation(self):
        rows, eps, steps = np.arange(50) * 3, np.arange(50), np.arange(50) + 2
        full, chosen = select_starts(rows, eps, steps, seed=42, num_eval=50,
                                    goal_offset=25, indices=[4, 0])
        self.assertEqual(chosen.tolist(), [4, 0])
        self.assertEqual(len(full['starts']), 50)
        self.assertEqual(full['starts'][4]['goal_step'], 31)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'starts.json'
            path.write_text(json.dumps(full))
            replay, selected = select_starts(rows, eps, steps, seed=42, num_eval=50,
                                            goal_offset=25, manifest_path=path)
            self.assertEqual(selected.tolist(), [4, 0])
            self.assertEqual(replay, full)
            with self.assertRaisesRegex(ValueError, 'seed differs'):
                select_starts(rows, eps, steps, seed=43, num_eval=50,
                              goal_offset=25, manifest_path=path)
        for invalid in ([0, 0], [50], [-1], [True], [1.0], []):
            with self.assertRaises(ValueError):
                select_starts(rows, eps, steps, seed=42, num_eval=50,
                              goal_offset=25, indices=invalid)

    def _record(self, path, enabled):
        pool = FakePool()
        world = SimpleNamespace(envs=pool, infos=pool.info)
        start = dict(evaluation_index=4, row_index=12, episode_id=4, start_step=6, goal_step=31)
        action = np.array([[2., 3.]])
        mask = np.array([True])
        original = pool.step
        with StepRecorder(world, path, [start], save_frames=enabled):
            for _ in range(2):
                result = pool.step(action, mask=mask)
                self.assertIs(result[-1], pool.info)
                self.assertIs(pool.calls[-1][0], action)
                self.assertIs(pool.calls[-1][1], mask)
        self.assertEqual(pool.step, original)
        self.assertNotIn('step', vars(pool))
        return [json.loads(line) for line in (path / 'trace.jsonl').read_text().splitlines()]

    def test_on_off_actions_observations_and_streamed_frames_match(self):
        with tempfile.TemporaryDirectory() as td:
            off, on = Path(td) / 'off', Path(td) / 'on'
            off.mkdir(); on.mkdir()
            rows_off, rows_on = self._record(off, False), self._record(on, True)
            self.assertEqual(len(rows_off), 3)
            for a, b in zip(rows_off, rows_on):
                for key in ('environment_step', 'pixels_sha256', 'goal_sha256',
                            'action', 'terminated', 'truncated', 'control_elapsed_s'):
                    self.assertEqual(a.get(key), b.get(key))
            self.assertEqual(len(list(on.glob('episode_004/frames/*.png'))), 3)
            self.assertEqual(len(list(off.glob('episode_004/frames/*.png'))), 0)
            self.assertEqual(rows_on[-1]['control_elapsed_s'], 0.2)
            self.assertTrue(np.all(np.load(on / 'episode_004/goal.npz')['goal'] == 9))
            self.assertTrue(np.all(np.load(on / 'episode_004/final.npz')['pixels'] == 2))
            self.assertTrue(np.all(np.load(on / 'episode_004/final.npz')['goal'] == 9))
            self.assertEqual(json.loads((on / 'capture.json').read_text())['episodes'][0]['termination_reason'], 'terminated')

    def test_restores_pool_on_evaluation_exception(self):
        with tempfile.TemporaryDirectory() as td:
            pool = FakePool()
            original = pool.step
            world = SimpleNamespace(envs=pool, infos=pool.info)
            with self.assertRaisesRegex(RuntimeError, 'expected'):
                with StepRecorder(world, td, [dict(evaluation_index=0)]):
                    pool.step(np.zeros((1, 2)))
                    raise RuntimeError('expected')
            self.assertEqual(pool.step, original)
            self.assertFalse(json.loads((Path(td) / 'capture.json').read_text())['completed'])

    def test_masked_env_not_written_as_real_step(self):
        with tempfile.TemporaryDirectory() as td:
            pool = FakePool()
            world = SimpleNamespace(envs=pool, infos=pool.info)
            with StepRecorder(world, td, [dict(evaluation_index=0)]) as recorder:
                pool.step(np.zeros((1, 2)), mask=np.array([False]))
            self.assertEqual(recorder.step_counts, [0])
            self.assertEqual(len((Path(td) / 'trace.jsonl').read_text().splitlines()), 1)

    def test_seed_override_only_for_none_and_restores_reset(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld()
            original = world.reset
            options = {'state': 'unchanged'}
            with StepRecorder(world, td, [dict(evaluation_index=16)], reset_seed=42000):
                world.reset(options=options)
                self.assertEqual(world.reset_calls[-1][0], [42016])
                self.assertIs(world.reset_calls[-1][1], options)
                seeds = [51]
                world.reset(seed=seeds, options=options)
                self.assertIs(world.reset_calls[-1][0], seeds)
                world.envs.step(np.zeros((1, 2)))
            self.assertEqual(world.reset, original)
            self.assertNotIn('reset', vars(world))
            saved = json.loads((Path(td) / 'capture.json').read_text())
            self.assertEqual(saved['reset_control']['events'][0]['effective_seed'], [42016])
            self.assertFalse(saved['reset_control']['events'][1]['applied'])

    def test_default_reset_untouched_and_physical_snapshot_is_separate(self):
        with tempfile.TemporaryDirectory() as td:
            world = FakeWorld()
            body = SimpleNamespace(position=np.array([100., 200.]),
                                   velocity=np.array([1., 2.]), angle=0.5,
                                   angular_velocity=0.25)
            observed = []
            def get_obs():
                observed.append(True)
                return np.array([100., 200., 300.])
            world.envs.envs[0] = SimpleNamespace(control_hz=10, agent=body, block=body,
                                                _get_obs=get_obs, n_contact_points=2)
            original = world.reset
            with StepRecorder(world, td, [dict(evaluation_index=0)]):
                self.assertEqual(world.reset, original)
                world.reset()
                self.assertIsNone(world.reset_calls[-1][0])
                world.envs.step(np.zeros((1, 2)))
            self.assertEqual(len(observed), 1)
            physical = np.load(Path(td) / 'episode_000/initial_physical.npz')
            self.assertEqual(physical['block_angular_velocity'], 0.25)
            self.assertTrue(np.array_equal(physical['env_observation'], [100, 200, 300]))
            initial = np.load(Path(td) / 'episode_000/initial.npz')
            self.assertTrue(np.array_equal(initial['state'], [[0., 0.]]))


if __name__ == '__main__':
    unittest.main()
