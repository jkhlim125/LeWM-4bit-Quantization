"""PIL/NumPy-only renderer tests; no encoding, models, or environments."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from render_showcase import (CLIPS, FONT, Composer, Episode, Panel,
                             candidate_outcomes, pixel_sha, playback, validate_pairing)


def json_file(path, value):
    path.write_text(json.dumps(value))


def fixture(work, run='test', index=0):
    path = work / 'runs' / run
    path.mkdir(parents=True)
    ep = path / f'episode_{index:03d}'
    (ep / 'frames').mkdir(parents=True)
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(3)]
    goal = np.full((8, 8, 3), 10, dtype=np.uint8)
    rows = []
    for i, pixels in enumerate(frames):
        rel = f'episode_{index:03d}/frames/{i:05d}.png'
        Image.fromarray(pixels).save(path / rel)
        rows.append(dict(evaluation_index=index, environment_step=i,
                         frame_path=rel, pixels_sha256=pixel_sha(pixels),
                         goal_sha256=pixel_sha(goal)))
    (path / 'trace.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    entry = dict(evaluation_index=index, row_index=12, episode_id=4,
                 start_step=6, goal_step=31, environment_steps=2,
                 control_hz=10, termination_reason='terminated')
    physical = np.array([100., 200.])
    np.savez(ep / 'initial_physical.npz', env_observation=physical)
    json_file(path / 'capture.json', dict(completed=True, save_video=True, episodes=[entry],
        initial_physical_snapshots=[dict(evaluation_index=index,
            path=f'episode_{index:03d}/initial_physical.npz',
            arrays_sha256=dict(env_observation=pixel_sha(physical)))]))
    json_file(path / 'result.json', dict(evaluation_indices=[16, index], successes=[False, True]))
    json_file(path / 'starts.json', {})
    (path / 'config.yaml').write_text('seed: 42\n')
    np.savez(ep / 'goal.npz', goal=goal[None])
    np.savez(ep / 'initial.npz', pixels=frames[0][None])
    np.savez(ep / 'final.npz', pixels=frames[-1][None])
    np.savez(ep / 'actions.npz', actions=np.zeros((2, 2)))
    return Panel(run, 'condition', 'Condition', 'Description')


class RendererTests(unittest.TestCase):
    def test_validates_pixels_goal_order_and_result_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            panel = fixture(work)
            episode = Episode(work, panel, 0, 88)
            self.assertTrue(episode.success)
            self.assertEqual(episode.final_step, 2)
            self.assertEqual(len(episode.frames), 3)
            self.assertEqual(np.asarray(episode.image(50))[0, 0, 0], 2)
            self.assertEqual(episode.audit()['evaluation_index'], 0)
            rows = candidate_outcomes(work, [panel], 0)
            self.assertTrue(rows[0]['selected'])
            self.assertTrue(rows[0]['success'])
            Image.new('RGB', (8, 8), 'red').save(episode.frames[1])
            with self.assertRaisesRegex(ValueError, 'pixel hash differs'):
                Episode(work, panel, 0, 88)

    def test_pairing_rejects_goal_or_start_changes(self):
        entry = dict(row_index=1, episode_id=2, start_step=3, goal_step=4)
        a = SimpleNamespace(entry=entry, initial_hash='a', goal_hash='g', hz=10, physical_hashes={'s':'same'},
                            panel=SimpleNamespace(run='one'))
        b = SimpleNamespace(entry=dict(entry), initial_hash='a', goal_hash='g', hz=10, physical_hashes={'s':'same'},
                            panel=SimpleNamespace(run='two'))
        validate_pairing([a, b])
        b.entry['start_step'] = 99
        with self.assertRaisesRegex(ValueError, 'mismatched start_step'):
            validate_pairing([a, b])
        b.entry['start_step'] = 3
        b.goal_hash = 'other'
        with self.assertRaisesRegex(ValueError, 'observation differs'):
            validate_pairing([a, b])
        b.goal_hash = 'g'
        b.physical_hashes = {'s': 'different'}
        with self.assertRaisesRegex(ValueError, 'physical snapshot differs'):
            validate_pairing([a, b])

    def test_playback_known_and_unknown_clocks(self):
        eps = [SimpleNamespace(hz=10, final_step=50), SimpleNamespace(hz=10, final_step=14)]
        hz, count = playback(eps, 15, 0.5)
        self.assertEqual(hz, 10)
        self.assertEqual(count, 153)
        eps[0].hz = None
        hz, count = playback(eps, 15, 0.5)
        self.assertEqual(hz, 15)
        self.assertEqual(count, 102)

    def test_composes_all_layouts_in_memory_only(self):
        if not FONT.is_file():
            self.skipTest('Mac Korean font unavailable')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            panel = fixture(work)
            ep = Episode(work, panel, 0, 88)
            for clip in CLIPS.values():
                composer = Composer(clip, [ep] * len(clip.panels), FONT, 0.5, 15)
                image = composer.render(2, 'outro')
                self.assertEqual(image.size, clip.size)
                self.assertEqual(image.mode, 'RGB')


if __name__ == '__main__':
    unittest.main()
