"""Offline image-only checks; no models, simulator, encoding, or source writes."""
from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pusht_presentation import (PINK, clean_goal, green_marker_mask, prepare_goal,
                                present)


def fixture(block_xy=(40, 60), agent_xy=(31, 130)):
    image = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((110, 90, 155, 135), fill=(144, 238, 144))
    # Include an antialiased fringe and unrelated near-white chroma noise.
    draw.point((109, 100), fill=(237, 250, 237))
    draw.point((5, 5), fill=(250, 255, 250))
    x, y = block_xy
    draw.rectangle((x, y, x + 35, y + 10), fill=(144, 162, 184))
    draw.rectangle((x + 13, y + 10, x + 23, y + 42), fill=(144, 162, 184))
    x, y = agent_xy
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(55, 112, 225))
    return image


class PushTPresentationTests(unittest.TestCase):
    def test_clean_changes_only_supported_marker_and_preserves_input(self):
        goal = fixture()
        original = np.array(goal)
        cleaned = np.array(clean_goal(goal))
        mask = green_marker_mask(original)
        np.testing.assert_array_equal(cleaned[~mask], original[~mask])
        self.assertTrue(np.all(cleaned[mask] == 255))
        np.testing.assert_array_equal(goal, original)
        self.assertEqual(cleaned[5, 5].tolist(), [250, 255, 250])
        self.assertEqual(cleaned[100, 109].tolist(), [255, 255, 255])

    def test_goal_outline_comes_from_gray_not_native_green_marker(self):
        image = fixture()
        goal = prepare_goal(image)
        pixels = np.array(image)
        gray = np.all(pixels == (144, 162, 184), axis=2)
        np.testing.assert_array_equal(goal.block_mask, gray)
        self.assertFalse(np.any(goal.block_outline_mask & gray))
        self.assertTrue(goal.block_outline_mask[59, 45])
        self.assertFalse(goal.block_outline_mask[90, 155])
        self.assertEqual(goal.audit['goal_source'], 'supplied goal observation RGB pixels')
        self.assertTrue(goal.audit['presentation_only'])

    def test_agent_ring_centroid_and_fixed_goal_reused(self):
        goal = prepare_goal(fixture())
        np.testing.assert_allclose(goal.agent_center, (31, 130), atol=0.01)
        yy, xx = np.where(goal.agent_ring_mask)
        np.testing.assert_allclose((xx.mean(), yy.mean()), (31, 130), atol=0.01)
        self.assertFalse(goal.agent_ring_mask[130, 31])
        prepared = [a.copy() for a in (goal.block_mask, goal.block_outline_mask,
                                      goal.agent_ring_mask)]
        clean_before = np.array(goal.clean_image)
        for xy in ((160, 155), (170, 140), (180, 160)):
            frame = fixture(block_xy=xy, agent_xy=(180, 40))
            source = np.array(frame)
            no_overlay = np.array(present(frame, goal, overlay=False))
            mask = green_marker_mask(source)
            np.testing.assert_array_equal(no_overlay[~mask], source[~mask])
            output = np.array(present(frame, goal))
            body = np.any(source != 255, axis=2) & ~mask
            # The unrelated green noise is outside the overlay too.
            np.testing.assert_array_equal(output[body], source[body])
            pink = np.all(output == PINK, axis=2)
            np.testing.assert_array_equal(pink, goal.block_outline_mask | goal.agent_ring_mask)
            np.testing.assert_array_equal(frame, source)
        for before, after in zip(prepared, (goal.block_mask, goal.block_outline_mask,
                                            goal.agent_ring_mask)):
            np.testing.assert_array_equal(before, after)
            self.assertFalse(after.flags.writeable)
        np.testing.assert_array_equal(goal.clean_image, clean_before)

    def test_overlaid_goal_does_not_repaint_current_gray_or_blue_body(self):
        image = fixture()
        goal = prepare_goal(image)
        frame = fixture(block_xy=(42, 59), agent_xy=(31, 121))
        original = np.array(frame)
        result = np.array(present(frame, goal))
        bodies = (np.all(original == (144, 162, 184), axis=2)
                  | np.all(original == (55, 112, 225), axis=2))
        np.testing.assert_array_equal(result[bodies], original[bodies])

    def test_missing_bodies_and_size_mismatch_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'recoverable'):
            prepare_goal(Image.new('RGB', (224, 224), 'white'))
        with self.assertRaisesRegex(ValueError, 'sizes differ'):
            present(Image.new('RGB', (225, 224)), prepare_goal(fixture()))
        with self.assertRaisesRegex(ValueError, 'RGB'):
            prepare_goal(fixture().convert('RGBA'))

    def test_recorded_selected_episodes_preserve_actual_bodies(self):
        root = Path(__file__).resolve().parents[1]
        runs = root / 'reproduction/20261216-seeded-recordings/runs'
        if not runs.is_dir():
            self.skipTest('optional local recorded-image fixtures unavailable')
        checked = 0
        selected = {'precision_pusht_fp': (0, 16),
                    'intervention_pusht_predictor_fixed': (0, 12)}
        for run, indices in selected.items():
            for index in indices:
                episode = runs / run / f'episode_{index:03d}'
                with np.load(episode / 'goal.npz', allow_pickle=False) as archive:
                    goal = prepare_goal(Image.fromarray(archive['goal'].squeeze()))
                self.assertGreater(goal.block_mask.sum(), 500)
                self.assertLess(goal.block_mask.sum(), 2500)
                for path in sorted((episode / 'frames').glob('*.png')):
                    with Image.open(path) as opened:
                        frame = opened.convert('RGB')
                    source = np.array(frame)
                    marker = green_marker_mask(source)
                    clean = np.array(present(frame, goal, overlay=False))
                    np.testing.assert_array_equal(clean[~marker], source[~marker])
                    self.assertTrue(np.all(clean[marker] == 255))
                    signed = source.astype(np.int16)
                    r, g, b = signed.transpose(2, 0, 1)
                    bodies = (b - r >= 12) & (b - g >= 3)
                    output = np.array(present(frame, goal))
                    np.testing.assert_array_equal(output[bodies], source[bodies])
                    r, g, b = clean.astype(np.int16).transpose(2, 0, 1)
                    self.assertFalse(np.any((g - r >= 12) & (g - b >= 12)))
                    checked += 1
        self.assertGreater(checked, 10)


if __name__ == '__main__':
    unittest.main()
