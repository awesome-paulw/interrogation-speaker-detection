"""Fixed-FPS / frame-step window generation (no video decode)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import cv2

from video_sample import iter_fixed_sample_windows


def _mock_cap(fps: float, n_frames: int) -> MagicMock:
    cap = MagicMock()

    def get_side_effect(prop):
        if prop == cv2.CAP_PROP_FPS:
            return fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return n_frames
        return 0.0

    cap.get.side_effect = get_side_effect
    return cap


class TestIterFixedSampleWindows(unittest.TestCase):
    def test_sample_fps_10_seconds_1hz(self):
        cap = _mock_cap(30.0, 300)
        wins = list(iter_fixed_sample_windows(cap, sample_fps=1.0))
        self.assertEqual(len(wins), 10)
        self.assertEqual(wins[0], (0.0, 1.0))
        self.assertEqual(wins[-1], (9.0, 10.0))

    def test_sample_fps_midpoint_targets_center(self):
        """Bucket [0,1) decodes at 0.5s — used by processor fixed pipeline."""
        cap = _mock_cap(10.0, 100)
        t0, t1 = next(iter(iter_fixed_sample_windows(cap, sample_fps=1.0)))
        mid = (t0 + t1) / 2.0
        self.assertAlmostEqual(mid, 0.5)

    def test_frame_step_partial_video(self):
        cap = _mock_cap(30.0, 95)
        wins = list(iter_fixed_sample_windows(cap, frame_step=30))
        self.assertEqual(len(wins), 4)
        self.assertAlmostEqual(wins[0][0], 0.0)
        self.assertAlmostEqual(wins[0][1], 1.0)
        self.assertAlmostEqual(wins[-1][1], 95 / 30.0)

    def test_requires_one_mode(self):
        cap = _mock_cap(30.0, 100)
        with self.assertRaises(ValueError):
            list(iter_fixed_sample_windows(cap))


if __name__ == "__main__":
    unittest.main()
