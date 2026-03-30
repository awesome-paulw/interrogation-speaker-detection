"""scene_cuts_cv: histogram similarity and segment sampling helpers."""

from __future__ import annotations

import unittest

import numpy as np

from scene_cuts_cv import (
    build_segments_sec,
    histogram_correlation,
    merge_nearby_times,
    merge_short_segments,
    sample_times_in_segment,
    window_for_sample_time,
)


class TestSceneCutsCv(unittest.TestCase):
    def test_identical_frames_high_correl(self):
        bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        bgr[:, :] = (40, 80, 120)
        c = histogram_correlation(bgr, bgr)
        self.assertGreater(c, 0.99)

    def test_build_segments_single_start(self):
        segs = build_segments_sec(
            [0], fps=24.0, total_frames=240, duration_sec=10.0
        )
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0][0], 0.0)
        self.assertAlmostEqual(segs[0][1], 10.0)

    def test_build_segments_two(self):
        segs = build_segments_sec(
            [0, 120], fps=24.0, total_frames=240, duration_sec=10.0
        )
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][1], 5.0)
        self.assertAlmostEqual(segs[1][0], 5.0)

    def test_sample_times_center(self):
        t = sample_times_in_segment(0.0, 10.0, 1)
        self.assertEqual(len(t), 1)
        self.assertTrue(4.0 < t[0] < 6.0)

    def test_sample_times_two(self):
        t = sample_times_in_segment(0.0, 10.0, 2)
        self.assertEqual(len(t), 2)
        self.assertLess(t[0], t[1])

    def test_merge_nearby_times(self):
        t = merge_nearby_times([10.0, 10.1, 20.0], min_gap_sec=0.35)
        self.assertEqual(t, [10.0, 20.0])

    def test_window_for_sample_time(self):
        b = [(0.0, 60.0), (60.0, 120.0)]
        self.assertEqual(window_for_sample_time(30.0, b, 120.0), (0.0, 60.0))
        self.assertEqual(window_for_sample_time(90.0, b, 120.0), (60.0, 120.0))

    def test_merge_short_segments(self):
        segs = [(0.0, 10.0, 0, 100), (10.0, 10.5, 100, 105), (10.5, 30.0, 105, 300)]
        m = merge_short_segments(
            segs, min_scene_sec=1.0, total_frames=300, duration_sec=30.0, fps=10.0
        )
        self.assertEqual(len(m), 2)


if __name__ == "__main__":
    unittest.main()
