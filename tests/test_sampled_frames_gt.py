"""evaluate_sampled_frames_gt visible_people helper."""

from __future__ import annotations

import unittest

import evaluate_panel_gt as ep
import evaluate_sampled_frames_gt as sf


class TestVisiblePeople(unittest.TestCase):
    def test_overlap_bucket(self):
        iv = {
            "A": [(0.0, 10.0)],
            "B": [(100.0, 200.0)],
        }
        v = sf.visible_people(iv, 5.0, 15.0, ep.gt_positive_overlap)
        self.assertEqual(v, ["A"])
        v2 = sf.visible_people(iv, 150.0, 160.0, ep.gt_positive_overlap)
        self.assertEqual(v2, ["B"])


if __name__ == "__main__":
    unittest.main()
