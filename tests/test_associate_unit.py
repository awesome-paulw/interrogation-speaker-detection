"""Time-overlap association (no heavy deps)."""

from __future__ import annotations

import unittest

from associate_summary import segment_has_face


class TestSegmentHasFace(unittest.TestCase):
    def test_hit_when_bucket_overlaps(self):
        rows = [
            {"start": 0.0, "end": 1.0, "target_found": False},
            {"start": 1.0, "end": 2.0, "target_found": True},
        ]
        seen, n_hit, n_ov = segment_has_face(rows, 1.5, 3.0)
        self.assertTrue(seen)
        self.assertEqual(n_hit, 1)
        self.assertEqual(n_ov, 1)

    def test_no_overlap(self):
        rows = [{"start": 0.0, "end": 1.0, "target_found": True}]
        seen, n_hit, n_ov = segment_has_face(rows, 5.0, 6.0)
        self.assertFalse(seen)
        self.assertEqual(n_ov, 0)


if __name__ == "__main__":
    unittest.main()
