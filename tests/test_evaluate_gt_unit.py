"""Ground-truth parsing and label rules (stdlib only)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import evaluate_panel_gt as ep


class TestGtLabelRules(unittest.TestCase):
    def test_midpoint_inside(self):
        iv = [(10.0, 20.0)]
        self.assertTrue(ep.gt_positive_midpoint(iv, 12.0, 16.0))
        self.assertFalse(ep.gt_positive_midpoint(iv, 0.0, 5.0))

    def test_overlap_touching(self):
        iv = [(10.0, 20.0)]
        self.assertTrue(ep.gt_positive_overlap(iv, 19.0, 25.0))
        self.assertFalse(ep.gt_positive_overlap(iv, 20.0, 21.0))

    def test_binary_metrics_perfect(self):
        m = ep.binary_metrics([True, False], [True, False])
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["tn"], 1)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["recall"], 1.0)


class TestParseGroundTruthMd(unittest.TestCase):
    def test_parse_minimal_md(self):
        md = """### 1) Alice (test)

Visible **01:00 - 01:30** and 02:00 - 02:15

### 2) Bob

**00:05 - 00:10**
"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gt.md"
            p.write_text(md, encoding="utf-8")
            out = ep.parse_ground_truth_md(p)
        self.assertIn("Alice", out)
        self.assertIn("Bob", out)
        self.assertEqual(out["Alice"], [(60.0, 90.0), (120.0, 135.0)])
        self.assertEqual(out["Bob"], [(5.0, 10.0)])


class TestLoadImageMap(unittest.TestCase):
    def test_filters_notes_and_non_images(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(
                json.dumps(
                    {
                        "a.png": "P1",
                        "b.jpg": "P2",
                        "notes": "skip",
                        "bad": 3,
                    }
                ),
                encoding="utf-8",
            )
            m = ep._load_image_to_person(p)
        self.assertEqual(m, {"a.png": "P1", "b.jpg": "P2"})


if __name__ == "__main__":
    unittest.main()
