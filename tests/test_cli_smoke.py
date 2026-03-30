"""Smoke: real repo fixtures, no GPU/model required."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestCliSmoke(unittest.TestCase):
    def test_evaluate_panel_gt_sample_fixture(self):
        gt = ROOT / "sample" / "panel_ground_truth.md"
        res_dir = ROOT / "sample" / "eval_out"
        if not gt.is_file() or not res_dir.is_dir():
            self.skipTest("sample fixtures missing")
        out = ROOT / "sample" / "eval_out" / "_test_gt_out.json"
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluate_panel_gt.py"),
                "--gt-md",
                str(gt),
                "--results-dir",
                str(res_dir),
                "--mode",
                "midpoint",
                "--out-json",
                str(out),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr + r.stdout)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertIn("per_target", data)
        self.assertIn("pooled_all_segments", data)
        out.unlink(missing_ok=True)

    def test_associate_summary_sample_fixture(self):
        cache = ROOT / "sample" / "eval_out" / ".whisper_cache_large-v3.json"
        face = ROOT / "sample" / "eval_out" / "result_606c3085101e043d7b8e339430aa46af.json"
        if not cache.is_file() or not face.is_file():
            self.skipTest("sample eval_out missing")
        out = ROOT / "sample" / "eval_out" / "_test_associated.json"
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "associate_summary.py"),
                "--whisper-cache",
                str(cache),
                "--face-results",
                str(face),
                "--out-json",
                str(out),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr + r.stdout)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(len(data.get("segments", [])) > 0)
        out.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
