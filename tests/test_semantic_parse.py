"""semantic_vlm JSON extraction (no model weights)."""

from __future__ import annotations

import unittest

from semantic_vlm import parse_json_from_model_text


class TestParseJsonFromModelText(unittest.TestCase):
    def test_plain_object(self):
        d = parse_json_from_model_text('prefix {"a": 1} suffix')
        self.assertEqual(d, {"a": 1})

    def test_fenced(self):
        raw = "```json\n{\"x\": true}\n```"
        d = parse_json_from_model_text(raw)
        self.assertEqual(d, {"x": True})


if __name__ == "__main__":
    unittest.main()
