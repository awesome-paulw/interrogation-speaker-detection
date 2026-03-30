"""semantic_scene_merge: adjacent bucket merging by caption similarity."""

from __future__ import annotations

import unittest

from semantic_scene_merge import (
    merge_adjacent_buckets_by_scene_caption,
    scene_caption_similarity,
)


class TestSceneMerge(unittest.TestCase):
    def test_identical_captions_merge(self):
        buckets = [
            {
                "index": 0,
                "start": 0.0,
                "end": 60.0,
                "t_sample": 30.0,
                "semantic": {"scene": "The image shows a red car on the street."},
            },
            {
                "index": 1,
                "start": 60.0,
                "end": 120.0,
                "t_sample": 90.0,
                "semantic": {"scene": "The image shows a red car on the street."},
            },
        ]
        m = merge_adjacent_buckets_by_scene_caption(buckets, threshold=0.9)
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0]["n_source_buckets"], 2)
        self.assertEqual(m[0]["start"], 0.0)
        self.assertEqual(m[0]["end"], 120.0)

    def test_different_captions_split(self):
        buckets = [
            {
                "index": 0,
                "start": 0.0,
                "end": 60.0,
                "t_sample": 30.0,
                "semantic": {"scene": "A courtroom with wooden panels."},
            },
            {
                "index": 1,
                "start": 60.0,
                "end": 120.0,
                "t_sample": 90.0,
                "semantic": {"scene": "Six people on stools in a studio."},
            },
        ]
        m = merge_adjacent_buckets_by_scene_caption(buckets, threshold=0.58)
        self.assertEqual(len(m), 2)

    def test_similarity_self_one(self):
        s = scene_caption_similarity("hello world", "hello world", max_chars=100)
        self.assertEqual(s, 1.0)


if __name__ == "__main__":
    unittest.main()
