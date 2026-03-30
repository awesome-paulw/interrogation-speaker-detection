"""
Merge adjacent semantic timeline buckets when `scene` captions are similar.

Used after annotate_video_semantic.py for coarse scene segmentation (fewer segments).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher


def normalize_scene_for_compare(text: str, max_chars: int) -> str:
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    for prefix in (
        "the image shows ",
        "the image depicts ",
        "this image shows ",
    ):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    if max_chars > 0 and len(s) > max_chars:
        s = s[:max_chars]
    return s


def scene_caption_similarity(a: str, b: str, max_chars: int) -> float:
    if not a or not b:
        return 0.0
    na, nb = normalize_scene_for_compare(a, max_chars), normalize_scene_for_compare(
        b, max_chars
    )
    return SequenceMatcher(None, na, nb).ratio()


def bucket_scene_caption(row: dict) -> str:
    if row.get("error"):
        return ""
    sem = row.get("semantic") or {}
    return (sem.get("scene") or "").strip()


@dataclass
class _Run:
    start: float
    end: float
    bucket_indices: list[int] = field(default_factory=list)
    scenes: list[str] = field(default_factory=list)
    t_samples: list[float | None] = field(default_factory=list)
    anchor_scene: str = ""

    def to_segment(self, preview_chars: int) -> dict:
        first = self.scenes[0] if self.scenes else ""
        last = self.scenes[-1] if self.scenes else ""
        seg: dict = {
            "start": self.start,
            "end": self.end,
            "duration_sec": round(self.end - self.start, 6),
            "n_source_buckets": len(self.bucket_indices),
            "bucket_indices": list(self.bucket_indices),
            "t_samples": [t for t in self.t_samples if t is not None],
            "scene_anchor": first[:2000],
            "t_center": round((self.start + self.end) / 2.0, 6),
        }
        if preview_chars > 0:
            seg["scene_first_prefix"] = first[:preview_chars]
            seg["scene_last_prefix"] = last[:preview_chars]
        return seg


def merge_adjacent_buckets_by_scene_caption(
    buckets: list[dict],
    *,
    threshold: float = 0.58,
    max_compare_chars: int = 400,
    preview_chars: int = 240,
) -> list[dict]:
    """Greedy merge of consecutive buckets while caption ~ anchor (SequenceMatcher)."""
    if not buckets:
        return []

    out: list[dict] = []
    b0 = buckets[0]
    scene0 = bucket_scene_caption(b0)
    run = _Run(
        start=float(b0["start"]),
        end=float(b0["end"]),
        bucket_indices=[int(b0["index"])],
        scenes=[scene0] if scene0 else [""],
        t_samples=[b0.get("t_sample")],
        anchor_scene=scene0,
    )

    for b in buckets[1:]:
        scene = bucket_scene_caption(b)
        t_s = b.get("t_sample")
        bi = int(b["index"])
        start_f, end_f = float(b["start"]), float(b["end"])

        merge_ok = False
        if run.anchor_scene and scene:
            merge_ok = (
                scene_caption_similarity(run.anchor_scene, scene, max_compare_chars)
                >= threshold
            )
        elif not run.anchor_scene and not scene:
            merge_ok = True

        if merge_ok:
            run.end = end_f
            run.bucket_indices.append(bi)
            run.scenes.append(scene)
            run.t_samples.append(t_s)
        else:
            out.append(run.to_segment(preview_chars))
            run = _Run(
                start=start_f,
                end=end_f,
                bucket_indices=[bi],
                scenes=[scene] if scene else [""],
                t_samples=[t_s],
                anchor_scene=scene,
            )

    out.append(run.to_segment(preview_chars))
    return out
