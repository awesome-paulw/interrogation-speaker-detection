#!/usr/bin/env python3
"""
Cross-align Whisper transcript segments with Florence2 evidence buckets by time.

Uses each bucket's scene window [segment_start_sec, segment_end_sec] (and optionally
t_sample) against Whisper segment [start, end]. Pure time overlap — no speaker ID.

Outputs:
  - per Whisper segment: overlapping Florence buckets (compact semantic summary)
  - per bucket index: overlapping Whisper segment indices / text snippets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _overlap_sec(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def _od_labels(semantic: dict[str, Any]) -> list[str]:
    fl = semantic.get("florence") or {}
    od_block = (fl.get("object_detection") or {}).get("<OD>") or {}
    labels = od_block.get("labels") or []
    if isinstance(labels, list):
        return [str(x) for x in labels]
    return []


def _compact_bucket(bucket: dict[str, Any], max_scene_chars: int) -> dict[str, Any]:
    sem = bucket.get("semantic") or {}
    scene = (sem.get("scene") or "").strip()
    if len(scene) > max_scene_chars:
        scene = scene[: max_scene_chars - 3] + "..."
    return {
        "bucket_index": bucket.get("index"),
        "scene_index": bucket.get("scene_index"),
        "t_sample": bucket.get("t_sample"),
        "segment_start_sec": bucket.get("segment_start_sec"),
        "segment_end_sec": bucket.get("segment_end_sec"),
        "visibility": sem.get("visibility"),
        "count_estimate": sem.get("count_estimate"),
        "scene": scene,
        "od_labels": _od_labels(sem),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Align Florence evidence JSON with Whisper segments")
    ap.add_argument(
        "--florence-evidence",
        type=Path,
        required=True,
        help="Florence pipeline JSON with buckets[] (e.g. florence_full_*_evidence.json)",
    )
    ap.add_argument(
        "--whisper-cache",
        type=Path,
        required=True,
        help="Whisper JSON with segments[].start, .end, .text",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--max-scene-chars",
        type=int,
        default=400,
        help="Truncate Florence scene description in output",
    )
    ap.add_argument(
        "--include-point-overlap",
        action="store_true",
        help="Also match when only t_sample falls inside the Whisper interval",
    )
    args = ap.parse_args()

    fe = json.loads(args.florence_evidence.read_text(encoding="utf-8"))
    wv = json.loads(args.whisper_cache.read_text(encoding="utf-8"))

    buckets: list[dict[str, Any]] = fe.get("buckets") or []
    wsegs: list[dict[str, Any]] = wv.get("segments") or []

    # Whisper -> Florence
    whisper_out: list[dict[str, Any]] = []
    for wi, seg in enumerate(wsegs):
        s0, s1 = float(seg["start"]), float(seg["end"])
        text = (seg.get("text") or "").strip()
        hits: list[dict[str, Any]] = []
        for b in buckets:
            bidx = int(b.get("index", -1))
            t0 = float(b.get("segment_start_sec", 0.0))
            t1 = float(b.get("segment_end_sec", t0))
            ts = float(b.get("t_sample", (t0 + t1) * 0.5))
            ov = _overlap_sec(s0, s1, t0, t1)
            point = args.include_point_overlap and (s0 <= ts <= s1)
            if ov > 0 or point:
                row = _compact_bucket(b, args.max_scene_chars)
                row["overlap_sec"] = round(max(ov, 0.001 if point else 0.0), 4)
                hits.append(row)
        hits.sort(key=lambda x: (-x["overlap_sec"], x.get("bucket_index", 0)))
        whisper_out.append(
            {
                "whisper_index": wi,
                "start": s0,
                "end": s1,
                "text": text,
                "florence_buckets": hits,
            }
        )

    # Florence bucket -> Whisper
    bucket_to_whisper: dict[int, list[dict[str, Any]]] = {}
    for b in buckets:
        bidx = int(b.get("index", -1))
        t0 = float(b.get("segment_start_sec", 0.0))
        t1 = float(b.get("segment_end_sec", t0))
        ts = float(b.get("t_sample", (t0 + t1) * 0.5))
        lst: list[dict[str, Any]] = []
        for wi, seg in enumerate(wsegs):
            s0, s1 = float(seg["start"]), float(seg["end"])
            text = (seg.get("text") or "").strip()
            ov = _overlap_sec(s0, s1, t0, t1)
            point = args.include_point_overlap and (s0 <= ts <= s1)
            if ov > 0 or point:
                lst.append(
                    {
                        "whisper_index": wi,
                        "start": s0,
                        "end": s1,
                        "overlap_sec": round(max(ov, 0.001 if point else 0.0), 4),
                        "text_preview": (text[:200] + "...") if len(text) > 200 else text,
                    }
                )
        lst.sort(key=lambda x: (-x["overlap_sec"], x["whisper_index"]))
        bucket_to_whisper[bidx] = lst

    n_whisper_with_florence = sum(1 for r in whisper_out if r["florence_buckets"])
    n_buckets_with_whisper = sum(1 for k, v in bucket_to_whisper.items() if v)

    payload = {
        "florence_evidence": str(args.florence_evidence.resolve()),
        "whisper_cache": str(args.whisper_cache.resolve()),
        "video_from_florence": fe.get("video"),
        "note": "Overlap uses bucket [segment_start_sec, segment_end_sec] vs Whisper [start, end]. "
        "Not speaker diarization — audio text is not attributed to visible people.",
        "stats": {
            "n_whisper_segments": len(whisper_out),
            "n_florence_buckets": len(buckets),
            "n_whisper_segments_with_any_florence_overlap": n_whisper_with_florence,
            "n_florence_buckets_with_any_whisper_overlap": n_buckets_with_whisper,
        },
        "whisper_segments": whisper_out,
        "florence_bucket_to_whisper": {
            str(k): v for k, v in sorted(bucket_to_whisper.items(), key=lambda x: x[0])
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    print(
        f"Whisper segments: {len(whisper_out)}, with Florence overlap: {n_whisper_with_florence}; "
        f"buckets with Whisper overlap: {n_buckets_with_whisper}/{len(buckets)}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
