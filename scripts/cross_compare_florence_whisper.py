#!/usr/bin/env python3
"""
Cross-compare Florence2 scene/bucket evidence JSON with Whisper segment transcript.

Pure time overlap (no speaker diarization). For each Whisper segment, lists
overlapping Florence buckets with a short semantic preview; optionally each
bucket lists overlapping Whisper text snippets.

Expected Florence shape (annotate_video_semantic pipeline): top-level "buckets"
with segment_start_sec, segment_end_sec, t_sample, semantic{scene, visibility, ...}.
Whisper: segments[].start, .end, .text (eval_recall / whisper_result_to_jsonable format).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def overlap_sec(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def _preview(scene: str, max_len: int = 280) -> str:
    s = (scene or "").strip().replace("\n", " ")
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def load_florence_buckets(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("buckets") or []
    out: list[dict[str, Any]] = []
    for b in raw:
        sem = b.get("semantic") or {}
        t0 = float(b.get("segment_start_sec", b.get("t_sample", 0)))
        t1 = float(b.get("segment_end_sec", b.get("t_sample", 0)))
        if t1 < t0:
            t0, t1 = t1, t0
        out.append(
            {
                "bucket_index": b.get("index"),
                "scene_index": b.get("scene_index"),
                "segment_start_sec": t0,
                "segment_end_sec": t1,
                "t_sample": float(b.get("t_sample", (t0 + t1) / 2)),
                "semantic_scene": sem.get("scene") or "",
                "visibility": sem.get("visibility"),
                "count_estimate": sem.get("count_estimate"),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-compare Florence evidence with Whisper segments")
    ap.add_argument("--florence-evidence", type=Path, required=True, help="florence_*_evidence.json with buckets[]")
    ap.add_argument("--whisper-cache", type=Path, required=True, help="JSON with segments start/end/text")
    ap.add_argument("--out-json", type=Path, default=None, help="Default: <florence>_x_whisper.json beside input")
    ap.add_argument("--max-text-per-bucket", type=int, default=600, help="Max chars of Whisper text per bucket")
    args = ap.parse_args()

    flo_path = args.florence_evidence.resolve()
    w_path = args.whisper_cache.resolve()

    buckets = load_florence_buckets(flo_path)
    wdata = json.loads(w_path.read_text(encoding="utf-8"))
    wsegs = wdata.get("segments") or []

    # --- Whisper -> Florence
    by_whisper: list[dict[str, Any]] = []
    for ws in wsegs:
        w0, w1 = float(ws["start"]), float(ws["end"])
        if w1 < w0:
            w0, w1 = w1, w0
        overlaps: list[dict[str, Any]] = []
        for b in buckets:
            o = overlap_sec(w0, w1, b["segment_start_sec"], b["segment_end_sec"])
            if o <= 0:
                continue
            overlaps.append(
                {
                    "bucket_index": b["bucket_index"],
                    "scene_index": b["scene_index"],
                    "overlap_sec": round(o, 4),
                    "segment_start_sec": b["segment_start_sec"],
                    "segment_end_sec": b["segment_end_sec"],
                    "t_sample": b["t_sample"],
                    "semantic_preview": _preview(b["semantic_scene"]),
                    "visibility": b["visibility"],
                    "count_estimate": b["count_estimate"],
                }
            )
        overlaps.sort(key=lambda x: (-x["overlap_sec"], x["bucket_index"] or 0))
        by_whisper.append(
            {
                "start": w0,
                "end": w1,
                "text": (ws.get("text") or "").strip(),
                "florence_overlaps": overlaps,
                "florence_bucket_count": len(overlaps),
            }
        )

    # --- Florence -> Whisper (concat truncated text for overlapping segments)
    by_bucket: list[dict[str, Any]] = []
    max_chars = args.max_text_per_bucket
    for b in buckets:
        t0, t1 = b["segment_start_sec"], b["segment_end_sec"]
        texts: list[str] = []
        total_o = 0.0
        for ws in wsegs:
            w0, w1 = float(ws["start"]), float(ws["end"])
            if w1 < w0:
                w0, w1 = w1, w0
            o = overlap_sec(t0, t1, w0, w1)
            if o <= 0:
                continue
            total_o += o
            tx = (ws.get("text") or "").strip()
            if tx:
                texts.append(tx)
        merged = " ".join(texts).strip()
        if len(merged) > max_chars:
            merged = merged[: max_chars - 3] + "..."
        by_bucket.append(
            {
                "bucket_index": b["bucket_index"],
                "scene_index": b["scene_index"],
                "segment_start_sec": t0,
                "segment_end_sec": t1,
                "t_sample": b["t_sample"],
                "semantic_preview": _preview(b["semantic_scene"]),
                "visibility": b["visibility"],
                "count_estimate": b["count_estimate"],
                "whisper_overlap_sec_approx": round(total_o, 4),
                "whisper_text_in_window": merged,
                "whisper_segment_hits": len(texts),
            }
        )

    w_dur = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in wsegs)
    f_cov = sum(
        1 for row in by_whisper if row["florence_bucket_count"] > 0
    )

    payload: dict[str, Any] = {
        "florence_evidence": str(flo_path),
        "whisper_cache": str(w_path),
        "note": "Time overlap only; transcript is not attributed to visible people.",
        "stats": {
            "florence_bucket_count": len(buckets),
            "whisper_segment_count": len(wsegs),
            "whisper_total_duration_sec": round(w_dur, 2),
            "whisper_segments_with_any_florence_bucket": f_cov,
        },
        "whisper_segments_with_florence": by_whisper,
        "florence_buckets_with_whisper": by_bucket,
    }

    out_path = args.out_json
    if out_path is None:
        out_path = flo_path.parent / (flo_path.stem + "_x_whisper.json")
    else:
        out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"  Florence buckets: {len(buckets)}  Whisper segments: {len(wsegs)}  "
        f"segments with ≥1 bucket overlap: {f_cov}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
