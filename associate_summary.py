#!/usr/bin/env python3
"""
Join transcript time ranges (e.g. Whisper segments) with face timeline rows.

For each segment [start, end], reports whether any sample in the face results
with start/end overlapping that window has target_found (per JSON file).

No speaker diarization — pure time overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def segment_has_face(rows: list[dict], t0: float, t1: float) -> tuple[bool, int, int]:
    """True if any row with [s,e] intersecting (t0,t1) has target_found."""
    n_hit = n_any = 0
    for row in rows:
        s = float(row["start"])
        e = float(row["end"])
        lo = max(t0, s)
        hi = min(t1, e)
        if hi <= lo:
            continue
        n_any += 1
        if row.get("target_found"):
            n_hit += 1
    return (n_hit > 0), n_hit, n_any


def main() -> int:
    ap = argparse.ArgumentParser(description="Associate Whisper segments with face result JSON")
    ap.add_argument("--whisper-cache", type=Path, required=True, help="JSON with segments[].start/end/text")
    ap.add_argument("--face-results", type=Path, required=True, help="result_*.json with segments[] timeline")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    wdata = json.loads(Path(args.whisper_cache).read_text(encoding="utf-8"))
    fdata = json.loads(Path(args.face_results).read_text(encoding="utf-8"))
    segs = wdata.get("segments", [])
    rows = fdata.get("segments", [])

    out_rows = []
    for seg in segs:
        t0, t1 = float(seg["start"]), float(seg["end"])
        seen, n_hit, n_ov = segment_has_face(rows, t0, t1)
        out_rows.append(
            {
                "start": t0,
                "end": t1,
                "text": seg.get("text", "") or "",
                "target_found_any": seen,
                "overlapping_samples_with_match": n_hit,
                "overlapping_samples_total": n_ov,
            }
        )

    payload = {
        "whisper_cache": str(args.whisper_cache),
        "face_results": str(args.face_results),
        "segments": out_rows,
    }
    out_path = args.out_json or Path(args.face_results).with_suffix(".associated.json")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(out_rows)} segments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
