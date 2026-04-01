#!/usr/bin/env python3
"""
For each reference person, join ReID+face fusion hits with:
  - Florence bucket time window + scene text
  - Whisper segments that overlap that window (verbatim; no LLM)

Output: who may appear when, and what was said in the audio during that window
(same audio for everyone — not speaker-attributed to that person).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def overlap_sec(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def load_evidence_by_bucket(evidence_path: Path) -> dict[int, dict[str, Any]]:
    data = json.loads(evidence_path.read_text(encoding="utf-8"))
    out: dict[int, dict[str, Any]] = {}
    for b in data.get("buckets") or []:
        idx = b.get("index")
        if idx is None:
            continue
        sem = b.get("semantic") or {}
        t0 = float(b.get("segment_start_sec", b.get("t_sample", 0)))
        t1 = float(b.get("segment_end_sec", b.get("t_sample", 0)))
        if t1 < t0:
            t0, t1 = t1, t0
        out[int(idx)] = {
            "segment_start_sec": t0,
            "segment_end_sec": t1,
            "t_sample": float(b.get("t_sample", (t0 + t1) / 2)),
            "scene": (sem.get("scene") or "").strip(),
            "visibility": sem.get("visibility"),
            "count_estimate": sem.get("count_estimate"),
        }
    return out


def whisper_segments_in_window(
    segments: list[dict[str, Any]], t0: float, t1: float
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in segments:
        w0, w1 = float(s["start"]), float(s["end"])
        if w1 < w0:
            w0, w1 = w1, w0
        if overlap_sec(t0, t1, w0, w1) <= 0:
            continue
        tx = (s.get("text") or "").strip()
        if not tx:
            continue
        out.append({"start": w0, "end": w1, "text": tx})
    return out


def row_is_fused(row: dict[str, Any], reid_t: float, face_t: float) -> bool:
    if "fused_and_pred" in row and row["fused_and_pred"] is not None:
        return bool(row["fused_and_pred"])
    return float(row.get("reid_max", 0)) >= reid_t and float(row.get("face_max", 0)) >= face_t


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Per-person Florence + overlapping Whisper (no LLM)")
    ap.add_argument("--reid-json", type=Path, default=root / "sample" / "eval_out" / "reid_top6_recall.json")
    ap.add_argument("--florence-evidence", type=Path, default=None)
    ap.add_argument("--whisper-cache", type=Path, default=None)
    ap.add_argument("--fusion-reid-threshold", type=float, default=None)
    ap.add_argument("--fusion-face-threshold", type=float, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    reid_path = args.reid_json.resolve()
    data = json.loads(reid_path.read_text(encoding="utf-8"))
    eval_rows: list[dict[str, Any]] = data.get("eval_rows") or []

    fusion_block = data.get("fusion_and") or {}
    reid_t = (
        float(args.fusion_reid_threshold)
        if args.fusion_reid_threshold is not None
        else float(fusion_block.get("reid_threshold", 0.51))
    )
    face_t = (
        float(args.fusion_face_threshold)
        if args.fusion_face_threshold is not None
        else float(fusion_block.get("face_threshold", 0.05))
    )

    ev_path = args.florence_evidence
    if ev_path is None:
        ev_path = Path(data.get("evidence_json", ""))
    if not ev_path.is_file():
        print("Missing Florence evidence JSON.", file=sys.stderr)
        return 1

    w_path = args.whisper_cache
    if w_path is None:
        cand = reid_path.parent / ".whisper_cache_large-v3.json"
        w_path = cand if cand.is_file() else root / "sample" / "eval_out" / ".whisper_cache_large-v3.json"
    if not w_path.is_file():
        print(f"Missing Whisper cache: {w_path}", file=sys.stderr)
        return 1

    wsegs = (json.loads(w_path.read_text(encoding="utf-8"))).get("segments") or []
    buckets = load_evidence_by_bucket(ev_path.resolve())

    by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in eval_rows:
        person = (row.get("person") or "").strip()
        if not person or not row_is_fused(row, reid_t, face_t):
            continue
        bi = row.get("bucket_index")
        if bi is None:
            continue
        binfo = buckets.get(int(bi))
        if not binfo:
            continue
        t0, t1 = binfo["segment_start_sec"], binfo["segment_end_sec"]
        segs = whisper_segments_in_window(wsegs, t0, t1)
        concat = " ".join(s["text"] for s in segs).strip()
        by_person[person].append(
            {
                "bucket_index": int(bi),
                "t_sample": float(row.get("t_sample", 0)),
                "segment_start_sec": t0,
                "segment_end_sec": t1,
                "reid_max": row.get("reid_max"),
                "face_max": row.get("face_max"),
                "florence_scene": binfo["scene"],
                "florence_visibility": binfo.get("visibility"),
                "whisper_segments": segs,
                "whisper_dialogue_concat": concat,
            }
        )

    for p in by_person:
        by_person[p].sort(key=lambda x: (x["segment_start_sec"], x["bucket_index"]))

    payload: dict[str, Any] = {
        "video": data.get("video"),
        "reid_json": str(reid_path),
        "evidence_json": str(ev_path.resolve()),
        "whisper_cache": str(w_path.resolve()),
        "note": "Fusion hit = possible appearance of that reference person in the window; "
        "whisper text is full audio in that window, not attributed to that speaker.",
        "fusion_reid_threshold": reid_t,
        "fusion_face_threshold": face_t,
        "people": dict(by_person),
    }

    out_path = args.out_json
    if out_path is None:
        out_path = reid_path.parent / "person_dialogue_florence_whisper.json"
    else:
        out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for pname, rows in sorted(by_person.items(), key=lambda x: x[0]):
        print(f"  {pname}: {len(rows)} windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
