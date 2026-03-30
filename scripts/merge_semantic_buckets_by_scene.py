#!/usr/bin/env python3
"""
Coarse scene segmentation: merge *adjacent* timeline buckets when Florence/SmolVLM
`scene` captions are textually similar → fewer, longer segments for a second pass
(face / higher-res sampling only at segment boundaries or centers).

No extra dependencies: difflib.SequenceMatcher on normalized text.

Typical flow:
  1) Sparse VLM pass (large --frame-step) → semantic_buckets.json
  2) This script → semantic_merged.json
  3) Re-sample video only at merged segment midpoints / ends (your job or a small driver).

Example:
  python scripts/annotate_video_semantic.py --device mps --video sample/x.mp4 \\
    --frame-step 360 --out-json sample/eval_out/semantic_coarse.json
  python scripts/merge_semantic_buckets_by_scene.py \\
    --in-json sample/eval_out/semantic_coarse.json \\
    --out-json sample/eval_out/semantic_merged.json --threshold 0.58
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_scene_merge import merge_adjacent_buckets_by_scene_caption


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Merge adjacent semantic buckets with similar `scene` captions"
    )
    ap.add_argument("--in-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.58,
        help="SequenceMatcher ratio vs segment anchor (0–1); higher = merge less",
    )
    ap.add_argument(
        "--max-compare-chars",
        type=int,
        default=400,
        help="Caption length used for similarity (0 = full string after normalize)",
    )
    ap.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Store first/last caption prefixes in output (0 = skip)",
    )
    args = ap.parse_args()

    src = args.in_json.resolve()
    if not src.is_file():
        print(f"Not found: {src}", file=sys.stderr)
        return 1

    payload = json.loads(src.read_text(encoding="utf-8"))
    buckets = payload.get("buckets") or []
    merged = merge_adjacent_buckets_by_scene_caption(
        buckets,
        threshold=args.threshold,
        max_compare_chars=args.max_compare_chars,
        preview_chars=args.preview_chars,
    )

    out_path = args.out_json
    if out_path is None:
        out_path = src.with_name(src.stem + "_merged.json")
    else:
        out_path = out_path.resolve()

    out_payload = {
        "source_json": str(src),
        "similarity_threshold": args.threshold,
        "max_compare_chars": args.max_compare_chars,
        "n_source_buckets": len(buckets),
        "n_merged_segments": len(merged),
        "video": payload.get("video"),
        "frame_step": payload.get("frame_step"),
        "sample_fps": payload.get("sample_fps"),
        "duration_sec": payload.get("duration_sec"),
        "backend": payload.get("backend"),
        "merged_segments": merged,
        "suggested_resample_times_sec": [s["t_center"] for s in merged],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Merged {len(buckets)} buckets → {len(merged)} segments "
        f"(threshold={args.threshold}). Wrote {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
