#!/usr/bin/env python3
"""
Run fixed-timeline face match on sample/ panel video + six reference PNGs.

Default model: buffalo_s @ 640 + det_thresh=0.2 + CPU — all six refs register reliably
(buffalo_l+960 often misses refs on these crops).

Example:
  python scripts/run_sample_panel_video_eval.py
  python scripts/run_sample_panel_video_eval.py --frame-step 720
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from processor import extract_target_embeddings, load_face_model, process_video  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "sample")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "sample" / "eval_out_video_buffalo_s",
    )
    ap.add_argument("--frame-step", type=int, default=1440, help="~60s at 24fps")
    ap.add_argument("--pack", default="buffalo_s")
    ap.add_argument("--det-thresh", type=float, default=0.2)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument(
        "--allow-coreml",
        action="store_true",
        help="On macOS, do not force CPU (default: CPU-only for stable CI-style runs)",
    )
    args = ap.parse_args()

    data = args.data_dir.resolve()
    vids = sorted(
        p for p in data.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
    )
    if not vids:
        print("No video in", data, file=sys.stderr)
        return 1
    video = vids[0]
    images = sorted(p for p in data.glob("*.png"))
    if len(images) < 1:
        print("No PNG refs in", data, file=sys.stderr)
        return 1

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    force_cpu = sys.platform == "darwin" and not args.allow_coreml
    app = load_face_model(
        face_model_pack=args.pack,
        det_thresh=args.det_thresh,
        det_size=(args.det_size, args.det_size),
        force_cpu=force_cpu,
    )

    summary = []
    for img in images:
        print("=" * 60)
        print(img.name)
        emb = extract_target_embeddings(app, [img])
        if not emb:
            summary.append({"image": img.name, "skipped": True, "reason": "no_embedding"})
            print("  SKIP")
            continue
        rows = process_video(
            str(video),
            emb,
            whisper_result=None,
            face_app=app,
            frame_step=args.frame_step,
        )
        n = len(rows)
        found = [r for r in rows if r.get("target_found")]
        stats = {
            "segments_total": n,
            "target_found_segments": len(found),
            "segment_hit_rate": len(found) / n if n else 0.0,
            "speaking_when_found": sum(1 for r in found if r.get("speaking")),
            "speaking_rate_among_hits": (
                sum(1 for r in found if r.get("speaking")) / len(found) if found else 0.0
            ),
            "mean_similarity_when_found": (
                sum(r["similarity"] for r in found) / len(found) if found else None
            ),
            "image": img.name,
            "skipped": False,
        }
        summary.append(stats)
        (out / f"result_{img.stem}.json").write_text(
            json.dumps(
                {
                    "video": str(video),
                    "target_image": str(img),
                    "video_timeline": "fixed",
                    "frame_step": args.frame_step,
                    "face_model_pack": args.pack,
                    "metrics": stats,
                    "segments": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"  hit_rate={stats['segment_hit_rate']:.3f} "
            f"({stats['target_found_segments']}/{n})"
        )

    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nWrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
