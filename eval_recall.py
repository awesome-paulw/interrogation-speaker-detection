#!/usr/bin/env python3
"""
Per-target recall-style metrics: run Whisper once (cached), then one pass per face image.

Recall here = fraction of ASR segments where the target face matched at the segment midpoint
(target_found), and speaking rate among those segments. Without ground-truth labels this is a
diagnostic, not a true recall against a labeled corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config
from processor import (
    extract_target_embeddings,
    load_face_model,
    process_video,
    transcribe_audio,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def _find_media(data_dir: Path) -> tuple[Path, list[Path]]:
    videos = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    images = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not videos:
        raise SystemExit(f"No video found in {data_dir} (expected one of {VIDEO_SUFFIXES})")
    if len(videos) > 1:
        print(f"Warning: multiple videos, using {videos[0].name}")
    if not images:
        raise SystemExit(f"No face images in {data_dir}")
    return videos[0], images


def whisper_result_to_jsonable(result: dict) -> dict:
    segs = []
    for s in result.get("segments", []):
        segs.append(
            {
                "start": float(s["start"]),
                "end": float(s["end"]),
                "text": s.get("text", "") or "",
            }
        )
    return {"language": result.get("language"), "segments": segs}


def whisper_result_from_jsonable(data: dict) -> dict:
    return {"language": data.get("language"), "segments": list(data.get("segments", []))}


def summarize_segments(rows: list[dict], whisper_segments: int) -> dict:
    found = [r for r in rows if r.get("target_found")]
    speaking = [r for r in found if r.get("speaking")]
    sims = [r["similarity"] for r in found if r.get("similarity")]
    return {
        "segments_total": whisper_segments,
        "target_found_segments": len(found),
        "segment_hit_rate": (len(found) / whisper_segments) if whisper_segments else 0.0,
        "speaking_when_found": len(speaking),
        "speaking_rate_among_hits": (len(speaking) / len(found)) if found else 0.0,
        "mean_similarity_when_found": (sum(sims) / len(sims)) if sims else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-face recall-style eval with Whisper cache")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("sample"),
        help="Directory containing one video and face screenshots",
    )
    parser.add_argument("--video", type=Path, default=None, help="Override video path")
    parser.add_argument(
        "--whisper-model",
        default="large-v3",
        help="WhisperX model (default large-v3)",
    )
    parser.add_argument(
        "--video-timeline",
        choices=("whisper", "fixed"),
        default="whisper",
        help="whisper: one sample per ASR segment; fixed: uniform VIDEO_SAMPLE_FPS / --sample-fps",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=None,
        help="Used when --video-timeline fixed (default: config.VIDEO_SAMPLE_FPS)",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="Used when --video-timeline fixed; overrides --sample-fps",
    )
    parser.add_argument(
        "--refresh-whisper",
        action="store_true",
        help="Ignore cache and re-run Whisper",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write per-target JSON and summary (default: <data-dir>/eval_out)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        print(f"Error: not a directory: {data_dir}", file=sys.stderr)
        return 1

    if args.video:
        video = args.video.resolve()
        if not video.is_file():
            print(f"Error: video not found: {video}", file=sys.stderr)
            return 1
    else:
        video, _ = _find_media(data_dir)

    images = sorted(
        p
        for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        print(f"Error: no images in {data_dir}", file=sys.stderr)
        return 1

    out_dir = (args.output_dir or (data_dir / "eval_out")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = out_dir / f".whisper_cache_{args.whisper_model.replace('/', '_')}.json"

    config.WHISPER_MODEL = args.whisper_model

    whisper_result = None
    n_seg = 0
    if args.video_timeline == "whisper":
        if not args.refresh_whisper and cache_path.is_file():
            print(f"Loading Whisper cache: {cache_path}")
            whisper_result = whisper_result_from_jsonable(json.loads(cache_path.read_text(encoding="utf-8")))
        else:
            print(f"Running WhisperX ({args.whisper_model}) — will cache to {cache_path}")
            whisper_result = transcribe_audio(str(video), args.whisper_model)
            cache_path.write_text(
                json.dumps(whisper_result_to_jsonable(whisper_result), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        n_seg = len(whisper_result.get("segments", []))
        print(f"Whisper segments: {n_seg}\n")
    else:
        if args.sample_fps is not None and args.frame_step is not None:
            print("Error: use only one of --sample-fps and --frame-step", file=sys.stderr)
            return 1
        import cv2
        from processor import iter_fixed_sample_windows
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"Error: cannot open video {video}", file=sys.stderr)
            return 1
        sf = args.sample_fps
        st = args.frame_step
        if sf is None and st is None:
            sf = float(getattr(config, "VIDEO_SAMPLE_FPS", 1.0) or 1.0)
        n_seg = sum(1 for _ in iter_fixed_sample_windows(cap, sample_fps=sf, frame_step=st))
        cap.release()
        print(f"Fixed timeline samples: {n_seg} (sample_fps={sf}, frame_step={st})\n")

    print("Loading face model once for all targets...")
    face_app = load_face_model()

    summary_rows = []
    for img in images:
        print("=" * 60)
        print(f"Target: {img.name}")
        embeddings = extract_target_embeddings(face_app, [img])
        if not embeddings:
            print("  SKIP: no face embedding")
            summary_rows.append(
                {
                    "image": img.name,
                    "skipped": True,
                    "reason": "no_embedding",
                }
            )
            continue

        rows = process_video(
            str(video),
            embeddings,
            whisper_result,
            face_app=face_app,
            sample_fps=args.sample_fps if args.video_timeline == "fixed" and args.frame_step is None else None,
            frame_step=args.frame_step if args.video_timeline == "fixed" else None,
        )
        stats = summarize_segments(rows, n_seg)
        stats["image"] = img.name
        stats["skipped"] = False
        summary_rows.append(stats)

        per_path = out_dir / f"result_{img.stem}.json"
        per_path.write_text(
            json.dumps(
                {
                    "video": str(video),
                    "target_image": str(img),
                    "video_timeline": args.video_timeline,
                    "whisper_model": args.whisper_model if args.video_timeline == "whisper" else None,
                    "sample_fps": (
                        args.sample_fps
                        if args.video_timeline == "fixed" and args.frame_step is None
                        else None
                    ),
                    "frame_step": args.frame_step if args.video_timeline == "fixed" else None,
                    "effective_sample_fps": (
                        float(__import__("config").VIDEO_SAMPLE_FPS)
                        if args.video_timeline == "fixed"
                        and args.frame_step is None
                        and args.sample_fps is None
                        else None
                    ),
                    "metrics": stats,
                    "segments": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"  segment_hit_rate={stats['segment_hit_rate']:.3f} "
            f"({stats['target_found_segments']}/{stats['segments_total']}) "
            f"speaking|hit={stats['speaking_rate_among_hits']:.3f} "
            f"mean_sim={stats['mean_similarity_when_found']}"
        )
        print(f"  wrote {per_path}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
