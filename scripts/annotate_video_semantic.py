#!/usr/bin/env python3
"""
Run local small VLM on sampled video frames; write JSON timeline (Florence / SmolVLM).

Does not import InsightFace — only needs OpenCV + semantic deps:
  pip install -r requirements-semantic.txt

Florence-2 does not use free-form prompts: only fixed task tokens such as
<MORE_DETAILED_CAPTION>, <OD>, <DENSE_REGION_CAPTION>. This script uses caption + OD by default
(do_sample=False, num_beams=3, processor.post_process_generation) for repeatable outputs.

Example:
  python scripts/annotate_video_semantic.py --video sample/videoplayback.mp4 \\
    --backend florence2 --frame-step 1440 --out-json sample/eval_out/semantic_buckets.json
  python scripts/annotate_video_semantic.py --video sample/x.mp4 --backend smolvlm --max-buckets 3

Coarse scene merge (fewer segments after a sparse pass):
  python scripts/merge_semantic_buckets_by_scene.py --in-json sample/eval_out/semantic_buckets.json

Efficient path — OpenCV shot boundaries, then VLM only per scene:
  python scripts/annotate_video_semantic_by_scene.py --device mps --video sample/x.mp4 \\
    --samples-per-scene 2 --out-json sample/eval_out/semantic_by_scene.json

Uniform grid can miss short shots between midpoints; either use the by_scene script above or:
  python scripts/annotate_video_semantic.py --frame-step 1440 --hybrid-scene-cuts \\
    --video sample/x.mp4 --out-json sample/eval_out/semantic_hybrid.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from PIL import Image

import config
from video_sample import get_frame_at_time, iter_fixed_sample_windows, _video_timing
from scene_cuts_cv import (
    SceneDetectConfig,
    detect_shot_segments_video,
    merge_nearby_times,
    window_for_sample_time,
)
from semantic_vlm import build_semantic_backend

_NEAR_CUT_LABEL_SEC = 0.2


def bgr_to_pil_rgb(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def main() -> int:
    ap = argparse.ArgumentParser(description="Semantic labels per time bucket (local SmolVLM)")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--sample-fps", type=float, default=None)
    ap.add_argument("--frame-step", type=int, default=None)
    ap.add_argument("--out-json", type=Path, default=ROOT / "sample" / "eval_out" / "semantic_buckets.json")
    ap.add_argument("--max-buckets", type=int, default=0, help="0 = all buckets (slow)")
    ap.add_argument(
        "--backend",
        choices=("florence2", "smolvlm"),
        default="florence2",
        help="florence2: fast caption (default); smolvlm: JSON people list (heavier)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Override HF model id (default per backend)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument(
        "--florence-num-beams",
        type=int,
        default=3,
        help="Florence-2 only: beam width (3 recommended; use 1 if your stack errors on beam search)",
    )
    ap.add_argument(
        "--florence-no-od",
        action="store_true",
        help="Florence-2 only: skip <OD> (faster; no people[] from boxes)",
    )
    ap.add_argument(
        "--florence-dense",
        action="store_true",
        help="Florence-2 only: also run <DENSE_REGION_CAPTION> (slower)",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Override device (also: env SEMANTIC_VLM_DEVICE=cpu)",
    )
    ap.add_argument(
        "--hybrid-scene-cuts",
        action="store_true",
        help="Also sample at OpenCV shot starts (cheap); union with grid midpoints, deduped",
    )
    ap.add_argument(
        "--hybrid-min-gap-sec",
        type=float,
        default=0.35,
        help="Min time between samples after merging grid + shot starts",
    )
    ap.add_argument("--scene-stride", type=int, default=12)
    ap.add_argument("--scene-correl-cut", type=float, default=0.55)
    ap.add_argument("--min-scene-sec", type=float, default=2.0)
    ap.add_argument("--scene-max-side", type=int, default=320)
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Florence throughput: --florence-no-od, --florence-num-beams 1, max-new-tokens capped at 256",
    )
    args = ap.parse_args()

    if args.fast and args.backend == "florence2":
        args.florence_no_od = True
        args.florence_num_beams = 1
        args.max_new_tokens = min(int(args.max_new_tokens), 256)

    if args.device != "auto":
        import os

        os.environ["SEMANTIC_VLM_DEVICE"] = args.device

    video = args.video.resolve()
    if not video.is_file():
        print(f"Video not found: {video}", file=sys.stderr)
        return 1

    if args.sample_fps is not None and args.frame_step is not None:
        print("Use only one of --sample-fps or --frame-step", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Cannot open video: {video}", file=sys.stderr)
        return 1

    fps, _, duration = _video_timing(cap)
    sf = args.sample_fps
    st = args.frame_step
    if sf is None and st is None:
        sf = float(getattr(config, "VIDEO_SAMPLE_FPS", 1.0) or 1.0)

    buckets = list(iter_fixed_sample_windows(cap, sample_fps=sf, frame_step=st))
    cap.release()

    if args.max_buckets > 0:
        buckets = buckets[: args.max_buckets]

    midpoints = [(t0 + t1) / 2.0 for t0, t1 in buckets]
    hybrid_meta: dict | None = None
    scene_start_times: list[float] = []

    if args.hybrid_scene_cuts:
        cv_cfg = SceneDetectConfig(
            stride_frames=args.scene_stride,
            correl_cut_below=args.scene_correl_cut,
            min_scene_sec=args.min_scene_sec,
            max_side=args.scene_max_side,
        )
        scenes, det_meta = detect_shot_segments_video(str(video), cv_cfg)
        scene_start_times = [float(s["start_sec"]) for s in scenes]
        all_times = merge_nearby_times(
            midpoints + scene_start_times,
            args.hybrid_min_gap_sec,
        )
        hybrid_meta = {
            "min_gap_sec": args.hybrid_min_gap_sec,
            "scene_detection": det_meta,
            "scene_start_times_sec": scene_start_times,
            "n_grid_midpoints": len(midpoints),
            "n_times_after_merge": len(all_times),
        }
    else:
        all_times = midpoints

    vlm = build_semantic_backend(
        args.backend,
        model_id=args.model,
        max_new_tokens=args.max_new_tokens,
        florence_num_beams=args.florence_num_beams,
        florence_od=not args.florence_no_od,
        florence_dense_region=args.florence_dense,
    )

    cap = cv2.VideoCapture(str(video))
    rows = []
    n_samples = len(all_times)
    for i, t_mid in enumerate(all_times):
        t0, t1 = window_for_sample_time(t_mid, buckets, duration)
        near_cut = False
        if scene_start_times:
            near_cut = any(
                abs(t_mid - c) <= _NEAR_CUT_LABEL_SEC for c in scene_start_times
            )
        frame = get_frame_at_time(cap, t_mid, fps)
        if frame is None:
            rows.append(
                {
                    "index": i,
                    "start": t0,
                    "end": t1,
                    "t_sample": t_mid,
                    "near_detected_scene_cut": near_cut,
                    "error": "frame_decode_failed",
                }
            )
            continue
        pil = bgr_to_pil_rgb(frame)
        print(f"[{i+1}/{n_samples}] t≈{t_mid:.1f}s …", flush=True)
        desc = vlm.describe_pil(pil)
        row = {
            "index": i,
            "start": t0,
            "end": t1,
            "t_sample": t_mid,
            "semantic": desc,
        }
        if hybrid_meta is not None:
            row["near_detected_scene_cut"] = near_cut
        rows.append(row)
    cap.release()

    payload = {
        "video": str(video),
        "sample_fps": sf,
        "frame_step": st,
        "n_buckets": len(rows),
        "duration_sec": duration,
        "backend": args.backend,
        "model": args.model
        or (
            "microsoft/Florence-2-base"
            if args.backend == "florence2"
            else "HuggingFaceTB/SmolVLM-Instruct"
        ),
        "buckets": rows,
    }
    if hybrid_meta is not None:
        payload["hybrid_scene_cuts"] = hybrid_meta
    out = args.out_json.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
