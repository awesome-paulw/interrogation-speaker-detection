#!/usr/bin/env python3
"""
Two-stage semantic annotation: cheap shot boundaries (OpenCV histograms), then
Florence/SmolVLM only on a few samples *per detected segment*.

Compared to uniform --frame-step over the whole file, you avoid burning VLM
calls on long static shots (same scene → few samples total).

Each *detected* segment gets samples spread inside [start,end], so short shots are
not skipped the way they can be when a single grid midpoint never lands in them.
(OpenCV can still miss a real cut or false-split; tune --scene-correl-cut / stride.)

Depends: opencv + numpy + requirements-semantic.txt (no InsightFace).

Example:
  python scripts/annotate_video_semantic_by_scene.py --device mps \\
    --video sample/videoplayback.1774778233497.publer.com.mp4 \\
    --samples-per-scene 2 --out-json sample/eval_out/semantic_by_scene.json

Tune shot detector (if too many/few cuts):
  --scene-stride 24 --scene-correl-cut 0.5 --min-scene-sec 3

Apple Silicon: use --device mps. For speed: --fast (caption-only, beam=1) and lower
--scene-correl-cut to merge more shots; add --samples-per-scene only where needed.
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

from video_sample import get_frame_at_time, _video_timing
from scene_cuts_cv import SceneDetectConfig, detect_shot_segments_video, sample_times_in_segment
from semantic_vlm import build_semantic_backend


def bgr_to_pil_rgb(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="OpenCV scene cuts, then VLM samples per scene (efficient Florence path)"
    )
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "sample" / "eval_out" / "semantic_by_scene.json",
    )
    ap.add_argument(
        "--scenes-json",
        type=Path,
        default=None,
        help="Skip CV detection; use merged_segments or segments from a prior JSON",
    )
    ap.add_argument(
        "--samples-per-scene",
        type=int,
        default=2,
        help="How many Florence runs per segment (spread inside [start,end])",
    )
    ap.add_argument("--max-scenes", type=int, default=0, help="0 = all scenes")
    ap.add_argument("--max-vlm-calls", type=int, default=0, help="0 = no limit (debug cap)")
    ap.add_argument(
        "--scenes-only",
        action="store_true",
        help="Only run OpenCV scene detection and write JSON (no VLM; tune thresholds quickly)",
    )

    ap.add_argument("--scene-stride", type=int, default=12)
    ap.add_argument(
        "--scene-correl-cut",
        type=float,
        default=0.55,
        help="HSV histogram correlation below this → new segment (lower = fewer cuts)",
    )
    ap.add_argument("--min-scene-sec", type=float, default=2.0)
    ap.add_argument("--scene-max-side", type=int, default=320)

    ap.add_argument(
        "--backend",
        choices=("florence2", "smolvlm"),
        default="florence2",
    )
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--florence-num-beams", type=int, default=3)
    ap.add_argument("--florence-no-od", action="store_true")
    ap.add_argument("--florence-dense", action="store_true")
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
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

    cap0 = cv2.VideoCapture(str(video))
    if not cap0.isOpened():
        print(f"Cannot open video: {video}", file=sys.stderr)
        return 1
    fps, _, duration = _video_timing(cap0)
    cap0.release()

    if args.scenes_json:
        payload_prev = json.loads(Path(args.scenes_json).read_text(encoding="utf-8"))
        segs = payload_prev.get("merged_segments")
        if segs is None:
            segs = payload_prev.get("segments")
        if not segs:
            print("No merged_segments/segments in --scenes-json", file=sys.stderr)
            return 1
        scenes = []
        for s in segs:
            t0 = float(s["start"])
            t1 = float(s["end"])
            scenes.append(
                {
                    "start_sec": t0,
                    "end_sec": t1,
                    "duration_sec": float(s.get("duration_sec", t1 - t0)),
                    "start_frame": int(s.get("start_frame", round(t0 * fps))),
                    "end_frame": int(s.get("end_frame", round(t1 * fps))),
                }
            )
        scene_meta = {"source": "file", "path": str(args.scenes_json)}
    else:
        cfg = SceneDetectConfig(
            stride_frames=args.scene_stride,
            correl_cut_below=args.scene_correl_cut,
            min_scene_sec=args.min_scene_sec,
            max_side=args.scene_max_side,
        )
        scenes, scene_meta = detect_shot_segments_video(str(video), cfg)
        scene_meta["source"] = "opencv_histogram"

    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]

    if args.scenes_only:
        out_payload = {
            "video": str(video),
            "duration_sec": duration,
            "pipeline": "scene_cv_only",
            "samples_per_scene": args.samples_per_scene,
            "n_scenes": len(scenes),
            "scene_detection": scene_meta,
            "scenes": scenes,
            "buckets": [],
        }
        out = args.out_json.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out} ({len(scenes)} scenes, no VLM)")
        return 0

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
    vlm_calls = 0
    global_idx = 0

    for si, sc in enumerate(scenes):
        t0 = float(sc["start_sec"])
        t1 = float(sc["end_sec"])
        times = sample_times_in_segment(t0, t1, args.samples_per_scene)
        for j, t_mid in enumerate(times):
            if args.max_vlm_calls > 0 and vlm_calls >= args.max_vlm_calls:
                break
            frame = get_frame_at_time(cap, t_mid, fps)
            if frame is None:
                rows.append(
                    {
                        "index": global_idx,
                        "scene_index": si,
                        "sample_in_scene": j,
                        "segment_start_sec": t0,
                        "segment_end_sec": t1,
                        "t_sample": t_mid,
                        "error": "frame_decode_failed",
                    }
                )
            else:
                pil = bgr_to_pil_rgb(frame)
                print(
                    f"[scene {si+1}/{len(scenes)} sample {j+1}/{len(times)}] "
                    f"t≈{t_mid:.1f}s …",
                    flush=True,
                )
                desc = vlm.describe_pil(pil)
                vlm_calls += 1
                rows.append(
                    {
                        "index": global_idx,
                        "scene_index": si,
                        "sample_in_scene": j,
                        "segment_start_sec": t0,
                        "segment_end_sec": t1,
                        "t_sample": t_mid,
                        "semantic": desc,
                    }
                )
            global_idx += 1
        if args.max_vlm_calls > 0 and vlm_calls >= args.max_vlm_calls:
            break

    cap.release()

    out_payload = {
        "video": str(video),
        "duration_sec": duration,
        "pipeline": "scene_cv_then_vlm",
        "backend": args.backend,
        "model": args.model
        or (
            "microsoft/Florence-2-base"
            if args.backend == "florence2"
            else "HuggingFaceTB/SmolVLM-Instruct"
        ),
        "samples_per_scene": args.samples_per_scene,
        "n_scenes": len(scenes),
        "n_vlm_calls": vlm_calls,
        "scene_detection": scene_meta,
        "scenes": scenes,
        "buckets": rows,
    }

    out = args.out_json.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({vlm_calls} VLM calls for {len(scenes)} scenes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
