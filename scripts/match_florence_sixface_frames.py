#!/usr/bin/env python3
"""
Match each reference PNG against frames at Florence buckets where count_estimate==6
(panel-wide shots). Prints per-person hit rate and per-frame max similarity.

Example:
  python scripts/match_florence_sixface_frames.py \\
    --florence-json sample/eval_out/florence_full_20min_evidence.json \\
    --video sample/videoplayback.1774778233497.publer.com.mp4 \\
    --out-json sample/eval_out/sixface_13_match.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

import config
from processor import (
    cosine_similarity,
    detect_faces_in_frame,
    extract_target_embeddings,
    load_face_model,
)
from ref_paths import load_image_map_pairs, resolve_face_ref, resolve_refs_bundle
from video_sample import _video_timing, get_frame_at_time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--florence-json",
        type=Path,
        default=ROOT / "sample/eval_out/florence_full_20min_evidence.json",
    )
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument(
        "--image-map",
        type=Path,
        default=ROOT / "sample/image_to_person.json",
    )
    ap.add_argument("--data-dir", type=Path, default=ROOT / "sample")
    ap.add_argument(
        "--ref-bundle-dir",
        type=Path,
        default=ROOT / "sample" / "fullbodyface",
        help="If directory exists, face refs are read from bundle ({key}.png)",
    )
    ap.add_argument(
        "--face-ref-dir",
        type=Path,
        default=ROOT / "sample" / "faceonly",
        help="Used when ref-bundle-dir does not exist",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--pack", default="buffalo_s")
    ap.add_argument("--det-thresh", type=float, default=0.2)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument(
        "--sim-threshold",
        type=float,
        default=None,
        help="Match if max sim >= this (default: config.FACE_SIM_THRESHOLD)",
    )
    ap.add_argument(
        "--allow-coreml",
        action="store_true",
        help="On macOS, allow CoreML (default: CPU for stability)",
    )
    args = ap.parse_args()

    thresh = (
        float(args.sim_threshold)
        if args.sim_threshold is not None
        else float(config.FACE_SIM_THRESHOLD)
    )

    fl = json.loads(Path(args.florence_json).read_text(encoding="utf-8"))
    video = args.video
    if video is None:
        video = Path(fl["video"])
    video = video.resolve()
    if not video.is_file():
        print("Video not found:", video, file=sys.stderr)
        return 1

    pairs = load_image_map_pairs(Path(args.image_map))
    data_dir = args.data_dir.resolve()
    bundle_dir = args.ref_bundle_dir.resolve()
    use_bundle = bundle_dir.is_dir()
    face_ref_dir = args.face_ref_dir.resolve()
    if not use_bundle and not face_ref_dir.is_dir():
        face_ref_dir = data_dir

    six_buckets = []
    for b in fl.get("buckets", []):
        sem = b.get("semantic") or {}
        if sem.get("count_estimate") == 6:
            six_buckets.append(
                {
                    "index": b.get("index"),
                    "t_sample": float(b["t_sample"]),
                    "scene_index": b.get("scene_index"),
                }
            )
    six_buckets.sort(key=lambda x: x["t_sample"])
    if not six_buckets:
        print("No buckets with count_estimate==6 in", args.florence_json, file=sys.stderr)
        return 1

    import sys as _sys

    force_cpu = _sys.platform == "darwin" and not args.allow_coreml
    app = load_face_model(
        face_model_pack=args.pack,
        det_thresh=args.det_thresh,
        det_size=(args.det_size, args.det_size),
        force_cpu=force_cpu,
    )

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print("Cannot open video", video, file=sys.stderr)
        return 1
    fps, _, _ = _video_timing(cap)

    # person -> single embedding list (one ref image each)
    emb_by_person: dict[str, list[np.ndarray]] = {}
    for img_name, person in pairs:
        if use_bundle:
            p, _ = resolve_refs_bundle(img_name, person, bundle_dir=bundle_dir, data_dir=data_dir)
        else:
            p = resolve_face_ref(img_name, data_dir=data_dir, face_ref_dir=face_ref_dir)
        if not p.is_file():
            print("Missing ref:", p, file=sys.stderr)
            continue
        embs = extract_target_embeddings(app, [p])
        if embs:
            emb_by_person[person] = embs

    people = sorted(emb_by_person.keys())
    if not people:
        print("No reference embeddings", file=sys.stderr)
        cap.release()
        return 1

    per_frame_rows = []
    for fb in six_buckets:
        t = fb["t_sample"]
        frame = get_frame_at_time(cap, t, fps)
        if frame is None:
            row = {"t_sample": t, "n_faces": 0, "error": "no_frame"}
            for person in people:
                row[person] = {"max_sim": 0.0, "hit": False}
            per_frame_rows.append(row)
            continue
        faces = detect_faces_in_frame(app, frame)
        row = {
            "t_sample": round(t, 4),
            "bucket_index": fb["index"],
            "n_faces": len(faces),
        }
        for person in people:
            te = emb_by_person[person][0]
            if not faces:
                mx = 0.0
            else:
                mx = max(cosine_similarity(f["embedding"], te) for f in faces)
            row[person] = {
                "max_sim": round(mx, 4),
                "hit": mx >= thresh,
            }
        per_frame_rows.append(row)

    cap.release()

    summary = []
    for person in people:
        hits = sum(1 for r in per_frame_rows if r.get(person, {}).get("hit"))
        sims = [r[person]["max_sim"] for r in per_frame_rows if person in r]
        summary.append(
            {
                "person": person,
                "hits_at_threshold": hits,
                "n_frames": len(per_frame_rows),
                "hit_rate": round(hits / len(per_frame_rows), 4),
                "max_sim_over_all_frames": round(max(sims), 4) if sims else 0.0,
                "mean_max_sim": round(sum(sims) / len(sims), 4) if sims else 0.0,
            }
        )

    out_payload = {
        "video": str(video),
        "florence_json": str(Path(args.florence_json).resolve()),
        "n_sixface_frames": len(per_frame_rows),
        "face_model": args.pack,
        "det_thresh": args.det_thresh,
        "det_size": args.det_size,
        "sim_threshold": thresh,
        "per_person_summary": summary,
        "per_frame": per_frame_rows,
    }

    out = args.out_json or (
        ROOT / "sample/eval_out/sixface_13_match.json"
    )
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Six-face frames: {len(per_frame_rows)} | model {args.pack} "
        f"det={args.det_thresh} size={args.det_size} sim>={thresh}\n"
    )
    for s in summary:
        print(
            f"  {s['person']:<12} hits {s['hits_at_threshold']}/{s['n_frames']} "
            f"rate={s['hit_rate']:<6} max_sim={s['max_sim_over_all_frames']:<6} "
            f"mean_max={s['mean_max_sim']}"
        )
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
