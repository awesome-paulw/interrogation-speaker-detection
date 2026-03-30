#!/usr/bin/env python3
"""
Per Florence <OD> ROI: crop → InsightFace on crop → cosine vs refs (yes/no per crop per person).

Treats matching as "does this proposed box contain a face like ref X?" instead of full-frame search.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from processor import (  # noqa: E402
    cosine_similarity,
    detect_faces_in_frame,
    extract_target_embeddings,
    load_face_model,
)
from ref_paths import load_image_map_pairs, resolve_face_ref, resolve_refs_bundle  # noqa: E402
from video_sample import _video_timing, get_frame_at_time  # noqa: E402


def _od_person_or_face_label(lb: Any) -> bool:
    if lb is None:
        return False
    s = str(lb).lower().strip()
    if s in ("person", "man", "woman", "boy", "girl", "child", "baby", "adult", "human"):
        return True
    if "person" in s or "face" in s:
        return True
    return False


def _safe_filename_part(s: Any, max_len: int = 32) -> str:
    t = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(s).lower().strip())
    t = "_".join(x for x in t.split("_") if x)
    return (t[:max_len] or "x")


def _expand_xyxy(
    x1: float, y1: float, x2: float, y2: float,
    w: int, h: int, margin: float,
) -> tuple[int, int, int, int]:
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    mx = bw * margin
    my = bh * margin
    nx1 = int(max(0, x1 - mx))
    ny1 = int(max(0, y1 - my))
    nx2 = int(min(w, x2 + mx))
    ny2 = int(min(h, y2 + my))
    if nx2 <= nx1:
        nx2 = min(w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(h, ny1 + 1)
    return nx1, ny1, nx2, ny2


def main() -> int:
    ap = argparse.ArgumentParser(description="Match refs on Florence OD crops (ROI yes/no).")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--evidence-json", type=Path, required=True)
    ap.add_argument(
        "--image-map",
        type=Path,
        default=ROOT / "sample" / "image_to_person.json",
    )
    ap.add_argument("--data-dir", type=Path, default=ROOT / "sample")
    ap.add_argument(
        "--ref-bundle-dir",
        type=Path,
        default=ROOT / "sample" / "fullbodyface",
        help="If directory exists, face = {key}.png inside it (see ref_paths.resolve_refs_bundle)",
    )
    ap.add_argument(
        "--face-ref-dir",
        type=Path,
        default=ROOT / "sample" / "faceonly",
        help="Used when ref-bundle-dir does not exist",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "sample" / "eval_out" / "florence_od_crop_match.json")
    ap.add_argument(
        "--sim-threshold",
        type=float,
        default=None,
        help="Default: config.FACE_SIM_THRESHOLD",
    )
    ap.add_argument("--pack", default="buffalo_s")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.2)
    ap.add_argument("--margin", type=float, default=0.12, help="Expand bbox by this fraction of w/h")
    ap.add_argument("--only-six-face", action="store_true", help="Only buckets with count_estimate==6")
    ap.add_argument(
        "--allow-coreml",
        action="store_true",
        help="On macOS, allow CoreML (default: CPU for stability)",
    )
    ap.add_argument(
        "--save-crops-dir",
        type=Path,
        default=None,
        help="If set, save each expanded OD crop as PNG (BGR) for visual inspection",
    )
    args = ap.parse_args()

    thresh = (
        float(args.sim_threshold)
        if args.sim_threshold is not None
        else float(config.FACE_SIM_THRESHOLD)
    )

    with open(args.evidence_json, encoding="utf-8") as f:
        data = json.load(f)

    video = args.video
    if video is None:
        video = Path(data.get("video") or "")
    video = video.resolve()
    if not video.is_file():
        print("Video not found:", video, file=sys.stderr)
        return 1

    buckets = data.get("buckets") or []

    force_cpu = sys.platform == "darwin" and not args.allow_coreml
    app = load_face_model(
        face_model_pack=args.pack,
        det_thresh=args.det_thresh,
        det_size=(args.det_size, args.det_size),
        force_cpu=force_cpu,
    )

    pairs = load_image_map_pairs(Path(args.image_map))
    data_dir = args.data_dir.resolve()
    bundle_dir = args.ref_bundle_dir.resolve()
    use_bundle = bundle_dir.is_dir()
    face_ref_dir = args.face_ref_dir.resolve()
    if not use_bundle and not face_ref_dir.is_dir():
        face_ref_dir = data_dir
    emb_by_person: dict[str, list] = {}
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
        return 1

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print("Cannot open video", video, file=sys.stderr)
        return 1
    fps, _, _ = _video_timing(cap)

    results: list[dict[str, Any]] = []
    save_dir = args.save_crops_dir
    if save_dir is not None:
        save_dir = save_dir.resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
    crop_save_idx = 0

    for b in buckets:
        sem = b.get("semantic") or {}
        if args.only_six_face and sem.get("count_estimate") != 6:
            continue
        fl = sem.get("florence") or {}
        ce = sem.get("count_estimate")
        od = fl.get("object_detection") or {}
        od_block = od.get("<OD>")
        if not isinstance(od_block, dict):
            continue
        bboxes = od_block.get("bboxes") or []
        labels = od_block.get("labels") or []
        if not bboxes:
            continue

        t = float(b.get("t_sample", 0))
        frame = get_frame_at_time(cap, t, fps)
        if frame is None:
            continue
        h, w = frame.shape[:2]

        crops_meta: list[dict[str, Any]] = []
        for i, bbox in enumerate(bboxes):
            if i >= len(labels):
                break
            lb = labels[i]
            if not _od_person_or_face_label(lb):
                continue
            if not (isinstance(bbox, (list, tuple)) and len(bbox) >= 4):
                continue
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            nx1, ny1, nx2, ny2 = _expand_xyxy(x1, y1, x2, y2, w, h, args.margin)
            crop = frame[ny1:ny2, nx1:nx2]
            if crop.size == 0:
                continue

            faces = detect_faces_in_frame(app, crop)
            if save_dir is not None:
                crop_save_idx += 1
                lab_part = _safe_filename_part(lb)
                fn = (
                    f"{crop_save_idx:04d}_t{t:.3f}_bidx{b.get('index', -1)}_"
                    f"od{i:02d}_nf{len(faces)}_{lab_part}.png"
                )
                out_png = save_dir / fn
                if not cv2.imwrite(str(out_png), crop):
                    print("Failed to write", out_png, file=sys.stderr)
            per_target: list[dict[str, Any]] = []
            for person in people:
                te = emb_by_person[person][0]
                best = 0.0
                for f in faces:
                    best = max(best, float(cosine_similarity(f["embedding"], te)))
                per_target.append({
                    "target": person,
                    "max_sim": round(best, 4),
                    "hit": bool(best >= thresh),
                })
            crops_meta.append({
                "od_index": i,
                "label": lb,
                "bbox_xyxy": [x1, y1, x2, y2],
                "crop_xyxy": [nx1, ny1, nx2, ny2],
                "n_faces_in_crop": len(faces),
                "per_target": per_target,
            })

        results.append({
            "t_sample": t,
            "bucket_index": b.get("index"),
            "count_estimate": ce,
            "n_person_face_boxes": len(crops_meta),
            "crops": crops_meta,
        })

    cap.release()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "video": str(video),
        "evidence_json": str(args.evidence_json.resolve()),
        "sim_threshold": thresh,
        "face_model": args.pack,
        "det_size": args.det_size,
        "det_thresh": args.det_thresh,
        "margin": args.margin,
        "only_six_face": args.only_six_face,
        "buckets": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)

    hit_counts = {n: 0 for n in people}
    total_crops = 0
    crops_with_face = 0
    for r in results:
        for c in r.get("crops") or []:
            total_crops += 1
            if c.get("n_faces_in_crop", 0) > 0:
                crops_with_face += 1
            for pt in c.get("per_target") or []:
                if pt.get("hit"):
                    hit_counts[pt["target"]] = hit_counts.get(pt["target"], 0) + 1

    print(f"Wrote {args.out}")
    if save_dir is not None:
        print(f"Saved {crop_save_idx} crop PNGs under {save_dir}")
    print(f"Buckets: {len(results)}, person/face OD crops: {total_crops}, crops with ≥1 face: {crops_with_face}")
    print("Hit counts (per crop × person, can overlap):", hit_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
