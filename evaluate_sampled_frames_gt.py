#!/usr/bin/env python3
"""
Evaluate detections on the **actual sampled timeline** (each row = one time bucket).

Decoder uses one frame at **bucket midpoint** (start+end)/2 — same as process_video fixed sampling.

GT vs bucket (--mode):
  - **overlap**: person is GT-positive if *any* hand-labeled interval intersects [start,end].
    Stricter on the detector than the single sampled frame: the midpoint instant may fall
    outside all intervals while the bucket still overlaps an interval (e.g. early minute).
  - **midpoint** / **bucket_center**: GT-positive only if midpoint time falls inside *some*
    interval for that person. Aligns labels with the actual decoded frame; recall numbers
    are usually *higher* than overlap for the same preds (fewer positive buckets).

For every bucket [start, end]:
  - **gt_visible**: people marked visible under the chosen rule
  - **pred_found**: targets whose `target_found` is true in that bucket

Metrics:
  - **per_person**: same binary TP/FP/FN as evaluate_panel_gt (recall = among buckets where
    this person is GT-visible, how often that target's detector fires)
  - **multilabel_micro_recall**: sum over buckets of |gt ∩ pred| / sum over buckets of |gt|
    (only buckets where |gt| > 0)
  - **mean_bucket_recall**: mean per-bucket |gt ∩ pred| / |gt| for buckets with |gt| > 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_panel_gt as ep


def visible_people(
    intervals_by_person: dict[str, list[tuple[float, float]]],
    start: float,
    end: float,
    gt_fn,
) -> list[str]:
    out = []
    for name, ivs in sorted(intervals_by_person.items()):
        if not ivs:
            continue
        if gt_fn(ivs, start, end):
            out.append(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="GT labels per sampled bucket + recall on sampled frames"
    )
    ap.add_argument("--gt-md", type=Path, default=Path("sample/panel_ground_truth.md"))
    ap.add_argument(
        "--image-map",
        type=Path,
        default=None,
        help="filename -> person (default: sample/image_to_person.json if present)",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path("sample/eval_out"),
    )
    ap.add_argument(
        "--mode",
        choices=("midpoint", "overlap", "bucket_center"),
        default="overlap",
        help=(
            "overlap=interval∩bucket≠∅; midpoint|bucket_center=(start+end)/2 inside some interval "
            "(matches the single decoded frame)"
        ),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Default: <results-dir>/sampled_frames_gt_<mode>.json",
    )
    ap.add_argument(
        "--no-per-bucket",
        action="store_true",
        help="Omit per_bucket list (smaller JSON)",
    )
    args = ap.parse_args()

    if args.mode == "overlap":
        gt_fn = ep.gt_positive_overlap
    else:
        gt_fn = ep.gt_positive_midpoint  # midpoint and bucket_center

    map_path = args.image_map
    if map_path is None:
        d = Path("sample/image_to_person.json")
        map_path = d if d.is_file() else None
    if map_path is not None and Path(map_path).is_file():
        image_to_person = ep._load_image_to_person(Path(map_path).resolve())
    else:
        image_to_person = dict(ep.IMAGE_TO_PERSON)

    intervals_by_person = ep.parse_ground_truth_md(args.gt_md.resolve())
    res_dir = args.results_dir.resolve()

    # person -> ordered list of rows (same bucket order)
    pred_rows: dict[str, list[dict]] = {}
    stems_in_order: list[tuple[str, str]] = []  # (img_name, person)
    ref_segments: list[dict] | None = None

    for img_name, person in sorted(image_to_person.items(), key=lambda x: (x[1], x[0])):
        stem = Path(img_name).stem
        path = res_dir / f"result_{stem}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        segs = data.get("segments", [])
        pred_rows[person] = segs
        stems_in_order.append((img_name, person))
        if ref_segments is None:
            ref_segments = segs

    if not ref_segments:
        print("No result_*.json found in", res_dir, flush=True)
        return 1

    n = len(ref_segments)
    for person, rows in pred_rows.items():
        if len(rows) != n:
            print(
                f"Warning: {person} has {len(rows)} buckets, expected {n} — alignment broken",
                flush=True,
            )

    per_bucket: list[dict] = []
    sum_gt = 0
    sum_inter = 0
    bucket_recalls: list[float] = []

    for i in range(n):
        row0 = ref_segments[i]
        s, e = float(row0["start"]), float(row0["end"])
        gt_vis = visible_people(intervals_by_person, s, e, gt_fn)
        pred_vis = sorted(
            p for p, rows in pred_rows.items() if i < len(rows) and rows[i].get("target_found")
        )
        inter = sorted(set(gt_vis) & set(pred_vis))
        if gt_vis:
            r = len(inter) / len(gt_vis)
            bucket_recalls.append(r)
            sum_gt += len(gt_vis)
            sum_inter += len(inter)
        if not args.no_per_bucket:
            per_bucket.append(
                {
                    "index": i,
                    "start": s,
                    "end": e,
                    "gt_visible": gt_vis,
                    "pred_found": pred_vis,
                    "intersection": inter,
                    "bucket_recall": round(len(inter) / len(gt_vis), 4) if gt_vis else None,
                }
            )

    micro = (sum_inter / sum_gt) if sum_gt else 0.0
    mean_br = sum(bucket_recalls) / len(bucket_recalls) if bucket_recalls else 0.0

    per_person: list[dict] = []
    all_true: list[bool] = []
    all_pred: list[bool] = []

    for img_name, person in sorted(image_to_person.items(), key=lambda x: (x[1], x[0])):
        stem = Path(img_name).stem
        path = res_dir / f"result_{stem}.json"
        if not path.is_file():
            per_person.append({"image": img_name, "person": person, "error": "missing file"})
            continue
        rows = pred_rows.get(person, [])
        ivs = intervals_by_person.get(person, [])
        y_true = []
        y_pred = []
        for row in rows:
            ss = float(row["start"])
            ee = float(row["end"])
            y_true.append(gt_fn(ivs, ss, ee))
            y_pred.append(bool(row.get("target_found")))
        m = ep.binary_metrics(y_true, y_pred)
        per_person.append(
            {
                "image": img_name,
                "person": person,
                "n_sampled_buckets": len(rows),
                "n_gt_positive_buckets": sum(y_true),
                "gt_intervals_hand_labeled": len(ivs),
                **m,
            }
        )
        all_true.extend(y_true)
        all_pred.extend(y_pred)

    ok_pp = [p for p in per_person if "recall" in p]
    macro = {
        "n_targets": len(ok_pp),
        "precision": round(sum(p["precision"] for p in ok_pp) / max(1, len(ok_pp)), 4),
        "recall": round(sum(p["recall"] for p in ok_pp) / max(1, len(ok_pp)), 4),
        "f1": round(sum(p["f1"] for p in ok_pp) / max(1, len(ok_pp)), 4),
    }
    pooled = ep.binary_metrics(all_true, all_pred)

    report = {
        "description": (
            "per_person recall = among sampled buckets where THIS person is GT-visible, "
            "fraction where that person's detector is positive"
        ),
        "mode": args.mode,
        "n_sampled_buckets": n,
        "gt_md": str(args.gt_md),
        "image_map": str(Path(map_path).resolve()) if map_path else None,
        "results_dir": str(res_dir),
        "multilabel_micro_recall": round(micro, 4),
        "multilabel_mean_bucket_recall": round(mean_br, 4),
        "n_buckets_with_any_gt_face": len(bucket_recalls),
        "per_person_on_sampled_timeline": per_person,
        "macro_avg_per_person": macro,
        "pooled_all_target_bucket_pairs": pooled,
    }
    if not args.no_per_bucket:
        report["per_bucket"] = per_bucket

    out = args.out_json or (res_dir / f"sampled_frames_gt_{args.mode}.json")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
