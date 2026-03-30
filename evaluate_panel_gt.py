#!/usr/bin/env python3
"""
Evaluate sample-level target_found vs hand-labeled panel visibility windows.

Whisper segments or fixed-FPS buckets both use rows with start/end (seconds).

Label rule (default --mode midpoint): GT-positive if (start+end)/2 falls
inside any annotated interval for that person.

Also reports overlap mode: GT-positive if [start,end] intersects any interval (length > 0).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# 真值：文件名 -> 人物（与 panel_ground_truth.md 中 ### 标题名一致）
IMAGE_TO_PERSON = {
    "9f0d174159c8e510914ab4996f1fd260.png": "Steve",
    "606c3085101e043d7b8e339430aa46af.png": "Barry",
    "bd2d0c650fd58143fc6c4681071e5fed.png": "Evan",
    "e60f637c434d479e7a1d5db6b41da16d.png": "Evan",
    "e4f6a609bb4351085fde18a95a7d16a3.png": "Mike",
    "f120b159edc5b4f1b902226c35175cad.png": "Michelle",
    "184f2f947272c349f7c562fd6ba2d41b.png": "Cheryl",
}


def _parse_time_to_sec(mm: str, ss: str) -> int:
    return int(mm) * 60 + int(ss)


def parse_ground_truth_md(path: Path) -> dict[str, list[tuple[float, float]]]:
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"\n(?=###\s*\d+\))", text.strip())
    out: dict[str, list[tuple[float, float]]] = {}
    time_re = re.compile(
        r"\*\*(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})\*\*"
        r"|(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})"
    )

    for block in sections:
        if not block.strip().startswith("###"):
            continue
        first_line = block.split("\n", 1)[0]
        name = _person_from_header(first_line)
        if not name:
            continue
        intervals: list[tuple[float, float]] = []
        for m in time_re.finditer(block):
            if m.group(1):
                a = _parse_time_to_sec(m.group(1), m.group(2))
                b = _parse_time_to_sec(m.group(3), m.group(4))
            else:
                a = _parse_time_to_sec(m.group(5), m.group(6))
                b = _parse_time_to_sec(m.group(7), m.group(8))
            intervals.append((float(a), float(b)))
        out[name] = intervals
    return out


def _person_from_header(line: str) -> str | None:
    m = re.match(r"###\s*\d+\)\s*(.+)", line.strip())
    if not m:
        return None
    head = m.group(1).strip()
    if "(" in head:
        return head.split("(", 1)[0].strip()
    if " - " in head:
        return head.split(" - ", 1)[0].strip()
    return head


def gt_positive_midpoint(
    intervals: list[tuple[float, float]], start: float, end: float
) -> bool:
    mid = (start + end) / 2.0
    for a, b in intervals:
        if a <= mid <= b:
            return True
    return False


def gt_positive_overlap(
    intervals: list[tuple[float, float]], start: float, end: float
) -> bool:
    for a, b in intervals:
        lo = max(start, a)
        hi = min(end, b)
        if hi > lo:
            return True
    return False


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        if t and p:
            tp += 1
        elif not t and p:
            fp += 1
        elif t and not p:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / max(len(y_true), 1), 4),
    }


def _load_image_to_person(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if isinstance(v, str) and k.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-md", type=Path, default=Path("sample/panel_ground_truth.md"))
    ap.add_argument(
        "--image-map",
        type=Path,
        default=None,
        help="JSON map filename -> person (default: sample/image_to_person.json if present)",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path("sample/eval_out"),
        help="Directory with result_<stem>.json from eval_recall / main",
    )
    ap.add_argument(
        "--mode",
        choices=("midpoint", "overlap", "bucket_center"),
        default="midpoint",
        help="midpoint/overlap: (start+end)/2 or segment∩GT; bucket_center: same as midpoint for [t0,t1] buckets",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "overlap":
        gt_fn = gt_positive_overlap
    else:
        gt_fn = gt_positive_midpoint

    map_path = args.image_map
    if map_path is None:
        default_map = Path("sample/image_to_person.json")
        map_path = default_map if default_map.is_file() else None
    if map_path is not None and Path(map_path).is_file():
        image_to_person = _load_image_to_person(Path(map_path).resolve())
    else:
        image_to_person = dict(IMAGE_TO_PERSON)

    intervals_by_person = parse_ground_truth_md(args.gt_md.resolve())

    per_image: list[dict] = []
    all_true: list[bool] = []
    all_pred: list[bool] = []

    for img_name, person in sorted(image_to_person.items(), key=lambda x: (x[1], x[0])):
        stem = Path(img_name).stem
        res_path = args.results_dir / f"result_{stem}.json"
        if not res_path.is_file():
            per_image.append(
                {
                    "image": img_name,
                    "person": person,
                    "error": f"missing {res_path}",
                }
            )
            continue
        data = json.loads(res_path.read_text(encoding="utf-8"))
        segs = data.get("segments", [])
        ivs = intervals_by_person.get(person, [])
        y_true = []
        y_pred = []
        for row in segs:
            s = float(row["start"])
            e = float(row["end"])
            y_true.append(gt_fn(ivs, s, e))
            y_pred.append(bool(row.get("target_found")))
        m = binary_metrics(y_true, y_pred)
        per_image.append(
            {
                "image": img_name,
                "person": person,
                "n_segments": len(segs),
                "gt_intervals": len(ivs),
                **m,
            }
        )
        all_true.extend(y_true)
        all_pred.extend(y_pred)

    ok_rows = [p for p in per_image if "precision" in p]
    macro = {
        "n_evaluated": len(ok_rows),
        "precision": round(
            sum(p["precision"] for p in ok_rows) / max(1, len(ok_rows)), 4
        ),
        "recall": round(sum(p["recall"] for p in ok_rows) / max(1, len(ok_rows)), 4),
        "f1": round(sum(p["f1"] for p in ok_rows) / max(1, len(ok_rows)), 4),
    }
    pooled = binary_metrics(all_true, all_pred)

    report = {
        "mode": args.mode,
        "gt_md": str(args.gt_md),
        "image_map": str(Path(map_path).resolve()) if map_path is not None else None,
        "results_dir": str(args.results_dir),
        "per_target": per_image,
        "macro_avg_over_targets": macro,
        "pooled_all_segments": pooled,
    }

    out = args.out_json or (args.results_dir / f"gt_metrics_{args.mode}.json")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
