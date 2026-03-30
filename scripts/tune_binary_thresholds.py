#!/usr/bin/env python3
"""
GT-aligned threshold search on eval_reid_top6_recall.json eval_rows.

Predict positive if score >= T (per modality). Reports F1, balanced accuracy,
Youden (recall+specificity-1), and constrained max-recall points.

Not "SOTA" in the literature sense — optimizes operating points on YOUR held rows only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    bal = 0.5 * (rec + spec)
    youden = rec + spec - 1.0
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal, 4),
        "youden": round(youden, 4),
        "accuracy": round(acc, 4),
    }


def _sweep_1d(scores: np.ndarray, y: np.ndarray, *, name: str, lo: float, hi: float, step: float) -> list[dict]:
    thresholds = np.arange(lo, hi + step * 0.5, step, dtype=np.float64)
    out = []
    for t in thresholds:
        pred = scores >= t
        m = _metrics(y, pred)
        out.append({"threshold": round(float(t), 4), "modality": name, **m})
    return out


def _best_by(rows: list[dict], key: str, maximize: bool = True) -> dict | None:
    if not rows:
        return None
    return max(rows, key=lambda r: r[key]) if maximize else min(rows, key=lambda r: r[key])


def _max_recall_at_fpr(sweep: list[dict], max_fpr: float) -> dict | None:
    ok = [r for r in sweep if r["fpr"] <= max_fpr + 1e-9]
    return _best_by(ok, "recall", True) if ok else None


def _best_f1_with_constraints(sweep: list[dict], *, max_fpr: float | None = None, min_spec: float | None = None) -> dict | None:
    ok = sweep
    if max_fpr is not None:
        ok = [r for r in ok if r["fpr"] <= max_fpr + 1e-9]
    if min_spec is not None:
        ok = [r for r in ok if r["specificity"] >= min_spec - 1e-9]
    return _best_by(ok, "f1", True) if ok else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from-json",
        type=Path,
        default=ROOT / "sample" / "eval_out" / "reid_top6_recall.json",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "sample" / "eval_out" / "threshold_tune_gt.json")
    ap.add_argument("--reid-step", type=float, default=0.01)
    ap.add_argument("--face-step", type=float, default=0.02)
    args = ap.parse_args()

    data = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
    rows = data["eval_rows"]
    y = np.array([bool(r["gt_visible"]) for r in rows], dtype=bool)
    reid = np.array([float(r["reid_max"]) for r in rows], dtype=np.float64)
    face = np.array([float(r["face_max"]) for r in rows], dtype=np.float64)

    reid_sweep = _sweep_1d(reid, y, name="reid", lo=0.25, hi=0.99, step=args.reid_step)
    face_sweep = _sweep_1d(face, y, name="face", lo=0.0, hi=0.75, step=args.face_step)

    # Fusion grids (coarse)
    fusion_and: list[dict] = []
    fusion_or: list[dict] = []
    for tr in np.arange(0.45, 0.96, 0.03):
        for tf in np.arange(0.0, 0.56, 0.05):
            pred_and = (reid >= tr) & (face >= tf)
            pred_or = (reid >= tr) | (face >= tf)
            ma = _metrics(y, pred_and)
            mo = _metrics(y, pred_or)
            fusion_and.append({"reid_t": round(float(tr), 3), "face_t": round(float(tf), 3), "rule": "AND", **ma})
            fusion_or.append({"reid_t": round(float(tr), 3), "face_t": round(float(tf), 3), "rule": "OR", **mo})

    best_reid_f1 = _best_by(reid_sweep, "f1", True)
    best_reid_bal = _best_by(reid_sweep, "balanced_accuracy", True)
    best_reid_youden = _best_by(reid_sweep, "youden", True)
    best_face_f1 = _best_by(face_sweep, "f1", True)
    best_face_bal = _best_by(face_sweep, "balanced_accuracy", True)
    best_and_f1 = _best_by(fusion_and, "f1", True)
    best_or_f1 = _best_by(fusion_or, "f1", True)
    best_and_bal = _best_by(fusion_and, "balanced_accuracy", True)

    constrained = {}
    for cap in (0.1, 0.15, 0.2, 0.3, 0.5):
        constrained[f"reid_max_recall_fpr<={cap}"] = _max_recall_at_fpr(reid_sweep, cap)

    reid_f1_capped = {
        f"fpr<={c}": _best_f1_with_constraints(reid_sweep, max_fpr=c)
        for c in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    }
    reid_f1_spec = {
        f"spec>={s}": _best_f1_with_constraints(reid_sweep, min_spec=s)
        for s in (0.3, 0.5, 0.6, 0.7)
    }

    out = {
        "source": str(args.from_json.resolve()),
        "n_rows": len(rows),
        "n_positive_gt": int(y.sum()),
        "recommendations": {
            "reid_best_f1": best_reid_f1,
            "reid_best_balanced_accuracy": best_reid_bal,
            "reid_best_youden": best_reid_youden,
            "face_best_f1": best_face_f1,
            "face_best_balanced_accuracy": best_face_bal,
            "fusion_and_best_f1": best_and_f1,
            "fusion_and_best_balanced_accuracy": best_and_bal,
            "fusion_or_best_f1": best_or_f1,
            "reid_constrained": constrained,
            "reid_best_f1_cap_fpr": reid_f1_capped,
            "reid_best_f1_min_specificity": reid_f1_spec,
            "practical_fusion_and_balanced": best_and_bal,
        },
        "reid_sweep": reid_sweep,
        "face_sweep": face_sweep,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Wrote", args.out)
    print("Rows:", len(rows), "GT-positive:", int(y.sum()))
    print("ReID — best F1:", best_reid_f1)
    print("ReID — best balanced_acc:", best_reid_bal)
    print("ReID — best Youden:", best_reid_youden)
    print("Face — best F1:", best_face_f1)
    print("Face — best balanced_acc:", best_face_bal)
    print("Fusion AND — best F1:", best_and_f1)
    print("Fusion AND — best balanced_acc:", best_and_bal)
    print("Fusion OR — best F1:", best_or_f1)
    for k, v in constrained.items():
        print(k, ":", v)
    print("ReID best F1 with FPR cap:", reid_f1_capped)
    print("ReID best F1 with min specificity:", reid_f1_spec)
    print("Practical: fusion AND optimizing balanced_accuracy →", best_and_bal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
