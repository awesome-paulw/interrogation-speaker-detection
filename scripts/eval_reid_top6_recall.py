#!/usr/bin/env python3
"""
Per six-face bucket: first K Florence <OD> person/face crops (default K=6).

ReID branch:
  - osnet_market1501 (default): OSNet x1.0 + Market1501 weights (auto-download to cache).
  - resnet50_imagenet: torchvision ResNet50 ImageNet (weak proxy).

Default reference layout: --ref-bundle-dir (sample/fullbodyface): {key}.png = face,
  {stem}_fullbody.png = ReID body; no body file -> ReID uses face (e.g. Steve).
  If that folder is missing, uses --face-ref-dir + --body-ref-dir + --data-dir.

GT recall (panel_ground_truth.md): for each GT-visible (person, bucket), success if
  max cosine over K crops vs that person's gallery image >= threshold.

Also reports verification (no absolute threshold): for GT-visible P at bucket b,
  success if score(P) > max_{Q!=P} score(Q) using the same K crops (closed-set).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from evaluate_panel_gt import parse_ground_truth_md  # noqa: E402
from ref_paths import (  # noqa: E402
    load_image_map_pairs,
    resolve_body_ref,
    resolve_face_ref,
    resolve_refs_bundle,
)
from processor import (  # noqa: E402
    cosine_similarity,
    detect_faces_in_frame,
    extract_target_embeddings,
    load_face_model,
)
from video_sample import _video_timing, get_frame_at_time  # noqa: E402

OSNET_MARKET1501_URL = "https://drive.google.com/uc?id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA"


def _od_person_or_face_label(lb: Any) -> bool:
    if lb is None:
        return False
    s = str(lb).lower().strip()
    if s in ("person", "man", "woman", "boy", "girl", "child", "baby", "adult", "human"):
        return True
    if "person" in s or "face" in s:
        return True
    return False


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


def _visible_at(intervals: list[tuple[float, float]], t: float) -> bool:
    return any(a <= t <= b for a, b in intervals)


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResNet50VisualEmbedder(nn.Module):
    """ImageNet ResNet50 penultimate features, L2-normalized."""

    def __init__(self, device: torch.device):
        super().__init__()
        w = models.ResNet50_Weights.IMAGENET1K_V1
        m = models.resnet50(weights=w)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.eval().to(device)
        for p in self.parameters():
            p.requires_grad = False

    @torch.inference_mode()
    def embed_bgr(self, bgr: np.ndarray, tfm, device: torch.device) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = tfm(rgb).unsqueeze(0).to(device)
        z = self.backbone(t)
        z = torch.flatten(z, 1)
        z = F.normalize(z, dim=1)
        return z.squeeze(0).float().cpu().numpy()


def _build_reid_embed_bgr(
    backbone: str,
    cache_dir: Path,
    device: torch.device,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    """
    Returns (embed_bgr_fn, meta) where embed_bgr expects BGR uint8 HxWx3.
    """
    if backbone == "resnet50_imagenet":
        tfm = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        net = ResNet50VisualEmbedder(device)

        def embed_bgr(bgr: np.ndarray) -> np.ndarray:
            return net.embed_bgr(bgr, tfm, device)

        return embed_bgr, {"reid_backbone": backbone, "reid_dim": 2048}

    if backbone == "osnet_market1501":
        try:
            import gdown
            from torchreid.reid.utils import FeatureExtractor
        except ImportError as e:
            print(
                "OSNet requires optional deps. Install: pip install -r requirements-reid.txt",
                file=sys.stderr,
            )
            raise SystemExit(1) from e

        cache_dir.mkdir(parents=True, exist_ok=True)
        wpath = cache_dir / "osnet_x1_0_market1501.pt"
        if not wpath.is_file():
            print("Downloading OSNet Market1501 weights to", wpath, file=sys.stderr)
            gdown.download(OSNET_MARKET1501_URL, str(wpath), quiet=False)

        dev_s = "cuda" if device.type == "cuda" else "cpu"
        extractor = FeatureExtractor(
            model_name="osnet_x1_0",
            model_path=str(wpath),
            image_size=(256, 128),
            device=dev_s,
            verbose=False,
        )

        def embed_bgr(bgr: np.ndarray) -> np.ndarray:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = extractor(rgb)
            t = F.normalize(t, p=2, dim=1)
            return t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        return embed_bgr, {"reid_backbone": backbone, "reid_dim": 512, "reid_weights": str(wpath)}

    raise ValueError(f"Unknown --reid-backbone {backbone!r}")


def recall_at(rows: list[dict], key: str, thresh: float) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "hits": 0, "recall": 0.0, "threshold": thresh}
    hits = sum(1 for r in rows if r[key] >= thresh)
    return {
        "n": len(rows),
        "hits": hits,
        "recall": round(hits / len(rows), 4),
        "threshold": thresh,
    }


def _dist(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {}
    a = np.array(xs, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ReID + face recall on first-K Florence crops per six-face bucket.")
    ap.add_argument("--evidence-json", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--gt-md", type=Path, default=ROOT / "sample" / "panel_ground_truth.md")
    ap.add_argument("--image-map", type=Path, default=ROOT / "sample" / "image_to_person.json")
    ap.add_argument(
        "--ref-bundle-dir",
        type=Path,
        default=ROOT / "sample" / "fullbodyface",
        help="If this directory exists: face = {key}.png, body = {stem}_fullbody.png, else body=face",
    )
    ap.add_argument(
        "--face-ref-dir",
        type=Path,
        default=ROOT / "sample" / "faceonly",
        help="Face crops for InsightFace (same filenames as image-map keys)",
    )
    ap.add_argument(
        "--body-ref-dir",
        type=Path,
        default=ROOT / "sample" / "fullbody",
        help="Full-body crops for ReID (same filenames as image-map keys)",
    )
    ap.add_argument("--data-dir", type=Path, default=ROOT / "sample")
    ap.add_argument("--top-k-crops", type=int, default=6)
    ap.add_argument("--margin", type=float, default=0.12)
    ap.add_argument("--out", type=Path, default=ROOT / "sample" / "eval_out" / "reid_top6_recall.json")
    ap.add_argument("--face-threshold", type=float, default=None, help="Default: config.FACE_SIM_THRESHOLD")
    ap.add_argument(
        "--reid-threshold",
        type=float,
        default=None,
        help="Absolute cosine threshold for ReID recall; default: 10th-pct of GT-positive scores (eval-set)",
    )
    ap.add_argument(
        "--fusion-and-reid-threshold",
        type=float,
        default=0.51,
        help="Fusion AND: require reid_max >= this",
    )
    ap.add_argument(
        "--fusion-and-face-threshold",
        type=float,
        default=0.05,
        help="Fusion AND: require face_max >= this (InsightFace cosine)",
    )
    ap.add_argument(
        "--reid-backbone",
        choices=("osnet_market1501", "resnet50_imagenet"),
        default="osnet_market1501",
    )
    ap.add_argument(
        "--reid-cache-dir",
        type=Path,
        default=ROOT / "sample" / "eval_out" / ".reid_cache",
    )
    ap.add_argument("--pack", default="buffalo_s")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.2)
    ap.add_argument("--allow-coreml", action="store_true")
    args = ap.parse_args()

    face_t = (
        float(args.face_threshold)
        if args.face_threshold is not None
        else float(config.FACE_SIM_THRESHOLD)
    )
    fusion_reid_t = float(args.fusion_and_reid_threshold)
    fusion_face_t = float(args.fusion_and_face_threshold)

    with open(args.evidence_json, encoding="utf-8") as f:
        data = json.load(f)
    video = args.video or Path(data.get("video") or "")
    video = video.resolve()
    if not video.is_file():
        print("Video not found:", video, file=sys.stderr)
        return 1

    gt = parse_ground_truth_md(args.gt_md)
    face_pairs = load_image_map_pairs(args.image_map)
    data_dir = args.data_dir.resolve()
    bundle_dir = args.ref_bundle_dir.resolve()
    use_bundle = bundle_dir.is_dir()
    face_ref_dir = args.face_ref_dir.resolve()
    body_ref_dir = args.body_ref_dir.resolve()
    if not use_bundle:
        if not face_ref_dir.is_dir():
            face_ref_dir = data_dir
        if not body_ref_dir.is_dir():
            body_ref_dir = data_dir

    people = sorted({p for _, p in face_pairs})
    ref_face: dict[str, Path] = {}
    ref_body: dict[str, Path] = {}
    for fn, p in face_pairs:
        if use_bundle:
            ref_face[p], ref_body[p] = resolve_refs_bundle(
                fn, p, bundle_dir=bundle_dir, data_dir=data_dir
            )
        else:
            ref_face[p] = resolve_face_ref(fn, data_dir=data_dir, face_ref_dir=face_ref_dir)
            ref_body[p] = resolve_body_ref(
                fn, data_dir=data_dir, body_ref_dir=body_ref_dir, face_ref_dir=face_ref_dir
            )

    device = _pick_device()
    reid_embed_bgr, reid_meta = _build_reid_embed_bgr(
        args.reid_backbone, args.reid_cache_dir.resolve(), device
    )

    def reid_embed_path(path: Path) -> np.ndarray | None:
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        return reid_embed_bgr(bgr)

    body_embs: dict[str, np.ndarray] = {}
    for p in people:
        bp = ref_body.get(p)
        if bp is None or not bp.is_file():
            print("Missing body ref for", p, "->", bp, file=sys.stderr)
            continue
        e = reid_embed_path(bp)
        if e is not None:
            body_embs[p] = e
    if len(body_embs) < len(people):
        print(
            "Hint: missing some reference images. With fullbodyface: {key}.png + optional {stem}_fullbody.png; "
            f"or use split dirs under {body_ref_dir}.",
            file=sys.stderr,
        )

    force_cpu = sys.platform == "darwin" and not args.allow_coreml
    app = load_face_model(
        face_model_pack=args.pack,
        det_thresh=args.det_thresh,
        det_size=(args.det_size, args.det_size),
        force_cpu=force_cpu,
    )
    face_emb_by_person: dict[str, np.ndarray] = {}
    for p in people:
        fp = ref_face.get(p)
        if fp is None or not fp.is_file():
            print("Missing face ref for", p, "->", fp, file=sys.stderr)
            continue
        embs = extract_target_embeddings(app, [fp])
        if embs:
            face_emb_by_person[p] = embs[0]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print("Cannot open video", video, file=sys.stderr)
        return 1
    fps, _, _ = _video_timing(cap)

    buckets_out: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for b in data.get("buckets") or []:
        sem = b.get("semantic") or {}
        if sem.get("count_estimate") != 6:
            continue
        fl = sem.get("florence") or {}
        od_block = (fl.get("object_detection") or {}).get("<OD>")
        if not isinstance(od_block, dict):
            continue
        bboxes = od_block.get("bboxes") or []
        labels = od_block.get("labels") or []
        t = float(b.get("t_sample", 0))
        frame = get_frame_at_time(cap, t, fps)
        if frame is None:
            continue
        h, w = frame.shape[:2]

        crops: list[np.ndarray] = []
        crop_meta: list[dict[str, Any]] = []
        for i, bbox in enumerate(bboxes):
            if len(crops) >= args.top_k_crops:
                break
            if i >= len(labels):
                break
            if not _od_person_or_face_label(labels[i]):
                continue
            if not (isinstance(bbox, (list, tuple)) and len(bbox) >= 4):
                continue
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            nx1, ny1, nx2, ny2 = _expand_xyxy(x1, y1, x2, y2, w, h, args.margin)
            crop = frame[ny1:ny2, nx1:nx2]
            if crop.size == 0:
                continue
            crops.append(crop)
            crop_meta.append({"od_index": i, "label": labels[i]})

        reid_crop_embs = [reid_embed_bgr(c) for c in crops]

        face_max_by_person: dict[str, float] = {p: 0.0 for p in people}
        reid_max_by_person: dict[str, float] = {p: 0.0 for p in people}
        for r_emb in reid_crop_embs:
            for p in people:
                be = body_embs.get(p)
                if be is not None:
                    reid_max_by_person[p] = max(
                        reid_max_by_person[p], float(np.dot(r_emb, be))
                    )
        for crop in crops:
            faces = detect_faces_in_frame(app, crop)
            for p in people:
                te = face_emb_by_person.get(p)
                if te is None:
                    continue
                best = 0.0
                for f in faces:
                    best = max(best, cosine_similarity(f["embedding"], te))
                face_max_by_person[p] = max(face_max_by_person[p], best)

        row_bucket = {
            "t_sample": t,
            "bucket_index": b.get("index"),
            "n_crops": len(crops),
            "crop_meta": crop_meta,
            "reid_max_by_person": {k: round(v, 4) for k, v in reid_max_by_person.items()},
            "face_max_by_person": {k: round(v, 4) for k, v in face_max_by_person.items()},
        }
        buckets_out.append(row_bucket)

        for p in people:
            intervals = gt.get(p) or []
            vis = _visible_at(intervals, t)
            others_reid = [reid_max_by_person[q] for q in people if q != p]
            others_face = [face_max_by_person[q] for q in people if q != p]
            rm = reid_max_by_person.get(p, 0.0)
            fm = face_max_by_person.get(p, 0.0)
            eval_rows.append({
                "person": p,
                "t_sample": t,
                "bucket_index": b.get("index"),
                "gt_visible": vis,
                "reid_max": rm,
                "reid_impostor_max": max(others_reid) if others_reid else 0.0,
                "reid_margin": rm - (max(others_reid) if others_reid else 0.0),
                "face_max": fm,
                "face_impostor_max": max(others_face) if others_face else 0.0,
                "face_margin": fm - (max(others_face) if others_face else 0.0),
                "fused_and_pred": bool(rm >= fusion_reid_t and fm >= fusion_face_t),
            })

    cap.release()

    pos = [r for r in eval_rows if r["gt_visible"]]
    neg = [r for r in eval_rows if not r["gt_visible"]]

    pos_scores = [r["reid_max"] for r in pos]
    if args.reid_threshold is not None:
        reid_t = float(args.reid_threshold)
        reid_t_mode = "explicit"
    else:
        reid_t = float(np.percentile(pos_scores, 10)) if pos_scores else 0.0
        reid_t_mode = "auto_p10_gt_visible"

    reid_recall = recall_at(pos, "reid_max", reid_t)
    face_recall = recall_at(pos, "face_max", face_t)

    def _fusion_confusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        for r in rows:
            pred = r.get("fused_and_pred", False)
            gt = r["gt_visible"]
            if gt and pred:
                tp += 1
            elif gt and not pred:
                fn += 1
            elif not gt and pred:
                fp += 1
            else:
                tn += 1
        n = len(rows)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "n": n,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "fpr_gt_negative": round(fpr, 4),
            "f1": round(f1, 4),
            "accuracy": round((tp + tn) / max(n, 1), 4),
        }

    fusion_metrics = _fusion_confusion(eval_rows)
    fusion_recall_pos = (
        round(sum(1 for r in pos if r.get("fused_and_pred")) / len(pos), 4) if pos else 0.0
    )
    fusion_fpr_neg = (
        round(sum(1 for r in neg if r.get("fused_and_pred")) / len(neg), 4) if neg else 0.0
    )

    reid_verify = (
        round(sum(1 for r in pos if r["reid_max"] > r["reid_impostor_max"]) / len(pos), 4) if pos else 0.0
    )
    face_verify = (
        round(sum(1 for r in pos if r["face_max"] > r["face_impostor_max"]) / len(pos), 4) if pos else 0.0
    )

    score_summary = {
        "gt_visible_reid_max": _dist(pos_scores),
        "gt_visible_face_max": _dist([r["face_max"] for r in pos]),
        "gt_negative_reid_max": _dist([r["reid_max"] for r in neg]),
    }

    sweep_lo = [round(x, 2) for x in np.arange(0.25, 0.86, 0.05)]
    sweep = []
    for th in sweep_lo:
        rpos = recall_at(pos, "reid_max", th)
        rneg = recall_at(neg, "reid_max", th) if neg else {"hits": 0, "n": 0, "recall": 0.0}
        fpr = round(rneg["hits"] / rneg["n"], 4) if rneg["n"] else 0.0
        sweep.append({
            "threshold": th,
            "gt_visible_recall": rpos["recall"],
            "gt_visible_hits": rpos["hits"],
            "gt_visible_n": rpos["n"],
            "gt_negative_fpr": fpr,
            "gt_negative_hits": rneg["hits"],
            "gt_negative_n": rneg["n"],
        })

    fpr_at_auto = (
        round(sum(1 for r in neg if r["reid_max"] >= reid_t) / len(neg), 4) if neg else 0.0
    )

    out_obj = {
        "video": str(video),
        "evidence_json": str(args.evidence_json.resolve()),
        "gt_md": str(args.gt_md.resolve()),
        "ref_bundle_dir": str(bundle_dir),
        "ref_layout": "bundle_fullbodyface" if use_bundle else "split_face_body_dirs",
        "face_ref_dir": str(face_ref_dir),
        "body_ref_dir": str(body_ref_dir),
        "data_dir": str(data_dir),
        "face_ref_map": str(args.image_map.resolve()),
        **reid_meta,
        "reid_threshold_mode": reid_t_mode,
        "reid_threshold_used": reid_t,
        "reid_fpr_gt_negative_at_threshold_used": fpr_at_auto,
        "note": "reid_verification / face_verification: closed-set (correct ref must beat other 5 refs on same K crops). "
        "If gt_visible_reid_max and gt_negative_reid_max overlap, absolute-threshold recall is optimistic; use sweep FPR + verification.",
        "top_k_crops": args.top_k_crops,
        "face_threshold": face_t,
        "fusion_and": {
            "reid_threshold": fusion_reid_t,
            "face_threshold": fusion_face_t,
            "rule": "reid_max >= reid_T AND face_max >= face_T",
            "recall_gt_visible": fusion_recall_pos,
            "fpr_gt_negative": fusion_fpr_neg,
            "confusion_all_rows": fusion_metrics,
        },
        "gt_visible_pairs": len(pos),
        "reid_recall": reid_recall,
        "face_recall": face_recall,
        "reid_verification_rate": reid_verify,
        "face_verification_rate": face_verify,
        "reid_threshold_sweep": sweep,
        "gt_visible_score_summary": score_summary,
        "buckets": buckets_out,
        "eval_rows": eval_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"ReID backbone: {args.reid_backbone}")
    print(f"GT-visible (person×bucket) pairs: {len(pos)}")
    print(f"ReID recall @ {reid_t_mode} threshold {reid_t:.4f}: {reid_recall}  (FPR on GT-negative rows: {fpr_at_auto})")
    print(f"Face recall @ {face_t}: {face_recall}")
    print(
        f"Fusion AND (reid>={fusion_reid_t}, face>={fusion_face_t}): "
        f"recall@visible={fusion_recall_pos} FPR@not_visible={fusion_fpr_neg} "
        f"F1={fusion_metrics['f1']} prec={fusion_metrics['precision']} "
        f"spec={fusion_metrics['specificity']}",
    )
    print(f"ReID closed-set verification (beats best other ref): {reid_verify}")
    print(f"Face closed-set verification: {face_verify}")
    print("GT-visible score summary:", score_summary)
    for th in (0.5, 0.55, 0.6, 0.65):
        s = next((x for x in sweep if x["threshold"] == th), None)
        if s:
            print(
                f"  ReID T={th}: recall@visible={s['gt_visible_recall']}  FPR@not_visible={s['gt_negative_fpr']}",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
