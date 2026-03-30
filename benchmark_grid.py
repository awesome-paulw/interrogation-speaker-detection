#!/usr/bin/env python3
"""
InsightFace / matching grid search (runs for hours). Designed for background execution.

Plan (no frame-level ground truth):
  Phase 1 — Reference embedding coverage: for each (pack, det_thresh, det_size, force_cpu)
            extract embeddings from all reference face crops. Score: n_ok / N_refs.
  Phase 2 — Video pass (single face-detect per Whisper segment, all refs): configs with
            n_ok >= min_ref_hits. Fixed FACE_SIM_THRESHOLD = phase2_sim. Composite score:
            coverage_weight * mean(mean_sim_when_hit) * (1 + diversity of per-target hit rates).
  Phase 3 — Threshold sweep: top-K from phase 2 by score, sweep face_sim_threshold.

Rationale: without labels we optimize (1) never miss a reference face (2) high cosine on
positive segments (3) targets should not all get identical hit patterns (reduces trivial
"everything matches" configs). This is a proxy; validate on labeled clips when available.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

import config
from eval_recall import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    whisper_result_from_jsonable,
)
from processor import (
    extract_target_embeddings,
    iter_fixed_sample_windows,
    load_face_model,
    process_video_multi_targets,
)

# --- Grid (edit here to add packs / thresholds) ---
PACKS = ["buffalo_s", "buffalo_l"]
DET_THRESH_GRID = [0.50, 0.45, 0.40, 0.35, 0.30, 0.25]
DET_SIZE_GRID = [(640, 640), (960, 960), (1280, 1280)]


def _cpu_options_for_pack(pack: str) -> list[bool]:
    if sys.platform == "darwin" and pack == "buffalo_l":
        return [True]
    if sys.platform == "darwin" and pack == "buffalo_s":
        return [False, True]
    return [False, True]


def iter_face_configs() -> Iterator[dict[str, Any]]:
    for pack in PACKS:
        for force_cpu in _cpu_options_for_pack(pack):
            for det_thresh in DET_THRESH_GRID:
                for det_size in DET_SIZE_GRID:
                    yield {
                        "face_model_pack": pack,
                        "det_thresh": det_thresh,
                        "det_size": det_size,
                        "force_cpu": force_cpu,
                    }


@dataclass
class Phase1Row:
    pack: str
    det_thresh: float
    det_size_w: int
    det_size_h: int
    force_cpu: bool
    n_embeddings: int
    n_refs: int
    failed_images: list[str]
    seconds: float
    error: str | None


def run_phase1(
    image_paths: list[Path],
    cfg: dict[str, Any],
) -> tuple[list[list[np.ndarray]], Phase1Row]:
    t0 = time.perf_counter()
    err = None
    embeddings_per_target: list[list[np.ndarray]] = []
    failed: list[str] = []
    try:
        app = load_face_model(
            face_model_pack=cfg["face_model_pack"],
            det_thresh=cfg["det_thresh"],
            det_size=tuple(cfg["det_size"]),
            force_cpu=cfg["force_cpu"],
        )
        for p in image_paths:
            embs = extract_target_embeddings(app, [p])
            if embs:
                embeddings_per_target.append(embs)
            else:
                embeddings_per_target.append([])
                failed.append(p.name)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        embeddings_per_target = [[] for _ in image_paths]
        failed = [p.name for p in image_paths]

    n_emb = sum(1 for e in embeddings_per_target if e)
    row = Phase1Row(
        pack=cfg["face_model_pack"],
        det_thresh=cfg["det_thresh"],
        det_size_w=cfg["det_size"][0],
        det_size_h=cfg["det_size"][1],
        force_cpu=cfg["force_cpu"],
        n_embeddings=n_emb,
        n_refs=len(image_paths),
        failed_images=failed,
        seconds=time.perf_counter() - t0,
        error=err,
    )
    return embeddings_per_target, row


def composite_video_score(
    results_per_target: list[list[dict]],
    embeddings_per_target: list[list[np.ndarray]],
    n_segments: int,
) -> dict[str, float]:
    mean_sims: list[float] = []
    hit_rates: list[float] = []
    for ti, rows in enumerate(results_per_target):
        if not embeddings_per_target[ti]:
            continue
        found = [r for r in rows if r.get("target_found")]
        hr = len(found) / n_segments if n_segments else 0.0
        hit_rates.append(hr)
        sims = [float(r["similarity"]) for r in found if r.get("similarity")]
        mean_sims.append(sum(sims) / len(sims) if sims else 0.0)

    if not mean_sims:
        return {"score": 0.0, "mean_sim": 0.0, "mean_hit": 0.0, "hr_std": 0.0}

    ms = sum(mean_sims) / len(mean_sims)
    mh = sum(hit_rates) / len(hit_rates)
    hr_std = float(np.std(hit_rates)) if len(hit_rates) > 1 else 0.0
    # Prefer high similarity, moderate diversity across targets (penalize identical spam)
    diversity = 1.0 + min(hr_std, 0.5)
    score = ms * 1000.0 + mh * 50.0 + diversity * 20.0
    return {"score": score, "mean_sim": ms, "mean_hit": mh, "hr_std": hr_std}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("sample"))
    parser.add_argument(
        "--whisper-cache",
        type=Path,
        default=None,
        help="Whisper JSON cache (required unless --sample-fps or --frame-step)",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=None,
        help="Fixed-rate video sampling instead of Whisper segments",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="Every N frames (overrides --sample-fps if both set)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("sample/benchmark_run"))
    parser.add_argument("--min-ref-hits", type=int, default=5)
    parser.add_argument("--phase2-top", type=int, default=18)
    parser.add_argument("--phase2-sim", type=float, default=0.45)
    parser.add_argument("--phase3-top", type=int, default=6)
    parser.add_argument(
        "--phase3-sims",
        type=str,
        default="0.50,0.45,0.40,0.35,0.30",
        help="Comma-separated face similarity thresholds",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "benchmark_events.jsonl"
    csv_path = out_dir / "phase1_summary.csv"

    video = sorted(
        p for p in data_dir.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES
    )[0]
    images = sorted(
        p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.sample_fps is not None and args.frame_step is not None:
        print("Error: use only one of --sample-fps and --frame-step", file=sys.stderr)
        return 1
    whisper_result = None
    n_seg = 0
    if args.whisper_cache is not None:
        whisper_result = whisper_result_from_jsonable(
            json.loads(Path(args.whisper_cache).read_text(encoding="utf-8"))
        )
        n_seg = len(whisper_result.get("segments", []))
    elif args.sample_fps is not None or args.frame_step is not None:
        import cv2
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
    else:
        print("Error: provide --whisper-cache or --sample-fps or --frame-step", file=sys.stderr)
        return 1

    def log_event(kind: str, payload: dict):
        rec = {"ts": time.time(), "kind": kind, **payload}
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[{kind}] {payload.get('label', payload)}", flush=True)

    log_event("start", {"video": str(video), "n_images": len(images), "n_segments": n_seg})

    phase1_rows: list[Phase1Row] = []
    phase1_embeds: list[tuple[dict, list[list[np.ndarray]]]] = []

    for cfg in iter_face_configs():
        label = (
            f"{cfg['face_model_pack']} th={cfg['det_thresh']} "
            f"sz={cfg['det_size']} cpu={cfg['force_cpu']}"
        )
        log_event("phase1_begin", {"label": label})
        emb_pt, row = run_phase1(images, cfg)
        phase1_rows.append(row)
        phase1_embeds.append((cfg, emb_pt))
        log_event(
            "phase1_end",
            {
                "label": label,
                "n_embeddings": row.n_embeddings,
                "failed": row.failed_images,
                "seconds": round(row.seconds, 2),
                "error": row.error,
            },
        )

    if phase1_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(phase1_rows[0]).keys()))
            w.writeheader()
            for r in phase1_rows:
                d = asdict(r)
                d["failed_images"] = json.dumps(d["failed_images"], ensure_ascii=False)
                w.writerow(d)

    candidates = []
    for row, (cfg, emb) in zip(phase1_rows, phase1_embeds):
        if row.error is None and sum(1 for x in emb if x) >= args.min_ref_hits:
            candidates.append((cfg, emb, row.n_embeddings))

    candidates.sort(key=lambda x: (-x[2], x[0]["det_thresh"]))
    candidates = [(c[0], c[1]) for c in candidates[: args.phase2_top]]

    log_event("phase2_candidates", {"n": len(candidates)})

    phase2_scores: list[tuple[dict, float, dict]] = []
    for cfg, emb_pt in candidates:
        label = f"P2 {cfg['face_model_pack']} th={cfg['det_thresh']} sz={cfg['det_size']} cpu={cfg['force_cpu']}"
        log_event("phase2_begin", {"label": label})
        t0 = time.perf_counter()
        try:
            app = load_face_model(
                face_model_pack=cfg["face_model_pack"],
                det_thresh=cfg["det_thresh"],
                det_size=tuple(cfg["det_size"]),
                force_cpu=cfg["force_cpu"],
            )
            results_pt = process_video_multi_targets(
                str(video),
                emb_pt,
                whisper_result,
                face_app=app,
                face_sim_threshold=args.phase2_sim,
                sample_fps=args.sample_fps if whisper_result is None and args.frame_step is None else None,
                frame_step=args.frame_step if whisper_result is None else None,
            )
            metrics = composite_video_score(results_pt, emb_pt, n_seg)
            dt = time.perf_counter() - t0
            phase2_scores.append((cfg, metrics["score"], metrics))
            log_event(
                "phase2_end",
                {"label": label, "seconds": round(dt, 2), **metrics},
            )
        except Exception as e:
            log_event(
                "phase2_error",
                {"label": label, "error": f"{type(e).__name__}: {e}"},
            )
            traceback.print_exc()

    phase2_scores.sort(key=lambda x: -x[1])
    top_phase3 = phase2_scores[: args.phase3_top]

    sims = [float(x) for x in args.phase3_sims.split(",") if x.strip()]
    best_overall: tuple[float, dict, float, dict] | None = None

    for cfg, base_score, metrics in top_phase3:
        for fsim in sims:
            label = (
                f"P3 pack={cfg['face_model_pack']} det={cfg['det_thresh']} "
                f"sz={cfg['det_size']} cpu={cfg['force_cpu']} face_sim={fsim}"
            )
            log_event("phase3_begin", {"label": label})
            emb_pt = next(e for c, e in phase1_embeds if c is cfg)
            t0 = time.perf_counter()
            try:
                app = load_face_model(
                    face_model_pack=cfg["face_model_pack"],
                    det_thresh=cfg["det_thresh"],
                    det_size=tuple(cfg["det_size"]),
                    force_cpu=cfg["force_cpu"],
                )
                results_pt = process_video_multi_targets(
                    str(video),
                    emb_pt,
                    whisper_result,
                    face_app=app,
                    face_sim_threshold=fsim,
                    sample_fps=args.sample_fps if whisper_result is None and args.frame_step is None else None,
                    frame_step=args.frame_step if whisper_result is None else None,
                )
                m = composite_video_score(results_pt, emb_pt, n_seg)
                dt = time.perf_counter() - t0
                n_ok = sum(1 for x in emb_pt if x)
                total_score = m["score"] + n_ok * 200.0
                log_event(
                    "phase3_end",
                    {
                        "label": label,
                        "seconds": round(dt, 2),
                        "total_score": total_score,
                        **m,
                    },
                )
                if best_overall is None or total_score > best_overall[0]:
                    best_overall = (total_score, cfg, fsim, m)
            except Exception as e:
                log_event("phase3_error", {"label": label, "error": str(e)})
                traceback.print_exc()

    if best_overall:
        total_score, best_cfg, best_fsim, m = best_overall
        best_payload = {
            "total_score": total_score,
            "face_sim_threshold": best_fsim,
            "face_model_pack": best_cfg["face_model_pack"],
            "FACE_DET_THRESH": best_cfg["det_thresh"],
            "FACE_DET_SIZE": list(best_cfg["det_size"]),
            "force_cpu": best_cfg["force_cpu"],
            "metrics": m,
            "config_py_snippet": (
                f'FACE_MODEL_PACK = "{best_cfg["face_model_pack"]}"\n'
                f"FACE_DET_THRESH = {best_cfg['det_thresh']}\n"
                f"FACE_DET_SIZE = {tuple(best_cfg['det_size'])}\n"
                f"FACE_SIM_THRESHOLD = {best_fsim}\n"
                "# On macOS buffalo_s: set force_cpu False for CoreML in load_face_model "
                "# or True for CPU-only baseline (see benchmark winner).\n"
            ),
        }
        (out_dir / "best_config.json").write_text(
            json.dumps(best_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log_event("best", best_payload)

    log_event("done", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
