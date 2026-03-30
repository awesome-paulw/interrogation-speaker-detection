"""
Lightweight shot / scene boundary detection (OpenCV only, no VLM).

Compares downscaled frames every `stride_frames` using HSV histogram correlation.
When correlation drops below a threshold, inserts a cut. Short segments can be
merged with neighbors via `min_scene_sec`.

Typical use: cheap temporal segmentation before running Florence / face on a few
samples per segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def _resize_bgr(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / float(max(h, w))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


def _hsv_hist_feature(frame_bgr: np.ndarray) -> np.ndarray:
    """2D H-S histogram, L1-normalized for compareHist."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
    return hist


def histogram_correlation(f0: np.ndarray, f1: np.ndarray) -> float:
    """Pearson-like correlation from cv2.compareHist (HISTCMP_CORREL)."""
    h0, h1 = _hsv_hist_feature(f0), _hsv_hist_feature(f1)
    c = float(cv2.compareHist(h0, h1, cv2.HISTCMP_CORREL))
    if not np.isfinite(c):
        return 0.0
    return c


def cut_frame_indices_from_video(
    cap: cv2.VideoCapture,
    *,
    stride_frames: int,
    correl_cut_below: float,
    max_side: int = 320,
    blur_ksize: int = 3,
) -> tuple[list[int], list[float]]:
    """
    Scan video at `stride_frames`; compare each sample to the previous sample.
    When histogram correlation drops below `correl_cut_below`, start a new segment
    at the current frame index.

    Returns (segment_start_frames, correlations) where segment_start_frames[0]==0.
    """
    stride = max(1, int(stride_frames))
    total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    segment_starts: list[int] = [0]
    correlations: list[float] = []

    def preprocess(frame: np.ndarray) -> np.ndarray:
        small = _resize_bgr(frame, max_side)
        if blur_ksize >= 3 and blur_ksize % 2 == 1:
            small = cv2.GaussianBlur(small, (blur_ksize, blur_ksize), 0)
        return small

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, prev_frame = cap.read()
    if not ok or prev_frame is None:
        return [0], []
    prev_small = preprocess(prev_frame)

    idx = stride
    while idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        small = preprocess(frame)
        c = histogram_correlation(prev_small, small)
        correlations.append(c)
        if c < correl_cut_below:
            if not segment_starts or segment_starts[-1] != idx:
                segment_starts.append(idx)
        prev_small = small
        idx += stride

    return segment_starts, correlations


def build_segments_sec(
    cut_start_frames: list[int],
    *,
    fps: float,
    total_frames: int,
    duration_sec: float,
) -> list[tuple[float, float, int, int]]:
    """
    From sorted unique start frames of each segment, yield
    (t0_sec, t1_sec, start_frame, end_frame_exclusive).
    """
    if not cut_start_frames:
        return [(0.0, duration_sec, 0, total_frames)]

    fps = max(fps, 1e-6)
    out: list[tuple[float, float, int, int]] = []
    for i, sf in enumerate(cut_start_frames):
        if i + 1 < len(cut_start_frames):
            ef = cut_start_frames[i + 1]
        else:
            ef = total_frames
        t0 = sf / fps
        t1 = min(duration_sec, ef / fps)
        if t1 > t0 + 1e-6:
            out.append((t0, t1, sf, ef))
    return out


def merge_short_segments(
    segments: list[tuple[float, float, int, int]],
    *,
    min_scene_sec: float,
    total_frames: int,
    duration_sec: float,
    fps: float,
) -> list[tuple[float, float, int, int]]:
    """Merge segments shorter than min_scene_sec into the previous segment."""
    if min_scene_sec <= 0 or len(segments) <= 1:
        return segments

    merged: list[tuple[float, float, int, int]] = []
    for t0, t1, sf, ef in segments:
        if not merged:
            merged.append((t0, t1, sf, ef))
            continue
        dur = t1 - t0
        if dur < min_scene_sec:
            pt0, pt1, psf, pef = merged[-1]
            merged[-1] = (pt0, t1, psf, ef)
        else:
            merged.append((t0, t1, sf, ef))

    # Fix last gap to duration
    if merged:
        t0, t1, sf, ef = merged[-1]
        merged[-1] = (t0, min(duration_sec, t1), sf, ef)
    return merged


@dataclass
class SceneDetectConfig:
    stride_frames: int = 12
    correl_cut_below: float = 0.55
    min_scene_sec: float = 2.0
    max_side: int = 320
    blur_ksize: int = 3


def detect_shot_segments_video(
    video_path: str,
    cfg: SceneDetectConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Return (segments, meta) where each segment is
    {start_sec, end_sec, start_frame, end_frame, duration_sec}.
    """
    cfg = cfg or SceneDetectConfig()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = float(30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if fps > 0 else 0.0

    cuts, corrs = cut_frame_indices_from_video(
        cap,
        stride_frames=cfg.stride_frames,
        correl_cut_below=cfg.correl_cut_below,
        max_side=cfg.max_side,
        blur_ksize=cfg.blur_ksize,
    )
    cap.release()

    ordered = sorted(set(cuts))
    segs = build_segments_sec(ordered, fps=fps, total_frames=total, duration_sec=duration)
    segs = merge_short_segments(
        segs,
        min_scene_sec=cfg.min_scene_sec,
        total_frames=total,
        duration_sec=duration,
        fps=fps,
    )

    rows = []
    for t0, t1, sf, ef in segs:
        rows.append(
            {
                "start_sec": round(t0, 6),
                "end_sec": round(t1, 6),
                "duration_sec": round(t1 - t0, 6),
                "start_frame": int(sf),
                "end_frame": int(ef),
            }
        )

    meta = {
        "method": "hsv_histogram_correl",
        "stride_frames": cfg.stride_frames,
        "correl_cut_below": cfg.correl_cut_below,
        "min_scene_sec": cfg.min_scene_sec,
        "fps": fps,
        "total_frames": total,
        "duration_sec": duration,
        "n_correlation_samples": len(corrs),
        "correlation_min": float(min(corrs)) if corrs else None,
        "correlation_max": float(max(corrs)) if corrs else None,
        "correlation_mean": float(sum(corrs) / len(corrs)) if corrs else None,
    }
    return rows, meta


def merge_nearby_times(times: list[float], min_gap_sec: float) -> list[float]:
    """
    Sort and drop times that fall within min_gap_sec of a kept time (keeps first).
    Use after union(grid_midpoints, scene_cut_times) to avoid double VLM calls.
    """
    if min_gap_sec <= 0:
        return sorted(times)
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] >= min_gap_sec:
            out.append(t)
    return out


def window_for_sample_time(
    t: float,
    buckets: list[tuple[float, float]],
    duration: float,
) -> tuple[float, float]:
    """Map a sample time to a [start,end] window: containing uniform bucket, else tight band."""
    t = max(0.0, min(float(duration), float(t)))
    for t0, t1 in buckets:
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            return (float(t0), float(t1))
    if not buckets:
        return (t, t)
    # Fallback: nearest bucket by midpoint (edge times)
    best = buckets[0]
    best_d = 1e18
    for t0, t1 in buckets:
        mid = (t0 + t1) / 2.0
        d = abs(t - mid)
        if d < best_d:
            best_d = d
            best = (t0, t1)
    return (float(best[0]), float(best[1]))


def sample_times_in_segment(
    t0: float,
    t1: float,
    n_samples: int,
    *,
    margin_frac: float = 0.05,
) -> list[float]:
    """n evenly spaced times strictly inside [t0, t1]."""
    if t1 <= t0 + 1e-6:
        return [t0]
    n = max(1, int(n_samples))
    lo = t0 + margin_frac * (t1 - t0)
    hi = t1 - margin_frac * (t1 - t0)
    if hi <= lo:
        return [(t0 + t1) / 2.0]
    if n == 1:
        return [(lo + hi) / 2.0]
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]
