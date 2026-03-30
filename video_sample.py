"""
Video time windows and frame decode (OpenCV only).

Separated from processor.py so Florence / semantic scripts do not import InsightFace.
"""

from __future__ import annotations

import cv2

import config


def _video_timing(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = float(getattr(config, "DEFAULT_FPS", 30))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n / fps if fps > 0 else 0.0
    return float(fps), n, duration


def iter_fixed_sample_windows(cap, *, sample_fps=None, frame_step=None):
    """
    Yield (t0, t1) time windows in seconds for each sample.
    Frame is decoded at midpoint (t0+t1)/2. t1 caps at video duration.
    """
    fps, total_frames, duration = _video_timing(cap)
    if sample_fps is not None and float(sample_fps) > 0:
        dt = 1.0 / float(sample_fps)
        t0 = 0.0
        while t0 < duration - 1e-9:
            t1 = min(duration, t0 + dt)
            yield (t0, t1)
            t0 += dt
    elif frame_step is not None and int(frame_step) > 0:
        step = int(frame_step)
        idx = 0
        while idx < total_frames:
            t0 = idx / fps
            next_idx = min(total_frames, idx + step)
            t1 = next_idx / fps if next_idx < total_frames else duration
            yield (t0, t1)
            idx += step
    else:
        raise ValueError("iter_fixed_sample_windows requires sample_fps or frame_step")


def get_frame_at_time(video_cap, time_sec, fps=None):
    """
    Extract a specific frame from video at given time.

    Args:
        video_cap: OpenCV VideoCapture
        time_sec: Time in seconds
        fps: Frame rate (read from video if None)

    Returns:
        Frame as numpy array or None if failed
    """
    if fps is None:
        fps = video_cap.get(cv2.CAP_PROP_FPS)

    frame_idx = int(time_sec * fps)
    frame_idx = max(0, min(frame_idx, int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))

    video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = video_cap.read()

    return frame if ret else None
