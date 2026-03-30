"""
Core processing logic for interrogation speaker detection.
"""

import os
import sys
import cv2
import numpy as np
import torch
import whisperx
from insightface.app import FaceAnalysis
from pathlib import Path

import config
from video_sample import _video_timing, get_frame_at_time, iter_fixed_sample_windows


def _onnx_face_providers_for_pack(
    pack: str,
    *,
    force_cpu: bool = False,
    det_size: tuple = (640, 640),
):
    """
    CUDA > CoreML (macOS only when stable) > CPU.
    CoreML EP often breaks on buffalo_l or large det_size; use CPU in those cases.
    """
    if force_cpu:
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        avail = set()
    if torch.cuda.is_available() and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if sys.platform == "darwin":
        if pack == "buffalo_l" or max(det_size) > 640:
            return ["CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in avail:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_face_model(
    *,
    face_model_pack=None,
    det_thresh=None,
    det_size=None,
    force_cpu: bool = False,
):
    """
    Load InsightFace. Override kwargs for benchmarks; defaults from config.
    """
    pack = face_model_pack if face_model_pack is not None else getattr(
        config, "FACE_MODEL_PACK", "buffalo_l"
    )
    ds = det_size if det_size is not None else getattr(config, "FACE_DET_SIZE", (960, 960))
    dt = det_thresh if det_thresh is not None else getattr(config, "FACE_DET_THRESH", 0.35)
    if isinstance(ds, list):
        ds = tuple(ds)
    providers = _onnx_face_providers_for_pack(pack, force_cpu=force_cpu, det_size=ds)
    try:
        app = FaceAnalysis(name=pack, providers=providers)
        app.prepare(ctx_id=0, det_thresh=dt, det_size=ds)
        return app
    except Exception as e:
        print(f"Warning: Face providers {providers} failed ({e}), using CPU only")
        app = FaceAnalysis(name=pack, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_thresh=dt, det_size=ds)
        return app


def _target_image_variants(bgr):
    """Original + upscales + CLAHE — helps hard cases without blaming photo quality."""
    h, w = bgr.shape[:2]
    variants = [("orig", bgr)]
    for scale in (1.5, 2.0):
        nw, nh = int(round(w * scale)), int(round(h * scale))
        if max(nw, nh) > 4096:
            continue
        variants.append(
            (f"scale_{scale}", cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC))
        )
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l_ch)
    variants.append(("clahe", cv2.merge([l2, a_ch, b_ch])))
    return variants


def detect_faces_target_robust(app, bgr):
    """
    Run detector on several preprocessed views; returns (faces, image_used).
    image_used is the array passed to detection (embedding still valid for that view).
    """
    for tag, img in _target_image_variants(bgr):
        faces = app.get(img)
        if faces:
            if tag != "orig":
                print(f"  (target detect fallback: {tag})")
            return faces, img
    return [], bgr


def extract_target_embeddings(app, target_image_paths):
    """
    Extract embeddings from one or more target face images.

    Args:
        app: InsightFace model instance
        target_image_paths: List of paths to target face images

    Returns:
        List of embeddings (numpy arrays)
    """
    embeddings = []

    for img_path in target_image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            continue

        faces, img_used = detect_faces_target_robust(app, img)

        if len(faces) == 0:
            print(f"Warning: No face detected in {img_path}")
            continue

        # Take the largest face if multiple detected
        best_face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        embeddings.append(best_face.normed_embedding)
        print(f"Extracted embedding from {img_path}, face size: {best_face.bbox}")

    return embeddings


def detect_faces_in_frame(app, frame):
    """
    Detect all faces in a single frame.

    Args:
        app: InsightFace model instance
        frame: CV2 image (BGR)

    Returns:
        List of dicts with face info: [{"bbox": [...], "embedding": [...], "size": float}, ...]
    """
    faces = app.get(frame)
    results = []

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        w, h = x2 - x1, y2 - y1

        # Filter out small faces
        if min(w, h) < config.MIN_FACE_SIZE:
            continue

        results.append({
            "bbox": face.bbox,
            "embedding": face.normed_embedding,
            "size": w * h
        })

    return results


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b))


def match_target_face(faces, target_embeddings, threshold=None):
    """
    Match detected faces against target embeddings.

    Args:
        faces: List of detected faces from detect_faces_in_frame
        target_embeddings: List of target embeddings
        threshold: Similarity threshold (uses config default if None)

    Returns:
        (best_similarity, best_face_info) or (0, None) if no match
    """
    if threshold is None:
        threshold = config.FACE_SIM_THRESHOLD

    if not faces or not target_embeddings:
        return 0, None

    best_sim = 0
    best_face = None

    for face in faces:
        for target_emb in target_embeddings:
            sim = cosine_similarity(face["embedding"], target_emb)

            # Use multi-angle: take max similarity across all target angles
            if config.USE_MULTI_ANGLE_MATCHING:
                angle_sims = [cosine_similarity(face["embedding"], te) for te in target_embeddings]
                sim = max(angle_sims)

            if sim > best_sim:
                best_sim = sim
                best_face = face

    if best_sim >= threshold:
        return best_sim, best_face
    return 0, None


def mouth_motion_score(face_bbox, current_frame, prev_frame):
    """
    Compute mouth motion score for a face between two consecutive frames.

    Args:
        face_bbox: Face bounding box [x1, y1, x2, y2]
        current_frame: Current CV2 frame
        prev_frame: Previous CV2 frame

    Returns:
        Motion score (0-1), higher means more mouth motion
    """
    x1, y1, x2, y2 = [int(v) for v in face_bbox]
    h = y2 - y1
    w = x2 - x1

    if h <= 0 or w <= 0:
        return 0.0

    # Mouth region: lower part of the face
    mouth_top = max(y1 + int(h * 0.65), y1)
    mouth_bottom = min(y2, current_frame.shape[0])

    if mouth_bottom <= mouth_top:
        return 0.0

    # Extract mouth regions
    mouth_curr = current_frame[mouth_top:mouth_bottom, x1:x2]
    mouth_prev = prev_frame[mouth_top:mouth_bottom, x1:x2]

    if mouth_curr.size == 0 or mouth_prev.size == 0:
        return 0.0

    # Convert to grayscale and compute difference
    gray_curr = cv2.cvtColor(mouth_curr, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(mouth_prev, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(gray_curr, gray_prev)
    score = float(diff.mean()) / 255.0

    return score


def is_speaking(mouth_scores):
    """
    Determine if someone is speaking based on mouth motion scores.

    Args:
        mouth_scores: List of motion scores over time

    Returns:
        (is_speaking: bool, avg_score: float)
    """
    if not mouth_scores:
        return False, 0.0

    avg = sum(mouth_scores) / len(mouth_scores)
    return avg > config.MOUTH_MOTION_THRESHOLD, avg


def _multi_target_results_for_frame(
    app, embeddings_per_target, frame, prev_frame, start, end, text="",
):
    """Run detection once; match each target."""
    n = len(embeddings_per_target)
    base = {
        "start": float(start),
        "end": float(end),
        "text": text or "",
        "target_found": False,
        "similarity": 0.0,
        "speaking": False,
        "confidence": "none",
    }

    if frame is None:
        return [dict(base) for _ in range(n)]

    faces = detect_faces_in_frame(app, frame)
    out = []
    for tembs in embeddings_per_target:
        result = dict(base)
        if not faces or not tembs:
            out.append(result)
            continue
        best_sim, matched_face = match_target_face(faces, tembs)
        if best_sim > 0:
            result["target_found"] = True
            result["similarity"] = round(best_sim, 3)
            if best_sim >= config.CONFIDENCE_HIGH:
                result["confidence"] = "high"
            elif best_sim >= config.CONFIDENCE_MEDIUM:
                result["confidence"] = "medium"
            elif best_sim >= config.CONFIDENCE_LOW:
                result["confidence"] = "low"
            if prev_frame is not None and matched_face is not None:
                motion_score = mouth_motion_score(
                    matched_face["bbox"], frame, prev_frame
                )
                speaking, _ = is_speaking([motion_score])
                result["speaking"] = speaking
        out.append(result)
    return out


def _collect_fixed_timeline_multi_target(
    cap, app, embeddings_per_target, fps, *, sample_fps=None, frame_step=None,
):
    """Append one row per target per fixed window; returns results_per_target lists."""
    n_targets = len(embeddings_per_target)
    results_per_target = [[] for _ in range(n_targets)]
    for t0, t1 in iter_fixed_sample_windows(cap, sample_fps=sample_fps, frame_step=frame_step):
        t_mid = (t0 + t1) / 2.0
        frame = get_frame_at_time(cap, t_mid, fps)
        prev_frame = get_frame_at_time(cap, max(0.0, t_mid - 0.1), fps)
        row = _multi_target_results_for_frame(
            app, embeddings_per_target, frame, prev_frame, t0, t1, "",
        )
        for ti in range(n_targets):
            results_per_target[ti].append(row[ti])
    return results_per_target


def _collect_fixed_timeline_single_target(
    cap, app, embeddings_per_target, fps, *, sample_fps=None, frame_step=None,
):
    return _collect_fixed_timeline_multi_target(
        cap, app, embeddings_per_target, fps, sample_fps=sample_fps, frame_step=frame_step,
    )

def process_video(video_path, target_embeddings, whisper_result=None, face_app=None,
                  sample_fps=None, frame_step=None):
    """
    Main processing pipeline.

    Args:
        video_path: Path to video file
        target_embeddings: List of target face embeddings
        whisper_result: WhisperX result dict (optional)
        face_app: Reuse an existing FaceAnalysis instance (optional)

    Returns:
        List of segment results
    """
    app = face_app if face_app is not None else load_face_model()
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps, total_frames, duration = _video_timing(cap)

    print(f"Video: {video_path}, FPS: {fps:.1f}, Duration: {duration:.1f}s, Frames: {total_frames}")

    results = []

    if whisper_result is not None:
        for seg in whisper_result.get("segments", []):
            seg_result = process_segment(
                cap, app, target_embeddings, seg, fps
            )
            results.append(seg_result)
    else:
        sf, st = sample_fps, frame_step
        if sf is None and st is None:
            sf = float(getattr(config, "VIDEO_SAMPLE_FPS", 1.0) or 1.0)
        rows_mt = _collect_fixed_timeline_single_target(
            cap, app, [target_embeddings], fps, sample_fps=sf, frame_step=st
        )
        results = rows_mt[0]

    cap.release()
    return results


def process_segment(cap, app, target_embeddings, segment, fps):
    """
    Process a single segment (time range with text).

    Args:
        cap: OpenCV VideoCapture
        app: InsightFace model
        target_embeddings: List of target embeddings
        segment: Whisper segment dict with start, end, text
        fps: Video FPS

    Returns:
        Result dict for this segment
    """
    start = segment["start"]
    end = segment["end"]
    text = segment["text"]

    # Get middle frame of segment
    mid_time = (start + end) / 2
    frame = get_frame_at_time(cap, mid_time, fps)

    result = {
        "start": start,
        "end": end,
        "text": text,
        "target_found": False,
        "similarity": 0.0,
        "speaking": False,
        "confidence": "none"
    }

    if frame is None:
        return result

    # Detect faces
    faces = detect_faces_in_frame(app, frame)

    if not faces:
        return result

    # Match against target
    best_sim, matched_face = match_target_face(faces, target_embeddings)

    if best_sim > 0:
        result["target_found"] = True
        result["similarity"] = round(best_sim, 3)

        # Determine confidence level
        if best_sim >= config.CONFIDENCE_HIGH:
            result["confidence"] = "high"
        elif best_sim >= config.CONFIDENCE_MEDIUM:
            result["confidence"] = "medium"
        elif best_sim >= config.CONFIDENCE_LOW:
            result["confidence"] = "low"

        # Mouth motion detection
        prev_frame = get_frame_at_time(cap, max(0, mid_time - 0.1), fps)

        if prev_frame is not None:
            motion_score = mouth_motion_score(
                matched_face["bbox"], frame, prev_frame
            )
            speaking, avg_score = is_speaking([motion_score])
            result["speaking"] = speaking

    return result


def process_segment_multi_target(cap, app, embeddings_per_target, segment, fps):
    """
    One Whisper segment, one face detection pass, match each target embedding list.
    embeddings_per_target[i] is a list of ndarrays (usually one reference).
    """
    start = segment["start"]
    end = segment["end"]
    text = segment.get("text", "")

    mid_time = (start + end) / 2
    frame = get_frame_at_time(cap, mid_time, fps)
    prev_frame = get_frame_at_time(cap, max(0, mid_time - 0.1), fps)
    return _multi_target_results_for_frame(
        app, embeddings_per_target, frame, prev_frame, start, end, text,
    )


def process_video_multi_targets(
    video_path,
    embeddings_per_target,
    whisper_result=None,
    face_app=None,
    face_sim_threshold=None,
    sample_fps=None,
    frame_step=None,
):
    """
    One detection per Whisper segment, or per fixed-FPS / frame_step window.
    embeddings_per_target: list length N; each item is list of embeddings for that target.
    Provide exactly one of: whisper_result, sample_fps, frame_step (or rely on config default
    sample_fps when whisper_result is None and both are None).
    """
    old_th = config.FACE_SIM_THRESHOLD
    if face_sim_threshold is not None:
        config.FACE_SIM_THRESHOLD = face_sim_threshold
    try:
        app = face_app if face_app is not None else load_face_model()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps, total_frames, duration = _video_timing(cap)
        print(
            f"Video (multi-target): {video_path}, FPS: {fps:.1f}, "
            f"Duration: {duration:.1f}s, targets: {len(embeddings_per_target)}"
        )

        n_targets = len(embeddings_per_target)
        results_per_target = [[] for _ in range(n_targets)]

        if whisper_result is not None:
            for seg in whisper_result.get("segments", []):
                row = process_segment_multi_target(
                    cap, app, embeddings_per_target, seg, fps
                )
                for ti in range(n_targets):
                    results_per_target[ti].append(row[ti])
        else:
            sf, st = sample_fps, frame_step
            if sf is None and st is None:
                sf = float(getattr(config, "VIDEO_SAMPLE_FPS", 1.0) or 1.0)
            results_per_target = _collect_fixed_timeline_multi_target(
                cap, app, embeddings_per_target, fps, sample_fps=sf, frame_step=st
            )

        cap.release()
        return results_per_target
    finally:
        config.FACE_SIM_THRESHOLD = old_th


def scan_frames(cap, app, target_embeddings, fps):
    """
    Scan video frames without whisper (for face-only detection).

    Args:
        cap: OpenCV VideoCapture
        app: InsightFace model
        target_embeddings: List of target embeddings
        fps: Video FPS

    Returns:
        List of frame detection results
    """
    results = []
    frame_idx = 0
    prev_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        time_sec = frame_idx / fps

        # Only process every 5 frames for speed
        if frame_idx % 5 == 0:
            faces = detect_faces_in_frame(app, frame)

            best_sim, matched_face = match_target_face(faces, target_embeddings)

            is_speaking_now = False
            if best_sim > 0 and prev_frame is not None:
                motion = mouth_motion_score(matched_face["bbox"], frame, prev_frame)
                is_speaking_now, _ = is_speaking([motion])

            results.append({
                "frame": frame_idx,
                "time": round(time_sec, 2),
                "target_found": best_sim > 0,
                "similarity": round(best_sim, 3),
                "speaking": is_speaking_now
            })

        prev_frame = frame
        frame_idx += 1

    return results


def _asr_device_and_compute_type():
    """faster-whisper / CTranslate2: CUDA or CPU (no Metal backend in CTranslate2)."""
    if torch.cuda.is_available():
        return "cuda", "float16"
    return "cpu", "int8"


def _align_torch_device():
    """PyTorch alignment models: CUDA, else MPS on Apple Silicon, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def transcribe_audio(audio_path, model_name=None):
    """
    Transcribe audio using WhisperX (faster-whisper backend + wav2vec2 align).

    Args:
        audio_path: Path to audio or video file (ffmpeg decodes via load_audio)
        model_name: Whisper model name (uses config default if None)

    Returns:
        WhisperX result dict
    """
    if model_name is None:
        model_name = config.WHISPER_MODEL

    asr_device, asr_ct = _asr_device_and_compute_type()
    align_device = _align_torch_device()
    cpu_threads = max(4, (os.cpu_count() or 8))

    print(
        f"Loading WhisperX ASR: {model_name} (device={asr_device}, compute_type={asr_ct}, threads={cpu_threads})"
    )
    model = whisperx.load_model(
        model_name,
        asr_device,
        compute_type=asr_ct,
        threads=cpu_threads if asr_device == "cpu" else 4,
        vad_method="silero",
    )

    print(f"Loading audio: {audio_path}")
    audio = whisperx.load_audio(str(audio_path))
    batch_size = 16 if asr_device == "cuda" else 4
    print("Transcribing...")
    result = model.transcribe(audio, batch_size=batch_size)

    print(f"Aligning with PyTorch device={align_device} (MPS/CUDA when available)")
    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=align_device,
        )
        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            align_device,
            return_char_alignments=False,
        )
    except Exception as e:
        if align_device != "cpu":
            print(f"Warning: Alignment on {align_device} failed ({e}); retrying on CPU")
            try:
                model_a, metadata = whisperx.load_align_model(
                    language_code=result["language"],
                    device="cpu",
                )
                result = whisperx.align(
                    result["segments"],
                    model_a,
                    metadata,
                    audio,
                    "cpu",
                    return_char_alignments=False,
                )
            except Exception as e2:
                print(f"Warning: Alignment failed: {e2}")
        else:
            print(f"Warning: Alignment failed: {e}")

    return result
