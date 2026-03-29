"""
Core processing logic for interrogation speaker detection.
"""

import cv2
import numpy as np
import torch
import whisperx
from insightface.app import FaceAnalysis
from pathlib import Path

import config


def load_face_model():
    """Load InsightFace model."""
    app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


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

        faces = app.get(img)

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


def process_video(video_path, target_embeddings, whisper_result=None):
    """
    Main processing pipeline.

    Args:
        video_path: Path to video file
        target_embeddings: List of target face embeddings
        whisper_result: WhisperX result dict (optional)

    Returns:
        List of segment results
    """
    app = load_face_model()
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"Video: {video_path}, FPS: {fps:.1f}, Duration: {duration:.1f}s, Frames: {total_frames}")

    results = []

    if whisper_result is not None:
        # Process each whisper segment
        for seg in whisper_result.get("segments", []):
            seg_result = process_segment(
                cap, app, target_embeddings, seg, fps
            )
            results.append(seg_result)
    else:
        # No whisper: scan video frames directly
        results = scan_frames(cap, app, target_embeddings, fps)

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


def transcribe_audio(audio_path, model_name=None):
    """
    Transcribe audio using WhisperX.

    Args:
        audio_path: Path to audio file (or video file)
        model_name: Whisper model name (uses config default if None)

    Returns:
        WhisperX result dict
    """
    if model_name is None:
        model_name = config.WHISPER_MODEL

    print(f"Loading Whisper model: {model_name}")
    model = whisperx.load_model(model_name, "cpu")

    print(f"Transcribing: {audio_path}")
    result = model.transcribe(audio_path)

    # Align timestamps
    try:
        model_a, metadata = whisperx.load_align_model(language_code=result["language"])
        result = whisperx.align(result["segments"], model_a, metadata, audio_path, "cpu")
    except Exception as e:
        print(f"Warning: Alignment failed: {e}")

    return result
