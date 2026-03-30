"""
Configuration for interrogation speaker detection system.
"""

# InsightFace model pack: buffalo_l (stronger det+rec) vs buffalo_s (lighter)
FACE_MODEL_PACK = "buffalo_l"
# Detection sensitivity (lower = more recalls, more false positives)
FACE_DET_THRESH = 0.35
# Larger input helps small / profile faces; must match prepare() det_size
FACE_DET_SIZE = (960, 960)

# Face matching threshold
FACE_SIM_THRESHOLD = 0.45  # Minimum cosine similarity to match target face

# Mouth motion threshold (for speaking detection)
MOUTH_MOTION_THRESHOLD = 0.03  # Frame difference normalized to 0-1

# Minimum face size in pixels (smaller faces are ignored)
MIN_FACE_SIZE = 30

# Whisper model to use (WhisperX / faster-whisper names, e.g. large-v3)
WHISPER_MODEL = "large-v3"

# Frame sampling interval for mouth detection
MOUTH_DETECTION_FRAME_SKIP = 2  # Check every N frames

# Video frame rate (used if OpenCV can't read fps)
DEFAULT_FPS = 30

# When not using Whisper: uniform temporal sampling (Hz)
VIDEO_SAMPLE_FPS = 1.0

# Output confidence levels
CONFIDENCE_HIGH = 0.60  # Very likely
CONFIDENCE_MEDIUM = 0.45  # Likely
CONFIDENCE_LOW = 0.35  # Possible but uncertain

# Multi-angle matching
USE_MULTI_ANGLE_MATCHING = True  # Use best match from multiple target embeddings
