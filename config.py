"""
Configuration for interrogation speaker detection system.
"""

# Face matching threshold
FACE_SIM_THRESHOLD = 0.45  # Minimum cosine similarity to match target face

# Mouth motion threshold (for speaking detection)
MOUTH_MOTION_THRESHOLD = 0.03  # Frame difference normalized to 0-1

# Minimum face size in pixels (smaller faces are ignored)
MIN_FACE_SIZE = 30

# Whisper model to use
WHISPER_MODEL = "small"  # Options: tiny, base, small, medium, large

# Frame sampling interval for mouth detection
MOUTH_DETECTION_FRAME_SKIP = 2  # Check every N frames

# Video frame rate (used if OpenCV can't read fps)
DEFAULT_FPS = 30

# Output confidence levels
CONFIDENCE_HIGH = 0.60  # Very likely
CONFIDENCE_MEDIUM = 0.45  # Likely
CONFIDENCE_LOW = 0.35  # Possible but uncertain

# Multi-angle matching
USE_MULTI_ANGLE_MATCHING = True  # Use best match from multiple target embeddings
