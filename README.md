# Interrogation Speaker Detection

Detect whether a target person is speaking in interrogation/interview videos, using face embedding matching and audio transcription.

## Features

- **Face embedding matching** using InsightFace (ArcFace buffalo_s)
- **Multi-angle support** - provide multiple reference photos to handle side views and distance shots
- **Speaking detection** via mouth motion analysis
- **Whisper transcription** for text output (optional)
- **CPU-friendly** - runs without GPU (tested on CPU inference)

## Installation

```bash
pip install -r requirements.txt
```

First run will automatically download the InsightFace and Whisper models.

## Usage

### Basic (face detection only, no audio)

```bash
python main.py --video interview.mp4 --target suspect.jpg
```

### With Whisper transcription

```bash
python main.py --video interview.mp4 --target suspect.jpg --whisper-model small
```

### Multiple target angles (recommended)

```bash
python main.py --video interview.mp4 \
    --target front.jpg \
    --target side.jpg \
    --target distance.jpg
```

### Full options

```bash
python main.py \
    --video interview.mp4 \
    --target suspect.jpg \
    --output results.json \
    --face-threshold 0.45 \
    --mouth-threshold 0.03 \
    --whisper-model small
```

## Output Format

```json
{
  "video": "interview.mp4",
  "targets": ["suspect.jpg"],
  "config": {
    "face_threshold": 0.45,
    "mouth_threshold": 0.03,
    "whisper_model": "small"
  },
  "segments": [
    {
      "start": 12.5,
      "end": 18.3,
      "text": "那天晚上我确实去过现场",
      "target_found": true,
      "similarity": 0.72,
      "speaking": true,
      "confidence": "high"
    },
    {
      "start": 18.4,
      "end": 22.1,
      "text": "我不记得具体时间了",
      "target_found": true,
      "similarity": 0.65,
      "speaking": false,
      "confidence": "medium"
    }
  ]
}
```

Field descriptions:
- `target_found`: whether the target face was detected in this segment
- `similarity`: cosine similarity score (0-1)
- `speaking`: whether mouth motion detected (meaning target is actively speaking)
- `confidence`: "high" (>0.60), "medium" (>0.45), "low" (>0.35), or "none"

## How It Works

```
1. Target face(s) → InsightFace embedding extraction (multi-angle stored)
2. Video frames → Face detection at Whisper segment timestamps
3. Detected faces → Matched against target embedding (max cosine similarity)
4. Matched faces → Mouth motion detection (frame difference analysis)
5. Output → Segments with target_found, similarity, speaking, confidence
```

## Best Practices

### Target Photo Quality

- Use **multiple angles** (front + side views) to handle different camera angles
- **Close-up photos** work better than distant ones
- **Clear, well-lit** images improve detection accuracy
- Avoid photos where the face is partially occluded

### Threshold Tuning

| Scenario | Face Threshold | Mouth Threshold |
|----------|---------------|----------------|
| Clear close-up video | 0.50 | 0.03 |
| Variable distance shots | 0.45 | 0.03 |
| Low quality / distant | 0.40 | 0.02 |

### Whisper Models

| Model | CPU Speed | Accuracy | RAM Usage |
|-------|-----------|----------|-----------|
| tiny | ~1x realtime | Low | ~1GB |
| small | ~2-3x realtime | Medium | ~2GB |
| medium | ~5-10x realtime | High | ~5GB |

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Input                             │
│  Video + Target Face Image(s)                      │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│            Step 1: Target Embedding                 │
│            InsightFace ArcFace (512-d)              │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│            Step 2: Whisper Transcription           │
│            (Optional, for text output)             │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│            Step 3: Per-Segment Detection            │
│  - Extract frame at segment midpoint                │
│  - Detect all faces in frame                       │
│  - Match against target (max cosine sim)           │
│  - Mouth motion detection if matched               │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│                    Output                           │
│  Segments with speaker detection results           │
└─────────────────────────────────────────────────────┘
```

## License

Apache License 2.0 - See LICENSE file for details.
