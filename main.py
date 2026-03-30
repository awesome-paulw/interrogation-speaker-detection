#!/usr/bin/env python3
"""
Interrogation Speaker Detection - Main Entry Point

Usage:
    # With Whisper transcription
    python main.py --video video.mp4 --target face.jpg --output results.json

    # Face detection only (no transcription)
    python main.py --video video.mp4 --target face.jpg --no-whisper

    # Multiple target angles
    python main.py --video video.mp4 --target face1.jpg --target face2.jpg --output results.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

import config
from processor import (
    load_face_model,
    extract_target_embeddings,
    process_video,
    transcribe_audio,
)


def main():
    parser = argparse.ArgumentParser(
        description="Detect target speaker in interrogation video"
    )
    parser.add_argument(
        "--video", "-v", required=True,
        help="Path to video file"
    )
    parser.add_argument(
        "--target", "-t", action="append", required=True,
        help="Path to target face image(s). Use multiple times for multi-angle."
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path (prints to stdout if not specified)"
    )
    parser.add_argument(
        "--no-whisper",
        action="store_true",
        help="Skip Whisper transcription (face detection only)"
    )
    parser.add_argument(
        "--whisper-model",
        default=config.WHISPER_MODEL,
        help="WhisperX / faster-whisper model id (default: %(default)s), e.g. large-v3",
    )
    parser.add_argument(
        "--face-threshold", "-ft",
        type=float, default=config.FACE_SIM_THRESHOLD,
        help=f"Face similarity threshold (default: {config.FACE_SIM_THRESHOLD})"
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=None,
        help="With --no-whisper: samples per second (default: config.VIDEO_SAMPLE_FPS)",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="With --no-whisper: process every Nth frame (overrides --sample-fps if both set)",
    )
    parser.add_argument(
        "--mouth-threshold", "-mt",
        type=float, default=config.MOUTH_MOTION_THRESHOLD,
        help=f"Mouth motion threshold (default: {config.MOUTH_MOTION_THRESHOLD})"
    )

    args = parser.parse_args()

    # Override config thresholds
    if args.face_threshold:
        config.FACE_SIM_THRESHOLD = args.face_threshold
    if args.mouth_threshold:
        config.MOUTH_MOTION_THRESHOLD = args.mouth_threshold
    if args.whisper_model:
        config.WHISPER_MODEL = args.whisper_model

    video_path = Path(args.video)
    target_paths = [Path(p) for p in args.target]

    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    for tp in target_paths:
        if not tp.exists():
            print(f"Error: Target image not found: {tp}")
            sys.exit(1)

    print("=" * 50)
    print("Interrogation Speaker Detection")
    print("=" * 50)
    print(f"Video: {video_path}")
    print(f"Target images: {target_paths}")
    print(f"Face threshold: {config.FACE_SIM_THRESHOLD}")
    print(f"Mouth threshold: {config.MOUTH_MOTION_THRESHOLD}")
    print(f"Whisper: {'disabled' if args.no_whisper else config.WHISPER_MODEL}")
    if args.no_whisper:
        if args.sample_fps is not None and args.frame_step is not None:
            print("Error: use only one of --sample-fps and --frame-step", file=sys.stderr)
            sys.exit(1)
        if args.frame_step is not None:
            print(f"Fixed timeline: frame_step={args.frame_step}")
        else:
            sf = args.sample_fps if args.sample_fps is not None else config.VIDEO_SAMPLE_FPS
            print(f"Fixed timeline: sample_fps={sf}")
    print("=" * 50)

    # Step 1: Load face model and extract target embeddings
    print("\n[1/3] Loading face model...")
    app = load_face_model()

    print(f"Extracting embeddings from {len(target_paths)} target image(s)...")
    target_embeddings = extract_target_embeddings(app, target_paths)

    if not target_embeddings:
        print("Error: Could not extract any face embeddings from target images.")
        sys.exit(1)

    print(f"Successfully extracted {len(target_embeddings)} embedding(s).")

    # Step 2: Transcribe (optional)
    whisper_result = None
    if not args.no_whisper:
        print(f"\n[2/3] Transcribing audio with Whisper ({config.WHISPER_MODEL})...")
        try:
            whisper_result = transcribe_audio(str(video_path), config.WHISPER_MODEL)
            print(f"Transcribed {len(whisper_result.get('segments', []))} segments.")
        except Exception as e:
            print(f"Warning: Whisper transcription failed: {e}")
            print("Falling back to face-only detection.")
            whisper_result = None

    # Step 3: Process video
    print(f"\n[3/3] Processing video...")
    sf_kw = {}
    if whisper_result is None:
        if args.frame_step is not None:
            sf_kw["frame_step"] = args.frame_step
        elif args.sample_fps is not None:
            sf_kw["sample_fps"] = args.sample_fps
    results = process_video(
        str(video_path),
        target_embeddings,
        whisper_result,
        sample_fps=sf_kw.get("sample_fps"),
        frame_step=sf_kw.get("frame_step"),
    )

    # Summary
    total_segments = len(results)
    if whisper_result:
        speaking_segments = [r for r in results if r.get("target_found") and r.get("speaking")]
        target_present = [r for r in results if r.get("target_found")]
        print(f"\nResults: {len(speaking_segments)}/{len(target_present)} segments with target speaking")
    else:
        speaking_frames = [r for r in results if r.get("target_found") and r.get("speaking")]
        target_frames = [r for r in results if r.get("target_found")]
        print(f"\nResults: {len(speaking_frames)}/{len(target_frames)} frames with target speaking")

    # Output
    output = {
        "video": str(video_path),
        "targets": [str(t) for t in target_paths],
        "config": {
            "face_threshold": config.FACE_SIM_THRESHOLD,
            "mouth_threshold": config.MOUTH_MOTION_THRESHOLD,
            "whisper_model": config.WHISPER_MODEL if whisper_result else None,
            "sample_fps": (
                args.sample_fps
                if whisper_result is None and args.frame_step is None and args.sample_fps is not None
                else (
                    float(config.VIDEO_SAMPLE_FPS)
                    if whisper_result is None and args.frame_step is None
                    else None
                )
            ),
            "frame_step": (args.frame_step if whisper_result is None else None),
        },
        "segments": results
    }

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to: {args.output}")
    else:
        print(json.dumps(output, ensure_ascii=False, indent=2))

    return output


if __name__ == "__main__":
    main()
