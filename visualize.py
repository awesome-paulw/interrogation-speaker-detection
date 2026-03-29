#!/usr/bin/env python3
"""
Visualize speaker detection results on video.

Usage:
    python visualize.py video.mp4 results.json output.mp4
"""

import cv2
import json
import sys
import argparse


def visualize(video_path, results_path, output_path, annotate_text=True):
    """
    Draw bounding boxes on video frames based on detection results.

    Colors:
        Green: Target is speaking
        Yellow: Target present but not speaking
        Red: Low confidence match
    """

    with open(results_path) as f:
        results = json.load(f)

    segments = results.get("segments", [])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Build time -> segment mapping
    # Use midpoint of each segment
    seg_map = {}
    for seg in segments:
        mid_time = (seg["start"] + seg["end"]) / 2
        seg_map[mid_time] = seg

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / fps

        # Find nearest segment (within 2 seconds)
        nearest_seg = None
        nearest_dist = float('inf')
        for t, seg in seg_map.items():
            dist = abs(t - current_time)
            if dist < nearest_dist and dist < 2.0:
                nearest_dist = dist
                nearest_seg = seg

        if nearest_seg and nearest_seg.get("target_found"):
            bbox = nearest_seg.get("bbox")

            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = [int(v) for v in bbox]
            else:
                # Default box if no bbox stored
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = int(w * 0.3), int(h * 0.3), int(w * 0.7), int(h * 0.8)

            similarity = nearest_seg.get("similarity", 0)
            speaking = nearest_seg.get("speaking", False)
            confidence = nearest_seg.get("confidence", "none")

            # Color based on state
            if speaking:
                color = (0, 255, 0)  # Green
                status = "Speaking"
            elif confidence in ("high", "medium"):
                color = (0, 255, 255)  # Yellow
                status = "Present"
            else:
                color = (0, 128, 255)  # Orange
                status = "Uncertain"

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"{status} ({similarity:.2f})"
            if annotate_text:
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Draw transcript text at bottom
            if nearest_seg.get("text") and annotate_text:
                text = nearest_seg["text"][:80]
                text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (10, height - text_size[1] - 30),
                           (width - 10, height - 10), (0, 0, 0), -1)
                cv2.putText(frame, text, (15, height - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            progress = current_time / duration * 100 if duration > 0 else 0
            print(f"\rProcessing: {progress:.1f}% ({frame_idx}/{total_frames} frames)", end="")

    cap.release()
    out.release()
    print(f"\nSaved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize detection results on video")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("results", help="JSON results file")
    parser.add_argument("output", help="Output video file")
    parser.add_argument("--no-text", action="store_true",
                        help="Don't draw text labels")

    args = parser.parse_args()

    visualize(args.video, args.results, args.output, not args.no_text)


if __name__ == "__main__":
    main()
