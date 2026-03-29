#!/usr/bin/env python3
"""
Verify detection results by extracting frames for manual review.

Usage:
    python verify.py video.mp4 results.json output_dir
"""

import cv2
import json
import sys
import os
import argparse
from pathlib import Path


def extract_verification_frames(video_path, results_path, output_dir, num_samples=30):
    """
    Extract frames from video for manual verification.

    Creates:
        output_dir/
            frame_0001.jpg  (with bbox overlay)
            frame_0001.txt  (segment info)
            ...
    """

    with open(results_path) as f:
        results = json.load(f)

    segments = results.get("segments", [])

    if not segments:
        print("No segments found in results.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Select frames to extract
    # - Prefer segments with target_found
    # - Mix of speaking/not_speaking
    # - Cover different similarity levels

    speaking_segs = [s for s in segments if s.get("target_found") and s.get("speaking")]
    present_segs = [s for s in segments if s.get("target_found") and not s.get("speaking")]
    absent_segs = [s for s in segments if not s.get("target_found")]

    samples = []

    # Sample from each category
    import random
    random.seed(42)  # Reproducible

    for cat_segs, name in [(speaking_segs, "speaking"), (present_segs, "present"), (absent_segs, "absent")]:
        if not cat_segs:
            continue
        n = min(num_samples // 3, len(cat_segs))
        samples.extend(random.sample(cat_segs, n))

    random.shuffle(samples)
    samples = samples[:num_samples]

    print(f"Extracting {len(samples)} verification frames...")

    for i, seg in enumerate(samples):
        mid_time = (seg["start"] + seg["end"]) / 2

        cap.set(cv2.CAP_PROP_POS_MSEC, mid_time * 1000)
        ret, frame = cap.read()

        if not ret:
            continue

        # Draw bbox if available
        if seg.get("bbox") and seg.get("target_found"):
            x1, y1, x2, y2 = [int(v) for v in seg["bbox"]]
            if seg.get("speaking"):
                color = (0, 255, 0)
            else:
                color = (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Save frame
        frame_path = os.path.join(output_dir, f"frame_{i:04d}.jpg")
        cv2.imwrite(frame_path, frame)

        # Save info
        info_path = os.path.join(output_dir, f"frame_{i:04d}.txt")
        with open(info_path, "w") as f:
            f.write(f"Time: {seg['start']:.2f}s - {seg['end']:.2f}s\n")
            f.write(f"Text: {seg.get('text', '')}\n")
            f.write(f"Target Found: {seg.get('target_found', False)}\n")
            f.write(f"Similarity: {seg.get('similarity', 0):.3f}\n")
            f.write(f"Speaking: {seg.get('speaking', False)}\n")
            f.write(f"Confidence: {seg.get('confidence', 'none')}\n")

    cap.release()

    # Create summary
    summary_path = os.path.join(output_dir, "_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Verification Summary\n")
        f.write(f"=" * 40 + "\n\n")
        f.write(f"Video: {video_path}\n")
        f.write(f"Total segments: {len(segments)}\n")
        f.write(f"Target present: {len([s for s in segments if s.get('target_found')])}\n")
        f.write(f"Speaking: {len(speaking_segs)}\n")
        f.write(f"Present but not speaking: {len(present_segs)}\n")
        f.write(f"Target not found: {len(absent_segs)}\n")
        f.write(f"\nExtracted {len(samples)} sample frames for review.\n")
        f.write(f"\nReview instructions:\n")
        f.write(f"1. Look at each frame_XXXX.jpg\n")
        f.write(f"2. Read the corresponding frame_XXXX.txt\n")
        f.write(f"3. Compare your observation with the system output\n")
        f.write(f"4. Mark as correct or incorrect\n")

    print(f"\nDone! {len(samples)} frames extracted to: {output_dir}")
    print(f"Review: {summary_path}")


def compute_metrics(results_path, ground_truth_path=None):
    """
    Compute metrics from results.

    If ground_truth_path provided, compute accuracy vs manual labels.
    Otherwise, just print summary statistics.
    """

    with open(results_path) as f:
        results = json.load(f)

    segments = results.get("segments", [])
    total = len(segments)

    if total == 0:
        print("No segments to analyze.")
        return

    present = [s for s in segments if s.get("target_found")]
    speaking = [s for s in segments if s.get("speaking")]

    print(f"\n{'='*50}")
    print("Detection Summary")
    print(f"{'='*50}")
    print(f"Total segments: {total}")
    print(f"Target present: {len(present)} ({len(present)/total*100:.1f}%)")
    print(f"Speaking: {len(speaking)} ({len(speaking)/total*100:.1f}%)")
    print(f"Present but not speaking: {len(present) - len(speaking)}")

    # Similarity distribution
    if present:
        sims = [s.get("similarity", 0) for s in present]
        print(f"\nSimilarity stats (for detected segments):")
        print(f"  Min: {min(sims):.3f}")
        print(f"  Max: {max(sims):.3f}")
        print(f"  Avg: {sum(sims)/len(sims):.3f}")

    # Confidence breakdown
    confidence_counts = {}
    for s in segments:
        c = s.get("confidence", "none")
        confidence_counts[c] = confidence_counts.get(c, 0) + 1

    print(f"\nConfidence breakdown:")
    for c in ["high", "medium", "low", "none"]:
        if c in confidence_counts:
            print(f"  {c}: {confidence_counts[c]}")

    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description="Verify detection results")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("results", help="JSON results file")
    parser.add_argument("--output-dir", "-o", default="verification_frames",
                        help="Directory for extracted frames")
    parser.add_argument("--num-samples", "-n", type=int, default=30,
                        help="Number of frames to extract")
    parser.add_argument("--metrics-only", "-m", action="store_true",
                        help="Only print metrics, don't extract frames")

    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: Video not found: {args.video}")
        sys.exit(1)

    if not os.path.exists(args.results):
        print(f"Error: Results file not found: {args.results}")
        sys.exit(1)

    # Always print metrics
    compute_metrics(args.results)

    # Extract frames if requested
    if not args.metrics_only:
        extract_verification_frames(args.video, args.results,
                                   args.output_dir, args.num_samples)


if __name__ == "__main__":
    main()
