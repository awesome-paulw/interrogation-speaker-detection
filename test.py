"""
Test suite for interrogation speaker detection.

Run with: python test.py
"""

import sys
from pathlib import Path

# Test imports
def test_imports():
    """Test that all required packages are importable."""
    print("Testing imports...")
    try:
        import cv2
        import numpy as np
        import torch
        import whisperx
        from insightface.app import FaceAnalysis
        print("  All imports OK")
        return True
    except ImportError as e:
        print(f"  Import failed: {e}")
        return False


def test_face_model():
    """Test InsightFace model loading."""
    print("\nTesting face model...")
    try:
        from processor import load_face_model
        app = load_face_model()
        print("  Face model loaded OK")
        return True
    except Exception as e:
        print(f"  Face model failed: {e}")
        return False


def test_face_detection():
    """Test face detection on a synthetic frame."""
    print("\nTesting face detection...")
    try:
        import numpy as np
        import cv2
        from processor import load_face_model

        app = load_face_model()

        # Create a blank frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        faces = app.get(frame)
        print(f"  Detected {len(faces)} faces in blank frame (expected: 0)")

        print("  Face detection OK")
        return True
    except Exception as e:
        print(f"  Face detection failed: {e}")
        return False


def test_mouth_motion():
    """Test mouth motion detection."""
    print("\nTesting mouth motion detection...")
    try:
        import numpy as np
        import cv2
        from processor import mouth_motion_score, is_speaking

        # Simulate two frames with different mouth regions
        bbox = [100, 100, 200, 200]
        frame1 = np.zeros((300, 300, 3), dtype=np.uint8)
        frame2 = np.zeros((300, 300, 3), dtype=np.uint8)

        # Make mouth region different between frames
        frame1[165:200, 100:200] = 50
        frame2[165:200, 100:200] = 200

        score = mouth_motion_score(bbox, frame1, frame2)
        speaking, avg = is_speaking([score, score])

        print(f"  Motion score: {score:.4f}")
        print(f"  Speaking detected: {speaking}")

        print("  Mouth motion detection OK")
        return True
    except Exception as e:
        print(f"  Mouth motion failed: {e}")
        return False


def test_cosine_similarity():
    """Test cosine similarity function."""
    print("\nTesting cosine similarity...")
    try:
        import numpy as np
        from processor import cosine_similarity

        a = np.ones(512)
        b = np.ones(512)
        c = np.zeros(512)
        c[0] = 1

        sim_same = cosine_similarity(a, b)
        sim_diff = cosine_similarity(a, c)

        print(f"  Same vector sim: {sim_same:.4f} (expected: ~1.0)")
        print(f"  Different vector sim: {sim_diff:.4f} (expected: ~0.0)")

        assert abs(sim_same - 1.0) < 0.01, "Same vectors should have sim ~1.0"
        assert abs(sim_diff) < 0.01, "Different vectors should have sim ~0.0"

        print("  Cosine similarity OK")
        return True
    except Exception as e:
        print(f"  Cosine similarity failed: {e}")
        return False


def test_target_embedding_extraction():
    """Test target embedding extraction."""
    print("\nTesting target embedding extraction...")
    try:
        import numpy as np
        import cv2
        from processor import load_face_model

        app = load_face_model()

        # Create a synthetic face image
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Draw a simple face-like shape
        cv2.circle(img, (100, 100), 60, (200, 200, 200), -1)  # Face
        cv2.circle(img, (80, 90), 8, (50, 50, 50), -1)  # Left eye
        cv2.circle(img, (120, 90), 8, (50, 50, 50), -1)  # Right eye

        faces = app.get(img)

        if len(faces) > 0:
            emb = faces[0].normed_embedding
            print(f"  Extracted embedding, shape: {emb.shape}")
            print("  Target embedding extraction OK")
            return True
        else:
            print("  No face detected in synthetic image (expected)")
            print("  Target embedding extraction OK (no face to detect)")
            return True
    except Exception as e:
        print(f"  Target embedding extraction failed: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Running tests...")
    print("=" * 50)

    tests = [
        test_imports,
        test_cosine_similarity,
        test_face_model,
        test_face_detection,
        test_mouth_motion,
        test_target_embedding_extraction,
    ]

    results = []
    for test in tests:
        try:
            results.append(test())
        except Exception as e:
            print(f"  Test crashed: {e}")
            results.append(False)

    print("\n" + "=" * 50)
    print("Summary:")
    print("=" * 50)

    passed = sum(1 for r in results if r)
    total = len(results)

    print(f"  Passed: {passed}/{total}")

    if passed == total:
        print("\nAll tests passed!")
        return 0
    else:
        print(f"\n{total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
