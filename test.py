"""
Test suite for interrogation speaker detection.

Run with:
  python test.py                    # imports + InsightFace smoke (slow, needs weights)
  python test.py --unittest-only    # fast: timeline / GT / associate / CLI smoke (see tests/)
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

        # Match insightface normed_embedding: unit L2 norm; cosine_similarity is dot product.
        rng = np.random.default_rng(0)
        a = rng.standard_normal(512).astype(np.float64)
        a = a / np.linalg.norm(a)
        b = a.copy()
        c = rng.standard_normal(512).astype(np.float64)
        c = c / np.linalg.norm(c)
        # Orthogonalize c against a so dot(a,c) ~ 0
        c = c - np.dot(c, a) * a
        c = c / (np.linalg.norm(c) + 1e-12)

        sim_same = cosine_similarity(a, b)
        sim_orth = cosine_similarity(a, c)

        print(f"  Same unit vector dot: {sim_same:.4f} (expected: ~1.0)")
        print(f"  Orthogonal unit vector dot: {sim_orth:.4f} (expected: ~0.0)")

        assert abs(sim_same - 1.0) < 1e-5, "Same unit vectors should have dot ~1.0"
        assert abs(sim_orth) < 0.02, "Orthogonal unit vectors should have dot ~0.0"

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


def run_unittest_suite() -> int:
    """Fast dev tests (no full face pipeline required for most cases)."""
    import subprocess

    root = Path(__file__).resolve().parent
    return subprocess.call(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(root),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--unittest-only":
        sys.exit(run_unittest_suite())
    sys.exit(run_all_tests())
