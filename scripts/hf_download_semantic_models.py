#!/usr/bin/env python3
"""
Pre-download Hugging Face weights for semantic_vlm (no token required for these public repos).

  .venv/bin/python scripts/hf_download_semantic_models.py

Resume is automatic; re-run until all snapshots report complete (no huge *.incomplete in blobs).
Cache default: ~/.cache/huggingface/hub
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="*",
        default=[
            "microsoft/Florence-2-base",
            "HuggingFaceTB/SmolVLM-Instruct",
        ],
    )
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    for mid in args.models:
        print(f"\n=== {mid} ===", flush=True)
        path = snapshot_download(mid)
        print(f"OK -> {path}", flush=True)
    print("\nAll requested snapshots finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
