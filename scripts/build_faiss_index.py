#!/usr/bin/env python3
"""
Offline semantic index: one embedding per video from library_index.json (search_text),
L2-normalize, FAISS IndexFlatIP (cosine similarity).

Writes next to library_index.json:
  {stem}.faiss
  {stem}.embed_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description="Build FAISS sidecar for library_index.json")
    ap.add_argument("--library-index", type=Path, required=True, help="library_index.json from build_library_index.py")
    ap.add_argument(
        "--model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Sentence-Transformers model id (multilingual default)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Encode batch size (reduce on low VRAM/CPU RAM)",
    )
    args = ap.parse_args()

    idx_path = args.library_index.resolve()
    if not idx_path.is_file():
        print(f"Not found: {idx_path}", file=sys.stderr)
        return 1

    try:
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print("Install: pip install faiss-cpu sentence-transformers torch", file=sys.stderr)
        print(str(e), file=sys.stderr)
        return 1

    data = json.loads(idx_path.read_text(encoding="utf-8"))
    videos: list[dict[str, Any]] = data.get("videos") or []
    if not videos:
        print("No videos in index", file=sys.stderr)
        return 1

    texts: list[str] = []
    ids: list[str] = []
    for v in videos:
        blob = (v.get("search_text") or "").strip()
        texts.append(blob if blob else (v.get("summary_snippet") or ""))
        ids.append(str(v.get("id", "")))

    model = SentenceTransformer(args.model)
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if emb.dtype != np.float32:
        emb = emb.astype(np.float32)
    dim = emb.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    stem = idx_path.stem  # library_index
    parent = idx_path.parent
    faiss_path = parent / f"{stem}.faiss"
    meta_path = parent / f"{stem}.embed_meta.json"

    faiss.write_index(index, str(faiss_path))

    meta = {
        "library_index_path": str(idx_path),
        "faiss_path": str(faiss_path),
        "model": args.model,
        "dim": dim,
        "num_vectors": len(ids),
        "video_ids": ids,
        "note": "Vectors are L2-normalized; inner product = cosine similarity.",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {faiss_path} and {meta_path} ({len(ids)} vectors, dim={dim})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
