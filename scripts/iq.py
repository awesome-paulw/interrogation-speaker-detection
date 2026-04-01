#!/usr/bin/env python3
"""
Unified CLI for interrogation-video retrieval & joins (Florence + Whisper + ReID exports).

Designed for humans and for Cursor agents: one entrypoint, subcommands, stable JSON out.

Examples:
  python scripts/iq.py window --start-sec 100 --end-sec 400 --out-json /tmp/slice.json
  python scripts/iq.py person-dialogue --out-json sample/eval_out/person_dialogue_florence_whisper.json
  python scripts/iq.py library-index --config demo/library_config.example.json --out sample/eval_out/library_index.json
  python scripts/iq.py faiss-index --library-index sample/eval_out/library_index.json
  python scripts/iq.py cross-compare
  python scripts/iq.py artifacts
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    lo, hi = max(a0, b0), min(a1, b1)
    return max(0.0, hi - lo)


def cmd_window(args: argparse.Namespace) -> int:
    flo = Path(args.florence_evidence).resolve()
    w = Path(args.whisper).resolve()
    t0, t1 = float(args.start_sec), float(args.end_sec)
    if t1 < t0:
        t0, t1 = t1, t0

    fdata = json.loads(flo.read_text(encoding="utf-8"))
    wdata = json.loads(w.read_text(encoding="utf-8"))
    duration = float(fdata.get("duration_sec") or 0.0)

    buckets_out: list[dict[str, Any]] = []
    for b in fdata.get("buckets") or []:
        sem = b.get("semantic") or {}
        s0 = float(b.get("segment_start_sec", b.get("t_sample", 0)))
        s1 = float(b.get("segment_end_sec", b.get("t_sample", 0)))
        if s1 < s0:
            s0, s1 = s1, s0
        ov = _overlap(t0, t1, s0, s1)
        if ov <= 0:
            continue
        buckets_out.append(
            {
                "index": b.get("index"),
                "scene_index": b.get("scene_index"),
                "segment_start_sec": s0,
                "segment_end_sec": s1,
                "overlap_sec": round(ov, 4),
                "t_sample": b.get("t_sample"),
                "scene": (sem.get("scene") or "").strip(),
                "visibility": sem.get("visibility"),
                "count_estimate": sem.get("count_estimate"),
            }
        )

    segs_out: list[dict[str, Any]] = []
    for s in wdata.get("segments") or []:
        w0, w1 = float(s["start"]), float(s["end"])
        if w1 < w0:
            w0, w1 = w1, w0
        ov = _overlap(t0, t1, w0, w1)
        if ov <= 0:
            continue
        segs_out.append(
            {
                "start": w0,
                "end": w1,
                "overlap_sec": round(ov, 4),
                "text": (s.get("text") or "").strip(),
            }
        )

    payload = {
        "query": {"start_sec": t0, "end_sec": t1},
        "video": fdata.get("video"),
        "duration_sec": duration,
        "florence_evidence": str(flo),
        "whisper_cache": str(w),
        "florence_buckets_in_window": buckets_out,
        "whisper_segments_in_window": segs_out,
        "note": "Whisper is full audio in that time range, not speaker-diarized.",
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out_json}", file=sys.stderr)
    else:
        print(text)
    return 0


def cmd_person_dialogue(args: argparse.Namespace) -> int:
    script = ROOT / "scripts" / "person_dialogue_from_evidence.py"
    cmd = [
        sys.executable,
        str(script),
        "--reid-json",
        str(Path(args.reid_json).resolve()),
        "--out-json",
        str(Path(args.out_json).resolve()),
    ]
    if args.florence_evidence:
        cmd += ["--florence-evidence", str(Path(args.florence_evidence).resolve())]
    if args.whisper:
        cmd += ["--whisper-cache", str(Path(args.whisper).resolve())]
    if args.fusion_reid_threshold is not None:
        cmd += ["--fusion-reid-threshold", str(args.fusion_reid_threshold)]
    if args.fusion_face_threshold is not None:
        cmd += ["--fusion-face-threshold", str(args.fusion_face_threshold)]
    return subprocess.call(cmd)


def cmd_cross_compare(args: argparse.Namespace) -> int:
    script = ROOT / "scripts" / "cross_compare_florence_whisper.py"
    cmd = [
        sys.executable,
        str(script),
        "--florence-evidence",
        str(Path(args.florence_evidence).resolve()),
        "--whisper-cache",
        str(Path(args.whisper).resolve()),
        "--out-json",
        str(Path(args.out_json).resolve()),
    ]
    return subprocess.call(cmd)


def cmd_library_index(args: argparse.Namespace) -> int:
    script = ROOT / "scripts" / "build_library_index.py"
    cmd = [sys.executable, str(script), "--out", str(Path(args.out).resolve())]
    if args.config:
        cmd += ["--config", str(Path(args.config).resolve())]
    if args.scan_folder:
        cmd += ["--scan-folder", str(Path(args.scan_folder).resolve())]
    if args.artifacts_dir:
        cmd += ["--artifacts-dir", str(Path(args.artifacts_dir).resolve())]
    if args.recursive:
        cmd.append("--recursive")
    if args.scan_config_out:
        cmd += ["--scan-config-out", str(Path(args.scan_config_out).resolve())]
    if args.max_chars_each is not None:
        cmd += ["--max-chars-each", str(args.max_chars_each)]
    return subprocess.call(cmd)


def cmd_faiss_index(args: argparse.Namespace) -> int:
    script = ROOT / "scripts" / "build_faiss_index.py"
    cmd = [
        sys.executable,
        str(script),
        "--library-index",
        str(Path(args.library_index).resolve()),
    ]
    if args.model:
        cmd += ["--model", args.model]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    return subprocess.call(cmd)


def cmd_artifacts(_: argparse.Namespace) -> int:
    base = ROOT / "sample" / "eval_out"
    info = {
        "repo_root": str(ROOT),
        "defaults": {
            "florence_evidence": str(base / "florence_full_20min_evidence.json"),
            "whisper_cache": str(base / ".whisper_cache_large-v3.json"),
            "reid_top6_recall": str(base / "reid_top6_recall.json"),
            "person_dialogue_export": str(base / "person_dialogue_florence_whisper.json"),
            "florence_whisper_cross": str(base / "florence_whisper_cross.json"),
        },
        "cli": "python scripts/iq.py <subcommand> --help",
        "library_index_build": "python scripts/iq.py library-index --config demo/library_config.example.json --out sample/eval_out/library_index.json",
        "faiss_index_build": "python scripts/iq.py faiss-index --library-index sample/eval_out/library_index.json",
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="iq", description="Interrogation video retrieval CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_win = sub.add_parser("window", help="Slice Florence buckets + Whisper segments by time range [start_sec, end_sec]")
    p_win.add_argument("--florence-evidence", type=Path, default=ROOT / "sample" / "eval_out" / "florence_full_20min_evidence.json")
    p_win.add_argument("--whisper", type=Path, default=ROOT / "sample" / "eval_out" / ".whisper_cache_large-v3.json")
    p_win.add_argument("--start-sec", type=float, required=True)
    p_win.add_argument("--end-sec", type=float, required=True)
    p_win.add_argument("--out-json", type=Path, default=None, help="If omitted, print JSON to stdout")
    p_win.set_defaults(func=cmd_window)

    p_pd = sub.add_parser("person-dialogue", help="Per-person fusion windows × Florence scene × Whisper (no LLM)")
    p_pd.add_argument("--reid-json", type=Path, default=ROOT / "sample" / "eval_out" / "reid_top6_recall.json")
    p_pd.add_argument("--florence-evidence", type=Path, default=None)
    p_pd.add_argument("--whisper", type=Path, default=None)
    p_pd.add_argument("--fusion-reid-threshold", type=float, default=None)
    p_pd.add_argument("--fusion-face-threshold", type=float, default=None)
    p_pd.add_argument("--out-json", type=Path, default=ROOT / "sample" / "eval_out" / "person_dialogue_florence_whisper.json")
    p_pd.set_defaults(func=cmd_person_dialogue)

    p_x = sub.add_parser("cross-compare", help="Full cross-join Florence buckets vs all Whisper segments")
    p_x.add_argument("--florence-evidence", type=Path, default=ROOT / "sample" / "eval_out" / "florence_full_20min_evidence.json")
    p_x.add_argument("--whisper", type=Path, default=ROOT / "sample" / "eval_out" / ".whisper_cache_large-v3.json")
    p_x.add_argument("--out-json", type=Path, default=ROOT / "sample" / "eval_out" / "florence_whisper_cross.json")
    p_x.set_defaults(func=cmd_cross_compare)

    p_art = sub.add_parser("artifacts", help="Print default artifact paths for this repo")
    p_art.set_defaults(func=cmd_artifacts)

    p_lib = sub.add_parser("library-index", help="Build library_index.json (Florence + Whisper + optional person_dialogue)")
    p_lib.add_argument("--config", type=Path, default=None)
    p_lib.add_argument("--out", type=Path, default=ROOT / "sample" / "eval_out" / "library_index.json")
    p_lib.add_argument("--scan-folder", type=Path, default=None)
    p_lib.add_argument("--artifacts-dir", type=Path, default=None)
    p_lib.add_argument("--recursive", action="store_true")
    p_lib.add_argument("--scan-config-out", type=Path, default=None)
    p_lib.add_argument("--max-chars-each", type=int, default=None)
    p_lib.set_defaults(func=cmd_library_index)

    p_faiss = sub.add_parser("faiss-index", help="Build FAISS sidecar for library_index.json (offline embeddings)")
    p_faiss.add_argument("--library-index", type=Path, default=ROOT / "sample" / "eval_out" / "library_index.json")
    p_faiss.add_argument("--model", type=str, default=None)
    p_faiss.add_argument("--batch-size", type=int, default=None)
    p_faiss.set_defaults(func=cmd_faiss_index)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
