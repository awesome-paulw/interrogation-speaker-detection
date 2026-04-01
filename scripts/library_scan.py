"""
Scan a folder for videos and optional sidecar JSONs; build a library config list.

Used by Streamlit wizard and build_library_index --scan-folder. Naming (per video stem):

  {stem}.mp4 | .mov | .mkv
  {artifacts_dir}/{stem}_florence_evidence.json   OR {stem}_florence.json
  {artifacts_dir}/{stem}_whisper.json           OR {stem}_whisper_cache.json
  {artifacts_dir}/{stem}_person_dialogue.json (optional)

Fallback filenames (single-video folders): florence_full_20min_evidence.json,
.whisper_cache_large-v3.json, person_dialogue_florence_whisper.json — do not use
these when multiple videos share one folder; use stem-specific names instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def find_sidecar(artifacts_dir: Path, stem: str, kinds: list[str]) -> Path | None:
    """Try several filenames for florence / whisper / person_dialogue."""
    candidates: list[str] = []
    if "florence" in kinds:
        candidates += [
            f"{stem}_florence_evidence.json",
            f"{stem}_florence.json",
            "florence_full_20min_evidence.json",
        ]
    if "whisper" in kinds:
        candidates += [
            f"{stem}_whisper.json",
            f"{stem}_whisper_cache.json",
            f".whisper_cache_{stem}.json",
            ".whisper_cache_large-v3.json",
        ]
    if "person" in kinds:
        candidates += [
            f"{stem}_person_dialogue.json",
            "person_dialogue_florence_whisper.json",
        ]
    seen: set[str] = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        c = artifacts_dir / name
        if c.is_file():
            return c
    return None


def scan_folder(
    video_dir: Path,
    artifacts_dir: Path | None,
    recursive: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Returns (ready_entries, missing_reports).
    ready_entries: list of dicts suitable for build_library_index config.
    missing_reports: videos with missing florence or whisper.
    """
    video_dir = video_dir.resolve()
    art = (artifacts_dir or video_dir).resolve()
    ready: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    paths = list(video_dir.rglob("*") if recursive else video_dir.glob("*"))
    for p in sorted(paths):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            continue
        stem = p.stem
        flo = find_sidecar(art, stem, ["florence"])
        wh = find_sidecar(art, stem, ["whisper"])
        pd = find_sidecar(art, stem, ["person"])

        if not flo or not wh:
            missing.append(
                {
                    "video": str(p),
                    "stem": stem,
                    "florence_evidence": str(flo) if flo else None,
                    "whisper_cache": str(wh) if wh else None,
                    "person_dialogue": str(pd) if pd else None,
                    "missing": [
                        x
                        for x, ok in [
                            ("florence_evidence", flo is not None),
                            ("whisper_cache", wh is not None),
                        ]
                        if not ok
                    ],
                }
            )
            continue

        row: dict[str, Any] = {
            "id": stem,
            "video": str(p),
            "florence_evidence": str(flo),
            "whisper_cache": str(wh),
        }
        if pd:
            row["person_dialogue"] = str(pd)
        ready.append(row)

    return ready, missing


def config_to_json_text(entries: list[dict[str, Any]]) -> str:
    return json.dumps(entries, ensure_ascii=False, indent=2)
