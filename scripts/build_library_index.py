#!/usr/bin/env python3
"""
Build a single JSON index for multi-video retrieval demos.

Each video should already have been processed once:
  - Florence evidence JSON (buckets + semantic.scene)
  - Whisper cache JSON (segments)
  - Optional: person_dialogue_florence_whisper.json (fusion windows → better 「有谁」)

The index stores concatenated search text + optional people_hints + file mtime + duration.

Config file format (JSON array):
[
  {
    "id": "optional_stable_id",
    "video": "/abs/or/rel/path/to/file.mp4",
    "florence_evidence": "/path/to/florence_evidence.json",
    "whisper_cache": "/path/to/whisper.json",
    "person_dialogue": "/path/to/person_dialogue_florence_whisper.json"
  }
]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from library_scan import config_to_json_text, scan_folder


def _load_florence(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_whisper(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _florence_search_text(data: dict[str, Any], max_chars: int) -> str:
    parts: list[str] = []
    for b in data.get("buckets") or []:
        sem = b.get("semantic") or {}
        s = (sem.get("scene") or "").strip()
        if s:
            parts.append(s)
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n…(truncated)…"
    return text


def _whisper_search_text(data: dict[str, Any], max_chars: int) -> str:
    segs = data.get("segments") or []
    parts = [(s.get("text") or "").strip() for s in segs]
    text = " ".join(p for p in parts if p)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + " …(truncated)…"
    return text


def _people_hints_from_person_json(path: Path, max_chars: int) -> tuple[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    people = data.get("people") or {}
    names = sorted(people.keys())
    lines: list[str] = []
    budget = max_chars
    for name in names:
        rows = people[name] or []
        for r in rows[:12]:
            w = (r.get("whisper_dialogue_concat") or "").strip()
            if not w:
                w = " ".join(
                    (s.get("text") or "").strip()
                    for s in (r.get("whisper_segments") or [])[:24]
                )
            t0 = float(r.get("segment_start_sec", r.get("t_sample", 0.0)))
            t1 = float(r.get("segment_end_sec", t0))
            line = f"{name} [{t0:.0f}-{t1:.0f}s]: {w[:650]}"
            if len(line) > 900:
                line = line[:897] + "..."
            if budget < len(line) + 2:
                break
            lines.append(line)
            budget -= len(line) + 2
        if budget < 80:
            break
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 30] + "\n…(truncated)…"
    return text, names


def _duration_sec(florence: dict[str, Any], whisper: dict[str, Any]) -> float:
    d = float(florence.get("duration_sec") or 0.0)
    segs = whisper.get("segments") or []
    if segs:
        ends = [float(s["end"]) for s in segs if "end" in s]
        if ends:
            d = max(d, max(ends))
    return d


def build_entry(
    video: Path,
    florence_path: Path,
    whisper_path: Path,
    entry_id: str | None,
    max_chars_each: int,
    person_dialogue_path: Path | None,
    max_people_chars: int,
) -> dict[str, Any]:
    flo = _load_florence(florence_path)
    w = _load_whisper(whisper_path)
    ft = _florence_search_text(flo, max_chars_each)
    wt = _whisper_search_text(w, max_chars_each)
    search_blob = f"\n\n--- FLORENCE ---\n{ft}\n\n--- WHISPER ---\n{wt}"

    people_hints = ""
    people_names: list[str] = []
    pd_resolved: str | None = None
    if person_dialogue_path and person_dialogue_path.is_file():
        people_hints, people_names = _people_hints_from_person_json(person_dialogue_path, max_people_chars)
        pd_resolved = str(person_dialogue_path.resolve())
        if people_hints.strip():
            search_blob += (
                "\n\n--- PEOPLE HINTS (reid+face fusion, not ground truth) ---\n"
                + people_hints
            )

    vid = video.resolve()
    mtime = vid.stat().st_mtime if vid.is_file() else 0.0
    mtime_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    dur = _duration_sec(flo, w)
    one_liner = wt[:220].replace("\n", " ")
    if len(wt) > 220:
        one_liner += "…"

    out: dict[str, Any] = {
        "id": entry_id or vid.stem,
        "video_path": str(vid),
        "file_mtime_iso": mtime_iso,
        "file_mtime_note": "文件最后修改时间，可作「资料入库/导出」参考，未必等于拍摄时间",
        "duration_sec": round(dur, 2),
        "florence_evidence_path": str(florence_path.resolve()),
        "whisper_cache_path": str(whisper_path.resolve()),
        "search_text": search_blob,
        "summary_snippet": one_liner,
        "people_hints": people_hints,
        "people_names": people_names,
    }
    if pd_resolved:
        out["person_dialogue_path"] = pd_resolved
    return out


def _resolve_config_paths(config_path: Path, row: dict[str, Any]) -> tuple[Path, Path, Path, Path | None, str | None]:
    base = config_path.parent
    vp = Path(row["video"])
    if not vp.is_absolute():
        vp = (base / vp).resolve()
    fp = Path(row["florence_evidence"])
    wp = Path(row["whisper_cache"])
    if not fp.is_absolute():
        fp = (base / fp).resolve()
    if not wp.is_absolute():
        wp = (base / wp).resolve()
    pd_path: Path | None = None
    if row.get("person_dialogue"):
        pd_path = Path(row["person_dialogue"])
        if not pd_path.is_absolute():
            pd_path = (base / pd_path).resolve()
    eid = row.get("id")
    return vp, fp, wp, pd_path, eid


def main() -> int:
    ap = argparse.ArgumentParser(description="Build library_index.json for demo retrieval UI")
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON array of {video, florence_evidence, whisper_cache, id?, person_dialogue?}",
    )
    ap.add_argument("--out", type=Path, default=Path("library_index.json"))
    ap.add_argument("--max-chars-each", type=int, default=120_000)
    ap.add_argument("--max-people-chars", type=int, default=80_000)
    ap.add_argument(
        "--scan-folder",
        type=Path,
        default=None,
        help="Scan folder for videos + sidecars; writes config to --scan-config-out then indexes",
    )
    ap.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="With --scan-folder: directory containing JSON sidecars (default: same as video folder)",
    )
    ap.add_argument("--recursive", action="store_true", help="With --scan-folder: scan subfolders for videos")
    ap.add_argument(
        "--scan-config-out",
        type=Path,
        default=None,
        help="Where to write generated config JSON (default: next to --out as library_scan_config.json)",
    )
    args = ap.parse_args()

    cfg_path = args.config
    if args.scan_folder:
        ready, missing = scan_folder(args.scan_folder, args.artifacts_dir, args.recursive)
        if missing:
            for m in missing:
                print(f"[missing] {m['stem']}: {m['missing']}", file=sys.stderr)
        scan_out = args.scan_config_out
        if scan_out is None:
            scan_out = args.out.parent / "library_scan_config.json"
        scan_out.parent.mkdir(parents=True, exist_ok=True)
        scan_out.write_text(config_to_json_text(ready), encoding="utf-8")
        print(f"Wrote scan config ({len(ready)} ready, {len(missing)} incomplete): {scan_out}", file=sys.stderr)
        cfg_path = scan_out
        if not ready:
            print("No complete video+json pairs; nothing to index.", file=sys.stderr)
            return 1

    if cfg_path is None:
        ap.print_help()
        print("Provide --config or --scan-folder", file=sys.stderr)
        return 1

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    if not isinstance(cfg, list):
        print("Config must be a JSON array", file=sys.stderr)
        return 1

    entries: list[dict[str, Any]] = []
    for row in cfg:
        vp, fp, wp, pd_path, eid = _resolve_config_paths(Path(cfg_path).resolve(), row)
        if not vp.is_file():
            print(f"Skip missing video: {vp}", file=sys.stderr)
            continue
        if not fp.is_file() or not wp.is_file():
            print(f"Skip missing json for {vp}", file=sys.stderr)
            continue
        if row.get("person_dialogue") and pd_path and not pd_path.is_file():
            print(f"Skip person_dialogue missing for {vp}: {pd_path}", file=sys.stderr)
            pd_path = None

        entries.append(
            build_entry(vp, fp, wp, eid, args.max_chars_each, pd_path, args.max_people_chars)
        )

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "note": "检索文本由 Florence scene + Whisper 拼接；可选 PEOPLE HINTS 来自 person_dialogue 融合导出（非说话人真值）。拍摄时间若需精确请依赖元数据/卷宗。",
        "videos": entries,
    }
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(entries)} videos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
