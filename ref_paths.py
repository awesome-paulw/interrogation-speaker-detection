"""
Resolve reference images for face (InsightFace) and body (ReID).

Layouts:
1) Bundle folder (e.g. sample/fullbodyface/):
     {image_map_key}.png          -> face (e.g. 606c....png)
     {stem}_fullbody.png          -> body for ReID (stem = key without extension)
     Optional: {stem}_body.png
   If no body file exists, ReID uses the face image (e.g. Steve face-only).

2) Split folders: face under face_ref_dir, same key under body_ref_dir, with
   fallback to data_dir (see resolve_face_ref / resolve_body_ref).
"""
from __future__ import annotations

import json
from pathlib import Path

_IMG_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def load_image_map_pairs(map_path: Path) -> list[tuple[str, str]]:
    data = json.loads(map_path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        low = k.lower()
        if any(low.endswith(s) for s in _IMG_SUFFIXES):
            pairs.append((k, v))
    return sorted(pairs, key=lambda x: (x[1], x[0]))


def resolve_face_ref(
    img_name: str,
    *,
    data_dir: Path,
    face_ref_dir: Path,
) -> Path:
    for base in (face_ref_dir, data_dir):
        if base.is_dir():
            p = base / img_name
            if p.is_file():
                return p
    return face_ref_dir / img_name if face_ref_dir.is_dir() else data_dir / img_name


def resolve_body_ref(
    img_name: str,
    *,
    data_dir: Path,
    body_ref_dir: Path,
    face_ref_dir: Path,
) -> Path:
    for base in (body_ref_dir, data_dir, face_ref_dir):
        if base.is_dir():
            p = base / img_name
            if p.is_file():
                return p
    return body_ref_dir / img_name if body_ref_dir.is_dir() else data_dir / img_name


def resolve_refs_bundle(
    img_key: str,
    person: str,
    *,
    bundle_dir: Path,
    data_dir: Path,
) -> tuple[Path, Path]:
    """
    Face path + body path. Body falls back to face when no _fullbody / _body file.
    Searches bundle_dir first, then data_dir.
    """
    stem = Path(img_key).stem

    def _face_path() -> Path | None:
        for root in (bundle_dir, data_dir):
            if not root.is_dir():
                continue
            p = root / img_key
            if p.is_file():
                return p
            for ext in _IMG_SUFFIXES:
                q = root / f"{stem}_face{ext}"
                if q.is_file():
                    return q
        return None

    def _body_path(face_fallback: Path) -> Path:
        for root in (bundle_dir, data_dir):
            if not root.is_dir():
                continue
            for sfx in ("_fullbody", "_body"):
                for ext in _IMG_SUFFIXES:
                    q = root / f"{stem}{sfx}{ext}"
                    if q.is_file():
                        return q
                for ext in _IMG_SUFFIXES:
                    q = root / f"{person}{sfx}{ext}"
                    if q.is_file():
                        return q
        return face_fallback

    fp = _face_path()
    if fp is None:
        fp = (bundle_dir if bundle_dir.is_dir() else data_dir) / img_key
    bp = _body_path(fp)
    return fp, bp
