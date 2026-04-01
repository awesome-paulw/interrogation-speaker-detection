---
name: interrogation-video-retrieval
description: >-
  Retrieve and join Florence2 scene evidence, Whisper transcripts, and ReID/face fusion
  exports for interrogation-style panel videos. Use when the user asks to query a time range,
  retrieve dialogue, summarize what happened in a window, or run the iq CLI pipeline.
---

# Interrogation video retrieval (Florence + Whisper + ReID)

## Purpose

- **Retrieval-first**: maximize usable evidence (embeddings + text) for a time window or a named person, not only binary “visible/not”.
- **No speaker diarization by default**: Whisper text is **full audio** in that window unless a diarization pipeline was run separately.

## One CLI entrypoint

From repo root `interrogation-speaker-detection/`:

```bash
python scripts/iq.py --help
python scripts/iq.py artifacts
```

### Subcommands

| Subcommand | What it does |
|------------|----------------|
| `window` | Given `--start-sec` / `--end-sec`, returns Florence buckets and Whisper segments that **overlap** that range (JSON). |
| `person-dialogue` | For each reference person (from `reid_top6_recall.json`), lists fusion-hit windows with **Florence `scene`** + overlapping **Whisper** lines. No LLM. |
| `cross-compare` | Full pairwise join: every Whisper segment ↔ overlapping Florence buckets (see `cross_compare_florence_whisper.py`). |
| `artifacts` | Prints default JSON paths under `sample/eval_out/`. |
| `library-index` | Builds `library_index.json` from a config array or `--scan-folder`. |
| `faiss-index` | Builds `library_index.faiss` + `library_index.embed_meta.json` for semantic search. |

### Typical agent workflow (natural language → tools)

1. Resolve **video / case** to paths (or ask the user): `florence_*_evidence.json`, `.whisper_cache_*.json`, optional `reid_top6_recall.json`.
2. Parse **time range** (e.g. “前 5 分钟” → `0–300s`) or **entity** (“Cheryl”) → use `person-dialogue` instead of raw `window`.
3. **Retrieve**: run `iq.py window --start-sec A --end-sec B --out-json …` or `iq.py person-dialogue …`.
4. **Summarize**: prefer **deterministic** joins already in JSON; only use LLM scripts if the user explicitly wants natural-language summary (`summarize_*_llm.py`).

### Example commands

```bash
# Time slice: 100s–400s → Florence buckets + Whisper in that window
python scripts/iq.py window --start-sec 100 --end-sec 400 --out-json /tmp/slice.json

# All people × fusion × scene × whisper (no LLM)
python scripts/iq.py person-dialogue --out-json sample/eval_out/person_dialogue_florence_whisper.json

# Show default artifact locations
python scripts/iq.py artifacts
```

### Lower-level scripts (still valid)

- `scripts/eval_reid_top6_recall.py` — ReID + InsightFace on Florence OD crops; writes `reid_top6_recall.json`.
- `scripts/cross_compare_florence_whisper.py` — same as `iq cross-compare`.
- `scripts/person_dialogue_from_evidence.py` — same as `iq person-dialogue`.
- LLM (optional): `scripts/summarize_full_video_whisper_llm.py`, `scripts/summarize_video_structured_llm.py`, `scripts/person_timeline_llm_summarize.py`.

## Multi-video demo (folder index + Streamlit UI)

- **One-time per video**: Whisper + Florence2 → `*_evidence.json` + whisper cache JSON; optional **person fusion** → `python scripts/iq.py person-dialogue --out-json …/person_dialogue_florence_whisper.json`.
- **Config** (`demo/library_config.example.json`): JSON **array** of entries, each with `video`, `florence_evidence`, `whisper_cache`, optional `id`, optional **`person_dialogue`** (path to `person_dialogue_*.json`). Multiple videos = multiple objects in the array.
- **Keyword index**:  
  `python scripts/build_library_index.py --config demo/library_config.example.json --out sample/eval_out/library_index.json`  
  Writes per video: **`search_text`** (Florence + Whisper + optional `--- PEOPLE HINTS ---` block), **`people_hints`**, **`people_names`**, **`duration_sec`**, **`file_mtime_iso`**.
- **Scan folder → config** (optional):  
  `python scripts/build_library_index.py --scan-folder /path/to/videos --artifacts-dir /path/to/json --out sample/eval_out/library_index.json`  
  Writes `library_scan_config.json` next to `--out` by default; uses `scripts/library_scan.py` naming rules.
- **Semantic index (offline, no LLM at query time)**:  
  `python scripts/build_faiss_index.py --library-index sample/eval_out/library_index.json`  
  Produces **`library_index.faiss`** + **`library_index.embed_meta.json`** beside the JSON (sentence-transformers embedding per video).
- **UI**: `pip install -r demo/requirements-demo.txt` then `streamlit run demo/police_video_demo.py`  
  **检索** tab: **关键词** or **语义（FAISS）**; **文件夹向导** tab: pick folder, scan mp4 + sidecars, preview/copy config JSON, warn on shared JSON paths across multiple stems.
- **iq shortcuts**: `python scripts/iq.py library-index …` and `python scripts/iq.py faiss-index …` delegate to the same scripts.

## Agent constraints

- Never claim **who spoke** a line without diarization; say “audio in this window”.
- When the user says “警局 / 某时间段”, map to **concrete `--start-sec` / `--end-sec`** or ask once if missing.
- Prefer **`iq window`** or **`iq person-dialogue`** over ad-hoc JSON grepping.
