#!/usr/bin/env python3
"""
Use local Qwen3.5-0.8B (llama.cpp GGUF) to summarize, for one reference person:

  - time windows where ReID+face fusion (or thresholds) suggests the person may appear
  - Florence scene description for those buckets
  - Whisper transcript overlapping those windows (NOT speaker-attributed)

Inputs:
  reid_top6_recall.json (eval_rows + evidence_json path + optional fusion_and thresholds)
  whisper cache JSON (segments start/end/text)
  llama-cli + GGUF path (default: .llama_models/Qwen3.5-0.8B-Q4_K_M.gguf)

This does not replace diarization; the prompt tells the model to state uncertainty clearly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def overlap_sec(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def load_evidence_by_bucket(evidence_path: Path) -> dict[int, dict[str, Any]]:
    data = json.loads(evidence_path.read_text(encoding="utf-8"))
    out: dict[int, dict[str, Any]] = {}
    for b in data.get("buckets") or []:
        idx = b.get("index")
        if idx is None:
            continue
        sem = b.get("semantic") or {}
        t0 = float(b.get("segment_start_sec", b.get("t_sample", 0)))
        t1 = float(b.get("segment_end_sec", b.get("t_sample", 0)))
        if t1 < t0:
            t0, t1 = t1, t0
        out[int(idx)] = {
            "segment_start_sec": t0,
            "segment_end_sec": t1,
            "t_sample": float(b.get("t_sample", (t0 + t1) / 2)),
            "scene": (sem.get("scene") or "").strip(),
            "visibility": sem.get("visibility"),
            "count_estimate": sem.get("count_estimate"),
        }
    return out


def whisper_in_window(
    segments: list[dict[str, Any]], t0: float, t1: float, max_chars: int
) -> str:
    parts: list[str] = []
    n = 0
    for s in segments:
        w0, w1 = float(s["start"]), float(s["end"])
        if w1 < w0:
            w0, w1 = w1, w0
        if overlap_sec(t0, t1, w0, w1) <= 0:
            continue
        tx = (s.get("text") or "").strip()
        if not tx:
            continue
        parts.append(f"[{w0:.1f}s–{w1:.1f}s] {tx}")
        n += len(tx)
        if n >= max_chars:
            parts.append("…(truncated)")
            break
    return "\n".join(parts)


def row_is_fused(
    row: dict[str, Any],
    reid_t: float,
    face_t: float,
) -> bool:
    if "fused_and_pred" in row:
        return bool(row["fused_and_pred"])
    return float(row.get("reid_max", 0)) >= reid_t and float(row.get("face_max", 0)) >= face_t


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="LLM summary: person hits × Florence × Whisper")
    ap.add_argument("--reid-json", type=Path, required=True, help="reid_top6_recall.json")
    ap.add_argument("--person", type=str, required=True, help="Person name as in eval_rows")
    ap.add_argument(
        "--whisper-cache",
        type=Path,
        default=None,
        help="Whisper JSON; default: same dir as reid or sample/eval_out/.whisper_cache_large-v3.json",
    )
    ap.add_argument(
        "--florence-evidence",
        type=Path,
        default=None,
        help="Override evidence JSON (default: evidence_json from reid json)",
    )
    ap.add_argument(
        "--fusion-reid-threshold",
        type=float,
        default=None,
        help="If eval_rows lack fused_and_pred, use reid_max >= this AND face_max >= fusion-face-threshold",
    )
    ap.add_argument(
        "--fusion-face-threshold",
        type=float,
        default=None,
    )
    ap.add_argument(
        "--llama-bin",
        type=str,
        default="llama-cli",
        help="Path to llama-cli (brew install llama.cpp)",
    )
    ap.add_argument(
        "--llama-model",
        type=Path,
        default=root / ".llama_models" / "Qwen3.5-0.8B-Q4_K_M.gguf",
        help="GGUF path",
    )
    ap.add_argument(
        "--n-predict",
        type=int,
        default=768,
        help="Max new tokens from llama-cli",
    )
    ap.add_argument(
        "--max-window-chars",
        type=int,
        default=4000,
        help="Max chars of Whisper text per bucket window",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Build prompt and JSON payload only; do not call llama-cli",
    )
    args = ap.parse_args()

    reid_path = args.reid_json.resolve()
    data = json.loads(reid_path.read_text(encoding="utf-8"))
    eval_rows: list[dict[str, Any]] = data.get("eval_rows") or []

    fusion_block = data.get("fusion_and") or {}
    reid_t = (
        float(args.fusion_reid_threshold)
        if args.fusion_reid_threshold is not None
        else float(fusion_block.get("reid_threshold", 0.51))
    )
    face_t = (
        float(args.fusion_face_threshold)
        if args.fusion_face_threshold is not None
        else float(fusion_block.get("face_threshold", 0.05))
    )

    ev_path = args.florence_evidence
    if ev_path is None:
        ev_path = Path(data.get("evidence_json", ""))
    if not ev_path.is_file():
        print("Cannot find Florence evidence JSON. Set --florence-evidence or re-run eval.", file=sys.stderr)
        return 1

    w_path = args.whisper_cache
    if w_path is None:
        cand = reid_path.parent / ".whisper_cache_large-v3.json"
        w_path = cand if cand.is_file() else root / "sample" / "eval_out" / ".whisper_cache_large-v3.json"
    if not w_path.is_file():
        print(f"Whisper cache not found: {w_path}", file=sys.stderr)
        return 1

    wdata = json.loads(w_path.read_text(encoding="utf-8"))
    wsegs = wdata.get("segments") or []

    buckets = load_evidence_by_bucket(ev_path.resolve())
    person = args.person.strip()
    hits: list[dict[str, Any]] = []
    for row in eval_rows:
        if (row.get("person") or "").strip() != person:
            continue
        if not row_is_fused(row, reid_t, face_t):
            continue
        bi = row.get("bucket_index")
        if bi is None:
            continue
        binfo = buckets.get(int(bi))
        if not binfo:
            continue
        t0, t1 = binfo["segment_start_sec"], binfo["segment_end_sec"]
        wh = whisper_in_window(wsegs, t0, t1, args.max_window_chars)
        hits.append(
            {
                "bucket_index": int(bi),
                "t_sample": float(row.get("t_sample", 0)),
                "segment_start_sec": t0,
                "segment_end_sec": t1,
                "reid_max": row.get("reid_max"),
                "face_max": row.get("face_max"),
                "fused_and_pred": row.get("fused_and_pred"),
                "scene": binfo["scene"][:1200] if binfo["scene"] else "",
                "whisper_overlap": wh,
            }
        )

    hits.sort(key=lambda x: (x["segment_start_sec"], x["bucket_index"]))

    instructions = """【角色】你是严谨的时序分析助手，只根据下方结构化数据作答。

【必须遵守】
1) 「命中」仅表示 ReID+人脸融合在该时间窗的算法判断，**误报/漏报皆可能**，不得写成「该人一定在场」。
2) Whisper 为整段音频转写，**无说话人分离**：不得断定某句台词一定是目标人物所说；只能说「该时间窗内音频在讲什么」。
3) **严禁串窗**：每个时间窗的「同期在讲什么」只能依据**该窗下列出的 Whisper 行**；禁止把其他时间窗的主题写进本窗。
4) **严禁编造**：不得发明 scene/转写中不存在的人名、物体、情节；scene 为英文时，用中文概括其可见内容即可，勿添加未出现的细节。
5) Florence scene 与算法命中可能不一致，若冲突须在回答中点明「以何者为准」时优先说明「scene 为采样帧描述」。

【输出格式】严格用中文与下列 Markdown 结构（可省略无内容的节）：
### 时间窗概览
（按数据中的每个时间窗各写 2～4 句：画面摘要 + 该窗 Whisper 在讲什么 + 不确定性；**一窗一段**，勿合并成「场景1/2/3」混写。）
### 总体不确定性
（2～4 句：算法命中 + 无说话人分离的综合说明。）

下面是结构化数据：
"""

    blocks: list[str] = []
    for h in hits:
        blocks.append(
            f"- 时间窗约 [{h['segment_start_sec']:.1f}s, {h['segment_end_sec']:.1f}s]（bucket {h['bucket_index']}）\n"
            f"  scene: {h['scene']}\n"
            f"  同期 Whisper（重叠片段）:\n{h['whisper_overlap'] or '(无重叠转写)'}\n"
        )
    body = "\n".join(blocks)
    if not body.strip():
        body = "(无融合命中：该人在当前阈值下没有 bucket。可调低 --fusion-* 或重新跑 eval_reid_top6_recall.py 写入 fused_and_pred。)"

    prompt = instructions + "\n" + body

    payload: dict[str, Any] = {
        "person": person,
        "reid_json": str(reid_path),
        "evidence_json": str(ev_path.resolve()),
        "whisper_cache": str(w_path.resolve()),
        "fusion_rule": "fused_and_pred if present else reid_max>=%s and face_max>=%s" % (reid_t, face_t),
        "fusion_reid_threshold": reid_t,
        "fusion_face_threshold": face_t,
        "hit_count": len(hits),
        "hits": hits,
        "llm_prompt": prompt,
    }

    model_path = args.llama_model.resolve()
    if not model_path.is_file():
        print(f"Missing GGUF: {model_path} — run scripts/download_qwen35_0.8b_gguf.sh", file=sys.stderr)
        return 1

    llm_text = ""
    if not args.dry_run:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        ) as tf:
            tf.write(
                "用中文回答。严格遵守提示中的【必须遵守】与【输出格式】，不要复述规则全文。\n\n"
            )
            tf.write(prompt)
            tmp_path = tf.name
        try:
            cmd = [
                args.llama_bin,
                "-m",
                str(model_path),
                "-cnv",
                "-st",
                "-rea",
                "off",
                "-f",
                tmp_path,
                "-n",
                str(args.n_predict),
                "--no-warmup",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            llm_text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            payload["llama_cli"] = {"cmd": cmd, "returncode": proc.returncode}
            if proc.returncode != 0:
                print(proc.stderr, file=sys.stderr)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        payload["llama_cli"] = {"skipped": True}

    payload["llm_output_raw"] = llm_text
    if llm_text:
        ix = llm_text.find("### 时间窗概览")
        if ix == -1:
            ix = llm_text.find("### ")
        payload["llm_answer_markdown"] = (
            llm_text[ix:].split("[ Prompt:")[0].split("Exiting")[0].strip() if ix >= 0 else ""
        )
    else:
        payload["llm_answer_markdown"] = ""

    out_path = args.out_json
    if out_path is None:
        out_path = reid_path.parent / f"person_llm_{person.replace(' ', '_')}.json"
    else:
        out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} (hits={len(hits)})")
    if not args.dry_run and payload.get("llm_answer_markdown"):
        print("\n--- llm_answer_markdown ---\n")
        am = payload["llm_answer_markdown"]
        print(am[-8000:] if len(am) > 8000 else am)
    elif not args.dry_run and llm_text:
        print("\n--- llama-cli stdout (tail) ---\n")
        lines = llm_text.strip().splitlines()
        print("\n".join(lines[-60:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
