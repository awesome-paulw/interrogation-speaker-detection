#!/usr/bin/env python3
"""
Structured video summary using Florence2 evidence + Whisper + local Qwen3.5-0.8B (llama-cli).

Prompt template matches the project's agreed 「视频内容分析助手」format (Chinese markdown sections).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def load_whisper_lines(wpath: Path) -> tuple[list[str], float]:
    data = json.loads(wpath.read_text(encoding="utf-8"))
    segs = data.get("segments") or []
    lines: list[str] = []
    t_end = 0.0
    for s in segs:
        t0, t1 = float(s["start"]), float(s["end"])
        t_end = max(t_end, t1)
        tx = (s.get("text") or "").strip()
        if tx:
            lines.append(f"[{t0:.1f}s–{t1:.1f}s] {tx}")
    return lines, t_end


def load_florence_text(
    fpath: Path,
    max_scene_per_bucket: int,
    max_total_chars: int,
) -> tuple[str, float]:
    data = json.loads(fpath.read_text(encoding="utf-8"))
    dur = float(data.get("duration_sec") or 0.0)
    chunks: list[str] = []
    for b in data.get("buckets") or []:
        sem = b.get("semantic") or {}
        scene = (sem.get("scene") or "").strip().replace("\n", " ")
        if len(scene) > max_scene_per_bucket:
            scene = scene[: max_scene_per_bucket - 3] + "..."
        t0 = float(b.get("segment_start_sec", b.get("t_sample", 0)))
        t1 = float(b.get("segment_end_sec", b.get("t_sample", 0)))
        bi = b.get("index", "?")
        chunks.append(f"[bucket {bi} | {t0:.1f}s–{t1:.1f}s]\n{scene}")
    body = "\n\n".join(chunks)
    if len(body) > max_total_chars:
        body = body[: max_total_chars - 80] + "\n\n…（后续画面描述已截断以控制长度）…"
    return body, dur


def build_prompt(
    duration_sec: float,
    florence_block: str,
    whisper_block: str,
) -> str:
    dm = duration_sec / 60.0 if duration_sec > 0 else 0.0
    return f"""你是视频内容分析助手。分析以下视频内容，生成结构化摘要。

【视频信息】
总时长：{duration_sec:.1f} 秒（约 {dm:.1f} 分钟）
视频类型：[如：会议/访谈/教程/纪录片/审讯/直播等]（请根据原始内容在输出中判断并填写一项或最接近的组合）

【原始内容】

--- FLORENCE2 识别的画面内容（按场景采样，英文描述）---
{florence_block if florence_block.strip() else "（无）"}

--- WHISPER 识别的语音内容（英文转写，带时间戳）---
{whisper_block}

## 输出格式

【一句话概括】
用1-2句话概括视频核心内容

【关键信息提取】
• 人物：[列出出现的人物/角色]
• 时间：[涉及的关键时间点]
• 地点：[涉及的重要地点]
• 事件：[主要发生的事件/讨论的主题]

【内容要点】（按内容相关性排序，最多5条）
1. [要点1]
2. [要点2]
3. [要点3]
4. [要点4]
5. [要点5]

【时间线摘要】（最多 6 条，禁止重复；**必须使用下方 WHISPER 行首的时间戳（秒）或区间**，例如 [48.9s] 或 [120s–180s]，**禁止编造公历日期/年月**）
[时间点1] [事件/内容描述]
[时间点2] [事件/内容描述]
…

【重要细节】
- [重要的数字/日期/名词]
- [需要关注的具体内容]

## 分析规则
1. 提取核心事实，忽略次要内容
2. 保持客观，不添加外部信息；不得编造转写/画面描述中不存在的人名、数字与情节
3. 输出简洁，删除重复；时间线不得用同一表述复制粘贴多条
4. 如有多种类型内容，按重要性排序
5. 语音未做说话人分离：「人物」仅列转写中明确出现的姓名或自称，不要猜测具体说话人数量
6. 画面描述为采样帧结果，可能与实际全程有差异，请在概括中适度体现不确定性
7. **时间相关**：若无转写中的明确日历日期，不要写「某年某月」；用视频内时间（秒）或相对顺序（开头/中段/结尾）
"""


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Structured video summary: Florence + Whisper + Qwen0.8B")
    ap.add_argument(
        "--florence-evidence",
        type=Path,
        default=root / "sample" / "eval_out" / "florence_full_20min_evidence.json",
    )
    ap.add_argument(
        "--whisper-cache",
        type=Path,
        default=root / "sample" / "eval_out" / ".whisper_cache_large-v3.json",
    )
    ap.add_argument(
        "--llama-model",
        type=Path,
        default=root / ".llama_models" / "Qwen3.5-0.8B-Q4_K_M.gguf",
    )
    ap.add_argument("--llama-bin", type=str, default="llama-cli")
    ap.add_argument("--n-predict", type=int, default=2048)
    ap.add_argument("--max-scene-chars", type=int, default=450, help="Truncate each Florence bucket scene")
    ap.add_argument("--max-florence-chars", type=int, default=28000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    fpath = args.florence_evidence.resolve()
    wpath = args.whisper_cache.resolve()
    model = args.llama_model.resolve()

    if not fpath.is_file():
        print(f"Missing Florence evidence: {fpath}", file=sys.stderr)
        return 1
    if not wpath.is_file():
        print(f"Missing Whisper cache: {wpath}", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"Missing GGUF: {model}", file=sys.stderr)
        return 1

    florence_block, dur_f = load_florence_text(fpath, args.max_scene_chars, args.max_florence_chars)
    wlines, dur_w = load_whisper_lines(wpath)
    duration_sec = max(dur_f, dur_w)
    whisper_block = "\n".join(wlines)

    prompt = build_prompt(duration_sec, florence_block, whisper_block)

    out_json = args.out_json
    if out_json is None:
        out_json = fpath.parent / "video_structured_llm_summary.json"
    else:
        out_json = out_json.resolve()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(prompt)
        tmp = tf.name

    cmd = [
        args.llama_bin,
        "-m",
        str(model),
        "-cnv",
        "-st",
        "-rea",
        "off",
        "-f",
        tmp,
        "-n",
        str(args.n_predict),
        "--no-warmup",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
        raw = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    finally:
        Path(tmp).unlink(missing_ok=True)

    ix = raw.find("【一句话概括】")
    if ix == -1:
        ix = raw.find("【视频信息】")
    if ix == -1:
        ix = raw.find("你是视频内容分析")
    answer_clean = (
        raw[ix:].split("[ Prompt:")[0].split("Exiting")[0].strip() if ix >= 0 else ""
    )

    payload = {
        "florence_evidence": str(fpath),
        "whisper_cache": str(wpath),
        "llama_model": str(model),
        "duration_sec_used": duration_sec,
        "prompt_char_count": len(prompt),
        "llama_cli": {"cmd": cmd, "returncode": proc.returncode},
        "llm_answer_markdown": answer_clean,
        "llm_output_raw": raw,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} (prompt_chars={len(prompt)})")
    if answer_clean:
        print("\n--- 模型输出（摘录）---\n")
        print(answer_clean[:12000] + ("…" if len(answer_clean) > 12000 else ""))
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
