#!/usr/bin/env python3
"""
Summarize an entire video using only the Whisper transcript + local Qwen3.5-0.8B (llama-cli).

Asks the model (in Chinese) for: (1) what the video is about overall, (2) rough speaker
count — with explicit disclaimer that there is no speaker diarization.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Whole-video summary from Whisper via Qwen3.5-0.8B")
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
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    wpath = args.whisper_cache.resolve()
    if not wpath.is_file():
        print(f"Missing: {wpath}", file=sys.stderr)
        return 1
    model = args.llama_model.resolve()
    if not model.is_file():
        print(f"Missing GGUF: {model}", file=sys.stderr)
        return 1

    data = json.loads(wpath.read_text(encoding="utf-8"))
    segs = data.get("segments") or []
    lines: list[str] = []
    for s in segs:
        t0, t1 = float(s["start"]), float(s["end"])
        tx = (s.get("text") or "").strip()
        if tx:
            lines.append(f"[{t0:.1f}s–{t1:.1f}s] {tx}")
    body = "\n".join(lines)

    prompt = dedent(
        """
        【角色】你是严谨的转写摘要员，只根据下方英文 Whisper 转写作答。

        【必须遵守】
        1) 严禁编造：不得捏造转写里不存在的人名、数字、金句、情节；不得把猜测写成事实。
        2) 概括时用语要保守：使用「转写中多次出现」「似乎讨论」等，避免绝对化断言。
        3) 说话人数量：没有声纹/说话人分离时，**禁止**输出「共 N 个说话人」这类单一整数结论。
           只允许二选一表述：(A) 列出转写里**明确自称或点名出现的不重复人名**（逐字来自转写，勿拼错），
           并说明「人数≥该列表长度，实际可能更多」；(B) 若无法从转写提取姓名，则写「无法从转写估计说话人数」。
        4) 不要评价视频制作好坏；不要输出本提示的重复说明。

        【输出格式】严格使用下列 Markdown 三级标题（内容用中文）：
        ### 主题与要点
        （3～6 句，归纳主题与子话题；每句都应能在转写中找到依据，勿虚构。）
        ### 说话人信息（仅基于转写）
        （先写一句：无说话人分离故不能计数。再按上面规则 (A) 或 (B)。）
        ### 自检
        （一句话：确认未添加转写中未出现的具体事实。）

        --- 转写全文（唯一信源） ---
        """
    ).strip() + "\n\n" + body

    out_json = args.out_json
    if out_json is None:
        out_json = wpath.parent / "video_whole_llm_summary.json"
    else:
        out_json = out_json.resolve()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=False
    ) as tf:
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

    idx = raw.find("### 主题与要点")
    if idx == -1:
        idx = raw.find("### 1)")
    if idx == -1:
        idx = raw.find("### ")
    answer_clean = (
        raw[idx:].split("[ Prompt:")[0].split("Exiting")[0].strip() if idx >= 0 else ""
    )
    payload = {
        "whisper_cache": str(wpath),
        "llama_model": str(model),
        "prompt_char_count": len(prompt),
        "note": "No speaker diarization; speaker count is heuristic only.",
        "llama_cli": {"cmd": cmd, "returncode": proc.returncode},
        "llm_answer_markdown": answer_clean,
        "llm_output_raw": raw,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} (prompt_chars={len(prompt)})")

    if answer_clean:
        print("\n--- 模型回答（摘录，完整见 JSON llm_answer_markdown）---\n")
        print(answer_clean[-8000:] if len(answer_clean) > 8000 else answer_clean)
    else:
        print("\n(full output in JSON llm_output_raw)\n")
        print(raw[-5000:] if raw else "")

    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
