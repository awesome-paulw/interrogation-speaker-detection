#!/usr/bin/env python3
"""
Streamlit UI: query library_index.json — keyword overlap or offline FAISS semantic search.

Install: pip install -r demo/requirements-demo.txt
Run: streamlit run demo/police_video_demo.py

Does not call LLMs — retrieval uses precomputed search_text and optional embedding index.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from library_scan import config_to_json_text, scan_folder


def _tokenize(q: str) -> list[str]:
    q = q.lower()
    return [t for t in re.split(r"[^\w\u4e00-\u9fff]+", q) if len(t) > 1]


def _score(doc: str, terms: list[str]) -> float:
    if not terms:
        return 0.0
    d = doc.lower()
    return sum(1.0 for t in terms if t in d) / len(terms)


def _faiss_sidecar_paths(library_index_json: Path) -> tuple[Path | None, Path | None]:
    p = library_index_json.resolve()
    faiss_p = p.parent / f"{p.stem}.faiss"
    meta_p = p.parent / f"{p.stem}.embed_meta.json"
    if faiss_p.is_file() and meta_p.is_file():
        return faiss_p, meta_p
    return None, None


def _keyword_blob(v: dict) -> str:
    parts = [
        v.get("search_text") or "",
        v.get("people_hints") or "",
        " ".join(v.get("people_names") or []),
        v.get("summary_snippet") or "",
    ]
    return " ".join(p for p in parts if p)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="视频资料检索（演示）", layout="wide")
    st.title("视频资料检索（演示）")
    st.caption(
        "索引来自每条视频的 Florence + Whisper（及可选 person_dialogue）；"
        "关键词模式为字面匹配；语义模式需先运行 scripts/build_faiss_index.py。"
    )

    default_index = _ROOT / "sample" / "eval_out" / "library_index.json"

    idx_path = st.sidebar.text_input(
        "library_index.json 路径",
        value=str(default_index) if default_index.is_file() else "",
    )
    top_k = st.sidebar.slider("返回条数", 1, 20, 8)
    faiss_p, meta_p = (None, None)
    if idx_path and Path(idx_path).is_file():
        faiss_p, meta_p = _faiss_sidecar_paths(Path(idx_path))

    mode = st.sidebar.radio(
        "检索模式",
        ["关键词", "语义（FAISS）"],
        index=0,
        help="语义模式需要与索引同目录的 library_index.faiss + library_index.embed_meta.json",
    )
    if mode.startswith("语义") and not faiss_p:
        st.sidebar.warning("未找到 FAISS 侧车；请运行 build_faiss_index.py 后刷新。")

    tab_search, tab_wizard, tab_help = st.tabs(["检索", "文件夹向导", "说明"])

    with tab_help:
        st.markdown(
            """
1. **建关键词索引**：`python scripts/build_library_index.py --config demo/library_config.example.json --out sample/eval_out/library_index.json`
2. **（可选）人名/融合窗口**：在 config 里加 `person_dialogue` 指向 `person_dialogue_*.json`。
3. **语义向量**：`python scripts/build_faiss_index.py --library-index sample/eval_out/library_index.json`
4. **扫描文件夹生成 config**：`python scripts/build_library_index.py --scan-folder /path/to/videos --artifacts-dir /path/to/json --out ...`
            """
        )

    with tab_wizard:
        st.subheader("扫描视频文件夹")
        st.caption(
            "在「产物目录」中按文件名查找：{stem}_florence_evidence.json、whisper 等；"
            "多视频同目录时请使用带 stem 的文件名，避免共用 florence_full_20min_evidence.json 误匹配多条。"
        )
        w_video = st.text_input("视频文件夹", value=str(_ROOT / "sample"))
        w_art = st.text_input("产物目录（JSON，默认同视频夹）", value="")
        w_rec = st.checkbox("递归子文件夹", value=False)
        if st.button("扫描", type="primary"):
            vd = Path(w_video).expanduser()
            ad = Path(w_art).expanduser() if w_art.strip() else None
            if not vd.is_dir():
                st.error("视频文件夹不存在")
            else:
                ready, missing = scan_folder(vd, ad, w_rec)
                st.success(f"可入库：{len(ready)} 条；缺文件：{len(missing)} 条")
                if missing:
                    st.dataframe(missing)
                if ready:
                    preview = config_to_json_text(ready)
                    st.text_area("library_config 预览（可复制到文件后改路径）", preview, height=280)
                    dup = {}
                    for r in ready:
                        for k in ("florence_evidence", "whisper_cache", "person_dialogue"):
                            p = r.get(k)
                            if p:
                                dup.setdefault((k, p), []).append(r.get("id"))
                    warns = [f"{k} 被多条视频共用: {p} -> {ids}" for (k, p), ids in dup.items() if len(ids) > 1]
                    for w in warns:
                        st.warning(w)

    with tab_search:
        if not idx_path or not Path(idx_path).is_file():
            st.warning(
                "请先生成索引。示例：在仓库根目录执行\n\n"
                "`python scripts/build_library_index.py --config demo/library_config.example.json "
                f"--out {default_index}`"
            )
            st.code(
                "python scripts/build_library_index.py --config demo/library_config.example.json "
                " --out sample/eval_out/library_index.json\n"
                "python scripts/build_faiss_index.py --library-index sample/eval_out/library_index.json",
                language="bash",
            )
            return

        data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        videos: list[dict] = data.get("videos") or []
        id_to_row = {str(v.get("id")): v for v in videos}

        st.caption(
            f"已加载 {len(videos)} 条。"
            + (" 已检测到 FAISS 侧车。" if faiss_p else " 未检测到 FAISS（仅关键词）。")
        )

        q = st.text_area("问题 / 关键词", height=100, placeholder="例如：网络安全、Barry、panel")

        if st.button("检索", type="primary") and q.strip():
            if mode.startswith("关键词"):
                terms = _tokenize(q)
                ranked: list[tuple[float, dict]] = []
                for v in videos:
                    blob = _keyword_blob(v)
                    sc = _score(blob, terms)
                    ranked.append((sc, v))
                ranked.sort(key=lambda x: -x[0])
                st.subheader("结果（关键词）")
                shown = 0
                for sc, v in ranked:
                    if sc <= 0:
                        continue
                    shown += 1
                    if shown > top_k:
                        break
                    _show_hit(st, shown, sc, v, score_label=f"score={sc:.2f}")
                if shown == 0:
                    st.info("没有命中（试换词，或检查索引是否含 person_dialogue）。")

            else:
                if not faiss_p or not meta_p:
                    st.error("请先运行 build_faiss_index.py 生成 .faiss 与 .embed_meta.json")
                else:
                    ranked_sem = _semantic_rank(q, Path(idx_path), faiss_p, meta_p, top_k)
                    st.subheader("结果（语义 / 余弦）")
                    if not ranked_sem:
                        st.info("无结果")
                    else:
                        for i, (sim, vid) in enumerate(ranked_sem, start=1):
                            v = id_to_row.get(vid) or {}
                            _show_hit(st, i, sim, v, score_label=f"cosine≈{sim:.3f}")

        st.divider()
        st.subheader("索引内全部视频")
        for v in videos:
            names = ", ".join(v.get("people_names") or []) or "—"
            st.markdown(
                f"- **{v.get('id')}** · {v.get('duration_sec')}s · 人名提示: {names} · 修改 {v.get('file_mtime_iso')}"
            )


def _show_hit(st, rank: int, sc: float, v: dict, score_label: str) -> None:
    with st.expander(f"[{rank}] {v.get('id', '?')} — {score_label} — {v.get('duration_sec', '?')}s"):
        st.write("**文件**", v.get("video_path"))
        st.write("**时长（秒）**", v.get("duration_sec"))
        st.write("**文件时间（UTC）**", v.get("file_mtime_iso"))
        st.caption(v.get("file_mtime_note", ""))
        st.write("**摘要（Whisper 开头）**", v.get("summary_snippet", ""))
        if v.get("people_names"):
            st.write("**人名（融合导出）**", ", ".join(v.get("people_names") or []))
        if (v.get("people_hints") or "").strip():
            st.text_area("people_hints（节选）", (v.get("people_hints") or "")[:4000], height=120)
        st.write("**证据 JSON**")
        st.text(v.get("florence_evidence_path", ""))
        st.text(v.get("whisper_cache_path", ""))
        if v.get("person_dialogue_path"):
            st.text(v.get("person_dialogue_path"))


@st.cache_resource
def _load_sentence_model(model_id: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


def _semantic_rank(
    query: str,
    library_index_path: Path,
    faiss_path: Path,
    meta_path: Path,
    top_k: int,
) -> list[tuple[float, str]]:
    import faiss  # type: ignore
    import numpy as np

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_id = meta.get("model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    model = _load_sentence_model(model_id)
    index = faiss.read_index(str(faiss_path))
    qv = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    if qv.dtype != np.float32:
        qv = qv.astype(np.float32)
    k = min(top_k, int(meta.get("num_vectors", 1)))
    scores, idxs = index.search(qv, k)
    row = scores[0]
    ix = idxs[0]
    video_ids: list[str] = meta.get("video_ids") or []
    out: list[tuple[float, str]] = []
    for s, j in zip(row, ix):
        if j < 0 or j >= len(video_ids):
            continue
        out.append((float(s), video_ids[j]))
    return out


if __name__ == "__main__":
    main()
