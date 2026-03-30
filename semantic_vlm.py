"""
Local small vision-language models for semantic frame descriptions.

Backends:
  - florence2: microsoft/Florence-2-base (~0.23B) — fast caption, wrapped as JSON schema
  - smolvlm: HuggingFaceTB/SmolVLM-Instruct — asks model for JSON (slower first download)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import torch

SEMANTIC_JSON_PROMPT = """You analyze a single video frame (often a panel / talk show).
Describe ONLY what is visually plausible from pixels. Do not invent real names unless readable on screen.

Return EXACTLY one JSON object (no markdown fences) with this schema:
{
  "scene": "one short sentence: setting + shot type",
  "visibility": "good|fair|poor — how clearly faces/bodies can be seen",
  "people": [
    {
      "id": "p1",
      "region": "left|center-left|center|center-right|right|unknown",
      "appearance": "short phrase: age cues, hair, facial hair, glasses, skin tone if clear",
      "clothing": "colors and garment types if visible",
      "activity": "speaking|listening|looking away|gesturing|unknown",
      "confidence": 0.0
    }
  ],
  "count_estimate": null,
  "notes": "optional caveats"
}

Use 1–8 entries in "people" if individuals can be separated; if only a crowd or tiny faces, set people to [] and explain in notes. confidence is 0–1. count_estimate: integer or null if unknown."""


def _pick_device() -> tuple[str, torch.dtype]:
    forced = (os.environ.get("SEMANTIC_VLM_DEVICE") or "").strip().lower()
    if forced == "cpu":
        return "cpu", torch.float32
    if forced == "cuda" and torch.cuda.is_available():
        return "cuda", torch.float16
    if forced == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float32
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def _florence_od_is_person_label(lb: Any) -> bool:
    if lb is None:
        return False
    s = str(lb).lower().strip()
    if s in ("person", "man", "woman", "boy", "girl", "child", "baby", "adult", "human"):
        return True
    return "person" in s


def parse_json_from_model_text(text: str) -> dict[str, Any]:
    """Strip code fences and extract first {...} block."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(s[start : end + 1])


@dataclass
class SmolVLMConfig:
    model_id: str = "HuggingFaceTB/SmolVLM-Instruct"
    max_new_tokens: int = 512


class LocalSmolVLM:
    """Lazy-loaded SmolVLM-Instruct for single-frame JSON-style descriptions."""

    def __init__(self, cfg: SmolVLMConfig | None = None):
        self.cfg = cfg or SmolVLMConfig()
        self._processor = None
        self._model = None
        self._device = None
        self._dtype = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._device, self._dtype = _pick_device()
        mid = self.cfg.model_id
        print(f"[semantic_vlm] Loading SmolVLM {mid} on {self._device} …", flush=True)
        self._processor = AutoProcessor.from_pretrained(mid)
        try:
            self._model = AutoModelForVision2Seq.from_pretrained(
                mid,
                dtype=self._dtype,
                trust_remote_code=True,
            ).to(self._device)
        except TypeError:
            self._model = AutoModelForVision2Seq.from_pretrained(
                mid,
                torch_dtype=self._dtype,
                trust_remote_code=True,
            ).to(self._device)
        self._model.eval()

    def describe_pil(self, image) -> dict[str, Any]:
        """image: PIL.Image RGB. Returns dict with semantic fields + meta."""
        self._ensure_loaded()
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("expected PIL.Image")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": SEMANTIC_JSON_PROMPT},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self._processor(
            text=prompt,
            images=[image],
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
            )
        in_len = inputs["input_ids"].shape[1]
        gen_only = out_ids[0, in_len:]
        raw = self._processor.decode(gen_only, skip_special_tokens=True).strip()

        try:
            data = parse_json_from_model_text(raw)
            data["_meta"] = {
                "backend": "smolvlm",
                "model_id": self.cfg.model_id,
                "device": self._device,
                "raw_text": raw,
                "parse_ok": True,
            }
            return data
        except (json.JSONDecodeError, ValueError):
            return {
                "scene": raw[:500],
                "visibility": "unknown",
                "people": [],
                "count_estimate": None,
                "notes": "model did not return valid JSON",
                "_meta": {
                    "backend": "smolvlm",
                    "model_id": self.cfg.model_id,
                    "device": self._device,
                    "raw_text": raw,
                    "parse_ok": False,
                },
            }


@dataclass
class Florence2Config:
    model_id: str = "microsoft/Florence-2-base"
    max_new_tokens: int = 384
    # Microsoft README: num_beams=3 + do_sample=False for stable decoding
    num_beams: int = 3
    run_caption: bool = True
    run_od: bool = True
    run_dense_region: bool = False


class LocalFlorence2:
    """
    Florence-2 only accepts fixed task tokens (not free-form prompts), e.g.:
      <MORE_DETAILED_CAPTION>, <OD>, <DENSE_REGION_CAPTION>
    For reproducible output: do_sample=False, num_beams=3, and post_process_generation().
    """

    def __init__(self, cfg: Florence2Config | None = None):
        self.cfg = cfg or Florence2Config()
        self._processor = None
        self._model = None
        self._device = None
        self._dtype = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._device, self._dtype = _pick_device()
        mid = self.cfg.model_id
        print(f"[semantic_vlm] Loading Florence-2 {mid} on {self._device} …", flush=True)
        self._processor = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        # Newer transformers probe SDPA during init; remote-code Florence-2 can lack hooks — force eager.
        _common = {"trust_remote_code": True, "attn_implementation": "eager"}
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                mid, dtype=self._dtype, **_common
            ).to(self._device)
        except TypeError:
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    mid, torch_dtype=self._dtype, **_common
                ).to(self._device)
            except TypeError:
                self._model = AutoModelForCausalLM.from_pretrained(
                    mid, trust_remote_code=True, torch_dtype=self._dtype
                ).to(self._device)
        self._model.eval()

    def _run_task(self, image, task_prompt: str) -> tuple[str, Any]:
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("expected PIL.Image")
        inputs = self._processor(text=task_prompt, images=image, return_tensors="pt")
        pv = inputs["pixel_values"].to(self._device, dtype=self._dtype)
        ids = inputs["input_ids"].to(self._device)
        with torch.inference_mode():
            gen = self._model.generate(
                input_ids=ids,
                pixel_values=pv,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                num_beams=self.cfg.num_beams,
                use_cache=False,
            )
        raw = self._processor.batch_decode(gen, skip_special_tokens=False)[0]
        w, h = image.size
        try:
            parsed = self._processor.post_process_generation(
                raw, task=task_prompt, image_size=(w, h)
            )
        except Exception:
            parsed = None
        return raw, parsed

    def describe_pil(self, image) -> dict[str, Any]:
        from PIL import Image

        self._ensure_loaded()
        if not isinstance(image, Image.Image):
            raise TypeError("expected PIL.Image")

        caption_text = ""
        od_parsed = None
        dense_parsed = None
        raws: dict[str, str] = {}

        if self.cfg.run_caption:
            raw, parsed = self._run_task(image, "<MORE_DETAILED_CAPTION>")
            raws["MORE_DETAILED_CAPTION"] = raw[:2500]
            if isinstance(parsed, dict):
                for _k, v in parsed.items():
                    if isinstance(v, str):
                        caption_text = v.strip()
                        break
            if not caption_text:
                caption_text = raw
                for noise in ("<MORE_DETAILED_CAPTION>", "</s>", "<s>"):
                    caption_text = caption_text.replace(noise, "").strip()

        people: list[dict[str, Any]] = []
        count_est = None

        if self.cfg.run_od:
            raw, parsed = self._run_task(image, "<OD>")
            raws["OD"] = raw[:2500]
            od_parsed = parsed
            if isinstance(parsed, dict):
                for _k, block in parsed.items():
                    if not isinstance(block, dict):
                        continue
                    labels = block.get("labels") or []
                    bboxes = block.get("bboxes") or []
                    idxs = [i for i, lb in enumerate(labels) if _florence_od_is_person_label(lb)]
                    count_est = len(idxs) if idxs else None
                    for j, i in enumerate(idxs):
                        lb = labels[i]
                        box = bboxes[i] if i < len(bboxes) else None
                        people.append(
                            {
                                "id": f"od_{j+1}",
                                "region": "unknown",
                                "appearance": str(lb) if lb else "person",
                                "clothing": "",
                                "activity": "unknown",
                                "confidence": 0.7,
                                "bbox_xyxy": box,
                            }
                        )
                    break

        if self.cfg.run_dense_region:
            raw, parsed = self._run_task(image, "<DENSE_REGION_CAPTION>")
            raws["DENSE_REGION_CAPTION"] = raw[:4000]
            dense_parsed = parsed

        low = caption_text.lower()
        visibility = "fair"
        if any(
            w in low
            for w in (
                "tiny",
                "small face",
                "blurry",
                "unclear",
                "cannot see",
                "not visible",
                "distant",
                "far away",
            )
        ):
            visibility = "poor"
        if any(w in low for w in ("clear", "close-up", "close up", "sharp")):
            visibility = "good"

        return {
            "scene": caption_text[:1200],
            "visibility": visibility,
            "people": people,
            "count_estimate": count_est,
            "florence": {
                "caption_parsed_hint": "Use official task tokens only; no custom prompts.",
                "object_detection": od_parsed,
                "dense_region_caption": dense_parsed,
            },
            "notes": (
                "Florence-2: caption from <MORE_DETAILED_CAPTION>; "
                "people[] from <OD> person-like labels+bboxes when run_od=True. "
                f"Stability: do_sample=False, num_beams={self.cfg.num_beams}, post_process_generation; "
                "generate(use_cache=False) avoids cache bugs with some transformers+Florence builds."
            ),
            "_meta": {
                "backend": "florence2",
                "model_id": self.cfg.model_id,
                "device": self._device,
                "num_beams": self.cfg.num_beams,
                "raw_decode_by_task": raws,
                "parse_ok": True,
            },
        }


def build_semantic_backend(
    name: str,
    *,
    model_id: str | None = None,
    max_new_tokens: int = 384,
    florence_num_beams: int | None = None,
    florence_caption: bool = True,
    florence_od: bool = True,
    florence_dense_region: bool = False,
):
    n = name.strip().lower()
    if n == "florence2":
        cfg = Florence2Config(
            model_id=model_id or Florence2Config.model_id,
            max_new_tokens=max_new_tokens,
            num_beams=florence_num_beams
            if florence_num_beams is not None
            else Florence2Config.num_beams,
            run_caption=florence_caption,
            run_od=florence_od,
            run_dense_region=florence_dense_region,
        )
        return LocalFlorence2(cfg)
    if n in ("smolvlm", "smol_vlm"):
        cfg = SmolVLMConfig(
            model_id=model_id or SmolVLMConfig.model_id,
            max_new_tokens=max_new_tokens,
        )
        return LocalSmolVLM(cfg)
    raise ValueError(f"Unknown backend {name!r}; use florence2 or smolvlm")
