#!/usr/bin/env bash
# Example: run Qwen-family GGUF with Homebrew llama.cpp (Metal on Apple Silicon).
#
# Prereq: brew install llama.cpp
#
# Recommended (Qwen3.5 0.8B, ~508MB Q4_K_M, Metal-friendly on 8GB Mac):
#   ./scripts/download_qwen35_0.8b_gguf.sh
#
# Older tiny smoke (~470MB Qwen2.5 0.5B):
#   hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf --local-dir .llama_models
#
# Jackrong Qwen3.5-9B Opus-reasoning distilled (resume + optional mirror):
#   ./scripts/download_hf_gguf.sh
#   HF_ENDPOINT=https://hf-mirror.com ./scripts/download_hf_gguf.sh
# Other quants: second arg = Qwen3.5-9B.Q2_K.gguf | .Q4_K_S.gguf | .Q8_0.gguf ...
# Then: MODEL=.llama_models/Qwen3.5-9B.Q4_K_M.gguf ./scripts/run_llama_gguf_example.sh
# Optional reasoning UI: add  -rea auto  (see llama-cli -h).
#
# Interactive chat: drop -st and omit -p (then type at the prompt).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEF08="$ROOT/.llama_models/Qwen3.5-0.8B-Q4_K_M.gguf"
DEF05="$ROOT/.llama_models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
if [[ -z "${MODEL:-}" ]]; then
  if [[ -f "$DEF08" ]]; then MODEL="$DEF08"
  else MODEL="$DEF05"; fi
fi
if [[ ! -f "$MODEL" ]]; then
  echo "Missing GGUF: $MODEL" >&2
  echo "Run: ./scripts/download_qwen35_0.8b_gguf.sh   or see comments in this script." >&2
  exit 1
fi
exec llama-cli -m "$MODEL" -cnv -st -p "${PROMPT:-用一句话介绍你自己。}" -n "${N_PREDICT:-128}" --no-warmup "$@"
