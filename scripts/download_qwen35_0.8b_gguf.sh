#!/usr/bin/env bash
# Download Qwen3.5-0.8B Q4_K_M GGUF (~508MB, fits 8GB Mac + Metal).
# Mirror: HF_ENDPOINT=https://hf-mirror.com ./scripts/download_qwen35_0.8b_gguf.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$ROOT/.llama_models}"
mkdir -p "$LOCAL_DIR"
HF="${ROOT}/.venv/bin/hf"
[[ -x "$HF" ]] || HF="hf"
exec "$HF" download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --local-dir "$LOCAL_DIR"
