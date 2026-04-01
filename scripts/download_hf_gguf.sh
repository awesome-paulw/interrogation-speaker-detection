#!/usr/bin/env bash
# Download a single GGUF from Hugging Face (hf download / huggingface-cli; resumable).
# Incomplete files are resumed automatically (same cache as huggingface_hub).
#
# Mirror (e.g. China):   export HF_ENDPOINT=https://hf-mirror.com
# Faster parallel I/O:    pip install hf_transfer && export HF_HUB_ENABLE_HF_TRANSFER=1
# Private / gated repo:  export HF_TOKEN=hf_...
#
# Examples:
#   ./scripts/download_hf_gguf.sh
#   ./scripts/download_hf_gguf.sh Jackrong/... Qwen3.5-9B.Q4_K_M.gguf
#   HF_ENDPOINT=https://hf-mirror.com ./scripts/download_hf_gguf.sh
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$ROOT/.llama_models}"

DEFAULT_REPO="Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-GGUF"
DEFAULT_FILE="Qwen3.5-9B.Q4_K_M.gguf"

usage() {
  cat <<'EOF'
Resumable GGUF download via hf (preferred) or huggingface-cli.

If a run waits forever on ".gguf.lock", stop other download processes, remove that
.lock file under .llama_models/.cache/huggingface/download/, then re-run.

  HF_ENDPOINT=https://hf-mirror.com   # optional mirror
  HF_HUB_ENABLE_HF_TRANSFER=1        # optional, after: pip install hf_transfer
  HF_TOKEN=...                        # gated / private repos

Usage:
EOF
  echo "  $0 [REPO FILE [LOCAL_DIR]]"
  echo ""
  echo "Defaults: REPO=$DEFAULT_REPO"
  echo "          FILE=$DEFAULT_FILE"
  echo "          LOCAL_DIR=$LOCAL_DIR (override with LOCAL_DIR=... or 3rd arg)"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

REPO="${1:-$DEFAULT_REPO}"
FILE="${2:-$DEFAULT_FILE}"
if [[ -n "${3:-}" ]]; then
  LOCAL_DIR="$3"
fi

mkdir -p "$LOCAL_DIR"

if [[ -x "$ROOT/.venv/bin/hf" ]]; then
  HFCMD=( "$ROOT/.venv/bin/hf" download "$REPO" "$FILE" --local-dir "$LOCAL_DIR" )
elif command -v hf >/dev/null 2>&1; then
  HFCMD=( hf download "$REPO" "$FILE" --local-dir "$LOCAL_DIR" )
elif [[ -x "$ROOT/.venv/bin/huggingface-cli" ]]; then
  HFCMD=( "$ROOT/.venv/bin/huggingface-cli" download "$REPO" "$FILE" --local-dir "$LOCAL_DIR" )
elif command -v huggingface-cli >/dev/null 2>&1; then
  HFCMD=( huggingface-cli download "$REPO" "$FILE" --local-dir "$LOCAL_DIR" )
else
  echo "hf / huggingface-cli not found. Install: pip install huggingface_hub" >&2
  exit 1
fi

echo "Repo:    $REPO"
echo "File:    $FILE"
echo "Out dir: $LOCAL_DIR"
echo "HF_ENDPOINT: ${HF_ENDPOINT:-<default https://huggingface.co>}"
if [[ "${HF_HUB_ENABLE_HF_TRANSFER:-}" == "1" ]]; then
  echo "HF_HUB_ENABLE_HF_TRANSFER=1 (hf_transfer)"
fi
echo ""

exec "${HFCMD[@]}"
