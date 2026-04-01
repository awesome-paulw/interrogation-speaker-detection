#!/usr/bin/env bash
# Quick local checks: llama.cpp + GGUF (Metal on Apple Silicon when available).
# Run from repo root: ./scripts/smoke_llama_gguf.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v llama-cli >/dev/null 2>&1; then
  echo "llama-cli not found. Install: brew install llama.cpp" >&2
  exit 1
fi

QWEN35="$ROOT/.llama_models/Qwen3.5-0.8B-Q4_K_M.gguf"
SMALL="$ROOT/.llama_models/qwen2.5-0.5b-instruct-q4_k_m.gguf"

if [[ ! -f "$QWEN35" ]]; then
  echo "Missing: $QWEN35" >&2
  echo "Download: ./scripts/download_qwen35_0.8b_gguf.sh" >&2
  exit 1
fi

echo "=== Smoke A: Qwen3.5-0.8B Q4_K_M (default for M2 8GB + Metal) ==="
llama-cli -m "$QWEN35" -cnv -st -rea off -p "1+1等于几？只回答数字。" -n 48 --no-warmup 2>&1 | tail -18

if [[ -f "$SMALL" ]]; then
  echo ""
  echo "=== Smoke B: Qwen2.5-0.5B (optional legacy tiny model) ==="
  llama-cli -m "$SMALL" -cnv -st -p "1+1=?" -n 32 --no-warmup 2>&1 | tail -12
fi

echo ""
echo "Smoke script finished."
