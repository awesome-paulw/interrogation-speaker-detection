#!/usr/bin/env bash
# Start long-running benchmark in background; monitor with:
#   tail -f sample/benchmark_run/nohup.log
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/.mpl" "$ROOT/sample/benchmark_run"
export MPLCONFIGDIR="$ROOT/.mpl"
export PYTHONUNBUFFERED=1
WHISPER_CACHE="${WHISPER_CACHE:-$ROOT/sample/eval_out/.whisper_cache_large-v3.json}"
if [[ ! -f "$WHISPER_CACHE" ]]; then
  echo "Missing whisper cache: $WHISPER_CACHE" >&2
  echo "Run eval_recall.py once first or set WHISPER_CACHE=" >&2
  exit 1
fi
nohup "$ROOT/.venv/bin/python" "$ROOT/benchmark_grid.py" \
  --data-dir "$ROOT/sample" \
  --whisper-cache "$WHISPER_CACHE" \
  --out-dir "$ROOT/sample/benchmark_run" \
  >>"$ROOT/sample/benchmark_run/nohup.log" 2>&1 &
echo $! >"$ROOT/sample/benchmark_run/pid.txt"
echo "Started PID $(cat "$ROOT/sample/benchmark_run/pid.txt")"
echo "Monitor: tail -f $ROOT/sample/benchmark_run/nohup.log"
echo "Events:  tail -f $ROOT/sample/benchmark_run/benchmark_events.jsonl"
