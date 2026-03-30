#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/sample/benchmark_run/nohup.log"
JSONL="$ROOT/sample/benchmark_run/benchmark_events.jsonl"
echo "=== tail log (Ctrl+C to stop) ==="
test -f "$LOG" && tail -f "$LOG" || { echo "No $LOG yet"; exit 1; }
