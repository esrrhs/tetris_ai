#!/bin/bash
# Append a detached eval's final result to logs/best_history.log once it exits,
# so long record runs started from a terminal session are not lost.
# Usage: scripts/watch_eval.sh <pid> <logfile> <tag>
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID="$1"
LOG="$2"
TAG="$3"

while kill -0 "$PID" 2>/dev/null; do sleep 300; done

line=$(grep -E '^score=' "$LOG" 2>/dev/null | tail -1)
[ -z "$line" ] && line="(no final score line) $(tail -1 "$LOG" 2>/dev/null)"
printf '%s %s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$TAG" "$line" \
  >>"$ROOT/logs/best_history.log"