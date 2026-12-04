#!/bin/bash
# Crash-safe long eval: re-runs the agent from its --state-ckpt until the game
# ends (final `score=` line printed by THIS run) or hits --max-pieces.
# Multi-day runs survive crashes/reboots without losing progress.
#
# Appending to an existing OUT is safe: only lines printed by the current
# invocation count as a result, so "bump MAXP and relaunch" continues a capped
# game from its state file instead of exiting on the previous final line.
#
# Usage:
#   BIN=./build/tetris_ai_eval OUT=logs/x.log STATE=logs/x.state MAXP=100000000 \
#   ARGS="--ckpt ckpt_dagger1_iter4 --hidden 256 --state-features zero --backend cpu \
#         --seed 7002 --guard --guard-height 12 --guard-holes 8 --games 1" \
#   bash scripts/eval_resume.sh
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=${BIN:-./build/tetris_ai_eval}
OUT=${OUT:?OUT required}
STATE=${STATE:?STATE required}
MAXP=${MAXP:-100000000}
SAVE_EVERY=${SAVE_EVERY:-100000}
ARGS=${ARGS:-}
SNAP_DIR=${SNAP_DIR:-}
LABEL=${LABEL:-$(basename "$OUT" .log)}
HISTORY=${HISTORY:-logs/best_history.log}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SNAP_ARG=""
[ -n "$SNAP_DIR" ] && SNAP_ARG="--state-snap-dir $SNAP_DIR"

for _ in 1 2 3 4 5 6 7 8 9 10; do
  start=0
  [ -f "$OUT" ] && start=$(wc -l <"$OUT" | tr -d ' ')
  echo "[wrapper] invocation start $(date '+%Y-%m-%d %H:%M:%S') maxp=$MAXP state=$STATE" >>"$OUT"
  # shellcheck disable=SC2086
  "$BIN" $ARGS --max-pieces "$MAXP" $SNAP_ARG \
    --state-ckpt "$STATE" --save-every "$SAVE_EVERY" >>"$OUT" 2>&1 </dev/null
  code=$?
  final=""
  if [ -f "$OUT" ]; then
    final=$(tail -n "+$((start + 1))" "$OUT" | grep -E '^score=' | tail -1)
  fi
  if [ -n "$final" ]; then
    echo "$(date '+%Y-%m-%d %H:%M') $LABEL final: $final" >>"$HISTORY"
    echo "$final"
    exit 0
  fi
  echo "[watchdog] eval exited code=$code without final score; resuming in 10s" >>"$OUT"
  sleep 10
done
echo "[watchdog] $LABEL gave up after repeated early exits" >>"$OUT"
exit 1
