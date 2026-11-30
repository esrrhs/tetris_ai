#!/bin/bash
# Watch logs/sweep_results.csv; when a screened seed that hit its piece cap
# (hit_cap=true) appears, launch its 6M-piece death-run automatically.
# Usage: scripts/extend_on_cap.sh <seed>...
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/tetris_ai_eval"
CKPT="${CKPT:-$ROOT/ckpt_best_auto}"
CSV="$ROOT/logs/sweep_results.csv"
CAP="${EXT_CAP:-6000000}"

cd "$ROOT" || exit 1

for seed in "$@"; do
  while :; do
    line=$(awk -F, -v s="$seed" '$1==s {print; exit}' "$CSV" 2>/dev/null)
    [ -n "$line" ] && break
    sleep 60
  done
  case "$line" in
    *hit_cap=true*)
      log="logs/eval_u802_g12_${seed}_death.log"
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 8 "$BIN" \
        --ckpt "$CKPT" --hidden 256 --state-features zero --backend cpu \
        --max-pieces "$CAP" --games 1 --seed "$seed" \
        --guard --guard-height 12 --guard-holes 8 >"$log" 2>&1 < /dev/null &
      pid=$!
      bash scripts/watch_eval.sh "$pid" "$log" "u802+guard12/8 seed=$seed 6M extension final:" \
        >/dev/null 2>&1 < /dev/null &
      ;;
  esac
done