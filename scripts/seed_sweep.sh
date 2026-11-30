#!/usr/bin/env bash
# Unattended long-game seed screen: champion checkpoint + sticky guard 12/8.
# Each seed runs to CAP pieces or death; one CSV line per seed in logs/sweep_results.csv.
# Usage: scripts/seed_sweep.sh [seed ...]   (env: CKPT, CAP, JOBS)
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/tetris_ai_eval"
CKPT="${CKPT:-$ROOT/ckpt_best_auto}"
CAP="${CAP:-1500000}"
JOBS="${JOBS:-2}"
SEEDS="${*:-5005 5006 5007 5008}"

cd "$ROOT" || exit 1
OUT="logs/sweep_results.csv"

for s in $SEEDS; do
  while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$JOBS" ]; do sleep 10; done
  (
    log="logs/sweep_${s}.log"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 "$BIN" \
      --ckpt "$CKPT" --hidden 256 --state-features zero --backend cpu \
      --max-pieces "$CAP" --games 1 --seed "$s" \
      --guard --guard-height 12 --guard-holes 8 > "$log" 2>&1
    score_line="$(grep -E '^score=' "$log" | tail -1)"
    if [ -z "$score_line" ]; then
      score_line="$(grep -E '^\[progress\]' "$log" | tail -1)"
    fi
    printf '%s,%s\n' "$s" "$score_line" >> "$OUT"
  ) &
done
wait