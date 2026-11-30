#!/usr/bin/env bash
# DAgger fine-tune of the champion toward the deathless heuristic teacher,
# then a guarded 12/8 screen on seed 5005 (baseline: cap-alive 106,735,340).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASE="${BASE:-ckpt_best_auto}"
OUT="${OUT:-ckpt_dagger1}"
ITERS="${ITERS:-12}"
GAMES="${GAMES:-6}"
STEPS="${STEPS:-2000}"
THREADS="${THREADS:-1}"
LR="${LR:-1e-4}"
SCREEN_SEED="${SCREEN_SEED:-5005}"
SCREEN_CAP="${SCREEN_CAP:-1500000}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs

nohup ./build/tetris_ai_pretrain \
  --resume "$BASE" --out "$OUT" \
  --iters "$ITERS" --games "$GAMES" --steps "$STEPS" --threads "$THREADS" \
  --hidden 256 --state-features zero --backend cpu \
  --lr "$LR" --epochs 3 --mb 256 \
  --student-prob-start 0.5 --student-prob-end 0.95 \
  --eval-pieces 3000 --eval-games 1 --seed 11 \
  > "logs/dagger_${OUT}.log" 2>&1 < /dev/null &
PRETRAIN_PID=$!
echo "pretrain pid=$PRETRAIN_PID log=logs/dagger_${OUT}.log"

while kill -0 "$PRETRAIN_PID" 2>/dev/null; do sleep 60; done
echo "pretrain exited; starting guarded screen"

nohup ./build/tetris_ai_eval --ckpt "$OUT" --hidden 256 --state-features zero \
  --backend cpu --max-pieces "$SCREEN_CAP" --games 1 --seed "$SCREEN_SEED" \
  --guard --guard-height 12 --guard-holes 8 \
  > "logs/eval_dagger1_g12_${SCREEN_SEED}.log" 2>&1 < /dev/null &
EVAL_PID=$!
echo "screen pid=$EVAL_PID log=logs/eval_dagger1_g12_${SCREEN_SEED}.log"
bash scripts/watch_eval.sh "$EVAL_PID" "logs/eval_dagger1_g12_${SCREEN_SEED}.log" \
  "dagger1+guard12/8 seed=${SCREEN_SEED} ${SCREEN_CAP}cap"