#!/usr/bin/env bash
# PPO fine-tune from the DAgger-distilled weights: recover score density
# (combo building) while keeping the distilled policy's safety.
# Distilled+guard runs at ~22 score/pc vs the champion's ~71; teacher-style
# play only wins on score if survival becomes effectively unbounded.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASE="${BASE:-ckpt_dagger1_final}"
OUT="${OUT:-ckpt_dagger_ppo}"
UPDATES="${UPDATES:-40}"
GAMES="${GAMES:-4}"
LR="${LR:-1e-4}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

nohup ./build/tetris_ai_train --resume "$BASE" --out "$OUT" \
  --hidden 256 --state-features zero --backend cpu --threads 1 \
  --games "$GAMES" --max-steps 4000 --epochs 3 --mb 1024 --lr "$LR" \
  --ent 0.02 --gamma 0.999 --death-penalty -50 --survival-bonus 0.05 \
  --updates "$UPDATES" --snapshot-every 1 \
  > "logs/dagger_ppo_train.log" 2>&1 < /dev/null &
echo "ppo pid=$! log=logs/dagger_ppo_train.log out=$OUT"

# Screen after training: guarded 12/8, 500k, seed 7002 (u802 died 415,098).
while kill -0 "$!" 2>/dev/null; do sleep 120; done
nohup ./build/tetris_ai_eval --ckpt "$OUT" --hidden 256 --state-features zero \
  --backend cpu --max-pieces 500000 --games 1 --seed 7002 \
  --guard --guard-height 12 --guard-holes 8 \
  > "logs/eval_daggerppo_g12_7002.log" 2>&1 < /dev/null &
P=$!
bash scripts/watch_eval.sh "$P" "logs/eval_daggerppo_g12_7002.log" "dagger-ppo+12/8 seed=7002 500k"