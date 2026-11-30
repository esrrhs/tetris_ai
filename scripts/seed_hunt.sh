#!/bin/bash
# Sequential seed hunter for the u802 + latch-guard record recipe.
# Runs each untried seed until natural death (or MAXP), appends outcome to a
# ledger, then moves to the next seed. The ledger is the crash-safe cursor:
# completed seeds are skipped, so launchd may restart this script safely.
#
# Seeds come from logs/seed_hunt_seeds.txt (one per line, optional), else from
# START..START+COUNT-1. The list is re-read every cycle, so seeds appended to
# the file are picked up without a restart. When nothing is pending the script
# idles instead of exiting, keeping the launchd slot alive for days.
#
# Usage: START=5017 COUNT=40 MAXP=200000000 bash scripts/seed_hunt.sh
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=${BIN:-./build/tetris_ai_eval_ckpt}
START=${START:-5017}
COUNT=${COUNT:-200}
MAXP=${MAXP:-200000000}
SAVE_EVERY=${SAVE_EVERY:-100000}
LEDGER=${LEDGER:-logs/seed_hunt_ledger.log}
SEEDS_FILE=${SEEDS_FILE:-logs/seed_hunt_seeds.txt}
ARGS_EXTRA=${ARGS_EXTRA:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs

while true; do
  seeds=()
  if [ -f "$SEEDS_FILE" ]; then
    while read -r s; do [ -n "$s" ] && seeds+=("$s"); done <"$SEEDS_FILE"
  fi
  if [ ${#seeds[@]} -eq 0 ]; then
    for ((i = 0; i < COUNT; i++)); do seeds+=($((START + i))); done
  fi

  pending=0
  for s in "${seeds[@]}"; do
    grep -q "^seed=$s " "$LEDGER" 2>/dev/null && continue
    pending=1
    log="logs/hunt_g12_$s.log"
    st="logs/state_hunt_g12_$s.state"
    echo "[hunt] $(date '+%F %T') start seed=$s maxp=$MAXP"
    fin=""
    for try in 1 2 3; do
      off=$(wc -c <"$log" 2>/dev/null | tr -d ' '); off=${off:-0}
      nice -n 15 "$BIN" --ckpt ckpt_bc_ppo --hidden 256 --state-features zero \
        --backend cpu --seed "$s" --guard --guard-height 12 --guard-holes 8 \
        --games 1 --max-pieces "$MAXP" --state-ckpt "$st" \
        --save-every "$SAVE_EVERY" $ARGS_EXTRA >>"$log" 2>&1 </dev/null
      # Only a final line written by THIS attempt counts; an older score= line
      # from a previous attempt must never be re-harvested into the ledger.
      fin=$(tail -c +$((off + 1)) "$log" | grep -E '^score=' | tail -1)
      [ -n "$fin" ] && break
      echo "[hunt] seed=$s attempt $try exited without a final line; resuming in 20s"
      sleep 20
    done
    if [ -n "$fin" ]; then
      echo "seed=$s $(date '+%F %T') $fin" >>"$LEDGER"
      echo "[hunt] $(date '+%F %T') done seed=$s $fin"
    else
      echo "seed=$s $(date '+%F %T') crash=1" >>"$LEDGER"
      echo "[hunt] $(date '+%F %T') giving up seed=$s after 3 attempts"
    fi
  done

  if [ "$pending" -eq 0 ]; then
    echo "[hunt] $(date '+%F %T') no pending seeds; idling (append to $SEEDS_FILE)"
    sleep 600
  fi
done
