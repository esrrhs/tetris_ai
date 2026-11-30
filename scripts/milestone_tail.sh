#!/bin/bash
# Append a timestamped line to logs/best_history.log every time a running
# campaign crosses a 100M-score boundary (per seed). Survives the agent session
# via nohup; restart it after a reboot (logs keep every progress line anyway).
#   nohup bash scripts/milestone_tail.sh >>logs/milestone_tail.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
HISTORY=${HISTORY:-logs/best_history.log}
LOGS=(${LOGS:-logs/eval_u802_g12_5015.log logs/eval_u802_rel106_5005.log logs/eval_u802_rel106_5005.log logs/eval_teacher_5002_200m.log})

tail -F -n 0 "${LOGS[@]}" 2>/dev/null |
awk '
  !/\[progress\]/ { next }
  {
    seed=""; pcs=0; s=-1
    if (match($0, /seed=[0-9]+/))  seed=substr($0, RSTART+5, RLENGTH-5)
    if (match($0, /pieces=[0-9]+/)) pcs=substr($0, RSTART+7, RLENGTH-7)+0
    if (match($0, /score=[0-9]+/))  s=substr($0, RSTART+6, RLENGTH-6)+0
    if (seed == "" || s < 0) next
    m = int(s / 100000000)
    if (m < 1) next
    key = seed "_" m
    if (key in seen) next
    seen[key] = 1
    print "MILESTONE seed=" seed " score=" s " pieces=" pcs
  }' |
while read -r line; do
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$line" >>"$HISTORY"
done
