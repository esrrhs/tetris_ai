#!/bin/bash
# 查看本机训练状态：launchd 是否在跑、进度、最近几次评估。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOGDIR="${LOGDIR:-$ROOT/logs}"

echo "== launchd =="
launchctl list 2>/dev/null | awk 'NR==1 || /tetris/ {print}'

echo
echo "== status =="
[ -f "$LOGDIR/status.txt" ] && cat "$LOGDIR/status.txt" || echo "(还没有 status.txt)"

echo
echo "== 最近 10 次评估 =="
if [ -f "$LOGDIR/eval_history.csv" ]; then
  { head -1 "$LOGDIR/eval_history.csv"; tail -n +2 "$LOGDIR/eval_history.csv" | tail -10; } \
    | column -s, -t 2>/dev/null || tail -10 "$LOGDIR/eval_history.csv"
else
  echo "(还没有评估记录)"
fi

echo
echo "== 训练日志尾部 =="
tail -5 "$LOGDIR/train.log" 2>/dev/null || echo "(还没有 train.log)"

echo
echo "提示：完整日志 $LOGDIR/train.log ；评估明细 $LOGDIR/eval.log"
