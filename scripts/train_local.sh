#!/bin/bash
# Tetris PPO 本机续训常驻驱动（launchd 调用）。
#
# 设计：
#   1. 分段跑：每个进程只跑 CHUNK 个 update，跑完立刻做一次评估，再起下一段。
#      这样任何时刻被 kill 都只损失最多 CHUNK 个 update 的进度。
#   2. 断点续跑：update 号存在 <CKPT>/meta.txt，训练侧每个 update 都写快照
#      （--snapshot-every 1），重启后自动从最新 update 继续。
#   3. 崩溃恢复：每次成功后把 checkpoint 复制到 *_last_good；连续失败两次
#      就回滚到 last_good 再继续。
#   4. 日志：logs/train.log（训练输出）、logs/eval.log（评估原始输出）、
#      logs/eval_history.csv（一行一次评估，方便对比）、logs/status.txt。
#
# 默认参数即最终 10 万块演示模型的训练配方（2026-12-04，update 2701）。
# 可用环境变量覆盖参数，默认值见下。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/tetris_ai_train"
EVAL_BIN="$ROOT/build/tetris_ai_eval"

export TETRIS_REWARD_SCALE="${TETRIS_REWARD_SCALE:-0.01}"
CKPT="${CKPT_DIR:-$ROOT/ckpt_ppo_long}"
SEED_CKPT="${SEED_CKPT:-$ROOT/ckpt_bc_ppo}"   # 首次启动时的种子权重
LAST_GOOD="${CKPT}_last_good"
BEST_DIR="${BEST_DIR:-$ROOT/ckpt_ppo_long_best}"  # 长视界评估最优权重（自动维护）
LOGDIR="${LOGDIR:-$ROOT/logs}"

TRAIN_LOG="$LOGDIR/train.log"
EVAL_LOG="$LOGDIR/eval.log"
CSV="$LOGDIR/eval_history.csv"
STATUS="$LOGDIR/status.txt"
PIDFILE="$LOGDIR/train.pid"
BEST_SCORE_FILE="$LOGDIR/best_score.txt"
BEST_HISTORY="$LOGDIR/best_history.log"

# 训练参数（最终 10 万块配方；hidden 256 / state-features zero）
CHUNK="${CHUNK:-5}"             # 每个进程跑几个 update
GAMES="${GAMES:-1}"             # 每个 update 的自我对局数（10 万步长局内存约 2GB）
MAX_STEPS="${MAX_STEPS:-100000}" # 每局步数上限（截断处用 V(s_T) bootstrap）
EPOCHS="${EPOCHS:-3}"
MB="${MB:-1024}"
LR="${LR:-2e-4}"
ENT="${ENT:-0.005}"
GAMMA="${GAMMA:-0.99999}"       # 有效视野约 1/(1-gamma) = 10 万步，覆盖整局
DEATH="${DEATH:--50000}"        # reward scale 0.01 后约 -500
SURVIVAL="${SURVIVAL:-1.0}"     # 每存活一步 +0.01（scale 后）
INIT_DIR="${INIT_DIR:-}"      # 深度状态课程目录（*.state）；空=关闭
INIT_PROB="${INIT_PROB:-0}"   # 每个训练对局从深度状态起步的概率
THREADS="${THREADS:-2}"        # rollout 线程数（8GB 机器留出余量）
OMP_THREADS="${OMP_THREADS:-2}"
HIDDEN="${HIDDEN:-256}"
SF="${SF:-zero}"

# 评估参数
EVAL_GAMES="${EVAL_GAMES:-5}"
EVAL_PIECES="${EVAL_PIECES:-10000}"
EVAL_SEED="${EVAL_SEED:-4001}"
GUARD_HEIGHT="${GUARD_HEIGHT:-12}"    # eval guard: tallest column trigger
GUARD_HOLES="${GUARD_HOLES:-8}"       # eval guard: hole-count trigger
MILESTONE="${MILESTONE:-25}"          # 每跨过 N 个 update 做一次长评估
MILESTONE_GAMES="${MILESTONE_GAMES:-3}"
MILESTONE_PIECES="${MILESTONE_PIECES:-100000}"

mkdir -p "$LOGDIR" "$CKPT"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$TRAIN_LOG"; }

meta_update() {
  local u
  u=$(awk '$1=="update"||$1=="updates"{print $2; exit}' "$CKPT/meta.txt" 2>/dev/null)
  echo "${u:-0}"
}

ensure_ckpt() {
  if [ ! -f "$CKPT/actor.pt" ]; then
    log "seed ckpt: $SEED_CKPT -> $CKPT"
    cp -f "$SEED_CKPT/actor.pt" "$CKPT/actor.pt"
    cp -f "$SEED_CKPT/critic.pt" "$CKPT/critic.pt"
    [ -f "$SEED_CKPT/meta.txt" ] && cp -f "$SEED_CKPT/meta.txt" "$CKPT/meta.txt"
  fi
}

save_last_good() {
  mkdir -p "$LAST_GOOD"
  for f in actor.pt critic.pt optim.pt meta.txt; do
    [ -f "$CKPT/$f" ] && cp -f "$CKPT/$f" "$LAST_GOOD/$f"
  done
}

restore_last_good() {
  [ -f "$LAST_GOOD/actor.pt" ] || return 0
  log "rollback: $LAST_GOOD -> $CKPT"
  for f in actor.pt critic.pt optim.pt meta.txt; do
    [ -f "$LAST_GOOD/$f" ] && cp -f "$LAST_GOOD/$f" "$CKPT/$f"
  done
}

csv_header() {
  [ -s "$CSV" ] || echo "time,update,kind,games,max_pieces,mean_score,mean_lines,mean_pieces,deaths,hit_cap" >"$CSV"
}

update_best() {  # $1=update $2=mean_score $3=mean_pieces $4=deaths
  local u=$1 score=$2 pieces=$3 deaths=$4 prev
  prev=$(cat "$BEST_SCORE_FILE" 2>/dev/null || echo 0)
  if awk -v a="$score" -v b="$prev" 'BEGIN{exit !(a > b)}'; then
    mkdir -p "$BEST_DIR"
    for f in actor.pt critic.pt optim.pt meta.txt; do
      [ -f "$CKPT/$f" ] && cp -f "$CKPT/$f" "$BEST_DIR/$f"
    done
    printf '%s\n' "$score" >"$BEST_SCORE_FILE"
    {
      echo "update $u (actor/critic/optim/meta archived)"
      echo "30k eval: mean_score=$score mean_pieces=$pieces deaths=$deaths"
      echo "saved $(date '+%Y-%m-%d %H:%M:%S')"
    } >"$BEST_DIR/README.txt"
    printf '%s update=%s mean_score=%s mean_pieces=%s deaths=%s\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" "$u" "$score" "$pieces" "$deaths" >>"$BEST_HISTORY"
    log "NEW BEST: update=$u mean_score=$score mean_pieces=$pieces deaths=$deaths -> $BEST_DIR"
  fi
}

run_eval() {  # $1=kind $2=games $3=max_pieces
  local kind=$1 g=$2 p=$3 out row u score pieces deaths
  u=$(meta_update)
  log "eval($kind) start: update=$u games=$g max_pieces=$p"
  out=$("$EVAL_BIN" --ckpt "$CKPT" --hidden "$HIDDEN" --state-features "$SF" \
        --backend cpu --max-pieces "$p" --games "$g" --seed "$EVAL_SEED" \
        --guard --guard-height "$GUARD_HEIGHT" --guard-holes "$GUARD_HOLES" 2>&1)
  printf '%s\n---\n' "$out" >>"$EVAL_LOG"
  row=$(printf '%s\n' "$out" | awk '/^summary/{
        for (i = 2; i <= NF; i++) { split($i, kv, "="); m[kv[1]] = kv[2] }
        printf "%s,%s,%s,%s,%s", m["mean_score"], m["mean_lines"], \
               m["mean_pieces"], m["deaths"], m["hit_cap"] }')
  if [ -z "$row" ]; then
    log "eval($kind) FAILED: $(printf '%s' "$out" | tail -2 | tr '\n' ' ')"
    return 1
  fi
  printf '%s,%s,%s,%s,%s,%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$u" "$kind" "$g" "$p" "$row" >>"$CSV"
  log "eval($kind) done: $row  (score,lines,pieces,deaths,hit_cap)"
  if [ "$kind" = "milestone" ]; then
    IFS=',' read -r score _ pieces deaths _ <<<"$row"
    update_best "$u" "$score" "$pieces" "$deaths"
  fi
}

write_status() {  # $1=update $2=chunk_seconds $3=updates_done $4=状态说明
  local per="?"
  [ "${3:-0}" -gt 0 ] && per=$(( $2 / $3 ))
  {
    echo "time            : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "checkpoint      : $CKPT"
    echo "update          : $1"
    echo "state           : ${4:-unknown}"
    [ "${3:-0}" -gt 0 ] && echo "last_chunk      : $3 updates in $2s (${per}s/update)"
    echo "training        : games=$GAMES max_steps=$MAX_STEPS epochs=$EPOCHS mb=$MB lr=$LR threads=$THREADS"
    echo "last_eval       : $(tail -1 "$CSV")"
    echo "best_30k        : update/best_score=$(cat "$BEST_SCORE_FILE" 2>/dev/null || echo none) (dir $BEST_DIR)"
    echo "csv             : $CSV"
  } >"$STATUS"
}

on_term() {
  log "supervisor received TERM/INT, stopping"
  [ -n "${child:-}" ] && kill -TERM "$child" 2>/dev/null
  rm -rf "$LOCKDIR" 2>/dev/null
  exit 0
}
trap on_term TERM INT

# 单实例锁：防止 launchd / 手动启动同时跑两份训练写同一个 checkpoint
LOCKDIR="$CKPT/.supervisor.lock"
if ! mkdir "$LOCKDIR" 2>/dev/null; then
  other=$(cat "$LOCKDIR/pid" 2>/dev/null || true)
  if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then
    log "another supervisor already running (pid $other), exiting"
    exit 0
  fi
  rm -rf "$LOCKDIR"
  mkdir -p "$LOCKDIR"
fi
echo $$ >"$LOCKDIR/pid"

echo $$ >"$PIDFILE"
log "=== supervisor start (pid $$) ckpt=$CKPT chunk=$CHUNK ==="
csv_header

# 首次运行：先给种子权重做一次基线评估，方便以后对比
csv_lines=$(wc -l <"$CSV" | tr -d ' ')
if [ "$csv_lines" -le 1 ]; then
  ensure_ckpt
  run_eval baseline "$EVAL_GAMES" "$EVAL_PIECES"
fi

fails=0
while :; do
  ensure_ckpt
  U=$(meta_update)
  TARGET=$((U + CHUNK))
  log "chunk start: update=$U -> $TARGET"
  write_status "$U" 0 0 "running chunk $U->$TARGET (pid $$)"
  t0=$(date +%s)

  OMP_NUM_THREADS="$OMP_THREADS" MKL_NUM_THREADS="$OMP_THREADS" "$BIN" \
    --resume "$CKPT" --out "$CKPT" \
    --hidden "$HIDDEN" --state-features "$SF" --backend cpu \
    --threads "$THREADS" --games "$GAMES" --max-steps "$MAX_STEPS" \
    --epochs "$EPOCHS" --mb "$MB" --lr "$LR" --ent "$ENT" --gamma "$GAMMA" \
    --death-penalty "$DEATH" --survival-bonus "$SURVIVAL" \
    --init-state-dir "$INIT_DIR" --init-state-prob "$INIT_PROB" \
    --updates "$TARGET" --snapshot-every 1 >>"$TRAIN_LOG" 2>&1 &
  child=$!
  wait "$child"
  rc=$?

  U2=$(meta_update)
  dt=$(( $(date +%s) - t0 ))

  if [ "$rc" -eq 0 ] && [ "$U2" -gt "$U" ]; then
    fails=0
    save_last_good
    log "chunk done: update=$U2 (+$((U2 - U))) in ${dt}s"
    write_status "$U2" "$dt" "$((U2 - U))" "chunk done, eval/eval-run next"
    run_eval chunk "$EVAL_GAMES" "$EVAL_PIECES"
    if [ $((U2 / MILESTONE)) -gt $((U / MILESTONE)) ]; then
      run_eval milestone "$MILESTONE_GAMES" "$MILESTONE_PIECES"
    fi
    if [ "${RUN_ONCE:-0}" = "1" ]; then
      log "RUN_ONCE=1: exit after one chunk"
      exit 0
    fi
  else
    fails=$((fails + 1))
    log "chunk FAILED: rc=$rc update=$U2 (consecutive failures=$fails)"
    if [ "$fails" -ge 2 ]; then
      restore_last_good
      fails=0
    fi
    sleep 15
  fi
done
