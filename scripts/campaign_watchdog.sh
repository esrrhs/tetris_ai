#!/bin/bash
# Self-healing watchdog for the long-run campaign.
# 1) Any expected launchd agent that is loaded but has no running process gets
#    kickstarted (KeepAlive usually handles this, but not after odd exits).
# 2) If no hunter/eval log has advanced for STALE_MIN minutes the whole fleet
#    is kickstarted and an alert is appended to logs/campaign_alerts.log (the
#    usual cause is the host sleeping, which no script can fix - the alert is
#    the record of downtime).
# Usage: bash scripts/campaign_watchdog.sh [stale_minutes]
cd "$(dirname "$0")/.." || exit 1
STALE_MIN=${1:-30}
now=$(date +%s)
uid=$(id -u)

for label in seedhunt seedhunt-b seedhunt-c seedhunt-d seedhunt-e seedhunt-f seedhunt-g seedhunt-h seedhunt-i seedhunt-j; do
  pid=$(launchctl list | awk -v l="com.mingming.tetris-$label" '$3==l {print $1}')
  [ "$pid" = "-" ] || [ -z "$pid" ] && {
    echo "[watchdog] $(date '+%F %T') agent $label not running; kickstart"
    launchctl kickstart -k "gui/$uid/com.mingming.tetris-$label" 2>/dev/null
  }
done

# 3) Per-lane stuck detection: a live eval that has not appended to its hunter
#    log for STALE_MIN minutes is killed. The hunter wrapper sees the exit
#    without a final line and resumes the seed from its state checkpoint.
ps -Ao pid=,command= | grep 'tetris_ai_eval_ckpt' | grep -v grep | while read -r pid cmd; do
  st=$(sed -n 's/.*--state-ckpt \([^ ]*\).*/\1/p' <<<"$cmd")
  [ -z "$st" ] && continue
  seed=${st##*state_hunt_g12_}
  seed=${seed%.state}
  log="logs/hunt_g12_$seed.log"
  [ -f "$log" ] || continue
  m=$(stat -f %m "$log")
  a=$(( (now - m) / 60 ))
  if [ "$a" -gt "$STALE_MIN" ]; then
    echo "[watchdog] $(date '+%F %T') lane seed=$seed stuck ${a} min (log $log); killing pid $pid to resume" \
      >> logs/campaign_alerts.log
    kill "$pid" 2>/dev/null
  fi
done

newest=0
for f in logs/hunt_g12_*.log; do
  [ -f "$f" ] || continue
  m=$(stat -f %m "$f")
  [ "$m" -gt "$newest" ] && newest=$m
done
age=$(( (now - newest) / 60 ))
if [ "$age" -gt "$STALE_MIN" ]; then
  echo "[watchdog] $(date '+%F %T') fleet stale ${age} min (newest hunter log); kickstarting all" \
    >> logs/campaign_alerts.log
  for label in seedhunt seedhunt-b seedhunt-c seedhunt-d seedhunt-e seedhunt-f seedhunt-g seedhunt-h seedhunt-i seedhunt-j; do
    launchctl kickstart -k "gui/$uid/com.mingming.tetris-$label" 2>/dev/null
  done
fi
