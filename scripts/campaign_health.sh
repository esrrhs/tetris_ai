#!/bin/bash
# Health audit for the long-run campaign fleet.
# Flags: missing logs, logs that stopped growing while their agent is loaded,
# and expected launchd agents that are not registered.
# Exit 0 = all healthy (a finished campaign with a final score counts healthy).
# Usage: bash scripts/campaign_health.sh [staleness_minutes]
cd "$(dirname "$0")/.." || exit 1
STALE_MIN=${1:-20}
now=$(date +%s)
bad=0

for f in logs/hunt_g12_5011.log logs/hunt_g12_9001.log \
         logs/eval_u802_g12_5015.log logs/eval_u802_g12_5016.log \
         logs/eval_u802_g11_7_5005.log logs/eval_teacher_5002_200m.log; do
  if [ ! -f "$f" ]; then
    printf '%-34s MISSING\n' "$f"
    bad=1
    continue
  fi
  age=$(( (now - $(stat -f %m "$f")) / 60 ))
  # Final only counts after the newest invocation marker (same rule as campaign_status).
  hdr=$(grep -nE '^\[wrapper\] invocation start|^\[hunt\] .* start seed=|^\[watchdog\]' "$f" | tail -1 | cut -d: -f1)
  fin=$(grep -n '^score=' "$f" | tail -1 | cut -d: -f1)
  if [ -n "$fin" ] && [ "${fin:-0}" -gt "${hdr:-0}" ]; then
    printf '%-34s done  %s\n' "$f" "$(sed -n "${fin}p" "$f" | cut -c1-48)"
  elif [ "$age" -gt "$STALE_MIN" ]; then
    printf '%-34s STALLED %s min without output\n' "$f" "$age"
    bad=1
  else
    printf '%-34s ok    last write %s min ago\n' "$f" "$age"
  fi
done

for label in eval-5015 eval-5016 eval-g117 eval-5005 seedhunt huntstoch train; do
  if launchctl list | grep -q "com.mingming.tetris-$label$"; then
    printf 'agent %-22s loaded\n' "$label"
  else
    printf 'agent %-22s NOT LOADED\n' "$label"
    bad=1
  fi
done

if [ "$bad" -ne 0 ]; then
  echo "health: PROBLEMS FOUND"
  exit 1
fi
echo "health: all lanes ok"
