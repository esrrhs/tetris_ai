#!/bin/bash
# One-screen status for the resumable long-run campaigns.
# Shows per-campaign: last progress line, state checkpoint, alive/dead, and
# the model record comparison. Usage: bash scripts/campaign_status.sh
cd "$(dirname "$0")/.." || exit 1
RECORD=${RECORD:-426204840}
printf '%-34s %-12s %-12s %-10s %s\n' CAMPAIGN STATE_PIECES ALIVE SCORE NOTE
for f in logs/hunt_g12_5004.log logs/hunt_g12_5101.log logs/hunt_g12_5121.log logs/hunt_g12_5141.log logs/hunt_g12_5161.log logs/hunt_g12_5401.log logs/hunt_g12_5421.log logs/hunt_g12_5441.log logs/hunt_g12_5461.log logs/hunt_g12_5481.log; do
  [ -f "$f" ] || continue
  name=$(basename "$f" .log)
  last=$(grep -o '\[progress\].*' "$f" | tail -1)
  pieces=$(sed -n 's/.*pieces=\([0-9]*\).*/\1/p' <<<"$last" | tail -1)
  score=$(sed -n 's/.*score=\([0-9]*\).*/\1/p' <<<"$last" | tail -1)
  # A final only counts if printed after the latest invocation marker
  # (wrapper start line, or the buffered eval header when present).
  hdr=$(grep -nE '^\[wrapper\] invocation start|^\[watchdog\]|^tetris_ai_eval  \(' "$f" | tail -1 | cut -d: -f1)
  fin=$(grep -n '^score=' "$f" | tail -1 | cut -d: -f1)
  final=""
  [ -n "$fin" ] && [ "${fin:-0}" -gt "${hdr:-0}" ] && final=$(sed -n "${fin}p" "$f")
  alive=yes
  note=""
  if [ -n "$final" ]; then
    alive=no
    score=$(sed -n 's/^score=\([0-9]*\).*/\1/p' <<<"$final")
    note="finished: $(sed 's/ seed=.*//' <<<"$final")"
  elif awk -v s="$score" -v r="$RECORD" 'BEGIN{exit !(s>r)}'; then
    note="NEW RECORD"
  fi
  printf '%-34s %-12s %-12s %-10s %s\n' "$name" "${pieces:--}" "$alive" "${score:--}" "$note"
done
echo "model record: $RECORD"
if [ -f logs/seed_hunt_ledger.log ]; then
  echo "seed hunt (last 3):"
  tail -n 3 logs/seed_hunt_ledger.log | cut -c1-140
fi
launchctl list | grep -E 'tetris' || echo "(no tetris launchd agents)"
for s in logs/state_*.state; do [ -f "$s" ] && stat -f '  %Sm  %N' -t '%m-%d %H:%M' "$s"; done
