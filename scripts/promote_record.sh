#!/bin/bash
# Promote the best u802+12/8 run found in the seed ledger and hunter logs.
# When a run beats the current model record it writes logs/CHAMPION.md,
# bumps RECORD in scripts/campaign_status.sh and appends the evidence line to
# logs/best_history.log. Exits 0 without touching anything when no run beats
# the record, so it is safe to run every turn / from cron.
# Usage: bash scripts/promote_record.sh [--dry-run]
set -u
cd "$(dirname "$0")/.." || exit 1
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
RECORD=${RECORD:-$(sed -n 's/^RECORD=${RECORD:-\([0-9]*\)}$/\1/p' scripts/campaign_status.sh)}
RECORD=${RECORD:-426204840}

best=$(python3 - "$RECORD" <<'PY'
import glob, re, sys
record = int(sys.argv[1])
cands = {}
def add(seed, score, lines, pieces, src, survived="", capped=""):
    key = (seed, pieces)
    if key in cands:
        return
    cands[key] = dict(seed=seed, score=score, lines=lines, pieces=pieces,
                      src=src, survived=survived, capped=capped)
# Ledger (full finals and abbreviated backfill lines) and hunter-log finals.
# Any line carrying score= and pieces= is a candidate; seed/lines/survived are
# optional because backfilled entries are abbreviated.
for f in (glob.glob('logs/seed_hunt_*ledger.log*') +
          glob.glob('logs/hunt_g12_*.log') +
          glob.glob('logs/eval_distill_*.log')):
    for ln in open(f, errors='ignore'):
        if not ln.startswith(('score=', 'seed=')):
            continue
        sc = re.search(r'score=(\d+)', ln)
        pc = re.search(r'pieces(?:_placed)?=(\d+)', ln)
        sd = re.search(r'seed=(\d+)', ln)
        if not (sc and pc and sd):
            continue
        lz = re.search(r'lines=(\d+)', ln)
        sv = re.search(r'survived=(\w+)', ln)
        cp = re.search(r'hit_cap=(\w+)', ln)
        add(int(sd[1]), int(sc[1]), int(lz[1]) if lz else 0,
            int(pc[1]), f, sv[1] if sv else "-", cp[1] if cp else "-")
if not cands:
    sys.exit(0)
b = max(cands.values(), key=lambda c: c['score'])
if b['score'] <= record:
    sys.exit(0)
print(b['score'], b['lines'], b['pieces'], b['seed'], b['survived'], b['capped'], b['src'])
PY
)

if [ -z "$best" ]; then
  echo "promote_record: no run beats $RECORD (all-time model record stands)"
  exit 0
fi
read -r score lines pieces seed survived capped src <<<"$best"
if [ "$lines" -eq 0 ]; then lines="-"; else lines=$(printf "%'d" "$lines"); fi
density=$(python3 -c "print(f'{$score/$pieces:.2f}')")
date_s=$(date '+%Y-%m-%d %H:%M')
ckpt="ckpt_bc_ppo"
case "$src" in
  *eval_distill_*) ckpt="ckpt_dagger1_iter4" ;;
esac
md5=$(md5 -q "$ckpt/actor.bin" 2>/dev/null || md5 -q "$ckpt/actor.pt" 2>/dev/null || echo unknown)

if [ "$DRY" -eq 1 ]; then
  echo "promote_record: WOULD promote score=$score seed=$seed pieces=$pieces lines=$lines density=$density/pc source=$src"
  exit 0
fi

cat > logs/CHAMPION.md <<EOF
# Model champion

| field | value |
|---|---|
| score | **$(printf "%'d" "$score")** |
| pieces | $(printf "%'d" "$pieces") |
| lines | $lines |
| score/piece | $density |
| seed | $seed |
| checkpoint | $ckpt (md5 $md5) |
| policy | greedy, latch guard 12/8 (engage tallest>=12 or holes>=8, release <=8 and <=4) |
| outcome | survived=$survived hit_cap=$capped |
| evidence | $src |
| promoted | $date_s |
EOF
sed -i '' "s/^RECORD=\${RECORD:-[0-9]*}$/RECORD=\${RECORD:-$score}/" scripts/campaign_status.sh
echo "$date_s promote_record: NEW MODEL RECORD $score (seed=$seed pieces=$pieces lines=$lines $density/pc, survived=$survived capped=$capped, source=$src)" >> logs/best_history.log
osascript -e "display notification \"score $score, $pieces pcs, seed $seed\" with title \"Tetris AI: NEW MODEL RECORD\"" 2>/dev/null || true
echo "promote_record: PROMOTED $score (seed=$seed, $pieces pcs, $density/pc). logs/CHAMPION.md written, RECORD bumped."
