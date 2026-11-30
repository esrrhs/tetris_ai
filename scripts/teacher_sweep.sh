#!/bin/bash
# Search teacher weights for score density at fixed survival horizon.
# Each config runs `--heuristic` on one seed for N pieces and reports
# score/piece, lines/piece and whether it survived the cap.
# Usage: PIECES=30000 SEED=5002 BIN=./build/tetris_ai_eval bash scripts/teacher_sweep.sh
#        (writes one line per config to logs/teacher_sweep.log)
cd "$(dirname "$0")/.." || exit 1
BIN=${BIN:-./build/tetris_ai_eval}
PIECES=${PIECES:-30000}
SEED=${SEED:-5002}
OUT=${OUT:-logs/teacher_sweep.log}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# landing,eroded,rowTrans,colTrans,holes,wells,maxHeight
CONFIGS=(
  "base|-4.500158825,3.418126810,-3.217888286,-9.348695305,-7.899265427,-3.385597225,-0.30"
  "wells0|-4.500158825,3.418126810,-3.217888286,-9.348695305,-7.899265427,0,-0.30"
  "wells+2|-4.500158825,3.418126810,-3.217888286,-9.348695305,-7.899265427,2,-0.30"
  "wells+4|-4.500158825,3.418126810,-3.217888286,-9.348695305,-7.899265427,4,-0.30"
  "wells+8|-4.500158825,3.418126810,-3.217888286,-9.348695305,-7.899265427,8,-0.30"
  "holes-4|-4.500158825,3.418126810,-3.217888286,-9.348695305,-4,-3.385597225,-0.30"
  "eroded5|-4.500158825,5,-3.217888286,-9.348695305,-7.899265427,-3.385597225,-0.30"
  "eroded7|-4.500158825,7,-3.217888286,-9.348695305,-7.899265427,-3.385597225,-0.30"
  "land-2|-2,3.418126810,-3.217888286,-9.348695305,-7.899265427,-3.385597225,-0.30"
  "mix1|-4.500158825,5,-3.217888286,-9.348695305,-6,2,-0.30"
  "mix2|-4.500158825,6,-3,0,-6,3,-0.30"
  "mix3|-4.500158825,6,-3.217888286,-8,-8,6,-0.30"
)

for entry in "${CONFIGS[@]}"; do
  name=${entry%%|*}
  w=${entry#*|}
  line=$(TETRIS_H_WEIGHTS="$w" "$BIN" --heuristic --max-pieces "$PIECES" \
           --games 1 --seed "$SEED" 2>/dev/null | grep '^score=' | tail -1)
  score=$(sed -n 's/^score=\([0-9]*\).*/\1/p' <<<"$line")
  lines=$(sed -n 's/.*lines=\([0-9]*\).*/\1/p' <<<"$line" | head -1)
  pieces=$(sed -n 's/.*pieces_placed=\([0-9]*\).*/\1/p' <<<"$line")
  surv=$(sed -n 's/.*survived=\([a-z]*\).*/\1/p' <<<"$line")
  if [ -n "${score:-}" ] && [ "${pieces:-0}" -gt 0 ]; then
    printf '%s config=%s pieces=%s score=%s surv=%s score_per_pc=%.2f lines_per_pc=%.3f\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" "$name" "$pieces" "$score" "${surv:-?}" \
      "$(awk -v s="$score" -v p="$pieces" 'BEGIN{print s/p}')" \
      "$(awk -v l="${lines:-0}" -v p="$pieces" 'BEGIN{print l/p}')" >>"$OUT"
  else
    printf '%s config=%s FAILED line=[%s]\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$name" "$line" >>"$OUT"
  fi
done
