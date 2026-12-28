#!/bin/bash
# Amendment 6e (nested lane): grade one board capture as captured and after strip-crng.py, with every pinned tool
# unchanged, and compare the readings. usage: strip-control.sh <run-dir-without-/uart.txt> <outdir> <B|S>
# B = heads-first image (ft22B), S = stock-first image (ft22). Prints one verdict line at the end.
H=<hdd>/capstone; X=$H/b5b2linux; F=$H/nested/t3lpf/ft22read; W=$H/wt-nested/capstone/tests/t3lpf/tick
O=$1; G=$2; ORD=$3
case "$ORD" in
  B) ST=B5TL1P-500.perlbench_r,B5TL1-500.perlbench_r,ZZ-TICK-dump; FIRST=heads ;;
  S) ST=B5TL1-500.perlbench_r,B5TL1P-500.perlbench_r,ZZ-TICK-dump; FIRST=stock ;;
  *) echo "order must be B or S"; exit 2 ;;
esac
[ -s "$O/uart.txt" ] || { echo "no capture at $O/uart.txt"; exit 2; }
mkdir -p "$G/raw" "$G/strip"
ln -sfn "$O/uart.txt" "$G/raw/uart.txt"
python3 -I $W/ft22/strip-crng.py "$O/uart.txt" "$G/strip/uart.txt" > "$G/strip.txt" 2>&1; echo "strip rc=$?" >> "$G/strip.txt"
for k in raw strip; do
  D=$G/$k; U=$D/uart.txt
  { sha256sum -b < "$U" | cut -d' ' -f1; stat -L -c %s "$U"; } > "$D/sha.txt"
  SPEC_STAGE_ROOT=$H/nested/lpfports/root-ftsv python3 -I $X/grade-spec-chain-v2.py "$U" "$D/grade" "$ST" > "$D/grade.txt" 2>&1
  echo "grade rc=$?" >> "$D/grade.txt"
  for s in B5TL1P-500.perlbench_r B5TL1-500.perlbench_r; do
    HDD=$H python3 -I $X/ft-kit/results-ft.py "$U" "$D/grade/$s" $s > "$D/rft.$s.txt" 2>&1; echo "results-ft.py rc=$?" >> "$D/rft.$s.txt"
    python3 -I $X/ft-read-gate.py "$D/rft.$s.txt" > "$D/gate.$s.txt" 2>&1; echo "gate rc=$?" >> "$D/gate.$s.txt"
  done
  python3 -I $F/ft-tick-read.py "$U" > "$D/ftr.txt" 2>&1; echo "ft-tick-read rc=$?" >> "$D/ftr.txt"
  python3 -I $F/board/count-window-ticks.py "$U" > "$D/ticks.txt" 2>&1; echo "count-window-ticks rc=$?" >> "$D/ticks.txt"
  python3 -I $W/ft22/dump-lines.py "$U" > "$D/dl.txt" 2>&1; echo "dump-lines rc=$?" >> "$D/dl.txt"
  # the readings: everything the READ list and the cell use, and nothing that names the file or its line numbers
  {
    command grep -a -o 'B5B2-SPECCHAIN .*' "$D/grade.txt"
    for s in B5TL1P-500.perlbench_r B5TL1-500.perlbench_r; do
      echo "== $s"; command grep -a -v '^capture sha256' "$D/rft.$s.txt"; command grep -a 'FT-READ-GATE\|^gate rc' "$D/gate.$s.txt"
    done
    command grep -a -o 'TABLE sha256 [0-9a-f]* n=[0-9]* cap=[0-9]* lost=[0-9]*' "$D/ftr.txt"
    command grep -a '^PAIR \|^GRADE\|Tier\|^ft-tick-read rc' "$D/ftr.txt"
    command grep -a 'ticks-in-window\|^count-window-ticks rc' "$D/ticks.txt"
    command grep -a -v '^block: ' "$D/dl.txt"
  } > "$D/readings.txt"
done
echo "PAIR first-in-boot $FIRST (strip): $(command grep -c "^PAIR .*(first in boot: $FIRST)\$" "$G/strip/ftr.txt") of $(command grep -c '^PAIR ' "$G/strip/ftr.txt")"
echo "$(head -1 "$G/strip.txt") | raw sha16 $(head -c 16 "$G/raw/sha.txt") strip sha16 $(head -c 16 "$G/strip/sha.txt") | bytes $(sed -n 2p "$G/raw/sha.txt") -> $(sed -n 2p "$G/strip/sha.txt")"
if cmp -s "$G/raw/readings.txt" "$G/strip/readings.txt"; then echo "READINGS EQUAL"; else echo "READINGS DIFFER"; diff "$G/raw/readings.txt" "$G/strip/readings.txt" | head -40; fi
