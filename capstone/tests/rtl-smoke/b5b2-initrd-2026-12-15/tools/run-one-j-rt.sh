#!/bin/bash
# run-one-j-rt.sh: run-one-i-rt.sh around run-one-j.sh (the external initrd, the long holder). Its header follows.
# run-one-i-rt.sh: run-one-h-rt.sh around run-one-i.sh. Its header follows.
# run-one-h-rt.sh: run-one-g-rt.sh with the rerun's idle wait moved before the move of the failed attempt's OUT. Its header follows.
# run-one-g-rt.sh: run-one-f-rt.sh around run-one-g.sh. Its header follows.
# run-one-f-rt.sh: run-one-e-rt.sh around run-one-f.sh (the preflight record). Its header follows.
# run-one-e-rt.sh (arguments as run-one-e.sh) : run-one-e.sh with a once-only rerun of a boot whose payload NEVER REACHED THE
# CONSOLE (the runtime lane's conditions, 2026-11-26): no OpenSBI banner AND zero UART bytes in both uart.txt and the
# incremental uart.partial.txt. A boot that printed anything (and then stalled or wedged) is a reading, never retried.
# Every boot is preceded by its own power cycle and `monitor reset halt` (run_sup_bare-linux5.py), so a failed start leaves no
# state. The failed attempt is kept as OUT.failed-start-1 (with its grade files); both attempts' lines are logged in
# OUT.rt.log. A second failure stays NO READING (infra). RT_TEST_RUN replaces run-one-e.sh (dry tests only).
main() {
  OUT=$1; X=<HDD>/capstone/b5b2linux; RUN=${RT_TEST_RUN:-$X/run-one-j.sh}; L=$OUT.rt.log
  never() { [ -s $1/uart.txt ] && return 1; [ -s $1/uart.partial.txt ] && return 1; ! command grep -aq 'OpenSBI v' $1/uart.txt $1/uart.partial.txt 2>/dev/null; }
  bash $RUN "$@"; r=$?
  if [ -d $OUT ] && never $OUT && ! command grep -q 'STOP' $OUT/chain.log 2>/dev/null; then
    echo "$(date -u +%FT%TZ) FAILED START $(basename $OUT): no OpenSBI banner, no UART byte; RERUN of a boot that failed to start (once; kept as $(basename $OUT).failed-start-1). First attempt: $(grep -h 'RUN END\|BOOKED' $OUT/chain.log | cut -c4-120 | tr '\n' ' ')" >> $L
    # run-one-h-rt: wait for the board to be idle BEFORE the mv, so the failed attempt's holder still finds OUT/holder.stop
    # (2026-11-26: board 1's attempt-1 holder missed it when the mv came first, and the rerun STOPped 'board busy')
    # wait for the board to be idle first: the failed attempt's holder may still be alive (2026-11-26: board 1's boot 14 rerun was
    # refused "board busy" by that holder the same second)
    bc="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $8"; [ -n "${DRY:-}" ] && bc="python3 -I $X/dry/busy9.py"   # DRY: the dry holder's board
    w=0; for i in $(seq 120); do $bc > /dev/null 2>&1 && break; sleep 5; w=$((w+5)); done
    echo "$(date -u +%FT%TZ) before the rerun: board $($bc > /dev/null 2>&1 && echo FREE || echo STILL-BUSY) after waiting $w s (the failed attempt's holder had its stop file in place)" >> $L
    mv $OUT $OUT.failed-start-1; for f in $OUT.grade $OUT.grade.txt; do [ -e $f ] && mv $f $f.failed-start-1; done
    bash $RUN "$@"; r=$?
    if command grep -q 'STOP' $OUT/chain.log 2>/dev/null && never $OUT; then echo "$(date -u +%FT%TZ) the RERUN could not start (a pre-run STOP: $(grep -h 'STOP' $OUT/chain.log | cut -c4-100 | head -1)); NO READING (infra); no further try" >> $L
    elif never $OUT; then echo "$(date -u +%FT%TZ) FAILED START AGAIN $(basename $OUT): NO READING (infra); no further try" >> $L
    else echo "$(date -u +%FT%TZ) rerun reached the console: $(grep -h 'RUN END' $OUT/chain.log | cut -c4-120)" >> $L; fi
  fi
  return $r
}
main "$@"; exit
