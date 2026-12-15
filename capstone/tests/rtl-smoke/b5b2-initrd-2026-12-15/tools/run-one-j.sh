#!/bin/bash
# run-one-j.sh (board lane, 2026-12-15, for SPEC train on Optimized): run-one-i.sh with three changes. (1) The runner is
# run_sup_bare-linux6.py: linux5 plus an optional EXTERNAL INITRD, LX_INITRD=<path>:<sha256>:<addr> (P1 Addenda 229/231).
# (2) Before the busy check, ir-gate.py: the initrd's sha256, and the firmware's single DTB naming exactly initrdmem=<addr>,<size>
# for it; without LX_INITRD the DTB must name none. A refusal is a STOP before any board use. (3) The busy holder lives
# BND + 1800 s (the runner's own timeout BND + 900, plus the readbacks and upload around it), not 7200 s, so a 15-40 h row
# never reads free while it runs (runtime's request, 2026-12-15). Otherwise run-one-i.sh, whose header follows.
# run-one-i.sh: run-one-g.sh on the driver tree wt-b5b2drv2 at ceae409cfe8b (board/console-reconnect: power() makes the socket
# live and reads the state fresh before a toggle). Its header follows.
# run-one-g.sh: run-one-f.sh with ONE change: the runner's (and readbacks') FPGA_BOARD is the holder board HB (the real board, or
# DRY_HOLD_BOARD in DRY), so a dry run's fake runner never reads as a board-busy user of the real board (2026-11-26: the r1 dry run's
# runner carried FPGA_BOARD=1). Its header follows.
# run-one-f.sh (2026-11-26, the LSRH S bracket): run-one-e.sh plus the preflight record the runtime lane requires: when PF_OUT
# (the preflight output, run by the caller before this boot) and PF_LINE are set, PF_OUT is copied to OUT/preflight.txt and
# "PREFLIGHT <PF_LINE>" is the second line of chain.log; with them unset the boot is logged "PREFLIGHT NONE: UNGATED". The
# booking text names the resident seal, and a DRY run holds board DRY_HOLD_BOARD (default 9), never the real one. Otherwise byte-for-byte run-one-e.sh, whose header follows.
# run-one-e.sh OUT IMG SHA256 BOOK_MIN BOUND_S GRADER LABEL BOARD [GRADER_ARGS...] : run-one-d.sh on run_sup_bare-linux5.py (the 28fcbb646 aperture map); run-one-c.sh with the seal from LX_SEAL / LX_SEAL_SHA; run-one.sh with the board as an argument and
# extra grader arguments (the grader is called as GRADER OUT/uart.txt GRADER_ARGS...). One B5b-2 Linux boot, resident
# 904cd9c6b, no flash. busy check -> holder -> booking (50 min) -> nv-readback -> run_sup_bare-linux.py -> nv-readback ->
# unbook -> grade-linux.py. A readback mismatch before the run stops with no load (never a flash).
# DRY=1: book/unbook/readbacks stubbed, the runner is pointed at DRY_RS (a fake console); every other step runs.
main() {
  # pre-hook (2026-11-25, the runtime lane's insertion of boots 9-12): OUT.pre, if present, runs first and is logged to
  # OUT.pre.log; then the board is waited idle (its own boots release it) before this boot's own checks.
  if [ -f "$1.pre" ]; then bash "$1.pre" "$1" >> "$1.pre.log" 2>&1; echo "pre-hook rc=$?" >> "$1.pre.log"
    [ -n "${DRY:-}" ] || for i in $(seq 120); do python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $8 > /dev/null && break; sleep 5; done; fi
  set -u; OUT=$1 IMG=$2 ISHA=$3 BMIN=$4 BND=$5 GRADER=$6 LABEL=$7 BRDA=$8; shift 8; GA=("$@"); [ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }; mkdir -p $OUT; L=$OUT/chain.log
  BRD=$BRDA UF=$HOME/.claude-kisp/secrets/fpga-console-url-board$BRDA X=<HDD>/capstone/b5b2linux
  [ "$BRDA" = 1 ] && UF=$HOME/.claude-kisp/secrets/fpga-console-url   # board 1's file has no suffix (as in the kit runners; caught in a dry run 2026-11-26)
  BIT=${LX_SEAL:?LX_SEAL (the resident seal name, without .bit) required}
  BSHA=${LX_SEAL_SHA:?LX_SEAL_SHA required}
  DWT=<HDD>/capstone/wt-b5b2drv2; RS=${DRY_RS:-$DWT/capstone/tests/rtl-smoke}
  NVRB=<HDD>/capstone/wt-spec/capstone/ports/spec-cpu2017/results/2026-10-28-board-test/b4/nv-readback.py
  BOOK="python3 /tmp/capstone/lab-hub/lab-book.py"; BUSY="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD"
  log() { echo "LX $(date -u '+%F %T') $*" >> $L; }
  b() { if [ -n "${DRY:-}" ]; then log "DRY: $*"; return ${DRY_RC:-0}; else "$@"; fi; }
  BID="" HSTOP=$OUT/holder.stop
  fin() { [ -n "$BID" ] && { b $BOOK unbook "$BID" >> $L 2>&1 < /dev/null; log "UNBOOKED $BID"; }; touch $HSTOP; log END; }
  trap fin EXIT
  log "START dry=${DRY:-0} board $BRD image ${ISHA:0:16}"
  if [ -n "${PF_OUT:-}" ] && [ -n "${PF_LINE:-}" ] && [ -s "$PF_OUT" ]; then cp "$PF_OUT" $OUT/preflight.txt; log "PREFLIGHT $PF_LINE"; else log "PREFLIGHT NONE: UNGATED by preflight-board-run.sh"; fi
  [ "$(git -C $DWT rev-parse --short=12 HEAD)" = ceae409cfe8b ] || { log "STOP: driver tree not at ceae409cfe8b"; exit 2; }
  [ "$(sha256sum $IMG | cut -d' ' -f1)" = $ISHA ] || { log "STOP: image sha differs"; exit 2; }
  [ "$(sha256sum <HDD>/capstone/bitstreams/$BIT.bit | cut -d' ' -f1)" = $BSHA ] || { log "STOP: seal sha differs"; exit 2; }
  [ -s $UF ] || { log "STOP: no url file"; exit 2; }
  G=$(python3 -I $X/ir-gate.py $IMG "${LX_INITRD:-}" 2>&1); [ $? = 0 ] || { log "STOP: $G; no booking, no load"; exit 2; }; log "$G"
  b $BUSY >> $L 2>&1 || { log "STOP: board $BRD busy"; exit 1; }
  HB=$BRD; [ -n "${DRY:-}" ] && HB=${DRY_HOLD_BOARD:-9}   # a dry run never marks a real board busy
  FPGA_BOARD=$HB setsid python3 <HDD>/capstone/csmintkit/run_sup_bare-hold.py $HSTOP $((BND + 1800)) < /dev/null > /dev/null 2>&1 &
  sleep 1; log "holder started"
  if [ -n "${DRY:-}" ]; then out=dry-0; rc=0; log "DRY: book"; else out=$($BOOK book $BRD $BMIN "$LABEL on ${BIT##*_}, no flash (board lane, runtime grant)" 2>&1 < /dev/null); rc=$?; fi
  [ $rc = 0 ] || { log "STOP: booking rc=$rc $(echo "$out" | tail -1)"; exit 1; }; BID=$(echo "$out" | tail -1); log "BOOKED $BID"
  export CAPSTONE_FPGA_URL_FILE=$UF FPGA_BOARD=$HB   # run-one-g: a DRY runner carries the dry holder's board, never the real one
  if [ -z "${DRY:-}" ]; then python3 $NVRB "$BIT.bit" "$BSHA" >> $L 2>&1; r=$?; else log "DRY: nv-readback"; r=0; fi
  case $r in 0|3) log "READBACK before = $BIT.bit rc=$r";; *) log "STOP: readback before rc=$r; no flash, no load"; exit 1;; esac
  ( export FPGA_URL="$(cat $UF)" FPGA_BITSTREAM=$BIT.bit LX_IMG=$IMG LX_SHA=$ISHA LX_OUT=$OUT LX_DRIVER_RS=$RS LX_BOUND=${LX_BOUND:-$BND} LX_SILENCE_S=${LX_SILENCE_S:-1200} LX_INITRD=${LX_INITRD:-}
    [ -n "${DRY:-}" ] && export FPGA_URL=dry FAKE_LOG=${DRY_LOG:?}
    cd $RS && timeout $((BND + 900)) python3 $X/run_sup_bare-linux6.py > $OUT/stdout.txt 2> $OUT/stderr.txt ); r=$?
  log "RUN END rc=$r $(grep -h 'end:\|HARD STOP' $OUT/run.log 2>/dev/null | tail -1 | cut -c1-120)"
  if [ -z "${DRY:-}" ]; then python3 $NVRB "$BIT.bit" "$BSHA" >> $L 2>&1; r2=$?; else log "DRY: nv-readback"; r2=0; fi
  case $r2 in 0|3) log "READBACK after = $BIT.bit rc=$r2 (0: name and sha256 match; 3: name matches, the console exposes no sha256)";; *) log "READBACK after = rc=$r2 (1: MISMATCH; 2: no data)";; esac
  [ -f $OUT/uart.txt ] && { python3 -I $GRADER $OUT/uart.txt "${GA[@]}" > $OUT.grade.txt 2>&1; log "GRADE rc=$? $(tail -1 $OUT.grade.txt)"; }
}
main "$@"; exit
