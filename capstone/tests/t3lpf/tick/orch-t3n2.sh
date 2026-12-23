#!/bin/bash
# orch-t3n2.sh OB (nested lane, 2026-12-24): the second tick boot per row (N = 2) of PREREG-board.md Amendment 1.
# orch-t3tick-pl.sh (a5c70211d3382f1d) with these changes only: no Tier 1 (the footing's Tier 1 passed on t3mc on
# 2026-12-18 and nothing it covered has changed): T1_MODE is fixed to none, so no boot gets --tier1 and no pass or fail
# file is written or waited for. The gate is
# PREREG-board.md at PR, which must carry Amendment 1's heading and the grader row, with t3pl's image row read from
# PREREG-board-pl.md at the same PR; the session log says N2. orch-t3tick-pl.sh's header follows.
# orch-t3tick-pl.sh OB (nested lane, 2026-12-19): orch-t3tick.sh (be85d2d0e3cbe1c6) with three changes only: the group
# t3pl (Table 3's perl row as makerand, TK-SC-LPF-t3pl) is allowed; T1_MODE=run accepts t3pl as the Tier 1 group; and the
# PREREG file is $PRF (default PREREG-board.md), so this session gates on PREREG-board-pl.md. orch-t3tick.sh's header follows.
# orch-t3tick.sh OB (nested lane, 2026-12-18): Table 3's cycles column on the Optimized footing (lane doc "Table 3's cycles
# column on the Optimized footing", PREREG 2026-12-15 13:00 +08, Amendments 1-2): the tick-log images TK-SC-LPF-t3<g>
# (nested/t3lpf, tickc kernel, timer (c) DTB) on vc4k e4040462f, one boot per group. Derived from the runtime lane's
# orch-t3v3.sh (7e84e408d85ac9e4, copied beside this file as orch-t3v3.base.sh) with these changes only:
# - images TK-SC-LPF-<g>, gated on THIS lane's PREREG-board.md at PR on origin/nested-workloads (rows: image sha256 and
#   its tick twin's sha16; the grader's sha16), not the runtime lane's b5b2-t3lpf PREREG;
# - the grader is t3tick-grade.py (pins t3-read-board.py, t3-read.py, read-ticklog.py itself), called with the image's
#   own tick twin capture (tktwin/<g>-on/boot.log); the Tier 1 boot adds --tier1 (part 2 of the positive control);
# - a Tier 1 gate shared across boards, T1F (a path prefix): T1_MODE=run -> the first group must be t3mc; its GRADE
#   rc=0 writes T1F.pass, anything else writes T1F.fail and stops the session (FLASH-BACK). T1_MODE=wait -> after
#   PRED_DONE the session waits for T1F.pass, and stops without a flash if T1F.fail appears or 6 h pass;
# - DRY_T1_DELTA (DRY only) passes --expect-delta to the Tier 1 grader, so a dry run on a twin console can reach the
#   PASS branch (the twin's record delta is 78,125, not the board's 250,000). Never set in a real run.
# Everything else is orch-t3v3.sh: the seal, flash and FLASH-BACK, the preflight (C10 size rule only), the timer (c)
# console line, the readback after each run, idle waits, run-one-i-rt.sh. Its header follows.
# orch-t3v.sh OB : Table 3 on the Optimized configuration (b5b2-t3lpf PREREG): the nested lane's LPFA Table 3 images
# on vc4k e4040462f, one boot per group (runtime lane, 2026-12-14). See orch-t3v3.base.sh for the full header.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/vkc X=$H/b5b2linux
  BRD=${BRD:?} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt T1_MODE=none T1F=$OB.t1-unused
  KD=capstone/tests/t3lpf/tick; N=$H/nested/t3lpf; GRD=$N/t3tick-grade.py
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt DTB16=daf7b7ffffc3afd2 AL=Full
  for g in $GRPS; do case $g in t3ff|t3mc|t3sm|t3pg|t3cpya|t3cpyb|t3phpa|t3phpb|t3pl) ;; *) echo "unknown group $g"; exit 2;; esac; done
  [ -e $L ] && { echo "$L exists"; exit 2; }
  if [ -n "${DRY:-}" ]; then case $OB in $K/run/*|$X/*) echo "DRY: OB must be outside the real output dirs"; exit 2;; esac
  else [ -z "${DRY_T1_DELTA:-}" ] || { echo "DRY_T1_DELTA is for dry runs only"; exit 2; }; fi
  log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
  fin_done() { rc=$?; [ $rc != 0 ] && [ $T1_MODE = run ] && [ ! -e $T1F.pass ] && [ ! -e $T1F.fail ] && echo "session STOP rc=$rc before a Tier 1 verdict at $(date -u +%FT%TZ): $(tail -1 $L | cut -c1-200)" > $T1F.fail
    { [ $rc = 0 ] && printf 'DONE' || printf 'STOP'; echo " rc=$rc at $(date -u +%FT%TZ) | last: $(tail -1 $L | cut -c1-300)"; } > $OB.done; }
  trap fin_done EXIT
  idle() { local c="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD" t=0; [ -n "${DRY:-}" ] && c="python3 -I $X/dry/busy9.py"
    until $c > /dev/null 2>&1; do [ $t -ge ${IDLE_MAX_S:-3600} ] && { log "IDLE: board still busy after $t s: $($c 2>&1 | head -1 | cut -c1-140)"; return 1; }; sleep 5; t=$((t+5)); done
    log "IDLE: board free after $t s"; }
  seal() { local v; v=$(head -c 600 $NV 2>/dev/null)
    [[ $v =~ ^SEAL\ (caplifive_[A-Za-z0-9_-]*$NS)\.bit\ sha256\ ([0-9a-f]{64}) ]] || return 1
    [ "$(sha256sum $H/bitstreams/${BASH_REMATCH[1]}.bit 2>/dev/null | cut -d' ' -f1)" = ${BASH_REMATCH[2]} ] || return 1
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"; }
  CUR="" FLASHED=""
  flash() {  # flash TAG LABEL
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=b42c8c644 FLASH_LABEL=vkc"
    if [ -n "${DRY:-}" ]; then env DRY=1 DRY_NVRB0=${DRY_NVRB0:-1} $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; else env $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; fi
    log "$2: rc=$r: $(command grep -h 'power state\|FLASH END\|READBACK\|RESULT\|STOP' $o/chain.log 2>/dev/null | cut -c24-140 | tr '\n' ' ')"
    [ $r = 0 ] && command grep -q "RESULT $1 RESIDENT" $o/chain.log || { log "STOP: $2: the flash to $1 did not read it back"; CUR=unknown; return 1; }
    CUR=$1; log "$2: $1 RESIDENT"; }
  fatal() { log "STOP: $1"
    if [ -n "$FLASHED" ] && [ "$CUR" != "$TAG0" ]; then flash $TAG0 FLASH-BACK && log "FLASH-BACK after the stop: $TAG0 restored" || log "FLASH-BACK after the stop FAILED: board $BRD is not known to hold $TAG0 (REPORT)"; fi
    exit ${2:-1}; }
  log "armed dry=${DRY:-0} board $BRD t3tick N2 ($AL on $EXP; groups $GRPS; no Tier 1) (PREREG $PR; leaves $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 259200 ] && { log "STOP: $PRED_DONE not written after 3 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  if [ $T1_MODE = wait ]; then
    t0=$(date +%s); until [ -e $T1F.pass ]; do
      [ -e $T1F.fail ] && { log "STOP: the Tier 1 failed ($(head -c 200 $T1F.fail)); no boot, no flash"; exit 1; }
      [ $(( $(date +%s) - t0 )) -ge 21600 ] && { log "STOP: no Tier 1 verdict after 6 h; no boot, no flash"; exit 1; }; sleep 60; done
    log "the Tier 1 passed: '$(head -c 200 $T1F.pass)'"
  fi
  # gates
  BR=origin/nested-workloads; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin nested-workloads 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG-board.md 2>/dev/null) || fatal "no $KD/PREREG-board.md at $PR; no boot"
  DOCPL=$(git -C $R show $PR:$KD/PREREG-board-pl.md 2>/dev/null) || fatal "no $KD/PREREG-board-pl.md at $PR; no boot"
  [ "$(echo "$DOC" | command grep -c '^## Amendment 1: a second tick boot per row')" = 1 ] || fatal "PREREG-board.md at $PR has no Amendment 1 (N = 2); no boot"
  DT=$K/dtb16.py GS=$(sha256sum $GRD | cut -c1-16)
  [ "$(echo "$DOC" | command grep -cF -- "| t3tick-grade.py | $GS |")" = 1 ] || fatal "t3tick-grade.py ($GS) has no PREREG row; no boot"
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $EXP does not resolve; no boot"
  declare -A IM SH IN TW
  for g in $GRPS; do
    IN[$g]=TK-SC-LPF-$g; IM[$g]=$N/TK-SC-LPF-$g/fw_payload.bin; TW[$g]=$N/tktwin/${g#t3}-on/boot.log
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1); tw=$(sha256sum ${TW[$g]} | cut -c1-16)
    RD="$DOC"; [ $g = t3pl ] && RD="$DOCPL"
    [ "$(echo "$RD" | command grep -cF -- "| ${IN[$g]} | ${SH[$g]} | $tw |")" = 1 ] || fatal "${IN[$g]} (${SH[$g]:0:16}, twin $tw) has no single PREREG row; no boot"
    [ "$(python3 -I $DT ${IM[$g]})" = $DTB16 ] || fatal "${IN[$g]}: its DTB is not the campaign's (c) DTB $DTB16; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, image rows and (c) DTB $DTB16 for: $GRPS; grader t3tick-grade.py $GS; preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-F || fatal "FLASH-F did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}
    case $g in t3sm|t3cpya|t3cpyb|t3phpa|t3phpb) BND=30600;; *) BND=16200;; esac   # as orch-t3v3.sh
    [ "$(sha256sum $I | cut -d' ' -f1)" = ${SH[$g]} ] || fatal "$NN $IMG: payload changed since the gates"
    [ "$CUR" = $EXP ] || fatal "$NN $IMG: the resident is $CUR, not $EXP"
    O=$OB-$NN-$IMG
    ( cd $PW && CAPSTONE_LLVM_READELF=$R/llvm/cmake-build-debug/bin/llvm-readelf PREFLIGHT_DTS_NODES=65536 \
        FPGA_FW=$I FPGA_BITSTREAM=$BIT PREFLIGHT_OVERLAY=$PO/overlay PREFLIGHT_ORACLES=$PO/oracles bash $PF ) > $O.preflight.txt 2>&1; prc=$?
    other=$(command grep 'BLOCK' $O.preflight.txt | command grep -v 'exceeds the 20 MB working budget' | command grep -v '^preflight: BLOCKED$')
    if [ $prc = 0 ]; then pl="exit 0 GO at $(date -u +%T)Z"
    elif [ $prc = 1 ] && [ -z "$other" ]; then pl="exit 1 BLOCKED at $(date -u +%T)Z by C10's 20 MB working budget only: $(stat -c %s $I) B, the size the Dec-7 campaign's images ran at"
    else fatal "$NN $IMG: preflight exit $prc with a BLOCK the size rule does not cover: $(echo "$other" | head -3 | cut -c1-160 | tr '\n' ';')"; fi
    log "$NN $IMG: PREFLIGHT $pl; bound $BND s"
    idle || fatal "$NN $IMG: board $BRD still busy; not booked"
    [ -n "${DRY:-}" ] && export DRY_LOG=${DRY_DIR:?}/$g.log
    GA=(${TW[$g]}); t1=0
    if [ $T1_MODE = run ] && [ $first = 1 ]; then t1=1; GA+=(--tier1); [ -n "${DRY_T1_DELTA:-}" ] && GA+=(--icount-shift 7 --expect-delta $DRY_T1_DELTA); fi
    PF_OUT=$O.preflight.txt PF_LINE="$pl" \
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $GRD "t3tick $IMG (nested)" $BRD "${GA[@]}"
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && { [ $t1 = 1 ] && echo "pre-run STOP at $(date -u +%FT%TZ)" > $T1F.fail; fatal "$NN $IMG: a pre-run STOP"; }
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || { [ $t1 = 1 ] && echo "readback after the run at $(date -u +%FT%TZ)" > $T1F.fail; fatal "$NN $IMG: the readback after the run does not name $EXP"; }
      command grep -q 'GRADE rc=' $O/chain.log 2>/dev/null || void="no GRADE line (the reader did not run)"
    fi
    [ -z "$void" ] && ! command grep -aqF 'riscv-timer: Timer interrupt in S-mode is available via sstc extension' $O/uart.txt && void="the console does not show timer (c) (no riscv-timer sstc line)"
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"
      [ $t1 = 1 ] && { echo "VOID ($void) at $(date -u +%FT%TZ)" > $T1F.fail; fatal "the Tier 1 $IMG did not read ($void)"; }; first=0; continue; fi
    first=0; gr=$(command grep -h -o 'GRADE rc=[0-9]*' $O/chain.log | tail -1)
    if [ "$gr" = "GRADE rc=0" ]; then log "$NN $IMG: READ: $(command grep -h 'TIER1 PASS\|GRADE OK\|HALF' $O.grade.txt | cut -c1-120 | tr '\n' ' ')"
      [ $t1 = 1 ] && { echo "$IMG GRADE rc=0 TIER1 PASS on board $BRD at $(date -u +%FT%TZ) ($O.grade.txt)" > $T1F.pass; log "TIER 1 PASS written to $T1F.pass"; }
    else log "$NN $IMG: NO READING: $gr: $(command grep -h 'TIER1 FAIL\|GRADE BAD\|GRADE:' $O.grade.txt | tail -3 | cut -c1-160 | tr '\n' ' ')"; NR="$NR $NN-$IMG"
      [ $t1 = 1 ] && { echo "$IMG $gr on board $BRD at $(date -u +%FT%TZ) ($O.grade.txt)" > $T1F.fail; fatal "the Tier 1 $IMG failed its grade ($gr); no further boot"; }; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "T3TICK N2 SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
