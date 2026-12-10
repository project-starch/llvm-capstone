#!/bin/bash
# orch-parg.sh OB (runtime lane, 2026-12-10): the gcc train01 parity A/B on nb-full under timer (c): A = CF-SC-LPC-gtr
# (parity compiler, options off), B = CF-SC-LPF-gtr (both options), six boots ABBAAB. Derived from orch-kf2.sh, whose header follows.
# orch-kf2.sh OB (runtime lane, 2026-12-09): the 0022 kernel fast-path A/B on nb-full 8b8bb0ae8, one board: A = lp64d image
# (lp64dkit CF-LPD-g), B = the same overlay on the 0022 kernel (kfast2 CFK-g); g = gtr, ft; ORDER=AB|BA per stage.
# Derived from orch-lpd.sh, itself derived from orch-nol3ab.sh: env BRD, ORDER=AB|BA, PR (the PREREG
# commit on origin/runtime/b5b2-linux), PRED_DONE (a file to wait for before anything; the board's previous session),
# TAG0 (the seal to leave resident: the board's fallback). A = nb-full 8b8bb0ae8 (one-pass CREVOKE, chunk 15),
# B = nb-full-nol3 1013fb95f (two-pass, chunk 64; one define apart). Per seal, in this order: flash, then the boots
# mcf (CF-AGP-mcf, the Tier 1 of each seal), gtr (CF-AGP-gtr, gcc train01), ft (CF-AGP-ft, perlbench full test, read
# through results-ft.py and ft-read-gate.py as the nb campaign read it). Then the flash back to TAG0. A boot is VOID
# without uart, without C=ok, or when the readback after it does not name the seal; a VOID Tier 1 stops the session.
# DRY=1: board calls stubbed (flash-seal9 and run-one-i DRY), consoles from DRY_DIR/<g>.log.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/parg LPDK=$H/lp64dkit X=$H/b5b2linux
  BRD=${BRD:?} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/tests/rtl-smoke/b5b2-parg-2026-12-10
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  SEQ=A
  [ -e $L ] && { echo "$L exists"; exit 2; }
  if [ -n "${DRY:-}" ]; then case $OB in $X/*|$K/run/*) echo "DRY: OB must be outside the real output dirs"; exit 2;; esac; fi
  log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
  fin_done() { rc=$?; { [ $rc = 0 ] && printf 'DONE' || printf 'STOP'; echo " rc=$rc at $(date -u +%FT%TZ) | last: $(tail -1 $L | cut -c1-300)"; } > $OB.done; }
  trap fin_done EXIT
  setseal() { case $1 in
      A) EXP=8b8bb0ae8 NS='-ic64b-crvc2_8b8bb0ae8' NV=$SY/nbf-8b8bb0ae8-full-out/SEAL.txt;;
      S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt;; esac; }
  idle() { local c="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD" t=0; [ -n "${DRY:-}" ] && c="python3 -I $X/dry/busy9.py"
    until $c > /dev/null 2>&1; do [ $t -ge ${IDLE_MAX_S:-3600} ] && { log "IDLE: board still busy after $t s: $($c 2>&1 | head -1 | cut -c1-140)"; return 1; }; sleep 5; t=$((t+5)); done
    log "IDLE: board free after $t s"; }
  seal() { local v; v=$(head -c 600 $NV 2>/dev/null)
    [[ $v =~ ^SEAL\ (caplifive_[A-Za-z0-9_-]*$NS)\.bit\ sha256\ ([0-9a-f]{64}) ]] || return 1
    [ "$(sha256sum $H/bitstreams/${BASH_REMATCH[1]}.bit 2>/dev/null | cut -d' ' -f1)" = ${BASH_REMATCH[2]} ] || return 1
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"; }
  CUR="" FLASHED=""
  flash() {  # flash TAG LABEL (EXP/NV/NS describe the extra seal; TAG may be it or TAG0)
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=b42c8c644 FLASH_LABEL=parg"
    if [ -n "${DRY:-}" ]; then env DRY=1 DRY_NVRB0=${DRY_NVRB0:-1} $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; else env $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; fi
    log "$2: rc=$r: $(command grep -h 'power state\|FLASH END\|READBACK\|RESULT\|STOP' $o/chain.log 2>/dev/null | cut -c24-140 | tr '\n' ' ')"
    [ $r = 0 ] && command grep -q "RESULT $1 RESIDENT" $o/chain.log || { log "STOP: $2: the flash to $1 did not read it back"; CUR=unknown; return 1; }
    CUR=$1; log "$2: $1 RESIDENT"; }
  fatal() { log "STOP: $1"
    if [ -n "$FLASHED" ] && [ "$CUR" != "$TAG0" ]; then flash $TAG0 FLASH-BACK && log "FLASH-BACK after the stop: $TAG0 restored" || log "FLASH-BACK after the stop FAILED: board $BRD is not known to hold $TAG0 (REPORT)"; fi
    exit ${2:-1}; }
  log "armed dry=${DRY:-0} board $BRD parg ABBAAB (PREREG $PR; leaves $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 172800 ] && { log "STOP: $PRED_DONE not written after 2 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  # gates
  BR=origin/runtime/b5b2-linux; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin runtime/b5b2-linux 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG.md 2>/dev/null) || fatal "no $KD/PREREG.md at $PR; no boot"
  G=$X/grade-spec-chain-v2.py FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTD=$H/nested/b5b2/fulltest
  [ "$(sha256sum $G | cut -c1-16)" = b976d2884c8c42d5 ] && [ "$(sha256sum $FTK | cut -c1-16)" = f56047dac0156a0c ] && [ "$(sha256sum $FTG | cut -c1-16)" = 0886435ece7b5c44 ] \
    || fatal "grader v2 / results-ft / ft-read-gate are not the nb campaign's; no boot"
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  for s in $SEQ; do setseal $s; seal > /dev/null || fatal "seal $s ($EXP) does not resolve; no boot"; done
  KF2_BOOTS="A:gtr B:gtr B:gtr A:gtr A:gtr B:gtr"
  nmk() { [ ${1%%:*} = A ] && echo CF-SC-LPC-${1#*:} || echo CF-SC-LPF-${1#*:}; }
  pth() { echo $K/$(nmk $1)/fw_payload.bin; }
  declare -A IM SH
  for b in $KF2_BOOTS; do IM[$b]=$(pth $b); SH[$b]=$(sha256sum ${IM[$b]} | cut -d' ' -f1)
    [ "$(echo "$DOC" | command grep -cF -- "| $(nmk $b) | ${SH[$b]} |")" = 1 ] || fatal "$(nmk $b) (${SH[$b]:0:16}) has no single PREREG row; no boot"; done
  log "gates PASS: PREREG $PR on $BR, the two image rows, grader v2, preflight, seal nb-full 8b8bb0ae8"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  for s in $SEQ; do
    setseal $s; sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
    idle || fatal "board $BRD still busy; no flash to $EXP"
    FLASHED=1; flash $EXP FLASH-$s || fatal "FLASH-$s did not read $EXP back"
    first=1
    for b in $KF2_BOOTS; do g=${b#*:}
      n=$((n+1)); NN=$(printf %02d $n); I=${IM[$b]}; IMG=$(nmk $b); GG=$G
      case $g in
        g4mk) ST=B5TL1-500.perlbench_r BND=4500 ROOT=$X/g4mkroot FT="";;
        g2i) ST=B5TL1-538.imagick_r BND=4500 ROOT=$H/c4/b5b2spec/board-stages FT="";;
        gtr) ST=B5TL1-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root FT="";;
        g1b) ST=B5TL1-519.lbm_r,B5TL1-544.nab_r,B5TL1-557.xz_r,B5TL1-505.mcf_r BND=45300 ROOT=$H/c4/b5b2spec/board-stages FT="";;
        ft) ST=B5TL1-500.perlbench_r BND=25200 ROOT=$FTD/ovl1/stage-root FT=$FTG;;
        x264w) ST=B5TL1-525.x264_r BND=44100 ROOT=$H/c4/b5b2spec/board-stages FT="" GG=$GX;;
      esac
      [ "$(sha256sum $I | cut -d' ' -f1)" = ${SH[$b]} ] || fatal "$NN $IMG: payload changed since the gates"
      [ "$CUR" = $EXP ] || fatal "$NN $IMG: the resident is $CUR, not $EXP"
      O=$OB-$NN-$IMG
      ( cd $PW && CAPSTONE_LLVM_READELF=$R/llvm/cmake-build-debug/bin/llvm-readelf PREFLIGHT_DTS_NODES=65536 \
          FPGA_FW=$I FPGA_BITSTREAM=$BIT PREFLIGHT_OVERLAY=$PO/overlay PREFLIGHT_ORACLES=$PO/oracles bash $PF ) > $O.preflight.txt 2>&1; prc=$?
      other=$(command grep 'BLOCK' $O.preflight.txt | command grep -v 'exceeds the 20 MB working budget' | command grep -v '^preflight: BLOCKED$')
      if [ $prc = 0 ]; then pl="exit 0 GO at $(date -u +%T)Z"
      elif [ $prc = 1 ] && [ -z "$other" ]; then pl="exit 1 BLOCKED at $(date -u +%T)Z by C10's 20 MB working budget only: $(stat -c %s $I) B, the size these images ran at on 8b8bb0ae8"
      else fatal "$NN $IMG: preflight exit $prc with a BLOCK the size rule does not cover: $(echo "$other" | head -3 | cut -c1-160 | tr '\n' ';')"; fi
      log "$NN $IMG: PREFLIGHT $pl; bound $BND s"
      idle || fatal "$NN $IMG: board $BRD still busy; not booked"
      [ -n "${DRY:-}" ] && export DRY_LOG=${DRY_DIR:?}/$g.log
      PF_OUT=$O.preflight.txt PF_LINE="$pl" SPEC_STAGE_ROOT=$ROOT \
        bash $X/run-one-i-rt.sh $O $I ${SH[$b]} $(( BND / 60 + 20 )) $BND $GG "parg $IMG (runtime)" $BRD $O.grade-v2 $ST
      log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
      command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
      void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
      [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
      if [ -z "$void" ]; then
        [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
        command grep -q 'B5B2-SPECCHAIN C=ok' $O.grade.txt 2>/dev/null || void="no C=ok in the grade (the control)"
      fi
      if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $first = 1 ] && fatal "the Tier 1 $IMG did not read ($void)"; first=0; continue; fi
      first=0; fg=0; fgl=""
      if [ -n "$FT" ]; then mkdir -p $O.ft; ln -sfn $O.grade-v2 $O.ft/grade; ln -sfn $O.grade.txt $O.ft/grade.txt
        HDD=$H python3 -I $FTK $O/uart.txt $O.ft/grade $ST > $O.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.txt
        python3 -I $FT $O.results-ft.txt > $O.ft-read-gate.txt 2>&1; fg=$?; fgl=$(tail -1 $O.ft-read-gate.txt | cut -c1-200)
        log "$NN $IMG: ft-read-gate rc=$fg: $fgl"; fi
      if [ $fg != 0 ]; then log "$NN $IMG: NO READING: the full test's read gate failed ($fgl)"; NR="$NR $NN-$IMG"
      else log "$NN $IMG: READ: $(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-200); $(command grep -h 'run0: rc' $O.grade.txt | head -1 | sed 's/^ *//' | cut -c1-40)"; fi
    done
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "PARG SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
