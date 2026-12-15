#!/bin/bash
# orch-cb.sh OB : the Line B security corpus on vc4k e4040462f (the nested lane's PREREG nested-workloads 4d89f3e4af61,
# lane doc "The Line B corpus on vc4k"): its six 2026-12-01 board payloads (payload-cb<N>, their own footing: fpga kernel,
# timer (b), wide-grant DTB) unchanged, one boot per group, graded by the nested lane's grade-lineb.py against
# board-pred/cb<N>.json through cb-grade.py (0 equal, 1 a cell differs, 2 a stage absent). orch-t3v.sh with: the groups,
# images and grader; the PREREG gate on origin/nested-workloads (payload, prediction and grader hashes); no (c) DTB or
# timer-(c) console gate (these payloads are timer (b) by registration); a preflight that reads SKIPPED stops; the
# bound = the payload's stages.bound sum + 1,800 s. Readback before and after unchanged. VOID Tier 1 stops the session.
# env BRD, PR (the PREREG commit on origin/nested-workloads), PRED_DONE, TAG0, VKC_GROUPS (cb1..cb6). ARM=F only.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/vkc X=$H/b5b2linux
  BRD=${BRD:?} ARM=${ARM:?F|P|S} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/docs/ref/nested-allocator-workloads.md
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  case $ARM in
    F) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt AN=CF-SC-LPF DTB16=daf7b7ffffc3afd2 AL=Full;;
    S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt AN=CS-SC-LPF DTB16=daf7b7ffffc3afd2 AL=+Spatial;;
    P) EXP=02aef4d75 NS='-sstc-ic64b_02aef4d75' NV=$SY/nbp-02aef4d75-full-out/SEAL.txt AN=PLM-SC DTB16=270d7732324042ec AL=Plain;;
    *) echo "ARM must be F, P or S"; exit 2;; esac
  [ $ARM = F ] || { echo "the corpus runs Full only"; exit 2; }
  for g in $GRPS; do case $g in cb1|cb2|cb3|cb4|cb5|cb6) ;; *) echo "unknown group $g"; exit 2;; esac; done
  [ -e $L ] && { echo "$L exists"; exit 2; }
  if [ -n "${DRY:-}" ]; then case $OB in $K/run/*|$X/*) echo "DRY: OB must be outside the real output dirs"; exit 2;; esac; fi
  log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
  fin_done() { rc=$?; { [ $rc = 0 ] && printf 'DONE' || printf 'STOP'; echo " rc=$rc at $(date -u +%FT%TZ) | last: $(tail -1 $L | cut -c1-300)"; } > $OB.done; }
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
  log "armed dry=${DRY:-0} board $BRD vkc arm $ARM ($AL on $EXP; groups $GRPS) (PREREG $PR; leaves $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 259200 ] && { log "STOP: $PRED_DONE not written after 3 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  # gates
  BR=origin/nested-workloads; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin nested-workloads 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD 2>/dev/null) || fatal "no $KD at $PR; no boot"
  DOCJ=$(echo "$DOC" | tr '\n' ' ' | tr -s ' ')
  echo "$DOC" | command grep -qF 'The Line B corpus on vc4k' || fatal "the lane doc at $PR has no 'The Line B corpus on vc4k' section; no boot"
  SUMS=$(git -C $R show $PR:capstone/tests/corpus-lineb/board/SHA256.txt 2>/dev/null) || fatal "no corpus SHA256.txt at $PR; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py GX=$X/xw-kit/grade-spec-chain-v2-x264w.py GPX=$X/xw-kit/grade-spec-chain-v2-plain-x264w.py
  FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTGP=$X/ft-read-gate-plain.py FTD=$H/nested/b5b2/fulltest DT=$K/dtb16.py
  CO=$H/nested/b5b2/corpus; GL=$CO/grade-lineb.py; GLS=$(sha256sum $GL | cut -c1-16); CBG=$K/cb-grade.py
  [ $GLS = 4bed0393144d150f ] && echo "$DOCJ" | command grep -qF "grade-lineb.py\` (\`$GLS\`)" || fatal "grade-lineb.py ($GLS) is not the registered 4bed0393144d150f; no boot"
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  declare -A IM SH IN TW BD
  for g in $GRPS; do
    N=${g#cb}; IN[$g]=CB$N; IM[$g]=$CO/board-kit/payload-$g/fw_payload.bin; TW[$g]=$CO/board-pred/$g.json
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1); ps16=$(sha256sum ${TW[$g]} | cut -c1-16)
    echo "$DOCJ" | command grep -qF "CB$N \`${SH[$g]:0:16}\`" || fatal "CB$N payload ${SH[$g]:0:16} is not the lane doc's; no boot"
    echo "$SUMS" | command grep -qF "$ps16  board-pred/$g.json" || fatal "CB$N prediction $ps16 is not in SHA256.txt; no boot"
    BD[$g]=$(awk '{s+=$2} END{print s+1800}' $CO/board-kit/ovl-$g/stages.bound)
    [ "${BD[$g]}" -gt 1800 ] || fatal "CB$N: no stage bounds read; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, lane-doc payload rows and SHA256.txt prediction rows for: $GRPS; grader grade-lineb.py $GLS via cb-grade.py $(sha256sum $CBG | cut -c1-16); preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-$ARM || fatal "FLASH-$ARM did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}
    BND=${BD[$g]}   # the payload's stages.bound sum + 1,800 s
    [ "$(sha256sum $I | cut -d' ' -f1)" = ${SH[$g]} ] || fatal "$NN $IMG: payload changed since the gates"
    [ "$CUR" = $EXP ] || fatal "$NN $IMG: the resident is $CUR, not $EXP"
    O=$OB-$NN-$IMG
    ( cd $PW && CAPSTONE_LLVM_READELF=$R/llvm/cmake-build-debug/bin/llvm-readelf PREFLIGHT_DTS_NODES=65536 \
        FPGA_FW=$I FPGA_BITSTREAM=$BIT PREFLIGHT_OVERLAY=$PO/overlay PREFLIGHT_ORACLES=$PO/oracles bash $PF ) > $O.preflight.txt 2>&1; prc=$?
    command grep -q 'SKIPPED' $O.preflight.txt && fatal "$NN $IMG: the preflight reads SKIPPED"
    other=$(command grep 'BLOCK' $O.preflight.txt | command grep -v 'exceeds the 20 MB working budget' | command grep -v '^preflight: BLOCKED$')
    if [ $prc = 0 ]; then pl="exit 0 GO at $(date -u +%T)Z"
    elif [ $prc = 1 ] && [ -z "$other" ]; then pl="exit 1 BLOCKED at $(date -u +%T)Z by C10's 20 MB working budget only: $(stat -c %s $I) B, the size the Dec-7 campaign's images ran at"
    else fatal "$NN $IMG: preflight exit $prc with a BLOCK the size rule does not cover: $(echo "$other" | head -3 | cut -c1-160 | tr '\n' ';')"; fi
    log "$NN $IMG: PREFLIGHT $pl; bound $BND s"
    idle || fatal "$NN $IMG: board $BRD still busy; not booked"
    [ -n "${DRY:-}" ] && export DRY_LOG=${DRY_DIR:?}/$g.log
    PF_OUT=$O.preflight.txt PF_LINE="$pl" \
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $CBG "cbv $IMG (runtime)" $BRD ${TW[$g]} $O.cbgrade
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
      command grep -q 'GRADE rc=' $O/chain.log 2>/dev/null || void="no GRADE line (the reader did not run)"
    fi
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $first = 1 ] && fatal "the Tier 1 $IMG did not read ($void)"; first=0; continue; fi
    first=0; gr=$(command grep -h -o 'GRADE rc=[0-9]*' $O/chain.log | tail -1)
    if [ "$gr" = "GRADE rc=0" ]; then log "$NN $IMG: READ: $(tail -4 $O.grade.txt | cut -c1-120 | tr '\n' ' ')"
    elif [ "$gr" = "GRADE rc=1" ]; then log "$NN $IMG: READ, A CELL DIFFERS: $(tail -4 $O.grade.txt | cut -c1-120 | tr '\n' ' ')"; NR="$NR $NN-$IMG(differs)"
    else log "$NN $IMG: NO READING: $gr: $(tail -3 $O.grade.txt | cut -c1-120 | tr '\n' ' ')"; NR="$NR $NN-$IMG"; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "CBV SESSION END: board $BRD, $TAG0 resident; no reading or differs:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
