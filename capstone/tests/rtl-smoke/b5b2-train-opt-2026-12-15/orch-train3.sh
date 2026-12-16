#!/bin/bash
# orch-train3.sh OB (runtime lane, 2026-12-16): orch-train2.sh with the two reduced-input groups of Amendment 4: mcfred
# (505.mcf_r-train-native-red) and xzc0red (557.xz_r-train-c0-native-red). Their images: CF/CS $H/lpftrain/img-red, PLM
# $H/plaintrain/img-red; their grading root $H/trainlb/stage-red (make-stage-red.py: plan.json against the host-native
# references of the reduced commands). Every other group and rule unchanged. orch-train2.sh's header follows.
# orch-train2.sh OB (runtime lane, 2026-12-15): orch-train.sh with the xz c1 rows on the board lane's initrd split
# (irkit/c1/CF|CS, irkit/c1-plm/PLM; DTB16 467c5c934e1b8d14 for CF/CS, be09f0a356e2ac4f for PLM; the INITRD file's
# 'LX_INITRD=' prefix stripped). Every other group unchanged. Its header follows.
# orch-train.sh OB (runtime lane, 2026-12-15): one session of the Optimized SPEC TRAIN campaign (b5b2-train-opt) on one
# board. orch-vkc2.sh with: the train groups, one train stage per payload (perl mcf lbm x264 imagick nab xzc0 xzc1); the
# images CF-<stage> / CS-<stage> (compiler lane, TRAIN_IMG_DIR, default $H/lpftrain/img) and PLM-<stage> ($H/plaintrain/img);
# the train references (SPEC_STAGE_ROOT = $H/trainlb/stage-root); the bound = the payload's own stages.bound + 1,800 s
# (train-bound.py reads it from the payload's overlay.cpio); and the per-boot chain RUN1 (default run-one-j-rt.sh, whose
# busy holder lives as long as the run; LX_INITRD for xzc1 from the INITRD file beside its payload, with DTB16_INITRD).
# Gates, flash, readbacks, the timer (c) line, C=ok and the VOID/Tier 1 rules are orch-vkc2.sh's. Its header follows.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/vkc X=$H/b5b2linux
  BRD=${BRD:?} ARM=${ARM:?F|P|S} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/tests/rtl-smoke/b5b2-train-opt-2026-12-15
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  case $ARM in
    F) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt AN=CF-SC-LPF DTB16=daf7b7ffffc3afd2 AL=Full;;
    S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt AN=CS-SC-LPF DTB16=daf7b7ffffc3afd2 AL=+Spatial;;
    P) EXP=02aef4d75 NS='-sstc-ic64b_02aef4d75' NV=$SY/nbp-02aef4d75-full-out/SEAL.txt AN=PLM-SC DTB16=270d7732324042ec AL=Plain;;
    *) echo "ARM must be F, P or S"; exit 2;; esac
  declare -A STN=([perl]=500.perlbench_r-train-native [mcf]=505.mcf_r-train-native [lbm]=519.lbm_r-train-native [x264]=525.x264_r-train-native [imagick]=538.imagick_r-train-native [nab]=544.nab_r-train-native [xzc0]=557.xz_r-train-c0-native [xzc1]=557.xz_r-train-c1-native [mcfred]=505.mcf_r-train-native-red [xzc0red]=557.xz_r-train-c0-native-red)
  for g in $GRPS; do [ -n "${STN[$g]:-}" ] || { echo "unknown group $g"; exit 2; }; done
  TI=${TRAIN_IMG_DIR:-$H/lpftrain/img} RUN1=${RUN1:-$X/run-one-j-rt.sh} TB=$H/wt-b5b2linux/$KD/train-bound.py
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
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=b42c8c644 FLASH_LABEL=train"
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
  BR=origin/runtime/b5b2-linux; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin runtime/b5b2-linux 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG.md 2>/dev/null) || fatal "no $KD/PREREG.md at $PR; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py GX=$X/xw-kit/grade-spec-chain-v2-x264w.py GPX=$X/xw-kit/grade-spec-chain-v2-plain-x264w.py
  FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTGP=$X/ft-read-gate-plain.py FTD=$H/nested/b5b2/fulltest DT=$K/dtb16.py
  for p in "$G b976d2884c8c42d5" "$GP 15847123c9ca5236" "$GX e2c34cbb3ae243bc" "$GPX f08daef953bbc953" "$FTK f56047dac0156a0c" "$FTG 0886435ece7b5c44" "$FTGP e6aa83e85eb51141"; do
    set -- $p; [ "$(sha256sum $1 | cut -c1-16)" = $2 ] || fatal "$1 is not $2 (the Dec-7 campaign's); no boot"; done
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  [ -f "$RUN1" ] || fatal "the per-boot chain $RUN1 does not exist; no boot"
  [ -f "$TB" ] || fatal "no $TB; no boot"
  declare -A IM SH IN BD IRD
  for g in $GRPS; do
    case $ARM in F) IN[$g]=CF-${STN[$g]}; IM[$g]=$TI/CF-${STN[$g]}/fw_payload.bin;;
                 S) IN[$g]=CS-${STN[$g]}; IM[$g]=$TI/CS-${STN[$g]}/fw_payload.bin;;
                 P) IN[$g]=PLM-${STN[$g]}; IM[$g]=$H/plaintrain/img/PLM-${STN[$g]}/fw_payload.bin;; esac
    case $g in mcfred|xzc0red) case $ARM in F|S) IM[$g]=$H/lpftrain/img-red/${IN[$g]}/fw_payload.bin;; P) IM[$g]=$H/plaintrain/img-red/${IN[$g]}/fw_payload.bin;; esac;; esac
    if [ $g = xzc1 ]; then case $ARM in F) IM[$g]=$H/irkit/c1/CF/fw_payload.bin;; S) IM[$g]=$H/irkit/c1/CS/fw_payload.bin;; P) IM[$g]=$H/irkit/c1-plm/PLM/fw_payload.bin;; esac; IN[$g]=${IN[$g]}-ir; fi
    [ -s ${IM[$g]} ] || fatal "${IN[$g]}: no payload at ${IM[$g]}; no boot"
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1)
    BD[$g]=$(python3 -I $TB $(dirname ${IM[$g]})) || fatal "${IN[$g]}: its stages.bound could not be read from the payload's overlay; no boot"
    IRD[$g]=""; if [ $g = xzc1 ]; then IRD[$g]=$(sed -n 's/^LX_INITRD=//p' $(dirname ${IM[$g]})/INITRD 2>/dev/null); [ -n "${IRD[$g]}" ] || fatal "${IN[$g]}: no INITRD spec beside the payload; no boot"; fi
    [ "$(echo "$DOC" | command grep -cF -- "| ${IN[$g]} | ${SH[$g]} |")" = 1 ] || fatal "${IN[$g]} (${SH[$g]:0:16}) has no single PREREG row; no boot"
    d16=$DTB16; [ $g = xzc1 ] && { [ $ARM = P ] && d16=be09f0a356e2ac4f || d16=467c5c934e1b8d14; }
    [ "$(python3 -I $DT ${IM[$g]})" = $d16 ] || fatal "${IN[$g]}: its DTB is not the campaign's (c) DTB $d16; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, image rows and (c) DTB for: $GRPS (bounds: $(for g in $GRPS; do printf '%s=%s ' $g ${BD[$g]}; done)); graders at the Dec-7 campaign's hashes; chain $(basename $RUN1); preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-$ARM || fatal "FLASH-$ARM did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}; FT=""
    ROOT=$H/trainlb/stage-root BND=${BD[$g]}
    case $g in mcfred|xzc0red) ROOT=$H/trainlb/stage-red;; esac
    if [ $ARM = P ]; then GG=$GP ST=PLM-${STN[$g]}; else GG=$G ST=B5TL1-${STN[$g]}; fi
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
    PF_OUT=$O.preflight.txt PF_LINE="$pl" SPEC_STAGE_ROOT=$ROOT LX_INITRD=${IRD[$g]} \
      bash $RUN1 $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $GG "train $ARM $IMG (runtime)" $BRD $O.grade-v2 $ST
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
      command grep -q 'B5B2-SPECCHAIN C=ok' $O.grade.txt 2>/dev/null || void="no C=ok in the grade (the control)"
    fi
    [ -z "$void" ] && ! command grep -aqF 'riscv-timer: Timer interrupt in S-mode is available via sstc extension' $O/uart.txt && void="the console does not show timer (c) (no riscv-timer sstc line)"
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $first = 1 ] && fatal "the Tier 1 $IMG did not read ($void)"; first=0; continue; fi
    first=0; fg=0; fgl=""
    if [ -n "$FT" ] && [ $g = ftsv ]; then cp $O.grade.txt $O.grade-v2/grade.txt; fg=0; fgl=""
      for s in ${ST//,/ }; do
        HDD=$H python3 -I $FTK $O/uart.txt $O.grade-v2/$s $s > $O.results-ft.$s.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.$s.txt
        python3 -I $FT $O.results-ft.$s.txt > $O.ft-read-gate.$s.txt 2>&1; r=$?; l=$(tail -1 $O.ft-read-gate.$s.txt | cut -c1-120)
        log "$NN $IMG: ft-read-gate $s rc=$r: $l"; [ $r = 0 ] || { fg=$r; fgl="$fgl $s: $l"; }
        command grep 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | command grep -q "$s=MISS" || { fg=9; fgl="$fgl $s: the grade does not read MISS (specdiff 1/2) for this stage"; }; done
    elif [ -n "$FT" ]; then mkdir -p $O.ft; ln -sfn $O.grade-v2 $O.ft/grade; ln -sfn $O.grade.txt $O.ft/grade.txt
      HDD=$H python3 -I $FTK $O/uart.txt $O.ft/grade $ST > $O.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.txt
      python3 -I $FT $O.results-ft.txt > $O.ft-read-gate.txt 2>&1; fg=$?; fgl=$(tail -1 $O.ft-read-gate.txt | cut -c1-200)
      log "$NN $IMG: ft-read-gate rc=$fg: $fgl"; fi
    if [ $fg != 0 ]; then log "$NN $IMG: NO READING: the full test's read gate failed ($fgl)"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && ! command grep -q 'B5B2-SPECCHAIN .*done=yes' $O.grade.txt; then log "$NN $IMG: NO READING: the grade is not done=yes ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && command grep 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | command grep -q '=MISS\|=FAIL\|NO READING'; then log "$NN $IMG: NO READING: an output did not PASS ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    else log "$NN $IMG: READ: $(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-200); $(command grep -h 'run0: rc' $O.grade.txt | head -1 | sed 's/^ *//' | cut -c1-40)"; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "TRAIN $ARM SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
