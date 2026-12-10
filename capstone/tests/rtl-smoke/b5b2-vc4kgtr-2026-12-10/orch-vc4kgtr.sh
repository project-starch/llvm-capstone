#!/bin/bash
# orch-vc4kgtr.sh OB (runtime lane, 2026-12-10): one HPMcF-gtr boot (sstchpm's image, events 1,2,23,29,30,31, timer (c)) on
# nb-full-vc4k e4040462f only, board 1, then the flash back; the nb-full side is sstchpm's F-b1-20261209T1258-04-HPMcF-gtr.
# Derived from orch-vc4khpm.sh (seal list B only, image and stage changed). Its header follows.
# orch-vc4khpm.sh OB (runtime lane, 2026-12-10): the HPM mcf follow-up of vc4kab: HPMcF-mcf (events 1,2,23,29,30,31, timer (c))
# on nb-full 8b8bb0ae8 then nb-full-vc4k e4040462f on board 1, then the flash back to b42c8c644. Derived from orch-sstchpm.sh:
# the seal list, the one image and the labels changed. Its header follows.
# orch-sstchpm.sh OB (runtime lane, 2026-12-09): the Sstc (c) probe: nbhpm's HPM images with the _sstc DTB, on one board.
# Waits for PRED_DONE first (the board's nol3ab session). Otherwise orch-nbhpm.sh, whose header follows. env ARM=F|S|P BRD=1|2|3 PR=<PREREG commit on
# origin/runtime/b5b2-linux>. Gates: PR on the branch and its PREREG.md row '| HPM<ARM>-<g> | <sha256> |' for every image, each
# image's sha256 on disk equal to it, graders v2 / Plain at the campaign's sha16, the preflight worktree clean at 18a42a151b49,
# the nb seal's verdict line and local .bit sha256. Then: idle, flash the arm's nb seal (flash-seal9.sh, FS_X*), the four boots
# g4mk (the Tier 1 of the HPM firmware on this seal), g2i, gtr, g1b through run-one-i-rt.sh with the campaign's grader, stage
# list, bound and stage root, hpm-stage.py after each, and the flash back to the arm's fallback. A boot is VOID (no reading)
# without uart, without the control C=ok, or when the readback after it does not name the seal; hpm-stage NO DATA is logged as
# NO HPM READING, the stage grade stands. DRY=1: board calls stubbed (flash-seal9 and run-one-i DRY), consoles from DRY_DIR/<ARM>-<g>.log.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/sstchpm V=$H/vc4kab X=$H/b5b2linux
  ARM=F BRD=${BRD:?BRD} PR=${PR:?PR} PRED_DONE=${PRED_DONE:?} L=$OB.orch.txt KD=capstone/tests/rtl-smoke/b5b2-vc4kgtr-2026-12-10
  TAG0=b42c8c644 AN=CF
  setseal() { case $1 in
    A) EXP=8b8bb0ae8 NS='-ic64b-crvc2_8b8bb0ae8' NV=$SY/nbf-8b8bb0ae8-full-out/SEAL.txt;;
    B) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt;; esac; }
  [ -e $L ] && { echo "$L exists"; exit 2; }
  if [ -n "${DRY:-}" ]; then case $OB in $X/*|$V/run/*) echo "DRY: OB must be outside the real output dirs"; exit 2;; esac; fi
  log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
  fin_done() { rc=$?; { [ $rc = 0 ] && printf 'DONE' || printf 'STOP'; echo " rc=$rc at $(date -u +%FT%TZ) | last: $(tail -1 $L | cut -c1-300)"; } > $OB.done; }
  trap fin_done EXIT
  idle() { local c="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD" t=0; [ -n "${DRY:-}" ] && c="python3 -I $X/dry/busy9.py"
    until $c > /dev/null 2>&1; do [ $t -ge ${IDLE_MAX_S:-600} ] && { log "IDLE: board still busy after $t s: $($c 2>&1 | head -1 | cut -c1-140)"; return 1; }; sleep 5; t=$((t+5)); done
    log "IDLE: board free after $t s"; }
  seal() { local v; v=$(head -c 600 $NV 2>/dev/null)
    [[ $v =~ ^SEAL\ (caplifive_[A-Za-z0-9_-]*$NS)\.bit\ sha256\ ([0-9a-f]{64}) ]] || return 1
    [ "$(sha256sum $H/bitstreams/${BASH_REMATCH[1]}.bit 2>/dev/null | cut -d' ' -f1)" = ${BASH_REMATCH[2]} ] || return 1
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"; }
  CUR="" FLASHED=""
  flash() {  # flash TAG LABEL -> 0 when read back
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=$TAG0 FLASH_LABEL=vc4kgtr"
    if [ -n "${DRY:-}" ]; then env DRY=1 DRY_NVRB0=${DRY_NVRB0:-1} $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; else env $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; fi
    log "$2: rc=$r: $(command grep -h 'power state\|FLASH END\|READBACK\|RESULT\|STOP' $o/chain.log 2>/dev/null | cut -c24-140 | tr '\n' ' ')"
    [ $r = 0 ] && command grep -q "RESULT $1 RESIDENT" $o/chain.log || { log "STOP: $2: the flash to $1 did not read it back"; [ $1 = "$TAG0" ] || CUR=unknown; return 1; }
    CUR=$1; log "$2: $1 RESIDENT"; }
  fatal() { log "STOP: $1"
    if [ -n "$FLASHED" ] && [ "$CUR" != "$TAG0" ]; then flash $TAG0 FLASH-BACK && log "FLASH-BACK after the stop: $TAG0 restored" || log "FLASH-BACK after the stop FAILED: board $BRD is not known to hold $TAG0 (REPORT)"; fi
    exit ${2:-1}; }
  log "armed dry=${DRY:-0} board $BRD vc4kgtr: HPMcF-gtr on e4040462f (PREREG $PR; flash back $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 172800 ] && { log "STOP: $PRED_DONE not written after 2 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  # gates
  BR=origin/runtime/b5b2-linux; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin runtime/b5b2-linux 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG.md 2>/dev/null) || fatal "no $KD/PREREG.md at $PR; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py
  [ "$(sha256sum $G | cut -c1-16)" = b976d2884c8c42d5 ] && [ "$(sha256sum $GP | cut -c1-16)" = 15847123c9ca5236 ] || fatal "graders not v2 b976d2884c8c42d5 / Plain 15847123c9ca5236; no boot"
  [ "$(sha256sum $K/hpm-stage.py | cut -c1-16)" = "$(echo "$DOC" | command grep -o 'hpm-stage.py sha16 [0-9a-f]\{16\}' | head -1 | cut -c20-)" ] || fatal "hpm-stage.py is not the PREREG's; no boot"
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  for s in B; do setseal $s; seal > /dev/null || fatal "the seal $s $EXP does not resolve ($NV, local .bit sha256); no boot"; done
  BOOTS="gtrc"
  nm() { echo HPMcF-gtr; }
  for g in $BOOTS; do I=$K/$(nm $g)/fw_payload.bin; sh=$(sha256sum $I 2>/dev/null | cut -d' ' -f1)
    [ -n "$sh" ] && [ "$(echo "$DOC" | command grep -cF -- "| $(nm $g) | $sh |")" = 1 ] || fatal "$(nm $g) ($I, ${sh:-missing}) has no single PREREG row; no boot"
    [ $(stat -c %s $I) -le 21662216 ] || fatal "$(nm $g) is above 21,662,216 B; no boot"
    eval "SH_$g=$sh"; done
  log "gates PASS: PREREG $PR on $BR with the HPMcF-gtr row, graders, hpm-stage.py, preflight 18a42a151b49, seal B e4040462f"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; n=0 NR=""
  for sx in B; do setseal $sx; s=$(seal); BIT=${s% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${s#* }
  idle || fatal "board $BRD still busy; no flash"
  FLASHED=1; flash $EXP FLASH-$sx || fatal "FLASH-$sx did not read $EXP back; no boot"
  for g in $BOOTS; do
    n=$((n+1)); NN=$(printf %02d $n); eval "SH=\$SH_$g"; I=$K/$(nm $g)/fw_payload.bin; IMG=$(nm $g)-$sx; SZ=$(stat -c %s $I)
    GG=$G ROOT=$H/c4/b5b2spec/board-stages
    case $AN-$g in
      C?-g4mk) ST=B5TL1-500.perlbench_r BND=4500 ROOT=$X/g4mkroot;;
      C?-g2i) ST=B5TL1-538.imagick_r BND=4500;;
      C?-gtr) ST=B5TL1-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
      C?-g1b) ST=B5TL1-519.lbm_r,B5TL1-544.nab_r,B5TL1-557.xz_r,B5TL1-505.mcf_r BND=45300;;
      CF-mcfc) ST=B5TL1-505.mcf_r BND=12000;;
      CF-gtrc) ST=B5TL1-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
      PLM-g4mk) ST=PLM-500.perlbench_r BND=4500 ROOT=$H/plaincamp/ovl/stage-root GG=$GP;;
      PLM-g2i) ST=PLM-538.imagick_r BND=4500 ROOT=$H/plaincamp/ovl/stage-root GG=$GP;;
      PLM-gtr) ST=PLM-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root GG=$GP;;
      PLM-g1b) ST=PLM-519.lbm_r,PLM-544.nab_r,PLM-557.xz_r,PLM-505.mcf_r BND=45300 ROOT=$H/plaincamp/ovl/stage-root GG=$GP;;
    esac
    [ "$(sha256sum $I | cut -d' ' -f1)" = $SH ] || fatal "$NN $IMG: payload changed since the gates"
    [ "$CUR" = $EXP ] || fatal "$NN $IMG: the resident is $CUR, not $EXP"
    O=$OB-$NN-$IMG
    ( cd $PW && CAPSTONE_LLVM_READELF=$R/llvm/cmake-build-debug/bin/llvm-readelf PREFLIGHT_DTS_NODES=65536 \
        FPGA_FW=$I FPGA_BITSTREAM=$BIT PREFLIGHT_OVERLAY=$PO/overlay PREFLIGHT_ORACLES=$PO/oracles bash $PF ) > $O.preflight.txt 2>&1; prc=$?
    other=$(command grep 'BLOCK' $O.preflight.txt | command grep -v 'exceeds the 20 MB working budget' | command grep -v '^preflight: BLOCKED$')
    if [ $prc = 0 ]; then pl="exit 0 GO at $(date -u +%T)Z"
    elif [ $prc = 1 ] && [ -z "$other" ]; then pl="exit 1 BLOCKED at $(date -u +%T)Z by C10's 20 MB working budget only: $SZ B, within the 21,662,216 B the nb campaign ran on $EXP"
    else fatal "$NN $IMG: preflight exit $prc with a BLOCK the size rule does not cover: $(echo "$other" | head -3 | cut -c1-160 | tr '\n' ';')"; fi
    log "$NN $IMG: PREFLIGHT $pl; bound $BND s"
    idle || fatal "$NN $IMG: board $BRD still busy; not booked"
    [ -n "${DRY:-}" ] && export DRY_LOG=${DRY_DIR:?}/$ARM-$g.log
    PF_OUT=$O.preflight.txt PF_LINE="$pl" SPEC_STAGE_ROOT=$ROOT \
      bash $X/run-one-i-rt.sh $O $I $SH $(( BND / 60 + 20 )) $BND $GG "vc4kgtr $sx $IMG (runtime)" $BRD $O.grade-v2 $ST
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
      command grep -q 'B5B2-SPECCHAIN C=ok' $O.grade.txt 2>/dev/null || void="no C=ok in the grade (the control)"
    fi
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $n = 1 ] && fatal "the Tier 1 $IMG did not read ($void); no further boot"; continue; fi
    python3 -I $K/hpm-stage.py $O/uart.txt > $O.hpm.txt 2>&1; hr=$?
    log "$NN $IMG: READ: $(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-200); HPM rc=$hr ($O.hpm.txt): $(head -1 $O.hpm.txt | cut -c1-160)"
    [ $hr = 0 ] || { log "$NN $IMG: NO HPM READING (hpm-stage.py rc=$hr)"; [ $n = 1 ] && fatal "the Tier 1 $IMG gave no HPM reading; no further boot"; }
  done
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "VC4KGTR SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
