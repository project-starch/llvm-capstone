#!/bin/bash
# orch-ft22b.sh OB (nested lane, 2026-12-27): orch-ft22.sh (4300174cb001cbd0) for TK-SC-LPF-ft22B, the heads stage first,
# PREREG-board-pl.md Amendment 6. Changes only: the group is ft22B, its image nested/t3lpf/TK-SC-LPF-ft22B and its twin
# tktwin/ft22B-on/boot.log; the stages in boot order (B5TL1P, B5TL1, ZZ-TICK-dump); the heading gate is Amendment 6's;
# and a boot is READ only if every PAIR line of ft-tick-read.py says "first in boot: heads". orch-ft22.sh's header follows.
# orch-ft22.sh OB (nested lane, 2026-12-26): the perl full test with the tick log, TK-SC-LPF-ft22 (tickc22p: tickc +
# TICKLOG_CAP 1<<22 + the pselect6 loader patch; ftsv's overlay, stock then heads, plus the ZZ-TICK-dump stage),
# nested-workloads PREREG-board-pl.md Amendment 5. The runtime lane's orch-kff.sh (4a3549d3fb32, copied beside this
# file as orch-kff.base.sh) with these changes only: the group is ft22 only, its image nested/t3lpf/TK-SC-LPF-ft22; the
# gate is PREREG-board-pl.md at PR, which must carry Amendment 5's heading, the image's single row with the sha16 of its
# own tick twin (tktwin/ft22-on/boot.log), and ft-tick-read.py's row; the chain grader gets the dump stage in its list
# (it refuses an unlisted stage), the full-test gate runs on the two perl stages only; after FT-READ-GATE PASS on both,
# ft-tick-read.py (pinned) reads the tick table, and the boot is READ only when it exits 0. Bound 40,000 s.
# DRY_FTR_ARGS (DRY only) passes --icount-shift 7 --expect-delta 78125 to the tick reader for a twin console.
# orch-kff.sh's header follows.
# orch-kff.sh OB (runtime lane, 2026-12-24): the perl full test in both stage orders, CF-SC-LPF-kffA (stock first) and
# CF-SC-LPF-kffB (heads first), nested-workloads PREREG-board-pl.md Amendment 4 (248736acc715) with its Amendment 4a.
# orch-vkc2.sh (the runtime lane's, its ftsv path) with these changes only: ARM=F and groups kffA|kffB only; images
# nested/lpfports/mk/CF-SC-LPF-<g>/fw_payload.bin; stages in each image's boot order (kffB: B5TL1P first); the gate is
# PREREG-board-pl.md at PR on origin/nested-workloads, which must carry Amendment 4a's heading and, per image, one row
# "| image | sha256 | twin sha16 |" with a 16-hex twin column. Bound 30,000 s, ROOT root-ftsv and the read rule of ftsv
# (C=ok, both stages MISS, FT-READ-GATE PASS on both) unchanged. orch-vkc2.sh's header follows.
# orch-vkc2.sh OB (runtime lane, 2026-12-11): orch-vkc.sh plus the own-allocator port groups of Amendment 3 (gtrfix,
# gtrpool: single-stage gcc images; ftsv: perl stock then sv-heads in one boot, each stage through the full-test gate,
# graded as the nested lane's twin grades it). ARM=F only for the port groups. Its header follows.
# orch-vkc.sh OB (runtime lane, 2026-12-10): one session of the VC4K-C one-configuration campaign on one board.
# ARM=F: Full = vc4k e4040462f with lpfkit-sc CF-SC-LPF-* (lp64d natives with the parity options, timer (c) DTB);
# ARM=P: Plain = nb-plain 02aef4d75 with PLM-SC-* (stock Plain software, timer (c) DTB);
# ARM=S: +Spatial = nb-spatial 282cbfa6b with lpfkit-sc CS-SC-LPF-*.
# VKC_GROUPS: the boots in order, from g4mk ft gtr g1b g2i x264 (x264 = x264w on F/S, x264b on P). The first group is the
# session's Tier 1: a VOID Tier 1 stops the session. Derived from orch-lpd.sh (seal list, images, graders and the timer gate
# changed). env BRD, PR (the PREREG commit on origin/runtime/b5b2-linux), PRED_DONE, TAG0 (the board's fallback to leave).
# Per boot: the payload hash must match its single PREREG row and its DTB must be the (c) DTB the campaign names; after
# the run the console must carry the kernel's "riscv-timer: ... via sstc extension" line, the readback must name the seal,
# and the grade must carry C=ok. Otherwise VOID. The full test is READ only through its gate; x264 through its own grader.
# DRY=1: board calls stubbed (flash-seal9 and run-one-i DRY), consoles from DRY_DIR/<group>.log.
main() {
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/vkc X=$H/b5b2linux
  BRD=${BRD:?} ARM=${ARM:?F|P|S} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/tests/t3lpf/tick
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  case $ARM in
    F) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt AN=CF-SC-LPF DTB16=daf7b7ffffc3afd2 AL=Full;;
    S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt AN=CS-SC-LPF DTB16=daf7b7ffffc3afd2 AL=+Spatial;;
    P) EXP=02aef4d75 NS='-sstc-ic64b_02aef4d75' NV=$SY/nbp-02aef4d75-full-out/SEAL.txt AN=PLM-SC DTB16=270d7732324042ec AL=Plain;;
    *) echo "ARM must be F, P or S"; exit 2;; esac
  [ $ARM = F ] || { echo "ft22 is Full only"; exit 2; }
  for g in $GRPS; do case $g in ft22B) ;; *) echo "unknown group $g"; exit 2;; esac; done
  [ -z "${DRY_FTR_ARGS:-}" ] || [ -n "${DRY:-}" ] || { echo "DRY_FTR_ARGS is for dry runs only"; exit 2; }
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
  log "armed dry=${DRY:-0} board $BRD ft22B arm $ARM ($AL on $EXP; groups $GRPS) (PREREG $PR; leaves $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 259200 ] && { log "STOP: $PRED_DONE not written after 3 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  # gates
  BR=origin/nested-workloads; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin nested-workloads 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG-board-pl.md 2>/dev/null) || fatal "no $KD/PREREG-board-pl.md at $PR; no boot"
  [ "$(echo "$DOC" | command grep -c '^## Amendment 6: ')" = 1 ] || fatal "PREREG-board-pl.md at $PR has no single Amendment 6 (ft22B); no boot"
  FTR=$H/nested/t3lpf/ft22read/ft-tick-read.py; FTRS=$(sha256sum $FTR | cut -c1-16)
  [ "$(echo "$DOC" | command grep -cF -- "| ft-tick-read.py | $FTRS |")" = 1 ] || fatal "ft-tick-read.py ($FTRS) has no single PREREG row; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py GX=$X/xw-kit/grade-spec-chain-v2-x264w.py GPX=$X/xw-kit/grade-spec-chain-v2-plain-x264w.py
  FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTGP=$X/ft-read-gate-plain.py FTD=$H/nested/b5b2/fulltest DT=$K/dtb16.py
  for p in "$G b976d2884c8c42d5" "$GP 15847123c9ca5236" "$GX e2c34cbb3ae243bc" "$GPX f08daef953bbc953" "$FTK f56047dac0156a0c" "$FTG 0886435ece7b5c44" "$FTGP e6aa83e85eb51141"; do
    set -- $p; [ "$(sha256sum $1 | cut -c1-16)" = $2 ] || fatal "$1 is not $2 (the Dec-7 campaign's); no boot"; done
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  declare -A IM SH IN
  for g in $GRPS; do
    case $ARM-$g in
      F-ft22B) IN[$g]=TK-SC-LPF-ft22B; IM[$g]=$H/nested/t3lpf/TK-SC-LPF-ft22B/fw_payload.bin;;
      [FS]-x264) IN[$g]=$AN-x264w; IM[$g]=$H/lpfkit-sc/$AN-x264w/fw_payload.bin;;
      [FS]-*) IN[$g]=$AN-$g; IM[$g]=$H/lpfkit-sc/$AN-$g/fw_payload.bin;;
      P-x264) IN[$g]=PLM-SC-x264b; IM[$g]=$H/plainc/PLM-SC-x264b/fw_payload.bin;;
      P-ft) IN[$g]=PLM-SC-ft; IM[$g]=$H/plainc/PLM-SC-ft/fw_payload.bin;;
      P-*) IN[$g]=PLM-SC-$g; IM[$g]=$H/sstcnb/PLM-SC-$g/fw_payload.bin;;
    esac
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1)
    tw=$(sha256sum $H/nested/t3lpf/tktwin/ft22B-on/boot.log | cut -c1-16)
    [ "$(echo "$DOC" | command grep -cF -- "| ${IN[$g]} | ${SH[$g]} | $tw |")" = 1 ] || fatal "${IN[$g]} (${SH[$g]:0:16}, twin $tw) has no single PREREG row; no boot"
    [ "$(python3 -I $DT ${IM[$g]})" = $DTB16 ] || fatal "${IN[$g]}: its DTB is not the campaign's (c) DTB $DTB16; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, image rows and (c) DTB $DTB16 for: $GRPS; graders and gates at the Dec-7 campaign's hashes; ft-tick-read.py $FTRS; preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-$ARM || fatal "FLASH-$ARM did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}; FT=""
    if [ $ARM = P ]; then GG=$GP ROOT=$H/plaincamp/ovl/stage-root
      case $g in
        g4mk) ST=PLM-500.perlbench_r BND=4500;;
        g2i) ST=PLM-538.imagick_r BND=4500;;
        gtr) ST=PLM-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
        g1b) ST=PLM-519.lbm_r,PLM-544.nab_r,PLM-557.xz_r,PLM-505.mcf_r BND=45300;;
        ft) ST=PLM-500.perlbench_r BND=25200 ROOT=$FTD/ovl1/stage-root FT=$FTGP;;
        x264) ST=PLM-525.x264_r BND=44100 GG=$GPX;;
      esac
    else GG=$G ROOT=$H/c4/b5b2spec/board-stages
      case $g in
        g4mk) ST=B5TL1-500.perlbench_r BND=4500 ROOT=$X/g4mkroot;;
        g2i) ST=B5TL1-538.imagick_r BND=4500;;
        gtr|gtrfix|gtrpool) ST=B5TL1-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
        ft22B) ST=B5TL1P-500.perlbench_r,B5TL1-500.perlbench_r,ZZ-TICK-dump FST=B5TL1P-500.perlbench_r,B5TL1-500.perlbench_r BND=40000 ROOT=$H/nested/lpfports/root-ftsv FT=$FTG;;
        g1b) ST=B5TL1-519.lbm_r,B5TL1-544.nab_r,B5TL1-557.xz_r,B5TL1-505.mcf_r BND=45300;;
        ft) ST=B5TL1-500.perlbench_r BND=25200 ROOT=$FTD/ovl1/stage-root FT=$FTG;;
        x264) ST=B5TL1-525.x264_r BND=44100 GG=$GX;;
      esac
    fi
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
    PF_OUT=$O.preflight.txt PF_LINE="$pl" SPEC_STAGE_ROOT=$ROOT \
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $GG "ft22B $IMG (nested PREREG)" $BRD $O.grade-v2 $ST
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
    if [ -n "$FT" ]; then cp $O.grade.txt $O.grade-v2/grade.txt; fg=0; fgl=""
      for s in ${FST//,/ }; do
        HDD=$H python3 -I $FTK $O/uart.txt $O.grade-v2/$s $s > $O.results-ft.$s.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.$s.txt
        python3 -I $FT $O.results-ft.$s.txt > $O.ft-read-gate.$s.txt 2>&1; r=$?; l=$(tail -1 $O.ft-read-gate.$s.txt | cut -c1-120)
        log "$NN $IMG: ft-read-gate $s rc=$r: $l"; [ $r = 0 ] || { fg=$r; fgl="$fgl $s: $l"; }
        command grep 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | command grep -q "$s=MISS" || { fg=9; fgl="$fgl $s: the grade does not read MISS (specdiff 1/2) for this stage"; }; done
    elif [ -n "$FT" ]; then mkdir -p $O.ft; ln -sfn $O.grade-v2 $O.ft/grade; ln -sfn $O.grade.txt $O.ft/grade.txt
      HDD=$H python3 -I $FTK $O/uart.txt $O.ft/grade $ST > $O.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.txt
      python3 -I $FT $O.results-ft.txt > $O.ft-read-gate.txt 2>&1; fg=$?; fgl=$(tail -1 $O.ft-read-gate.txt | cut -c1-200)
      log "$NN $IMG: ft-read-gate rc=$fg: $fgl"; fi
    if [ $fg = 0 ]; then
      python3 -I $FTR $O/uart.txt ${DRY_FTR_ARGS:-} > $O.ft-tick-read.txt 2>&1; tr=$?
      log "$NN $IMG: ft-tick-read rc=$tr: $(tail -1 $O.ft-tick-read.txt | cut -c1-160); $(command grep -h '^PAIR stage cycles\|^PAIR stage run' $O.ft-tick-read.txt | cut -c1-120 | tr '\n' ' ')"
      [ $tr = 0 ] || { fg=8; fgl="ft-tick-read.py rc=$tr: $(tail -1 $O.ft-tick-read.txt | cut -c1-160)"; }
      np=$(command grep -c '^PAIR ' $O.ft-tick-read.txt); nh=$(command grep -c '^PAIR .*(first in boot: heads)$' $O.ft-tick-read.txt)
      [ $fg != 0 ] || { [ "$np" = 9 ] && [ "$nh" = 9 ]; } || { fg=7; fgl="ft-tick-read.py PAIR lines: $nh of $np say first in boot: heads (9 of 9 required)"; }
    fi
    if [ $fg != 0 ]; then log "$NN $IMG: NO READING: the full test's read gate or the tick reader failed ($fgl)"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && ! command grep -q 'B5B2-SPECCHAIN .*done=yes' $O.grade.txt; then log "$NN $IMG: NO READING: the grade is not done=yes ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && command grep 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | command grep -q '=MISS\|=FAIL\|NO READING'; then log "$NN $IMG: NO READING: an output did not PASS ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    else log "$NN $IMG: READ: $(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-200); $(command grep -h 'run0: rc' $O.grade.txt | head -1 | sed 's/^ *//' | cut -c1-40)"; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "FT22B SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
