#!/bin/bash
# orch-fc2.sh OB (runtime lane, 2027-01-02): orch-fc.sh with the control read from the console for the uc groups: the SPEC grader does not know the
# UCOPY stage and prints no C=ok line (Amendment 1). Its header follows.
# orch-fc.sh OB (runtime lane, 2027-01-02): the b5b2-fcopy kit, derived from orch-diag4.sh. Groups (F only): ucN ucM = the copy test on the
# fast-copy kernel and on its misaligning mutant; g2iA g2iC = imagick on the production and the fast-copy kernel; ftA ftC = perl full test, the same
# pair. uc boots are read by ucopy-read.py. Its header follows.
# orch-diag4.sh OB (runtime lane, 2027-01-02): orch-diag3.sh plus gtrP = PRNT-LFC-gtr (F only, Amendment 9). Its header follows.
# orch-diag3.sh OB (runtime lane, 2027-01-02): orch-diag2.sh plus gtrH = HASH-LFC-gtr and gtrM = MEMT-LFC-gtr (F only, Amendment 8; gtrM has its
# own DTB, memtest=17). Its header follows.
# orch-diag2.sh OB (runtime lane, 2027-01-02): orch-diag.sh plus gtrS = CF-SC-LFFS-gtr (F only, Amendment 6). Its header follows.
# orch-diag.sh OB (runtime lane, 2027-01-01): orch-tlb2.sh plus gtrD = DIAG-LFC-gtr (F only, Amendment 5). Its header follows.
# orch-tlb2.sh OB (runtime lane, 2027-01-01): orch-tlb.sh with gtrA and gtrC on ARM=P too: PLM-SC-gtr and PLM-SC-PCG-gtr
# (Amendment 1). Its header follows.
# orch-tlb.sh OB (runtime lane, 2027-01-01): one session of the tlbhpm kit on one board, derived from orch-vkc2.sh (images, kit
# directory, groups and the counter read changed; gates, flash, boot, void rules and graders unchanged). Groups, in VKC_GROUPS:
#   hg4mk hg2i hgtr hg1b hft : TLB event-set images (TLBF-* on ARM=F, TLBP-* on ARM=P), read by hpm-stage.py and pstat-read.py;
#   hftT : TAGF-ft (F only), the tag/record event set on the perl full test;
#   gtrA gtrC : CF-SC-LPF-gtr and CF-SC-LFC-gtr (F only), timed, no counters. A group may appear more than once.
# env as orch-vkc.sh. DRY consoles: DRY_DIR/<group>.log. The header of orch-vkc.sh follows.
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
  set -u; OB=${1:?OB}; H=${CAPSTONE_HDD:?} R=${CAPSTONE_REPO_ROOT:?} SY=${CAPSTONE_SYNTH:?}; K=$H/tlbhpm X=$H/b5b2linux
  BRD=${BRD:?} ARM=${ARM:?F|P|S} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/tests/rtl-smoke/b5b2-fcopy-2027-01-02
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  case $ARM in
    F) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt AN=CF-SC-LPF DTB16=daf7b7ffffc3afd2 AL=Full;;
    S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt AN=CS-SC-LPF DTB16=daf7b7ffffc3afd2 AL=+Spatial;;
    P) EXP=02aef4d75 NS='-sstc-ic64b_02aef4d75' NV=$SY/nbp-02aef4d75-full-out/SEAL.txt AN=PLM-SC DTB16=270d7732324042ec AL=Plain;;
    *) echo "ARM must be F, P or S"; exit 2;; esac
  for g in $GRPS; do case $g in hg4mk|hg2i|hgtr|hg1b|hft|gtrA|gtrC) ;; hftT|gtrD|gtrS|gtrH|gtrM|gtrP|ucN|ucM|g2iA|g2iC|ftA|ftC) [ $ARM = F ] || { echo "$g is Full only"; exit 2; };; *) echo "unknown group $g"; exit 2;; esac; done
  [ $ARM != S ] || { echo "this kit has no +Spatial images"; exit 2; }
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
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=b42c8c644 FLASH_LABEL=fcopy"
    if [ -n "${DRY:-}" ]; then env DRY=1 DRY_NVRB0=${DRY_NVRB0:-1} $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; else env $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; fi
    log "$2: rc=$r: $(command grep -h 'power state\|FLASH END\|READBACK\|RESULT\|STOP' $o/chain.log 2>/dev/null | cut -c24-140 | tr '\n' ' ')"
    [ $r = 0 ] && command grep -q "RESULT $1 RESIDENT" $o/chain.log || { log "STOP: $2: the flash to $1 did not read it back"; CUR=unknown; return 1; }
    CUR=$1; log "$2: $1 RESIDENT"; }
  fatal() { log "STOP: $1"
    if [ -n "$FLASHED" ] && [ "$CUR" != "$TAG0" ]; then flash $TAG0 FLASH-BACK && log "FLASH-BACK after the stop: $TAG0 restored" || log "FLASH-BACK after the stop FAILED: board $BRD is not known to hold $TAG0 (REPORT)"; fi
    exit ${2:-1}; }
  log "armed dry=${DRY:-0} board $BRD tlbhpm arm $ARM ($AL on $EXP; groups $GRPS) (PREREG $PR; leaves $TAG0); waits for $PRED_DONE"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 259200 ] && { log "STOP: $PRED_DONE not written after 3 days"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 200 $PRED_DONE)'"
  # gates
  BR=origin/runtime/b5b2-linux; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R fetch -q origin runtime/b5b2-linux 2>/dev/null
  git -C $R cat-file -e $PR^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $PR $BR || fatal "the PREREG $PR is not on $BR; no boot"
  DOC=$(git -C $R show $PR:$KD/PREREG.md 2>/dev/null) || fatal "no $KD/PREREG.md at $PR; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py GX=$X/xw-kit/grade-spec-chain-v2-x264w.py GPX=$X/xw-kit/grade-spec-chain-v2-plain-x264w.py
  FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTGP=$X/ft-read-gate-plain.py FTD=$H/nested/b5b2/fulltest DT=$H/vkc/dtb16.py
  for p in "$G b976d2884c8c42d5" "$GP 15847123c9ca5236" "$GX e2c34cbb3ae243bc" "$GPX f08daef953bbc953" "$FTK f56047dac0156a0c" "$FTG 0886435ece7b5c44" "$FTGP e6aa83e85eb51141"; do
    set -- $p; [ "$(sha256sum $1 | cut -c1-16)" = $2 ] || fatal "$1 is not $2 (the Dec-7 campaign's); no boot"; done
  for p in ucopy-read.py; do [ "$(sha256sum $K/ucopy/$p | cut -c1-16)" = "$(echo "$DOC" | command grep -o "$p sha16 [0-9a-f]\{16\}" | head -1 | sed 's/.* //')" ] || fatal "$p is not the PREREG's; no boot"; done
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  declare -A IM SH IN
  for g in $GRPS; do
    case $ARM-$g in
      P-gtrA) IN[$g]=PLM-SC-gtr; IM[$g]=$H/sstcnb/PLM-SC-gtr/fw_payload.bin;;
      P-gtrC) IN[$g]=PLM-SC-PCG-gtr; IM[$g]=$H/lpfkit-sc/PLM-SC-PCG-gtr/fw_payload.bin;;
      F-gtrA) IN[$g]=CF-SC-LPF-gtr; IM[$g]=$H/lpfkit-sc/CF-SC-LPF-gtr/fw_payload.bin;;
      F-gtrC) IN[$g]=CF-SC-LFC-gtr; IM[$g]=$H/lpfkit-sc/CF-SC-LFC-gtr/fw_payload.bin;;
      F-gtrD) IN[$g]=DIAG-LFC-gtr; IM[$g]=$K/diag/DIAG-LFC-gtr/fw_payload.bin;;
      F-gtrS) IN[$g]=CF-SC-LFFS-gtr; IM[$g]=$H/lpfkit-sc/CF-SC-LFFS-gtr/fw_payload.bin;;
      F-gtrH) IN[$g]=HASH-LFC-gtr; IM[$g]=$K/diag/HASH-LFC-gtr/fw_payload.bin;;
      F-gtrM) IN[$g]=MEMT-LFC-gtr; IM[$g]=$K/diag/MEMT-LFC-gtr/fw_payload.bin;;
      F-gtrP) IN[$g]=PRNT-LFC-gtr; IM[$g]=$K/diag/PRNT-LFC-gtr/fw_payload.bin;;
      F-ucN) IN[$g]=UCPY-NEW; IM[$g]=$K/ucopy/UCPY-NEW/fw_payload.bin;;
      F-ucM) IN[$g]=UCPY-MUT; IM[$g]=$K/ucopy/UCPY-MUT/fw_payload.bin;;
      F-g2iA) IN[$g]=CF-SC-LPF-g2i; IM[$g]=$H/lpfkit-sc/CF-SC-LPF-g2i/fw_payload.bin;;
      F-g2iC) IN[$g]=FCPY-g2i; IM[$g]=$K/ucopy/FCPY-g2i/fw_payload.bin;;
      F-ftA) IN[$g]=CF-SC-LPF-ft; IM[$g]=$H/lpfkit-sc/CF-SC-LPF-ft/fw_payload.bin;;
      F-ftC) IN[$g]=FCPY-ft; IM[$g]=$K/ucopy/FCPY-ft/fw_payload.bin;;
      F-hftT) IN[$g]=TAGF-ft; IM[$g]=$K/TAGF-ft/fw_payload.bin;;
      *-h*) IN[$g]=TLB$ARM-${g#h}; IM[$g]=$K/TLB$ARM-${g#h}/fw_payload.bin;;
    esac
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1)
    [ "$(echo "$DOC" | command grep -cF -- "| ${IN[$g]} | ${SH[$g]} |")" = 1 ] || fatal "${IN[$g]} (${SH[$g]:0:16}) has no single PREREG row; no boot"
    WD=$DTB16; [ $g = gtrM ] && WD=de6344a3d1f49a84
    [ "$(python3 -I $DT ${IM[$g]})" = $WD ] || fatal "${IN[$g]}: its DTB is not the campaign's (c) DTB $DTB16; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, image rows and (c) DTB $DTB16 for: $GRPS; graders and gates at the Dec-7 campaign's hashes; preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-$ARM || fatal "FLASH-$ARM did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}; FT=""; b=${g#h}; case $g in hftT) b=ft;; gtrA|gtrC|gtrD|gtrS|gtrH|gtrM|gtrP) b=gtr;; g2iA|g2iC|ucN|ucM) b=g2i;; ftA|ftC) b=ft;; esac
    if [ $ARM = P ]; then GG=$GP ROOT=$H/plaincamp/ovl/stage-root
      case $b in
        g4mk) ST=PLM-500.perlbench_r BND=4500;;
        g2i) ST=PLM-538.imagick_r BND=4500;;
        gtr) ST=PLM-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
        g1b) ST=PLM-519.lbm_r,PLM-544.nab_r,PLM-557.xz_r,PLM-505.mcf_r BND=45300;;
        ft) ST=PLM-500.perlbench_r BND=25200 ROOT=$FTD/ovl1/stage-root FT=$FTGP;;
        x264) ST=PLM-525.x264_r BND=44100 GG=$GPX;;
      esac
    else GG=$G ROOT=$H/c4/b5b2spec/board-stages
      case $b in
        g4mk) ST=B5TL1-500.perlbench_r BND=4500 ROOT=$X/g4mkroot;;
        g2i) ST=B5TL1-538.imagick_r BND=4500;;
        gtr|gtrfix|gtrpool) ST=B5TL1-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
        ftsv) ST=B5TL1-500.perlbench_r,B5TL1P-500.perlbench_r BND=30000 ROOT=$H/nested/lpfports/root-ftsv FT=$FTG;;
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
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $GG "tlbhpm $ARM $IMG (runtime)" $BRD $O.grade-v2 $ST
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
      case $g in uc*) command grep -aq 'TRAPTEST: control smoke.dom rc=7' $O/uart.txt || void="no smoke.dom rc=7 on the console (the control)";;
        *) command grep -q 'B5B2-SPECCHAIN C=ok' $O.grade.txt 2>/dev/null || void="no C=ok in the grade (the control)";; esac
    fi
    [ -z "$void" ] && ! command grep -aqF 'riscv-timer: Timer interrupt in S-mode is available via sstc extension' $O/uart.txt && void="the console does not show timer (c) (no riscv-timer sstc line)"
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $first = 1 ] && fatal "the Tier 1 $IMG did not read ($void)"; first=0; continue; fi
    case $g in h*)
      python3 -I $K/hpm-stage.py $O/uart.txt > $O.hpm.txt 2>&1; hr=$?; python3 -I $K/pstat-read.py $O/uart.txt > $O.pstat.txt 2>&1; pr=$?
      log "$NN $IMG: HPM rc=$hr pstat rc=$pr: $(head -1 $O.hpm.txt | sed 's/.*: HPMFW/HPMFW/' | cut -c1-120)"
      if [ $hr != 0 ] || [ $pr != 0 ]; then log "$NN $IMG: NO HPM READING (hpm-stage.py rc=$hr, pstat-read.py rc=$pr)"; NR="$NR $NN-$IMG-hpm"; [ $first = 1 ] && fatal "the Tier 1 $IMG gave no counter reading"; fi;; esac
    case $g in uc*) python3 -I $K/ucopy/ucopy-read.py $O/uart.txt > $O.ucopy.txt 2>&1; ur=$?; log "$NN $IMG: READ: ucopy-read rc=$ur: $(head -1 $O.ucopy.txt | cut -c1-160)"; first=0
      [ $g = ucN ] && [ $ur != 0 ] && fatal "the copy test did not PASS on the fast-copy kernel; no timed boot"; continue;; esac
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
  log "FCOPY $ARM SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
