#!/bin/bash
# orch-l9.sh OB (runtime lane, 2027-01-03): orch-l8.sh plus nH = PLM-HPM-nab4 (P only, four nab stages OLD1 NEW1 NEW2 OLD2 with counters, read by
# hpm-stage.py and nab4-read.py; Amendment 9). Its header follows.
# orch-l8.sh OB (runtime lane, 2027-01-02): orch-l7.sh with eX/fX = FCL4-x264w / CRVC-SC-L5AL-x264w (Amendment 8). Its header follows.
# orch-l7.sh OB (runtime lane, 2027-01-02): orch-l6.sh plus the five remaining stages (Amendment 7): suffix M = g1b (lbm nab xz mcf), suffix X = x264, for
# e (FCL4), f (CRVC-SC-L5AL) and u (PLM-SC-PLMULA); payloads in lpfkit-r5. For f, k1check.py runs with kind any and every SPEC native of the group must
# also bind in the CRVC mode. Its header follows.
# orch-l6.sh OB (runtime lane, 2027-01-02): orch-l5.sh plus fG fF fI = CRVC-SC-L5AL-* (FCL4 with compressed capability code), F only. Their
# K-crvcmis control stage is in the expected list; grade v2 reads it MISS (no SPEC stage), and the compiler lane's k1check.py must PASS for a
# reading (CRVC mode present, the native binds in it, one redirect, rc 135, outputs). (Amendment 5). Its header follows.
# orch-l5.sh OB (runtime lane, 2027-01-02): orch-l4.sh plus uG uF uI = PLM-SC-PLMULA-* (aligned Plain with the inline unlock test), P only
# (Amendment 4). Its header follows.
# orch-l4.sh OB (runtime lane, 2027-01-02): orch-lc.sh plus dG dF dI = CF-SC-L4AL-{gtr,ft,g2i} (libc arm + write-first allocator) and
# eG eF eI = FCL4-* (the same natives on the fast-copy kernel), F only (Amendment 3). Its header follows.
# orch-lc.sh OB (runtime lane, 2027-01-02): the b5b2-libc kit, derived from orch-fc.sh. Groups: F: aG aF aI = CF-SC-LPFAL-{gtr,ft,g2i} (aligned
# control), cG cF cI = CF-SC-L3AL-* (the libc arm); P: pG pF pI = PLM-SC-PLMA-*. Its header follows.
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
  BRD=${BRD:?} ARM=${ARM:?F|P|S} PR=${PR:?} PRED_DONE=${PRED_DONE:?} TAG0=${TAG0:?} L=$OB.orch.txt KD=capstone/tests/rtl-smoke/b5b2-libc-2027-01-02
  GRPS=${VKC_GROUPS:?VKC_GROUPS}
  case $TAG0 in b42c8c644|14f2ef81a|8db8f9cda) ;; *) echo "TAG0 must be a known fallback"; exit 2;; esac
  case $ARM in
    F) EXP=e4040462f NS='-ic64b-crvc2-nstag-vc4k_e4040462f' NV=$SY/vc4k-e4040462f-full-out/SEAL.txt AN=CF-SC-LPF DTB16=daf7b7ffffc3afd2 AL=Full;;
    S) EXP=282cbfa6b NS='-ic64b-crvc2-spatial_282cbfa6b' NV=$SY/nbs-282cbfa6b-full-out/SEAL.txt AN=CS-SC-LPF DTB16=daf7b7ffffc3afd2 AL=+Spatial;;
    P) EXP=02aef4d75 NS='-sstc-ic64b_02aef4d75' NV=$SY/nbp-02aef4d75-full-out/SEAL.txt AN=PLM-SC DTB16=270d7732324042ec AL=Plain;;
    *) echo "ARM must be F, P or S"; exit 2;; esac
  for g in $GRPS; do case $ARM-$g in F-a[GFI]|F-c[GFI]|F-[def][GFI]|F-[ef][MX]|P-[pu][GFI]|P-u[MX]|P-nH) ;; *) echo "group $g is not in this kit for ARM=$ARM"; exit 2;; esac; done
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
    local o=$OB-$2 r; local FE="FS_XTAG=$EXP FS_XVERDICT=$NV FS_XSUFFIX=$NS FS_XKEY=SEAL FS_XFB=b42c8c644 FLASH_LABEL=libc"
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
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  K1=$K/k1check.py; [[ " $GRPS " != *" f"* ]] || [ "$(sha256sum $K1 | cut -c1-16)" = b990c9cb3470dd27 ] || fatal "$K1 changed; no boot"
  declare -A IM SH IN
  for g in $GRPS; do
    case ${g#?} in G) b=gtr;; F) b=ft;; I) b=g2i;; M) b=g1b;; X) b=x264;; H) b=nab4;; esac
    case $g in nH) IN[$g]=PLM-HPM-nab4;; a?) IN[$g]=CF-SC-LPFAL-$b;; c?) IN[$g]=CF-SC-L3AL-$b;; d?) IN[$g]=CF-SC-L4AL-$b;; e?) IN[$g]=FCL4-$b;; f?) IN[$g]=CRVC-SC-L5AL-$b;; p?) IN[$g]=PLM-SC-PLMA-$b;; u?) IN[$g]=PLM-SC-PLMULA-$b;; esac
    case $g in eX|fX) IN[$g]=${IN[$g]}w;; esac   # Amendment 8: the x264w source on Full
    IM[$g]=$H/lpfkit-al/${IN[$g]}/fw_payload.bin; [[ $g = e? ]] && IM[$g]=$K/ucopy/${IN[$g]}/fw_payload.bin; [[ $g = f? ]] && IM[$g]=$H/c4/spec8/board/${IN[$g]}/out/fw_payload.bin
    [[ $g = ?[MX] ]] && IM[$g]=$H/lpfkit-r5/${IN[$g]}/fw_payload.bin
    [ $g = nH ] && IM[$g]=$H/lpfkit-r5/nabhpm/PLM-HPM-nab4/fw_payload.bin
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
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}; FT=""; case ${g#?} in G) b=gtr;; F) b=ft;; I) b=g2i;; M) b=g1b;; X) b=x264;; H) b=nab4;; esac
    if [ $ARM = P ]; then GG=$GP ROOT=$H/plaincamp/ovl/stage-root
      case $b in
        g4mk) ST=PLM-500.perlbench_r BND=4500;;
        g2i) ST=PLM-538.imagick_r BND=4500;;
        gtr) ST=PLM-502.gcc_r BND=11700 ROOT=$H/gtr/stage-root;;
        g1b) ST=PLM-519.lbm_r,PLM-544.nab_r,PLM-557.xz_r,PLM-505.mcf_r BND=45300;;
        ft) ST=PLM-500.perlbench_r BND=25200 ROOT=$FTD/ovl1/stage-root FT=$FTGP;;
        x264) ST=PLM-525.x264_r BND=44100 GG=$GPX;;
        nab4) ST=OLD1-544.nab_r,NEW1-544.nab_r,NEW2-544.nab_r,OLD2-544.nab_r BND=15300 ROOT=$K/nab4root;;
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
    S1=$ST; [[ $g = f? ]] && ST=$ST,K-crvcmis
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
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $GG "libc $ARM $IMG (runtime)" $BRD $O.grade-v2 $ST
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
      HDD=$H python3 -I $FTK $O/uart.txt $O.ft/grade $S1 > $O.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $O.results-ft.txt
      python3 -I $FT $O.results-ft.txt > $O.ft-read-gate.txt 2>&1; fg=$?; fgl=$(tail -1 $O.ft-read-gate.txt | cut -c1-200)
      log "$NN $IMG: ft-read-gate rc=$fg: $fgl"; fi
    kl=""; if [[ $g = f? ]]; then case $b in gtr) kk=gcc;; ft) kk=perl;; g2i) kk=imagick;; g1b|x264) kk=any;; esac
      python3 -I $K1 $O/uart.txt $kk > $O.k1check.txt 2>&1; kr=$?; log "$NN $IMG: k1check rc=$kr: $(command grep -c '^PASS' $O.k1check.txt)/$(command grep -cE '^(PASS|FAIL)' $O.k1check.txt)"
      [ $kr = 0 ] || kl="k1check rc=$kr: $(command grep '^FAIL' $O.k1check.txt | tr '\n' ' ')"
      nb=""; case $b in g1b) nb="lbm_r_base.nati nab_r_base.nati xz_r_base.nativ mcf_r_base.nati";; x264) nb="x264_r_base.nat";; esac
      for s in $nb; do command grep -aEq "${s//./\\.}[a-z]*\[[0-9]+\] binds in the CRVC mode" $O/uart.txt || kl="$kl $s does not bind in the CRVC mode;"; done
      [ -z "$nb" ] || log "$NN $IMG: natives bound in the CRVC mode: $(command grep -aoE '[a-z0-9_]+_base\.[a-z]*\[[0-9]+\] binds in the CRVC mode' $O/uart.txt | cut -d. -f1 | sort -u | tr '\n' ' ')"; fi
    if [ -n "$kl" ]; then log "$NN $IMG: NO READING: the CRVC bar failed ($kl)"; NR="$NR $NN-$IMG"
    elif [ $fg != 0 ]; then log "$NN $IMG: NO READING: the full test's read gate failed ($fgl)"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && ! command grep -q 'B5B2-SPECCHAIN .*done=yes' $O.grade.txt; then log "$NN $IMG: NO READING: the grade is not done=yes ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    elif [ -z "$FT" ] && command grep 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | sed 's/ K-crvcmis=MISS//' | command grep -q '=MISS\|=FAIL\|NO READING'; then log "$NN $IMG: NO READING: an output did not PASS ($(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-160))"; NR="$NR $NN-$IMG"
    elif [ $g = nH ] && { python3 -I $K/hpm-stage.py $O/uart.txt > $O.hpm.txt 2>&1; hr=$?; python3 -I $K/nab4-read.py $O.grade.txt $O/uart.txt > $O.nab4.txt 2>&1; nr=$?; [ $hr != 0 ] || [ $nr != 0 ]; }; then log "$NN $IMG: NO COUNTER READING (hpm-stage.py rc=$hr, nab4-read.py rc=$nr: $(tail -1 $O.nab4.txt | cut -c1-160))"; NR="$NR $NN-$IMG"
    else [ $g = nH ] && log "$NN $IMG: $(tail -1 $O.nab4.txt | cut -c1-200)"
      log "$NN $IMG: READ: $(command grep -h 'B5B2-SPECCHAIN' $O.grade.txt | tail -1 | cut -c1-200); $(command grep -h 'run0: rc' $O.grade.txt | head -1 | sed 's/^ *//' | cut -c1-40)"; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "LIBC $ARM SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
