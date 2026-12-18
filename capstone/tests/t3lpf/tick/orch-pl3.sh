#!/bin/bash
# orch-pl3.sh OB (nested lane, 2026-12-19): the 2x2 of PREREG-board-pl.md Amendment 3. orch-pl2.sh (dc42bbf6f7f6afa8) with the
# groups replaced: kpl (CF-SC-LPF-kpl: ovl-pl, init-t3, on the kcf loader kernel; t3-read-rt.py against the plain t3pl twin
# 70bc162061a447d5, bound 16,200 s) and fmkA / fmkB (CF-SC-LPF-fmk<A|B>: the P2 overlays, SPEC run.sh, on trapk/fpga-final;
# mk-read.py, no twin, bound 7,200 s); images under nested/lpfports/mk. Nothing else changes. orch-pl2.sh's header follows.
# orch-pl2.sh OB (nested lane, 2026-12-19): P1 and P2 of Table 3's perl (makerand) cell (PREREG-board-pl.md Amendment 2).
# The runtime lane's orch-t3v3.sh (7e84e408d85ac9e4, beside this file as orch-t3v3.base.sh) with these changes only:
# - the gate is THIS lane's capstone/tests/t3lpf/tick/PREREG-board-pl.md at PR on origin/nested-workloads (not runtime's
#   b5b2-t3lpf PREREG); readers pinned there: t3-read-rt.py and mk-read.py (t3-read-rt2.py is not used);
# - groups: t3pl (CF-SC-LPF-t3pl, the plain fpga-final image of ovl-pl, graded by t3-read-rt.py against its plain twin
#   trapk/run-t3lpf-pl/boot.log, bound 16,200 s) and ftmkA / ftmkB (lpfports/mk/CF-SC-LPF-ftmk<A|B>, SPEC run.sh makerand
#   on the kcf loader kernel, graded by mk-read.py, no twin: their row's twin column is "-", bound 7,200 s).
# Everything else is orch-t3v3.sh. Its header follows.
# orch-t3v3.sh OB : orch-t3v2.sh with reader v2 also for the CPython halves (t3cpya, t3cpyb), under Amendment 4. Its header follows.
# orch-t3v2.sh OB : orch-t3v.sh with the PHP groups graded by reader v2 (t3-read-rt2.py: a stage needs the commands its
# reference has, so each PHP half grades alone); v1 for every other group; both pinned by PREREG rows. Its header follows.
# orch-t3v.sh OB : Table 3 on the Optimized configuration (b5b2-t3lpf PREREG): the nested lane's LPFA Table 3 images
# (nested/t3lpf/CF-SC-LPF-t3<app>, timer (c) DTB) on vc4k e4040462f, one boot per group, graded by the nested lane's
# t3-read-rt.py against the image's own QEMU twin capture (run time from @@SPEC-END, outputs = the twin's). orch-vkc2.sh with:
# groups t3ff t3mc t3sm t3pg t3cpya t3cpyb t3phpa t3phpb (ARM=F only); the grader and each twin capture pinned by sha16 in the
# PREREG rows; READ iff the run's GRADE rc=0 (t3-read-rt: 0 ok, 1 DIFFERS/fault/VOID, 2 missing); the timer (c) console
# line, the readback after the run and the 20 MB size rule as orch-vkc2.sh. Its header follows.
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
  [ $ARM = F ] || { echo "Table 3 runs Full only"; exit 2; }
  for g in $GRPS; do case $g in kpl|fmkA|fmkB) ;; *) echo "unknown group $g"; exit 2;; esac; done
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
  DOC=$(git -C $R show $PR:$KD/PREREG-board-pl.md 2>/dev/null) || fatal "no $KD/PREREG-board-pl.md at $PR; no boot"
  G=$X/grade-spec-chain-v2.py GP=$X/grade-spec-chain-v2-plain.py GX=$X/xw-kit/grade-spec-chain-v2-x264w.py GPX=$X/xw-kit/grade-spec-chain-v2-plain-x264w.py
  FTK=$X/ft-kit/results-ft.py FTG=$X/ft-read-gate.py FTGP=$X/ft-read-gate-plain.py FTD=$H/nested/b5b2/fulltest DT=$K/dtb16.py
  T3R=$H/nested/t3lpf/t3-read-rt.py; T3RS=$(sha256sum $T3R | cut -c1-16); MKR=$H/nested/lpfports/mk/mk-read.py; MKRS=$(sha256sum $MKR | cut -c1-16)
  [ "$(echo "$DOC" | command grep -cF -- "| t3-read-rt.py | $T3RS |")" = 1 ] || fatal "t3-read-rt.py ($T3RS) has no PREREG row; no boot"
  [ "$(echo "$DOC" | command grep -cF -- "| mk-read.py | $MKRS |")" = 1 ] || fatal "mk-read.py ($MKRS) has no PREREG row; no boot"
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || fatal "preflight worktree not clean at 18a42a151b49; no boot"
  seal > /dev/null || fatal "seal $ARM ($EXP) does not resolve; no boot"
  declare -A IM SH IN TW
  for g in $GRPS; do
    IN[$g]=CF-SC-LPF-$g
    case $g in kpl) IM[$g]=$H/nested/lpfports/mk/CF-SC-LPF-$g/fw_payload.bin; TW[$g]=$H/trapk/run-t3lpf-pl/boot.log; tw=$(sha256sum ${TW[$g]} | cut -c1-16);;
      *) IM[$g]=$H/nested/lpfports/mk/CF-SC-LPF-$g/fw_payload.bin; TW[$g]=""; tw=-;; esac
    SH[$g]=$(sha256sum ${IM[$g]} | cut -d' ' -f1)
    [ "$(echo "$DOC" | command grep -cF -- "| ${IN[$g]} | ${SH[$g]} | $tw |")" = 1 ] || fatal "${IN[$g]} (${SH[$g]:0:16}, twin $tw) has no single PREREG row; no boot"
    [ "$(python3 -I $DT ${IM[$g]})" = $DTB16 ] || fatal "${IN[$g]}: its DTB is not the campaign's (c) DTB $DTB16; no boot"
  done
  log "gates PASS: PREREG $PR on $BR, image rows and (c) DTB $DTB16 for: $GRPS; readers t3-read-rt.py $T3RS, mk-read.py $MKRS; preflight 18a42a151b49; seal $EXP"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; NR="" n=0
  sx=$(seal); BIT=${sx% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${sx#* }
  idle || fatal "board $BRD still busy; no flash to $EXP"
  FLASHED=1; flash $EXP FLASH-$ARM || fatal "FLASH-$ARM did not read $EXP back"
  first=1
  for g in $GRPS; do
    n=$((n+1)); NN=$(printf %02d $n); I=${IM[$g]}; IMG=${IN[$g]}
    case $g in kpl) BND=16200;; *) BND=7200;; esac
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
    PF_OUT=$O.preflight.txt PF_LINE="$pl" \
      RD=$T3R; case $g in fmk*) RD=$MKR;; esac
      bash $X/run-one-i-rt.sh $O $I ${SH[$g]} $(( BND / 60 + 20 )) $BND $RD "pl2 $IMG (nested)" $BRD ${TW[$g]}
    log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
    command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP"
    void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
    [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
    if [ -z "$void" ]; then
      [ -n "${DRY:-}" ] || command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $EXP"
      command grep -q 'GRADE rc=' $O/chain.log 2>/dev/null || void="no GRADE line (the reader did not run)"
    fi
    [ -z "$void" ] && ! command grep -aqF 'riscv-timer: Timer interrupt in S-mode is available via sstc extension' $O/uart.txt && void="the console does not show timer (c) (no riscv-timer sstc line)"
    if [ -n "$void" ]; then log "$NN $IMG: VOID ($void), NO READING"; NR="$NR $NN-$IMG"; [ $first = 1 ] && fatal "the Tier 1 $IMG did not read ($void)"; first=0; continue; fi
    first=0; gr=$(command grep -h -o 'GRADE rc=[0-9]*' $O/chain.log | tail -1)
    if [ "$gr" = "GRADE rc=0" ]; then log "$NN $IMG: READ: $(tail -4 $O.grade.txt | cut -c1-120 | tr '\n' ' ')"
    else log "$NN $IMG: NO READING: $gr: $(tail -3 $O.grade.txt | cut -c1-120 | tr '\n' ' ')"; NR="$NR $NN-$IMG"; fi
  done
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK to $TAG0 did not read back"
  log "PL3 SESSION END: board $BRD, $TAG0 resident; no reading:${NR:- none}"
  [ -z "$NR" ] || exit 3
}
main "$@"; exit
