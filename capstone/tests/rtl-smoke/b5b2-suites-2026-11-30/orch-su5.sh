#!/bin/bash
# orch-su5.sh OB : orch-su4.sh with TAG0 the board's fallback (1: b42c8c644, 3: 8db8f9cda), under Amendment 4. Its header follows.
# orch-su4.sh OB : orch-su3.sh (the b5b2-suites session) for the Optimized configuration, under b5b2-suites Amendment 3
# (runtime/b5b2-linux, A3): the compiler lane's su1c kit (the same 103 programs, LPFA SDK = lp64d + the parity options,
# timer (c) DTB daf7b7ffffc3afd2), Full on vc4k e4040462f, +Spatial on nb-spatial 282cbfa6b, board BRD (default 1), whole
# order on ONE board: FLASH-F (e4040462f), 01 CF, FLASH-CS (282cbfa6b), 02 CS, 03 CS, FLASH-F2 (e4040462f), 04 CF,
# FLASH-BACK (b42c8c644, the board's registry default). Changes from orch-su3.sh, nothing else:
#  - seals resolved from their SEAL.txt (as orch-vkc.sh) and flashed with flash-seal9.sh (FS_X* per target seal);
#  - gates: Amendment 3 (its heading, the su1c payload table and this order); both payloads' DTB = daf7b7ffffc3afd2 (dtb16.py);
#    preflight worktree wt-preflight-dev at 18a42a151b49 (orch-vkc.sh's);
#  - every boot's console must carry "riscv-timer: ... via sstc extension", else STOP (timer (c) not active);
#  - the first boot on each of e4040462f and 282cbfa6b is its size proof (neither has run 23,759,368 B).
# Unchanged: grade-suite3.py, the reader, ctrgate2 (a CF FAIL stops, a CS FAIL is recorded), VOID re-run once, no re-run of
# a NO READING after boot 01. Old header follows.
# orch-su3.sh OB : orch-su2.sh (619efc16363248e2) under b5b2-suites Amendment 2 (runtime/b5b2-linux 98c219197f3b): the counter gate
# ctrgate.py is replaced by ctrgate2.py (dev f4c22200e3b7, capstone/tests/b5b2-suites-inputs, sha16 23f414eea97a0aac), graded by
# grade-suite3.py (grade-suite2.py with that one swap; GS its sha16); the whole session re-runs (CF, FLASH-CS, CS, CS, FLASH-BACK, CF).
# Changes, nothing else:
#  - gates: Amendment 2 on origin/runtime/b5b2-linux with its heading; suite-kit/ctrgate2.py = dev f4c22200e3b7's file and 23f414ee;
#  - the size proof on b42c8c644 is K0 (Amendment 2: k-b2-20261127T0408-K0, 25,856,520 B, board 2, 2026-11-27), so no CF boot is a
#    size proof; 14f2ef81a's is still its first CS boot, as before;
#  - each ctrgate2 line is logged ("ctrgate2: ..."); a CF FAIL stops the session (Amendment 2: "CF ctrgate FAIL stops, CS FAIL is
#    recorded and the session goes on"); boot 04 is CF and last, so its FAIL is recorded and the session ends STOP rc 3, as in su2.
# orch-su2.sh OB : orch-su.sh graded by grade-suite2.py (every ctrgate.py line) and logging, for every boot with a grade, each of
# ctrgate's lines (each repeat's D, residual, tick bound and tolerance, and each binary's trap) into OB.orch.txt: the runtime
# lane's request for the CS PER_TICK disclosure (2026-11-30). Otherwise orch-su.sh, whose header follows.
# orch-su.sh OB : the runtime lane's b5b2-suites-2026-11-30 (PREREG runtime/b5b2-linux, Amendment 1 7b1501f8a201) on board BRD
# (default 1: free first; board 3 holds b5b2-attrib). One session, whole order on ONE board:
#   FLASH-START (b42c8c644; flash-seal5 does not flash when it reads b42c8c644 resident), 01 CF, FLASH-CS (14f2ef81a), 02 CS,
#   03 CS, FLASH-BACK (b42c8c644), 04 CF.
#  1. waits for PRED_DONE (the board's previous session's .done; logged whatever it says);
#  2. gates: Amendment 1 on origin/runtime/b5b2-linux carrying both payload sha256s and this order; both payloads (kit-su1
#     out-CF / out-CS) by that table's sha256 and the 23,759,368 B size, and in their own SHA256SUMS; the graders' tools pinned in
#     suite-kit/ (suite-twin-read.py b48aa7823ab842b4 and ctrgate.py 20c5574e4519b3ca, each equal to origin/compiler/stage2-trap-spec
#     cfdcbedbedae's file; steps.tsv 4e2cbeae51fb1d86 equal to the kit's); grade-suite.py's sha16 GS; both seals resolve; preflight
#     worktree wt-preflight-fdt at 6daffca3824c.
#  3. per boot: preflight-board-run.sh (PREFLIGHT_DTS_NODES=65536) against the resident seal: exit 0 GO, or exit 1 whose only BLOCK
#     is C10's 20 MB working budget on the 23,759,368 B payload (the PREREG's C10: the size rule only, citing the first boot of this
#     kit on that seal); idle(); run-one-i-rt.sh (one failed-start rerun), runner bound 27,839 s = the stage bounds 600 + 26,339
#     + 900 (the campaign's margin), graded by grade-suite.py.
#     THE READ GATE: a boot is READ only with RUN END rc=0 and "TRAPTEST: done seen" AND grade-suite's done=yes reader=PASS.
#     Otherwise NO READING. The first boot on each seal is that seal's size proof: VOID if the start failed twice, there is no
#     uart, or "Run /init" is absent; a VOID is re-run once, VOID again STOPs. Boot 01 is also the session's control: any NO
#     READING there is VOID (one re-run, then STOP). On boots 02-04 a NO READING is recorded, not re-run.
#     CTRGATE: a READ boot whose grade says ctrgate=FAIL is logged CTRGATE FAIL. On boot 01 (CF, where PER_TICK = 421 was
#     measured) that STOPs the session: the counters do not follow the model, so no boot's cycles could be read. On the CS
#     boots (PER_TICK assumed) it is recorded and the session goes on.
#  4. the session ends DONE only when all four boots READ with ctrgate PASS; otherwise STOP rc=3 naming each boot that did not.
# EVERY stop after a flash leaves the board on b42c8c644 (the registry default): fatal() flashes it back when 14f2ef81a or an
# unknown seal is resident. A readback after a run that does not name the resident seal STOPs.
# An EXIT trap writes OB.done. DRY=1: board calls stubbed (run-one-i, flash-seal5), OB outside b5b2linux; DRY_LOG_DIR/NN.log is
# boot NN's fake console (NNr.log for its re-run, if present).
main() {
  set -u; OB=${1:?OB}; X=${CAPSTONE_HDD:?}/b5b2linux; L=$OB.orch.txt; H=${CAPSTONE_HDD:?}; R=${CAPSTONE_REPO_ROOT:?}
  BRD=${BRD:-1} TAG0=${TAG0:-b42c8c644} TAGF=e4040462f TAGS=282cbfa6b A2=98c219197f3b A3=${A3:?A3: Amendment 3 commit} KS=cfdcbedbedae KS2=f4c22200e3b7
  KD=capstone/tests/rtl-smoke/b5b2-suites-2026-11-30 KI=capstone/tests/b5b2-suites-inputs K=$H/c4/lineb-suites/su1c SK=$X/suite-kit SY=${CAPSTONE_SYNTH:?}
  SH_CF=f53014e7fdef081c8082c76595afcd41254ba0983d99ce8abac248bf8741b4aa SH_CS=6d982d33d86f32d779ed6fbfda22ba92ff1d4fedf263ecaa98d25660f45b73bb DTB16=daf7b7ffffc3afd2 DT=$H/vkc/dtb16.py
  SZ=23759368 BND=27839 G=$X/grade-suite3.py GS=${GS:?GS: grade-suite3.py sha16}
  BOOTS="CF CS CS CF"
  if [ -n "${DRY:-}" ]; then case $OB in $X/*) echo "DRY: OB must be outside $X"; exit 2;; esac; fi
  [[ $BRD =~ ^[13]$ ]] || { echo "board 1 or 3"; exit 2; }
  case $BRD:$TAG0 in 1:b42c8c644|3:8db8f9cda) ;; *) echo "TAG0 must be the board's fallback (1: b42c8c644, 3: 8db8f9cda)"; exit 2;; esac
  [ -e $L ] && { echo "$L exists"; exit 2; }
  log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
  fin_done() { rc=$?; { [ $rc = 0 ] && printf 'DONE' || printf 'STOP'; echo " rc=$rc at $(date -u +%FT%TZ) | last: $(tail -1 $L | cut -c1-300)"; } > $OB.done; }
  trap fin_done EXIT
  idle() { local c="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD" t=0; [ -n "${DRY:-}" ] && c="python3 -I $X/dry/busy9.py"
    until $c > /dev/null 2>&1; do [ $t -ge ${IDLE_MAX_S:-600} ] && { log "IDLE: board still busy after $t s: $($c 2>&1 | head -1 | cut -c1-140)"; return 1; }; sleep 5; t=$((t+5)); done
    log "IDLE: board free after $t s"; }
  nsv() { case $1 in e4040462f) echo "$SY/vc4k-e4040462f-full-out/SEAL.txt -ic64b-crvc2-nstag-vc4k_e4040462f";;
      282cbfa6b) echo "$SY/nbs-282cbfa6b-full-out/SEAL.txt -ic64b-crvc2-spatial_282cbfa6b";; *) return 1;; esac; }
  seal() { local v F S K; case $1 in
      b42c8c644) F=$SY/b5b2r77f-b42c8c644-full-out/finish.verdict; S='-wap-flu-r80-r77_b42c8c644'; K=SEALED;;
      e4040462f|282cbfa6b) read F S < <(nsv $1); K=SEAL;;
      8db8f9cda) F=$SY/rvbm-8db8f9cda-full-out/SEAL.txt; S='-dtlb64_8db8f9cda'; K=SEALED;;
      *) return 1;; esac
    v=$(head -c 600 $F 2>/dev/null)
    [[ $v =~ ^$K\ (caplifive_[A-Za-z0-9_-]*$S)\.bit\ sha256\ ([0-9a-f]{64}) ]] || return 1
    [ "$(sha256sum $H/bitstreams/${BASH_REMATCH[1]}.bit 2>/dev/null | cut -d' ' -f1)" = ${BASH_REMATCH[2]} ] || return 1
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"; }
  CUR=unknown
  flash() {  # flash TAG LABEL -> 0 read back
    local o=$OB-$2 r t=$1 F S; [ $t = $TAG0 ] && t=$TAGF; read F S < <(nsv $t)
    local FE="FS_XTAG=$t FS_XVERDICT=$F FS_XSUFFIX=$S FS_XKEY=SEAL FS_XFB=$TAG0 FLASH_LABEL=b5b2-suites"
    if [ -n "${DRY:-}" ]; then env DRY=1 DRY_NVRB0=${DRY_NVRB0:-1} $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; else env $FE bash $X/flash-seal9.sh $o $BRD $1; r=$?; fi
    log "$2: rc=$r: $(command grep -h 'power state\|FLASH END\|READBACK\|RESULT\|STOP' $o/chain.log | cut -c24-140 | tr '\n' ' ')"
    [ $r = 0 ] && command grep -q "RESULT $1 RESIDENT" $o/chain.log || { log "STOP: $2: the flash to $1 did not read it back"; CUR=unknown; return 1; }
    CUR=$1; log "$2: $1 RESIDENT (readback name $(command grep -h -o 'READBACK [a-z ]*= [^ ]*' $o/chain.log | tail -1 | cut -c24-))"; }
  fatal() {  # fatal MSG : log, leave b42c8c644 resident, exit 1
    log "STOP: $*"
    if [ "$CUR" != "$TAG0" ]; then flash $TAG0 FLASH-BACK-STOP && log "FLASH-BACK after the stop: $TAG0 restored" || log "FLASH-BACK after the stop FAILED: board $BRD is not known to hold $TAG0 (REPORT)"; fi
    exit 1; }
  log "armed dry=${DRY:-0} board $BRD; waits for ${PRED_DONE:?}"
  t0=$(date +%s); until [ -e $PRED_DONE ]; do [ $(( $(date +%s) - t0 )) -ge 604800 ] && { log "STOP: $PRED_DONE not written after 7 days; no booking"; exit 1; }; sleep 60; done
  log "the previous session ended: '$(head -c 240 $PRED_DONE)'"
  git -C $R fetch -q origin runtime/b5b2-linux compiler/stage2-trap-spec 2>/dev/null
  BR=origin/runtime/b5b2-linux; [ -n "${DRY:-}" ] && BR=${DRY_BRANCH:-$BR}
  git -C $R cat-file -e $A3^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $A3 $BR \
    && git -C $R show $A3:$KD/PREREG.md | command grep -q '^## Amendment 3 (runtime lane, 2026-12-13' \
    || { log "STOP: Amendment 3 $A3 (with its heading) is not on $BR; no booking"; exit 1; }
  git -C $R cat-file -e $A2^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $A2 origin/runtime/b5b2-linux \
    && git -C $R show $A2:$KD/PREREG.md | command grep -q '^## Amendment 2 (runtime lane, 2026-12-01): the counter gate is replaced' \
    || { log "STOP: Amendment 2 $A2 (with its heading) is not on origin/runtime/b5b2-linux; no booking"; exit 1; }
  git -C $R fetch -q origin dev 2>/dev/null
  git -C $R cat-file -e $KS2^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $KS2 origin/dev \
    && [ "$(sha256sum $SK/ctrgate2.py | cut -c1-16)" = 23f414eea97a0aac ] && [ "$(git -C $R show $KS2:$KI/ctrgate2.py | sha256sum | cut -c1-16)" = 23f414eea97a0aac ] \
    || { log "STOP: $SK/ctrgate2.py is not dev $KS2's (23f414eea97a0aac); no booking"; exit 1; }
  DOC=$(git -C $R show $A3:$KD/PREREG.md | sed -n '/^## Amendment 3 (runtime lane, 2026-12-13/,$p')
  echo "$DOC" | command grep -qx "| CF | e4040462f | $SH_CF | 23,759,368 |" && echo "$DOC" | command grep -qx "| CS | 282cbfa6b | $SH_CS | 23,759,368 |" \
    && echo "$DOC" | tr '\n' ' ' | tr -s ' ' | command grep -q 'The order (flash Full, CF, flash +Spatial, CS, CS, flash Full, CF, flash back) runs whole on ONE board' \
    || { log "STOP: Amendment 3 $A3 lacks the payload table or this order; no booking"; exit 1; }
  for a in CF CS; do eval "sh=\$SH_$a"; I=$K/$a-SC/fw_payload.bin
    [ "$(sha256sum $I | cut -d' ' -f1)" = $sh ] && [ "$(stat -c %s $I)" = $SZ ] && command grep -qx "$sh  fw_payload.bin" $K/$a-SC/SHA256SUMS \
      && [ "$(python3 -I $DT $I)" = $DTB16 ] \
      || { log "STOP: $a payload sha256, size, SHA256SUMS line or DTB is not Amendment 3's; no booking"; exit 1; }; done
  git -C $R cat-file -e $KS^{commit} 2>/dev/null && git -C $R merge-base --is-ancestor $KS origin/compiler/stage2-trap-spec \
    || { log "STOP: the kit tools $KS are not on origin/compiler/stage2-trap-spec; no booking"; exit 1; }
  for f in suite-twin-read.py:b48aa7823ab842b4; do n=${f%:*} h=${f#*:}
    [ "$(sha256sum $SK/$n | cut -c1-16)" = $h ] && [ "$(git -C $R show $KS:$KI/$n | sha256sum | cut -c1-16)" = $h ] \
      || { log "STOP: $SK/$n is not $KS's ($h); no booking"; exit 1; }; done
  [ "$(sha256sum $SK/steps.tsv | cut -c1-16)" = 4e2cbeae51fb1d86 ] && cmp -s $SK/steps.tsv $K/kit/steps.tsv || { log "STOP: steps.tsv is not the kit's; no booking"; exit 1; }
  [ "$(sha256sum $G | cut -c1-16)" = $GS ] || { log "STOP: grade-suite3.py is not $GS; no booking"; exit 1; }
  sb=$(seal $TAG0) && sf=$(seal $TAGF) && ss=$(seal $TAGS) || { log "STOP: a seal does not resolve; no booking"; exit 1; }
  PW=$H/wt-preflight-dev; PF=$PW/capstone/tests/preflight-board-run.sh
  [ "$(git -C $PW rev-parse --short=12 HEAD)" = 18a42a151b49 ] && [ -z "$(git -C $PW status --porcelain -- capstone/tests)" ] || { log "STOP: preflight worktree not clean at 18a42a151b49; no booking"; exit 1; }
  log "gates PASS: Amendment 3 $A3 (su1c payload table and the one-board order) on $BR; CF ${SH_CF:0:16} and CS ${SH_CS:0:16} ($SZ B) on disk, in their SHA256SUMS, DTB $DTB16; Amendment 2 $A2; reader b48aa7823ab842b4 = $KS's; ctrgate2 23f414eea97a0aac = dev $KS2's; steps.tsv 4e2cbeae51fb1d86; grade-suite $GS; seals b42c8c644, e4040462f and 282cbfa6b resolve; preflight 18a42a151b49"
  flash $TAGF FLASH-F || fatal "FLASH-F did not read $TAGF back; no boot"
  export CAPSTONE_HDD=$H
  PO=$OB.pf; mkdir -p $PO/overlay $PO/oracles; n=0 NR="" CG="" PROOF_e4040462f="" PROOF_282cbfa6b=""
  for ARM in $BOOTS; do
    n=$((n+1)); NN=$(printf %02d $n); IMG=SU-$ARM
    if [ $n = 2 ]; then flash $TAGS FLASH-CS || fatal "FLASH-CS did not read $TAGS back"; fi
    if [ $n = 4 ]; then flash $TAGF FLASH-F2 || fatal "FLASH-F2 did not read $TAGF back"; fi
    case $ARM in CF) TAG=$TAGF;; CS) TAG=$TAGS;; esac
    [ $CUR = $TAG ] || fatal "$NN $IMG: the resident is $CUR, not $TAG"
    eval "SH=\$SH_$ARM"; I=$K/$ARM-SC/fw_payload.bin
    [ "$(sha256sum $I | cut -d' ' -f1)" = $SH ] && [ "$(stat -c %s $I)" = $SZ ] || fatal "$NN $IMG: payload sha256 or size changed since the gates"
    s=$(seal $CUR); BIT=${s% *}; export LX_SEAL=$BIT LX_SEAL_SHA=${s#* }
    eval "pr=\$PROOF_$TAG"; isproof=""; [ -z "$pr" ] && isproof=1
    tries=0; O=$OB-$NN-$IMG; DL=$NN
    while :; do
      tries=$((tries+1))
      [ -n "${DRY:-}" ] && { export DRY_LOG=${DRY_LOG_DIR:?}/$DL.log; [ -s $DRY_LOG ] || fatal "DRY: no $DRY_LOG"; }
      if [ -n "$isproof" ]; then c10="first boot of this size on $TAG, the size proof"; else c10="this size ran on $TAG as $pr, the size proof"; fi
      ( cd $PW && CAPSTONE_LLVM_READELF=$R/llvm/cmake-build-debug/bin/llvm-readelf PREFLIGHT_DTS_NODES=65536 \
          FPGA_FW=$I FPGA_BITSTREAM=$BIT PREFLIGHT_OVERLAY=$PO/overlay PREFLIGHT_ORACLES=$PO/oracles bash $PF ) > $O.preflight.txt 2>&1; prc=$?
      other=$(command grep 'BLOCK' $O.preflight.txt | command grep -v 'exceeds the 20 MB working budget' | command grep -v '^preflight: BLOCKED$')
      blk=$(command grep -c ' BLOCK ' $O.preflight.txt)
      if [ $prc = 0 ]; then pl="exit 0 GO at $(date -u +%T)Z"
      elif [ $prc = 1 ] && [ -z "$other" ] && [ $blk -ge 1 ]; then pl="exit 1 BLOCKED at $(date -u +%T)Z by C10's 20 MB working budget only: C10 BLOCK at $SZ B (23.76 MB), proceeded by the PREREG's C10 (the size rule only); $c10"
      else fatal "$NN $IMG: preflight exit $prc with a BLOCK the PREREG does not cover: $(echo "$other" | head -3 | cut -c1-160 | tr '\n' ';')"; fi
      log "$NN $IMG: PREFLIGHT $pl"
      idle || fatal "$NN $IMG: board $BRD still busy after the idle wait; not booked"
      PF_OUT=$O.preflight.txt PF_LINE="$pl" bash $X/run-one-i-rt.sh $O $I $SH $(( BND / 60 + 20 )) $BND $G "b5b2-suites $IMG (runtime)" $BRD
      log "$NN $IMG: $(command grep -h 'RUN END\|READBACK after\|GRADE\|STOP' $O/chain.log 2>/dev/null | cut -c21-200 | tr '\n' ' ')"
      log "$NN $IMG: grade: $(command grep -h 'Run /init\|rc=\|B5B2-SUITE\|^ERROR' $O.grade.txt 2>/dev/null | command grep -v '^  ' | cut -c1-100 | tr '\n' ' ')"
      command grep -h '^  ctrgate2.py: ' $O.grade.txt 2>/dev/null | while IFS= read -r cl; do log "$NN $IMG: ctrgate2: ${cl#  ctrgate2.py: }"; done
      command grep -Eq '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log 2>/dev/null && fatal "$NN $IMG: a pre-run STOP ($(command grep -Eh '^LX [0-9-]+ [0-9:]+ STOP:' $O/chain.log | head -1 | cut -c24-140))"
      void=""; command grep -q 'FAILED START AGAIN\|the RERUN could not start' $O.rt.log 2>/dev/null && void="the start failed twice"
      [ -z "$void" ] && [ ! -s $O/uart.txt ] && void="no uart"
      [ -z "$void" ] && [ -n "$isproof" ] && ! command grep -q 'Run /init present' $O.grade.txt 2>/dev/null && void="the size proof did not reach /init"
      [ -z "$void" ] && ! command grep -aqF 'riscv-timer: Timer interrupt in S-mode is available via sstc extension' $O/uart.txt \
        && fatal "$NN $IMG: the console does not show timer (c) (no riscv-timer sstc line); nothing more runs (REPORT)"
      if [ -z "$void" ]; then
        command grep -q "READBACK after = $BIT.bit rc=[03]" $O/chain.log || fatal "$NN $IMG: the readback after the run does not name $TAG"
        [ -n "$isproof" ] && { eval "PROOF_$TAG=\"$(basename $O) (uart $(sha256sum $O/uart.txt | cut -c1-16))\""; log "$NN $IMG: SIZE PROOF on $TAG: $SZ B loaded and reached /init"; }
      fi
      rdl=$(command grep -h 'RUN END' $O/chain.log 2>/dev/null | tail -1)
      if [ -z "$void" ] && ! { echo "$rdl" | command grep -q 'RUN END rc=0 .*TRAPTEST: done seen' && command grep -q 'B5B2-SUITE done=yes reader=PASS' $O.grade.txt 2>/dev/null; }; then
        nr="RUN END '$(echo "$rdl" | cut -c24-110)', grade '$(command grep -h 'B5B2-SUITE' $O.grade.txt 2>/dev/null | tail -1)', last $(command grep -a -o 'TRAPTEST: [a-z]* [^ ]*' $O/uart.txt 2>/dev/null | tail -1)"
        if [ $n = 1 ]; then void="NO READING ($nr)"
        else log "$NN $IMG: NO READING: $nr (not re-run)"; NR="$NR $NN-$IMG"; break; fi
      fi
      if [ -z "$void" ]; then
        log "$NN $IMG: READ: RUN END rc=0, TRAPTEST: done seen, grade done=yes reader=PASS"
        if ! command grep -q 'B5B2-SUITE .*ctrgate=PASS' $O.grade.txt; then
          log "$NN $IMG: CTRGATE FAIL: $(command grep -h 'ctrgate2.py: .*FAIL' $O.grade.txt | head -3 | cut -c1-160 | tr '\n' ';')"; CG="$CG $NN-$IMG"
          [ $n = 1 ] && fatal "$NN $IMG: CTRGATE FAIL on CF (Amendment 2: a CF FAIL stops the session); nothing more runs (REPORT)"
        fi
        break; fi
      if [ $tries -ge 2 ] || command grep -q 'FAILED START' $O.rt.log 2>/dev/null; then
        fatal "$NN $IMG: VOID ($void) after its one re-run; both kept; nothing more runs"; fi
      log "$NN $IMG: VOID ($void): re-run once, as $(basename $O)r"; O=${O}r DL=${NN}r; [ -n "${DRY:-}" ] && [ ! -s ${DRY_LOG_DIR}/$DL.log ] && DL=$NN
    done
  done
  nb=$(echo $BOOTS | wc -w); nn=$(echo $NR | wc -w); ng=$(echo $CG | wc -w)
  log "the boots: $((nb - nn)) of $nb READ${NR:+; NO READING:$NR}${CG:+; CTRGATE FAIL:$CG}"
  flash $TAG0 FLASH-BACK || fatal "FLASH-BACK did not read $TAG0 back"
  [ $CUR = $TAG0 ] || fatal "the session ended with $CUR resident"
  [ -z "$NR$CG" ] || { log "STOP: SUITES SESSION END: board $BRD, $((nb - nn)) of $nb boots READ, $((nb - nn - ng)) with ctrgate PASS${NR:+; NO READING:$NR}${CG:+; CTRGATE FAIL:$CG}; $TAG0 resident"; exit 3; }
  log "SUITES SESSION END: board $BRD, all $nb boots READ with ctrgate PASS, $TAG0 resident"
}
main "$@"; exit
