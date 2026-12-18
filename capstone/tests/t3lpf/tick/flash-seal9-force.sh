#!/bin/bash
# flash-seal9-force.sh (nested lane, 2026-12-19): b5b2linux/flash-seal9.sh copied with one change: it flashes even when the
# resident name already matches (board 1 after a FLASH-BACK that hung in loading). Its header follows.
# flash-seal9.sh: flash-seal8.sh plus ONE extra seal given by the environment, for the next-bitstream campaign (runtime/b5b2-linux
# b5b2-nb-campaign-2026-12-04, its seal Amendment 2): FS_XTAG (9 hex), FS_XVERDICT (the verdict file), FS_XSUFFIX (the .bit name's
# suffix, ending _FS_XTAG), FS_XKEY (SEALED|SEAL, the verdict's first word), FS_XFB (its fallback, one of the known tags). The extra
# seal resolves exactly as the known ones (verdict line, local .bit sha256 equal to it). Without FS_XTAG it is flash-seal8.sh.
# flash-seal8.sh's header follows.
# flash-seal8.sh: flash-seal7.sh plus the gap batch's two seals (llvm-capstone land/rtl-gap-batch; runtime/b5b2-linux b5b2-gapbatch
# c265cffcaf4a and its Amendment 1): Full 8cce17865 (<hdd>/synth/gbf-8cce17865-full-out/SEAL.txt, fallback b42c8c644) and +Spatial 56a2b305f (<hdd>/synth/gbs-56a2b305f-full-out/SEAL.txt, fallback
# 14f2ef81a). Its header follows.
# flash-seal7.sh: flash-seal6.sh plus the rtl lane's Full crevoke-sstc EXPERIMENT seal (tag eb0eed044, synth/cxs-eb0eed044-full-out/SEAL.txt,
# 'SEAL <name>.bit sha256 <64 hex>' like c2733742c's; runs only where a pre-registration names it: the rtl lane's 5 Dec bare session),
# fallback b42c8c644. Its header follows.
# flash-seal6.sh: flash-seal5.sh plus the rtl lane's Plain Sstc EXPERIMENT seal (tag c2733742c, synth/pls-c2733742c-full-out/SEAL.txt,
# whose first line reads 'SEAL <name>.bit sha256 <64 hex> ...' rather than 'SEALED'; it runs only where a pre-registration names it:
# runtime/b5b2-linux f394ce194340), fallback rvbase 8db8f9cda. Its header follows.
# flash-seal5.sh: flash-seal4.sh plus the Plain arm's rvbase seal (tag 8db8f9cda, synth/rvbm-8db8f9cda-full-out/SEAL.txt, a manual
# seal: its tree has no artifact collector, so finish.verdict reads COLLECT-FAILED; SEAL.txt's first line has the verdict's form),
# fallback b42c8c644; and a generic booking label. Its header follows.
# flash-seal4.sh: flash-seal3.sh plus the stage-2 seal N (tag 796af23d9, synth/b5b2crvcf-796af23d9-full-out/finish.verdict; its
# fallback b42c8c644). Its header follows.
# flash-seal3.sh: flash-seal2.sh with flash-bitstream.py (and so fpga_console) from wt-b5b2drv2 at ceae409cfe8b. Its header follows.
# flash-seal2.sh: flash-seal.sh plus the console's power state (pw-state.py, read-only) logged after the booking and before the
# readback and flash (the runtime lane's condition after board 1's step-05 power-on timeout). Its header follows.
# flash-seal.sh OUT BOARD TAG : put a sealed bitstream on BOARD (TAG b42c8c644 or 14f2ef81a), for the b5b2-campaign's Phase A
# reflashes (runtime/b5b2-linux fec8d4357796, board 1, 2026-11-26). The flash half of c4bkit/run-wfkit.sh, with no loads:
#  - the seal is resolved from its synthesis finish.verdict (SEALED <name>.bit sha256 <64 hex>) and the local .bit's sha256
#    must equal it; the OTHER seal (the fallback) is resolved and checked the same way, and must be present locally;
#  - board idle (busy-wait <= 1,800 s), a holder, a booking (30 min); the resident name read back:
#    already TAG -> no flash; otherwise flash-bitstream.py (its own sha256 check, upload if not registered, power cycle, readback
#    on the same session), then nv-readback.py must name TAG;
#  - unbook. The last chain.log line before END is "RESULT TAG RESIDENT ..." or "RESULT FAILED ...". Exit 0 only when TAG
#    is read back resident. The registered names on the console are not changed beyond flash-bitstream.py's upload.
# DRY=1 stubs only the board calls (busy, book, readbacks, flash, unbook); DRY_NVRB0 (rc of the first readback, default 1) and
# DRY_FLASH / DRY_NVRB1 (rc of the flash and of the readback after it, default 0) exercise the branches.
seal() {   # seal TAG -> "NAME SHA" from its finish.verdict
  case $1 in
    b42c8c644) F=<hdd>/synth/b5b2r77f-b42c8c644-full-out/finish.verdict; P='-wap-flu-r80-r77_b42c8c644';;
    14f2ef81a) F=<hdd>/synth/b5b2spf-14f2ef81a-full-out/finish.verdict; P='-wap-flu-r80-r77-spatial_14f2ef81a';;
    796af23d9) F=<hdd>/synth/b5b2crvcf-796af23d9-full-out/finish.verdict; P='-wap-flu-r80-r77-crvc_796af23d9';;
    8db8f9cda) F=<hdd>/synth/rvbm-8db8f9cda-full-out/SEAL.txt; P='-dtlb64_8db8f9cda';;
    c2733742c) F=<hdd>/synth/pls-c2733742c-full-out/SEAL.txt; P='-dtlb64-sstc_c2733742c';;
    eb0eed044) F=<hdd>/synth/cxs-eb0eed044-full-out/SEAL.txt; P='-r80-r77-crevx-sstc_eb0eed044';;
    8cce17865) F=<hdd>/synth/gbf-8cce17865-full-out/SEAL.txt; P='-wap-flu-r80-r77-gap_8cce17865';;
    56a2b305f) F=<hdd>/synth/gbs-56a2b305f-full-out/SEAL.txt; P='-wap-flu-r80-r77-spatial-gap_56a2b305f';;
    *) [ -n "${FS_XTAG:-}" ] && [ "$1" = "$FS_XTAG" ] || return 1; F=${FS_XVERDICT:?}; P=${FS_XSUFFIX:?};;
  esac
  v=$(head -c 600 $F 2>/dev/null)
  K='^SEALED\ '; case $1 in c2733742c|eb0eed044|8cce17865|56a2b305f) K='^SEAL\ ';; esac
  [ -n "${FS_XTAG:-}" ] && [ "$1" = "$FS_XTAG" ] && { [[ ${FS_XKEY:?} =~ ^SEAL(ED)?$ ]] || return 1; K="^$FS_XKEY\\ "; [[ $P == *_$FS_XTAG ]] || return 1; }
  [[ $v =~ $K(caplifive_[A-Za-z0-9_-]*$P)\.bit\ sha256\ ([0-9a-f]{64}) ]] || return 1
  [ "$(sha256sum <hdd>/capstone/bitstreams/${BASH_REMATCH[1]}.bit 2>/dev/null | cut -d' ' -f1)" = ${BASH_REMATCH[2]} ] || return 1
  echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"
}
main() {
  set -u; OUT=${1:?OUT} BRD=${2:?BOARD} TAG=${3:?TAG}; [ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
  [[ $BRD =~ ^[123]$ ]] || { echo "board 1-3"; exit 1; }
  mkdir -p $OUT; L=$OUT/chain.log; H=<hdd>/capstone
  log() { echo "FS $(date -u '+%F %T') $*" >> $L; }
  b() { if [ -n "${DRY:-}" ]; then log "DRY: $*"; return ${DRY_RC:-0}; else "$@"; fi; }
  case $TAG in b42c8c644) FB=14f2ef81a;; 14f2ef81a) FB=b42c8c644;; 796af23d9) FB=b42c8c644;; 8db8f9cda) FB=b42c8c644;; c2733742c) FB=8db8f9cda;; eb0eed044) FB=b42c8c644;; 8cce17865) FB=b42c8c644;; 56a2b305f) FB=14f2ef81a;; ${FS_XTAG:-_none_}) FB=${FS_XFB:?};; *) log "STOP: unknown seal tag $TAG"; exit 2;; esac
  BUSY="python3 /tmp/capstone/wt-b2/capstone/tests/rtl-smoke/board-busy.py $BRD"; BOOK="python3 /tmp/capstone/lab-hub/lab-book.py"
  NVRB=$H/wt-spec/capstone/ports/spec-cpu2017/results/2026-10-28-board-test/b4/nv-readback.py BS=$H/bitstreams
  FLASH=$H/wt-b5b2drv2/capstone/tests/rtl-smoke/drivers/flash-bitstream.py
  [ "$(git -C $H/wt-b5b2drv2 rev-parse --short=12 HEAD)" = ceae409cfe8b ] || { log "STOP: flash driver tree wt-b5b2drv2 not at ceae409cfe8b; no flash"; exit 2; }
  case $BRD in 1) UF=$HOME/.claude-kisp/secrets/fpga-console-url;; *) UF=$HOME/.claude-kisp/secrets/fpga-console-url-board$BRD;; esac
  BID="" HSTOP=$OUT/holder.stop OK=""
  fin() { [ -n "$BID" ] && { b $BOOK unbook "$BID" >> $L 2>&1 < /dev/null; log "UNBOOKED $BID"; }; touch $HSTOP
    [ -n "$OK" ] || log "RESULT FAILED: $TAG not read back resident on board $BRD"; log END; }
  trap fin EXIT
  log "START dry=${DRY:-0} board $BRD seal $TAG"
  s=$(seal $TAG) || { log "STOP: $TAG: verdict not SEALED, or the local .bit's sha256 is not the verdict's; no flash"; exit 2; }
  BIT=${s% *} BSHA=${s#* }
  f=$(seal $FB) || { log "STOP: the fallback $FB is not resolvable (verdict or local sha256); no flash"; exit 2; }
  log "seal $TAG sha ${BSHA:0:16} (local sha256 equal to the verdict's); fallback $FB sha ${f#* } (local, equal to its verdict's)"
  [ -s "$UF" ] && [ -f "$NVRB" ] && [ -f "$FLASH" ] || { log "STOP: url file, readback or flash tool missing"; exit 2; }
  t=0; until b $BUSY > /dev/null 2>&1; do [ $t -ge 1800 ] && { log "STOP: board $BRD busy (waited $t s)"; exit 1; }; sleep 5; t=$((t+5)); done
  HB=$BRD; [ -n "${DRY:-}" ] && HB=${DRY_HOLD_BOARD:-9}   # a dry run never marks a real board busy
  FPGA_BOARD=$HB setsid python3 $H/csmintkit/run_sup_bare-hold.py $HSTOP 3600 < /dev/null > /dev/null 2>&1 &
  sleep 1; log "holder started FPGA_BOARD=$HB"
  if [ -n "${DRY:-}" ]; then out=dry-0; rc=0; log "DRY: book"; else out=$($BOOK book $BRD 30 "reflash to $TAG (${FLASH_LABEL:-b5b2-campaign}, board lane, runtime grant)" 2>&1 < /dev/null); rc=$?; fi
  [ $rc = 0 ] || { log "STOP: booking rc=$rc $(echo "$out" | tail -1)"; exit 1; }; BID=$(echo "$out" | tail -1); log "BOOKED $BID"
  export CAPSTONE_FPGA_URL_FILE=$UF FPGA_BOARD=$BRD
  if [ -z "${DRY:-}" ]; then log "power state before the flash: $(python3 $H/b5b2linux/pw-state.py 2>&1 | tail -1 | cut -c1-120)"; else log "DRY: pw-state"; fi   # runtime's condition
  if [ -z "${DRY:-}" ]; then python3 $NVRB "$BIT.bit" "$BSHA" >> $L 2>&1; r=$?; else log "DRY: nv-readback"; r=${DRY_NVRB0:-1}; fi
  case $r in
    *) log "FLASH BEGIN $BIT.bit (resident readback rc=$r; forced: flash-seal9-force.sh flashes even when the name matches)"
       if [ -z "${DRY:-}" ]; then python3 $FLASH "$BIT.bit" "$BS/$BIT.bit" "$BSHA" >> $L 2>&1; r=$?; else log "DRY: flash $BIT"; r=${DRY_FLASH:-0}; fi
       log "FLASH END $BIT.bit rc=$r"; [ $r = 0 ] || { log "STOP: flash rc=$r"; exit 1; }
       if [ -z "${DRY:-}" ]; then python3 $NVRB "$BIT.bit" "$BSHA" >> $L 2>&1; r=$?; else log "DRY: nv-readback"; r=${DRY_NVRB1:-0}; fi
       case $r in 0|3) log "READBACK after flash = $BIT.bit rc=$r";; *) log "STOP: readback after flash rc=$r"; exit 1;; esac;;
  esac
  OK=1; log "RESULT $TAG RESIDENT on board $BRD ($BIT.bit read back); fallback $FB registered locally, sha checked"
}
main "$@"; exit
