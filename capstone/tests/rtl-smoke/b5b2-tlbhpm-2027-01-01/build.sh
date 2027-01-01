#!/usr/bin/env bash
# tlbhpm build (runtime lane, 2027-01-01): HPM copies of the Optimized (Dec 11) SPEC test images under timer (c). Full = lpfkit-sc's
# LPF overlays, Plain = the PLM-SC overlays. Each source overlay is checked file by file against its campaign image's
# overlay-files.sha256; then /init is bracketed by nbhpm's patch-init.py and patch-pstat.py, and /hpmread and /pstat are added.
# Event sets: TLB = 1,2,3,4,10,15 (L1I miss, L1D miss, ITLB miss, DTLB miss, mispredict, fetch-empty cycle), both arms, every
# group; TAG = 2,22,24,28,30,31 (L1D miss, issue stall, tag read, tag-phase cycle, table-walk cycle, record access), Full ft only.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} K=${CAPSTONE_HDD:?}/tlbhpm HR=${CAPSTONE_HDD:?}/sstcexp/hpm/ovl-g4mk/hpmread APPLY=${CAPSTONE_HDD:?}/sstcexp/hpm/sbi-hpm-apply.py
  local x m n
  for x in TLB:1,2,3,4,10,15 TAG:2,22,24,28,30,31; do local S=$K/sbi-${x%%:*}
    [ -d $S ] || { git clone -q --no-hardlinks $H/sbi-keep $S && git -C $S checkout -q 25b14da6 && python3 $APPLY $S ${x#*:} || { echo "FW $x FAIL"; return 1; }; }
    for m in F:$H/trapk/fpga-final/make-payload.sh Fft:$H/vc4kab/make-payload-ft.sh P:$H/trapk/plain/make-payload-plain.sh; do
      n=$(grep -c "$H/sbi-keep " ${m#*:}); [ "$n" = 1 ] || { echo "$m: $n sbi-keep refs"; return 1; }
      sed "s#$H/sbi-keep #$S #" ${m#*:} > $K/mp-${x%%:*}-${m%%:*}.sh
    done
  done
  one() {  # one NAME SRC_OVL CAMPAIGN_IMG MAKER DTB [kcf]
    local o=$K/ovl-$1
    (cd $2 && find . -type f | sort | xargs sha256sum) | cmp -s - $3/overlay-files.sha256 || { echo "$1: source overlay is not the campaign image's"; return 1; }
    rm -rf $o $K/$1; cp -a $2 $o; cp $HR $o/hpmread; cp $K/pstat $o/pstat; chmod 755 $o/hpmread $o/pstat
    python3 $K/patch-init.py $o/init > /dev/null && python3 $K/patch-pstat.py $o/init > /dev/null || { echo "$1: init patch failed"; return 1; }
    DTB=$5 FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $4 ${6:-} $o $K/$1 > $K/$1.make.log 2>&1
    echo "$1 rc=$? $(tail -1 $K/$1.make.log)"; }
  local L=$H/lpfkit-sc FD=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb PD=$H/trapk/plain/caplifive-plain-sstc.dtb g
  for g in g4mk g2i gtr g1b; do one TLBF-$g $L/ovl-$g $L/CF-SC-LPF-$g $K/mp-TLB-F.sh $FD || return 1; done
  one TLBF-ft $L/ovl-ft-cf $L/CF-SC-LPF-ft $K/mp-TLB-Fft.sh $FD kcf || return 1
  one TAGF-ft $L/ovl-ft-cf $L/CF-SC-LPF-ft $K/mp-TAG-Fft.sh $FD kcf || return 1
  for g in g4mk g2i g1b; do one TLBP-$g $H/plaincamp/ovl/$g $H/plaincamp/img/PLM-$g $K/mp-TLB-P.sh $PD || return 1; done
  one TLBP-gtr $H/gtr/ovl/PLM $H/gtr/img/PLM $K/mp-TLB-P.sh $PD || return 1
  one TLBP-ft $H/nested/b5b2/fulltest/ovl1/plm $H/plainc/PLM-SC-ft $K/mp-TLB-P.sh $PD || return 1
  echo TLBHPM-BUILD-END
}
main "$@"; exit
