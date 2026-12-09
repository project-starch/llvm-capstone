#!/usr/bin/env bash
# sstchpm build (runtime lane, 2026-12-09): the nbhpm images (same overlays with /hpmread, same makers) with ONLY the DTB
# changed to the _sstc twin (timer configuration (c)); Full's firmware clone counts 1,2,23,29,30,31 (L1I, L1D, R-43
# replays incl. verdict-cache refills, lifetime-table walks, walk cycles, record accesses); S and P reuse nbhpm's clones.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} K=${CAPSTONE_HDD:?}/nbhpm U=${CAPSTONE_HDD:?}/sstchpm
  if [ ! -d $U/sbi-hpmF2 ]; then git clone -q --no-hardlinks $H/sbi-keep $U/sbi-hpmF2 && git -C $U/sbi-hpmF2 checkout -q 25b14da6 && python3 $H/sstcexp/hpm/sbi-hpm-apply.py $U/sbi-hpmF2 1,2,23,29,30,31 || return 1; fi
  sed "s#$K/sbi-hpmF #$U/sbi-hpmF2 #" $K/mp-F.sh > $U/mp-F2.sh; [ "$(grep -c "$U/sbi-hpmF2 " $U/mp-F2.sh)" = 1 ] || { echo "mp-F2 sed failed"; return 1; }
  for g in g4mk g2i gtr g1b; do
    DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $U/mp-F2.sh $K/ovl-F-$g $U/HPMcF-$g > $U/HPMcF-$g.make.log 2>&1; echo "HPMcF-$g rc=$? $(tail -1 $U/HPMcF-$g.make.log)"
    DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $K/mp-S.sh $K/ovl-S-$g $U/HPMcS-$g > $U/HPMcS-$g.make.log 2>&1; echo "HPMcS-$g rc=$? $(tail -1 $U/HPMcS-$g.make.log)"
    DTB=$H/trapk/plain/caplifive-plain-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $K/mp-P.sh $K/ovl-P-$g $U/HPMcP-$g > $U/HPMcP-$g.make.log 2>&1; echo "HPMcP-$g rc=$? $(tail -1 $U/HPMcP-$g.make.log)"
  done
  echo SSTCHPM-BUILD-END
}
main "$@"; exit
