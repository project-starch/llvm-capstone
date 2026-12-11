#!/bin/bash
# build-payloads2.sh (nested lane, 2026-12-11): the single-stage gcc images CF-SC-LPF-gtrfix and CF-SC-LPF-gtrpool,
# made exactly as lpfkit-sc's build-agp.sh made CF-SC-LPF-gtr (trapk/fpga-final/make-payload.sh, FW_FAST_RDTIME=y,
# DTB=trapk/fpga-final/caplifive-b5b2-sstc.dtb).
main() {
  local H=<hdd>/capstone X=<hdd>/capstone/nested/lpfports
  for g in gtrfix gtrpool; do
    [ -e $X/CF-SC-LPF-$g ] && { echo "CF-SC-LPF-$g exists"; continue; }
    DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/fpga-final/make-payload.sh $X/ovl-$g $X/CF-SC-LPF-$g > $X/CF-SC-LPF-$g.make.log 2>&1
    echo "CF-SC-LPF-$g rc=$? $(tail -1 $X/CF-SC-LPF-$g.make.log)"
  done
  echo PAYLOADS2-DONE
}
main "$@" > <hdd>/capstone/nested/lpfports/build-payloads2.out 2>&1; exit
