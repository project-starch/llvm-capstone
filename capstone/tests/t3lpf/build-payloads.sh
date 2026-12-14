#!/bin/bash
# build-payloads.sh G... (nested lane, 2026-12-14): Table 3's LPFA payloads, made as lpfkit-sc made CF-SC-LPF-gtr and the
# port images (trapk/fpga-final/make-payload.sh, FW_FAST_RDTIME=y, DTB=trapk/fpga-final/caplifive-b5b2-sstc.dtb), one per
# overlay t3lpf/ovl-<g>, named CF-SC-LPF-t3<g>.
main() {
  local H=<hdd>/capstone X=<hdd>/capstone/nested/t3lpf g
  for g in "$@"; do
    [ -e $X/CF-SC-LPF-t3$g ] && { echo "CF-SC-LPF-t3$g exists"; continue; }
    DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/fpga-final/make-payload.sh $X/ovl-$g $X/CF-SC-LPF-t3$g > $X/CF-SC-LPF-t3$g.make.log 2>&1
    echo "CF-SC-LPF-t3$g rc=$? $(tail -1 $X/CF-SC-LPF-t3$g.make.log)"
  done
  echo T3LPF-PAYLOADS-DONE
}
main "$@" >> <hdd>/capstone/nested/t3lpf/build-payloads.out 2>&1; exit
