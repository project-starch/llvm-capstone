#!/bin/bash
# build-tick-payloads.sh G... (nested lane, 2026-12-15): Table 3's tick-log payloads on the Optimized footing: tickc/make-payload.sh
# (the tick-log kernel tickc, firmware ticklog/sbi-tick, FW_FAST_RDTIME=y, KEEP=y, DTB = fpga-final's sstc DTB), one per overlay
# t3lpf/ovlt-<g> (ovl-<g> plus the ZZ-TICK-dump stage), named TK-SC-LPF-t3<g>.
main() {
  local H=<hdd>/capstone X=<hdd>/capstone/nested/t3lpf g
  for g in "$@"; do
    [ -e $X/TK-SC-LPF-t3$g ] && { echo "TK-SC-LPF-t3$g exists"; continue; }
    DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $X/tickc/make-payload.sh $X/ovlt-$g $X/TK-SC-LPF-t3$g > $X/TK-SC-LPF-t3$g.make.log 2>&1
    echo "TK-SC-LPF-t3$g rc=$? $(tail -1 $X/TK-SC-LPF-t3$g.make.log)"
  done
  echo TICK-PAYLOADS-DONE
}
main "$@" >> <hdd>/capstone/nested/t3lpf/build-tick-payloads.out 2>&1; exit
