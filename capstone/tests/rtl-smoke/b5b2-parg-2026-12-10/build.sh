#!/usr/bin/env bash
# parg build (runtime lane, 2026-12-10): gcc train01 parity pair under timer (c) on nb-full: lp64dkit's ovl-gtr with only
# cpugcc_r_base.native swapped for the parity compiler's LPC (options off) or LPF (-capstone-no-pre-lla + -capstone-cap-addr-
# trunc-free) cpugcc_r.strip.dom (compiler/capstone-parity 4168b5123577), the fpga-final maker, FW_FAST_RDTIME=y, the _sstc DTB.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} G=${CAPSTONE_HDD:?}/parg D=${CAPSTONE_HDD:?}/trapk/fpga-final/caplifive-b5b2-sstc.dtb
  for a in LPC LPF; do rm -rf $G/CF-SC-$a-gtr
    DTB=$D FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/fpga-final/make-payload.sh $G/ovl-$a $G/CF-SC-$a-gtr > $G/CF-SC-$a-gtr.make.log 2>&1
    echo "CF-SC-$a-gtr rc=$? $(tail -1 $G/CF-SC-$a-gtr.make.log)"; done
  echo PARG-BUILD-END
}
main "$@"; exit
