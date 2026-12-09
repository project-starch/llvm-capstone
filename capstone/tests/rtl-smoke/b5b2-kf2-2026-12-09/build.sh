#!/usr/bin/env bash
# kfast2 build (runtime lane, 2026-12-09): lp64d nb images on the 0022 kernel (syscall fast paths), for the re-test the
# lead approved: perl full test (kcf loader kernel + 0022), x264w, gcc train01 and perl makerand (trapk/kfast-final =
# fpga-final + 0022, nine files). Overlays are lp64dkit's, unchanged.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} U=${CAPSTONE_HDD:?}/kfast2 L=${CAPSTONE_HDD:?}/lp64dkit
  rm -rf $U/CFK-ft; bash $U/make-payload-ft.sh kcf $L/ovl-ft-cf $U/CFK-ft > $U/CFK-ft.make.log 2>&1; echo "CFK-ft rc=$? $(tail -1 $U/CFK-ft.make.log)"
  for g in x264w gtr g4mk; do o=$L/ovl-$g; [ $g = x264w ] && o=$L/ovl-x264w
    FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/kfast-final/make-payload.sh $o $U/CFK-$g > $U/CFK-$g.make.log 2>&1; echo "CFK-$g rc=$? $(tail -1 $U/CFK-$g.make.log)"
  done
  echo KFAST2-BUILD-END
}
main "$@"; exit
