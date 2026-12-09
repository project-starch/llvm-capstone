#!/usr/bin/env bash
# vc4kab build (runtime lane, 2026-12-09): timer configuration (c) images for the nb-full vs nb-full-vc4k A/B, each equal to
# its nol3ab (b) image except for the DTB (fpga-final's caplifive-b5b2-sstc.dtb, riscv,isa rv64imafdc_sstc). gtr (c) is
# sstcnb's CF-SC-gtr, built the same way.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} V=${CAPSTONE_HDD:?}/vc4kab D=${CAPSTONE_HDD:?}/trapk/fpga-final/caplifive-b5b2-sstc.dtb
  rm -rf $V/CF-SC-mcf; DTB=$D FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/fpga-final/make-payload.sh $H/nol3ab/ovl-mcf $V/CF-SC-mcf > $V/CF-SC-mcf.make.log 2>&1; echo "CF-SC-mcf rc=$? $(tail -1 $V/CF-SC-mcf.make.log)"
  rm -rf $V/CF-SC-ft; DTB=$D bash $V/make-payload-ft.sh kcf $H/c4/agpft/ovl1/cf $V/CF-SC-ft > $V/CF-SC-ft.make.log 2>&1; echo "CF-SC-ft rc=$? $(tail -1 $V/CF-SC-ft.make.log)"
  echo VC4KAB-BUILD-END
}
main "$@"; exit
