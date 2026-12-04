#!/usr/bin/env bash
# CF images on the 0022 kernel (trapk/kfast-final = fpga-final + 0022-riscv-sublet-fast-paths.patch), the campaign overlays unchanged.
main() {
for g in g4mk x264b g1b; do
  out=${CAPSTONE_HDD}/kfast-img/CFK-$g; mkdir -p $out
  FW_EXTRA="FW_FAST_RDTIME=y" bash ${CAPSTONE_HDD}/trapk/kfast-final/make-payload.sh ${CAPSTONE_HDD}/trapk/fpga/spec/SP-B5TL1-$g/ovl $out/out > $out/make.log 2>&1
  echo "CFK $g rc=$? $(tail -1 $out/make.log)"
done
echo BUILD-KFAST-END
}
main "$@"; exit
