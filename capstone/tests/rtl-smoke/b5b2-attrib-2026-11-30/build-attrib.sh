#!/usr/bin/env bash
# build-attrib.sh: the attribution kit's images (runtime lane, 2026-11-30). For each group g of the Plain campaign:
#  A3-<g>: the campaign's CF build (trapk/fpga-final make-payload.sh, keep-tags on, FW_FAST_RDTIME) of the Plain
#          campaign's overlay plaincamp/ovl/<g>: the final Full kernel running the Plain-matched natives.
#  A2-<g>: the Plain campaign's own Plain Image (plaincamp/img/PLM-<g>/Image, its initramfs built in, unchanged)
#          inside the Full arm's firmware (sbi-keep keep-tags on, FW_FAST_RDTIME), DTB caplifive-plain.dtb.
main() {
set -euo pipefail
H=${CAPSTONE_HDD:?}; O=$H/attrib/img; PL=$H/trapk/plain
for g in g3 g2i g4mk g1b; do
  FW_EXTRA="FW_FAST_RDTIME=y" bash $H/trapk/fpga-final/make-payload.sh $H/plaincamp/ovl/$g $O/A3-$g > $O/A3-$g.make.log 2>&1
  echo "A3-$g rc=$? $(tail -1 $O/A3-$g.make.log)"
  o=$O/A2-$g; mkdir -p $o; cp $H/plaincamp/img/PLM-$g/Image $o/Image
  make -s -C $H/sbi-keep -j6 PLATFORM=fpga/ariane CROSS_COMPILE=riscv64-unknown-elf- FW_CAPSTONE_KEEP_TAGS=y \
    FW_FAST_RDTIME=y FW_PAYLOAD_PATH=$o/Image FW_FDT_PATH=$PL/caplifive-plain.dtb O=$o/fw > $o/fw-build.log 2>&1
  cp $o/fw/platform/fpga/ariane/firmware/fw_payload.bin $o/fw_payload.bin
  fast=$(riscv64-unknown-elf-objdump -d $o/fw/platform/fpga/ariane/firmware/fw_payload.elf | grep -c fw_fast_mtime_addr || true)
  (cd $o && sha256sum fw_payload.bin Image > SHA256SUMS)
  echo "A2-$g fw_payload.bin $(cut -c1-64 $o/SHA256SUMS | head -1) bytes $(stat -c %s $o/fw_payload.bin) fast-path-refs=$fast"
done
echo END
}
main "$@"; exit
