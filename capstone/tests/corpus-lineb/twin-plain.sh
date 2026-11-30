#!/bin/bash
# twin-plain.sh NAME OVERLAYDIR (nested lane, 2026-12-01): the bug-corpus twin boot of make-corpus-ovl.py overlays, as
# twin-board4 ran (rectrace-lb/Image.twin 749fed26, the keep-tags firmware, sublet.dom_wide_grants=1), with runtime's
# boot script as twin-child.sh uses it (renew/boot-plugin.py, 962 MB, the board's memory). The overlay's own /init
# (trapk/fpga/boot5) runs every stage. Ends with a TWIN-DONE line.
main() {
  set -euo pipefail
  local N=${1:?name} OV=${2:?overlay dir} C=<hdd>/capstone/nested/b5b2/corpus X=<hdd>/capstone/nested/b5b2/ports
  local D=$C/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64 K=<hdd>/capstone/nested/rectrace-lb/Image.twin
  local W=<hdd>/capstone/trapk
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  [ -x "$OV/init" ] && [ "$(stat -c %a "$OV/init")" = 755 ] || { echo "STOP $OV/init is not 0755"; return 2; }
  [ -z "$(find "$OV" -type l)" ] || { echo "STOP symlinks in $OV"; return 2; }
  mkdir -p $D
  (cd "$OV" && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd "$OV" && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a $X/renew/boot-plugin.py $D/boot.py
  sha256sum $Q $K $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N"; return 0; fi
  BOOT_PLUGIN="" BOOT_MEM=962M BOOT_SILENCE_S=3600 CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    TRAPTEST_APPEND=sublet.dom_wide_grants=1 \
    python3 $C/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q \
    <hdd>/capstone/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
