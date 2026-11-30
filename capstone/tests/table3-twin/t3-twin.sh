#!/bin/bash
# t3-twin.sh NAME OVL (nested lane, 2026-11-30): a Table 3 overlay (make-t3.py) on the trap-route twin with the
# tick-log kernel (tickfinal, the fpga-final copy plus ticklog v3) under -icount shift=7, so instret and cycle count
# virtual time in a fixed unit (2^7 per instruction; the reader divides by it), the runtime lane's twin firmware with
# the M-path counters (ticklog/fw-twin, used read-only) and the opcount plugin (renew/opcount.so: image-region
# instructions, the key-match's reference). qemu-crv, BOOT_MEM=962M, sublet.dom_wide_grants=1, the overlay as -initrd
# over the kernel's built-in initramfs, as the runtime lane's twin-dry.py boots its kit. Ends with a TWIN-DONE line.
main() {
  set -euo pipefail
  local N=${1:?name} O=${2:?overlay} T=<hdd>/capstone/nested/b5b2/t3 W=<hdd>/capstone/trapk B=<hdd>/capstone/nested/b5b2
  local D=$T/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64 K=$B/tickfinal/linux-6.1/arch/riscv/boot/Image
  local FW=<hdd>/capstone/ticklog/fw-twin/platform/generic/firmware/fw_jump.elf OPC=$B/ports/renew/opcount.so
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D; cp -a $O $D/ovl
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a <hdd>/capstone/nested/rectrace-dc/boot-plugin-ic.py $D/boot.py
  sha256sum $Q $K $FW $OPC $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N"; return 0; fi
  BOOT_ICOUNT=shift=7 BOOT_PLUGIN="$OPC,out=$D/opcount.txt" BOOT_MEM=962M BOOT_SILENCE_S=21600 \
    CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock TRAPTEST_APPEND=sublet.dom_wide_grants=1 \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q $FW $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
