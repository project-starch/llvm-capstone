#!/bin/bash
# tick-twin.sh NAME G SSTC(on|off) (nested lane, 2026-12-15): a tick-log twin of Table 3's LPFA overlay ovlt-<G>, as Line B's
# t3-twin.sh ran its overlays, with three changes: the kernel is the payload's own tickc Image (TK-SC-LPF-t3<G>/Image), QEMU is
# the auipcgp twin (c4/agpkit/qemu-agp-cf.sh, which the LPF images need), and no wide grants (as the t3lpf twins and boards).
# -icount shift=7, the runtime lane's twin firmware with the M-path counters (ticklog/fw-twin, read-only), the opcount plugin
# (KEY-MATCH reference), BOOT_MEM=962M, SSTC passed to the CPU (on: the kernel uses stimecmp; off: the SBI timer, as Line B).
# Under the shared lock protocol (corpus/locked.py: global SHARED, its own domain lock EXCLUSIVE), pinned to $TW_CPUS.
main() {
  set -euo pipefail
  local N=${1:?name} G=${2:?group} SS=${3:?on|off} X=<hdd>/capstone/nested/t3lpf W=<hdd>/capstone/trapk B=<hdd>/capstone/nested/b5b2
  local D=$X/tktwin/$N Q=<hdd>/capstone/c4/agpkit/qemu-agp-cf.sh K=$X/TK-SC-LPF-t3$G/Image O=$X/ovlt-$G
  local FW=<hdd>/capstone/ticklog/fw-twin/platform/generic/firmware/fw_jump.elf OPC=$B/ports/renew/opcount.so
  case $SS in on|off) ;; *) echo "STOP sstc must be on or off"; return 2;; esac
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D; cp -a $O $D/ovl
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga-final/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a <hdd>/capstone/nested/rectrace-dc/boot-plugin-ic.py $D/boot.py
  sha256sum $Q $K $FW $OPC $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N"; return 0; fi
  BOOT_ICOUNT=shift=7 BOOT_PLUGIN="$OPC,out=$D/opcount.txt" BOOT_MEM=962M BOOT_SILENCE_S=21600 \
    CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/tick-twin-$N.lock \
    python3 $B/corpus/locked.py taskset -c ${TW_CPUS:-28-29} nice -n 10 python3 $D/boot.py $Q $FW $K \
    $D/initramfs.cpio.gz $D/boot.log $SS > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
