#!/bin/bash
# twin-stack.sh NAME cf|cs PAYLOADDIR VARIANT (nested lane, 2026-12-04; fulltest/twin-ft.sh with the overlay and grader root of stack/ovl-VARIANT and stack/stage-root-VARIANT, twin dirs under stack/): the perl full test's twin replay of one loader-kernel
# board payload, as the campaign's camp-twin.sh replays its CF/CS kits: the payload's own Image (the overlay built in),
# the base rootfs plus the same overlay again as -initrd, fw-y (keep-tags) fw_jump, 962M, no wide grants (the board
# payload carries caplifive-b5b2.dtb), QEMU = qemu-crv for cf and c4/spatial-gates/qemu-on.sh for cs. The global QEMU
# lock is taken by corpus/locked.py. Graded by b5b2linux/grade-spec-chain-v2.py against the overlay's stage-root.
main() {
  set -euo pipefail
  local N=${1:?name} A=${2:?cf|cs} P=${3:?payload dir} F=<hdd>/nested/b5b2/fulltest B=<hdd>/nested/b5b2
  local V=${4:?variant} S=<hdd>/nested/b5b2/stack
  local D=$S/twin-$N Q
  case $A in cf) Q=<hdd>/qemu-crv/build/qemu-system-riscv64;; cs) Q=<hdd>/c4/spatial-gates/qemu-on.sh;; *) return 2;; esac
  local O=$S/ovl-$V
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D
  (cd $P && sha256sum -c --quiet SHA256SUMS) || { echo "STOP payload hashes"; return 2; }
  diff <(cd $O && find . -type f | sort | xargs sha256sum) $P/overlay-files.sha256 > /dev/null || { echo "STOP overlay is not the payload's"; return 2; }
  cat <hdd>/trapk/fpga/base-rootfs.cpio $P/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  cp -a $B/ports/renew/boot-plugin.py $D/boot.py
  sha256sum $Q $P/Image $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  [ $A = cs ] && sha256sum <hdd>/c4/qemu-spatial/build/qemu-system-riscv64 >> $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N ($A) $P/Image"; return 0; fi
  BOOT_PLUGIN="" BOOT_MEM=962M BOOT_SILENCE_S=7200 CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q \
    <hdd>/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $P/Image \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
  SPEC_STAGE_ROOT=$S/stage-root-$V python3 <hdd>/b5b2linux/grade-spec-chain-v2.py $D/boot.log $D/grade B5TL1-500.perlbench_r > $D/grade.txt 2>&1 || echo "grade rc=$?"
  command grep -a -E '@@PSEL|TRAPTEST: stage .* (rc|bound)|sublet: fault|control smoke|BOOT: |@@SPEC-END|TRAPTEST: done' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
