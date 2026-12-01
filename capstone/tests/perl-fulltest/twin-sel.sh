#!/bin/bash
# twin-sel.sh NAME STAGE (nested lane, 2026-12-01): twin-env4.sh with env5: one stage (env5/B5TLP-sel0, the control alone, or
# env5/B5TLP-sel, native test.pl), fpga-final, and selcount.so counting natperl's select entries and pselect6 ecalls.
# (twin-env4.sh's header follows.)
# B5TLP-native (test.pl with native scripts that log their CPU). (twin-child.sh's header follows.) The probes were env2's: probe2.pl under natperl (pnat) and under B5TL1's perl image (pdom). Each child started by system(),
# a backtick, a pipe open and fork leaves a file. The question is whether a domain's child runs and whether its status
# comes back (in env1, pdom's system('/bin/sleep', 3) returned rc 0 after 0.01 s).
main() {
  set -euo pipefail
  local N=${1:?name} STG=${2:?stage} K=<hdd>/capstone/trapk/fpga-final/linux-6.1/arch/riscv/boot/Image X=<hdd>/capstone/nested/b5b2/ports B=<hdd>/capstone/nested/b5b2
  local R=$X/dollar0; local D=$R/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64
  local SP=<hdd>/capstone/trapk/fpga/spec W=<hdd>/capstone/trapk
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D/ovl/stages $D/ovl/probes
  cp -a $R/env5/init-twin-onlyp-ns $D/ovl/init; cp -a $SP/SP-B5TL1-g3/ovl/smoke.dom $D/ovl/
  cp -a $R/env5/probes.list $D/ovl/; cp -a $R/env5/$STG $D/ovl/stages/$STG
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a $X/renew/boot-plugin.py $D/boot.py
  sha256sum $Q $K $D/initramfs.cpio.gz $D/boot.py $R/env5/selcount.so > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N on $K"; return 0; fi
  BOOT_PLUGIN="$R/env5/selcount.so,out=$D/selcount.txt,pc=1d9634:fb010113,pc=1d96e0:00000073,pc=1d9758:00000073,pc=ad758:f3010113" BOOT_MEM=962M BOOT_SILENCE_S=7200 CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    TRAPTEST_APPEND=sublet.dom_wide_grants=1 \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q \
    <hdd>/capstone/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
  command grep -a -E '@@SPEC-END|@@SEL|@@T3|@@QSTEP|sublet: fault|control smoke|BOOT: |TRAPTEST: (done|stage)' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
