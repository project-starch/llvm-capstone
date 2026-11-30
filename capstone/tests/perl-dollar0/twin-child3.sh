#!/bin/bash
# twin-child3.sh NAME KERNEL (nested lane, 2026-12-01): twin-child.sh with env3: probe2.pl under pnat, and under pdom's
# image in four contexts (init's direct call, a shell parent, a shell parent with the stage's exports, a stage run.sh).
# (twin-child.sh's header follows.) The probes were env2's: probe2.pl under natperl (pnat) and under B5TL1's perl image (pdom). Each child started by system(),
# a backtick, a pipe open and fork leaves a file. The question is whether a domain's child runs and whether its status
# comes back (in env1, pdom's system('/bin/sleep', 3) returned rc 0 after 0.01 s).
main() {
  set -euo pipefail
  local N=${1:?name} K=${2:?kernel} X=<hdd>/capstone/nested/b5b2/ports B=<hdd>/capstone/nested/b5b2
  local R=$X/dollar0; local D=$R/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64
  local SP=<hdd>/capstone/trapk/fpga/spec W=<hdd>/capstone/trapk
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D/ovl/stages $D/ovl/probes
  cp -a $R/init-twin-onlyp $D/ovl/init; cp -a $SP/SP-B5TL1-g3/ovl/smoke.dom $D/ovl/
  cp -a $R/env3/probes.list $R/env3/probe2.pl $D/ovl/; cp -a $R/env3/pnat.dom $R/env3/pdom.dom $R/env3/psh.dom $R/env3/pshe.dom $D/ovl/probes/
  cp -a $R/env3/stage/B5TLP-probe $D/ovl/stages/B5TLP-probe
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a $X/renew/boot-plugin.py $D/boot.py
  sha256sum $Q $K $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N on $K"; return 0; fi
  BOOT_PLUGIN="" BOOT_MEM=962M BOOT_SILENCE_S=1800 CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    TRAPTEST_APPEND=sublet.dom_wide_grants=1 \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q \
    <hdd>/capstone/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
  command grep -a -E 'CHILD|@@PROBE-(BEGIN|END|STAGE)|@@QSTEP|sublet: fault|control smoke|BOOT: |TRAPTEST: (done|stage)' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
