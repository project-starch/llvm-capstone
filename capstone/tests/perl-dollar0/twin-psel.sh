#!/bin/bash
# twin-psel.sh NAME KERNEL (nested lane, 2026-12-01): twin-env.sh's boot (env1: the same probes, the same B5TLP stage,
# firmware, memory, grants, boot script and grader) with two changes:
#   - the kernel is the argument: trapk/fpga-final's Image (d149f4eb, the control) or runtime's trapk/fpga-psel Image
#     (b0d4ff87, fpga-final plus the pselect6 sigset-pack loader). Both carry the same built-in initramfs (03a582b1,
#     with a B5TL1-502.gcc_r stage);
#   - /init is init-twin-onlyp: init-twin plus one line that skips every stage not named B5TLP-*, so the built-in gcc
#     stage never runs.
# twin-e2 booted rectrace-lb/Image.twin (749fed26), which is not fpga-final; the control boot is this pair's baseline.
main() {
  set -euo pipefail
  local N=${1:?name} KARG=${2:?kernel} X=<hdd>/capstone/nested/b5b2/ports W=<hdd>/capstone/trapk B=<hdd>/capstone/nested/b5b2
  local R=$X/dollar0; local D=$R/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64 K=$KARG
  local SP=<hdd>/capstone/trapk/fpga/spec EXP=B5TLP-500.perlbench_r
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D/ovl/stages $D/ovl/probes
  cp -a $R/init-twin-onlyp $D/ovl/init; cp -a $SP/SP-B5TL1-g3/ovl/smoke.dom $D/ovl/
  cp -a $R/env1/probes.list $R/env1/probe.pl $D/ovl/; cp -a $R/env1/pnat.dom $R/env1/pdom.dom $D/ovl/probes/
  cp -a $R/root/B5TLP/500.perlbench_r $D/ovl/stages/B5TLP-500.perlbench_r
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  for s in $D/ovl/stages/*; do [ -s $s/stage/run.sh ] || { echo "STOP no run.sh in $s"; return 2; }; done
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $W/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a $X/renew/boot-plugin.py $D/boot.py
  sha256sum $Q $K $D/initramfs.cpio.gz $D/boot.py > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $N, expect $EXP"; return 0; fi
  BOOT_PLUGIN="" BOOT_MEM=962M BOOT_SILENCE_S=21600 CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    TRAPTEST_APPEND=sublet.dom_wide_grants=1 \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q \
    <hdd>/capstone/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
  SPEC_STAGE_ROOT=$R/root python3 <hdd>/capstone/b5b2linux/grade-spec-chain-v2.py $D/boot.log $D/grade $EXP > $D/grade.txt 2>&1 || echo "grade rc=$?"
  command grep -a -E 'PROBE|TRAPTEST: stage .* (rc|mem)|sublet: fault|control smoke|BOOT: |@@SPEC-END|test\.out$|makerand\.out$' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
