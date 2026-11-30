#!/bin/bash
# twin-d0.sh NAME (nested lane, 2026-11-30): perlbench test (makerand.pl, then test.pl) on the trap-route twin, as
# renew/twin-renew.sh runs (qemu-crv, Image.twin = 749fed26, the keep-tags fw_jump.elf, sublet.dom_wide_grants=1,
# BOOT_MEM=962M, /init = init-twin, renew/boot-plugin.py, no plugin). One boot, three stages from dollar0/root, each the
# board stage B5TL1/500.perlbench_r with its image replaced:
#   B5TL1-500.perlbench_r  B5TL1's own image f3c8c80d (the control: leaky-magic.t's child is expected to fault)
#   B5TLD-500.perlbench_r  perl-d0 3c0461c8 (B5TL1 + the $0 edit)
#   B5TLF-500.perlbench_r  perl-fulld0 0f82bc8e (the perl-full port + the $0 edit)
# Graded by grade-spec-chain-v2.py with SPEC_STAGE_ROOT=dollar0/root (specdiff of makerand.out and test.out against
# SPEC's reference). Ends with a TWIN-DONE line in every case.
main() {
  set -euo pipefail
  local N=${1:?name} X=<hdd>/capstone/nested/b5b2/ports W=<hdd>/capstone/trapk B=<hdd>/capstone/nested/b5b2
  local R=$X/dollar0; local D=$R/twin-$N Q=<hdd>/capstone/qemu-crv/build/qemu-system-riscv64 K=<hdd>/capstone/nested/rectrace-lb/Image.twin
  local SP=<hdd>/capstone/trapk/fpga/spec EXP=B5TL1-500.perlbench_r,B5TLD-500.perlbench_r,B5TLF-500.perlbench_r
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D/ovl/stages
  cp -a $X/init-twin $D/ovl/init; cp -a $SP/SP-B5TL1-g3/ovl/smoke.dom $SP/SP-B5TL1-g3/ovl/probes.list $D/ovl/
  local a; for a in B5TL1 B5TLD B5TLF; do cp -a $R/root/$a/500.perlbench_r $D/ovl/stages/$a-500.perlbench_r; done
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
  command grep -a -E 'TRAPTEST: stage .* (rc|mem)|sublet: fault|control smoke|BOOT: |@@SPEC-END|test\.out$|makerand\.out$' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
