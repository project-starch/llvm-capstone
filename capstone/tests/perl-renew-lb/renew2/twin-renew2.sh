#!/bin/bash
# twin-renew2.sh ARM (nested lane, 2026-12-03): perl-fullren against perl-full on suns.pl and test.pl on the trap-route
# twin, with oneop's opcount plugin (renew/opcount.so) through renew/boot-plugin.py, which passes -plugin and lets QEMU
# exit by init's poweroff so that the plugin writes its file. One perlbench stage per boot.
# ARM = s-<img>[-<k>] | t-<img>[-<k>], img = stock | full | fullren, k a repeat label.
#   s-*  suns.pl (stages-suns/<img>), as renew/twin-renew.sh boots makerand.pl: qemu-crv, Image.twin = 749fed26, fw-y
#        keep-tags fw_jump.elf, sublet.dom_wide_grants=1, 962M, /init = ports/init-twin (3,600 s per stage).
#   t-*  makerand.pl + test.pl (ovl-test/<img>), as fulltest/twin-ft.sh replays the CF loader kernel: qemu-crv, the CF
#        payload's Image (pay-kcf-1, the pselect6 loader, its own overlay built in), the base rootfs plus ovl-test/<img>
#        as -initrd, fw-y, 962M, no wide grants. /stages.order names B5TL1Q only, so the built-in B5TL1 stage never runs.
# Graded by b5b2linux/grade-spec-chain-v2.py against root-{suns,test}-<img>. Ends with a TWIN-DONE line.
main() {
  set -euo pipefail
  local A=${1:?arm} X=<hdd>/nested/b5b2/ports B=<hdd>/nested/b5b2
  local R=$X/renew2 OC=$X/renew/opcount.so BP=$X/renew/boot-plugin.py Q=<hdd>/qemu-crv/build/qemu-system-riscv64
  local FW=<hdd>/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf BASE=<hdd>/trapk/fpga/base-rootfs.cpio
  local W=${A%%-*} I=${A#*-}; I=${I%%-*}
  local D=$R/twin-$A K EXP ROOT APPEND SIL
  case $I in stock|full|fullren) ;; *) echo "STOP image $I"; return 2;; esac
  [ ! -e "$D" ] || { echo "STOP $D exists"; return 2; }
  mkdir -p $D/ovl
  case $W in
    s) K=<hdd>/nested/rectrace-lb/Image.twin; EXP=B5TL1T-500.perlbench_r; ROOT=$R/root-suns-$I
       APPEND=sublet.dom_wide_grants=1; SIL=21600
       [ "$(sha256sum $K | cut -c1-8)" = 749fed26 ] || { echo "STOP Image.twin"; return 2; }
       mkdir -p $D/ovl/stages
       cp -a $X/init-twin $D/ovl/init
       cp -a <hdd>/trapk/fpga/spec/SP-B5TL1-g3/ovl/smoke.dom <hdd>/trapk/fpga/spec/SP-B5TL1-g3/ovl/probes.list $D/ovl/
       cp -a $R/stages-suns/$I/B5TL1T-500.perlbench_r $D/ovl/stages/
       diff <(cd $D/ovl/stages/B5TL1T-500.perlbench_r && find . -type f | xargs sha256sum | LC_ALL=C sort) <(sed 's#  #  ./#' $R/stages-suns/$I/B5TL1T-500.perlbench_r.sha256 | LC_ALL=C sort) > /dev/null \
         || { echo "STOP stage is not the manifest's"; return 2; };;
    t) local P=$B/fulltest/pay-kcf-1; K=$P/Image; EXP=B5TL1Q-500.perlbench_r; ROOT=$R/root-test-$I; APPEND=""; SIL=7200
       (cd $P && sha256sum -c --quiet SHA256SUMS) || { echo "STOP payload hashes"; return 2; }
       cp -a $R/ovl-test/$I/. $D/ovl/
       diff <(cd $D/ovl && find . -type f | xargs sha256sum | LC_ALL=C sort) <(sed 's#  #  ./#' $R/ovl-test/$I.sha256 | LC_ALL=C sort) > /dev/null \
         || { echo "STOP overlay is not the manifest's"; return 2; };;
    *) echo "STOP workload $W"; return 2;;
  esac
  [ -z "$(find $D/ovl -type l)" ] || { echo "STOP symlinks in the overlay"; return 2; }
  [ -x $D/ovl/init ] && [ "$(stat -c %a $D/ovl/init)" = 755 ] || { echo "STOP /init is not executable"; return 2; }
  [ "$(sha256sum $D/ovl/stages/*/stage/bin/native/perlbench_r_base.native | cut -c1-16)" = "$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['renew2']['image_sha256'][:16])" $ROOT/*/500.perlbench_r/plan.json)" ] \
    || { echo "STOP staged image is not the plan's"; return 2; }
  (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
  cat $BASE $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
  (cd $D/ovl && find . -type f | sort | xargs sha256sum) > $D/overlay.sha256
  cp -a $BP $D/boot.py
  sha256sum $Q $K $FW $D/initramfs.cpio.gz $D/boot.py $OC > $D/inputs.sha256
  echo "$(date '+%F %T') asking for the QEMU lock" > $D/lock.log
  if [ -n "${TR_DRY:-}" ]; then echo "DRY: would boot $A ($W, $I), kernel $K, expect $EXP, root $ROOT, append [$APPEND]"; return 0; fi
  BOOT_PLUGIN="$OC,out=$D/opcount.txt" BOOT_MEM=962M BOOT_SILENCE_S=$SIL CAPSTONE_QEMU_DOMAIN_LOCK=$HOME/.capstone-locks/ports-twin.lock \
    TRAPTEST_APPEND=$APPEND \
    python3 $B/corpus/locked.py taskset -c 28-29,60-61 nice -n 10 python3 $D/boot.py $Q $FW $K \
    $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2> $D/lock.err || echo "boot rc=$?"
  echo "$(date '+%F %T') done" >> $D/lock.log
  SPEC_STAGE_ROOT=$ROOT python3 <hdd>/b5b2linux/grade-spec-chain-v2.py $D/boot.log $D/grade $EXP > $D/grade.txt 2>&1 || echo "grade rc=$?"
  [ -s $D/opcount.txt ] && command grep -q '^END$' $D/opcount.txt || echo "NO-OPCOUNT $D/opcount.txt"
  command grep -a -E '@@PSEL|TRAPTEST: stage .* (rc|mem|bound)|sublet: fault|control smoke|BOOT: |@@SPEC-END|TRAPTEST: done' $D/boot.log $D/verdict.txt > $D/lines.txt || true
}
main "$@"; rc=$?; echo "TWIN-DONE $1 rc=$rc"; exit $rc
