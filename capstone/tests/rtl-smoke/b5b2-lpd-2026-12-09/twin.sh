#!/usr/bin/env bash
# twin.sh (runtime lane, 2026-12-09): twin replays of the 12 lp64d nb images, each as its nb row's twin replay ran:
# run-trap-q-long.sh (fw-y, 962M, the overlay's own /init, the payload's Image with its embedded initramfs) under the global
# QEMU lock, on the arm's twin: recipe-b natives (g-groups, ft CF) on the auipcgp twins (agpkit/qemu-agp-cf|cs.sh), recipe-a
# natives (ft CS, x264w) on qemu-crv (CF) and spatial-gates/qemu-on.sh (CS). Each is graded by grade-spec-chain-v2.py with
# the nb row's stage root and stage list. PASS on every stage is the gate for the board PREREG.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} U=${CAPSTONE_HDD:?}/lp64dkit T=${CAPSTONE_HDD:?}/trapk X=${CAPSTONE_HDD:?}/b5b2linux
  local FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf
  local QB_CF=$H/c4/agpkit/qemu-agp-cf.sh QB_CS=$H/c4/agpkit/qemu-agp-cs.sh QA_CF=$H/qemu-crv/build/qemu-system-riscv64 QA_CS=$H/c4/spatial-gates/qemu-on.sh
  cd $T || return 1
  for spec in "$@"; do  # P:G  P = CF|CS, G = g4mk|g2i|gtr|g1b|ft|x264w
    local p=${spec%%:*} g=${spec#*:} q ini sil st root=$H/c4/b5b2spec/board-stages
    case $p-$g in CF-ft|CF-g*) q=$QB_CF;; CS-g*) q=$QB_CS;; CS-ft) q=$QA_CS;; CF-x264w) q=$QA_CF;; CS-x264w) q=$QA_CS;; esac
    case $g in
      g4mk) ini=$U/ovl-g4mk/init sil=3600 st=B5TL1-500.perlbench_r root=$X/g4mkroot;;
      g2i) ini=$U/ovl-g2i/init sil=3600 st=B5TL1-538.imagick_r;;
      gtr) ini=$U/ovl-gtr/init sil=7200 st=B5TL1-502.gcc_r root=$H/gtr/stage-root;;
      g1b) ini=$U/ovl-g1b/init sil=7200 st=B5TL1-519.lbm_r,B5TL1-544.nab_r,B5TL1-557.xz_r,B5TL1-505.mcf_r;;
      ft) ini=$U/ovl-ft-$(echo $p | tr A-Z a-z)/init sil=7200 st=B5TL1-500.perlbench_r root=$H/nested/b5b2/fulltest/ovl1/stage-root;;
      x264w) ini=$U/ovl-x264w/init sil=21600 st=B5TL1-525.x264_r;;
    esac
    local n=lpd-$p-$g; echo "LPDTWIN $n begin $(date -u +%FT%TZ)"
    flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=$sil QEMU=$q INIT=$ini KERNEL=$U/$p-LPD-$g/Image \
      bash run-trap-q-long.sh $FW $n > $U/$n.twin.out 2>&1
    local rc=$?
    SPEC_STAGE_ROOT=$root python3 -I $X/grade-spec-chain-v2.py $T/run-$n/boot.log $U/$n.grade $st > $U/$n.grade.txt 2>&1
    echo "LPDTWIN $n rc=$rc end $(date -u +%FT%TZ) $(grep -h 'B5B2-SPECCHAIN' $U/$n.grade.txt | tail -1)"
  done
  echo LPDTWIN-DONE
}
main "$@"; exit
