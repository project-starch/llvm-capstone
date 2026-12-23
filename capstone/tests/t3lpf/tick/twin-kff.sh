#!/usr/bin/env bash
# twin-kff.sh (nested lane, 2026-12-24): the twins of CF-SC-LPF-kffA and -kffB (PREREG-board-pl.md Amendment 4), run as
# lpfports/twin.sh ran ftsv's: run-trap-q-long.sh (fw-y, 962M, the overlay's own /init, the payload's Image with its
# embedded initramfs) under the global QEMU lock on the CF auipcgp twin (c4/agpkit/qemu-agp-cf.sh), sstc off as there.
# Graded by grade-spec-chain-v2.py with the image's stages in boot order, then results-ft.py and ft-read-gate.py per
# stage. Changes from twin.sh: the groups (kffA = ftsv's overlay, stock first; kffB = ovl-ftsvB, heads first), the
# images from mk/, and no rm of an existing grade dir (the script refuses one instead).
main() {
  set -uo pipefail
  local H=<hdd>/capstone X=<hdd>/capstone/nested/lpfports T=<hdd>/capstone/trapk B=<hdd>/capstone/b5b2linux
  local M=$X/mk FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf Q=$H/c4/agpkit/qemu-agp-cf.sh
  cd $T || return 1
  for g in "$@"; do
    local st ovl sil=7200 n=nlp-$g
    case $g in
      kffA) st=B5TL1-500.perlbench_r,B5TL1P-500.perlbench_r; ovl=$X/ovl-ftsv;;
      kffB) st=B5TL1P-500.perlbench_r,B5TL1-500.perlbench_r; ovl=$M/ovl-ftsvB;;
      *) echo "kffA or kffB" >&2; return 1;;
    esac
    [ ! -e $M/$n.grade ] || { echo "$M/$n.grade exists" >&2; return 1; }
    echo "NLPTWIN $n begin $(date -u +%FT%TZ) image $(sha256sum $M/CF-SC-LPF-$g/fw_payload.bin | cut -c1-16) Image $(sha256sum $M/CF-SC-LPF-$g/Image | cut -c1-16)"
    flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=$sil QEMU=$Q INIT=$ovl/init KERNEL=$M/CF-SC-LPF-$g/Image \
      bash run-trap-q-long.sh $FW $n > $M/$n.twin.out 2>&1
    local rc=$?
    SPEC_STAGE_ROOT=$X/root-ftsv python3 -I $B/grade-spec-chain-v2.py $T/run-$n/boot.log $M/$n.grade $st > $M/$n.grade.txt 2>&1
    echo "NLPTWIN $n grade rc=$? $(command grep -a -h 'B5B2-SPECCHAIN' $M/$n.grade.txt | tail -1)"
    cp $M/$n.grade.txt $M/$n.grade/grade.txt
    for s in ${st//,/ }; do
      HDD=$H python3 -I $B/ft-kit/results-ft.py $T/run-$n/boot.log $M/$n.grade/$s $s > $M/$n.$s.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $M/$n.$s.results-ft.txt
      python3 -I $B/ft-read-gate.py $M/$n.$s.results-ft.txt > $M/$n.$s.ft-read-gate.txt 2>&1; echo "NLPTWIN $n $s ft-read-gate rc=$? $(tail -1 $M/$n.$s.ft-read-gate.txt)"
    done
    echo "NLPTWIN $n boot.log $(sha256sum $T/run-$n/boot.log | cut -c1-16) rc=$rc end $(date -u +%FT%TZ)"
  done
  echo NLPTWIN-DONE
}
main "$@"; exit
