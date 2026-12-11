#!/usr/bin/env bash
# twin2.sh (nested lane, 2026-12-11): twin.sh for the single-stage gcc images CF-SC-LPF-gtrfix and CF-SC-LPF-gtrpool, as lpfkit/twin.sh ran
# CF-LPF-gtr and CF-LPF-ft: run-trap-q-long.sh (fw-y, 962M, the overlay's own /init, the payload's Image with its
# embedded initramfs) under the global QEMU lock on the CF auipcgp twin (c4/agpkit/qemu-agp-cf.sh), sstc off as there.
# Graded by grade-spec-chain-v2.py with every stage of the image; ftsv also by results-ft.py per stage and ft-read-gate.py.
main() {
  set -uo pipefail
  local H=<hdd>/capstone X=<hdd>/capstone/nested/lpfports T=<hdd>/capstone/trapk B=<hdd>/capstone/b5b2linux
  local FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf Q=$H/c4/agpkit/qemu-agp-cf.sh
  cd $T || return 1
  for g in "$@"; do
    local st sil=7200 n=nlp-$g
    case $g in
      gtrfix|gtrpool) st=B5TL1-502.gcc_r;;
      ftsv) st=B5TL1-500.perlbench_r,B5TL1P-500.perlbench_r;;
    esac
    echo "NLPTWIN $n begin $(date -u +%FT%TZ)"
    flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=$sil QEMU=$Q INIT=$X/ovl-$g/init KERNEL=$X/CF-SC-LPF-$g/Image \
      bash run-trap-q-long.sh $FW $n > $X/$n.twin.out 2>&1
    local rc=$?
    rm -rf $X/$n.grade; SPEC_STAGE_ROOT=$H/gtr/stage-root python3 -I $B/grade-spec-chain-v2.py $T/run-$n/boot.log $X/$n.grade $st > $X/$n.grade.txt 2>&1
    echo "NLPTWIN $n grade rc=$? $(command grep -a -h 'B5B2-SPECCHAIN' $X/$n.grade.txt | tail -1)"
    if [ $g = ftsv ]; then cp $X/$n.grade.txt $X/$n.grade/grade.txt
      for s in ${st//,/ }; do
        HDD=$H python3 -I $B/ft-kit/results-ft.py $T/run-$n/boot.log $X/$n.grade/$s $s > $X/$n.$s.results-ft.txt 2>&1; echo "results-ft.py rc=$?" >> $X/$n.$s.results-ft.txt
        python3 -I $B/ft-read-gate.py $X/$n.$s.results-ft.txt > $X/$n.$s.ft-read-gate.txt 2>&1; echo "NLPTWIN $n $s ft-read-gate rc=$? $(tail -1 $X/$n.$s.ft-read-gate.txt)"
      done; fi
    echo "NLPTWIN $n rc=$rc end $(date -u +%FT%TZ)"
  done
  echo NLPTWIN-DONE
}
main "$@"; exit
