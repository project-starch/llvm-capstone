#!/bin/bash
# twin-2x2.sh G... (nested lane, 2026-12-19): functional twins of the 2x2 images (PREREG-board-pl.md Amendment 3), run as
# t3twin.sh and lpfports/twin.sh ran theirs: run-trap-q-long.sh, fw-y, 962M, the overlay's own /init and the payload's
# Image (embedded initramfs), CF auipcgp twin, sstc off, under the global QEMU lock. G = kpl (ovl-pl) | fmkA | fmkB.
H=<hdd>/capstone; M=$H/nested/lpfports/mk; T=$H/trapk
FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf Q=$H/c4/agpkit/qemu-agp-cf.sh
cd $T || exit 1
for g in "$@"; do
  case $g in kpl) O=$H/nested/t3lpf/ovl-pl;; fmkA|fmkB) O=$M/ovl-${g#f};; *) echo "unknown $g"; continue;; esac
  n=mk2x2-$g; [ -e $T/run-$n ] && { echo "run-$n exists"; continue; }
  flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=7200 QEMU=$Q INIT=$O/init KERNEL=$M/CF-SC-LPF-$g/Image \
    bash run-trap-q-long.sh $FW $n > $M/$n.twin.out 2>&1
  echo "TWIN $n rc=$? boot.log $(sha256sum < $T/run-$n/boot.log | cut -c1-16)"
done
echo TWIN-2X2-DONE
