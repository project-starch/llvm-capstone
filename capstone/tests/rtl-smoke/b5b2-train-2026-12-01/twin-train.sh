#!/usr/bin/env bash
# twin-train.sh [ARM...]: the train kit's twin replay at 962 MiB (runtime lane, 2026-12-01), the plan's train item 6.
# Per stage, shortest first: CF on qemu-crv and CS on qemu-on.sh by camp-twin.sh's recipe (run-trap-q-long.sh, fw-y,
# 962M; logs in trapk/run-trn-<arm>-<stage>/boot.log), PLM by twin-plain.py (fw-n, -cpu rv64,sstc=false; log in
# trainlb/twin/PLM-<stage>/boot.log). The global QEMU lock is taken per boot, so other lanes interleave. ARM defaults
# to "CF PLM CS". A functional and memory check: the twin's time is not a prediction of the board's.
main() {
H=${CAPSTONE_HDD:?}; T=$H/trapk; G=$H/trainlb
FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf
ARMS=${*:-CF PLM CS}
STAGES="519.lbm_r-train-native 544.nab_r-train-native 538.imagick_r-train-native 505.mcf_r-train-native
557.xz_r-train-c0-native 557.xz_r-train-c1-native 500.perlbench_r-train-native 525.x264_r-train-native"
cd $T || exit 1
mkdir -p $G/twin-img $G/twin
for p in $ARMS; do
  for s in $STAGES; do
    [ -f $G/img/$p-$s/Image ] || { echo "TRNTWIN $p $s NO IMAGE"; continue; }
    echo "TRNTWIN $p $s begin $(date +%T)"
    case $p in
      CF|CS)
        q=$H/qemu-crv/build/qemu-system-riscv64; [ $p = CS ] && q=$H/c4/spatial-gates/qemu-on.sh
        flock -w 86400 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=7200 QEMU=$q \
          INIT=$G/ovl/CF-$s/init KERNEL=$G/img/$p-$s/Image bash run-trap-q-long.sh $FW trn-$p-$s
        rc=$?;;
      PLM)
        ln -sfn $G/img/PLM-$s $G/twin-img/PLM-$s
        python3 $H/wt-b5b2linux/capstone/tests/rtl-smoke/b5b2-plain-campaign-2026-11-28/twin-plain.py $G/twin-img $G/twin $s
        rc=$?;;
    esac
    echo "TRNTWIN $p $s rc=$rc end $(date +%T)"
  done
done
echo TRNTWIN-DONE
}
main "$@"; exit
