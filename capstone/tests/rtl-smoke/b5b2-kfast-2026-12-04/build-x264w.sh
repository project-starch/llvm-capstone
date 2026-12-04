#!/usr/bin/env bash
# CFK-x264w: the x264w overlay (c4/x264fix/campimg/ovl, = CF-B5TL1-x264w's overlay-files.sha256) on the 0022 kernel; then its twin.
main() {
out=${CAPSTONE_HDD}/kfast-img/CFK-x264w; mkdir -p $out
FW_EXTRA="FW_FAST_RDTIME=y" bash ${CAPSTONE_HDD}/trapk/kfast-final/make-payload.sh ${CAPSTONE_HDD}/c4/x264fix/campimg/ovl $out/out > $out/make.log 2>&1
echo "CFK x264w rc=$? $(tail -1 $out/make.log)"
cd ${CAPSTONE_HDD}/trapk || exit 1
echo "KFTWIN x264w begin $(date -u +%FT%TZ)"
flock -w 86400 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=21600 QEMU=${CAPSTONE_HDD}/qemu-crv/build/qemu-system-riscv64   INIT=${CAPSTONE_HDD}/c4/x264fix/campimg/ovl/init KERNEL=$out/out/Image bash run-trap-q-long.sh ${CAPSTONE_HDD}/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf kfast-CFK-x264w
echo "KFTWIN x264w rc=$? end $(date -u +%FT%TZ)"
echo KFTW-DONE
}
main "$@"; exit
