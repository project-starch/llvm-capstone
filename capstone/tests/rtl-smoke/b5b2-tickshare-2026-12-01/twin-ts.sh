#!/usr/bin/env bash
# b5b2-tickshare twin: CF250-g4mk on qemu-crv (camp-twin.sh's recipe), PLM250-g4mk by twin-plain.py; the functional check of
# both HZ=250 kernels (g1b uses the same kernels, relinked with its overlay). Each takes the global QEMU lock per boot.
main() {
H=${CAPSTONE_HDD:?}; T=$H/trapk; G=$H/tickshare
FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf
cd $T || exit 1
echo "TSTWIN CF250-g4mk begin $(date -u +%FT%TZ)"
flock -w 86400 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=3600 QEMU=$H/qemu-crv/build/qemu-system-riscv64 \
  INIT=$T/fpga/spec/SP-B5TL1-g4mk/ovl/init KERNEL=$G/img/CF250-g4mk/Image bash run-trap-q-long.sh $FW ts-CF250-g4mk
echo "TSTWIN CF250-g4mk rc=$? end $(date -u +%FT%TZ)"
mkdir -p $G/twin-img $G/twin; ln -sfn $G/img/PLM250-g4mk $G/twin-img/PLM-g4mk
echo "TSTWIN PLM250-g4mk begin $(date -u +%FT%TZ)"
python3 $H/wt-b5b2linux/capstone/tests/rtl-smoke/b5b2-plain-campaign-2026-11-28/twin-plain.py $G/twin-img $G/twin g4mk
echo "TSTWIN PLM250-g4mk rc=$? end $(date -u +%FT%TZ)"
echo TSTWIN-DONE
}
main "$@"; exit
