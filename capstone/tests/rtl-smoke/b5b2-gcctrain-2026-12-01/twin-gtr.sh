#!/usr/bin/env bash
# twin-gtr.sh: the gcc train01 kit's twin replay (runtime lane, 2026-12-01; PREREG.md). CF and CS by camp-twin.sh's
# recipe (run-trap-q-long.sh, fw-y, 962M; CF on qemu-crv, CS on qemu-on.sh), each under the global QEMU lock, logs in
# trapk/run-gtr-<arm>/boot.log; PLM by twin-plain.py (fw-n, -cpu rv64,sstc=false), log in gtr/twin/PLM-gtr/boot.log.
main() {
H=${CAPSTONE_HDD:?}; T=$H/trapk; G=$H/gtr
FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf
cd $T || exit 1
for a in CF:$H/qemu-crv/build/qemu-system-riscv64 CS:$H/c4/spatial-gates/qemu-on.sh; do
  p=${a%%:*} q=${a#*:}
  echo "GTRTWIN $p begin $(date +%T)"
  flock -w 86400 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=7200 QEMU=$q \
    INIT=$G/ovl/CF/init KERNEL=$G/img/$p/Image bash run-trap-q-long.sh $FW gtr-$p
  echo "GTRTWIN $p rc=$? end $(date +%T)"
done
mkdir -p $G/twin-img && ln -sfn $G/img/PLM $G/twin-img/PLM-gtr
echo "GTRTWIN PLM begin $(date +%T)"
python3 $H/wt-b5b2linux/capstone/tests/rtl-smoke/b5b2-plain-campaign-2026-11-28/twin-plain.py $G/twin-img $G/twin gtr
echo "GTRTWIN PLM rc=$? end $(date +%T)"
echo GTRTWIN-DONE
}
main "$@"; exit
