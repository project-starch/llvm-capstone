#!/usr/bin/env bash
# t3twin.sh G... (nested lane, 2026-12-14): the twin of each Table 3 LPFA payload CF-SC-LPF-t3<g>, run as twin2.sh ran the
# port images (lpfkit's twin.sh): run-trap-q-long.sh, fw-y, 962M, the overlay's own /init and the payload's Image, the CF
# auipcgp twin (c4/agpkit/qemu-agp-cf.sh, sstc off as there), under the global QEMU lock. Graded by t3-read-rt.py.
main() {
  set -uo pipefail
  local H=<hdd>/capstone X=<hdd>/capstone/nested/t3lpf T=<hdd>/capstone/trapk
  local FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf Q=$H/c4/agpkit/qemu-agp-cf.sh
  cd $T || return 1
  for g in "$@"; do
    local n=t3lpf-$g
    echo "T3TWIN $n begin $(date -u +%FT%TZ)"
    flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_MEM=962M BOOT_SILENCE_S=7200 QEMU=$Q INIT=$X/ovl-$g/init KERNEL=$X/CF-SC-LPF-t3$g/Image \
      bash run-trap-q-long.sh $FW $n > $X/$n.twin.out 2>&1
    echo "T3TWIN $n rc=$? end $(date -u +%FT%TZ) boot.log $(sha256sum < $T/run-$n/boot.log | cut -c1-16)"
  done
  echo T3TWIN-DONE
}
main "$@"; exit
