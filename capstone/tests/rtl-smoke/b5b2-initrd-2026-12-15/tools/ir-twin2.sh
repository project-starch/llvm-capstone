#!/usr/bin/env bash
# ir-twin2.sh: ir-twin.sh with the lock taken through qemu_lock.py (nested/b5b2/corpus/locked.py) as a snapshot-class
# session (initramfs only, no disk, serial only): the global qemu.lock SHARED and the domain lock irtwin.lock EXCLUSIVE,
# with the turnstile (2026-12-15). Otherwise ir-twin.sh, whose header follows.
# ir-twin.sh NAME KIT_DIR ARM(CF|CS) APPEND(on|off) SILENCE_S (board lane, 2026-12-15): the twin of an external-initrd payload,
# trapk/camp-twin.sh's recipe (run-trap-q-long.sh, fw-y, 962M, the overlay's own init, the payload's Image) with the initrd
# loaded raw at 0x98000000 (qemu-ir.sh) and, when APPEND=on, initrdmem=0x98000000,<cpio bytes> on the command line. With
# APPEND=off the kernel takes QEMU's own -initrd (base rootfs + init only), so the moved input is absent: the negative control.
main() {
  local H=<HDD>/capstone W=<HDD>/capstone/irkit T=<HDD>/capstone/trapk
  local name=${1:?} k=${2:?} arm=${3:?} app=${4:?} sil=${5:?} q
  case $arm in CF) q=$H/c4/agpkit/qemu-agp-cf.sh;; CS) q=$H/c4/agpkit/qemu-agp-cs.sh;; *) echo bad arm; return 2;; esac
  local ir=$k/initrd.cpio sz; sz=$(stat -c %s $ir)
  local ap=""; [ $app = on ] && ap="initrdmem=0x98000000,$sz"
  echo "IRTWIN $name begin $(date -u +%FT%TZ) arm $arm append '$ap' initrd $(sha256sum $ir | cut -c1-16) Image $(sha256sum $k/$arm/Image | cut -c1-16)"
  cd $T || return 1
  CAPSTONE_QEMU_LOCK=<HOME>/.capstone-locks/qemu.lock CAPSTONE_QEMU_DOMAIN_LOCK=<HOME>/.capstone-locks/irtwin.lock \
    python3 $H/nested/b5b2/corpus/locked.py env BOOT_MEM=962M BOOT_SILENCE_S=$sil QEMU=$W/qemu-ir.sh QEMU_BASE=$q IR_FILE=$ir \
    TRAPTEST_APPEND="$ap" INIT=$k/ovl/init KERNEL=$k/$arm/Image bash run-trap-q-long.sh $H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf $name
  echo "IRTWIN $name rc=$? end $(date -u +%FT%TZ)"
}
main "$@"; exit
