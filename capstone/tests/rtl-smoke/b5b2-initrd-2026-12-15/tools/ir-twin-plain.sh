#!/usr/bin/env bash
# ir-twin-plain.sh NAME KIT_DIR BOUND_S (board lane, 2026-12-15): twin-plain-train.py's recipe (runtime lane: qemu-crv, -cpu rv64,sstc=false,
# 962M, sbi-keep-run fw-n, the payload's Image with its initramfs built in, append "console=ttyS0 earlycon=sbi rdinit=/init panic=-1")
# plus the external initrd: KIT_DIR/initrd.cpio raw at 0x98000000 and initrdmem=0x98000000,<bytes>. Lock: qemu_lock.py through
# locked.py, a snapshot-class session (no disk, serial only), global SHARED + irtwin.lock EXCLUSIVE. Console -> trapk/run-NAME/boot.log.
main() {
  local H=<HDD>/capstone name=${1:?} k=${2:?} bnd=${3:?}; local o=$H/trapk/run-$name ir=$k/initrd.cpio; mkdir -p $o
  local sz; sz=$(stat -c %s $ir)
  echo "IRTWINP $name begin $(date -u +%FT%TZ) initrd $(sha256sum $ir | cut -c1-16) Image $(sha256sum $k/PLM/Image | cut -c1-16) initrdmem=0x98000000,$sz"
  CAPSTONE_QEMU_LOCK=<HOME>/.capstone-locks/qemu.lock CAPSTONE_QEMU_DOMAIN_LOCK=<HOME>/.capstone-locks/irtwin.lock \
    python3 $H/nested/b5b2/corpus/locked.py timeout $bnd $H/qemu-crv/build/qemu-system-riscv64 -M virt -m 962M -smp 1 -nographic \
      -cpu rv64,sstc=false -bios $H/sbi-keep-run/fw-n/platform/generic/firmware/fw_jump.elf -kernel $k/PLM/Image \
      -append "console=ttyS0 earlycon=sbi rdinit=/init panic=-1 initrdmem=0x98000000,$sz" \
      -device loader,file=$ir,addr=0x98000000,force-raw=on < /dev/null > $o/boot.log 2>&1
  echo "IRTWINP $name rc=$? end $(date -u +%FT%TZ)"
}
main "$@"; exit
