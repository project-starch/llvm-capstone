#!/bin/bash
# twin.sh NAME IMAGE (runtime lane, 2027-01-02): one ucopy run on the kit twin; initrd only, no shared disk image.
main() { local H=${CAPSTONE_HDD:?} U=${CAPSTONE_HDD:?}/tlbhpm/ucopy
  nice -n 10 timeout 2400 $H/c4/agpkit/qemu-agp-cf.sh -M virt -m 962M -smp 1 -nographic -cpu rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true -bios $H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf -kernel $2 -initrd $U/initrd.cpio.gz -append "console=ttyS0 earlycon=sbi rdinit=/init panic=-1 sublet.dom_binfmt=1" > $U/console-$1.log 2>&1 < /dev/null; echo "$1 rc=$?"; }
main "$@"; exit
