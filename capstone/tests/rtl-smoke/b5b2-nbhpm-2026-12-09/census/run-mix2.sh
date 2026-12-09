#!/usr/bin/env bash
# run-mix.sh (runtime lane, 2026-12-09): instruction census of one SPEC stage per boot on the twin, Full (nb-full images'
# CF-AGP kernels, the auipcgp twin, fw-y, trap route) and Plain (PLM kernels, qemu-crv rv64, fw-n), each with mixcount2.so
# counting the program's own window: Full = the .dom image region [0x3ff0000000, 0x3ff8000000), Plain = the static
# native's [0x10000, 0x800000) (busybox is PIE, outside it). The overlay is the campaign group's with one stage kept
# (stages.order/stages.bound filtered); initramfs = base rootfs + overlay, passed with -initrd. Global QEMU lock;
# the timeout runs inside the lock.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} K=${CAPSTONE_HDD:?}/mixcen
  for spec in "$@"; do   # ARM:GROUP:STAGE:TIMEOUT_S, ARM F|P
    IFS=: read -r a g st to <<< "$spec"
    local D=$K/r7-$a-$st; [ -e $D ] && { echo "MIX $a $st SKIP exists"; continue; }
    mkdir -p $D
    local src img q cpu fw lo hi app="" w2=""
    case $a in
      F) src=$H/c4/agpkit/ovl-$g img=$H/c4/agpkit/CF-AGP-$g/Image q=$H/c4/agpkit/qemu-agp-cf.sh
         cpu=rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true
         fw=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf lo=3ff0000000 hi=3ff8000000 app="sublet.dom_binfmt=1" w2=",lo2=10000,hi2=800000";;
      P) if [ $g = gtr ]; then src=$H/gtr/ovl/PLM img=$H/gtr/img/PLM/Image; else src=$H/plaincamp/ovl/$g img=$H/plaincamp/img/PLM-$g/Image; fi
         q=$H/qemu-crv/build/qemu-system-riscv64 cpu=rv64,sstc=false fw=$H/sbi-keep-run/fw-n/platform/generic/firmware/fw_jump.elf lo=10000 hi=800000;;
    esac
    cp -a $src $D/ovl
    for s in $D/ovl/stages/*; do [ "$(basename $s)" = $st ] || rm -rf $s; done
    [ -d $D/ovl/stages/$st ] || { echo "MIX $a $st STOP no stage"; continue; }
    echo "/stages/$st" > $D/ovl/stages.order
    echo "$st $to" > $D/ovl/stages.bound
    (cd $D/ovl && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > $D/overlay.cpio
    cat $H/trapk/fpga/base-rootfs.cpio $D/overlay.cpio | gzip -9 -n > $D/initramfs.cpio.gz
    sha256sum $q $img $fw $D/initramfs.cpio.gz $K/mixcount2.so > $D/inputs.sha256
    echo "MIX $a $st waiting for the lock $(date -u +%FT%TZ)"
    flock -w 172800 $HOME/.capstone-locks/qemu.lock timeout $((to + 1800)) $q -M virt -m 962M -smp 1 -nographic -cpu $cpu -bios $fw \
      -kernel $img -initrd $D/initramfs.cpio.gz -append "console=ttyS0 earlycon=sbi rdinit=/init panic=-1 $app" \
      -plugin $K/mixcount2.so,lo=$lo,hi=$hi$w2,out=$D/mix.txt > $D/console.log 2>&1 < /dev/null
    local rc=$?
    echo "MIX $a $st rc=$rc end $(date -u +%FT%TZ) $(grep -a -o "@@QSTEP-END $st rc=[0-9]*" $D/console.log | tail -1) $(head -3 $D/mix.txt 2>/dev/null | tr '\n' ' ')"
  done
  echo MIX-DONE
}
main "$@"; exit
