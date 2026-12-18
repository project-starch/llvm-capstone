#!/bin/bash
# twin-mkop.sh K... (nested lane, 2026-12-19): instruction counts of the perl natives under SPEC run.sh on the kcf loader
# kernel: CF-SC-LPF-ft<K> (K = mkS stock only, mkH heads only; makerand once) booted on the CF auipcgp twin (fw-y, 962M,
# sstc off, as lpfports/twin.sh ran ftsv) through boot-plugin-ic.py with the opcount plugin (no icount), under qemu.lock.
# The plugin's 'ALL image' line is the native image region's instruction count over the boot.
H=<hdd>/capstone; M=$H/nested/lpfports/mk; Q=$H/c4/agpkit/qemu-agp-cf.sh; FW=$H/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf
OPC=$H/nested/b5b2/ports/renew/opcount.so
for k in "$@"; do
  P=$M/CF-SC-LPF-ft$k; D=$M/twin-$k; [ -e $D ] && { echo "$D exists"; continue; }
  [ -e $P/fw_payload.bin ] || { DTB=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb taskset -c 16-31,48-63 nice -n 10 bash $H/vc4kab/make-payload-ft.sh kcf $M/ovl-$k $P > $P.make.log 2>&1 || { echo "$k build failed"; continue; }; }
  mkdir -p $D; gzip -9 -n -c $P/initramfs.cpio > $D/initramfs.cpio.gz
  sha256sum $Q $FW $OPC $P/Image $D/initramfs.cpio.gz > $D/inputs.sha256
  flock -w 172800 $HOME/.capstone-locks/qemu.lock env BOOT_PLUGIN="$OPC,out=$D/opcount.txt" BOOT_MEM=962M BOOT_SILENCE_S=7200 \
    taskset -c 28-29 nice -n 10 python3 $H/nested/rectrace-dc/boot-plugin-ic.py $Q $FW $P/Image $D/initramfs.cpio.gz $D/boot.log off > $D/verdict.txt 2>&1
  echo "TWIN $k rc=$? $(head -1 $D/opcount.txt 2>/dev/null)"
done
echo TWIN-MKOP-DONE
