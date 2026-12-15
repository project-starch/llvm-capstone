#!/usr/bin/env bash
# build-kernel.sh (nested lane, 2026-12-15): Table 3's tick-log kernel on the Optimized footing. A copy of
# trapk/fpga-final/linux-6.1 taken 2026-12-15 12:55 +08 (no source in it newer than the t3lpf payloads' Images,
# 2026-12-14 12:33) with the runtime lane's tick log v3 applied (apply-ticklog.py e72d40eb, entry.S and timer-riscv.c
# only), INITRAMFS_SOURCE pointed at this directory's copy (relinked per payload). Config must equal fpga-final's.
main() {
set -euo pipefail
T=<hdd>/capstone/nested/t3lpf/tickc
H=<home>/dev/llvm-capstone/capstone/caplifive-system/sw/buildroot/build/host/bin
X=$H/riscv64-buildroot-linux-gnu-
cd $T/linux-6.1
./scripts/config --set-str INITRAMFS_SOURCE "$T/initramfs.cpio"
make ARCH=riscv CROSS_COMPILE=$X olddefconfig > ../cfg.log 2>&1
diff <(grep -v INITRAMFS_SOURCE <hdd>/capstone/trapk/fpga-final/linux-6.1/.config) <(grep -v INITRAMFS_SOURCE .config) > ../config.diff || { echo "CONFIG DIFFERS from fpga-final beyond INITRAMFS_SOURCE"; cat ../config.diff; exit 1; }
taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > ../build.log 2>&1
sha256sum arch/riscv/boot/Image > ../Image.sha256
echo "BUILD-DONE rc=0 $(cut -c1-16 ../Image.sha256)"
}
main "$@"; exit
