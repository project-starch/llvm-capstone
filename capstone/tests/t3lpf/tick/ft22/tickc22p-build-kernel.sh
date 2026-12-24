#!/usr/bin/env bash
# tickc22p/build-kernel.sh (nested lane, 2026-12-24): the tick-log kernel for a perl full-test tick payload. A cp -a of
# tickc22/linux-6.1 (= tickc + TICKLOG_CAP 1<<22, try-cap22.sh) plus the pselect6 sigset-pack loader patch (1d4ecda3f49f,
# c4/agpft/sublet-pselect-sigset-loader.patch), which the full test needs (sselect.t and the @@PSEL check; kcf carries it).
# Then tickc/build-kernel.sh's steps with this tree (config must equal fpga-final's apart from INITRAMFS_SOURCE).
# First call (no tree yet) makes the copy and applies the patch; every call builds.
main() {
set -euo pipefail
T=<hdd>/capstone/nested/t3lpf/tickc22p
X=<home>/dev/llvm-capstone/capstone/caplifive-system/sw/buildroot/build/host/bin/riscv64-buildroot-linux-gnu-
if [ ! -e $T/linux-6.1 ]; then
  cp -a <hdd>/capstone/nested/t3lpf/tickc22/linux-6.1 $T/linux-6.1
  (cd $T/linux-6.1 && patch -p1 --dry-run < <hdd>/capstone/c4/agpft/sublet-pselect-sigset-loader.patch > $T/patch-dry.out && patch -p1 < <hdd>/capstone/c4/agpft/sublet-pselect-sigset-loader.patch > $T/patch.out)
fi
cd $T/linux-6.1
command grep -q 'define TICKLOG_CAP (1UL << 22)' drivers/clocksource/timer-riscv.c || { echo "cap is not 1<<22"; exit 1; }
./scripts/config --set-str INITRAMFS_SOURCE "$T/initramfs.cpio"
make ARCH=riscv CROSS_COMPILE=$X olddefconfig > ../cfg.log 2>&1
diff <(grep -v INITRAMFS_SOURCE <hdd>/capstone/trapk/fpga-final/linux-6.1/.config) <(grep -v INITRAMFS_SOURCE .config) > ../config.diff || { echo "CONFIG DIFFERS from fpga-final beyond INITRAMFS_SOURCE"; cat ../config.diff; exit 1; }
taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > ../build.log 2>&1
sha256sum arch/riscv/boot/Image > ../Image.sha256
echo "BUILD-DONE rc=0 $(cut -c1-16 ../Image.sha256)"
}
main "$@"; exit
