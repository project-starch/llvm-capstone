#!/bin/bash
# build-loader-kernels.sh (nested lane, 2026-12-01): the perl full test's CF and CS loader kernels. Each tree is a cp -a
# copy of the LIVE runtime tree (kcf <- trapk/fpga-final, kcs <- trapk/fpga-final-spatial; source hashes in
# source.sha256), patched -p1 with runtime's 1d4ecda3f49f sublet-pselect-sigset-loader.patch (the four base files equal
# the patch's .orig in both trees). The only config change: INITRAMFS_SOURCE = the tree's own base-rootfs.cpio
# (the twin passes the stage overlay as -initrd; the board relinks with base + overlay). Checks: .config equals the
# source's apart from INITRAMFS_SOURCE; the built Image differs from the source's.
main() {
set -euo pipefail
local F=<hdd>/capstone/nested/b5b2/fulltest T=<hdd>/capstone/trapk
local X=<repo>/capstone/caplifive-system/sw/buildroot/build/host/bin/riscv64-buildroot-linux-gnu-
for p in kcf:fpga-final kcs:fpga-final-spatial; do
  local n=${p%%:*} s=${p#*:}
  cd $F/$n/linux-6.1
  ./scripts/config --set-str INITRAMFS_SOURCE "$F/$n/base-rootfs.cpio"
  make ARCH=riscv CROSS_COMPILE=$X olddefconfig > ../cfg.log 2>&1
  diff <(grep -v '^CONFIG_INITRAMFS_SOURCE=' $T/$s/linux-6.1/.config) <(grep -v '^CONFIG_INITRAMFS_SOURCE=' .config) > ../config.diff || { echo "$n: .config differs from $s's"; cat ../config.diff; return 1; }
  taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > ../build.log 2>&1
  sha256sum arch/riscv/boot/Image vmlinux.o > ../SHA256SUMS
  echo "$n built: $(cut -c1-16 ../SHA256SUMS | tr '\n' ' ')"
  grep -c 'sigset' fs/select.c | sed "s/^/$n fs\/select.c sigset lines: /"
done
}
main "$@"; exit
