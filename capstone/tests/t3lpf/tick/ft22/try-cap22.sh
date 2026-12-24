#!/usr/bin/env bash
# try-cap22.sh (nested lane, 2026-12-24): board-free. Does TICKLOG_CAP 1<<22 keep tickc's kernel layout? A cp -a of
# tickc/linux-6.1 (tickc itself untouched), the one #define changed, Image rebuilt; System.map and the .text/.rodata
# bytes of vmlinux compared with the copy's own build before the change.
set -uo pipefail
S=<hdd>/capstone/nested/t3lpf/tickc W=<hdd>/capstone/nested/t3lpf/tickc22
X=<home>/dev/llvm-capstone/capstone/caplifive-system/sw/buildroot/build/host/bin/riscv64-buildroot-linux-gnu-
[ ! -e $W/linux-6.1 ] || { echo "$W/linux-6.1 exists"; exit 1; }
cp -a $S/linux-6.1 $W/linux-6.1 || exit 1
cd $W/linux-6.1
cp System.map $W/base.System.map; ${X}objcopy -O binary --only-section=.text vmlinux $W/base.text.bin; ${X}objcopy -O binary --only-section=.rodata vmlinux $W/base.rodata.bin
${X}size vmlinux > $W/base.size; sha256sum arch/riscv/boot/Image > $W/base.Image.sha256
command grep -c 'TICKLOG_CAP (1UL << 20)' drivers/clocksource/timer-riscv.c
sed -i 's/#define TICKLOG_CAP (1UL << 20)/#define TICKLOG_CAP (1UL << 22)/' drivers/clocksource/timer-riscv.c
command grep -n 'define TICKLOG_CAP' drivers/clocksource/timer-riscv.c
taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > $W/build.log 2>&1; echo "build rc=$?"
cp System.map $W/c22.System.map; ${X}objcopy -O binary --only-section=.text vmlinux $W/c22.text.bin; ${X}objcopy -O binary --only-section=.rodata vmlinux $W/c22.rodata.bin
${X}size vmlinux > $W/c22.size; sha256sum arch/riscv/boot/Image > $W/c22.Image.sha256
cmp $W/base.System.map $W/c22.System.map && echo "System.map EQUAL"
cmp $W/base.size $W/c22.size && echo "section sizes EQUAL"; cat $W/base.size $W/c22.size
cmp -l $W/base.text.bin $W/c22.text.bin | wc -l | sed 's/^/text bytes differing: /'
cmp -l $W/base.rodata.bin $W/c22.rodata.bin | wc -l | sed 's/^/rodata bytes differing: /'
sha256sum $W/base.text.bin $W/c22.text.bin | cut -c1-16
echo TRY-DONE
