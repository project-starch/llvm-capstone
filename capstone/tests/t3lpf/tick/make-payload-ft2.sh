#!/usr/bin/env bash
# make-payload-ft2.sh (nested lane, 2026-12-19): vc4kab/make-payload-ft.sh with one change: k may be kff, c4/agpft/kff =
# a cp -a of trapk/fpga-final taken 2026-12-19 03:2x +08 plus runtime 1d4ecda3f49f's sublet-pselect-sigset-loader.patch
# (the perl full test on the fpga-final kernel family; PREREG-board-pl.md Amendment 4). Its header follows.
# make-payload-ft.sh <kcf|kcs> <overlay dir> <out dir> (nested lane, 2026-12-01): a perl full-test board image on a
# loader kernel. It is the runtime lane's trapk/<fpga-final|fpga-final-spatial>/make-payload.sh, as build-campaign.sh
# calls it (FW_EXTRA="FW_FAST_RDTIME=y", KEEP=y, the tree's caplifive-b5b2.dtb), with the kernel tree being this
# lane's patched copy (build-loader-kernels.sh) and its build run here, not by the copy's build-kernel.sh (which names
# the runtime tree). Checks: .config equals the runtime tree's apart from INITRAMFS_SOURCE; the embedded initramfs
# equals the one built; vmlinux.o's .text and .head.text equal the twin Image's build (kcX/SHA256SUMS' vmlinux.o).
main() {
set -euo pipefail
local F=<hdd>/capstone/c4/agpft T=<hdd>/capstone/trapk
local k=${1:?kcf|kcs} ovl out W
case $k in kcf) src=fpga-final;; kcs) src=fpga-final-spatial;; kff) src=fpga-final;; *) echo "kcf, kcs or kff" >&2; exit 1;; esac
W=$F/$k; ovl=$(cd "${2:?overlay dir}" && pwd) out=${3:?out dir}
local X=<repo>/capstone/caplifive-system/sw/buildroot/build/host/bin/riscv64-buildroot-linux-gnu-
[ -x "$ovl/init" ] || { echo "no executable /init in $ovl" >&2; exit 1; }
[ ! -e "$out" ] || { echo "$out exists" >&2; exit 1; }
mkdir -p "$out"; out=$(cd "$out" && pwd)
exec 9>"$W/.make-payload.lock"; flock 9
(cd "$ovl" && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > "$out/overlay.cpio"
cat "$W/base-rootfs.cpio" "$out/overlay.cpio" > "$W/initramfs.cpio"
cd "$W/linux-6.1"
./scripts/config --set-str INITRAMFS_SOURCE "$W/initramfs.cpio"
make ARCH=riscv CROSS_COMPILE=$X olddefconfig > "$out/cfg.log" 2>&1
diff <(grep -v '^CONFIG_INITRAMFS_SOURCE=' $T/$src/linux-6.1/.config) <(grep -v '^CONFIG_INITRAMFS_SOURCE=' .config) > "$out/config.diff" || { echo ".config differs from $src's" >&2; exit 1; }
taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > "$out/kernel.out" 2>&1
zcat usr/initramfs_inc_data | cmp - "$W/initramfs.cpio" || { echo "embedded initramfs differs" >&2; exit 1; }
for s in .text .head.text; do
  ${X}objcopy -O binary --only-section=$s vmlinux.o "$out/v$s.bin"
done
cp "$W/initramfs.cpio" "$out/initramfs.cpio"
make -s -C <hdd>/capstone/sbi-keep -j6 PLATFORM=fpga/ariane CROSS_COMPILE=riscv64-unknown-elf- \
  FW_CAPSTONE_KEEP_TAGS=y FW_FAST_RDTIME=y FW_PAYLOAD_PATH="$W/linux-6.1/arch/riscv/boot/Image" FW_FDT_PATH="${DTB:-$W/caplifive-b5b2.dtb}" \
  O="$out/fw" > "$out/fw-build.log" 2>&1
cp "$out/fw/platform/fpga/ariane/firmware/fw_payload.bin" "$out/fw_payload.bin"
cp "$W/linux-6.1/arch/riscv/boot/Image" "$out/Image"
local sz; sz=$(stat -c %s "$out/fw_payload.bin"); [ "$sz" -le 26000000 ] || echo "WARNING: fw_payload.bin is $sz bytes, over the 26,000,000 kit cap" >&2
(cd "$out" && sha256sum fw_payload.bin Image overlay.cpio initramfs.cpio v.text.bin v.head.text.bin > SHA256SUMS)
(cd "$ovl" && find . -type f | sort | xargs sha256sum) > "$out/overlay-files.sha256"
local fast; fast=$(riscv64-unknown-elf-objdump -d "$out/fw/platform/fpga/ariane/firmware/fw_payload.elf" | grep -c fw_fast_mtime_addr || true)
[ "$fast" -gt 0 ] || echo "WARNING: no rdtime fast path in this firmware" >&2
echo "$k fw_payload.bin $(head -1 "$out/SHA256SUMS" | cut -c1-16) bytes $sz keep=y fast-path-refs=$fast Image $(sed -n 2p "$out/SHA256SUMS" | cut -c1-16) text $(sed -n 5p "$out/SHA256SUMS" | cut -c1-16) head $(sed -n 6p "$out/SHA256SUMS" | cut -c1-16)"
}
main "$@"; exit
