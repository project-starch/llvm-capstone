#!/usr/bin/env bash
# make-payload-t3.sh <overlay dir> <out dir> (nested lane, 2026-12-01): a Table 3 board image. It is the runtime
# lane's trapk/fpga-final/make-payload.sh with three changes, and nothing else:
#  - kernel: b5b2/tickboard, a copy of b5b2/tickfinal (the twin's tick-log kernel: fpga-final + ticklog v3, Image
#    2f8599d4 as the twins booted it), relinked with this initramfs. The twin Image in tickfinal is left untouched.
#    The .config must equal fpga-final's apart from CONFIG_INITRAMFS_SOURCE, and vmlinux's .text must be byte-equal
#    to tickfinal's (the relink changes the initramfs only);
#  - firmware: the runtime lane's ticklog/sbi-tick (sbi-keep 25b14da6 + sbi-tick-apply.py: mhpmevent3 = L1D miss,
#    the M path of traps from U counted into the kernel's page), used read-only with O=, built with
#    FW_CAPSTONE_KEEP_TAGS=y and the campaign's FW_FAST_RDTIME=y;
#  - device tree: fpga-final's caplifive-b5b2-wide.dtb (sublet.dom_wide_grants=1), as every Table 3 twin booted.
# The initramfs is fpga-final's base-rootfs.cpio UNCHANGED followed by the overlay packed root-owned. There is no
# third segment: the tick kernel's x264 stage is not here. Prints every stage the Image and fw_payload.bin carry
# (imgstages-all.py, and runtime's imgstages.py), the image sha256s and the overlay manifest.
main() {
set -euo pipefail
local T=<hdd>/capstone/nested/b5b2 F=<hdd>/capstone/trapk/fpga-final
local K=$T/tickboard L=$T/tickboard/linux-6.1 SBI=<hdd>/capstone/ticklog/sbi-tick
local H=<repo>/capstone/caplifive-system/sw/buildroot/build/host/bin
local X=$H/riscv64-buildroot-linux-gnu-
local ovl out
ovl=$(cd "${1:?overlay dir}" && pwd) out=${2:?out dir}
[ -x "$ovl/init" ] && [ "$(stat -c %a "$ovl/init")" = 755 ] || { echo "no 0755 /init in $ovl" >&2; exit 1; }
[ -z "$(find "$ovl" -type l)" ] || { echo "symlinks in $ovl" >&2; exit 1; }
[ ! -e "$out" ] || { echo "$out exists" >&2; exit 1; }
mkdir -p "$out"; out=$(cd "$out" && pwd)
exec 9>"$K/.make-payload.lock"; flock 9
(cd "$ovl" && find . -mindepth 1 | sort | cpio -o -H newc -R 0:0 2>/dev/null) > "$out/overlay.cpio"
cat "$F/base-rootfs.cpio" "$out/overlay.cpio" > "$K/initramfs.cpio"
cd "$L"
./scripts/config --set-str INITRAMFS_SOURCE "$K/initramfs.cpio"
make ARCH=riscv CROSS_COMPILE=$X olddefconfig > "$out/cfg.log" 2>&1
diff <(grep -v INITRAMFS_SOURCE $F/linux-6.1/.config) <(grep -v INITRAMFS_SOURCE .config) > "$out/config.diff" \
  || { echo "CONFIG DIFFERS from fpga-final beyond INITRAMFS_SOURCE" >&2; exit 1; }
taskset -c 16-27 nice -n 10 make ARCH=riscv CROSS_COMPILE=$X -j12 Image > "$out/kernel.out" 2>&1
zcat usr/initramfs_inc_data | cmp - "$K/initramfs.cpio" || { echo "embedded initramfs differs" >&2; exit 1; }
# Code identity: vmlinux.o's .text and .head.text (relocations not yet applied, so independent of the initramfs's
# size, which moves every section linked after it) must equal tickfinal's. Control: fpga-final's (no ticklog) differs.
for s in .text .head.text; do
  riscv64-unknown-elf-objcopy -O binary -j $s vmlinux.o "$out/sec.new"
  riscv64-unknown-elf-objcopy -O binary -j $s $T/tickfinal/linux-6.1/vmlinux.o "$out/sec.twin"
  [ -s "$out/sec.new" ] && cmp "$out/sec.new" "$out/sec.twin" || { echo "vmlinux.o $s differs from tickfinal's" >&2; exit 1; }
  echo "vmlinux.o $s $(stat -c %s "$out/sec.new") bytes, equal to tickfinal's" >> "$out/text.cmp"
done
rm -f "$out/sec.new" "$out/sec.twin"
cp "$K/initramfs.cpio" "$out/initramfs.cpio"
make -s -C "$SBI" -j6 PLATFORM=fpga/ariane CROSS_COMPILE=riscv64-unknown-elf- \
  FW_CAPSTONE_KEEP_TAGS=y FW_FAST_RDTIME=y FW_PAYLOAD_PATH="$L/arch/riscv/boot/Image" \
  FW_FDT_PATH="$F/caplifive-b5b2-wide.dtb" O="$out/fw" > "$out/fw-build.log" 2>&1
cp "$out/fw/platform/fpga/ariane/firmware/fw_payload.bin" "$out/fw_payload.bin"
cp "$L/arch/riscv/boot/Image" "$out/Image"
local sz fast
sz=$(stat -c %s "$out/fw_payload.bin"); [ "$sz" -le 26000000 ] || { echo "fw_payload.bin is $sz bytes, over the 26,000,000 kit cap" >&2; exit 1; }
fast=$(riscv64-unknown-elf-objdump -d "$out/fw/platform/fpga/ariane/firmware/fw_payload.elf" | grep -c fw_fast_mtime_addr || true)
[ "$fast" -gt 0 ] || { echo "no rdtime fast path in this firmware" >&2; exit 1; }
grep -a -q 'dom_wide_grants=1' "$out/fw_payload.bin" || { echo "no dom_wide_grants=1 in the payload's DTB" >&2; exit 1; }
(cd "$out" && sha256sum fw_payload.bin Image overlay.cpio initramfs.cpio > SHA256SUMS)
(cd "$ovl" && find . -type f | sort | xargs sha256sum) > "$out/overlay-files.sha256"
python3 $T/t3/imgstages-all.py "$out/Image" "$out/fw_payload.bin" > "$out/stages.txt"
python3 $T/t3/imgstages.py "$out/Image" >> "$out/stages.txt"
python3 $T/t3/imgstages.py "$out/fw_payload.bin" >> "$out/stages.txt"
echo "fw_payload.bin $(cut -d' ' -f1 "$out/SHA256SUMS" | head -1) bytes $sz keep=y fast-path-refs=$fast wide=1"
}
main "$@"; exit
