# b5b2-initrd-2026-12-15: an external initrd for train inputs over the 26,000,000 B cap (PREREG, before any boot)

Board lane, 2026-12-15, at the runtime lane's request (SPEC train on Optimized; plan 2026-11-28-line-b-completion.md, "the
initrd route transfers to Line B"). Written before the twin and before any board boot.

## Why

xz train command 1 does not fit the firmware cap: its payload is 32,147,976 B (CF 4d93087ec4256f8e, CS 89f0039f02c6e6f4,
the compiler lane's lpftrain build), and its input IMG_2560.cr2.xz (15,698,480 B) is already compressed and is one
command's input. P1 crossed the same limit with a second JTAG `load_image` and the kernel's `initrdmem=` (train PREREG
Addenda 229 and 231 on spec-silicon: the probe held, xz test 12/12 in band). Line B's kernels (fpga-final,
fpga-final-spatial, plain) all have CONFIG_BLK_DEV_INITRD=y and `initrdmem` (init/do_mounts_initrd.c:66), and RISC-V's
setup_bootmem reserves the region (arch/riscv/mm/init.c:238). The sstc DTB's memory is 0x80000000 + 0x3c2d2000, with
CMA at 0xac000000, so a 15.7 MB initrd at 0x98000000 sits below CMA and well above the Image.

## The route (tools/, host paths masked; HOST-SHA16.txt gives each host copy's sha256[:16], restored by substituting
`<HDD>` and `<HOME>` back)

- **mk-ir-split.py SRC_OVL OUT REL**. It removes the ONE file REL from a copy of the overlay. Every other entry is checked
  equal: path set, type, mode, and bytes or link target. It packs REL alone into `initrd.cpio`, the way make-payload.sh packs
  the overlay (`cpio -o -H newc -R 0:0` from the overlay root), checking the listing and an unpack round trip. It writes
  `sstc-ir.dtb`: the sstc DTS with ` initrdmem=0x98000000,<cpio bytes>` appended to bootargs, whose dtc round trip differs
  from the base in that property only. The rule is overlay-generic, so Plain's overlay takes the same command.
- **run_sup_bare-linux6.py**, which is run_sup_bare-linux5.py plus `LX_INITRD=<path>:<sha256>:<addr>`.
  - On the host, before any console call, three checks: the file's sha256; the firmware's single device tree naming exactly
    initrdmem=<addr>,<size> for this file; and that a DTB naming initrdmem is refused when no LX_INITRD is given.
  - On the board, the file is uploaded and JTAG-loaded after the firmware and before `continue`. OpenOCD's "<n> bytes written
    at address <a>" must name exactly the size and the address, or the run is a HARD STOP with no continue.
  - Without LX_INITRD its console sequence is linux5's.
- **ir-gate.py** gives the same host checks for **run-one-j.sh**. run-one-j.sh is run-one-i.sh with linux6 and with
  ir-gate.py run before the busy check, so a refusal is a STOP with no booking. Its busy holder lives BND + 1800 s
  (runtime's request: a 15-40 h train row never reads free). **run-one-j-rt.sh** is run-one-i-rt.sh around it.
- **test-ir.py**: 21 board-free cases, 21 PASS (test-ir.out).
  - The positive case loads the firmware, then the initrd at 0x98000000, then sets $pc and continues.
  - Host refusals cover a wrong sha, a DTB size or address that differs, initrdmem named with no LX_INITRD, a missing file,
    two device trees, and a malformed value. Each is rc 1 with no console call.
  - Board refusals cover a short count, a wrong address, no bytes-written line, and a failed upload. Each is rc 1 with no
    continue, power off and unlock.
  - The no-initrd sequence equals linux5's.
  - Stubbed dry runs of run-one-j-rt.sh (DRY, fake2): positive, wrong sha (STOP, no booking), initrd named but not given
    (STOP), and short count (HARD STOP, unbooked).
- **ir-twin.sh / qemu-ir.sh**: the twin is trapk's run-trap-q-long recipe (fw-y, 962M, the overlay's init, the payload's
  Image). The cpio is loaded raw at 0x98000000 (`-device loader,...,force-raw=on`), and `initrdmem=` is appended when APPEND=on.
- The hub accepted a 2,600-minute booking (2418, 30 days ahead, unbooked at once with 200), so train-length bookings work.

## Artifacts

| | probe (xz test, CF) | xz train c1 |
|---|---|---|
| source overlay | lpfkit-sc/ovl-g1b (vkc Full g1b), with stages.order = `/stages/B5TL1-557.xz_r` only; every stage dir kept | lpftrain/ovl/557.xz_r-train-c1-native as rebuilt 13:02 +08 (stages.bound 30000), frozen copy checked with diff -r |
| moved file | stages/B5TL1-557.xz_r/stage/in/cpu2006docs.tar.xz, 1,287,176 B | stages/B5TL1-557.xz_r-train-c1-native/stage/in/IMG_2560.cr2.xz, 15,698,480 B |
| initrd.cpio | 1,287,680 B, sha256 4b466d837fb9f857 | 15,698,944 B, sha256 78ad2a9cb82615c0 |
| DTB (sstc + initrdmem) | 33472c773f85e0eb | 467c5c934e1b8d14 |
| fw_payload.bin | CF 0f1ff61261b4f06d, 17,467,912 B | CF 880c40cfb02a9b65, CS 89066585e83521cf, each 17,467,912 B |

Payloads are built by trapk/fpga-final (CF) and fpga-final-spatial (CS) make-payload.sh, with FW_FAST_RDTIME=y. The two
trees' sstc DTS and DTB are byte-identical.

## Predictions

**Twin** (QEMU, CF probe payload's Image, under qemu.lock):
1. With initrdmem (`irtwin-probe-cf-on`): the log has "Trying to unpack rootfs image as initramfs" and "Freeing initrd
   memory: 1260K" (1,287,680 B in 315 pages). xz test grades PASS with grade-spec-chain-v2.py (b976d2884c8c42d5),
   STAGES=B5TL1-557.xz_r: 12 commands, specdiff 12/12.
2. Negative control, without initrdmem (`irtwin-probe-cf-off`, same loader, same Image): the kernel takes QEMU's own -initrd
   (base rootfs + init only), so the moved input is absent and xz test is not PASS. If it PASSes, the input reached the
   rootfs some other way, the twin does not test the route, and the board probe does not go.

**Board probe** (vc4k e4040462f, CF probe payload, run-one-j-rt.sh, one boot on a board runtime grants, BND 9000 s,
LX_SILENCE_S 1200):
3. The driver logs "1287680 bytes written at address 0x98000000". The readbacks before and after name the vc4k seal.
4. The boot reaches the shell and the control: `TRAPTEST: control smoke.dom rc=7`, then C=ok.
5. The console carries "Trying to unpack rootfs image as initramfs" and "Freeing initrd memory: 1260K".
6. xz test grades PASS (B5B2-SPECCHAIN B5TL1-557.xz_r=PASS, done=yes).
7. The sum of the 12 command seconds lies in **[4,469.2, 4,480.5] s**. That is the range of the three Full vc4k readings,
   ±0.10 %: b1 4,475.05, b2 4,475.99, b3 4,473.68 s (b<B>-F1-20261210T1646-04-CF-SC-LPF-g1b, result.json, recomputed
   here). The time is summed as the vkc table sums it.

**Order differs.** In g1b xz ran third, after lbm and nab. Here it runs alone and first. Each xz command is its own
process with its own input, so no order effect is expected, but none has been measured. A reading slightly outside the band
is therefore read as "check the order" (a g1b-order run with the initrd) before the route is called slow. A reading far
outside the band, or any of 3-6 failing, means the route is not used for xz c1, and the failure is recorded with the
transcript's lines.

## What follows

If 1-6 hold and 7 holds (or is settled by the order check), xz train c1 rides the route on CF and CS. The runtime lane
registers those rows in its train PREREG, with run-one-j-rt.sh, LX_INITRD from irkit/c1/IR.txt, and DTB16 467c5c934e1b8d14.
The compiler lane twins the unsplit 32 MB c1 image (QEMU has no cap). The split c1 image is twinned on the same recipe, and
its outputs must equal the unsplit twin's.

## Amendment 1 (2026-12-15, 05:45Z, after the twin, before any board boot): the twin holds on the route; two predicted log lines were wrong and are corrected

**Twin reading** (twin/probe-cf-{on,off}.result-lines.txt; ir-twin2.sh, which is ir-twin.sh with the lock taken through
qemu_lock.py as a snapshot-class session, so the global lock is shared and irtwin.lock is exclusive):
- **on** (initrdmem=0x98000000,1287680): control rc=7. xz test **PASS**, specdiff 12/12 (B5B2-SPECCHAIN C=ok
  B5TL1-557.xz_r=PASS done=yes).
- **off** (the same loader and Image, no initrdmem, so the kernel takes QEMU's own -initrd): control rc=7. xz test **MISS**,
  specdiff 0/12, and the 12 commands ran in about 40 s against about 460 s with the input present.
- The negative control fires: the moved input reaches the rootfs only through the second load and `initrdmem`. The xz part of
  prediction 1 holds, and so does prediction 2.

**Two log-line predictions in prediction 1 were wrong.** Both were taken without checking this kernel's source:
- "Trying to unpack rootfs image as initramfs" was read 0 times. That text is printed only with CONFIG_BLK_DEV_RAM. These
  kernels do not set it, so they print "Unpacking initramfs..." instead (init/initramfs.c:705-708 in trapk/fpga-final's
  linux-6.1). The line was carried over from P1's Addendum 229, whose kernel prints the other branch.
- "Freeing initrd memory: 1260K" was read as **1256K**. free_initrd_mem rounds the region's end DOWN to a page:
  0x98000000 + 1,287,680 rounds down to 0x9813a000, which is 1,286,144 B or 1256K. The prediction rounded up.

**Board prediction 5 is corrected accordingly, before the boot.** The console carries "Unpacking initramfs...", followed by
"Freeing initrd memory: 1256K", and no "Initramfs unpacking failed". Predictions 3, 4, 6 and 7 and the decision rule are
unchanged.
