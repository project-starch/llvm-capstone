# b5b2-initrd-2026-12-15: RESULTS. The external-initrd route holds on silicon (xz test AS PREDICTED, 4,472.14 s in band)

Board lane, 2026-12-15. PREREG 888427e74bed, Amendment 1 26283a6dbdd0 (both on board/b5b2-initrd).

## Board probe (board 2, vc4k e4040462f, booking 2420, 05:45:55-07:06:44Z; board/b2-irprobe.result-lines.txt)

| # | prediction | reading | |
|---|---|---|---|
| 3 | "1287680 bytes written at address 0x98000000"; the seal read back before and after | exactly that line (initrd load 11 s, after the firmware's 149 s); READBACK before and after name ..._e4040462f.bit (rc 3: name matches, the console exposes no sha256) | HOLDS |
| 4 | shell and control | `TRAPTEST: control smoke.dom rc=7`, C=ok | HOLDS |
| 5 (Amendment 1) | "Unpacking initramfs...", "Freeing initrd memory: 1256K", no "Initramfs unpacking failed" | exactly those lines, at 20.21 s and 20.54 s | HOLDS |
| 6 | xz test PASS | B5TL1-557.xz_r=PASS, specdiff 12/12, rc!=0: 0 | HOLDS |
| 7 | sum of the 12 commands in [4,469.2, 4,480.5] s | **4,472.14 s**, which is -0.062 % from the three Full vc4k readings' mean (4,474.91) | HOLDS |

The order caveat (xz first here, third in g1b) is not needed: the reading lies inside the range of the three g1b readings.
The input that was delivered by the second load gives the same result in the same time as the input that was built into
the firmware.

## Twins

- The probe twin, with the negative control (Amendment 1), is in twin/probe-cf-{on,off}.result-lines.txt.
  - With initrdmem: xz test PASS, specdiff 12/12.
  - Without initrdmem: 0/12 PASS.
- **xz train c1, split, CF** (twin/c1-cf-on.result-lines.txt):
  - Image 83f410da45da04e1, initrd 78ad2a9cb82615c0 with initrdmem=0x98000000,15698944.
  - The kernel printed "Unpacking initramfs..." and "Freeing initrd memory: 15328K". The control returned 7.
  - Command 0 ended with rc=0 in 583.9 s, and specdiff read 1/1 PASS (graded with SPEC_STAGE_ROOT=trainlb/stage-root, as
    the compiler lane grades its train twins).
  - The input that the guest hashed, IMG_2560.cr2.xz, matches the source file's sha256, 6e17c28f9efe39ec....
  - The output hashes, `.out` dba4e005f24ed4cc and `.err` 059a6ddd3273530c, are for comparison with the compiler lane's
    unsplit c1 replays.

## Correction to Amendment 1's header

Its time reads 05:45Z. The commit was made and pushed at 05:41Z (26283a6dbdd0); 05:45Z was a time written ahead. The
order it claims still holds: the amendment came after the twin and before the board boot, which was armed at 05:45:53Z.

## For the train rows

- Chain: run-one-j-rt.sh a1f0498e18b51242, with LX_INITRD read from the INITRD file beside each split payload.
- xz c1 artifacts:
  - CF 880c40cfb02a9b65 and CS 89066585e83521cf;
  - DTB16 467c5c934e1b8d14;
  - initrd 78ad2a9cb82615c0, 15,698,944 B.
- Plain (PLM) xz c1, split the same way from plaintrain/ovl/PLM-557.xz_r-train-c1-native (make-payload-plain.sh, the plain
  sstc DTS): PLM 245284b530ff19a3 (17,467,400 B), DTB16 be09f0a356e2ac4f, initrd db7482d6c8d5ae67, 15,698,944 B.
- The c1 initrd is 12x the probe's. At the measured rate (1,287,680 B in 11 s) its load takes about 2-2.5 min, within
  linux6's timeout of 60 s + size / 100 KiB (about 213 s).

## Addendum (2026-12-15, after the RESULTS above): the CS and Plain split c1 twins PASS, and all three arms' outputs are identical

Both twins ran on the same split as CF and took the input only through the second load. Each printed "Unpacking initramfs..."
and "Freeing initrd memory: 15328K".

| arm | twin | Image | initrd | control | grade | run0 (QEMU) | `.out` / `.err` |
|---|---|---|---|---|---|---|---|
| CF | irtwin-c1-cf-on (ir-twin2.sh) | 83f410da45da04e1 | 78ad2a9cb82615c0 | smoke.dom rc=7 | PASS, specdiff 1/1 | 583.9 s | dba4e005f24ed4cc / 059a6ddd3273530c |
| CS | irtwin-c1-cs-on (ir-twin2.sh) | 165f10c858db84e3 | 78ad2a9cb82615c0 | smoke.dom rc=7 | PASS, specdiff 1/1 | 880.24 s | dba4e005f24ed4cc / 059a6ddd3273530c |
| PLM | irtwin-c1-plm-on (ir-twin-plain.sh) | b1c4116be139f99f | db7482d6c8d5ae67 | plain-smoke rc=7 | PASS, specdiff 1/1 | 373.06 s | dba4e005f24ed4cc / 059a6ddd3273530c |

- CS is graded by grade-spec-chain-v2.py and PLM by grade-spec-chain-v2-plain.py. Both use SPEC_STAGE_ROOT=trainlb/stage-root,
  the root the runtime lane uses for its Plain train twins.
- In every arm the guest hashed IMG_2560.cr2.xz as 6e17c28f9efe39ec..., the source file's sha256.
- The run times are twin times under QEMU. They are not board times and are not compared.
- Result lines: twin/c1-cs-on.result-lines.txt and twin/c1-plm-on.result-lines.txt.
- tools/ir-twin-plain.sh is the Plain twin. It uses qemu-crv with `-cpu rv64,sstc=false`, fw-n, the PLM Image, and the
  same loader at 0x98000000, under the same lock as ir-twin2.sh.
- The runtime lane said the c1 rows are registered once the CF, CS and PLM split twins pass. All three have now passed.

## The unsplit comparison that PREREG "What follows" asks for: the outputs are equal

The compiler lane twinned the unsplit 32 MB c1 payloads, with the input built into the firmware's initramfs and no second
load. Both twins used the same recipe (962M, fw-y) with its memory probe. Read here from lpftrain/twin/lpt-{CF,CS}-557.xz_r-train-c1-native.grade:

| arm | unsplit payload | grade | `.out` / `.err` | @@MEM-PEAK used_peak_kB / VmHWM_kB |
|---|---|---|---|---|
| CF | 4d93087ec4256f8e | PASS, specdiff 1/1 | dba4e005f24ed4cc / 059a6ddd3273530c | 680,360 / 627,808 |
| CS | 89f0039f02c6e6f4 | PASS, specdiff 1/1 | dba4e005f24ed4cc / 059a6ddd3273530c | 680,600 / 627,808 |

- Both unsplit twins' outputs equal the three split twins' byte for byte.
- In each, the guest's IMG_2560.cr2.xz hashed to 6e17c28f9efe39ec.
- The probed run times, 1,226.9 s and 1,305.5 s, are not compared: the probe costs about 65 % of twin wall time.
- The peak of about 680 MB fits the 962M twin, which is the board's memory size.
