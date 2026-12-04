# Line B's codegen half on the paper's gcc and perlbench inputs: gcc train01 and perl's test.pl (pre-registration)

Written 2026-12-03 by the compiler lane, before the boot. It extends PREREG.md / RESULTS.md (this folder) to the two
inputs those did not count. The runtime lane asked for it, for its investigation of Line B's Full/Plain against the
paper's.

**Question.** On the paper's own inputs, does B5TL1 (Line B Full) execute what FRCDKMSa3 (P1 Full) executed, and does
Plain-matched execute what RVAL (P1 Plain) did?
- **gcc on train01:** Line B's gcc time is read on train01 (b5b2-gcctrain-2026-12-01, Full/Plain 1.393); RESULTS.md
  counted only gcc's test input.
- **perlbench's test.pl:** the paper's perlbench row is makerand + test.pl; RESULTS.md counted makerand only.

The answer separates the two remaining explanations for those stages' time against P1: more instructions, or the same
instructions at a higher cost each. On x264 it is already the second (B5TL1 −0.30 % instructions against FRCDKMSa3).

## The boot

One boot of the trap twin, under the QEMU lock (lbcount/drive.py's method):
- qemu-crv (ea5c05f31d93feb2), fw-y fw_jump (67115ce6494bb87d), -m 962M, -cpu rv64,sstc=false with the trap route,
  supervisor refs and raw moves;
- capmix3 (28cd91878951c61c) at shift 4;
- the kernel is nested's CF loader kernel, fulltest/pay-kcf-1/Image (743df74020843af0): Line B's board kernel for the perl
  full test, with the pselect6 sigset-pack loader. Without the loader a protected program's select returns ENOSYS at
  once, op/sselect.t skips its waits, and the Full arm does less work than the Plain one. This is the kernel the board's
  full-test runs used, and the image nested's twin-ft.sh replays on the same QEMU command line (less the plugin);
- the initramfs (388d2098e34e3f35) is the board's base rootfs plus five stages, each copied unchanged except that every
  command is bracketed by mark1/mark2 (capmix3 SNAP tables). Builder make.sh (01d2a20af705742b), /init (f9a5684e7712d592);
- driver drive.py (995589991d798100), reader lbcount2.py (fb39e56a29149386). Scripts in c4/lbcount2, not committed
  (host paths).

| order | stage | source | native image | commands counted |
|---|---|---|---|---|
| 1 | 538.imagick_r-b5 | B5TL1's board stage | a666e331f10d73cc | convert, imagevalidate (reader control) |
| 2 | B5-502.gcc_r | the gcc train kit's CF stage | f800e015d161c911 | cpugcc train01 |
| 3 | PLM-502.gcc_r | the gcc train kit's PLM stage | d11c11ae6c4a2727 | cpugcc train01 |
| 4 | B5-500.perlbench_r | nested's full-test CF stage (ovl1/cf) | f3c8c80d71844564 | makerand, test.pl |
| 5 | PLM-500.perlbench_r | nested's full-test Plain stage (ovl1/plm) | b91c1c2fbfe816b1 | makerand, test.pl |

- Both perl stages run test.pl under the same native harness, natperl (5737866ad20f1c9e). It is the same binary in
  P1's stage. Each test script is a leaf through ../sw/perl, the arm's own perlbench image.
- Bounds: 21,600 s for each perl stage, 10,800 s for the others; the driver's bound is 36,000 s.
- The Plain-matched stages run on the CF loader kernel, as RESULTS.md's ran on the trap kernel. Only user instructions
  are compared; kernel counts are reported as a bound, not as Plain's.

## The reading

- **An image command** (gcc, makerand, the imagick control) is read as in RESULTS.md: its image range from the ELF's
  LOAD span (the B5TL1 ELFs' strip.dom hashes equal the stage images above), plus other user instructions in the window.
- **test.pl** has no single image: natperl, every leaf perl and the shell wrappers all run in its window. It is read
  WHOLE-USER, as P1's p1count.py reads every window: all instructions below 2^38 outside [0x80000000, 0x81000000).
- **The comparison** is Line B's user (image + other user) against P1's user from p1count.out:
  - FRCDKMSa3: train01 12,221,915,181; makerand 3,094,824,166; test.pl 84,480,153,914;
  - RVAL: train01 10,848,722,429; makerand 2,758,076,302; test.pl 75,476,181,526.
- **The reader's controls, run before this pre-registration:** on the first count boot's capture (c4/lbcount/img),
  lbcount2.py reproduces all 11 of lbcount.py's image counts exactly (xz as its 12 commands, summing to
  49,471,360,753). It also reads that boot's Plain-matched test.pl window, which was marked but not reported, at
  75,302,237,813 user. That stage had no PATH export, and its test.out (414eac14) is not SPEC's.

## Predictions

1. **The reader control holds:** 538.imagick_r-b5 reads 94,485,868 ± 3,000 image instructions, as on the trap kernel.
   If it misses, no row is read.
2. **Outputs:**
   - every stage rc 0, with no watchdog line;
   - gcc's .s is SPEC's train01 reference (c786c07f51d56232) on both arms;
   - makerand.out is SPEC's (539d02dc10fabf70) on both arms;
   - test.out is d9e88cdc9c12ac02 on B5 (the board's CF and CS reading: leaky-magic.t's child faults, lines 130 and 318)
     and SPEC's b41ee90a9ea04241 on PLM.
   A row whose outputs miss is reported and not compared.
3. **gcc train01:**
   - B5TL1 user within ±1 % of FRCDKMSa3's (test input: −0.48 %);
   - Plain-matched within ±0.2 % of RVAL's (test input: +0.06 %).
4. **test.pl:**
   - B5TL1 within ±2 % of FRCDKMSa3's;
   - Plain-matched within ±1 % of RVAL's.
   The bands are wider than gcc's because the stages are not identical. Line B's stage exports PATH, which changes the
   outcome of comp/opsubs.t test 22 and perf/taint.t test 1 on every arm. On B5 the leaky-magic.t child also ends at
   its fault.
5. **No direction is predicted.**

**What it decides.** Suppose B5TL1 lies within those bands of FRCDKMSa3 on both inputs. Then Line B Full's time above
P1 Full's on gcc train01 and perlbench is time per instruction, as on x264, and not extra instructions. A row outside
its band is reported with its sign and size, as instructions Line B executes beyond P1's.

## What this does not show

- Time, CPI, or where time per instruction goes. capmix3 counts instructions and has no memory callbacks.
- Kernel cost on the board: twin kernel instructions follow host time through the tick, and Plain runs on the CF kernel.
- +Spatial: Line B's CS images carry the same program binaries as CF (trapk/build-campaign.sh builds both from one
  overlay), so their user counts are B5TL1's.

## Amendment 1 (2026-12-03, before the boot): capmix3 at shift 1, B5TL1's mcf and nab added, and the F1 dynamic census

The runtime lane asked for dynamic counts of the F1 shapes. rtl's optab preview, labelled not a reading, prices a load
that reads a just-issued capability FLU op's rs1 at about +2.3 cycles. The boot had not started: the driver was still
waiting for the QEMU lock, was stopped before it took it, and wrote no capture.

**Changes:**
- **capmix3 runs at shift 1,** so every instruction has its own bucket. The image counts are range sums and do not
  depend on the shift. lbcount2.py now reads the shift from LBC_SHIFT (default 1). At LBC_SHIFT=4 it still reproduces
  the first count boot's output byte for byte.
- **Two stages added,** B5TL1's own board stages after the gcc pair:
  - B5-505.mcf_r, native a1daec395a9e7260;
  - B5-544.nab_r, native da57e5473a33e6fd.
  Both are equal to perf/cclever/arms/B5TL1's strip.dom.
- **New hashes.** The order is now imagick (control), gcc B5, gcc PLM, mcf B5, nab B5, perl B5, perl PLM.

  | file | sha256 (first 16) |
  |---|---|
  | initramfs | 8e6ecd8cb3e87a1e |
  | make.sh | a30c719994dc81c2 |
  | drive.py | 979f39efbe9c591d |
  | lbcount2.py | 3bd10fb7e3167c38 |

**The F1 census: f1count.py (c714232e5ea1e003, c4/lbcount2).**
- **Which ops.** A FLU op is scc, cincoffset, cincoffsetimm, shrink, shrinkto, movc, lcc, seal, init or cderive. Its
  register is the encoded rs1 field, as rtl read issue_read_operands.sv:641-661 and ariane_pkg.sv:1215 at b42c8c644.
- **Static shapes,** in address order:
  - **(a)** rd ≠ rs1, and one of the next 4 instructions reads rs1 before anything writes it. The scan stops after a
    branch or jump.
  - **(b)** the previous instruction is a FLU op with the same rs1.
  - **(b4)** the previous FLU op within 4 instructions, with no branch between, has the same rs1.
  - **(c)** ldc and stc.
- **Dynamic counts.** A site's count is its PC's bucket delta over the command's window. A .dom's PCs map to its ELF
  by its enters base; test.pl's leaves map through each .perl-native base. Only the B5 stages are read.
- **Static control (f1ctl.s, 295e700cd6479af7, assembled by llvm-c9's llvm-mc).** Each shape is planted with its near
  misses: rd = rs1; rs1 redefined before the read; the read 5 instructions later; a branch between two same-rs1 ops.
  It reads exactly as planted: FLU 10, (a) 3, (b) 1, (b4) 2, ldc 1, stc 1. Two of the (a) hits are the back-to-back
  same-rs1 pairs, whose second op is itself a reader.
- **Static census of the B5TL1 images** ((a) as a share of FLU sites): gcc 8.2 %, perlbench 10.5 %, mcf 13.1 %, nab
  10.5 %, lbm 12.4 %, xz 11.6 %, imagick 9.1 %, x264 10.3 %. The runtime lane's own census reads 12-17 % under its
  definition.
- **Checks:**
  - every B5 command's per-PC sum over its image equals lbcount2.py's image count for that command, exactly;
  - the shift is 1;
  - every leaf base maps every PC to one ELF offset.
  If any fails, the F1 rows are not read. The instruction-count rows stand on their own.
- **No values are predicted.** It is a census. rtl's per-op costs turn it into a ceiling afterwards.

**The driver bound** is 43,200 s, not 36,000 s, for the two added stages and the finer capture. It was set at launch and is recorded here before the boot takes the lock.
