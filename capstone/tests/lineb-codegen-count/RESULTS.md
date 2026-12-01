# Line B's codegen half, B5TL1 against Plain-matched, instructions per SPEC test stage on the twin: results (2026-12-01)

Pre-registration: PREREG.md, e92de56818d1, pushed before the boot.

**Line B's Full/Plain instruction ratio equals P1's.** The geometric mean over the seven non-gcc stages is
**1.0340 on Line B and 1.0359 on P1**. Neither line's codegen moved between P1 and Line B. On the twins, with the
same scope on both sides (the program's image plus any other user instructions in the window; firmware excluded):
- **the Capstone side:** B5TL1 executes what P1's Full image (FRCDKMSa3) did:
  - within 0.02 % on lbm, mcf, nab, xz and perl;
  - imagick −0.94 %, x264 −0.29 % (B5TL1 lower in the branch, load, store and caparith classes alike; cause not
    read), gcc −0.48 %;
- **the Plain side:** Plain-matched executes what P1's Plain (RVAL) did, within 0.06 % on every stage;
- **the instruction mix:** each side's 14-class vector also matches, e.g. mcf capload 3,806,755,593 against
  3,806,768,103, and mcf load (Plain) 9,032,220,821 against 9,032,237,933. So equal counts do not hide a different mix.

**What this does not settle: where Line B's time goes.** Over the same seven stages the paper's measured P1 column
reads 1.071 and Line B 1.146, but the two are not comparable as measured:
- P1's Plain paid 7.4-11.0 % in live timer ticks that P1's Full deferred;
- the paper's own tick-removed estimate for P1 Full is 1.1815 over its eight rows (measurements doc, "Line B's 1.146
  against the paper's 1.087"; transfer error at least ±0.5 pp);
- Line B's arms both take ticks, at a cost not yet measured (b5b2-tickshare).

A difference in time per instruction between the lines is therefore not yet a per-instruction cost of the core.
User CPI, kernel, firmware and data layout are not partitioned here (open questions, below).

## The boot

One boot, as PREREG.md specifies:
- trap twin qemu-crv, kernel 749fed2606e3ebca, fw-y, -m 963M;
- capmix3 at shift 4;
- every command bracketed by mark1/mark2;
- under the QEMU lock, 04:09Z to 06:38Z (8,931 s).

Eleven stages, every rc 0, none cut (no watchdog line). The reader is lbcount.py (c4/lbcount):
- it reproduces count8.py's eight stage counts exactly on spec8's LSHOFF capture;
- for a Plain-matched image it sums the static EXEC's LOAD span at 0x10000;
- for a .dom image it sums the sublet "enters" base over the ELF's span.

## Predictions

1. **The reader control: HOLDS.** B5TL1 imagick (538.imagick_r-b5) read 94,485,868, against 94,485,673 ± 3,000 (+195).
2. **The Plain path reads: HOLDS.** Every PLM command's image count is non-zero, and is at least 90 % of image + rest
   (the lowest is xz, 98.0 %).
3. **Outputs: HOLDS on every stage read.**
   - Measured commands: every PLM stage's hash set equals B5TL1's file for file, with three exceptions.
     - perlbench: test.out and test.err differ (2 of 560 files). They are natperl's test.pl outputs, not the measured
       makerand command; makerand's outputs are equal.
     - x264: the stream and x264's stderr summary differ, by design. PLM x264 writes eddbb3318627f3b0…, Plain's valid
       stream; B5TL1's is the malformed 0e453c44….
   - imagick's test_output.tga is 3f70992184b213de in B5TL1 and PLM.
   - x264-w: B5TL1's patched x264 writes eddbb3318627f3b0…. Its whole hash set (11 files) equals PLM x264's.
4. **The seven-stage instruction geomean lies in [0.95, 1.08]: HOLDS,** at 1.0340.
5. **x264 with the WORD_SIZE patch, |Δ| < 2 %: HOLDS,** at −0.0036 % (below).

By the decision rule written before the boot (≤ 1.05), codegen does not explain the 1.146. The rule's wording, "most
of the 1.146 is CPI", overreaches: what is left is time not explained by user instruction counts, and user CPI,
kernel, firmware and timer-tick time are not partitioned here. The lanes agreed (2026-12-01) to keep the per-stage
residuals as open questions and not route them to rtl.

## x264 with the WORD_SIZE patch (the lead's question A3)

| B5TL1 x264 | native image | encode instructions | stream |
|---|---|---:|---|
| unpatched (spec8 LSHOFF's boot) | f686fe9679b04d69 | 506,620,171,651 | 0e453c44… (malformed) |
| osdep-word-size.patch (this boot) | 0dcbce43a7be0d65 | 506,602,146,926 | eddbb331… (Plain's) |

- **The patch removes 18,024,725 instructions (−0.0036 %).** The bit writer's 64-bit branch replaces the branch written
  for 32-bit words.
- **The patched build writes exactly Plain's outputs.** Its hash set equals Plain-matched x264's file for file,
  including x264's stderr summary. Against the unpatched build, only the stream and that summary differ.
- **The two counts come from two boots of the same twin.** Spec8's own cross-boot offset was about 2 × 10^3
  instructions, four orders of magnitude below this difference.
- **What it means for time:** the direction of x264's time change is a slight decrease in instructions. Whether that
  shows on silicon is for the board.
- With the patch, Line B's x264 Full/Plain instruction ratio is 0.99058, against 0.99061 unpatched.
- The patch's other two checks, made earlier:
  - Plain-matched x264 rebuilt with the same patch is byte-identical to its campaign image, fe7092b29993f6e5;
  - the patched stream decodes completely and exactly (tests/x264-word-size/FULL-STREAM.md).

## Per stage

Image instructions per stage, B5TL1 against Plain-matched on the trap twin.
- B5TL1's counts are spec8-twin-count's LSHOFF boot, the same images for seven programs; imagick and gcc are this
  boot's in-boot stages.
- x264 is the encode only, perl makerand only, imagick convert only.

| stage | B5TL1 | Plain-matched | B5TL1 / PLM | Line B time F/P | time ÷ instructions |
|---|---:|---:|---:|---:|---:|
| lbm | 6,092,401,820 | 6,019,682,369 | 1.0121 | 1.058 | 1.045 |
| mcf | 26,644,261,994 | 27,363,095,987 | 0.9737 | 1.372 | 1.409 |
| nab | 7,154,811,027 | 6,275,503,172 | 1.1401 | 1.158 | 1.016 |
| xz (12 commands) | 49,619,823,268 | 49,471,360,753 | 1.0030 | 1.063 | 1.060 |
| imagick | 94,485,868 | 93,631,868 | 1.0091 | 1.153 | 1.143 |
| perl makerand | 3,094,620,533 | 2,758,002,599 | 1.1221 | 1.205 | 1.074 |
| x264 encode (unpatched B5TL1) | 506,620,171,651 | 511,420,538,915 | 0.9906 | 1.046 | 1.056 |
| gcc test | 21,709,681 | 18,156,802 | 1.1957 | 1.664 | 1.392 |
| **geomean, 7 without gcc** | | | **1.0340** | **1.146** | **1.108** |

The time column is the measurements doc's Line B Full/Plain ratios ("Line B against Plain, first readings"), to three
digits.

**The time ÷ instruction columns are not tick-matched between the lines.** Both time columns are as measured:
- On P1, the Full arm deferred the 100 Hz tick while a Sublet program ran, and the Plain arm took it. This is the
  paper's own account (res:235-262), as cited by the runtime lane; this lane did not measure it. P1's ratio
  carries Plain's ticks in its denominator only.
- On Line B, both arms take the tick.

So a difference between Line B's and P1's time ÷ instruction is not a per-instruction cost of the core until ticks
are separated.

## Against P1, from existing P1 twin captures

P1's twin: qemu55, perf/natio/images, the native route, capmix3 at shift 1. The captures are
perf/faultesc/out/s1-<arm>-<stage>/capmix.txt, 14-21 Nov, specdiff PASS.

They are read with p1count.py (c4/lbcount):
- per mark window, user instructions are everything below the kernel range and outside [0x80000000, 0x81000000), as
  faultesc/compare.py splits it;
- P1's reader counts firmware with the kernel.

So a P1 count is the image plus other user instructions in the window. lbcount.py reports the same split, and the
"÷" columns below compare like with like: Line B's image + other user against P1's user. Other user instructions are
4.9 × 10^4 to 5.1 × 10^6 per stage.

The images:
- FRCDKMSa3: the paper's Full; perl c1744e87cb2244f6, mcf fa650b98b77a1ba1.
- RVAL (plain-rv64al): the paper's Plain, PREREG Addendum 159; mcf 2d48ad97ae6009c7, perl 9304130748a03c57.

| stage | FRCDKMSa3 | RVAL | P1 F/P | B5TL1 ÷ FRCDKMSa3 | PLM ÷ RVAL | P1 time F/P (paper, as measured) |
|---|---:|---:|---:|---:|---:|---:|
| lbm | 6,092,558,902 | 6,019,744,344 | 1.0121 | −0.002 % | +0.000 % | 0.985 |
| mcf | 26,643,862,305 | 27,364,242,909 | 0.9737 | +0.002 % | −0.004 % | 1.219 |
| nab | 7,154,879,135 | 6,275,587,046 | 1.1401 | +0.009 % | −0.000 % | 1.053 |
| xz | 49,631,632,785 | 49,472,544,028 | 1.0032 | −0.020 % | +0.001 % | 1.058 |
| imagick | 95,474,920 | 93,724,414 | 1.0187 | −0.936 % | +0.003 % | 1.076 |
| perl makerand | 3,094,824,166 | 2,758,076,302 | 1.1221 | −0.005 % | −0.000 % | 1.210 (full test) |
| x264 encode | 508,110,101,034 | 511,420,639,806 | 0.9935 | −0.292 % | +0.000 % | 0.928 |
| gcc test | 21,900,726 | 18,232,258 | 1.2012 | −0.478 % | +0.061 % | 1.201 (train01) |
| **geomean, 7 without gcc** | | | **1.0359** | | | **1.071** |

P1's time column is the paper's as-measured ratio, with Plain's ticks in its denominator only (above). perl's time is
the full test (makerand + test.pl), while every instruction count here is makerand only.

Capture sha256 (first 16):

| stage | FRCDKMSa3 | RVAL |
|---|---|---|
| lbm | b6fde49d741d1e90 | 1377395c2d4e78b8 |
| mcf | b1e3e76cf93b1a6e | 8ee728e3153d06cd |
| nab | e68089e1ca15658f | 80732646a41c87f4 |
| xz | 7e496de9afdf1abb | 321cfb498679ba95 |
| imagick | 3c0e581713626bef | 9d0f98d1f9ddd706 |
| perl | d23d1f57aa570273 | 42b4a2053fc0cc47 |
| x264 | b0112c16ca66954e | 33c131b62cea1e7b |
| gcc | 5ed7a5358c859c9e | b892f814a8e4fc83 |

## The builds, side by side (read from each build's recorded compile line)

| | B5TL1 (Line B Full) | Plain-matched (Line B Plain) | FRCDKMSa3 (P1 Full) | RVAL plain-rv64al (P1 Plain) |
|---|---|---|---|---|
| compiler | llvm-c9 29027126f39b | the same binary | llvm-c9 29027126f39b | llvm-c4 98337e20 |
| optimisation | -O2 | -O2 | -O2 | -O2 |
| generic options | -fomit-frame-pointer -fjump-tables, static | -fomit-frame-pointer -fjump-tables -fno-pie, static | as B5TL1 | -fno-pie, static |
| ISA | capstone64 +c +cap-base-rvc +f +d, lp64 | rv64gc lp64d | as B5TL1 | rv64gc lp64d |
| Capstone -mllvm options | shrinkto-globals, shrinkto-end-adjust=1, direct-calls, drop-redundant-shrink(+declarations), fold-global-lo, disable-cost-per-use, memcpy-align-dispatch; SDK: gp-free, image-gp | n/a | identical to B5TL1 | n/a |
| runtime, libc | trap runtime and libc (sdk-traplean1), -DCAPSTONE_RUNTIME_TRAP=1 | musl matched-re (line-b-plain README) | sdkm13b virtual runtime and libc | musl-rv64gc-alean |

- **B5TL1's and FRCDKMSa3's mcf compile lines are identical** apart from the arm's path. The only differences are the
  runtime/libc and one define.
- **"P1's measured codegen default" is therefore already B5TL1's,** and there is nothing to apply.
- RVAL lacks -fomit-frame-pointer and -fjump-tables, and its counts still equal Plain-matched's within 0.06 % on
  every stage.

## Kernel instructions on the twin (a bound, not a measurement)

lbcount.py also reads each command's kernel instructions on the same trap kernel:
- B5TL1 (spec8's boot): lbm 614 M, mcf 1,142 M, nab 70 M, xz 9,448 M, imagick 16.9 M, perl 44.3 M, x264 4,678 M.
- Plain-matched (this boot): 536 M, 633 M, 32 M, 8,263 M, 7.5 M, 17.1 M, 2,243 M.
- In the same boot: imagick 16.9 M (B5TL1) against 7.5 M (PLM), and gcc 17.9 M against 9.3 M.

These show a protected task doing more kernel work per command on the same kernel. They do not measure the board:
- they count twin instructions, not cycles;
- the twin's tick count follows host time, so cross-boot rows mix tick counts with per-event costs;
- Plain-matched here runs on the trap kernel, not the Plain kernel.

## Open questions (not attributed)

Line B's time ÷ instruction (geomean 1.108) is above P1's as-measured 1.034, but the two are not tick-matched (above).
Against P1's tick-removed estimate the gap may vanish or reverse; that estimate is per row only to ±0.5 pp (P1 train
PREREG Addendum 162). As measured, against P1, per stage:
- mcf +12.5 %, x264 +13.1 %, nab +10.0 %, imagick +8.2 %, lbm +7.4 %;
- xz +0.5 %; perl −0.4 % (not like for like, above).

Candidates, none measured here:
- the timer-tick asymmetry of P1's arms, and the per-tick cost of each Line B arm (b5b2-tickshare);
- data layout: equal instruction counts with different allocators and libc (trap runtime against sdkm13b; musl
  matched-re against alean) can still differ in cache behaviour. capmix3 has no memory callbacks, so it cannot see
  this;
- the trap-route kernel's fault paths for a protected task;
- the core (the Sublet walker, the record table);
- the Plain arm's own kernel and firmware.

The tick-tax account first offered for mcf was withdrawn by its author (dev 43140db4af9b).
