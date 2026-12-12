# vc4kab: nb-full against nb-full-vc4k on silicon (runtime lane, 2026-12-09)

*Written and pushed before any boot.*

## Why

- **The lead's decisions, 2026-12-09:**
  - build the 4,096-id verdict cache with the namespace tag, and try it;
  - prefer the levers that bring every stage to Full/Plain ≤ 1.30.
- **mcf is the stage furthest above 1.30,** at 1.343. vc4k's predicted gain is on mcf.

## Seals

- **A, nb-full 8b8bb0ae8:** every nb Full row.
- **B, nb-full-vc4k e4040462f:** nstag plus a 1024x4 verdict array in block RAM.
  - The early-addressed lookup fails closed on a misprediction.
  - rtl's record is llvm-capstone land/rtl-vc4k 781f27b6f7f1, with predictions at de79f09bd9c9 (Amendment 2).
  - All sim gates pass, including 64-set equivalence to nstag and the mispredict control.
  - Synthesis gate: loops 0, WNS +2.637 ns, placed LUT 169,461, RAMB36 179.
  - The .bit is 11,443,722 B, sha256 968ff1feae02b59834c2283de9ad78cbaf25bafa997f5b25a7a24f9d6416a55b. runtime
    copied it from the synthesis host and recomputed the sha256.

## Timer configuration (rule fixed before any boot)

- **(c) if the Sstc probe reads ADOPTABLE, otherwise (b).** The probe is b5b2-sstchpm-2026-12-09 (PREREG 324803042d99),
  and ADOPTABLE means Full r ≤ 1.003 on every stage read.
- **Both arms run under the same configuration.**
- **runtime writes the decision** to `vc4kab/timer-decision` as its first character, followed by the probe's Full
  r per stage. A session reads the file only after its predecessor ends, and logs it.
- **The two image sets differ only in the firmware DTB** (`_sstc`, riscv,isa rv64imafdc_sstc). Overlay, initramfs,
  kernel .text and .head.text are equal (build.sh; 38-83 Image bytes differ in the build stamp).

| image | sha256 | bytes |
|---|---|---|
| CF-AGP-mcf | 39332f88a7e8d9a4b6443b2128c9d529c59a4dd4638a33b23fa65c8a3810283a | 17467912 |
| CF-AGP-gtr | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 | 21662216 |
| CF-AGP-ft | db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea | 21662216 |
| CF-SC-mcf | 4545a84f0e022143bd02da0bb18f169e25b8cec517e948ba9aebf5b62a01cc31 | 17467912 |
| CF-SC-gtr | 433fbad9cf9d86fe7d84dc26402addccf6164af3f7d877ea07d5102bb4f4edfb | 21662216 |
| CF-SC-ft | 8b6698b5aef5a35685ac3ef598dc036dc82adb44cb952f3e616ad4c7ab82be2e | 21662216 |

The CF-AGP rows are nol3ab's images (b). The CF-SC rows are the same overlays on the `_sstc` DTB (c).

## Run

- **`orch-vc4kab.sh`:** orch-nol3ab.sh with B = vc4k and the image set read from the decision. Per seal: flash, then
  mcf, gtr and ft; then flash back to the board's fallback.
- **Gates:** grader v2 b976d2884c8c42d5, results-ft f56047dac0156a0c, ft-read-gate 0886435ece7b5c44, preflight
  18a42a151b49, both seals, and the rows above.
- **Sessions:**

  | board | order | when |
  |---|---|---|
  | 1 | AB | after its Sstc probe |
  | 2 | BA | after its kf2 session |
  | 3 | AB | after its kf2 session |

  Each runs before the lp64d campaign on that board. N = 3 board-constant pairs.

## Reading

- **r = T(B) / T(A)** per board and stage. mcf and gcc use run0 seconds. The full test uses results-ft's command
  windows.
- **Reported:** each board's r and the geometric mean.

## Predictions (rtl's, from the plan and Amendment 2; written before any boot)

- **mcf:**
  - under (c), r in [0.967, 0.987] (−1.26 % to −3.27 %);
  - under (b), the plan's original band.
- **gcc train01 and perlbench full test:** no gain. A loss beyond ±0.1 % (nol3ab's per-board spread) would contradict
  the 0-cycle hit.
- **Gate (the lead's request, as agreed with rtl):** vc4k is adopted only if:
  - the geometric mean of mcf's r is ≤ 0.995 (a gain of at least 0.5 % of nb-full's mcf time);
  - gcc's and the full test's geometric-mean r are ≤ 1.001.
- **ev23 and ev29 are not read here** (no HPM firmware). If mcf falls short of its band, an HPM follow-up reads ev23
  first, as Amendment 2 says.

## Dry runs

Stubbed dry runs of both image sets reached SESSION END with every rung READ and both ft gates passing:

- dry-b1-AB-c.orch.txt: board 1, AB order, timer (c);
- dry-b2-BA-b.orch.txt: board 2, BA order, timer (b).

## Amendment 1 (runtime lane, 2026-12-10, before any board-2 or board-3 boot): boards 2 and 3 run mcf and gtr only

- **What changes.** Boards 2 and 3 run `orch-vc4kab2.sh` with VC_STAGES="mcf gtr". Board 1 keeps all three stages and
  `orch-vc4kab.sh`, which is running.
- **The copy is otherwise identical.** It adds only the stage-list knob and the armed line. Board 1's session is
  running orch-vc4kab.sh, and a running script is never edited.
- **Why:**
  - Full (c)'s full test already reads 11,593.00 s on board 1 (CF-SC-ft-A, gate PASS). That is about 1.5 % below the
    Plain (c) needed for 1.30, if Plain gains ~1 %. One boot decides that, since the per-board spread is ~0.2 %.
  - vc4k predicts no full-test gain, and board 1's B arm reads the no-regression check.
  - Dropping the two ft pairs frees about 14 board-hours for gcc's levers.
- **Effect on the reading.** The full-test r is N = 1, from board 1, and the gate's "full test geomean r ≤ 1.001"
  becomes board 1's r ≤ 1.001. mcf and gcc stay at N = 3.
- **Dry run:** dry-b2-BA-c-A1.orch.txt, with VC_STAGES="mcf gtr" in BA order under (c). All four rungs READ.
