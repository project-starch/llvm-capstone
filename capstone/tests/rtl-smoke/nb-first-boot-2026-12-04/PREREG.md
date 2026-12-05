# nb-first-boot-2026-12-04: the first-boot kit of nb-full and nb-spatial (PREREG)

*rtl lane, 2026-12-04. Written and pushed before any board run on either seal. The record and the build keys are in
`capstone/docs/plans/2026-12-04-next-bitstream-eb0.md`; the runtime lane's campaign PREREG is
`b5b2-nb-campaign-2026-12-04`.*

## Seals

| tree | capstone-ariane | bitstream sha256 | first-boot set graded here |
|---|---|---|---|
| nb-full | 8b8bb0ae8 | 1634c7333632343018c9f90ed5657fd85e146099950222e7c2a499ad5c5f1ad6 | sublet-life, b5b2-f1hazard, b5b2-f2ldc, b5b2-auipcgp-smoke |
| nb-spatial | 282cbfa6b | c3cb992340164ae8f9c1278c306a695d6d28c593bb0e1f8062079bc70c1856d3 | the same four |

This is the runtime lane's minimum set, without the k probe. ik-probe has its own kit and grader:
`ik-probe-bare-2026-12-04` (lane land/rtl-ikprobe 7c878b9de413). Its `seals.json` already carries 8b8bb0ae8 and
282cbfa6b at 64 bytes, so run `grade-ik-probe.py <session> 8b8bb0ae8` (or `282cbfa6b`). On a 64-byte seal the
C24 band is [384, 416].

`images/` holds 19 images: these four, plus CRVC x4, sstc-board, crevx1-4, crevwin-w0/1/2/4/7 and ik-probe.
- Only the four above are graded by this PREREG.
- The others get their expected vectors in a later commit, pushed before any of them runs.
- An image with no entry in `expected-vectors-<tree>.json` is refused by the grader.

## The images

All four are byte-identical to `gap-batch-bare-2026-12-03`'s images: the same sha256 (SHA256SUMS) and the same `.rec`.
So the board lane's gap-kit runner prechecks apply unchanged.

| image | sha256 (16) | board_rec | SR |
|---|---|---|---|
| sublet-life | ecbfe9171c0dbbbf | 0x80003200 | 35 |
| b5b2-f1hazard | 52d762b8ed5ebc2a | 0x80005000 | 15 |
| b5b2-f2ldc | 79ca213659b07f29 | 0x80005000 | 9 |
| b5b2-auipcgp-smoke | 4bbd893fa6afc023 | 0x80005000 | 6 |

Order: sublet-life first, as the control, then the other three as listed.

## Expected vectors (machine-readable: `expected-vectors-8b8bb0ae8.json`, `expected-vectors-282cbfa6b.json`)

The vectors come from image sims of this kit's ELFs, as silicon runs them (no sim mint, S12_MEM_DELAY 12,
time_out 20,000,000). Each was read from the recorder area of the retirement trace (board-vector method).
- nb-full: nbf-wt `.sup/kitnbf`, rtl 8b8bb0ae8, dirty=no.
- nb-spatial: nbs-wt `.sup/kitnbs`, rtl 282cbfa6b, dirty=no.

**Both trees read their gap-batch column exactly:** nb-full = 8cce17865's, nb-spatial = 56a2b305f's.
- That holds for every position of all four images, including the class-U positions as simulated.
- Within the set, only sublet-life differs between the two trees: positions 4, 7, 11, 12, 15-18, 21-24, 26 and 35.

**Class U, by writer** (positions not graded):
- **nb-full, sublet-life: positions 25-34, the sibling column's set.** The lifetime unit's simulation write trail
  (`SLU-W` lines, 36 of them) writes pool idx 2, 3, 4 and 5 and the two header rows, and nothing else.
  - Slots 6-9 (positions 27-34) have no writer.
  - Slot 5 (positions 25-26) is written and reads exact in sim. It stays U so the grading equals the sibling's.
  - The diff from 8cce17865 to 8b8bb0ae8 in `capstone_sublet_life.sv` is the CRVC KILL path (+147 lines). It writes
    only members of the operand's run.
- **nb-spatial, sublet-life: positions 15-34, all twenty pool quadwords,** as 56a2b305f (gap kit Amendment 1).
  - ex_stage.sv:2076 instantiates `capstone_sublet_life_stub`, which writes nothing.
  - The image sim prints 0 `SLU` lines, where nb-full prints 36 `SLU-W` lines.
- The other three images: every position is class E.

## Grading (`grade-nb-kit.py <session> <tree>`)

The grader reads `<session>/<image>/uart.txt` or the bare runner's `<session>/NN-<image>/uart.txt`.
- **VOID:**
  - the control has no capture, an SR / SV count off, or any class-E position off;
  - or the control equals the OTHER tree's column (wrong bitstream resident).
- **NO DATA -> VOID from there:** a later image has no capture, or its SR / SV count is off. This is the ordering rule.
- **FAIL:** any class-E position off in f1hazard, f2ldc or auipcgp-smoke.
- **PASS:** everything else.

Exit codes: 0 PASS, 1 FAIL, 2 VOID.

**Expected PASS lines:** `NBK 8b8bb0ae8 PASS (4 images)` and `NBK 282cbfa6b PASS (4 images)`.

**Prediction:** PASS on both seals.
- Every class-E value is the one the gap batch read on silicon on its own seals (gbF, gbF2, gbS2, gbS3).
- The merge onto eb0eed044 with the 64-byte I$ and CRVC moved none of them in simulation.
- A FAIL is a value difference between simulation and silicon on the new seal.

**What the control cannot tell:** nb-full's control column equals gbF's, and nb-spatial's equals gbS's. The control
separates Full from +Spatial, but not a next-bitstream seal from its gap-batch predecessor. Two other checks do that:
- the runner's resident-name readback;
- ik-probe's line-width band (C24 misses per rep in [384, 416] at 64 bytes, against [1536, 1600] at 16).

## Controls fired (before any run)

- `grade-selftest.py`: 22 synthetic cases, SELFTEST PASS. They cover:
  - exact in both layouts;
  - an E position off -> FAIL;
  - a U position off -> PASS;
  - the control's E position off -> VOID;
  - a missing image -> VOID;
  - an SR off -> VOID;
  - the control not first;
  - each tree's capture graded as the other -> VOID;
  - gbS-style pool quadwords -> PASS on nb-spatial and VOID on nb-full.
- The board's real gap-kit captures (`<mnt-hdd>/capstone/b5b2linux/gb*-bare`, raw, uncommitted) graded both ways:
  - gbF-b1-20261203T1628 and gbF2-b3-20261204T0422: PASS as 8b8bb0ae8, VOID as 282cbfa6b;
  - gbS-b2-20261203T1628, gbS2-b2-20261203T1712 and gbS3-b1-20261204T0653: PASS as 282cbfa6b, VOID as 8b8bb0ae8.

## Amendment 1 (rtl lane, 2026-12-04): the full list, before any of its images runs

The other 15 images now have entries in the JSON files. This is the runtime lane's full list where time allows:
- nb-full: + the CRVC four, sstc-board, ik-probe, crevx1-4 and crevwin-w0/1/2/4/7 (19 images in all);
- nb-spatial: + the CRVC four, sstc-board and ik-probe (10 images).

The minimum set above, its rules and its expected PASS lines do not change. With no image named, the grader still
grades only the minimum set.

### The images

All but the CRVC four are byte-identical to their sibling kits' images (sha256 compared against their SHA256SUMS):
crevoke-sstc-exp-2026-12-01 for sstc-board, crevx1-4 and crevwin-*, and ik-probe-bare-2026-12-04 for ik-probe.

| image | sha256 (16) | board_rec | SR | trees |
|---|---|---|---|---|
| crvc | 99b30442d10b31f7 | 0x8000c000 | 5 | both |
| crvc-sret | 8e501ceef3965d78 | 0x8000c000 | 5 | both |
| crvc-off | 481371a967a7dd68 | 0x8000c000 | 5 | both |
| crvc-smode | 4edd3e40eba5fb92 | 0x8000c000 | 5 | both |
| sstc-board | b91a982d912c1458 | 0x80003000 | 3 | both |
| ik-probe | a4eb7a88ad04eb36 | 0x800130c0 | 21 | both |
| crevx1 | ba33d6fcb8884b82 | 0x80007000 | 15 | nb-full |
| crevx2 | 4ee5fda99421710f | 0x80007000 | 15 | nb-full |
| crevx3 | 5a067d55e0176e5e | 0x80007000 | 15 | nb-full |
| crevx4 | afae103d43ad3170 | 0x80007000 | 15 | nb-full |
| crevwin-w0 | 14c9deb2217adf23 | 0x80008000 | 21 | nb-full |
| crevwin-w1 | cec36f7dd8f741f4 | 0x80008000 | 21 | nb-full |
| crevwin-w2 | d77773bee984e45a | 0x80008000 | 21 | nb-full |
| crevwin-w4 | a499d5c31dff1f6b | 0x80008000 | 21 | nb-full |
| crevwin-w7 | 3c46481729c3b674 | 0x80008000 | 21 | nb-full |

### Expected vectors

They come from image sims of this kit's ELFs, as for the minimum set (S12_MEM_DELAY 12, rtl dirty=no, recorder area
of the retirement trace), with a time_out per image: 4,000,000 (CRVC, crevx, crevwin), 8,000,000 (ik-probe) and
20,000,000 (sstc-board). In every run the recorder's count was written and all SR values with it.
- nb-full: nbf-wt `.sup/kitnbf` (crvc) and `.sup/kitnbf3` (the other 14).
- nb-spatial: nbs-wt `.sup/kitnbs` (crvc, crvc-sret, crvc-off) and `.sup/kitnbs3` (crvc-smode, sstc-board, ik-probe).

What they read:
- **CRVC, both trees:** default and CV_SRET `0x0 0x3 0x2 0x40 0x1`; CV_OFF `0x0 0xa 0x2 0x0 0x0`; CV_SMODE
  `0x0 0xa 0x2 0x0 0x1`. These are the vectors `tests/b5b2-crvc.S` pre-registered on 2026-11-26, exactly.
  - The negative column is eb0eed044, the base without CRVC (comb-wt `.sup/kiteb0`): default and CV_SRET
    `0xd7 0x32 0x2 0x0 0x0`, CV_OFF `0x0 0xa 0x2 0x0 0x0`, CV_SMODE `0x0 0xa 0x2 0x0 0x0`.
  - So the default, CV_SRET and CV_SMODE images separate a CRVC seal from one without it. CV_OFF reads the same on
    both, as it must.
- **sstc-board, both trees:** `0x600d 0xd 0x1`.
- **ik-probe, both trees:** identical vectors, C24 384 misses per rep (the 64-byte band); the row is in
  ik-probe-bare-2026-12-04's PREREG (lane land/rtl-ikprobe 43a99dea5436).
- **crevx1-4, nb-full:** equal to eb0eed044's exkit4 vectors (crevoke-sstc-exp PREREG #3-#6) at every E position.
  They differ only at p2, the cycle count, which is class R: crevx1 and crevx2 0xf67 (eb0eed044 0xfd1), crevx3
  0x1006 (0x1072), crevx4 0x13b (0x11c). p3 and p6 read eb0eed044's values.
- **crevwin-*, nb-full:** equal to eb0eed044's vectors at every position, the stop-dependent ones included.

### Rules per image (in the JSON, `rule_basis` names the source of each)

- CRVC: every position E.
- sstc-board: p1 and p2 E; p3 in [0x0, 0x3f] (crevoke-sstc-exp PREREG #2).
- ik-probe: the instret sums (p2, p7, p12, p17) and REPS (p21) E; C24 misses p3 in [0xc00, 0xd00] (384-416 per rep
  x 8); W24 misses p8 in [0x0, 0x20] (at most 4 per rep x 8); every other position R. P and k come from that kit's
  `grade-ik-probe.py`, which reads the same capture.
- crevx1-4: p2, p3, p6 R; the rest E (crevoke-sstc-exp PREREG #3-#6).
- crevwin-*: p3 must read 0x1, or the arm is VOID (no window was tested); p1, p8-p15, p19 and p20 E; p2 at least
  0x1; p16-p18 each 0x18 or 0x19, never 0x0; p4-p7 and p21 R (crevoke-sstc-exp PREREG #7-#11 and its `grade_w`).

### Grading the full list

- `grade-nb-kit.py <session> <tree> --all` grades every image in the JSON, in JSON order. A session that ran a
  subset, or another order, names its images in run order: `grade-nb-kit.py <session> <tree> sublet-life <image> ...`.
  The control is still first, and the ordering rule still applies: the first image with no capture ends the grading.
- An image with a rule prints `PASS (E positions exact, rules met)`, and its R positions beside the sim's values.
- **Exit codes:** 0 PASS, 1 FAIL, 2 VOID. A FAIL outranks an ARM VOID, and the final line names both.
- **Expected PASS lines:** `NBK 8b8bb0ae8 PASS (19 images)` and `NBK 282cbfa6b PASS (10 images)`.

**Prediction:** PASS on both seals.
- A CRVC FAIL that reads the eb0eed044 column means the mode is not in the resident bitstream.
- A crevwin p3 other than 0x1 is an ARM VOID, a stop elsewhere is not a miss, and a live (0x0) p16-p18 is a FAIL.

### Controls fired (before any run)

`grade-selftest.py`: 59 cases, SELFTEST PASS. The 37 new ones fire each rule both ways:
- the range edges (sstc p3 0x3f PASS, 0x40 FAIL; ik C24 416 per rep PASS, 1,538 FAIL; ik W24 0x21 FAIL);
- R positions moved (ik cycles, crevx cycles / walks / L1D, crevwin-w7 at another stop) PASS;
- E positions off FAIL (ik instret, crevx2 p4, the crevx4 checksum, crevwin p12, crvc-smode p5, the eb0eed044 CRVC
  vector);
- crevwin p16 live and p2 = 0 FAIL; two windows ARM VOID; an ARM VOID plus a FAIL exits 1;
- a missing image under `--all` VOID; an image with no entry for the tree refused;
- with no image named, a CRVC miss is not graded (the minimum set stays the default).
