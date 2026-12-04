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
