# nb-first-boot-2026-12-04

The first-boot kit of the next bitstream's two capability seals:
- nb-full: capstone-ariane nb-full 8b8bb0ae8, which is eb0eed044 + the gap batch + the 64-byte I$ + stage-2 CRVC;
- nb-spatial: nb-spatial 282cbfa6b, which is nb-full + the +Spatial delta.

The record and the build keys are in llvm-capstone `capstone/docs/plans/2026-12-04-next-bitstream-eb0.md`.

**Siblings:**
- `gap-batch-bare-2026-12-03`: the source of sublet-life and the three gap images, byte-identical, and of `inc/`.
- `crevoke-sstc-exp-2026-12-01`: the source of sstc-board, crevx1-4 and crevwin-*, byte-identical.
- `ik-probe-bare-2026-12-04`: the source of ik-probe, byte-identical. It has its own grader, and its seals.json names
  both seals at 64 bytes.
- nb-plain (02aef4d75) has no capability image. Its first boot is ik-probe plus sstc-board, under those kits.

**Graded now:** sublet-life (the control), b5b2-f1hazard, b5b2-f2ldc and b5b2-auipcgp-smoke on both seals.
- `PREREG.md` has the vectors, the class-U writers and the rules.
- `expected-vectors-<tree>.json` carries the same for `grade-nb-kit.py`.
- `grade-selftest.py` drives every branch of the grader.

**Graded since Amendment 1 (PREREG.md):** the full list. nb-full adds the four CRVC images (new here, built by
`build-crvc.sh` from `tests/b5b2-crvc.S`, which is the CRVC test at nb-full), sstc-board, ik-probe, crevx1-4 and
crevwin-*; nb-spatial adds the CRVC four, sstc-board and ik-probe. `grade-nb-kit.py <session> <tree> --all` grades
them. With no image named, only the minimum set is graded. The grader refuses an image that has no entry for the tree.
