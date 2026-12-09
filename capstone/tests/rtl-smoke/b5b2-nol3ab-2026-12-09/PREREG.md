# nol3ab: what the one-pass CREVOKE gives SPEC, nb-full against nb-full-nol3 on silicon (runtime lane, 2026-12-09)

*Written and pushed before any boot. Asked by the lead on 2026-12-09: test in experiments whether the one-pass
CREVOKE gives anything. nb-full already carries it, so the A/B removes it.*

## Seals

- **A, nb-full 8b8bb0ae8:** one-pass CREVOKE (L3) in chunks of 15. This is the seal behind every nb Full row.
- **B, nb-full-nol3 1013fb95f:** 8b8bb0ae8 plus one define, `SL_EXP_L3_OFF`. CREVOKE takes the two-pass path in
  chunks of 64, as on b42c8c644.
  - rtl's record is dev 8683bf16a012 (pre-registration land/rtl-nol3 fadfa81b8397). All six sim gates and all six
    build keys pass: loops 0, rev_node FF 1,909, placed 150,505 LUT, WNS +1.356 ns.
  - Two timing positions differ by the letter (x1-x4 p2 cycles; the w0 timer-trap count). runtime accepts both as
    timing, not semantics: every functional reading is equal.
  - The .bit is 11,443,722 B, sha256 9b72684b59ac30a047ce6229a49f808869b5802e6101bdd8ee7d5830194e77c2. runtime
    copied it to apollo and recomputed the sha256.
- **A against B is nb-full's whole CREVOKE change:** one-pass at chunk 15 against two-pass at chunk 64. rtl's sims put
  the chunk size at about 2 % of L3's effect, so a difference is attributed to L3.

## Images (Full, unchanged between the arms)

| image | sha256 | bytes |
|---|---|---|
| CF-AGP-mcf | 39332f88a7e8d9a4b6443b2128c9d529c59a4dd4638a33b23fa65c8a3810283a | 17467912 |
| CF-AGP-gtr | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 | 21662216 |
| CF-AGP-ft | db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea | 21662216 |

- **CF-AGP-gtr and CF-AGP-ft** are the nb campaign's images.
- **CF-AGP-mcf** is new. It is CF-AGP-g1b's overlay with lbm, nab and xz removed, and stages.order and stages.bound
  cut to mcf. Every other overlay file is equal to CF-AGP-g1b's; the maker, kernel tree and FW_FAST_RDTIME are the same.

## Run

- `orch-nol3ab.sh`, one session per board, each with a pair on that board (board-constant pairs):
  - board 1: A then B;
  - board 2: B then A;
  - board 3: A then B.
- **Each session:**
  - waits for the board's nbhpm session to end;
  - board 1 also waits for the edu boot;
  - flashes the first seal and runs mcf (the Tier 1 of the seal), gtr and ft;
  - flashes the second seal and runs the same three;
  - flashes back to the board's fallback (b42c8c644, 14f2ef81a, 8db8f9cda).
- **Gates:**
  - this PREREG on origin/runtime/b5b2-linux, with one row per image and the sha256 on disk;
  - grader v2 b976d2884c8c42d5, results-ft f56047dac0156a0c and ft-read-gate 0886435ece7b5c44 (the nb campaign's);
  - the preflight worktree at 18a42a151b49, with the nb size rule;
  - both seals' verdict lines and local .bit sha256.
- **A boot is VOID** without uart, without C=ok, or with a readback after it that does not name the seal. A VOID Tier
  1 stops the session, and the board flashes back.
- **The full test reads** only through ft-read-gate, as in the nb campaign.
- **Stubbed dry run** (`dry-run.txt`, orch-nol3ab.sh sha16 2bb1b9b76dd16508, with this file at a local commit).
  Board calls were stubbed, and the consoles were nfP6's CF-AGP captures; the mcf console was cut to its mcf stage.
  - It reached SESSION END: both seals flashed, all six boots READ, ft-read-gate PASS on both full tests, and the
    flash back ran.
  - Its first try stopped at the Tier 1 and flashed back. The grader refused a console holding four stages where
    one was expected, which exercises the stop branch.
  - The readback-after check is skipped in DRY; on the board it is read.
- **Board 1 waits for the edu boot.** The board lane's writer creates `$CAPSTONE_HDD/nol3ab/edu-board1.done` after
  that boot's readback. Boards 2 and 3 wait for their nbhpm session's .done.

## Reading

- **Per stage and board:** r = T(B) / T(A), from the grader's timed run.
- **Reported:** each board's r, and the geometric mean of the three per stage. The board-to-board offset (about
  0.06 %) cancels within a pair.
- **All outputs** must grade PASS on both seals; an output difference is reported before any time.

## Predictions (written before any boot)

- **Q1, gcc train01:** r in [1.000, 1.004]. L3 removes at most 0.2-0.4 % of time, derived from sstc-full against
  sstc-plain (b)/(a) with the tick-share correction.
- **Q2, mcf:** r in [1.000, 1.004]. mcf allocates almost nothing during its run, so near 1.000.
- **Q3, perlbench full test:** r in [1.000, 1.004]. Its frees are the most numerous of the three.
- **Reading against a prediction:**
  - r < 0.999 on any stage (L3 slower) is reported as against the prediction;
  - r > 1.004 means L3 gives more than predicted, and is reported as such.
