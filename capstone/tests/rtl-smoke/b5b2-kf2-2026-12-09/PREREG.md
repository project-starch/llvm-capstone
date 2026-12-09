# kf2: the kernel syscall fast paths (0022) on the stages above 1.30, nb-full, lp64d images (runtime lane, 2026-12-09)

*Written and pushed before any boot.*

## Why

- **The lead's decisions, 2026-12-09:**
  - re-test the levers an audit found rejected too early;
  - prefer the levers that improve the stages above 1.30 Full/Plain: mcf 1.343, gcc train01 1.326, perlbench full
    test 1.301.
- **The earlier test.** 0022 (b5b2-kfast-2026-12-04) was read only on stages that were not expected to move. Its
  syscall-heavy target (x264w) was withdrawn, and the perl full test was never run.

## Arms

- **Seal:** nb-full 8b8bb0ae8.
- **A (base):** the lp64d images CF-LPD-gtr and CF-LPD-ft (b5b2-lpd-2026-12-09, PREREG 4d3434cd4f76).
- **B (0022):** the same overlays on the 0022 kernel.
  - gtr is made by trapk/kfast-final, which is fpga-final + 0022 (nine files; .config equal).
  - ft is made by the kcf loader-kernel tree + 0022. The patch applied with no fuzz.
- **Twin replays of B pass:**
  - gcc grades PASS;
  - the full test passes ft-read-gate with test.out d9e88cdc, the campaign's.
- **Plain needs no change.** 0022 touches only Sublet and kernel-context paths (the audit read all nine files).

| image | sha256 | bytes |
|---|---|---|
| CF-LPD-gtr | c6966fe4236daf1a6ce87dbb1efdef68f0fbaff77239707f554031c3042c80a7 | 21662216 |
| CFK-gtr | df21902ad1c9843f9c6a6ce4ea84fbd32bf68d3238f66f6588f2780883aa76f3 | 21662216 |
| CF-LPD-ft | f924a90ddffcc622b5357c06584164d22c7b4db2b2f4804e54e326414d94f4b0 | 21662216 |
| CFK-ft | 0e7d7a6c4070c2a4ba414ddd3759e2f6d543eb187304cbd38d5067af8510097e | 21662216 |

## Run

- **`orch-kf2.sh`:** on one board, gtr A/B, then ft A/B, in the session's order (AB or BA).
- **Sessions:** after each board's Sstc probe (sstchpm) and BEFORE the lp64d campaign on that board. The lead asked on
  2026-12-09 to prefer the levers that move the stages above 1.30, and lp64d mainly moves nab. Order per board:

  | board | order |
  |---|---|
  | 1 | AB |
  | 2 | BA |
  | 3 | AB |

  That gives N = 3 board-constant pairs.
- **Gates:** grader v2 b976d2884c8c42d5, results-ft f56047dac0156a0c, ft-read-gate 0886435ece7b5c44, preflight
  18a42a151b49, the seal line, and the rows above.

- **A and B differ only in the kernel.** Both overlay.cpio files are byte-identical. The payload makers differ only in
  the kernel tree (W=fpga-final against W=kfast-final, and the kcf tree against kcf + 0022 for ft).
- **Stubbed dry run:** dry-b2-BA.orch.txt, BA order, all four rungs READ, the ft gate PASS on both ft rungs, and the
  session ends with the fallback seal resident.

## Reading

- **Per stage and board:** r = T(B) / T(A). For the full test, T is the full-test time read by results-ft.
- **Reported:** each board's r and the geometric mean of the three. The effect on Full/Plain is r applied to the nb
  row.

## Predictions (written before any boot)

- **perlbench full test:** r in [0.985, 1.000]. test.pl spawns child perls, so syscall and exec paths run often.
- **gcc train01:** r in [0.997, 1.001].
- **Adoption rule:** 0022 lands only if no stage has r > 1.002, and perl's r ≤ 0.998 on at least 2 of 3 boards.

(The committed make-payload-ft.sh is the one that built CFK-ft, with account paths replaced by CAPSTONE_HDD / CAPSTONE_REPO_ROOT.)
