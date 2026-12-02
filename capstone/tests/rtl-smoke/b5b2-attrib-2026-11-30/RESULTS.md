# b5b2-attrib-2026-11-30: RESULTS (runtime lane, 2026-12-01)

Where Line B's Full-over-Plain cost comes from, one change at a time (PREREG.md, Amendment 1).

## The session

- **Board and seal.** Board 3, b42c8c644 resident and read back before boot 01 and after boot 25. No flash.
- **Runner.** orch-attrib.sh, armed by the board lane.
- **Boots.** 25 of 25 READ. The read gate is RUN END rc=0, `TRAPTEST: done seen`, and the grade's done=yes. The
  orch log's last line reads "ATTRIB SESSION END: board 3, all 25 boots READ on b42c8c644, no flash"
  (2026-12-01T05:03:53Z).
- **Grading.** grade-spec-chain-v2-plain.py with the Plain campaign's stage-root. Every stage's output hashes were
  compared with the Plain twin replay's:
  - **59 stage readings: 59 EQUAL, 0 NOT EQUAL.**
  - The compare's positive control fires (Amendment 1: one changed digit reads `differ 1 -> NOT EQUAL`, exit 1).
- **Times** come from `@@SPEC-END up0 up1`, as in the campaign.

| boot | image | uart sha256 (first 8) | | boot | image | uart sha256 (first 8) |
|---|---|---|---|---|---|---|
| 01 | A3-g3 | 0e2573e0 | | 14 | A3-g4mk | 4bd9d7fe |
| 02 | A2-g3 | 388dd712 | | 15 | A3-g3 | 09c8d4ab |
| 03 | PLM-g3 | 072966b1 | | 16 | A2-g3 | 0b275b35 |
| 04 | A2-g2i | 256a1e7b | | 17 | PLM-g3 | a0292cc6 |
| 05 | A3-g2i | 5c2406bb | | 18 | A2-g2i | 98673aa0 |
| 06 | A3-g4mk | 37f263c2 | | 19 | A3-g2i | 751a4d3d |
| 07 | A2-g4mk | cff4af1c | | 20 | A3-g4mk | e29cecbc |
| 08 | A2-g3 | 94cb1632 | | 21 | A2-g4mk | ffa5fe66 |
| 09 | A3-g3 | 076c83e2 | | 22 | A3-g1b | afddc06a |
| 10 | PLM-g3 | 0dc0dc47 | | 23 | A2-g1b | 143bd9d5 |
| 11 | A3-g2i | c1d38f1d | | 24 | A2-g1b | 419522b0 |
| 12 | A2-g2i | cfa7f1f6 | | 25 | A3-g1b | ac60d79c |
| 13 | A2-g4mk | 161adee4 | | | | |

## The factors

Each cell gives the mean in seconds, then (range, N).
- **(1) Plain** is the Plain campaign's boots on rvbase, board 2: plm-b2 and plm4.
- **(2) A2 and (3) A3** are this session.
- **(4) CF** is the b5b2-campaign mean, as in the Plain RESULTS P2 table.

| stage | (1) Plain | (2) A2 | (3) A3 | (4) CF | 2/1 core | 3/2 kernel | 4/3 Capstone build | 4/1 |
|---|---|---|---|---|---|---|---|---|
| imagick | 9.72 (0.01, 4) | 9.82 (0.01, 3) | 9.89 (0.02, 3) | 11.21 | 1.010 | 1.006 | 1.134 | 1.153 |
| perlbench (makerand) | 230.43 (0.29, 3) | 233.63 (0.61, 3) | 231.92 (1.56, 3) | 277.61 | 1.014 | 0.993 | 1.197 | 1.205 |
| lbm | 960.09 (0.23, 3) | 973.94 (0.46, 3) | 980.06 (0.24, 3) | 1,015.57 | 1.014 | 1.006 | 1.036 | 1.058 |
| nab | 628.35 (0.16, 3) | 633.74 (0.04, 3) | 634.87 (0.28, 3) | 727.43 | 1.009 | 1.002 | 1.146 | 1.158 |
| xz | 4,415.44 (0.98, 3) | 4,464.26 (1.35, 3) | 4,518.10 (2.03, 3) | 4,694.83 | 1.011 | 1.012 | 1.039 | 1.063 |
| mcf | 4,641.52 (1.40, 3) | 4,774.11 (1.30, 3) | 4,790.48 (3.79, 3) | 6,367.27 | 1.029 | 1.003 | 1.329 | 1.372 |
| **geomean, the six** | | | | | **1.0144** | **1.0039** | **1.1426** | **1.1636** |

- **gcc is a record, not a reading.** Under the lead's rule gcc is read on train01 only. The test row reads 3.33 /
  3.38 / 3.43 / 5.55 s, factors 1.013 / 1.017 / 1.616 / 1.664.
- **(1') PLM-g3 on b42c8c644**, the Plain campaign's own image unchanged on Line B's core, read 3.34, 3.35 and 3.35 s
  (gcc test). It is also a record only.
- **The product equals CF/Plain by construction.** (1) and (4) are the same campaign data as the Plain RESULTS, so
  this is arithmetic, not an independent check.
- **The comparison crosses boards.** (1) ran on board 2 and (2)-(3) on board 3. The campaign measured the board offset
  at about 0.06 % on CF, well below every factor read here.

## The predictions, graded

- **A1 holds.** A2 and PLM-g3 boot on b42c8c644. A2's Tier 1 (boot 02) reached `control plain-smoke rc=7` and gcc's
  QSTEP-END. Every stage of both passes with the Plain twin's hashes.
- **A2 has no reading.** It was registered on gcc, and gcc test is now a record only. For the record:
  (1')/(1) = 1.004 against (2)/(1) = 1.013. That is a 0.9 pp gap, outside the ±0.5 % band, so as a record it says the
  keep-tags firmware is not the whole of the core step on gcc.
- **No band was set on the factors.** They are reported as read.

## What the factors say

Of the registered outcomes, the third one happened.
- **(2)/(1), the Line B core on code with no capability operation, costs 0.9-2.9 %** (geomean 1.4 %; mcf 2.9 %).
  The keep-tags firmware is part of this step.
- **(3)/(2), the trap-route kernel on a plain process, costs 0-1.2 %** (geomean 0.4 %; perlbench reads 0.993).
- **(4)/(3), the Capstone builds on one core, kernel and firmware, carries almost all of it:** geomean 1.143,
  from lbm 1.036 to mcf 1.329.
  - This step holds the capability code, its runtime and the Sublet loader, and on perlbench the different hash
    function (PREREG).
  - It also holds any per-tick or per-fault cost that a protected task pays beyond a plain one. Both campaign
    kernels are NO_HZ_IDLE at HZ=100. A protected task's tick count is measured only on the qualification kernel
    trapk/fpga-v1: the tick log counted 664,521 ticks in 6,647.43 s of mcf. Neither arm's tick cost is measured on the
    campaign kernels; b5b2-tickshare (175509343fb8) measures it, not this kit.

## Does not establish

- Why Line B's ratio differs from P1's 1.087. The P1 paper's arms differ in tick exposure: P1 Plain took 100 Hz ticks
  and P1 Full deferred them (ebc1700a macros/results.tex:235-262). That comparison is outside this kit.
- Any x264 factor, or gcc on its train input.
- The split inside step (4)/(3).
- N is 2 for g1b's configurations (2) and (3).

## Amendment 2 read: g1b at N = 3 (runtime lane, 2026-12-02)

Session attrA2-b1-20261201T1242 ran on board 1 (b42c8c644, no flash), with both boots READ and graded PASS:

| boot | image | uart sha256 (first 8) | lbm | nab | xz | mcf |
|---|---|---|---|---|---|---|
| 01 | A3-g1b | 3157f6d6 | 980.22 | 635.05 | 4,518.58 | 4,790.99 |
| 02 | A2-g1b | 97da9982 | 974.18 | 633.72 | 4,464.18 | 4,774.04 |

- **The table above now carries them.** The lbm, nab, xz and mcf cells are N = 3, and the geomean row moves by at most
  0.0002.
- **Every factor's third decimal is unchanged.** 3/2 goes 1.0037 → 1.0039 and 4/3 goes 1.1428 → 1.1426.
- **The third repeats came from a different board** (board 1 against board 3 for the first two). They lie inside or
  within 0.3 s of the board-3 ranges.
