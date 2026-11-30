# b5b2-plain-campaign-2026-11-28: RESULTS (interim, 2026-11-30)

The Plain arm on rvbase 8db8f9cda (PREREG.md, 932491ce4360; Amendments 1-3). Every row graded by the runtime lane
from its own capture: grade-spec-chain-v2-plain.py (SPEC_STAGE_ROOT = the overlays' stage-root), the per-stage time
recomputed from the uart's `@@SPEC-END ... up0 up1`, and every output hash compared with the Plain twin replay's and
with the campaign's CF twin (twin-camp.json). The compare fires: on x264 it lists the three files predicted to differ.
Uarts are not committed; each row cites its sha256 prefix.

**Interim:** board 2's session is complete; board 1's long boots read nothing (Amendment 3, ISSUES I-18) and rerun
on board 2. N is 3 for the short stages, 2 for g1b's four, 1 for x264.

## P3: the Plain kernel boots on rvbase

Holds on board 2 (12 of 12 boots) and on board 1 (PLM-g2i read; its three long boots ran for 1-9 h before stopping):
`Run /init`, `ok` then `control plain-smoke rc=7`, no `oops`, `BUG:` or `Kernel panic` line.

## Session plm-b2-20261128T0759, board 2

| boot | image | uart | stage times (s) |
|---|---|---|---|
| 01 | PLM-g3 | b16b0828 | gcc 3.34 |
| 02 | PLM-g2i | 3707e509 | imagick 9.72 |
| 03 | PLM-g4mk | e8d6a3c7 | perlbench 230.41 |
| 04 | PLM-g3 | 049530c5 | gcc 3.33 |
| 05 | PLM-g2i | 869347cb | imagick 9.72 |
| 06 | PLM-g4mk | d052121a | perlbench 230.29 |
| 07 | PLM-g3 | 40db797c | gcc 3.33 |
| 08 | PLM-g2i | fd6f1084 | imagick 9.73 |
| 09 | PLM-g4mk | adfb2492 | perlbench 230.58 |
| 10 | PLM-g1b | 11f68e6f | lbm 960.09, nab 628.42, xz 4,415.35, mcf 4,641.99 |
| 11 | PLM-x264b | 17b9282f | x264 gen 2,019.40, run 31,371.50 |
| 12 | PLM-g1b | edf52f53 | lbm 959.97, nab 628.26, xz 4,414.99, mcf 4,640.59 |

Every stage rc=0, cause= 0.

## Session plm3-20261128T0834, board 1 (Amendment 2)

| boot | image | uart | reading |
|---|---|---|---|
| 01 | PLM-g2i | 68157fd2 | imagick 9.73 (not in the means: board 2 carries the N) |
| 02 | PLM-x264b | 73e0428d | NO READING: silent from uptime 3,639.87 s, inside x264's run (gen 2,019.31) |
| 03 | PLM-g1b | e35646f9 | NO READING: lbm 959.89, nab 628.37, xz 4,414.05, then silent at 7,255.69 s inside mcf |
| 04 | PLM-x264b | 0c1c42d6 | NO READING: silent at 33,041.05 s (gen 2,018.82) |

The partial g1b is not used (a stage is read only from its own complete boot). Its three stages agree with board 2's
within 0.03 %.

## P1: every stage PASS, hashes equal to the Plain twin and to the CF twin

**Holds**, x264 with the caveat below.
- Every stage's hashes equal the Plain twin replay's, except x264's `log.dec` (timing).
- Every stage's hashes equal the campaign's CF twin, except x264's `BuckBunny_New.264`, its `.err` and `log.dec`: the
  three files the twin replay predicted.
- **The grader reads x264 MISS**, "1 data output differs: BuckBunny_New.264 eddbb3318627f3b0". Its X264_REF is the
  Capstone twin's stream, which is malformed (campaign RESULTS, the x264 retraction, dev 59f229e2579d). Plain's
  stream equals the Plain twin's; a full decode of it is owed (the compiler's FULL1).

## P2: Plain below Full CF on every stage

**Holds** on all eight. CF is the campaign's mean (b42c8c644, boards 2 and 3 for the long stages).

| stage | Plain mean (range) | CF mean | CF / Plain | +Spatial / Plain |
|---|---|---|---|---|
| gcc (t1.c) | 3.333 (0.01) | 5.547 | 1.664 | 1.647 |
| imagick | 9.723 (0.01) | 11.213 | 1.153 | 1.152 |
| perlbench (makerand) | 230.43 (0.29) | 277.61 | 1.205 | 1.213 |
| lbm | 960.03 (0.12) | 1,015.57 | 1.058 | 1.057 |
| nab | 628.34 (0.16) | 727.43 | 1.158 | 1.152 |
| xz | 4,415.17 (0.36) | 4,694.83 | 1.063 | 1.062 |
| mcf | 4,641.29 (1.40) | 6,367.27 | 1.372 | 1.300 |
| x264 run | 31,371.50 (N=1) | 32,819.30 | 1.046 | 1.043 |
| **geometric mean** | | | **1.201** | **1.191** |

- The paper's P1 figures are 1.087 (Full) and 1.075 (+Spatial). The per-row comparison and what it does not establish
  are in the measurements doc (dev cb218cfd3f87, 17b59c70e280).
- Plain's range as a share of its mean (script): gcc 0.30 %, imagick 0.10 %, perlbench 0.13 %, lbm 0.01 %, nab
  0.03 %, xz 0.01 %, mcf 0.03 %. (The first version of this line said "at most 0.03 % on every stage", which held
  only for the four long stages.)
