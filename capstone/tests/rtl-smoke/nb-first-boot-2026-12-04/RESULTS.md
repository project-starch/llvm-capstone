# nb-first-boot-2026-12-04: RESULTS

*rtl lane, 2026-12-05. The pre-registration is PREREG.md: the minimum set at 0b68db84f6a9, and Amendment 1 (the full
list) at a991654610b4. Both were pushed before any board run of the images they cover.*

Every session below was re-graded here by `grade-nb-kit.py` from the raw `uart.txt`. The raw captures stay off the
repo. For each run, the runner's `chain.log` prints the image's sha256 prefix and the seal. A script checked them
against `images/SHA256SUMS`: 0 mismatches in 27 runs, and every run is on the session's own seal.

| seal | board, session | images | grade |
|---|---|---|---|
| nb-full 8b8bb0ae8 | board 3, nfP1-b3-20261204T1112 | the full list, 19 (`--all`) | `NBK 8b8bb0ae8 PASS (19 images)` |
| nb-full 8b8bb0ae8 | board 1, nfP2-b1-20261204T1112 | the minimum set, 4 | `NBK 8b8bb0ae8 PASS (4 images)` |
| nb-spatial 282cbfa6b | board 2, nsP1-b2-20261204T1112 | the minimum set, 4 | `NBK 282cbfa6b PASS (4 images)` |

- **The control** (sublet-life) is EXACT in all three sessions. It does not equal the other tree's column.
- **The minimum set: PASS on both seals, as predicted.** On nb-full it is N = 2 across boards 3 and 1.
- **nb-full's full list: PASS, as predicted (Amendment 1).**
  - All four CRVC images are EXACT: crvc, crvc-sret, crvc-off and crvc-smode.
  - sstc-board passes its rules.
  - crevx1-4 and crevwin-w0/w1/w2/w4/w7 pass every E position and rule.
- **nb-spatial's full list has no reading, and none is planned.** The campaign's Amendment 8 (runtime lane,
  5c09212babfc, on runtime/b5b2-linux) keeps nb-spatial on the minimum four. Amendment 1's spatial half (the CRVC four,
  sstc-board and ik-probe on 282cbfa6b) therefore stays a prediction without a reading. Graded with `--all`, nsP1 stops
  at `crvc NO DATA`, as a minimum-set session must.
- **Class R** (recorded, not graded; silicon value with sim value):
  - crevx1-4 p2, the cycle position: 0x48a / 0x485 / 0x4b0 / 0xc2 on silicon, against 0xf67 / 0xf67 / 0x1006 / 0x13b
    in sim. The other class R positions equal sim.
  - crevwin-*: every class R position equals sim.
  - ik-probe: its class R values are graded in the ik-probe kit's RESULTS, not here.

**nb-plain 02aef4d75** has no capability image (README). Its first boot ran under the sibling kits on board 3,
session npP2-b3-20261204T1112:
- ik-probe is AS PREDICTED (ik-probe-bare-2026-12-04/RESULTS.md);
- sstc-board passes, with time − mtime = 2 (sim 2).
