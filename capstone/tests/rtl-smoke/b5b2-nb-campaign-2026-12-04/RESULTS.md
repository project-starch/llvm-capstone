# b5b2-nb-campaign-2026-12-04: RESULTS (runtime lane, 2026-12-06)

The pre-registration is PREREG.md: the base text plus Amendments 1-13 and the Amendment 12 corrigendum. Each part was
pushed before its first boot. This file records every part, P1 through P7. Every row is at N = 3 on every arm.

**The seals.**

| arm | seal | content | key readings (rtl lane) |
|---|---|---|---|
| Full | nb-full 8b8bb0ae8 (sha256 1634c733…5ad6) | eb0eed044 + gap batch (F1-A, F2, auipcgp decode) + 64-byte I$ line + CRVC | WNS +2.512, LUT 151,801 |
| +Spatial | nb-spatial 282cbfa6b (sha256 c3cb9923…d6d3) | the same, +Spatial | WNS +0.873, LUT 142,646 |
| Plain | nb-plain 02aef4d75 (sha256 465916d4…7082) | c2733742c + 64-byte I$ line, one config line | WNS +12.328, LUT 73,251 |

The timer configuration is (b) on all three seals: the campaign DTB, without `_sstc`.

## First boots (kits)

- **nb-full**, nfP1 on board 3: the full 19-image list (Amendment 8).
  - Gate: `NBK 8b8bb0ae8 PASS (4 images)`.
  - The 15 extra images all read `NBK 8b8bb0ae8 PASS (2 images)`: CRVC x4, sstc-board, ik-probe, crevx1-4 and crevwin-w0/1/2/4/7.
  - Every later nb-full part read the minimum four PASS.
- **nb-spatial**, every part: `NBK 282cbfa6b PASS (4 images)`.
- **nb-plain**, every part: sstc-board PASS and ik-probe AS PREDICTED.
- **k:** ik-probe reads P64 12.24 cycles/refill on both 64-byte seals, against P16 18.18 on b42c8c644.
  - The prediction on k, "(P64 − P16)/6 in [0.5, 2]", MISSED at −0.99.
  - The instrument measures the exposed stall, not the refill latency. The rtl lane withdrew that reading of k and
    estimated k ≈ 0.94-0.99 by a testbench latency print (ik-probe RESULTS, dev 720006a8a42e).
- **Infra:** on nfP5's kit, one OpenOCD `load_image` timeout (120 s, no console byte). The runner's single re-run graded EXACT.

## Sessions

Every boot below reads C=ok and done=yes, with every stage graded PASS. The full test reads MISS with specdiff 1/2 and
FT-READ-GATE PASS on the protected arms, and PASS with specdiff 2/2 on Plain.

| part | session | board | boots READ (uart sha16) |
|---|---|---|---|
| nb-plain P1 | nbpP1-b1-20261204T0906 | 1 | g4mk df98454a801c6b3a, g2i 8e22a77202e3c87b, gtr 0e3aa0a74496de56, g1b 3023009c9860aae4, ft 603ea10c3e7975b3, g4mk 8270f6db664f6f8b, g2i 39c123219a32ea67, gtr 4f5324505e29bdce |
| nb-full P1 | nfP1-b3-20261204T1112 | 3 | g4mk 41d6e15660a2bd66, g2i 4f0429ffb54efaa5, gtr 4779ab1642e777cf, g1b 3a5d2116397c39c5, ft(b) 309bf3119e302f18, g4mk 8d6e24679a18d943, g2i 9cebe83f40d11de1, gtr ce795761486f4919 |
| nb-spatial P1 | nsP1-b2-20261204T1112 | 2 | g4mk 7bde45994ef177b8, g2i 25a4262142aeb8e3, gtr bc51a3828b896a61, g1b f7472673d28cde7e, ft(a) 9a927a189be26e68, g4mk 38cd49fe03e7967c, g2i 923c1e69a2bc29c4, gtr c4235fda9b613094 |
| nb-plain P2 | npP2-b3-20261204T1112 | 3 | x264b 419fd12ddf433160 |
| nb-full P2 | nfP2-b1-20261204T1112 | 1 | ft(a) ec670b5e6ebd2663, x264w 784bd752d79f7356, G-LSHOFFL-K 11598f5bf62a33c1, G-CRVCBN-K ba01292304db6fb4, G-CRVCAGP-K 0cc53735020009f8, ft-dcj 26965611cceb7234 |
| nb-spatial P2 | nsP2-b2-20261204T1112 | 2 | x264w 5eea902a09a33748, ft-dcj 17093a9f274fa05e |
| nb-plain P3 | npP3-b3-20261204T2014 | 3 | g1b fffbc301dbccc613, ft a827749f0b5fa764 |
| nb-full P3 | nfP3-b1-20261204T2014 | 1 | g1b 831492f144068fdd, ft(b) c6a957159be47ae3 |
| nb-spatial P3 | nsP3-b2-20261204T2014 | 2 | g1b cbd5275a4e04c9b8, ft(a) a68a8ae6cdcc00b5 |
| nb-plain P4 | npP4-b3-20261205T1635 | 3 | x264b dee8a078d344e840 |
| nb-full P4 | nfP4-b1-20261205T1635 | 1 | x264w fc51cb998d455ac3 |
| nb-spatial P4 | nsP4-b2-20261205T1635 | 2 | x264w 5ecdbf2ae9d3a68e |
| nb-full P5 | nfP5-b3-20261206T0210 | 3 | ft(a) 98a550e4838b6a36 |
| nb-plain P6 | npP6-b3-20261206T0226 | 3 | g4mk d8fcffdce2dfe48a, g2i 7938480c6b15a98a, gtr f0387fcae4c08425, g1b 1493c8c2f3ab42c7, ft cf58daf5a87306f0 |
| nb-full P6 | nfP6-b1-20261206T0226 | 1 | g4mk 7a7fd335def9fc25, g2i fbd940df8fa47b76, gtr bd41ecd897001cd5, g1b cd8b1f9846ed70bb, ft(b) b98a844f4cbcbc4d |
| nb-spatial P6 | nsP6-b2-20261206T0226 | 2 | g4mk 7ab02eec7f51b7f2, g2i 467e00e8bed3024b, gtr 4c9f6c10c56a7535, g1b 886b9571d6d70d54, ft(a) 37d5c9103b9946f3 |
| nb-plain P7 | npP7-b3-20261206T1217 | 3 | x264b b63b85c8da4c788c |
| nb-full P7 | nfP7-b1-20261206T1217 | 1 | g4mk c079c86cbb7349fe, g4mk 160d4ca0398b1c93, x264w 8eb96c23eb98ac94 |
| nb-spatial P7 | nsP7-b2-20261206T1217 | 2 | x264w 0528a5d5626aee6e |

**The full-test MISS is deterministic per image.** All 12 protected-arm full tests read the same output:
- makerand.out is SPEC's (539d02dc10fabf70);
- test.out is d9e88cdc9c12ac02 against SPEC's b41ee90a9ea04241, with diff hunks at lines 130 and 318 (leaky-magic.t);
- there is one cause-28 sublet fault, printed twice, at address 0x3ff7bfff58.

pc/ra/fp are identical per image:

| image | pc | ra | fp |
|---|---|---|---|
| stock (a) | 0x3ff7c01498 | 0x3ff7c34ff6 | 0x3ff7f26f90 |
| AGP (b) | 0x3ff7c01498 | 0x3ff7c32918 | 0x3ff7f168b6 |
| dcj | 0x3ff7c01780 | 0x3ff7c352de | 0x3ff7f26278 |

Only the pid differs between runs (254 or 256).

## The table: arm / Plain on the nb seals

The final-table generator (capstone/tests/rtl-smoke/b5b2-final-table, snapshot table-final-2026-12-07.md) reads every capture above. Times are in seconds.

| stage | Full (variant; N) | +Spatial (variant; N) | Plain (N) | Full/Plain | +Spatial/Plain |
|---|---|---|---|---|---|
| gcc train01 | 1,784.51 (b; 3) | 1,743.78 (b; 3) | 1,346.21 (3) | 1.326 | 1.295 |
| imagick | 10.923 (b; 3) | 10.867 (b; 3) | 9.577 (3) | 1.141 | 1.135 |
| perlbench full test | 11,901.20 (b; 3) | 11,575.11 (a; 3) | 9,144.76 (3) | 1.301 | 1.266 |
| lbm | 987.28 (b; 3) | 986.24 (b; 3) | 952.85 (3) | 1.036 | 1.035 |
| nab | 712.94 (b; 3) | 709.34 (b; 3) | 624.19 (3) | 1.142 | 1.136 |
| xz | 4,531.55 (b; 3) | 4,525.49 (b; 3) | 4,378.33 (3) | 1.035 | 1.034 |
| mcf | 6,180.01 (b; 3) | 5,849.19 (b; 3) | 4,601.92 (3) | 1.343 | 1.271 |
| x264 (run phase) | 30,788.99 (a; 3) | 30,666.05 (a; 3) | 30,506.89 (3) | 1.009 | 1.005 |
| **geomean, the paper's 8 stages** | | | | **1.1595** | **1.1419** |
| perlbench makerand (not in the geomean) | 245.99 (b; 5) | 246.61 (b; 3) | 224.02 (3) | 1.098 | 1.101 |

**Same variant.** With Full's full test on variant (a) as well (pay-kcf-1, N = 2: 12,004.83 s, ratio 1.313), Full's
8-stage geomean is 1.1608. Full / +Spatial is then 1.0166.

**Against the earlier footings.** Same generator, same 8 stages:

| | Full/Plain | +Spatial/Plain |
|---|---|---|
| paper P1 measured | 1.0864 | — |
| paper P1 tick-free | 1.1814 | — |
| Line B campaign (b42c8c644 / 14f2ef81a / 8db8f9cda) | 1.1933 | 1.1753 |
| nb seals | **1.1595** | **1.1419** |

## Predictions

**Repeats, all pre-registered.**

| amendment, part | band | readings | verdict |
|---|---|---|---|
| A9, P3 g1b | ≤ 0.5 % of P1 | every stage on every arm within 0.1 % (cross-board for Plain 1→3 and Full 3→1) | holds |
| A9, P3 full test | ≤ 1.0 % of P1 | Plain −0.07 %, Full (b) −0.11 %, +Spatial (a) +0.10 % | holds |
| A10, P4 x264 | ≤ 0.5 % of P2 | Plain −0.02 %, Full +0.07 %, +Spatial +0.09 % | holds |
| A11, P5 Full (a) full test | ≤ 1.0 % of nfP2 01 | −0.02 % (board 1→3) | holds |
| A12, P6 short rows | ≤ 0.5 % of the arm's P1 mean | 8 of 9 within 0.10 %. **Full g4mk +1.04 % (248.08 s against 245.53 s) — MISSED** | 8 hold, 1 missed |
| A12, P6 g1b and full test | ≤ 0.5 % / ≤ 1.0 % | all within 0.1 % / 0.14 % | holds |
| A13, P7 board check | two board-1 CF-AGP-g4mk boots | 244.64 and 246.16, −0.36 % and +0.26 % against 245.53 | the "single outlier" branch |
| A13, P7 x264 | ≤ 0.5 % of the N = 2 mean | Plain −0.00 %, Full −0.05 %, +Spatial −0.01 % | holds |

So board 1 does not read this image slower than board 3, and nfP6 01's 248.08 s stays in the N = 5 mean, flagged as the
one outlier. The image was identical in all five boots (sha256 83263fcb…). The outlier is not explained.

**The extra rows (Amendments 4 and 6).**
- **G-CRVCAGP-K and the KG pair, nb-full board 1, N = 1 each.** gcc train01:
  - G-LSHOFFL-K 1,797.59 (the control);
  - G-CRVCBN-K 1,772.33 (−1.41 %);
  - G-CRVCAGP-K 1,762.81 (−1.94 %).

  imagick is flat. The compiler lane graded the rows and holds them (capstone/tests/crvc-agp-gtr/RESULTS.md, dev
  6ef821d0b53f): CR1's band 1.0-3.5 % holds, and AGP over BN's band 0-2 % holds.
- **pay-kcf-dcj and pay-kcs-dcj, the stacked software lever, N = 1 each.** Each is compared with its twin on the same seal
  and board:

  | arm | makerand | test.pl | total |
  |---|---|---|---|
  | Full | +3.46 % | −0.45 % | −0.37 % |
  | +Spatial | +1.35 % | −0.32 % | −0.29 % |

  This is within perl's relink-placement band, and no gain is established. The nested lane records them
  (nested-workloads e8b5d6062a60).

## Observations

- **The 64-byte I$ line speeds Plain too.** Against the Line B Plain campaign (8db8f9cda, board 2), the nb-plain means
  read:

  | stage | change |
  |---|---|
  | perlbench makerand | −2.78 % |
  | imagick | −1.52 % |
  | gcc train01 | −2.65 % |
  | **perlbench full test** | **−8.44 %** (test.pl −8.6 %) |
  | lbm | −0.75 % |
  | nab | −0.66 % |
  | xz | −0.84 % |
  | mcf | −0.85 % |
  | x264 | −2.75 % |

  These are cross-board comparisons, boards 1 and 3 against board 2. The seal differs from c2733742c only in the I$
  line width; against 8db8f9cda it also carries the Sstc-capable base.
- **Full gains more than Plain on most rows.** For example, the full test is −10.8 % on Full (a), from 13,466.88 on the gap
  seal, against Plain's −8.4 %. So the ratios fell even though Plain got faster too.
- **The 30 % bound.** The largest nb ratio is 1.343 (mcf, Full). On Full, three rows are still above 1.30: gcc train01
  1.326, the full test 1.301 and mcf 1.343. On +Spatial none is: the largest are gcc 1.295, mcf 1.271 and the full test 1.266.

## Does not establish

- What caused nfP6 01's makerand outlier.
- Which of the nb seal's components (gap batch, I$ line, CRVC, Sstc-capable base) carries how much of the Full/Plain
  change. The nb seals carry them together. The gap seals isolate the gap batch only (b5b2-gapbatch RESULTS).
- The paper's wording on any of this. That is the lead's (see /tmp/capstone/paper-proposal-2026-12-04.md, not
  committed).
