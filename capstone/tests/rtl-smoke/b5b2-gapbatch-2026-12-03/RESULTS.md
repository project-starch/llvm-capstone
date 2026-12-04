# b5b2-gapbatch-2026-12-03: RESULTS — the Full session (runtime lane, 2026-12-04)

The pre-registration is PREREG.md (c265cffcaf4a; Amendments 1-4 up to f93bfb99882a). This file records the Full seal's
session. The +Spatial session (gbS2, Amendment 4's re-run) is pending and will be added.

## The session

gbF-b1-20261203T1628, board 1, on the Full gap seal 8cce17865 (sha256 b5ed8a1c…2e4b):
- **Flash.** FLASH-GAP 17:41:35Z read 8cce17865 back. The session ended at 03:24:35Z with b42c8c644 flashed back
  and read back.
- **First boot.** gap-batch-bare graded `GBKIT 8cce17865 AS PREDICTED: images 2-4 read the 8cce17865 column exactly,
  the control exact`. auipcgp-smoke reads `0x800042b8 0x0 0x80004000 0x2b8 0x0 0x0`, so the new decode is resident.
  The rtl lane re-graded it from the raw captures: 0 differences.
- **TAGX** (Amendment 2): AS PREDICTED, compute-bound at GAP 21. Recorded in b5b2-tagpath RESULTS (lever 1 closed).
- **SPEC boots.** All 12 READ, and every grade is PASS with the hashes equal to the campaign's.

| boot | image | uart sha256 (16) | stage times (s) |
|---|---|---|---|
| 01 | (a) CF-B5TL1-g4mk | cbc7b4b0051b4f1a | perlbench 263.83 |
| 02 | (b) CF-AGP-g4mk | 810b0aca10c4e39f | perlbench 255.66 |
| 03 | (a) CF-B5TL1-g2i | 3db9af345e760c25 | imagick 11.20 |
| 04 | (b) CF-AGP-g2i | 98d1cd793ccba37e | imagick 11.16 |
| 05 | (a) CF-B5TL1-g4mk | 67b05f94d352a8fb | perlbench 263.71 |
| 06 | (b) CF-AGP-g4mk | 6204ea7bf33527a1 | perlbench 255.28 |
| 07 | (a) CF-B5TL1-g2i | ea0dc85595e63fc0 | imagick 11.21 |
| 08 | (b) CF-AGP-g2i | 49d0af093ae4bb1b | imagick 11.17 |
| 09 | (a) CF-B5TL1-g1b | 3afa5687cde9215c | lbm 998.19, nab 720.02, xz 4,594.49, mcf 6,261.89 |
| 10 | (b) CF-AGP-g1b | 23871434cdef2bae | lbm 998.34, nab 720.23, xz 4,584.15, mcf 6,257.22 |
| 11 | (a) CF-gtr | 1706a697b0004cde | gcc train01 1,887.02 |
| 12 | (b) CF-AGP-gtr | 9bd698f4b56d238d | gcc train01 1,877.34 |

## Readings

References on b42c8c644:
- **g4mk and g2i:** the campaign's board-1 (Phase A) means, N = 3: perlbench 277.610, imagick 11.213.
**Correction (2026-12-04, runtime lane):** perlbench makerand's b42c8c644 reference was cited as 277.297 s "board 1". In b5b2-campaign RESULTS, 277.297 is board 2's Phase C mean; board 1's Phase A CF mean is 277.610 s. The rows below use 277.610 (found by the final-table generator's reference check).

- **g1b:** board 1's own campaign row, N = 1 (lbm 1,015.96, nab 727.45, xz 4,692.99, mcf 6,368.63). Board 3's N = 3
  means are within 0.06 % of it.
- **gcc train01:** b5b2-gcctrain's CF, N = 3, 1,926.82 s. That was board 3, so gcc is cross-board.
- **Plain** comes from b5b2-plain-campaign and b5b2-gcctrain.

| stage | b42c8c644 | (a) on 8cce17865 | H1: (a) vs ref | (b) | H2: (b) vs (a) | total | Full/Plain ref → (b) |
|---|---|---|---|---|---|---|---|
| perlbench makerand | 277.61 | 263.77 | **−4.99 %** | 255.47 | **−3.15 %** | −7.98 % | 1.205 → **1.109** |
| imagick | 11.213 | 11.205 | −0.07 % | 11.165 | −0.36 % | −0.43 % | 1.153 → 1.148 |
| lbm | 1,015.96 | 998.19 | −1.75 % | 998.34 | +0.02 % | −1.74 % | 1.058 → 1.040 |
| nab | 727.45 | 720.02 | −1.02 % | 720.23 | +0.03 % | −0.99 % | 1.158 → 1.146 |
| xz | 4,692.99 | 4,594.49 | −2.10 % | 4,584.15 | −0.23 % | −2.32 % | 1.063 → 1.038 |
| mcf | 6,368.63 | 6,261.89 | −1.68 % | 6,257.22 | −0.07 % | −1.75 % | 1.372 → 1.348 |
| gcc train01 | 1,926.82 | 1,887.02 | **−2.07 %** | 1,877.34 | **−0.51 %** | −2.57 % | 1.393 → **1.358** |

Plain references: perlbench 230.43, imagick 9.725, lbm 960.09, nab 628.35, xz 4,415.44, mcf 4,641.52, gcc train01
1,382.87.

## Predictions

- **Every hash equals the campaign's** (and the train kit's twin for gtr): holds on all 12 boots.
- **H1, the hardware levers (F1-A + F2).**
  - g4mk: −4.99 %, band 1.5-4.0 %. MISSED, faster than predicted.
  - nab: −1.02 %, band 0.5-2.0 %. Holds.
  - imagick: −0.07 %, band 0-1.5 %. Holds.
  - lbm −1.75 %, xz −2.10 % and mcf −1.68 %, band 0-1.5 %. MISSED, faster than predicted.
  - **"No stage slower by more than 0.3 %"** holds on every stage.
  - The F1 census bounded F1-A alone. The excess on g1b and perlbench is attributed to neither F1-A nor F2 separately:
    the seal carries both, and no arm isolates F2.
- **H2, auipcgp.**
  - perlbench: −3.15 %, Amendment 1's band 2.0-7.5 %. Holds.
  - gcc train01: −0.51 %, band 0.3-1.5 %. Holds.
  - lbm, nab, xz and mcf: within ±0.3 %. Hold.
  - imagick: −0.36 %, both pairs. MISSED, just outside ±0.3 %. Its instructions fall by only 0.012 %, so code
    placement is the likely carrier. Not attributed.
- **H3** (+Spatial in the same direction) waits for gbS2.

## Does not establish

- +Spatial (pending).
- x264 and the perlbench full test (not run).
- Same-board references for gcc train01 (board 3) and g1b's N (1 on board 1).
- The split between F1-A and F2.
- The base question (Sstc), which is the lead's.
