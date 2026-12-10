# sstchpm: RESULTS (runtime lane, 2026-12-09)

The pre-registration is PREREG.md (324803042d99).

## Sessions

| session | board | seal | grades | flashed back to |
|---|---|---|---|---|
| F-b1-20261209T1258 | 1 | nb-full 8b8bb0ae8 | 5 boots READ, all PASS | b42c8c644 |
| S-b2-20261209T1258 | 2 | nb-spatial 282cbfa6b | 5 boots READ, all PASS | 14f2ef81a |
| P-b3-20261209T1258 | 3 | nb-plain 02aef4d75 | 5 boots READ, all PASS | 8db8f9cda |

- **Timing.** All three ran after the edu lane released their boards.
- **No VOID boot.**
- **F's sixth boot, HPMbF-mcf,** is the (b) mcf boot for Amendment 2. It READ PASS at 01:25:39Z on 2026-12-10, and board 1 was then flashed back.

## Readings

- **r = cycles(c) / cycles(b), board-constant.** (b) is nbhpm's boot of the same overlay on the same board.
  perlbench (c) is the mean of its two boots, which agree within 0.19 %.
- **Full/Plain** is from the same HPM images. The table is from `compare-cb.py`.

| stage | Full r | +Spatial r | Plain r | Full/Plain (b) | Full/Plain (c) |
|---|---|---|---|---|---|
| perlbench makerand | 0.9872 | 0.9885 | 0.9935 | 1.0715 | 1.0647 |
| gcc train01 | 0.9754 | 0.9841 | 0.9909 | 1.3167 | 1.2961 |
| mcf | 0.9852 | 0.9850 | 0.9910 | 1.3410 | 1.3331 |
| lbm | 0.9872 | 0.9876 | 0.9924 | 1.0352 | 1.0299 |
| imagick | 0.9888 | 0.9859 | 0.9876 | 1.0517 | 1.0530 |
| nab | 0.9864 | 0.9899 | 0.9936 | 1.1405 | 1.1323 |
| xz | 0.9864 | 0.9881 | 0.9933 | 1.0355 | 1.0283 |

## CORRECTION (2026-12-10): the campaign metric is timed seconds, and the HPM windows are not the timed windows

The cycle-based Full/Plain columns above are RETRACTED as Full/Plain values. Three problems:

- **The HPM window is longer than the timed command.** Each stage's `@@HPM` window runs past the timed command and
  includes harness overhead common to both arms; on gcc it is about 41 s more. That dilutes the ratio.
- **"gcc falls below 1.30 on these HPM images (1.296)" is wrong.** The timed reading is 1.3051.
- **The "perlbench makerand" row is mislabelled.** Its window covers about 1.75× makerand's time.

The grade of every one of these boots also carries the stage's timed seconds (run0). They are N=1 per arm, from the
same boots, on the same board per arm:

| stage | Full (b) | Plain (b) | Full/Plain (b) | Full (c) | Plain (c) | Full/Plain (c) |
|---|---|---|---|---|---|---|
| gcc train01 | 1784.83 | 1345.69 | 1.3263 | 1740.22 | 1333.37 | **1.3051** |
| mcf | 6177.66 | 4602.77 | 1.3422 | 6085.85 | 4561.37 | **1.3342** |

- **The HPM firmware does not bias time.**
  - The (b) seconds match the campaign means within 0.05 %.
  - Full (c) on the HPM image matches the non-HPM CF-SC images within 0.08 %. The vc4kab A arm on board 1 reads
    mcf 6081.22 and gcc 1741.29.
- **ADOPTABLE stands, and so does the direction:** Full gains more than Plain.
- **The value to cite is the timed one.** Both gcc and mcf remain ABOVE 1.30 under (c).
- **"Only the DTB changed" holds for the CF-SC images.** For the HPM images it does not: Full's firmware event set
  differs between nbhpm (22, 28) and sstchpm (23, 29). HPMbF-mcf, which uses sstchpm's event set under (b), reads
  6181.9 s against 6177.66 (+0.07 %).
- **Found by an adversarial audit.** Sources: the `*.grade.txt` run0 lines in nbhpm/run and sstchpm/run.

## The lead's condition

- **ADOPTABLE.** Full's r is at most 1.003 on every stage read; the largest is imagick's 0.9888.
- **Per the pre-registration, ADOPTABLE means proceed to the full test and x264 under (c).**
  - The vc4kab kit (PREREG 6aae4a2e9f49) runs nb-full's full test under (c) on all three boards. That gives Full's
    (c)/(b) for the full test against nol3ab's A arm on the same boards.
  - Plain's full test and x264 under (c) are still owed before (c) becomes the default.

## Predictions

- **Full perlbench: held.** r 0.9872 ≤ 1.003, so eb0eed044's +3.0 % did not reproduce. It came from that seal's
  16-byte I$ lines.
  - **L1I band: MISSED, on the low side.** L1I per 1,000 instructions went 6.948 → 6.326 / 6.306 (−9 %), outside
    ±5 %. Under (c) no per-tick firmware entry evicts program lines.
- **Full, the other six stages, band [0.980, 0.995]:** five held.
  - **gcc MISSED at 0.9754,** a larger gain than predicted.
- **Plain, band [0.982, 0.995]: all seven held** (0.9876-0.9936).
- **mcf, Amendment 2.** Both firmwares use events 1, 2, 23, 29, 30 and 31. The (c) side is HPMcF-g1b's mcf window
  and the (b) side is HPMbF-mcf; both run on board 1.

  | counter | (c) | (b) | ratio | band | verdict |
  |---|---|---|---|---|---|
  | ev23 | 180,444,365 | 182,745,040 | 0.9874 | [0.975, 0.995] | **held** |
  | ev29 | 431,415 | 1,913,502 | f = 0.2255 | f ≤ 0.068 | **NO READING** (proxy withdrawn) |

  - **ev29 does not count flushes.** At 8b8bb0ae8 it is the record walker's "walk started", LOOK → WALK
    (core/ex_stage.sv, `pw_perf_q` bit 29). That is a miss in the 16-entry record TLB. runtime checked the
    source.
  - **rtl withdrew Amendment 2's proxy** f = ev29(c)/ev29(b) after these readings. rtl had calibrated it on the twin's
    1024x8 (LB) stream, whose TLB misses track its flushes; nb-full runs the 64x4 stream, where they do not.
  - **What the 431 k agrees with.** The twin's flush-free 64x4 streams read 452-498 k record-TLB misses (LRU, against
    the RTL's round-robin), the same level as the 431 k.
  - **Recorded as NO READING, not as a missed prediction about flushes.** The band was set and missed, and the
    instrument was then shown not to measure flushes.
  - The vc4kab A/B measures the effect on mcf time directly.

## What it means

- **(c) is faster than (b) on every stage of every arm.**
- **Full gains more than Plain on six of seven stages.**
  - The extra gain is largest on gcc (Full/Plain −1.6 %) and is about −0.6 % on mcf.
  - Under (c) the per-tick M entries are gone, and with them the verdict-cache flushes those entries forced.
- **For the lead's goal (corrected, see CORRECTION):** timed Full/Plain under (c) is gcc 1.3051 and mcf 1.3342.
  Both are still above 1.30.
