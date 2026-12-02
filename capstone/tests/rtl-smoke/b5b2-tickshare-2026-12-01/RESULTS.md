# b5b2-tickshare-2026-12-01: RESULTS (runtime lane, 2026-12-02)

Each Line B arm's timer-tick share, by the paper's own 250 Hz method. See PREREG.md (175509343fb8), its correction
(ac81c65724e9) and Amendment 1 (6697c25ed10c), all before any boot.

## The sessions

| session | board, seal | boot | image | uart sha256 (first 16) | grade |
|---|---|---|---|---|---|
| tsPLM-b2-20261201T1242 | board 2, rvbase 8db8f9cda | 01 | PLM250-g4mk | 654e5e3599b20ce9 | PASS |
| | | 02 | PLM250-g4mk | 7643329b76a077da | PASS |
| | | 03 | PLM250-g1b | fa39872c0749a133 | PASS on all four stages |
| tsCF-b1-20261201T1242 | board 1, b42c8c644 | 01 | CF250-g4mk | 9caad91481125ea0 | PASS |
| | | 02 | CF250-g4mk | 93fab4a556086d77 | PASS |
| | | 03 | CF250-g1b | 97edaaeb10fdbee9 | PASS on all four stages |

- **Run.** All 6 boots READ under the board lane's gate. Each session's seal stayed resident throughout, with no flash.
- **Time.** Each stage's time is the sum of its `@@SPEC-END up1 − up0`.
- **The HZ=100 partners are the campaigns' means.**
  - Plain: the Plain campaign's final means (dev adf5bf683a86).
  - CF: the b5b2-campaign means, the same CF column the Plain RESULTS P2 table uses.

## Readings

r = T(250 Hz) / T(100 Hz), and the share at 100 Hz is s = (r − 1) / (2.5 r − 1), the paper's formula. perlbench is
makerand, and its 250 Hz value is the mean of the two runs.

| stage | Plain 250 Hz, s | s_PLM | CF 250 Hz, s | s_CF | s_CF − s_PLM | Full/Plain as measured | Full/Plain, ticks removed |
|---|---|---|---|---|---|---|---|
| perlbench | 242.22, 242.72 | 3.20 % | 301.50, 297.96 | 4.69 % | +1.48 pp | 1.2047 | 1.1863 |
| lbm | 1,017.25 | 3.61 % | 1,097.39 | 4.74 % | +1.12 pp | 1.0578 | 1.0454 |
| nab | 663.43 | 3.41 % | 780.60 | 4.34 % | +0.94 pp | 1.1577 | 1.1464 |
| xz | 4,665.52 | 3.45 % | 5,039.98 | 4.37 % | +0.92 pp | 1.0633 | 1.0532 |
| mcf | 4,971.53 | 4.24 % | 7,002.63 | 5.70 % | +1.47 pp | 1.3718 | 1.3508 |
| **geomean, the five** | | | | | | **1.1656** | **1.1513** |

"Ticks removed" applies the paper's correction on both arms: ratio × (1 − s_CF) / (1 − s_PLM).

**Against the paper's P1.** On lbm, nab, xz and mcf, with ticks removed:

| stage | Line B | P1 (spec-runtime.dat, fullpct) | Line B / P1 |
|---|---|---|---|
| lbm | 1.045 | 1.062 | 0.984 |
| nab | 1.146 | 1.131 | 1.013 |
| xz | 1.053 | 1.141 | 0.923 |
| mcf | 1.351 | 1.325 | 1.020 |
| **geomean, the four** | **1.143** | **1.161** | |

P1's shares, for the record: Plain 7.4-11.0 %, Sublet 0.455 % (a probe), from results.tex:235-262.

## The predictions, graded

- **T1 holds.** Every stage reads r > 1 on both arms, well beyond the arm's spread. CF perlbench's two 250 Hz runs differ
  by 1.2 %, which is larger than usual, and is reported as read.
- **T2 holds.** s_PLM is 3.2-4.2 %, inside [3 %, 11 %].
- **T3 holds.** s_CF is 4.3-5.7 %, inside [3 %, 12 %].
- **T4, no band.** s_CF − s_PLM is +0.9 to +1.5 pp on every stage. A protected task's ticks cost a little more than a
  plain one's.

## What it means

- **Both Line B kernels take ticks, and pay nearly the same for them.** The arms differ by 0.9-1.5 points. On P1 the
  asymmetry was 7-11 points in Full's favour (Plain paid, Full deferred).
- **Line B's Plain pays about half of P1's Plain tick share** (3.2-4.2 % against 7.4-11.0 %). That accounts for much
  of why Line B's Plain is about 5 % faster than P1's. What makes the tick cheaper is not attributed: FW_FAST_RDTIME,
  the kernel version and the natives all differ.
- **With ticks removed on both lines, Line B is not costlier than P1 in geomean:** 1.143 against 1.161 over the four
  shared stages. Per stage it ranges from −7.7 % (xz) to +2.0 % (mcf).
- **The ceiling for any tick-path change** (Sstc, a hardware time CSR) is these shares: about 3-6 % of a busy stage's
  time on either arm. The b5b2-sstc kits measure how much of it the M-mode path is.

## Does not establish

- How the cost splits inside a tick: the M-mode path, the kernel's handler, and cache and TLB refill.
- Whether the formula's assumption (cost proportional to rate) holds. P1's probe gave a factor of 2.460, not 2.5. That
  would move each share by about 0.1 point.
- gcc, imagick and x264, which were not run here.
