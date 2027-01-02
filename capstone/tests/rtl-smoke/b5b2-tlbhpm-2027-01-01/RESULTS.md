# b5b2-tlbhpm-2027-01-01: RESULTS (runtime lane, 2027-01-02)

Pre-registration: PREREG.md (46bb8b49dd08, Amendments 1-9 up to 687fcfa91903). Seals: Full vc4k e4040462f, Plain nb-plain 02aef4d75.
Counters are N = 1 per stage and arm. Read with `compare-tlb.py`.

## Captures (uart sha256, first 16)

| stage | Full (board) | Plain (board 3) | timed run, Full / Plain, s |
|---|---|---|---|
| perl makerand (g4mk) | 31c27e1d71949231 (1) | 40c0aa59ffa1d224 | 245.55 / 222.94 |
| perl full test | 583aca6059d49dcf (2) | 3e4824fee504ac68 | 11,388.39 / 9,050.94 |
| gcc train01 | 8908a8db5ea98dec (1) | 3454d3d988e6ec83 | 1,711.0 / 1,334.04 |
| imagick | 48866a55a7925ced (1) | a4c840300142ebab | 10.72 / 9.49 |
| lbm, nab, xz, mcf (g1b) | 35cf6665d7c2a699 (1) | b27f2740b17e8da0 | lbm 974.18 / 945.61, nab 642.09 / 620.42, xz 4,473.95 / 4,347.16, mcf 5,880.32 / 4,560.02 |

- **Representative:** every timed run is within 0.1 % of its Optimized mean on the same arm, except perl makerand: +0.20 % on Plain, and +0.95 % inside
  Full's full-test boot (247.84 s against 245.50). The rule's limit is 1.5 %.
- **No event is NOT FIRING** on either arm.

## Q1: counters, Full / Plain

| stage | cycles | instructions | L1I misses | L1D misses | ITLB (lower bound) | DTLB (lower bound) | mispredicts | fetch-empty cycles |
|---|---|---|---|---|---|---|---|---|
| perl makerand | 1.0688 | 1.0261 | 0.973 | 1.007 | 0.816 | 1.035 | 1.121 | 1.135 |
| perl full test | 1.2538 | 1.1038 | 1.307 | 1.599 | 1.190 | 1.760 | 1.126 | 1.361 |
| gcc train01 | 1.2743 | 1.1104 | 1.495 | 1.417 | 1.274 | 1.517 | 1.076 | 1.484 |
| mcf | 1.2886 | 0.9938 | 0.492 | 1.402 | 1.128 | 1.628 | 0.924 | 1.127 |
| lbm | 1.0300 | 1.0158 | 0.832 | 1.008 | 0.980 | 1.075 | 0.585 | 0.701 |
| imagick | 1.0532 | 1.0301 | 1.056 | 1.034 | 1.088 | 1.005 | 1.067 | 1.067 |
| nab | 1.0349 | 1.0451 | 0.967 | 1.054 | 1.022 | 1.131 | 0.834 | 0.873 |
| xz | 1.0291 | 1.0081 | 0.785 | 1.050 | 1.115 | 1.002 | 1.008 | 0.968 |

- **Perl's full test and its makerand are different programs to the memory system.** Makerand has equal L1D misses on the two arms. The full test
  has 1.60 times Plain's: 1.557 G against 0.974 G. So makerand must not stand in for the full test in a cache study.
- **ev3 and ev4 are lower bounds** (Amendment 2), so no TLB verdict is taken from this kit, in either direction. The ITLB F/P prediction on gcc,
  [1.0, 1.6], is not graded for the same reason; the mcf DTLB prediction was withdrawn in Amendment 2.
- **The window is wider than the timed run** (input copy, output hashing). On imagick the run is about a quarter of it, so its ratios say little
  about the run.

## Q2: kernel time is NOT READ

The registered check failed. Full's system share on test.pl reads 6.43 % from `/proc/stat` against the tick log's 9.82 %, a difference of 3.4
points where 3 is the limit. No system-time value from `/proc/stat` is used, for any stage. The page-fault counts are from `/proc/vmstat`, which the check
does not concern; they cover the same wider window:

| stage | Full | Plain |
|---|---|---|
| perl full test | 674,606 | 373,551 |
| gcc train01 | 73,227 | 41,101 |
| mcf | 146,852 | 94,190 |
| xz | 1,746,937 | 1,732,299 |

## Q3: the call-graph function order on gcc train01

| arm | control, s | ordered, s | ratio |
|---|---|---|---|
| Full (LPF, LFC) | 1,711.05, 1,710.58, 1,711.07 (board 2) | 1,692.83 (board 2), 1,693.53, 1,692.21 (board 1) | r = 0.9895 |
| Plain (PLM, PCG) | 1,333.37, 1,334.07, 1,332.87 (board 3) | 1,320.88, 1,321.34, 1,321.00 (board 3) | p = 0.9907 |

- **q = r / p = 0.9987,** above the registered 0.998: the order speeds up both arms by about 1 % and does not change Full/Plain. **It does not enter the
  configuration.** r was predicted in [0.990, 0.998] and reads just below; p in [0.993, 0.999] and reads below; q in [0.994, 1.001] and is inside.
- **LFC and LPF do not share one board,** because of the crash below. The registered pair was on board 2 only.
- **LFC crashed on board 2** in 4 of 9 boots of its native: three with the production image, one with the memory-test image, all about 23.4 s into
  the run. It passed in all three boots on board 1 (two production, one diagnostic). Sixteen file hashes of sixteen were right and the memory test found no bad address. The follow-up is
  b5b2-strad-2027-01-02, whose PREREG says 4 of 10; nine boots are graded.
- **Correction to Amendment 9:** two values are exchanged there. LFC on board 1 read 1,693.53 and 1,692.21 s, and DIAG-LFC on board 2 read 1,692.04 s.

## Q4: NOT RUN

TAGF-ft was not booted. The perl full test's tag-phase and record-walk cycles remain unread.

## Board incidents

Board 1 failed eight starts in a row after TLBF-g4mk (ISSUES I-19's shape); starts right after a real flash worked (Amendments 4 and 7).
