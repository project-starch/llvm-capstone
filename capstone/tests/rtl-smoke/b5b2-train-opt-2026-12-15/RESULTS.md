# b5b2-train-opt: SPEC train on the Optimized (Dec 11) configuration, RESULTS (N = 1, then N = 3 below)

Runtime lane, 2026-12-19. PREREG.md with Amendments 1-6; **Amendment 6 is post hoc** and is the only reading rule
added after a result was seen. Arms: Full on vc4k e4040462f (board 2), +Spatial on nb-spatial 282cbfa6b (board 1),
Plain on nb-plain 02aef4d75 (board 3). Each session put its arm on the board (flashed, or found it resident and read it
back: TF-lbm), read the bitstream name back before and after every run (name only: the console exposes no sha256), and
read the fallback back as resident after its FLASH-BACK. Every row: the control C=ok, the stage's rc 0, no fault line in
the capture; every compared output PASS by specdiff under the binding grader, except Plain x264 (below).

The numbers come from `train-table.py` (sha256 d97f29c5081e714d). It reads the binding grade files' PASS lines, except
the Plain x264 cell, which it reads from the Amendment 6 regrade committed in `crng-a6/`. A stage's time is the sum of
its `runN:` lines, the rule of the test campaign's table (b5b2-vkc `vkc-table.py`): x264's time is its one `run0`
(the gen0 input generation and the three validations are outside it, on train as on test); perlbench has five timed
runs, nab two. A grade without PASS prints as NO READING and the tool exits 2.

**mcf and xz c0 ran on reduced inputs** (the lead's agreement of 2026-12-16; Amendment 4). They are labelled "reduced"
everywhere and are not SPEC train. xz's row is c0-red + c1, labelled "xz (c0 reduced)".

| stage | Plain (s) | +Spatial (s) | Full (s) | Full/Plain | +Spatial/Plain | Full/+Spatial | test ratio F / S (band ±0.10) |
|---|---|---|---|---|---|---|---|
| perlbench (5 timed runs) | 19,688.96 | 24,366.43 | 24,104.29 | 1.2243 | 1.2376 | **0.9892** | 1.259 / 1.247: IN |
| mcf (reduced) | 7,103.64 | 8,744.73 | 8,872.12 | 1.2490 | 1.2310 | 1.0146 | 1.289 / 1.271: IN |
| lbm | 12,806.74 | 13,165.60 | 13,164.57 | 1.0279 | 1.0280 | 0.9999 | 1.031 / 1.031: IN |
| x264 (run0; **Plain by post-hoc Amendment 6**) | 24,543.10 | 24,465.77 | 24,461.16 | 0.9967 | 0.9968 | 0.9998 | 0.999 / 0.999: IN under A6 |
| imagick | 28,716.29 | 29,723.26 | 29,715.73 | 1.0348 | 1.0351 | 0.9997 | 1.131 / 1.131: IN (0.004 above the lower edge) |
| nab (2 timed runs) | 45,040.52 | 47,569.08 | 47,571.47 | 1.0562 | 1.0561 | 1.0001 | 1.036 / 1.035: IN |
| xz (c0 reduced) = c0-red + c1 | 7,065.61 | 7,580.98 | 7,581.88 | 1.0731 | 1.0729 | 1.0001 | 1.029 / 1.029: IN |
| gcc train01 (not rerun: b5b2-vkc final, N = 3/3/4) | | | | 1.2836 | 1.2714 | 1.0096 | |
| **geomean, 8 stages** | | | | **1.1132** | **1.1114** | **1.0016** | |

xz parts: c0-red Plain 3,010.76, +Spatial 3,090.49, Full 3,091.94 s (read on its own, as Amendment 4 requires: Full/Plain
1.0270, +Spatial/Plain 1.0265, Full/+Spatial 1.0005); c1 Plain 4,054.85, +Spatial 4,490.49, Full 4,489.94 s. Per-run
times of nab and perlbench are in READ-a2.md.

**Every stage reads at or below 1.30 on both arms**, at N = 1, with two rows on reduced inputs, the gcc row imported from
the test campaign's final and the Plain x264 cell read under post-hoc Amendment 6. The highest is gcc train01 (1.284
Full/Plain, imported); of the rows measured here, mcf (reduced) on Full/Plain (1.249) and perlbench on +Spatial/Plain
(1.238).

**The geomean is not a pure train geomean.** It mixes seven train rows at N = 1 (corrected 2026-12-19 from "six"), two of them on reduced inputs (mcf, xz c0),
with gcc train01 taken from the b5b2-vkc final (N = 3/3/4), as the PREREG's Reading section defines. The choice of the
Plain x264 capture does not move it: with TP-a3 or the mean of both, x264 Full/Plain is 0.9965 or 0.9966 and every printed
geomean digit is unchanged.

**Predictions** (PREREG Reading, Amendments 1-5):
- every Full/Plain and +Spatial/Plain ratio within ±0.10 of its test-input ratio: held on six rows under the binding
  grader; x264's Plain cell has no binding reading (NO READING twice) and holds only under post-hoc Amendment 6;
- Full/+Spatial in [0.99, 1.05]: **held on six rows, missed on perlbench (0.9892)**. Of the PREREG's checks for an
  out-of-band ratio, outputs were checked (PASS) and no fault is present; kernel time and peak memory are not readable
  from these captures (`instret None ... peak_pages None`). Per-run Full/+Spatial: 0.988, 0.997, 1.004, 0.974, 1.025,
  no common sign. Not attributed.
- every output PASS: **failed as registered for Plain x264** (NO READING on both boots under the binding grader); held
  on every other row; Plain x264 PASS only under Amendment 6.

**x264 Plain (Amendment 6, post hoc).** Both Plain x264 boots (TP-a3, TP-a5) read NO READING under the binding grader:
the kernel's `random: crng init done` printk split a SPEC-FILE header at nearly the same uptime (27,203.84 s and
27,199.93 s). Both binding readings stay on record. Amendment 6 reverses Amendment 5's commitment that a splice-tolerant
reader is next-kit work: it removes exactly that one kernel line from every capture of the campaign (`strip-crng.py`
70ed2770c0e292b6, `crng-a6-check.sh` 8f9fe35c860a80af), which in effect extends the grader's own interleaved-printk rule
from base64 lines to headers, for this one message. Evidence it changes nothing but the splice:
- the 13 captures without the line are byte-identical after it; the 23 readings other than Plain x264 are unchanged;
- after it, the 8 decoded in-band files of both Plain x264 captures equal, name and content, those of the Full and
  +Spatial x264 captures, and all 23 board-side output hashes are identical across the four x264 captures. The two split
  headers belong to `x264.err` and the empty `x264.out`, which specdiff does not compare;
- controls (`crng-a6/controls.txt`): a non-crng printk in a header still reads NO READING; a flipped base64 character in a
  compared output reads MISS (caught at decode, the transport layer).
TP-a5 is the row: Amendment 5 registered it as the rerun before its boot. TP-a3's 24,547.64 s is a repeat (0.02 % apart)
and enters no ratio.

**Against test (Optimized, N = 3).** Train moves mcf from 1.289 to 1.249 and xz from 1.029 to 1.073 (both rows reduced),
imagick from 1.131 to 1.035; the others within 0.04.

**Not established here:** N > 1 on train; the spread of a train row on one board (the test campaign's was at most 0.10 %,
imagick 0.19 %); full mcf and xz c0 train inputs (OOM-killed on the 962M twin, PREREG and Amendment 4); kernel time and
memory per row; each boot's payload sha256 beyond the orchestrator's `gates PASS ... image rows` line.

## N = 3 (Amendment 7 with addenda 1 and 2)

Runtime lane, 2026-12-23. Amendment 7 (ee416b8d3616, before any r2 or r3 boot) added r2 and r3 for every arm and stage
on the N = 1 boards and images; addenda 1 (ecc360a1da60) and 2 (58ddbc0f484c) registered two make-up sessions before
their boots. The numbers come from `train-table-n3.py` (sha256 04bb31a8335bb44b), after `read-a7.sh` (sha256 9b4d535ba1439f47) has written the
stripped copy of every capture. Each stage prints its three runs, their mean and their spread, (max − min) / mean;
ratios are ratios of means. gcc train01 stays the b5b2-vkc final (N = 3/3/4). The N = 1 table above stays on record.

| stage | arm | runs (s) | mean (s) | spread |
|---|---|---|---|---|
| perlbench | P | 19,688.96 / 19,678.42 / 19,694.55 | 19,687.31 | 0.082 % |
| perlbench | S | 24,366.43 / 24,352.32 / 24,352.60 | 24,357.12 | 0.058 % |
| perlbench | F | 24,104.29 / 24,097.79 / 24,086.93 | 24,096.34 | 0.072 % |
| lbm | P | 12,806.74 / 12,806.62 / 12,807.96 | 12,807.11 | 0.010 % |
| lbm | S | 13,165.60 / 13,166.85 / 13,167.62 | 13,166.69 | 0.015 % |
| lbm | F | 13,164.57 / 13,162.44 / 13,164.76 | 13,163.92 | 0.018 % |
| imagick | P | 28,716.29 / 28,718.08 / 28,718.35 | 28,717.57 | 0.007 % |
| imagick | S | 29,723.26 / 29,723.13 / 29,722.68 | 29,723.02 | 0.002 % |
| imagick | F | 29,715.73 / 29,716.11 / 29,712.57 | 29,714.80 | 0.012 % |
| nab | P | 45,040.52 / 45,033.18 / 45,040.00 | 45,037.90 | 0.016 % |
| nab | S | 47,569.08 / 47,574.86 / 47,567.03 | 47,570.32 | 0.016 % |
| nab | F | 47,571.47 / 47,565.61 / 47,572.69 | 47,569.92 | 0.015 % |
| x264 | P | 24,543.10 / 24,538.91 / 24,545.71 | 24,542.57 | 0.028 % |
| x264 | S | 24,465.77 / 24,448.64 / 24,464.14 | 24,459.52 | 0.070 % |
| x264 | F | 24,461.16 / 24,454.68 / 24,469.75 | 24,461.86 | 0.062 % |
| mcf (reduced) | P | 7,103.64 / 7,113.12 / 7,107.08 | 7,107.95 | 0.133 % |
| mcf (reduced) | S | 8,744.73 / 8,744.88 / 8,747.66 | 8,745.76 | 0.034 % |
| mcf (reduced) | F | 8,872.12 / 8,870.13 / 8,868.42 | 8,870.22 | 0.042 % |
| xz c0 (reduced) | P | 3,010.76 / 3,009.55 / 3,010.01 | 3,010.11 | 0.040 % |
| xz c0 (reduced) | S | 3,090.49 / 3,092.62 / 3,092.41 | 3,091.84 | 0.069 % |
| xz c0 (reduced) | F | 3,091.94 / 3,092.37 / 3,092.43 | 3,092.25 | 0.016 % |
| xz c1 | P | 4,054.85 / 4,052.82 / 4,054.94 | 4,054.20 | 0.052 % |
| xz c1 | S | 4,490.49 / 4,489.51 / 4,489.52 | 4,489.84 | 0.022 % |
| xz c1 | F | 4,489.94 / 4,489.41 / 4,489.44 | 4,489.60 | 0.012 % |

| stage | F/P | S/P | F/S |
|---|---|---|---|
| perlbench | 1.2240 | 1.2372 | 0.9893 |
| mcf (reduced) | 1.2479 | 1.2304 | 1.0142 |
| lbm | 1.0279 | 1.0281 | 0.9998 |
| x264 | 0.9967 | 0.9966 | 1.0001 |
| imagick | 1.0347 | 1.0350 | 0.9997 |
| nab | 1.0562 | 1.0562 | 1.0000 |
| xz (c0 reduced) = c0-red + c1 | 1.0733 | 1.0732 | 1.0000 |
| gcc train01 (b5b2-vkc final, N = 3/3/4) | 1.2836 | 1.2714 | 1.0096 |
geomean F/P over 8 rows: 1.1131
geomean S/P over 8 rows: 1.1113
geomean F/S over 8 rows: 1.0016

**Every stage reads at or below 1.30 on both arms at N = 3**, with the same caveats as at N = 1 (two rows on reduced
inputs, the gcc row imported). The highest measured here is mcf (reduced) Full/Plain, 1.2479; gcc train01 (1.2836) is imported.

**Binding against stripped.** Of the 48 captures read under Amendment 7, the stripped reading differs from the binding
one in exactly one: +Spatial x264 r2 (b1-TS-a7-2 group 05), NO READING under the binding grader, 24,448.64 s after the
strip; it is that cell's value under Amendment 7's reading rule, declared before the boot. `read-a7.sh`'s rows for all 48
captures are in `crng-a7/check.txt`, and that cell's stripped grade in `crng-a7/TS-a7-2-20261219-x264.grade.txt`. Plain x264 r2 and r3, which
Amendment 7 expected to read NO READING, read under the binding grader (24,538.91 and 24,545.71 s; the crng line fell
outside a header in both), and their stripped readings are identical. In the other 21 captures where the strip removed
the line (one line, 39 bytes each), the reading is unchanged; the other 26 captures carry no such line.

**Predictions** (Amendment 7):
- three runs within 0.3 % of their mean: **held**; the widest spread is Plain mcf (reduced), 0.133 %, every other
  cell 0.082 % or less;
- every Full/Plain and +Spatial/Plain ratio within ±0.01 of its N = 1 value, geomeans within ±0.005: **held**; the
  largest move is mcf (reduced) Full/Plain, 1.2490 to 1.2479 (−0.0011); geomeans 1.1132 to 1.1131 (Full/Plain), 1.1114
  to 1.1113 (+Spatial/Plain), Full/+Spatial 1.0016 both;
- perlbench Full/+Spatial: 0.9893 at N = 3 (0.9892 at N = 1), runs within 0.08 % on every arm: the second branch of the
  prediction, a stable reading on these images, outside [0.99, 1.05], not attributed;
- every output PASS after the strip, no fault: **held**, 48 of 48 (47 under the binding grader, +Spatial x264 r2
  only after the strip); no fault line in any capture.

**VOID and make-ups.** Two cells lost a run to a start that failed twice, and each got a make-up session registered
before its boot (board 1, +Spatial):
- reduced xz c0 r2 (b1-TS-a7-3 group 02): make-up a7-6, read 3,092.41 s;
- imagick r3 (b1-TS-a7-4 group 02): make-up a7-7, read 29,722.68 s.
Neither failed start printed an OpenSBI banner or a UART byte; no program ran, so neither is a reading.

**Board 1's failed starts.** Seven attempts on board 1 failed to start in Amendment 7 (12-21 to 12-23), three of them
followed by a rerun that started and read; the other four were two pairs (a start and its rerun) and made the two
VOIDs above. Filed as ISSUES I-19. Each stopped at the GDB attach after the power cycle and
upload: a timeout on the gdb prompt after `reset halt`, on the `gdb_state` event, or (once, xz c1 r3's first attempt) no
reply to the initrd `load_image` within 213 s after the firmware loaded. None printed the abstractcs busy message of
I-17. Boards 2 and 3 had none. What the console host's own logs show (read 2026-12-23, read-only):
- every failed attempt's start came within a minute of the previous run's GDB stop, or right after another failed
  attempt; starts after a flash (five) never failed; but five other stop-to-start transitions about 50 s apart succeeded
  on board 1, and board 2 has the same gaps and no failure;
- the console app's teardown printed "openocd survived terminate/kill" and "openocd STILL running; the JTAG adapter is
  held and the next start will fail" in three of the five episodes and not in the other two; the same warning is in
  board 2's host log six times and board 3's twice, with no failed start, so it does not by itself predict one;
- every 2-minute network probe of the host passed in all five windows (this is not I-18's Wi-Fi loss);
- in the last episode GDB connected to OpenOCD, sent `monitor reset halt`, and got no reply for 60 s.
Not attributed.

**Deviation from I-17's rule.** I-17 says a rerun that also fails stops the session and the board is checked before any
other boot. The orchestrators stop a session only on a VOID in its first group, so after b1-TS-a7-4 group 02's second
failure the session went on to group 03 (nab), which started at once and read; a7-3's double failure was its last
group. The board was not checked before group 03's boot. Group 03 printed its banner, its control read C=ok and its
output PASS. The PREREG does not cite I-17's rule; the orchestrators were run as written (Amendment 7: unchanged), so
this is recorded as a difference between them and the registry, not as a change made during the campaign.

**Not established here:** a cause for perlbench's Full/+Spatial below 0.99; a cause for board 1's failed starts;
the arm separated from the board (each arm ran on one board, as at N = 1); full mcf and xz c0 train inputs; kernel time
and memory per row.
