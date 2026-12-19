# b5b2-train-opt: SPEC train on the Optimized (Dec 11) configuration, RESULTS (N = 1)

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
