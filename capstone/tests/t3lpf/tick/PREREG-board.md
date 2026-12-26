# Table 3's cycles column on the Optimized footing: the board sessions (pre-registration)

Written 2026-12-18 before any tick boot, by the nested lane. This is the board part of the pre-registration in the lane
doc (`docs/ref/nested-allocator-workloads.md`, "Table 3's cycles column on the Optimized footing": PREREG 2026-12-15
13:00 +08, Amendments 1 and 2). It adds no new criterion. It pins the images, their twins and the grader the sessions
gate on, and the order of the boots. The session (`orch-t3tick.sh`) refuses a boot whose image, twin or grader has no
single row here.

## Rows

| image | fw_payload.bin sha256 | tick twin boot.log sha16 (Sstc on) |
|---|---|---|
| TK-SC-LPF-t3mc | cec4342eb647e22cd62a72f3875601bdaa589fceb69d4bd2d49daa852b1b6ad3 | 0639e120177941e9 |
| TK-SC-LPF-t3ff | 6a0197a8be7c3f7d51150468d56e9a7e798dd804a63769eb1b330b22a544ac69 | 15ea3aedf34a1d24 |
| TK-SC-LPF-t3sm | 818b84d718d6e9f32964db06ddcdc4baa49f0cb3418cb1d875b77de99d085be2 | 6b851e60384ced14 |
| TK-SC-LPF-t3pg | a6759f295ce2825ef90ab4c22eef4c8640c9def30d12ba174789904c456f83cf | 1fec9f4265588c30 |
| TK-SC-LPF-t3phpa | d8c40a59a4427a9b3c4de0f93d4922c417d13886fec5829c4a76d64b1ade7481 | e03dbd4ebb7c7cc5 |
| TK-SC-LPF-t3phpb | 78139d9949edfb3917baeade1471c723e30b5d38f897b2f8ddbf547d742c19f6 | 55e8813962e99a6b |
| TK-SC-LPF-t3cpya | 3cd1668123003a5a683a1f0ae3d34ac3e5ecb3eb2483cde1b665487cd757bac1 | 7baff30d2298e16e |
| TK-SC-LPF-t3cpyb | b3503a2f8a57aa0c49c869f8176661cbbcf762f97746c9ba0d270469cedd59d1 | eec6cbed593ac435 |

| grader | sha16 |
|---|---|
| t3tick-grade.py | c8244977db5c538b |

The payloads are the ones in `SHA256.txt`, and the twins are the ones read in `results-twin.txt`.

## The grader, `t3tick-grade.py`

It is called as `GRADER OUT/uart.txt TWIN [--tier1]`, with TWIN being the image's own tick twin.
- **It pins its readers itself.** These are `t3-read-board.py` (49a75ffd39bc187c), `t3-read.py` (aace56c94f341197) and
  `read-ticklog.py` (502e7573da1e8adb), with --fw-fixed 251 and --k-entry 170. It exits 2 when a pin differs.
- **Exit 0** requires every output to be SAME as the twin's, every rc to be the twin's, and no window TRUNCATED. A
  PHP/CPython half's "PAIR incomplete" is accepted, but only when every stage ends in -a or -b and its commands are
  exactly u1,p1 or p2,u2.
- **With `--tier1`, part 2 of the positive control, per command:**
  - (i) program instructions within 0.2 % of the twin's same command;
  - (ii) M-path machine-timer interrupts from U at most 1 % of the window's ticks;
  - (iii) the median per-record cycle delta within 250,000 ± 1 %.
- **`--icount-shift` and `--expect-delta`** exist for controls and dry runs only. A real session refuses DRY_T1_DELTA.

**Controls, run 2026-12-18 before this row was written:**

| control | capture | against | (i) | (ii) | (iii) | exit |
|---|---|---|---|---|---|---|
| A | Line B's board mc (`t3-b2-20261130T2142-02-mc`, timer (b)) | Line B's twin m3 | ok, -0.017 to -0.036 % | **FAIL**, 91.8-92.4 % | ok, 249,998-250,005 | 1 |
| B | tick twin mc-on, read as a capture at shift 7 | itself | ok, +0.0000 % | ok, 0 % | **FAIL**, 78,125 | 1 |
| C | Line B's board mc | tick twin mc-on | **FAIL**, +0.70 to +0.74 % | **FAIL** | ok | 1 |
| D | tick twin phpa-on, as a half | itself | not run | not run | not run | 0 (HALF accepted) |
| B' | as B, with --expect-delta 78125 | itself | ok | ok | ok | 0 (TIER1 PASS) |

Each criterion fires on a capture that must trip it (A trips (ii), B trips (iii), C trips (i)), and passes where it must
pass. Control A is also the instrument's reason for (ii): under timer (b) the board reads about 92 % of ticks as M-path
round trips, against 0 % under Sstc on the twin.

## Sessions

The orchestrator is `orch-t3tick.sh`. It is the runtime lane's `orch-t3v3.sh`, copied, with the changes listed in its
header: the images, this file's gate, the grader, and the shared Tier 1 gate. Each session:
- arms on its board's done file, not on a clock time;
- flashes vc4k e4040462f;
- runs its groups, then flashes the board's fallback back.

| board | waits for | Tier 1 | groups, in order | about | leaves |
|---|---|---|---|---|---|
| 1 | b1-TS-a4-20261216.done | run (t3mc first) | t3mc t3sm t3pg t3ff | 2.5 h | b42c8c644 |
| 2 | b2-TF-a4-20261216.done, then the Tier 1 PASS | wait | t3phpa t3cpya | 3.3 h | 14f2ef81a |
| 3 | b3-TP-a5-20261218.done, then the Tier 1 PASS | wait | t3phpb t3cpyb | 3.3 h | 8db8f9cda |

- **Tier 1 passes.** t3mc's GRADE rc=0 with `--tier1` writes the pass file. Boards 2 and 3 boot only after it exists.
- **Tier 1 fails.** Any other end of the Tier 1 (a failed grade, a VOID, a pre-run STOP, the session stopping before a
  verdict) writes the fail file. Board 1 then flashes back, and boards 2 and 3 stop without a flash. No cycles column is
  read on this footing, as pre-registered.
- **No verdict.** A wait session that sees no verdict within 6 h stops without a flash.

## What is read afterwards

These are the lane doc's definitions, unchanged.
- **Per row, cycles outside the kernel.** The change is mean(p1, p2) / mean(u1, u2) - 1, with program instructions
  beside it. PHP and CPython are joined across their half boots: u1 and p1 from -a, p2 and u2 from -b.
- **The run-time rule.** Each row's tick-boot run-time change is compared with the mean of its two plain readings in
  `../results-board.txt`. Within 0.12 points, the row carries both columns from the tick boot. Beyond that, run time
  stays from the plain boots and the gap is reported.
- **Twin cells.** Every cell below about 0.15 % (FFmpeg) is reported as indistinguishable from zero by the T1 key
  (Amendment 2).
- **Regrading.** Every capture is regraded by this lane at source with the same grader before any number is committed.

## Amendment 1: a second tick boot per row (N = 2) (written 2026-12-24 before any of these boots; asked by the runtime lane)

**Why.** Every cycles cell of Table 3 on this footing is N = 1 (`results-board.txt`, 2026-12-18 and 2026-12-19).
PostgreSQL's two columns disagree the most: cycles outside the kernel read +9.538 % against a tick-boot run time of
+7.683 % (plain mean +7.736 %). The tick boot alone cannot say whether that 1.86-point gap reproduces. A second boot of
each image makes every cell N = 2.

**Images, twins and grader: unchanged.**
- The rows are this file's eight and `PREREG-board-pl.md` Amendment 1's TK-SC-LPF-t3pl row.
- Every payload and every twin boot.log was re-hashed on 2026-12-24 and matches its row.
- The grader is `t3tick-grade.py` `c8244977db5c538b`.

**The session: `orch-t3n2.sh`.** It is `orch-t3tick-pl.sh` with these changes only:
- No Tier 1: no boot gets `--tier1`, and no pass file is written or waited for. The footing's Tier 1 passed on t3mc on
  2026-12-18, and the seal, kernel, firmware recipe and DTB it covered are unchanged.
- It gates on this file at PR. The file must carry this amendment's heading and the grader row, and t3pl's image row is
  read from `PREREG-board-pl.md` at the same PR.
- Everything else is orch-t3tick.sh's:
  - flash e4040462f with readback, then flash the fallback back;
  - the preflight (the C10 size rule only);
  - the timer (c) console line and the readback after each run;
  - bounds of 30,600 s for t3sm and the PHP and CPython halves, and 16,200 s otherwise.
- **A boot is READ when its GRADE is rc=0** against its own tick twin: every output SAME, every rc the twin's, no window
  TRUNCATED, and a PHP/CPython half accepted as HALF.

**Order.** Boards are the runtime lane's choice, and each boot's board is reported. Group order across the sessions:
1. t3pg first;
2. then t3mc, t3sm, t3ff;
3. then t3phpa, t3phpb, t3cpya, t3cpyb;
4. then t3pl.

**Tier 1 criteria per boot, read afterwards** (`t3tick-grade.py --tier1` at regrade, as the 2026-12-18 supplement did):
- (ii) MTI from U at most 1 % and (iii) the median record delta within 250,000 ± 1 % are required for a boot's cycles to
  be read.
- (i) is reported but is not required. SQLite's twin u2 is a known outlier of 0.348 % (`results-twin.txt`), so (i)
  fails on t3sm u2 by construction, as it did in the supplement.

**What is read.**
- **The cycles cell is the mean of the two boots' pair changes.** Both readings and their difference go beside it. PHP
  and CPython are joined per boot pair as before: u1 and p1 from -a, p2 and u2 from -b.
- **The N = 1 readings and their run-time-rule verdicts stay on record.**
- **The run-time rule is applied to the mean** of the two tick boots' run-time changes, against the same plain mean,
  with the same 0.12 points. Where that verdict differs from the N = 1 verdict, both are reported.

**Predictions.**
- **Each row's second boot reads within 0.25 points of its first,** in cycles outside the kernel and in run time.
  - The first boots' repeat spreads within a boot are at most 0.454 % per arm (SQLite protected).
  - A row beyond 0.25 points is reported as not reproduced at N = 2, with both readings.
- **PostgreSQL.** If the 1.86-point gap between cycles and run time is real, the second boot reads cycles near +9.5 %
  and run time near +7.7 % again, a gap within 0.25 points of 1.86. A gap below 1.0 point means the first boot's cycles
  were not representative.
- **Program instructions** are expected within 0.02 points of the first boot in every row, since the binaries and
  inputs are the same.

## Amendment 1b: three more t3sm boots on board 3 (written 2026-12-26 17:00-17:30 +08, after board 3's N = 2 boots were read, before any of these boots; board 3 offered by the runtime lane)

**Why.** SQLite did not reproduce at N = 2, which is a failed prediction of Amendment 1. Its board 3 boot of
2026-12-26 read:
- cycles outside the kernel +4.108 %, against +4.665 % on board 1 on 2026-12-18 (-0.557 points);
- run time +3.220 %, against +3.622 % (-0.402 points);
- program instructions +0.707 %, against +0.708 %.

The binaries and inputs are the same. Between the two boots the stock cycles outside the kernel moved +0.45 %, and the
protected ones -0.09 %. Within each boot the stock repeats agree to 0.05 %.

The other rows read on board 3 all reproduced within 0.09 points: memcached, mruby, PostgreSQL, FFmpeg and perl
(makerand). PostgreSQL's 1.86-point gap between cycles and run time reproduced to 0.001 points. The readings are in
`results-board.txt`.

Two boots on two boards cannot tell apart three readings of SQLite's difference:
- boot-to-boot variance on one board;
- a board difference;
- an outlier boot.

**Images, twin and grader: unchanged.**
- TK-SC-LPF-t3sm, `818b84d7…`, with twin `6b851e60384ced14`.
- `t3tick-grade.py` `c8244977db5c538b`.

**The session.** `orch-t3n2.sh` (Amendment 1), unchanged:
- BRD=3, TAG0=8db8f9cda, `VKC_GROUPS="t3sm t3sm t3sm"`, PR = this commit;
- three boots in one session, each with the 30,600 s bound, about 3 h in all;
- a boot is READ when its GRADE is rc=0 against its own tick twin, as in Amendment 1.

The session's gate (Amendment 1's heading and the rows) is unchanged by this amendment. Its stubbed dry run on board 3's
real N = 2 t3sm capture is in `dry-runs-n2.txt`.

**Read at regrade** (`--tier1`, as Amendment 1):
- (ii) and (iii) are required;
- (i) is reported, since it fails on t3-sqlite u2 by construction.

**What is read.**
- **SQLite's and mruby's cycles cells** are the mean over every READ t3sm tick boot: N = 1, N = 2 and these three, up
  to five boots. Each boot's reading goes beside the mean, with two summaries:
  - the board 3 boots' mean and span (up to four);
  - board 1's single reading.
- **The run-time rule** is applied to the mean of all READ t3sm tick boots, against the same plain means (SQLite
  +3.561 %, mruby +3.683 %), with the same 0.12 points. The N = 1 and N = 2 verdicts stay on record:
  - SQLite at N = 1 read the tick boot (gap 0.061);
  - SQLite on the two-boot mean reads the plain boots (gap 0.140).

**Predictions (SQLite cycles outside the kernel; S = the span of the four board 3 readings).**
- **S ≤ 0.25 points.**
  - One board repeats tightly, and board 1's +4.665 % differs from board 3 by board or by an outlier boot.
  - With one board 1 boot, these two cannot be told apart, and the report says so.
- **S > 0.5 points.**
  - SQLite's cycles cell carries boot-level variance of that size on one board.
  - The cell is the mean of all READ boots, with the span over all of them reported as its uncertainty.
- **0.25 < S ≤ 0.5:** reported as such, with both summaries.
- **The same three bands are read for SQLite's run time,** and are reported beside the cycles.
- **mruby:** each new boot within 0.25 points of the mean of its first two (cycles +3.476 %, run time +3.499 %).
- **Program instructions:** within 0.02 points of +0.707 % (SQLite) and +1.712 % (mruby) in every boot.

**What this cannot settle.**
- **Board.** Board 1 is in the runtime lane's kff session. Without a second board 1 boot, the board difference and an
  outlier boot stay confounded.
- **Cause.** The tick log counts cycles; it does not say why a 25-second command's stock arm moved 0.45 % between boots.
  SQLite is the shortest command in Table 3 (25.6 s, about 2,560 ticks per command).
