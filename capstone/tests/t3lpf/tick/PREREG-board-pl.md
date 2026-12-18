# Table 3's cycles column, the perl (makerand) row (pre-registration)

Written 2026-12-19 by the nested lane. The tick twin of this row was running when this was written, and had not been
read. No board boot had happened. The runtime lane asked for this row after the seven-row result (2cd4af5b60b6), and chose
the variant below. It extends `PREREG-board.md` (add5fb15726e) and the lane doc's pre-registration ("Table 3's cycles
column on the Optimized footing", 2026-12-15 13:00 +08, Amendments 1 and 2) to one more row. Everything not stated here is
as there.

## Why makerand only, and what that means for the cell

On this footing Table 3's perl row is the SPEC full test (makerand plus test.pl) of the lpf-ports sv-heads pair
(`../../lpf-ports/`, CF-SC-LPF-ftsv). The full test cannot be read with this instrument. The tickc tick log holds 2^20
records, 10,485 s at HZ=100 (`apply-ticklog.py`, TICKLOG_CAP). One test.pl command alone ran 11,142.69 s (stock) and
11,674.37 s (heads) on the board (`../../lpf-ports/results-board.txt`, ftsv run1).

So this row runs SPEC's test `makerand.pl` alone, as Line B's perl row did (lane doc, Amendment 3 to the Table 3 board
pre-registration, 2026-12-01). Three caveats go beside the cell wherever it is quoted:
1. **It is a different workload from the row's run-time cell.** The run-time cell is the full test; this cell is
   makerand only.
2. **makerand exercises the nested allocator very little.** It is a loop of `rand`, `int` and one `print` in a thousand.
3. **The run-time rule is restated for this row** (below). It compares against a single plain reading, at N=1.

The cell is labelled **"perl (makerand)"** in every result file, never "perl".

## The image

- **TK-SC-LPF-t3pl**, built by `build-tick-payloads.sh pl` with the other seven's recipe (`tickc/make-payload.sh`, tickc
  kernel, ticklog/sbi-tick firmware, FW_FAST_RDTIME=y, KEEP=y, the sstc DTB `daf7b7ffffc3afd2`).
- fw_payload.bin sha256 `da683235b00766f74ae03f0b37e6ae983010a7b03806b99c34310679faf84f7c`, 19,565,064 bytes.
- **Overlay `ovlt-pl`:** `ovl-pl` plus the ZZ-TICK-dump stage (`bf839e557b6de538`), as for the other seven.
  - `ovl-pl` is made by `make-t3-lpf.py` v12, `T3_WARMUP=1`, app `perlmk`.
  - v12 adds only that app. Its control: v12 remakes `ovl-mc` file for file.
  - The stage `T1-perlmk` (title `t3-perlmk`) runs one discarded warm-up, then u1 p1 p2 u2.
  - The command line is runcpu's, `-I. -I./lib makerand.pl`. The output is makerand.out.
- **The natives are the lpf-ports LPF pair:** perl-stock `ba409ffa4881319e` against perl-heads `2aeb893af5a2b2b4`.
  These are the natives of CF-SC-LPF-ftsv.
- **The input** is SPEC's test makerand.pl (`0a4aec21bcf1218f`). It is the same file ftsv's stage holds.
- `/init` is init-t3 (`f452e46b`), with smoke `8a464c11`, as for the other seven.

## The twin, `tktwin/pl-on` (Sstc on), before any board

It runs under `tick-twin.sh` and the QEMU lock, as the other seven did. Predictions:
- **T1.** `warm-key.py` v2 lies in [0, +0.15 %] (Amendment 2's band). Both readings are kept: against 0.1 % and against
  the band.
- **T3.** M-path machine-timer interrupts from U are at most 1 % of each window's ticks.
- **T4.** Every output equals SPEC's makerand.out (`539d02dc`, data/test/output), and every rc is 0.
  - This replaces T4's "the t3lpf twin of the same overlay", because no plain t3lpf twin of perl exists.
  - Line B's twin-pl1 read this file.

A failure of T1, T3 or T4 stops the work before any board boot.

## The board session

The session is `orch-t3tick-pl.sh`. It is `orch-t3tick.sh` with three changes only:
- the group t3pl is allowed;
- `T1_MODE=run` accepts t3pl as the Tier 1 group;
- it gates on this file (`PRF=PREREG-board-pl.md`).

| board | waits for | Tier 1 | groups | about | leaves |
|---|---|---|---|---|---|
| 1, or any free board | that board's last done file (no session pending) | run, on t3pl itself | t3pl | 0.5-1 h | that board's fallback |

- **Tier 1 is this boot's own.** It runs `t3tick-grade.py --tier1` against the pl-on twin, with criteria (i)-(iii) as
  pre-registered for t3mc:
  - (i) program instructions within 0.2 % of the twin's;
  - (ii) MTI from U at most 1 %;
  - (iii) the median record delta within 250,000 ± 1 %.

  It also needs every output SAME as the twin's. A failure of any kind flashes back, and the row stays not measured.
- **Grader:** `t3tick-grade.py` `c8244977db5c538b`, unchanged.
- **Bound:** 16,200 s. That is four commands and a warm-up of about 250 s each on the board (ftsv run0 read 247.7 s),
  plus a table of about 125,000 records to dump.

## What is read afterwards, and what is expected

- **Cycles outside the kernel and program instructions** are read as for the other seven:
  mean(p1, p2) / mean(u1, u2) - 1, N=1 per pair. Every capture is regraded at source before any number is committed.
- **The run-time rule, restated for this row.**
  - The tick boot's run-time change is compared with the single plain makerand reading on this footing. That reading is
    ftsv's run0: stock 247.73 s against heads 247.67 s, **-0.024 %**.
  - Within 0.12 points, the cell carries both columns from the tick boot. Beyond that, run time stays from the plain
    reading and the gap is reported.
  - That plain reading is weaker than the other rows' in four ways:
    - it is N=1, one run per arm;
    - its stage order is not counterbalanced;
    - it ran under the SPEC chain's `run.sh` on the kcf loader kernel, not under init-t3 on tickc;
    - it ran with no warm-up.

    So a gap is reported as a disagreement between two harnesses, not as a tick-kernel effect.
- **Expectation, not a gate.** A cycles change within ±0.5 % of zero, given the plain -0.024 % and caveat 2. A cell
  below about 0.15 % in magnitude is reported as not distinguishable from zero, by the T1 key's resolution (lane doc,
  "What T1 cannot tell apart").

The row's image, twin and grader become this file's rows in an amendment below, written after the twin is read and
before the boot. The session gates on that commit.

## Amendment 1: the rows (written 2026-12-19 after the twin was read, before any board boot)

**The twin, `tktwin/pl-on`, holds T1, T3 and T4** (`results-twin.txt`, "pl-on"):
- **T1.** `warm-key.py` v2 reads +0.0920 %. That is inside Amendment 2's [0, +0.15 %] band and also under the original
  0.1 %.
- **T3.** There are 0 M-path machine-timer interrupts from U in every window.
- **T4.** All four outputs, and the warm-up's, are SPEC's makerand.out (`539d02dc`), with rc 0 and empty stderr.
- **The twin's pair** (QEMU, -icount, not a run-time measurement): program instructions +3.944 %, cycles outside the
  kernel +3.944 %, repeat spreads 0.021 % or less. Line B's Full-ports twin read +3.695 %.

**The grader on this twin** (the controls B and B' of `PREREG-board.md`, rerun for this row):
- read as a capture at shift 7, it gives TIER1 FAIL on (iii) in all four commands (78,125), exit 1;
- with `--expect-delta 78125`, it gives TIER1 PASS and GRADE OK, exit 0, with all four outputs SAME.

**Rows.** The session gates on these:

| image | fw_payload.bin sha256 | tick twin boot.log sha16 (Sstc on) |
|---|---|---|
| TK-SC-LPF-t3pl | da683235b00766f74ae03f0b37e6ae983010a7b03806b99c34310679faf84f7c | ee95ae926c5c5818 |

| grader | sha16 |
|---|---|
| t3tick-grade.py | c8244977db5c538b |

## Amendment 2: two further readings, P1 and P2 (written 2026-12-19 01:40 +08, after the t3pl board boot, before either boot below; agreed with the runtime lane)

**Why.** The t3pl board boot (2026-12-19 00:39-01:15 +08; `results-board.txt`, the perl (makerand) block) read:
- run time +3.263 %;
- cycles outside the kernel +3.286 %;
- program instructions +3.933 %.

The registered plain reading, ftsv's run0, is -0.024 %. That is a gap of 3.287 points, and the expectation of ±0.5 % was
missed. Both readings run the same two natives on the same input. The causes not yet separated are:
- the kernel: kcf, fpga-final of 2026-12-01 plus the pselect loader patch, against tickc;
- the harness: SPEC run.sh against init-t3;
- the position: ftsv's stock run0 is the boot's first command, with no warm-up.

Those results stand as read under the rule as registered. This amendment adds two readings and changes the rule's
comparison for the run-time cell, for the reason given under P1.

### P1: the plain t3 reading, CF-SC-LPF-t3pl, two boots

- **The image.** `ovl-pl` (the same overlay as t3pl, without ZZ-TICK-dump) on the plain Optimized kernel. It is made by
  `build-payloads.sh pl`: trapk/fpga-final/make-payload.sh, FW_FAST_RDTIME=y, the sstc DTB. This is how the other seven
  rows' plain images were made.
- **Its plain twin** `trapk/run-t3lpf-pl` (`t3twin.sh pl`, 2026-12-19 01:21-01:26 +08) is graded by `t3-read-rt.py`
  against itself:
  - exit 0, with every output SPEC's makerand.out (`539d02dc`) and rc 0;
  - against another row's twin (mc), exit 2 (no reference command).
- **Two boots on two boards**, u1 p1 p2 u2 after a discarded warm-up, as the other seven rows' plain boots. Each is graded
  by `t3-read-rt.py` against the plain twin (outputs SAME, rc 0, control, done).
- **The rule, amended.** The run-time comparison for this cell is the t3pl tick boot's +3.263 % against **the mean of
  the two P1 readings**, which replaces ftsv's run0.
  - Within 0.12 points, the cell carries both columns from the tick boot. Beyond that, run time comes from the P1
    mean, and the gap is reported.
  - The ftsv run0 comparison stays on record as what was registered. It was missed by 3.287 points.
  - Reason for the change: P1 is the same harness, kernel family and position as the other seven rows' plain readings,
    so the rule then compares like with like, as it does for them.
- **Predictions.**
  - If the tick kernel leaves makerand's run time comparable, each P1 boot reads within about 0.12 points of +3.263 %.
  - If the t3pl tick boot is itself anomalous, P1 reads near 0 %.
  - Each boot's repeat spreads are reported beside it.

### P2: makerand alone under SPEC run.sh on kcf, order swapped across two boots

- **The images.** `lpfports/mk/make-ovl-mk.py` copies ftsv's overlay whole and cuts each stage's run.sh to command 0
  (makerand, the stage's own native), with `commands=1`. Nothing else in run.sh changes: the env, the copy, the hash and
  in-band blocks. stages.bound is 3,600 s per stage.
  - CF-SC-LPF-ftmkA runs stock (ba409ffa) first, then heads (2aeb893a).
  - CF-SC-LPF-ftmkB runs heads first, then stock.
  - Both are made by `vc4kab/make-payload-ft.sh kcf` with the sstc DTB, as ftsv was. The kernel's `.text` and
    `.head.text` equal ftsv's.
  - There is no twin. The pins are the image hash and SPEC's makerand.out.
- **The reader** is `mk-read.py`. Per stage, it reads the QSTEP rc, command 0's rc and seconds (up1 - up0), and the
  sha256 of makerand.out decoded from its in-band block, with interleaved kernel lines removed as INBAND does. It exits 0
  only with the control line, both stages, every rc 0 and every output equal to SPEC's.
- **The reader's controls** (2026-12-19):
  - on ftsv's board capture it reads 247.73 s against 247.67 s, -0.024 %, exit 0. That is the registered reading,
    reproduced;
  - one base64 character changed in makerand.out: exit 1;
  - the heads stage cut away: exit 1;
  - the control line altered: exit 1;
  - a printk line spliced into the block: exit 0, = SPEC;
  - the t3pl tick capture: exit 1, unknown stages.
- **One session, board 3**, groups `ftmkA ftmkB`: two boots, one reading per arm per boot.
- **The question, and what each answer predicts.**
  - **Position (first-command excess):** in each boot the first command reads high, whichever arm it is. ftmkA reads
    low or negative, as ftsv did, and ftmkB reads high. The mean of the two changes lands near +3.3 %.
  - **Kernel (kcf) or harness (run.sh):** both orders read near 0 %, within ±0.5 %, and so does their mean.
  - A reading that fits neither is reported as such.
- **What P2 cannot settle.** The row's run-time cell is the full test (heads against stock, run0 + run1, about 11,390 s
  per stage). makerand is 248 s of that. A 3-point under-read on makerand alone would move the full-test ratio by about
  0.07 points. P2 bounds the harness, kernel and position effect on a short command. It says nothing about test.pl,
  which runs second in both ftsv stages, so P2 is never quoted as protecting the +4.69 % full-test cell. That cell's own
  caveat stays as recorded: its stage order is not counterbalanced, and heads ran second.

### The sessions and rows

The session is `orch-pl2.sh`. It is the runtime lane's orch-t3v3.sh (`7e84e408d85ac9e4`) with these changes only:
- it gates on this file at a commit on origin/nested-workloads;
- the readers pinned below;
- the groups `t3pl`, `ftmkA` and `ftmkB`;
- bounds of 16,200 s for t3pl and 7,200 s for ftmk*.

| board | waits for | groups | leaves |
|---|---|---|---|
| 1 | b1-T3KP-20261219.done | t3pl | b42c8c644 |
| 2 | b2-T3K-20261218.done | t3pl | 14f2ef81a |
| 3 | b3-T3K-20261218.done | ftmkA ftmkB | 8db8f9cda |

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| CF-SC-LPF-t3pl | b78422d8c072ac5e174f3751991963f79465fbb17b857da7bb926e40a66d440a | 70bc162061a447d5 |
| CF-SC-LPF-ftmkA | 1b785cff6f0d20c43ff03787bf951294e1fa92479969e123eef3faa09fbf0440 | - |
| CF-SC-LPF-ftmkB | bca4e0eefec9cab192f96d6f73ebf0b5a9186a7891d1e8327a37eccf1c9e209f | - |

| reader | sha16 |
|---|---|
| t3-read-rt.py | 7f33fa7fbaa8d97f |
| mk-read.py | 89084302988a8224 |

## Amendment 3: the 2×2, kernel × harness (written 2026-12-19 before either new boot; asked by the runtime lane)

**Why.** For the same two natives on makerand, the board run-time change depends on the setting. The twin, in both
settings, reads +3.94 % in program instructions (`mk-opcount-twin.txt`).

| | run.sh (SPEC harness) | init-t3 |
|---|---|---|
| **kcf** (fpga-final of 2026-12-01 + pselect loader patch) | P2: **+0.030 %** (stock 247.80 / 247.85 s, heads 247.87 / 247.93 s) | **new: kpl** |
| **fpga-final** (current, the plain Optimized kernel) | **new: fmkA, fmkB** | P1: **+1.922 %** (stock 246.53 / 246.49, 247.05 / 246.85 s; heads 251.36 / 251.35, 251.39 / 251.79 s) |

**The two new cells.**
- **kcf × init-t3: CF-SC-LPF-kpl, two boots on two boards.**
  - It is `ovl-pl` (the P1 overlay, init-t3, a warm-up, then u1 p1 p2 u2) on the kcf loader kernel, made by
    `vc4kab/make-payload-ft.sh kcf` with the sstc DTB.
  - Its kernel `.text` and `.head.text` equal ftsv's.
  - It is read by `t3-read-rt.py` against the plain t3pl twin (70bc162061a447d5), whose outputs are SPEC's makerand.out.
- **fpga-final × run.sh: CF-SC-LPF-fmkA (stock first) and CF-SC-LPF-fmkB (heads first), two boots on one board.**
  - These are P2's overlays (ftsv's run.sh cut to makerand) on trapk/fpga-final, made by its make-payload.sh with
    FW_FAST_RDTIME=y and the sstc DTB, as the t3lpf plain images were.
  - They are read by `mk-read.py`.
- **Held equal** in all four cells:
  - base-rootfs.cpio, which is byte-equal between kcf and fpga-final;
  - the firmware recipe (sbi-keep, KEEP=y, FW_FAST_RDTIME=y);
  - the sstc DTB;
  - the seal (vc4k e4040462f);
  - the natives and the input.

**Predictions** for each new cell's pair change, as the mean of its two boots. "Near" means within 0.5 points. The two
known cells are 1.9 points apart.
- **Kernel-driven:** the result follows the kernel column. kpl reads near P2 (≈ +0.03 %), and fmk near P1
  (≈ +1.92 %).
- **Harness-driven:** the result follows the harness row. kpl reads near P1 (≈ +1.92 %), and fmk near P2 (≈ +0.03 %).
- **Interaction:** neither pattern holds. Examples: both new cells near the same value, or only one of them matching
  either pattern. This is reported as an interaction, with the four cells' numbers.

The per-arm absolute seconds of every command are reported for each cell, because the arms moved in opposite
directions between P1 and P2: stock is 247.8 s against 246.5-247.1 s, and heads is 247.9 s against 251.4-251.8 s.

**What this does not change.** The cell's run time under Amendment 2 is +1.922 %, the P1 mean, with cycles at +3.286 %.
The 2×2 is diagnostic, and no cell of Table 3 is re-read from it. Whatever the result, the setting-dependence is
reported beside the perl row's cells.

**The functional twins** (`twin-2x2.sh`, 2026-12-19; QEMU times are not a measurement):
- mk2x2-kpl (`dff31c3d03e45971`): `t3-read-rt.py` against the t3pl twin exits 0, with all four outputs SAME.
- mk2x2-fmkA (`34f4c96c47eae106`) and mk2x2-fmkB (`4a48f03c8d531af9`): `mk-read.py` exits 0 on each, with
  makerand.out = SPEC in every stage.

**The sessions** use `orch-pl3.sh`, which is `orch-pl2.sh` with the groups kpl, fmkA and fmkB in place of P1's and
P2's. It gates on this file.

| board | waits for | groups | leaves |
|---|---|---|---|
| 1 | b1-PL2-20261219.done | kpl | b42c8c644 |
| 2 | b2-PL2-20261219.done | kpl | 14f2ef81a |
| 3 | b3-PL2-20261219.done | fmkA fmkB | 8db8f9cda |

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| CF-SC-LPF-kpl | f86fe7f65fcacedd1fc9e3d0e7e63eb4f09b38c873b8d41eb792d0e318d92a49 | 70bc162061a447d5 |
| CF-SC-LPF-fmkA | d2b522741cc0219d23319112afcb523bcc167cb469c0e47ddbe21bb72e9db2b3 | - |
| CF-SC-LPF-fmkB | c4a147365020b4e06e295bdbe719c7ac346fe5944caf55e3cf345e68a052715c | - |

The readers' rows are Amendment 2's: t3-read-rt.py `7f33fa7fbaa8d97f`, mk-read.py `89084302988a8224`.
