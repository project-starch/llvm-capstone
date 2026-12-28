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

## Amendment 4: the full test in both stage orders, CF-SC-LPF-kffA and -kffB (written 2026-12-24 07:30-08:30 +08, before either twin was read and before any boot; asked by the runtime lane)

**Why.** Table 3's perl run-time cell is the SPEC full test, heads against stock, **+4.69 %**. It is the mean of three
boots of CF-SC-LPF-ftsv (`e2d8a27e`) on the kcf loader kernel, under SPEC run.sh, recomputed here from the captures:

| session | board | stock run0 + run1 (s) | heads run0 + run1 (s) | stage change | makerand | test.pl |
|---|---|---|---|---|---|---|
| b3-PT-20261210T1646 | 3 | 247.73 + 11,142.69 | 247.67 + 11,674.37 | +4.667 % | -0.024 % | +4.772 % |
| b3-PT2-20261210T1646 | 3 | 247.81 + 11,141.83 | 247.90 + 11,676.46 | +4.695 % | +0.036 % | +4.798 % |
| b2-PT3-20261210T1646 | 2 | 247.59 + 11,145.02 | 247.89 + 11,681.38 | +4.711 % | +0.121 % | +4.813 % |

The mean is +4.691 %, and the three readings span 0.044 points. In every boot the stock stage ran first and heads
second, so the cell carries the caveat "stage order not counterbalanced, heads second". This amendment tests that caveat.

**The images.** Both are built by `make-payload-ft2.sh kff` (6a24a61655c5).
- **The kernel, c4/agpft/kff,** is a cp -a of trapk/fpga-final taken 2026-12-19 plus the pselect loader patch
  (1d4ecda3f49f). Its vmlinux.o `.text` (`c63b02447a9b572c`) and `.head.text` (`410d6f36805be3e7`) are byte-equal to
  kcf's, the kernel all three ftsv boots ran.
- **CF-SC-LPF-kffA (stock first).**
  - Its overlay is ftsv's overlay file for file, and `overlay.cpio` and `initramfs.cpio` are byte-equal to ftsv's.
  - Its Image differs from ftsv's Image in 46 bytes only: the two copies of the kernel version banner (build number and
    date, the same length).
  - So kffA is ftsv again, built a second time.
- **CF-SC-LPF-kffB (heads first).**
  - Its overlay (`lpfports/mk/ovl-ftsvB`) is ftsv's with one file changed, `stages.order`, which lists the heads stage
    first. `stages.bound` stays at 21,600 s per stage.
  - Its Image has kffA's `.text` placement (`_stext` 0xffffffff80002000) and the same rodata offset. It differs from
    kffA's only inside the gzip-compressed embedded initramfs, which is in init memory and freed after boot.
  - After boot, the only difference from kffA is the content of `stages.order`.

**The twins, before any boot.** `lpfports/mk/twin-kff.sh` runs each image as ftsv's twin was run (`../../lpf-ports/twin.sh`:
run-trap-q-long.sh, fw-y, 962M, the CF auipcgp twin, Sstc off, under the QEMU lock). It grades with
`grade-spec-chain-v2.py`, then `results-ft.py` and `ft-read-gate.py` on each stage, with kffB's stages in its boot order.
Both twins were started 2026-12-24 07:21 +08, unread.
- **Prediction:** each stage of each twin reads as ftsv's twin did:
  - MISS, specdiff 1/2 (leaky-magic.t), with `makerand.out` `539d02dc` and `test.out` `d9e88cdc`, and FT-READ-GATE PASS;
  - one cause-28 fault per stage at pc `0x3ff7c01528`, with ra `0x3ff7c32908` in the stock stage and `0x3ff7c32ad0`
    in the heads stage.
- A twin that reads otherwise stops the work before any boot.
- The twins' boot.log hashes become the rows' twin column in Amendment 4a, written after the twins are read and before
  any boot. The session gates on that commit.

**The boots.** Two boots, kffA and kffB, on two boards (the runtime lane's choice of board), each in its own session:
flash vc4k e4040462f with readback, one boot, then flash the board's fallback back.
- **The session** is the runtime lane's `orch-vkc2.sh` ftsv path, applied to these two images:
  - stages in each image's boot order;
  - SPEC_STAGE_ROOT `lpfports/root-ftsv`;
  - the gate is this file at the Amendment 4a commit on origin/nested-workloads.
- **A boot is READ only when all of these hold:**
  - the payload hash matches its row and the DTB is the (c) DTB;
  - the console carries the riscv-timer sstc line, and the readback after the run names e4040462f;
  - the grade carries C=ok, and both stages read MISS (specdiff 1/2);
  - FT-READ-GATE PASS on both stages.
- **The graders,** as orch-vkc2.sh pins them:
  - `grade-spec-chain-v2.py` `b976d2884c8c42d5`;
  - `results-ft.py` `f56047dac0156a0c`;
  - `ft-read-gate.py` `0886435ece7b5c44`.
- **Bound: 30,000 s per boot,** orch-vkc2.sh's bound for ftsv.
  - The three ftsv boots ended at board uptime 23,745-23,752 s, and the b3-PT session ran 24,031 s from start to unbook.
  - A bound of 23,000 s would cut every boot inside the heads stage's test.pl.
- **Optional second pair.** If the boards are free, the runtime lane may run kffA and kffB again with the boards
  swapped. The predictions below then apply to each order's mean over its two boots.
- **Regrading.** Every capture is regraded by this lane at source with the same three graders before any number is
  committed. The per-stage output hashes and the fault lines are reported beside each boot.

**What is read.** For each boot:
- the stage change, (heads run0 + run1) / (stock run0 + run1) - 1;
- makerand's change and test.pl's change separately;
- every command's absolute seconds, and its position in the boot.

Δ = kffA's stage change minus kffB's.

**Predictions.** The threshold of 0.15 points is about three times the span of the three ftsv readings.
- **R (replication).** kffA reads within 0.15 points of +4.691 %, the ftsv mean.
  - If it does not, the report says that ftsv's reading was not reproduced on an image that differs from it only in
    its version banner. The order comparison is then reported against kffA, and carries that spread.
- **No position effect:** |Δ| ≤ 0.15 points.
  - The caveat is then closed at that resolution, and +4.69 % stands.
  - The mean of the two orders is reported beside it.
- **Heads second reads high:** Δ > 0.15 points.
  - The order-free estimate is the mean of kffA and kffB, and Δ/2 is the share of position.
  - That mean replaces the caveat as the number reported beside +4.69 %.
- **Heads second reads low:** Δ < -0.15 points. Same treatment, reported as such.
- **Expectation, not a gate:** no position effect. P2 read makerand at +0.028 % with stock first and +0.032 % with
  heads first, on kcf under run.sh. makerand is about 2 % of the boot, and test.pl is not covered by P2.

**What this cannot settle.**
- **Kernel layout.** Both images keep kcf's `.text`, the build the +4.69 % was measured on. This amendment says nothing
  about how the full test would read on the fpga-final layout, which moved makerand by about 2 to 3 points (Amendment 3).
- **Board.** With one boot per order on two boards, order and board are confounded. The bound on that is the three ftsv
  readings: board 2 read +4.711 % and board 3 read +4.667 % and +4.695 %. The optional swapped pair removes the
  confound.
- **N.** Each order has N = 1 unless the second pair runs.

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| CF-SC-LPF-kffA | 6b54a35e76b0d0ef11aca1a6bc062651e5a7d4159d18d6b22e55ff9728b05b50 | (Amendment 4a) |
| CF-SC-LPF-kffB | d2dec5eb0609ff0df3baa6ae64109fd7304a37b2b46ae9e40af01aa698decc13 | (Amendment 4a) |

## Amendment 4a: the twins' rows (written 2026-12-24 10:50-11:10 +08, after both twins were read, before any boot)

Both twins ran under `twin-kff.sh` as Amendment 4 states: kffA 2026-12-24 07:21-08:27 +08, kffB 09:40-10:44 +08 (it
waited on the QEMU lock behind another twin). Their result lines are in `results-twin.txt`.

**Every prediction held, in both twins.**
- **Grade.** `B5B2-SPECCHAIN C=ok`, both stages MISS, done=yes. Each MISS is specdiff 1/2: test.out fails on
  leaky-magic.t only, and makerand.out passes. Each stage's 2/2 commands end with rc 0.
- **FT-READ-GATE PASS on all four stages:** `@@PSEL` native rc 138 = protected rc 138, makerand.out `539d02dc`,
  test.out `d9e88cdc`.
- **Outputs.** All four stages give byte-equal files: makerand.err `e3b0c442`, makerand.out `539d02dc`, test.err
  `94638056`, test.out `d9e88cdc`, test.out.mis `2cb134c2`.
- **Faults.** One cause-28 fault per stage, at pc `0x3ff7c01528`, each with its own ra:

| twin | first stage | fault 1: uptime, pid, ra | second stage | fault 2: uptime, pid, ra |
|---|---|---|---|---|
| kffA | stock | 340.6 s, 242, `0x3ff7c32908` | heads | 2,180.7 s, 1245, `0x3ff7c32ad0` |
| kffB | heads | 287.0 s, 242, `0x3ff7c32ad0` | stock | 2,254.1 s, 1245, `0x3ff7c32908` |

- **Order.** In kffB the heads stage runs first. Its fault carries the heads ra and the heads code range
  (`0x3ff7c00000-0x3ff7e41000`), and the stock stage follows with the stock ones (`-0x3ff7e3f000`). So the order change
  reached the boot as intended, and changed nothing else the twin can see.

The QEMU seconds are not a measurement. As in Amendment 4, a twin cannot say anything about run time.

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| CF-SC-LPF-kffA | 6b54a35e76b0d0ef11aca1a6bc062651e5a7d4159d18d6b22e55ff9728b05b50 | 2219aa785922a91a |
| CF-SC-LPF-kffB | d2dec5eb0609ff0df3baa6ae64109fd7304a37b2b46ae9e40af01aa698decc13 | 2bb24362f6bce343 |

Each payload was re-hashed after its twin and matches its row. The boots gate on this commit, with everything else as
in Amendment 4.

## Amendment 5: one board boot of TK-SC-LPF-ft22, the full test with a 2^22 tick log (written 2026-12-26 18:20-19:00 +08, after the row twin was read, before any boot; asked by the runtime lane)

**Why.** The cycles column of Table 3 reads perl on makerand alone ("perl (makerand)"), because the tickc table holds
2^20 records, about 10,485 s at HZ=100, and the full test runs about 23,750 s. `ft22/README.md` built the image that can
read the whole full test: TK-SC-LPF-ft22 on tickc22p (tickc + TICKLOG_CAP 2^22 + the pselect6 loader patch). Its memory
twin showed that the table fits and survives the console. This amendment registers one board boot of that image, its
reader, and the session that runs it. Whether the reading enters Table 3 is the project lead's call.

**The image.** TK-SC-LPF-ft22, as in `ft22/README.md` section 3: fw_payload.bin `8a8fabf5…50d0f5` (re-hashed
2026-12-26), the (c) DTB `daf7b7ffffc3afd2`. Its stages are ftsv's two perl stages, stock then heads (`stages.bound`
21,600 s each), then ZZ-TICK-dump (14,400 s).

**The row twin, `tktwin/ft22-on`** (`ft22/tick-twin-ft22-on.sh`, 2026-12-26 17:08-18:18 +08).
- It is the memory twin's script with its one twin-only change undone: the overlay keeps the payload's own /init, so the
  twin boots the payload's initramfs content. The overlay cpio was checked against the payload's: 669 entries, equal
  names, modes and data.
- Its boot.log sha16 is `155c680a948751a6`, the row's twin column. Result lines: `ft22/twin-on-result-lines.txt`.
- **Grade.** `B5B2-SPECCHAIN C=ok`, both perl stages MISS on specdiff 1/2 (leaky-magic.t), FT-READ-GATE PASS on each
  (`@@PSEL` native = protected = 138, makerand.out `539d02dc`, test.out `d9e88cdc`). ZZ-TICK-dump reads MISS because
  it is not a SPEC stage, as in the memory twin.
- **Table.** n = 2,399,138 of 4,194,304, lost 0, the sha256 and size match `@@TICKLOG-SHA`.
- **Read by ft-tick-read.py** (`--icount-shift 7 --expect-delta 78125`): GRADE OK, every Tier 1 part 2 check ok.

| command | program instructions, stock | heads | change |
|---|---|---|---|
| makerand | 2,853,834,122 | 2,966,053,339 | +3.932 % |
| test.pl | 82,082,778,548 | 84,226,554,335 | +2.612 % |
| stage (both) | 84,936,612,670 | 87,192,607,674 | +2.656 % |

- **Check against an independent reference.** makerand's program instructions under run.sh, counted by the opcount
  plugin over the image region (`mk-opcount-twin.txt`), are 2,851,299,064 stock and 2,963,519,687 heads. The tick
  reading is +0.089 % and +0.085 % above them; the bound set before the twin ran was 0.2 %.
- **Why that check was needed.** The memory twin read +0.90 % above opcount on both arms. Its sampler (awk every 15 s)
  runs in user mode during the commands. The twin without it closes the gap to under 0.1 %, as predicted. So the memory
  twin's counts carry the sampler, and only `ft22-on` is the row twin.

**The reader, `ft22/ft-tick-read.py`.** No grader read a full-test tick capture before: `t3tick-grade.py` expects
init-t3's stages, and `t3-read-board.py`'s marker regex cannot read the full test's `@@SPEC-END` lines.
- It is `t3-read-board.py`'s arithmetic (49a75ffd39bc187c) on the full test's markers. It decodes the table with the
  pinned `read-ticklog.py` (502e7573da1e8adb) and requires cap 4,194,304, lost 0 and n < cap.
- Each command's window is the ticks between its `@@SPEC-END` up0 and up1. Both stages must each carry one
  `@@SPEC-STAGE … commands=2` line and one `@@SPEC-END` for each of commands 0 and 1.
- It prints run time, cycles, cycles outside the kernel and program instructions per command, then PAIR lines for
  makerand, test.pl and the stage. Each PAIR line names the stage that ran first.
- Tier 1 part 2 holds per command: (ii) M-path MTI from U at most 1 % of the window's ticks; (iii) the median record
  delta within 250,000 ± 1 % (HZ=100 at 25 MHz).
- A failed or truncated command gives exit 1. An unreadable table or capture gives exit 2.
- **Controls** (`ft22/reader-controls.txt`, `ft22/controls.sh`): fifteen, each with the expected exit status, and all
  fifteen as expected.

| control | expected | got |
|---|---|---|
| ft22-on, ft22-mem (twin unit and delta) | 0 | 0, 0 |
| table re-encoded unchanged (a control for the edits) | 0 | 0 |
| table cut; one sha digit flipped; a `@@SPEC-END` removed; a stage duplicated; lost = 1 with a matching sha | 2 | 2 each |
| the last up1 moved past the table | 1 | 1 (TRUNCATED) |
| no icount shift; the board delta on a twin | 1 | 1 ((iii) fails) |
| the t3pl twin; the t3pl board capture (cap 2^20) | 2 | 2 |
| MTI from U on every 50th record | 1 | 1 ((ii) 2.000 %) |
| the two stage names swapped | 0 | 0, "first in boot: heads", signs inverted |

- **What the controls cannot show.** Control n10 is a real board capture (\r, kernel lines spliced into program lines),
  and the reader decoded its table and stopped at the cap check. So the table decode on board format is exercised.
  What is not exercised is the matching of `@@QSTEP-BEGIN`, `@@SPEC-STAGE` and `@@SPEC-END` on a board-format full-test
  capture, because none with a 2^22 table exists yet. A defect there gives NO READING with the capture kept, and the
  capture can be regraded. It does not lose the boot's data.

**The session, `ft22/orch-ft22.sh`.** The runtime lane's `orch-kff.sh` (4a3549d3fb32), changed in these places only
(its header lists them):
- the group is ft22 only;
- the gate is this file at PR on origin/nested-workloads. It must carry this amendment's heading once, the image's row
  with the sha16 of `tktwin/ft22-on/boot.log` once, and the `ft-tick-read.py` row with that file's own sha16 once;
- the chain grader gets the dump stage in its stage list, because it refuses an unlisted stage. The full-test gate
  (results-ft.py + ft-read-gate.py) runs on the two perl stages only;
- after FT-READ-GATE PASS on both stages, `ft-tick-read.py` reads `uart.txt`. A non-zero exit makes the boot NO READING;
- `DRY_FTR_ARGS` passes the twin unit and delta to the reader, and is refused outside a dry run.
Flash vc4k e4040462f with readback, one boot, then flash the board's fallback back. The runtime lane chooses the board
and arms the session.

**Bound: 40,000 s.**
- The perl stages end near 24,000 s of board uptime: the three ftsv boots ended at 23,745-23,752 s.
- The dump is the unknown. On 2026-12-26's board captures, base64 ran 12.0-20.8 characters per tick record (t3pl,
  t3sm, t3mc, t3ff, t3pg). The board table should hold about 2.4 M records, like the twins, so the dump is about 29-50
  M characters.
- The console ran a flat 5,778 characters/s on t3pg from 0.3 to 7 MB of capture, so it is UART-limited. At that rate
  the dump takes 5,000-8,700 s; at the slowest rate seen before (5.1 KB/s), up to 9,800 s.
- So a boot ends near 29,000-34,000 s. A bound of 40,000 s leaves 6,000 s spare. The dump stage's own 14,400 s bound is
  above the dump's highest estimate.
- **Not measured:** that the console rate stays flat to 50 MB. The rate was measured up to 7 MB, 4 to 7 times less
  than the expected dump, and the console client appends each chunk to one growing string, whose copy cost grows with
  the capture. A slowdown of up to about 1.7 times at the high estimate still fits the bound.
- **Silence.** The supervisor stops a run after 1,200 s with no new byte. The tick kernel prints a `TRAPTEST: tick` line
  about every 120 s, and the twin's longest gap between timestamped lines is 121 s.

**A boot is READ only when all of these hold:**
- the payload hash matches its row and the DTB is the (c) DTB;
- the console carries the riscv-timer sstc line, and the readback after the run names e4040462f;
- the grade carries C=ok, and both perl stages read MISS (specdiff 1/2);
- FT-READ-GATE PASS on both perl stages;
- `ft-tick-read.py` exits 0: cap 2^22, lost 0, n < cap, every command rc 0 and inside the table, Tier 1 part 2 on all
  four commands.

This lane regrades the capture at source with the same graders and the reader before any number is committed.

**What is read.** Per command, run time, cycles outside the kernel and program instructions. Then the change, heads
against stock, for makerand, test.pl and the stage.

**Predictions.**
- **P1, program instructions, makerand:** +3.93 ± 0.02 %. Both twins read +3.932 %, and the t3pl board +3.933 %.
- **P2, program instructions, test.pl:** within 0.2 points of the row twin's +2.612 %. test.pl runs timing-dependent
  tests, so the board's path can differ from the twin's a little; the memory twin read +2.603 %.
- **No point prediction for run time or cycles outside the kernel.** makerand's run-time change has moved with the
  kernel's layout alone (`results-board.txt`, the 2×2): +0.03 % on kcf, +1.9 to +2.8 % on fpga-final, +3.263 % on tickc.
  tickc22p is a fourth layout. Its `.text` is tickc's with 11,504 symbols shifted by +52 bytes from
  `sublet_kslot_tagged` on. Earlier layouts do not predict how this one reads.
- **The comparison, reported with the layout caveat:** the stage's run-time change against ftsv's +4.691 % (kcf, three
  boots) and against kffA's and kffB's (kcf, Amendment 4). Each of those also carries its own layout.

**What this cannot settle.**
- **N = 1, one board.** No spread is measured.
- **Layout.** A cycles reading on tickc22p belongs to tickc22p, and the report says so.
- **Board memory.** Only the twin measured memory: about 657 MiB available at the sampled minimum, with QEMU's map.
- **Position.** Heads runs second, as in ftsv and kffA.

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| TK-SC-LPF-ft22 | 8a8fabf57c73b20b99cebbbd08f56297f82287eb4ce7daf6c697bc9fb550d0f5 | 155c680a948751a6 |

| file | sha16 |
|---|---|
| ft-tick-read.py | 9634bf46ca362f3f |
| orch-ft22.sh | 4300174cb001cbd0 |

Both hashes name the running copies (`ft22/RAN-SHA256.txt`). `orch-ft22.sh` is committed byte-equal. The committed
`ft-tick-read.py` has its one absolute path sanitized, so it hashes differently and must not be used to grade.

The dry runs of `orch-ft22.sh` are appended to `ft22/dry-runs-ft22.txt` and committed before the session is armed.

## Amendment 5a: a second board boot of TK-SC-LPF-ft22 (written 2026-12-27 05:10-05:30 +08, after Amendment 5's boot was read, before this boot; asked by the runtime lane)

**Why.** Amendment 5's boot is the only full-test perl tick reading, and every other row in the cycles column has two or
more. This boot makes it N = 2 on the same board. It also tests the cause given for Amendment 5's P1 miss
(`results-board.txt`): /init's user-mode tick loop runs inside the command windows, and the reader counts it as program
instructions.

**What is the same.** The same image, the same reader and the same session as Amendment 5:
- the image row, the reader row and the orchestrator hash are the ones in Amendment 5. This amendment does not repeat
  them, because `orch-ft22.sh` requires each row to appear in the document exactly once;
- the same bound (40,000 s), READ criteria and regrade at source;
- `orch-ft22.sh` runs unchanged. Its gates look for exactly one `## Amendment 5: ` heading, which this heading does not
  match;
- the board is board 3 again, with e4040462f flashed and 8db8f9cda left after the session.

**What is read.** As in Amendment 5: per command, run time, cycles outside the kernel and program instructions, and the
change, heads against stock. In addition, `ft22/count-window-ticks.py` (885be8b94751cbe2) gives the number of tick-loop
passes in each makerand window: s for stock, h for heads. Each window is about 245-252 s long and the loop's period is
about 120.5 s, so each count is 2 or 3.

**Predictions.**
- **P1a, makerand program instructions:** +3.932 + 0.022 × (h − s) points, ± 0.01.
  - So +3.932 % when the counts are equal, +3.955 % when stock has one fewer pass, and +3.910 % when heads has one fewer.
  - The 0.022 is one pass of about 0.63 M instructions, measured three ways on Amendment 5's boot (0.63-0.65 M).
  - If P1a fails, the cause given for Amendment 5's miss is incomplete, and that is reported.
- **P2a, test.pl program instructions:** within 0.2 points of +2.612 %, as P2.
- **P3a, the stage's run time and cycles outside the kernel:** each within 0.25 points of Amendment 5's boot (+4.622 %,
  +4.680 %).
  - Basis: on one board, the long rows repeat closely. mruby's five tick boots span 0.04-0.05 points.
  - The full test runs about 11,000 s per arm, against mruby's 420 s.
  - SQLite's 0.42-point span comes from a 25 s command, and is no guide for this row.

**The cell.** The full-test perl cycles cell, on tickc22p, is the mean of the two READ boots, with their span reported
beside it:
- span ≤ 0.25 points: the mean is the cell;
- span between 0.25 and 0.5 points: the mean is the cell, and the span is reported with it as the boot-level
  uncertainty;
- span > 0.5 points: the two boots disagree. Both readings are reported, and the cell is not formed from them alone.

The same holds for run time. The layout caveat stays: these readings belong to tickc22p, and they are compared with ftsv's
+4.691 % and with kffA's and kffB's under that caveat.

**What this cannot settle.**
- **Board-to-board spread:** both boots are on board 3.
- **Position:** heads runs second in both.
- **Layout:** as in Amendment 5.

The dry run of `orch-ft22.sh` against this commit is appended to `ft22/dry-runs-ft22.txt` before the session is armed.

## Amendment 5b: one TK-SC-LPF-ft22 boot on board 1 and one on board 2 (written 2026-12-27 07:00-07:30 +08, after Amendment 4's four kff boots were read, before Amendment 5a's boot is read and before either boot below; proposed by this lane to the runtime lane)

**Why.** Amendment 5a gives the full-test perl tick cell N = 2, both on board 3, and lists board-to-board spread among
what it cannot settle. Amendment 4's reading (`results-board.txt`, d0ad64516ee9) has since measured that spread on run
time: four kff boots on boards 1 and 2 span 0.196 points, and two boots of the same image on the two boards differ by
0.089 (kffA) and 0.175 points (kffB). That is about four times the 0.044 of the three ftsv boots. One boot on each of
boards 1 and 2 puts the tick cell on three boards.

**What is the same.** The same image, reader, session and READ criteria as Amendments 5 and 5a:
- the image row, the reader row and the orchestrator hash are Amendment 5's, not repeated here, for the reason 5a gives;
- `orch-ft22.sh` runs unchanged (4300174cb001cbd0). Its gates look for exactly one `## Amendment 5: ` heading, which this
  heading does not match;
- the bound is 40,000 s. Amendment 5's boot ended 8,100 s inside it, on board 3;
- every capture is regraded at source with the pinned graders and `ft-tick-read.py`, and `ft22/count-window-ticks.py`
  (885be8b94751cbe2) counts the tick-loop passes in each makerand window (s for stock, h for heads).

**What differs.** Only the board:
- board 1: BRD=1, e4040462f flashed with readback, b42c8c644 left after the session;
- board 2: BRD=2, e4040462f flashed with readback, 14f2ef81a left after the session.
Each board runs one boot in its own session, armed by the runtime lane.

**Predictions, for each boot separately.**
- **P1b, makerand program instructions:** +3.932 + 0.022 × (h − s) points, ± 0.01, as P1a. Program instructions do not
  depend on the board apart from the tick-loop passes, so this holds on every board or the cause given for Amendment
  5's miss is incomplete.
- **P2b, test.pl program instructions:** within 0.2 points of +2.612 %, as P2 and P2a.
- **P3b, the stage's run time and cycles outside the kernel:** each within 0.3 points of Amendment 5's boot (+4.622 %,
  +4.680 %).
  - Basis: the kff boots of one image on boards 1 and 2 differ by up to 0.175 points. 0.3 allows that plus board 3's
    own boot-to-boot spread, which Amendment 5a measures.
  - A boot outside 0.3 points is a board effect larger than Amendment 4 saw, and is reported as such.

**What each boot reads if board spread is all of the residual, or none of it (asked by the runtime lane).** The
residual is the gap between board 3's ft22 stage change and the kcf-layout readings. The reference is board 3's mean
over its READ ft22 boots, written B3 (run time +4.622 % and cycles +4.680 % from Amendment 5 alone). The board offsets
come from the stock-first kcf boots against board 3's (ftsv b3 +4.667 and +4.695, mean +4.681):
- board 1: kffA #1, +4.757, offset +0.076;
- board 2: ftsv b2 +4.711 and kffA #2 +4.668, mean +4.690, offset +0.009.

| hypothesis | board 1 run time / cycles | board 2 run time / cycles |
|---|---|---|
| board spread is all of it (kcf offsets carry over) | B3 + 0.076 (+4.698 / +4.756) | B3 + 0.009 (+4.631 / +4.689) |
| board spread is none of it | B3 (+4.622 / +4.680) | B3 (+4.622 / +4.680) |

- **These boots cannot tell the two apart.** The hypotheses differ by 0.076 points on board 1 and 0.009 on board 2.
  One boot of one image on two boards has differed by 0.089 and 0.175 points (Amendment 4). Each offset is itself one
  or two boots. The report does not assign the residual to board or layout from these boots, whichever value they read.
- **What the boots do discriminate:**
  - a board effect larger than Amendment 4 saw: P3b fails (a boot more than 0.3 points from Amendment 5's);
  - program instructions: if the tick loop is the whole cause of Amendment 5's P1 miss, P1b holds on boards 1 and 2
    with their own pass counts. If it fails on a board while holding on board 3, the cause has a part that depends on
    the board, and that is reported.

**The cell.** If either boot here is READ, this rule replaces Amendment 5a's. The full-test perl cycles cell on tickc22p
is the mean of every READ ft22 boot (board 3's one or two, and boards 1 and 2), with its span over boots:
- span ≤ 0.3 points: the mean is the cell;
- span between 0.3 and 0.5 points: the mean is the cell, and the span is reported with it as the boot-level
  uncertainty;
- span > 0.5 points: the boots disagree. Every reading is reported, and no cell is formed from them.

The same holds for run time. Board 3's mean (Amendment 5a's cell) is reported beside it. The layout caveat stays: these
readings belong to tickc22p, and they are compared with ftsv's +4.691 % and with Amendment 4's +4.713 % (stock first)
under it. If neither boot here is READ, Amendment 5a's rule stands.

**What this cannot settle.**
- **Position:** heads runs second in every ft22 boot. Amendment 4 measured position on run time (Delta -0.064 points)
  on the kcf layout, not on tickc22p and not on cycles.
- **Layout:** as in Amendment 5.
- **N per board:** one boot each on boards 1 and 2.

The dry runs of `orch-ft22.sh` against this commit, one per board, are appended to `ft22/dry-runs-ft22.txt` before
either session is armed.

## Amendment 6: TK-SC-LPF-ft22B, the full-test tick boot with the heads stage first, one boot on board 3 (written 2026-12-27 14:40-15:10 +08, after Amendment 5a's boot was read, before the image is built, before its twin and before any boot; asked by the runtime lane)

**Why.** Every ft22 boot runs stock first. Amendment 4 measured stage order on run time on the kcf layout (Delta
-0.064 points). It did not measure it on tickc22p or on cycles. ft22B is ft22 with the two perl stages swapped, so it
reads position on the tick cell's own layout. The same boot moves both makerand windows against /init's tick loop, so
it also checks out of sample the cause given for Amendment 5's P1 miss.

**The image, to be built after this commit.**
- Overlay `ovlt-ft22B`: `cp -a ovlt-ft22`, then `stages.order` lists B5TL1P (heads) first, B5TL1 (stock) second and
  ZZ-TICK-dump third. Nothing else changes: `diff -rq` against ovlt-ft22 must show that one file. This is how kffB was
  made from kffA (Amendment 4).
- Payload: `tickc22p-make-payload.sh ovlt-ft22B TK-SC-LPF-ft22B`, with the same DTB (fpga-final caplifive-b5b2-sstc.dtb),
  `FW_FAST_RDTIME=y`, firmware source and kernel tree as ft22.
- Check before the twin: the new Image's text must match ft22's. That means the same System.map and the same vmlinux
  section sizes, with differences only in the embedded initramfs and the version banner. If not, the work stops.
- Twin: `tick-twin-ft22-on.sh` with the kernel and overlay pointed at ft22B. It is run the same way under the QEMU
  lock, and graded with the pinned graders and `ft-tick-read.py` (`--icount-shift 7 --expect-delta 78125`).
- Twin prediction: both perl stages MISS on specdiff 1/2 (leaky-magic.t), FT-READ-GATE PASS on both, ZZ-TICK-dump
  MISS, and ft-tick-read.py exit 0 with every PAIR line saying `first in boot: heads`. A twin that reads otherwise stops
  the work.
- Amendment 6a, written after the twin and before any boot, gives the image row (fw_payload sha256 and the twin
  boot.log sha16) and the orchestrator hash.

**The session.** `orch-ft22b.sh` is a copy of `orch-ft22.sh`. orch-ft22.sh is left alone because it is running the 5b
sessions. Only these change:
- the group is ft22B and its image TK-SC-LPF-ft22B;
- the stages are in boot order (B5TL1P, B5TL1, ZZ-TICK-dump);
- the twin path is ft22B's;
- the heading gate is `## Amendment 6: `, which must occur once.
Everything else is the same as Amendment 5: graders and reader at their pins, the READ list, regrade at source, and the
40,000 s bound. Board 3: e4040462f flashed with readback, 8db8f9cda left after the session. One boot.
- **READ additionally requires** every PAIR line of ft-tick-read.py to say `first in boot: heads`.

**Where the tick passes fall, worked out before the build.** /init's loop prints a tick every ~120.5 s. Its uptimes
repeat between boots to within 0.4 s: Amendment 5's and 5a's boots put ticks at 163.4, 283.9, 404.4 ... 12,092.3/12,092.6,
12,212.7/12,213.0, 12,333.2/12,333.5, 12,453.9/12,454.0, 12,574.3/12,574.5 s. Projected windows, from those two boots'
own command lengths and gaps (makerand to test.pl 5.2-5.6 s, stage to stage 190.0-190.2 s):
- **heads makerand:** [60.6, 312.7] s. It holds the ticks at 163.4 and 283.9, so **h = 2**. The next tick, 404.4, lies
  92 s past the window's end.
- **stock makerand:** heads test.pl (11,737.9-11,748.5 s) and the gap put it at [12,246, 12,491] to [12,257, 12,501] s.
  It holds the ticks at 12,333 and 12,454, so **s = 2**.
  - The tick at 12,213 would enter only if the window opened 33-44 s earlier, which needs heads test.pl that much
    shorter.
  - A third tick needs the window to open within ~4 s before a tick, because three ticks span 241 s and stock makerand
    runs 245 s.
  - Amendment 4's heads-first boots support the timeline's shape: their heads-to-stock gap is 186.9-187.2 s, and heads
    test.pl ran ~4 s longer in the first position than in the second.
- So **h - s = 0** is expected, not the swap to h - s = -1. Board 3's boots read 2/3 only because heads makerand
  happened to open 4-5 s before a tick (a 252 s window holds three ticks only if it opens within ~11 s before one).

**Predictions.**
- **P1c, makerand program instructions:** +3.932 + 0.022 × (h − s) points, ± 0.01, with h and s from
  count-window-ticks.py on this capture. At the expected 2/2 that is **+3.932 ± 0.01**.
  - In counts, about stock 2,853.20-2,853.21 M and heads 2,965.40-2,965.43 M. The heads arm loses one pass against
    board 3's 2,966.06 M and lands where the t3pl boots read with two passes (2,965,404,777).
  - What this tests: whether the board's makerand change falls from +3.955 % to +3.932 % when the two arms hold equal
    passes. The tick-loop explanation predicts that; a property of the image or board would keep it at +3.955 %. The
    two bands are 0.023 apart and do not overlap.
  - It does not test the term at h − s = −1. Only a 2/3 or 3/2 outcome would. If the counts differ from 2/2, the
    conditional form still applies to the counts read, and the report says which counts arrived.
- **P2c, test.pl program instructions:** within 0.2 points of +2.615 % (the mean of +2.612 and +2.618).
- **P3c, position on tickc22p.** The stage's run time and its cycles outside the kernel are compared with board 3's
  stock-first mean (+4.577 % and +4.637 %). Delta_t = board 3 mean − ft22B, for each of the two.
  - **No position effect:** |Delta_t| ≤ 0.15 points, as Amendment 4's threshold. Board 3's two boots differ by 0.086
    and 0.090. A single boot set against a mean of two therefore resolves Delta_t to about 0.1-0.15 points, and smaller
    effects are not excluded.
  - **Heads second reads high (Delta_t > 0.15) or low (Delta_t < -0.15):** reported as such, as in Amendment 4.
  - **Expectation, not a gate:** no position effect, given Amendment 4's -0.064 on kcf. On makerand alone, the arm
    that runs second ran ~0.1 % faster in all four kff boots. Here the stock arm runs second, so makerand's run-time
    change should read ~0.2 points above board 3's +2.91-3.10 %.

**The cell.** ft22B does not enter Amendment 5b's mean. It is the position arm:
- if |Delta_t| ≤ 0.15 on cycles, 5b's cell stands and ft22B is reported beside it;
- if |Delta_t| > 0.15, the order-free estimate is the mean of 5b's cell and ft22B, and Delta_t/2 is the share of
  position. That mean is reported beside the cell, as Amendment 4 prescribes.

**What this cannot settle.**
- **Board:** ft22B runs on board 3 only. Its comparison with board 3's stock-first mean is within one board.
- **N = 1** for heads first.
- **Layout:** as in Amendment 5.

## Amendment 6a: TK-SC-LPF-ft22B's row, its twin and the orchestrator (2026-12-27, after the twin was read, before any boot; the time is this commit's, in git log)

**The image check passed before the twin** (Amendment 6's stop rule).
- The Images are the same size, 21,662,208 bytes, and the vmlinux sections are the same size: text 3,383,666,
  data 10,235,420, bss 347,714.
- System.map differs in one line only: `__irf_end` moves by one byte, 0x…80e65a0b to 0x…80e65a0c, at the end of the
  embedded initramfs. `_stext`, `_etext` and `__init_begin` are equal.
- The differing byte runs of the Image are:
  - the embedded compressed initramfs (0x8c50b0-0xe65a10);
  - the two copies of the version banner (#218 to #219, 21 bytes each);
  - the GNU build-id (20 bytes).
- `diff -rq` of ovlt-ft22B against ovlt-ft22 shows one file, `stages.order` (B5TL1P, B5TL1, ZZ-TICK-dump).
- Payload hashes: `ft22/SHA256SUMS-TK-SC-LPF-ft22B.txt`. fw_payload.bin is 23,759,368 bytes, fast-path-refs=2.

**The twin, `tktwin/ft22B-on`** (`ft22/tick-twin-ft22B-on.sh`, 2026-12-27 14:19-15:26 +08, under the QEMU lock). It is
tick-twin-ft22-on.sh with K and O pointed at ft22B and nothing else changed. Its result lines are in
`ft22/twin-ft22B-on-result-lines.txt`, graded with the pinned graders:
- C=ok, both perl stages MISS on specdiff 1/2, ZZ-TICK-dump MISS, FT-READ-GATE PASS on both (PSEL native =
  protected = 138, makerand.out `539d02dc`, test.out `d9e88cdc`);
- the tick table was frozen at n = 2,399,250 with lost = 0, and the sha256 decoded from the console matches;
- ft-tick-read.py exits 0, all four commands pass Tier 1 part 2, and **all 9 PAIR lines say `first in boot: heads`**.

The twin prediction held. The twin's changes, set against ft22's twin (stock first), are QEMU readings, not
measurements:

| reading | ft22 twin (stock first) | ft22B twin (heads first) |
|---|---|---|
| makerand program instructions | +3.932 % | +3.932 % |
| test.pl program instructions | +2.612 % | +2.617 % |
| stage cycles outside the kernel | +2.659 % | +2.664 % |

The twin's tick passes are 3 and 3 in makerand. The twin clock is not the board's, so this says nothing about P1c's
h and s.

**Rows.** The orchestrator's gate needs this row exactly once:

| image | fw_payload.bin sha256 | twin boot.log sha16 |
|---|---|---|
| TK-SC-LPF-ft22B | 9e8be9328a9732d754f72ce8b2697771fac0a9be2714e37ff6f8807303ffd484 | 2acbfc3ac562f827 |

ft-tick-read.py's row is Amendment 5's and is not repeated. `orch-ft22b.sh` is `59f874f85088c179` (sanitized copy
`ft22/orch-ft22b.sh`). It differs from orch-ft22.sh (4300174cb001cbd0) only as Amendment 6 lists. Its dry runs
come after this commit and are kept in `ft22/dry-runs-ft22.txt`.

**Correction of three headings.** The "written" times in the headings of Amendments 5a, 5b and 6 were set by hand and
are not the commit times:

| amendment | heading says | commit | committed |
|---|---|---|---|
| 5a | 05:10-05:30 +08 | 9a04b97b92a5 | 05:09:42 +08 |
| 5b | 07:00-07:30 +08 | de734be65666 | 06:56:43 +08 |
| 6 | 14:40-15:10 +08 | 31412641cd87 | 14:18:09 +08 |

The order the headings claim still holds:
- 5a and 5b were committed before their boots' gates;
- 6 was committed and pushed (push 14:18:17 +08) before the build began: ovlt-ft22B's stages.order was written
  at 14:18:36 and the kernel banner reads 14:18:57.

The headings are left as pushed; this table is the correction. From here on, a heading's time is the commit time,
read from `git log`, not written in the heading.

## Amendment 6b: TK-SC-LPF-ft22B on boards 1 and 2, one boot each (2026-12-27, after Amendment 5b's two boots were read, before Amendment 6's board-3 boot is read and before either boot below; the time is this commit's, in git log; proposed by the runtime lane)

**Why.** Position is the one caveat left on the tick cell. Amendment 6 tests it with one heads-first boot on board 3,
set against board 3's stock-first mean of two. Boards 1 and 2 now each have one READ stock-first ft22 boot (5b). One
ft22B boot on each gives a heads-first against stock-first pair within each of the three boards.

**Amendment 5b's reading, for the record here** (regraded at source; the full block goes to `results-board.txt`):

| boot | board | h / s | makerand program instr. | test.pl program instr. | stage run time | stage cycles |
|---|---|---|---|---|---|---|
| 5 | 3 | 3 / 2 | +3.955 % | +2.612 % | +4.622 % | +4.680 % |
| 5a | 3 | 3 / 2 | +3.955 % | +2.618 % | +4.532 % | +4.594 % |
| 5b | 1 | 2 / 2 | +3.933 % | +2.617 % | +4.589 % | +4.633 % |
| 5b | 2 | 3 / 2 | +3.955 % | +2.618 % | +4.643 % | +4.696 % |

P1b, P2b and P3b held on both boards. The 5b cell: cycles **+4.651 %** (span 0.102) and run time +4.596 % (span 0.112).

**What is the same as Amendment 6.**
- Same image, row (Amendment 6a) and twin.
- `orch-ft22b.sh` runs unchanged (59f874f85088c179). Its gate looks for exactly one `## Amendment 6: ` heading, and this
  heading does not match it.
- Same READ list as Amendment 6, including 9 of 9 PAIR lines `first in boot: heads`.
- Bound 40,000 s; regrade at source; count-window-ticks.py for h and s.

**What differs.** Only the board:
- board 1: BRD=1, e4040462f flashed with readback, b42c8c644 left after the session;
- board 2: BRD=2, e4040462f flashed with readback, 14f2ef81a left after the session.
Each board runs one boot in its own session, armed by the runtime lane. Dry runs against this commit, one per board,
come before either session is armed.

**Where the tick passes fall, from each board's own 5b command lengths.** The tick loop is phase-locked to boot. 5b's
ticks: board 1 at 163.5, 283.9 ... 12,092.7, 12,213.2, 12,333.6, 12,454.2, 12,574.7 s; board 2 at 163.4, 283.9 ...
12,092.0, 12,212.5, 12,333.0, 12,453.5, 12,574.0 s.
- **Heads makerand** opens at ~60.6 s and runs 251.7 s (board 1) or 252.2 s (board 2), so the window ends at ~312.3 or
  ~312.7. It holds 163.4 and 283.9, so **h = 2** on both boards.
- **Stock makerand** opens after:
  - heads makerand;
  - a 5.5 s gap;
  - heads test.pl, 11,736.3 s (board 1) or 11,745.7 s (board 2), plus 0-4 s for running first (Amendment 4);
  - a stage gap of 190.0-190.2 s.
  - Board 1: opens 12,244-12,248, runs 244.8 s, closes 12,489-12,493. Holds 12,333.6 and 12,454.2, so **s = 2**.
    12,213.2 is 31 s before it opens; 12,574.7 is 81 s after it closes.
  - Board 2: opens 12,254-12,258, runs 245.2 s, closes 12,499-12,503. Holds 12,333.0 and 12,453.5, so **s = 2**.
    12,212.5 is 41 s before it opens; 12,574.0 is 71 s after it closes.
- So **h − s = 0** on both boards.

**Predictions, for each boot separately.**
- **P1d, makerand program instructions:** +3.932 + 0.022 × (h − s), ± 0.01, with h and s read from this capture.
  - At the expected 2/2 this is **+3.932 ± 0.01**, as board 1's 5b boot read (+3.933).
  - Other counts are reported as read, under the same formula.
- **P2d, test.pl program instructions:** within 0.2 points of +2.617 %, the mean of the four READ ft22 boots.

**Position (replaces Amendment 6's P3c reading rule once any boot here is READ).**
- **Per-board Delta_t:**
  - definition: the board's stock-first ft22 reading minus its ft22B reading, for stage run time and for stage cycles
    outside the kernel;
  - the stock-first reading is board 3's mean of two (+4.577 / +4.637), board 1's 5b boot (+4.589 / +4.633) and board
    2's 5b boot (+4.643 / +4.696);
  - each is reported on its own.
- **Pooled Delta_t:** the mean of the per-board Delta_t over the boards whose ft22B boot is READ.
  - **No position effect:** |pooled Delta_t| ≤ 0.15 points on cycles, Amendment 4's threshold.
  - **Heads second reads high or low:** pooled Delta_t > 0.15 or < −0.15. Reported as such.
  - **Board-dependent:** per-board Delta_t of opposite sign, each beyond 0.15. Reported as board-dependent, with no
    pooled verdict.
- **Resolution:** a single boot against a single boot on one board resolves about 0.1-0.15 points. Board 3's two
  stock-first boots differ by 0.086 on cycles. The pooled value over three boards resolves about 0.1. Smaller effects are
  not excluded.
- **Expectation, not a gate:** no position effect. Amendment 4 measured −0.064 on kcf run time. On makerand alone the
  arm that runs second was ~0.1 % faster in all four kff boots, so makerand's run-time change in ft22B should read ~0.2
  points above the same board's stock-first boot.

**The cell.**
- **Order-free estimate:** the mean over boards of each board's (stock-first reading + ft22B reading) / 2, taken over the
  boards whose ft22B is READ. Reported in every case.
- **If |pooled Delta_t| ≤ 0.15 on cycles:** 5b's cell (+4.651 %, or 5b's rule recomputed if more stock-first boots are
  READ) stands. The ft22B mean and the order-free estimate are reported beside it.
- **If |pooled Delta_t| > 0.15:** the order-free estimate is the cell, with pooled Delta_t / 2 as the share of position.
- The same rule applies to run time. The span rule of 5b (0.3 / 0.5) applies to the ft22B boots among themselves.
- **If no ft22B boot is READ:** 5b's cell stands with the position caveat as before.

**What this cannot settle.**
- **N per board:** one heads-first boot and one or two stock-first boots per board.
- **Layout:** as in Amendment 5.
- **Within-board time drift:** the stock-first and heads-first boots on boards 1 and 2 are about 9-18 h apart.

## Amendment 6c: one rerun after a dump lost on the console (2026-12-28, after board 3's ft22B boot ended NO READING, before any rerun and before the ft22B boots on boards 1 and 2 are read; the time is this commit's, in git log)

**What happened on board 3.** The boot ran to its end and took the registered NO READING branch.
- RUN END rc 0. Grader: C=ok, both perl stages MISS as predicted, ZZ-TICK-dump MISS. FT-READ-GATE PASS on both stages.
- `@@TICKLOG-SHA` gives bytes = 104,852,668; the kernel froze the table at n = 2,383,001, lost = 0.
- `ft-tick-read.py` exit 2: `read-ticklog: UNREADABLE: decode failed: CRC check failed`. Regraded at source with the
  pinned reader, the same exit and line. uart.txt sha16 `2c3e901506e5384c`, 42,036,023 bytes (`ft22/RAN-SHA256.txt`).
- **The console lost 76 base64 characters, about 57 bytes, inside the dump** (`ft22/dump-lines.py`):
  - the block holds 535,527 lines: 60 `TRAPTEST: tick` lines, which the reader strips, and 535,467 base64 lines;
  - every base64 line is 76 characters except the last (28) and three at 34.6 % of the block, 14 lines apart: 48, 54
    and 126 characters. 126 is two lines joined with their newline lost;
  - 48 + 54 + 126 = 228 = 3 × 76, so four lines became three, and the block's character count is exactly 76 short of
    535,467 full lines plus the 28-character tail;
  - every remaining character is in the base64 alphabet, so only the gzip CRC caught it.
- uart.partial.txt has the same three lines, byte for byte. The loss is upstream of the capture writer: on the board's
  transmit path, the wire or the console host. This boot cannot say which.
- **The table was intact up to the loss** (`ft22/dump-prefix.py`). The base64 before the first damaged line decodes and
  inflates without error to 36,879,332 bytes, 35.2 % of the table. It starts `TICKLOG3`, and its record count field
  reads 2,383,001, the kernel's n.
- **The four earlier ft22 dumps** (board 3's two ft22 boots, boards 1 and 2's 5b boots), each about 40.7 M base64
  characters, have no damaged line. This is the first loss in five dumps of this size.

**What this lane saw of the lost boot before writing this.** The session log, the grader's verdicts, the line-length
check, the inflated prefix's header, and `count-window-ticks.py` on the console: heads makerand 252.0 s with ticks at
163.4 and 283.9, stock makerand 243.1 s with ticks at 12,332.8 and 12,453.3, so h = 2 and s = 2, as projected. No tick
record was read and no prediction was evaluated. These facts revise nothing below.

**The rule, for any ft22B boot under Amendments 6 and 6b.**
- **A transport NO READING** is a boot with FT-READ-GATE PASS on both stages, `ft-tick-read.py` exit 2 with
  `decode failed`, and `dump-lines.py` showing a damaged line inside the dump: a base64 line of other than 76
  characters before the last, or a foreign line other than `TRAPTEST: tick`. A reader exit on a capture with no damaged
  line is not one; that capture is regraded, as Amendment 5 provides.
  - A loss of exactly one whole line with its newline leaves every length at 76 and is invisible to this check. Such a
    boot is not a transport NO READING under this rule.
- **A transport NO READING gets one rerun** on the same board: the same image row (Amendment 6a), `orch-ft22b.sh` at
  `59f874f85088c179`, the same bound, PR = this commit. A dry run against this commit for that board comes first.
- **Predictions are unchanged.** Board 3: Amendment 6's P1c and P2c. Boards 1 and 2: Amendment 6b's P1d and P2d. In
  each, h and s are read from the rerun's own capture.
- **Position and the cell are Amendment 6b's.** A READ rerun stands in for the lost boot, and the board counts once.
- **A second transport NO READING on the same board ends that board.** 6b's pooled Delta_t is then taken over the boards
  that are READ.
- **The lost boot is reported beside the result** and enters no number.

**What this cannot settle.**
- **The rate.** One loss in five dumps says losses happen, not how often. A rerun may lose bytes again.
- **The cause.** The board's transmit FIFO, the cable and the console host all fit one 57-byte loss. A dump in chunks,
  each with its own CRC and index, would turn a loss into a gap the reader can name. That is an image change, needing a
  new row and a new twin, so it is not made here.
- **Time drift:** board 3's rerun runs one to two days after its stock-first boots.

## Amendment 6d: a second boot in each stage order on every board (2026-12-28, after boards 1 and 2's ft22B boots were read, before board 3's 6c rerun is read and before any boot below; the time is this commit's, in git log; asked by the runtime lane)

**Why.** 6b's per-board Delta_t sets one stock-first boot against one heads-first boot. Boards 1 and 2 read −0.243 and
−0.075 on cycles (`results-board.txt`), and their mean, −0.159, sits at the 0.15 threshold. Board 3's two stock-first
boots differ by 0.086 on cycles. One boot per order cannot tell a position effect from boot-to-boot variation, and board
3's rerun would decide the pooled verdict on one boot. So each board gets a second boot in each order.

**The boots.** Each runs in its own session, armed by the runtime lane, after a dry run against this commit.
- **Boards 1 and 2:** one TK-SC-LPF-ft22B boot (Amendment 6a's row, `orch-ft22b.sh` `59f874f85088c179`), then one
  TK-SC-LPF-ft22 boot (Amendment 5's row, `orch-ft22.sh` `4300174cb001cbd0`). The ft22 session waits for the same
  board's ft22B session to end. TAG0 is b42c8c644 (board 1) and 14f2ef81a (board 2).
  - With the 5b and 6b boots, each board then runs stock-first, heads-first, heads-first, stock-first (ABBA). A drift
    that is linear in time cancels from Delta_t.
- **Board 3:** one more TK-SC-LPF-ft22B boot after its 6c rerun, if that rerun is READ. TAG0 8db8f9cda.
  - If the rerun is a second transport NO READING, board 3 ends, as 6c says. If it is NO READING for any other reason,
    the work on board 3 stops for that reason to be read first.
  - Board 3's order in time is stock-first, stock-first, heads-first, heads-first (AABB), so drift does not cancel there.
- **6c's transport rule applies to every boot here,** ft22 boots included: one rerun on the same board.
- PR = this commit, bound 40,000 s, graders and reader at their pins, regrade at source, as in Amendments 5 and 6.

**Predictions, for each boot separately.**
- **P1e, makerand program instructions:** +3.932 + 0.022 × (h − s) points, ± 0.01, with h and s read from the capture
  by `count-window-ticks.py`. Basis: the six READ boots so far (three at h − s = +1 read +3.955; three at 0 read
  +3.933). The projected counts are 6b's for ft22B (2/2) and 5b's for ft22 (board 1 2/2, board 2 h = 3, s = 2),
  but any count is read under the same formula.
- **P2e, test.pl program instructions:** within 0.2 points of +2.618 %, the mean of the six READ boots (+2.612, +2.618,
  +2.617, +2.618, +2.619, +2.622).

**Position (replaces 6b's per-board definition once any boot here is READ).**
- **Per board and order:** the mean of the board's READ boots in that order, for stage run time and for stage cycles
  outside the kernel. Stock-first: Amendments 5, 5a, 5b and the ft22 boots here. Heads-first: 6b's boots, board 3's 6c
  rerun and the ft22B boots here. A NO READING boot enters nothing.
- **Per-board Delta_t** = stock-first mean − heads-first mean. Each is reported on its own, with the number of boots
  behind each mean.
- **Pooled Delta_t** = the mean of per-board Delta_t over the boards with at least one READ boot in each order. 6b's
  thresholds are unchanged:
  - no position effect: |pooled| ≤ 0.15 on cycles;
  - heads second reads high or low: pooled > 0.15 or < −0.15;
  - board-dependent: per-board values of opposite sign, each beyond 0.15, with no pooled verdict.
- **Boot-to-boot variation, reported beside the verdict:** for each board and order with two READ boots, the difference
  between them. If |pooled| lies beyond 0.15 by less than the largest such difference, the report says the verdict is
  within boot-to-boot variation. This adds a statement, not a gate.
- **Span:** 5b's rule within each board and order. Two boots differing by more than 0.3 on cycles or 0.5 on run time put
  that board outside the pooled value. Its Delta_t is still reported, and the cause is read before any further boot.

**The cell.** 6b's rule, with the means above in place of single boots:
- **Order-free estimate:** the mean over boards of (stock-first mean + heads-first mean) / 2, over the boards with a READ
  boot in each order. It is reported in every case.
- **If |pooled Delta_t| ≤ 0.15 on cycles:** 5b's cell, the mean of every READ stock-first boot, stands. The heads-first
  mean and the order-free estimate are reported beside it.
- **If |pooled Delta_t| > 0.15:** the order-free estimate is the cell, and pooled Delta_t / 2 is the share of position.
- The same rule applies to run time.
- **6b's verdict on the boots before this amendment is still reported,** once board 3's rerun is read, as 6b's. This
  amendment's verdict follows it and replaces it for the cell.

**Expectation, not a gate.** None is stated for the sign or size of the position effect. Before this was written, each
arm ran 11-22 s faster in second position on boards 1 and 2, and makerand's run-time change read ~0.65 above stock-first
where 6 expected ~0.2. The extra boots test whether that holds once each order has two boots.

**What this cannot settle.**
- **N = 2 per order per board,** at best, and board 3's order in time is AABB.
- **Layout:** tickc22p, as in Amendment 5.
- **The rate of console loss:** each further boot is another ~40.7 M-character dump.

## Amendment 6e: the kernel's crng printk removed before the unchanged graders (2026-12-28, POST HOC: after board 1's 6d ft22B boot ended NO READING for this cause and after board 2's 6d ft22B boot was read; before board 3's 6d ft22B and the two 6d ft22 boots are read; the time is this commit's, in git log)

**What happened on board 1.** b1-FT22dB-20261228 ran to its end (RUN END rc 0, readback e4040462f). Its session took
the registered NO READING branch: FT-READ-GATE FAIL on the heads stage, PASS on the stock stage. The cause is in the
capture (uart.txt sha16 a0da1c0efac9c498, 42,081,961 chars, equal to uart.partial.txt), at line 1380:
`@@SPEC-FILE capstone-lifetimes t[12235.930545] random: crng init done` followed by a line `est.out`. The kernel's
one-per-boot `random: crng init done` printk landed inside the SPEC-FILE header of the heads stage's test.out. The
grader removed the interleaved kernel text and was left with `est.out` as a foreign line, so it called the in-band block
unreadable, and results-ft.py found no test.out. The tick dump is CLEAN under dump-lines.py.

**This is not 6c's case.** 6c's transport NO READING needs FT-READ-GATE PASS on both stages and a damaged dump. Here
the dump is clean and one gate fails. 6d's text gives boards 1 and 2 no rule for any other NO READING.

**Prior art.** The train campaign on Optimized met the same printk splitting a SPEC-FILE header in both Plain x264 boots
(`docs/ref/fpga-silicon-measurements-for-paper.md` on dev, "Plain x264, Amendment 6 (post hoc)"). Its rule,
`strip-crng.py` (runtime/b5b2-linux 9acc68fcfd15), removes exactly that kernel line from a capture, byte-exact, before
the unchanged grader. In this campaign the printk lands at 12,227-12,245 s of uptime in ft22B boots and 11,697-11,708 s
in ft22 boots, always in the file dump between the two stages; it split a line once in ten boots.

**What was seen before this was written.** The runtime lane ran the pinned ft-tick-read.py on board 1's capture as a
diagnostic and sent its values (stage cycles +4.695, run time +4.768). This lane saw them. So this rule is post hoc for
board 1's boot, and says so; it is written before the three boots still running are read.

**The rule.**
- `ft22/strip-crng.py` (sha16 70ed2770c0e292b6, a copy of the runtime lane's file) runs once on a raw capture. It
  removes every match of `[<uptime>] random: crng init done` with its line end, and exits 1 if there is more than one
  match. Every pinned tool then runs unchanged on the stripped file: grade-spec-chain-v2.py, results-ft.py,
  ft-read-gate.py, ft-tick-read.py, count-window-ticks.py, dump-lines.py.
- **Scope:** every TK-SC-LPF-ft22 and -ft22B capture of Amendments 5 to 6d, read at regrade. The orchestrators are not
  changed. A session's own verdict stays on record as the session's; the 6e regrade is the reading.
- **The READ list is unchanged** and is applied to the stripped capture. A boot READ after the strip is marked
  "read after strip-crng" wherever it is quoted. Both captures' sha256 go into RAN-SHA256.txt.
- 6c's transport rule is unchanged, and a transport NO READING is judged on the stripped capture.

**The control, run after this commit is pushed (`ft22/strip-control-6e.sh`, driven by `ft22/run-strip-controls-6e.sh`).** For each capture, every tool runs on the
raw and on the stripped file, and the readings are compared. The readings are the SPECCHAIN line, the results-ft.py
output apart from its capture hash, both gate verdicts, the table line, the PAIR lines, GRADE and Tier, the tick counts
and dump-lines' verdict. The grader's count of interleaved lines removed may drop by one; that is expected and is not a
reading.
- **On each of the eight READ captures** (5, 5a, 5b ×2, 6b ×2, board 3's 6c rerun, board 2's 6d ft22B), the strip
  removes exactly one line and the readings are equal.
- **Positive control:** on board 1's 6d ft22B the strip removes one line, and the stripped capture meets the whole READ
  list (both gates PASS, ft-tick-read.py exit 0, 9 of 9 PAIR lines heads-first, dump-lines CLEAN).
- **Negative control:** board 3's first ft22B (transport loss, 6c) stays NO READING after the strip.
- **If any of these fails,** this amendment is void: board 1's 6d ft22B stays NO READING, and a rerun needs an amendment
  of its own.

**If the control holds,** board 1's 6d ft22B enters 6d as a heads-first READ boot, read after strip-crng, and 6d's
position and cell rules apply unchanged. Its session's NO READING stays on record beside it.

**What this cannot settle.**
- **Post hoc for board 1.** The rule was chosen after its values were seen. Its basis is the mechanism, the precedent
  and the control, not the values. The 6d report gives the pooled verdict with and without board 1's 6d ft22B.
- **Other splices.** The rule covers this one printk. Any other kernel line inside a SPEC-FILE block is still a NO
  READING.
