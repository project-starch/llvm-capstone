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
