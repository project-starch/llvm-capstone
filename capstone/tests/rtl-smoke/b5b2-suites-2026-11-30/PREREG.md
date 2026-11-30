# b5b2-suites-2026-11-30: the embedded suites on Line B's final seals, Full against +Spatial (PREREG)

Runtime lane, 2026-11-30, written before any image of this kit is fixed and before any boot. It implements item 3
of phase 2 of the Line B completion plan (docs/plans/2026-11-28-line-b-completion.md, dev b2802f6c3231) and answers
the paper's appendix table tab:appx-suites (BEEBS 93, upstream allocator 80, through malloc 13; RV8 7;
CoreMark-derived 1), which on P1 compares +Spatial and Full.

## The arms

| | CF (Full) | CS (+Spatial) |
|---|---|---|
| Seal | b42c8c644 | 14f2ef81a |
| Kernel and firmware | the campaign's CF (trapk/fpga-final, sbi-keep keep-tags on, FW_FAST_RDTIME) | the campaign's CS (trapk/fpga-final-spatial) |
| Images | **the same B5TL1 images on both** | the same |

- **Images:** the compiler lane's build (c4/lineb-suites/all-cap): the B5TL1 SDK with its extra flags,
  `-DBENCH_USER_COUNTERS`, `--layout default`, **K0 only**. All 103 programs; P1's four exclusions stand
  (qrduino-libc, matmult, sglib-arraysort, rv8-bigint).
- **Why K0 only** (the compiler lane, from capstone/benchmarks/virtual README "Layout control" and build.py): K1-K3
  place heap.c inside a fixed region, to equalise two arms whose heap.c differs in size. Here both arms run one
  binary, so placement is equal by construction; under `--layout default` K1-K3 are byte copies of K0 (rv8-primes
  K0-K3 all sha256 523d8a6f…).
- **Why the same images:** on Line B, +Spatial is a seal, not a software arm, as in the SPEC campaign
  (b5b2-campaign, dev a95c81fccb52). The difference read is the cost of the temporal machinery on the same program.
- **Plain** is not an arm of this kit: the paper's table does not compare against Plain, and rvbase runs only on
  board 2 until ISSUES I-18 is understood. It can join in an amendment with its K0-K3 rotation (P1's Plain method).

## The harness and the schedule

- P1's scheme unchanged (make-kits.py): each program runs 4 processes of args `1 5` (one warm-up, five timed
  iterations); the four non-reentrant programs (nonreentrant.txt) run 11 processes of `0 1`.
- **Counters:** cycles and instret read in the process's own context (`-DBENCH_USER_COUNTERS`). Each session's first
  stage is the compiler lane's ctrprobe2 (the counters' slope check), and `ctl/empty` and `ctl/loop` run in every
  boot: instret(loop) − instret(empty) must equal 20,000,002 exactly.
- **Packaging:** each boot's payload ≤ 26,000,000 B. If all 103 programs do not fit, they split into fixed groups,
  the same groups on both arms. C10: above 20 MB a payload proceeds by the size rule only, citing the first boot.
- **Order, one board (board 3, b42c8c644 resident):** CF, flash to 14f2ef81a, CS, CS, flash back, CF. Each letter is
  one complete pass of every group. Flashes follow the board-run procedure (sealed bitstream, sha256 before, name
  read back after).
- **Bound per boot:** 3 × the kit's cost model (make-kits.py plan(); about 2.4 h for all 103 programs from P1's board
  constants, which included a launcher Line B does not have).

## Reading (runtime lane, at source)

- Per program, per arm, the median over its processes of each process's mean cycles per timed iteration. The change
  is CF / CS − 1. Geometric mean per suite and subset (BEEBS 93, upstream 80, through malloc 13, RV8 7,
  CoreMark-derived 1), with two-level bootstrap 95 % intervals (perf-analyze.py, as P1).
- A program reads only if every iteration of every process prints `check=` with its expected value and exits 0.
- A boot reads only if it reaches its last process and the controls pass. A silent stop is NO READING, never a
  partial pass.
- **Positive control for the reader:** one perturbed `check=` in a copy of a real capture must read FAIL, and one
  perturbed cycle count must move that program's ratio.

## Predictions (written before any image or boot)

- **S1.** Every program passes its check on both arms, every boot. The controls read 20,000,002 exactly.
- **S2.** Upstream BEEBS (80 programs, no lifetime records in either build on P1) reads within ±0.2 % on CF
  against CS in geometric mean. Here the image is the same and the seals differ, so a non-zero value would be a cost
  of the Full core on code with no lifetime operations.
- **S3.** The through-malloc subset (13) reads CF slower than CS. No band: no Line B row predicts it; P1 read
  +4.65 % [+4.40, +4.90] on another core and a different arm definition.
- **S4.** RV8 and CoreMark-derived within ±0.3 %.
- **No band stops a run.** P1's numbers are references only.

## Disclosures

- On P1 the two arms were two SDKs on one bitstream; here they are one image on two seals. The tables measure
  different things, and the RESULTS will say so.
- The kernel's time inside a process's iterations (exits, page faults, the timer) is counted, as on P1.
- Each seal's own core differs beyond the temporal machinery (14f2ef81a is the spatial-only core). The SPEC campaign's
  Phase B is the same comparison on large programs.

## Before the first boot (Amendment 1, required)

The compiler lane's K0-only rebuild, its group split and payloads, each fw_payload.bin sha256 and size, the twin
replay of every payload on the campaign's twin (every check equal, the controls exact), the stubbed dry run of the
board lane's orchestrator, and preflight's exit line.
