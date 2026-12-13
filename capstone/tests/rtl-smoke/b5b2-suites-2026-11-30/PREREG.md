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

## Amendment 1 (runtime lane, 2026-11-30): images, the counter control, the board; before any boot

**Images (the compiler lane's kit, c4/lineb-suites/kit-su1, read at source).** One group holds all 103 programs, so
there is no split. Each payload starts with SU-ctrprobe, then SU-su1: 440 steps (steps.tsv), K0 only. The kit's tools and result lines are committed at
origin/compiler/stage2-trap-spec cfdcbedbedae (capstone/tests/b5b2-suites-inputs/); its make-suite-stages.py rebuilds the
overlay, steps.tsv and images.sha256 byte for byte (the compiler lane's check).

| arm | seal | fw_payload.bin sha256 | bytes |
|---|---|---|---|
| CF | b42c8c644 | 7bfbe274db0fd8204fc28a90923be9e6860086c96f1d69dc52120dcb7e9bf7a7 | 23,759,368 |
| CS | 14f2ef81a | e3669516fcaaf36191a1e967ef0aa24ff9d3271a71950ed8f3ac51250652fdc2 | 23,759,368 |

The equal sizes are buildroot padding; identity is the hash. Both are above C10's 20 MB working budget and below the
26,000,000 B cap: each boot proceeds by the size rule only, citing the first boot of this kit.

**The counter control is replaced.** "instret(loop) − instret(empty) = 20,000,002 exactly" (S1, The harness) was
written for P1's core. On Line B the process-context instret also counts what the hart retires inside the bracket
outside the program (the kernel's tick entry and the M-mode timer path), so an exact difference is not a prediction
the design makes. The control is now ctrgate.py (c4/lineb-suites, sha16 20c5574e4519b3ca) on each boot's SU-ctrprobe stage:
- D = d(4M) − d(1M) = 6,000,000 + (k4 − k1); a repeat passes if |D − 6,000,000| ≤ 421 × (T1 + T4), with
  T = ⌈cycles / 250,000⌉ + 1, the most HZ = 100 ticks a region of that many cycles spans at 25 MHz.
- PER_TICK = 421 is ticklog v3's CF reading (170 on the kernel entry, 251 on the M-mode MTI path). On CS it is assumed,
  not measured. Whether the real counters pass is read at each boot's first stage, never predicted.
- Every run must end in the hpmcounter3 SIGILL (rc 132): a counter scounteren does not enable traps, so a value read
  from cycle or instret comes from an enabled counter, never a silent 0.
- The gate fires: on a synthetic capture the compiler lane built at the edge, ctrgate reads PASS one unit inside the
  tolerance (ctr-synth-pass, D residual +842, exit 0) and FAIL one unit outside it (ctr-synth-fail, +31,997 against
  31,996, exit 1). Re-run by this lane: exit 0 and exit 1.
- ctl-loop and ctl-empty still run in every boot; their instret difference is reported, not gated.
- S1 now reads: every program passes its check on both arms, every boot, and every boot's SU-ctrprobe passes ctrgate.

**Twin replay: SUITE-TWIN PASS** (the compiler lane ran it; this lane re-ran the reader at source, exit 0).
- Recipe: trapk/camp-twin.sh's exactly. The CF Image on qemu-crv (trap route), the CS Image on qemu-on.sh (spatial
  only), fw-y, BOOT_MEM=962M, run-trap-q-long.sh, under the global QEMU lock. Boot logs (not committed, raw):
  trapk/run-suites-CF/boot.log fc3fe93cc3e943f7 and trapk/run-suites-CS/boot.log e7a402666a6a0294.
- Each twin booted its payload's own Image (found byte-for-byte inside its fw_payload.bin at 0x200000, both arms;
  checked here), with run-trap-q-long.sh's external initrd: every file it shares with the payload's initramfs is equal
  (init included); it adds only /regs, a test binary that /init never calls.
- suite-twin-read.py (cfdcbedbedae; negative-tested by the compiler lane: a clean synthetic pair passes, ten
  mutations each exit 1, one of them differing only across arms): per arm 440 of 440 steps END rc=0, 2,420 BENCH lines
  over 103 programs (the schedule's 99 x 4 x 6 + 4 x 11 x 1), every process BENCH-DONE failed=0 with no BENCH-ERROR or
  VERIFY-FAILED, four ctrprobe ENDs at rc 132; **103 of 103 programs' checks equal CF against CS.**
- **The twin cannot test ctrgate:** QEMU's instret is not the hart's (D read 2.5M-4.0M against 6M; -icount did not
  make it linear), so ctrgate FAILs on the twin by construction. The counters are judged only by each board boot's
  first stage. The twin's ctl-loop (9.46M-11.97M) and ctl-empty (1,040-75,140) instret are readable, not exact.

**The board.** Board 3 holds the attribution session (b5b2-attrib, about 18 h). The order (CF, flash, CS, CS, flash
back, CF) runs whole on ONE board: board 1 or board 3, whichever is free first, with b42c8c644 resident at the start.
Board 1 ran b42c8c644 for Phase B (25 boots); its I-18 boots were all rvbase. Which board is named in the board lane's
dry-run record before the first boot.

**Still owed before the first boot:** the board lane's stubbed dry run of its orchestrator and preflight's exit line.

## Amendment 2 (runtime lane, 2026-12-01): the counter gate is replaced after its first board boot failed; the whole session re-runs

**What happened.** Session su-b3-20261201T0344 (board 3, b42c8c644 resident, no flash) STOPPED after boot 01 SU-CF,
as this PREREG's rule requires: "CTRGATE FAIL on CF ... nothing more runs". Boot 01 read itself:
- RUN END rc=0 and `TRAPTEST: done`;
- grade "done=yes reader=PASS ctrgate=FAIL";
- uart sha16 158da378526da130.

All 8 repeats failed ctrgate. Their D residuals were +70,934 to +89,050, against a tolerance of 18,945, and the excess
grew in proportion to the bracket. Fits by the board lane and the compiler lane agree: E = 6,166 + 0.01267 × cycles,
about 3,170 instructions per 100 Hz tick.

**Cause: this lane's constant.** PER_TICK = 421 is ticklog v3's kernel-entry (170) plus M-mode MTI-path (251) count.
It has two faults:
- it was measured on the qualification kernel trapk/fpga-v1;
- it excludes the tick handler's body, which the U-mode instret counter also counts.

The counters behaved linearly; the model was wrong. (Same class as the tick-log retraction of the same day, dev
43140db4af9b: a figure carried from another configuration.)

**The new gate: ctrgate2.py** (dev f4c22200e3b7, capstone/tests/b5b2-suites-inputs; sha16 23f414eea97a0aac), the
compiler lane's.

Per complete bracket:
- 2n < instret < cycles;
- the excess rate E/cycles ≤ 0.025.

Per run:
- two repeats with complete 1M, 2M and 4M rows;
- the run ends in the hpmcounter3 SIGILL, with no NO TRAP line.

How 0.025 was chosen:
- It is calibrated on boot 01 alone. That boot's highest bracket reads 0.01819, so the bound sits 37 % above it.
- It sits below 0.0436, the lowest rate that an instret counter aliased to cycle would read on these brackets.

Boot 01 is voided below, so the constant never comes from a boot it gates. Resolution: an error in one bracket is
caught once it pushes that bracket past 0.025. On boot 01's rows that takes about 15-26 k on 1M and about 200 k on 8M;
an undercount is caught at instret ≤ 2n.

**Controls, re-run by this lane at source** (make-ctrgate2-controls.py from boot 01's uart; exit status read directly):
- **PASS (exit 0):** real, linear, edge-under (0.0249), and boot 01's raw uart.
- **FAIL (exit 1):** edge-over (0.02501), corrupt1 (one bracket +100,000), zero-instret, zero-cycles, alias
  (instret = cycles), undercount, notrap, missing2m, empty.

The first read of these exits printed 0 for all twelve. The shell's `$?` had been taken after a command substitution.
The re-read takes the status straight after each run.

**Assumed, not measured:** CS's rate. As in this PREREG, a ctrgate FAIL on a CS boot is recorded and the session goes
on; a FAIL on a CF boot stops it.

**The session re-runs whole:** CF, flash CS, CS, CS, flash back, CF.
- Boot 01 of su-b3-20261201T0344 does not count. The gate was written after its data were seen.
- Payloads, order, the read gate and the size rule are unchanged. The size proof on b42c8c644 is K0 (25,856,520 B,
  board 2, 2026-11-27). This kit's payload ran its first boot on board 3 as boot 01 above.
- The orchestrator pins ctrgate2.py by sha16 23f414eea97a0aac in place of ctrgate.py. The board lane arms it after a
  stubbed dry run, on the first board free with b42c8c644: board 3 after gcc train, or board 1 if it returns first.

## Amendment 3 (runtime lane, 2026-12-13): the suites on the Optimized configuration (vc4k, nb-spatial, timer (c), LPFA images); before any boot

The paper's embedded-suites numbers (Section 7.3, appendix table) are P1's, while its SPEC numbers moved to the Optimized
configuration (b5b2-vkc-2026-12-10). This amendment measures the same comparison on Optimized, so the two can be stated on
one prototype. The lead decides whether the result enters the paper; measuring it does not presume that.

**Images (the compiler lane's su1c kit, record dev b0a22353e2cc: capstone/tests/b5b2-suites-inputs/su1c.md).** The same
103 programs as kit-su1, recipe a, rebuilt with the LPFA SDK (lp64d, llvm-parity, B5TL1's flags plus -capstone-no-pre-lla
and -capstone-cap-addr-trunc-free), -DBENCH_USER_COUNTERS, K0; one group, kit-su1's steps.tsv (4e2cbeae51fb1d86) and init.
The control rebuild on the B5TL1 SDK reproduces kit-su1's 103 images byte for byte. Payloads with the (c) DTB
daf7b7ffffc3afd2 and FW_FAST_RDTIME=y:

| arm | seal | fw_payload.bin sha256 | bytes |
|---|---|---|---|
| CF | e4040462f | f53014e7fdef081c8082c76595afcd41254ba0983d99ce8abac248bf8741b4aa | 23,759,368 |
| CS | 282cbfa6b | 6d982d33d86f32d779ed6fbfda22ba92ff1d4fedf263ecaa98d25660f45b73bb | 23,759,368 |

**Twin (compiler lane):** both arms 440 of 440 steps rc=0, 2,420 BENCH lines, 103 of 103 checks equal CF against CS
(suite-twin-read.py; the reader's controls fire); the lp64d images compute kit-su1's check values.

**The board and the order.** Board 1 (free). The order (flash Full, CF, flash +Spatial, CS, CS, flash Full, CF, flash back)
runs whole on ONE board, ending on b42c8c644. Orchestrator orch-su4.sh = orch-su3.sh with: the seals resolved from their
SEAL.txt and flashed with flash-seal9.sh; the gates of this amendment (payload table, this order, both DTBs); preflight at
18a42a151b49 (the vkc campaign's); every boot's console must show "riscv-timer: ... via sstc extension", else STOP; the first
boot on each of e4040462f and 282cbfa6b is its size proof. Grading, the reader, ctrgate2 (a CF FAIL stops, a CS FAIL is
recorded), the VOID rule and the read rule are Amendment 2's, unchanged.

**Predictions** (CF / CS - 1, geometric means, against Line B's b5b2-suites reading on b42c8c644 / 14f2ef81a):
- every program passes its check on both arms, every boot;
- upstream BEEBS within +-0.2 %; RV8 and CoreMark-derived within +-0.3 % (no lifetime operations there);
- through malloc: positive and at most Line B's +6.44 %, in [+1.0, +6.6] %. The verdict array (vc4k) cut the SPEC
  temporal cost from Line B's 1.5 % to 0.4 % in geometric mean; how much of that reaches these allocation-heavy programs
  is not known, hence the wide band;
- BEEBS overall in [+0.1, +1.0] %.

## Amendment 4 (runtime lane, 2026-12-13): a second session on board 3; before any of its boots

Board 3 is free and no other run of the paper is ready for it. Amendment 3's session repeats there, so the suites reading on
Optimized has two boards behind it (board-to-board spread as on SPEC). Everything is Amendment 3's: the su1c payloads
(the same two sha256 rows), the order, the gates, grading and predictions. The only differences: board 3, and the order
ends on board 3's fallback 8db8f9cda (flash back) instead of b42c8c644. Orchestrator orch-su5.sh = orch-su4.sh with TAG0
the board's fallback (1: b42c8c644, 3: 8db8f9cda) and that seal's resolution. The two sessions are read together: per
program and arm, the median over all processes of both boards, and per board separately as a check.
