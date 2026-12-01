# b5b2-suites: the compiler lane's inputs to Amendment 1 (2026-11-30)

The pre-registration is the runtime lane's, runtime/b5b2-linux 109370cec879, capstone/tests/rtl-smoke/b5b2-suites-2026-11-30/PREREG.md.
Its Amendment 1 is the runtime lane's too. This folder holds what that amendment cites from this lane: the tools, and
their result lines.

## Tools

| file | what it does |
|---|---|
| make-suite-stages.py | builds the board overlay for one group: runtime's Full campaign init, then SU-ctrprobe, then SU-&lt;group&gt; on P1's make-kits schedule |
| ctrgate.py | the ctrprobe2 counter gate (its docstring is the rule) |
| make-ctr-synth.py | the gate's two synthetic reader tests, built from a real capture |
| suite-twin-read.py | the twin-replay verdict for both arms |
| ctrgate2.py | the counter gate, v2 (Amendment 2), which replaces ctrgate.py on the board |
| make-ctrgate2-controls.py | ctrgate2's controls, built from a real capture |

## The kit and the payloads

- **The K0 rebuild:** the kit with kvariants.txt emptied, the only difference from dev's capstone/benchmarks/virtual.
  - 103 images, each byte-identical to the earlier build's K0.
- **One group, su1:** all 103 programs (4 non-reentrant), 440 processes, seed 20261026.
  - The cost model is 2.38 h, so the stage bound is 26,339 s. The overlay is 13,569,705 B.
- **The payloads,** from trapk's own make-payload.sh with FW_FAST_RDTIME=y:

  | arm | fw_payload.bin sha256 | bytes |
  |---|---|---:|
  | CF (fpga-final) | 7bfbe274db0fd8204fc28a90923be9e6860086c96f1d69dc52120dcb7e9bf7a7 | 23,759,368 |
  | CS (fpga-final-spatial) | e3669516fcaaf36191a1e967ef0aa24ff9d3271a71950ed8f3ac51250652fdc2 | 23,759,368 |

  The overlay.cpio (32ea04f9…) and initramfs (26f25f7b…) are the same in both; only the Image and firmware differ.
- **Reproduced:** the committed make-suite-stages.py rebuilds the overlay, steps.tsv and images.sha256 byte for byte.

## The twin replay: SUITE-TWIN PASS

The recipe is trapk/camp-twin.sh's exactly:
- **CF:** the payload's CF Image on qemu-crv;
- **CS:** its CS Image on the spatial-only QEMU (x-capstone-spatial-only=on);
- **both:** fw-y, BOOT_MEM=962M, run-trap-q-long.sh, under the global QEMU lock.

| arm | boot.log sha256 | stages | END lines, rc=0 | BENCH lines | programs |
|---|---|---|---|---:|---:|
| CF | fc3fe93cc3e943f7 | SU-ctrprobe rc=0, SU-su1 rc=0, TRAPTEST done | 440, 440 | 2,420 | 103 |
| CS | e7a402666a6a0294 | SU-ctrprobe rc=0, SU-su1 rc=0, TRAPTEST done | 440, 440 | 2,420 | 103 |

- **The line count is the schedule's:** 99 × 4 × (1 + 5) + 4 × 11 × (0 + 1) = 2,420.
- **suite-twin-read.py exits 0:**
  - every process ends rc 0, with BENCH-DONE failed=0, user counters ok, and no BENCH-ERROR or VERIFY-FAILED;
  - every program's check is one value, and all 103 are equal between CF and CS;
  - the counter probe's four runs end rc=132, the hpmcounter3 SIGILL.
- **The controls are readable but not exact, as expected on the twin:**
  - Over all 24 timed iterations per arm, ctl-loop instret reads 9,464,156–11,971,024 and ctl-empty 1,040–75,140,
    against a predicted difference of 20,000,002.
  - ctrgate.py FAILs on both arms' SU-ctrprobe: D reads 2.5M–4.0M against 6,000,000.
  - That run also shows the gate parses the board stage's own format: 8 repeats per arm, every SIGILL seen.
- **The reader is negative-tested** on a synthetic log pair built from steps.tsv. The clean pair passes. Each of these
  fails with exit 1 and names its step:
  - a missing BEGIN, a missing END, rc ≠ 0, or no SU1-DONE;
  - trapped user counters, or counters reading 0;
  - VERIFY-FAILED;
  - two checks within one arm;
  - a ctrprobe run that ends rc=0;
  - one program's check differing between CF and CS only.

## The ctrprobe2 gate

**v1 below is superseded by v2 (next section).** Its constant, 421 per tick, failed on the board's first suites boot.

**The rule (v1).** ctrprobe2 brackets a 2-instruction loop of n = 1M, 2M, 4M and 8M iterations with rdinstret and rdcycle,
two repeats per run.
- **Per repeat:** D = d(4M) − d(1M) = 6,000,000 + (k4 − k1).
  - The bracket's own fixed cost cancels in the difference.
  - k is what the hart retires inside a bracket outside the program: the 100 Hz tick's kernel entry and the M-mode MTI path.
- **The gate:** |D − 6,000,000| ≤ 421 × (T1 + T4), where T = ⌈cycles / 250,000⌉ + 1, the most ticks the region can span.
  - 421 = 170 + 251, ticklog v3's CF reading.
  - **On CS it is assumed:** the same fw-y M-mode path, on a different kernel.
  - 25 MHz is the core clock in caplifive-b5b2.dts.
- **Every repeat must pass,** and every run must end in SIGILL with no "NO TRAP" line. A counter that scounteren does not
  enable traps, so a value read from cycle or instret is never a silent 0.
- **Whether the real counters pass is read only at each session's first stage, on the board.**

**The gate both passes and fails** on copies of a real twin capture (make-ctr-synth.py). Each copy changes only the
n=4M instret, so each tolerance comes from real cycle counts.

| capture | sha256 | change | ctrgate |
|---|---|---|---|
| ctr-synth-pass.log | dd3584f35fe737c3 | d(4M) = d(1M) + 6,000,000 + 842 | exit 0, PASS (residual +842 against 31,996 and 40,837) |
| ctr-synth-fail.log | db191cbe9ea035b9 | d(4M) = d(1M) + 6,000,000 + tolerance + 1 | exit 1, FAIL (+31,997 against 31,996; +40,838 against 40,837) |

- **The trap check fires too:** a copy whose SIGILL is replaced by "NO TRAP" reads "DID NOT TRAP", exit 1.

**The twin cannot give a real PASS.**
- Under `-icount shift=0`, and with `sleep=off`, the 2M region reads about 2n.
- But 4M reads 16,015,425, about 4n: 8.0M too many.
- So no twin capture is exact over a 4M region, and the gate does not depend on one.

## The ctrprobe2 gate, v2 (2026-12-01)

**Why v1 failed.** The board's first suites boot (su-b3-20261201T0344-01, CF on b42c8c644, uart sha256
158da378526da130) stopped on ctrgate:
- all 8 repeats fell outside tolerance, with residuals +70,934 to +89,050 against 18,945;
- the programs themselves read PASS.

Over the boot's 28 complete rows, the excess fits E = 6,166 + 0.01267 × cycles, which is **3,169 instructions per
100 Hz tick, against v1's 421**:
- 421 was ticklog v3's kernel entry (170) plus M-mode MTI path (251), read on the qualification kernel;
- it leaves out the tick handler's body, which the U-mode instret counter also counts.

The boot's second-repeat 1M brackets also carry about 8,000 to 10,000 more than the first-repeat ones, consistent
with interrupts draining the previous line's output. So the excess is not ticks alone. **That boot does not count:**
v2 was written after it, and the session reruns under Amendment 2.

**The rule (v2).** ctrgate2.py bounds every complete bracket on its own, with a **rate calibrated on boot 01 only**:
- 2n < instret < cycles (the core retires at most one instruction per cycle);
- E / cycles ≤ 0.025.
  - Boot 01's highest bracket reads 0.01819, so 0.025 clears it by 37 %.
  - An instret that reads the cycle counter reads E / cycles = 1 − 2n / cycles, which is 0.0436 to 0.0651 on boot
    01's brackets, so 0.025 separates the two.
- Each run needs two repeats with complete 1M, 2M and 4M rows (the console may splice a run's last row), and must
  end in SIGILL with no "NO TRAP" line.

**A free fitted slope was rejected.** It would pass that aliased counter too, which is also linear in cycles.

**On +Spatial (CS) the rate is assumed:** the same firmware path on a different kernel. A CS boot whose tick path
costs more than 37 % above CF's highest bracket fails this gate, and stops the session.

**Resolution.** A wrong bracket is caught only when it pushes that bracket's rate past 0.025. On boot 01's rows
(0.025 × cycles − E, computed per row), the smallest excess error caught is:
- 14,569 to 26,397 on a 1M bracket;
- 43,824 to 47,903 on 2M;
- 92,732 to 99,464 on 4M;
- 200,370 to 202,208 on 8M.

An error of the other sign is caught once instret falls to 2n. Smaller per-bracket errors pass.

**Controls** (make-ctrgate2-controls.py from boot 01's uart; each FAIL prints the bracket or run that failed and why):

| copy | change | ctrgate2 |
|---|---|---|
| real | none | exit 0, PASS (highest rate 0.01819) |
| linear | every row: instret = 2n + 0.01267 × cycles | exit 0, PASS |
| edge-under | one bracket at rate 0.0249 | exit 0, PASS |
| edge-over | the same bracket just above 0.025 | exit 1, FAIL on that bracket |
| corrupt1 | one bracket +100,000 instret (a 4M row) | exit 1, FAIL on that bracket (rate 0.0254) |
| zero-instret | instret 0 | exit 1, FAIL (instret ≤ 2n) |
| zero-cycles | cycles 0 | exit 1, FAIL (instret ≥ cycles) |
| alias | instret = cycles | exit 1, FAIL (rate 0.049 to 0.051) |
| undercount | one bracket counts 1 per iteration | exit 1, FAIL on that bracket |
| notrap | one run prints NO TRAP, rc 0 | exit 1, FAIL (did not trap) |
| missing2m | the first run's 2M rows removed | exit 1, FAIL (0 complete repeats) |
| empty | no probe output | exit 1, ERROR (no run) |

