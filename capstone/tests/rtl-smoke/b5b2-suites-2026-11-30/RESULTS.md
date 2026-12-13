# b5b2-suites-2026-11-30: RESULTS (runtime lane, 2026-12-01)

The embedded suites on Line B. The same 103 B5TL1 images (K0) run on Full (b42c8c644) and on +Spatial (14f2ef81a), so
the difference read is the cost of the temporal machinery on the same program. See PREREG.md, Amendment 1
(7b1501f8a201) and Amendment 2 (98c219197f3b, the counter gate ctrgate2). All of them were pushed before the boots
they govern.

## The session

- **Run.** su-b1-20261201T0817 on board 1, in the order CF, flash CS, CS, CS, flash back, CF.
  - Every flash was read back.
  - "SUITES SESSION END: board 1, all 4 boots READ with ctrgate PASS, b42c8c644 resident", 2026-12-01T11:13:02Z.
  - Boot 02 is the size proof on 14f2ef81a: 23,759,368 B reached /init.
- **The first attempt does not count.** That was su-b3-20261201T0344, on board 3. Its boot 01 stopped on ctrgate v1 and
  was voided by Amendment 2.
- **Counter gate (ctrgate2) on every boot.** The highest excess rates per run were:
  - CF 0.0172-0.0182;
  - CS 0.0172-0.0199;

  against a bound of 0.025. Every run ended in the hpmcounter3 trap. CS's rate, which Amendment 2 listed as assumed,
  is now measured.

| boot | arm | uart sha256 (first 16) |
|---|---|---|
| 01 | CF | 4d4ba79bae61c2f9 |
| 02 | CS | 32756a51267fbfc7 |
| 03 | CS | cb085fd9d179be46 |
| 04 | CF | 14f3dc701efe29be |

## The reading (suites-read.py, the PREREG's rule)

- Per process, the mean cycles over its timed iterations.
- Per program and arm, the median over the arm's 8 processes (22 for the non-reentrant programs), pooled over the arm's
  two boots.
- The change is CF / CS − 1, with a geometric mean per subset.
- The 95 % interval comes from a two-level bootstrap over processes and iterations, B = 2,000.
- A program reads only if every process ends `BENCH-DONE failed=0` and every `check=` agrees across both arms.

**The reader's positive controls:**
- One `check=` changed (rv8/aes) reads FAIL, exit 1.
- One iteration's cycles tripled moves rv8/aes from +0.036 % to +0.051 %.

**101 of 101 programs read.** The two counter controls, ctl/loop and ctl/empty, are reported, not read. Every per-program
line is in results-read.txt.

| subset | programs | CF / CS − 1, geomean | 95 % interval | P1 (the paper's arms, a different arm definition) |
|---|---|---|---|---|
| BEEBS | 93 | **+0.89 %** | [+0.77, +0.99] | |
| upstream | 80 | **+0.02 %** | [−0.07, +0.13] | |
| through malloc | 13 | **+6.44 %** | [+5.72, +6.65] | +4.65 % [+4.40, +4.90] |
| RV8 | 7 | **+0.03 %** | [−0.05, +0.12] | |
| CoreMark-derived | 1 | **−0.00 %** | [−0.07, +0.07] | |

**The cost sits in the five list and tree programs.** On the through-malloc programs:

| program | CF / CS − 1 |
|---|---|
| sglib-hashtable | +19.8 % |
| sglib-listsort | +17.6 % |
| sglib-listinsertsort | +16.3 % |
| sglib-dllist | +15.0 % |
| sglib-rbtree | +7.9 % |
| the three ctl-*-libc | +3.7 to +4.0 % |
| the other five | −0.7 to +0.2 % |

On upstream programs the extremes are −0.75 % (trio-snprintf) and +1.22 % (dtoa).

## The predictions, graded

- **S1 holds.** Every program passes its check on both arms, every boot. The 20,000,002 exact-control clause was
  replaced by ctrgate in Amendment 1 and by ctrgate2 in Amendment 2, and that gate passed on every boot.
- **S2 holds.** Upstream BEEBS reads +0.02 % [−0.07, +0.13], inside ±0.2 %. The Full core costs nothing measurable on
  code without lifetime operations.
- **S3 holds.** Through malloc reads CF slower than CS: +6.44 % [+5.72, +6.65]. P1's +4.65 % used a different arm
  definition (software arms on one core), and is a reference only.
- **S4 holds.** RV8 reads +0.03 % and CoreMark-derived −0.00 %, both inside ±0.3 %.

## Does not establish

- Any number against Plain. Plain is not an arm of this kit.
- Why the list and tree programs cost 15-20 %. They are the allocation-heaviest programs, which fits the cost of a
  lifetime record per allocation, but that is not measured here.
- Any board other than board 1.

## Optimized (Amendments 3-4, 2026-12-13): vc4k against nb-spatial, su1c images (LPFA, timer (c)), two boards

- **Sessions.** su4-b1-20261213T0508 (board 1) and su5-b3-20261213T0753 (board 3), each: flash vc4k, CF, flash
  nb-spatial, CS, CS, flash vc4k, CF, flash back. All 8 boots READ, ctrgate2 PASS on every boot, the timer (c) line on every
  console, every flash read back; the first boot on each seal was its size proof (23,759,368 B reached /init).
- **Reading** (suites-read.py, unchanged; both boards pooled; 101 of 101 programs read; per board in the third column):

| subset | programs | CF / CS - 1, geomean | 95 % interval | board 1 / board 3 | Line B (b42c8c644 / 14f2ef81a) |
|---|---|---|---|---|---|
| BEEBS | 93 | **+0.86 %** | [+0.84, +0.88] | +0.87 / +0.86 | +0.89 % |
| upstream | 80 | **-0.05 %** | [-0.06, -0.04] | -0.05 / -0.06 | +0.02 % |
| through malloc | 13 | **+6.68 %** | [+6.56, +6.81] | +6.69 / +6.68 | +6.44 % |
| RV8 | 7 | **-0.18 %** | [-0.24, -0.12] | -0.17 / -0.18 | +0.03 % |
| CoreMark-derived | 1 | **-0.06 %** | [-0.08, -0.03] | -0.06 / -0.07 | -0.00 % |

- **Predictions (Amendment 3):** upstream within +-0.2 % IN; RV8 and CoreMark within +-0.3 % IN; BEEBS in [+0.1, +1.0] IN;
  **through malloc in [+1.0, +6.6] MISSED, above the band** (+6.68 %): the verdict array did not lower the cost of these
  programs; per program it matches Line B within about 0.9 point (sglib-hashtable +20.2 %, listsort +18.2 %,
  listinsertsort +17.2 %, dllist +15.1 %, rbtree +8.4 %).
- **Does not establish:** why these five programs cost 8-20 % (allocation-heavy, consistent with a record per allocation,
  not measured); any number against Plain (Plain is not an arm of this kit).
- Per-program lines: results-read-optimized.txt.
