# gp relaxation on the lp64d footing, and the pool-base re-grade: twin results (2026-12-09)

Pre-registration: PREREG.md in this folder, pushed before any count (a384122b707d; addendum 1, 91b8e98ce7b8; addendum 2,
039f11702379). Readings are twin (QEMU) instruction totals in the stage's window, from run-pc3.sh (the perl full test:
run-ft.sh). Each arm's booted native was checked against
the arm's executable by hash, and every arm's outputs against its control with outcmp.py. Every SPEC-END exit code is
0 except LGN's.

## Counts

| arm | stage | control | control count | arm count | arm/control | outputs |
|---|---|---|---:|---:|---:|---|
| LGN | perl makerand | LGC | 2,862,681,266 | 17,571 | (fault) | DIFFERENT; cause-28 fault, rc=139 |
| LGC | perl makerand | LP64D | 2,862,681,263 | 2,862,681,266 | +3 instructions | SAME |
| LGC | gcc train01 | LP64D | 12,063,094,407 | 12,063,094,402 | −5 instructions | SAME |
| LGR | perl makerand | LGC | 2,862,681,266 | 2,666,850,656 | 0.93159 (−6.841 %) | SAME |
| LGR | gcc train01 | LGC | 12,063,094,402 | 12,123,130,442 | 1.00498 (+0.498 %) | SAME |
| LGM | perl makerand | LGC | 2,862,681,266 | 2,862,681,266 | 1.00000 | SAME |
| LGM | gcc train01 | LGC | 12,063,094,402 | 12,128,778,898 | 1.00545 (+0.545 %) | SAME |
| PGP | perl makerand | PLM | 2,758,003,693 | 2,518,432,528 | 0.91314 (−8.686 %) | SAME |
| PGP | gcc train01 | PLM | 10,845,791,490 | 10,802,275,177 | 0.99599 (−0.401 %) | SAME |
| PGM | perl makerand | PLM | 2,758,003,693 | 2,758,003,694 | +1 instruction | SAME |
| PGM | gcc train01 | PLM | 10,845,791,490 | 10,848,993,935 | 1.00030 (+0.030 %) | SAME |
| LUD | nab | LP64D | 6,557,048,610 | 6,570,291,323 | 1.00202 (+0.202 %) | SAME |
| LUD | imagick | LP64D | 94,121,698 | 93,040,769 | 0.98852 (−1.148 %) | SAME |
| LUD | perl makerand | LP64D | 2,862,681,263 | 2,862,681,263 | 1.00000 | SAME |
| LUD | gcc train01 | LP64D | 12,063,094,407 | 12,063,078,825 | 0.99999 (−0.0001 %) | SAME |
| LPE | nab | LP64D | 6,557,048,610 | 6,570,291,323 | 1.00202 (+0.202 %) | SAME |
| LPE | imagick | LP64D | 94,121,698 | 93,041,089 | 0.98852 (−1.148 %) | SAME |
| LPE | perl makerand | LP64D | 2,862,681,263 | 2,872,186,186 | 1.00332 (+0.332 %) | SAME |
| LPE | gcc train01 | LP64D | 12,063,094,407 | 12,063,123,343 | 1.00000 (+0.0002 %) | SAME |

mcf is byte-identical to LP64D under both pool-base flags (addendum 1), so it was not counted. The Plain gcc control
moves by up to ~7×10⁻⁵ between boots of one image (PREREG), which is below every Plain gcc reading above.

## The ratio, Capstone's change over Plain's

| stage | LGR/LGC | PGP/PLM | ratio | registered band |
|---|---:|---:|---:|---|
| perl makerand | 0.93159 | 0.91314 | **1.0202** (a loss for Capstone) | [1.009, 1.046] |
| gcc train01 | 1.00498 | 0.99599 | **1.0090** (a loss for Capstone) | [1.000, 1.010] |

Neither row shows a ratio gain, so under the agreed rule (a board pair only for a twin ratio gain of 0.3 % or more on
a row) gp relaxation gets **no board pair**. The perl full test, counted under addendum 2 below, is a loss too (ratio
1.0102).

## The perl full test (addendum 2)

makerand.pl then test.pl under the natperl harness, each arm on its census run's own footing (run-ft.sh). Plain's
window also holds natperl, so the Plain arms were counted per (address, bytes) with mixpcw.so and cut to perl's rows
with perlonly.py. Each booted native matched its arm's executable by hash; every SPEC-END reads rc=0.

| arm | control | control count | arm count | arm/control | outputs |
|---|---|---:|---:|---:|---|
| LGR | LGC | 82,520,048,426 | 81,293,093,729 | 0.98513 (−1.487 %) | SAME |
| LGC repeat | LGC | 82,520,048,426 | 82,520,048,059 | −367 instructions (4.4×10⁻⁹) | SAME |
| PGP (perl only) | PLM (perl only) | 74,890,826,690 | 73,032,795,740 | 0.97519 (−2.481 %) | SAME |

- **Ratio:** 0.98513 / 0.97519 = **1.0102**, a loss for Capstone, so no board pair. Plain's relaxation removes 2.5 %
  of perl's instructions on this workload, Capstone's 1.5 %.
- **Outputs:**
  - Every boot's four dumps (makerand.out, makerand.err, test.out, test.err) equal its control's (outcmp.py).
  - makerand.out is the same 213 lines on all four boots.
  - The Plain dumps hash the same as the nested lane's twin-ft1plm boot, whose files equal SPEC's.
  - The Capstone test.out keeps LGC's op/sselect line (addendum 2's footing).
- **The Plain split:**
  - PGP's window was 76,073,091,339 instructions: 73,032,520,836 perl's alone, 274,904 shared by both programs (kept, at
    most 3.8×10⁻⁶ of perl's count), 3,040,294,505 natperl's and 1,094 neither's.
  - natperl ran 4.26 M (0.14 %) fewer instructions than in PLM's boot. That is the harness, which is not exactly
    deterministic (PREREG); it lies outside perl's rows.

Graded (addendum 2):
- LGR/LGC in [0.982, 0.990]: **held** (0.98513; estimate 0.987, so measured removal 1.14× the estimate).
- PGP/PLM perl-only in [0.973, 0.979]: **held** (0.97519; estimate 0.976, 1.05× the estimate).
- Ratio in [1.003, 1.017]: **held** (1.0102).
- Outputs SAME and makerand.out equal to SPEC's on every arm: **held**.
- LGC repeat within 10⁻⁴: **held** (4.4×10⁻⁹).

## Predictions, graded

1. LGN breaks perl's outputs: **held** (cause-28 fault 17,571 instructions in; outcmp reads DIFFERENT). QSTEP-END
   still reads rc=0 there; the outputs check, not that line, is what catches it.
2. LGC against LP64D, perl +3 exactly and gcc within ±0.01 %: **held** (+3; −5 instructions).
3. Outputs SAME on every other arm: **held**.
4. Capstone perl LGR/LGC in [0.930, 0.950]: **held** (0.93159; estimate 0.935). LGM within ±0.1 %: **held** (0).
5. Capstone gcc LGR/LGC in [0.998, 1.008]: **held** (1.00498). LGM/LGC in [1.000, 1.008]: **held** (1.00545).
   |LGR − LGM| ≤ 0.3 %: **held** (0.047 %). gcc's loss is the small-data/GlobalMerge policy, not the relaxation.
6. Plain gcc PGP/PLM in [0.994, 1.001]: **held** (0.99599). PGM/PLM in [1.001, 1.008]: **MISSED** (1.00030, below
   the band).
7. Plain perl PGP/PLM in [0.908, 0.922]: **held** (0.91314; estimate 0.914). PGM within ±0.2 %: **held**.
8. Ratios: perl in [1.009, 1.046] **held** (1.0202); gcc in [1.000, 1.010] **held** (1.0090).
9. LUD and LPE: nab a cost **held** (+0.202 % both); imagick in [0.985, 1.000] **held** (0.98852 both); perl within
   ±0.05 %: **held for LUD** (0), **MISSED for LPE** (+0.332 %).
10. Addendum 1, gcc within ±0.02 %: **held** (LUD −0.0001 %, LPE +0.0002 %).

## What the misses say about the estimator

The relaxation term predicted well: Capstone perl removed 6.459 % against 6.841 % measured, Plain perl 8.617 % against
8.686 %. The term for sites gained under the small-data policy did not:
- Capstone gcc, LGM: the estimate's net was +0.223 % more instructions, measured +0.545 %.
- Plain gcc, PGM: the estimate's net was +0.425 %, measured +0.030 %.
- Plain gcc, PGP: the estimate's net was −0.056 %, measured −0.401 %.

So the same policy costs Capstone gcc about 0.5 % and Plain gcc almost nothing, and Plain's relaxation removes far more
on gcc than the estimate allowed. Why is not established here. Counting sites per function does not capture
what the policy does to the code around them. Isolating the relaxation from the policy (LGR against LGM, PGP against
PGM) gives gcc −0.047 % on Capstone and −0.429 % on Plain: Plain gains more on gcc from the relaxation itself, too.

## Pool-base options under lp64d

- LUD (`-capstone-pool-base-at-use-dominator`): imagick −1.148 %, nab +0.202 %, perl, gcc and mcf unchanged.
  Under lp64 it read nab +0.382 %, imagick −1.164 %, perl 0 (spec8-udom, 31cce656db60), so lp64d halves its nab
  cost.
- LPE (`-capstone-pool-base-at-entry`) equals LUD on nab and imagick, and costs perl +0.332 %. LUD dominates it. The
  nab tie is exact in kind: of the 9 nab functions in which LUD and LPE differ, only makebonds executes (32,547 times),
  and it has 112 instructions in both.
- Neither moves a stage above Full/Plain 1.30 (mcf, gcc train01; the perl full test was not counted under either
  option). LUD's gain is on imagick alone.

## Does not establish

- Silicon behaviour: no board run was made. Instruction counts do not price the cycles a deleted instruction saves.
- The perl full test under LUD or LPE, and any stage not listed above.
- Whether another small-data policy, or keeping LLVM's GlobalMerge default with the relaxation on, would recover
  gcc for Capstone. The relaxation alone (LGR against LGM) moves gcc by −0.047 %, so the room is small.
