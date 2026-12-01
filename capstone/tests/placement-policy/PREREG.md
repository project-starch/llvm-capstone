# An equal code-placement policy for every arm, step 1: can the twin see placement? (pre-registration, 2026-12-01)

The lead's decision (relayed by the runtime lane, 2026-12-01):
- every arm gets one placement policy;
- until it exists, the placement band (tests/stage2-placement-b42: perlbench 11.38 s, nab 2.21 s) is reported as an
  uncertainty beside the rows;
- nothing changes in the campaign images now.

To propose a policy, this lane must show that the policy removes most of the relink sensitivity. The twin's cycles
are meaningless for that. So this step asks first whether a twin instrument can see placement at all. It calibrates
against the board's own relink readings, which already exist.

## The instrument

icmark.so (c4/placement/icmark.c), a QEMU plugin:
- an L1 instruction-cache model of b42c8c644's I$: 32 KiB, 8 ways, 16-byte lines (core/include/
  capstone_cv64a6_imafdc_sv39_config_pkg.sv:93-98), so 256 sets of 4 KiB per way, indexed by virtual address;
- true LRU replacement, where CVA6 replaces pseudo-randomly, so its absolute misses are a model's;
- accesses and misses snapshotted at each mark1/mark2 HINT, split into user and kernel fetches;
- every executed instruction fetches its line, and a straddling instruction fetches two;
- no memory callbacks.

Unit test (ictest.c) before any boot:
- 8 lines in one set, ten rounds: 8 misses;
- 9 lines in one set: 90 of 90 misses;
- a 32 KiB sweep, ten rounds: 2,048 misses;
- a straddling kernel instruction: 2 kernel accesses, 2 misses.

It cannot see:
- branch-predictor aliasing (the BHT and BTB index on PC bits);
- fetch-alignment effects within a line;
- D$ conflicts of moved rodata.

## The calibration

Six existing twin images, each with perlbench and nab natives from stage2-placement-b42:
- KT1: LSHOFFL's perlbench f3c8c80d71844564 and nab da57e5473a33e6fd;
- PLT1-PLT5: PL1-PL5 (images.sha as recorded).

Each runs one boot under the QEMU lock with icmark:
- capstone-qemu qemu-crvc-trap (as the PLT boots), no CRVC property;
- fw-y, kernel 749fed2606e3ebca, -m 963M.

Reading: user I$ misses (mark2 − mark1) in each stage's native window.

The board readings to match (place3-b2-20261126T2207, b42c8c644):

| | LSHOFFL | PL1 | PL2 | PL3 | PL4 | PL5 |
|---|---:|---:|---:|---:|---:|---:|
| perlbench s | 279.16 (2nd boot 277.58) | 272.21 | 269.79 | 277.70 | 281.17 | 279.98 |
| nab s | 727.50 (727.95) | 729.64 | 727.84 | 727.43 | 727.57 | 727.92 |

**The rule, per stage.** The I$ model is a valid placement proxy for a stage only if both hold:
1. **Spearman ρ ≥ 0.83** between the six images' user misses and their board times, using LSHOFFL's first boot. That
   is the one-sided 5 % critical value for n = 6.
2. **The miss range explains at least half the time range** at 20 cycles per miss:
   - perlbench: max − min misses ≥ 0.5 × 11.38 s × 25 MHz / 20 = 7.1 M;
   - nab: ≥ 1.4 M.

PL1 and PL2 failed the twin instruction rule on perlbench, and PL2 resizes 894 functions. So perlbench's ρ is also
reported over the four clean images (LSHOFFL, PL3-PL5), as a sensitivity, not as the rule.

**Amendment 1 (2026-12-01, before any calibration boot).** The sentence above misstates the twin rule's outcome.
Per stage2-placement-b42 RESULTS:
- PL1 failed the instruction rule on perlbench (it passes only nab);
- PL2 passed perlbench, but resizes 894 of its functions through linker relaxation, so its board reading may carry
  code effects.

The sensitivity set is unchanged (LSHOFFL, PL3-PL5), and so is the rule.

## What follows

- **If the proxy holds on a stage:** step 2 builds the candidate policy and grades it on the twin by the misses' spread
  across five relinks.
  - The candidate: a profile-ordered hot text section (lld --symbol-ordering-file from each arm's own twin profile,
    by one rule) plus -falign-functions=64.
- **If it fails on both stages:** the twin cannot grade a policy. The policy's test is then board relink pairs, which
  this lane will propose but not run. Nothing goes into a campaign image now.

No direction is predicted.
