# The plain D$ miss price per arm on silicon: pre-registered 2027-01-02 (SGT), before any board run

**What this kit measures, and what it does not.** It gives the price of a plain D$ miss (a dependent load chase on
pages that were never tagged) on Full and on Plain. It says **nothing about the price of a tag read**: the image that
was to measure that, lat-marked (203a2ff6fd3696e9), is withdrawn (below) and is not in this kit.

## Seals

| arm | seal | sha256 |
|---|---|---|
| Full | caplifive_…-nstag-vc4k_e4040462f.bit (capstone-ariane e4040462f6bc) | 968ff1feae02b59834c2283de9ad78cbaf25bafa997f5b25a7a24f9d6416a55b |
| Plain | caplifive_rvbase-matched-ic32k-dtlb64-sstc-ic64b_02aef4d75.bit (capstone-ariane 02aef4d75a17) | 465916d46b59c273269f620e52df66ace479241206889e6d0a0ad8bc91617082 |

The resident name is read back before the first load, and each session is cited by the seal's sha256.

## Images and boots

| image | sha16 | rec | SR | runs on |
|---|---|---|---|---|
| sublet-life | ecbfe9171c0dbbbf | 0x80003200 | 35 | Full only: the known-good control, byte-identical to the B5b-2 bare kits' |
| lat-plain | 850fb6c57d78d050 | 0x80003080 | 122 | both arms: the same binary (plain RV64, no custom opcode; build.sh checks) |
| lat-guardctl | 8c169235d4a9c620 | 0x80003080 | 122 | Plain only: the chain guard's positive control |

- **Plain boot (board 3):** 01-lat-plain, 02-lat-guardctl. lat-guardctl is last: it chases from address 0 (its
  recorder base register is the region base, zeroed by the first print), which on silicon reads whatever sits at 0.
- **Full boot (board 2):** 01-sublet-life, 02-lat-plain.
- Plain has no known-good bare control on record. Its boot's validity rests on lat-plain's own exact positions (every
  pass's instret 0xc005, events 24 and 25 zero, trap count 0, guard count 0) and on lat-guardctl's.
- `images/SHA256SUMS` carries the three hashes; `build.sh` rebuilds them byte-identically (checked 2027-01-02).

## Expected vectors

`expected-vectors.json`, per arm, with a class per position (E exact, M measured, U ungraded), from simulating THESE
images through the recorder:
- Full, e4040462f (nbfns-wt, rtl_dirty=no, Anvil prologue), testbench memory delay 12: lat-plain `.sup/latk5`,
  sublet-life `.sup/latk2`. sublet-life reads the same 35 values as b42c8c644's vector in
  b5b2-misscost-bare-2026-11-26/expected-vectors.json (image ecbfe9171c0dbbbf in both).
- Plain, 02aef4d75 (nbp-wt): lat-plain at testbench delay 12 (`.sup/latkp12`): the stock harness hardwires the AXI
  delayer to 0, so it was set to 12 for that run and restored; the delayer source is byte-identical in both trees.
  lat-guardctl at the stock delay 0 (`.sup/latkp5`), graded only on delay-independent positions.
- lat-plain, per pass (8 sizes x 3 passes): cycles M, instret E (0xc005), event 2 (L1D misses) M, event 24 E (0), event
  25 E (0); then the trap count E (0) and the guard count E (0). lat-guardctl: instret E, trap count E (0), guard count
  E (0x18 = 24, every pass), the rest U. sublet-life: the B5b-2 kits' classes (1-24 and 35 E, 25-34 U).

## Readings (recorded, not graded)

- L(S): cycles per dependent load at size S, the median of the three passes divided by 16,384.
- **D = L(4 MiB) - L(4 KiB) per arm**: the plain miss price, cycles per load (4 KiB hits, 4 MiB misses every load).
- **F/P = D_Full / D_Plain**, and D_Full - D_Plain.
- No predicted value. The simulation's D (Full 51.96, Plain 47.01 at a 12-cycle delayer; F/P 1.105) is a reference,
  not a prediction: on silicon the memory path (clock converter, MIG) replaces the delayer.

## Grading (`lat-grade.py expected-vectors.json --full <lines> --plain <lines>`)

1. **VOID Full session:** sublet-life's E positions differ, or any image's sha16 or rec differs from this table.
2. **VOID image:** its SR, or any E position, differs (a trap, a guard count, instret, events 24/25).
3. **Guard control:** lat-guardctl must read guard 24, trap 0 and its instrets exactly. Otherwise the guard is unproven
   on silicon and Plain's lat-plain reading is not read. Full runs the same lat-plain binary, so the same guard
   instructions; until Plain's lat-guardctl has passed, Full's D is recorded as "guard unproven".
4. **The trigger:** in lat-plain, L1D misses per pass (median) must be at most 16 at 4 KiB and at least 14,746 (90 % of
   16,384) at 4 MiB, else the arm's reading is VOID (the sizes did not hit and miss as designed).
5. **Comparison**, both arms graded: band = max(1.0 cycle, twice the larger 4-MiB pass spread of the two arms).
   - |D_F - D_P| <= band: **EQUAL.** The extra Full cost is only MORE misses; each miss costs the same.
   - D_F - D_P > band: **FULL HIGHER.** Each miss also costs more, by D_F - D_P cycles; F/P of D reported.
   - D_F - D_P < -band: **FULL LOWER**, reported, not explained (not expected).

The grader exits 0 when every check holds, 1 on any VOID, 2 when an expected row is missing (no data is an error).
It was tested on rows built from the simulated vectors (AS PREDICTED: FULL HIGHER by 4.947 at the 12-cycle delayer)
and on seven broken copies: control miss, guard count, trap count, instret, lat-guardctl guard 0, no misses at 4 MiB,
a missing row. Each was caught by its rule.

## Withdrawn: lat-marked 203a2ff6fd3696e9

Simulated on Full e4040462f, it read trap count 1, events 24 and 25 zero at every size in both phases, and latencies
equal to lat-plain's. Its single CSMINT over [0x80005000, 0x80405000) faulted with cause 29 (0x1d), tval 0: a 4 MiB
range needs a more aligned base than 4 KiB. A probe in the same CSMINT path (batch1 753670328) minted 4 MiB at 8, 16
and 32 KiB-aligned bases and 64 KiB at 0x80005000, and refused only that range. So its pages were never marked. A
rebuilt image (region aligned to 64 KiB under MARK only, so lat-plain's bytes do not change) comes with its own
pre-registration, in which each of these voids the run by itself: the mint's type is not 1, event 24 is 0 in phase 1,
the trap count is not 0. The withdrawn image is the negative control for all three.
