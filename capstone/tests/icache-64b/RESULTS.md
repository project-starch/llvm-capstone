# The I-cache at 64-byte lines on perl's full test: results (2026-12-03)

Pre-registration: PREREG.md, f4c86c372983, pushed before either boot.

**By the pre-registered rule, prediction 2 fails, so the item closes.**
- 64-byte lines remove 46 % of B5TL1's test.pl misses in this model, and 41 % of Plain-matched's. The bar was
  50 %.
- makerand's misses rise, and makerand's counts are tiny.
- The Full − Plain excess in test.pl falls to 0.454×.
- Outside the rule, the numbers are below for the rtl and runtime lanes. Any 64-byte-line build decision would need a
  new registration.

## The boots

| | line 16 | line 64 |
|---|---|---|
| model header | `size=32768 line=16 ways=8 sets=256 LRU vaddr` | `size=32768 line=64 ways=8 sets=64 LRU vaddr` |
| QEMU lock wait, run time | 16,911 s, 3,498 s | 1,410 s, 3,476 s |
| stages | 6 × rc=0 | 6 × rc=0 |

- **Shared by both boots:** initramfs d5f8ff33f8595000 (as registered) and kernel nested/b5b2/fulltest/pay-kcf-1/Image
  (743df74020843af0, as registered).
- **Kit hashes:** make.sh, init and drive.py equal their registered hashes. icread64.py is 17ac9e6ddd8e31c0, as
  registered.
- **Outputs, the same in both boots:**
  - makerand.out is 539d02dc10fabf70 on all four runs;
  - test.out is d9e88cdc9c12ac02 on B5TL1 and SPEC's b41ee90a9ea04241 on Plain-matched. That is the split
    lineb-codegen-count PREREG-trainft registered.

## Readings (user, SNAP 2k minus 2k−1)

| line | arm | command | accesses | misses | miss rate |
|---|---|---|---:|---:|---:|
| 16 | B5TL1 | makerand | 3,367,878,163 | 103,348 | 0.003 % |
| 16 | B5TL1 | test.pl | 90,301,832,491 | 2,134,248,095 | 2.363 % |
| 16 | PLM | makerand | 2,937,193,100 | 47,480 | 0.002 % |
| 16 | PLM | test.pl | 79,007,764,192 | 1,305,969,012 | 1.653 % |
| 64 | B5TL1 | makerand | 3,163,977,607 | 170,257 | 0.005 % |
| 64 | B5TL1 | test.pl | 86,079,817,087 | 1,149,483,189 | 1.335 % |
| 64 | PLM | makerand | 2,796,515,910 | 84,047 | 0.003 % |
| 64 | PLM | test.pl | 76,403,199,004 | 773,097,001 | 1.012 % |

**Why accesses fall at 64 bytes:** an instruction that straddles two lines fetches both (PREREG, "The instrument"), and
fewer instructions straddle a 64-byte boundary than a 16-byte one.

## Predictions graded

1. **At 16 B, B5TL1's test.pl misses are of the order of step 1's 2.3 G, within a factor of 2: HOLDS.** It reads
   2.134 G.
2. **At 64 B, misses fall on every command, test.pl to at most 0.5×: MISSED.**
   - **test.pl:** B5TL1 0.539× (−985 M); Plain-matched 0.592× (−533 M). Both fall, but neither reaches 0.5×.
   - **makerand:** misses rise, B5TL1 1.647× (+66,909) and Plain-matched 1.770× (+36,567). At 0.003-0.005 % of
     accesses the code fits the cache, and these are cold and conflict misses at a quarter of the sets. That is not
     attributed here.
3. **The Full − Plain excess in test.pl misses falls by at least as much, in proportion: HOLDS.** 828,279,083 at 16 B,
   376,386,188 at 64 B: 0.454×, against B5TL1's own 0.539×.

## What it decides

**By the PREREG's text:** "If (2) fails, the line size is not a lever for this workload and the item closes." It closes.

**Outside the rule,** the scale a 64-byte build would be weighed against, using step 1's 20-cycle scale:
- B5TL1's 985 M fewer test.pl misses are about 19.7 G cycles, about 790 s at 25 MHz.
- Of those, the Full − Plain excess's 452 M fewer misses are about 9.0 G cycles, about 360 s.
- **The two limits on that scale:**
  - The miss penalty is not measured.
  - Step 1 showed this model's misses do not track the board's placement times on makerand and nab.
- So these figures are a model bound, not a prediction of time. Reopening the item is the rtl and runtime lanes' call,
  on a new registration.

## What this does not show

Time; any miss penalty; the D-cache; the BHT and BTB; CVA6's pseudo-random replacement.
