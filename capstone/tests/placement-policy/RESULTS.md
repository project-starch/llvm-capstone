# An equal code-placement policy, step 1: can the twin see placement? (results, 2026-12-02)

**No. The I$ model fails the pre-registered rule on both stages (PREREG d285d0c4b085, Amendment 1 bb9914876fa6).**
It sees placement: perlbench's timed-window misses vary 2x across the six relinks. But the largest spread it predicts
is about 0.13 s of the board's 11.38 s, and its ordering does not follow the board's. So the twin cannot grade a
placement policy with this instrument. Per the PREREG, the policy's test is board relink pairs. This lane proposes
them below and does not run them.

## The boots

Six boots, one per image, under the QEMU lock, 2026-12-01 12:14Z-17:12Z. Each one:
- ran on the PREREG's platform;
- used icmark.so (sha256 a4576759311b5fe1; 32 KiB, 8 ways, 16 B lines, LRU, vaddr);
- exited rc 0 and printed TRAPTEST: done;
- wrote 12 SNAP lines, one mark1/mark2 pair for each of its 6 commands.

Each boot also has one known `.perl-native` cause=28 fault, which its console prints twice. It is in perlbench's
test.pl command, outside the timed window, and LSHOFFL has it too (stage2-placement-b42 PREREG).

| image | perlbench native | nab native | icmark.txt | boot.log |
|---|---|---|---|---|
| KT1 (LSHOFFL) | f3c8c80d71844564 | da57e5473a33e6fd | 33f7ed86591fddbd | 50641dd915d167c2 |
| PLT1 | 67f24c9c331d3940 | d712ca1dd3e8d457 | 97965bc207461574 | 9cc9845c59de233c |
| PLT2 | 99bd41e1953a3c41 | eb0ce8c8a1f2f71f | 5852293e44be66ac | 9f46c14b2e85b9db |
| PLT3 | 4aa67bbbecee8197 | 9588ae3eee73239b | dd007ca89739fb82 | eac4513133b2b377 |
| PLT4 | 9138f3a296ec7347 | d5e2a85a9980f5f8 | 48e1777399d461db | 88346997f3d5f24c |
| PLT5 | eab6327f8f406eaf | eeefaba00d72bfb5 | 29ec1e67e031048a | b578754f50da284c |

## The reading

icread.py (this folder) enumerates each image's commands from its own run.sh files and pairs SNAP 2k-1 and 2k. It
reads the board's timed windows:
- perlbench's first command, makerand: the board's 269.79-281.17 s is @@SPEC-END run 0, and test.pl makes 27x its fetches
  on the twin, which could not fit the board's 28-minute boots;
- nab's only command.

Missing data, a mark-order error or a zero count is an error (exit 2). Its controls, run before any boot:
- misses proportional to board time read HOLDS on both stages;
- perlbench's order reversed reads FAILS on perlbench only;
- a range 100x too small reads FAILS on both.

| | LSHOFFL | PL1 | PL2 | PL3 | PL4 | PL5 | rho | range | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| perlbench board s | 279.16 | 272.21 | 269.79 | 277.70 | 281.17 | 279.98 | | 11.38 s | |
| perlbench user misses | 195,997 | 166,839 | 232,197 | 272,748 | 329,408 | 211,521 | 0.371 | 162,569 (need 7.1 M) | **FAILS** |
| nab board s | 727.50 | 729.64 | 727.84 | 727.43 | 727.57 | 727.92 | | 2.21 s | |
| nab user misses | 445,987 | 438,531 | 432,311 | 439,863 | 448,208 | 502,782 | -0.086 | 70,471 (need 1.4 M) | **FAILS** |

- **Perlbench's sensitivity set** (LSHOFFL, PL3-PL5), as the PREREG reports it: rho 0.400.
- **The miss rates are tiny.**
  - Makerand fetches about 3.38 G lines and misses about 0.2 M; nab fetches 7.74 G and misses about 0.45 M.
  - The test.pl command, in the same boots, misses 2.3 G, so the model does register heavy missing when the code
    exceeds the cache.
- **What the failure says.** 162,569 misses at 20 cycles each is 0.13 s at 25 MHz, about 1 % of perlbench's
  11.38 s.
  - For I$ conflicts to explain the board's spread, a miss would have to cost about 1,750 cycles, and the ranks still
    disagree.
  - The board's placement sensitivity is therefore in something this model cannot see. The PREREG lists the
    candidates: BHT/BTB aliasing on PC bits, fetch alignment within a line, D$ conflicts of moved rodata.
  - Which of these it is was not measured.

## What this does not show

- That I$ misses cost nothing on the board. The model is LRU, where CVA6 replaces pseudo-randomly. Its absolute
  counts are a model's, though falling 20-44x short of the rule's range thresholds is outside what a replacement policy changes at
  these miss rates.
- Anything about lbm, mcf, xz, gcc, imagick or x264's placement.

## What follows: board relink pairs (proposed, not run)

The policy is graded where the effect lives, on the board.

- **Candidate policy (unchanged from the PREREG):** -falign-functions=64, plus a hot-text order. The order is lld
  --symbol-ordering-file from each arm's own twin profile, by one rule.
- **Test:**
  - Build LSHOFFL's perlbench and nab under the policy, and five perturbed relinks of each (PL1-PL5's perturbations,
    applied before the policy).
  - Boot the six images on one b42c8c644 board, as place3-b2 did: about 28 minutes each, about 3 h with no reflash.
- **Pass:** the policy's spread across the six is at most half the unpoliced spread on both stages, perlbench ≤ 5.69 s
  and nab ≤ 1.10 s, with every image's twin instruction count within ±0.001 % of the policy's LSHOFFL build.
- **Fail:** if it does not pass, the placement band stays the uncertainty reported beside the rows.

Slotting is runtime's and the board lane's call.
