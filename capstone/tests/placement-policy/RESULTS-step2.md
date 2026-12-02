# An equal code-placement policy, step 2: results (2026-12-02)

Pre-registration: PREREG-step2.md, 520e82250952. Its amendments were each pushed before the first board boot:
- 565de799e9d3: the first payloads;
- aa8b87cf9f0b: gate 2 failing on gcc, and the fix;
- 27b4705a2e4c: the re-gate and the boot list.

The reader, place4-read.py (547ae1c1d28f), was pushed before any policied boot ended.

**The policy FAILS its pre-registered test.**
- The policy: 256 B section alignment and --no-relax.
- **perlbench passes:** Q = 3.81 s, against the rule's ≤ 5.69 s.
- **nab fails:** Q = 1.58 s, against ≤ 1.10 s.
- The drift control holds, every stage of every boot passes the graders, and every output equals LSHOFFL's.
- By the pre-registration, the placement band stays the reported uncertainty, and the policy does not go into the next
  re-run.

**What the spread is made of.** The policy removed most of the link-order sensitivity and none of the padding
sensitivity:
- **perlbench:** the permutation arms' spread falls from 9.37 s to 1.48 s. The pad arms' spread stays at 3.47 → 3.81 s.
- **nab:** the permutation arms' spread falls from 2.14 s to 0.61 s. The pad arms' spread rises from 0.49 s to 1.54 s.
- These compare the unpoliced session (stage2-placement-b42, board 2) with this one (board 1). They are cross-session
  and cross-board readings, reported beside the verdict and not part of it.

## The session

place4-b1-20261201T2115 on board 1, b42c8c644. The board lane ran it, and the bitstream was read back before and after
every boot. There was no reflash and no other boot inside the eight. Every boot was a single attempt, with no VOID and no
re-run.

| boot | image | payload sha256 (run.log) | uart sha256 | RUN END |
|---|---|---|---|---|
| 1 LSHOFFL | S-LSHOFFL | 21d18193b86359a8 | 17d8e17122b850fa | rc=0 01:19:06Z |
| 2 POL0 | S-POL0 | 7df701c0390448a6 | f09f8a53a5463a2d | rc=0 01:46:13Z |
| 3 POL1 | S-POLG1 | 890ed175af860abe | b28346ec2ab6851b | rc=0 02:13:34Z |
| 4 POL2 | S-POLG2 | f945c441d22df257 | 9cda63a89854117e | rc=0 02:40:53Z |
| 5 POL3 | S-POLG3 | 691c7e3a8f27eba0 | 9787f49ffe1ffcc7 | rc=0 03:08:05Z |
| 6 POL4 | S-POLG4 | 555a0842c3b45c4d | d64d08aa6b9c1a1a | rc=0 03:35:14Z |
| 7 POL5 | S-POLG5 | c0b6108189292149 | 0c632be016b294f8 | rc=0 04:02:28Z |
| 8 LSHOFFL2 | S-LSHOFFL | 21d18193b86359a8 | 5775b0b807bf0023 | rc=0 04:29:44Z |

- This lane hashed each capture itself, and each hash matches the board lane's relay.
- place4-read.py checks, per boot:
  - the payload hash on run.log's image line, against Amendment 4;
  - the resident bitstream (b42c8c644);
  - smoke.dom rc=7;
  - v2 PASS on all four stages with done=yes;
  - each stage's output hash block against LSHOFFL's.
- All eight pass every check. v1 agrees with v2 on every boot (board lane). Each capture has 0 "sublet: fault" lines.
- Its controls were eight synthetic sets built from boot 1, each with one change, run before any policied boot read:
  - all equal: PASS;
  - perlbench Q of 6.00 s: FAIL;
  - perlbench Q of 5.68 s: PASS;
  - nab Q of 1.2 s: FAIL;
  - an imagick val drift: UNDECIDED;
  - one output hash changed: UNDECIDED;
  - a wrong image: INCOMPLETE;
  - a wrong bitstream: INCOMPLETE.

## The reading

t is up1 - up0 on each stage's run-0 @@SPEC-END line, in seconds (perlbench's run 0 is makerand).

| stage | LSHOFFL | POL0 | POL1 | POL2 | POL3 | POL4 | POL5 | LSHOFFL2 | Q | B | rule | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| gcc | 5.55 | 5.60 | 5.60 | 5.60 | 5.59 | 5.60 | 5.60 | 5.55 | 0.01 | 0.00 | none | (one binary; boot noise) |
| imagick | 11.22 | 11.27 | 11.27 | 11.29 | 11.25 | 11.26 | 11.25 | 11.22 | 0.04 | 0.00 | none | |
| perlbench | 278.48 | 271.52 | 272.27 | 273.00 | 273.31 | 272.28 | 275.33 | 278.09 | **3.81** | 0.39 | ≤ 5.69 | **PASS** |
| nab | 727.63 | 730.99 | 730.42 | 731.03 | 729.45 | 729.49 | 729.93 | 727.47 | **1.58** | 0.16 | ≤ 1.10 | **FAIL** |

**The drift control holds.** imagick's val reads 5.43 in boots 1-3 and 5-7, 5.42 in boot 4 and 5.44 in boot 8, inside
the window [5.407, 5.463].

**The extremes:**
- **perlbench:** POL0 (271.52) and POL5 (275.33), both of them pad or base arms.
- **nab:** POL2 (731.03) and POL3 (729.45).
- On nab the arms fall into two groups:
  - the base and the permutations (POL0-POL2): 730.42-731.03;
  - the pads (POL3-POL5): 729.45-729.93.

## The cost (no band, as runtime asked)

Mean t over POL0-POL5 against the mean of the two LSHOFFL boots, beside gate 2's instruction change (POL0 against
S4-LSHOFFL):

| stage | mean LSHOFFL | mean POL | change | instructions |
|---|---:|---:|---:|---:|
| gcc | 5.55 | 5.60 | +0.05 s (+0.87 %) | +0.53 % |
| imagick | 11.22 | 11.26 | +0.04 s (+0.40 %) | +0.69 % |
| perlbench | 278.29 | 272.95 | -5.33 s (-1.92 %) | +0.92 % |
| nab | 727.55 | 730.22 | +2.67 s (+0.37 %) | +0.32 % |

perlbench runs faster under the policy while executing more instructions. Both perlbench's change and nab's lie inside
the unpoliced placement band (perlbench 11.38 s, nab 2.21 s), so neither is attributed to the policy.

## Predictions graded

1. **Gate 2 holds,** with exact counts for the permutation arms. **REFUTED on gcc** (Amendment 2). The kit was fixed and
   re-gated before board time (Amendments 3-4).
2. **If BHT/BTB aliasing is the mechanism, the policy passes,** with perlbench Q ≤ 2 s and nab Q ≤ 0.5 s. **REFUTED:**
   nab fails at 1.58 s, and perlbench passes at 3.81 s, above the 2 s predicted.
   - The pre-registered reading of a failure: the mechanism lies above 256 B (I$ ways, D$ or rodata, the TLB) or outside
     text placement.
   - The pad arms are consistent with the first. Under the policy, each pad moves every instruction by a multiple of
     256 B (the text grows by 1,280, 2,304 and 3,328 B), and nab still moves by 1.54 s.
   - This lane does not separate those candidates.
3. **Instructions rise on every stage: HOLDS** (Amendment 2). No time direction was predicted.

## What this shows and does not show

- **It shows** that equalising placement below 256 B, with no relaxation, does not hold nab's time within half its
  unpoliced placement spread on b42c8c644. So the placement band stays the reported uncertainty for these programs.
- **The policy did shrink the permutation arms' spread** (above). The unpoliced permutation arms changed code through
  relaxation as well (PL2 resized 894 of perlbench's functions), so this session cannot say how much of that reduction
  the alignment did and how much --no-relax did.
- **It does not show** that a coarser policy (4 KiB, the I$ way) would pass. That is not tested here.
- **Nothing here is about lbm, mcf, xz or x264.**
