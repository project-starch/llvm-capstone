# An equal code-placement policy, step 2: does a predictor-aligned link remove the relink sensitivity? (pre-registration, 2026-12-02)

Written before any twin or board boot of the images below. Step 1 (RESULTS.md, dev 7287e4b403bd) showed that an L1 I$
model cannot see the board's relink sensitivity:
- perlbench 11.38 s and nab 2.21 s (stage2-placement-b42);
- the model's largest spread is worth about 0.13 s.

This step tests a policy aimed at what the I$ model cannot see. Runtime asked for the kit on 2026-12-01. It runs ahead
of the fillers on the first b42c8c644 board that frees, and it decides the next re-run's policy.

## The mechanism the policy targets

b42c8c644's branch predictors, at that revision (core/frontend/bht.sv, btb.sv, the capstone config pkg):

| predictor | entries | index | period |
|---|---|---|---|
| BHT | 128 = 64 rows × 2 | vpc[7:2] | 256 B |
| BTB | 32 = 16 rows × 2 | vpc[5:2] | 64 B |

- Neither predictor is tagged (btb.sv's ANTIALIAS_BITS is declared and unused). So which branches alias depends on
  each branch's address mod 256.
- A relink that moves code by anything other than a multiple of 256 B changes the aliasing. Each of PL3-PL5's pads
  shifts addresses by 16 mod 256.
- Linker relaxation changes code with layout. PL2 resized 894 functions. So an unpoliced relink is not only a
  placement change.

## The policy

Two changes, the same for every arm:
1. **The SDK linker script** (runtime/virtual/link.ld, sha256 96709851e1d5d839, at c4/wt-traplean bfb7cd559bb1)
   changes one line, `.text : ALIGN(16) {` → `.text : ALIGN(256) SUBALIGN(256) {`.
   - Every input text section (the arm's objects, the runtime, libc, builtins) then starts on a 256 B boundary.
   - The policy script is c4/placement/policy/link.ld, sha256 06b8e1d55d08802e.
2. **`-Wl,--no-relax`** on every link.

With both, a link-order change or a pad moves every input section by a multiple of 256 B, and no function changes
size. Every instruction keeps its address mod 256, so the BHT and BTB alias the same branches. This covers placement
below 256 B only. It does not fix I$ sets (4 KiB way), D$ conflicts of moved rodata, or the TLB.

## The arms

c4/placement/relink-pol.sh relinks LSHOFFL's own objects (no recompile) through a copy of LSHOFFL's SDK whose
sdk.json names the policy script. All four board natives get the policy, and each arm repeats one perturbation from
stage2-placement-b42:

| arm | perturbation |
|---|---|
| POL0 | LSHOFFL's object order |
| POL1 | PL1's permutation (random.Random(1)) |
| POL2 | PL2's permutation (random.Random(2)) |
| POL3 | PL3's 1,040 B pad first |
| POL4 | PL4's 2,064 B pad first |
| POL5 | PL5's 3,088 B pad first |

Natives (strip.dom sha256, first 16):

| arm | perlbench_r | cpugcc_r | imagick_r | nab_r |
|---|---|---|---|---|
| POL0 | d970f10ee875d76c | 3f7b0635eb000090 | e40288f372393526 | caa6aa7d58226c31 |
| POL1 | 66c8b173a091c9b7 | 91284acf8bed6ca8 | c692fb397cff0264 | 266836982cbd70ba |
| POL2 | 670506d78e387bf6 | 615e7fbc8bb358a2 | 3ed01e7915f06ac8 | 580aeb1000fd592b |
| POL3 | 757c5be1b5c34ecc | 6dc0cc149532db35 | 5c69296eb63886bf | 5c0e6c7eeeb288fe |
| POL4 | bc8684efe9e86ba5 | 128bb33d7d79480c | 50cf20934c81f17b | 9d83eda46b0fe743 |
| POL5 | 56d63b3aa401a9aa | 7457ca5bcacc1949 | b5cbb1b51239263b | 183e7955c4f664ea |

The text grows under the policy. The text span against LSHOFFL's is +7.2 % for perlbench (1,865,584 → 2,000,136 B),
+14.9 % for nab, +8.4 % for imagick and +4.1 % for gcc.

## Gate 1, static (already run; it is the reason the kit exists)

polcheck.py, in this folder, compares the multiset of every FUNC symbol's (name, size, address mod 256) in each
native across the arms. It uses a multiset because static functions repeat names across objects (72 in perlbench).

| natives | perlbench | gcc | imagick | nab | verdict |
|---|---:|---:|---:|---:|---|
| POL0-POL5, unmatched | 0 of 2,903 | 0 of 13,044 | 0 of 2,291 | 0 of 500 | IDENTICAL |
| control: LSHOFFL and PL1-PL5, worst arm | 5,716 | 25,972 | 4,500 | 924 | DIFFER |

LSHOFFL against PL3 alone, a pad only, also reads DIFFER. A missing arm is an error (exit 2).

## Gate 2, the twin (before the board)

- **The boots:** one boot per arm, POLT0-POLT5 (c4/spec8, make.sh with STAGES = nab, gcc, imagick, perlbench, as
  PLT1-PLT5). Each runs under the QEMU lock with drive3.py at shift 1, on the PLT boots' twin.
- **The reader:** polcount.py, in this folder. It is lbcount.py's method, with the arm's own ELFs. It reproduces
  S4-LSHOFFL's recorded counts exactly: nab 7,154,811,027; gcc 21,710,898; imagick 94,485,851; perlbench
  3,094,620,533.
- **The rule:** the kit goes to the board only if, on every stage:
  - each POL arm's count equals POL0's within ±0.001 %, the band stage2-placement-b42 used. With no relaxation and
    the same objects no instruction is rewritten, but the pad arms' text is 1,280-3,328 B longer. That moves the data
    segment, and address-dependent behaviour could change a few instructions;
  - every arm's output hash set equals S4-LSHOFFL's, tick lines removed.
- **Reported beside it, with no band:** POL0's instructions against S4-LSHOFFL's, per stage. That is the policy's
  instruction cost, which no relaxation raises.
- If a stage fails, it fails for the whole kit. The kit is fixed and re-gated before any board time.

## The board session

- **One b42c8c644 board, no reflash, eight boots back to back:** S-LSHOFFL, S-POL0, S-POL1, S-POL2, S-POL3, S-POL4,
  S-POL5, S-LSHOFFL2.
  - S-LSHOFFL is stage2-placement-b42's image, fw_payload sha256 21d18193b86359a8. Its two boots give this
    session's unpoliced baseline and the boot spread.
  - A reflash, or another bitstream's boot, inside the eight voids the session.
- **Procedure as place3-b2:**
  - the smoke.dom rc=7 control decides VOID, and a VOID boot is re-run once;
  - preflight before each boot, its exit line kept;
  - the seal read back before and after.
- **The images:** c4/spec8/board/make-board.sh POLn, the S-LSHOFFL recipe with only the four natives replaced, with
  its overlay check. Each payload's sha256 and overlay-check line go
  into an amendment before the first board boot, as stage2-placement-b42's Amendment 2.
- About 28 minutes a boot, so about 3.7 h.

## The reading

- t is up1 - up0 on each stage's @@SPEC-END run line (perlbench: run 0, makerand, as stage2-placement-b42).
- **Graders:** grade-spec-chain-v2 passes every stage, and each output hash set equals S-LSHOFFL's from this
  session. A stage that fails either is UNDECIDED for that boot.
- **Policy spread** Q_s = max - min of t over S-POL0..S-POL5. **Boot spread** B_s = |t(LSHOFFL2) - t(LSHOFFL)|.
- **The drift control** is as stage2-placement-b42: imagick's val phase in all eight boots, within the two LSHOFFL
  boots' [min - q, max + q], q = 0.0005 × max + 0.02 s. If it fires, every verdict is UNDECIDED.

**The pass rule.** The policy removes the relink sensitivity on stage s if Q_s ≤ half the unpoliced spread:
- **perlbench: Q ≤ 5.69 s**, against stage2-placement-b42's P = 11.38 s;
- **nab: Q ≤ 1.10 s**, against P = 2.21 s.

The policy passes if both stages pass. gcc and imagick are reported with no rule, since placement did not resolve on
gcc and resolved on imagick by one tick.

**The cost, reported as read with no band (runtime's request):** per stage, the mean of t over S-POL0..S-POL5 against
the mean of the two S-LSHOFFL boots, in seconds and percent, beside gate 2's instruction change.

## Predictions

1. **Gate 2 holds,** with outputs equal to S4-LSHOFFL's. Counts are exactly equal for POL1 and POL2, whose text
   span is POL0's. For POL3-POL5 they are within the band, and exact equality is not predicted.
2. **If BHT/BTB aliasing is the mechanism, the policy passes,** with Q_s near this session's boot spread: perlbench
   Q ≤ 2 s, nab Q ≤ 0.5 s. If it fails, the mechanism lies above 256 B (I$ way conflicts, D$ or rodata, the TLB) or
   outside text placement, and the placement band stays the reported uncertainty.
3. **The cost:** instructions rise on every stage, since --no-relax keeps every call as an auipc+jalr pair where
   relaxation would have made it one jal. No size or direction is predicted for time.

## What this does not show

- That 256 B alignment is the cheapest sufficient policy: 64 B covers only the BTB, and coarser periods were not
  tried.
- Anything on lbm, mcf, xz or x264.
- Whether one placement can be equal ACROSS arms with different code. This tests sensitivity to relinking within an
  arm, the quantity the placement band reports.

## Amendment 1 (2026-12-02, before any twin or board reading of the POL arms): the board images

Built by c4/spec8/board/make-board.sh POL0..POL5. Each S overlay check reads: 574 files equal to source, 4 natives
equal to the arm, 0 mismatches. Each payload is 25,856,520 B, S-LSHOFFL's size on this seal, keep=y,
fast-path-refs=2. The script also built an x264 X-POLn image from each arm, which this test does not use.

| image | fw_payload.bin sha256 |
|---|---|
| S-LSHOFFL | 21d18193b86359a8 (stage2-placement-b42's) |
| S-POL0 | 7df701c0390448a6e63f494a7401893a314dfd75ac3e1cae8f3c8586e273afa6 |
| S-POL1 | 1ecd5b34608cc5c038fd2fbea3c6c1360acba5b4b5087f8d8833fb74eca6ad77 |
| S-POL2 | 1c8f2549a879e2622f880db33ea201527159753dffc4c9d567436c3419514aac |
| S-POL3 | 8e1787109b752572db9bd197c3f9488757af4d06805c6efeedff1d9c1f0d0ed6 |
| S-POL4 | baf6749462ba91468dfcc4940df45b73c854f3cc0622607128c4a0863ca84983 |
| S-POL5 | 8d067406c2dd5af3c01a0fac6a32976b10164a28ae4cce6a4440b3997c73269c |

Gate 2's twin boots started at 2026-12-01 17:29Z (c4/spec8/pol-after.sh, qemu 457477d73dde1a2d). The kit goes to the
board lane only after they read.
